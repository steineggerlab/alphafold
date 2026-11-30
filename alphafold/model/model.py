# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Code for constructing the model."""
import functools
from typing import Any, Mapping, Optional, Union

from absl import logging
from alphafold.common import confidence
from alphafold.model import features
from alphafold.model import half_precision
from alphafold.model import modules
from alphafold.model import modules_multimer
from alphafold.model import msa_sampling
from alphafold.common import residue_constants
import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
from alphafold.model.tf import np_backend as tf
import tree


# keep coordinates in fp32 to keep backbone bond precision; inside the model's jit so each fp32 output is freed once cast,
# behind a barrier so the convert does not fuse into its producer and change its rounding
def _cast_result(result):
  coords = jax.tree_util.DictKey("final_atom_positions")
  return jax.tree_util.tree_map_with_path(
      lambda path, v: jax.lax.optimization_barrier(v).astype(jnp.float32 if path[-1] == coords else jnp.float16), result)


@functools.partial(jax.jit, static_argnames=("size",))
def _slice_recycle(feat, start, size):
  """feat[start:start + size] for every feature, in one dispatch."""
  return jax.tree_util.tree_map(lambda x: jax.lax.dynamic_slice_in_dim(x, start, size), feat)


_SMALL = 1 << 20


def _pack_small(result):
  """result plus "_small": the bytes of its leaves up to _SMALL (prev's stay for the next recycle), concatenated, so
  _fetch_small takes them in one transfer instead of one blocking copy each."""
  small = [x for x in jax.tree_util.tree_leaves({k: v for k, v in result.items() if k != "prev"})
           if x.size * x.dtype.itemsize <= _SMALL]
  packed = [jax.lax.bitcast_convert_type(x, jnp.uint8).reshape(-1) for x in small]
  return {**result, "_small": jnp.concatenate(packed) if packed else jnp.zeros((0,), jnp.uint8)}


def _fetch_small(tree):
  """tree with its leaves up to _SMALL on the host, from _pack_small's buffer; the [L, L, 64] logits stay on device."""
  buf = np.asarray(tree.pop("_small"))
  leaves, treedef = jax.tree_util.tree_flatten(tree)
  out, off = [], 0
  for x in leaves:
    if x.nbytes <= _SMALL:
      out.append(np.frombuffer(buf, x.dtype, x.size, off).reshape(x.shape).copy())
      off += x.nbytes
    else:
      out.append(x)
  return treedef.unflatten(out)


def _msas_deep(feat):
  """Whether the model's graph has a question the features answer: some MSA (the clusters' or the extra one) has more
  rows than the outer product mean's few-row form takes, and every such MSA has a live row past that many - so the
  conditional each block asks of the mask (modules.OPM_ROWS_LIVE) is known to say "all rows" throughout."""
  few, asked = modules.OPM_REASSOCIATE_ROWS, False
  for name in ('msa_mask', 'extra_msa_mask'):
    if name not in feat:
      continue
    mask = np.asarray(feat[name])                      # [..., rows, residues]
    if mask.shape[-2] <= few:
      continue
    asked = True
    if not (mask[..., few:, :] > 0).any(axis=(-2, -1)).all():
      return False
  return asked


class RunModel:
  """Container for JAX model."""

  def __init__(self,
               config: ml_collections.ConfigDict,
               params: Optional[Mapping[str, Mapping[str, np.ndarray]]] = None,
               is_training = False, extended_ptm_config=None, jit_kwargs=None):
    
    self.config = config
    self.params = params
    self.multimer_mode = config.model.global_config.multimer_mode
    self.config.model.calc_extended_ptm = extended_ptm_config['calc_extended_ptm'] if extended_ptm_config else False
    self.config.model.use_probs_extended = extended_ptm_config['use_probs_extended'] if extended_ptm_config else False

    if self.multimer_mode:
      def _forward_fn(batch):
        model = modules_multimer.AlphaFold(self.config.model)
        return model(batch, is_training=is_training)
    else:
      def _forward_fn(batch):
        if self.config.data.eval.num_ensemble == 1:
          model = modules.AlphaFold_noE(self.config.model)
          return model(batch, is_training=is_training)
        else:
          model = modules.AlphaFold(self.config.model)
          return model(
              batch,
              is_training=is_training,
              compute_loss=False,
              ensemble_representations=True)

    jit_kwargs = jit_kwargs or {}
    apply = hk.transform(_forward_fn).apply
    # The trunk reads its float32 parameters in a half dtype (half_precision.half_getter): cast inside the compiled
    # function that is every weight converted again each recycle, a cost that does not shrink with the protein. The
    # half copies are made once per set of parameters instead (_half_params) and handed in beside them.
    gc = self.config.model.global_config
    self._half_dtype = half_precision.half_dtype(gc) if gc.get('bfloat16', False) else None
    self._half_cache = None
    self._half_cast = None

    def forward(params, half, key, batch):
      with half_precision.precast(params, half):
        return _pack_small(_cast_result(apply(params, key, batch)))

    def rows_live(params, half, key, batch):
      token = modules.OPM_ROWS_LIVE.set(True)
      try:
        return forward(params, half, key, batch)
      finally:
        modules.OPM_ROWS_LIVE.reset(token)

    forward_jit = jax.jit(forward, **jit_kwargs)
    self.apply = lambda params, key, batch: forward_jit(params, self._half_params(params), key, batch)
    # the same model traced for MSAs known deep (_msas_deep): no conditional on their live rows in each block
    rows_live_jit = None if self.multimer_mode else jax.jit(rows_live, **jit_kwargs)
    self._apply_rows_live = None if rows_live_jit is None else (
        lambda params, key, batch: rows_live_jit(params, self._half_params(params), key, batch))
    self.init = jax.jit(hk.transform(_forward_fn).init, **jit_kwargs)

  def _half_params(self, params):
    """params' float32 leaves in the trunk's half dtype (None: no half trunk), made once per set of arrays."""
    if self._half_dtype is None or not params:
      return None
    leaves = [v for group in params.values() for v in group.values()]
    if any(isinstance(v, jax.core.Tracer) for v in leaves):
      return None
    key = tuple(id(v) for v in leaves)
    if self._half_cache is None or self._half_cache[0] != key:
      # (the previous set's copy, and its float32 arrays, let go before this one is made: ColabFold swaps one runner's
      # parameters model by model, and held through the cast the two copies were ~0.5 GB at once)
      self._half_cache = None
      # (one compiled function for the whole tree, kept for the next set of parameters: 0.3 s on an A100 the first time.
      # An eager cast compiles once a shape, and a round trip through NumPy brings every array to the host and back -
      # 1.2-2.5 s either way)
      if self._half_cast is None:
        dtype = self._half_dtype
        self._half_cast = jax.jit(lambda tree: {module: {name: v.astype(dtype) for name, v in group.items()}
                                                for module, group in tree.items()})
      half = self._half_cast({module: {name: v for name, v in group.items() if v.dtype == np.float32}
                              for module, group in params.items()})
      # (leaves holds the arrays the ids belong to)
      self._half_cache = (key, half, leaves)
    return self._half_cache[1]

  def init_params(self, feat: features.FeatureDict, random_seed: int = 0):
    """Initializes the model parameters.

    If none were provided when this class was instantiated then the parameters
    are randomly initialized.

    Args:
      feat: A dictionary of NumPy feature arrays as output by
        RunModel.process_features.
      random_seed: A random seed to use to initialize the parameters if none
        were set when this class was initialized.
    """
    if not self.params:
      # Init params randomly.
      rng = jax.random.PRNGKey(random_seed)
      self.params = hk.data_structures.to_mutable_dict(
          self.init(rng, feat))
      logging.warning('Initialized parameters randomly')

  def process_features(
      self,
      raw_features: Union[tf.train.Example, features.FeatureDict],
      random_seed: int) -> features.FeatureDict:
    """Processes features to prepare for feeding them into the model.

    Args:
      raw_features: The output of the data pipeline either as a dict of NumPy
        arrays or as a tf.train.Example.
      random_seed: The random seed to use when processing the features.

    Returns:
      A dict of NumPy feature arrays suitable for feeding into the model.
    """

    if self.multimer_mode:
      return raw_features

    # Single-chain mode.
    if isinstance(raw_features, dict):
      return features.np_example_to_features(
          np_example=raw_features,
          config=self.config,
          random_seed=random_seed)
    else:
      return features.tf_example_to_features(
          tf_example=raw_features,
          config=self.config,
          random_seed=random_seed)

  def eval_shape(self, feat: features.FeatureDict) -> jax.ShapeDtypeStruct:
    self.init_params(feat)
    logging.debug('Running eval_shape with shape(feat) = %s',
                 tree.map_structure(lambda x: x.shape, feat))
    shape = jax.eval_shape(self.apply, self.params, jax.random.PRNGKey(0), feat)
    logging.info('Output shape was %s', shape)
    return shape

  def predict(self,
              feat: features.FeatureDict,
              random_seed: int = 0,
              return_representations: bool = False,
              callback: Any = None) -> Mapping[str, Any]:
    """Makes a prediction by inferencing the model on the provided features.

    Args:
      feat: A dictionary of NumPy feature arrays as output by
        RunModel.process_features.
      random_seed: The random seed to use when running the model. In the
        multimer model this controls the MSA sampling.

    Returns:
      A dictionary of model outputs.
    """
    # split_msa_sampling: multimer samples the MSA in its own jit, the model sees fixed shapes whatever the depth
    raw = None
    if self.multimer_mode and self.config.model.get('split_msa_sampling', False):
      c = self.config.model.embeddings_and_evoformer
      feat = dict(feat)
      raw = {k: feat.pop(k) for k in msa_sampling.RAW if k in feat}
      raw = jax.device_put(msa_sampling.pad_raw(raw, msa_sampling.depth_bucket(len(raw['msa']),
                                                                                c.num_msa + c.num_extra_msa)))
      if getattr(self, '_sampler', None) is None:
        self._sampler = msa_sampling.make_sampler(c)
    self.init_params(feat)
    logging.info('Running predict with shape(feat) = %s',
                 tree.map_structure(lambda x: x.shape, feat))
    
    # get shapes
    aatype = feat["aatype"]
    num_iters = self.config.model.num_recycle + 1
    if self.multimer_mode:
      L = aatype.shape[0]
    else:
      num_ensemble = self.config.data.eval.num_ensemble
      L = aatype.shape[1]
    
    # initialize
    zeros = lambda shape: jnp.zeros(shape, dtype=jnp.float16)
    prev = {'prev_msa_first_row': zeros([L,256]),
            'prev_pair':          zeros([L,L,128])}
    
    # initial guess
    if "all_atom_positions" in feat:
      logging.info("INFO: using provided all_atom_positions as initial guess")
      prev["prev_pos"] = np.asarray(feat["all_atom_positions"], np.float16)
    else:
      prev["prev_pos"] = zeros([L,37,3])
    
    apply = self._apply_rows_live if self._apply_rows_live is not None and _msas_deep(feat) else self.apply
    # Make sure state and feature are converted on GPU
    feat = jax.device_put(feat)
    prev = jax.device_put(prev)

    # initialize random key
    key = jax.random.PRNGKey(random_seed)
    
    def dispatch(r, key, prev):
      # grab subset of features
      key, sub_key = jax.random.split(key)
      if raw is not None:
        sub_feat = {**feat, **self._sampler(raw, sub_key)}
      elif self.multimer_mode:
        sub_feat = feat
      else:
        sub_feat = _slice_recycle(feat, r * num_ensemble, num_ensemble)
      result = apply(self.params, sub_key, {**sub_feat, "prev": prev})
      return key, result, result.pop("prev")

    # with no early stop to wait for, the next recycle is queued before this one's small outputs are fetched, so the
    # GPU never idles on the host's fetch and dispatch between recycles (2 ms a recycle at 68 residues on an A100)
    pipeline = (self.config.model.recycle_early_stop_tolerance <= 0
                and self.config.model.stop_at_score >= 100)
    pending = None

    # iterate through recycles
    for r in range(num_iters):      
        # run
        if pending is None:
          key, result, prev = dispatch(r, key, prev)
        else:
          result, prev = pending
        if pipeline and r + 1 < num_iters:
          key, next_result, next_prev = dispatch(r + 1, key, prev)
          pending = (next_result, next_prev)
        result = _fetch_small(result)
        
        if return_representations:

          result["representations"] = {"pair":   np.asarray(prev["prev_pair"]),
                                       "single": np.asarray(prev["prev_msa_first_row"])}
                                       
        # callback
        if callback is not None: callback(result, r)

        # decide when to stop
        if result["ranking_confidence"] > self.config.model.stop_at_score:
          break
        if r > 0 and result["tol"] < self.config.model.recycle_early_stop_tolerance:
          break
    result = jax.device_get(result)
    logging.info('Output shape was %s', tree.map_structure(lambda x: x.shape, result))
    return result, r

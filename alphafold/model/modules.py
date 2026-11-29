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

"""Modules and code used in the core part of AlphaFold.

The structure generation code is in 'folding.py'.
"""
import contextvars
import functools
from alphafold.common import residue_constants, confidence
from alphafold.model import all_atom
from alphafold.model import common_modules
from alphafold.model import folding
from alphafold.model import layer_stack
from alphafold.model import lddt
from alphafold.model import mapping
from colabfold_kernels import fused_ops
from colabfold_kernels import layered
from alphafold.model import prng
from alphafold.model import quat_affine
from alphafold.model import utils
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

# Transitions aren't quadratic: chunk to a ~256 MiB intermediate, not 4 rows.
# Only with fused kernels, where the launch count was measured: on plain XLA the
# wider chunk makes it pick fusions that want more shared memory than RDNA has.
_TRANSITION_BUDGET_BYTES = 512 * 1024 * 1024

# Up to this many MSA rows the outer product mean folds its output weights into the right side, then contracts rows and
# channels in one GEMM: fewer FLOPs below 32 rows (num_outer_channel); on gfx1151 2-5x faster to 16, even at 32.
OPM_REASSOCIATE_ROWS = 16

# Set while a model is traced for inputs whose every MSA is known to have more live rows than that (RunModel checks
# the masks on the host): the outer product mean then takes all the rows without asking. Asking is a conditional in
# each block, which the GPU waits on the host for - 1% of a 261-residue fold with a 512-row MSA.
OPM_ROWS_LIVE = contextvars.ContextVar('opm_rows_live', default=False)

def _live_length(alive):
  """1 + the last index alive [N] marks, traced."""
  return jnp.max(jnp.where(alive, jnp.arange(alive.shape[0]) + 1, 0))


def _inside(alive, align=64):
  """alive [N] -> the leading positions up to its last live one, rounded up to align: what a trimmed attention reads
  (its key blocks; queries past the last live one it zeros itself)."""
  return jnp.arange(alive.shape[0]) < -(-_live_length(alive) // align) * align


def _region_keep(mask, align=64):
  """mask [X, Y] flattened as a projection's keep, below zero past its live rows and columns (rounded up to align):
  that projection writes nothing there, as what it feeds (a trimmed attention, the live contraction) reads nothing."""
  inside = _inside(jnp.any(mask > 0, axis=1), align)[:, None] & _inside(jnp.any(mask > 0, axis=0), align)[None, :]
  return jnp.where(inside, mask, -1).astype(mask.dtype).reshape(-1)


def transition_subbatch(global_config, shape, num_intermediate, dtype):
  """Subbatch that keeps a transition's intermediate near the budget."""
  configured = global_config.subbatch_size
  if configured is None or not global_config.get('use_pallas', False):
    return configured
  per_row = num_intermediate * jnp.dtype(dtype).itemsize
  for dim in shape[1:-1]:
    per_row *= int(dim)
  if per_row <= 0:
    return configured
  return max(configured, min(shape[0], _TRANSITION_BUDGET_BYTES // per_row))


def attention_fused(global_config, config, act):
  """True if Attention(config) on `act` runs a fused kernel (no subbatching)."""
  key_dim = config.get('key_dim', int(act.shape[-1])) // config.num_head
  value_dim = config.get('value_dim', int(act.shape[-1])) // config.num_head
  return fused_ops.attention(global_config, act.dtype, key_dim, value_dim) is not None


def softmax_cross_entropy(logits, labels):
  """Computes softmax cross entropy given logits and one-hot class labels."""
  loss = -jnp.sum(labels * jax.nn.log_softmax(logits), axis=-1)
  return jnp.asarray(loss)

def sigmoid_cross_entropy(logits, labels):
  """Computes sigmoid cross entropy given logits and multiple class labels."""
  log_p = jax.nn.log_sigmoid(logits)
  # log(1 - sigmoid(x)) = log_sigmoid(-x), the latter is more numerically stable
  log_not_p = jax.nn.log_sigmoid(-logits)
  loss = -labels * log_p - (1. - labels) * log_not_p
  return jnp.asarray(loss)

def apply_dropout(*, tensor, safe_key, rate, is_training, broadcast_dim=None):
  """Applies dropout to a tensor."""
  if is_training and rate != 0.0:
    shape = list(tensor.shape)
    if broadcast_dim is not None:
      shape[broadcast_dim] = 1
    keep_rate = 1.0 - rate
    keep = jax.random.bernoulli(safe_key.get(), keep_rate, shape=shape)
    return keep * tensor / keep_rate
  else:
    return tensor

def dropout_wrapper(module,
                    input_act,
                    mask,
                    safe_key,
                    global_config,
                    output_act=None,
                    is_training=True,
                    **kwargs):
  """Applies module + dropout + residual update."""
  if output_act is None:
    output_act = input_act

  gc = global_config
  dropout_rate = 0.0 if gc.deterministic else module.config.dropout_rate

  # Will override `is_training` to True if want to use dropout.
  should_apply_dropout = True if gc.eval_dropout else is_training

  # Without dropout, a module that takes the residual adds it inside its last kernel.
  if getattr(module, 'takes_residual', False) and not (should_apply_dropout and dropout_rate):
    return module(input_act, mask, is_training=is_training, residual=output_act, **kwargs)

  residual = module(input_act, mask, is_training=is_training, **kwargs)

  if module.config.shared_dropout:
    if module.config.orientation == 'per_row':
      broadcast_dim = 0
    else:
      broadcast_dim = 1
  else:
    broadcast_dim = None

  residual = apply_dropout(tensor=residual,
                           safe_key=safe_key,
                           rate=dropout_rate,
                           is_training=should_apply_dropout,
                           broadcast_dim=broadcast_dim)

  new_act = output_act + residual
  return new_act

def create_extra_msa_feature(batch):
  """Expand extra_msa into 1hot and concat with other extra msa features.

  We do this as late as possible as the one_hot extra msa can be very large.

  Arguments:
    batch: a dictionary with the following keys:
     * 'extra_msa': [N_extra_seq, N_res] MSA that wasn't selected as a cluster
       centre. Note, that this is not one-hot encoded.
     * 'extra_has_deletion': [N_extra_seq, N_res] Whether there is a deletion to
       the left of each position in the extra MSA.
     * 'extra_deletion_value': [N_extra_seq, N_res] The number of deletions to
       the left of each position in the extra MSA.

  Returns:
    Concatenated tensor of extra MSA features.
  """
  # 23 = 20 amino acids + 'X' for unknown + gap + bert mask
  msa_1hot = jax.nn.one_hot(batch['extra_msa'], 23)
  msa_feat = [msa_1hot,
              jnp.expand_dims(batch['extra_has_deletion'], axis=-1),
              jnp.expand_dims(batch['extra_deletion_value'], axis=-1)]
  return jnp.concatenate(msa_feat, axis=-1)

class AlphaFoldIteration_noE(hk.Module):
  """A single recycling iteration of AlphaFold architecture."""
  def __init__(self, config, global_config, name='alphafold_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, batch, is_training, **kwargs):

    # Compute representations for each batch element and average.
    evoformer_module = EmbeddingsAndEvoformer(self.config.embeddings_and_evoformer, self.global_config)
    representations = evoformer_module(batch, is_training)    
    
    head_factory = {
          'masked_msa': MaskedMsaHead,
          'distogram': DistogramHead,
          'structure_module': functools.partial(folding.StructureModule, compute_loss=False),
          'predicted_lddt': PredictedLDDTHead,
          'predicted_aligned_error': PredictedAlignedErrorHead,
          'experimentally_resolved': ExperimentallyResolvedHead
    } 

    heads = {}
    for name, head_config in sorted(self.config.heads.items()):
      if not head_config.weight: continue
      heads[name] = head_factory[name](head_config, self.global_config)
    
    ret = {'representations':representations}
    for name, head in heads.items():
      if name in ('predicted_lddt', 'predicted_aligned_error'):
        continue
      else:
        ret[name] = head(representations, batch, is_training)
        if 'representations' in ret[name]:
          representations.update(ret[name].pop('representations'))

    for name in ('predicted_lddt', 'predicted_aligned_error'):
      if name in heads:
        ret[name] = heads[name](representations, batch, is_training)
        if name == 'predicted_aligned_error' and "asym_id" in batch:
          ret[name]['asym_id'] = batch['asym_id']

    return ret

class AlphaFold_noE(hk.Module):
  """AlphaFold model"""
  def __init__(self, config, name='alphafold'):
    super().__init__(name=name)
    self.config = config
    self.global_config = config.global_config

  def __call__(self, batch, is_training, return_representations=False, **kwargs):
    """Run the AlphaFold model"""
    impl = AlphaFoldIteration_noE(self.config, self.global_config)

    def get_prev(ret):
      new_prev = {
          'prev_msa_first_row': ret['representations']['msa_first_row'],
          'prev_pair':          ret['representations']['pair'],
          'prev_pos':           ret['structure_module']['final_atom_positions']
      }
      return new_prev    

    prev = batch.pop("prev",None)
    if batch["aatype"].ndim == 2:
      batch = jax.tree_util.tree_map(lambda x:x[0], batch)

    # initialize
    if prev is None:

      L = batch["aatype"].shape[0]
      prev = {'prev_msa_first_row': jnp.zeros([L,256]),
              'prev_pair':          jnp.zeros([L,L,128]),
              'prev_pos':           jnp.zeros([L,37,3])}
    else:
      for k,v in prev.items():
        # the recycled pair goes to prev_pair_norm alone, whose fused LayerNorm reads f16: upcast, it is 4 bytes a
        # value written and read again every recycle
        if v.dtype == jnp.float16 and not (k == 'prev_pair' and self.global_config.get('use_pallas', False)):
          prev[k] = v.astype(jnp.float32)

    
    ret = impl(batch={**batch, **prev}, is_training=is_training)
    ret["prev"] = get_prev(ret)
    if not return_representations:
      del ret["representations"]

    # add confidence metrics
    ret.update(confidence.get_confidence_metrics(
      prediction_result=ret,
      mask=batch["seq_mask"],
      rank_by=self.config.rank_by,
      keep_pae=self.config.calc_extended_ptm,
      use_jnp=True))
      
    ret["tol"] = confidence.compute_tol(
      prev["prev_pos"], 
      ret["prev"]["prev_pos"],
      batch["seq_mask"], 
      use_jnp=True)

    return ret

class AlphaFoldIteration(hk.Module):
  """A single recycling iteration of AlphaFold architecture.

  Computes ensembled (averaged) representations from the provided features.
  These representations are then passed to the various heads
  that have been requested by the configuration file. Each head also returns a
  loss which is combined as a weighted sum to produce the total loss.

  Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 3-22
  """

  def __init__(self, config, global_config, name='alphafold_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               ensembled_batch,
               non_ensembled_batch,
               is_training,
               compute_loss=False,
               ensemble_representations=False,
               return_representations=False):

    num_ensemble = jnp.asarray(ensembled_batch['seq_length'].shape[0])

    if not ensemble_representations:
      assert ensembled_batch['seq_length'].shape[0] == 1

    def slice_batch(i):
      b = {k: v[i] for k, v in ensembled_batch.items()}
      b.update(non_ensembled_batch)
      return b

    # Compute representations for each batch element and average.
    evoformer_module = EmbeddingsAndEvoformer(
        self.config.embeddings_and_evoformer, self.global_config)

    batch0 = slice_batch(0)
    representations = evoformer_module(batch0, is_training)

    # MSA representations are not ensembled so
    # we don't pass tensor into the loop.
    msa_representation = representations['msa']
    del representations['msa']

    # Average the representations (except MSA) over the batch dimension.
    if ensemble_representations:
      def body(x):
        """Add one element to the representations ensemble."""
        i, current_representations = x
        feats = slice_batch(i)
        representations_update = evoformer_module(
            feats, is_training)

        new_representations = {}
        for k in current_representations:
          new_representations[k] = (
              current_representations[k] + representations_update[k])
        return i+1, new_representations

      if hk.running_init():
        # When initializing the Haiku module, run one iteration of the
        # while_loop to initialize the Haiku modules used in `body`.
        _, representations = body((1, representations))
      else:
        _, representations = hk.while_loop(
            lambda x: x[0] < num_ensemble,
            body,
            (1, representations))

      for k in representations:
        if k != 'msa':
          representations[k] /= num_ensemble.astype(representations[k].dtype)

    representations['msa'] = msa_representation
    batch = batch0  # We are not ensembled from here on.

    heads = {}
    for head_name, head_config in sorted(self.config.heads.items()):
      if not head_config.weight:
        continue  # Do not instantiate zero-weight heads.

      head_factory = {
          'masked_msa': MaskedMsaHead,
          'distogram': DistogramHead,
          'structure_module': functools.partial(
              folding.StructureModule, compute_loss=compute_loss),
          'predicted_lddt': PredictedLDDTHead,
          'predicted_aligned_error': PredictedAlignedErrorHead,
          'experimentally_resolved': ExperimentallyResolvedHead,
      }[head_name]
      heads[head_name] = (head_config,
                          head_factory(head_config, self.global_config))

    total_loss = 0.
    ret = {}
    ret['representations'] = representations

    def loss(module, head_config, ret, name, filter_ret=True):
      if filter_ret:
        value = ret[name]
      else:
        value = ret
      loss_output = module.loss(value, batch)
      ret[name].update(loss_output)
      loss = head_config.weight * ret[name]['loss']
      return loss

    for name, (head_config, module) in heads.items():
      # Skip PredictedLDDTHead and PredictedAlignedErrorHead until
      # StructureModule is executed.
      if name in ('predicted_lddt', 'predicted_aligned_error'):
        continue
      else:
        ret[name] = module(representations, batch, is_training)
        if 'representations' in ret[name]:
          # Extra representations from the head. Used by the structure module
          # to provide activations for the PredictedLDDTHead.
          representations.update(ret[name].pop('representations'))
      if compute_loss:
        total_loss += loss(module, head_config, ret, name)

    if self.config.heads.get('predicted_lddt.weight', 0.0):
      # Add PredictedLDDTHead after StructureModule executes.
      name = 'predicted_lddt'
      # Feed all previous results to give access to structure_module result.
      head_config, module = heads[name]
      ret[name] = module(representations, batch, is_training)
      if compute_loss:
        total_loss += loss(module, head_config, ret, name, filter_ret=False)

    if ('predicted_aligned_error' in self.config.heads
        and self.config.heads.get('predicted_aligned_error.weight', 0.0)):
      # Add PredictedAlignedErrorHead after StructureModule executes.
      name = 'predicted_aligned_error'
      # Feed all previous results to give access to structure_module result.
      head_config, module = heads[name]
      ret[name] = module(representations, batch, is_training)
      if "asym_id" in batch:
        ret[name]['asym_id'] = batch['asym_id']
      if compute_loss:
        total_loss += loss(module, head_config, ret, name, filter_ret=False)

    if compute_loss:
      return ret, total_loss
    else:
      return ret

class AlphaFold(hk.Module):
  """AlphaFold model with recycling.

  Jumper et al. (2021) Suppl. Alg. 2 "Inference"
  """

  def __init__(self, config, name='alphafold'):
    super().__init__(name=name)
    self.config = config
    self.global_config = config.global_config

  def __call__(
      self,
      batch,
      is_training,
      compute_loss=False,
      ensemble_representations=False,
      return_representations=False):
    """Run the AlphaFold model.

    Arguments:
      batch: Dictionary with inputs to the AlphaFold model.
      is_training: Whether the system is in training or inference mode.
      compute_loss: Whether to compute losses (requires extra features
        to be present in the batch and knowing the true structure).
      ensemble_representations: Whether to use ensembling of representations.
      return_representations: Whether to also return the intermediate
        representations.

    Returns:
      When compute_loss is True:
        a tuple of loss and output of AlphaFoldIteration.
      When compute_loss is False:
        just output of AlphaFoldIteration.

      The output of AlphaFoldIteration is a nested dictionary containing
      predictions from the various heads.
    """

    impl = AlphaFoldIteration(self.config, self.global_config)
    batch_size, num_residues = batch['aatype'].shape

    def get_prev(ret):
      new_prev = {
          'prev_pos': ret['structure_module']['final_atom_positions'],
          'prev_msa_first_row': ret['representations']['msa_first_row'],
          'prev_pair': ret['representations']['pair'],
      }
      return jax.tree_util.tree_map(jax.lax.stop_gradient, new_prev)

    def do_call(prev,
                recycle_idx,
                compute_loss=compute_loss):
      if self.config.resample_msa_in_recycling:
        num_ensemble = batch_size
        def slice_recycle_idx(x):
          start = recycle_idx * num_ensemble
          size = num_ensemble
          return jax.lax.dynamic_slice_in_dim(x, start, size, axis=0)
        ensembled_batch = jax.tree_util.tree_map(slice_recycle_idx, batch)
      else:
        num_ensemble = batch_size
        ensembled_batch = batch

      non_ensembled_batch = jax.tree_util.tree_map(lambda x: x, prev)

      return impl(
          ensembled_batch=ensembled_batch,
          non_ensembled_batch=non_ensembled_batch,
          is_training=is_training,
          compute_loss=compute_loss,
          ensemble_representations=ensemble_representations)

    emb_config = self.config.embeddings_and_evoformer
    # initialize
    prev = batch.pop("prev", None)    
    if prev is None:
      L = num_residues
      prev = {'prev_msa_first_row': jnp.zeros([L,256]),
              'prev_pair':          jnp.zeros([L,L,128]),
              'prev_pos':           jnp.zeros([L,37,3])}
    else:
      for k,v in prev.items():
        # the recycled pair goes to prev_pair_norm alone, whose fused LayerNorm reads f16: upcast, it is 4 bytes a
        # value written and read again every recycle
        if v.dtype == jnp.float16 and not (k == 'prev_pair' and self.global_config.get('use_pallas', False)):
          prev[k] = v.astype(jnp.float32)


    ret = do_call(prev=prev, recycle_idx=0)
    ret["prev"] = get_prev(ret)
    
    if compute_loss:
      ret = ret[0], [ret[1]]
      
    if not return_representations:
      del (ret[0] if compute_loss else ret)['representations']  # pytype: disable=unsupported-operands

    # add confidence metrics
    ret.update(confidence.get_confidence_metrics(
      prediction_result=ret,
      mask=batch["seq_mask"][0],
      rank_by=self.config.rank_by,
      use_jnp=True))

    ret["tol"] = confidence.compute_tol(
      prev["prev_pos"], 
      ret["prev"]["prev_pos"],
      batch["seq_mask"][0], 
      use_jnp=True)

    return ret

class TemplatePairStack(hk.Module):
  """Pair stack for the templates.

  Jumper et al. (2021) Suppl. Alg. 16 "TemplatePairStack"
  """

  def __init__(self, config, global_config, name='template_pair_stack'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, pair_act, pair_mask, is_training, safe_key=None):
    """Builds TemplatePairStack module.

    Arguments:
      pair_act: Pair activations for single template, shape [N_res, N_res, c_t].
      pair_mask: Pair mask, shape [N_res, N_res].
      is_training: Whether the module is in training mode.
      safe_key: Safe key object encapsulating the random number generation key.

    Returns:
      Updated pair_act, shape [N_res, N_res, c_t].
    """

    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())

    gc = self.global_config
    c = self.config

    if not c.num_block:
      return pair_act

    def block(x):
      """One block of the template pair stack."""
      pair_act, safe_key = x

      dropout_wrapper_fn = functools.partial(
          dropout_wrapper, is_training=is_training, global_config=gc)

      safe_key, *sub_keys = safe_key.split(6)
      sub_keys = iter(sub_keys)

      pair_act = dropout_wrapper_fn(
          TriangleAttention(c.triangle_attention_starting_node, gc,
                            name='triangle_attention_starting_node'),
          pair_act,
          pair_mask,
          next(sub_keys))
      pair_act = dropout_wrapper_fn(
          TriangleAttention(c.triangle_attention_ending_node, gc,
                            name='triangle_attention_ending_node'),
          pair_act,
          pair_mask,
          next(sub_keys))
      pair_act = dropout_wrapper_fn(
          TriangleMultiplication(c.triangle_multiplication_outgoing, gc,
                                 name='triangle_multiplication_outgoing'),
          pair_act,
          pair_mask,
          next(sub_keys))
      pair_act = dropout_wrapper_fn(
          TriangleMultiplication(c.triangle_multiplication_incoming, gc,
                                 name='triangle_multiplication_incoming'),
          pair_act,
          pair_mask,
          next(sub_keys))
      pair_act = dropout_wrapper_fn(
          Transition(c.pair_transition, gc, name='pair_transition'),
          pair_act,
          pair_mask,
          next(sub_keys))

      return pair_act, safe_key

    if gc.use_remat:
      block = hk.remat(block)

    res_stack = layer_stack.layer_stack(c.num_block)(block)
    pair_act, safe_key = res_stack((pair_act, safe_key))
    return pair_act


def _linear_params(scope, fan_in, fan_out, dtype, initializer, bias_init=0.):
  """weights and bias as common_modules.Linear(name=scope) creates them."""
  with hk.experimental.name_scope(scope):
    return (hk.get_parameter('weights', (fan_in, fan_out), dtype,
                             common_modules.get_initializer_scale(initializer, (fan_in,))),
            hk.get_parameter('bias', (fan_out,), dtype, hk.initializers.Constant(bias_init)))


def _layer_norm_params(scope, channels):
  """scale and offset as the fused common_modules.LayerNorm(name=scope) creates them."""
  with hk.experimental.name_scope(scope):
    return (hk.get_parameter('scale', (channels,), jnp.float32, hk.initializers.Constant(1.)),
            hk.get_parameter('offset', (channels,), jnp.float32, hk.initializers.Constant(0.)))


class Transition(hk.Module):
  """Transition layer.

  Jumper et al. (2021) Suppl. Alg. 9 "MSATransition"
  Jumper et al. (2021) Suppl. Alg. 15 "PairTransition"
  """

  takes_residual = True

  def __init__(self, config, global_config, name='transition_block'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, act, mask=None, is_training=True, residual=None, normed_act=None, next_ln=None):
    """Builds Transition module.

    Arguments:
      act: A tensor of queries of size [batch_size, N_res, N_channel].
      mask: A tensor denoting the mask of size [batch_size, N_res]. None: the input LayerNorm's (scale, offset), for
        a module before this one to emit (EvoformerIteration).
      is_training: Whether the module is in training mode.
      normed_act: LayerNorm(act) already made (by the MSA column attention's output projection).

    Returns:
      A float32 tensor of size [batch_size, N_res, N_channel].
    """
    _, _, nc = act.shape
    if mask is None:
      return _layer_norm_params('input_layer_norm', nc)

    num_intermediate = int(nc * self.config.num_intermediate_factor)
    mask = jnp.expand_dims(mask, axis=-1)

    fused = fused_ops.transition(self.global_config, act.dtype, nc, num_intermediate)
    if fused is not None:
      # One kernel: the [.., num_intermediate] hidden activation stays on chip.
      ln = _layer_norm_params('input_layer_norm', nc)
      t1 = _linear_params('transition1', nc, num_intermediate, act.dtype, 'relu')
      t2 = _linear_params('transition2', num_intermediate, nc, act.dtype,
                          utils.final_init(self.global_config))
      if normed_act is not None and residual is act:
        split = fused_ops.split_transition(self.global_config, act.dtype, nc, num_intermediate,
                                           act.shape[0] * act.shape[1])
        if split is None:
          from colabfold_kernels import cuda_ops
          return cuda_ops.msa_transition(act.reshape(-1, nc), *ln, *t1, *t2, y=normed_act, eps=1e-5).reshape(act.shape)
        # the first projection a GEMM on the normed rows, the rest one kernel (colabfold_kernels' split_transition)
        x, y, keep = act.reshape(-1, nc), normed_act.reshape(-1, nc), mask.reshape(-1)
        if next_ln is None:
          return split[0](x, y, *t1, *t2, keep, eps=1e-5).reshape(act.shape)
        s_ln, o_ln, dt = next_ln
        out, y = split[1](x, y, *t1, *t2, s_ln, o_ln, keep, eps=1e-5, ln_dtype=dt)
        return out.reshape(act.shape), y.reshape(act.shape)
      if next_ln is not None:
        # (out, LN(out)) with the next module's LayerNorm emitted from the same rows (EvoformerIteration's row chain)
        s_ln, o_ln, dt = next_ln
        emit = fused_ops.transition_ln(self.global_config, act.dtype, nc, num_intermediate, act.shape[0] * act.shape[1])
        assert emit is not None and residual is act
        out, y = emit(act.reshape(-1, nc), *ln, *t1, *t2, s_ln, o_ln, mask.reshape(-1), eps=1e-5, ln_dtype=dt)
        return out.reshape(act.shape), y.reshape(act.shape)
      # the fused kernel skips row blocks the mask leaves out: the padding of the MSA's depth or the pair's length
      if residual is act:
        return fused(act, *ln, *t1, *t2, mask.reshape(-1), add_input=True)
      out = fused(act, *ln, *t1, *t2, mask.reshape(-1))
      return out if residual is None else residual + out

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='input_layer_norm')(
            act)

    transition_module = hk.Sequential([
        common_modules.Linear(
            num_intermediate,
            initializer='relu',
            name='transition1'),
        lambda x: jax.lax.optimization_barrier(jax.nn.relu(x)),
        common_modules.Linear(
            nc,
            initializer=utils.final_init(self.global_config),
            name='transition2')
    ])

    sub = transition_subbatch(self.global_config, act.shape,
                              num_intermediate, act.dtype)
    if sub >= act.shape[0] and not is_training:
      act = transition_module(act)
    else:
      act = mapping.inference_subbatch(
          transition_module,
          sub,
          batched_args=[act],
          nonbatched_args=[],
          low_memory=not is_training)

    return act if residual is None else residual + act


def glorot_uniform():
  return hk.initializers.VarianceScaling(scale=1.0,
                                         mode='fan_avg',
                                         distribution='uniform')


def _hadamard(d):
  """The orthonormal d x d Sylvester Hadamard matrix, d a power of two."""
  h = np.ones((1, 1))
  while h.shape[0] < d:
    h = np.block([[h, h], [h, -h]])
  return h / np.sqrt(d)


class Attention(hk.Module):
  """Multihead attention."""

  def __init__(self, config, global_config, output_dim, name='attention', trim=False):
    super().__init__(name=name)

    self.config = config
    self.global_config = global_config
    self.output_dim = output_dim
    # the packed kernel skips the rows and keys the mask leaves out, whose outputs are masked downstream (the MSA's)
    self.trim = trim

  def packed_kernel(self, act):
    """The packed-projection kernel for self-attention on act, or None."""
    num_head = self.config.num_head
    key_dim = self.config.get('key_dim', int(act.shape[-1])) // num_head
    value_dim = self.config.get('value_dim', int(act.shape[-1])) // num_head
    gc = {**self.global_config, 'trim_padding': True} if self.trim else self.global_config
    return fused_ops.packed_attention(gc, act.dtype, key_dim, value_dim)

  def ln_projection_kernel(self, act):
    """The kernel that layer-norms act and projects q/k/v/gate and the pair bias, or None."""
    key_dim = self.config.get('key_dim', int(act.shape[-1])) // self.config.num_head
    return fused_ops.ln_projection(self.global_config, act.dtype, int(act.shape[-1]),
                                   self.config.num_head * key_dim)

  def packed(self, act, mask, nonbatched_bias=None, column=False, query_ln=None, bias_w=None, residual=None, fp8=False,
             keep=None, next_ln=None, kmask=None, bias_ready=False):
    """Self-attention over the rows of act [X, Y, a], or its columns when column.

    One GEMM projects q/k/v/gate, which the kernel reads in place: no transposes.
    mask is [X, Y]; nonbatched_bias [h, S, S] for the attended axis S.
    query_ln (scale, offset) layer-norms the raw act inside the projection, which also gives the bias from bias_w [a, h]
    when given.
    residual [X, Y, output_dim] is added to the output. fp8 lets k and v go e4m3 where global_config.fp8 asks.
    keep [X * Y]: the projections skip row blocks it leaves out; the q/k/v projection does not even write those outside
    what the trimmed attention reads.
    bias_ready: nonbatched_bias comes as the attention kernel reads it (fused_ops.attention_bias_stride).
    """
    X, Y, a = act.shape
    num_head = self.config.num_head
    key_dim = self.config.get('key_dim', a) // num_head
    value_dim = self.config.get('value_dim', a) // num_head
    w = [hk.get_parameter(n, shape=(a, num_head, d), dtype=act.dtype, init=glorot_uniform())
         for n, d in (('query_w', key_dim), ('key_w', key_dim), ('value_w', value_dim))]
    gate_bias = None
    if self.config.gating:
      w.append(hk.get_parameter('gating_w', shape=(a, num_head, value_dim), dtype=act.dtype,
                                init=hk.initializers.Constant(0.0)))
      gate_bias = hk.get_parameter('gating_b', shape=(num_head, value_dim), dtype=act.dtype,
                                   init=hk.initializers.Constant(1.0))
    slot_w = w
    w = jnp.stack(w, axis=1)
    # one position attended (a single-sequence MSA's columns): the softmax over one key is 1, so the output is v, gated;
    # only the v and gate slots are projected and no attention kernel runs
    single = (X if column else Y) == 1 and key_dim == value_dim
    if single:
      w, slot_w, bias_w, fp8 = w[:, 2:], slot_w[2:], None, False
    p8 = None
    # the A100's triangle attention (CckTriAttnIn, LocalFold's kernel): the projection writes the bias as CckAttention
    # reads it, f16 in the log2 domain and already transposed for columns
    cuda_proj = False
    fp8_on = fp8 and self.global_config.get('fp8', False)
    if query_ln is not None and bias_w is not None and gate_bias is not None and keep is None and not single:
      from colabfold_kernels import cuda_attn, cuda_ops
      cuda_proj = (fused_ops.half_attention(self.global_config) and not self.global_config.get('fp8', False)
                   and X == Y and key_dim == value_dim
                   and cuda_ops.tri_attn_in_supported(a, num_head, key_dim, X, act.dtype)
                   and cuda_ops.tri_attn_in_available() and cuda_attn.available())
    # column attention over a square pair as row attention over a projection written transposed (the keys contiguous;
    # colabfold_kernels' transposed_slab): the projection reads the pair's transpose, the output projection updates it
    tslab = None
    if (column and X == Y and query_ln is not None and bias_w is not None and gate_bias is not None and keep is None
        and not single and not cuda_proj and residual is not None and next_ln is None and not fp8_on
        and self.ln_projection_kernel(act) is not None
        and fused_ops.output_projection(self.global_config, act.dtype, num_head * value_dim, self.output_dim) is not None):
      tslab = fused_ops.transposed_columns(self.global_config, act.dtype, X)
    row0 = jnp.zeros((1,), jnp.int32)
    # and the projection in colabfold_kernels' seq_minor layout [X, G, H, Y, D] - a head's keys contiguous along the
    # attended axis - where the kernels package says the attention reads it faster (rows, or columns transposed)
    seq_minor = (query_ln is not None and bias_w is not None and gate_bias is not None and keep is None and not single
                 and not cuda_proj and not fp8_on and X == Y and key_dim == value_dim and (tslab is not None or not column)
                 and self.ln_projection_kernel(act) is not None and self.packed_kernel(act) is not None
                 and fused_ops.seq_minor_layout(self.global_config, act.dtype, Y))
    # a single position of a few rows (a single sequence's MSA columns): the value projection and its gate in one
    # kernel over the weights' columns (colabfold_kernels' small.ln_linear), where a GEMM and a gating pass ran
    gated = (single and query_ln is None and gate_bias is not None and slot_w is not None
             and fused_ops.gated_values(self.global_config, act.dtype, X * Y, a, num_head * value_dim))
    if gated:
      flat = lambda t: layered.map(lambda u: u.reshape(u.shape[:-2] + (-1,)), t)
      p = None
      out = gated(act.reshape(-1, a), None, None, flat(slot_w[0]), None, flat(slot_w[1]), flat(gate_bias),
                  out_dtype=act.dtype).reshape(X, Y, num_head, value_dim)
    elif query_ln is None:
      p = jnp.dot(act.reshape(-1, a), w.reshape(a, -1))
    elif cuda_proj:
      p, nonbatched_bias = cuda_ops.tri_attn_in(act, *query_ln, w, bias_w, eps=1e-5, column=column)
    else:
      # the projection writes the slots the attention kernel reads in e4m3, with their scales
      f8 = fp8 and fused_ops.fp8_attention_slots(self.global_config, act.dtype, key_dim, X if column else Y)
      f8_slots, f8_scales = f8 or ((), None)
      if 1 in f8_slots and key_dim & (key_dim - 1) == 0:
        # q and k rotated by one Hadamard per head: the logits are as before, the outliers e4m3 rounds spread out
        rot = jnp.einsum('asht,tu->ashu', w[:, :2].astype(jnp.float32), _hadamard(key_dim)).astype(w.dtype)
        w, slot_w = jnp.concatenate([rot, w[:, 2:]], axis=1), None
      stride = (bias_w is not None and not f8 and not single and not (column and tslab is None)
                and fused_ops.attention_bias_stride(self.global_config, act.dtype, Y, X, key_dim, seq_minor,
                                                    num_head * key_dim))
      # the slots' weights [slots, a, heads * key_dim]; in a layer stack stacked once for every layer, where the
      # kernel reads its layer's (colabfold_kernels.layered)
      packed_w = (jnp.moveaxis(w, 1, 0).reshape(-1, a, num_head * key_dim) if slot_w is None else
                  layered.map(lambda *ws: jnp.stack(ws).reshape(-1, a, num_head * key_dim), *slot_w))
      out = self.ln_projection_kernel(act)(act.reshape(-1, a), *query_ln, packed_w, bias_w,
                                           *([None, row0] if tslab is not None else [] if keep is None
                                             else [_region_keep(mask) if self.trim else keep]),
                                           f8_slots=f8_slots, f8_scales=f8_scales,
                                           **({} if tslab is None else {'slab': tslab}),
                                           **({'seq_minor': (Y, num_head)} if seq_minor else {}),
                                           **({'bias_rows': (Y, stride)} if stride else {}))
      p, b = out[:2]
      p8 = out[2].reshape(X, Y, 2, num_head, key_dim) if f8 else None
      if stride:  # the bias as the attention kernel reads it: no pass over it there
        nonbatched_bias, bias_ready = b.reshape(-1, X, stride), True
      elif bias_w is not None:
        nonbatched_bias = b.reshape(-1, X, Y)
        if column and tslab is None:  # (transposed, the bias is the column's already)
          nonbatched_bias = jnp.swapaxes(nonbatched_bias, 1, 2)
    if gated:
      pass
    elif single:
      p = p.reshape(X * Y, -1, num_head, value_dim)
      out = p[:, 0].astype(jnp.float32)
      if gate_bias is not None:
        out = out * jax.nn.sigmoid(p[:, 1].astype(jnp.float32) + gate_bias.astype(jnp.float32))
      out = out.astype(act.dtype).reshape(X, Y, num_head, value_dim)
    else:
      p = p.reshape(X, -1, num_head, Y, key_dim) if seq_minor else p.reshape(X, Y, -1, num_head, key_dim)
      if kmask is not None:
        pass  # made outside the layer scan (_msa_kmasks): (bool, the attended axis last; key_lead)
      elif isinstance(mask, tuple) or mask.dtype == jnp.bool_:
        kmask = mask  # ready: the attended axis last, with key_lead (_pair_kmasks)
      else:
        kmask = utils.mask_to_bias(mask.T if column else mask, act.dtype) > -1e3
      s = (kmask[0] if isinstance(kmask, tuple) else kmask).shape[1]
      # no bias: the Pallas kernels skip it, the sm_70/75 kernels read zeros
      if nonbatched_bias is None and fused_ops._legacy_cc(self.global_config) is not None:
        nonbatched_bias = jnp.zeros((num_head, s, s), act.dtype)
      if cuda_proj:
        out = cuda_attn.attention(p, nonbatched_bias, kmask, gate_bias, sm_scale=key_dim**(-0.5), column=column,
                                  out_dtype=act.dtype, bias_log2=True,
                                  trim=self.trim or self.global_config.get('trim_padding', False))
      else:
        out = self.packed_kernel(act)(p, nonbatched_bias, kmask, gate_bias, *([] if p8 is None else [p8]),
                                      sm_scale=key_dim**(-0.5), column=column and tslab is None,
                                      **({'seq_minor': True} if seq_minor else {}),
                                      **({'bias_ready': True} if bias_ready else {}))
    o_init = hk.initializers.Constant(0.0) if self.global_config.zero_init else glorot_uniform()
    o_weights = hk.get_parameter('output_w', shape=(num_head, value_dim, self.output_dim),
                                 dtype=act.dtype, init=o_init)
    o_bias = hk.get_parameter('output_b', shape=(self.output_dim,), dtype=act.dtype,
                              init=hk.initializers.Constant(0.0))
    out = out.reshape(X * Y, -1)
    o_weights = layered.map(lambda t: t.reshape(-1, self.output_dim), o_weights)
    if next_ln is not None:
      # (out, LN(out)) with the next module's LayerNorm emitted from the same rows; (out, None) where no kernel does
      proj_ln = fused_ops.output_projection_ln(self.global_config, act.dtype, num_head * value_dim, self.output_dim)
      if proj_ln is not None and residual is not None:
        s_ln, o_ln, dt = next_ln
        m_out, y = proj_ln(out, o_weights, o_bias, residual.reshape(X * Y, -1), s_ln, o_ln,
                           *([] if keep is None else [keep]), eps=1e-5, ln_dtype=dt)
        return m_out.reshape(X, Y, self.output_dim), y.reshape(X, Y, self.output_dim)
    wrap = (lambda r: (r, None)) if next_ln is not None else (lambda r: r)
    proj = fused_ops.output_projection(self.global_config, act.dtype, num_head * value_dim, self.output_dim)
    if tslab is not None:
      return wrap(proj(out, o_weights, o_bias, residual.reshape(X * Y, -1), None, row0,
                       slab=tslab).reshape(X, Y, self.output_dim))
    if proj is not None:
      res = [] if residual is None else [residual.reshape(X * Y, -1)]
      if keep is not None:
        res = (res or [None]) + [keep]
      return wrap(proj(out, o_weights, o_bias, *res).reshape(X, Y, self.output_dim))
    out = (jnp.dot(out, o_weights) + o_bias).reshape(X, Y, self.output_dim)
    return wrap(out if residual is None else residual + out)

  def __call__(self, q_data, m_data, bias, nonbatched_bias=None):
    """Builds Attention module.

    Arguments:
      q_data: A tensor of queries, shape [batch_size, N_queries, q_channels].
      m_data: A tensor of memories from which the keys and values are
        projected, shape [batch_size, N_keys, m_channels].
      bias: A bias for the attention, shape [batch_size, N_queries, N_keys].
      nonbatched_bias: Shared bias, shape [N_queries, N_keys].

    Returns:
      A float32 tensor of shape [batch_size, N_queries, output_dim].
    """
    # Sensible default for when the config keys are missing
    key_dim = self.config.get('key_dim', int(q_data.shape[-1]))
    value_dim = self.config.get('value_dim', int(m_data.shape[-1]))
    num_head = self.config.num_head
    assert key_dim % num_head == 0
    assert value_dim % num_head == 0
    key_dim = key_dim // num_head
    value_dim = value_dim // num_head

    q_weights = hk.get_parameter(
        'query_w', shape=(q_data.shape[-1], num_head, key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    k_weights = hk.get_parameter(
        'key_w', shape=(m_data.shape[-1], num_head, key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    v_weights = hk.get_parameter(
        'value_w', shape=(m_data.shape[-1], num_head, value_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())

    # Pallas/Triton flash-attention kernel replaces score+softmax+value
    # without materializing the [N_q, N_k] matrix
    pallas_attention = fused_ops.attention(
        self.global_config, q_data.dtype, key_dim, value_dim)
    if pallas_attention is not None:
      q = jnp.einsum('bqa,ahc->bhqc', q_data, q_weights)
      k = jnp.einsum('bka,ahc->bhkc', m_data, k_weights)
      v = jnp.einsum('bka,ahc->bhkc', m_data, v_weights)
      weighted_avg = pallas_attention(
          q, k, v, bias, nonbatched_bias, scale=key_dim**(-0.5))  # [b, h, q, c]

      if self.config.gating:
        gating_weights = hk.get_parameter(
            'gating_w',
            shape=(q_data.shape[-1], num_head, value_dim),
            dtype=q_data.dtype,
            init=hk.initializers.Constant(0.0))
        gating_bias = hk.get_parameter(
            'gating_b',
            shape=(num_head, value_dim),
            dtype=q_data.dtype,
            init=hk.initializers.Constant(1.0))
        gate_values = jnp.einsum('bqc,chv->bhqv', q_data,
                                 gating_weights) + gating_bias[:, None, :]
        weighted_avg = weighted_avg * jax.nn.sigmoid(gate_values)

      if self.global_config.zero_init:
        o_init = hk.initializers.Constant(0.0)
      else:
        o_init = glorot_uniform()
      o_weights = hk.get_parameter(
          'output_w', shape=(num_head, value_dim, self.output_dim),
          dtype=q_data.dtype,
          init=o_init)
      o_bias = hk.get_parameter(
          'output_b', shape=(self.output_dim,),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(0.0))
      return jnp.einsum('bhqc,hco->bqo', weighted_avg, o_weights) + o_bias

    q = jnp.einsum('bqa,ahc->bqhc', q_data, q_weights)
    k = jnp.einsum('bka,ahc->bkhc', m_data, k_weights)
    v = jnp.einsum('bka,ahc->bkhc', m_data, v_weights)

    q = q * key_dim**(-0.5)
    logits = jnp.einsum('bqhc,bkhc->bhqk', q, k) + bias
    if nonbatched_bias is not None:
      logits += jnp.expand_dims(nonbatched_bias, axis=0)
    # fix NaN's in jax >= 0.4, different fix than in AF2
    _clip = utils.logit_clip(logits.dtype)
    logits = jnp.clip(logits, -_clip, _clip)
    weights = jax.nn.softmax(logits)
    weighted_avg = jnp.einsum('bhqk,bkhc->bqhc', weights, v)

    if self.global_config.zero_init:
      init = hk.initializers.Constant(0.0)
    else:
      init = glorot_uniform()

    if self.config.gating:
      gating_weights = hk.get_parameter(
          'gating_w',
          shape=(q_data.shape[-1], num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(0.0))
      gating_bias = hk.get_parameter(
          'gating_b',
          shape=(num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(1.0))

      gate_values = jnp.einsum('bqc, chv->bqhv', q_data,
                               gating_weights) + gating_bias

      gate_values = jax.nn.sigmoid(gate_values)

      weighted_avg *= gate_values

    o_weights = hk.get_parameter(
        'output_w', shape=(num_head, value_dim, self.output_dim),
        dtype=q_data.dtype,
        init=init)
    o_bias = hk.get_parameter(
        'output_b', shape=(self.output_dim,),
        dtype=q_data.dtype,
        init=hk.initializers.Constant(0.0))

    output = jnp.einsum('bqhc,hco->bqo', weighted_avg, o_weights) + o_bias

    return output


class GlobalAttention(hk.Module):
  """Global attention.

  Jumper et al. (2021) Suppl. Alg. 19 "MSAColumnGlobalAttention" lines 2-7
  """

  def __init__(self, config, global_config, output_dim, name='attention'):
    super().__init__(name=name)

    self.config = config
    self.global_config = global_config
    self.output_dim = output_dim

  def __call__(self, q_data, m_data, q_mask):
    """Builds GlobalAttention module.

    Arguments:
      q_data: A tensor of queries with size [batch_size, N_queries,
        q_channels]
      m_data: A tensor of memories from which the keys and values
        projected. Size [batch_size, N_keys, m_channels]
      q_mask: A binary mask for q_data with zeros in the padded sequence
        elements and ones otherwise. Size [batch_size, N_queries, q_channels]
        (or broadcastable to this shape).

    Returns:
      A float32 tensor of size [batch_size, N_queries, output_dim].
    """
    # Sensible default for when the config keys are missing
    key_dim = self.config.get('key_dim', int(q_data.shape[-1]))
    value_dim = self.config.get('value_dim', int(m_data.shape[-1]))
    num_head = self.config.num_head
    assert key_dim % num_head == 0
    assert value_dim % num_head == 0
    key_dim = key_dim // num_head
    value_dim = value_dim // num_head

    q_weights = hk.get_parameter(
        'query_w', shape=(q_data.shape[-1], num_head, key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    k_weights = hk.get_parameter(
        'key_w', shape=(m_data.shape[-1], key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    v_weights = hk.get_parameter(
        'value_w', shape=(m_data.shape[-1], value_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())

    v = jnp.einsum('bka,ac->bkc', m_data, v_weights)

    q_avg = utils.mask_mean(q_mask, q_data, axis=1)

    q = jnp.einsum('ba,ahc->bhc', q_avg, q_weights) * key_dim**(-0.5)
    k = jnp.einsum('bka,ac->bkc', m_data, k_weights)
    bias = utils.mask_to_bias(q_mask[:, None, :, 0], q_data.dtype)
    logits = jnp.einsum('bhc,bkc->bhk', q, k) + bias
    # fix NaN's in jax >= 0.4, different fix than in AF2
    _clip = utils.logit_clip(logits.dtype)
    logits = jnp.clip(logits, -_clip, _clip)
    weights = jax.nn.softmax(logits)
    weighted_avg = jnp.einsum('bhk,bkc->bhc', weights, v)

    if self.global_config.zero_init:
      init = hk.initializers.Constant(0.0)
    else:
      init = glorot_uniform()

    o_weights = hk.get_parameter(
        'output_w', shape=(num_head, value_dim, self.output_dim),
        dtype=q_data.dtype,
        init=init)
    o_bias = hk.get_parameter(
        'output_b', shape=(self.output_dim,),
        dtype=q_data.dtype,
        init=hk.initializers.Constant(0.0))

    if self.config.gating:
      gating_weights = hk.get_parameter(
          'gating_w',
          shape=(q_data.shape[-1], num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(0.0))
      gating_bias = hk.get_parameter(
          'gating_b',
          shape=(num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(1.0))

      gate_values = jnp.einsum('bqc, chv->bqhv', q_data, gating_weights)
      gate_values = jax.nn.sigmoid(gate_values + gating_bias)
      weighted_avg = weighted_avg[:, None] * gate_values
      output = jnp.einsum('bqhc,hco->bqo', weighted_avg, o_weights) + o_bias
    else:
      output = jnp.einsum('bhc,hco->bo', weighted_avg, o_weights) + o_bias
      output = output[:, None]
    return output


class MSARowAttentionWithPairBias(hk.Module):
  """MSA per-row attention biased by the pair representation.

  Jumper et al. (2021) Suppl. Alg. 7 "MSARowAttentionWithPairBias"
  """

  takes_residual = True

  def __init__(self, config, global_config,
               name='msa_row_attention_with_pair_bias'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               msa_act,
               msa_mask,
               pair_act,
               is_training=False,
               residual=None,
               next_ln=None,
               kmask=None,
               keep=None,
               normed_act=None):
    """Builds MSARowAttentionWithPairBias module.

    msa_mask None: the query LayerNorm's (scale, offset), for the module before it to emit; normed_act: that
    LayerNorm(msa_act), already made.

    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.
      pair_act: [N_res, N_res, c_z] pair representation.
      is_training: Whether the module is in training mode.

    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m].
    """
    c = self.config
    if msa_mask is None:
      return _layer_norm_params('query_norm', msa_act.shape[-1])

    assert len(msa_act.shape) == 3
    assert len(msa_mask.shape) == 2
    assert c.orientation == 'per_row'

    bias = utils.mask_to_bias(msa_mask, msa_act.dtype)[:, None, None, :]
    assert len(bias.shape) == 4

    attn_mod = Attention(
        c, self.global_config, msa_act.shape[-1], trim=True)
    packed = attn_mod.packed_kernel(msa_act) is not None
    query_ln = None
    if normed_act is not None:
      assert packed  # (the row chain: the projection is a plain GEMM of the LayerNorm made before)
    elif packed and attn_mod.ln_projection_kernel(msa_act) is not None:
      # the query LayerNorm runs inside the kernel that projects q/k/v/gate
      query_ln = _layer_norm_params('query_norm', msa_act.shape[-1])
    else:
      msa_act = common_modules.LayerNorm(
          axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
              msa_act)

    init_factor = 1. / jnp.sqrt(int(pair_act.shape[-1]))
    weights = hk.get_parameter(
        'feat_2d_weights',
        shape=(pair_act.shape[-1], c.num_head),
        dtype=msa_act.dtype,
        init=hk.initializers.RandomNormal(stddev=init_factor))
    n, cz = pair_act.shape[0], pair_act.shape[-1]
    feat_2d = fused_ops.ln_projection(self.global_config, pair_act.dtype, cz)
    if feat_2d is not None:
      # the pair LayerNorm and the bias projection in one pass, the normed pair is never written; with the trimmed
      # attention only the live residues' block of it
      ln = _layer_norm_params('feat_2d_norm', cz)
      if not packed:
        keep = []
      elif keep is not None:
        keep = [keep]  # made outside the layer scan (_msa_masks)
      else:
        live = _inside(jnp.any(msa_mask > 0, axis=0))
        keep = [jnp.where(live[:, None] & live[None, :], 1, -1).astype(pair_act.dtype).reshape(-1)]
      # ...and written as the attention kernel reads it, where that saves the kernel's pass over it
      stride = packed and fused_ops.attention_bias_stride(self.global_config, pair_act.dtype, n, msa_act.shape[0],
                                                           c.get('key_dim', msa_act.shape[-1]) // c.num_head,
                                                           width=c.get('key_dim', msa_act.shape[-1]))
      nonbatched_bias = feat_2d(pair_act.reshape(-1, cz), *ln, None, weights, *keep,
                                **({'bias_rows': (n, stride)} if stride else {}))[1].reshape(-1, n, stride or n)
    else:
      pair_act = common_modules.LayerNorm(
          axis=[-1],
          create_scale=True,
          create_offset=True,
          name='feat_2d_norm')(
              pair_act)
      nonbatched_bias = jnp.einsum('qkc,ch->hqk', pair_act, weights)

    if packed:
      return attn_mod.packed(msa_act if normed_act is None else normed_act, msa_mask, nonbatched_bias,
                             query_ln=query_ln, residual=residual, keep=msa_mask.reshape(-1), next_ln=next_ln,
                             kmask=kmask, bias_ready=bool(feat_2d is not None and stride))
    if attention_fused(self.global_config, c, msa_act):
      # Pallas flash attention doesn't materialize the [N,N] matrix
      # memory-saving subbatch chunking is unneeded
      msa_act = attn_mod(msa_act, msa_act, bias, nonbatched_bias)
    else:
      msa_act = mapping.inference_subbatch(
          attn_mod,
          self.global_config.subbatch_size,
          batched_args=[msa_act, msa_act, bias],
          nonbatched_args=[nonbatched_bias],
          low_memory=not is_training)

    return msa_act if residual is None else residual + msa_act


class MSAColumnAttention(hk.Module):
  """MSA per-column attention.

  Jumper et al. (2021) Suppl. Alg. 8 "MSAColumnAttention"
  """

  takes_residual = True

  def __init__(self, config, global_config, name='msa_column_attention'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               msa_act,
               msa_mask=None,
               is_training=False,
               residual=None,
               normed_act=None,
               next_ln=None,
               kmask=None):
    """Builds MSAColumnAttention module.

    msa_mask None: the query LayerNorm's (scale, offset), for the row attention before it to emit; normed_act: that
    LayerNorm(msa_act); next_ln (scale, offset, dtype): the transition's, emitted with the output (then a pair).

    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.
      is_training: Whether the module is in training mode.

    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m]
    """
    c = self.config
    if msa_mask is None:
      return _layer_norm_params('query_norm', msa_act.shape[-1])

    assert len(msa_act.shape) == 3
    assert len(msa_mask.shape) == 2
    assert c.orientation == 'per_column'

    attn_mod = Attention(c, self.global_config, msa_act.shape[-1], trim=True)
    if normed_act is not None:
      # the LayerNorm the row attention's output projection emitted: the projection is a plain GEMM of it
      return attn_mod.packed(normed_act, msa_mask, column=True, residual=residual, keep=msa_mask.reshape(-1), kmask=kmask,
                             next_ln=next_ln)
    # The packed kernel attends down the columns in place, so it needs no transposed copies.
    packed = attn_mod.packed_kernel(msa_act) is not None
    if not packed:
      msa_act = jnp.swapaxes(msa_act, -2, -3)
      msa_mask = jnp.swapaxes(msa_mask, -1, -2)

    bias = utils.mask_to_bias(msa_mask, msa_act.dtype)[:, None, None, :]
    assert len(bias.shape) == 4

    if packed and attn_mod.ln_projection_kernel(msa_act) is not None:
      # the query LayerNorm runs inside the kernel that projects q/k/v/gate
      ln = _layer_norm_params('query_norm', msa_act.shape[-1])
      return attn_mod.packed(msa_act, msa_mask, column=True, query_ln=ln, residual=residual, keep=msa_mask.reshape(-1), kmask=kmask,
                             next_ln=next_ln)

    msa_act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
            msa_act)

    if packed:
      return attn_mod.packed(msa_act, msa_mask, column=True, residual=residual, keep=msa_mask.reshape(-1), kmask=kmask)
    if attention_fused(self.global_config, c, msa_act):
      msa_act = attn_mod(msa_act, msa_act, bias)
    else:
      msa_act = mapping.inference_subbatch(
          attn_mod,
          self.global_config.subbatch_size,
          batched_args=[msa_act, msa_act, bias],
          nonbatched_args=[],
          low_memory=not is_training)

    msa_act = jnp.swapaxes(msa_act, -2, -3)

    return msa_act if residual is None else residual + msa_act


class MSAColumnGlobalAttention(hk.Module):
  """MSA per-column global attention.

  Jumper et al. (2021) Suppl. Alg. 19 "MSAColumnGlobalAttention"
  """

  def __init__(self, config, global_config, name='msa_column_global_attention'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               msa_act,
               msa_mask,
               is_training=False):
    """Builds MSAColumnGlobalAttention module.

    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.
      is_training: Whether the module is in training mode.

    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m].
    """
    c = self.config

    assert len(msa_act.shape) == 3
    assert len(msa_mask.shape) == 2
    assert c.orientation == 'per_column'

    msa_act = jnp.swapaxes(msa_act, -2, -3)
    msa_mask = jnp.swapaxes(msa_mask, -1, -2)

    bias = utils.mask_to_bias(msa_mask, msa_act.dtype)[:, None, None, :]
    assert len(bias.shape) == 4

    msa_act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
            msa_act)

    attn_mod = GlobalAttention(
        c, self.global_config, msa_act.shape[-1],
        name='attention')
    # [N_seq, N_res, 1]
    msa_mask = jnp.expand_dims(msa_mask, axis=-1)
    # chunks to the transition's budget (gate, output and their f32 temporaries), not 4 columns: 60k launches a fold
    sub = transition_subbatch(self.global_config, msa_act.shape, 4 * msa_act.shape[-1], msa_act.dtype)
    if sub >= msa_act.shape[0] and not is_training:
      msa_act = attn_mod(msa_act, msa_act, msa_mask)
    else:
      msa_act = mapping.inference_subbatch(
          attn_mod,
          sub,
          batched_args=[msa_act, msa_act, msa_mask],
          nonbatched_args=[],
          low_memory=not is_training)

    msa_act = jnp.swapaxes(msa_act, -2, -3)

    return msa_act


def _pair_kmasks(mask_2d):
  """TriangleAttention's key masks, both orientations, as Attention.packed takes them ready (bool, the attended axis
  last): every row shares the key mask, one row's broadcast. Built once outside the layer scan, where in each block
  they were a reduction and a broadcast per attention."""
  from colabfold_kernels.packed_attn import key_lead
  row = jnp.broadcast_to(mask_2d.max(axis=0, keepdims=True), mask_2d.shape) > 0
  col = (jnp.broadcast_to(mask_2d.max(axis=1, keepdims=True), mask_2d.shape) > 0).T
  # each with its keys before the first masked one (packed_attention's unmasked prefix), also made here once
  return (row, key_lead(row)), (col, key_lead(col))


def _msa_kmasks(msa_mask):
  """The MSA attentions' key masks, rows' and columns', as Attention.packed takes them (bool, the attended axis last,
  with key_lead): built once outside the layer scan, where in each block they were a conversion, a comparison and a
  reduction per attention."""
  from colabfold_kernels.packed_attn import key_lead, key_limits
  row = msa_mask > 0
  col = row.T
  # with key_limits too: what a trimmed attention reads
  return (row, key_lead(row), key_limits(row)), (col, key_lead(col), key_limits(col))


def _msa_masks(msa_mask, dtype):
  """What an Evoformer block derives from the MSA mask alone, made once outside the layer scan (each was a kernel or
  two a block): the attentions' key masks (_msa_kmasks), the pair-bias projection's keep for the trimmed row attention
  (below zero outside the live residues' block), and the outer product mean's mask norm."""
  live = _inside(jnp.any(msa_mask > 0, axis=0))
  m = msa_mask[..., None]
  return {'msa_kmask': _msa_kmasks(msa_mask),
          'msa_keep': jnp.where(live[:, None] & live[None, :], 1, -1).astype(dtype).reshape(-1),
          'opm_norm': utils.wide_einsum('abc,adc->bdc', m, m)}


class TriangleAttention(hk.Module):
  """Triangle Attention.

  Jumper et al. (2021) Suppl. Alg. 13 "TriangleAttentionStartingNode"
  Jumper et al. (2021) Suppl. Alg. 14 "TriangleAttentionEndingNode"
  """

  takes_residual = True

  def __init__(self, config, global_config, name='triangle_attention', kmask=None):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config
    # kmask: this orientation's key mask from _pair_kmasks, built outside the layer scan
    self.kmask = kmask

  def __call__(self, pair_act, pair_mask, is_training=False, residual=None):
    """Builds TriangleAttention module.

    Arguments:
      pair_act: [N_res, N_res, c_z] pair activations tensor
      pair_mask: [N_res, N_res] mask of non-padded regions in the tensor.
      is_training: Whether the module is in training mode.

    Returns:
      Update to pair_act, shape [N_res, N_res, c_z].
    """
    c = self.config

    assert len(pair_act.shape) == 3
    assert len(pair_mask.shape) == 2
    assert c.orientation in ['per_row', 'per_column']

    # trim: the packed kernel skips the padded length, whose rows are masked downstream; only for a bucketed length,
    # as it costs ~10% where the padding is a few rows
    attn_mod = Attention(c, self.global_config, pair_act.shape[-1],
                         trim=self.global_config.get('length_buckets', False))
    # The packed kernel attends along either axis in place, so it needs no transposed copies.
    packed = attn_mod.packed_kernel(pair_act) is not None
    column = c.orientation == 'per_column'
    if column and not packed:
      pair_act = jnp.swapaxes(pair_act, -2, -3)
      pair_mask = jnp.swapaxes(pair_mask, -1, -2)

    bias = utils.mask_to_bias(pair_mask, pair_act.dtype)[:, None, None, :]
    assert len(bias.shape) == 4

    init_factor = 1. / jnp.sqrt(int(pair_act.shape[-1]))
    weights = hk.get_parameter(
        'feat_2d_weights',
        shape=(pair_act.shape[-1], c.num_head),
        dtype=pair_act.dtype,
        init=hk.initializers.RandomNormal(stddev=init_factor))

    if packed and attn_mod.ln_projection_kernel(pair_act) is not None:
      # the query LayerNorm runs inside the kernel that projects q/k/v/gate and the bias
      ln = _layer_norm_params('query_norm', pair_act.shape[-1])
      # without trim every row shares the key mask: one row's mask broadcast; trim reads the padded rows as empty
      km = (pair_mask if attn_mod.trim else self.kmask if self.kmask is not None
            else jnp.broadcast_to(pair_mask.max(axis=1 if column else 0, keepdims=True), pair_mask.shape))
      # keep, like trim, only for a bucketed length: a few padded rows skip no block, and the branch costs every one
      return attn_mod.packed(pair_act, km, column=column, query_ln=ln, bias_w=weights, residual=residual,
                             fp8=True, keep=pair_mask.reshape(-1) if attn_mod.trim else None)

    pair_act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
            pair_act)
    nonbatched_bias = jnp.einsum('kqc,ch->hqk' if column and packed else 'qkc,ch->hqk', pair_act, weights)

    if packed:
      return attn_mod.packed(pair_act, pair_mask, nonbatched_bias, column=column, residual=residual,
                             keep=pair_mask.reshape(-1) if attn_mod.trim else None)
    if attention_fused(self.global_config, c, pair_act):
      pair_act = attn_mod(pair_act, pair_act, bias, nonbatched_bias)
    else:
      pair_act = mapping.inference_subbatch(
          attn_mod,
          self.global_config.subbatch_size,
          batched_args=[pair_act, pair_act, bias],
          nonbatched_args=[nonbatched_bias],
          low_memory=not is_training)

    if column:
      pair_act = jnp.swapaxes(pair_act, -2, -3)

    return pair_act if residual is None else residual + pair_act


class MaskedMsaHead(hk.Module):
  """Head to predict MSA at the masked locations.

  The MaskedMsaHead employs a BERT-style objective to reconstruct a masked
  version of the full MSA, based on a linear projection of
  the MSA representation.
  Jumper et al. (2021) Suppl. Sec. 1.9.9 "Masked MSA prediction"
  """

  def __init__(self, config, global_config, name='masked_msa_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

    if global_config.multimer_mode:
      self.num_output = len(residue_constants.restypes_with_x_and_gap)
    else:
      self.num_output = config.num_output

  def __call__(self, representations, batch, is_training):
    """Builds MaskedMsaHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'msa': MSA representation, shape [N_seq, N_res, c_m].
      batch: Batch, unused.
      is_training: Whether the module is in training mode.

    Returns:
      Dictionary containing:
        * 'logits': logits of shape [N_seq, N_res, N_aatype] with
            (unnormalized) log probabilies of predicted aatype at position.
    """
    del batch
    logits = common_modules.Linear(
        self.num_output,
        initializer=utils.final_init(self.global_config),
        name='logits')(
            representations['msa'])
    return dict(logits=logits)

  def loss(self, value, batch):
    errors = softmax_cross_entropy(
        labels=jax.nn.one_hot(batch['true_msa'], num_classes=self.num_output),
        logits=value['logits'])
    loss = (jnp.sum(errors * batch['bert_mask'], axis=(-2, -1)) /
            (1e-8 + jnp.sum(batch['bert_mask'], axis=(-2, -1))))
    return {'loss': loss}


class PredictedLDDTHead(hk.Module):
  """Head to predict the per-residue LDDT to be used as a confidence measure.

  Jumper et al. (2021) Suppl. Sec. 1.9.6 "Model confidence prediction (pLDDT)"
  Jumper et al. (2021) Suppl. Alg. 29 "predictPerResidueLDDT_Ca"
  """

  def __init__(self, config, global_config, name='predicted_lddt_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch, is_training):
    """Builds PredictedLDDTHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'structure_module': Single representation from the structure module,
             shape [N_res, c_s].
      batch: Batch, unused.
      is_training: Whether the module is in training mode.

    Returns:
      Dictionary containing :
        * 'logits': logits of shape [N_res, N_bins] with
            (unnormalized) log probabilies of binned predicted lDDT.
    """
    act = representations['structure_module']

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='input_layer_norm')(act)

    act = common_modules.Linear(
        self.config.num_channels,
        initializer='relu',
        name='act_0')(act)
    act = jax.nn.relu(act)

    act = common_modules.Linear(
        self.config.num_channels,
        initializer='relu',
        name='act_1')(act)
    act = jax.nn.relu(act)

    logits = common_modules.Linear(
        self.config.num_bins,
        initializer=utils.final_init(self.global_config),
        name='logits')(act)
    # Shape (batch_size, num_res, num_bins)
    return dict(logits=logits)

  def loss(self, value, batch):
    # Shape (num_res, 37, 3)
    pred_all_atom_pos = value['structure_module']['final_atom_positions']
    # Shape (num_res, 37, 3)
    true_all_atom_pos = batch['all_atom_positions']
    # Shape (num_res, 37)
    all_atom_mask = batch['all_atom_mask']

    # Shape (num_res,)
    lddt_ca = lddt.lddt(
        # Shape (batch_size, num_res, 3)
        predicted_points=pred_all_atom_pos[None, :, 1, :],
        # Shape (batch_size, num_res, 3)
        true_points=true_all_atom_pos[None, :, 1, :],
        # Shape (batch_size, num_res, 1)
        true_points_mask=all_atom_mask[None, :, 1:2].astype(jnp.float32),
        cutoff=15.,
        per_residue=True)
    lddt_ca = jax.lax.stop_gradient(lddt_ca)

    num_bins = self.config.num_bins
    bin_index = jnp.floor(lddt_ca * num_bins).astype(jnp.int32)

    # protect against out of range for lddt_ca == 1
    bin_index = jnp.minimum(bin_index, num_bins - 1)
    lddt_ca_one_hot = jax.nn.one_hot(bin_index, num_classes=num_bins)

    # Shape (num_res, num_channel)
    logits = value['predicted_lddt']['logits']
    errors = softmax_cross_entropy(labels=lddt_ca_one_hot, logits=logits)

    # Shape (num_res,)
    mask_ca = all_atom_mask[:, residue_constants.atom_order['CA']]
    mask_ca = mask_ca.astype(jnp.float32)
    loss = jnp.sum(errors * mask_ca) / (jnp.sum(mask_ca) + 1e-8)

    if self.config.filter_by_resolution:
      # NMR & distillation have resolution = 0
      loss *= ((batch['resolution'] >= self.config.min_resolution)
               & (batch['resolution'] <= self.config.max_resolution)).astype(
                   jnp.float32)

    output = {'loss': loss}
    return output


class PredictedAlignedErrorHead(hk.Module):
  """Head to predict the distance errors in the backbone alignment frames.

  Can be used to compute predicted TM-Score.
  Jumper et al. (2021) Suppl. Sec. 1.9.7 "TM-score prediction"
  """

  def __init__(self, config, global_config,
               name='predicted_aligned_error_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch, is_training):
    """Builds PredictedAlignedErrorHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'pair': pair representation, shape [N_res, N_res, c_z].
      batch: Batch, unused.
      is_training: Whether the module is in training mode.

    Returns:
      Dictionary containing:
        * logits: logits for aligned error, shape [N_res, N_res, N_bins].
        * bin_breaks: array containing bin breaks, shape [N_bins - 1].
    """

    act = representations['pair']

    # Shape (num_res, num_res, num_bins)
    logits = common_modules.Linear(
        self.config.num_bins,
        initializer=utils.final_init(self.global_config),
        name='logits')(act)
    # Shape (num_bins,)
    breaks = jnp.linspace(
        0., self.config.max_error_bin, self.config.num_bins - 1)
    return dict(logits=logits, breaks=breaks)

  def loss(self, value, batch):
    # Shape (num_res, 7)
    predicted_affine = quat_affine.QuatAffine.from_tensor(
        value['structure_module']['final_affines'])
    # Shape (num_res, 7)
    true_affine = quat_affine.QuatAffine.from_tensor(
        batch['backbone_affine_tensor'])
    # Shape (num_res)
    mask = batch['backbone_affine_mask']
    # Shape (num_res, num_res)
    square_mask = mask[:, None] * mask[None, :]
    num_bins = self.config.num_bins
    # (1, num_bins - 1)
    breaks = value['predicted_aligned_error']['breaks']
    # (1, num_bins)
    logits = value['predicted_aligned_error']['logits']

    # Compute the squared error for each alignment.
    def _local_frame_points(affine):
      points = [jnp.expand_dims(x, axis=-2) for x in affine.translation]
      return affine.invert_point(points, extra_dims=1)
    error_dist2_xyz = [
        jnp.square(a - b)
        for a, b in zip(_local_frame_points(predicted_affine),
                        _local_frame_points(true_affine))]
    error_dist2 = sum(error_dist2_xyz)
    # Shape (num_res, num_res)
    # First num_res are alignment frames, second num_res are the residues.
    error_dist2 = jax.lax.stop_gradient(error_dist2)

    sq_breaks = jnp.square(breaks)
    true_bins = jnp.sum((
        error_dist2[..., None] > sq_breaks).astype(jnp.int32), axis=-1)

    errors = softmax_cross_entropy(
        labels=jax.nn.one_hot(true_bins, num_bins, axis=-1), logits=logits)

    loss = (jnp.sum(errors * square_mask, axis=(-2, -1)) /
            (1e-8 + jnp.sum(square_mask, axis=(-2, -1))))

    if self.config.filter_by_resolution:
      # NMR & distillation have resolution = 0
      loss *= ((batch['resolution'] >= self.config.min_resolution)
               & (batch['resolution'] <= self.config.max_resolution)).astype(
                   jnp.float32)

    output = {'loss': loss}
    return output


class ExperimentallyResolvedHead(hk.Module):
  """Predicts if an atom is experimentally resolved in a high-res structure.

  Only trained on high-resolution X-ray crystals & cryo-EM.
  Jumper et al. (2021) Suppl. Sec. 1.9.10 '"Experimentally resolved" prediction'
  """

  def __init__(self, config, global_config,
               name='experimentally_resolved_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch, is_training):
    """Builds ExperimentallyResolvedHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'single': Single representation, shape [N_res, c_s].
      batch: Batch, unused.
      is_training: Whether the module is in training mode.

    Returns:
      Dictionary containing:
        * 'logits': logits of shape [N_res, 37],
            log probability that an atom is resolved in atom37 representation,
            can be converted to probability by applying sigmoid.
    """
    logits = common_modules.Linear(
        37,  # atom_exists.shape[-1]
        initializer=utils.final_init(self.global_config),
        name='logits')(representations['single'])
    return dict(logits=logits)

  def loss(self, value, batch):
    logits = value['logits']
    assert len(logits.shape) == 2

    # Does the atom appear in the amino acid?
    atom_exists = batch['atom37_atom_exists']
    # Is the atom resolved in the experiment? Subset of atom_exists,
    # *except for OXT*
    all_atom_mask = batch['all_atom_mask'].astype(jnp.float32)

    xent = sigmoid_cross_entropy(labels=all_atom_mask, logits=logits)
    loss = jnp.sum(xent * atom_exists) / (1e-8 + jnp.sum(atom_exists))

    if self.config.filter_by_resolution:
      # NMR & distillation examples have resolution = 0.
      loss *= ((batch['resolution'] >= self.config.min_resolution)
               & (batch['resolution'] <= self.config.max_resolution)).astype(
                   jnp.float32)

    output = {'loss': loss}
    return output


def _layer_norm(axis=-1, name='layer_norm'):
  return common_modules.LayerNorm(
      axis=axis,
      create_scale=True,
      create_offset=True,
      eps=1e-5,
      use_fast_variance=True,
      scale_init=hk.initializers.Constant(1.),
      offset_init=hk.initializers.Constant(0.),
      param_axis=axis,
      name=name)


class TriangleMultiplication(hk.Module):
  """Triangle multiplication layer ("outgoing" or "incoming").

  Jumper et al. (2021) Suppl. Alg. 11 "TriangleMultiplicationOutgoing"
  Jumper et al. (2021) Suppl. Alg. 12 "TriangleMultiplicationIncoming"
  """

  takes_residual = True

  def __init__(self, config, global_config, name='triangle_multiplication'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, left_act, left_mask, is_training=True, residual=None):
    """Builds TriangleMultiplication module.

    Arguments:
      left_act: Pair activations, shape [N_res, N_res, c_z]
      left_mask: Pair mask, shape [N_res, N_res].
      is_training: Whether the module is in training mode.

    Returns:
      Outputs, same shape/type as left_act.
    """
    del is_training

    if self.config.fuse_projection_weights:
      return self._fused_triangle_multiplication(left_act, left_mask, residual)
    else:
      act = self._triangle_multiplication(left_act, left_mask)
      return act if residual is None else residual + act

  @hk.transparent
  def _triangle_multiplication(self, left_act, left_mask):
    """Implementation of TriangleMultiplication used in AF2 and AF-M<2.3."""
    c = self.config
    gc = self.global_config

    mask = left_mask[..., None]

    act = common_modules.LayerNorm(axis=[-1], create_scale=True, create_offset=True,
                       name='layer_norm_input')(left_act)
    input_act = act

    left_projection = common_modules.Linear(
        c.num_intermediate_channel,
        name='left_projection')
    left_proj_act = mask * left_projection(act)

    right_projection = common_modules.Linear(
        c.num_intermediate_channel,
        name='right_projection')
    right_proj_act = mask * right_projection(act)

    left_gate_values = jax.nn.sigmoid(common_modules.Linear(
        c.num_intermediate_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='left_gate')(act))

    right_gate_values = jax.nn.sigmoid(common_modules.Linear(
        c.num_intermediate_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='right_gate')(act))

    left_proj_act *= left_gate_values
    right_proj_act *= right_gate_values

    # "Outgoing" edges equation: 'ikc,jkc->ijc'
    # "Incoming" edges equation: 'kjc,kic->ijc'
    # Note on the Suppl. Alg. 11 & 12 notation:
    # For the "outgoing" edges, a = left_proj_act and b = right_proj_act
    # For the "incoming" edges, it's swapped:
    #   b = left_proj_act and a = right_proj_act
    # Sum over N overflows fp16: accumulate in fp32, back to half after LN.
    act = utils.wide_einsum(c.equation, left_proj_act, right_proj_act)

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='center_layer_norm')(
            act)
    act = utils.to_half_like(act, left_proj_act)

    output_channel = int(input_act.shape[-1])

    act = common_modules.Linear(
        output_channel,
        initializer=utils.final_init(gc),
        name='output_projection')(act)

    gate_values = jax.nn.sigmoid(common_modules.Linear(
        output_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='gating_linear')(input_act))
    act *= gate_values

    return act

  @hk.transparent
  def _fused_triangle_multiplication(self, left_act, left_mask, residual=None):
    """TriangleMultiplication with fused projection weights."""
    mask = left_mask[..., None]
    c = self.config
    gc = self.global_config

    ln_gdp = fused_ops.ln_gated_dual_proj(gc, left_act.dtype, left_act.shape[-1], c.num_intermediate_channel,
                                          tanh_gate=True)
    if ln_gdp is not None:
      return self._ln_fused_triangle_multiplication(ln_gdp, left_act, left_mask, residual)

    left_act = _layer_norm(axis=-1, name='left_norm_input')(left_act)

    gated_dual_proj = fused_ops.gated_dual_proj(gc, left_act.dtype)
    if gated_dual_proj is not None:
      ci = c.num_intermediate_channel
      cz = left_act.shape[-1]
      n0, n1 = left_act.shape[0], left_act.shape[1]
      p_w, p_b = _linear_params('projection', cz, 2 * ci, left_act.dtype, 'linear')
      g_w, g_b = _linear_params('gate', cz, 2 * ci, left_act.dtype, utils.final_init(gc), bias_init=1.)
      # split=True returns the left/right projections as two contiguous arrays
      # (the [N,N,2ci]->[N,N,ci]x2 split is done in-kernel), so the strided
      # slice copies below are skipped entirely.
      # [c, i, k] layout, since the einsum batches over c: no input transposes.
      left_p, right_p = gated_dual_proj(
          left_act.reshape(-1, cz), p_w, p_b, g_w, g_b,
          left_mask.reshape(-1), split=True, channel_major=True)
      left_proj_act = left_p.reshape(ci, n0, n1)
      right_proj_act = right_p.reshape(ci, n0, n1)
      lhs, rhs = c.equation.split('->')[0].split(',')
      move = lambda t: t[-1] + t[:-1]          # 'ikc' -> 'cik'
      equation = f'{move(lhs)},{move(rhs)}->cij'
      # Sum over N overflows fp16: accumulate in fp32, back to half after LN.
      act = utils.wide_einsum(equation, left_proj_act, right_proj_act)
      epilogue = fused_ops.trimul_epilogue(gc, left_act.dtype)
      if epilogue is not None:
        # transpose, center LayerNorm, output projection and gating in one kernel
        output_channel = int(left_act.shape[-1])
        ln = _layer_norm_params('center_norm', ci)
        out_p = _linear_params('output_projection', ci, output_channel, left_act.dtype, utils.final_init(gc))
        gate_p = _linear_params('gating_linear', cz, output_channel, left_act.dtype, utils.final_init(gc),
                                bias_init=1.)
        res = [] if residual is None else [residual.reshape(-1, output_channel)]
        out = epilogue(act.reshape(ci, -1), left_act.reshape(-1, cz), *ln, *out_p, *gate_p, *res)
        return out.reshape(n0, n1, output_channel)
      act = jnp.transpose(act, (1, 2, 0))
      act = _layer_norm(axis=-1, name='center_norm')(act)
      act = utils.to_half_like(act, left_proj_act)
      output_channel = int(left_act.shape[-1])
      act = common_modules.Linear(
          output_channel, initializer=utils.final_init(gc),
          name='output_projection')(act)
      gate_values = common_modules.Linear(
          output_channel, bias_init=1.,
          initializer=utils.final_init(gc), name='gating_linear')(left_act)
      act *= jax.nn.sigmoid(gate_values)
      return act if residual is None else residual + act
    else:
      # Both left and right projections are fused into projection.
      projection = common_modules.Linear(
          2*c.num_intermediate_channel, name='projection')
      proj_act = mask * projection(left_act)

      # Both left + right gate are fused into gate_values.
      gate_values = common_modules.Linear(
          2 * c.num_intermediate_channel,
          name='gate',
          bias_init=1.,
          initializer=utils.final_init(gc))(left_act)
      proj_act *= jax.nn.sigmoid(gate_values)

    left_proj_act = proj_act[:, :, :c.num_intermediate_channel]
    right_proj_act = proj_act[:, :, c.num_intermediate_channel:]
    # Sum over N overflows fp16: accumulate in fp32, back to half after LN.
    act = utils.wide_einsum(c.equation, left_proj_act, right_proj_act)

    act = _layer_norm(axis=-1, name='center_norm')(act)
    act = utils.to_half_like(act, left_proj_act)

    output_channel = int(left_act.shape[-1])

    act = common_modules.Linear(
        output_channel,
        initializer=utils.final_init(gc),
        name='output_projection')(act)

    gate_values = common_modules.Linear(
        output_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='gating_linear')(left_act)
    act *= jax.nn.sigmoid(gate_values)

    return act if residual is None else residual + act

  @hk.transparent
  def _ln_fused_triangle_multiplication(self, ln_gdp, act, mask, residual=None):
    """The fused path with left_norm_input inside both kernels: the normed pair is never written out."""
    c = self.config
    gc = self.global_config
    ci, cz = c.num_intermediate_channel, act.shape[-1]
    n0, n1 = act.shape[0], act.shape[1]
    in_ln = _layer_norm_params('left_norm_input', cz)
    p_w, p_b = _linear_params('projection', cz, 2 * ci, act.dtype, 'linear')
    g_w, g_b = _linear_params('gate', cz, 2 * ci, act.dtype, utils.final_init(gc), bias_init=1.)
    lhs, rhs = c.equation.split('->')[0].split(',')
    fp8 = fused_ops.fp8_contraction(gc, act.dtype, cz, ci, n1)
    incoming = lhs == 'kjc'
    # a bucketed length: the contraction runs over the live length only, so the projection writes nothing past it
    live_con = fused_ops.live_contraction(gc, act.dtype) if fp8 is None and gc.get('length_buckets', False) else None
    if live_con is not None:
      live_contract, align = live_con
      live = jnp.maximum(_live_length(jnp.any(mask > 0, axis=1)), _live_length(jnp.any(mask > 0, axis=0)))
      proj_mask = _region_keep(mask, align).reshape(mask.shape)
    else:
      proj_mask = mask
    if fp8 is None and live_con is None:
      from colabfold_kernels import cuda_ops
      if (fused_ops.half_attention(gc) and cuda_ops.trimul_supported(cz, ci, n1, act.dtype) and n0 == n1
          and cuda_ops.trimul_available()):
        # the A100 (CckTriMulIn/Out, LocalFold's kernels): the output gate made beside the operands, so the epilogue
        # reads it rather than recomputing LN(x) and the gating linear
        return self._cuda_triangle_multiplication(act, mask, in_ln, p_w, p_b, g_w, g_b, residual)
    if fp8 is not None:
      # e4m3 operands contracted along their last axis, cuBLASLt's FP8 form: incoming edges read the pair transposed
      proj, contract = fp8
      left_p, right_p = proj(act, *in_ln, p_w, p_b, g_w, g_b, mask, transpose=incoming)
      a, b = (right_p, left_p) if incoming else (left_p, right_p)
      tri = contract(a, b)
    else:
      left_p, right_p = ln_gdp(act.reshape(-1, cz), *in_ln, p_w, p_b, g_w, g_b, proj_mask.reshape(-1))
      left_p, right_p = left_p.reshape(ci, n0, n1), right_p.reshape(ci, n0, n1)
      move = lambda t: t[-1] + t[:-1]          # 'ikc' -> 'cik'
      if live_con is not None:
        # incoming 'ckj,cki->cij': right's [c, k, i] is the left operand
        tri = (live_contract(right_p, left_p, live, incoming=True) if incoming
               else live_contract(left_p, right_p, live))
      else:
        # Sum over N overflows fp16: accumulate in fp32, back to half after LN.
        tri = utils.wide_einsum(f'{move(lhs)},{move(rhs)}->cij', left_p, right_p)
    ln = _layer_norm_params('center_norm', ci)
    out_p = _linear_params('output_projection', ci, cz, act.dtype, utils.final_init(gc))
    gate_p = _linear_params('gating_linear', cz, cz, act.dtype, utils.final_init(gc), bias_init=1.)
    epilogue = fused_ops.trimul_epilogue_ln(gc, act.dtype, tanh_gate=True)
    # keep: a bucketed length's padded rows skip the epilogue, and a contraction over the live length leaves theirs
    # unwritten. Without buckets a few padded rows skip no block and the branch costs every one (the A100: 7-12% of the
    # kernel); their operands are masked, so they come out as stock AlphaFold computes them
    keep = mask.reshape(-1) if live_con is not None or gc.get('length_buckets', False) else None
    out = epilogue(tri.reshape(ci, -1), act.reshape(-1, cz), *in_ln, *ln, *out_p, *gate_p, keep,
                   add_input=residual is act).reshape(n0, n1, cz)
    return out if residual is None or residual is act else residual + out

  @hk.transparent
  def _cuda_triangle_multiplication(self, act, mask, in_ln, p_w, p_b, g_w, g_b, residual):
    from colabfold_kernels import cuda_ops
    c = self.config
    gc = self.global_config
    ci, cz = c.num_intermediate_channel, act.shape[-1]
    gl_w, gl_b = _linear_params('gating_linear', cz, cz, act.dtype, utils.final_init(gc), bias_init=1.)
    left_p, right_p, t2 = cuda_ops.trimul_in(act, *in_ln, p_w, p_b, g_w, g_b, gl_w, gl_b, mask, eps=1e-5)
    lhs, rhs = c.equation.split('->')[0].split(',')
    move = lambda t: t[-1] + t[:-1]          # 'ikc' -> 'cik'
    tri = utils.wide_einsum(f'{move(lhs)},{move(rhs)}->cij', left_p, right_p)
    ln = _layer_norm_params('center_norm', ci)
    out_w, out_b = _linear_params('output_projection', ci, cz, act.dtype, utils.final_init(gc))
    add = residual is act
    out = cuda_ops.trimul_out(tri, t2, act, *ln, out_w, out_b, eps=1e-5, add_input=add)
    return out if residual is None or add else residual + out


class DistogramHead(hk.Module):
  """Head to predict a distogram.

  Jumper et al. (2021) Suppl. Sec. 1.9.8 "Distogram prediction"
  """

  def __init__(self, config, global_config, name='distogram_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch, is_training):
    """Builds DistogramHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'pair': pair representation, shape [N_res, N_res, c_z].
      batch: Batch, unused.
      is_training: Whether the module is in training mode.

    Returns:
      Dictionary containing:
        * logits: logits for distogram, shape [N_res, N_res, N_bins].
        * bin_breaks: array containing bin breaks, shape [N_bins - 1,].
    """
    half_logits = common_modules.Linear(
        self.config.num_bins,
        initializer=utils.final_init(self.global_config),
        name='half_logits')(representations['pair'])

    logits = half_logits + jnp.swapaxes(half_logits, -2, -3)
    breaks = jnp.linspace(self.config.first_break, self.config.last_break,
                          self.config.num_bins - 1)

    return dict(logits=logits, bin_edges=breaks)

  def loss(self, value, batch):
    return _distogram_log_loss(value['logits'], value['bin_edges'],
                               batch, self.config.num_bins)


def _distogram_log_loss(logits, bin_edges, batch, num_bins):
  """Log loss of a distogram."""

  assert len(logits.shape) == 3
  positions = batch['pseudo_beta']
  mask = batch['pseudo_beta_mask']

  assert positions.shape[-1] == 3

  sq_breaks = jnp.square(bin_edges)

  dist2 = jnp.sum(
      jnp.square(
          jnp.expand_dims(positions, axis=-2) -
          jnp.expand_dims(positions, axis=-3)),
      axis=-1,
      keepdims=True)

  true_bins = jnp.sum(dist2 > sq_breaks, axis=-1)

  errors = softmax_cross_entropy(
      labels=jax.nn.one_hot(true_bins, num_bins), logits=logits)

  square_mask = jnp.expand_dims(mask, axis=-2) * jnp.expand_dims(mask, axis=-1)

  avg_error = (
      jnp.sum(errors * square_mask, axis=(-2, -1)) /
      (1e-6 + jnp.sum(square_mask, axis=(-2, -1))))
  dist2 = dist2[..., 0]
  return dict(loss=avg_error, true_dist=jnp.sqrt(1e-6 + dist2))


class OuterProductMean(hk.Module):
  """Computes mean outer product.

  Jumper et al. (2021) Suppl. Alg. 10 "OuterProductMean"
  """

  takes_residual = True

  def __init__(self,
               config,
               global_config,
               num_output_channel,
               name='outer_product_mean',
               pair_mask=None,
               norm=None):
    super().__init__(name=name)
    self.global_config = global_config
    self.config = config
    self.num_output_channel = num_output_channel
    # a bucketed length's padded pairs: the fused update leaves the residual there
    self.pair_mask = pair_mask if global_config.get('length_buckets', False) else None
    # the mask norm [N_res, N_res, 1], made outside the layer scan (_msa_masks); None: made here, each block
    self.norm = norm

  def _mask_norm(self, mask):
    return utils.wide_einsum('abc,adc->bdc', mask, mask) if self.norm is None else self.norm

  def __call__(self, act, mask, is_training=True, residual=None):
    """Builds OuterProductMean module.

    Arguments:
      act: MSA representation, shape [N_seq, N_res, c_m].
      mask: MSA mask, shape [N_seq, N_res].
      is_training: Whether the module is in training mode.

    Returns:
      Update to pair representation, shape [N_res, N_res, c_z].
    """
    gc = self.global_config
    c = self.config

    mask = mask[..., None]
    _ref = act
    opm_proj = fused_ops.opm_projection(gc, act.dtype, int(act.shape[-1]), c.num_outer_channel)
    if opm_proj is not None:
      ln = _layer_norm_params('layer_norm_input', int(act.shape[-1]))
      lp = _linear_params('left_projection', int(act.shape[-1]), c.num_outer_channel, act.dtype, 'linear')
      rp = _linear_params('right_projection', int(act.shape[-1]), c.num_outer_channel, act.dtype, 'linear')
      left_act, right_act = opm_proj(act, *ln, *lp, *rp, mask[..., 0])
    else:
      act = common_modules.LayerNorm([-1], True, True, name='layer_norm_input')(act)

      left_act = mask * common_modules.Linear(
          c.num_outer_channel,
          initializer='linear',
          name='left_projection')(
              act)

      right_act = mask * common_modules.Linear(
          c.num_outer_channel,
          initializer='linear',
          name='right_projection')(
              act)

    if gc.zero_init:
      init_w = hk.initializers.Constant(0.0)
    else:
      init_w = hk.initializers.VarianceScaling(scale=2., mode='fan_in')

    output_w = hk.get_parameter(
        'output_w',
        shape=(c.num_outer_channel, c.num_outer_channel,
               self.num_output_channel),
        dtype=act.dtype,
        init=init_w)
    output_b = hk.get_parameter(
        'output_b', shape=(self.num_output_channel,),
        dtype=act.dtype,
        init=hk.initializers.Constant(0.0))

    def compute_chunk(left_act, right_act):
      # This is equivalent to
      #
      # act = jnp.einsum('abc,ade->dceb', left_act, right_act)
      # act = jnp.einsum('dceb,cef->bdf', act, output_w) + output_b
      #
      # but faster.
      left_act = jnp.transpose(left_act, [0, 2, 1])
      # Contracts over MSA depth, which overflows fp16.
      act = utils.wide_einsum('acb,ade->dceb', left_act, right_act)
      act = utils.wide_einsum('dceb,cef->dbf', act, output_w) + output_b
      return jnp.transpose(act, [1, 0, 2])

    if gc.get('use_pallas', False):
      w_flat = output_w.reshape(-1, self.num_output_channel)       # [(c e), f]

      def compute_chunk(left_act, right_t):  # noqa: F811
        # right_t [a, e, d], transposed once per update
        # [b, c, e, d] is the first GEMM's natural output, and batching the second GEMM over b
        # reads it in place: no transpose of the [b, d, c*e] intermediate (1.5x on sm_120).
        act = utils.wide_einsum('abc,aed->bced', left_act, right_t)
        act = act.reshape(act.shape[0], -1, act.shape[-1])
        w_b = jnp.broadcast_to(w_flat, (act.shape[0],) + w_flat.shape)
        return utils.wide_einsum('bkd,bkf->bdf', act, w_b) + output_b

    def row_blocks(left_act, right_t, block):
      # the chunked map's chunks, none past the bucket's live rows (zeros there). Into a fresh buffer: added into the
      # residual in place, XLA copied the whole pair every block
      n = left_act.shape[1]

      def add(act, start, size):
        part = compute_chunk(jax.lax.dynamic_slice_in_dim(left_act, start, size, 1), right_t)
        return jax.lax.dynamic_update_slice_in_dim(act, part, start, 0)

      dtype = jax.eval_shape(compute_chunk, left_act[:, :block], right_t).dtype
      act = jnp.zeros((n, n, self.num_output_channel), dtype)
      full = n // block
      count = (full if self.pair_mask is None
               else jnp.minimum(full, -(-_live_length(jnp.any(self.pair_mask > 0, axis=1)) // block)))
      act = jax.lax.fori_loop(0, count, lambda i, act: add(act, i * block, block), act)
      return add(act, full * block, n - full * block) if n % block else act

    def update(left_act, right_act, mask, residual, reassociate=True):
      outer = None if reassociate else fused_ops.opm_outer(
          gc, _ref.dtype, left_act.shape[0], right_act.shape[-1], right_act.shape[1], self.num_output_channel)
      if reassociate and left_act.shape[0] <= OPM_REASSOCIATE_ROWS:
        # few rows: fold the output weights into the right side first, then one GEMM over (rows, channels)
        rows, d, _ = right_act.shape
        t = utils.wide_einsum('ade,cef->acdf', right_act, output_w).astype(_ref.dtype)
        t = t.reshape(rows * output_w.shape[0], d * self.num_output_channel)

        lhs = jnp.transpose(left_act, [1, 0, 2]).reshape(left_act.shape[1], -1)
        fused = fused_ops.opm_update(gc, _ref.dtype, lhs.shape[1], self.num_output_channel)
        if fused is not None:
          # the GEMM, bias, mask norm and residual in one pass: the [b, d*f] product is never written
          norm = self._mask_norm(mask)[..., 0]
          res = [] if residual is None else [residual] + ([] if self.pair_mask is None else [self.pair_mask])
          return fused(lhs, t.reshape(t.shape[0], d, -1), output_b, norm, *res)
        # one GEMM over every row: its intermediate is only the output, so chunks would just shrink the tiles
        act = utils.wide_einsum('bk,kn->bn', lhs, t).reshape(lhs.shape[0], d, -1) + output_b
      elif outer is not None:
        # the same two GEMMs in one kernel, their [b, c*e, d] product never written
        act = outer(left_act, right_act, w_flat) + output_b
      else:
        right = jnp.transpose(right_act, [0, 2, 1]) if gc.get('use_pallas', False) else right_act
        # with the fast kernels, chunks only as the intermediate outgrows the transition budget
        sub = (transition_subbatch(gc, (left_act.shape[1], left_act.shape[1], 1), c.num_outer_channel ** 2,
                                   jnp.float32) if gc.get('use_pallas', False) else c.chunk_size)
        if gc.get('use_pallas', False) and not is_training and sub < left_act.shape[1]:
          act = row_blocks(left_act, right, sub)
        elif sub >= left_act.shape[1] and not is_training:
          act = compute_chunk(left_act, right)
        else:
          act = mapping.inference_subbatch(
              compute_chunk,
              sub,
              batched_args=[left_act],
              nonbatched_args=[right],
              low_memory=True,
              input_subbatch_dim=1,
              output_subbatch_dim=0)

      epsilon = 1e-3
      norm = self._mask_norm(mask)
      act /= epsilon + norm
      act = act.astype(_ref.dtype)

      return act if residual is None else residual + act

    if not gc.get('use_pallas', False):
      return update(left_act, right_act, mask, residual)

    def live_rows(left_act, right_act, mask, residual):
      # an MSA padded to its full depth: its padded rows trail the live ones, so while no more than `few` are live the
      # update on the leading rows is the whole update, in the full depth's order (its padded rows only add zeros)
      rows, few = left_act.shape[0], OPM_REASSOCIATE_ROWS
      if rows <= few or OPM_ROWS_LIVE.get():
        return update(left_act, right_act, mask, residual)
      live = _live_length(jnp.any(mask[..., 0] > 0, axis=-1))
      return hk.cond(live <= few, lambda: update(left_act[:few], right_act[:few], mask[:few], residual, False),
                     lambda: update(left_act, right_act, mask, residual))

    return live_rows(left_act, right_act, mask, residual)


def dgram_from_positions(positions, num_bins, min_bin, max_bin):
  """Compute distogram from amino acid positions.

  Arguments:
    positions: [N_res, 3] Position coordinates.
    num_bins: The number of bins in the distogram.
    min_bin: The left edge of the first bin.
    max_bin: The left edge of the final bin. The final bin catches
        everything larger than `max_bin`.

  Returns:
    Distogram with the specified number of bins.
  """

  def squared_difference(x, y):
    return jnp.square(x - y)

  lower_breaks = jnp.linspace(min_bin, max_bin, num_bins)
  lower_breaks = jnp.square(lower_breaks)
  upper_breaks = jnp.concatenate([lower_breaks[1:],
                                  jnp.array([1e8], dtype=jnp.float32)], axis=-1)
  dist2 = jnp.sum(
      squared_difference(
          jnp.expand_dims(positions, axis=-2),
          jnp.expand_dims(positions, axis=-3)),
      axis=-1, keepdims=True)

  dgram = ((dist2 > lower_breaks).astype(jnp.float32) *
           (dist2 < upper_breaks).astype(jnp.float32))
  return dgram


def pseudo_beta_fn(aatype, all_atom_positions, all_atom_masks):
  """Create pseudo beta features."""

  is_gly = jnp.equal(aatype, residue_constants.restype_order['G'])
  ca_idx = residue_constants.atom_order['CA']
  cb_idx = residue_constants.atom_order['CB']
  pseudo_beta = jnp.where(
      jnp.tile(is_gly[..., None], [1] * len(is_gly.shape) + [3]),
      all_atom_positions[..., ca_idx, :],
      all_atom_positions[..., cb_idx, :])

  if all_atom_masks is not None:
    pseudo_beta_mask = jnp.where(
        is_gly, all_atom_masks[..., ca_idx], all_atom_masks[..., cb_idx])
    pseudo_beta_mask = pseudo_beta_mask.astype(jnp.float32)
    return pseudo_beta, pseudo_beta_mask
  else:
    return pseudo_beta


def _with_row_norm(self, activations, num_block, is_training):
  """activations with 'msa_row_normed', the first block's row attention's LayerNorm of the MSA, where the blocks
  chain it: each block's MSA transition then emits the next block's from the rows in its registers
  (colabfold_kernels' fused_transition_ln), where every block ran a LayerNorm pass over the MSA. Else as given.

  Without dropout, on the main stack, where the MSA modules chain their LayerNorms already and the transition's own
  kernel runs (AF2's MSA from 16,384 rows on the A100, without colabfold_cuda_kernels' GEMMs).
  """
  c, gc = self.config, self.global_config
  msa_act = activations['msa']
  cm, rows = int(msa_act.shape[-1]), msa_act.shape[0] * msa_act.shape[1]
  no_drop = gc.deterministic or not (gc.eval_dropout or is_training)
  if not (not self.is_extra_msa and no_drop and cm == 256 and gc.get('use_pallas', False)
          and msa_act.dtype == jnp.bfloat16
          and fused_ops.output_projection_ln(gc, msa_act.dtype, cm, cm) is not None
          and fused_ops.transition_ln(gc, msa_act.dtype, cm, int(cm * c.msa_transition.num_intermediate_factor),
                                      rows) is not None):
    return activations
  from colabfold_kernels import tri_mul
  row_mod = MSARowAttentionWithPairBias(
      c.msa_row_attention_with_pair_bias, gc, name='msa_row_attention_with_pair_bias')
  with layer_stack.first_layer(num_block):
    scale, offset = row_mod(msa_act, None, None)
  dtype = jnp.float16 if fused_ops.half_attention(gc) else msa_act.dtype
  normed = tri_mul.pallas_layer_norm(msa_act.reshape(-1, cm), scale, offset, out_dtype=dtype)
  return {**activations, 'msa_row_normed': normed.reshape(msa_act.shape)}


class EvoformerIteration(hk.Module):
  """Single iteration (block) of Evoformer stack.

  Jumper et al. (2021) Suppl. Alg. 6 "EvoformerStack" lines 2-10
  """

  def __init__(self, config, global_config, is_extra_msa,
               name='evoformer_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config
    self.is_extra_msa = is_extra_msa

  def __call__(self, activations, masks, is_training=True, safe_key=None, row_norm_blocks=None):
    """Builds EvoformerIteration module.

    row_norm_blocks (the stack's block count), with masks None: not a block - activations as the stack's first block
    takes them, with the row chain's first LayerNorm where the blocks chain it (_with_row_norm).

    Arguments:
      activations: Dictionary containing activations:
        * 'msa': MSA activations, shape [N_seq, N_res, c_m].
        * 'pair': pair activations, shape [N_res, N_res, c_z].
      masks: Dictionary of masks:
        * 'msa': MSA mask, shape [N_seq, N_res].
        * 'pair': pair mask, shape [N_res, N_res].
      is_training: Whether the module is in training mode.
      safe_key: prng.SafeKey encapsulating rng key.

    Returns:
      Outputs, same shape/type as act.
    """
    c = self.config
    gc = self.global_config

    if row_norm_blocks is not None:
      return _with_row_norm(self, activations, row_norm_blocks, is_training)
    msa_act, pair_act = activations['msa'], activations['pair']

    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())

    msa_mask, pair_mask = masks['msa'], masks['pair']
    pair_kmask = masks.get('pair_kmask', (None, None))
    msa_kmask = masks.get('msa_kmask', (None, None))

    dropout_wrapper_fn = functools.partial(
        dropout_wrapper,
        is_training=is_training,
        global_config=gc)

    safe_key, *sub_keys = safe_key.split(10)
    sub_keys = iter(sub_keys)

    outer_module = OuterProductMean(
        config=c.outer_product_mean,
        global_config=self.global_config,
        num_output_channel=int(pair_act.shape[-1]),
        name='outer_product_mean',
        pair_mask=pair_mask,
        norm=masks.get('opm_norm'))
    if c.outer_product_mean.first:
      pair_act = dropout_wrapper_fn(
          outer_module,
          msa_act,
          msa_mask,
          safe_key=next(sub_keys),
          output_act=pair_act)

    if not self.is_extra_msa:
      attn_mod = MSAColumnAttention(
          c.msa_column_attention, gc, name='msa_column_attention')
    else:
      attn_mod = MSAColumnGlobalAttention(
          c.msa_column_attention, gc, name='msa_column_global_attention')
    trans_mod = Transition(c.msa_transition, gc, name='msa_transition')
    # without dropout each MSA module's output projection emits the next one's LayerNorm from its rows in registers:
    # the column attention's (f16, for its plain projection GEMM into the f16 attention) and, where the transition is
    # CckMsaTransition's (bf16) or colabfold_kernels' split_transition's (f16), the transition's - each a LayerNorm
    # pass of the MSA saved a block
    cm = int(msa_act.shape[-1])
    no_drop = gc.deterministic or not (gc.eval_dropout or is_training)
    chain = (not self.is_extra_msa and no_drop and cm == 256 and gc.get('use_pallas', False)
             and fused_ops.output_projection_ln(gc, msa_act.dtype, cm, cm) is not None)
    col_ln = (*attn_mod(msa_act), jnp.float16 if fused_ops.half_attention(gc) else msa_act.dtype) if chain else None
    trans_ln = None
    if chain and msa_act.dtype == jnp.bfloat16:
      from colabfold_kernels import cuda_ops
      if (cuda_ops.msa_transition_supported(cm, int(cm * c.msa_transition.num_intermediate_factor),
                                            msa_act.shape[0] * msa_act.shape[1], (msa_act.dtype,))
          and cuda_ops.available('msa_transition', cuda_ops.MSA_TRANSITION)):
        trans_ln = (*trans_mod(msa_act), jnp.bfloat16)
      elif fused_ops.split_transition(gc, msa_act.dtype, cm, int(cm * c.msa_transition.num_intermediate_factor),
                                      msa_act.shape[0] * msa_act.shape[1]) is not None:
        trans_ln = (*trans_mod(msa_act), jnp.float16)

    row_mod = MSARowAttentionWithPairBias(
        c.msa_row_attention_with_pair_bias, gc, name='msa_row_attention_with_pair_bias')
    # the row chain (with_row_norm): the row attention reads the LayerNorm the block before emitted from its
    # transition's rows, and this block's transition emits the next block's
    row_normed = activations.get('msa_row_normed')
    next_row_ln = None
    if row_normed is not None:
      assert chain
      with layer_stack.next_layer():
        next_row_ln = (*row_mod(msa_act, None, None), row_normed.dtype)

    msa_act = dropout_wrapper_fn(
        row_mod,
        msa_act,
        msa_mask,
        safe_key=next(sub_keys),
        pair_act=pair_act,
        **({} if row_normed is None else {'normed_act': row_normed}),
        **({'next_ln': col_ln} if col_ln is not None else {}),
        **({'kmask': msa_kmask[0]} if msa_kmask[0] is not None else {}),
        **({'keep': masks['msa_keep']} if 'msa_keep' in masks else {}))
    msa_act, col_normed = msa_act if col_ln is not None else (msa_act, None)
    if gc.get('use_pallas', False):
      # the pair's next writers update it in place (aliased kernels): ordered after the row attention's read of it,
      # XLA needs no copy of the pair to keep that read's input
      pair_act, msa_act, col_normed = jax.lax.optimization_barrier((pair_act, msa_act, col_normed))

    msa_act = dropout_wrapper_fn(
        attn_mod,
        msa_act,
        msa_mask,
        safe_key=next(sub_keys),
        **({} if not chain else {'normed_act': col_normed, 'next_ln': trans_ln} if trans_ln is not None
           else {'normed_act': col_normed}),
        **({'kmask': msa_kmask[1]} if msa_kmask[1] is not None and not self.is_extra_msa else {}))
    msa_act, trans_normed = msa_act if trans_ln is not None else (msa_act, None)

    msa_act = dropout_wrapper_fn(
        trans_mod,
        msa_act,
        msa_mask,
        safe_key=next(sub_keys),
        **({} if trans_normed is None else {'normed_act': trans_normed}),
        **({} if next_row_ln is None else {'next_ln': next_row_ln}))
    if next_row_ln is not None:
      msa_act, row_normed = msa_act

    if not c.outer_product_mean.first:
      pair_act = dropout_wrapper_fn(
          outer_module,
          msa_act,
          msa_mask,
          safe_key=next(sub_keys),
          output_act=pair_act)

    pair_act = dropout_wrapper_fn(
        TriangleMultiplication(c.triangle_multiplication_outgoing, gc,
                               name='triangle_multiplication_outgoing'),
        pair_act,
        pair_mask,
        safe_key=next(sub_keys))
    pair_act = dropout_wrapper_fn(
        TriangleMultiplication(c.triangle_multiplication_incoming, gc,
                               name='triangle_multiplication_incoming'),
        pair_act,
        pair_mask,
        safe_key=next(sub_keys))

    pair_act = dropout_wrapper_fn(
        TriangleAttention(c.triangle_attention_starting_node, gc,
                          name='triangle_attention_starting_node', kmask=pair_kmask[0]),
        pair_act,
        pair_mask,
        safe_key=next(sub_keys))
    pair_act = dropout_wrapper_fn(
        TriangleAttention(c.triangle_attention_ending_node, gc,
                          name='triangle_attention_ending_node', kmask=pair_kmask[1]),
        pair_act,
        pair_mask,
        safe_key=next(sub_keys))

    pair_act = dropout_wrapper_fn(
        Transition(c.pair_transition, gc, name='pair_transition'),
        pair_act,
        pair_mask,
        safe_key=next(sub_keys))

    return {'msa': msa_act, 'pair': pair_act, **({} if row_normed is None else {'msa_row_normed': row_normed})}


class EmbeddingsAndEvoformer(hk.Module):
  """Embeds the input data and runs Evoformer.

  Produces the MSA, single and pair representations.
  Jumper et al. (2021) Suppl. Alg. 2 "Inference" line 5-18
  """

  def __init__(self, config, global_config, name='evoformer'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, batch, is_training, safe_key=None):

    c = self.config
    gc = self.global_config
    dtype = utils.half_dtype(gc)
    common_modules.set_kernel_context(gc)

    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())

    with utils.half_context():
      # Embed clustered MSA.
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" line 5
      # Jumper et al. (2021) Suppl. Alg. 3 "InputEmbedder"
      target_feat = batch['target_feat'].astype(dtype)
      msa_feat = batch['msa_feat'].astype(dtype)
      preprocess_1d = common_modules.Linear(
          c.msa_channel, name='preprocess_1d')(target_feat)

      preprocess_msa = common_modules.Linear(
          c.msa_channel, name='preprocess_msa')(msa_feat)

      msa_activations = jnp.expand_dims(preprocess_1d, axis=0) + preprocess_msa

      left_single = common_modules.Linear(
          c.pair_channel, name='left_single')(target_feat)
      right_single = common_modules.Linear(
          c.pair_channel, name='right_single')(target_feat)
      pair_activations = left_single[:, None] + right_single[None]
      mask_2d = batch['seq_mask'][:, None] * batch['seq_mask'][None, :]
      mask_2d = mask_2d.astype(dtype)

      # Inject previous outputs for recycling.
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" line 6
      # Jumper et al. (2021) Suppl. Alg. 32 "RecyclingEmbedder"
      if c.recycle_pos:
        prev_pseudo_beta = pseudo_beta_fn(
            batch['aatype'], batch['prev_pos'], None)
        dgram = dgram_from_positions(prev_pseudo_beta, **self.config.prev_pos)
        dgram = dgram.astype(dtype) 
        pair_activations += common_modules.Linear(
            c.pair_channel, name='prev_pos_linear')(dgram)

      if c.recycle_features:
        prev_msa_first_row = common_modules.LayerNorm(
            axis=[-1],
            create_scale=True,
            create_offset=True,
            name='prev_msa_first_row_norm')(batch['prev_msa_first_row']).astype(dtype)
        msa_activations = msa_activations.at[0].add(prev_msa_first_row)

        pair_activations += common_modules.LayerNorm(
            axis=[-1],
            create_scale=True,
            create_offset=True,
            name='prev_pair_norm')(batch['prev_pair']).astype(dtype)

      # Relative position encoding.
      # Jumper et al. (2021) Suppl. Alg. 4 "relpos"
      # Jumper et al. (2021) Suppl. Alg. 5 "one_hot"
      if c.max_relative_feature:
        # Add one-hot-encoded clipped residue distances to the pair activations.
        pos = batch['residue_index']
        offset = pos[:,None] - pos[None,:]
        offset = jnp.clip(offset + c.max_relative_feature, 0, 2 * c.max_relative_feature)
        if "asym_id" in batch:
          o = batch['asym_id'][:,None] - batch['asym_id'][None,:]
          offset = jnp.where(o == 0, offset, jnp.where(o > 0, 2*c.max_relative_feature, 0))
        rel_pos = jax.nn.one_hot(offset, 2 * c.max_relative_feature + 1).astype(dtype)
        pair_activations += common_modules.Linear(
            c.pair_channel, name='pair_activiations')(rel_pos)

      # Embed templates into the pair activations.
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 9-13
      if c.template.enabled:
        template_batch = {k: batch[k] for k in batch if k.startswith('template_')}
        template_pair_representation = TemplateEmbedding(c.template, gc)(
            pair_activations,
            template_batch,
            mask_2d,
            is_training=is_training)

        pair_activations += template_pair_representation

      # Embed extra MSA features.
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 14-16
      extra_msa_feat = create_extra_msa_feature(batch)
      extra_msa_activations = common_modules.Linear(
          c.extra_msa_channel,
          name='extra_msa_activations')(extra_msa_feat).astype(dtype)

      # Extra MSA Stack.
      # Jumper et al. (2021) Suppl. Alg. 18 "ExtraMsaStack"
      num_res = pair_activations.shape[0]
      pad_res = (-num_res) % 8 if gc.get('use_pallas', False) and not is_training else 0
      extra_msa_mask = batch['extra_msa_mask'].astype(dtype)
      if pad_res:
        extra_msa_activations = jnp.pad(extra_msa_activations, ((0, 0), (0, pad_res), (0, 0)))
        extra_msa_mask = jnp.pad(extra_msa_mask, ((0, 0), (0, pad_res)))
        pair_activations = jnp.pad(pair_activations, ((0, pad_res), (0, pad_res), (0, 0)))
        mask_2d = jnp.pad(mask_2d, ((0, pad_res), (0, pad_res)))

      extra_msa_stack_input = {
          'msa': extra_msa_activations,
          'pair': pair_activations,
      }
      # with the Pallas kernels: triangle attention's key masks once for both stacks, outside their layer scans
      pair_kmask = {'pair_kmask': _pair_kmasks(mask_2d)} if gc.get('use_pallas', False) else {}
      extra_msa_kmask = _msa_masks(extra_msa_mask, pair_activations.dtype) if gc.get('use_pallas', False) else {}

      extra_msa_stack_iteration = EvoformerIteration(
          c.evoformer, gc, is_extra_msa=True, name='extra_msa_stack')

      def extra_msa_stack_fn(x):
        act, safe_key = x
        safe_key, safe_subkey = safe_key.split()
        extra_evoformer_output = extra_msa_stack_iteration(
            activations=act,
            masks={
                'msa': extra_msa_mask,
                'pair': mask_2d,
                **pair_kmask,
                **extra_msa_kmask,
            },
            is_training=is_training,
            safe_key=safe_subkey)
        return (extra_evoformer_output, safe_key)

      if gc.use_remat:
        extra_msa_stack_fn = hk.remat(extra_msa_stack_fn)

      extra_msa_stack = layer_stack.layer_stack(
          c.extra_msa_stack_num_block)(
              extra_msa_stack_fn)
      extra_msa_output, safe_key = extra_msa_stack(
          (extra_msa_stack_input, safe_key))

      pair_activations = extra_msa_output['pair']

      evoformer_input = {
          'msa': msa_activations,
          'pair': pair_activations,
      }

      evoformer_masks = {'msa': batch['msa_mask'].astype(dtype),
                         'pair': mask_2d, **pair_kmask}

      # Append num_templ rows to msa_activations with template embeddings.
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 7-8
      if c.template.enabled and c.template.embed_torsion_angles:
        num_templ, num_res = batch['template_aatype'].shape

        # Embed the templates aatypes.
        aatype_one_hot = jax.nn.one_hot(batch['template_aatype'], 22, axis=-1)

        # Embed the templates aatype, torsion angles and masks.
        # Shape (templates, residues, msa_channels)
        ret = all_atom.atom37_to_torsion_angles(
            aatype=batch['template_aatype'],
            all_atom_pos=batch['template_all_atom_positions'],
            all_atom_mask=batch['template_all_atom_masks'],
            # Ensure consistent behaviour during testing:
            placeholder_for_undefined=not gc.zero_init)

        template_features = jnp.concatenate([
            aatype_one_hot,
            jnp.reshape(
                ret['torsion_angles_sin_cos'], [num_templ, num_res, 14]),
            jnp.reshape(
                ret['alt_torsion_angles_sin_cos'], [num_templ, num_res, 14]),
            ret['torsion_angles_mask']], axis=-1).astype(dtype)

        template_activations = common_modules.Linear(
            c.msa_channel,
            initializer='relu',
            name='template_single_embedding')(
                template_features)
        template_activations = jax.nn.relu(template_activations)
        template_activations = common_modules.Linear(
            c.msa_channel,
            initializer='relu',
            name='template_projection')(template_activations)

        # Concatenate the templates to the msa.
        evoformer_input['msa'] = jnp.concatenate(
            [evoformer_input['msa'], template_activations], axis=0)
        # Concatenate templates masks to the msa masks.
        # Use mask from the psi angle, as it only depends on the backbone atoms
        # from a single residue.
        torsion_angle_mask = ret['torsion_angles_mask'][:, :, 2]
        torsion_angle_mask = torsion_angle_mask.astype(dtype)
        evoformer_masks['msa'] = jnp.concatenate(
            [evoformer_masks['msa'], torsion_angle_mask], axis=0)

      if pad_res:
        evoformer_input['msa'] = jnp.pad(evoformer_input['msa'], ((0, 0), (0, pad_res), (0, 0)))
        evoformer_masks['msa'] = jnp.pad(evoformer_masks['msa'], ((0, 0), (0, pad_res)))

      if gc.get('use_pallas', False):
        evoformer_masks.update(_msa_masks(evoformer_masks['msa'], evoformer_input['pair'].dtype))

      # Main trunk of the network
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 17-18
      evoformer_iteration = EvoformerIteration(
          c.evoformer, gc, is_extra_msa=False, name='evoformer_iteration')

      def evoformer_fn(x):
        act, safe_key = x
        safe_key, safe_subkey = safe_key.split()
        evoformer_output = evoformer_iteration(
            activations=act,
            masks=evoformer_masks,
            is_training=is_training,
            safe_key=safe_subkey)
        return (evoformer_output, safe_key)

      if gc.use_remat:
        evoformer_fn = hk.remat(evoformer_fn)

      evoformer_stack = layer_stack.layer_stack(c.evoformer_num_block)(
          evoformer_fn)
      evoformer_input = evoformer_iteration(evoformer_input, None, is_training=is_training,
                                            row_norm_blocks=c.evoformer_num_block)
      evoformer_output, safe_key = evoformer_stack(
          (evoformer_input, safe_key))

      msa_activations = evoformer_output['msa'][:, :num_res] if pad_res else evoformer_output['msa']
      pair_activations = evoformer_output['pair'][:num_res, :num_res] if pad_res else evoformer_output['pair']

      single_activations = common_modules.Linear(
          c.seq_channel, name='single_activations')(
              msa_activations[0])

    num_sequences = batch['msa_feat'].shape[0]
    output = {
        'single': single_activations,
        'pair': pair_activations,
        # Crop away template rows such that they are not used in MaskedMsaHead.
        'msa': msa_activations[:num_sequences, :, :],
        'msa_first_row': msa_activations[0],
    }
    # Convert back to float32 if we're not saving memory.
    if not gc.bfloat16_output:
      for k, v in output.items():
        if v.dtype in (jnp.bfloat16, jnp.float16):
          output[k] = v.astype(jnp.float32)

    return output


class SingleTemplateEmbedding(hk.Module):
  """Embeds a single template.

  Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 9+11
  """

  def __init__(self, config, global_config, name='single_template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, query_embedding, batch, mask_2d, is_training):
    """Build the single template embedding.

    Arguments:
      query_embedding: Query pair representation, shape [N_res, N_res, c_z].
      batch: A batch of template features (note the template dimension has been
        stripped out as this module only runs over a single template).
      mask_2d: Padding mask (Note: this doesn't care if a template exists,
        unlike the template_pseudo_beta_mask).
      is_training: Whether the module is in training mode.

    Returns:
      A template embedding [N_res, N_res, c_z].
    """
    assert mask_2d.dtype == query_embedding.dtype
    dtype = query_embedding.dtype
    num_res = batch['template_aatype'].shape[0]
    num_channels = (self.config.template_pair_stack
                    .triangle_attention_ending_node.value_dim)
    template_mask = batch['template_pseudo_beta_mask']
    template_mask_2d = template_mask[:, None] * template_mask[None, :]
    template_mask_2d = template_mask_2d.astype(dtype)

    template_dgram = dgram_from_positions(batch['template_pseudo_beta'],
                                          **self.config.dgram_features)
    template_dgram = template_dgram.astype(dtype)

    to_concat = [template_dgram, template_mask_2d[:, :, None]]

    aatype = jax.nn.one_hot(batch['template_aatype'], 22, axis=-1, dtype=dtype)

    to_concat.append(jnp.tile(aatype[None, :, :], [num_res, 1, 1]))
    to_concat.append(jnp.tile(aatype[:, None, :], [1, num_res, 1]))

    n, ca, c = [residue_constants.atom_order[a] for a in ('N', 'CA', 'C')]
    raw_atom_pos = batch['template_all_atom_positions']
    
    if self.global_config.bfloat16:
      raw_atom_pos = raw_atom_pos.astype(jnp.float32)

    rot, trans = quat_affine.make_transform_from_reference(
        n_xyz=raw_atom_pos[:, n],
        ca_xyz=raw_atom_pos[:, ca],
        c_xyz=raw_atom_pos[:, c])
    affines = quat_affine.QuatAffine(
        quaternion=quat_affine.rot_to_quat(rot, unstack_inputs=True),
        translation=trans,
        rotation=rot,
        unstack_inputs=True)
    points = [jnp.expand_dims(x, axis=-2) for x in affines.translation]
    affine_vec = affines.invert_point(points, extra_dims=1)
    inv_distance_scalar = jax.lax.rsqrt(
        1e-6 + sum([jnp.square(x) for x in affine_vec]))

    # Backbone affine mask: whether the residue has C, CA, N
    # (the template mask defined above only considers pseudo CB).
    template_mask = (
        batch['template_all_atom_masks'][..., n] *
        batch['template_all_atom_masks'][..., ca] *
        batch['template_all_atom_masks'][..., c])
    template_mask_2d = template_mask[:, None] * template_mask[None, :]

    inv_distance_scalar *= template_mask_2d.astype(inv_distance_scalar.dtype)

    unit_vector = [(x * inv_distance_scalar)[..., None] for x in affine_vec]

    unit_vector = [x.astype(dtype) for x in unit_vector]
    template_mask_2d = template_mask_2d.astype(dtype)
    if not self.config.use_template_unit_vector:
      unit_vector = [jnp.zeros_like(x) for x in unit_vector]
    to_concat.extend(unit_vector)

    to_concat.append(template_mask_2d[..., None])

    act = jnp.concatenate(to_concat, axis=-1)

    # Mask out non-template regions so we don't get arbitrary values in the
    # distogram for these regions.
    act *= template_mask_2d[..., None]

    # Jumper et al. (2021) Suppl. Alg. 2 "Inference" line 9
    act = common_modules.Linear(
        num_channels,
        initializer='relu',
        name='embedding2d')(act)

    # Jumper et al. (2021) Suppl. Alg. 2 "Inference" line 11
    act = TemplatePairStack(
        self.config.template_pair_stack, self.global_config)(
            act, mask_2d, is_training)

    act = common_modules.LayerNorm([-1], True, True, name='output_layer_norm')(act)
    return act


class TemplateEmbedding(hk.Module):
  """Embeds a set of templates.

  Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 9-12
  Jumper et al. (2021) Suppl. Alg. 17 "TemplatePointwiseAttention"
  """

  def __init__(self, config, global_config, name='template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, query_embedding, template_batch, mask_2d, is_training):
    """Build TemplateEmbedding module.

    Arguments:
      query_embedding: Query pair representation, shape [N_res, N_res, c_z].
      template_batch: A batch of template features.
      mask_2d: Padding mask (Note: this doesn't care if a template exists,
        unlike the template_pseudo_beta_mask).
      is_training: Whether the module is in training mode.

    Returns:
      A template embedding [N_res, N_res, c_z].
    """

    num_templates = template_batch['template_mask'].shape[0]
    num_channels = (self.config.template_pair_stack
                    .triangle_attention_ending_node.value_dim)
    num_res = query_embedding.shape[0]

    dtype = query_embedding.dtype
    template_mask = template_batch['template_mask']
    template_mask = template_mask.astype(dtype)

    query_num_channels = query_embedding.shape[-1]

    # Make sure the weights are shared across templates by constructing the
    # embedder here.
    # Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 9-12
    template_embedder = SingleTemplateEmbedding(self.config, self.global_config)

    def map_fn(batch):
      return template_embedder(query_embedding, batch, mask_2d, is_training)

    template_pair_representation = mapping.sharded_map(map_fn, in_axes=0)(
        template_batch)

    # Cross attend from the query to the templates along the residue
    # dimension by flattening everything else into the batch dimension.
    # Jumper et al. (2021) Suppl. Alg. 17 "TemplatePointwiseAttention"
    flat_query = jnp.reshape(query_embedding,
                             [num_res * num_res, 1, query_num_channels])

    flat_templates = jnp.reshape(
        jnp.transpose(template_pair_representation, [1, 2, 0, 3]),
        [num_res * num_res, num_templates, num_channels])

    bias = utils.mask_to_bias(template_mask[None, None, None, :], query_embedding.dtype)

    template_pointwise_attention_module = Attention(
        self.config.attention, self.global_config, query_num_channels)
    nonbatched_args = [bias]
    batched_args = [flat_query, flat_templates]

    embedding = mapping.inference_subbatch(
        template_pointwise_attention_module,
        self.config.subbatch_size,
        batched_args=batched_args,
        nonbatched_args=nonbatched_args,
        low_memory=not is_training)
    embedding = jnp.reshape(embedding,
                            [num_res, num_res, query_num_channels])

    # No gradients if no templates.
    embedding *= (jnp.sum(template_mask) > 0.).astype(embedding.dtype)

    return embedding
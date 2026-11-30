"""float16 helpers: sentinels that fit in fp16, and fp32 accumulation."""
import contextlib
import contextvars

import haiku as hk
import jax.numpy as jnp

try:
  from colabfold_kernels.layered import outside as _outside
except ImportError:
  def _outside(fn, *arrays):
    return fn(*arrays)

__all__ = ['big_neg', 'logit_clip', 'mask_to_bias', 'half_dtype', 'half_creator',
           'half_getter', 'half_context', 'wide_einsum', 'to_half_like']

_HALF_DTYPES = (jnp.bfloat16, jnp.float16)


def big_neg(dtype):
  """Additive mask value: -1e9, or -1e4 in float16."""
  if jnp.dtype(dtype) == jnp.dtype(jnp.float16):
    return -1e4
  return -1e9


def logit_clip(dtype):
  """Symmetric logit clip bound that is finite in `dtype`."""
  if jnp.dtype(dtype) == jnp.dtype(jnp.float16):
    return 1e4
  return 1e8


def mask_to_bias(mask, dtype=None):
  """AF2's `1e9 * (mask - 1.)` bias, with big_neg(dtype) for masked entries."""
  dtype = mask.dtype if dtype is None else dtype
  return (big_neg(dtype) * (1. - mask.astype(jnp.float32))).astype(dtype)


def half_dtype(global_config):
  """Trunk dtype: float32 unless global_config.bfloat16, then half_dtype."""
  if not global_config.bfloat16:
    return jnp.float32
  name = global_config.get('half_dtype', 'bfloat16')
  if name in ('float16', 'fp16', 'f16'):
    return jnp.float16
  if name in ('bfloat16', 'bf16'):
    return jnp.bfloat16
  raise ValueError(f'unknown half_dtype {name!r}')


def half_creator(next_creator, shape, dtype, init, context):
  """Creates float32 variables when a half dtype is requested."""
  if context.original_dtype in _HALF_DTYPES:
    dtype = jnp.float32
  return next_creator(shape, dtype, init)


# id(a float32 parameter) -> (it, its half copy made before the call): model.RunModel's, so a recycle does not cast the
# trunk's weights again
_PRECAST = contextvars.ContextVar('half_precast', default=None)


@contextlib.contextmanager
def precast(params, half_params):
  """Inside: half_getter hands out half_params' leaf where it would cast params' (two trees of one structure; a None
  leaf in half_params has no copy)."""
  table = {}
  if half_params is not None:
    for module, group in params.items():
      for name, value in group.items():
        half = half_params.get(module, {}).get(name)
        if half is not None:
          table[id(value)] = (value, half)
  token = _PRECAST.set(table)
  try:
    yield
  finally:
    _PRECAST.reset(token)


def half_getter(next_getter, value, context):
  """Casts float32 params down to whichever half dtype was requested."""
  if context.original_dtype in _HALF_DTYPES:
    assert value.dtype == jnp.float32
    hit = (_PRECAST.get() or {}).get(id(value))
    if hit is not None and hit[0] is value and hit[1].dtype == context.original_dtype:
      value = hit[1]
    else:
      # (a stack's whole parameter read in a layer: cast once, outside the layers' loop)
      value = _outside(lambda v: v.astype(context.original_dtype), value)
  return next_getter(value)


@contextlib.contextmanager
def half_context():
  """Param storage stays fp32; reads are cast to the requested half dtype."""
  with hk.custom_creator(half_creator), hk.custom_getter(half_getter):
    yield


def wide_einsum(equation, a, b, **kwargs):
  """einsum with an fp32 accumulator for float16 operands."""
  if jnp.dtype(a.dtype) == jnp.dtype(jnp.float16):
    kwargs.setdefault('preferred_element_type', jnp.float32)
  return jnp.einsum(equation, a, b, **kwargs)


def to_half_like(x, ref):
  """Cast back to `ref`'s dtype if `wide_einsum` widened the accumulation."""
  if jnp.dtype(ref.dtype) == jnp.dtype(jnp.float16):
    return x.astype(ref.dtype)
  return x

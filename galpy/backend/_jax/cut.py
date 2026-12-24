###############################################################################
#   galpy.backend._jax.cut: an identity whose reverse pass splits a cotangent.
###############################################################################
import jax
import jax.numpy as jnp


@jax.custom_jvp
def cotangent_cut(x):
    """x, with its tangent through an identity gather, whose transpose (a
    scatter-add) is a kernel boundary that XLA keeps"""
    return x


@cotangent_cut.defjvp
def _cotangent_cut_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    flat = jnp.reshape(t, (-1,))
    n = flat.shape[0]
    if n == 1:  # (XLA removes the gather of a single element)
        flat = jnp.concatenate([flat, jnp.zeros_like(flat)])
    out = jnp.take(flat, jnp.arange(flat.shape[0]), axis=0)[:n]
    return x, jnp.reshape(out, t.shape)

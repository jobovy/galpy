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
    return x, jnp.reshape(jnp.take(flat, jnp.arange(flat.shape[0]), axis=0), t.shape)

###############################################################################
#   galpy.backend._jax.with_derivatives: jax half of
#   galpy.backend.autodiff.with_derivatives.
###############################################################################
import jax


@jax.custom_jvp
def with_derivatives(value, args, partials):
    """``value`` with d/d``args`` = ``partials``."""
    return value


@with_derivatives.defjvp
def _jvp(primals, tangents):
    _, args, partials = primals
    return with_derivatives(*primals), sum(p * t for p, t in zip(partials, tangents[1]))

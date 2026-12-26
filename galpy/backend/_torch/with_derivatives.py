###############################################################################
#   galpy.backend._torch.with_derivatives: torch half of
#   galpy.backend.autodiff.with_derivatives.
###############################################################################
import torch


class _WithDerivatives(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(value, n, *args_and_partials):
        return value.clone()

    @staticmethod
    def setup_context(ctx, inputs, output):
        partials = inputs[2 + inputs[1] :]
        ctx.save_for_backward(*partials)
        ctx.save_for_forward(*partials)

    @staticmethod
    def backward(ctx, g):
        partials = ctx.saved_tensors
        return (None, None, *(g * p for p in partials), *(None for _ in partials))

    @staticmethod
    def jvp(ctx, value, n, *tangents):
        return sum(
            p * t for p, t in zip(ctx.saved_tensors, tangents[: len(ctx.saved_tensors)])
        )


def with_derivatives(value, args, partials):
    """``value`` with d/d``args`` = ``partials``."""
    return _WithDerivatives.apply(value, len(args), *args, *partials)

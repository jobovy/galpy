###############################################################################
#   galpy.backend._torch.chunks: functions that backward evaluates again.
###############################################################################
import contextlib

import torch
from torch.utils.checkpoint import checkpoint


def recomputed(f):
    """``f`` whose intermediates backward computes again instead of storing them.

    Just ``f`` when no graph is recorded and under ``torch.func`` transforms, which
    reject the saved-tensor hooks of ``torch.utils.checkpoint``."""
    if (
        not torch.is_grad_enabled()
        or torch._C._functorch.peek_interpreter_stack() is not None
    ):
        return f

    # backward recomputes outside the caller's scope, but must see the same
    # default dtype (galpy's public methods set float64 for their internals)
    default = torch.get_default_dtype()

    @contextlib.contextmanager
    def forward_default_dtype():
        prev = torch.get_default_dtype()
        torch.set_default_dtype(default)
        try:
            yield
        finally:
            torch.set_default_dtype(prev)

    return lambda *args: checkpoint(
        f,
        *args,
        use_reentrant=False,
        context_fn=lambda: (contextlib.nullcontext(), forward_default_dtype()),
    )

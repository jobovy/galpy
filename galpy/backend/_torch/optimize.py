###############################################################################
#   galpy.backend._torch.optimize: torch half of galpy.backend.optimize.brentq.
#
#   Vectorised sign-preserving bisection (shared bisect_root) followed by the
#   one-Newton-step reparameterisation that gives exact implicit-function-theorem
#   gradients w.r.t. the parameters f closes over. See galpy.backend.optimize for
#   the math. The jax counterpart is galpy.backend._jax.optimize.
###############################################################################


def brentq_backend(
    f,
    a,
    b,
    xp,
    *,
    xtol,
    maxiter,
    width=None,
    guess=None,
    newton_steps=10,
    sections=None,
    stacked=False,
):
    """torch bracketed root of ``f`` on ``[a, b]``, differentiable in f's params.

    ``f`` is the single-argument closure ``x -> func(x, *args)`` in the
    array-api-compat torch namespace. Bisection localises the root (its value is
    piecewise-constant, so it is detached); the Newton reparameterisation

        x* = x0 - f(x0) / f'(x0),   x0 = detach(bisection root),

    keeps the forward value at the bisection root (f(x0) ~ 0) while propagating
    the exact implicit-function gradient dx*/dtheta = -(df/dtheta)/(df/dx). f'(x0)
    is computed with ``torch.autograd.grad(..., create_graph=True)`` against an
    x-slot leaf, so f'(x0) itself stays differentiable w.r.t. f's parameters and
    ``.backward()`` through x* recovers the implicit gradient. No internal jit.
    """
    import torch

    from ..optimize import bisect_root, newton_polish, section_root, sectionable

    # Bisection root, detached: its branchy comparisons carry no useful gradient,
    # so x0 is a constant w.r.t. the parameters; the Newton step restores the
    # parameter sensitivity via the implicit-function theorem.
    polished = guess is None and sectionable(a, b, sections)
    if polished:  # the secant value is machine-level already
        with torch.no_grad():
            x0, _ = section_root(
                f, a, b, xp, xtol=xtol, maxiter=maxiter, width=width, sections=sections
            )
    elif guess is None:
        with torch.no_grad():
            x0 = bisect_root(
                f, a, b, xp, xtol=xtol, maxiter=maxiter, width=width, stacked=stacked
            )
    else:
        x0 = _newton_root(f, a, b, guess, xp, newton_steps)
    x0 = x0.detach()
    if _in_functorch():
        # (inside torch.func transforms, which forbid requires_grad_ and
        # autograd.grad: df/dx by torch.func.vjp, which composes with them)
        fx0, dfdx = _f_and_slope(f, x0)
        out = newton_polish(x0, fx0, dfdx, xp)
        # (a polished root keeps its value: the step only has the derivative)
        return x0 + (out - out.detach()) if polished else out
    # f(x0) carries f's PARAMETER grad-dependence (x0 is a constant w.r.t. them).
    # When no parameter requires grad -- the plain forward, e.g. the existing
    # numpy-input test suite run under a forced backend -- there is nothing to
    # differentiate, so return the detached bisection root directly. This keeps
    # the forward output free of an autograd graph (a grad-requiring tensor would
    # break callers that do plain ``.numpy()``), while still entering the
    # implicit-function reparameterisation below whenever a parameter needs grad.
    fx0 = f(x0)

    def _needs_grad(t):
        return torch.is_tensor(t) and t.requires_grad

    # Enter the implicit-function reparam whenever differentiation is intended:
    # grad enabled AND some input requires grad -- either one of f's parameters
    # (carried by fx0) OR a bracket endpoint (d(root)/d(endpoint) is 0, but the
    # caller may still .backward() through it). Otherwise -- the plain forward,
    # e.g. the numpy-input suite under a forced backend -- return the detached
    # bisection root so callers can .numpy() it.
    if not (
        torch.is_grad_enabled()
        and (fx0.requires_grad or _needs_grad(a) or _needs_grad(b))
    ):
        if polished:
            return x0
        # Still take the Newton step, for the VALUE. Bisection alone stops at
        # the final bracket half-width (~1e-14 here), and callers that go on to
        # form sqrt(f(x0)) amplify that residual -- actionAngleVertical's Omega
        # divides by sqrt(2(E-Phi(xmax))) and turned a 4e-14 residual into a
        # 6e-10 frequency error, while jax (which always polishes) stayed at
        # 1e-13. df/dx needs autograd, so enable it locally and detach: the
        # returned tensor still carries no graph, which is what this branch is
        # for (callers here go straight to .numpy()).
        with torch.enable_grad():
            xr = x0.clone().requires_grad_(True)
            fxr = f(xr)
            (dfdx,) = torch.autograd.grad(fxr, xr, grad_outputs=torch.ones_like(fxr))
        return newton_polish(x0, fx0, dfdx.detach(), xp).detach()
    # x-slot leaf for the elementwise df/dx (a fresh copy that requires grad in
    # the x argument only; the parameters keep their own grad tracking through f).
    xr = x0.clone().requires_grad_(True)
    fxr = f(xr)
    (dfdx,) = torch.autograd.grad(
        fxr,
        xr,
        grad_outputs=torch.ones_like(fxr),
        create_graph=True,  # keep df/dx differentiable w.r.t. f's parameters
    )
    # fxr carries the parameter dependence of f(x0) (xr is detached from params);
    # dfdx carries df/dx and its parameter dependence. x0 is constant. So the
    # Newton step is differentiable w.r.t. every parameter f closes over.
    return newton_polish(x0, fxr, dfdx, xp)


def all_done(done):
    """Whether the test done of a loop holds for all elements of a batch of
    torch.func.vmap, which has no truth value itself"""
    import torch

    F = torch._C._functorch
    while F.is_functorch_wrapped_tensor(done):
        done = F.get_unwrapped(done)
    return bool(torch.all(done))


def _in_functorch():
    """True inside a torch.func transform (vmap, grad, jvp, ...), not while
    torch.compile traces (which takes the autograd path)"""
    import torch

    return (
        not torch.compiler.is_compiling()
        and torch._C._functorch.peek_interpreter_stack() is not None
    )


def _f_and_slope(f, x):
    """f(x) and the elementwise df/dx of an elementwise f, by torch.func.vjp
    (inside torch.func transforms, which compose with it)"""
    import torch

    fx, pull = torch.func.vjp(f, x)
    return fx, pull(torch.ones_like(fx))[0]


def _newton_root(f, a, b, guess, xp, steps):
    """Safeguarded Newton from ``guess`` (see optimize.newton_step_bracketed),
    df/dx by autograd on a detached x (the iterate carries no graph)."""
    import torch

    from .._namespaces import asarray_on_device, device_of
    from ..optimize import newton_step_bracketed

    def fs(x):
        if _in_functorch():
            return _f_and_slope(f, x.detach())
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            fx = f(xr)
            (dfdx,) = torch.autograd.grad(fx, xr, grad_outputs=torch.ones_like(fx))
        return fx.detach(), dfdx.detach()

    # torch.as_tensor would copy a CUDA guess/bracket to a CPU default device
    dev = device_of(guess, a, b)
    x = torch.clamp(asarray_on_device(xp, guess, dev) * 1.0, min=a, max=b).detach()
    lo = (asarray_on_device(xp, a, dev) + 0.0 * x).detach()
    hi = (asarray_on_device(xp, b, dev) + 0.0 * x).detach()
    for _ in range(steps):
        x, lo, hi = newton_step_bracketed(fs, x, lo, hi, xp)
    return x


def fixed_point_backend(func, x0, args, xp, *, xtol, maxiter):
    """torch half of optimize.fixed_point: del2 on detached args, then the
    implicit-function step when a parameter needs grad."""
    import torch

    from ..optimize import del2_iterate

    dargs = tuple(a.detach() if torch.is_tensor(a) else a for a in args)
    f = lambda x: func(x, *dargs)
    with torch.no_grad():
        p = del2_iterate(f, x0.detach() * 1.0, xp, xtol, maxiter)
    return implicit_fixed_point_step(func, p, args, xp)


def implicit_fixed_point_step(func, p, args, xp, vector=False):
    """torch half of optimize.fixed_point_implicit_step: the value at p, with
    dx*/dtheta = (dg/dtheta) / (1 - dg/dx) through g = func(p, *args) when a
    parameter needs grad (with vector, (I - dg/dx)^-1 dg/dtheta for each
    column's k x k dg/dx)"""
    import torch

    from .._namespaces import _has_torch_tangent, _in_torch_transform
    from ..optimize import nonzero_slope

    dargs = tuple(a.detach() if torch.is_tensor(a) else a for a in args)
    p = p.detach()
    g = func(p, *args)
    if not ((torch.is_grad_enabled() and g.requires_grad) or _has_torch_tangent(g)):
        return p
    if not vector and _in_torch_transform():
        slope = _f_and_slope(lambda x: func(x, *dargs), p)[1].detach()
        return p + (g - g.detach()) / nonzero_slope(1.0 - slope, xp)
    if not vector:
        with torch.enable_grad():
            xr = p.clone().requires_grad_(True)
            fx = func(xr, *dargs)
            (slope,) = torch.autograd.grad(fx, xr, grad_outputs=torch.ones_like(fx))
        return p + (g - g.detach()) / nonzero_slope(1.0 - slope, xp)
    J = columnwise_jacobian(lambda x: func(x, *dargs), p)[1]  # (n, k, k)
    eye = torch.eye(p.shape[0], dtype=p.dtype, device=p.device)
    rhs = (g - g.detach()).T[..., None]  # (n, k, 1)
    return p + torch.linalg.solve(eye - J, rhs)[..., 0].T


def columnwise_jacobian(f, p, has_aux=False):
    """torch half of optimize.columnwise_jacobian: one backward pass per
    output row (the columns are independent)"""
    import torch

    from .._namespaces import _in_torch_transform

    if _in_torch_transform():  # (where tensors cannot be made to require a gradient)
        fx, vjp, *aux = torch.func.vjp(f, p.detach(), has_aux=has_aux)
        rows = torch.eye(fx.shape[0], dtype=fx.dtype, device=fx.device)
        J = torch.stack([vjp(row[:, None].expand_as(fx))[0] for row in rows])
        J = J.detach().permute(2, 0, 1)
        return (fx.detach(), J, *(a.detach() for a in aux))

    with torch.enable_grad():
        xr = p.detach().clone().requires_grad_(True)
        out = f(xr)
        fx = out[0] if has_aux else out
        rows = [
            torch.autograd.grad(
                fx[i],
                xr,
                grad_outputs=torch.ones_like(fx[i]),
                retain_graph=True,
            )[0]
            for i in range(fx.shape[0])
        ]
    J = torch.stack(rows).permute(2, 0, 1)  # (n, m, k)
    if has_aux:
        return fx.detach(), J, out[1].detach()
    return fx.detach(), J


def columnwise_jvp(f, p, t, has_aux=False, create_graph=False):
    """torch half of optimize.columnwise_jvp: one backward pass per output
    row (the columns are independent), contracted with t"""
    import torch

    with torch.enable_grad():
        xr = p if p.requires_grad else p.detach().requires_grad_(True)
        out = f(xr)
        fx = out[0] if has_aux else out
        rate = torch.stack(
            [
                torch.sum(
                    torch.autograd.grad(
                        fx[i],
                        xr,
                        grad_outputs=torch.ones_like(fx[i]),
                        retain_graph=True,
                        create_graph=create_graph,
                    )[0]
                    * t,
                    dim=0,
                )
                for i in range(fx.shape[0])
            ]
        )
    aux = out[1] if has_aux else None
    if not create_graph:
        fx, rate = fx.detach(), rate.detach()
        if has_aux:  # (an array or a tuple of arrays)
            aux = (
                tuple(a.detach() for a in aux)
                if isinstance(aux, tuple)
                else aux.detach()
            )
    return (fx, rate, aux) if has_aux else (fx, rate)

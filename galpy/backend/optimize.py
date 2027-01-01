###############################################################################
#   galpy.backend.optimize: a backend-agnostic 1-D bracketed root finder.
#
#   ``brentq(func, a, b, args=(), xtol=...)`` mirrors the part of
#   ``scipy.optimize.brentq`` that galpy uses. The dispatch follows the data:
#
#     * numpy / Python-scalar bracket -> delegate to ``scipy.optimize.brentq``,
#       so the numpy path is BYTE-IDENTICAL to today (galpy already imports it
#       everywhere it root-finds).
#     * a jax / torch bracket -> a vectorisable, jit/grad-COMPATIBLE bracketed
#       root find: bisection (sign-change preserving, so it can never leave the
#       bracket) for a fixed schedule of halvings, then a single Newton step to
#       polish the value AND carry the parameter gradient. There is NO internal
#       jit -- galpy is jit-COMPATIBLE; users wrap their own galpy-using code.
#
#   DIFFERENTIABILITY (the point of the backend path). The root x* of
#   f(x; theta) = 0 depends on the parameters theta that f closes over. The
#   implicit function theorem gives the exact sensitivity
#
#       dx*/dtheta = -(df/dtheta) / (df/dx)        (evaluated at x*),
#
#   but bisection's branchy comparisons carry no usable gradient. We recover the
#   exact implicit-diff gradient with the standard ONE-NEWTON-STEP
#   REPARAMETERISATION: with x0 = stop_gradient(x*_bisection),
#
#       x* = x0 - f(x0; theta) / (df/dx)(x0; theta).
#
#   The forward value is unchanged (f(x0) ~ 0 at the bisection root, so the
#   correction is ~0), while differentiating the closed form -- x0 is a constant
#   w.r.t. theta and f(x0) ~ 0 -- yields
#
#       dx*/dtheta = -(df/dtheta)(x0) / (df/dx)(x0) + O(f(x0)),
#
#   i.e. exactly the implicit-function-theorem sensitivity. (df/dx)(x0) is
#   obtained by the backend's own autodiff -- jax.jvp for jax, a tiny
#   autograd-graph derivative for torch -- so no hand-coded df/dx is needed and
#   the gradient flows to every theta f closes over. This is mathematically the
#   same as a jax.custom_jvp / torch.autograd.Function implementing the implicit
#   theorem, but written so it composes with both backends' AD transparently.
#
#   SCOPE: this is a FIRST-ORDER construction. The forward value sits at the
#   bisection root and x0 is stop_gradient/detached, so the FIRST derivative
#   dx*/dtheta is exact (implicit-function theorem) and composes with jit/vmap,
#   but SECOND and higher derivatives are NOT recovered (jax returns 0; torch
#   reports the tensor as unused). galpy's root-finding call sites need only the
#   first-order sensitivity; a Hessian through x* would require a true
#   custom_jvp differentiating the implicit relation a second time.
###############################################################################
import math

import numpy

from ._namespaces import (
    concretely_true,
    is_backend_array,
    like,
    name_of_namespace,
    namespace_from_arrays,
    prefer_backend_namespace,
    sign,
    stop_gradient,
    to_host,
    under_jax_trace,
    under_trace,
)

# Default bracketing tolerance (matches scipy.optimize.brentq's xtol default, so
# the backend path converges to the same neighbourhood as the numpy path).
_XTOL = 2e-12
_MAXITER = 100
# sections per step of a concrete single-root bracket (eager cost is per dispatch,
# not per point: 513 points cost about one, and shrink the bracket 512x)
_SECTIONS = 512
# elements per stacked call of a function that cost about as much as one
# unstacked call does, eagerly (its dispatch): bisect_root(stacked=True), and
# iterate_ladder's blocks (up to 16x that)
_STACK_SIZE = 4096


def brentq(
    func,
    a,
    b,
    args=(),
    xtol=_XTOL,
    rtol=None,
    maxiter=_MAXITER,
    bracket_width=None,
    guess=None,
    newton_steps=10,
    elementwise=False,
    stacked=False,
):
    """Find a root of ``func`` in the bracket ``[a, b]`` (backend-agnostic).

    A drop-in for the subset of ``scipy.optimize.brentq`` galpy uses:
    ``brentq(func, a, b, args=(), xtol=...)``.

    Parameters
    ----------
    func : callable
        ``func(x, *args) -> scalar/array``. Must change sign on ``[a, b]``.
        For the backend (jax/torch) path it must be written in the array
        namespace (so it is differentiable); for the numpy path it is whatever
        ``scipy.optimize.brentq`` accepts.
    a, b : scalar or backend array
        The bracket endpoints, with ``func(a)`` and ``func(b)`` of opposite
        sign. Their type selects the backend: numpy/Python scalars route to
        scipy (byte-identical); a jax/torch array routes to the in-backend
        bisection + Newton-polish, and gradients flow w.r.t. any parameters
        ``func`` closes over.
    args : tuple, optional
        Extra arguments forwarded to ``func`` as ``func(x, *args)``.
    xtol : float, optional
        Absolute bracket tolerance (default ``2e-12``, scipy's default). On the
        backend path it sets the number of bisection halvings (enough to shrink
        the initial bracket below ``xtol``) before the Newton polish.
    rtol : float, optional
        Accepted for signature compatibility with ``scipy.optimize.brentq``;
        forwarded to scipy on the numpy path, ignored on the backend path
        (which converges in absolute bracket width then Newton-polishes).
    maxiter : int, optional
        Maximum number of bisection iterations on the backend path / forwarded
        to scipy on the numpy path (default 100).
    bracket_width : float, optional
        A static (Python float) upper bound on ``|b - a|`` for the backend path.
        The halving count is read off the bracket's width, which a TRACED bracket
        (jit, torch.compile) does not have, so it falls back to ``maxiter``;
        a caller whose bracket width is structural (e.g. ``[0, 2 pi]``) passes
        it here to keep the traced schedule as short as the eager one. Ignored
        on the numpy path.
    guess : backend array, optional
        A starting point close to the root (backend path only). Replaces the
        bisection by ``newton_steps`` safeguarded Newton steps from ``guess``
        (a step leaving the shrinking bracket falls back to its midpoint; a
        converged point is frozen), with ``df/dx`` from the backend's autodiff
        -- a handful of ``func`` evaluations instead of ~43 halvings when the
        guess is good. The final implicit-function step is unchanged.
    newton_steps : int, optional
        Number of safeguarded Newton steps from ``guess`` (default 10).
    elementwise : bool, optional
        ``func`` acts elementwise on ``x`` (an array of ``x`` gives the array of
        residuals). A concrete single-root bracket then takes 512-sections, each
        one ``func`` call, instead of ~43 halvings (see ``section_root``).
    stacked : bool, optional
        ``func`` also accepts points stacked along a new leading axis: the
        eager backend bisection then takes several halvings per call (see
        ``bisect_root``).

    Returns
    -------
    scalar or backend array
        The root. numpy -> a Python float (scipy). jax/torch -> a backend array
        differentiable w.r.t. ``func``'s parameters via the implicit function
        theorem.
    """
    # Follow the data: the bracket endpoints (and any array in args) decide.
    if not (
        is_backend_array(a) or is_backend_array(b) or any(map(is_backend_array, args))
    ):
        if any(isinstance(v, numpy.ndarray) and v.ndim > 0 for v in (a, b, *args)):
            # numpy ARRAY brackets (the disk-DF samplers' vectorised radial
            # problems): scipy's brentq is scalar-only, so the shared
            # fixed-schedule bisection runs on numpy; no polish, there is
            # nothing to differentiate and the bracket ends below xtol
            f = (lambda x: func(x, *args)) if args else func
            return bisect_root(
                f, a, b, numpy, xtol=xtol, maxiter=maxiter, width=bracket_width
            )
        from scipy import optimize as _sopt

        kw = {} if rtol is None else {"rtol": rtol}
        return _sopt.brentq(func, a, b, args=args, xtol=xtol, maxiter=maxiter, **kw)
    # (the data's namespace, also under another forced backend)
    xp = namespace_from_arrays((a, b, *args))
    name = getattr(xp, "__name__", "")
    f = (lambda x: func(x, *args)) if args else func
    if "jax" in name:
        from ._jax.optimize import brentq_backend as _bk
    else:  # array_api_compat.torch
        from ._torch.optimize import brentq_backend as _bk
    return _bk(
        f,
        a,
        b,
        xp,
        xtol=xtol,
        maxiter=maxiter,
        width=bracket_width,
        guess=guess,
        newton_steps=newton_steps,
        sections=_SECTIONS if elementwise else None,
        stacked=stacked,
    )


def fixed_point(func, x0, args=(), xtol=1e-8, maxiter=500):
    """``x = func(x, *args)`` by del2 (Steffensen) iteration (backend-agnostic).

    Drop-in for ``scipy.optimize.fixed_point`` (default ``method='del2'``).
    numpy/Python ``x0`` and ``args`` delegate to scipy (byte-identical); a
    jax/torch one runs scipy's iteration in the namespace on DETACHED ``args``
    (same updates, same joint stopping rule), then one implicit-function step

        x* = p + (g(p) - stop_gradient(g(p))) / (1 - dg/dx(p)),  g = func(., *args),

    which leaves the value at the iterate ``p`` and gives the exact first-order
    dx*/dtheta for every parameter in ``args``. ``func`` must act elementwise in
    ``x`` (diagonal Jacobian) and take its parameters through ``args``, not a
    closure, so the iteration can detach them.
    """
    if not (is_backend_array(x0) or any(map(is_backend_array, args))):
        from scipy import optimize as _sopt

        return _sopt.fixed_point(func, x0, args=args, xtol=xtol, maxiter=maxiter)
    xp = prefer_backend_namespace(x0, *args)
    from ._coerce import coerce_coords

    x0, *args = coerce_coords(xp, x0, *args)  # numpy ones lifted
    if name_of_namespace(xp) == "jax":
        from ._jax.optimize import fixed_point_backend as _bk
    else:  # array_api_compat.torch
        from ._torch.optimize import fixed_point_backend as _bk
    return _bk(func, x0, args, xp, xtol=xtol, maxiter=maxiter)


def fixed_point_implicit_step(func, p, args=(), vector=False):
    """The implicit-function step of :func:`fixed_point` at a converged iterate
    ``p`` of ``x = func(x, *args)``, for an iteration the caller ran itself on
    derivative-free ``args``: the value stays at ``p``, and ``dx*/dtheta`` is
    the exact first-order one for every parameter in ``args``. ``func`` acts
    elementwise in ``x``; with ``vector``, ``p`` is (k, n), n independent
    fixed points of k unknowns (``func`` mixes the k only within a column),
    and the step solves with each column's k x k Jacobian. numpy ``p`` and
    ``args`` give ``p`` back."""
    if not (is_backend_array(p) or any(map(is_backend_array, args))):
        return p
    xp = prefer_backend_namespace(p, *args)
    if name_of_namespace(xp) == "jax":
        from ._jax.optimize import implicit_fixed_point_step as _bk
    else:  # array_api_compat.torch
        from ._torch.optimize import implicit_fixed_point_step as _bk
    return _bk(func, p, args, xp, vector=vector)


def columnwise_jacobian(f, p, has_aux=False):
    """The Jacobians of n independent functions of k unknowns each, one per
    column of the backend array p (k, n): f(p) is (m, n), column j a
    function of column j of p alone. Returns f(p) and the Jacobians (n, m,
    k), derivative-free (with has_aux, f returns (value, aux), aux an array,
    and aux is returned too): the k forward passes batched in jax, m
    backward passes in torch"""
    xp = prefer_backend_namespace(p)
    if name_of_namespace(xp) == "jax":
        from ._jax.optimize import columnwise_jacobian as _bk
    else:  # array_api_compat.torch
        from ._torch.optimize import columnwise_jacobian as _bk
    return _bk(f, p, has_aux=has_aux)


def columnwise_jvp(f, p, t, has_aux=False, create_graph=False, reverse=False):
    """The directional derivatives of n independent functions of k unknowns
    each, one per column of the backend array p (k, n): f(p) is (m, n),
    column j a function of column j of p alone, differentiated in the
    direction of column j of t (k, n). Returns f(p) and the derivatives (m,
    n) (with has_aux, f returns (value, aux), aux an array or a tuple of
    arrays, and aux is returned too). jax: one forward pass, differentiable,
    or with reverse m backward passes (for an f that only differentiates
    backward, such as the C-STM; reverse=None: whichever f allows, and for
    such an f differentiating the derivatives raises); torch: m backward
    passes, whose graph is kept (for derivatives of the result) with
    create_graph"""
    xp = prefer_backend_namespace(p)
    if name_of_namespace(xp) == "jax":
        from ._jax.optimize import columnwise_jvp as _bk

        return _bk(f, p, t, has_aux=has_aux, reverse=reverse)
    from ._torch.optimize import columnwise_jvp as _bk  # array_api_compat.torch

    return _bk(f, p, t, has_aux=has_aux, create_graph=create_graph)


def del2_step(f, p0, xp):
    """One scipy ``fixed_point`` del2 update: ``(p, relerr)``, branch-free."""
    p1 = f(p0)
    p2 = f(p1)
    d = p2 - 2.0 * p1 + p0
    one = xp.ones_like(d)
    p = xp.where(d != 0, p0 - (p1 - p0) ** 2 / xp.where(d != 0, d, one), p2)
    relerr = xp.where(p0 != 0, (p - p0) / xp.where(p0 != 0, p0, one), p)
    return p, relerr


def del2_iterate(f, p0, xp, xtol, maxiter):
    """scipy's eager del2 loop: stop once EVERY element's relerr < xtol."""
    for _ in range(maxiter):
        p, relerr = del2_step(f, p0, xp)
        if bool(xp.all(xp.abs(relerr) < xtol)):
            return p
        p0 = p
    raise RuntimeError(f"Failed to converge after {maxiter} iterations, value is {p}")


def newton_step_bracketed(f_and_slope, x, lo, hi, xp):
    """One safeguarded Newton step for a root of an increasing-or-decreasing f
    on the bracket ``[lo, hi]`` (elementwise, branch-free).

    ``f_and_slope(x) -> (f(x), df/dx(x))``. The bracket shrinks around the root
    (by the sign of f, which must change sign on it); a Newton step that leaves
    it -- or is not finite -- is replaced by the bracket's midpoint, and a point
    whose residual or step is at round-off is frozen (stepping a converged point
    can only move it off the root). Returns the updated ``(x, lo, hi)``.
    """
    import numpy

    eps = numpy.finfo(float).eps
    fx, dfx = f_and_slope(x)
    step = fx / dfx
    conv = (xp.abs(fx) < 8.0 * eps * (1.0 + xp.abs(x))) | (
        xp.abs(step) <= 4.0 * eps * (1.0 + xp.abs(x))
    )
    below = fx * sign(xp, dfx) < 0.0  # root is above x
    lo = xp.where(below, x, lo)
    hi = xp.where(below, hi, x)
    new = x - step
    bad = ~xp.isfinite(new) | (new < lo) | (new > hi)
    return xp.where(conv, x, xp.where(bad, 0.5 * (lo + hi), new)), lo, hi


def n_bisect_steps(a, b, xtol, maxiter, width=None):
    """Number of bisection halvings to shrink ``[a, b]`` below ``xtol``.

    A fixed schedule (no data-dependent early-out) keeps the backend bisection
    jit-/vmap-compatible: ``ceil(log2(width / xtol))`` halvings bring the bracket
    half-width below ``xtol``, capped at ``maxiter``. ``a, b`` may be arrays; the
    widest bracket sets the count so every element is converged.

    The count is a *structural* (Python int) quantity: a jit/grad TRACER carries
    no concrete width, so probing it would raise (the bracket value is abstract
    when differentiating w.r.t. an endpoint). In that case -- and on any read
    failure -- fall back to the full ``maxiter`` schedule, which is correct
    (more halvings only tighten the bracket) and fully jit-compatible.
    """
    import math

    import numpy

    if width is not None:  # the caller's static bound (see brentq's bracket_width)
        width = float(width)
    else:
        try:
            # to_host: a CUDA bracket's width is read as a CPU one's
            width = float(
                numpy.max(
                    numpy.abs(numpy.asarray(to_host(b)) - numpy.asarray(to_host(a)))
                )
            )
        except Exception:
            # Traced (abstract) bracket under jit/grad: no concrete width.
            return min(maxiter, _MAXITER)
    if not width > 0.0 or not xtol > 0.0:  # pragma: no cover - degenerate bracket
        return min(maxiter, _MAXITER)
    n = int(math.ceil(math.log2(width / xtol))) + 1
    return max(1, min(n, maxiter))


def bisect_step(lo, hi, slo, f, xp):
    """One sign-preserving bisection halving of ``[lo, hi]`` (branch-free).

    Returns the updated ``(lo, hi)``. Root in ``[lo, mid]`` iff ``f(mid)`` keeps
    the sign of ``f(lo)`` on ``[mid, hi]`` (``sign(f(mid)) == slo`` -> the sign
    change is in ``[mid, hi]``: move ``lo`` up). The shared per-step kernel so the
    Python-loop (eager/torch) and the jax ``lax.fori_loop`` body run identical
    arithmetic.
    """
    mid = 0.5 * (lo + hi)
    same = sign(xp, f(mid)) == slo
    return xp.where(same, mid, lo), xp.where(same, hi, mid)


def iterate_bracket(step, x0, n):
    """Run ``x = step(x)`` ``n`` times -- a fixed-schedule, branch-free bracket
    expansion/contraction where ``step`` is a single ``xp.where`` update over the
    physics closure ``f``.

    Eager Python loop (numpy / torch / jax outside a trace) -> bit-identical to
    the hand-written loop. Under a jax trace, a ``lax.fori_loop`` over the same
    ``step`` so the ``n`` embedded copies of ``f`` do NOT unroll into the jaxpr
    (mirrors the bisection rolling; eager stays ~9x faster than ``fori_loop``).
    """
    if under_jax_trace(x0):
        import jax

        return jax.lax.fori_loop(0, n, lambda _, x: step(x), x0)
    for _ in range(n):
        x1 = step(x0)
        # a step that moves nothing is a fixed point: every later step is the
        # same no-op, so stopping is exact (each step is an eager dispatch)
        if (
            type(x1) is type(x0)
            and not under_trace(x1)
            and bool((namespace_from_arrays((x1,)) or numpy).all(x1 == x0))
        ):
            return x1
        x0 = x1
    return x0


def iterate_to_fixed_point(step, x0, n, done=None, done_first=False):
    """Run ``x = step(x)`` until a step leaves ``x`` unchanged, at most ``n``
    times -- for an iteration whose ``step`` freezes the converged elements
    (``xp.where(converged, x, update)``), so that the fixed point is reached
    exactly once every element has converged. With ``done``, until
    ``done(x)`` holds instead (a state that carries its own convergence mask:
    no step to confirm the fixed point); with ``done_first`` also before the
    first step, so that none runs when ``done(x0)`` holds (under
    ``jax.vmap``, where a ``cond`` would run its branch for every element,
    a loop whose test fails for all of them runs no step at all).

    Unlike :func:`iterate_bracket`, whose traced form runs all ``n`` steps (a
    ``lax.fori_loop``), this one stops at convergence under a jax trace too (a
    ``lax.while_loop``): a Newton iteration that converges in ~8 steps against
    a safety cap of 100 then costs ~8. ``step`` must not carry a derivative
    (stop_gradient its outputs): a ``while_loop`` is not reverse-
    differentiable, and the caller's final implicit-function step supplies the
    derivative. Eager, and under ``torch.compile`` (whose dynamo reads the
    convergence test off the example values), a Python loop that stops there;
    under ``torch.func.vmap``, when the test holds for the whole batch.
    """
    if under_jax_trace(x0):
        from ._jax.optimize import iterate_to_fixed_point as _bk

        return _bk(step, x0, n, done, done_first)
    xp = namespace_from_arrays((x0,)) or numpy
    is_true = concretely_true
    if name_of_namespace(xp) == "torch":
        from ._torch.optimize import _in_functorch, all_done

        if _in_functorch():
            is_true = all_done
    if done_first and is_true(done(x0)):
        return x0
    for _ in range(n):
        x1 = step(x0)
        if is_true(xp.all(x1 == x0) if done is None else done(x1)):
            return x1
        x0 = x1
    return x0


def iterate_ladder(ok, x0, factor, n):
    """The first rung of ``x0, x0 * factor, (x0 * factor) * factor, ...`` (at
    most ``n`` steps) at which the elementwise ``ok`` fails, else the n-th:
    :func:`iterate_to_fixed_point` of the step that multiplies by ``factor``
    while ``ok`` holds (no derivative). Eager on jax/torch, blocks of rungs
    (each the previous times ``factor``, as the steps compute them; a fixed
    number, which eager jax compiles once) are checked by ONE call of ``ok``
    on the rungs stacked along a new leading axis, which ``ok`` must accept:
    eager cost is per call, and a ladder takes as many steps as its longest
    point does."""
    xp = namespace_from_arrays((x0,)) or numpy
    x0 = stop_gradient(x0)

    def step(x):
        return stop_gradient(xp.where(ok(x), x * factor, x))

    if not is_backend_array(x0) or under_trace(x0):
        return iterate_to_fixed_point(step, x0, n)
    b = 16 if math.prod(x0.shape) <= _STACK_SIZE else 4
    idx = like(x0, numpy.arange(float(b)).reshape((-1,) + (1,) * x0.ndim))
    out, done, rung = x0, x0 != x0, x0
    for k in range(0, n + 1, b):
        rungs = [rung]
        for _ in range(b - 1):
            rungs.append(rungs[-1] * factor)
        stacked = xp.stack(rungs)
        # (the rungs that are ok before the first that is not: b if none;
        # the n-th rung ends the ladder)
        # (as floats without astype: also for the torch module itself)
        ok_ = ok(stacked) & (idx < n - k)
        keep = xp.cumprod(xp.where(ok_, 1.0 + 0.0 * stacked, 0.0 * stacked), axis=0)
        j = xp.sum(keep, axis=0)
        first = xp.sum(xp.where(idx == j, stacked, 0.0 * x0), axis=0)
        out = xp.where(~done & (j < b), first, out)
        done = done | (j < b)
        if concretely_true(xp.all(done)):
            break
        rung = rungs[-1] * factor
    return out


def sectionable(a, b, sections):
    """``section_root`` applies: sections asked for, a concrete single root."""
    return (
        bool(sections)
        and math.prod(numpy.shape(a)) == 1
        and numpy.shape(a) == numpy.shape(b)
        and not under_trace(a, b)
    )


def section_root(f, a, b, xp, *, xtol, maxiter, width=None, sections=_SECTIONS):
    """A concrete single root of an elementwise ``f`` on ``[a, b]`` by
    ``sections``-sections: each step is ONE ``f`` call on the bracket's
    ``sections + 1`` points (eager cost is per call, not per point), keeping the
    first sub-interval with the sign change, as ``bisect_step`` does; a secant
    step on the final ~1e-14-wide bracket then gives a machine-level root.

    Returns ``(root, f at the final bracket's low end)``; the latter says whether
    ``f`` is traced (it closes over a differentiated parameter)."""
    shape = numpy.shape(a)
    lo = xp.reshape(xp.asarray(a) * 1.0, ())
    hi = xp.reshape(xp.asarray(b) * 1.0, ())
    frac = like(lo, numpy.arange(sections + 1, dtype=float) / sections)
    n = n_bisect_steps(a, b, xtol, maxiter, width=width)
    slo = None
    for _ in range(-(-n // int(math.log2(sections)))):
        pts = lo + (hi - lo) * frac
        fv = xp.reshape(f(xp.reshape(pts, (-1,) + shape)), (-1,))
        if slo is None:
            slo = sign(xp, fv[0])
        same = xp.astype(sign(xp, fv) == slo, xp.int64)
        # the first point past the sign change (the last point if none is)
        j = xp.clip(xp.sum(xp.cumprod(same, axis=0)), 1, sections)
        lo, hi, flo, fhi = pts[j - 1], pts[j], fv[j - 1], fv[j]
    df = fhi - flo
    x = lo - flo * (hi - lo) / xp.where(df != 0.0, df, 1.0)
    x = xp.where(df != 0.0, xp.clip(x, lo, hi), 0.5 * (lo + hi))
    return xp.reshape(x, shape), flo


def bisect_levels(lo, hi, slo, f, xp, levels, walk=None):
    """``walk`` (default: ``levels``) steps of :func:`bisect_step` with ONE
    call of ``f``: on the ``2**levels - 1`` midpoints that ``levels`` steps can
    reach, each computed by bisect_step's arithmetic from its own bracket's
    ends, stacked along a new leading axis (which ``f`` must accept
    elementwise; a fixed ``levels`` keeps that shape fixed, which eager jax
    compiles once); the same steps are then taken on their signs, so the
    bracket is bit-for-bit bisect_step's. ``walk`` may also hold one number
    of steps for each row along the leading axis of ``lo``."""
    nodes = [lo, hi]
    for _ in range(levels):
        finer = [nodes[0]]
        for left, right in zip(nodes[:-1], nodes[1:]):
            finer += [0.5 * (left + right), right]
        nodes = finer
    stacked = xp.stack(nodes)
    same = sign(xp, f(stacked[1:-1])) == slo
    k = 2**levels
    # (what the steps share, once: each index or slice is a dispatch)
    idx, sidx = like(
        lo,
        *(numpy.arange(m).reshape((-1,) + (1,) * lo.ndim) for m in (k + 1.0, k - 1.0)),
    )
    zero = xp.zeros_like(lo)

    def at(t, ix, i):  # t[i] for each point's own index i
        return xp.sum(xp.where(ix == i, t, zero), axis=0)

    same = xp.where(same, 1.0 + 0.0 * lo, 0.0 * lo)
    ilo, ihi = 0.0 * lo, 0.0 * lo + k
    walks = walk if isinstance(walk, list) else None
    steps = levels if walk is None else (walk if walks is None else max(walks))
    for step in range(steps):
        mid = 0.5 * (ilo + ihi)
        up = at(same, sidx, mid - 1.0) > 0.5
        new = xp.where(up, mid, ilo), xp.where(up, ihi, mid)
        ilo, ihi = _rows_step(xp, (ilo, ihi), new, walks, step)
    return at(stacked, idx, ilo), at(stacked, idx, ihi)


def _rows_step(xp, old, new, ns, step):
    """new, except in the rows along the leading axis whose number of steps
    in ns (None: none ends) is reached before this step: old there"""
    if ns is None or min(ns) > step:
        return new
    on = like(
        old[0], numpy.reshape([m > step for m in ns], (-1,) + (1,) * (old[0].ndim - 1))
    )
    return tuple(xp.where(on, n, o) for n, o in zip(new, old))


def bisect_root(f, a, b, xp, *, xtol, maxiter, width=None, stacked=False, rows=False):
    """Vectorised, sign-preserving bisection root of ``f`` on ``[a, b]`` in ``xp``.

    Runs a FIXED schedule of ``n_bisect_steps`` halvings (no data-dependent
    branch, so it vmaps/jits cleanly) and returns the final bracket midpoint.
    Branch-free per step (``xp.where`` on sign agreement), so it vectorises over
    array brackets and can never leave the bracket. The returned value carries no
    meaningful gradient (the comparisons are piecewise-constant); the caller
    reparameterises it through one Newton step for the implicit-function
    gradient. Shared by both backend paths so the logic lives in one place.

    This is the eager Python-loop form (torch, and jax outside a trace); the jax
    path swaps in a ``lax.fori_loop`` over the same ``bisect_step`` only when
    tracing (see ``_jax.optimize``), keeping the jaxpr small under the user's jit.

    ``f`` must change sign on ``[a, b]`` (``f(a)``, ``f(b)`` opposite sign), as
    for ``scipy.optimize.brentq``; same-sign brackets are a caller error and
    return a midpoint without a guarantee.

    With ``stacked``, ``f`` accepts points stacked along a new leading axis,
    and eager jax/torch take several halvings per call of ``f``
    (:func:`bisect_levels`: the same bracket, bit for bit) while the points
    stacked stay below ``_STACK_SIZE`` elements; eager cost is per call.

    With ``rows``, each row along the leading axis of ``a`` and ``b`` is a
    bisection of its own, with its own number of halvings: each row's root as
    bisect_root's on that row alone, for one call of ``f`` per step.
    """
    # Under a jax trace (jit/grad/vmap), roll the fixed halving schedule into a
    # lax.fori_loop so the n copies of f do not unroll into the jaxpr. This makes
    # DIRECT callers jit-fast too -- notably the Staeckel umin/umax/vmin turning
    # points, which call bisect_root straight (not via brentq). Eager keeps the
    # Python loop (bit-identical, ~9x faster than fori_loop).
    if under_jax_trace(a, b):
        from ._jax.optimize import _bisect_root

        return _bisect_root(f, a, b, xp, xtol=xtol, maxiter=maxiter, width=width)
    # Anchor on the inputs (device/dtype); * 1.0 promotes integer brackets.
    # (backend arrays as they are: torch warns when asarray copies a tensor
    # that requires a gradient)
    lo = (a if is_backend_array(a) else xp.asarray(a)) * 1.0
    hi = (b if is_backend_array(b) else xp.asarray(b)) * 1.0
    slo = sign(xp, f(lo))  # sign of f at the low endpoint
    ns = (
        [n_bisect_steps(a[i], b[i], xtol, maxiter, width=width) for i in range(len(a))]
        if rows
        else None
    )
    n = n_bisect_steps(a, b, xtol, maxiter, width=width) if ns is None else max(ns)
    levels = 1
    if stacked and is_backend_array(lo) and not under_trace(lo):
        levels = int(math.log2(_STACK_SIZE / max(1, math.prod(lo.shape)) + 1))
        levels = max(1, min(levels, 5))
    if levels == 1:
        for step in range(n):
            lo, hi = _rows_step(xp, (lo, hi), bisect_step(lo, hi, slo, f, xp), ns, step)
        return 0.5 * (lo + hi)
    for done in range(0, n, levels):
        walk = (
            min(levels, n - done)
            if ns is None
            else [min(levels, max(0, m - done)) for m in ns]
        )
        lo, hi = bisect_levels(lo, hi, slo, f, xp, levels, walk)
    return 0.5 * (lo + hi)


def nonzero_slope(d, xp):
    """Sanitise a Newton denominator so ``1 / d`` is always finite.

    Two ill-posed cases, both of which occur:

    * a **vanishing** ``df/dx`` -- a tangential crossing, where the root is
      genuinely ill-conditioned. Floor ``|d|`` at a tiny epsilon, keeping the
      sign, rather than emit inf.
    * a **non-finite** ``df/dx``. ``f`` can be perfectly finite at the root and
      still hand back a NaN derivative: an unguarded ``xp.where`` dead branch is
      evaluated eagerly, so ``f(x0)=0`` with ``df/dx=nan``. That nan flowed
      through the Newton step and out into caller results -- it reached
      dehnendf's sampled radii as a nan mean. Substitute a unit slope; since
      ``f(x0)`` is ~0 at the bisection root, the polish then degrades to a no-op
      instead of destroying the answer.

    The NaN case is torch-only in practice: torch takes df/dx in reverse mode,
    where ``where``'s backward masks with zero and ``0 * nan`` is nan, while jax
    uses ``jax.jvp`` and forward mode simply selects the live tangent (measured
    -- jax returns the right root on the same input either way). It is guarded
    for both anyway, because which mode a backend uses is not something callers
    of a root-finder should have to know.

    Shared rather than duplicated: the jax and torch halves carried verbatim
    copies of this. Both ``xp.where`` sides are evaluated eagerly and every
    branch here stays finite, so this is itself dead-branch safe.
    """
    ones = xp.ones_like(d)
    d = xp.where(xp.isfinite(d), d, ones)
    sign = xp.where(d >= 0, ones, -ones)
    return sign * xp.maximum(xp.abs(d), 1e-300 * ones)


def newton_polish(x0, fx0, dfdx, xp):
    """One safeguarded Newton step from the bisection root ``x0``.

    The polish exists to buy precision the bracket cannot: bisection stops at
    the final half-width, and callers that go on to form ``sqrt(f(root))``
    amplify that residual. But it must never make the answer WORSE than the
    root it is polishing, and there are two ways it can:

    * ``df/dx`` non-finite or vanishing -- handled by :func:`nonzero_slope`;
    * ``f(x0)`` itself non-finite. This happens for real. dehnendf's sampler
      evaluates ``sqrt(2(E - Phi) - L^2/x^2)``, which goes imaginary for some
      draws, so ``f(x0)`` is nan while bisection -- which only ever consumes
      SIGNS of ``f`` -- still returned a usable bracket root. Subtracting a nan
      step then destroyed a root that was fine.

    So: take the step only where it is finite, and keep ``x0`` elsewhere. The
    guard is on the STEP rather than on the result so that the fallback branch
    never has a nan flowing into it.
    """
    # (no step at a double root: the derivatives of 1 / slope overflow there)
    flat = xp.abs(dfdx) < 1e-150
    step = fx0 / nonzero_slope(xp.where(flat, xp.ones_like(dfdx), dfdx), xp)
    step = xp.where(flat, xp.zeros_like(step), step)
    return x0 - xp.where(xp.isfinite(step), step, xp.zeros_like(step))

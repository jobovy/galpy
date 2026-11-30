###############################################################################
#   galpy.backend.interpolate: backend-agnostic interpolation.
#
#   numpy stays byte-identical to the scipy splines (the numpy code paths call
#   the fitted scipy spline / RectBivariateSpline.ev directly, never the xp
#   evaluators here); jax/torch evaluate the same piecewise polynomials natively
#   so the result is exactly autodifferentiable. Two complementary capabilities:
#
#     mode 1 (frozen, eval-point-differentiable): a scipy spline fitted once at
#       setup is converted to a power-basis piecewise-polynomial table
#       (``spline_to_ppoly`` / ``rect_bivariate_to_ppoly``); ``eval_ppoly`` /
#       ``eval_rect_ppoly`` then evaluate it through namespace ops, so the value
#       is differentiable w.r.t. the EVALUATION POINT. This is what backs
#       interpSphericalPotential and interpRZPotential.
#
#     mode 2 (in-backend construction, y-differentiable): ``cubic_spline_coeffs``
#       builds the piecewise-cubic coefficients from (x, y) ENTIRELY in xp (a
#       tridiagonal solve by parallel cyclic reduction), so the spline is
#       differentiable w.r.t. the y-VALUES (interpax / jax-cosmo style). This is
#       what lets d(orbit)/d(param) flow through a parameter-dependent table
#       (e.g. the dynamical-friction sigma_r(r) table). ``interp_linear`` is the
#       trivially-differentiable degree-1 option (``linear_spline_coeffs`` its
#       coefficient table).
#
#   Every ``xp.where`` here dead-branch-guards both sides (the namespaces
#   evaluate both branches eagerly): the unused branch's argument is clamped
#   into a safe region so no inf/nan poisons reverse-mode autodiff, exactly as
#   in galpy.backend.special._fallback.bessel_k._k01.
#
#   NO internal jit: these functions are jit-COMPATIBLE (pure namespace ops,
#   Python-level loops over the *static* polynomial degree only), so a caller
#   may jit their galpy-using code; galpy never jits internally.
###############################################################################
import itertools
import warnings

import numpy
from scipy import interpolate as _scipy_interpolate
from scipy import ndimage as _scipy_ndimage

from ..util import galpyWarning
from ._namespaces import (
    asarray_on_device,
    device_of,
    is_backend_array,
    name_of_namespace,
    picklable_state,
    prefer_backend_namespace,
    requires_backend_grad,
    restore_state,
    searchsorted,
    to_host,
    under_trace,
)
from ._resolver import get_namespace

__all__ = [
    "spline_to_ppoly",
    "eval_ppoly",
    "cubic_spline_coeffs",
    "linear_spline_coeffs",
    "eval_cubic",
    "interp_linear",
    "cubic_bspline_kernel",
    "interp1d_clamped",
    "interp_bilinear",
    "rect_bivariate_to_ppoly",
    "native_rect_cubic_coeffs",
    "eval_rect_ppoly",
    "spline_filter",
    "map_coordinates",
    "MapCoordinates",
    "Spline1D",
    "Spline2D",
    "make_smoothing_spline",
    "smoothing_spline",
]


###############################################################################
#   (1) Frozen 1D piecewise-power evaluator (promoted from
#       interpSphericalPotential.py; VERBATIM, plus an ``extrapolate`` knob).
###############################################################################
def spline_to_ppoly(spl):
    """Convert a FITPACK spline to de-duplicated piecewise-power coefficients.

    Returns ``(x, c)`` with ``x`` the distinct breakpoints (shape ``(m+1,)``)
    and ``c`` the power-basis coefficients (shape ``(k+1, m)``) such that on
    ``x[i] <= r < x[i+1]`` the spline is ``sum_j c[j, i] * (r - x[i])**(k-j)``.
    This is the exact piecewise-polynomial representation of the spline (scipy's
    ``PPoly.from_spline``), with the zero-width intervals coming from FITPACK's
    repeated boundary knots dropped so that interval lookup by ``searchsorted``
    is unambiguous. Called once at setup (init-time numpy/scipy is fine); the
    coefficients then feed the backend-agnostic ``eval_ppoly`` below.
    """
    ppoly = _scipy_interpolate.PPoly.from_spline(spl._eval_args)
    keep = numpy.diff(ppoly.x) > 0.0
    return numpy.append(ppoly.x[:-1][keep], ppoly.x[-1]), ppoly.c[:, keep]


def _take(xp, a, idx, axis=0):
    """``a[..., idx, ...]`` along ``axis``, written so torch survives
    ``vmap(grad(...))``.

    Plain ``a[idx]`` with a *computed* index is fine under vmap alone and under
    grad alone, but raises inside the composition that autodiff.py builds for
    the fE chain. ``take`` is batched correctly; the reshape carries 0-d ``idx``
    (one scalar per vmap element) through, since ``take`` wants a 1-D index.

    ``axis=1`` is how ``eval_ppoly`` pulls all of a piecewise polynomial's
    coefficient rows in ONE gather: on jax a gather is ~300 us of eager dispatch,
    so four of them cost more than the rest of the evaluation put together.
    """
    if xp is numpy:
        # numpy stays on the original expression: take() on a 0-d index returns
        # a 0-d ARRAY where a[idx] returns a numpy SCALAR, and callers here
        # (interpSphericalPotential._revaluate) depend on the scalar.
        return a[idx] if axis == 0 else a[(slice(None),) * axis + (idx,)]
    # xp may be the RAW torch module (not array-api-compat's), whose take() has
    # no axis kwarg; and jax has no index_select. Prefer whichever the namespace
    # actually provides -- both mean "gather along ``axis``".
    sel = getattr(xp, "index_select", None)
    if sel is None:
        # take() accepts an index of ANY shape and already returns
        # a.shape[:axis] + idx.shape + a.shape[axis+1:], so the reshape pair the
        # index_select path needs is pure overhead here -- and on eager jax each
        # reshape is ~130 us against ~14 us for the gather itself, i.e. the
        # reshapes cost 10x the work they wrap.
        return xp.take(a, idx, axis=axis)
    # index_select wants a 1-D index; the reshape is also what carries a 0-d
    # index (one scalar per vmap element) through the vmap(grad(...))
    # composition autodiff.py builds for the fE chain.
    out = sel(a, axis, xp.reshape(idx, (-1,)))
    return xp.reshape(
        out,
        tuple(a.shape[:axis]) + tuple(idx.shape) + tuple(a.shape[axis + 1 :]),
    )


def _take0(xp, a, idx):
    """``a[idx]`` along axis 0; see :func:`_take`."""
    return _take(xp, a, idx, axis=0)


def _unstack0(xp, a):
    """``a`` split into its rows along axis 0, as a tuple.

    ``a[0], a[1], ...`` would do it, but an integer index into a backend array is
    a dispatch apiece (~130 us each on eager jax) where ``unstack`` is one call
    for all of them. It is a pure split -- no arithmetic -- so callers get the
    same values either way. Namespaces predating the array-API ``unstack`` (the
    RAW torch module, which ``get_namespace`` can hand back) fall back.
    """
    # Only jax. numpy must keep the indexing form -- on a 1-D `a` it yields numpy
    # SCALARS where unstack yields 0-d ARRAYS, and callers downstream of
    # eval_ppoly (interpSphericalPotential._revaluate) depend on the scalar. And
    # array-api-compat implements torch's unstack as `tuple(moveaxis(x, axis, 0))`,
    # which has NO vmap batching rule -- under the vmap(grad(...)) composition
    # autodiff.py builds for the fE chain it dies with "Batching rule not
    # implemented for aten::moveaxis.int". Nothing is lost by indexing there:
    # torch dispatch is ~3.8 us against jax's ~130 us, which is the whole reason
    # this helper exists.
    if name_of_namespace(xp) == "jax":
        return xp.unstack(a)
    return tuple(a[j] for j in range(a.shape[0]))


def eval_ppoly(xp, x, c, r, *, nu=0, extrapolate=True):
    """Evaluate a piecewise polynomial in the power basis at ``r``.

    ``(x, c)`` are as returned by ``spline_to_ppoly`` (or ``cubic_spline_coeffs``
    -- same layout); the evaluation (interval lookup by ``xp.searchsorted`` +
    Horner) uses only namespace operations, so the spline value is computed
    natively -- and is exactly autodifferentiable -- under jax/torch.
    Mathematically this is the same piecewise polynomial as the scipy spline
    (agreement at the ~1 ulp level); the numpy code paths keep calling the scipy
    splines directly and never come through here.

    ``nu`` is the derivative order to evaluate (default ``0``, the value);
    ``nu=1`` returns the first derivative, matching
    ``InterpolatedUnivariateSpline(r, nu=1)``. The derivative is the analytic
    derivative of the SAME power-basis polynomial (so it agrees with scipy's
    spline derivative to ~1 ulp, and is itself autodifferentiable in ``r``), not
    a finite difference. ``nu`` beyond the polynomial degree returns zeros.

    ``extrapolate`` selects the out-of-range behaviour, matching the
    ``InterpolatedUnivariateSpline`` ``ext`` modes callers use:

    - ``True`` (default, scipy ``ext=0``): the edge polynomial is evaluated for
      ``r`` outside ``[x[0], x[-1]]`` (finite polynomial extrapolation). This is
      the original interpSphericalPotential behaviour and keeps the dead side of
      the callers' ``xp.where`` branch selections NaN-free under autodiff.
    - ``'clip'``: the evaluation point is clamped to ``[x[0], x[-1]]`` before
      evaluation, so out-of-range ``r`` returns the corresponding edge VALUE.
    - ``'const'`` (or the integer ``3``, scipy ``ext=3``): constant beyond the
      ends, i.e. the edge value -- realized identically to ``'clip'`` (clamp the
      evaluation point), since for the spline VALUE constant-beyond and
      clamp-the-point coincide.
    """
    # knots/coefficients stay float64 (precision is the point; the callers
    # exit-cast) but must live on the input's device (CUDA support)
    dev = device_of(r)
    xb = asarray_on_device(xp, x, dev)
    cb = asarray_on_device(xp, c, dev)
    if extrapolate is not True:
        if extrapolate not in ("clip", "const", 3):
            raise ValueError(
                "eval_ppoly extrapolate must be True, 'clip', 'const', or 3; "
                f"got {extrapolate!r}"
            )
        # 'clip' and 'const' both return the edge VALUE outside the range, which
        # is the edge polynomial evaluated at the clamped point -> clamp r into
        # [x[0], x[-1]]. xp.clip on both ends is itself dead-branch-safe (no
        # division/log), so this stays AD-friendly.
        r = xp.clip(r, xb[0], xb[-1])
    idx = xp.clip(searchsorted(xp, xb, r, side="right") - 1, 0, cb.shape[1] - 1)
    dr = r - _take0(xp, xb, idx)
    if cb.ndim == 3:
        # Batched coefficients (4, n-1, m): m independent splines on the SAME grid
        # (see cubic_spline_coeffs with 2-D y). cb[j, idx] carries the trailing m
        # axis; give dr a matching trailing axis so the Horner step broadcasts.
        dr = dr[..., None]
    k = cb.shape[0] - 1  # polynomial degree
    # ONE gather for every coefficient row, then ONE unstack into the per-degree
    # rows the Horner step consumes. Both matter on an eager backend, where a
    # gather and an integer index are each a full dispatch: for a cubic, four
    # `cb[j][idx]` gathers plus four `ci[j]` indexes cost ~1.8 ms of jax dispatch
    # against ~0.12 ms for the gather+unstack pair -- and `unstack` is a pure
    # split, so the Horner recurrence below is evaluated on exactly the same
    # numbers it always was.
    ci = _unstack0(xp, _take(xp, cb, idx, axis=1))
    if nu == 0:
        out = ci[0]
        for j in range(1, cb.shape[0]):
            out = out * dr + ci[j]
        return out
    if nu > k:
        # derivative past the degree is identically zero (broadcast over r)
        return ci[0] * 0.0
    # Analytic nu-th derivative of sum_j c[j]*(dr)**(k-j): the term of original
    # power p=k-j survives with the falling-factorial factor p*(p-1)*...*(p-nu+1)
    # and reduced power p-nu. Horner over the surviving (descending-power) terms.
    out = None
    for j in range(cb.shape[0] - nu):  # original power p=k-j must be >= nu
        p = k - j
        fall = 1.0
        for m in range(nu):
            fall *= p - m
        term = ci[j] * fall
        out = term if out is None else out * dr + term
    return out


###############################################################################
#   (2) Differentiable in-backend 1D spline construction (mode 2).
###############################################################################
def cubic_ppoly_knot_derivative(xp, c, h):
    """First derivative at every knot of a cubic power-basis PPoly ``c`` (4,
    n-1) with interval widths ``h`` (n-1,): the left-end slope of each piece
    and, at the last knot, the right-end slope of the last piece."""
    last = 3.0 * c[0][-1] * h[-1] ** 2 + 2.0 * c[1][-1] * h[-1] + c[2][-1]
    return (getattr(xp, "concat", None) or xp.concatenate)(
        [c[2], xp.reshape(last, (1,))]
    )


def cubic_ppoly_cumulative_integral(xp, c, h):
    """Cumulative integral of a cubic power-basis PPoly ``c`` (4, n-1) at its
    knots, 0 at the first: each piece integrated exactly over its width."""
    seg = c[0] * h**4 / 4.0 + c[1] * h**3 / 3.0 + c[2] * h**2 / 2.0 + c[3] * h
    return (getattr(xp, "concat", None) or xp.concatenate)(
        [xp.zeros((1,), dtype=seg.dtype), xp.cumsum(seg, axis=0)]
    )


def cubic_hermite_coeffs(xp, y, d, h):
    """Power-basis coefficients (4, n-1, ...), highest power first, of the cubic
    Hermite interpolant of the values ``y`` and slopes ``d`` (leading axis: the
    n knots, any trailing axes carried) at knots with interval widths ``h`` --
    scipy's ``CubicHermiteSpline(x, y, d, axis=0).c``. Linear in (y, d), so
    differentiable through them and through the knots."""
    h = xp.reshape(h, (-1,) + (1,) * (y.ndim - 1))
    y0, y1, d0, d1 = y[:-1], y[1:], d[:-1], d[1:]
    slope = (y1 - y0) / h
    return xp.stack(
        [(d0 + d1 - 2.0 * slope) / h**2, (3.0 * slope - 2.0 * d0 - d1) / h, d0, y0]
    )


def quintic_hermite_coeffs(xp, v, d, a, h):
    """Power-basis coefficients (6, n-1, ...), highest power first, of the C2
    quintic Hermite interpolant of the value ``v``, first ``d`` and second ``a``
    derivative (leading axis: the n knots, any trailing axes carried) at knots
    with interval widths ``h`` -- the piecewise polynomial scipy's
    ``BPoly.from_derivatives`` builds from those three constraints, in the
    layout of ``PPoly.from_bernstein_basis`` of it. Linear in (v, d, a), so
    differentiable through them."""
    h = xp.reshape(h, (-1,) + (1,) * (v.ndim - 1))
    v0, v1, d0, d1, a0, a1 = v[:-1], v[1:], d[:-1], d[1:], a[:-1], a[1:]
    c5 = (12.0 * (v1 - v0) - 6.0 * (d1 + d0) * h - (a0 - a1) * h**2) / (2.0 * h**5)
    c4 = (
        30.0 * (v0 - v1) + (14.0 * d1 + 16.0 * d0) * h + (3.0 * a0 - 2.0 * a1) * h**2
    ) / (2.0 * h**4)
    c3 = (20.0 * (v1 - v0) - (8.0 * d1 + 12.0 * d0) * h - (3.0 * a0 - a1) * h**2) / (
        2.0 * h**3
    )
    return xp.stack([c5, c4, c3, a0 / 2.0, d0, v0])


def cubic_spline_coeffs(xp, x, y, bc="natural"):
    """Build piecewise-cubic power-basis coefficients from ``(x, y)`` in ``xp``.

    Returns ``c`` of shape ``(4, n-1)`` in the same layout as
    ``spline_to_ppoly`` -- on ``x[i] <= r < x[i+1]`` the spline is
    ``sum_j c[j, i] * (r - x[i])**(3-j)`` -- so it feeds straight into
    ``eval_ppoly``/``eval_cubic``. The whole construction (a tridiagonal linear
    system for the second derivatives, solved by parallel cyclic reduction) is built
    from namespace operations, so the coefficients -- and hence the spline value
    -- are DIFFERENTIABLE w.r.t. the ``y`` values. This is the capability the
    frozen scipy PPoly cannot provide: a parameter-dependent table (e.g. the
    dynamical-friction ``sigma_r(r)`` table) becomes differentiable in its
    parameters.

    ``bc`` selects the end conditions:

    - ``'natural'`` (default): zero second derivative at both ends (the
      interpax / jax-cosmo default).
    - ``'not-a-knot'``: continuous third derivative across the first/last
      interior knot (scipy ``CubicSpline``'s default), for byte-for-byte
      comparison against scipy.

    ``x`` must be strictly increasing. ``x`` is usually a frozen numpy array
    (its spacing is just geometry), but a backend ``x`` is kept as is so a
    TRACED grid -- streamdf integrates its track orbit on theta-dependent
    times -- stays differentiable alongside ``y``.
    """
    dev = device_of(y, x)
    xb = (
        asarray_on_device(xp, x if is_backend_array(x) else numpy.asarray(x), dev) * 1.0
    )
    yb = xp.astype(y, xb.dtype) if hasattr(xp, "astype") else y * 1.0
    n = xb.shape[0]
    if n < 2:
        raise ValueError("cubic_spline_coeffs requires at least 2 points")
    h = xb[1:] - xb[:-1]  # (n-1,)
    # A 2-D y of shape (n, m) means m independent splines on the SAME grid -> one
    # multi-RHS solve (one reduction for the (n, m) rhs). Broadcast the (n-1,)
    # geometry factor h over the m columns;
    # a 1-D y keeps h unchanged, so that path is byte-identical.
    hh = h[:, None] if yb.ndim == 2 else h
    # slopes of the secants
    dslope = (yb[1:] - yb[:-1]) / hh  # (n-1,) or (n-1, m)

    # Tridiagonal system A M = rhs for the second derivatives M (length n).
    # Interior rows i=1..n-2:  h[i-1] M[i-1] + 2(h[i-1]+h[i]) M[i] + h[i] M[i+1]
    #                          = 6 (dslope[i] - dslope[i-1]).
    concat = getattr(xp, "concat", None) or xp.concatenate
    if bc not in ("natural", "not-a-knot"):
        raise ValueError(
            f"cubic_spline_coeffs bc must be 'natural' or 'not-a-knot'; got {bc!r}"
        )
    if n == 2:
        # a straight line (scipy CubicSpline's two-point spline, either bc)
        return _cubic_coeffs_from_M(xp, yb * 0.0, h, hh, dslope, yb)
    if bc == "not-a-knot" and n == 3:
        # a single interior knot: not-a-knot makes the three points one
        # parabola (scipy CubicSpline's convention), whose second derivative
        # is constant
        Mc = 2.0 * (dslope[1:2] - dslope[:1]) / (h[0] + h[1])
        return _cubic_coeffs_from_M(xp, concat([Mc, Mc, Mc]), h, hh, dslope, yb)
    # Tridiagonal in the interior second derivatives M[1:n-1]: solved by
    # parallel cyclic reduction (O(n log n), no (n, n) matrix -- a dense solve
    # was ~800 MB and O(n^3) for a 10001-knot table). The not-a-knot end rows
    # are not tridiagonal; eliminating M[0] / M[n-1] through them (as scipy
    # does) leaves a strictly diagonally dominant interior system, which the
    # unpivoted reduction solves stably. Differentiable in y and in a traced x.
    from .linalg import solve_tridiagonal

    rhs_int = 6.0 * (dslope[1:] - dslope[:-1])  # (n-2,) or (n-2, m)
    hl, hr = h[: n - 2], h[1 : n - 1]  # left/right interval of rows 1..n-2
    sub, diag, sup = hl * 1.0, 2.0 * (hl + hr), hr * 1.0
    if bc == "not-a-knot":
        # M0 = ((h0+h1) M1 - h0 M2) / h1 folded into row 1, and mirrored
        h0, h1, hm2, hm1 = h[0], h[1], h[n - 3], h[n - 2]
        first = diag[:1] + h0 * (h0 + h1) / h1
        first_sup = sup[:1] - h0 * h0 / h1
        last = diag[-1:] + hm1 * (hm2 + hm1) / hm2
        last_sub = sub[-1:] - hm1 * hm1 / hm2
        diag = concat([first, diag[1:-1], last])
        sup = concat([first_sup, sup[1:]])
        sub = concat([sub[:-1], last_sub])
    Mi = solve_tridiagonal(xp, sub, diag, sup, rhs_int)
    if bc == "natural":
        zero = Mi[:1] * 0.0
        M = concat([zero, Mi, zero])
    else:
        M0 = ((h0 + h1) * Mi[:1] - h0 * Mi[1:2]) / h1
        Mn = ((hm2 + hm1) * Mi[-1:] - hm1 * Mi[-2:-1]) / hm2
        M = concat([M0, Mi, Mn])
    return _cubic_coeffs_from_M(xp, M, h, hh, dslope, yb)


def linear_spline_coeffs(xp, x, y):
    """Piecewise-linear power-basis coefficients ``(2, n-1)`` from ``(x, y)`` in
    ``xp``: :func:`interp_linear`'s interpolant in the layout of
    :func:`cubic_spline_coeffs`, so :func:`eval_ppoly` evaluates it. A 2-D ``y``
    of shape ``(n, m)`` gives ``(2, n-1, m)``: ``m`` lines on the same grid,
    evaluated in one call. Differentiable in ``y`` and in a backend ``x``.
    """
    dev = device_of(y, x)
    xb = (
        asarray_on_device(xp, x if is_backend_array(x) else numpy.asarray(x), dev) * 1.0
    )
    h = xb[1:] - xb[:-1]
    slope = (y[1:] - y[:-1]) / (h[:, None] if y.ndim == 2 else h)
    return xp.stack([slope, y[:-1]], axis=0)


def _cubic_coeffs_from_M(xp, M, h, hh, dslope, yb):
    # power-basis coefficients on each interval (descending degree to match
    # spline_to_ppoly / Horner in eval_ppoly): c[0]=cubic, c[3]=constant.
    a3 = (M[1:] - M[:-1]) / (6.0 * hh)
    a2 = M[:-1] / 2.0
    a1 = dslope - hh * (2.0 * M[:-1] + M[1:]) / 6.0
    a0 = yb[:-1]
    return xp.stack([a3, a2, a1, a0], axis=0)  # (4, n-1) or (4, n-1, m)


def ppoly_derivative(xp, c, nu=1):
    """Coefficients of the ``nu``-th derivative of a power-basis piecewise poly.

    ``c`` is laid out as ``spline_to_ppoly``/``cubic_spline_coeffs`` return it --
    on ``x[i] <= r < x[i+1]`` the polynomial is ``sum_j c[j, i] * (r-x[i])**(k-j)``
    -- and the result is the same layout one degree lower per derivative. Pure
    namespace arithmetic on ``c``, so it stays differentiable in the coefficients
    (hence in the ``y`` values a traced ``cubic_spline_coeffs`` was built from).

    Differentiating the COEFFICIENTS rather than passing ``nu`` to ``eval_ppoly``
    is what lets the derivative be handed out as a standalone table (the
    interpolated-potential classes keep one per quantity).
    """
    for _ in range(int(nu)):
        k = c.shape[0] - 1
        if k == 0:
            return xp.zeros_like(c)
        powers = xp.asarray([float(k - j) for j in range(k)], dtype=c.dtype)
        c = c[:k] * powers[:, None]
    return c


def ppoly_antiderivative(xp, x, c):
    """Coefficients of the antiderivative of a power-basis piecewise polynomial.

    Inverse of :func:`ppoly_derivative`: returns the same layout one degree
    HIGHER, with each interval's constant term set so the antiderivative is
    continuous across breakpoints and zero at ``x[0]`` (scipy ``PPoly``'s
    convention, so it matches ``InterpolatedUnivariateSpline.antiderivative()``
    up to the additive constant callers pin themselves).

    The running constant is a ``cumsum`` of the per-interval integrals, so -- like
    :func:`ppoly_derivative` -- the whole construction is namespace arithmetic and
    differentiable w.r.t. both the coefficients and the breakpoints.
    """
    k = c.shape[0] - 1
    xb = x if is_backend_array(x) else xp.asarray(x)
    h = xb[1:] - xb[:-1]
    # integrate each term: c[j] t**(k-j) -> c[j]/(k-j+1) t**(k-j+1)
    scale = xp.asarray([1.0 / float(k - j + 1) for j in range(k + 1)], dtype=c.dtype)
    a = c * scale[:, None]
    # per-interval definite integral, then the continuity constants (0 on the first)
    seg = xp.zeros_like(h)
    for j in range(k + 1):
        seg = seg + a[j] * h ** float(k - j + 1)
    concat = getattr(xp, "concat", None) or xp.concatenate
    cumsum = getattr(xp, "cumulative_sum", None) or xp.cumsum
    const = concat([xp.zeros_like(seg[:1]), cumsum(seg[:-1])])
    return concat([a, const[None, :]], axis=0)


def eval_cubic(xp, x, coeffs, r, *, nu=0, extrapolate=True):
    """Evaluate cubic coefficients from ``cubic_spline_coeffs`` at ``r``.

    Thin alias for ``eval_ppoly`` (same power-basis layout); kept as a separate
    public name so callers building in-backend cubics read symmetrically. The
    spline value (and, with ``nu=1``, its derivative) is differentiable w.r.t.
    both ``r`` and (through ``coeffs``) the ``y`` values used to build it.
    """
    return eval_ppoly(xp, x, coeffs, r, nu=nu, extrapolate=extrapolate)


def interp_linear(xp, x, y, r, *, nu=0, extrapolate=True):
    """Piecewise-linear interpolation of ``(x, y)`` at ``r``, built in ``xp``.

    ``searchsorted`` for the interval + a lerp; trivially differentiable w.r.t.
    ``r`` and ``y``, and (when ``x`` is a backend array) w.r.t. the knot
    positions ``x`` too -- the differentiable-linear-inverse-CDF case. ``x`` must
    be increasing. ``extrapolate=True`` extends
    the edge line beyond the ends (matching ``eval_ppoly``'s finite
    extrapolation); ``'clip'``/``'const'``/``3`` clamp ``r`` to the range first
    (edge value beyond the ends). ``nu=1`` returns the (per-interval constant)
    secant slope; ``nu>1`` returns zeros.
    """
    dev = device_of(r, y, x)
    # A backend (jax/torch) ``x`` is kept in the namespace so the knot positions
    # are differentiable and jit-traceable (the inverse-CDF case, where
    # ``x = cdf_grid`` is the parameter-dependent quantity -- as in
    # ``sampling.linear_inverse_cdf_sample``); a plain numpy/list grid (the
    # frozen-Spline1D / structural-grid case) is materialized on ``r``'s device.
    # The numpy path
    # is byte-identical (``numpy.asarray`` of a numpy array is a no-op).
    if is_backend_array(x):
        xb = x * 1.0
    else:
        xb = asarray_on_device(xp, numpy.asarray(x), dev) * 1.0
    # a numpy y table on a backend path is lifted the same way: indexing it
    # with a TRACED interval index (jax.jit) cannot go through numpy
    yb = (
        asarray_on_device(xp, numpy.asarray(y), dev) * 1.0
        if xp is not numpy and not is_backend_array(y)
        else y * 1.0
    )
    if xp is not numpy and not is_backend_array(r):  # torch searchsorted: no ndarray
        r = asarray_on_device(xp, numpy.asarray(r), dev)
    if extrapolate is not True:
        if extrapolate not in ("clip", "const", 3):
            raise ValueError(
                "interp_linear extrapolate must be True, 'clip', 'const', or 3; "
                f"got {extrapolate!r}"
            )
        r = xp.clip(r, xb[0], xb[-1])
    # interval index in [0, n-2]
    idx = xp.clip(searchsorted(xp, xb, r, side="right") - 1, 0, xb.shape[0] - 2)
    x0 = xb[idx]
    x1 = xb[idx + 1]
    y0 = yb[idx]
    y1 = yb[idx + 1]
    # (x1 - x0) is a strictly positive geometry difference (x increasing), so no
    # dead-branch guard is needed: the denominator is never zero.
    slope = (y1 - y0) / (x1 - x0)
    if nu == 0:
        return y0 + (r - x0) * slope
    if nu == 1:
        return slope
    return slope * 0.0


def interp1d_clamped(x, y):
    """``scipy.interpolate.interp1d(x, y, bounds_error=False,
    fill_value=(y[0], y[-1]))``, backend-agnostic: linear, constant beyond the
    ends. numpy ``x, y`` return scipy's interpolator (byte-identical); a
    jax/torch one returns ``interp_linear(..., extrapolate='clip')`` on their
    namespace, differentiable in ``x`` (the knots), ``y`` and the query.
    """
    if not (is_backend_array(x) or is_backend_array(y)):
        return _scipy_interpolate.interp1d(
            x, y, bounds_error=False, fill_value=(y[0], y[-1])
        )
    xp = prefer_backend_namespace(x, y)
    return lambda r: interp_linear(xp, x, y, r, extrapolate="clip")


def interp_bilinear(xp, x, y, Z, X, Y, *, extrapolate=True):
    """Bilinear interpolation of grid values ``Z(x, y)`` at points ``(X, Y)``.

    The tensor-product degree-1 analogue of :func:`interp_linear`: two
    ``searchsorted`` interval lookups (one per axis) and a bilinear blend of the
    four surrounding grid corners, all through namespace ops -- so the value is
    computed natively and is differentiable w.r.t. the query points ``X``/``Y``,
    the grid VALUES ``Z``, and (when they are backend arrays) the knot positions
    ``x``/``y``. Points are paired ELEMENTWISE (``X`` and ``Y`` broadcast
    together, matching ``RectBivariateSpline.ev`` / ``grid=False``), not on an
    outer product.

    This reproduces ``scipy.interpolate.RectBivariateSpline(x, y, Z, kx=1, ky=1,
    s=0).ev`` -- which IS exact bilinear interpolation on the grid -- to ~1e-13
    in range. scipy CONSTANT-extrapolates a degree-1 ``RectBivariateSpline``
    beyond the grid (the edge value), matched here by ``extrapolate='clip'`` /
    ``'const'`` / ``3`` (clamp ``(X, Y)`` into the grid first). ``extrapolate=
    True`` instead extends the edge cell linearly (finite extrapolation, matching
    :func:`interp_linear`), keeping dead ``xp.where`` branches NaN-free.

    ``x`` (length ``nx``) and ``y`` (length ``ny``) must be increasing; ``Z`` has
    shape ``(nx, ny)``. A backend ``x``/``y``/``Z`` is kept in the namespace
    (differentiable knots/values); a numpy grid is materialised onto the query's
    device (the numpy path is byte-identical -- ``numpy.asarray`` of a numpy array
    is a no-op).
    """
    dev = device_of(X, Y, Z, y, x)
    xb = (
        x * 1.0 if is_backend_array(x) else asarray_on_device(xp, numpy.asarray(x), dev)
    )
    yb = (
        y * 1.0 if is_backend_array(y) else asarray_on_device(xp, numpy.asarray(y), dev)
    )
    Zb = (
        Z * 1.0 if is_backend_array(Z) else asarray_on_device(xp, numpy.asarray(Z), dev)
    )
    if extrapolate is not True:
        if extrapolate not in ("clip", "const", 3):
            raise ValueError(
                "interp_bilinear extrapolate must be True, 'clip', 'const', or 3; "
                f"got {extrapolate!r}"
            )
        X = xp.clip(X, xb[0], xb[-1])
        Y = xp.clip(Y, yb[0], yb[-1])
    # per-axis interval index in [0, n-2]
    ix = xp.clip(searchsorted(xp, xb, X, side="right") - 1, 0, xb.shape[0] - 2)
    iy = xp.clip(searchsorted(xp, yb, Y, side="right") - 1, 0, yb.shape[0] - 2)
    x0 = xb[ix]
    x1 = xb[ix + 1]
    y0 = yb[iy]
    y1 = yb[iy + 1]
    # (x1 - x0), (y1 - y0) are strictly positive geometry differences (grids
    # increasing) -> no dead-branch guard needed (denominators never zero).
    tx = (X - x0) / (x1 - x0)
    ty = (Y - y0) / (y1 - y0)
    # gather the 4 corner values (elementwise advanced indexing over the query)
    z00 = Zb[ix, iy]
    z01 = Zb[ix, iy + 1]
    z10 = Zb[ix + 1, iy]
    z11 = Zb[ix + 1, iy + 1]
    return (
        z00 * (1.0 - tx) * (1.0 - ty)
        + z10 * tx * (1.0 - ty)
        + z01 * (1.0 - tx) * ty
        + z11 * tx * ty
    )


###############################################################################
#   (3) Frozen 2D tensor-product piecewise-power evaluator (mode 1, 2D).
###############################################################################
def rect_bivariate_to_ppoly(spl):
    """Convert a scipy ``RectBivariateSpline`` to a tensor-product PPoly block.

    Returns ``(xbr, ybr, c)`` where ``xbr`` (shape ``(mx+1,)``) and ``ybr``
    (shape ``(my+1,)``) are the distinct breakpoints in each dimension and ``c``
    has shape ``(kx+1, ky+1, mx, my)`` such that on
    ``xbr[ix] <= X < xbr[ix+1]`` and ``ybr[iy] <= Y < ybr[iy+1]`` the spline is

        sum_{px,py} c[px, py, ix, iy] * (X-xbr[ix])**(kx-px) * (Y-ybr[iy])**(ky-py).

    A ``RectBivariateSpline`` is a tensor product of 1D B-splines, so this is
    obtained by converting to the power basis one dimension at a time via the
    scipy 1D ``PPoly.from_spline`` (the y-direction for each x B-spline
    coefficient row, then the x-direction for each resulting (y-power,
    y-interval) slice). FITPACK's repeated boundary knots give zero-width
    intervals, which are dropped in BOTH dimensions so that the per-dimension
    ``searchsorted`` lookups are unambiguous. Called once at setup; the block
    then feeds the backend-agnostic ``eval_rect_ppoly`` below.
    """
    tx, ty, c = spl.tck
    kx, ky = spl.degrees
    nx = len(tx) - kx - 1
    ny = len(ty) - ky - 1
    C = numpy.asarray(c).reshape(nx, ny)

    # y-direction: convert each x-coefficient row to a 1D PPoly in y.
    Cy_list = []
    ybreak_full = None
    for i in range(nx):
        pp = _scipy_interpolate.PPoly.from_spline(
            _scipy_interpolate.BSpline(ty, C[i, :], ky)
        )
        ybreak_full = pp.x
        Cy_list.append(pp.c)  # (ky+1, my_full)
    Cy = numpy.stack(Cy_list, axis=0)  # (nx, ky+1, my_full)
    keepy = numpy.diff(ybreak_full) > 0.0
    ybr = numpy.append(ybreak_full[:-1][keepy], ybreak_full[-1])
    Cy = Cy[:, :, keepy]  # (nx, ky+1, my)
    my = Cy.shape[2]

    # x-direction: for each (y-power, y-interval) slice the nx values are B-spline
    # coefficients in x; convert each to a 1D PPoly in x.
    out = None
    xbreak_full = None
    keepx = None
    for py in range(ky + 1):
        for iy in range(my):
            pp = _scipy_interpolate.PPoly.from_spline(
                _scipy_interpolate.BSpline(tx, Cy[:, py, iy], kx)
            )
            if out is None:
                xbreak_full = pp.x
                keepx = numpy.diff(xbreak_full) > 0.0
                out = numpy.empty((kx + 1, ky + 1, int(keepx.sum()), my))
            out[:, py, :, iy] = pp.c[:, keepx]  # (kx+1, mx)
    xbr = numpy.append(xbreak_full[:-1][keepx], xbreak_full[-1])
    return xbr, ybr, out


def native_rect_cubic_coeffs(xp, x, y, z):
    """Native tensor-product not-a-knot cubic fit matching ``RectBivariateSpline``.

    ``RectBivariateSpline(x, y, z, kx=3, ky=3, s=0)`` (FITPACK ``regrid_smth``) is
    a tensor product of 1D interpolating cubic B-splines; for ``s=0`` FITPACK
    places its interior knots at the data points ``x[2..n-3]``, which is exactly
    NOT-A-KNOT placement -- so the fit is the tensor product of two not-a-knot 1D
    cubics, separable on a full grid. This builds that block ENTIRELY in ``xp``
    (two batched calls to :func:`cubic_spline_coeffs`), returning ``(xbr, ybr, c)``
    in the :func:`eval_rect_ppoly` layout (``xbr`` ``(nx,)``, ``ybr`` ``(ny,)``,
    ``c`` ``(4, 4, nx-1, ny-1)``). Matches ``RectBivariateSpline.ev`` to ~2e-15
    and is differentiable w.r.t. the grid VALUES ``z`` (the point of going
    native: the frozen scipy fit severs that gradient). The numpy path keeps
    using scipy via :func:`rect_bivariate_to_ppoly` (byte-identical); this is the
    jax/torch fit. ``x``/``y`` are grid geometry (numpy); ``z`` is ``(nx, ny)``.

    Step 1 fits a not-a-knot cubic in X for every y-column at once -> x-power
    coefficients ``cx`` ``(4, nx-1, ny)``. Step 2 fits, for each x-power, a
    not-a-knot cubic in Y across the ``ny`` columns (again batched over the x
    intervals): fixing the x-cell, each x-power coefficient is itself the unique
    not-a-knot Y-interpolant of its grid values, so the tensor product is exact.
    """
    x = numpy.asarray(to_host(x), dtype=float)
    y = numpy.asarray(to_host(y), dtype=float)
    dev = device_of(z)
    # step 1: not-a-knot cubic in X for all ny columns -> (4, nx-1, ny)
    cx = cubic_spline_coeffs(xp, x, z, bc="not-a-knot")
    # step 2: for each x-power px, not-a-knot cubic in Y across the columns. Feed
    # cx[px] transposed to (ny, nx-1) so the batched (2-D y) solve fits one Y
    # spline per x-interval -> (4, ny-1, nx-1); swap back to (4, nx-1, ny-1).
    rows = [
        xp.swapaxes(
            cubic_spline_coeffs(xp, y, xp.swapaxes(cx[px], -1, -2), bc="not-a-knot"),
            -1,
            -2,
        )
        for px in range(4)
    ]
    c = xp.stack(rows, axis=0)  # (4, 4, nx-1, ny-1)
    xbr = asarray_on_device(xp, x, dev)
    ybr = asarray_on_device(xp, y, dev)
    return xbr, ybr, c


def eval_rect_ppoly(xp, xbr, ybr, c, X, Y, *, extrapolate=True):
    """Evaluate a tensor-product piecewise polynomial at points ``(X, Y)``.

    ``(xbr, ybr, c)`` are as returned by ``rect_bivariate_to_ppoly``. Two
    ``xp.searchsorted`` interval lookups (one per dimension) + a nested 2D Horner
    using only namespace operations, so the value is computed natively and is
    differentiable w.r.t. both ``X`` and ``Y`` under jax/torch. Mathematically
    the same tensor-product spline as ``RectBivariateSpline.ev`` (agreement at
    the ~1 ulp level); the numpy code paths call ``.ev`` directly and never come
    through here.

    ``extrapolate`` matches ``eval_ppoly``: ``True`` evaluates the edge
    polynomial outside the grid (finite extrapolation, NaN-free dead branches);
    ``'clip'``/``'const'``/``3`` clamp ``(X, Y)`` to the grid first (edge value).
    """
    dev = device_of(X, Y)
    xb = asarray_on_device(xp, xbr, dev)
    yb = asarray_on_device(xp, ybr, dev)
    cb = asarray_on_device(xp, c, dev)
    if extrapolate is not True:
        if extrapolate not in ("clip", "const", 3):
            raise ValueError(
                "eval_rect_ppoly extrapolate must be True, 'clip', 'const', or 3; "
                f"got {extrapolate!r}"
            )
        X = xp.clip(X, xb[0], xb[-1])
        Y = xp.clip(Y, yb[0], yb[-1])
    kx = cb.shape[0] - 1
    ky = cb.shape[1] - 1
    ny = cb.shape[3]
    ix = xp.clip(searchsorted(xp, xb, X, side="right") - 1, 0, cb.shape[2] - 1)
    iy = xp.clip(searchsorted(xp, yb, Y, side="right") - 1, 0, ny - 1)
    dx = X - _take0(xp, xb, ix)
    dy = Y - _take0(xp, yb, iy)
    # ONE gather for all (kx+1)*(ky+1) coefficients of the cell. `cb[px,py,ix,iy]`
    # pairs ix with iy (it does not form their outer product), so flattening the
    # two interval axes and gathering at `ix*ny + iy` selects exactly the same
    # numbers -- verified elementwise for scalar AND array queries -- while
    # costing one dispatch instead of sixteen fancy-index gathers: ~19 ms -> 0.17
    # ms on eager jax for a 60x50 grid, which is ~80% of this function.
    flat = _take(
        xp,
        xp.reshape(cb, (kx + 1, ky + 1, cb.shape[2] * ny)),
        ix * ny + iy,
        axis=2,
    )
    rows = _unstack0(xp, flat)
    # 2D Horner: outer Horner in dx over the x-powers; each x-power coefficient is
    # itself a Horner in dy over the y-powers.
    out = None
    for px in range(kx + 1):
        cy = _unstack0(xp, rows[px])
        cyacc = None
        for py in range(ky + 1):
            coef = cy[py]
            cyacc = coef if cyacc is None else cyacc * dy + coef
        out = cyacc if out is None else out * dx + cyacc
    return out


###############################################################################
#   (4) ndimage cubic map_coordinates (order=3): backend-agnostic, matching
#       scipy.ndimage.map_coordinates(filtered, coords, order=3, prefilter=False).
#
#   This is the StaeckelGrid jr/jz/ecc/zmax/rperi/rap evaluator. As in the
#   design for the splines above, the per-query interpolation off the
#   prefiltered coefficients is reimplemented backend-agnostically, with the
#   SAME centred cubic B-spline kernel scipy uses -- so the backend result
#   matches scipy.ndimage.map_coordinates to ~1e-14 and the numpy path is a
#   literal scipy passthrough (byte-identical).
#
#   The PREFILTER itself (:func:`spline_filter`) is dual-path: a numpy grid is a
#   literal ``scipy.ndimage.spline_filter`` passthrough (byte-identical to the
#   grids today); a backend (jax/torch) grid is prefiltered NATIVELY through
#   namespace ops (:func:`_spline_filter_native`), so the coefficient grid stays
#   a backend array (GPU-resident, differentiable w.r.t. the grid VALUES) and
#   the whole grid-table build differentiates through to the query.
###############################################################################
# Cubic (order-3) B-spline prefilter (recursive IIR B-spline filter (Thevenaz), mode=
# 'mirror'): single pole z1 = sqrt(3) - 2, overall gain (1-z1)(1-1/z1).
_SPLINE_Z1_ORDER3 = numpy.sqrt(3.0) - 2.0
_SPLINE_GAIN_ORDER3 = (1.0 - _SPLINE_Z1_ORDER3) * (1.0 - 1.0 / _SPLINE_Z1_ORDER3)


def _spline_causal_init_weights(n, z):
    """Static weights ``w`` (length ``n``) so ``init_causal = sum_i w[i] c[i]`` for
    the mode='mirror' cubic prefilter -- a whole-sample-symmetric boundary
    (period ``2n-2``). The init is a fixed linear combination (geometry only), so
    it is a plain dot product: differentiable and jit-safe."""
    i = numpy.arange(n)
    w = numpy.zeros(n, dtype=numpy.float64)
    w[0] = 1.0
    w[n - 1] += z ** (n - 1)
    mid = (i >= 1) & (i <= n - 2)
    im = i[mid]
    w[mid] += z**im + z ** (2 * n - 2 - im)
    w /= 1.0 - z ** (2 * n - 2)
    return w


def _spline_causal_scan(xp, gained, init0, z):
    """Causal recursion ``c[k] = gained[k] + z c[k-1]`` along the last axis
    (``c[0] = init0``). jax uses ``lax.scan`` (so the n embedded steps roll into a
    single traced loop); numpy/torch use a static Python loop over the short grid
    axis. Both are differentiable w.r.t. ``gained``."""
    L = gained.shape[-1]
    if name_of_namespace(xp) == "jax":
        import jax
        import jax.numpy as jnp

        xs = jnp.moveaxis(gained[..., 1:], -1, 0)  # (L-1, ...)

        def step(carry, x_k):
            new = x_k + z * carry
            return new, new

        _, ys = jax.lax.scan(step, init0, xs)
        ys = jnp.moveaxis(ys, 0, -1)
        return jnp.concatenate([init0[..., None], ys], axis=-1)
    cols = [init0]
    prev = init0
    for k in range(1, L):
        prev = gained[..., k] + z * prev
        cols.append(prev)
    return xp.stack(cols, axis=-1)


def _spline_anticausal_scan(xp, c, z):
    """Anticausal recursion ``c[k] = z (c[k+1] - c[k])`` along the last axis with
    the mode='mirror' terminal init, applied to the post-causal coefficients."""
    L = c.shape[-1]
    init_last = (z / (z * z - 1.0)) * (z * c[..., L - 2] + c[..., L - 1])
    if name_of_namespace(xp) == "jax":
        import jax
        import jax.numpy as jnp

        xs = jnp.moveaxis(c[..., : L - 1], -1, 0)[::-1]  # c[L-2], ..., c[0]

        def step(carry, c_k):
            new = z * (carry - c_k)
            return new, new

        _, ys = jax.lax.scan(step, init_last, xs)
        ys = jnp.moveaxis(ys, 0, -1)[..., ::-1]  # -> k=0..L-2
        return jnp.concatenate([ys, init_last[..., None]], axis=-1)
    cols = [None] * L
    cols[L - 1] = init_last
    nxt = init_last
    for k in range(L - 2, -1, -1):
        nxt = z * (nxt - c[..., k])
        cols[k] = nxt
    return xp.stack(cols, axis=-1)


def _spline_filter1d_native(
    xp, arr, axis, z=_SPLINE_Z1_ORDER3, gain=_SPLINE_GAIN_ORDER3
):
    """Native cubic (order=3) spline prefilter of ``arr`` along ``axis``, mode=
    'mirror' -- matching ``scipy.ndimage.spline_filter1d(order=3, mode='mirror')``
    through namespace ops (so a backend array stays a differentiable backend
    array). ``xp.swapaxes`` brings ``axis`` to the last position for the scans."""
    moved = xp.swapaxes(arr, axis, -1)
    L = moved.shape[-1]
    if L <= 1:
        return arr
    gained = moved * gain
    w = _spline_causal_init_weights(L, z)
    wv = asarray_on_device(xp, w, device_of(gained))
    init0 = xp.sum(gained * wv, axis=-1)  # static dot over the last axis
    caus = _spline_causal_scan(xp, gained, init0, z)
    out = _spline_anticausal_scan(xp, caus, z)
    return xp.swapaxes(out, axis, -1)


def _spline_filter_native(xp, arr, z=_SPLINE_Z1_ORDER3, gain=_SPLINE_GAIN_ORDER3):
    """Native N-D cubic spline_filter (mode='mirror'): filter along every axis.

    Matches ``scipy.ndimage.spline_filter(arr, order=3)`` (~1e-13 on grid data)
    through namespace ops, so a backend ``arr`` stays a backend array
    differentiable w.r.t. its VALUES. The numpy path never routes here (see
    :func:`spline_filter`); this is the jax/torch prefilter."""
    out = arr
    for axis in range(arr.ndim):
        out = _spline_filter1d_native(xp, out, axis, z=z, gain=gain)
    return out


def spline_filter(grid, order=3):
    """Prefilter ``grid`` for cubic ``map_coordinates`` (dual-path).

    A numpy ``grid`` is a literal ``scipy.ndimage.spline_filter`` passthrough
    (byte-identical to the grids today). A backend (jax/torch) ``grid`` is
    prefiltered NATIVELY via :func:`_spline_filter_native`, so the coefficient
    grid stays a backend array (GPU-resident and differentiable w.r.t. the grid
    values) -- this is what lets an action-angle grid table build entirely on the
    backend and differentiate through to the query. The coefficients then feed
    the backend-agnostic :func:`map_coordinates` below (with ``prefilter=False``,
    since the prefilter happened here). Only order=3 is supported on the backend
    path (galpy's only use); the numpy path forwards any order to scipy.
    """
    if not is_backend_array(grid):
        return _scipy_ndimage.spline_filter(numpy.asarray(grid), order=order)
    if order != 3:  # pragma: no cover - galpy only uses cubic on the backend path
        raise NotImplementedError("backend spline_filter only implements order=3")
    return _spline_filter_native(get_namespace(grid), grid)


def _cubic_bspline_weights(xp, f):
    r"""Centred cubic B-spline interpolation weights for the 4 taps about a point.

    For a query at ``floor + f`` (``f`` the fractional offset in ``[0, 1)``) the
    four contributing samples are at offsets ``-1, 0, 1, 2`` from ``floor``; the
    weight of the tap at offset ``o`` is ``beta3(o - f)`` where ``beta3`` is the
    cubic (order-3) B-spline kernel

        beta3(t) = 2/3 - t**2 + |t|**3/2      for |t| < 1
                 = (2 - |t|)**3 / 6           for 1 <= |t| < 2
                 = 0                          otherwise.

    This is exactly the kernel ``scipy.ndimage`` uses for order-3 interpolation
    (verified to ~1e-16 against impulse responses), so the resulting weighted sum
    over the prefiltered coefficients reproduces ``map_coordinates`` to machine
    precision. Everything is namespace ops on ``f`` (a backend array), so the
    weights -- and the interpolated value -- are differentiable w.r.t. the query
    coordinate. The two ``xp.where`` branches are dead-branch-safe (pure
    polynomials, no division/log), so neither poisons reverse-mode AD.
    """
    return [cubic_bspline_kernel(xp, o - f) for o in (-1.0, 0.0, 1.0, 2.0)]


def cubic_bspline_kernel(xp, u, nu=0):
    """The centred cubic B-spline ``beta3(u)`` (see :func:`_cubic_bspline_weights`)
    or its ``nu``-th derivative (``nu`` = 0, 1, 2), elementwise in ``xp``.

    C2, supported on ``|u| < 2``; the integer translates ``beta3(u - k)`` sum to
    one. Pure polynomials in both ``xp.where`` branches, so AD-safe.
    """
    t = xp.abs(u)
    if nu == 0:
        t2 = t * t
        t3 = t2 * t
        inner = 2.0 / 3.0 - t2 + t3 / 2.0  # |t| < 1
        outer = (2.0 - t) ** 3 / 6.0  # 1 <= |t| < 2 (negative/0 beyond, masked)
    elif nu == 1:
        sgn = xp.sign(u)
        inner = sgn * (1.5 * t * t - 2.0 * t)
        outer = -0.5 * sgn * (2.0 - t) ** 2
    elif nu == 2:
        inner = 3.0 * t - 2.0
        outer = 2.0 - t
    else:
        raise ValueError(f"cubic_bspline_kernel: nu must be 0, 1 or 2, got {nu}")
    return xp.where(t < 1.0, inner, xp.where(t < 2.0, outer, t * 0.0))


def _quintic_bspline_weights(xp, f):
    r"""Centred quintic B-spline interpolation weights for the 6 taps about a
    point (offsets ``-2 .. 3`` from ``floor``), as :func:`_cubic_bspline_weights`
    for order 5: the weight of the tap at offset ``o`` is ``beta5(o - f)`` with

        beta5(t) = 11/20 - t**2/2 + t**4/4 - |t|**5/12                  |t| < 1
                 = 17/40 + 5|t|/8 - 7t**2/4 + 5|t|**3/4 - 3t**4/8 + |t|**5/24
                                                                 1 <= |t| < 2
                 = (3 - |t|)**5 / 120                            2 <= |t| < 3

    -- the kernel of ``scipy.ndimage``'s order-5 interpolation. Pure polynomials
    in ``f`` (dead-branch-safe ``xp.where``s)."""
    out = []
    for o in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
        t = xp.abs(o - f)
        t2 = t * t
        inner = 11.0 / 20.0 - t2 / 2.0 + t2 * t2 / 4.0 - t2 * t2 * t / 12.0
        mid = (
            17.0 / 40.0
            + 5.0 * t / 8.0
            - 7.0 * t2 / 4.0
            + 5.0 * t2 * t / 4.0
            - 3.0 * t2 * t2 / 8.0
            + t2 * t2 * t / 24.0
        )
        outer = (3.0 - t) ** 5 / 120.0
        out.append(
            xp.where(
                t < 1.0,
                inner,
                xp.where(t < 2.0, mid, xp.where(t < 3.0, outer, t * 0.0)),
            )
        )
    return out


def map_coordinates(filtered, coords, order=3, mode="mirror", prefilter=False):
    """Backend-agnostic cubic ``map_coordinates`` off a prefiltered grid.

    A drop-in for ``scipy.ndimage.map_coordinates(filtered, coords, order=3,
    prefilter=False)`` as used by ``actionAngleStaeckelGrid`` -- ``filtered`` is
    the coefficient grid from :func:`spline_filter` (numpy, built once at setup),
    ``coords`` is the ``(D, M)`` stack of query coordinates (one row per grid
    dimension), and the return is the ``(M,)`` interpolated values.

    Dispatch follows ``coords``: a numpy ``coords`` delegates to
    ``scipy.ndimage.map_coordinates`` and is BYTE-IDENTICAL to today; a
    jax/torch ``coords`` runs the same centred cubic B-spline interpolation
    (:func:`_cubic_bspline_weights`) over ``filtered`` through namespace ops, so
    the result is differentiable w.r.t. the query coordinates and matches scipy
    to ~1e-14. ``filtered`` may stay a numpy array (the constant coefficient
    grid); it is materialised onto the coords' device.

    Parameters
    ----------
    filtered : array_like
        The prefiltered spline-coefficient grid (from :func:`spline_filter`),
        shape ``(n_0, ..., n_{D-1})``.
    coords : array_like
        Query coordinates, shape ``(D, M)`` (scipy's convention: row ``d`` is the
        coordinate along grid dimension ``d``). On the backend path this is a
        jax/torch array carrying autodiff.
    order : int, optional
        Spline order; ``3`` (cubic) or ``5`` (quintic) on the backend path (the
        numpy path forwards any order to scipy). Default 3.
    mode : str, optional
        Boundary mode for taps outside ``[0, n_d - 1]``. Default ``'mirror'``,
        which is the PAIR to :func:`spline_filter`'s ``mode='mirror'`` prefilter:
        filter-then-evaluate only reconstructs the input when the two modes
        match. Only ``'mirror'`` and ``'nearest'`` are implemented on the backend
        path; both are forwarded to scipy on the numpy path.

        Clamping the *coordinates* in-range does NOT make the boundary mode
        irrelevant -- the cubic kernel's *taps* still reach outside at a query on
        or near an edge node. With ``'nearest'`` on mirror-prefiltered
        coefficients the error at boundary nodes reached 6.8 in a log-valued
        actionAngle grid (~875x in the value) while the interior stayed exact,
        which is why interior-only tests never saw it.
    prefilter : bool, optional
        Whether to prefilter inside this call. The intended usage prefilters once
        at setup via :func:`spline_filter` and passes ``prefilter=False`` here;
        ``prefilter=True`` is forwarded to scipy on the numpy path only.

    Returns
    -------
    array
        The interpolated values, shape ``(M,)``. numpy -> scipy's result
        (byte-identical); jax/torch -> a backend array differentiable in the
        query coordinates.
    """
    # Dispatch on EITHER side being a backend array, not on ``coords`` alone.
    # The grid carries derivatives too: ``spline_filter`` on a backend grid
    # returns backend coefficients, and querying those at FIXED numpy points is
    # the ordinary way to differentiate an interpolant w.r.t. the data it was
    # built from. Keying on coords sent that case to scipy, which then tried
    # numpy.asarray(filtered) and raised -- "Can't call numpy() on Tensor that
    # requires grad" on torch, TracerArrayConversionError under jax.jit.
    if not is_backend_array(coords) and not is_backend_array(filtered):
        # numpy / scalar on both sides: literal scipy passthrough
        # (byte-identical).
        return _scipy_ndimage.map_coordinates(
            numpy.asarray(filtered),
            coords,
            order=order,
            mode=mode,
            prefilter=prefilter,
        )
    if order not in (3, 5):
        raise NotImplementedError(
            "backend map_coordinates only implements order=3 (cubic) and 5 (quintic)"
        )
    if mode not in ("mirror", "nearest"):
        raise NotImplementedError(
            "backend map_coordinates only implements mode='mirror'|'nearest'"
        )
    # Whichever side is a backend array decides the namespace; the other is
    # weak and is promoted onto it (and onto its device) below. Same rule as
    # the @backend_input boundary -- shared, not re-spelled.
    xp = prefer_backend_namespace(filtered, coords)
    dev = device_of(coords, filtered)
    # Both sides onto xp and onto dev, once. A backend ``filtered`` (native
    # prefilter, GPU-resident/differentiable) is already there and stays put; a
    # numpy one is materialised. The is_backend_array(filtered) test that used
    # to guard a second materialisation here became dead the moment this
    # coercion landed -- there is no numpy ``filtered`` left to catch.
    cb = asarray_on_device(xp, filtered, dev)
    coords = asarray_on_device(xp, coords, dev)
    shape = cb.shape
    D = cb.ndim
    # coords is (D, M): split into per-dimension rows. base = floor index, frac =
    # fractional offset. Index arithmetic uses an integer floor; the fractional
    # part (which carries the gradient) stays in the float namespace.
    base = []  # integer floor index per dim, (M,)
    weights = []  # list (per dim) of 4 weight arrays, each (M,)
    for d in range(D):
        c_d = coords[d]
        fl = xp.floor(c_d)
        frac = c_d - fl
        base.append(xp.astype(fl, _index_dtype(xp)) if hasattr(xp, "astype") else fl)
        weights.append(
            _cubic_bspline_weights(xp, frac)
            if order == 3
            else _quintic_bspline_weights(xp, frac)
        )
    # Tensor product over the 4**D tap combinations: each combo picks tap offset
    # combo[d] in {-1,0,1,2} per dim; clamp the (base+offset) index to the edge
    # (mode='nearest'); multiply the per-dim weights; accumulate.
    offs = (-1, 0, 1, 2) if order == 3 else (-2, -1, 0, 1, 2, 3)
    ntap = len(offs)
    # Per-dimension tap indices, folded ONCE. The loop this replaces re-derived
    # them inside every one of the 4**D combos -- for a 3-D grid that is 192
    # boundary folds computing the same 12 index arrays.
    idx_rows = []
    for d in range(D):
        hi = shape[d] - 1
        row = []
        for k in range(ntap):
            idx_d = base[d] + offs[k]
            if mode == "mirror":
                # Whole-sample symmetric fold, the pair to spline_filter's
                # mode='mirror': period 2(n-1), i -> -i and i -> 2(n-1)-i (a
                # narrow axis reflects a stencil tap more than once)
                if hi == 0:
                    idx_d = idx_d * 0
                else:
                    idx_d = xp.remainder(idx_d, 2 * hi)
                    idx_d = xp.where(idx_d > hi, 2 * hi - idx_d, idx_d)
            else:  # 'nearest': clamp the tap index to the edge
                idx_d = xp.clip(idx_d, 0, hi)
            row.append(idx_d)
        idx_rows.append(row)
    # ONE gather for all 4**D taps. The tap block is built by BROADCASTING the
    # per-dimension indices against C-order strides instead of by 4**D separate
    # fancy-index gathers -- on eager jax a gather is ~300 us of dispatch, so a
    # 3-D cubic was paying 64 of them (plus their index arithmetic) to
    # interpolate at ONE point.
    strides = [1] * D
    for d in range(D - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]
    flat = None
    wt = None
    for d in range(D):
        bshape = [1] * D + [-1]
        bshape[d] = ntap
        i_d = xp.reshape(xp.stack(idx_rows[d], axis=0), tuple(bshape))
        w_d = xp.reshape(xp.stack(list(weights[d]), axis=0), tuple(bshape))
        term = i_d * strides[d]
        flat = term if flat is None else flat + term
        wt = w_d if wt is None else wt * w_d
    npts = flat.shape[-1]
    vals = _take0(xp, xp.reshape(cb, (-1,)), xp.reshape(flat, (-1,)))
    # sum over the D tap axes; the taps are the same ones and in the same
    # C-order the itertools.product loop visited them in.
    return xp.sum(xp.reshape(vals, (-1, npts)) * xp.reshape(wt, (-1, npts)), axis=0)


def _index_dtype(xp):
    """The integer dtype to use for gather indices in the active namespace."""
    return getattr(xp, "int64", getattr(xp, "int32", None))


class MapCoordinates:
    """Backend-agnostic cubic ``map_coordinates`` with a setup-time prefilter.

    Wraps the StaeckelGrid usage: at construction the value grid is prefiltered
    ONCE in numpy via :func:`spline_filter` (byte-identical to the grids today);
    ``__call__(coords)`` then interpolates off the stored coefficients with
    :func:`map_coordinates`. numpy ``coords`` are a scipy passthrough
    (byte-identical); jax/torch ``coords`` evaluate natively and differentiably.

    Parameters
    ----------
    grid : array_like
        The value grid to interpolate (e.g. ``log(jr + 1e-10)``), shape
        ``(n_0, ..., n_{D-1})``. Prefiltered at construction.
    order : int, optional
        Spline order (default 3, cubic).
    mode : str, optional
        Boundary mode (default ``'mirror'``, pairing with the prefilter -- see
        :func:`map_coordinates`).
    """

    def __init__(self, grid, order=3, mode="mirror"):
        self._order = order
        self._mode = mode
        self._filtered = spline_filter(grid, order=order)

    @property
    def filtered(self):
        """The prefiltered coefficient grid (numpy, byte-identical to scipy)."""
        return self._filtered

    def __call__(self, coords):
        return map_coordinates(
            self._filtered,
            coords,
            order=self._order,
            mode=self._mode,
            prefilter=False,
        )


###############################################################################
#   Spline1D / Spline2D convenience classes.
###############################################################################
class Spline1D:
    """Backend-agnostic 1D spline.

    Two construction modes, mirroring the two capabilities above:

    - **mode 1 (frozen, fast, eval-point-differentiable)** -- built from numpy
      ``(x, y)`` or a pre-fitted scipy spline. A scipy ``InterpolatedUnivariate``
      spline is fitted (or reused) and frozen to a power-basis PPoly table.
      ``__call__`` on numpy input calls the scipy spline (BYTE-IDENTICAL to using
      scipy directly); on a backend array it evaluates the frozen table through
      ``eval_ppoly`` (differentiable w.r.t. the evaluation point).

    - **mode 2 (in-backend, differentiable in y)** -- triggered when ``y`` is a
      backend (jax/torch) array. The cubic coefficients are built in-backend via
      ``cubic_spline_coeffs``, so the spline is differentiable w.r.t. the
      ``y`` values (for parameter-dependent tables). ``__call__`` evaluates those
      coefficients through ``eval_cubic``. (numpy input still goes through the
      scipy path when one was also fitted.)

    Parameters
    ----------
    x : array_like
        Strictly increasing abscissae.
    y : array_like
        Ordinates. A backend array selects mode 2 (and ``k`` must be 1 or 3).
    k : int, optional
        Spline degree for the scipy/frozen fit (default 3). For mode 2, ``k=3``
        builds a cubic and ``k=1`` a piecewise-linear interpolant.
    ext : int or str, optional
        Out-of-range behaviour for the frozen/backend evaluation, passed through
        to scipy's ``InterpolatedUnivariateSpline`` (``ext``) and mapped onto the
        ``eval_ppoly`` ``extrapolate`` knob: ``0`` -> finite extrapolation,
        ``3`` -> constant beyond the ends. (Default 0.)
    bc : str, optional
        Boundary condition for the mode-2 in-backend cubic (``'natural'`` or
        ``'not-a-knot'``; default ``'natural'``).
    """

    def __init__(self, x, y, k=3, ext=0, bc=None):
        self._k = int(k)
        self._ext = ext
        self._extrapolate = True if ext in (0, "extrapolate") else "const"
        self._bc = bc
        self._mode2 = is_backend_array(y)
        if self._mode2:
            import array_api_compat

            self._xp = array_api_compat.array_namespace(y)
            self._y = y
            self._yshape = tuple(y.shape[1:])
            self._spl_cols = None
            # DIFFERENTIATED knots (streamdf's angle grid depends on theta) stay on the
            # backend so the gradient flows through the knot positions too;
            # concrete knots keep the numpy geometry path.
            self._x = (
                x
                if (under_trace(x) or requires_backend_grad(x))
                else numpy.asarray(to_host(x), dtype=float)
            )
            if self._k == 3:
                # Default to the boundary condition mode 1 ALREADY USES: mode 1 is
                # scipy's InterpolatedUnivariateSpline, i.e. not-a-knot, so a
                # 'natural' default silently made the backend path ~2e-4 worse
                # than the numpy path it is supposed to match (4e-16 with
                # not-a-knot). not-a-knot needs a knot either side of the first
                # and last interior knot, so fall back to natural below 4.
                if bc is None:
                    bc = "not-a-knot" if self._x.shape[0] >= 4 else "natural"
                self._coeffs = cubic_spline_coeffs(self._xp, self._x, y, bc=bc)
            elif self._k == 1:
                self._coeffs = None  # interp_linear evaluates directly from (x,y)
            else:
                raise ValueError("Spline1D mode-2 (backend y) supports only k=1 or k=3")
            self._spl = None
        else:
            self._x = numpy.asarray(x, dtype=float)
            yn = numpy.asarray(y, dtype=float)
            self._yshape = yn.shape[1:]
            if yn.ndim == 1:
                self._spl_cols = None
                self._spl = _scipy_interpolate.InterpolatedUnivariateSpline(
                    self._x, yn, k=self._k, ext=ext
                )
                self._ppoly_x, self._ppoly_c = spline_to_ppoly(self._spl)
            else:
                # VECTOR-VALUED y: one scipy spline per column over shared knots.
                # numpy queries evaluate those splines, which is byte-identical
                # to fitting them by hand -- what callers were doing. The
                # coefficients stack on a trailing axis that eval_ppoly already
                # broadcasts over, so a column here behaves EXACTLY as the same
                # column passed alone (verified column for column).
                # Note this does NOT make mode 1 and mode 2 agree: they differ by
                # up to ~2e-4 on a 40-knot grid because scipy is not-a-knot and
                # the backend coefficient solver is not. That gap is the same for
                # scalar y, i.e. pre-existing and orthogonal to vector support.
                cols = yn.reshape(yn.shape[0], -1)
                self._spl_cols = [
                    _scipy_interpolate.InterpolatedUnivariateSpline(
                        self._x, cols[:, j], k=self._k, ext=ext
                    )
                    for j in range(cols.shape[1])
                ]
                self._spl = None
                parts = [spline_to_ppoly(sp) for sp in self._spl_cols]
                self._ppoly_x = parts[0][0]
                self._ppoly_c = numpy.stack([pc for _, pc in parts], axis=-1).reshape(
                    parts[0][1].shape + self._yshape
                )

    @classmethod
    def from_ppoly(cls, pp, ext=0):
        """A :class:`Spline1D` wrapping an ALREADY-FITTED scipy piecewise polynomial.

        The ``(x, y)`` constructor fits an ``InterpolatedUnivariateSpline``, which
        is a *different* spline from, say, ``CubicSpline(bc_type="natural")``. A
        caller that needs a specific one -- because it must match a C
        implementation knot-for-knot -- builds it itself and passes it here.

        numpy queries call ``pp`` directly (byte-identical to using it), and a
        backend evaluates ``pp``'s own power-basis coefficients through the
        namespace, so the two paths interpolate the SAME polynomial.

        ``pp`` must be a scipy ``PPoly`` (``CubicSpline`` is one) with strictly
        increasing breakpoints; its ``.x``/``.c`` already use ``eval_ppoly``'s
        layout, so nothing is refitted or converted.
        """
        if numpy.any(numpy.diff(pp.x) <= 0.0):
            raise ValueError("from_ppoly needs strictly increasing breakpoints")
        self = cls.__new__(cls)
        self._k = int(pp.c.shape[0]) - 1
        self._ext = ext
        self._extrapolate = True if ext in (0, "extrapolate") else "const"
        self._bc = None
        self._mode2 = False
        self._x = numpy.asarray(pp.x, dtype=float)
        self._spl = pp
        self._ppoly_x = self._x
        self._ppoly_c = numpy.asarray(pp.c, dtype=float)
        return self

    def __call__(self, r, nu=0):
        """Evaluate the spline (``nu=0``) or its ``nu``-th derivative at ``r``.

        ``nu=1`` returns the first derivative, matching
        ``InterpolatedUnivariateSpline(r, nu=1)`` to ~1 ulp on the backend path
        and BYTE-IDENTICALLY on the numpy path (it forwards ``nu`` to the scipy
        spline). For the mode-2 ``k=1`` piecewise-linear interpolant ``nu=1`` is
        the (per-interval constant) secant slope.
        """
        # numpy / scalar input: byte-identical scipy path (mode 1) or numpy-eval
        # of the in-backend coefficients (mode 2 has no scipy spline).
        if not is_backend_array(r):
            r = to_host(r)  # e.g. a list of CUDA scalars; scipy reads it
            if self._spl is not None:
                return self._spl(r, nu=nu)
            if self._spl_cols is not None:  # vector-valued mode 1
                cols = [sp(r, nu=nu) for sp in self._spl_cols]
                out = numpy.stack(cols, axis=-1)
                return out.reshape(numpy.shape(cols[0]) + self._yshape)
            # mode 2 with a numpy query: evaluate the in-backend coeffs via numpy
            if self._k == 1:
                return interp_linear(
                    numpy,
                    self._x,
                    numpy.asarray(to_host(self._y)),
                    r,
                    nu=nu,
                    extrapolate=self._extrapolate,
                )
            return eval_ppoly(
                numpy,
                self._x,
                numpy.asarray(to_host(self._coeffs)),
                r,
                nu=nu,
                extrapolate=self._extrapolate,
            )
        import array_api_compat

        xp = array_api_compat.array_namespace(r)
        if self._mode2:
            if self._k == 1:
                return interp_linear(
                    xp, self._x, self._y, r, nu=nu, extrapolate=self._extrapolate
                )
            return eval_cubic(
                xp, self._x, self._coeffs, r, nu=nu, extrapolate=self._extrapolate
            )
        xb, cb = self._ppoly_on(xp, r)
        return eval_ppoly(xp, xb, cb, r, nu=nu, extrapolate=self._extrapolate)

    def _ppoly_on(self, xp, r):
        """The frozen ``(x, c)`` table as arrays of ``r``'s namespace and device.

        The table is a numpy constant, so without this every evaluation re-uploads
        it -- for a 3000-knot spline that is a (3000,) and a (4, 2999) transfer per
        call, ~35% of the eager cost of evaluating the spline at ONE point. Cached
        per (namespace, device); `eval_ppoly`'s own `asarray_on_device` then takes
        its "already the right dtype and device" fast path.
        """
        dev = device_of(r)
        if under_trace(r):
            # Inside a trace, jax lifts even a numpy constant into the jaxpr, so
            # the converted arrays come back as TRACERS -- caching one would leak
            # this trace's tracers into the next call and blow up there, far from
            # here. Nothing is lost: a per-trace conversion is constant-folded
            # once by the compiler, which is the whole point of tracing.
            return (
                asarray_on_device(xp, self._ppoly_x, dev),
                asarray_on_device(xp, self._ppoly_c, dev),
            )
        key = (xp.__name__, repr(dev))
        cache = self.__dict__.get("_ppoly_dev_cache")
        if cache is None:
            cache = self._ppoly_dev_cache = {}
        hit = cache.get(key)
        if hit is None:
            hit = cache[key] = (
                asarray_on_device(xp, self._ppoly_x, dev),
                asarray_on_device(xp, self._ppoly_c, dev),
            )
        return hit

    def __getstate__(self):
        # the cached device copies are backend arrays -- rebuildable, and not
        # picklable across processes/backends; drop them (and a backend
        # spline's namespace by name)
        return picklable_state(self, drop=("_ppoly_dev_cache",))

    def __setstate__(self, state):
        restore_state(self, state)

    def _like(self, **over):
        """A sibling :class:`Spline1D` sharing this one's evaluation settings."""
        out = Spline1D.__new__(Spline1D)
        out._ext = self._ext
        out._extrapolate = self._extrapolate
        out._bc = self._bc
        out._spl = None
        out._y = None
        for k, v in over.items():
            setattr(out, k, v)
        return out

    def antiderivative(self, n=1):
        """Return the ``n``-th antiderivative as another :class:`Spline1D`.

        Mirrors ``InterpolatedUnivariateSpline.antiderivative()``, but the result
        is a Spline1D rather than a scipy spline, so it evaluates on a backend
        array too. On the numpy (mode-1) path it wraps scipy's own antiderivative
        and numpy queries go straight to it (BYTE-IDENTICAL); on a mode-2
        in-backend spline the coefficients are integrated in-namespace, so the
        antiderivative stays differentiable in the ``y`` values -- the capability
        a frozen scipy PPoly cannot provide, and what lets an interpolated
        potential get Phi(r) from a differentiated force grid.

        The additive constant follows scipy's convention (zero at ``x[0]``);
        callers that need a particular zero point pin it themselves.
        """
        if self._spl is not None:
            anti = self._spl.antiderivative(n)
            if hasattr(anti, "c") and hasattr(anti, "x"):
                px = numpy.asarray(anti.x, dtype=float)
                pc = numpy.asarray(anti.c, dtype=float)
            else:
                px, pc = spline_to_ppoly(anti)
            return self._like(
                _k=self._k + n,
                _mode2=False,
                _x=self._x,
                _spl=anti,
                _ppoly_x=px,
                _ppoly_c=pc,
            )
        c = self._coeffs
        for _ in range(int(n)):
            c = ppoly_antiderivative(self._xp, self._x, c)
        return self._like(
            _k=self._k + n, _mode2=True, _xp=self._xp, _x=self._x, _coeffs=c
        )

    def derivative(self, n=1):
        """Return a callable for the ``n``-th derivative.

        Mirrors ``scipy.interpolate.InterpolatedUnivariateSpline.derivative()``:
        ``self.derivative(n)(r) == self(r, nu=n)``. A numpy query of a
        numpy-fitted (mode-1) spline goes through the fitted scipy spline's own
        ``.derivative()`` (BYTE-IDENTICAL to using scipy directly); a backend
        query, or any query of a mode-2 spline, evaluates the SAME power-basis
        polynomial with ``nu=n`` (the analytic derivative, agreeing with scipy to
        ~1 ulp), so the derivative stays differentiable in both the evaluation
        point and -- for a mode-2 in-backend spline -- the ``y`` values.
        """
        scipy_der = self._spl.derivative(n=n) if self._spl is not None else None
        return _Spline1DDerivative(self, n, scipy_der)


class _Spline1DDerivative:
    """The ``n``-th derivative of a backend :class:`Spline1D`, callable at ``r``
    (``== spl(r, nu=n)``); returned by :meth:`Spline1D.derivative`."""

    def __init__(self, spl, n, scipy_der=None):
        self._spl = spl
        self._n = n
        self._scipy_der = scipy_der  # mode 1: numpy queries stay on scipy

    def __call__(self, r):
        if self._scipy_der is not None and not is_backend_array(r):
            return self._scipy_der(r)
        return self._spl(r, nu=self._n)


class Spline2D:
    """Backend-agnostic 2D tensor-product spline over a rectangular grid.

    Two construction modes:

    - **mode 1 (frozen, eval-point-differentiable)** -- built from numpy
      ``(x, y, z)`` or a pre-fitted scipy ``RectBivariateSpline`` and frozen to a
      tensor-product power-basis block. ``__call__(X, Y)`` on numpy input calls
      ``RectBivariateSpline.ev`` (BYTE-IDENTICAL to scipy); on backend arrays it
      evaluates the frozen block through ``eval_rect_ppoly`` (differentiable
      w.r.t. the evaluation points).

    - **mode 2 (in-backend, differentiable in z)** -- triggered when ``z`` is a
      backend (jax/torch) array (and ``spl`` is not given). The tensor-product
      not-a-knot cubic coefficients are built natively via
      :func:`native_rect_cubic_coeffs` (matching ``RectBivariateSpline(s=0)``), so
      the spline is differentiable w.r.t. the grid VALUES ``z`` -- the capability
      the frozen scipy fit cannot provide (a parameter-dependent 2D table).

    Serves interpRZPotential, the action-angle grids, and the DF
    ``RectBivariateSpline`` tables.

    Parameters
    ----------
    x, y : array_like
        Strictly increasing grid abscissae (lengths ``nx``, ``ny``).
    z : array_like
        Grid values, shape ``(nx, ny)``.
    kx, ky : int, optional
        Spline degrees in each dimension (default 3).
    spl : scipy.interpolate.RectBivariateSpline, optional
        A pre-fitted spline to reuse instead of fitting from ``(x, y, z)``.
    ext : int or str, optional
        Out-of-range behaviour mapped onto ``eval_rect_ppoly``'s ``extrapolate``
        (``0`` -> finite extrapolation, ``3`` -> constant). Default 0. (scipy's
        ``.ev`` always extrapolates, so the numpy path matches ``ext=0``.)
    """

    def __init__(self, x=None, y=None, z=None, kx=3, ky=3, spl=None, ext=0):
        self._extrapolate = True if ext in (0, "extrapolate") else "const"
        if spl is None and is_backend_array(z):
            # mode 2 (in-backend, differentiable in z): a backend ``z`` builds the
            # tensor-product not-a-knot cubic block NATIVELY (matching
            # RectBivariateSpline(s=0)), so the fit stays a backend array and is
            # differentiable w.r.t. the grid values. cubic only (galpy's use).
            if kx != 3 or ky != 3:
                raise ValueError("Spline2D mode-2 (backend z) supports only kx=ky=3")
            self._spl = None
            self._xbr, self._ybr, self._c = native_rect_cubic_coeffs(
                get_namespace(z), x, y, z
            )
            return
        if spl is None:
            spl = _scipy_interpolate.RectBivariateSpline(
                numpy.asarray(x, dtype=float),
                numpy.asarray(y, dtype=float),
                numpy.asarray(z, dtype=float),
                kx=kx,
                ky=ky,
            )
        self._spl = spl
        self._xbr, self._ybr, self._c = rect_bivariate_to_ppoly(spl)

    def ev(self, X, Y):
        """Point-by-point evaluation, the ``RectBivariateSpline.ev`` spelling.

        Kept as an alias so a caller holding EITHER a scipy
        ``RectBivariateSpline`` or a ``Spline2D`` can write ``.ev`` and get
        pointwise evaluation from both -- scipy's ``__call__`` defaults to
        ``grid=True``, so the bare call is NOT interchangeable between them.
        """
        return self(X, Y, grid=False)

    def __call__(self, X, Y, grid=False):
        """Evaluate the bivariate spline at ``(X, Y)``.

        ``grid=False`` (the default here) is point-by-point evaluation -- the
        ``X``, ``Y`` arrays are paired elementwise (broadcast together), matching
        ``RectBivariateSpline.ev`` / ``RectBivariateSpline(..., grid=False)`` and
        the ``.ev`` call sites in the action-angle grids. ``grid=True`` evaluates
        on the outer (tensor) product of ``X`` and ``Y``, matching scipy's
        default ``RectBivariateSpline.__call__``.
        """
        numpy_query = not (is_backend_array(X) or is_backend_array(Y))
        if numpy_query and self._spl is not None:
            return self._spl(X, Y, grid=grid)
        if numpy_query:
            # mode-2 (backend-native) block queried with numpy points: evaluate
            # the native coeffs through numpy (materialised off the backend).
            xp = numpy
            Xa = numpy.asarray(X, dtype=float)
            Ya = numpy.asarray(Y, dtype=float)
            xbr, ybr, c = (
                numpy.asarray(to_host(self._xbr)),
                numpy.asarray(to_host(self._ybr)),
                numpy.asarray(to_host(self._c)),
            )
            if grid:
                Xa = Xa[:, None]
                Ya = Ya[None, :]
            return eval_rect_ppoly(
                xp, xbr, ybr, c, Xa, Ya, extrapolate=self._extrapolate
            )
        import array_api_compat

        ref = X if is_backend_array(X) else Y
        xp = array_api_compat.array_namespace(ref)
        if grid:
            # Outer product: broadcast X over rows, Y over columns. asarray so a
            # plain-scalar/numpy side still indexes; the backend side carries AD.
            Xb = asarray_on_device(xp, X, device_of(ref))
            Yb = asarray_on_device(xp, Y, device_of(ref))
            X = Xb[:, None]
            Y = Yb[None, :]
        xbr, ybr, cb = self._rect_on(xp, ref)
        return eval_rect_ppoly(xp, xbr, ybr, cb, X, Y, extrapolate=self._extrapolate)

    def _rect_on(self, xp, ref):
        """The frozen ``(xbr, ybr, c)`` block on ``ref``'s namespace and device.

        Same reason as :meth:`Spline1D._ppoly_on`: the block is a numpy constant,
        and converting it per evaluation re-uploads the whole coefficient array
        (342 kB for a 60x50 grid) to interpolate at ONE point. Cached per
        (namespace, device); `eval_rect_ppoly`'s `asarray_on_device` then takes
        its already-right-dtype-and-device fast path.
        """
        dev = device_of(ref)
        if under_trace(ref):
            # see Spline1D._ppoly_on: a conversion made inside a trace is a
            # TRACER, and caching it leaks that trace into the next call.
            return (
                asarray_on_device(xp, self._xbr, dev),
                asarray_on_device(xp, self._ybr, dev),
                asarray_on_device(xp, self._c, dev),
            )
        key = (xp.__name__, repr(dev))
        cache = self.__dict__.get("_rect_dev_cache")
        if cache is None:
            cache = self._rect_dev_cache = {}
        hit = cache.get(key)
        if hit is None:
            hit = cache[key] = (
                asarray_on_device(xp, self._xbr, dev),
                asarray_on_device(xp, self._ybr, dev),
                asarray_on_device(xp, self._c, dev),
            )
        return hit

    def __getstate__(self):
        # backend arrays: rebuildable, and not picklable across processes or
        # backends (see Spline1D.__getstate__).
        return picklable_state(self, drop=("_rect_dev_cache",))

    def __setstate__(self, state):
        restore_state(self, state)


###############################################################################
#   (5) Differentiable smoothing-spline reconstruction (GCV / FITPACK).
#
#   ``make_smoothing_spline`` / ``smoothing_spline`` are backend-aware
#   counterparts of ``scipy.interpolate.make_smoothing_spline`` (GCV cubic
#   smoothing spline) and ``UnivariateSpline(k=3)``. numpy ``y`` is a literal
#   scipy passthrough (byte-identical); a backend ``y`` (jax/torch) returns a
#   frozen linear operator ``y -> fit`` that is differentiable in ``y`` -- the
#   smoothing hyperparameters (GCV ``lambda`` / FITPACK knots+``p``) are frozen
#   from the concrete ``y`` (a stop-gradient), so the gradient is d(fit)/d(y) at
#   fixed smoothing. The reconstruction ports scipy's GCV solve (no private
#   scipy API) and FITPACK's augmented least-squares; the numpy path is
#   unaffected. streamTrack (which needs an extra y-rescaling POLICY) drives the
#   lower-level ``_gcv_operator`` / ``_fitpack_operator`` directly.
###############################################################################
def _fpdisc(t, k=3):
    """FITPACK fpdisc: the k-th-derivative discontinuity-jump matrix (nrint x
    nk1) of a spline with knot vector ``t``. Used to reconstruct FITPACK's
    penalized smoothing system for the differentiable backend path."""
    t = numpy.asarray(t, dtype=float)
    n = t.shape[0]
    k1, k2 = k + 1, k + 2
    nk1 = n - k1
    nrint = nk1 - k
    fac = float(nrint) / (t[nk1] - t[k1 - 1])
    B = numpy.zeros((nrint, nk1))
    for l_f in range(k2, nk1 + 1):
        lmk = l_f - k1
        h = numpy.zeros(2 * k1)
        for j_f in range(1, k1 + 1):
            h[j_f - 1] = t[l_f - 1] - t[l_f + j_f - k2 - 1]
            h[j_f + k1 - 1] = t[l_f - 1] - t[l_f + j_f - 1]
        lp = lmk
        for j_f in range(1, k2 + 1):
            prod = h[j_f - 1]
            jk = j_f
            for _i in range(k):
                jk += 1
                prod = prod * h[jk - 1] * fac
            B[lmk - 1, lp - 1] = (t[lp + k1 - 1] - t[lp - 1]) / prod
            lp += 1
    return B


def _smoothing_design(q, t, k=3):
    """B-spline design matrix (len(q) x nk1) WITH extrapolation, matching scipy
    BSpline/UnivariateSpline evaluation outside [t[k], t[-k-1]]
    (BSpline.design_matrix forbids out-of-range points)."""
    nk1 = len(t) - k - 1
    return _scipy_interpolate.BSpline(t, numpy.eye(nk1), k, extrapolate=True)(q)


def _coeff_of_divided_diff(x):
    """Coefficients of the divided difference over the (distinct) nodes ``x``."""
    n = x.shape[0]
    res = numpy.zeros(n)
    for i in range(n):
        pp = 1.0
        for k in range(n):
            if k != i:
                pp *= x[i] - x[k]
        res[i] = 1.0 / pp
    return res


def _gcv_optimal_lambda(X, wE, y, w):
    """GCV-optimal regularization ``lambda`` of the natural-spline smoothing
    problem (``X`` / ``wE``: 5-band LAPACK storage of the design and
    ``W^-1 E`` penalty matrices; 1-D ``y``; weights ``w``), via the same
    bounded scalar minimisation over ``[0, n]``. Port of scipy's private
    ``scipy.interpolate._bsplines._compute_optimal_gcv_parameter`` (identical
    from scipy 1.10 to 1.18), kept operation-for-operation so the chosen
    ``lambda`` is that of public ``make_smoothing_spline(x, y, w, lam=None)``.
    Ported from SciPy, Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy
    Developers; BSD-3-Clause license
    (https://github.com/scipy/scipy/blob/main/LICENSE.txt)."""
    from scipy.linalg import LinAlgError, cholesky_banded, solve_banded
    from scipy.optimize import minimize_scalar

    def banded_sym_XtWY(X, w, Y):
        # unique 4 bands of the symmetric 7-banded X^T W Y
        W_Y = numpy.copy(Y)
        W_Y[2] *= w
        for i in range(2):
            W_Y[i, 2 - i :] *= w[: -2 + i]
            W_Y[3 + i, : -1 - i] *= w[1 + i :]
        n = X.shape[1]
        res = numpy.zeros((4, n))
        for i in range(n):
            for j in range(min(n - i, 4)):
                res[-j - 1, i + j] = sum(X[j:, i] * W_Y[: 5 - j, i + j])
        return res

    def b_inv(A):
        # 3 central bands of A^-1 (A = U^T D^-1 U, Hutchinson & de Hoog 1985)
        def b_inv_elem(i, j, U, D, B):
            rng = min(3, n - i - 1)
            rng_sum = 0.0
            if j == 0:
                for k in range(1, rng + 1):
                    rng_sum -= U[-k - 1, i + k] * B[-k - 1, i + k]
                rng_sum += D[i]
                B[-1, i] = rng_sum
            else:
                for k in range(1, rng + 1):
                    diag = abs(k - j)
                    ind = i + min(k, j)
                    rng_sum -= U[-k - 1, i + k] * B[-diag - 1, ind + diag]
                B[-j - 1, i + j] = rng_sum

        U = cholesky_banded(A)
        for i in range(2, 5):
            U[-i, i - 1 :] /= U[-1, : -i + 1]
        D = 1.0 / (U[-1]) ** 2
        U[-1] /= U[-1]
        n = U.shape[1]
        B = numpy.zeros(shape=(4, n))
        for i in range(n - 1, -1, -1):
            for j in range(min(3, n - i - 1), -1, -1):
                b_inv_elem(i, j, U, D, B)
        B[0] = [0.0] * n  # first row is garbage
        return B

    def gcv(lam, X, XtWX, wE, XtE, y):
        # GCV(lam) = |lam W^-1 E c|^2 / n / (1 - Tr(A)/n)^2
        n = X.shape[1]
        c = solve_banded((2, 2), X + lam * wE, y)
        res = numpy.zeros(n)
        tmp = wE * c
        for i in range(n):
            for j in range(max(0, i - n + 3), min(5, i + 3)):
                res[i] += tmp[j, i + 2 - j]
        numerator = numpy.linalg.norm(lam * res) ** 2 / n
        lhs = XtWX + lam * XtE
        try:
            tr = b_inv(lhs) * XtWX
            tr[:-1] *= 2
            denom = (1 - sum(sum(tr)) / n) ** 2
        except LinAlgError:
            raise ValueError("Seems like the problem is ill-posed")
        return numerator / denom

    n = X.shape[1]
    XtWX = banded_sym_XtWY(X, w, X)
    XtE = banded_sym_XtWY(X, w, wE)
    est = minimize_scalar(
        gcv, bounds=(0, n), method="Bounded", args=(X, XtWX, wE, XtE, y)
    )
    if est.success:
        return est.x
    raise ValueError(f"Unable to find minimum of the GCV function: {est.message}")


def _gcv_operator(xv, yv, w):
    """Reconstruct ``make_smoothing_spline(xv, yv, w=w)`` as a linear operator
    y -> B-spline coeffs: freeze the GCV ``lambda`` from the concrete data, then
    the natural-spline solve is LINEAR in y. Returns ``(t, S)`` with fitted
    B-spline coeffs ``= S @ yv``. ``w`` is scipy's weight (``1/variance``). The
    GCV ``lambda`` is galpy's port of scipy's (no private scipy API); the numpy
    path is unaffected."""
    from scipy.linalg import solve_banded

    n = xv.shape[0]
    t = numpy.r_[[xv[0]] * 3, xv, [xv[-1]] * 3]
    Xb = _scipy_interpolate.BSpline.design_matrix(xv, t, 3).toarray()
    X = numpy.zeros((5, n))
    for i in range(1, 4):
        X[i, 2:-2] = Xb[i : i - 4, 3:-3][numpy.diag_indices(n - 4)]
    X[1, 1] = Xb[0, 0]
    X[2, :2] = ((xv[2] + xv[1] - 2 * xv[0]) * Xb[0, 0], Xb[1, 1] + Xb[1, 2])
    X[3, :2] = ((xv[2] - xv[0]) * Xb[1, 1], Xb[2, 2])
    X[1, -2:] = (Xb[-3, -3], (xv[-1] - xv[-3]) * Xb[-2, -2])
    X[2, -2:] = (Xb[-2, -3] + Xb[-2, -2], (2 * xv[-1] - xv[-2] - xv[-3]) * Xb[-1, -1])
    X[3, -2] = Xb[-1, -1]
    wE = numpy.zeros((5, n))
    wE[2:, 0] = _coeff_of_divided_diff(xv[:3]) / w[:3]
    wE[1:, 1] = _coeff_of_divided_diff(xv[:4]) / w[:4]
    for j in range(2, n - 2):
        wE[:, j] = (
            (xv[j + 2] - xv[j - 2])
            * _coeff_of_divided_diff(xv[j - 2 : j + 3])
            / w[j - 2 : j + 3]
        )
    wE[:-1, -2] = -_coeff_of_divided_diff(xv[-4:]) / w[-4:]
    wE[:-2, -1] = _coeff_of_divided_diff(xv[-3:]) / w[-3:]
    wE *= 6
    lam = float(_gcv_optimal_lambda(X, wE, yv, w))
    # natural coeffs = Ainv @ yv; scipy's own banded LU (solve_banded) reproduces
    # its solve even for ill-conditioned A.
    Ainv = solve_banded((2, 2), X + lam * wE, numpy.eye(n))
    Conv = numpy.zeros((n + 2, n))  # natural -> B-spline basis (scipy eqns)
    Conv[2:-2, 1:-1] = numpy.eye(n - 2)
    Conv[0, 0] = t[5] + t[4] - 2 * t[3]
    Conv[0, 1] = 1.0
    Conv[1, 0] = t[5] - t[3]
    Conv[1, 1] = 1.0
    Conv[-2, -1] = t[-4] - t[-6]
    Conv[-2, -2] = 1.0
    Conv[-1, -1] = 2 * t[-4] - t[-5] - t[-6]
    Conv[-1, -2] = 1.0
    S = Conv @ Ainv
    return t, S


def _fitpack_operator(xv, yv, w, s):
    """Reconstruct ``UnivariateSpline(xv, yv, w=w, s=s, k=3)`` as a linear
    operator y -> coeffs. Freeze FITPACK's adaptively-selected knots, then the
    penalized fit is the augmented least-squares ``[sqrt(W) N; sqrt(p) B] c =
    [sqrt(W) y; 0]`` -- solved via QR/SVD (``pinv``), NOT the squared-conditioned
    normal equations, so it stays exact into the near-interpolation regime (many
    knots). ``p`` is matched to scipy's coeffs. ``w`` is scipy's weight
    (``1/sigma``). Returns ``(t, S)`` with fitted B-spline coeffs ``= S @ yv``.
    Reproduces scipy to ~1e-12 except in the extreme near-interpolation regime
    (``s`` far below the GCV optimum) where FITPACK itself does not converge (its
    ``maxit`` warning) and its coeffs correspond to no single penalized ``p``."""
    spl = _scipy_interpolate.UnivariateSpline(xv, yv, w=w, s=s, k=3)
    tk = spl.get_knots()
    t = numpy.r_[[tk[0]] * 3, tk, [tk[-1]] * 3]
    c_np = spl.get_coeffs()
    N = _scipy_interpolate.BSpline.design_matrix(xv, t, 3).toarray()
    sw = w  # sqrt of the weights (W2 = sw**2)
    A = sw[:, None] * N
    B = _fpdisc(t, 3)
    n = N.shape[0]
    if B.shape[0] == 0 or numpy.linalg.norm(B) == 0.0:
        S = numpy.linalg.pinv(A) * sw[None, :]  # 0 interior knots: weighted LSQ
    else:
        rhs = numpy.concatenate([sw * yv, numpy.zeros(B.shape[0])])

        def cerr(lp):
            aug = numpy.vstack([A, numpy.sqrt(numpy.exp(lp)) * B])
            return numpy.linalg.norm(numpy.linalg.lstsq(aug, rhs, rcond=None)[0] - c_np)

        grid = numpy.linspace(-70.0, 70.0, 281)  # covers small p (near-interp)
        j = int(numpy.argmin([cerr(lp) for lp in grid]))  # to large p (heavy smoothing)
        lo, hi = grid[max(0, j - 1)], grid[min(len(grid) - 1, j + 1)]
        for _ in range(60):
            m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
            lo, hi = (lo, m2) if cerr(m1) < cerr(m2) else (m1, hi)
        aug = numpy.vstack([A, numpy.sqrt(numpy.exp(0.5 * (lo + hi))) * B])
        S = numpy.linalg.pinv(aug)[:, :n] * sw[None, :]
    fit_xv = N @ (S @ yv)
    fit_np = N @ c_np
    # Near-interpolation: FITPACK's dense-knot fit matches no single penalized p,
    # so the reconstruction cannot reproduce it. Warn rather than silently return
    # an imprecise fit.
    if numpy.linalg.norm(fit_xv - fit_np) > 1e-6 * (numpy.linalg.norm(fit_np) + 1e-300):
        warnings.warn(
            "smoothing_spline: the differentiable backend smoother cannot "
            "faithfully reconstruct FITPACK's near-interpolation fit (interior "
            "knots approach the number of points); use a larger smoothing s for "
            "an exact backend fit. The default (GCV) smoothing is unaffected.",
            galpyWarning,
        )
    return t, S


def _linear_operator_at(xv, q):
    """interp1d(kind='linear', fill_value='extrapolate') as a (len(q) x len(xv))
    matrix G with fit(q) = G @ yv (yv on the sorted xv nodes)."""
    xv = numpy.asarray(xv, dtype=float)
    nq, n = len(q), len(xv)
    G = numpy.zeros((nq, n))
    for a in range(nq):
        j = min(max(int(numpy.searchsorted(xv, q[a]) - 1), 0), n - 2)
        wgt = (q[a] - xv[j]) / (xv[j + 1] - xv[j])
        G[a, j] = 1.0 - wgt
        G[a, j + 1] = wgt
    return G


def _apply_frozen_smoother(build, y, q, name):
    """fit(q) = build(y_concrete) @ nan_to_num(y), differentiable in y. ``build``
    returns the frozen (len(q) x len(y)) operator scattered to FULL indices
    (zero columns at masked/NaN entries) so no boolean indexing of a traced y is
    needed. The smoothing structure is frozen from the concrete y."""
    nq, nfull = len(q), y.shape[0]
    if name == "torch":
        import torch

        Gq = torch.as_tensor(
            build(y.detach().cpu().numpy()), dtype=y.dtype, device=y.device
        )
        return Gq @ torch.nan_to_num(y)
    import jax
    import jax.numpy as jnp

    Tracer = getattr(jax, "Tracer", None) or jax.core.Tracer
    if isinstance(y, Tracer):
        fdtype = jax.dtypes.canonicalize_dtype(numpy.float64)  # f32 when x64 off
        Gq = jax.pure_callback(
            lambda yc: build(numpy.asarray(yc)).astype(fdtype),
            jax.ShapeDtypeStruct((nq, nfull), fdtype),
            jax.lax.stop_gradient(y),
        )
    else:
        Gq = asarray_on_device(jnp, build(numpy.asarray(y)), device_of(y))
    return Gq @ jnp.nan_to_num(y)


class _DiffSmoothingSpline:
    """Callable differentiable smoothing spline: ``__call__(q) =
    frozen_operator(y) @ y``, reproducing scipy's fit but differentiable w.r.t.
    y. ``kind`` selects the reconstruction (``"gcv"`` -> make_smoothing_spline,
    ``"fitpack"`` -> UnivariateSpline(s)). ``w`` is the per-point weight aligned
    with ``x_full``/``y`` (scipy convention). Non-finite y/x are dropped; <5
    finite points fall back to linear interpolation."""

    def __init__(self, x_full, y, w_full, kind, s=0.0, name=None):
        self._x = numpy.asarray(x_full, dtype=float)
        self._y = y
        self._w = numpy.asarray(w_full, dtype=float)
        self._kind = kind
        self._s = float(s)
        self._name = name if name is not None else name_of_namespace(get_namespace(y))

    def _build(self, q):
        x_full, w_full, kind, s = self._x, self._w, self._kind, self._s

        def build(y_full):
            y_full = numpy.asarray(y_full, dtype=float)
            Gq = numpy.zeros((len(q), y_full.shape[0]))
            mask = numpy.isfinite(y_full) & numpy.isfinite(x_full)
            idx = numpy.where(mask)[0]
            idx = idx[numpy.argsort(x_full[idx])]
            xv, yv, wv = x_full[idx], y_full[idx], w_full[idx]
            nval = len(idx)
            if nval < 5:
                if nval < 2:
                    if nval == 1:
                        Gq[:, idx[0]] = 1.0  # constant fit = yv[0]
                    return Gq  # nval==0 -> fit 0 everywhere
                Gq[:, idx] = _linear_operator_at(xv, q)
                return Gq
            if kind == "gcv":
                t, S = _gcv_operator(xv, yv, wv)
            else:
                t, S = _fitpack_operator(xv, yv, wv, s)
            Gq[:, idx] = _smoothing_design(q, t) @ S
            return Gq

        return build

    def __call__(self, q):
        q = numpy.atleast_1d(numpy.asarray(q, dtype=float))
        return _apply_frozen_smoother(self._build(q), self._y, q, self._name)


def make_smoothing_spline(x, y, w=None):
    """Backend-aware differentiable counterpart of
    ``scipy.interpolate.make_smoothing_spline`` (GCV cubic smoothing spline).

    numpy ``y`` -> scipy (byte-identical passthrough); a backend ``y``
    (jax/torch) -> a frozen linear operator ``y -> fit`` differentiable in ``y``
    (the GCV ``lambda`` is frozen from the concrete ``y``, a stop-gradient
    hyperparameter), reproducing scipy to ~1e-11. Non-finite ``y`` are dropped;
    fewer than 5 finite points fall back to linear interpolation. ``w`` is the
    per-point weight ``1/variance`` (as in scipy)."""
    if not is_backend_array(y):
        return _scipy_interpolate.make_smoothing_spline(x, y, w=w)
    if w is None:
        w = numpy.ones(len(numpy.asarray(x)))
    return _DiffSmoothingSpline(
        numpy.asarray(x, dtype=float), y, numpy.asarray(w, dtype=float), "gcv"
    )


def smoothing_spline(x, y, w=None, s=0.0):
    """Backend-aware differentiable counterpart of
    ``scipy.interpolate.UnivariateSpline(x, y, w=w, s=s, k=3)``.

    numpy ``y`` -> scipy (byte-identical passthrough); a backend ``y``
    (jax/torch) -> a frozen linear operator ``y -> fit`` differentiable in ``y``
    (FITPACK's knots and penalty are frozen from the concrete ``y``, a
    stop-gradient hyperparameter), reproducing scipy to ~1e-12 outside the
    extreme near-interpolation regime (where a ``galpyWarning`` is issued).
    Non-finite ``y`` are dropped; fewer than 5 finite points fall back to linear
    interpolation. ``w`` is the per-point weight ``1/sigma`` (as in scipy)."""
    if not is_backend_array(y):
        return _scipy_interpolate.UnivariateSpline(x, y, w=w, s=s, k=3)
    if w is None:
        w = numpy.ones(len(numpy.asarray(x)))
    return _DiffSmoothingSpline(
        numpy.asarray(x, dtype=float), y, numpy.asarray(w, dtype=float), "fitpack", s=s
    )

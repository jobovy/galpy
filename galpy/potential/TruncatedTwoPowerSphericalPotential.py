###############################################################################
#   TruncatedTwoPowerSphericalPotential.py: two-power potentials with an r^-1
#                                           cusp (NFW, Hernquist, any outer
#                                           slope) and the Baltz, Marshall &
#                                           Oguri (2009) truncation, optionally
#                                           with a time-dependent truncation
#                                           radius
###############################################################################
import functools
import math

import numpy
from scipy import interpolate as _scipy_interpolate

from ..backend import (
    as_numpy,
    asarray_on_device,
    coerce_coords,
    device_of,
    get_namespace,
    is_backend_array,
    scalar_like,
)
from ..backend._namespaces import (
    as_numpy_constant,
    namespace_from_arrays,
    picklable_state,
    requires_backend_grad,
    restore_state,
    stop_gradient,
    under_trace,
)
from ..backend.interpolate import _index_dtype, _take0, cubic_spline_coeffs, eval_ppoly
from ..util import conversion
from ..util._optional_deps import _JAX_LOADED
from .Potential import _normalize_requested
from .SphericalPotential import SphericalPotential

if _JAX_LOADED:
    import jax.numpy as jnp

# x = r/a below _SMALL_X min(1, rc/a): Taylor series (the closed form cancels);
# x above _LARGE_X max(1, rc/a): asymptotic series for the outer integral
_SMALL_X = 0.1
_LARGE_X = 10.0
# orders kept in both series: < 1e-15 relative at the switches
_NSERIES = 20
# other outer slopes: Gauss-Legendre quadrature in ln(r/a) between the series
# regimes, in panels of width <= _QUAD_DXI (< 1e-15 relative); with
# interpolate=True, tables in ln(r/a) and ln(rc/a) of spacing _TABLE_H instead,
# integrated between their nodes by the same rule
_QUAD_DXI = 0.5
_TABLE_H = 0.05
_GL_X, _GL_W = numpy.polynomial.legendre.leggauss(8)
# the panels for a traced rc/a: < 1e-15 relative up to rc/a = 1e6, 4e-12 at 1e12
_QUAD_P_TRACED = 32
# the table intervals in ln(r/a) and ln(rc/a) for traced parameters, which
# have no values to size them: as accurate as tables sized from values up to
# rc/a = 1e6 and for rc(t) varying by up to a factor 200
_TABLE_N_TRACED = (369, 64)


def _binom_neg(m, i):
    """binomial(-m, i), the coefficient of s^i in (1+s)^(-m), for any real m"""
    if isinstance(m, int):
        return (-1) ** i * math.comb(m + i - 1, i)
    return (-1) ** i * math.prod((m + j) / (j + 1) for j in range(i))


def _pf_coeffs(k, n, which, tau):
    """Partial-fraction coefficients of the enclosed-mass (``which='F'``,
    s / [(1+s)^k (1+s^2/tau^2)^n]) or outer-potential (``which='H'``,
    1 / [(1+s)^k (1+s^2/tau^2)^n]) integrand, for k = 2 (NFW) or 3 (Hernquist)
    and any integer n >= 1:

        sum_{j=1}^{k} A_j / (1+s)^j + sum_{j=1}^{n} (B_j s + C_j) / (s^2+tau^2)^j.

    Every coefficient is tau^(2n) P(tau^2) / (1+tau^2)^p with integer P;
    written with m = n-j+1 for the (s^2+tau^2)^(-j) terms. A_1 = -B_1, so the
    two logarithms combine into one that stays bounded at large s."""
    T = tau * tau
    opT = 1.0 + T
    rn = (T / opT) ** n

    def c(P, p):  # tau^(2n) P / (1+T)^p, without forming tau^(2n)
        return rn * P * opT ** (n - p)

    A, B, C = [], [], []
    if k == 2 and which == "F":
        A = [c(T - (2 * n - 1), n + 1), c(-1.0, n)]
        for m in range(n, 0, -1):
            B.append(c((2 * m - 1) - T, m + 1))
            C.append(c(2.0 * T - 2 * (m - 1), m + 1))
    elif k == 2:
        A = [c(2.0 * n, n + 1), c(1.0, n)]
        for m in range(n, 0, -1):
            B.append(c(-2.0 * m, m + 1))
            C.append(c((2 * m - 1) - T, m + 1))
    elif which == "F":
        A = [
            c(3 * n * T - n * (2 * n - 1), n + 2),
            c(T - (2 * n - 1), n + 1),
            c(-1.0, n),
        ]
        for m in range(n, 0, -1):
            B.append(c(m * (2 * m - 1) - 3 * m * T, m + 2))
            C.append(c(-T * T + (5 * m - 2) * T - (m - 1) * (2 * m - 1), m + 2))
    else:
        A = [c(n * (2 * n + 1) - n * T, n + 2), c(2.0 * n, n + 1), c(1.0, n)]
        for m in range(n, 0, -1):
            B.append(c(m * T - m * (2 * m + 1), m + 2))
            C.append(c(m * (2 * m - 1) - 3 * m * T, m + 2))
    return A, B, C


def _log_ratio(xp, x, tau):
    """log[(1+x) / sqrt(1+x^2/tau^2)]: directly for x <= max(1, tau), and as
    log(tau) + log1p(1/x) - log1p(tau^2/x^2)/2 beyond, where the two logarithms
    would each grow (and overflow at x ~ 1e154) while their difference does not"""
    nu = xp.clip(tau, 1.0, None)
    far = x > nu
    xn = xp.where(far, xp.zeros_like(x), x)
    xf = xp.where(far, x, 2.0 * nu)
    near = xp.log1p(xn) - 0.5 * xp.log1p((xn / tau) ** 2)
    v = 1.0 / xf
    return xp.where(
        far, xp.log(tau) + xp.log1p(v) - 0.5 * xp.log1p((tau * v) ** 2), near
    )


def _F_closed(xp, x, tau, k, n):
    """int_0^x s / [(1+s)^k (1+s^2/tau^2)^n] ds, closed form"""
    A, B, C = _pf_coeffs(k, n, "F", tau)
    # the terms below are 0 (or their limits) to double precision long before
    # x^2 overflows; clamping keeps the warnings and infs out
    xq = xp.clip(x, None, 1e100)
    r = xq / tau
    L = xp.log1p(r * r)
    lx = xp.log1p(x)
    out = A[0] * _log_ratio(xp, x, tau)
    for j in range(2, k + 1):  # A_j int (1+s)^-j = A_j [1 - (1+x)^(1-j)]/(j-1)
        out = out - A[j - 1] / (j - 1) * xp.expm1(-(j - 1) * lx)
    for j in range(2, n + 1):  # B_j int s (s^2+tau^2)^-j
        out = out - B[j - 1] / (2 * (j - 1) * tau ** (2 * (j - 1))) * xp.expm1(
            -(j - 1) * L
        )
    # C_j int_0^x (s^2+tau^2)^-j ds by the recursion
    # J_{j+1} = x / [2j tau^2 (x^2+tau^2)^j] + (2j-1) / (2j tau^2) J_j
    J = xp.arctan(r) / tau
    out = out + C[0] * J
    q = xq * xq + tau * tau
    for j in range(1, n):
        J = (
            xq * (1.0 / q) ** j / (2 * j * tau * tau)
            + (2 * j - 1) / (2 * j * tau * tau) * J
        )
        out = out + C[j] * J
    return out


def _F_total(xp, tau, k, n):
    """_F_closed at x = infinity: the total mass in units of amp"""
    A, B, C = _pf_coeffs(k, n, "F", tau)
    out = A[0] * xp.log(tau)
    for j in range(2, k + 1):
        out = out + A[j - 1] / (j - 1)
    for j in range(2, n + 1):
        out = out + B[j - 1] / (2 * (j - 1) * tau ** (2 * (j - 1)))
    J = 0.5 * numpy.pi / tau
    out = out + C[0] * J
    for j in range(1, n):
        J = (2 * j - 1) / (2 * j * tau * tau) * J
        out = out + C[j] * J
    return out


def _H_closed(xp, x, tau, k, n):
    """int_x^inf 1 / [(1+s)^k (1+s^2/tau^2)^n] ds, closed form"""
    A, B, C = _pf_coeffs(k, n, "H", tau)
    out = A[0] * (xp.log(tau) - _log_ratio(xp, x, tau))
    for j in range(2, k + 1):
        out = out + A[j - 1] / ((j - 1) * (1.0 + x) ** (j - 1))
    q = x * x + tau * tau
    for j in range(2, n + 1):
        out = out + B[j - 1] / (2 * (j - 1) * q ** (j - 1))
    # C_j int_x^inf (s^2+tau^2)^-j ds by the recursion
    # K_{j+1} = (2j-1) / (2j tau^2) K_j - x / [2j tau^2 (x^2+tau^2)^j]
    K = xp.arctan2(tau, x) / tau
    out = out + C[0] * K
    for j in range(1, n):
        K = (2 * j - 1) / (2 * j * tau * tau) * K - x / (2 * j * tau * tau * q**j)
        out = out + C[j] * K
    return out


def _powers(xp, x, m):
    """1, x, ..., x^m along a new last axis (products, so AD-safe at x = 0)"""
    p = [xp.ones_like(x)]
    for _ in range(m):
        p.append(p[-1] * x)
    return xp.stack(p, axis=-1)


def _poly2(xp, T, x, s):
    """sum_ij T[i, j] x^i s^j for a static table T: one matrix product rather
    than a loop of eager ops per term"""
    T = asarray_on_device(xp, T, device_of(x), dtype=x.dtype)
    X = _powers(xp, x, T.shape[0] - 1)
    return xp.sum((X @ T) * _powers(xp, s, T.shape[1] - 1), axis=-1)


@functools.lru_cache(maxsize=None)
def _series_tables(k, n):
    """Coefficients of the series, as tables T[i, j] of x^i s^j, i + 2j <= _NSERIES:
    the enclosed-mass integrand s (1+s)^-k (1+s^2/tau^2)^-n expanded about 0
    gives F(x) / x^2 with s = (x/tau)^2 (F) and its r2deriv sum_{m>=1} d_m
    m/(m+2) x^(m-1), m = i+2j (R1 for i >= 1 on x^(i-1); R0 for i = 0 on
    s^(j-1), times x/tau^2); the outer-potential integrand expanded in v = 1/x
    gives H / [v^(k-1) w^n] with w = (tau v)^2 (H). For other outer slopes,
    the outer-potential integrand expanded about 0 gives int_0^x / x (E) and
    the enclosed-mass integrand expanded in v gives int_x^inf / [v^(k-2) w^n]
    (G). In the series regimes x, v <= 0.1 and s, w <= 0.01 for any tau, so
    every term is bounded"""
    N = _NSERIES
    F = numpy.zeros((N + 1, N // 2 + 1))
    R1 = numpy.zeros((N, N // 2 + 1))
    R0 = numpy.zeros((1, N // 2))
    H = numpy.zeros((N + 1, N // 2 + 1))
    E = numpy.zeros((N + 1, N // 2 + 1))
    G = numpy.zeros((N + 1, N // 2 + 1))
    for i in range(N + 1):
        for j in range((N - i) // 2 + 1):
            m = i + 2 * j
            c = _binom_neg(k, i) * _binom_neg(n, j)
            F[i, j] = c / (m + 2)
            if i > 0:
                R1[i - 1, j] = c * m / (m + 2)
            elif j > 0:
                R0[0, j - 1] = c * m / (m + 2)
            H[i, j] = c / (k + 2 * n - 1 + m)
            E[i, j] = c / (m + 1)
            G[i, j] = c / (k + 2 * n - 2 + m)
    return F, R1, R0, H, E, G


def _tables(xp, k, n):
    """_series_tables, also for a backend (e.g., traced) outer slope k"""
    if not is_backend_array(k):
        return _series_tables(k, n)
    N = _NSERIES
    i = numpy.arange(N + 1)[:, None]
    m = i + 2 * numpy.arange(N // 2 + 1)
    cn = numpy.where(m <= N, [_binom_neg(n, j) for j in range(N // 2 + 1)], 0.0)
    const = lambda v: asarray_on_device(xp, v, device_of(k), dtype=k.dtype)
    ck = xp.cumprod(
        xp.concat([const([1.0]), -(k + const(numpy.arange(N))) / const(i[1:, 0])]),
        axis=0,
    )
    c = ck[:, None] * const(cn)
    d = c * const(m / (m + 2.0))
    return (
        c / const(m + 2.0),
        d[1:],
        d[:1, 1:],
        c / (k + const(2 * n - 1.0 + m)),
        c / const(m + 1.0),
        c / (k + const(2 * n - 2.0 + m)),
    )


def _H_series(xp, x, tau, k, n):
    """Asymptotic series of _H_closed for x > max(1, tau): the integrand
    tau^(2n) s^(-k-2n) (1+1/s)^-k (1+tau^2/s^2)^-n expanded in 1/s"""
    v = 1.0 / x
    w2 = (tau * v) ** 2
    return v ** (k - 1) * w2**n * _poly2(xp, _tables(xp, k, n)[3], v, w2)


def _F_series(xp, x, tau, k, n, p):
    """F(x) / x^p from the Taylor series, p = 0, 1, 2 (no division at x=0)"""
    P = _poly2(xp, _tables(xp, k, n)[0], x, (x / tau) ** 2)
    return x ** (2 - p) * P if p < 2 else P


def _r2deriv_series(xp, x, tau, k, n):
    """a^3 d^2Phi/dr^2 / amp from the Taylor series: the 1/x terms of 4 pi rho
    and -2 M/r^3 cancel analytically"""
    _, R1, R0, *_ = _tables(xp, k, n)
    s = (x / tau) ** 2
    return _poly2(xp, R1, x, s) + x / (tau * tau) * _poly2(xp, R0, x, s)


def _E_series(xp, x, tau, k, n):
    """int_0^x 1 / [(1+s)^k (1+s^2/tau^2)^n] ds from the Taylor series"""
    return x * _poly2(xp, _tables(xp, k, n)[4], x, (x / tau) ** 2)


def _tail_series(xp, x, tau, k, n, p):
    """int_x^inf s^p / [(1+s)^k (1+s^2/tau^2)^n] ds from the asymptotic series,
    p = 0 (as _H_series) or 1, written with the positive power of 1/x so that
    it is 0 at x = inf for any k > 0"""
    v = 1.0 / x
    T = _tables(xp, k, n)[5 if p else 3]
    return tau ** (2 * n) * v ** (k + 2 * n - 1 - p) * _poly2(xp, T, v, (tau * v) ** 2)


def _quad_panels(tau_min, tau_max):
    """The number of panels of width <= _QUAD_DXI that cover the widest
    quadrature interval, _SMALL_X min(1, tau) to _LARGE_X max(1, tau), for
    tau_min <= tau <= tau_max"""
    L = math.log(_LARGE_X / _SMALL_X * max(tau_max, 1.0 / tau_min, 1.0))
    return math.ceil(L / _QUAD_DXI)


def _quad_rule(P):
    """P panels of the Gauss-Legendre rule: nodes in [0, 1] and weights"""
    return (
        ((numpy.arange(P)[:, None] + 0.5 + 0.5 * _GL_X) / P).ravel(),
        numpy.tile(_GL_W, P) / (2 * P),
    )


def _quad(xp, lo, hi, tau, k, n, p, rule):
    """int_lo^hi s^p / [(1+s)^k (1+s^2/tau^2)^n] ds by the composite
    Gauss-Legendre rule in ln s"""
    const = lambda v: asarray_on_device(xp, v, device_of(lo), dtype=lo.dtype)
    u, w = rule
    a = xp.log(lo)
    L = xp.log(hi) - a
    xi = a[..., None] + L[..., None] * const(u)
    s = xp.exp(xi)
    f = xp.exp(
        (1.0 + p) * xi
        - k * xp.log1p(s)
        - n * xp.log1p((s / const(tau)[..., None]) ** 2)
    )
    return L * xp.sum(f * const(w), axis=-1)


def _series_eta(xp, x, tau, k, n, which, q):
    """The q-th derivative with respect to eta = ln tau of the enclosed-mass
    Taylor series (which = 0, through s^j = (x/tau)^(2j)) or of the outer
    integral's asymptotic series (which = 3, through w^(n+j) = (tau/x)^(2n+2j))"""
    T = _tables(xp, k, n)[which]
    j = numpy.arange(T.shape[1])
    w = (-2.0 * j) ** q if which == 0 else (2.0 * (n + j)) ** q
    if is_backend_array(T):
        w = asarray_on_device(xp, w, device_of(T), dtype=T.dtype)
    if which == 0:
        return x**2 * _poly2(xp, T * w, x, (x / tau) ** 2)
    v = 1.0 / x
    return tau ** (2 * n) * v ** (k + 2 * n - 1) * _poly2(xp, T * w, v, (tau * v) ** 2)


def _ln_integrand(xp, xi, eta, k, n):
    """phi = x^2 / [(1+x)^k (1+x^2/tau^2)^n], the enclosed-mass integrand in
    xi = ln x, at x = e^xi and tau = e^eta, with the derivatives of ln phi: a
    (d/dxi), b (d/deta), c (d^2/dxi deta = -d^2/deta^2) and dc/dxi"""
    x = xp.exp(xi)
    q = xp.exp(2.0 * (xi - eta))
    phi = xp.exp(2.0 * xi - k * xp.log1p(x) - n * xp.log1p(q))
    a = 2.0 - k * x / (1.0 + x) - 2.0 * n * q / (1.0 + q)
    b = 2.0 * n * q / (1.0 + q)
    c = 4.0 * n * q / (1.0 + q) ** 2
    return phi, a, b, c, 8.0 * n * q * (1.0 - q) / (1.0 + q) ** 3


def _to_log(xp, D):
    """The derivatives D[..., p, q] = d^(p+q) f / dxi^p deta^q (p, q <= 2) of
    f > 0 -> those of ln f"""
    r = lambda p, q: D[..., p, q] / D[..., 0, 0]
    g00 = xp.log(D[..., 0, 0])
    g10 = r(1, 0)
    g20 = r(2, 0) - g10**2
    if D.shape[-1] == 1:
        return xp.stack([g00, g10, g20], axis=-1)[..., None]
    g01 = r(0, 1)
    g02 = r(0, 2) - g01**2
    g11 = r(1, 1) - g10 * g01
    g21 = r(2, 1) - g01 * (g20 + g10**2) - 2.0 * g10 * g11
    g12 = r(1, 2) - g10 * (g02 + g01**2) - 2.0 * g01 * g11
    g22 = (
        r(2, 2)
        - g01 * (g01 * (g20 + g10**2) + g21 + 2.0 * g10 * g11)
        - g02 * (g20 + g10**2)
        - g01 * (g21 + 2.0 * g10 * g11)
        - 2.0 * (g11**2 + g10 * g12)
    )
    G = ((g00, g01, g02), (g10, g11, g12), (g20, g21, g22))
    return xp.stack([xp.stack(g, axis=-1) for g in G], axis=-2)


def _ln_tables(xp, k, n, tau_min, tau_max, N=None):
    """Tables of ln F (F the enclosed mass in units of amp) and ln H (H the
    outer integral, int_r^inf 4 pi r' rho dr' in units of amp/a) with their
    first and second derivatives in xi = ln(r/a) and, for tau_min < tau_max,
    eta = ln(rc/a), on the nodes of a uniform grid over xi in
    [ln _SMALL_X min(1, tau_min), ln _LARGE_X max(1, tau_max)] and eta in [ln
    tau_min, ln tau_max]. The xi derivatives are those of the integrands; F,
    H and their eta derivatives are Gauss-Legendre quadratures between the
    nodes, started from the series at either end. N: the numbers of intervals
    (Nxi, Neta) for a traced tau range, else they follow from it. Returns the
    grid (xi0, hxi, Nxi, eta0, heta, Neta) and the two tables, [Neta+1,
    Nxi+1, 3, nq] with nq = 3 (1 for a single tau) of d^(p+q) / dxi^p deta^q.
    The grid is fixed: with backend parameters, their derivatives reach the
    tables' values (through k, and a single tau), not the nodes"""
    xi0 = stop_gradient(xp.log(_SMALL_X * xp.clip(tau_min, None, 1.0)))
    xi1 = stop_gradient(xp.log(_LARGE_X * xp.clip(tau_max, 1.0, None)))
    eta0, eta1 = xp.log(tau_min), xp.log(tau_max)
    if N is None:
        val = lambda v: float(as_numpy_constant(v))
        Nxi = int(numpy.ceil(val(xi1 - xi0) / _TABLE_H))
        Neta = int(numpy.ceil(val(eta1 - eta0) / _TABLE_H))
    else:
        Nxi, Neta = N
    hxi = (xi1 - xi0) / Nxi
    heta = (eta1 - eta0) / Neta if Neta else 1.0
    if Neta:
        eta0, heta = stop_gradient(eta0), stop_gradient(heta)
    nq = 3 if Neta else 1
    const = lambda v: (
        v if xp is numpy else asarray_on_device(xp, v, device_of(hxi), dtype=hxi.dtype)
    )
    xi = xi0 + hxi * const(numpy.arange(Nxi + 1))
    eta = (eta0 + heta * const(numpy.arange(Neta + 1)))[:, None]
    tau = xp.exp(eta[:, 0])
    # the quadrature nodes between the xi nodes
    xn = 0.5 * (xi[:-1] + xi[1:])[:, None] + 0.5 * hxi * const(_GL_X)
    concat = getattr(xp, "concat", None) or xp.concatenate
    tabs = []
    for p in (0, 1):  # F: x^2 rho; H: x rho, from the other end, so the sign
        phi, a, b, c, cx = _ln_integrand(xp, xi, eta, k, n)
        phi, a, sign = phi * xp.exp(-p * xi), a - p, 1.0 - 2.0 * p
        # D[..., p, q] = d^(p+q) / dxi^p deta^q: the q-th derivatives of the
        # values (D0) from the quadratures, the xi derivatives from the integrand
        D0 = []
        D1 = [sign * phi, sign * phi * b, sign * phi * (b * b - c)]
        D2 = [
            sign * phi * a,
            sign * phi * (a * b + c),
            sign * phi * (a * (b * b - c) + 2.0 * b * c - cx),
        ]
        phi, _, b, c, _ = _ln_integrand(xp, xn, eta[..., None], k, n)
        phi = phi * xp.exp(-p * xn)
        for q, g in enumerate((1.0, b, b * b - c)[:nq]):
            pan = 0.5 * hxi * xp.sum(phi * g * const(_GL_W), axis=-1)
            if p == 0:
                start = _series_eta(xp, xp.exp(xi0), tau, k, n, 0, q)[:, None]
                parts = [start, start + xp.cumsum(pan, axis=1)]
            else:
                start = _series_eta(xp, xp.exp(xi1), tau, k, n, 3, q)[:, None]
                cum = xp.flip(xp.cumsum(xp.flip(pan, axis=1), axis=1), axis=1)
                parts = [start + cum, start]
            D0.append(concat(parts, axis=1))
        D = xp.stack([xp.stack(Dp[:nq], axis=-1) for Dp in (D0, D1, D2)], axis=-2)
        tabs.append(_to_log(xp, D))
    return (xi0, hxi, Nxi, eta0, heta, Neta), tabs[0], tabs[1]


def _qh_basis(xp, t, h):
    """The quintic Hermite basis on [0, 1] with node spacing h, [..., node,
    order]: the weights of the value and of the first and second derivatives
    at either end"""
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    return xp.stack(
        [
            xp.stack(
                [
                    1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5,
                    (t - 6.0 * t3 + 8.0 * t4 - 3.0 * t5) * h,
                    0.5 * (t2 - 3.0 * t3 + 3.0 * t4 - t5) * h**2,
                ],
                axis=-1,
            ),
            xp.stack(
                [
                    10.0 * t3 - 15.0 * t4 + 6.0 * t5,
                    (-4.0 * t3 + 7.0 * t4 - 3.0 * t5) * h,
                    0.5 * (t3 - 2.0 * t4 + t5) * h**2,
                ],
                axis=-1,
            ),
        ],
        axis=-2,
    )


def _tab_interp(xp, grid, D, xi, eta):
    """The (bi)quintic Hermite interpolant of a table of _ln_tables at (xi,
    eta); eta is clamped to the table (rc(t) can only leave it by round-off)"""
    xi0, hxi, Nxi, eta0, heta, Neta = grid
    index = lambda i: i.astype(int) if xp is numpy else xp.astype(i, _index_dtype(xp))
    u = (xi - xi0) / hxi
    i = xp.clip(xp.floor(u), 0, Nxi - 1)
    wx = _qh_basis(xp, u - i, hxi)
    i = index(i)
    i = xp.stack([i, i + 1], axis=-1)
    if Neta == 0:
        return xp.sum(_take0(xp, D[0, :, :, 0], i) * wx, axis=(-2, -1))
    eta_c = xp.clip(eta, eta0, eta0 + Neta * heta)
    if xp is not numpy:  # (round-off: keep the derivative at the edges)
        eta_c = eta + stop_gradient(eta_c - eta)
    v = (eta_c - eta0) / heta
    j = xp.clip(xp.floor(v), 0, Neta - 1)
    we = _qh_basis(xp, v - j, heta)
    j = index(j)
    j = xp.stack([j, j + 1], axis=-1)
    # D at the four corners: [..., b (eta), a (xi), p, q]
    corners = _take0(
        xp,
        xp.reshape(D, (-1,) + tuple(D.shape[2:])),
        j[..., :, None] * (Nxi + 1) + i[..., None, :],
    )
    return xp.einsum("...bapq,...ap,...bq->...", corners, wx, we)


class TruncatedTwoPowerSphericalPotential(SphericalPotential):
    r"""Class that implements two-power potentials with an inner
    :math:`r^{-1}` cusp and any outer slope, with the truncation of Baltz,
    Marshall & Oguri (2009)

    .. math::

        \rho(r) = \frac{\mathrm{amp}}{4\,\pi\,a^3}\,\frac{1}{(r/a)\,(1+r/a)^{\beta-1}}\,\left(\frac{r_c^2}{r_c^2+r^2}\right)^n\,,

    the :class:`TwoPowerSphericalPotential` profile with :math:`\alpha = 1` with an
    outer fall-off steeper by :math:`r^{-2n}` beyond the truncation radius
    :math:`r_c`, which can depend on time; its mass is finite for any
    :math:`\beta > 1`. For :math:`\beta = 3` (NFW) and :math:`\beta = 4`
    (Hernquist), the enclosed mass and the potential are closed-form (see
    :class:`TruncatedNFWPotential` and :class:`TruncatedHernquistPotential`,
    which this class then equals). For other :math:`\beta` they are series
    expansions at small :math:`r` and beyond the truncation and Gauss-Legendre
    quadrature in :math:`\ln r` in between, at every evaluation (to
    :math:`\sim 10^{-15}` relative, but tens of times slower than the closed
    forms), so that on the JAX and PyTorch backends they can be differentiated
    with respect to every parameter, :math:`\beta` included;
    ``interpolate=True`` instead tabulates the quadrature in :math:`\ln r` (and
    in :math:`\ln r_c` for a time-dependent :math:`r_c`) when the potential is
    set up, to :math:`\sim 10^{-11}` relative, at about the cost of the closed
    forms (on the JAX and PyTorch backends, tables built from backend
    parameters are differentiable with respect to them; for a static
    :math:`r_c`, :class:`interpSphericalPotential` is an alternative). Has a C
    implementation, enabling fast orbit integration and the full 3D
    variational equations (``Orbit.integrate_dxdv``).

    The closed forms come from the partial-fraction decomposition of the
    (rational) enclosed-mass and outer-potential integrands, whose coefficients
    are written out in ``_pf_coeffs`` for these two inner profiles and any
    integer :math:`n`. Other integer two-power profiles (e.g., Jaffe) follow
    from the same decomposition and only need their own coefficients.
    """

    def __init__(
        self,
        amp=1.0,
        a=1.0,
        beta=4.0,
        rc=10.0,
        n=1,
        tgrid=None,
        interpolate=False,
        normalize=False,
        ro=None,
        vo=None,
    ):
        """
        Initialize a truncated two-power potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or Gxmass. This matches the ``amp`` convention of :class:`TwoPowerSphericalPotential`: as :math:`r_c \\to \\infty`, the density, forces and second derivatives become those of ``TwoPowerSphericalPotential(alpha=1, beta=beta)`` with the same ``amp`` and ``a``, and so does the potential for :math:`\\beta > 2` (as :math:`(a/r_c)^{\\beta-2}`).
        a : float or Quantity, optional
            Scale radius.
        beta : float, optional
            Outer power-law slope of the untruncated profile, > 1, as ``beta`` of :class:`TwoPowerSphericalPotential` with ``alpha=1`` (default: 4, Hernquist).
        rc : float, Quantity, or array, optional
            Truncation radius; with ``tgrid``, its values at the ``tgrid`` times.
        n : int, optional
            Exponent of the truncation (a positive integer; default: 1).
        tgrid : numpy.ndarray or Quantity, optional
            Times at which ``rc`` is given, for a time-dependent truncation radius. ``log rc(t)`` is the not-a-knot cubic spline through the logarithms of the given values, so that ``rc`` stays positive (a spline through ``rc`` itself can dip below zero); like any spline it can overshoot between the given values (e.g., a radius that drops quickly and then levels off can rebound by a few percent before the last value). ``rc`` is held at its end values outside ``tgrid``; ``amp`` and ``a`` do not change, so the inner profile stays fixed while the mass beyond :math:`r_c` changes.
        interpolate : bool, optional
            For ``beta`` other than 3 and 4, interpolate tables of the enclosed mass and of the potential, computed when the potential is set up (in ``r`` and, with ``tgrid``, in ``rc``), instead of integrating at every evaluation: tens of times faster, to ~1e-11 relative instead of ~1e-15 (default: False; on every backend, and differentiable with respect to backend parameters, also under jit; with a time-dependent ``rc``, a gradient with respect to ``beta`` through many evaluations, e.g., an orbit integration, is faster without, as the two-dimensional tables then depend on ``beta``).
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1. (at t=0).
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - Baltz, Marshall & Oguri (2009), JCAP 01, 015 (arXiv:0705.0682).
        - 2026-10-23 - Written - Bovy (UofT) & Claude Code
        - 2026-12-11 - Any outer slope - Bovy (UofT) & Claude Code

        """
        SphericalPotential.__init__(self, amp=amp, ro=ro, vo=vo, amp_units="mass")
        if int(n) != n or n < 1:
            raise ValueError(f"n= must be a positive integer, got {n!r}")
        self._n = int(n)
        if not under_trace(beta) and not bool(beta > 1.0):
            raise ValueError(f"beta= must be > 1, got {beta!r}")
        # (1+r/a) exponent of the untruncated profile: closed forms for NFW and
        # Hernquist, tables (quadratures on the backends) otherwise; a backend
        # beta, to differentiate with respect to it, is always the latter
        if is_backend_array(beta):
            self._general, self._k = True, beta - 1.0
        else:
            k = float(beta) - 1.0
            self._general = k not in (2.0, 3.0)
            self._k = k if self._general else int(k)
        a = conversion.parse_length(a, ro=self._ro)
        self._tdep = tgrid is not None
        if self._tdep:
            if isinstance(tgrid, (list, tuple)):
                tgrid = numpy.asarray(tgrid, dtype=float)
            if isinstance(rc, (list, tuple)):
                rc = numpy.asarray(rc, dtype=float)
            tgrid = numpy.asarray(
                conversion.parse_time(tgrid, ro=self._ro, vo=self._vo)
            )
            if tgrid.ndim != 1 or len(tgrid) < 2 or numpy.any(numpy.diff(tgrid) <= 0.0):
                raise ValueError(
                    "tgrid= must be a strictly increasing 1D array of >= 2 times"
                )
            rc = conversion.parse_length(rc, ro=self._ro)
            if is_backend_array(rc):
                if rc.shape != tgrid.shape:
                    raise ValueError("rc= must have one value per tgrid time")
            else:
                rc = numpy.asarray(rc, dtype=float)
                if rc.shape != tgrid.shape:
                    raise ValueError("rc= must have one value per tgrid time")
        else:
            rc = conversion.parse_length(rc, ro=self._ro)
        # Under a forced backend these arrive as plain floats; coerce them so the
        # potential is built ON the forced backend (a strict pass-through on
        # numpy). A backend a with a numpy rc table (or the reverse) takes the
        # backend's namespace, which get_namespace refuses to mix.
        backend_pars = [v for v in (a, rc) if is_backend_array(v)]
        xp = (
            namespace_from_arrays(backend_pars)
            if backend_pars
            else get_namespace(a, rc)
        )
        a, rc = coerce_coords(xp, a, rc)
        if not under_trace(rc) and bool(xp.any(xp.asarray(rc) <= 0.0)):
            raise ValueError("rc= must be positive")
        self.a = a
        self._scale = self.a
        if self._tdep:
            self._tgrid = tgrid
            self._rc_grid = rc
            # log rc(t) is the not-a-knot spline through log rc, so rc stays
            # positive; only its power-basis coefficients are kept (scipy
            # splines do not pickle), evaluated by eval_ppoly on every path --
            # the same Horner arithmetic as the C implementation
            if is_backend_array(rc):
                xr = get_namespace(rc)
                self._rc_c = cubic_spline_coeffs(xr, tgrid, xr.log(rc), bc="not-a-knot")
            else:
                self._rc_c = _scipy_interpolate.CubicSpline(
                    tgrid, numpy.log(rc), bc_type="not-a-knot"
                ).c
            self.rc = None
        else:
            self.rc = rc
        # the quadrature's panels (fixed for a traced rc/a) and the tables of
        # interpolate=True: numpy (and C) unless a parameter is differentiated,
        # then in its backend, so that they carry its derivatives (with fixed
        # sizes under a trace)
        self._lnF = None
        if self._general:
            if under_trace(a, rc):
                self._quad_P = _QUAD_P_TRACED
            else:
                self._quad_P = _quad_panels(*self._tau_range())
            self._quad_rule = _quad_rule(self._quad_P)
            if interpolate:
                pars = [
                    v
                    for v in (a, rc, self._k)
                    if under_trace(v) or requires_backend_grad(v)
                ]
                if pars:
                    xp = namespace_from_arrays(pars)
                    N = None
                    if under_trace(*pars):
                        N = (_TABLE_N_TRACED[0], _TABLE_N_TRACED[1] * self._tdep)
                    tabs = _ln_tables(xp, self._k, self._n, *self._tau_range(xp), N=N)
                else:
                    k = float(as_numpy(self._k))
                    tabs = _ln_tables(numpy, k, self._n, *self._tau_range())
                self._tab_grid, self._lnF, self._lnH = tabs
        if _normalize_requested(normalize):
            self.normalize(normalize)
        self.hasC = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True
        self.hasC_dens = True
        self._backend_compatible = True
        return None

    def _rc(self, t):
        """The truncation radius at time t (held constant outside tgrid)"""
        if not self._tdep:
            return self.rc
        arrs = [v for v in (self._rc_c, t) if is_backend_array(v)]
        if not arrs:
            return numpy.exp(
                eval_ppoly(
                    numpy,
                    self._tgrid,
                    self._rc_c,
                    numpy.asarray(t, dtype=float),
                    extrapolate="clip",
                )
            )
        xp = namespace_from_arrays(arrs)
        t = asarray_on_device(xp, t, device_of(arrs[0]))
        return xp.exp(
            eval_ppoly(xp, self._tgrid, self._rc_c, t * 1.0, extrapolate="clip")
        )

    def _tau_range(self, xp=numpy):
        """The smallest and largest rc(t)/a: at the nodes of tgrid or at the
        extrema of the log rc spline between them; floats, or for a backend xp
        arrays that carry the parameters' derivatives"""
        if xp is numpy:
            arr, a = as_numpy, float(as_numpy(self.a))
            if not self._tdep:
                return float(as_numpy(self.rc)) / a, float(as_numpy(self.rc)) / a
        else:
            like = next(
                v
                for v in (self.a, self.rc, getattr(self, "_rc_c", None), self._k)
                if is_backend_array(v)
            )
            arr = lambda v: asarray_on_device(xp, v, device_of(like), dtype=like.dtype)
            a = arr(self.a)
            if not self._tdep:
                return arr(self.rc) / a, arr(self.rc) / a
        c, dt = arr(self._rc_c), arr(numpy.diff(self._tgrid))
        lnrc = xp.log(arr(self._rc_grid))
        A, B, C = 3.0 * c[0], 2.0 * c[1], c[2]  # the derivative in each interval
        # its zeros where they exist, each operation kept finite elsewhere (AD)
        D = B * B - 4.0 * A * C
        quad, one = A != 0.0, xp.ones_like(A)
        vals = [lnrc]
        for sgn in (1.0, -1.0):
            u = xp.where(
                quad,
                (-B + sgn * xp.sqrt(xp.where(D > 0.0, D, one)))
                / (2.0 * xp.where(quad, A, one)),
                -C / xp.where(B != 0.0, B, one),
            )
            ok = xp.where(quad, D > 0.0, B != 0.0) & (u > 0.0) & (u < dt)
            u = xp.where(ok, u, 0.0 * u)
            val = ((c[0] * u + c[1]) * u + c[2]) * u + c[3]
            vals.append(xp.where(ok, val, lnrc[:-1]))
        v = (getattr(xp, "concat", None) or xp.concatenate)(vals)
        return xp.exp(xp.min(v)) / a, xp.exp(xp.max(v)) / a

    def _tables_on(self, xp, x):
        """The grid and the (lnF, lnH) tables of interpolate=True in x's
        namespace, device and dtype; numpy tables go to a backend once per
        device (but every time under a trace, where jax returns tracers)"""
        grid, tabs = self._tab_grid, (self._lnF, self._lnH)
        if xp is numpy:
            return grid, tabs
        cast = lambda v: (
            v
            if not is_backend_array(v) or v.dtype == x.dtype
            else xp.astype(v, x.dtype)
        )
        if is_backend_array(self._lnF):  # built from backend parameters
            return tuple(cast(g) for g in grid), tuple(cast(T) for T in tabs)
        # (Python floats: a numpy float64 would promote float32 data on jax)
        grid = tuple(g if isinstance(g, int) else float(g) for g in grid)
        dev = device_of(x)
        if under_trace(x):
            return grid, tuple(
                asarray_on_device(xp, T, dev, dtype=x.dtype) for T in tabs
            )
        key = (xp.__name__, repr(dev), repr(x.dtype))
        cache = self.__dict__.setdefault("_tab_dev_cache", {})
        if key not in cache:
            cache[key] = tuple(
                asarray_on_device(xp, T, dev, dtype=x.dtype) for T in tabs
            )
        return grid, cache[key]

    def __getstate__(self):
        # (the device copies of the tables are rebuildable backend arrays)
        return picklable_state(self, drop=("_tab_dev_cache",))

    def __setstate__(self, state):
        restore_state(self, state)

    def _F_general(self, xp, x, tau):
        """F(x) for the other outer slopes and x >= _SMALL_X min(1, tau): the
        Taylor series at x0 = _SMALL_X min(1, tau) plus the quadrature from x0
        (or the table) up to X = _LARGE_X max(1, tau), and beyond it F(X) plus
        the asymptotic series of int_X^x (also at x = inf: the total mass)"""
        k, n = self._k, self._n
        X = _LARGE_X * xp.clip(tau, 1.0, None)
        large = x > X
        xm = xp.where(large, X, x)
        if self._lnF is not None:
            grid, tabs = self._tables_on(xp, xm)
            F = xp.exp(_tab_interp(xp, grid, tabs[0], xp.log(xm), xp.log(tau)))
        else:
            x0 = _SMALL_X * xp.clip(tau, None, 1.0)
            F = _F_series(xp, x0, tau, k, n, 0) + _quad(
                xp, x0, xm, tau, k, n, 1, self._quad_rule
            )
        xl = xp.where(large, x, 2.0 * X)
        return F + xp.where(
            large,
            _tail_series(xp, X, tau, k, n, 1) - _tail_series(xp, xl, tau, k, n, 1),
            xp.zeros_like(F),
        )

    def _H_general(self, xp, x, tau):
        """H(x) for the other outer slopes and x <= _LARGE_X max(1, tau): the
        asymptotic series at x1 = _LARGE_X max(1, tau) plus the quadrature to x1
        (or the table) down to X = _SMALL_X min(1, tau), and below it H(X) plus
        the Taylor series of int_x^X"""
        k, n = self._k, self._n
        X = _SMALL_X * xp.clip(tau, None, 1.0)
        small = x < X
        xm = xp.where(small, X, x)
        if self._lnF is not None:
            grid, tabs = self._tables_on(xp, xm)
            H = xp.exp(_tab_interp(xp, grid, tabs[1], xp.log(xm), xp.log(tau)))
        else:
            x1 = _LARGE_X * xp.clip(tau, 1.0, None)
            H = _tail_series(xp, x1, tau, k, n, 0) + _quad(
                xp, xm, x1, tau, k, n, 0, self._quad_rule
            )
        xs = xp.where(small, x, xp.zeros_like(x))
        return H + xp.where(
            small,
            _E_series(xp, X, tau, k, n) - _E_series(xp, xs, tau, k, n),
            xp.zeros_like(H),
        )

    def _xp_x_tau(self, r, t, total=False):
        """(xp, x, tau, mu, nu): x = r/a and tau = rc(t)/a in one namespace,
        mu = min(1, tau) and nu = max(1, tau); total=True keeps r = inf (the
        total mass) from a, whose derivative would be 0 * inf there"""
        rc = self._rc(t)
        arrs = [v for v in (r, self.a, rc, self._k) if is_backend_array(v)]
        xp = namespace_from_arrays(arrs) if arrs else numpy
        if xp is not numpy:
            r = asarray_on_device(xp, r, device_of(arrs[0]))
        r = xp.asarray(r) * 1.0
        a = scalar_like(r, self.a)
        # tau on r's shape, namespace and dtype (a plain-float rc otherwise stays
        # a Python float, which torch's elementwise ops reject; rc(t) from a
        # numpy table at a float64 backend time would promote float32 r on jax)
        rc = scalar_like(r, rc)
        if self._tdep and is_backend_array(rc) and not is_backend_array(self._rc_c):
            rc = xp.astype(rc, r.dtype)
        tau = (xp.zeros_like(r) + rc) / a
        if total:
            fin = xp.isfinite(r)
            x = xp.where(fin, xp.where(fin, r, xp.zeros_like(r)) / a, r)
        else:
            x = r / a
        return xp, x, tau, xp.clip(tau, None, 1.0), xp.clip(tau, 1.0, None)

    def _Fx(self, xp, x, tau, mu, p):
        """F(x) / x^p, F the enclosed mass in units of amp: the Taylor series
        below the switch, the closed form above it; each evaluated only where
        it is used (the other at a safe point), so neither can NaN-poison AD"""
        k, n = self._k, self._n
        small = x < _SMALL_X * mu
        xs = xp.where(small, x, xp.zeros_like(x))
        xc = xp.where(small, _SMALL_X * mu + xp.zeros_like(x), x)
        series = _F_series(xp, xs, tau, k, n, p)
        if self._general:
            closed = self._F_general(xp, xc, tau)
        else:
            closed = _F_closed(xp, xc, tau, k, n)
        if p > 0:
            closed = closed / xc**p
        return xp.where(small, series, closed)

    def _H(self, xp, x, tau, nu):
        """int_x^inf 4 pi r rho dr in units of amp/a"""
        k, n = self._k, self._n
        large = x > _LARGE_X * nu
        xl = xp.where(large, x, 2.0 * _LARGE_X * nu + xp.zeros_like(x))
        xc = xp.where(large, _LARGE_X * nu + xp.zeros_like(x), x)
        if self._general:
            return xp.where(
                large,
                _tail_series(xp, xl, tau, k, n, 0),
                self._H_general(xp, xc, tau),
            )
        return xp.where(
            large, _H_series(xp, xl, tau, k, n), _H_closed(xp, xc, tau, k, n)
        )

    def _rdens(self, r, t=0.0):
        xp, x, tau, _, _ = self._xp_x_tau(r, t)
        a = scalar_like(x, self.a)
        return (
            (1.0 + (x / tau) ** 2) ** (-self._n)
            / (x * (1.0 + x) ** self._k)
            / (4.0 * numpy.pi * a**3)
        )

    def _rho_g(self, r, t):
        """(x, a, amp rho, g, dg/dx) with g = -dln rho/dx, for the density
        derivatives (galpy's spherical DFs call these with amp applied). Plain
        arithmetic (tau a scalar), so constantbetadf's eager jax derivative
        chain stays as short as main's"""
        a = self.a
        x = r / a
        tau = self._rc(t) / a
        k, n = self._k, self._n
        rho = (
            self._amp
            * (1.0 + (x / tau) ** 2) ** (-n)
            / (x * (1.0 + x) ** k)
            / (4.0 * numpy.pi * a**3)
        )
        s = tau**2 + x**2
        g = 1.0 / x + k / (1.0 + x) + 2.0 * n * x / s
        gp = -1.0 / x**2 - k / (1.0 + x) ** 2 + 2.0 * n * (tau**2 - x**2) / s**2
        return x, a, rho, g, gp

    def _ddensdr(self, r, t=0.0):
        _, a, rho, g, _ = self._rho_g(r, t)
        return -rho * g / a

    def _d2densdr2(self, r, t=0.0):
        _, a, rho, g, gp = self._rho_g(r, t)
        return rho * (g * g - gp) / a**2

    def _ddenstwobetadr(self, r, beta=0):
        """d/dr [rho r^(2 beta)], with amp applied"""
        x, a, rho, g, _ = self._rho_g(r, 0.0)
        return rho * (a * x) ** (2.0 * beta) * (2.0 * beta / x - g) / a

    def _rforce_jax(self, r):
        """The radial force with amp applied, in jax: constantbetadf
        differentiates it"""
        if not _JAX_LOADED:  # pragma: no cover
            raise ImportError(
                "Making use of _rforce_jax function requires the google/jax library"
            )
        tau = self._rc(0.0) / self.a
        x = r / self.a
        return -self._amp * self._Fx(jnp, x, tau, min(1.0, tau), 2) / self.a**2

    def _revaluate(self, r, t=0.0):
        xp, x, tau, mu, nu = self._xp_x_tau(r, t)
        a = scalar_like(x, self.a)
        return -(self._Fx(xp, x, tau, mu, 1) + self._H(xp, x, tau, nu)) / a

    def _rforce(self, r, t=0.0):
        xp, x, tau, mu, _ = self._xp_x_tau(r, t)
        a = scalar_like(x, self.a)
        return -self._Fx(xp, x, tau, mu, 2) / (a * a)

    def _r2deriv(self, r, t=0.0):
        xp, x, tau, mu, _ = self._xp_x_tau(r, t)
        k, n = self._k, self._n
        a = scalar_like(x, self.a)
        small = x < _SMALL_X * mu
        xs = xp.where(small, x, xp.zeros_like(x))
        xc = xp.where(small, _SMALL_X * mu + xp.zeros_like(x), x)
        series = _r2deriv_series(xp, xs, tau, k, n)
        # 4 pi rho - 2 M / r^3
        F = (
            self._F_general(xp, xc, tau)
            if self._general
            else _F_closed(xp, xc, tau, k, n)
        )
        closed = (1.0 + (xc / tau) ** 2) ** (-n) / (
            xc * (1.0 + xc) ** k
        ) - 2.0 * F / xc**3
        return xp.where(small, series, closed) / a**3

    def _mass(self, R, z=None, t=0.0):
        if z is not None:
            raise AttributeError  # use the general implementation
        xp, x, tau, mu, _ = self._xp_x_tau(R, t, total=True)
        if self._general:  # (finite at x = inf)
            return self._Fx(xp, x, tau, mu, 0)
        fin = xp.isfinite(x)
        xf = xp.where(fin, x, xp.zeros_like(x))
        return xp.where(
            fin,
            self._Fx(xp, xf, tau, mu, 0),
            _F_total(xp, tau, self._k, self._n) + xp.zeros_like(xf),
        )

    def _c_args(self):
        """The arguments of the C implementation: amp, a, k, n, Nt, then rc
        (static) or tgrid and the coefficients of the log rc spline; for the
        other outer slopes, then the number of panels and the Gauss-Legendre
        rule of the quadrature, and whether to interpolate tables instead,
        followed by the grid of the tables and the tables"""
        args = [self._amp, self.a, self._k, self._n]
        if not self._tdep:
            args = args + [0, self.rc]
        else:
            c = as_numpy(self._rc_c)
            args = (
                args
                + [len(self._tgrid)]
                + list(self._tgrid)
                + list(numpy.asarray(c, dtype=float).T.flatten())
            )
        if not self._general:
            return args
        args = args + [self._quad_P, len(_GL_X)] + list(_GL_X) + list(_GL_W)
        if self._lnF is None:
            return args + [0]
        return (
            args
            + [1]
            + [as_numpy_constant(g) for g in self._tab_grid]
            + list(as_numpy_constant(self._lnF).ravel())
            + list(as_numpy_constant(self._lnH).ravel())
        )


class TruncatedNFWPotential(TruncatedTwoPowerSphericalPotential):
    r"""Class that implements the NFW potential with the truncation of Baltz,
    Marshall & Oguri (2009)

    .. math::

        \rho(r) = \frac{\mathrm{amp}}{4\,\pi\,a^3}\,\frac{1}{(r/a)\,(1+r/a)^{2}}\,\left(\frac{r_c^2}{r_c^2+r^2}\right)^n\,,

    the :ref:`NFW <nfw>` profile with an outer fall-off steeper by
    :math:`r^{-2n}` beyond the truncation radius :math:`r_c`, which can depend
    on time. The enclosed mass and the potential are closed-form (logarithms,
    arctangents and rational functions) for any integer :math:`n \geq 1`,
    with series expansions where the closed forms lose precision (small
    :math:`r`, and the potential's outer integral at large :math:`r`). Has a C
    implementation, enabling fast orbit integration and the full 3D variational
    equations (``Orbit.integrate_dxdv``).

    """

    _beta = 3.0  # the outer slope

    def __init__(
        self,
        amp=1.0,
        a=1.0,
        rc=10.0,
        n=1,
        tgrid=None,
        normalize=False,
        ro=None,
        vo=None,
    ):
        """
        Initialize a truncated NFW potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or Gxmass. This is the NFW mass-scale :math:`4\\pi\\,\\rho_s\\,a^3`, matching the ``amp`` convention of :ref:`NFWPotential <nfw>` (as :math:`r_c \\to \\infty` the two potentials coincide for equal ``amp`` and ``a``).
        a : float or Quantity, optional
            Scale radius.
        rc : float, Quantity, or array, optional
            Truncation radius; with ``tgrid``, its values at the ``tgrid`` times.
        n : int, optional
            Exponent of the truncation (a positive integer; default: 1).
        tgrid : numpy.ndarray or Quantity, optional
            Times at which ``rc`` is given, for a time-dependent truncation radius. ``log rc(t)`` is the not-a-knot cubic spline through the logarithms of the given values, so that ``rc`` stays positive (a spline through ``rc`` itself can dip below zero); like any spline it can overshoot between the given values (e.g., a radius that drops quickly and then levels off can rebound by a few percent before the last value). ``rc`` is held at its end values outside ``tgrid``; ``amp`` and ``a`` do not change, so the inner profile stays fixed while the mass beyond :math:`r_c` changes.
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1. (at t=0).
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - Baltz, Marshall & Oguri (2009), JCAP 01, 015 (arXiv:0705.0682).
        - 2026-10-23 - Written - Bovy (UofT) & Claude Code

        """
        TruncatedTwoPowerSphericalPotential.__init__(
            self,
            amp=amp,
            a=a,
            beta=self._beta,
            rc=rc,
            n=n,
            tgrid=tgrid,
            normalize=normalize,
            ro=ro,
            vo=vo,
        )


class TruncatedHernquistPotential(TruncatedTwoPowerSphericalPotential):
    r"""Class that implements the Hernquist potential with the truncation of
    Baltz, Marshall & Oguri (2009)

    .. math::

        \rho(r) = \frac{\mathrm{amp}}{4\,\pi\,a^3}\,\frac{1}{(r/a)\,(1+r/a)^{3}}\,\left(\frac{r_c^2}{r_c^2+r^2}\right)^n\,,

    the :ref:`Hernquist <hernquist>` profile with an outer fall-off steeper by
    :math:`r^{-2n}` beyond the truncation radius :math:`r_c`, which can depend
    on time. The enclosed mass and the potential are closed-form (logarithms,
    arctangents and rational functions) for any integer :math:`n \geq 1`,
    with series expansions where the closed forms lose precision (small
    :math:`r`, and the potential's outer integral at large :math:`r`). Has a C
    implementation, enabling fast orbit integration and the full 3D variational
    equations (``Orbit.integrate_dxdv``).

    """

    _beta = 4.0  # the outer slope

    def __init__(
        self,
        amp=1.0,
        a=1.0,
        rc=10.0,
        n=1,
        tgrid=None,
        normalize=False,
        ro=None,
        vo=None,
    ):
        """
        Initialize a truncated Hernquist potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or Gxmass. This matches the ``amp`` convention of :ref:`HernquistPotential <hernquist>` (as :math:`r_c \\to \\infty` the two potentials coincide for equal ``amp`` and ``a``; the untruncated total mass is amp/2).
        a : float or Quantity, optional
            Scale radius.
        rc : float, Quantity, or array, optional
            Truncation radius; with ``tgrid``, its values at the ``tgrid`` times.
        n : int, optional
            Exponent of the truncation (a positive integer; default: 1).
        tgrid : numpy.ndarray or Quantity, optional
            Times at which ``rc`` is given, for a time-dependent truncation radius. ``log rc(t)`` is the not-a-knot cubic spline through the logarithms of the given values, so that ``rc`` stays positive (a spline through ``rc`` itself can dip below zero); like any spline it can overshoot between the given values (e.g., a radius that drops quickly and then levels off can rebound by a few percent before the last value). ``rc`` is held at its end values outside ``tgrid``; ``amp`` and ``a`` do not change, so the inner profile stays fixed while the mass beyond :math:`r_c` changes.
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1. (at t=0).
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - Baltz, Marshall & Oguri (2009), JCAP 01, 015 (arXiv:0705.0682).
        - 2026-10-23 - Written - Bovy (UofT) & Claude Code

        """
        TruncatedTwoPowerSphericalPotential.__init__(
            self,
            amp=amp,
            a=a,
            beta=self._beta,
            rc=rc,
            n=n,
            tgrid=tgrid,
            normalize=normalize,
            ro=ro,
            vo=vo,
        )

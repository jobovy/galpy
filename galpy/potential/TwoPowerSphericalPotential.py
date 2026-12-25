###############################################################################
#   TwoPowerSphericalPotential.py: General class for potentials derived from
#                                  densities with two power-laws
#
#                                                    amp
#                             rho(r)= ------------------------------------
#                                      (r/a)^\alpha (1+r/a)^(\beta-\alpha)
###############################################################################
import functools
import math

import numpy
from scipy import optimize, special

from ..backend import (
    asarray_on_device,
    branch_where,
    coerce_coords,
    device_of,
    get_namespace,
    is_backend_array,
    radial_limits,
    scalar_like,
    to_host,
)
from ..backend import special as _bspecial
from ..backend._coerce import (
    as_backend_constant,
    exprel,
    fill_where,
    mask_where,
    power_series,
    promote_scalars,
)
from ..backend._namespaces import concretely_true, has_concrete_truth_value
from ..backend.special._fallback.hyp2f1 import hyp2f1_euler
from ..backend.special.incomplete_beta import (
    incomplete_beta_hi_xp,
    incomplete_beta_lo_series_xp,
    incomplete_beta_xp,
)
from ..util import conversion
from ..util._optional_deps import _APY_LOADED, _JAX_LOADED
from ..util.special import (
    hyp2f1_1,
    incomplete_beta,
    incomplete_beta_hi,
    incomplete_beta_split,
)
from .Potential import (
    Potential,
    _normalize_requested,
    _pot_solve_namespace,
    kms_to_kpcGyrDecorator,
)

# NFW's closed forms subtract terms of order 1/r^2 that cancel to leading
# order, losing ~eps/x^2 (force, mass) and ~eps/x^3 (second derivatives) at
# x = r/a << 1 (e.g. R2deriv 3e2 off at x=1e-6). Below _NFW_SMALL_X they use,
# with t = x/(2+x) and S = sum_{m>=1} t^(2m+1)/(2m+1) (log1p(x) = 2 atanh(t),
# all terms positive; truncation < 1e-17 at x = 0.25)
#   h(x) = log1p(x) - x/(1+x) = 2 t^2/(1+t) + 2 S        [dPhi/dr = h/r^2]
#   k(x) = x^2/(1+x)^2 - 2h(x) = -4 t^3/(1+t)^2 - 4 S    [Phi'' = k/r^3]
# above it the original formulas. The C implementation (NFWPotential.c) does
# the same.
_NFW_SMALL_X = 0.25
_NFW_S = [1.0 / (2 * m + 3) for m in range(8)]


def _nfw_tu_S(xp, x):
    """(t, t/(1+t), S) for h and k above; S/t^3 = 1/3 + O(t^2) keeps the
    derivative finite at t = 0"""
    t = x / (2.0 + x)
    t2 = t * t
    # Horner over all coefficients, then * t2 * t: the numpy formula's order
    S = (_NFW_S[0] + power_series(xp, t2, _NFW_S[1:], 1)) * t2 * t
    return t, t / (1.0 + t), S


def _nfw_hx(xp, x):
    t, u, S = _nfw_tu_S(xp, x)
    return 2.0 * (t * t / (1.0 + t) + S)  # t*t/(1+t), as the numpy formula


def _nfw_masked(xp, small, r, a):
    """(r, x = r/a) on the small-x mask, 0.05 a elsewhere (keeping the dead
    branches finite).

    Masks r BEFORE dividing by a: masking x = r/a after would leave d(r/a)/da
    = -inf (r = inf) in the dead branch's backward, 0 * inf = NaN. Use the
    returned r, not x * a: the latter's d/da cancels only in exact arithmetic."""
    rs = mask_where(xp, small, r, 0.05 * a)
    return rs, rs / a


def _nfw_h(xp, small, r, a):
    """h(x) / r^3 on the small-x mask (dPhi/dr = h / r^2)."""
    rs, xs = _nfw_masked(xp, small, r, a)
    return _nfw_hx(xp, xs) / (rs * rs * rs)


def _nfw_hk(xp, small, r, a):
    """(r, h(x), k(x)) on the small-x mask; the callers divide by r^5 last,
    as the numpy formula does."""
    rs, xs = _nfw_masked(xp, small, r, a)
    t, u, S = _nfw_tu_S(xp, xs)
    return rs, 2.0 * (t * u + S), -4.0 * (t * u * u + S)


# TwoPowerSphericalPotential's potential through two incomplete beta integrals
# (w = x/(1+x), x = r/a):
#   Phi = -(1/a) [M(x)/x + O(x)],  M = B_w(3-alpha, beta-3),
#   O = int_x^inf t^(1-alpha) (1+t)^(alpha-beta) dt = B_{1-w}(beta-2, 2-alpha),
# (galpy.util.special.incomplete_beta). Unlike the closed forms in Gamma(beta-3)
# and hyp2f1(..., -a/r), this has no cancellation as beta -> 3 or alpha -> 2
# and no Gamma overflow at large beta.
# Forces and second derivatives from the same M (amp = 1; 4 pi rho a^3 = D =
# w^-alpha s^beta): dPhi/dr / r = M/(x a)^3 and, by Poisson,
#   Phi'' = 4 pi rho - 2 dPhi/dr / r,  Phi'' - dPhi/dr / r = 4 pi rho - 3 dPhi/dr / r.
# Below the split c of incomplete_beta, M = w^p s^q / p (1 + G) with
# G = 2F1(1, p+q; p+1; w) - 1 = (p+q)/(p+1) w 2F1(1, p+q+1; p+2; w), so with
# E = D/p these are E (1 + G), E (1 - alpha - 2 G) and -E (alpha + 3 G): the
# x^-alpha terms of 4 pi rho and k M/x^3 that cancel at alpha = 1 (k = 2) and
# alpha = 0 (k = 3) are subtracted in closed form. Only for alpha < 1.5
# (_TP_GFORM_ALPHA): D - k M/x^3 loses at most (3-alpha)/|3-k-alpha| <~ 3
# above it. M/x^3 itself is always E 2F1(1, p+q; p+1; w), never E (1 + G):
# 1 + G cancels where G -> -1 (alpha -> 3, beta << 0). Above c, D - k M/x^3 directly:
# those cancellations are small-x ones. No hyp2f1(..., -r/a): that was 3e-3
# off at beta = 3 +- 1e-12 and NaN at large beta and r.
_TP_GFORM_ALPHA = 1.5
_TP_POW_MAX = 600.0


def _tp_radial(alpha, beta, w, s, hess):
    """(M/x^3,) or, if hess, (M/x^3, Phi'' a^3, (Phi'' - Phi'/r) a^3)"""
    p, q = 3.0 - alpha, beta - 3.0
    c = incomplete_beta_split(p, q)
    if numpy.ndim(w) == 0:
        if w <= c:
            return _tp_radial_lo(alpha, beta, w, s, hess)
        return _tp_radial_hi(alpha, beta, w, s, c, hess)
    w = numpy.asarray(w, dtype=float)
    s = numpy.asarray(s, dtype=float)
    lo = w <= c
    out = numpy.empty((3 if hess else 1,) + w.shape)
    if numpy.any(lo):
        out[:, lo] = _tp_radial_lo(alpha, beta, w[lo], s[lo], hess)
    if not numpy.all(lo):
        out[:, ~lo] = _tp_radial_hi(alpha, beta, w[~lo], s[~lo], c, hess)
    return tuple(out)


def _tp_radial_lo(alpha, beta, w, s, hess):
    p, q = 3.0 - alpha, beta - 3.0
    E = w**-alpha * s**beta / p
    m = E * hyp2f1_1(p + q, p + 1.0, w)  # not E (1 + G): G -> -1 cancels
    if not hess:
        return (m,)
    if alpha >= _TP_GFORM_ALPHA:
        D = p * E
        return m, D - 2.0 * m, D - 3.0 * m
    G = (p + q) / (p + 1.0) * w * hyp2f1_1(p + q + 1.0, p + 2.0, w)
    return m, E * (1.0 - alpha - 2.0 * G), -E * (alpha + 3.0 * G)


def _tp_radial_hi(alpha, beta, w, s, c, hess):
    m = incomplete_beta_hi(3.0 - alpha, beta - 3.0, s, c) * (s / w) ** 3
    if not hess:
        return (m,)
    D = w**-alpha * s**beta
    return m, D - 2.0 * m, D - 3.0 * m


def _tp_radial_xp(xp, alpha, beta, w, s, hess):
    """_tp_radial for backend w, s (as xp.stack of its outputs)"""
    p, q = 3.0 - alpha, beta - 3.0
    c = incomplete_beta_split(p, q)
    lo = w <= c
    one = xp.ones_like(w * 1.0)

    def below():
        wl = xp.where(lo, w, 0.5 * c * one)
        sl = xp.where(lo, s, (1.0 - 0.5 * c) * one)
        E = wl**-alpha * sl**beta / p
        # M = E 2F1(1, p+q; p+1; w), not E (1 + G): G -> -1 cancels
        m = E * incomplete_beta_lo_series_xp(xp, p, q, c, wl)
        if not hess:
            return xp.stack([m])
        if alpha >= _TP_GFORM_ALPHA:
            return xp.stack([m, p * E - 2.0 * m, p * E - 3.0 * m])
        # G = 2F1(1, p+q; p+1; w) - 1 = (p+q)/(p+1) w 2F1(1, p+q+1; p+2; w)
        G = (p + q) / (p + 1.0) * wl
        G = G * incomplete_beta_lo_series_xp(xp, p + 1.0, q, c, wl)
        return xp.stack([m, E * (1.0 - alpha - 2.0 * G), -E * (alpha + 3.0 * G)])

    def above():
        sh = xp.where(lo, 0.5 * (1.0 - c) * one, s)
        wh = xp.where(lo, (1.0 - 0.5 * (1.0 - c)) * one, w)  # 1 - sh, exactly
        m = incomplete_beta_hi_xp(xp, p, q, sh, wh, c) * (sh / wh) ** 3
        if not hess:
            return xp.stack([m])
        D = wh**-alpha * sh**beta
        return xp.stack([m, D - 2.0 * m, D - 3.0 * m])

    return branch_where(xp, lo, below, above)


def _tp_radial_backend(xp, alpha, beta, x, hess):
    """_tp_radial for backend-array (differentiable) exponents, as 2F1s at -x
    on the backend's Euler route (incomplete_beta's series need concrete
    exponents): M/x^3 = x^-alpha / p 2F1(beta-alpha, p; p+1; -x), and below
    the split G = (p+q)/(p+1) x 2F1(1-q, 1; p+2; -x); all positive-term."""
    p, q = 3.0 - alpha, beta - 3.0
    m = x**-alpha / p * hyp2f1_euler(xp, beta - alpha, p, p + 1.0, -x)
    # at large beta the grid under-resolves (1+xt)^(alpha-beta) beyond x ~ 1:
    # B(p, q) - x^-q/q 2F1(beta-alpha, q; q+1; -1/x) there (beta > 4 keeps
    # the subtraction to < 1 digit)
    tail = (x > 1.0) & (beta > 4.0)
    xt, qt = xp.where(tail, x, 2.0), xp.where(beta > 4.0, q, 2.0)  # 2F1 params: 0-d
    Mt = _backend_beta(xp, p, qt) - xt**-qt / qt * hyp2f1_euler(
        xp, beta - alpha, qt, qt + 1.0, -1.0 / xt
    )
    m = xp.where(tail, Mt / xt**3.0, m)
    if not hess:
        return (m,)
    D = x**-alpha * (1.0 + x) ** (alpha - beta)
    # as _tp_radial: the G form only below incomplete_beta_split, alpha < 1.5
    pq2 = p + q + 2.0
    c = (p + 1.0) / xp.where(pq2 > 0.0, pq2, 1.0)
    c = xp.where((pq2 > 0.0) & (c < 0.9), c, 0.9)
    gform = (alpha < _TP_GFORM_ALPHA) & (x / (1.0 + x) <= c)
    xg = xp.where(gform, x, 0.5 * c / (1.0 - 0.5 * c))  # (1+x)^(q-1) finite
    E = xg**-alpha * (1.0 + xg) ** (alpha - beta) / p
    G = (p + q) / (p + 1.0) * xg * hyp2f1_euler(xp, 1.0 - q, 1.0, p + 2.0, -xg)
    return (
        m,
        xp.where(gform, E * (1.0 - alpha - 2.0 * G), D - 2.0 * m),
        xp.where(gform, -E * (alpha + 3.0 * G), D - 3.0 * m),
    )


def _tp_outer_backend(xp, alpha, beta, x):
    """O(x) = int_x^inf t^(1-alpha) (1+t)^(alpha-beta) dt for backend
    exponents: x^(2-beta)/(beta-2) 2F1(beta-alpha, beta-2; beta-1; -1/x) for
    x^(2-beta) < e^600 (or alpha >= 2), else B(2-alpha, beta-2) - int_0^x."""
    be2 = beta - 2.0
    head = (be2 * xp.log(x) < -_TP_POW_MAX) & (alpha < 2.0)
    xt = xp.where(head, 1.0, x)
    tail = xt**-be2 / be2 * hyp2f1_euler(xp, beta - alpha, be2, be2 + 1.0, -1.0 / xt)
    al = xp.where(alpha < 2.0, alpha, 1.0)
    xh = xp.where(head, x, 0.5)
    inner = xh ** (2.0 - al) / (2.0 - al)
    inner = inner * hyp2f1_euler(xp, beta - al, 2.0 - al, 3.0 - al, -xh)
    return xp.where(head, _backend_beta(xp, 2.0 - al, be2) - inner, tail)


def _backend_beta(xp, p, q, finite=None):
    """B(p, q) for backend p, q; inf where not ``finite`` (safe dead branch)"""
    if finite is not None:
        p, q = xp.where(finite, p, 1.0), xp.where(finite, q, 1.0)
    B = xp.exp(_bspecial.gammaln(p) + _bspecial.gammaln(q) - _bspecial.gammaln(p + q))
    return B if finite is None else xp.where(finite, B, math.inf)


def _force_at_infinity(beta, a):
    """dPhi/dr (amp = 1) as r -> inf: M(x) / (x a)^2 -> 0 for beta > 1,
    1 / (2 a^2) at beta = 1 (M ~ x^2 / 2), inf for beta < 1"""
    if beta > 1.0:
        return 0.0
    return 0.5 / a**2.0 if beta == 1.0 else numpy.inf


def _backend_limit_at_infinity(xp, component, beta, a, X, Xinf, Yinf):
    """The limits below for a backend-array beta, selected rather than branched"""
    if component == "Rz":
        lim = 0.0
    elif component == "RR":
        lim = xp.where(beta == 0.0, 1.0 / (3.0 * a**3.0), 0.0)
    else:
        F = xp.where(beta > 1.0, 0.0, xp.where(beta == 1.0, 0.5 / a**2.0, math.inf))
        along = -F * xp.sign(xp.where(Xinf, X, 1.0))
        both = xp.where(beta > 1.0, 0.0, math.nan)
        lim = xp.where(Xinf & Yinf, both, xp.where(Xinf, along, 0.0))
        lim = xp.where(beta == 0.0, -X / (3.0 * a**3.0), lim)
    return xp.where(beta < 0.0, math.nan, lim)


def _limit_at_infinite_radius(component):
    """The value at r = inf, where the expressions are inf * 0 (R f(r),
    z^2 f(r) / r^2, ...); ``component`` is "R" or "z" (forces), "RR" (R2deriv)
    or "Rz" (Rzderiv). For beta > 0 the force along an infinite coordinate is
    -dPhi/dr(inf) (_force_at_infinity) and the transverse force and every
    second derivative -> 0; with both coordinates infinite the direction is
    undefined: 0 if dPhi/dr -> 0, else NaN. At beta = 0 (M ~ x^3/3) dPhi/dr / r
    and Phi'' both -> 1/(3 a^3): the forces are -(R, z)/(3 a^3), R2deriv and
    z2deriv 1/(3 a^3), Rzderiv 0. At beta < 0 the density increases outward and
    the limits depend on the direction and on beta: NaN (finite radii are
    unaffected). amp = 0 is 0 (no 0 * inf). Finite inputs are
    untouched; under a trace the infinite entries are masked (finite
    stand-ins, so the unused branch cannot NaN the gradient)."""

    def decorator(method):
        @functools.wraps(method)
        def wrapper(self, R, z, phi=0.0, t=0.0):
            xp = get_namespace(R, z)
            R, z = coerce_coords(xp, R, z)
            Rinf, zinf = xp.isinf(R), xp.isinf(z)
            inf = Rinf | zinf
            anyinf = xp.any(inf)
            if has_concrete_truth_value(anyinf) and not bool(anyinf):
                return method(self, R, z, phi=phi, t=t)
            out = method(
                self, xp.where(inf, 1.0, R), xp.where(inf, 0.0, z), phi=phi, t=t
            )
            amp0 = scalar_like(R, self._amp) == 0.0  # traced for a differentiated amp
            if has_concrete_truth_value(amp0):
                if bool(amp0):
                    return xp.where(inf, 0.0, out)
                amp0 = None
            X, Xinf, Yinf = (R, Rinf, zinf) if component == "R" else (z, zinf, Rinf)
            if self._backend_shape:
                lim = _backend_limit_at_infinity(
                    xp, component, self.beta, self.a, X, Xinf, Yinf
                )
            elif self.beta < 0.0:
                lim = numpy.nan
            elif component == "Rz":
                lim = 0.0
            elif component == "RR":
                lim = 1.0 / (3.0 * self.a**3.0) if self.beta == 0.0 else 0.0
            elif self.beta == 0.0:
                lim = -X / (3.0 * self.a**3.0)
            else:
                F = _force_at_infinity(self.beta, self.a)
                along = -F * xp.sign(xp.where(Xinf, X, 1.0))
                both = 0.0 if self.beta > 1.0 else numpy.nan
                lim = xp.where(Xinf & Yinf, both, xp.where(Xinf, along, 0.0))
            if amp0 is not None:
                lim = xp.where(amp0, 0.0, lim)
            return xp.where(inf, lim, out)

        return wrapper

    return decorator


if _APY_LOADED:
    from astropy import units
if _JAX_LOADED:
    import jax.numpy as jnp


# Explicit surface densities of the Hernquist, Jaffe, and NFW profiles
# Sigma(R,z) = int_{-z}^{z} dz' rho(sqrt(R^2+z'^2)). With z' = R sinh(u) and
# t = tanh(u/2), R cosh(u) + a = [A + B t^2] / (1 - t^2) with A = a + R and
# B = R - a, so each is int_0^T dt of a rational function of t^2, with
# T = tanh(u_z/2) = z / (r + R) in [-1, 1] (and T = +/-1 for an infinite z):
#
#   Hernquist: a / pi   int_0^T dt (1-t^2)^2 / (A + B t^2)^3
#   NFW:       1 / pi   int_0^T dt (1-t^2)   / (A + B t^2)^2
#   Jaffe:     a/(pi R) int_0^T dt (1-t^2)^2 / [(1+t^2) (A + B t^2)^2]
#
# The integrand is regular at R = a (B = 0) and on the sphere r = a, where the
# expressions in terms of arctan[z/sqrt(R^2-a^2)] used before lost all digits
# to cancellation. It is evaluated in one of two ways:
#
#   * R < a and x = T sqrt(-B/A) > 1/2: in closed form, from
#     K_k = int_0^T dt / (A + B t^2)^k with K_1 = arctanh(x) / sqrt(-A B),
#     K_2 = [T / s + K_1] / (2A), K_3 = [T / s^2 + 3 K_2] / (4A), and
#     s = A + B T^2. For R -> 0 and z >> R, x -> 1 and s -> 0: s is computed
#     as 2 R (a + r) / (r + R), which is exact, and
#     arctanh(x) = ln[(1 + x) / sqrt(s / A)]. The combinations of the K_k
#     lose at most a factor (A/B)^2 <= 16 of round-off;
#   * otherwise: by Gauss-Legendre quadrature in t on [0, T]. The poles of the
#     integrand are at t = +/- i sqrt(A/B) (R > a; modulus >= 1) or
#     +/- sqrt(-A/B) (R < a; at least 2 T away from zero), and at +/- i for
#     Jaffe, so the error of an n-point rule decreases at least as 4.6^(-2n):
#     the 16 nodes used give round-off for all R and z in this branch (12
#     nodes leave 4e-14).
# Each is evaluated only at the positions where it is used.
_SURFDENS_NODES, _SURFDENS_WEIGHTS = numpy.polynomial.legendre.leggauss(16)
_SURFDENS_NODES = 0.5 * (_SURFDENS_NODES + 1.0)
_SURFDENS_WEIGHTS = 0.5 * _SURFDENS_WEIGHTS
_SURFDENS_CLOSED_XMIN = 0.5


def _surfdens_rational(R, z, a, closed_form, integrand):
    """
    Evaluate int_0^T dt of the rational integrand of the surface density of a profile with scale radius a, with the substitution t = tanh(u/2), z = R sinh(u).

    Parameters
    ----------
    R : float or numpy.ndarray
        Cylindrical Galactocentric radius.
    z : float or numpy.ndarray
        Vertical height; can be infinite.
    a : float
        Scale radius.
    closed_form : callable
        closed_form(T, A, B, q, R, K1): the integral in closed form, for R < a, with T = z / (r + R), A = a + R, B = R - a, q = (A + B T^2) / (2R), and K1 = int_0^T dt / (A + B t^2).
    integrand : callable
        integrand(t2, A, B, R): the integrand as a function of t^2, for the Gauss-Legendre rule.

    Returns
    -------
    float or numpy.ndarray
        The integral; +/- infinity for R = 0 (zero for z = 0). A scalar for scalar R and z.

    Notes
    -----
    - 2026-12-23 - Written - Bovy (UofT)

    """
    xp = get_namespace(R, z)
    if xp is not numpy:
        R, z = coerce_coords(xp, R, z)
        return _surfdens_rational_backend(xp, R, z, a, closed_form, integrand)
    scalar = numpy.ndim(R) == 0 and numpy.ndim(z) == 0
    if scalar:
        # Plain floats: much less overhead than arrays of one element
        R, z = float(R), float(z)
        if R == 0.0:
            return 0.0 if z == 0.0 else numpy.copysign(numpy.inf, z)
        anyorigin = False
        if numpy.isinf(z):
            T, q = numpy.sign(z), 1.0
        else:
            rpR = numpy.sqrt(R * R + z * z) + R
            T, q = z / rpR, (a + rpR - R) / rpR
    else:
        R, z = numpy.broadcast_arrays(
            numpy.asarray(R, dtype="float"), numpy.asarray(z, dtype="float")
        )
        origin = R == 0.0
        anyorigin = numpy.any(origin)
        if anyorigin:
            R = numpy.where(origin, 1.0, R)
        infinite = numpy.isinf(z)
        zf = numpy.where(infinite, 1.0, z) if numpy.any(infinite) else z
        rpR = numpy.sqrt(R * R + zf * zf) + R
        # q = (A + B T^2) / (2R) = (a + r) / (r + R), without cancellation
        T, q = zf / rpR, (a + rpR - R) / rpR
        if zf is not z:
            T, q = (
                numpy.where(infinite, numpy.sign(z), T),
                numpy.where(infinite, 1.0, q),
            )
    A, B = a + R, R - a
    closed = (B < 0.0) & (T * T * -B > _SURFDENS_CLOSED_XMIN**2.0 * A)
    nclosed = numpy.count_nonzero(closed)

    def closed_branch(T, A, B, q, R):
        x = numpy.fabs(T) * numpy.sqrt(-B / A)
        # arctanh(x) = ln[(1 + x) / sqrt(1 - x^2)], 1 - x^2 = 2 R q / A
        K1 = (
            numpy.sign(T)
            * numpy.log((1.0 + x) / numpy.sqrt(2.0 * R * q / A))
            / numpy.sqrt(-A * B)
        )
        return closed_form(T, A, B, q, R, K1)

    def quadrature_branch(T, A, B, R):
        if not scalar:
            T, A, B, R = T[..., None], A[..., None], B[..., None], R[..., None]
        t = T * _SURFDENS_NODES
        out = numpy.sum(_SURFDENS_WEIGHTS * integrand(t * t, A, B, R), axis=-1)
        return T * out if scalar else T[..., 0] * out

    if nclosed == numpy.size(closed):
        out = closed_branch(T, A, B, q, R)
    elif nclosed == 0:
        out = quadrature_branch(T, A, B, R)
    else:
        # Each only where it is used
        out = numpy.empty(closed.shape)
        rest = ~closed
        out[closed] = closed_branch(
            T[closed], A[closed], B[closed], q[closed], R[closed]
        )
        out[rest] = quadrature_branch(T[rest], A[rest], B[rest], R[rest])
    if anyorigin:
        # The surface density on the axis is infinite for these profiles
        out = numpy.where(
            origin, numpy.where(T == 0.0, 0.0, numpy.copysign(numpy.inf, T)), out
        )
    return out


def _surfdens_rational_backend(xp, R, z, a, closed_form, integrand):
    # _surfdens_rational for jax and torch: both ways at every position, with
    # stand-ins where one is not used that keep its derivatives finite
    origin = R == 0.0
    R = xp.where(origin, 1.0, R)
    infinite = xp.isinf(z)
    zf = xp.where(infinite, 1.0, z)
    rpR = xp.sqrt(R * R + zf * zf) + R
    T = xp.where(infinite, xp.sign(z), zf / rpR)
    q = xp.where(infinite, 1.0, (a + rpR - R) / rpR)
    A, B = a + R, R - a
    closed = (B < 0.0) & (T * T * -B > _SURFDENS_CLOSED_XMIN**2.0 * A)
    # Gauss-Legendre
    nodes, weights = (
        as_backend_constant(xp, v, T) for v in (_SURFDENS_NODES, _SURFDENS_WEIGHTS)
    )
    t2 = (T[..., None] * nodes) ** 2.0
    out = T * xp.sum(
        weights * integrand(t2, A[..., None], B[..., None], R[..., None]), axis=-1
    )
    # Closed form
    Tc, Rc = xp.where(closed, T, 0.9), xp.where(closed, R, 0.1 * a)
    qc, Ac, Bc = xp.where(closed, q, 1.0), a + Rc, Rc - a
    x = xp.abs(Tc) * xp.sqrt(-Bc / Ac)
    K1 = (
        xp.sign(Tc)
        * xp.log((1.0 + x) / xp.sqrt(2.0 * Rc * qc / Ac))
        / xp.sqrt(-Ac * Bc)
    )
    out = xp.where(closed, closed_form(Tc, Ac, Bc, qc, Rc, K1), out)
    # The surface density on the axis is infinite for these profiles
    axis = xp.where(z > 0.0, math.inf, xp.where(z < 0.0, -math.inf, 0.0 * T))
    return xp.where(origin, axis, out)


class TwoPowerSphericalPotential(Potential):
    """Class that implements spherical potentials that are derived from
    two-power density models

    .. math::

        \\rho(r) = \\frac{\\mathrm{amp}}{4\\,\\pi\\,a^3}\\,\\frac{1}{(r/a)^\\alpha\\,(1+r/a)^{\\beta-\\alpha}}
    """

    def __init__(
        self, amp=1.0, a=5.0, alpha=1.5, beta=3.5, normalize=False, ro=None, vo=None
    ):
        """
        Initialize a two-power-density potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or Gxmass.
        a : float or Quantity, optional
            Scale radius.
        alpha : float, optional
            Inner power.
        beta : float, optional
            Outer power.
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - Started - 2010-07-09 - Bovy (NYU)
        """
        # Instantiate
        Potential.__init__(self, amp=amp, ro=ro, vo=vo, amp_units="mass")
        # _specialSelf for special cases (Dehnen class, Dehnen core, Hernquist, Jaffe, NFW);
        # backend-array exponents keep the general form, differentiable in them
        self._specialSelf = None
        self._backend_shape = is_backend_array(alpha) or is_backend_array(beta)
        if (
            (self.__class__ == TwoPowerSphericalPotential)
            and not self._backend_shape
            and (alpha == round(alpha))
            and (beta == round(beta))
        ):
            if int(alpha) == 0 and int(beta) == 4:
                self._specialSelf = DehnenCoreSphericalPotential(
                    amp=1.0, a=a, normalize=False
                )
            elif int(alpha) == 1 and int(beta) == 4:
                self._specialSelf = HernquistPotential(amp=1.0, a=a, normalize=False)
            elif int(alpha) == 2 and int(beta) == 4:
                self._specialSelf = JaffePotential(amp=1.0, a=a, normalize=False)
            elif int(alpha) == 1 and int(beta) == 3:
                self._specialSelf = NFWPotential(amp=1.0, a=a, normalize=False)
        # correcting quantities
        a = conversion.parse_length(a, ro=self._ro)
        # setting properties
        self.a = a
        self._scale = self.a
        self.alpha = alpha
        self.beta = beta
        if self._backend_shape:  # both on the backend: they meet in xp.where
            self.alpha, self.beta = promote_scalars(
                get_namespace(alpha, beta), alpha, beta
            )
        self.hasC = True
        self._backend_compatible = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True
        if _normalize_requested(normalize):  # pragma: no cover
            self.normalize(normalize)
        return None

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        if self._specialSelf is not None:
            return self._specialSelf._evaluate(R, z, phi=phi, t=t)
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        if self._backend_shape:
            phi0 = (
                -_backend_beta(xp, 2.0 - self.alpha, self.beta - 2.0, self.alpha < 2.0)
                / self.a
            )
            return radial_limits(
                xp.sqrt(R**2.0 + z**2.0),
                lambda r: self._evaluate_backend_shape(xp, r),
                at0=phi0,
                atinf=0.0,
            )
        # Phi(0) = -B(2-alpha, beta-2)/a is finite for alpha < 2 only
        phi0 = (
            -scalar_like(R, special.beta(2.0 - self.alpha, self.beta - 2.0)) / self.a
            if self.alpha < 2.0
            else -numpy.inf
        )
        return radial_limits(
            xp.sqrt(R**2.0 + z**2.0),
            lambda r: self._evaluate_ibeta(xp, r),
            at0=phi0,
            atinf=0.0,
            numpy_too=True,
        )

    def _evaluate_ibeta(self, xp, r):
        """Phi = -(M(x)/x + O(x))/a as incomplete beta integrals (see incomplete_beta)"""
        ibeta = (
            incomplete_beta
            if xp is numpy
            else functools.partial(incomplete_beta_xp, xp)
        )
        x = r / self.a
        w, s = x / (1.0 + x), 1.0 / (1.0 + x)
        M = ibeta(3.0 - self.alpha, self.beta - 3.0, w, s)
        O = ibeta(self.beta - 2.0, 2.0 - self.alpha, s, w)
        return -(M / x + O) / self.a

    def _evaluate_backend_shape(self, xp, r):
        """_evaluate_ibeta for backend exponents (_tp_radial_backend,
        _tp_outer_backend)"""
        x = r / self.a
        Mx = x**2.0 * _tp_radial_backend(xp, self.alpha, self.beta, x, False)[0]
        O = _tp_outer_backend(xp, self.alpha, self.beta, x)
        return -(Mx + O) / self.a

    def _radial(self, xp, r, hess):
        """(dPhi/dr / r,) or (dPhi/dr / r, Phi'', Phi'' - dPhi/dr / r) at r
        (amp = 1; see _tp_radial)"""
        x = r / self.a
        if self._backend_shape:
            out = _tp_radial_backend(xp, self.alpha, self.beta, x, hess)
        else:
            radial = _tp_radial if xp is numpy else functools.partial(_tp_radial_xp, xp)
            out = radial(self.alpha, self.beta, x / (1.0 + x), 1.0 / (1.0 + x), hess)
        a3 = self.a**3.0
        return [f / a3 for f in out]

    @_limit_at_infinite_radius("R")
    def _Rforce(self, R, z, phi=0.0, t=0.0):
        if self._specialSelf is not None:
            return self._specialSelf._Rforce(R, z, phi=phi, t=t)
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        return -R * self._radial(xp, xp.sqrt(R**2.0 + z**2.0), False)[0]

    @_limit_at_infinite_radius("z")
    def _zforce(self, R, z, phi=0.0, t=0.0):
        if self._specialSelf is not None:
            return self._specialSelf._zforce(R, z, phi=phi, t=t)
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        return -z * self._radial(xp, xp.sqrt(R**2.0 + z**2.0), False)[0]

    def _dens(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R**2.0 + z**2.0)
        return radial_limits(
            r,
            lambda r: (
                (self.a / r) ** self.alpha
                / (1.0 + r / self.a) ** (self.beta - self.alpha)
                / 4.0
                / math.pi
                / self.a**3.0
            ),
            atinf=0.0,
        )

    def _ddensdr(self, r, t=0.0):
        return (
            -scalar_like(r, self._amp)
            * (self.a / r) ** (self.alpha - 1.0)
            * (1.0 + r / self.a) ** (self.alpha - self.beta - 1.0)
            * (self.a * self.alpha + r * self.beta)
            / r**2
            / 4.0
            / numpy.pi
            / self.a**3.0
        )

    def _d2densdr2(self, r, t=0.0):
        return (
            scalar_like(r, self._amp)
            * (self.a / r) ** (self.alpha - 2.0)
            * (1.0 + r / self.a) ** (self.alpha - self.beta - 2.0)
            * (
                self.alpha * (self.alpha + 1.0) * self.a**2
                + 2.0 * self.alpha * self.a * (self.beta + 1.0) * r
                + self.beta * (self.beta + 1.0) * r**2
            )
            / r**4
            / 4.0
            / numpy.pi
            / self.a**3.0
        )

    def _ddenstwobetadr(self, r, beta=0):
        """
        Evaluate the radial density derivative x r^(2beta) for this potential.

        Parameters
        ----------
        r : float
            Spherical radius.
        beta : float, optional
            Power of r in the density derivative. Default is 0.

        Returns
        -------
        float
            The derivative of the density times r^(2beta).

        Notes
        -----
        - 2021-02-14 - Written - Bovy (UofT)

        """
        return (
            scalar_like(r, self._amp)
            / 4.0
            / numpy.pi
            / self.a**3.0
            * r ** (2.0 * beta - 2.0)
            * (self.a / r) ** (self.alpha - 1.0)
            * (1.0 + r / self.a) ** (self.alpha - self.beta - 1.0)
            * (self.a * (2.0 * beta - self.alpha) + r * (2.0 * beta - self.beta))
        )

    @_limit_at_infinite_radius("RR")
    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r2 = R**2.0 + z**2.0
        f1, f0, _ = self._radial(xp, xp.sqrt(r2), True)
        return (R**2.0 * f0 + z**2.0 * f1) / r2

    @_limit_at_infinite_radius("Rz")
    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r2 = R**2.0 + z**2.0
        return R * z * self._radial(xp, xp.sqrt(r2), True)[2] / r2

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        return self._R2deriv(xp.abs(z), R)  # Spherical potential

    def _mass(self, R, z=None, t=0.0):
        if z is not None:
            raise AttributeError  # use general implementation
        # finite total mass B(3-alpha, beta-3) for beta > 3, divergent otherwise
        # (the formula is 0 * inf = NaN at R = inf)
        # special.beta, not a ratio of gammas: those overflow for beta > ~170
        if self._backend_shape:
            xp = get_namespace(R)
            (R,) = coerce_coords(xp, R)
            return radial_limits(
                R,
                lambda R: (
                    (R / self.a) ** 3.0
                    * _tp_radial_backend(xp, self.alpha, self.beta, R / self.a, False)[
                        0
                    ]
                ),
                at0=0.0,
                atinf=_backend_beta(
                    xp, 3.0 - self.alpha, self.beta - 3.0, self.beta > 3.0
                ),
            )
        mtot = (
            scalar_like(R, special.beta(3.0 - self.alpha, self.beta - 3.0))
            if self.beta > 3.0
            else numpy.inf
        )
        xp = get_namespace(R)
        (R,) = coerce_coords(xp, R)
        ibeta = (
            incomplete_beta
            if xp is numpy
            else functools.partial(incomplete_beta_xp, xp)
        )

        def M(R):
            x = R / self.a
            return ibeta(
                3.0 - self.alpha, self.beta - 3.0, x / (1.0 + x), 1.0 / (1.0 + x)
            )

        return radial_limits(R, M, at0=0.0, atinf=mtot, numpy_too=True)


class DehnenSphericalPotential(TwoPowerSphericalPotential):
    """Class that implements the Dehnen Spherical Potential from `Dehnen (1993) <https://ui.adsabs.harvard.edu/abs/1993MNRAS.265..250D>`_

    .. math::

          \\rho(r) = \\frac{\\mathrm{amp}(3-\\alpha)}{4\\,\\pi\\,a^3}\\,\\frac{1}{(r/a)^{\\alpha}\\,(1+r/a)^{4-\\alpha}}
    """

    def __init__(self, amp=1.0, a=1.0, alpha=1.5, normalize=False, ro=None, vo=None):
        """
        Initialize a Dehnen Spherical Potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or Gxmass.
        a : float or Quantity, optional
            Scale radius.
        alpha : float, optional
            Inner power, restricted to [0, 3).
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - Started - Starkman (UofT) - 2019-10-07
        """
        if concretely_true(alpha < 0.0) or concretely_true(alpha >= 3.0):
            raise OSError("DehnenSphericalPotential requires 0 <= alpha < 3")
        # instantiate
        TwoPowerSphericalPotential.__init__(
            self, amp=amp, a=a, alpha=alpha, beta=4, normalize=normalize, ro=ro, vo=vo
        )
        # make special-self and protect subclasses
        self._specialSelf = None
        if (
            self.__class__ == DehnenSphericalPotential
            and not self._backend_shape
            and alpha == round(alpha)
        ):
            if round(alpha) == 0:
                self._specialSelf = DehnenCoreSphericalPotential(
                    amp=1.0, a=a, normalize=False
                )
            elif round(alpha) == 1:
                self._specialSelf = HernquistPotential(amp=1.0, a=a, normalize=False)
            elif round(alpha) == 2:
                self._specialSelf = JaffePotential(amp=1.0, a=a, normalize=False)
        # set properties
        self.hasC = True
        self._backend_compatible = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True
        return None

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        if self._specialSelf is not None:
            return self._specialSelf._evaluate(R, z, phi=phi, t=t)
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R**2.0 + z**2.0)
        if self._backend_shape:
            # (1 - (1+a/r)^(alpha-2)) / (2-alpha) = L exprel((alpha-2) L),
            # L = log(1+a/r): smooth through Jaffe's alpha = 2
            a3 = self.a * (3.0 - self.alpha)

            def phi(r):
                L = xp.log1p(self.a / r)
                return -L * exprel(xp, (self.alpha - 2.0) * L) / a3

            inner = self.alpha < 2.0  # Phi(0) finite
            at0 = -1.0 / (a3 * xp.where(inner, 2.0 - self.alpha, 1.0))
            return radial_limits(r, phi, at0=xp.where(inner, at0, -math.inf))
        else:  # valid for alpha != 2, 3
            norm = self.a * (2.0 - self.alpha) * (3.0 - self.alpha)
            return radial_limits(
                r,
                lambda r: (
                    -(1.0 - 1.0 / (1.0 + self.a / r) ** (2.0 - self.alpha)) / norm
                ),
                at0=-1.0 / norm,
            )

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        if self._specialSelf is not None:
            return self._specialSelf._Rforce(R, z, phi=phi, t=t)
        else:
            xp = get_namespace(R, z)
            R, z = coerce_coords(xp, R, z)
            r = xp.sqrt(R**2.0 + z**2.0)
            return (
                -R
                / r**self.alpha
                * (self.a + r) ** (self.alpha - 3.0)
                / (3.0 - self.alpha)
            )

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        if self._specialSelf is not None:
            return self._specialSelf._R2deriv(R, z, phi=phi, t=t)
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        a, alpha = self.a, self.alpha
        r = xp.sqrt(R**2.0 + z**2.0)
        # formula not valid for alpha=2,3, (integers?)
        return (
            r ** (-2.0 - alpha)
            * (r + a) ** (alpha - 4.0)
            * (-a * r**2.0 + (2.0 * R**2.0 - z**2.0) * r + a * alpha * R**2.0)
            / (alpha - 3.0)
        )

    def _zforce(self, R, z, phi=0.0, t=0.0):
        if self._specialSelf is not None:
            return self._specialSelf._zforce(R, z, phi=phi, t=t)
        else:
            xp = get_namespace(R, z)
            R, z = coerce_coords(xp, R, z)
            r = xp.sqrt(R**2.0 + z**2.0)
            return (
                -z
                / r**self.alpha
                * (self.a + r) ** (self.alpha - 3.0)
                / (3.0 - self.alpha)
            )

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        return self._R2deriv(z, R, phi=phi, t=t)

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        if self._specialSelf is not None:
            return self._specialSelf._Rzderiv(R, z, phi=phi, t=t)
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        a, alpha = self.a, self.alpha
        r = xp.sqrt(R**2.0 + z**2.0)
        return (
            R * z * r ** (-2.0 - alpha) * (a + r) ** (alpha - 4.0) * (3 * r + a * alpha)
        ) / (alpha - 3)

    def _dens(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R**2.0 + z**2.0)
        return radial_limits(
            r,
            lambda r: (
                (self.a / r) ** self.alpha
                / (1.0 + r / self.a) ** (4.0 - self.alpha)
                / 4.0
                / math.pi
                / self.a**3.0
            ),
            atinf=0.0,
        )

    def _mass(self, R, z=None, t=0.0):
        if z is not None:
            raise AttributeError  # use general implementation
        return radial_limits(  # written so it works for r=numpy.inf
            R,
            lambda R: (
                1.0 / (1.0 + self.a / R) ** (3.0 - self.alpha) / (3.0 - self.alpha)
            ),
            at0=0.0,
        )


class DehnenCoreSphericalPotential(DehnenSphericalPotential):
    """Class that implements the Dehnen Spherical Potential from `Dehnen (1993) <https://ui.adsabs.harvard.edu/abs/1993MNRAS.265..250D>`_ with alpha=0 (corresponding to an inner core)

    .. math::

          \\rho(r) = \\frac{\\mathrm{amp}}{12\\,\\pi\\,a^3}\\,\\frac{1}{(1+r/a)^{4}}
    """

    def __init__(self, amp=1.0, a=1.0, normalize=False, ro=None, vo=None):
        """
        Initialize a cored Dehnen Spherical Potential; note that the amplitude definition used here does NOT match that of Dehnen (1993)

        Parameters
        ----------
        amp : float, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or Gxmass
        a : float or Quantity, optional
            Scale radius.
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2019-10-07 - Started - Starkman (UofT)
        """
        DehnenSphericalPotential.__init__(
            self, amp=amp, a=a, alpha=0, normalize=normalize, ro=ro, vo=vo
        )
        # set properties explicitly
        self.hasC = True
        self._backend_compatible = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True
        return None

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R**2.0 + z**2.0)
        return radial_limits(
            r,
            lambda r: -(1.0 - 1.0 / (1.0 + self.a / r) ** 2.0) / (6.0 * self.a),
            at0=-1.0 / (6.0 * self.a),
        )

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        return -R / (xp.sqrt(R**2.0 + z**2.0) + self.a) ** 3.0 / 3.0

    def _rforce_jax(self, r):
        # No need for actual JAX!
        return -self._amp * r / (r + self.a) ** 3.0 / 3.0

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R**2.0 + z**2.0)
        return -(
            ((2.0 * R**2.0 - z**2.0) - self.a * r) / (3.0 * r * (r + self.a) ** 4.0)
        )

    def _zforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R**2.0 + z**2.0)
        return -z / (self.a + r) ** 3.0 / 3.0

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        return self._R2deriv(z, R, phi=phi, t=t)

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        a = self.a
        r = xp.sqrt(R**2.0 + z**2.0)
        return -(R * z / r / (a + r) ** 4.0)

    def _dens(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R**2.0 + z**2.0)
        return radial_limits(
            r,
            lambda r: 1.0 / (1.0 + r / self.a) ** 4.0 / 4.0 / math.pi / self.a**3.0,
            atinf=0.0,
        )

    def _mass(self, R, z=None, t=0.0):
        if z is not None:
            raise AttributeError  # use general implementation
        return radial_limits(  # written so it works for r=numpy.inf
            R,
            lambda R: 1.0 / (1.0 + self.a / R) ** 3.0 / 3.0,
            at0=0.0,
        )


class HernquistPotential(DehnenSphericalPotential):
    """Class that implements the Hernquist potential

    .. math::

        \\rho(r) = \\frac{\\mathrm{amp}}{4\\,\\pi\\,a^3}\\,\\frac{1}{(r/a)\\,(1+r/a)^{3}}

    """

    def __init__(self, amp=1.0, a=1.0, normalize=False, ro=None, vo=None):
        """
        Initialize a Two Power Spherical Potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or Gxmass (note that amp is 2 x [total mass] for the chosen definition of the Two Power Spherical potential).
        a : float or Quantity, optional
            Scale radius.
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2010-07-09 - Written - Bovy (NYU).

        """
        DehnenSphericalPotential.__init__(
            self, amp=amp, a=a, alpha=1, normalize=normalize, ro=ro, vo=vo
        )
        self._nemo_accname = "Dehnen"
        # set properties explicitly
        self.hasC = True
        self._backend_compatible = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True
        return None

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        return radial_limits(
            xp.sqrt(R**2.0 + z**2.0),
            lambda r: -1.0 / (1.0 + r / self.a) / 2.0 / self.a,
            atinf=0.0,
        )

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        sqrtRz = xp.sqrt(R**2.0 + z**2.0)
        return -R / self.a / sqrtRz / (1.0 + sqrtRz / self.a) ** 2.0 / 2.0 / self.a

    def _zforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        sqrtRz = xp.sqrt(R**2.0 + z**2.0)
        return -z / self.a / sqrtRz / (1.0 + sqrtRz / self.a) ** 2.0 / 2.0 / self.a

    def _rforce_jax(self, r):
        # No need for actual JAX!
        return -self._amp / 2.0 / (r + self.a) ** 2.0

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        sqrtRz = xp.sqrt(R**2.0 + z**2.0)
        return (
            (self.a * z**2.0 + (z**2.0 - 2.0 * R**2.0) * sqrtRz)
            / sqrtRz**3.0
            / (self.a + sqrtRz) ** 3.0
            / 2.0
        )

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        sqrtRz = xp.sqrt(R**2.0 + z**2.0)
        return (
            -R
            * z
            * (self.a + 3.0 * sqrtRz)
            * (sqrtRz * (self.a + sqrtRz)) ** -3.0
            / 2.0
        )

    def _surfdens(self, R, z, phi=0.0, t=0.0):
        def closed_form(T, A, B, q, R, K1):
            # c^2 K_3 - 2 c K_2 + K_1, c = 2R, over B^2
            cK2 = T / (2.0 * A * q) + R * K1 / A
            return (T / (4.0 * A * q * q) + (1.5 * R / A - 2.0) * cK2 + K1) / (B * B)

        def integrand(t2, A, B, R):
            d = A + B * t2
            return (1.0 - t2) * (1.0 - t2) / (d * d * d)

        return (
            self.a / math.pi * _surfdens_rational(R, z, self.a, closed_form, integrand)
        )

    def _mass(self, R, z=None, t=0.0):
        if z is not None:
            raise AttributeError  # use general implementation
        return radial_limits(  # written so it works for r=numpy.inf
            R,
            lambda R: 1.0 / (1.0 + self.a / R) ** 2.0 / 2.0,
            at0=0.0,
        )

    @kms_to_kpcGyrDecorator
    def _nemo_accpars(self, vo, ro):
        """
        Return the accpars potential parameters for use of this potential with NEMO.

        Parameters
        ----------
        vo : float
            Velocity unit in km/s.
        ro : float
            Length unit in kpc.

        Returns
        -------
        str
            accpars string.

        Notes
        -----
        - 2018-09-14 - Written - Bovy (UofT)

        """
        GM = self._amp * vo**2.0 * ro / 2.0
        return f"0,1,{GM},{self.a * ro},0"


class JaffePotential(DehnenSphericalPotential):
    """Class that implements the Jaffe potential

    .. math::

        \\rho(r) = \\frac{\\mathrm{amp}}{4\\,\\pi\\,a^3}\\,\\frac{1}{(r/a)^2\\,(1+r/a)^{2}}

    """

    def __init__(self, amp=1.0, a=1.0, normalize=False, ro=None, vo=None):
        """
        Initialize a Jaffe Potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or Gxmass.
        a : float or Quantity, optional
            Scale radius (can be Quantity).
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2010-07-09 - Written - Bovy (NYU)
        """
        Potential.__init__(self, amp=amp, ro=ro, vo=vo, amp_units="mass")
        a = conversion.parse_length(a, ro=self._ro)
        self.a = a
        self._scale = self.a
        self.alpha = 2
        self.beta = 4
        self._backend_compatible = True
        if _normalize_requested(normalize):  # pragma: no cover
            self.normalize(normalize)
        self.hasC = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True
        return None

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        return -xp.log(1.0 + self.a / xp.sqrt(R**2.0 + z**2.0)) / self.a

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        sqrtRz = xp.sqrt(R**2.0 + z**2.0)
        return -R / sqrtRz**3.0 / (1.0 + self.a / sqrtRz)

    def _zforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        sqrtRz = xp.sqrt(R**2.0 + z**2.0)
        return -z / sqrtRz**3.0 / (1.0 + self.a / sqrtRz)

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        sqrtRz = xp.sqrt(R**2.0 + z**2.0)
        return (
            (self.a * (z**2.0 - R**2.0) + (z**2.0 - 2.0 * R**2.0) * sqrtRz)
            / sqrtRz**4.0
            / (self.a + sqrtRz) ** 2.0
        )

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        sqrtRz = xp.sqrt(R**2.0 + z**2.0)
        return (
            -R
            * z
            * (2.0 * self.a + 3.0 * sqrtRz)
            * sqrtRz**-4.0
            * (self.a + sqrtRz) ** -2.0
        )

    def _surfdens(self, R, z, phi=0.0, t=0.0):
        def closed_form(T, A, B, q, R, K1):
            cK2 = T / (2.0 * A * q) + R * K1 / A
            return (
                get_namespace(T).arctan(T) / self.a / R
                + (2.0 * self.a - R) * K1 / self.a / B
                - cK2 / B
            ) / self.a

        def integrand(t2, A, B, R):
            d = A + B * t2
            return (1.0 - t2) * (1.0 - t2) / ((1.0 + t2) * d * d * R)

        return (
            self.a / math.pi * _surfdens_rational(R, z, self.a, closed_form, integrand)
        )

    def _mass(self, R, z=None, t=0.0):
        if z is not None:
            raise AttributeError  # use general implementation
        return radial_limits(  # written so it works for r=numpy.inf
            R, lambda R: 1.0 / (1.0 + self.a / R), at0=0.0
        )


class NFWPotential(TwoPowerSphericalPotential):
    """Class that implements the NFW potential

    .. math::

        \\rho(r) = \\frac{\\mathrm{amp}}{4\\,\\pi\\,a^3}\\,\\frac{1}{(r/a)\\,(1+r/a)^{2}}

    """

    def __init__(
        self,
        amp=1.0,
        a=1.0,
        normalize=False,
        rmax=None,
        vmax=None,
        conc=None,
        mvir=None,
        vo=None,
        ro=None,
        H=70.0,
        Om=0.3,
        overdens=200.0,
        wrtcrit=False,
    ):
        """
        Initialize a NFW Potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or Gxmass.
        a : float or Quantity, optional
            Scale radius (can be Quantity).
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        rmax : float or Quantity, optional
            Radius where the rotation curve peak.
        vmax : float or Quantity, optional
            Maximum circular velocity.
        conc : float, optional
            Concentration.
        mvir : float, optional
            virial mass in 10^12 Msolar
        H : float, optional
            Hubble constant in km/s/Mpc.
        Om : float, optional
            Omega matter.
        overdens : float, optional
            Overdensity which defines the virial radius.
        wrtcrit : bool, optional
            If True, the overdensity is wrt the critical density rather than the mean matter density.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - Initialize with one of:
              * a and amp or normalize
              * rmax and vmax
              * conc, mvir, H, Om, overdens, wrtcrit
        - 2010-07-09 - Written - Bovy (NYU)
        - 2014-04-03 - Initialization w/ concentration and mass - Bovy (IAS)
        - 2020-04-29 - Initialization w/ rmax and vmax - Bovy (UofT)

        """
        Potential.__init__(self, amp=amp, ro=ro, vo=vo, amp_units="mass")
        a = conversion.parse_length(a, ro=self._ro)
        # Flag before the (conditional) normalize() so its Rforce(1.,0.) is coerced.
        self._backend_compatible = True
        if conc is None and rmax is None:
            self.a = a
            if _normalize_requested(normalize):
                self.normalize(normalize)
        elif not rmax is None:
            if _APY_LOADED and isinstance(rmax, units.Quantity):
                rmax = conversion.parse_length(rmax, ro=self._ro)
                self._roSet = True
            if _APY_LOADED and isinstance(vmax, units.Quantity):
                vmax = conversion.parse_velocity(vmax, vo=self._vo)
                self._voSet = True
            self.a = rmax / 2.1625815870646098349
            self._amp = vmax**2.0 * self.a / 0.21621659550187311005
        else:
            if wrtcrit:
                od = overdens / conversion.dens_in_criticaldens(self._vo, self._ro, H=H)
            else:
                od = overdens / conversion.dens_in_meanmatterdens(
                    self._vo, self._ro, H=H, Om=Om
                )
            mvirNatural = mvir * 100.0 / conversion.mass_in_1010msol(self._vo, self._ro)
            rvir = (3.0 * mvirNatural / od / 4.0 / numpy.pi) ** (1.0 / 3.0)
            self.a = rvir / conc
            xp = get_namespace(conc)
            (lc,) = promote_scalars(xp, 1.0 + conc)  # differentiable in conc
            self._amp = mvirNatural / (xp.log(lc) - conc / (1.0 + conc))
            # Turn on physical output, because mass is given in 1e12 Msun (see #465)
            self._roSet = True
            self._voSet = True
        self.alpha = 1
        self.beta = 3
        self._scale = self.a
        self.hasC = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True
        self._nemo_accname = "NFW"
        return None

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R**2.0 + z**2.0)
        # -special.xlogy(1/r, 1+r/a) == -(1/r)*log(1+r/a), with xlogy's
        # convention that the result is 0 where the prefactor 1/r is 0 (i.e.
        # at r -> infty, where the bare product is 0*inf = NaN; this is the
        # "stable as r -> infty" behavior). Additionally Phi(0) = -1/a. Both
        # r == 0 and r == infty are handled with NaN-safe xp.where branches.
        at0 = r == 0.0
        atinf = xp.isinf(r)
        # safe r so neither dead branch divides by 0 or takes log(inf)
        safe = fill_where(xp, at0 | atinf, r, 1.0)
        # log(1 + x) loses eps/x at x << 1
        bulk = branch_where(
            xp,
            safe < _NFW_SMALL_X * self.a,
            lambda: -xp.log1p(safe / self.a) / safe,
            lambda: -(1.0 / safe) * xp.log(1.0 + safe / self.a),
        )
        out = fill_where(xp, atinf, bulk, 0.0)
        return fill_where(xp, at0, out, -1.0 / self.a)

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        Rz = R**2.0 + z**2.0
        sqrtRz = xp.sqrt(Rz)
        small = sqrtRz < _NFW_SMALL_X * self.a
        return branch_where(
            xp,
            small,
            lambda: -R * _nfw_h(xp, small, sqrtRz, self.a),
            lambda: (
                R
                * (
                    1.0 / Rz / (self.a + sqrtRz)
                    - xp.log(1.0 + sqrtRz / self.a) / sqrtRz / Rz
                )
            ),
        )

    def _zforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        Rz = R**2.0 + z**2.0
        sqrtRz = xp.sqrt(Rz)
        small = sqrtRz < _NFW_SMALL_X * self.a
        return branch_where(
            xp,
            small,
            lambda: -z * _nfw_h(xp, small, sqrtRz, self.a),
            lambda: (
                z
                * (
                    1.0 / Rz / (self.a + sqrtRz)
                    - xp.log(1.0 + sqrtRz / self.a) / sqrtRz / Rz
                )
            ),
        )

    def _rforce_jax(self, r):
        if not _JAX_LOADED:  # pragma: no cover
            raise ImportError(
                "Making use of _rforce_jax function requires the google/jax library"
            )
        # the closed form alone cancels at r << a: the series there, as _Rforce
        small = r < _NFW_SMALL_X * self.a
        return self._amp * branch_where(
            jnp,
            small,
            lambda: -r * _nfw_h(jnp, small, r, self.a),
            lambda: 1.0 / r / (self.a + r) - jnp.log(1.0 + r / self.a) / r**2.0,
        )

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        Rz = R**2.0 + z**2.0
        sqrtRz = xp.sqrt(Rz)
        small = sqrtRz < _NFW_SMALL_X * self.a

        def stable():  # d2Phi/dR2 = (k R^2 + h z^2) / r^5
            rs, h, k = _nfw_hk(xp, small, sqrtRz, self.a)
            return (k * R * R + h * z * z) / (rs * rs * rs * rs * rs)

        return branch_where(
            xp,
            small,
            stable,
            lambda: (
                (
                    3.0 * R**4.0
                    + 2.0 * R**2.0 * (z**2.0 + self.a * sqrtRz)
                    - z**2.0 * (z**2.0 + self.a * sqrtRz)
                    - (2.0 * R**2.0 - z**2.0)
                    * (self.a**2.0 + R**2.0 + z**2.0 + 2.0 * self.a * sqrtRz)
                    * xp.log(1.0 + sqrtRz / self.a)
                )
                / Rz**2.5
                / (self.a + sqrtRz) ** 2.0
            ),
        )

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        Rz = R**2.0 + z**2.0
        sqrtRz = xp.sqrt(Rz)
        small = sqrtRz < _NFW_SMALL_X * self.a

        def stable():  # d2Phi/dRdz = (k - h) R z / r^5
            rs, h, k = _nfw_hk(xp, small, sqrtRz, self.a)
            return (k - h) * R * z / (rs * rs * rs * rs * rs)

        return branch_where(
            xp,
            small,
            stable,
            lambda: (
                -R
                * z
                * (
                    -4.0 * Rz
                    - 3.0 * self.a * sqrtRz
                    + 3.0
                    * (self.a**2.0 + Rz + 2.0 * self.a * sqrtRz)
                    * xp.log(1.0 + sqrtRz / self.a)
                )
                * Rz**-2.5
                * (self.a + sqrtRz) ** -2.0
            ),
        )

    def _surfdens(self, R, z, phi=0.0, t=0.0):
        def closed_form(T, A, B, q, R, K1):
            # (c K_2 - K_1) / B, c = 2R
            return (T / (2.0 * A * q) + (R / A - 1.0) * K1) / B

        def integrand(t2, A, B, R):
            d = A + B * t2
            return (1.0 - t2) / (d * d)

        return _surfdens_rational(R, z, self.a, closed_form, integrand) / math.pi

    def _mass(self, R, z=None, t=0.0):
        if z is not None:
            raise AttributeError  # use general implementation
        xp = get_namespace(R)
        (R,) = coerce_coords(xp, R)

        def mass(R):
            small = R < _NFW_SMALL_X * self.a
            return branch_where(
                xp,
                small,
                lambda: _nfw_hx(xp, _nfw_masked(xp, small, R, self.a)[1]),
                lambda: xp.log(1 + R / self.a) - R / self.a / (1.0 + R / self.a),
            )

        # log-divergent: numpy's inf - inf/inf was NaN
        return radial_limits(R, mass, atinf=numpy.inf, numpy_too=True)

    @conversion.physical_conversion("position", pop=False)
    def rvir(
        self,
        H=70.0,
        Om=0.3,
        t=0.0,
        overdens=200.0,
        wrtcrit=False,
        ro=None,
        vo=None,
        use_physical=False,
    ):  # use_physical necessary bc of pop=False, does nothing inside
        """
        Calculate the virial radius for this density distribution.

        Parameters
        ----------
        H : float, optional
            Hubble constant in km/s/Mpc. Default is 70.0.
        Om : float, optional
            Omega matter. Default is 0.3.
        t : float, optional
            Time. Default is 0.0.
        overdens : float, optional
            Overdensity which defines the virial radius. Default is 200.0.
        wrtcrit : bool, optional
            If True, the overdensity is wrt the critical density rather than the mean matter density. Default is False.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default is the object-wide value).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default is the object-wide value).

        Returns
        -------
        float
            Virial radius.

        Notes
        -----
        - 2014-01-29 - Written - Bovy (IAS)

        """
        if ro is None:
            ro = self._ro
        if vo is None:
            vo = self._vo
        if wrtcrit:
            od = overdens / conversion.dens_in_criticaldens(vo, ro, H=H)
        else:
            od = overdens / conversion.dens_in_meanmatterdens(vo, ro, H=H, Om=Om)
        dc = 12.0 * self.dens(self.a, 0.0, t=t, use_physical=False) / od
        xp = _pot_solve_namespace(self, dc)
        if xp is not None:  # backend amp/a or forced: implicit-diff backend root
            from ..backend.optimize import brentq as _bk_brentq

            lo, hi = (
                asarray_on_device(xp, v, device_of(dc), dtype=dc.dtype)
                for v in (0.01, 100.0)
            )
            x = _bk_brentq(
                lambda y: (xp.log(1.0 + y) - y / (1.0 + y)) / y**3.0 - 1.0 / dc,
                lo,
                hi,
                elementwise=True,
            )
            return x * self.a
        dc = to_host(dc)
        x = optimize.brentq(
            lambda y: (numpy.log(1.0 + y) - y / (1.0 + y)) / y**3.0 - 1.0 / dc,
            0.01,
            100.0,
        )
        return x * self.a

    @conversion.physical_conversion("position", pop=True)
    def rmax(self):
        """
        Calculate the radius at which the rotation curve peaks.

        Returns
        -------
        float
            Radius at which the rotation curve peaks.

        Notes
        -----
        - 2020-02-05 - Written - Bovy (UofT)

        """
        # Magical number, solve(derivative (ln(1+x)-x/(1+x))/x wrt x=0,x)
        return 2.1625815870646098349 * self.a

    @conversion.physical_conversion("velocity", pop=True)
    def vmax(self):
        """
        Calculate the maximum rotation curve velocity.

        Returns
        -------
        float
            Peak velocity in the rotation curve.

        Notes
        -----
        - 2020-02-05 - Written - Bovy (UofT)

        """
        # 0.21621659550187311005 = (numpy.log(1.+rmax/a)-rmax/(a+rmax))*a/rmax
        return numpy.sqrt(0.21621659550187311005 * self._amp / self.a)

    @kms_to_kpcGyrDecorator
    def _nemo_accpars(self, vo, ro):
        """
        Return the accpars potential parameters for use of this potential with NEMO

        Parameters
        ----------
        vo : float
            Velocity unit in km/s
        ro : float
            Length unit in kpc

        Returns
        -------
        str
            accpars string

        Notes
        -----
        - 2014-12-18 - Written - Bovy (IAS)

        """
        ampl = self._amp * vo**2.0 * ro
        vmax = numpy.sqrt(
            ampl / self.a / ro * 0.2162165954
        )  # Take that factor directly from gyrfalcon
        return f"0,{self.a * ro},{vmax}"

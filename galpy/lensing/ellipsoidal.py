###############################################################################
#   galpy.lensing.ellipsoidal: fast surface density, deflection, and Hessian
#   of potentials whose density is constant on similar, co-aligned
#   ellipsoids (galpy's EllipsoidalPotential), at any orientation, without
#   an integral of the forces along the line of sight
#
#   Method. For a density rho(m) with m^2 = X^T A X (X in the frame of the
#   sky, third axis along the line of sight), let C = A^-1 and let P be the
#   upper-left 2x2 block of C. Then the surface density is constant on the
#   similar ellipses xi^2 = r^T P^-1 r in the lens plane (Contopoulos 1956;
#   Stark 1977; Binney 1985), and
#
#       Sigma(r) = sqrt(det C / det P) S(xi) ,
#       S(xi) = int_{-inf}^{inf} ds rho( sqrt[xi^2+s^2] ) ;
#
#   P is the Schur-complement way of writing the projected shape, which
#   needs no position angle and is regular when the projection is round.
#   The deflection of a surface density on similar ellipses is a
#   one-dimensional integral (Schramm 1990; Keeton 2001, arXiv:astro-ph/
#   0102341, eqs. 6-8 for P = diag[1,q^2]); for general P and with a free
#   scale s it reads, with B(u) = u P + s (1-u) I and xi(u)^2 = u r^T B^-1 r,
#
#       alpha(r) = 2 s sqrt(det P)
#                  int_0^1 du 4 pi Sigma(xi[u]) B^-1 r / [2 sqrt(det B)] ,
#
#   in the convention of galpy.lensing.deflection (twice the line-of-sight
#   integral of the transverse gradient of the potential, so that its
#   divergence is 8 pi Sigma). The Hessian is the derivative of this
#   expression with respect to r under the integral sign, which requires
#   dS/dxi and therefore the derivative of the density, _mdens_deriv.
#
#   Quadrature. The integral over u is done with Gauss-Legendre quadrature
#   in v, u = v^8, with s = sqrt(det P): the integrand behaves as a
#   (fractional) power of u at u=0 for cuspy profiles, and far from the
#   center all of its structure is at small u; the substitution removes the
#   resulting slow convergence.
#
#   S(xi) and dS/dxi are integrals over the half line s > 0 of an integrand
#   with two scales, xi and the scale a of the density profile (the
#   potential's _scale), which can differ by many orders of magnitude. The
#   half line is split at L = max(xi, a) and each piece is done with
#   Gauss-Legendre quadrature: for s < L in w with s = xi sinh w (so that
#   m = xi cosh w; the integrand is then smooth for a power-law cusp and for
#   a core alike), and for s > L in v with s = L / v^2, the substitution of
#   galpy.lensing.projection. For PowerTriaxialPotential, rho = m^-alpha,
#   which has no scale and a slowly converging tail for alpha close to one,
#   the closed form S = sqrt(pi) Gamma([alpha-1]/2) / Gamma(alpha/2)
#   xi^(1-alpha) is used (for alpha <= 1 the projection diverges and the
#   functions raise a ValueError). All nodes are fixed, so everything is evaluated in
#   vectorized expressions (in blocks, to bound the memory use).
#
#   Closed forms. For the classes whose projection is elementary, S and
#   dS/dxi are evaluated in closed form instead (chosen by the exact class
#   of the potential, so that a subclass that changes the density does not
#   inherit it): PowerTriaxialPotential (above), TriaxialNFWPotential
#   (Bartelmann 1996, A&A 313, 697), TriaxialHernquistPotential (Hernquist
#   1990, ApJ 356, 359), TriaxialJaffePotential, PerfectEllipsoidPotential,
#   and TriaxialGaussianPotential. The NFW, Hernquist, and Jaffe forms are
#   0/0 at xi = a; within |xi^2/a^2 - 1| < 0.25 a 30-term series in that
#   variable is used. The Jaffe form (from the partial fractions of its
#   density) in addition cancels at large radii, where a second form and,
#   for xi >= 30 a, the term-by-term projection of the expansion of the
#   density in a/m are used. Agreement with the quadrature (n=200 to 400)
#   at xi = 1e-8 to 1e4 (Jaffe: to 1e6) and around the switches between
#   the forms: S < 2e-13, dS/dxi < 3e-13, which is the accuracy of the
#   quadrature itself. These need no line-of-sight nodes, and n and its
#   convergence check do not apply to them. The quadrature remains for all
#   other classes (e.g., TwoPowerTriaxialPotential).
#
#   Accuracy of S and dS/dxi with the default n=64 nodes per piece,
#   measured against n=2000 (itself checked against adaptive quadrature)
#   at xi = 1e-8 to 1e4 (Gaussian: to 30) for NFW, Hernquist, Jaffe,
#   two-power models with slopes (1.8, 3.5), (0.3, 3.1), and (2.6, 5), the
#   perfect ellipsoid, and the Gaussian, all with scales of order unity:
#   < 2e-12 everywhere, as with n=48. With n=32: < 1e-10 for S, < 7e-9
#   for dS/dxi (the worst are steep cusps at xi = 1e-8); with n=24: < 7e-8
#   and < 2e-6, which is why the default is not 48: the comparison with
#   n/2 nodes would then warn at xi = 1e-8 for results good to 1e-12.
#
#   Accuracy of the deflection with the defaults (nu=64, n=64). Measured
#   against nu=400 at projected radii R = 1e-3 to 100 for rotated triaxial
#   models with projected axis ratios of about 0.4 to 0.6 (the Hessian is
#   within a factor of ten of these):
#
#     * NFW (inner slope 1, outer 3; scale 1.5), Hernquist (1, 4; scale
#       1.2), Jaffe (2, 4), and a two-power model with slopes 1.8 and 3.5:
#       < 1e-12 already with nu=32 for R <= 12, 2e-11 at R = 100 (nu=32),
#       < 1e-13 everywhere with nu=40;
#     * perfect ellipsoid (cored; scale 0.7, also with axis ratios 0.4 and
#       0.1), which converges more slowly in nu:
#
#           nu=32: < 9e-9 for R <= 12, 7e-6 at R = 100
#           nu=48: < 2e-11,            3e-9  (Hessian: 5e-8)
#           nu=64: < 1e-12,            5e-12
#
#     * far inside the scale radius (NFW with a=1.5 at R = 1e-8, perfect
#       ellipsoid with a=1 at R = 1e-6, Gaussian with sigma=1 at R = 1e-6)
#       and PowerTriaxialPotential with alpha = 1.1 to 1.8: < 4e-13
#       (before the split at L, these were wrong by 1e-3 to 2e-1).
#
#   With u = v^4 instead of v^8 the errors at nu=32 are up to 1e-7
#   (Hernquist), 2e-5 (perfect ellipsoid), and 3e-6 (two-power) over the
#   same radii.
#
#   Power laws. For PowerTriaxialPotential the surface density is a power
#   law of the elliptical radius, and the deflection and the Hessian are
#   those of the elliptical power law in closed form (Tessore & Metcalf
#   2015, A&A 580, A79, eqs. 13 and 17: a hypergeometric function of the
#   elliptical angle), written in terms of the projected shape matrix only
#   (no principal frame; see _power_law). No quadrature and no warning; agreement with the
#   one-dimensional integrals (nu=256) for alpha = 1.2 to 2.3, axis ratios
#   down to 0.1, and rotated models: < 2e-14. Before, the integral over u
#   converged slowly for steep power laws (alpha=2.6: 2e-7; 2.9: 2e-2).
#   Only 1 < alpha < 3 has a finite projected and central mass; other
#   values raise a ValueError.
#
#   Gaussians have the closed form of Shajib (2019), except where their
#   projection is nearly, but not exactly, round; see _gaussian_closed_form.
#
#   NFW, Hernquist, and Jaffe components with an elliptical projection have
#   closed forms as well (_elliptical, _elliptical_jaffe), returned from
#   1e-150 to 1e30 scale radii and nan outside.
#
#   Error estimate. Every result is also computed with n/2 line-of-sight
#   nodes and, for the deflection and the Hessian, with nu/2 nodes (twice
#   the work in total). A galpyWarning that names the integral, gives the
#   largest relative difference (relative to the integral of the absolute
#   value of the integrand, the largest among the components), and the
#   number of positions affected is issued when a difference exceeds 1e-6.
#   Because the tolerance is relative to the largest component, a much
#   smaller component can have a larger relative error without a warning.
#   The difference is the error of the coarser rule; the error of the
#   result is smaller when the rule is converging (e.g., perfect ellipsoid
#   at R = 100: difference 3e-6, error 2e-13) but of the same order when
#   it is not. Under a jax or torch trace (jit, vmap) there are no values to
#   compare: no warning is issued there.
#
#   Cost: nu x 2n evaluations of the density per position for the
#   deflection (twice that for the Hessian), against 2 x 600 evaluations
#   of the forces, each itself a quadrature, for the line-of-sight
#   projection.
#
#   The general-matrix form of the deflection integral and the choice of
#   variable and scale follow the survey in the lensdyn project notes
#   (2026-12-21), where they were derived from the references above; no
#   code from another package is used.
###############################################################################
import cmath
import copy
import functools
import math
import warnings

import numpy
from scipy import special

from ..backend import (
    as_backend_constant,
    as_numpy,
    get_namespace,
    has_concrete_truth_value,
    is_backend_array,
)
from ..backend import special as _bspecial
from ..backend._coerce import (
    branch_where,
    computed_once,
    lazy_cond,
    map_bucketed_rows,
    under_jax_trace,
)
from ..backend._namespaces import concretely_true, stop_gradient
from ..backend.autodiff import with_derivatives
from ..backend.quadrature import gauss_legendre_01
from ..potential.EllipsoidalPotential import EllipsoidalPotential
from ..potential.PerfectEllipsoidPotential import PerfectEllipsoidPotential
from ..potential.PowerSphericalPotential import PowerSphericalPotential
from ..potential.PowerTriaxialPotential import PowerTriaxialPotential
from ..potential.TriaxialGaussianPotential import TriaxialGaussianPotential
from ..potential.TwoPowerSphericalPotential import (
    HernquistPotential,
    JaffePotential,
    NFWPotential,
)
from ..potential.TwoPowerTriaxialPotential import (
    TriaxialHernquistPotential,
    TriaxialJaffePotential,
    TriaxialNFWPotential,
)
from ..util import galpyWarning
from .projection import (
    _DEFAULT_RMIN,
    _parse_lengths,
    _parse_xy,
    _physical_output,
    _replace_center,
)

_DEFAULT_NU = 64
# For Gaussian components: far outside a Gaussian only u < ~40 sigma^2 / R^2
# contributes, where the nodes are sparse; see _gaussian_kernel for the
# accuracy with 128 nodes
_DEFAULT_NU_GAUSSIAN = 128
_DEFAULT_NLOS = 64
# Warn when the rules with half the nodes differ by more than this
_HALF_RULE_TOL = 1e-6
# Number of elliptical radii for which the density is evaluated at once
_ABEL_BLOCK = 2**14


# Methods that define the density and the forces of an EllipsoidalPotential
# from the density as a function of m
_ELLIPSOIDAL_METHODS = (
    "_dens",
    "_evaluate",
    "_Rforce",
    "_zforce",
    "_phitorque",
    "_R2deriv",
    "_Rzderiv",
    "_z2deriv",
    "_phi2deriv",
    "_Rphideriv",
    "_phizderiv",
)


def _is_bare_ellipsoidal(pot):
    """
    Whether a potential is an EllipsoidalPotential whose density and forces are those of the density as a function of m.

    Parameters
    ----------
    pot : Potential
        Potential instance.

    Returns
    -------
    bool
        True if pot is an instance of EllipsoidalPotential whose class does not override the density, potential, forces, or second derivatives of EllipsoidalPotential (a subclass that does may not be the ellipsoid that its _mdens describes).

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    return isinstance(pot, EllipsoidalPotential) and all(
        getattr(type(pot), method) is getattr(EllipsoidalPotential, method)
        for method in _ELLIPSOIDAL_METHODS
    )


class _SphericalProfile:
    # The values that the functions of this module read from a potential,
    # for a spherical potential whose density is that of the ellipsoidal
    # class kind with b = c = 1: the amplitude that multiplies the density
    # as a function of m of that class, its parameters (a or alpha), the
    # shape, and the unit scales of the spherical potential
    def __init__(self, pot, kind, amp, **parameters):
        self.kind = kind
        self._amp = amp
        self._b2 = self._c2 = 1.0
        self._aligned = True
        for name in ("_ro", "_vo", "_roSet", "_voSet"):
            setattr(self, name, getattr(pot, name))
        for name, value in parameters.items():
            setattr(self, name, value)


# Spherical classes with the density of an ellipsoidal class that has a
# closed-form projection; both have rho = amp / (4 pi a^3) times the
# function of m = r of the ellipsoidal class
_SPHERICAL_TWO_POWER = {
    NFWPotential: TriaxialNFWPotential,
    HernquistPotential: TriaxialHernquistPotential,
    JaffePotential: TriaxialJaffePotential,
}


def _as_ellipsoidal(pot):
    """
    The form of a potential that the functions of galpy.lensing.ellipsoidal take, if it has one.

    Parameters
    ----------
    pot : Potential
        Potential instance.

    Returns
    -------
    Potential, _SphericalProfile, or None
        pot itself if it is a bare EllipsoidalPotential (see _is_bare_ellipsoidal); a description of its profile if it is an NFWPotential, HernquistPotential, JaffePotential, or a PowerSphericalPotential with 1 < alpha < 3; None otherwise.

    Notes
    -----
    The spherical classes are compared exactly: a subclass may change the density. TwoPowerSphericalPotential and DehnenSphericalPotential have no closed-form projection in general, and the line-of-sight projection is faster for them than the ellipsoidal expressions with a quadrature for the projection, so they are not included. Neither are spherical potentials with a closed-form deflection of their own that is not implemented here (e.g., PlummerPotential).

    - 2026-12-22 - Written - Bovy (UofT)

    """
    if _is_bare_ellipsoidal(pot):
        return pot
    kind = _SPHERICAL_TWO_POWER.get(type(pot))
    if kind is not None:
        return _SphericalProfile(
            pot, kind, pot._amp / (4.0 * numpy.pi * pot.a**3.0), a=pot.a
        )
    if type(pot) is PowerSphericalPotential:
        # rho = amp (3 - alpha) / (4 pi) r^-alpha
        valid = (pot.alpha > 1.0) & (pot.alpha < 3.0)
        amp = pot._amp * (3.0 - pot.alpha) / (4.0 * numpy.pi)
        if not has_concrete_truth_value(valid):
            # traced alpha: cannot choose the method; NaN outside of the range
            amp = amp * get_namespace(valid).where(valid, 1.0, numpy.nan)
        elif not valid:
            return None
        return _SphericalProfile(pot, PowerTriaxialPotential, amp, alpha=pot.alpha)
    return None


def _kind(pot):
    # The ellipsoidal class whose density profile a component has
    return pot.kind if type(pot) is _SphericalProfile else type(pot)


def _check_ellipsoidal(pot):
    if type(pot) is _SphericalProfile:
        return None
    if not _is_bare_ellipsoidal(pot):
        raise TypeError(
            "galpy.lensing.ellipsoidal functions require a single EllipsoidalPotential instance (e.g., TriaxialNFWPotential) that does not override the density or the forces of EllipsoidalPotential"
        )
    if isinstance(pot, PowerTriaxialPotential) and (
        concretely_true(pot.alpha <= 1.0) or concretely_true(pot.alpha >= 3.0)
    ):
        # The closed forms continue analytically to alpha <= 1, where the
        # line-of-sight integral does not exist, and to alpha >= 3, where
        # the mass within any radius does not
        raise ValueError(
            f"galpy.lensing.ellipsoidal: the projected mass of PowerTriaxialPotential diverges for alpha <= 1 and its central mass for alpha >= 3 (alpha = {pot.alpha}): the surface density, deflection, and Hessian do not exist"
        )


def _param_namespace(*params):
    # That of the parameters: numpy for floats, whatever the active backend
    return get_namespace(*params) if any(map(is_backend_array, params)) else numpy


def _projected_shape(pot):
    """
    Projected shape matrix of an EllipsoidalPotential and the factor that multiplies the line-of-sight integral of the density.

    Parameters
    ----------
    pot : EllipsoidalPotential
        Potential with a density that is a function of m^2 = x'^2 + y'^2/b^2 + z'^2/c^2 in its own frame.

    Returns
    -------
    tuple
        (P, detP, Pinv, prefactor): the (00, 01, 11) components of the 2x2 matrix P such that the surface density is a function of xi^2 = r^T P^-1 r, its determinant, the components of its inverse, and the factor sqrt(det C / det P). Floats unless the shape or the orientation of the potential are backend arrays.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    b2, c2 = pot._b2, pot._c2
    rot = None if pot._aligned else pot._rot
    backend = any(map(is_backend_array, (b2, c2) + (() if rot is None else (rot,))))
    if rot is None:
        P, detP = [1.0, 0.0, b2], b2
    else:
        # x' = rot x, so A = rot^T diag(1,1/b^2,1/c^2) rot and C = A^-1
        if not backend:
            C = numpy.dot(rot.T, numpy.dot(numpy.diag([1.0, b2, c2]), rot))
            P = [float(C[ij]) for ij in ((0, 0), (0, 1), (1, 1))]
        else:
            P = [
                rot[0, i] * rot[0, j]
                + b2 * rot[1, i] * rot[1, j]
                + c2 * rot[2, i] * rot[2, j]
                for i, j in ((0, 0), (0, 1), (1, 1))
            ]
        # det(P) as a sum of positive terms: the 2x2 minors of the first two
        # columns of an orthogonal matrix are, up to a sign, the entries of
        # its third column (Cauchy-Binet). P00 P11 - P01^2 cancels for a flat,
        # inclined shape
        r0, r1, r2 = rot[0, 2], rot[1, 2], rot[2, 2]
        detP = b2 * (r2 * r2) + c2 * (r1 * r1) + b2 * c2 * (r0 * r0)
    # det(C) = b^2 c^2 exactly
    prefac = b2 * c2 / detP
    if backend:
        prefac = prefac**0.5
    else:
        detP, prefac = float(detP), float(numpy.sqrt(prefac))
    return P, detP, [P[2] / detP, -P[1] / detP, P[0] / detP], prefac


# Number of terms of the series in e = x^2-1 and where it is used
_SERIES_TERMS = 30
_SERIES_EMAX = 0.25


def _arcfunc(x):
    # F(x) = arccos(1/x) / sqrt(x^2-1) for x > 1 and its continuation
    # arccosh(1/x) / sqrt(1-x^2) for x < 1, written as arctan(s)/s and as
    # log([1+s]/x)/s with s = sqrt(|x-1| [x+1]) so that they are accurate for
    # x -> 0 and x -> infinity, with inputs that are safe in both branches;
    # not to be used near x = 1
    xp = get_namespace(x)
    s = xp.sqrt(xp.abs(x - 1.0) * (x + 1.0))
    s = xp.where(s > 0.0, s, 1.0)
    return xp.where(
        x > 1.0,
        xp.arctan(s) / s,
        xp.log((1.0 + s) / x) / s,
    )


def _series(coeffs, e, deriv):
    # sum_k coeffs[k] e^k or its derivative with respect to e (Horner). The
    # callers set e to zero where the series is not used, which is most
    # positions: with NumPy the sum is only computed where e is not zero
    # (elsewhere it is coeffs[0], as Horner gives exactly)
    if deriv:
        coeffs = coeffs[1:] * numpy.arange(1, len(coeffs))
    coeffs = coeffs.tolist()
    if not is_backend_array(e):
        e = numpy.asarray(e)
        used = e != 0.0
        eu = e[used]
        sub = numpy.zeros_like(eu) + coeffs[-1]
        for coeff in coeffs[-2::-1]:
            sub = sub * eu + coeff
        out = numpy.full(e.shape, coeffs[0], dtype=sub.dtype)
        out[used] = sub
        # (a scalar for a scalar)
        return out[()]
    out = 0.0 * e + coeffs[-1]
    for coeff in coeffs[-2::-1]:
        out = out * e + coeff
    return out


_KS = numpy.arange(_SERIES_TERMS)
# (1-F)/e = sum_k (-1)^k e^k / (2k+3)
_NFW_COEFFS = (-1.0) ** _KS / (2.0 * _KS + 3.0)
# ([3+e] F - 3)/e^2 = sum_k (-1)^k (4k+4) / ([2k+5] [2k+3]) e^k
_HERNQUIST_COEFFS = (
    (-1.0) ** _KS * (4.0 * _KS + 4.0) / (2.0 * _KS + 5.0) / (2.0 * _KS + 3.0)
)


def _abel_nfw_hernquist(pot, xi, deriv, hernquist):
    # In terms of x = xi/a, e = x^2-1, and F(x) (see _arcfunc):
    #   NFW,       rho = 1 / (x [1+x]^2):  S = 2 a (1-F) / e
    #   Hernquist, rho = 1 / (x [1+x]^3):  S = a ([3+e] F - 3) / e^2
    # (Bartelmann 1996, A&A 313, 697; Hernquist 1990, ApJ 356, 359, eq. 32).
    # Both are 0/0 at e = 0, where the series in e is used instead;
    # dS/dxi = dS/de 2 x / a with dF/de = (1/x^2 - F) / (2e), whose product
    # with x is formed without 1/x^2, which overflows at tiny x
    xp = get_namespace(xi)
    x = xi / pot.a
    e = (x - 1.0) * (x + 1.0)
    near = xp.abs(e) < _SERIES_EMAX
    # Safe inputs for the closed form where the series is used
    xs = xp.where(near, 2.0, x)
    es = xp.where(near, 3.0, e)
    F = _arcfunc(xs)
    if not deriv:
        if hernquist:
            closed = ((3.0 + es) * F - 3.0) / es**2.0
        else:
            closed = 2.0 * (1.0 - F) / es
    else:
        xdF = (1.0 / xs - xs * F) / (2.0 * es)
        if hernquist:
            closed = (xs * F + (3.0 + es) * xdF) / es**2.0 - 2.0 * xs * (
                (3.0 + es) * F - 3.0
            ) / es**3.0
        else:
            closed = -2.0 * (xdF / es + xs * (1.0 - F) / es**2.0)
    coeffs = _HERNQUIST_COEFFS if hernquist else 2.0 * _NFW_COEFFS
    series = _series(coeffs, xp.where(near, e, 0.0), deriv)
    if deriv:
        return 2.0 * xp.where(near, x * series, closed)
    return pot.a * xp.where(near, series, closed)


# F = sum_k (-1)^k e^k / (2k+1)
_ARCFUNC_COEFFS = (-1.0) ** _KS / (2.0 * _KS + 1.0)


# rho = 1 / (x^2 [1+x]^2) = sum_k (-1)^k (k+1) x^-(4+k) for x > 1, and the
# line-of-sight integral of m^-p is sqrt(pi) Gamma([p-1]/2) / Gamma(p/2)
# xi^(1-p): S / a = x^-3 sum_k _JAFFE_FAR_COEFFS[k] x^-k
_JAFFE_FAR_TERMS = 16
_JAFFE_FAR_XMIN = 30.0
_KF = numpy.arange(_JAFFE_FAR_TERMS)
_JAFFE_FAR_COEFFS = (
    (-1.0) ** _KF
    * (_KF + 1.0)
    * numpy.sqrt(numpy.pi)
    * special.gamma(0.5 * (_KF + 3.0))
    / special.gamma(0.5 * (_KF + 4.0))
)


def _abel_jaffe(pot, xi, deriv):
    # Jaffe, rho = 1 / (x^2 [1+x]^2) = 1/x^2 - 2 / (x [1+x]) + 1 / (1+x)^2,
    # whose line-of-sight integrals are elementary: with x = xi/a,
    # e = x^2-1, F(x) (see _arcfunc), and G = (1-F)/e,
    #
    #   S = a (pi/x - 2 F - 2 G)
    #
    # Used for e < 0.25, with the series in e for F and G for |e| < 0.25. The
    # terms cancel as 1/x^2 at large x, so for e >= 0.25, with s = sqrt(e),
    #
    #   S = a (-pi / (x s [s+x]) + 2 [s arctan(1/s) - 1] / s^2 + 2 F / s^2)
    #
    # is used instead, and its derivative term by term. This still loses
    # accuracy slowly with x (7e-11 at x = 5e5), so for x >= 30 the expansion
    # of the density in 1/x is integrated term by term
    xp = get_namespace(xi)
    x = xi / pot.a
    e = (x - 1.0) * (x + 1.0)
    near = xp.abs(e) < _SERIES_EMAX
    far = x >= _JAFFE_FAR_XMIN
    outer = (e >= _SERIES_EMAX) & ~far
    # Inner form, with safe inputs where it is not used
    xi_ = xp.where(near | outer | far, 0.5, x)
    ei_ = (xi_ - 1.0) * (xi_ + 1.0)
    F = _arcfunc(xi_)
    G = (1.0 - F) / ei_
    if deriv:
        dF = (1.0 / xi_**2.0 - F) / (2.0 * ei_)
        dG = -dF / ei_ - G / ei_
        inner = -math.pi / x**2.0 - 4.0 * xi_ * (dF + dG)
    else:
        inner = math.pi / x - 2.0 * F - 2.0 * G
    # Series
    es = xp.where(near, e, 0.0)
    if deriv:
        series = -math.pi / x**2.0 - 4.0 * x * (
            _series(_ARCFUNC_COEFFS, es, True) + _series(_NFW_COEFFS, es, True)
        )
    else:
        series = (
            math.pi / x
            - 2.0 * _series(_ARCFUNC_COEFFS, es, False)
            - 2.0 * _series(_NFW_COEFFS, es, False)
        )
    # Outer form
    xo = xp.where(outer, x, 2.0)
    s = xp.sqrt((xo - 1.0) * (xo + 1.0))
    Fouter = xp.arctan(s) / s
    A = s * xp.arctan(1.0 / s) - 1.0
    D = xo * s * (s + xo)
    if deriv:
        dD = s**2.0 + 2.0 * xo**2.0 + 2.0 * xo * s + xo**3.0 / s
        dA = xp.arctan(1.0 / s) - s / xo**2.0
        dFouter = (1.0 / xo**2.0 - Fouter) / s
        mid = math.pi * dD / D**2.0 + xo / s * (
            2.0 * dA / s**2.0
            - 4.0 * A / s**3.0
            + 2.0 * dFouter / s**2.0
            - 4.0 * Fouter / s**3.0
        )
    else:
        mid = -math.pi / D + 2.0 * A / s**2.0 + 2.0 * Fouter / s**2.0
    # Expansion in 1/x
    invx = 1.0 / xp.where(far, x, _JAFFE_FAR_XMIN)
    if deriv:
        # d/dx x^-(3+k) = -(3+k) x^-(4+k)
        asym = -(invx**4.0) * _series(_JAFFE_FAR_COEFFS * (_KF + 3.0), invx, False)
    else:
        asym = invx**3.0 * _series(_JAFFE_FAR_COEFFS, invx, False)
    out = xp.where(near, series, xp.where(far, asym, xp.where(outer, mid, inner)))
    # dS/dxi = dS/dx / a
    return out if deriv else pot.a * out


def _power_law_norm(alpha, amp=1.0):
    # amp int ds (1+s^2)^(-alpha/2), 1 < alpha
    args = (0.5 * (alpha - 1.0), 0.5 * alpha)
    if is_backend_array(alpha):
        num, den = map(_bspecial.gamma, args)
    else:  # floats: torch.compile takes a numpy.float64 for an array
        num, den = (float(special.gamma(arg)) for arg in args)
    return amp * math.sqrt(math.pi) * num / den


def _abel_closed_form(pot, xi, deriv):
    """
    Closed form of the line-of-sight integral of the density of an EllipsoidalPotential, if its class has one.

    Parameters
    ----------
    pot : EllipsoidalPotential
        Potential.
    xi : numpy.ndarray
        Elliptical radius, > 0.
    deriv : bool
        If True, return dS/dxi instead of S.

    Returns
    -------
    numpy.ndarray or None
        S(xi) or its derivative, or None when there is no closed form for the class of the potential.

    Notes
    -----
    The class is compared exactly: a subclass may change the density and does not inherit the closed form of its parent.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    kind = _kind(pot)
    if kind is PowerTriaxialPotential:
        # rho = m^-alpha
        norm = _power_law_norm(pot.alpha)
        if deriv:
            return norm * (1.0 - pot.alpha) * xi ** (-pot.alpha)
        return norm * xi ** (1.0 - pot.alpha)
    if kind is TriaxialNFWPotential:
        return _abel_nfw_hernquist(pot, xi, deriv, False)
    if kind is TriaxialHernquistPotential:
        return _abel_nfw_hernquist(pot, xi, deriv, True)
    if kind is TriaxialJaffePotential:
        return _abel_jaffe(pot, xi, deriv)
    if kind is PerfectEllipsoidPotential:
        # rho = (a^2 + m^2)^-2
        if deriv:
            return -1.5 * numpy.pi * xi * (pot.a2 + xi**2.0) ** -2.5
        return 0.5 * numpy.pi * (pot.a2 + xi**2.0) ** -1.5
    if kind is TriaxialGaussianPotential:
        # rho = exp(-m^2 / [2 sigma^2])
        out = _param_namespace(pot._twosigma2).sqrt(math.pi * pot._twosigma2) * (
            get_namespace(xi).exp(-(xi**2.0) / pot._twosigma2)
        )
        return -2.0 * xi / pot._twosigma2 * out if deriv else out
    return None


# log2 of the number of terms of the series of _hyp2f1 for a traced shape
_HYP2F1_TRACED_LOG2_TERMS = 9

# Classes for which _abel_closed_form does not return None
_CLOSED_FORM_PROFILES = (
    PowerTriaxialPotential,
    TriaxialNFWPotential,
    TriaxialHernquistPotential,
    TriaxialJaffePotential,
    PerfectEllipsoidPotential,
    TriaxialGaussianPotential,
)


def _abel(pot, xi, n, deriv=False, quadrature=False):
    """
    Line-of-sight integral of the density of an EllipsoidalPotential, or its derivative with respect to xi, as a function of the elliptical radius xi.

    Parameters
    ----------
    pot : EllipsoidalPotential
        Potential; its _mdens (and _mdens_deriv when deriv is True) is used.
    xi : numpy.ndarray
        Elliptical radius, > 0.
    n : int
        Number of quadrature nodes for each of the two pieces of the integral.
    deriv : bool, optional
        If True, return dS/dxi instead of S.
    quadrature : bool, optional
        If True, use the quadrature also when the class of the potential has a closed form.

    Returns
    -------
    numpy.ndarray
        S(xi) = int ds rho(sqrt[xi^2+s^2]) (without the amplitude of the potential), or its derivative, with the shape of xi.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    if not quadrature:
        closed = _abel_closed_form(pot, xi, deriv)
        if closed is not None:
            return closed
    if is_backend_array(xi):
        return _abel_quadrature(pot, xi[..., None], n, deriv)
    # In blocks of elliptical radii to bound the memory use (radii x nodes)
    flat = numpy.ravel(xi)
    out = numpy.empty_like(flat)
    for start in range(0, flat.size, _ABEL_BLOCK):
        block = flat[start : start + _ABEL_BLOCK][:, None]
        out[start : start + _ABEL_BLOCK] = _abel_quadrature(pot, block, n, deriv)
    return numpy.reshape(out, numpy.shape(xi))


def _abel_quadrature(pot, xi, n, deriv):
    # The quadrature of _abel, for xi with a trailing axis for the nodes
    xp = get_namespace(xi)
    func = pot._mdens_deriv if deriv else pot._mdens
    vs, ws = (as_backend_constant(xp, v, xi) for v in gauss_legendre_01(n))
    # Scale of the density profile, if it has one
    scale = getattr(pot, "_scale", None)
    split = xi if scale is None else xp.where(xi > scale, xi, scale)
    # 0 < s < split: s = xi sinh w, m = xi cosh w, ds = m dw
    wmax = xp.arcsinh(split / xi)
    m = xi * xp.cosh(wmax * vs)
    inner = wmax * ws * func(m) * (xi if deriv else m)
    # s > split: s = split / v^2, ds = 2 split / v^3 dv
    s = split / vs**2.0
    m = xp.sqrt(xi**2.0 + s**2.0)
    outer = 2.0 * split / vs**3.0 * ws * func(m) * (xi / m if deriv else 1.0)
    return 2.0 * xp.sum(inner + outer, axis=-1)


def _u_rule(nu):
    # Gauss-Legendre in v on [0,1] with u = v^8
    vs, ws = gauss_legendre_01(nu)
    return vs**8.0, 8.0 * vs**7.0 * ws


def _radius(xp, x, y):
    # |x + i y|, the radius of a circular lens. With NumPy as the absolute
    # value of a complex array: as safe as numpy.hypot at very small and large
    # radii, but several times faster for many positions; its error is up to
    # 2.5e-16 rather than 1.1e-16, so it is not used for the elliptical radius
    # of the closed forms that need 1 - m^2 near the scale ellipse
    if xp is not numpy:
        return xp.hypot(x, y)
    z = numpy.empty(numpy.shape(x), dtype=complex)
    z.real, z.imag = x, y
    return numpy.absolute(z)


def _clamp(xp, x, y, rmin):
    # Only the position exactly at the center is moved, to (rmin, 0)
    return _replace_center(xp, x, y, rmin)


def _surface_density(pot, x, y, n=_DEFAULT_NLOS, rmin=_DEFAULT_RMIN, ro=None, vo=None):
    r"""
    Surface density of an ellipsoidal potential projected along the line of sight (the z axis), from the projection of its ellipsoids.

    Parameters
    ----------
    pot : EllipsoidalPotential
        A single potential with a density that is constant on similar ellipsoids (e.g., TriaxialNFWPotential), at any orientation (``zvec`` and ``pa``).
    x, y : float, array, or Quantity
        Lens-plane position(s), lengths in the lens plane, in internal units or as Quantities with units of length (can be arrays that broadcast against each other).
    n : int, optional
        Number of quadrature nodes of each of the two pieces of the line-of-sight integral of the density (default: 64); a ``galpyWarning`` is issued when the result changes by more than 1e-6 when halving the number of nodes, the change is measured relative to the largest component of the result, so a much smaller component (e.g., a small off-diagonal second derivative) can have a larger relative error without a warning. See the header of ``galpy/lensing/ellipsoidal.py`` for the cases in which the defaults are not sufficient.
    rmin : float or Quantity, optional
        The position exactly at the center, x = y = 0, is evaluated at (rmin, 0) instead (default: 1e-8), so that the result there is finite for a singular model (for which the direction of the deflection at the center is then arbitrary); every other position is used as given, however close to the center.
    ro : float or Quantity, optional
        Distance scale for translation into internal units (default: that of the potential).
    vo : float or Quantity, optional
        Velocity scale for translation into internal units (default: that of the potential).

    Returns
    -------
    float or numpy.ndarray
        Surface density in internal units; agrees with ``galpy.lensing.surface_density``.

    Notes
    -----
    Output in physical units. When ro and vo are set for the potential (or given as keywords), the output is in physical units, Msun/pc^2, as a float or as a Quantity when galpy's astropy-units setting is on, as for galpy's potentials; ``use_physical=False`` gives internal units.

    Computes :math:`\Sigma(x,y) = \sqrt{\det C/\det P}\,\int \mathrm{d}s\,\rho\left(\sqrt{\xi^2+s^2}\right)` with :math:`\xi^2 = \mathbf{r}^T P^{-1} \mathbf{r}`; see the header of ``galpy/lensing/ellipsoidal.py`` for the definition of the matrices and the references (Contopoulos 1956; Stark 1977; Binney 1985).

    - 2026-12-21 - Written - Bovy (UofT)

    """
    _check_ellipsoidal(pot)
    x, y, rmin = _parse_lengths(pot, x, y, rmin, ro=ro, vo=vo)
    xp, x, y, scalar = _parse_xy(pot, x, y)
    x, y = _clamp(xp, x, y, rmin)
    _, _, Pinv, prefac = _projected_shape(pot)
    xi = xp.sqrt(Pinv[0] * x**2.0 + 2.0 * Pinv[1] * x * y + Pinv[2] * y**2.0)
    out = pot._amp * prefac * _abel(pot, xi, n)
    if _kind(pot) not in _CLOSED_FORM_PROFILES and _has_values(out):
        half = pot._amp * prefac * _abel(pot, xi, n // 2)
        _warn_if_not_converged([out], [xp.abs(out)], {"n": [half]})
    return out[()] if scalar else out


def _u_integrand_geometry(P, detP, x, y, nu):
    # Quantities along the u integral, with the u nodes on the last axis:
    # B^-1 r (two components), xi(u), and weights / sqrt(det B) including
    # the prefactor s sqrt(det P)
    xp = get_namespace(x)
    us, ws = (as_backend_constant(xp, v, x) for v in _u_rule(nu))
    s = _param_namespace(detP).sqrt(detP)
    # B = u P + s (1-u) I, 2x2 and symmetric: explicit inverse
    B00 = us * P[0] + s * (1.0 - us)
    B11 = us * P[2] + s * (1.0 - us)
    B01 = us * P[1]
    detB = B00 * B11 - B01**2.0
    Brx = (B11 * x[..., None] - B01 * y[..., None]) / detB
    Bry = (B00 * y[..., None] - B01 * x[..., None]) / detB
    xiu = xp.sqrt(us * (x[..., None] * Brx + y[..., None] * Bry))
    wu = ws * s * s / xp.sqrt(detB)
    Binv = (B11 / detB, -B01 / detB, B00 / detB)
    return us, wu, Brx, Bry, xiu, Binv


def _power_law(pot, x, y, hess):
    """
    Deflection or Hessian of a PowerTriaxialPotential in closed form.

    Parameters
    ----------
    pot : PowerTriaxialPotential
        Potential with density amp m^-alpha, 1 < alpha < 3.
    x, y : numpy.ndarray
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.

    Returns
    -------
    list of numpy.ndarray
        [alpha_x, alpha_y] or [psi_xx, psi_xy, psi_yy].

    Notes
    -----
    The surface density is a power law of the elliptical radius, for which Tessore & Metcalf (2015; A&A 580, A79) give the deflection as a hypergeometric function (their eq. 13) and the shear in terms of the deflection (their eq. 17). In their notation, in the principal frame of the projected ellipse with the major axis along x': kappa = (2-t)/2 (b/R)^t with R^2 = q^2 x'^2 + y'^2, R e^{i phi} = q x' + i y', and

    alpha_x' + i alpha_y' = 2b/(1+q) (b/R)^(t-1) e^{i phi} 2F1(1, t/2; 2-t/2; -[1-q]/[1+q] e^{2 i phi}) ,

    gamma_1 + i gamma_2 = -kappa e^{2 i theta} + (1-t) e^{i theta} (alpha_x + i alpha_y) / r ,

    with (r, theta) the polar coordinates of the position. Here t = alpha - 1 and kappa = K xi^-t is 4 pi times the surface density. These are evaluated directly in the frame of the sky and without the scale b (which overflows for alpha close to one), in terms of the projected shape matrix P only: with Delta = sqrt(det P), z = x + i y,

    eps = (P_00 - P_11 + 2 i P_01) / (P_00 + P_11 + 2 Delta) ,  w = z - eps conj(z) ,

    the elliptical angle is e^{i phi} = e^{-i phi_0} w / |w| with phi_0 the position angle of the major axis, eps = (1-q)/(1+q) e^{2 i phi_0}, and

    alpha_x + i alpha_y = 2K/(2-t) g^t |w|^(1-t) (w/|w|) 2F1(1, t/2; 2-t/2; -conj(eps) w / conj(w)) ,  g = 2 Delta / sqrt(P_00 + P_11 + 2 Delta) .

    This form needs no eigenvectors and is smooth through a round projection (eps = 0).

    - 2026-12-21 - Written - Bovy (UofT)

    """
    xp = get_namespace(x)
    P, detP, Pinv, prefac = _projected_shape(pot)
    t = pot.alpha - 1.0
    Delta = _sqrt(detP)
    trace = P[0] + P[2] + 2.0 * Delta
    eps = (P[0] - P[2] + 2.0j * P[1]) / trace
    g = 2.0 * Delta / _sqrt(trace)
    # kappa = knorm xi^-t
    knorm = _power_law_norm(pot.alpha, 4.0 * numpy.pi * pot._amp * prefac)
    if _is_circular(P):
        # Circular projection: the angular function is one and the deflection
        # is radial, so that no complex arithmetic is needed (three to four
        # times faster); alpha = 2 kappa r / (2-t), gamma = -t kappa / (2-t)
        # e^(2 i theta). In terms of r^(1-t) and r^-t and of the direction
        # (x, y) / r, without squares of the coordinates or kappa / r^2, so
        # that nothing overflows or underflows at very small or large r
        # that does not do so in the result
        r = _radius(xp, x, y)
        cx, cy = x / r, y / r
        if not hess:
            alpha = 2.0 * knorm / (2.0 - t) * P[0] ** (0.5 * t) * r ** (1.0 - t)
            return [alpha * cx, alpha * cy]
        kappa = knorm * (r / math.sqrt(P[0])) ** (-t)
        gamma = -t / (2.0 - t) * kappa
        return [
            kappa + gamma * (cx - cy) * (cx + cy),
            2.0 * gamma * cx * cy,
            kappa - gamma * (cx - cy) * (cx + cy),
        ]
    # (t as an array is for the derivative with respect to t)
    isothermal = not is_backend_array(t) and t == 1.0
    if isothermal and not hess and not is_backend_array(eps):
        # In real arithmetic
        return _isothermal_deflection(2.0 * knorm * g, eps, 4.0 * Delta / trace, x, y)
    z = x + 1j * y
    if isothermal and hess:
        # The shear of the isothermal profile does not involve the deflection
        alpha = 0.0
    else:
        w = z - eps * xp.conj(z)
        absw = xp.abs(w)
        alpha = (
            2.0
            * knorm
            / (2.0 - t)
            * g**t
            * (1.0 if isothermal else absw ** (1.0 - t))
            * (w / absw)
            * _hyp2f1(t, eps, w)
        )
        if not hess:
            return [alpha.real, alpha.imag]
    xi2 = Pinv[0] * x**2.0 + 2.0 * Pinv[1] * x * y + Pinv[2] * y**2.0
    kappa = knorm * xi2 ** (-0.5 * t)
    r = xp.abs(z)
    eitheta = z / r
    gamma = -kappa * eitheta**2.0 + (1.0 - t) * eitheta * alpha / r
    return [kappa + gamma.real, gamma.imag, kappa - gamma.real]


def _hyp2f1(t, eps, w):
    # 2F1(1, t/2; 2-t/2; -conj(eps) w / conj(w)) of _power_law
    xp = get_namespace(w)
    # (the conjugate of a Python complex is not in all namespaces)
    arg = (
        -eps.conjugate() * w / xp.conj(w)
        if not is_backend_array(eps)
        else (-xp.conj(eps) * w / xp.conj(w))
    )
    if not is_backend_array(t) and t == 1.0:
        # (not for an array, for the derivative with respect to t)
        return _isothermal_hyp2f1(-arg)
    if xp is numpy:
        return special.hyp2f1(1.0, 0.5 * t, 2.0 - 0.5 * t, arg)
    # Its power series, whose terms fall as |eps|^k: the number of terms (a
    # power of two) follows from |eps| for a precision of 1e-17, or is
    # 2^_HYP2F1_TRACED_LOG2_TERMS when it has no value (good to 1e-16 for
    # |eps| < 0.93, a projected axis ratio > 0.036)
    abseps = abs(stop_gradient(eps))
    if has_concrete_truth_value(abseps > 0.0):
        nterms = math.log(1e-17) / math.log(min(max(float(abseps), 1e-17), 0.998))
        nlog2 = math.ceil(math.log2(max(nterms, 2.0)))
    else:
        nlog2 = _HYP2F1_TRACED_LOG2_TERMS
    ks = numpy.arange(2**nlog2, dtype="float64")
    if is_backend_array(t):
        ks = as_backend_constant(xp, ks, t)
        coeffs = xp.cumprod((0.5 * t + ks) / (2.0 - 0.5 * t + ks), 0)
    else:
        coeffs = numpy.cumprod((0.5 * t + ks) / (2.0 - 0.5 * t + ks))
        coeffs = as_backend_constant(xp, coeffs, w.real)
    # arg^1, arg^2, ..., by doubling
    powers = arg[..., None]
    for _ in range(nlog2):
        powers = xp.concatenate((powers, powers * powers[..., -1:]), -1)
    return 1.0 + xp.sum(coeffs * powers, axis=-1)


def _isothermal_deflection(norm, eps, omee2, x, y):
    # The isothermal (t = 1) power-law deflection: norm times the angular
    # function
    #   (w/|w|) 2F1(1, 1/2; 3/2; -u) = (w/|w|) arctan(sqrt[u]) / sqrt(u) ,
    # with w = z - eps conj(z) and u = conj(eps) w / conj(w) (see _power_law;
    # Abramowitz & Stegun 1972, eq. 15.1.5), in real arithmetic; returns
    # [alpha_x, alpha_y]. With eps = e exp(2 i phi0) and the position
    # rotated to the principal frame, x' + i y' = exp(-i phi0) z,
    #   w' = exp(-i phi0) w = (1-e) x' + i (1+e) y' ,  sqrt(u) = s c ,
    # with s = sqrt(e) and c = w'/|w'| = cx + i cy on the unit circle, so that
    # the function is exp(i phi0) arctan(s c) / s, and for |c| = 1
    #   arctan(s c) = (arctan[2 s cx / (1-e)]
    #                  + i arcsinh[2 s cy / sqrt([1-e]^2 + 4 e cx^2)]) / 2 .
    # The imaginary part is arctanh(2 s cy / [1+e]) written without the
    # cancellation in 1 - (2 s cy / [1+e])^2 = ([1-e]^2 + 4 e cx^2) / (1+e)^2,
    # which costs 1/q^2 in accuracy for a flat shape. omee2 is 1 - e^2 =
    # 4 Delta / trace (no cancellation for a flat shape either); the quotients
    # by s are regular for a nearly round shape (e -> 0)
    # (the shape enters through Python scalars: several times cheaper than
    # NumPy scalars, which matters for few positions; a shape given as backend
    # arrays takes the complex form instead, because s has no derivative at e = 0)
    xp = get_namespace(x)
    e = abs(complex(eps))
    s2 = 2.0 * math.sqrt(e)
    ome = float(omee2) / (1.0 + e)
    phi0 = 0.5 * cmath.phase(complex(eps))
    cr, sr = math.cos(phi0), math.sin(phi0)
    wx = (ome * cr) * x + (ome * sr) * y
    wy = ((1.0 + e) * cr) * y - ((1.0 + e) * sr) * x
    inv = s2 / _radius(xp, wx, wy)
    tx = wx * inv
    a = xp.arctan(tx * (1.0 / ome))
    b = xp.arcsinh(wy * inv / xp.sqrt(ome * ome + tx * tx))
    cr, sr = norm * cr / s2, norm * sr / s2
    return [cr * a - sr * b, sr * a + cr * b]


def _isothermal_hyp2f1(u):
    # 2F1(1, 1/2; 3/2; -u) = arctan(sqrt[u]) / sqrt(u) for complex u with
    # |u| < 1 (Abramowitz & Stegun 1972, eq. 15.1.5), which is even in sqrt(u)
    # and so does not depend on the branch of the root; for |u| < 0.01 from
    # its series sum_k (-u)^k / (2k+1) to u^7 (next term < 1e-17)
    xp = get_namespace(u)
    # (|u| is the same at all positions of one lens, up to rounding, so that
    # nearly always only one of the two forms is needed)
    small = xp.abs(u) < 0.01

    def series():
        us = xp.where(small, u, 0.0 * u)
        out = 1.0 / 15.0 + 0.0 * us
        for k in range(6, -1, -1):
            out = 1.0 / (2.0 * k + 1.0) - us * out
        return out

    def closed():
        root = xp.sqrt(xp.where(small, 1.0 + 0.0 * u, u))
        return xp.arctan(root) / root

    return branch_where(xp, small, series, closed)


def _nfw_mass_inside(x, xp):
    # ln(x/2) + F(x) for x < 1 (see _circular_mass)
    s = xp.sqrt((1.0 - x) * (1.0 + x))
    return (
        xp.log1p(-(x**2.0) / (2.0 * (1.0 + s))) - x**2.0 * xp.log(x / 2.0) / (1.0 + s)
    ) / s


def _circular_mass(x, hernquist):
    # Integral of S(x') x' dx' from 0 to x for the projected profiles S of
    # _abel_nfw_hernquist with a = 1 (the projected mass within x, divided
    # by 2 pi), in terms of F(x) (see _arcfunc) and e = x^2-1:
    #   NFW:       2 [ln(x/2) + F]   (Bartelmann 1996, A&A 313, 697, eq. 11)
    #   Hernquist: x^2 (1-F) / e     (Hernquist 1990, ApJ 356, 359, eq. 37)
    # Near x = 1 from the series in e. For the NFW profile at x < 1, where
    # the two terms cancel (to leading order both are ln x), written with
    # s = sqrt(1-x^2) as
    #   ln(x/2) + F = (log1p[-x^2 / (2 [1+s])] - x^2 ln(x/2) / [1+s]) / s
    xp = get_namespace(x)
    if not hernquist and not is_backend_array(x):
        # Each of the three forms only where it is used (the logarithms and
        # the arctangent are most of the cost of a circular NFW lens)
        x = numpy.asarray(x)
        e = (x - 1.0) * (x + 1.0)
        near = numpy.fabs(e) < _SERIES_EMAX
        inside = ~near & (x < 1.0)
        outside = ~(near | inside)
        out = numpy.empty(x.shape)
        out[near] = numpy.log(x[near] / 2.0) + _series(_ARCFUNC_COEFFS, e[near], False)
        out[inside] = _nfw_mass_inside(x[inside], numpy)
        out[outside] = numpy.log(x[outside] / 2.0) + _arcfunc(x[outside])
        return 2.0 * out[()]
    e = (x - 1.0) * (x + 1.0)
    near = xp.abs(e) < _SERIES_EMAX
    en = xp.where(near, e, 0.0)
    xs = xp.where(near, 2.0, x)
    es = xp.where(near, 3.0, e)
    F = _arcfunc(xs)
    if hernquist:
        return x**2.0 * xp.where(near, _series(_NFW_COEFFS, en, False), (1.0 - F) / es)
    inside = xs < 1.0
    xi = xp.where(inside, xs, 0.5)
    return 2.0 * xp.where(
        near,
        xp.log(x / 2.0) + _series(_ARCFUNC_COEFFS, en, False),
        xp.where(inside, _nfw_mass_inside(xi, xp), xp.log(xs / 2.0) + F),
    )


def _is_circular(P):
    # Whether the projected shape (see _projected_shape) is circular; not when
    # it consists of backend arrays, for which the general expressions are
    # used: the circular ones lack the derivatives with respect to the shape
    return not any(map(is_backend_array, P)) and P[1] == 0.0 and P[0] == P[2]


def _is_round(P):
    # Whether the projected shape is circular up to rounding (a rotated sphere)
    return not any(map(is_backend_array, P)) and (
        1.0 - _gaussian_shape(P)[2] < _GAUSSIAN_ROUND
    )


def _circular(pot, x, y, hess):
    """
    Deflection or Hessian in closed form of a component with an NFW or Hernquist profile whose projection is circular.

    Parameters
    ----------
    pot : TriaxialNFWPotential, TriaxialHernquistPotential, or _SphericalProfile
        Component with one of these two profiles.
    x, y : array
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.

    Returns
    -------
    list of array or None
        [alpha_x, alpha_y] or [psi_xx, psi_xy, psi_yy]; None if the projection of the component is not circular (it is for a spherical component, and for an axisymmetric one seen along its symmetry axis) or its profile is not one of the two.

    Notes
    -----
    For a circular surface density the deflection is radial and equal to 4 M(<R) / R in terms of the projected mass within R, and the Hessian follows from it and the surface density, psi_RR = 8 pi Sigma - alpha / R; see _circular_mass for the projected masses.

    - 2026-12-23 - Written - Bovy (UofT)

    """
    kind = _kind(pot)
    if not issubclass(kind, (TriaxialNFWPotential, TriaxialHernquistPotential)):
        return None
    P, _, _, prefac = _projected_shape(pot)
    if not _is_circular(P):
        return None
    xp = get_namespace(x)
    hernquist = issubclass(kind, TriaxialHernquistPotential)
    norm = 4.0 * math.pi * pot._amp * prefac
    R = xp.sqrt(x**2.0 + y**2.0)
    xi = R / _sqrt(P[0])
    # alpha / R
    aR = 2.0 * norm * P[0] * pot.a**3.0 * _circular_mass(xi / pot.a, hernquist) / R**2.0
    if not hess:
        return [aR * x, aR * y]
    # psi_RR - alpha / R
    diff = 2.0 * (norm * _abel_nfw_hernquist(pot, xi, False, hernquist) - aR)
    cx, sy = x / R, y / R
    return [aR + diff * cx * cx, diff * cx * sy, aR + diff * sy * sy]


# E = (1 - a^2 F) / (a^2-1) = sum_k _HERNQUIST_E_COEFFS[k] e^k with e = a^2-1,
# and (2 F + 3 E) / e, which is 0/0 at a = 1 (see _elliptical_direct)
_HERNQUIST_E_COEFFS = -2.0 * (-1.0) ** _KS / ((2.0 * _KS + 1.0) * (2.0 * _KS + 3.0))
_HERNQUIST_DE_COEFFS = (
    -4.0 * (-1.0) ** _KS * (_KS + 1.0) / ((2.0 * _KS + 3.0) * (2.0 * _KS + 5.0))
)
# Closed forms of elliptical NFW and Hernquist lenses (see _elliptical): within
# this distance of a focus of the scale ellipse, in units of its semi-major
# axis, an integral is used instead: that over u with this many nodes for
# projected axis ratios above _FOCUS_QMAX, else that of _elliptical_focus
_FOCUS_RADIUS = 0.1
_FOCUS_QMAX = 0.98
_FOCUS_NU = 32
# Backends evaluate that integral in chunks of positions, skipping those without
# one near a focus: the smallest size and the largest number of the chunks
_FOCUS_CHUNK = 64
_FOCUS_CHUNKS = 16


def _principal_frame(pot, x, y):
    # Complex positions in units of the projected scale semi-major axis with
    # the major axis along the real one (safe ones where x or y is nan), the
    # projected axis ratio, kappa_s, the semi-major axis, e^(i theta) and
    # e^(2 i theta) with theta the position angle, and where x or y is nan
    xp = get_namespace(x)
    P, _, _, prefac = _projected_shape(pot)
    mean, diff, q2 = _gaussian_shape(P)
    scale = 4.0 * math.pi * pot._amp * prefac * pot.a
    major = pot.a * _sqrt(mean + diff)
    # cosine and sine of twice the position angle
    cos2, sin2 = (
        as_backend_constant(xp, v, x) for v in (0.5 * (P[0] - P[2]) / diff, P[1] / diff)
    )
    rot2 = cos2 + 1.0j * sin2
    rot = xp.sqrt(rot2)
    # (NumPy warns for a complex division by nan)
    nan = xp.isnan(x) | xp.isnan(y)
    z = (xp.where(nan, major, x) + 1.0j * xp.where(nan, 0.5 * major, y)) * (
        xp.conj(rot) / major
    )
    return z, _sqrt(q2), scale, major, rot, rot2, nan


def _elliptical(pot, x, y, hess, hernquist, both=False):
    """
    Deflection or Hessian in closed form of a component with an NFW or Hernquist profile whose projection is not circular.

    Parameters
    ----------
    pot : TriaxialNFWPotential, TriaxialHernquistPotential, or _SphericalProfile
        Component; for the lensing potential, only its amplitude, scale, and shape are used.
    x, y : array
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.
    hernquist : bool
        Hernquist instead of NFW profile.
    both : bool, optional
        If True, return the deflection followed by the Hessian.

    Returns
    -------
    list of array
        [alpha_x, alpha_y] or [psi_xx, psi_xy, psi_yy].

    Notes
    -----
    Positions z = x1 + i x2 are in units of the projected scale semi-major axis, with the major axis along x1; q is the projected axis ratio, e^2 = 1 - q^2 and a^2 = x1^2 + x2^2 / q^2. For the NFW lens, with convergence 2 kappa_s (1-F[a]) / (a^2-1), the deflection is that of Heyrovsky & Karamazov (2024; A&A 690, A19, eq. 25),

    alpha_1 - i alpha_2 = 4 q kappa_s z B / (z^2 - e^2) ,  B = S F(a) + ln(a / [1+S]) ,  S = (q x1 + i x2 / q) / z .

    The density of the Hernquist profile is -1/2 times the derivative with respect to the scale of that of the NFW profile, and the lensing quantities are linear in the density: the deflection of the Hernquist lens, with convergence kappa_h ([2+a^2] F - 3) / (a^2-1)^2, is (1 + x.grad) / 2 of the NFW one. The shear gamma_1 - i gamma_2 is the derivative of alpha_1 - i alpha_2 with respect to z at fixed conj(z). (The Hernquist forms were derived for galpy; checked at 50 digits: the derivative of alpha_1 - i alpha_2 with respect to conj(z) is the convergence.)

    At the foci z = +-e this is 0/0, and next to them it loses digits; see _elliptical_focus for the form that is used there.

    Measured against 60 to 330 digits for axis ratios from 0.01 to 1 - 1e-10, at 1e-140 to 1e8 scale lengths and next to the axes, the foci, and the scale ellipse: better than 1e-13 (deflection) and 1e-12 (Hessian).

    - 2026-12-24 - Written - Bovy (UofT)

    """
    xp = get_namespace(x)
    z, q, scale, major, rot, rot2, nan = _principal_frame(pot, x, y)
    e2 = 1.0 - q**2.0
    focus = (
        stop_gradient((xp.abs(z.real) - _sqrt(e2)) ** 2.0 + z.imag**2.0)
        < _FOCUS_RADIUS**2.0
    )

    hess = hess or both

    def output(alpha, gamma, kappa):
        # In the frame of the sky from the frame of the principal axes
        out = ()
        if both or not hess:
            alpha = scale * major * xp.conj(alpha) * rot
            out = (alpha.real, alpha.imag)
        if hess:
            gamma, kappa = scale * xp.conj(gamma) * rot2, scale * kappa
            out = out + (kappa + gamma.real, gamma.imag, kappa - gamma.real)
        return out

    def at_foci(z, x, y):
        if not is_backend_array(q) and q > _FOCUS_QMAX:
            return sum(
                (
                    tuple(
                        _deflection_and_hessian(
                            pot, x, y, _FOCUS_NU, None, h, hernquist=hernquist
                        )[0]
                    )
                    for h in ((False, True) if both else (hess,))
                ),
                (),
            )
        return output(*_elliptical_focus(z, q, hess, hernquist))

    out = output(
        *_elliptical_direct(xp.where(focus, 2.0 + 1.0j, z), q, hess, hernquist)
    )
    if xp is numpy:
        if numpy.any(focus):
            out = [numpy.array(o) for o in out]
            for o, new in zip(out, at_foci(z[focus], x[focus], y[focus])):
                o[focus] = new
    else:
        # Safe positions (near a focus) elsewhere
        safe = 0.05 + _sqrt(e2)
        xs, ys = (safe * major * (rot * (1.0 + 0.0j)).real, safe * major * rot.imag)
        args = (
            xp.where(focus, z, safe + 0.0j * z),
            xp.where(focus, x, xs),
            xp.where(focus, y, ys),
        )

        def some_at_foci():
            # Only for the chunks of positions that have one near a focus
            if not under_jax_trace(focus) and not has_concrete_truth_value(
                xp.any(focus)
            ):
                return at_foci(*args)
            rows = map_bucketed_rows(
                xp,
                [lambda z, x, y: tuple(xp.zeros_like(x) for _ in out), at_foci],
                xp.where(focus, 1, 0).reshape(-1),
                tuple(arg.reshape(-1) for arg in args),
                max(_FOCUS_CHUNK, -(-math.prod(focus.shape) // _FOCUS_CHUNKS)),
            )
            return tuple(row.reshape(focus.shape) for row in rows)

        near = lazy_cond(
            xp,
            xp.any(focus),
            some_at_foci,
            lambda: tuple(xp.zeros_like(o) for o in out),
        )
        out = [xp.where(focus, n, o) for n, o in zip(near, out)]
    return [xp.where(nan, math.nan, o) for o in out]


def _arcfunc_all(a):
    # F(a), (1 - F) / (a^2-1) and ([2+a^2] F - 3) / (a^2-1)^2, and E and
    # (2 F + 3 E) / (a^2-1) with E = (1 - a^2 F) / (a^2-1), from their series
    # near a = 1
    xp = get_namespace(a)
    u = (a - 1.0) * (a + 1.0)
    near = xp.abs(u) < _SERIES_EMAX
    un, uf = xp.where(near, u, 0.0), xp.where(near, 1.0, u)
    F = _arcfunc(xp.where(near, 2.0, a))
    E = (1.0 - (1.0 + uf) * F) / uf
    return [
        xp.where(near, _series(coeffs, un, False), far)
        for coeffs, far in (
            (_ARCFUNC_COEFFS, F),
            (_NFW_COEFFS, (1.0 - F) / uf),
            (_HERNQUIST_COEFFS, ((3.0 + uf) * F - 3.0) / uf**2.0),
            (_HERNQUIST_E_COEFFS, E),
            (_HERNQUIST_DE_COEFFS, (2.0 * F + 3.0 * E) / uf),
        )
    ]


def _elliptical_direct(z, q, hess, hernquist):
    # alpha_1 - i alpha_2, gamma_1 - i gamma_2 and kappa of _elliptical for
    # kappa_s = 1 or kappa_h = 1, away from the foci (the last two None if not
    # hess). With w = z^2 - e^2 the Hernquist lens has
    #   2 q z / w [1 + S E - 2 e^2 B / w]
    xp = get_namespace(z)
    q2 = q**2.0
    e2 = 1.0 - q2
    a = xp.sqrt(z.real**2.0 + z.imag**2.0 / q2)
    F, nfw, hern, E, dE = _arcfunc_all(a)
    S = (q * z.real + 1.0j * z.imag / q) / z
    w = z**2.0 - e2
    B = S * F + xp.log(a / (1.0 + S))
    if hernquist:
        alpha = 2.0 * q * z / w * (1.0 + S * E - 2.0 * e2 * B / w)
    else:
        alpha = 4.0 * q * z * B / w
    if not hess:
        return alpha, None, None
    # a a_z, and the derivatives of S and B
    aaz = 0.5 * (z.real - 1.0j * z.imag / q2)
    Sz = (0.5 * (q + 1.0 / q) - S) / z
    Bz = Sz * F + (S * E + 1.0) * aaz / a**2.0 - Sz / (1.0 + S)
    if not hernquist:
        return alpha, 4.0 * q * (B + z * Bz - 2.0 * z**2.0 * B / w) / w, 2.0 * nfw
    gamma = (
        2.0
        * q
        * (
            -(z**2.0 + e2) * (1.0 + S * E) / w**2.0
            + z / w * (Sz * E - S * dE * aaz)
            + 2.0 * e2 * (3.0 * z**2.0 + e2) * B / w**3.0
            - 2.0 * e2 * z * Bz / w**2.0
        )
    )
    return alpha, gamma, hern


def _elliptical_focus(z, q, hess, hernquist):
    """
    The deflection, shear, and convergence of _elliptical_direct from an expression that is regular at the foci.

    Parameters
    ----------
    z : array
        Complex positions in units of the projected scale semi-major axis, with the major axis along the real one, not close to the center.
    q : float or array
        Projected axis ratio.
    hess : bool
        If True, also return the shear and the convergence.
    hernquist : bool
        Hernquist instead of NFW profile.

    Returns
    -------
    tuple
        (alpha_1 - i alpha_2, gamma_1 - i gamma_2, kappa), the last two None if not hess.

    Notes
    -----
    With c = 1 - a^2 and B and S of _elliptical, z^2 - e^2 = z^2 (S^2 - c) / a^2 and

    B / (S^2 - c) = C(S, c) = int_0^1 dt t / ([1 + S t] [1 - c t^2])

    (both sides are sum_ik (-S)^i c^k / (i + 2k + 2)), in which nothing is 0/0 at the foci or on the scale ellipse. Then

    alpha_1 - i alpha_2 = 4 q kappa_s a^2 C / z   (NFW) ,   4 q kappa_h a^2 (C - a^2 C_c) / z   (Hernquist) ,

    and the shear follows with S_z = ([q + 1/q]/2 - S) / z and c_z = -2 a a_z = -(x1 - i x2/q^2); the derivatives of C are the same integral with further powers of t, 1 / (1 + S t) and 1 / (1 - c t^2).

    1 / (1 - c t^2) is peaked at t = 1 for small a, so 1 - t = (a^2/2) (e^s - 1) with Gauss-Legendre nodes in s on [0, ln(1 + 2/a^2)], and 1 - c t^2 = a^2 + c (1-t) (1+t). Measured against 60 digits for axis ratios from 0.01 to _FOCUS_QMAX, 1e-10 to 0.1 from a focus and within 1e-14 to 0.1 of the scale ellipse: 5e-15 (deflection) and 4e-14 (Hessian). The number of nodes that this needs is 16 for axis ratios of 0.1 to 0.6, 32 for 0.03 and up, and 48 for 0.01; at small a, close to the center, it needs more and more.

    - 2026-12-24 - Written - Bovy (UofT)

    """
    xp = get_namespace(z)
    if is_backend_array(q):
        nodes = 48
    else:
        nodes = 16 if 0.1 <= q <= 0.6 else (32 if q >= 0.03 else 48)
    vs, ws = (as_backend_constant(xp, v, z.real) for v in gauss_legendre_01(nodes))
    a2 = z.real**2.0 + (z.imag / q) ** 2.0
    c = 1.0 - a2
    S = (q * z.real + 1.0j * z.imag / q) / z
    smax = xp.log1p(2.0 / a2)
    s = vs * smax[..., None]
    omt = 0.5 * a2[..., None] * xp.expm1(s)
    t = 1.0 - omt
    D = 1.0 / (a2[..., None] + c[..., None] * omt * (2.0 - omt))
    A = 1.0 / (1.0 + S[..., None] * t)
    # The integrand of C
    f = ws * (0.5 * a2 * smax)[..., None] * xp.exp(s) * t * A * D
    t2D = t**2.0 * D
    Cc = xp.sum(f * t2D, axis=-1)
    N = xp.sum(f, axis=-1)
    if hernquist:
        N = N - a2 * Cc
    alpha = 4.0 * q * a2 * N / z
    if not hess:
        return alpha, None, None
    cz = -(z.real - 1.0j * z.imag / q**2.0)
    Sz = (0.5 * (q + 1.0 / q) - S) / z
    tA = t * A
    Nz = Cc * cz - xp.sum(f * tA, axis=-1) * Sz
    _, nfw, hern, _, _ = _arcfunc_all(xp.sqrt(a2))
    if hernquist:
        Nz = (
            Nz
            + cz * Cc
            - a2
            * (
                2.0 * xp.sum(f * t2D * t2D, axis=-1) * cz
                - xp.sum(f * t2D * tA, axis=-1) * Sz
            )
        )
    gamma = 4.0 * q / z * (a2 * Nz - (cz + a2 / z) * N)
    return alpha, gamma, hern if hernquist else 2.0 * nfw


# Coefficients of (1/2) int_0^X y / sinh(y) dy = X sum_k c_k X^(2k), from the
# expansion of y / sinh(y) (Abramowitz & Stegun 1972, eqs. 4.5.65 and 23.2.16),
# c_k = (-1)^k (1 - 2^[1-2k]) zeta(2k) / (pi^[2k] [2k+1]); _isothermal_minus_pole
# has |X| < 1.92, where 34 terms leave 1e-16
_KC = 2.0 * numpy.arange(1, 34)
_CHI_COEFFS = [0.5] + (
    (-1.0) ** (_KC / 2.0)
    * (1.0 - 2.0 ** (1.0 - _KC))
    * special.zeta(_KC)
    / (math.pi**_KC * (_KC + 1.0))
).tolist()


def _isothermal_minus_pole(x1, x2, q):
    """
    Deflection of the elliptical lens with density 1 / m^2 - 1 / (m [m+1]), up to a factor.

    Parameters
    ----------
    x1, x2 : array
        Absolute values of the coordinates along the major and the minor axis, in units of the scale semi-major axis, not both zero.
    q : float or array
        Projected axis ratio.

    Returns
    -------
    array
        W such that alpha_1 - i alpha_2 = 4 q W / S, S = sqrt(1-q^2), for the convergence kappa' = pi / m - 2 F(m), m^2 = x1^2 + x2^2 / q^2 and F as in _arcfunc.

    Notes
    -----
    With z = x1 + i x2, zeta = q x1 + i x2 / q and w = sqrt(1-m^2), the deflection integral of a convergence that is constant on similar ellipses (Bourassa & Kantowski 1975, ApJ 195, 13; Bray 1984, MNRAS 208, 511) gives

    W = -(i pi / 2) ln([zeta + i S m] / z) - pi^2/8 - chi(a) + chi(b) + chi(c) ,  a = (z-S)/(z+S) ,  b, c = (zeta +- S w)/(z+S) ,

    with chi(u) = [Li2(u) - Li2(-u)] / 2 the Legendre chi function (Lewin 1981, Polylogarithms and Associated Functions). The first term is the isothermal lens (Kormann, Schneider & Bartelmann 1994, A&A 284, 285).

    With f(X) = (1/2) int_0^X y / sinh(y) dy and X_u = 2 artanh(u) = -ln([1-u]/[1+u]), the inversion and reflection formulae of chi (Lewin 1981, eqs. 1.67 and 1.68) are

    chi(u) = f(X_u) = pi^2/8 + X_u ln(u) / 2 + f(ln u) = pi^2/4 + i pi ln(u) / 2 - f(X_u - i pi)   (the last for Im u > 0) ,

    and chi(-u) = -chi(u), so that one series is enough when the smallest of these arguments is used. As a = b c, the terms are nearly equal in pairs where W is much smaller than they are (a and c for a nearly round lens, b and c, but for the reflection, at large radii); then ln(a) = ln(b) + ln(c), X_b - X_c = 2 artanh(w) and X_b + X_c = 2 artanh(zeta/z) give their difference without a cancellation, with which f(X+d) - f(X) is computed as d times a divided difference. (Derived for galpy.)

    Measured against mpmath at 3000 positions for q = 0.01 to 1 - 1e-13, 1e-150 to 1e30 scale lengths and next to the axes, the foci, and the scale ellipse: 1.7e-15.

    - 2026-12-25 - Written - Bovy (UofT)

    """
    xp = get_namespace(x1)

    def ln(u):
        return xp.log(xp.abs(u)) + 1.0j * xp.arctan2(u.imag, u.real)

    def ln1p(d):
        # (t rounds to -1 next to a focus of a nearly round lens; not used where
        # 1 + d vanishes)
        t = d.real * (2.0 + d.real) + d.imag**2.0
        small, size = t > -0.5, xp.hypot(1.0 + d.real, d.imag)
        size = xp.where(
            small,
            0.5 * xp.log1p(xp.where(small, t, 0.0)),
            xp.log(xp.where(size > 1e-300, size, 1e-300)),
        )
        return size + 1.0j * xp.arctan2(d.imag, 1.0 + d.real)

    S = _sqrt((1.0 - q) * (1.0 + q))
    z, zeta = x1 + 1.0j * x2, q * x1 + 1.0j * x2 / q
    zmzeta = (1.0 - q) * (x1 - 1.0j * x2 / q)
    m = xp.hypot(x1, x2 / q)
    out = m > 1.0
    mi, mo = xp.where(out, 0.5, m), xp.where(out, m, 2.0)
    # w = wi inside, i wo outside of the scale ellipse; 1 - w
    wi = xp.where(out, 0.0, xp.sqrt((1.0 - mi) * (1.0 + mi)))
    wo = xp.where(out, mo * xp.sqrt((1.0 - 1.0 / mo) * (1.0 + 1.0 / mo)), 0.0)
    w = wi + 1.0j * wo
    omw = m / (1.0 + w) * m
    D = z + S
    # 1 - u and 1 + u for b and c
    omb, opb = (S * omw + zmzeta) / D, (z + zeta + S * (1.0 + w)) / D
    omc, opc = (zmzeta + S * (1.0 + w)) / D, (S * omw + z + zeta) / D
    # X_a, X_b - X_a and X_c - X_a, and ln(b)
    lnm, angle = xp.log(m), 1.0j * xp.arctan(wo)
    Xa = ln(z / S)
    lnz = ln(1.0 + zeta / z)
    dXb = lnz - xp.where(out, lnm - angle, 2.0 * lnm - xp.log1p(wi))
    dXc = xp.where(out, lnz - lnm - angle, ln1p((omw - zmzeta / z) / (1.0 + w)))
    lnb = ln1p(-omb)
    # Whether to pair b with c instead of a with c: beyond the scale ellipse
    # where ln(a) is small or the reflected X_b is the smallest argument of b
    # (|[1-u]/[1+u]| < |u| is |ln u| < |X_u| in effect)
    beyond = xp.abs(z) > S
    ta, tb = S / xp.abs(z), xp.abs(omb / opb)
    absa, absb = xp.abs(z - S) / xp.abs(D), xp.abs(zeta + S * w) / xp.abs(D)
    log_a = beyond & (ta < absa)
    bc = out & (log_a | (absb > 1.0) & (absb * tb > 1.0) & (absb > tb))
    # ln(+-a) or ln(+-c), with the sign for which it is small
    arg = xp.where(
        bc,
        xp.where(beyond, 2.0 * S / D, 2.0 * z / D),
        xp.where(beyond, omc, opc),
    )
    lnac = ln1p(-arg)
    # For the pair (b, c): whether through ln(b), and X_a for a
    log_b = tb * absb < 1.0
    X_a = ~log_a & (absa < xp.where(beyond, ta, 1.0 / ta))
    dX = 2.0j * xp.arctan(1.0 / xp.where(out, wo, 1.0))
    # For the pair (a, c): whether through X_a and X_c, and ln(b) for b
    X_ac = xp.maximum(xp.abs(Xa), xp.abs(Xa + dXc)) < xp.maximum(
        xp.abs(lnac), xp.abs(lnac + lnb)
    )
    ln_b = xp.abs(lnb) < xp.abs(Xa + dXb)
    # f(X + d) - f(X) of the pair, and f of the third
    X = xp.where(
        bc,
        xp.where(log_b, -lnb, Xa + dXb - 1.0j * math.pi),
        xp.where(X_ac, Xa + dXc, lnac),
    )
    d = xp.where(bc, xp.where(log_b, lnac, dX), xp.where(X_ac, -dXc, lnb))
    third = xp.where(bc, xp.where(X_a, Xa, lnac), xp.where(ln_b, lnb, Xa + dXb))
    X2, dX2, third2 = X * X, d * (2.0 * X + d), third * third
    Y2 = X2 + dX2
    val, div, f = _CHI_COEFFS[-1], 0.0, _CHI_COEFFS[-1]
    for coeff in _CHI_COEFFS[-2::-1]:
        div = div * X2 + val
        val = val * Y2 + coeff
        f = f * third2 + coeff
    pair, f = d * val + X * dX2 * div, third * f
    p8 = math.pi**2.0 / 8.0
    W_bc = pair + xp.where(
        log_a,
        0.5 * xp.where(log_b, lnac * dXc - lnb * dX, -lnac * Xa) - f,
        xp.where(X_a, p8 - f, 2.0 * p8 - 0.5 * lnac * Xa + f),
    )
    W_ac = (
        xp.where(
            X_ac,
            xp.where(ln_b, 0.5 * lnb * (Xa + dXb), 0.0),
            0.5 * (lnac * dXc + lnb * xp.where(ln_b, dXb, -Xa)),
        )
        + xp.where(ln_b, f, f - p8)
        - xp.where(X_ac | beyond, pair, -pair)
    )
    # ln(L) with L = (zeta + i S m) / z, for the pair (b, c) ln(L/b)
    imw = xp.where(out, 1.0j / (mo + wo), 0.0)
    lnL = ln1p(
        xp.where(
            bc,
            S * (zeta + 1.0j * S * m + z * imw) / (z * xp.where(bc, zeta + S * w, 1.0)),
            (1.0j * S * m - zmzeta) / z,
        )
    )
    return -0.5j * math.pi * lnL + xp.where(bc, W_bc, W_ac)


def _kappa_isothermal_minus_pole(m):
    # pi / m - 2 F(m) (see _arcfunc), which falls as 2 / m^2; for m > 1 as
    # (2 m arcsin[1/m] - pi / [sqrt(m^2-1) + m]) / (m sqrt[m^2-1]), which does
    # not cancel
    xp = get_namespace(m)
    u = (m - 1.0) * (m + 1.0)
    near = xp.abs(u) < _SERIES_EMAX
    outside = ~near & (m > 1.0)
    ms = xp.where(outside, m, 2.0)
    root = xp.sqrt((ms - 1.0) * (ms + 1.0))
    return xp.where(
        outside,
        (2.0 * ms * xp.arcsin(1.0 / ms) - math.pi / (root + ms)) / (ms * root),
        math.pi / m
        - 2.0
        * xp.where(
            near,
            _series(_ARCFUNC_COEFFS, xp.where(near, u, 0.0), False),
            _arcfunc(xp.where(near | outside, 0.5, m)),
        ),
    )


def _circular_jaffe(pot, x, y, hess):
    # Deflection or Hessian of a component with a Jaffe profile whose
    # projection is circular (see _circular): in terms of x = R / a the
    # projected mass within R is M x^2 kappa'(x) / 2, with kappa' = pi / x -
    # 2 F(x) (see _kappa_isothermal_minus_pole)
    xp = get_namespace(x)
    P, _, _, prefac = _projected_shape(pot)
    norm = 4.0 * math.pi * pot._amp * prefac
    R, width = xp.sqrt(x**2.0 + y**2.0), _sqrt(0.5 * (P[0] + P[2]))
    xi = R / width
    # alpha / R
    aR = 2.0 * norm * pot.a * _kappa_isothermal_minus_pole(xi / pot.a)
    if not hess:
        return [aR * x, aR * y]
    # psi_RR - alpha / R
    diff = 2.0 * (norm * _abel_jaffe(pot, xi, False) - aR)
    cx, sy = x / R, y / R
    return [aR + diff * cx * cx, diff * cx * sy, aR + diff * sy * sy]


def _circular_jaffe_potential(x):
    # Integral of x' kappa'(x') from 0 to x (see _circular_jaffe): the lensing
    # potential of a circular Jaffe lens up to its normalization,
    #   P = pi x - 2 [e F(x) + ln(2/x)] ,  e = x^2-1 ,
    # near x = 1 with the series of F, and elsewhere, with s = sqrt(|e|), as
    #   x > 1:  pi / (s+x) + 2 s arctan(1/s) + 2 ln(x/2)
    #   x < 1:  pi x - 2 (x^2 ln([1+s]/x) / [1+s] - log1p[-x^2 / (2 [1+s])]) ,
    # in which nothing cancels
    xp = get_namespace(x)
    e = (x - 1.0) * (x + 1.0)
    near = xp.abs(e) < _SERIES_EMAX
    outside = ~near & (x > 1.0)
    F = _series(_ARCFUNC_COEFFS, xp.where(near, e, 0.0), False)
    xo, xi = xp.where(outside, x, 2.0), xp.where(near | outside, 0.5, x)
    so = xp.sqrt((xo - 1.0) * (xo + 1.0))
    si = xp.sqrt((1.0 - xi) * (1.0 + xi))
    return xp.where(
        near,
        math.pi * x - 2.0 * (e * F + xp.log(2.0 / xp.where(near, x, 1.0))),
        xp.where(
            outside,
            math.pi / (so + xo)
            + 2.0 * so * xp.arctan(1.0 / so)
            + 2.0 * xp.log(xo / 2.0),
            math.pi * xi
            - 2.0
            * (
                xi**2.0 * xp.log((1.0 + si) / xi) / (1.0 + si)
                - xp.log1p(-(xi**2.0) / (2.0 * (1.0 + si)))
            ),
        ),
    )


def _elliptical_jaffe(pot, x, y, hess, without_nfw=False):
    """
    Deflection or Hessian in closed form of a component with a Jaffe profile whose projection is not circular.

    Parameters
    ----------
    pot : TriaxialJaffePotential
        Component with a Jaffe profile.
    x, y : array
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.
    without_nfw : bool, optional
        If True, return the deflection without its NFW part (see Notes), of which the lensing potential is built (_fast_potential).

    Returns
    -------
    list of array
        [alpha_x, alpha_y] or [psi_xx, psi_xy, psi_yy].

    Notes
    -----
    Not from a paper. With m the elliptical radius and a the scale, the Jaffe density is a sum of three that have closed forms,

    a^2 / (m^2 [m+a]^2) = 1 / m^2 - 1 / (m [m+a]) - a / (m [m+a]^2) ,

    all with the same shape: the last one is the NFW lens (_elliptical), the difference of the first two that of _isothermal_minus_pole, evaluated in the first quadrant and continued by symmetry.

    The densities of the first two are homogeneous of degree -2 in (m, a) and their deflections of degree zero in (x, y, a), and a times the derivative with respect to a of the density of their difference is the NFW density, so that (x d/dx + y d/dy) alpha' = -alpha_NFW for the deflection alpha' of the difference. With the trace 2 kappa' this fixes its Hessian,

    psi'_xx = (y alpha_NFW,y - x alpha_NFW,x + 2 kappa' y^2) / r^2 ,  psi'_xy = -(y alpha_NFW,x + x alpha_NFW,y + 2 kappa' x y) / r^2 .

    The derivative with respect to the axis ratio at fixed (x1, x2) is, in the notation of _isothermal_minus_pole,

    dW/dq = -(alpha_NFW,1 - i alpha_NFW,2 + 2 kappa' [x1 - i x2 / q^2]) / (4 S)

    (from d chi(u) = artanh(u) d ln(u) and the relations between X_a, X_b, and X_c there; checked at 40 digits). These are the derivatives of the deflection that JAX and PyTorch are given.

    Measured against 40-digit quadrature of the deflection integral for axis ratios from 0.2 to 0.9999 and radii from 1e-8 to 1e6 scales: deflection, Hessian, and potential agree to 3e-14 or better.

    - 2026-12-25 - Written - Bovy (UofT)

    """
    xp = get_namespace(x)
    # (amplitude one, for the division below)
    unit = copy.copy(pot)
    unit._amp = 1.0
    z, q, scale, major, rot, _, nan = _principal_frame(unit, x, y)
    amp = pot._amp
    x1, x2 = z.real, z.imag
    kappa = _kappa_isothermal_minus_pole(xp.hypot(x1, x2 / q))
    nfw = _elliptical(unit, x, y, hess, False, both=hess)
    if hess:
        nx, ny, nxx, nxy, nyy = nfw
        xs, ys = xp.where(nan, 1.0, x), xp.where(nan, 1.0, y)
        r2, kappa = xs**2.0 + ys**2.0, 2.0 * scale * kappa
        pxx = (ys * ny - xs * nx + kappa * ys**2.0) / r2
        pxy = -(ys * nx + xs * ny + kappa * xs * ys) / r2
        return [amp * (pxx - nxx), amp * (pxy - nxy), amp * (kappa - pxx - nyy)]
    S = _sqrt((1.0 - q) * (1.0 + q))
    W = _isothermal_minus_pole(*(stop_gradient(v) for v in (xp.abs(x1), xp.abs(x2), q)))
    # alpha_1 - i alpha_2 is odd in x1 and even in x2, and the other way around
    parts = [xp.where(v < 0.0, -part, part) for v, part in ((x1, W.real), (x2, W.imag))]
    if xp is not numpy:
        # The derivatives of these with respect to x1, x2, and q
        safe = [xp.where(nan, 0.0, n) for n in nfw]
        n = (safe[0] + 1.0j * safe[1]) * xp.conj(rot) / (scale * major)
        n1, n2, r2 = n.real, n.imag, x1**2.0 + x2**2.0
        p11 = (x2 * n2 - x1 * n1 + 2.0 * kappa * x2**2.0) / r2
        p12 = -(x2 * n1 + x1 * n2 + 2.0 * kappa * x1 * x2) / r2
        f, g = S / (4.0 * q), 0.25 / S
        parts = [
            with_derivatives(part, (x1, x2, q * xp.ones_like(x1)), partials)
            for part, partials in zip(
                parts,
                (
                    (f * p11, f * p12, -g * (n1 + 2.0 * kappa * x1)),
                    (
                        -f * p12,
                        -f * (2.0 * kappa - p11),
                        g * (n2 + 2.0 * kappa * x2 / q**2.0),
                    ),
                ),
            )
        ]
    alpha = 4.0 * q / S * scale * major * (parts[0] - 1.0j * parts[1]) * rot
    ax, ay = (xp.where(nan, math.nan, v) for v in (alpha.real, alpha.imag))
    if without_nfw:
        return [amp * ax, amp * ay]
    return [amp * (ax - nfw[0]), amp * (ay - nfw[1])]


def _circular_potential(x, hernquist):
    # Integral of _circular_mass(x') / x' dx' from 0 to x: the lensing
    # potential of a circular lens up to its normalization,
    #   NFW:       ln^2(x/2) - arccosh^2(1/x)   for x < 1,
    #              ln^2(x/2) + arccos^2(1/x)    for x > 1
    #     (Golse & Kneib 2002, A&A 390, 821, eq. 9; the form for x < 1 is
    #     also eq. 9 of Meneghetti, Bartelmann & Moscardini 2003, MNRAS 340,
    #     105; its derivative is 2 [ln(x/2) + F] / x),
    #   Hernquist: ln(x/2) + F
    #     (derivative x [1-F] / [x^2-1], by parts with dF/dx),
    # which is half of the projected mass of the NFW profile. In terms of
    # F(x) (see _arcfunc) and e = x^2-1 both branches of the NFW form are
    #   ln^2(x/2) + e F^2 ,
    # which is smooth through x = 1 with the series of F in e there. For
    # x < 1 away from the series it is written with s = sqrt(1-x^2) as the
    # product
    #   ln([1+s]/2) ln(x^2 / [2 (1+s)]) ,
    # which does not cancel for x -> 0
    xp = get_namespace(x)
    if hernquist:
        return 0.5 * _circular_mass(x, False)
    e = (x - 1.0) * (x + 1.0)
    near = xp.abs(e) < _SERIES_EMAX
    F = xp.where(
        near,
        _series(_ARCFUNC_COEFFS, xp.where(near, e, 0.0), False),
        _arcfunc(xp.where(near, 2.0, x)),
    )
    inside = (x < 1.0) & ~near
    xi = xp.where(inside, x, 0.5)
    s = xp.sqrt((1.0 - xi) * (1.0 + xi))
    return xp.where(
        inside,
        xp.log1p(-(xi**2.0) / (2.0 * (1.0 + s))) * xp.log(xi**2.0 / (2.0 * (1.0 + s))),
        xp.log(x / 2.0) ** 2.0 + e * F**2.0,
    )


# Coefficients B_2k / (2k+1)!, k = 1, 2, ..., of the series of the dilogarithm
# in u = -ln(1-z) (B_n: Bernoulli numbers; the first are 1/36, -1/3600,
# 1/211680); with |u| < 1.27 where the series is used, the terms fall by a
# factor of at least 24 each, so that 14 terms leave less than 1e-19
_DILOG_COEFFS = numpy.array(
    [
        0.027777777777777776,
        -0.0002777777777777778,
        4.72411186696901e-06,
        -9.185773074661964e-08,
        1.8978869988971e-09,
        -4.0647616451442256e-11,
        8.921691020456452e-13,
        -1.9939295860721074e-14,
        4.518980029619918e-16,
        -1.0356517612181247e-17,
        2.395218621026187e-19,
        -5.581785874325009e-21,
        1.3091507554183213e-22,
        -3.0874198024267403e-24,
    ]
)


def _clog(z):
    # ln(z) of a complex z, also where |z|^2 underflows
    xp = get_namespace(z)
    return xp.log(xp.abs(z)) + 1.0j * xp.arctan2(z.imag, z.real)


def _clog1p(d):
    # ln(1 + d) of a complex d, accurate for small |d|
    xp = get_namespace(d)
    return 0.5 * xp.log1p(
        d.real * (2.0 + d.real) + d.imag * d.imag
    ) + 1.0j * xp.arctan2(d.imag, 1.0 + d.real)


def _dilog(z):
    """
    Dilogarithm Li2(z) = -int_0^z ln(1-t) dt / t of a complex argument.

    Parameters
    ----------
    z : complex array
        Argument.

    Returns
    -------
    complex array
        Li2(z), with a relative error of a few times 1e-16.

    Notes
    -----
    The argument is brought into |z| <= 1, Re z <= 1/2 with the inversion and reflection formulae (Lewin 1981, Polylogarithms and Associated Functions, eqs. 1.7 and 1.11; Abramowitz & Stegun 1972, 27.7.3 and 27.7.4),

    Li2(z) = -pi^2/6 - ln^2(-z)/2 - Li2(1/z) ,  Li2(z) = pi^2/6 - ln(z) ln(1-z) - Li2(1-z) ,

    and there summed as the series in u = -ln(1-z) with Bernoulli-number coefficients, Li2(z) = sum_{n>=0} B_n u^(n+1) / (n+1)! ('t Hooft & Veltman 1979, Nucl. Phys. B 153, 365, appendix A), in which |u| < 1.27. On the branch cut from 1 to infinity the sign of the zero imaginary part decides the side.

    - 2026-12-27 - Written - Bovy (UofT)

    """
    xp = get_namespace(z)
    one = 1.0 + 0.0 * z
    big = xp.abs(z) > 1.0
    zb = xp.where(big, z, one)
    w = xp.where(big, 1.0 / zb, z)
    refl = w.real > 0.5
    v = xp.where(refl, 1.0 - w, w)
    u = -_clog1p(-v)
    u2 = u * u
    tail = 0.0 * u
    for c in _DILOG_COEFFS[::-1].tolist():
        tail = (tail + c) * u2
    out = u * (1.0 - 0.25 * u + tail)
    # reflection: ln(w) = -u and ln(1-w) = ln(v); the product is 0 at w = 1
    zero = v == 0.0
    cross = xp.where(zero, 0.0 * u, u * _clog(xp.where(zero, one, v)))
    out = xp.where(refl, math.pi**2.0 / 6.0 + cross - out, out)
    logm = _clog(-zb)
    return xp.where(big, -(math.pi**2.0) / 6.0 - 0.5 * logm * logm - out, out)


# B_2k / (2k+1)! again, for the larger |u| < 2 pi of _dilog_step
_KD = numpy.arange(1.0, 61.0)
_DILOG_STEP_COEFFS = (
    -2.0
    * (-1.0) ** _KD
    * special.zeta(2.0 * _KD)
    / (2.0 * _KD + 1.0)
    / (2.0 * math.pi) ** (2.0 * _KD)
)


def _dilog_step(z, d):
    # Li2(z) - Li2(z + d) without cancellation for small d: the difference of
    # the series of _dilog at u and u + du, where du = -ln(1 - d / [1-z]),
    # times du. 60 terms leave 1e-15 for |ln(1-z)|, |ln(1-z-d)| < 4.6, the
    # largest in _nfw_potential_bracket for q >= 0.01
    du = _clog1p(-d / (1.0 - z))
    u0 = -_clog1p(-z)
    u1 = u0 - du
    s0, s1 = u0 * u0, u1 * u1
    value, slope = 0.0 * u0, 0.0 * u0
    for c in _DILOG_STEP_COEFFS[::-1].tolist():
        slope = slope * s1 + value
        value = value * s0 + c
    return du * (1.0 + s0 * value + (u0 + u1) * (u1 * (value + s1 * slope) - 0.25))


# Number of nodes of the short step of _nfw_potential_dq, the |Y| below which
# a short step is used there and in _nfw_potential_bracket, and the
# coefficients of -d (ln[1-t] / t) / dt
_NFW_POTENTIAL_NODES = 12
_NFW_POTENTIAL_SMALL = 0.1
_NFW_POTENTIAL_STEP_COEFFS = numpy.arange(1.0, 29.0) / numpy.arange(2.0, 30.0)


def _nfw_potential_parts(x1, x2, q):
    # m, z / m, u0, z / (zeta + z), and zeta / z of _elliptical_nfw_potential
    # (the ratios from positions of order one)
    xp = get_namespace(x1)
    m = xp.hypot(x1, x2 / q)
    z = x1 / m + 1.0j * (x2 / m)
    d = (1.0 + q) * (z.real + 1.0j * z.imag / q)
    u0 = -(1.0 - q) * (z.real - 1.0j * z.imag / q) / d
    return m, z, u0, z / d, (q * z.real + 1.0j * z.imag / q) / z


def _nfw_potential_bracket(x1, x2, q):
    # Re{pi^2/6 + Li2(u0) - Li2(u0 + Y) - Li2(1 - Y)} of
    # _elliptical_nfw_potential, for x1, x2 >= 0
    xp = get_namespace(x1)
    m, _, u0, zd, r = _nfw_potential_parts(x1, x2, q)
    w = xp.sqrt((1.0 - m) * (1.0 + m) + 0.0j)
    Y = m * (m / (1.0 + w)) * zd
    small = xp.abs(Y) < _NFW_POTENTIAL_SMALL

    rest = (r + w) * zd  # 1 - Y without the cancellation
    pi26 = math.pi**2.0 / 6.0
    if xp is numpy:
        small = numpy.asarray(small)
        out = numpy.empty(numpy.shape(Y))
        u, v = u0[small], Y[small]
        out[small] = (_dilog_step(u, v) + _dilog(v) + _clog(v) * _clog1p(-v)).real
        u, v = u0[~small], Y[~small]
        out[~small] = (pi26 + _dilog(u) - _dilog(u + v) - _dilog(rest[~small])).real
        return out
    # (one dilogarithm for both: jax.jit evaluates both at every position)
    v = xp.where(small, Y, 0.05 + 0.0 * Y)
    last = _dilog(xp.where(small, v, rest))
    return xp.where(
        small,
        (_dilog_step(u0, v) + last + _clog(v) * _clog1p(-v)).real,
        (pi26 + _dilog(u0) - _dilog(u0 + Y) - last).real,
    )


def _nfw_potential_dq(x1, x2, q, n1, n2):
    # Derivative of _nfw_potential_bracket with respect to q at fixed x1, x2,
    # from the deflection (n1, n2) (see _elliptical_nfw_potential)
    xp = get_namespace(x1)
    m, z, u0, zd, r = _nfw_potential_parts(x1, x2, q)
    w2 = (1.0 - m) * (1.0 + m)
    ws = xp.sqrt(xp.where(m < 0.9, w2, 0.5))
    Y = m * (m / (1.0 + ws)) * zd
    small = (m < 0.9) & (xp.abs(Y) < _NFW_POTENTIAL_SMALL)

    def near():
        nodes, weights = (
            as_backend_constant(xp, v, x1)
            for v in gauss_legendre_01(_NFW_POTENTIAL_NODES)
        )
        Ys = xp.where(small, Y, 0.05 + 0.0 * Y)
        t = u0[..., None] + Ys[..., None] * nodes
        series = xp.abs(t) < 0.25
        ts = xp.where(series, 0.5 + 0.0 * t, t)
        slope = xp.where(
            series,
            _series(_NFW_POTENTIAL_STEP_COEFFS, xp.where(series, t, 0.0 * t), False),
            (1.0 / (1.0 - ts) + _clog1p(-ts) / ts) / ts,
        )
        step = xp.sum(weights * slope, axis=-1) * 2.0 / (1.0 + r)
        end = u0 + Ys
        zero = end == 0.0
        end = xp.where(zero, 1.0 + 0.0 * end, end)
        end = xp.where(zero, -1.0 + 0.0 * end, _clog1p(-(u0 + Ys)) / end)
        return -Ys / (1.0 + r) * (step + end - _clog(Ys) / (1.0 - Ys))

    def far():
        zn = m * z * (n1 - 1.0j * n2)
        rho = 0.5 * (r - 1.0)
        return (
            0.5 * zn / q * ((r + w2) / m**2.0)
            - 2.0 * _arcfunc_all(m)[0]
            + _clog1p(rho) / rho
        ) / (1.0 + r)

    slope = xp.where(small, near(), far())
    rq = (z.real - 1.0j * z.imag / q**2.0) / z
    return (slope * rq).real - m * (z.real * n1 + z.imag * n2) * z.imag**2.0 / (
        2.0 * q**4.0
    )


def _elliptical_nfw_potential(pot, x, y):
    """
    Lensing potential in closed form of a component with an NFW profile whose projection is not circular.

    Parameters
    ----------
    pot : TriaxialNFWPotential
        Component with an NFW profile and a projection that is not circular.
    x, y : array
        Lens-plane positions.

    Returns
    -------
    array
        Lensing potential, zero at the center.

    Notes
    -----
    Not from a paper. In the frame of the major axis, with positions in units of the semi-major axis of the projected scale ellipse, folded to the first quadrant (the potential is even in both coordinates), and with z = x1 + i x2, zeta = q x1 + i x2 / q, m^2 = x1^2 + x2^2 / q^2 and w = sqrt(1 - m^2), the potential of the lens with convergence 2 kappa_s (1 - F[m]) / (m^2 - 1) is

    psi = 2 q kappa_s Re{ pi^2/6 + Li2(u0) - Li2(u0 + Y) - Li2(1 - Y) } ,  u0 = (zeta - z) / (zeta + z) ,  Y = (1 - w) z / (zeta + z) ,

    with the principal dilogarithm; it is even in w, so that the sign of the root outside m = 1 is immaterial, and regular at the foci (where u0 + Y = 0).

    Derivation: the potential is the sum over homoeoids of semi-major axis t, each of which contributes Re ln([z + sqrt(z^2 - S^2 t^2)] / [t (1 + q)]) inside its ellipse and nothing outside (S^2 = 1 - q^2; Bourassa & Kantowski 1975, ApJ 195, 13, for the complex formulation), so that with the projected mass M(t) = 2 [ln(t/2) + F(t)] of the circular profile, after an integration by parts, psi = 4 q Re int_0^m [ln(t/2) + F(t)] z dt / (t sqrt[z^2 - S^2 t^2]). The variable (1 - sqrt[1 - t^2]) / (1 + sqrt[1 - S^2 t^2 / z^2]) makes both roots rational and turns every term into a logarithm times the differential of a logarithm, which integrates to dilogarithms; the five-term relation and the reflection formula reduce them to the three above. For q -> 1 this becomes 2 kappa_s ln([1-w]/2) ln([1+w]/2), the circular form (_circular_potential).

    As written the terms cancel towards the center (Y -> 0). For |Y| < 0.1 the equivalent

    pi^2/6 - Li2(1 - Y) = Li2(Y) + ln(Y) ln(1 - Y) ,  Li2(u0) - Li2(u0 + Y) = int_0^Y ln(1 - u0 - t) / (u0 + t) dt

    is used, with the short integral, which is a difference of two dilogarithms, from the series in u = -ln(1-z) of _dilog: the difference of its powers of u at the two ends is a multiple of the difference of u, which is a logarithm of a number near one.

    Checks: the formula agrees with the one-dimensional integral over the projected mass (see _potential_integral) evaluated at 50 digits, to the precision of that reference, for axis ratios 0.3 to 0.95 and radii from 1e-3 to 1e3 scale radii, including the foci and the ellipse m = 1. This implementation agrees with the formula in arbitrary precision (raised towards the center) to 3e-15 for axis ratios from 0.3 to 1 - 1e-12 and to 1.2e-14 for an axis ratio of 0.05 (4e-13 for 0.01), at radii from 1e-150 to 1e30 scale radii, and with _potential_integral to its accuracy (1e-13) for rotated and inclined shapes (tests: test_elliptical_nfw_potential_closed_form).

    The derivatives of the sum of dilogarithms G that JAX and PyTorch are given are the deflection alpha of _elliptical in x1 and x2 and, at fixed (x1, x2), with r = zeta / z and for the deflection in units of kappa_s,

    dG/dq = Re{G_r dr/dq} - (x.alpha) x2^2 / (2 q^4 m^2) ,  G_r = {z (alpha_1 - i alpha_2) (r + w^2) / (2 q m^2) - 2 F(m) + 2 ln([1+r]/2) / (r-1)} / (1+r) ,

    in which the root w only enters as w^2; for |Y| < 0.1, where the terms of G_r cancel, it is obtained from the short integral instead (both checked at 40 digits).

    - 2026-12-27 - Written - Bovy (UofT)

    """
    xp = get_namespace(x)
    z, q, scale, major, rot, _, nan = _principal_frame(pot, x, y)
    center = (z.real == 0.0) & (z.imag == 0.0)
    unused = center | nan
    z = xp.where(unused, 1.0 + 0.0 * z, z)
    sign1, sign2 = (xp.where(v < 0.0, -1.0, 1.0) for v in (z.real, z.imag))
    x1, x2 = sign1 * z.real, sign2 * z.imag
    psi = computed_once(
        _nfw_potential_bracket(*(stop_gradient(v) for v in (x1, x2, q)))
    )
    if xp is not numpy:
        unit = copy.copy(pot)
        unit._amp = 1.0
        nx, ny = (
            v / (scale / pot._amp * major)
            for v in _elliptical(
                unit,
                xp.where(unused, major * rot.real, x),
                xp.where(unused, major * rot.imag, y),
                False,
                False,
            )
        )
        n = (nx + 1.0j * ny) * xp.conj(rot)
        n1, n2 = sign1 * n.real, sign2 * n.imag
        psi = with_derivatives(
            psi,
            (x1, x2, q * xp.ones_like(x1)),
            (0.5 * n1 / q, 0.5 * n2 / q, _nfw_potential_dq(x1, x2, q, n1, n2)),
        )
    psi = 2.0 * q * scale * major**2.0 * xp.where(center, 0.0, psi)
    return xp.where(nan, math.nan, psi)


def _potential_integral(pot, x, y, nu):
    # (Used for a nearly round shape of backend arrays only, see
    # _closed_or_integrated, and as a check in the tests)
    # Lensing potential of a component with an NFW or Hernquist profile as
    # the integral over u of M(<xi[u]) / u (see _fast_potential), and the
    # integral of the absolute value of its integrand
    xp = get_namespace(x)
    P, detP, _, prefac = _projected_shape(pot)
    us, wu, _, _, xiu, _ = _u_integrand_geometry(P, detP, x, y, nu)
    integrand = (
        4.0
        * math.pi
        * pot._amp
        * prefac
        * pot.a**3.0
        * wu
        / us
        * _circular_mass(
            xiu / pot.a, issubclass(_kind(pot), TriaxialHernquistPotential)
        )
    )
    return xp.sum(integrand, axis=-1), xp.sum(xp.abs(integrand), axis=-1)


def _fast_potential(pot, x, y, nu=None):
    """
    Lensing potential of a component that has it in closed form, up to a constant.

    Parameters
    ----------
    pot : EllipsoidalPotential or _SphericalProfile
        Component in the form that _as_ellipsoidal returns.
    x, y : array
        Lens-plane positions.
    nu : int, optional
        Number of nodes of the one-dimensional integral (default: 64).

    Returns
    -------
    array or None
        Potential of which the deflection of this module is the gradient, with an arbitrary zero point (differences are what is defined); None if the component does not have it in closed form (power-law, NFW, Hernquist, and Jaffe profiles do, at any orientation).

    Notes
    -----
    Power law (PowerTriaxialPotential and PowerSphericalPotential, 1 < alpha < 3): the deflection is homogeneous of degree 2 - alpha in the position, so the potential is (x alpha_x + y alpha_y) / (3 - alpha) (Euler's theorem; Tessore & Metcalf 2015, A&A 580, A79, eq. 15, for the elliptical power law). Circular NFW and Hernquist: the integral of the deflection 4 M(<R) / R over R, see _circular_potential. Hernquist otherwise: half of x.alpha of the NFW lens with the same scale and shape, of which the density is -1/2 times the derivative with respect to the scale (see _elliptical). Circular Jaffe: see _circular_jaffe_potential; otherwise x.alpha of the lens without its NFW part (see _elliptical_jaffe). NFW otherwise: see _elliptical_nfw_potential. ``nu`` is only used for a nearly round shape of backend arrays: in the integral over u for the deflection (see deflection), the position only enters through B^-1 r kappa(xi) with xi^2 = u r^T B^-1 r, which is the gradient of M(xi) / u with M(xi) the integral of kappa(xi') xi' dxi' from 0 to xi; the potential is therefore the same integral over u of M(xi) / u, zero at the center, with the projected mass M of the circular profile (see _circular_mass).

    - 2026-12-23 - Written - Bovy (UofT)

    """
    kind = _kind(pot)
    if issubclass(kind, PowerTriaxialPotential):
        ax, ay = _power_law(pot, x, y, False)
        return (x * ax + y * ay) / (3.0 - pot.alpha)
    jaffe = issubclass(kind, TriaxialJaffePotential)
    if not (
        jaffe or issubclass(kind, (TriaxialNFWPotential, TriaxialHernquistPotential))
    ):
        return None
    P, detP, _, prefac = _projected_shape(pot)
    xp = get_namespace(x)
    if jaffe and _is_round(P):
        mean = 0.5 * (P[0] + P[2])
        return (
            8.0
            * math.pi
            * pot._amp
            * prefac
            * mean
            * pot.a**3.0
            * _circular_jaffe_potential(xp.sqrt((x**2.0 + y**2.0) / mean) / pot.a)
        )
    hernquist = issubclass(kind, TriaxialHernquistPotential)
    if not _is_circular(P):
        nu = _DEFAULT_NU if nu is None else nu
        if hernquist or jaffe:
            # Hernquist: x.alpha / 2 of the NFW lens with the same amplitude,
            # scale, and shape, of which this is the derivative with respect
            # to the scale. Jaffe: rho = rho' - a d rho' / d a, with rho' the
            # density without the NFW part (see _elliptical_jaffe), whose
            # potential is homogeneous of degree one in (x, y, a): x.alpha'
            center = (x == 0.0) & (y == 0.0)
            xs = xp.where(center, 1.0, x)
            ax, ay = _elliptical_or_integrated(
                pot, xs, y, nu, None, False, None if jaffe else False, jaffe
            )
            psi = xs * ax + y * ay
            return xp.where(center, 0.0, psi if jaffe else 0.5 * psi)
        return _closed_or_integrated(
            pot,
            x,
            y,
            lambda x, y: (_elliptical_nfw_potential(pot, x, y),),
            lambda x, y: _potential_integral(pot, x, y, nu)[:1],
        )[0]
    return (
        8.0
        * math.pi
        * pot._amp
        * prefac
        * P[0]
        * pot.a**3.0
        * _circular_potential(xp.sqrt((x**2.0 + y**2.0) / P[0]) / pot.a, hernquist)
    )


def _has_values(out):
    # False under a jax or torch trace, where there is nothing to check
    return has_concrete_truth_value(get_namespace(out).sum(out))


def _warn_if_not_converged(full, norm, halves, fewer="halving the number of nodes"):
    """
    Warn when results computed with half the nodes of one of the quadratures differ from the full results.

    Parameters
    ----------
    full : list of numpy.ndarray
        Results with all nodes.
    norm : list of numpy.ndarray
        Integrals of the absolute value of the integrands, to which the differences are compared.
    halves : dict
        For the name of each node-count argument ("n", "nu"), the results with half as many of those nodes.

    Returns
    -------
    None

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    # Relative to the largest component: one that is zero by symmetry would
    # otherwise be compared to round-off
    norm = numpy.amax(numpy.array([as_numpy(stop_gradient(v)) for v in norm]), axis=0)
    for name, half in halves.items():
        nbad, maxdiff = 0, 0.0
        for f, h in zip(full, half):
            f, h = as_numpy(stop_gradient(f)), as_numpy(stop_gradient(h))
            diff = numpy.fabs(f - h) / numpy.where(norm > 0.0, norm, 1.0)
            nbad = max(nbad, numpy.sum(diff > _HALF_RULE_TOL))
            maxdiff = max(maxdiff, numpy.amax(diff, initial=0.0))
        if nbad > 0:
            which = (
                "line-of-sight integral of the density (n)"
                if name == "n"
                else "one-dimensional integral over the surface density (nu)"
            )
            warnings.warn(
                f"galpy.lensing.ellipsoidal: the {which} is not converged at {nbad} of {norm.size} positions: {fewer} changes the result by up to {maxdiff:.1e} (relative to the integral of the absolute value of the integrand; tolerance {_HALF_RULE_TOL:.0e}). The error of the result is smaller than this when the quadrature is converging, but of the same order when it is not; increase {name}",
                galpyWarning,
            )


def _deflection_and_hessian(pot, x, y, nu, n, hess, hernquist=None):
    # The deflection, or the Hessian when hess is True, and the integrals of
    # the absolute value of the integrands over u; for the Hernquist or the
    # NFW profile with the parameters of pot when hernquist is True or False
    abel = (
        functools.partial(_abel, n=n)
        if hernquist is None
        else functools.partial(_abel_nfw_hernquist, hernquist=hernquist)
    )
    xp = get_namespace(x)
    P, detP, _, prefac = _projected_shape(pot)
    us, wu, Brx, Bry, xiu, Binv = _u_integrand_geometry(P, detP, x, y, nu)
    norm = 4.0 * numpy.pi * pot._amp * prefac
    kappa = norm * abel(pot, xiu, deriv=False)
    if not hess:
        integrands = [wu * kappa * Brx, wu * kappa * Bry]
    else:
        # d kappa(xi[u]) / d r_j = kappa'(xi) u (B^-1 r)_j / xi
        dkappa = norm * abel(pot, xiu, deriv=True) * us / xiu
        integrands = [
            wu * (dkappa * Brx * Brx + kappa * Binv[0]),
            wu * (dkappa * Brx * Bry + kappa * Binv[1]),
            wu * (dkappa * Bry * Bry + kappa * Binv[2]),
        ]
    return (
        [xp.sum(integrand, axis=-1) for integrand in integrands],
        [xp.sum(xp.abs(integrand), axis=-1) for integrand in integrands],
    )


# Largest number of elements of the (components x nodes, positions) arrays
# of the Gaussian kernel; positions are processed in blocks of this size
# over the number of rows
_GAUSSIAN_BLOCK = 2**20


def _sqrt(value):
    # Of a Python or backend scalar
    return (
        get_namespace(value).sqrt(value)
        if is_backend_array(value)
        else math.sqrt(value)
    )


def _gaussian_rows(pots, nu, ref):
    """
    The quantities of the Gaussian kernel that depend on the component and the node, but not on the position.

    Parameters
    ----------
    pots : list of TriaxialGaussianPotential
        Gaussian components.
    nu : int
        Number of nodes of the integral over u.
    ref : array
        Array with the namespace and device of the output.

    Returns
    -------
    tuple of array
        (expo, W, absW, f, i00, i01, i11): expo has shape (M, 3) and the others (M,), with M = len(pots) x nu rows. The integrand of row k at (x,y) is W_k exp(-expo_k . [x^2, x y, y^2]) times B_k^-1 r for the deflection, with B_k^-1 = [[i00, i01], [i01, i11]]; f = 2 u / (2 sigma^2) is the factor of the derivative of the exponential; absW is W for the absolute value of the amplitude.

    Notes
    -----
    This is the integrand of the header of this file for kappa(xi) = norm sqrt(2 pi) sigma exp(-xi^2 / [2 sigma^2]), for which xi(u)^2 = u r^T B^-1 r is a quadratic form in the position.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    xp = get_namespace(ref)
    us, ws = (as_backend_constant(xp, v, ref) for v in _u_rule(nu))
    rows = []
    for pot in pots:
        P, detP, _, prefac = _projected_shape(pot)
        s = _sqrt(detP)
        B00 = us * P[0] + s * (1.0 - us)
        B11 = us * P[2] + s * (1.0 - us)
        B01 = us * P[1]
        detB = B00 * B11 - B01**2.0
        i00, i01, i11 = B11 / detB, -B01 / detB, B00 / detB
        # weight of the node times kappa at xi = 0 without the amplitude
        w = (
            ws
            * detP
            / xp.sqrt(detB)
            * 4.0
            * numpy.pi
            * prefac
            * _sqrt(numpy.pi * pot._twosigma2)
        )
        f = 2.0 * us / pot._twosigma2
        rows.append(
            (
                xp.stack((0.5 * f * i00, f * i01, 0.5 * f * i11), axis=-1),
                pot._amp * w,
                abs(pot._amp) * w,
                f,
                i00,
                i01,
                i11,
            )
        )
    return tuple(xp.concatenate([row[ii] for row in rows]) for ii in range(7))


def _gaussian_kernel(pots, x, y, nu, hess, near=None):
    """
    The deflection or the Hessian of a sum of Gaussian components, for all components and nodes at once.

    Parameters
    ----------
    pots : list of TriaxialGaussianPotential
        Gaussian components.
    x, y : array
        Lens-plane positions.
    nu : int
        Number of nodes of the integral over u.
    hess : bool
        If True, return the Hessian instead of the deflection.
    near : array, optional
        Array of shape (components, positions) that is one for the pairs to include and zero for those to leave out (default: all pairs).

    Returns
    -------
    tuple
        (list of the components of the deflection or of the Hessian, norm for the convergence check).

    Notes
    -----
    With E the (rows, positions) array of exp(-expo . [x^2, x y, y^2]) (see _gaussian_rows), every output is a polynomial in x and y whose coefficients are products of a (rows,) weight vector with E, so that the sums over components and nodes are matrix products.

    The norm of the convergence check is not the integral of the absolute value of the integrand, which is not such a product. For the deflection it is the length of the deflection computed with the absolute values of the amplitudes: every row then contributes a vector with r . (B^-1 r) > 0, so rows cannot cancel along r. For the Hessian it is the sum, with the absolute values of the amplitudes, of the traces of its two terms, B^-1 and f (B^-1 r)(B^-1 r)^T, which are each positive semi-definite but of opposite sign. The length is divided by sqrt(2) and the sum of traces by 2: the largest component of a vector in the plane is at least its length over sqrt(2) and the largest entry of a positive semi-definite 2x2 matrix at least half its trace, so that the norm is comparable to that of the other profiles, the largest component of the integral of the absolute value of the integrand; for the Hessian it can still be larger than that, by up to 2.8 in the cases tried, because of the cancellation between the two terms.

    Accuracy of the default number of nodes (128), measured against 2048 nodes for axis ratios 0.9 to 0.02 and inclinations 0.3 to 1.5: out to 1000 sigma the deflection is good to 4e-12 for axis ratios of 0.5 or more and to 1e-10 for all, and the Hessian to 3e-11 and 8e-9; at 1e4 sigma the deflection is good to 1e-8 (4e-7 for flat, nearly edge-on Gaussians) and the Hessian to 7e-7 (7e-6). Farther out the convergence check warns and nu must be increased.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    xp = get_namespace(x)
    expo, W, absW, f, i00, i01, i11 = _gaussian_rows(pots, nu, x)
    if not hess:
        weights = xp.stack(
            (W * i00, W * i01, W * i11, absW * i00, absW * i01, absW * i11)
        )
    else:
        weights = xp.stack(
            (
                # constant, x^2, x y, and y^2 coefficients of H_xx, H_xy, H_yy
                W * i00,
                W * i01,
                W * i11,
                -W * f * i00**2.0,
                -W * f * i00 * i01,
                -W * f * i01**2.0,
                -2.0 * W * f * i00 * i01,
                -W * f * (i00 * i11 + i01**2.0),
                -2.0 * W * f * i01 * i11,
                -W * f * i01**2.0,
                -W * f * i01 * i11,
                -W * f * i11**2.0,
                # norm: tr(B^-1) + f |B^-1 r|^2
                absW * (i00 + i11),
                absW * f * (i00**2.0 + i01**2.0),
                2.0 * absW * f * i01 * (i00 + i11),
                absW * f * (i01**2.0 + i11**2.0),
            )
        )
    shape = x.shape
    x, y = xp.reshape(x, (-1,)), xp.reshape(y, (-1,))
    block = max(_GAUSSIAN_BLOCK // expo.shape[0], 1)
    parts = []
    for start in range(0, x.shape[0], block):
        xb, yb = x[start : start + block], y[start : start + block]
        E = xp.exp(-(expo @ xp.stack((xb**2.0, xb * yb, yb**2.0))))
        if near is not None:
            # each component's mask for all of its nodes
            nearb = near[:, start : start + block]
            E = E * xp.reshape(
                xp.broadcast_to(
                    nearb[:, None, :], (nearb.shape[0], nu, nearb.shape[1])
                ),
                E.shape,
            )
        parts.append(weights @ E)
    A = xp.concatenate(parts, axis=-1) if len(parts) > 0 else weights[:, :1] * x
    if not hess:
        out = [x * A[0] + y * A[1], x * A[1] + y * A[2]]
        norm = xp.sqrt(
            0.5 * ((x * A[3] + y * A[4]) ** 2.0 + (x * A[4] + y * A[5]) ** 2.0)
        )
    else:
        x2, xy, y2 = x**2.0, x * y, y**2.0
        out = [
            A[ii] + x2 * A[3 + ii] + xy * A[6 + ii] + y2 * A[9 + ii] for ii in range(3)
        ]
        norm = 0.5 * (A[12] + x2 * A[13] + xy * A[14] + y2 * A[15])
    return [xp.reshape(o, shape) for o in out], xp.reshape(norm, shape)


# Far field of Gaussian components: used beyond this many projected
# major-axis widths, with this many terms of the series (see
# _gaussian_far_field for the measurements behind the choice)
_GAUSSIAN_FAR = 10.0
_GAUSSIAN_FAR_TERMS = 20


def _gaussian_far_field(pots, x, y, hess):
    """
    The deflection or the Hessian of Gaussian components at the positions far outside them, from the multipole series.

    Parameters
    ----------
    pots : list of TriaxialGaussianPotential
        Gaussian components.
    x, y : array
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.

    Returns
    -------
    tuple
        (list of the components of the deflection or of the Hessian summed over the components that each position is far from, norm of that sum for the convergence check, array of shape (components, positions) that is one for the pairs that are not far and zero for those that are).

    Notes
    -----
    With z = x + i y, the deflection of a surface density Sigma is alpha_x - i alpha_y = 4 int d^2w Sigma(w) / (z - w) (the field 4 M / z of a point mass, summed), which outside the mass is the multipole series 4 sum_n mu_n / z^(n+1) with mu_n = int d^2w Sigma(w) w^n. For an elliptical Gaussian with covariance sigma^2 P, w = x + i y is a linear combination of Gaussian variables, so by Wick's theorem mu_n = M (n-1)!! D^(n/2) for even n and zero for odd n, with D = <w^2> = sigma^2 (P_xx - P_yy + 2 i P_xy):

        alpha_x - i alpha_y = (4 M / z) sum_k (2k-1)!! (D / z^2)^k ,

    and the derivative with respect to z gives the Hessian, (psi_xx - psi_yy)/2 - i psi_xy = -(4 M / z^2) sum_k (2k+1)!! (D / z^2)^k, with psi_xx + psi_yy = 0 because the surface density at the position is neglected. These moments are those of a line of rms sqrt(D) along the major axis: the series is the large-argument expansion of the closed form in terms of the complex error function (e.g., Shajib 2019, MNRAS, 488, 1387), and it is asymptotic: because a Gaussian has no edge, the terms decrease until k ~ |z|^2 / (2 |D|) and grow afterwards, and what is left out is of order exp(-R^2 / [2 sigma_major^2]). Derived for this module; no code was consulted.

    The series is used where R is at least _GAUSSIAN_FAR = 10 times the projected major-axis width, with terms up to k = _GAUSSIAN_FAR_TERMS = 20 (there the terms still decrease, the last being below 2e-17, and exp(-50) is left out). Measured against the integral over u with 1024 nodes for projected axis ratios 0.81 to 0.066: 1e-14 for the deflection and the Hessian at 10, 12, 16 and 24 widths; at 8 widths 2e-13 and 5e-12, at 6 widths 3e-8 and 1e-6, and more terms make it worse there, so the radius and the number of terms have to be changed together.

    The series is evaluated in real arithmetic by Horner's rule, for all (component, position) pairs; for the pairs that are not far, a position on the unit circle and D = 0 are substituted before the evaluation, so that every intermediate value is finite.

    - 2026-12-22 - Written - Bovy (UofT)

    """
    shape = x.shape
    xp = get_namespace(x)
    x, y = xp.reshape(x, (-1,)), xp.reshape(y, (-1,))
    mass, Dre, Dim, far2 = [], [], [], []
    for pot in pots:
        P = _projected_shape(pot)[0]
        mass.append(
            pot._amp * (numpy.pi * pot._twosigma2) ** 1.5 * _sqrt(pot._b2 * pot._c2)
        )
        Dre.append(0.5 * pot._twosigma2 * (P[0] - P[2]))
        Dim.append(pot._twosigma2 * P[1])
        # largest eigenvalue of sigma^2 P: the square of the major-axis width
        # (only compared with, so without derivatives)
        P00, P01, P11, twosigma2 = map(stop_gradient, (*P, pot._twosigma2))
        far2.append(
            _GAUSSIAN_FAR**2.0
            * 0.5
            * twosigma2
            * (0.5 * (P00 + P11) + _sqrt(0.25 * (P00 - P11) ** 2.0 + P01**2.0))
        )
    mass, Dre, Dim, far2 = (
        xp.stack([as_backend_constant(xp, v, x) for v in a])[:, None]
        for a in (mass, Dre, Dim, far2)
    )
    # (2k-1)!!, times 2k+1 for the Hessian
    coeffs = [1.0]
    for k in range(1, _GAUSSIAN_FAR_TERMS + 1):
        coeffs.append(coeffs[-1] * (2.0 * k - 1.0))
    if hess:
        coeffs = [c * (2.0 * k + 1.0) for k, c in enumerate(coeffs)]
    outs = [[] for _ in range(4 if hess else 3)]
    nears = []
    block = max(_GAUSSIAN_BLOCK // (8 * len(pots)), 1)
    for start in range(0, x.shape[0], block):
        xb, yb = x[start : start + block], y[start : start + block]
        far = (xb**2.0 + yb**2.0) >= far2
        xf, yf = xp.where(far, xb, 1.0), xp.where(far, yb, 0.0)
        r2 = xf**2.0 + yf**2.0
        # 1/z and t = D / z^2, zero for the pairs that are not far
        zinv_re, zinv_im = xf / r2, -yf / r2
        zinv2_re, zinv2_im = zinv_re**2.0 - zinv_im**2.0, 2.0 * zinv_re * zinv_im
        D_re, D_im = xp.where(far, Dre, 0.0), xp.where(far, Dim, 0.0)
        t_re, t_im = (
            D_re * zinv2_re - D_im * zinv2_im,
            D_re * zinv2_im + D_im * zinv2_re,
        )
        S_re, S_im = coeffs[-1] + 0.0 * t_re, 0.0 * t_re
        for c in coeffs[-2::-1]:
            S_re, S_im = S_re * t_re - S_im * t_im + c, S_re * t_im + S_im * t_re
        fmass = xp.where(far, mass, 0.0)
        if not hess:
            # alpha_x - i alpha_y = 4 M S / z
            a_re, a_im = (
                4.0 * (S_re * zinv_re - S_im * zinv_im),
                4.0 * (S_re * zinv_im + S_im * zinv_re),
            )
            outs[0].append(xp.sum(fmass * a_re, axis=0))
            outs[1].append(-xp.sum(fmass * a_im, axis=0))
            outs[2].append(
                xp.sqrt(
                    0.5
                    * (
                        xp.sum(xp.abs(fmass) * a_re, axis=0) ** 2.0
                        + xp.sum(xp.abs(fmass) * a_im, axis=0) ** 2.0
                    )
                )
            )
        else:
            # (psi_xx - psi_yy)/2 - i psi_xy = -4 M S / z^2
            d_re, d_im = (
                -4.0 * (S_re * zinv2_re - S_im * zinv2_im),
                -4.0 * (S_re * zinv2_im + S_im * zinv2_re),
            )
            outs[0].append(xp.sum(fmass * d_re, axis=0))
            outs[1].append(-xp.sum(fmass * d_im, axis=0))
            outs[2].append(-xp.sum(fmass * d_re, axis=0))
            outs[3].append(xp.sum(xp.abs(fmass) * 4.0 / r2, axis=0))
        # (zeros_like for the precision of the input: torch gives two Python
        # floats its default dtype)
        nears.append(xp.where(far, xp.zeros_like(r2), 1.0))
    if len(nears) == 0:
        zero = xp.reshape(x, shape)  # empty
        return [zero for _ in outs[:-1]], zero, mass * x
    outs = [xp.reshape(xp.concatenate(o), shape) for o in outs]
    return outs[:-1], outs[-1], xp.concatenate(nears, axis=-1)


# Closed form of Gaussian components (see _gaussian_closed_form): used for a
# projected axis ratio q with 1-q^2 of at least _GAUSSIAN_CLOSED_MIN (its
# error is about 2e-13 / [1-q^2]); rounder ones go through the integral over
# u, except those round to _GAUSSIAN_ROUND, which have the closed form of a
# circular Gaussian. The form with the Dawson function is used where the
# larger of the two imaginary parts is below _GAUSSIAN_DAWSON_YMAX
_GAUSSIAN_CLOSED_MIN = 1e-2
_GAUSSIAN_ROUND = 1e-13
_GAUSSIAN_DAWSON_YMAX = 0.5


def _gaussian_shape(P):
    # Mean and half-difference of the eigenvalues of the projected shape
    # matrix (the squared major and minor widths are sigma^2 times their
    # sum and difference) and q^2, the square of the projected axis ratio
    mean = 0.5 * (P[0] + P[2])
    diff = _sqrt(0.25 * (P[0] - P[2]) ** 2.0 + P[1] ** 2.0)
    return mean, diff, (mean - diff) / (mean + diff)


def _gaussian_varsigma(Z, Zp, E):
    # See _gaussian_closed_form
    xp = get_namespace(Z)
    low = Zp.imag < _GAUSSIAN_DAWSON_YMAX

    def dawson(Z, Zp, E):
        return (
            2.0
            / math.sqrt(math.pi)
            * (_bspecial.dawsn_strip(Z) - E * _bspecial.dawsn_strip(Zp))
        )

    def faddeeva(Z, Zp, E):
        return -1.0j * (_bspecial.wofz_upper(Z) - E * _bspecial.wofz_upper(Zp))

    if xp is numpy:
        out = numpy.empty(Z.shape, dtype=complex)
        for func, sel in ((dawson, low), (faddeeva, ~low)):
            out[sel] = func(Z[sel], Zp[sel], E[sel])
        return out
    # Safe arguments for each of the two where the other one is used
    one = 1.0 + 0.0 * Z
    return xp.where(
        low,
        dawson(xp.where(low, Z, one), xp.where(low, Zp, one), E),
        faddeeva(xp.where(low, 1.0j * one, Z), xp.where(low, 1.0j * one, Zp), E),
    )


def _gaussian_closed_form(pots, x, y, hess):
    """
    Deflection or Hessian of a sum of Gaussian components in closed form.

    Parameters
    ----------
    pots : list of TriaxialGaussianPotential
        Gaussian components, with 1-q^2 of at least _GAUSSIAN_CLOSED_MIN for the axis ratio q of their projection.
    x, y : array
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.

    Returns
    -------
    list of array
        [alpha_x, alpha_y] or [psi_xx, psi_xy, psi_yy].

    Notes
    -----
    In the frame of its principal axes the projection is kappa = kappa_0 exp(-[q^2 x^2 + y^2] / [2 s^2]) with s the width along the minor axis and q the axis ratio, for which Shajib (2019; MNRAS 488, 1387) gives, with z = x + i y,

    alpha_x - i alpha_y = kappa_0 s sqrt(2 pi / [1-q^2]) varsigma(z; q)    (eq. 4.11),

    varsigma = -i [w(Z) - E w(Z')] ,  Z = q z / (s sqrt[2 (1-q^2)]) ,  Z' = q Re Z + i Im Z / q ,  E = exp(-[q^2 x^2 + y^2] / [2 s^2])

    (eqs. 4.12 and 4.14 written with the Faddeeva function w), and for the shear gamma_1 - i gamma_2

    -([1+q^2] kappa - 2 q kappa_0 + sqrt(2 pi) q^2 kappa_0 z varsigma / [s sqrt(1-q^2)]) / (1-q^2)    (eq. 4.13).

    Three things are done differently from the expressions as printed:

    - w grows exponentially in the lower half plane, so varsigma is evaluated at |y| and conjugated for y < 0.
    - With w(z) = exp(-z^2) + 2i D(z) / sqrt(pi), D the Dawson function, the exponentials of the two terms are equal, E exp(-Z'^2) = exp(-Z^2), and drop out: varsigma = 2 [D(Z) - E D(Z')] / sqrt(pi). In the form with w they cancel numerically instead: near the major axis the component of the deflection along the minor axis loses up to all but three digits, and the whole deflection loses digits in proportion to s / r at small radii. The form with D has neither problem, but D grows as exp([Im Z]^2), so it is used for Im Z' < _GAUSSIAN_DAWSON_YMAX and the form with w elsewhere.
    - The terms of the shear cancel as 1/|z|^2 far out (to 1e-11 at 10 to 30 widths, 1e-9 to 5e-7 out to 1000), so the Hessian uses the far-field series beyond _GAUSSIAN_FAR major-axis widths, as the integral over u does. The deflection does not cancel and agrees with the series to 1e-14 from 11 to 1e8 widths, so it uses the closed form everywhere.

    Measured against a 60-digit evaluation: deflection 6e-14 to 7e-13 and Hessian 3e-13 to 1e-12 for q = 0.01 to 0.95, 6e-12 and 2e-12 for q = 0.994, from 1e-8 to 1e5 widths including the neighborhoods of both axes. The error grows as about 2e-13 / (1-q^2) (1e-9 at q = 0.9999), hence _GAUSSIAN_CLOSED_MIN.

    - 2026-12-24 - Written - Bovy (UofT)

    """
    xp = get_namespace(x)
    shape = x.shape
    x, y = xp.reshape(x, (-1,)), xp.reshape(y, (-1,))
    if hess:
        far, _, near = _gaussian_far_field(pots, x, y, hess)
    rows = []
    for pot in pots:
        P, _, _, prefac = _projected_shape(pot)
        mean, diff, q2 = _gaussian_shape(P)
        rows.append(
            (
                4.0 * math.pi * pot._amp * prefac * _sqrt(math.pi * pot._twosigma2),
                0.5 * pot._twosigma2 * (mean - diff),
                q2,
                # cosine and sine of twice the position angle
                0.5 * (P[0] - P[2]) / diff,
                P[1] / diff,
            )
        )
    kappa0, s2, q2, cos2, sin2 = (
        xp.stack([as_backend_constant(xp, v, x) for v in col])[:, None]
        for col in zip(*rows)
    )
    q, e2 = xp.sqrt(q2), 1.0 - q2
    rot2 = cos2 + 1.0j * sin2
    # (either root: the lens is symmetric under a rotation by 180 degrees)
    rot = xp.sqrt(rot2)
    scale = q / xp.sqrt(2.0 * s2 * e2)
    block = max(_GAUSSIAN_BLOCK // (8 * len(pots)), 1)
    parts = []
    for start in range(0, x.shape[0], block):
        z = (x[start : start + block] + 1j * y[start : start + block]) * xp.conj(rot)
        below = z.imag < 0.0
        xr, ya = z.real, xp.where(below, -z.imag, z.imag)
        Z = scale * (xr + 1j * ya)
        Zp = scale * (q * xr + 1j * ya / q)
        E = xp.exp(-(q2 * xr**2.0 + ya**2.0) / (2.0 * s2))
        vs = _gaussian_varsigma(Z, Zp, E)
        # varsigma at the position itself rather than at |y|
        vs = xp.where(below, xp.conj(vs), vs)
        if not hess:
            alpha = kappa0 * xp.sqrt(2.0 * math.pi * s2 / e2) * xp.conj(vs) * rot
            out = xp.stack((alpha.real, alpha.imag))
        else:
            kappa = kappa0 * E
            gamma = (
                -xp.conj(
                    (1.0 + q2) * kappa
                    - 2.0 * q * kappa0
                    + 2.0 * math.sqrt(math.pi) * q * kappa0 * scale * z * vs
                )
                / e2
                * rot2
            )
            out = near[:, start : start + block] * xp.stack(
                (kappa + gamma.real, gamma.imag, kappa - gamma.real)
            )
        parts.append(xp.sum(out, axis=1))
    if len(parts) == 0:  # no positions
        return [xp.reshape(x, shape) for _ in range(3 if hess else 2)]
    out = xp.concatenate(parts, axis=-1)
    if hess:
        out = [o + f for o, f in zip(out, far)]
    return [xp.reshape(o, shape) for o in out]


def _round_gaussian(pot, x, y, hess):
    # Deflection or Hessian of a Gaussian component with a round projection:
    # alpha = kappa_0 (1 - exp[-t]) / t (x, y) with t = R^2 / (2 s^2); the
    # Hessian far out from the series, as in _gaussian_closed_form
    xp = get_namespace(x)
    P, _, _, prefac = _projected_shape(pot)
    kappa0 = 4.0 * math.pi * pot._amp * prefac * _sqrt(math.pi * pot._twosigma2)
    R2 = x**2.0 + y**2.0
    t = R2 / (pot._twosigma2 * P[0])
    g = -kappa0 * xp.expm1(-t) / t
    if not hess:
        return [g * x, g * y]
    dg = (kappa0 * xp.exp(-t) - g) / R2
    far, _, near = _gaussian_far_field([pot], x, y, hess)
    near = xp.reshape(near, x.shape)
    return [
        f + near * o
        for f, o in zip(
            far, (g + 2.0 * x**2.0 * dg, 2.0 * x * y * dg, g + 2.0 * y**2.0 * dg)
        )
    ]


def _checked_gaussians(pots, x, y, nu, hess):
    # The closed forms for the components that have one, the far-field series
    # and the integral over u for the others
    xp = get_namespace(x)
    total = [xp.zeros_like(x) for _ in range(3 if hess else 2)]

    def add(new):
        return [t + n for t, n in zip(total, new)]

    closed, traced, rest = [], [], []
    for pot in pots:
        P = _projected_shape(pot)[0]
        e2 = 1.0 - _gaussian_shape([stop_gradient(p) for p in P])[2]
        if not has_concrete_truth_value(e2 > 0.0):
            traced.append((pot, e2))
        elif e2 >= _GAUSSIAN_CLOSED_MIN:
            closed.append(pot)
        elif e2 < _GAUSSIAN_ROUND and not any(map(is_backend_array, P)):
            # (not for a shape that consists of backend arrays, for the
            # derivatives with respect to it)
            total = add(_round_gaussian(pot, x, y, hess))
        else:
            rest.append(pot)
    if len(closed) > 0:
        total = add(_gaussian_closed_form(closed, x, y, hess))
    if len(traced) > 0:
        # The closed form if all of these are flat enough for it
        pots = [pot for pot, _ in traced]
        flat = xp.all(xp.stack([e2 >= _GAUSSIAN_CLOSED_MIN for _, e2 in traced]))
        total = add(
            lazy_cond(
                xp,
                flat,
                lambda: tuple(_gaussian_closed_form(pots, x, y, hess)),
                lambda: tuple(_integrated_gaussians(pots, x, y, nu, hess)),
            )
        )
    if len(rest) > 0:
        total = add(_integrated_gaussians(rest, x, y, nu, hess))
    return total


def _integrated_gaussians(pots, x, y, nu, hess):
    # The series far outside each component, the integral over u for the
    # other (component, position) pairs
    far, farnorm, near = _gaussian_far_field(pots, x, y, hess)
    out, norm = _gaussian_kernel(pots, x, y, nu, hess, near=near)
    if _has_values(out[0]):
        # Three quarters of the nodes rather than half: half of the default is
        # too few for flat, nearly edge-on Gaussians where the default itself
        # is accurate
        fewer, _ = _gaussian_kernel(pots, x, y, (3 * nu) // 4, hess, near=near)
        _warn_if_not_converged(
            out,
            [norm + farnorm],
            {"nu": fewer},
            fewer="using three quarters of the nodes",
        )
    return [o + f for o, f in zip(out, far)]


def _checked_sum(xp, pots, x, y, nu, n, hess):
    # All Gaussian components in one call of the Gaussian kernel (a single
    # Gaussian is a batch of one), every other component by itself; grouped
    # by class only
    gaussians = [pot for pot in pots if type(pot) is TriaxialGaussianPotential]
    others = [pot for pot in pots if type(pot) is not TriaxialGaussianPotential]
    out = [xp.zeros_like(x) for _ in range(3 if hess else 2)]
    if len(gaussians) > 0:
        out = [
            o + g
            for o, g in zip(
                out,
                _checked_gaussians(
                    gaussians, x, y, _DEFAULT_NU_GAUSSIAN if nu is None else nu, hess
                ),
            )
        ]
    for pot in others:
        out = [
            o + c
            for o, c in zip(
                out, _checked(pot, x, y, _DEFAULT_NU if nu is None else nu, n, hess)
            )
        ]
    return out


# Smallest 1-q^2 for the projected axis ratio q for which the closed forms of
# _elliptical are used when the shape consists of backend arrays: rounder ones
# go through the integral over u, for the derivatives with respect to it
_ELLIPTICAL_MIN = 1.0 - _FOCUS_QMAX**2.0


def _checked(pot, x, y, nu, n, hess):
    kind = _kind(pot)
    if issubclass(kind, PowerTriaxialPotential):
        # Closed form: nothing to check
        return _power_law(pot, x, y, hess)
    out = _circular(pot, x, y, hess)
    if out is not None:
        # Closed form as well
        return out
    if issubclass(kind, (TriaxialNFWPotential, TriaxialHernquistPotential)):
        hernquist = issubclass(kind, TriaxialHernquistPotential)
        return _elliptical_or_integrated(pot, x, y, nu, n, hess, hernquist)
    if issubclass(kind, TriaxialJaffePotential):
        if _is_round(_projected_shape(pot)[0]):
            return _circular_jaffe(pot, x, y, hess)
        return _elliptical_or_integrated(pot, x, y, nu, n, hess, None)
    return _integrated(pot, x, y, nu, n, hess)


# Range of radii, in units of the scale radius, over which the closed forms of
# the elliptical NFW, Hernquist and Jaffe lenses are returned: outside it they
# form powers of the position that under- or overflow, which gives nan in most
# places but wrong values in some; the results are nan there
_CLOSED_FORM_RMIN = 1e-150
_CLOSED_FORM_RMAX = 1e30


def _closed_or_integrated(pot, x, y, closed, integrated):
    # closed(x, y), except for a nearly round shape of backend arrays, for
    # which integrated(x, y) is used; nan outside the range of the closed
    # forms, inside of which both functions are evaluated
    xp = get_namespace(x)
    r = xp.hypot(x, y) / pot.a
    # (the limits themselves are inside, also when r rounds to just beyond one)
    bad = (r != 0.0) & (
        (r < _CLOSED_FORM_RMIN * (1.0 - 1e-12))
        | (r > _CLOSED_FORM_RMAX * (1.0 + 1e-12))
    )
    replace = xp is not numpy or numpy.any(bad)
    if replace:
        x, y = xp.where(bad, pot.a, x), xp.where(bad, 0.0, y)
    P = _projected_shape(pot)[0]
    if any(map(is_backend_array, P)):
        e2 = 1.0 - _gaussian_shape([stop_gradient(p) for p in P])[2]
        out = lazy_cond(
            xp,
            e2 >= _ELLIPTICAL_MIN,
            lambda: closed(x, y),
            lambda: integrated(x, y),
            recompute=True,
        )
    else:
        out = closed(x, y)
    return [xp.where(bad, math.nan, o) if replace else o for o in out]


def _elliptical_or_integrated(pot, x, y, nu, n, hess, hernquist, without_nfw=False):
    # Deflection or Hessian, see _closed_or_integrated; hernquist is None for
    # a Jaffe profile (without_nfw: see _elliptical_jaffe)
    def closed(x, y):
        if hernquist is None:
            return tuple(_elliptical_jaffe(pot, x, y, hess, without_nfw))
        return tuple(_elliptical(pot, x, y, hess, hernquist))

    def integrated(x, y):
        out = tuple(_integrated(pot, x, y, nu, n, hess, hernquist))
        if without_nfw:
            nfw = _integrated(pot, x, y, nu, n, hess, False)
            out = tuple(o + p for o, p in zip(out, nfw))
        return out

    return _closed_or_integrated(pot, x, y, closed, integrated)


def _integrated(pot, x, y, nu, n, hess, hernquist=None):
    out, norm = _deflection_and_hessian(pot, x, y, nu, n, hess, hernquist)
    if not _has_values(out[0]):
        return out
    halves = {"nu": _deflection_and_hessian(pot, x, y, nu // 2, n, hess, hernquist)[0]}
    if _kind(pot) not in _CLOSED_FORM_PROFILES:
        # Otherwise there is no line-of-sight quadrature to check
        halves["n"] = _deflection_and_hessian(pot, x, y, nu, n // 2, hess)[0]
    _warn_if_not_converged(out, norm, halves)
    return out


def _deflection(
    pot, x, y, nu=None, n=_DEFAULT_NLOS, rmin=_DEFAULT_RMIN, ro=None, vo=None
):
    r"""
    Deflection by an ellipsoidal potential in internal units, from a one-dimensional integral over its projected surface density.

    Parameters
    ----------
    pot : EllipsoidalPotential
        A single potential with a density that is constant on similar ellipsoids (e.g., TriaxialNFWPotential), at any orientation (``zvec`` and ``pa``).
    x, y : float, array, or Quantity
        Lens-plane position(s), lengths in the lens plane, in internal units or as Quantities with units of length (can be arrays that broadcast against each other).
    nu : int, optional
        Number of Gauss-Legendre nodes of the one-dimensional integral over the surface density (default: 64; 128 for Gaussian components).
    n : int, optional
        Number of quadrature nodes of each of the two pieces of the line-of-sight integral of the density (default: 64); a ``galpyWarning`` is issued when the result changes by more than 1e-6 when halving the number of nodes, the change is measured relative to the largest component of the result, so a much smaller component (e.g., a small off-diagonal second derivative) can have a larger relative error without a warning. See the header of ``galpy/lensing/ellipsoidal.py`` for the cases in which the defaults are not sufficient.
    rmin : float or Quantity, optional
        The position exactly at the center, x = y = 0, is evaluated at (rmin, 0) instead (default: 1e-8), so that the result there is finite for a singular model (for which the direction of the deflection at the center is then arbitrary); every other position is used as given, however close to the center.
    ro : float or Quantity, optional
        Distance scale for translation into internal units (default: that of the potential).
    vo : float or Quantity, optional
        Velocity scale for translation into internal units (default: that of the potential).

    Returns
    -------
    tuple of float or numpy.ndarray
        (alpha_x, alpha_y) in internal units, in the convention of ``galpy.lensing.deflection`` (twice the line-of-sight integral of the transverse gradient of the potential), with which it agrees.

    Notes
    -----
    Output in physical units. When ro and vo are set for the potential (or given as keywords), the output is in physical units, km^2/s^2, as a float or as a Quantity when galpy's astropy-units setting is on, as for galpy's potentials; ``use_physical=False`` gives internal units.

    Implements the one-dimensional integral for the deflection of a surface density on similar ellipses of Schramm (1990) and Keeton (2001; arXiv:astro-ph/0102341, eqs. 6-8), written for a general projected shape matrix; see the header of ``galpy/lensing/ellipsoidal.py``.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    pots = pot if isinstance(pot, list) else [pot]
    for component in pots:
        _check_ellipsoidal(component)
    x, y, rmin = _parse_lengths(pots[0], x, y, rmin, ro=ro, vo=vo)
    xp, x, y, scalar = _parse_xy(pots[0], x, y)
    x, y = _clamp(xp, x, y, rmin)
    ax, ay = _checked_sum(xp, pots, x, y, nu, n, False)
    return (ax[()], ay[()]) if scalar else (ax, ay)


def _hessian(pot, x, y, nu=None, n=_DEFAULT_NLOS, rmin=_DEFAULT_RMIN, ro=None, vo=None):
    r"""
    Hessian of the lensing potential of an ellipsoidal potential in internal units, from one-dimensional integrals over its projected surface density.

    Parameters
    ----------
    pot : EllipsoidalPotential
        A single potential with a density that is constant on similar ellipsoids (e.g., TriaxialNFWPotential), at any orientation (``zvec`` and ``pa``).
    x, y : float, array, or Quantity
        Lens-plane position(s), lengths in the lens plane, in internal units or as Quantities with units of length (can be arrays that broadcast against each other).
    nu : int, optional
        Number of Gauss-Legendre nodes of the one-dimensional integral over the surface density (default: 64; 128 for Gaussian components).
    n : int, optional
        Number of quadrature nodes of each of the two pieces of the line-of-sight integral of the density (default: 64); a ``galpyWarning`` is issued when the result changes by more than 1e-6 when halving the number of nodes, the change is measured relative to the largest component of the result, so a much smaller component (e.g., a small off-diagonal second derivative) can have a larger relative error without a warning. See the header of ``galpy/lensing/ellipsoidal.py`` for the cases in which the defaults are not sufficient.
    rmin : float or Quantity, optional
        The position exactly at the center, x = y = 0, is evaluated at (rmin, 0) instead (default: 1e-8), so that the result there is finite for a singular model (for which the direction of the deflection at the center is then arbitrary); every other position is used as given, however close to the center.
    ro : float or Quantity, optional
        Distance scale for translation into internal units (default: that of the potential).
    vo : float or Quantity, optional
        Velocity scale for translation into internal units (default: that of the potential).

    Returns
    -------
    tuple of float or numpy.ndarray
        (psi_xx, psi_xy, psi_yy) in internal units, in the convention of ``galpy.lensing.hessian``, with which it agrees.

    Notes
    -----
    Output in physical units. When ro and vo are set for the potential (or given as keywords), the output is in physical units, km/s/Myr (a velocity squared per length), as a float or as a Quantity when galpy's astropy-units setting is on, as for galpy's potentials; ``use_physical=False`` gives internal units.

    The derivative with respect to position of the deflection integral of ``galpy.lensing.ellipsoidal.deflection``, taken under the integral sign (equivalent to the K integrals of Keeton 2001; arXiv:astro-ph/0102341, eqs. 9-11, for an axis-aligned ellipse); it uses the derivative of the density with respect to m.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    pots = pot if isinstance(pot, list) else [pot]
    for component in pots:
        _check_ellipsoidal(component)
    x, y, rmin = _parse_lengths(pots[0], x, y, rmin, ro=ro, vo=vo)
    xp, x, y, scalar = _parse_xy(pots[0], x, y)
    x, y = _clamp(xp, x, y, rmin)
    pxx, pxy, pyy = _checked_sum(xp, pots, x, y, nu, n, True)
    return (pxx[()], pxy[()], pyy[()]) if scalar else (pxx, pxy, pyy)


#
# Public functions: the above with galpy's handling of physical output
#
surface_density = _physical_output("surfacedensity", name="surface_density")(
    _surface_density
)
deflection = _physical_output("velocity2", "velocity2", name="deflection")(_deflection)
hessian = _physical_output("force", "force", "force", name="hessian")(_hessian)

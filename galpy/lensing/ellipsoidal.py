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
#   The defaults are NOT sufficient in the following case, which issues
#   the warning described below:
#
#     * positions far outside a truncated profile:
#       TriaxialGaussianPotential with sigma=1 at R = 300: 1e-7.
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
#   it is not.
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
import functools
import warnings

import numpy
from scipy import special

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
    if type(pot) is PowerSphericalPotential and 1.0 < pot.alpha < 3.0:
        # rho = amp (3 - alpha) / (4 pi) r^-alpha
        return _SphericalProfile(
            pot,
            PowerTriaxialPotential,
            pot._amp * (3.0 - pot.alpha) / (4.0 * numpy.pi),
            alpha=pot.alpha,
        )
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
        pot.alpha <= 1.0 or pot.alpha >= 3.0
    ):
        # The closed forms continue analytically to alpha <= 1, where the
        # line-of-sight integral does not exist, and to alpha >= 3, where
        # the mass within any radius does not
        raise ValueError(
            f"galpy.lensing.ellipsoidal: the projected mass of PowerTriaxialPotential diverges for alpha <= 1 and its central mass for alpha >= 3 (alpha = {pot.alpha}): the surface density, deflection, and Hessian do not exist"
        )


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
        (P, prefactor): the 2x2 matrix P such that the surface density is a function of xi^2 = r^T P^-1 r and the factor sqrt(det C / det P).

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    C = numpy.diag([1.0, pot._b2, pot._c2])
    if not pot._aligned:
        # x' = rot x, so A = rot^T diag(1,1/b^2,1/c^2) rot and C = A^-1
        C = numpy.dot(pot._rot.T, numpy.dot(C, pot._rot))
    P = C[:2, :2]
    return P, numpy.sqrt(numpy.linalg.det(C) / numpy.linalg.det(P))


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


def _dilog(z):
    """Dilogarithm Li2(z) = -int_0^z ln(1-t) dt / t of a complex argument

    Parameters
    ----------
    z : complex or numpy.ndarray
        Argument; real input is treated as complex with a zero imaginary
        part.

    Returns
    -------
    complex or numpy.ndarray
        Li2(z), with a relative error of a few times 1e-16 for any finite z
        (checked from |z| = 1e-300 to 1e300).

    Notes
    -----
    The argument is brought into |z| <= 1, Re z <= 1/2 with the inversion
    and reflection formulae (Lewin 1981, Polylogarithms and Associated
    Functions, eqs. 1.7 and 1.11; Abramowitz & Stegun 1972, 27.7.3 and
    27.7.4),

        Li2(z) = -pi^2/6 - ln^2(-z)/2 - Li2(1/z) ,
        Li2(z) = pi^2/6 - ln(z) ln(1-z) - Li2(1-z) ,

    and there summed as the series in u = -ln(1-z) with Bernoulli-number
    coefficients, Li2(z) = sum_{n>=0} B_n u^(n+1) / (n+1)! ('t Hooft &
    Veltman 1979, Nucl. Phys. B 153, 365, appendix A), in which |u| < 1.27.
    Li2 has a branch cut along the real axis from 1 to infinity; there the
    sign of the zero imaginary part of z decides the side, as for
    numpy.log (so a real input x > 1 gives the limit from above, with
    imaginary part +pi ln x). No scipy equivalent is used: scipy.special.spence
    is five times slower for complex arguments, and the same expressions
    carry over to backends without a dilogarithm.
    """
    z = numpy.asarray(z, dtype=complex)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        big = numpy.abs(z) > 1.0
        w = numpy.where(big, 1.0 / z, z)
        refl = w.real > 0.5
        v = numpy.where(refl, 1.0 - w, w)
        # u = -ln(1-v) from the real log1p, which keeps small |v| exact
        u = -(
            0.5 * numpy.log1p(v.real * (v.real - 2.0) + v.imag * v.imag)
            + 1j * numpy.arctan2(-v.imag, 1.0 - v.real)
        )
        u2 = u * u
        tail = numpy.zeros_like(u)
        for c in _DILOG_COEFFS[::-1]:
            tail = (tail + c) * u2
        out = u * (1.0 - 0.25 * u + tail)
        # reflection: ln(w) = -u and ln(1-w) = ln(v); the product is 0 at w = 1
        cross = numpy.where(v == 0.0, 0.0, u * numpy.log(v))
        out = numpy.where(refl, numpy.pi**2 / 6.0 + cross - out, out)
        logm = numpy.log(-z)
        out = numpy.where(big, -(numpy.pi**2) / 6.0 - 0.5 * logm * logm - out, out)
    return out[()]


# Number of terms of the series in e = x^2-1 and where it is used
_SERIES_TERMS = 30
_SERIES_EMAX = 0.25


def _arcfunc(x):
    # F(x) = arccos(1/x) / sqrt(x^2-1) for x > 1 and its continuation
    # arccosh(1/x) / sqrt(1-x^2) for x < 1, written as arctan(s)/s and as
    # log([1+s]/x)/s with s = sqrt(|x-1| [x+1]) so that they are accurate for
    # x -> 0 and x -> infinity, with inputs that are safe in both branches;
    # not to be used near x = 1
    s = numpy.sqrt(numpy.fabs(x - 1.0) * (x + 1.0))
    s = numpy.where(s > 0.0, s, 1.0)
    return numpy.where(
        x > 1.0,
        numpy.arctan(s) / s,
        numpy.log((1.0 + s) / x) / s,
    )


def _series(coeffs, e, deriv):
    # sum_k coeffs[k] e^k or its derivative with respect to e (Horner). The
    # callers set e to zero where the series is not used, which is most
    # positions: the sum is only computed where e is not zero (elsewhere it
    # is coeffs[0], as Horner gives exactly)
    if deriv:
        coeffs = coeffs[1:] * numpy.arange(1, len(coeffs))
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
    # dS/dxi = dS/de 2 xi / a^2 with dF/de = (1/x^2 - F) / (2e)
    x = xi / pot.a
    e = (x - 1.0) * (x + 1.0)
    near = numpy.fabs(e) < _SERIES_EMAX
    # Safe inputs for the closed form where the series is used
    xs = numpy.where(near, 2.0, x)
    es = numpy.where(near, 3.0, e)
    F = _arcfunc(xs)
    if not deriv:
        if hernquist:
            closed = ((3.0 + es) * F - 3.0) / es**2.0
        else:
            closed = 2.0 * (1.0 - F) / es
    else:
        dF = (1.0 / xs**2.0 - F) / (2.0 * es)
        if hernquist:
            closed = (F + (3.0 + es) * dF) / es**2.0 - 2.0 * (
                (3.0 + es) * F - 3.0
            ) / es**3.0
        else:
            closed = 2.0 * (-dF / es - (1.0 - F) / es**2.0)
    coeffs = _HERNQUIST_COEFFS if hernquist else 2.0 * _NFW_COEFFS
    out = pot.a * numpy.where(
        near, _series(coeffs, numpy.where(near, e, 0.0), deriv), closed
    )
    return out * 2.0 * xi / pot.a**2.0 if deriv else out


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
    x = xi / pot.a
    e = (x - 1.0) * (x + 1.0)
    near = numpy.fabs(e) < _SERIES_EMAX
    far = x >= _JAFFE_FAR_XMIN
    outer = (e >= _SERIES_EMAX) & ~far
    # Inner form, with safe inputs where it is not used
    xi_ = numpy.where(near | outer | far, 0.5, x)
    ei_ = (xi_ - 1.0) * (xi_ + 1.0)
    F = _arcfunc(xi_)
    G = (1.0 - F) / ei_
    if deriv:
        dF = (1.0 / xi_**2.0 - F) / (2.0 * ei_)
        dG = -dF / ei_ - G / ei_
        inner = -numpy.pi / x**2.0 - 4.0 * xi_ * (dF + dG)
    else:
        inner = numpy.pi / x - 2.0 * F - 2.0 * G
    # Series
    es = numpy.where(near, e, 0.0)
    if deriv:
        series = -numpy.pi / x**2.0 - 4.0 * x * (
            _series(_ARCFUNC_COEFFS, es, True) + _series(_NFW_COEFFS, es, True)
        )
    else:
        series = (
            numpy.pi / x
            - 2.0 * _series(_ARCFUNC_COEFFS, es, False)
            - 2.0 * _series(_NFW_COEFFS, es, False)
        )
    # Outer form
    xo = numpy.where(outer, x, 2.0)
    s = numpy.sqrt((xo - 1.0) * (xo + 1.0))
    Fouter = numpy.arctan(s) / s
    A = s * numpy.arctan(1.0 / s) - 1.0
    D = xo * s * (s + xo)
    if deriv:
        dD = s**2.0 + 2.0 * xo**2.0 + 2.0 * xo * s + xo**3.0 / s
        dA = numpy.arctan(1.0 / s) - s / xo**2.0
        dFouter = (1.0 / xo**2.0 - Fouter) / s
        mid = numpy.pi * dD / D**2.0 + xo / s * (
            2.0 * dA / s**2.0
            - 4.0 * A / s**3.0
            + 2.0 * dFouter / s**2.0
            - 4.0 * Fouter / s**3.0
        )
    else:
        mid = -numpy.pi / D + 2.0 * A / s**2.0 + 2.0 * Fouter / s**2.0
    # Expansion in 1/x
    invx = 1.0 / numpy.where(far, x, _JAFFE_FAR_XMIN)
    if deriv:
        # d/dx x^-(3+k) = -(3+k) x^-(4+k)
        asym = -(invx**4.0) * _series(_JAFFE_FAR_COEFFS * (_KF + 3.0), invx, False)
    else:
        asym = invx**3.0 * _series(_JAFFE_FAR_COEFFS, invx, False)
    out = numpy.where(
        near, series, numpy.where(far, asym, numpy.where(outer, mid, inner))
    )
    # dS/dxi = dS/dx / a
    return out if deriv else pot.a * out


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
        norm = (
            numpy.sqrt(numpy.pi)
            * special.gamma(0.5 * (pot.alpha - 1.0))
            / special.gamma(0.5 * pot.alpha)
        )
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
        out = numpy.sqrt(numpy.pi * pot._twosigma2) * numpy.exp(
            -(xi**2.0) / pot._twosigma2
        )
        return -2.0 * xi / pot._twosigma2 * out if deriv else out
    return None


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
    func = pot._mdens_deriv if deriv else pot._mdens
    vs, ws = _unit_rule(n)
    # Scale of the density profile, if it has one
    scale = getattr(pot, "_scale", None)
    # In blocks of elliptical radii to bound the memory use (radii x nodes)
    flat = numpy.ravel(xi)
    out = numpy.empty_like(flat)
    for start in range(0, flat.size, _ABEL_BLOCK):
        block = flat[start : start + _ABEL_BLOCK][:, None]
        split = block if scale is None else numpy.maximum(block, scale)
        # 0 < s < split: s = xi sinh w, m = xi cosh w, ds = m dw
        wmax = numpy.arcsinh(split / block)
        m = block * numpy.cosh(wmax * vs)
        inner = wmax * ws * func(m) * (block if deriv else m)
        # s > split: s = split / v^2, ds = 2 split / v^3 dv
        s = split / vs**2.0
        m = numpy.sqrt(block**2.0 + s**2.0)
        outer = 2.0 * split / vs**3.0 * ws * func(m) * (block / m if deriv else 1.0)
        out[start : start + _ABEL_BLOCK] = 2.0 * numpy.sum(inner + outer, axis=-1)
    return numpy.reshape(out, numpy.shape(xi))


@functools.lru_cache(maxsize=32)  # fixed per n: once, not per call
def _unit_rule(n):
    # Gauss-Legendre nodes and weights on [0,1], read-only
    vs, ws = numpy.polynomial.legendre.leggauss(n)
    vs, ws = 0.5 * (vs + 1.0), 0.5 * ws
    vs.setflags(write=False)
    ws.setflags(write=False)
    return vs, ws


@functools.lru_cache(maxsize=32)  # fixed per nu: once, not per call
def _u_rule(nu):
    # Gauss-Legendre in v on [0,1] with u = v^8
    vs, ws = numpy.polynomial.legendre.leggauss(nu)
    vs, ws = 0.5 * (vs + 1.0), 0.5 * ws
    return vs**8.0, 8.0 * vs**7.0 * ws


def _clamp(x, y, rmin):
    # Only the position exactly at the center is moved, to (rmin, 0)
    return _replace_center(x, y, rmin)


def _surface_density(pot, x, y, n=_DEFAULT_NLOS, rmin=_DEFAULT_RMIN, ro=None, vo=None):
    r"""
    Surface density of an ellipsoidal potential projected along the line of sight (the z axis), from the projection of its ellipsoids.

    Parameters
    ----------
    pot : EllipsoidalPotential
        A single potential with a density that is constant on similar ellipsoids (e.g., TriaxialNFWPotential), at any orientation (``zvec`` and ``pa``).
    x, y : float, numpy.ndarray, or Quantity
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
    x, y, scalar = _parse_xy(x, y)
    x, y = _clamp(x, y, rmin)
    P, prefac = _projected_shape(pot)
    Pinv = numpy.linalg.inv(P)
    xi = numpy.sqrt(
        Pinv[0, 0] * x**2.0 + 2.0 * Pinv[0, 1] * x * y + Pinv[1, 1] * y**2.0
    )
    out = pot._amp * prefac * _abel(pot, xi, n)
    if _kind(pot) not in _CLOSED_FORM_PROFILES:
        half = pot._amp * prefac * _abel(pot, xi, n // 2)
        _warn_if_not_converged([out], [numpy.fabs(out)], {"n": [half]})
    return out[()] if scalar else out


def _u_integrand_geometry(P, x, y, nu):
    # Quantities along the u integral, with the u nodes on the last axis:
    # B^-1 r (two components), xi(u), and weights / sqrt(det B) including
    # the prefactor s sqrt(det P)
    us, ws = _u_rule(nu)
    s = numpy.sqrt(numpy.linalg.det(P))
    # B = u P + s (1-u) I, 2x2 and symmetric: explicit inverse
    B00 = us * P[0, 0] + s * (1.0 - us)
    B11 = us * P[1, 1] + s * (1.0 - us)
    B01 = us * P[0, 1]
    detB = B00 * B11 - B01**2.0
    Brx = (B11 * x[..., None] - B01 * y[..., None]) / detB
    Bry = (B00 * y[..., None] - B01 * x[..., None]) / detB
    xiu = numpy.sqrt(us * (x[..., None] * Brx + y[..., None] * Bry))
    wu = ws * s * numpy.sqrt(numpy.linalg.det(P)) / numpy.sqrt(detB)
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
    P, prefac = _projected_shape(pot)
    t = pot.alpha - 1.0
    Delta = numpy.sqrt(numpy.linalg.det(P))
    trace = P[0, 0] + P[1, 1] + 2.0 * Delta
    eps = (P[0, 0] - P[1, 1] + 2.0j * P[0, 1]) / trace
    g = 2.0 * Delta / numpy.sqrt(trace)
    # kappa = knorm xi^-t
    knorm = (
        4.0
        * numpy.pi
        * pot._amp
        * prefac
        * numpy.sqrt(numpy.pi)
        * special.gamma(0.5 * t)
        / special.gamma(0.5 * (t + 1.0))
    )
    if eps == 0.0:
        # Circular projection: the angular function is one and the deflection
        # is radial, so that no complex arithmetic is needed (three to four
        # times faster); alpha = 2 kappa r / (2-t), gamma = -t kappa / (2-t)
        # e^(2 i theta). In terms of r^(1-t) and r^-t and of the direction
        # (x, y) / r, without squares of the coordinates or kappa / r^2, so
        # that nothing overflows or underflows at very small or large r
        # that does not do so in the result
        r = numpy.hypot(x, y)
        cx, cy = x / r, y / r
        if not hess:
            alpha = 2.0 * knorm / (2.0 - t) * P[0, 0] ** (0.5 * t) * r ** (1.0 - t)
            return [alpha * cx, alpha * cy]
        kappa = knorm * (r / numpy.sqrt(P[0, 0])) ** (-t)
        gamma = -t / (2.0 - t) * kappa
        return [
            kappa + gamma * (cx - cy) * (cx + cy),
            2.0 * gamma * cx * cy,
            kappa - gamma * (cx - cy) * (cx + cy),
        ]
    z = x + 1j * y
    w = z - eps * numpy.conj(z)
    absw = numpy.absolute(w)
    alpha = (
        2.0
        * knorm
        / (2.0 - t)
        * g**t
        * (1.0 if t == 1.0 else absw ** (1.0 - t))
        * (w / absw)
        * _power_law_hyp2f1(t, numpy.conj(eps) * w / numpy.conj(w))
    )
    if not hess:
        return [alpha.real, alpha.imag]
    Pinv = numpy.linalg.inv(P)
    xi2 = Pinv[0, 0] * x**2.0 + 2.0 * Pinv[0, 1] * x * y + Pinv[1, 1] * y**2.0
    kappa = knorm * xi2 ** (-0.5 * t)
    r = numpy.absolute(z)
    eitheta = z / r
    gamma = -kappa * eitheta**2.0 + (1.0 - t) * eitheta * alpha / r
    return [kappa + gamma.real, gamma.imag, kappa - gamma.real]


def _power_law_hyp2f1(t, u):
    # 2F1(1, t/2; 2-t/2; -u) for complex u with |u| < 1, the angular function
    # of the power-law deflection (see _power_law). For the isothermal slope
    # t = 1 this is
    #   2F1(1, 1/2; 3/2; -u) = arctan(sqrt[u]) / sqrt(u)
    # (Abramowitz & Stegun 1972, eq. 15.1.5), which is even in sqrt(u) and
    # so does not depend on the branch of the root; for |u| < 0.01 from its
    # series sum_k (-u)^k / (2k+1) to u^7 (next term < 1e-17). This is the
    # same function to rounding (< 1e-14) and several times faster than the
    # general one
    if t != 1.0:
        return special.hyp2f1(1.0, 0.5 * t, 2.0 - 0.5 * t, -u)
    small = numpy.absolute(u) < 0.01
    # |u| is the same at all positions of one lens (|eps|, up to rounding),
    # so that nearly always only one of the two forms is needed
    if not numpy.any(small):
        root = numpy.sqrt(u)
        return numpy.arctan(root) / root
    us = numpy.where(small, u, 0.0)
    series = 1.0 / 15.0
    for k in range(6, -1, -1):
        series = 1.0 / (2.0 * k + 1.0) - us * series
    if numpy.all(small):
        return series
    root = numpy.sqrt(numpy.where(small, 1.0, u))
    return numpy.where(small, series, numpy.arctan(root) / root)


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
    x = numpy.asarray(x)
    e = (x - 1.0) * (x + 1.0)
    near = numpy.fabs(e) < _SERIES_EMAX
    if hernquist:
        en = numpy.where(near, e, 0.0)
        xs = numpy.where(near, 2.0, x)
        es = numpy.where(near, 3.0, e)
        return x**2.0 * numpy.where(
            near, _series(_NFW_COEFFS, en, False), (1.0 - _arcfunc(xs)) / es
        )
    # Each of the three forms only where it is used (the logarithms and
    # the arctangent are most of the cost of a circular NFW lens)
    inside = ~near & (x < 1.0)
    outside = ~(near | inside)
    out = numpy.empty(x.shape)
    out[near] = numpy.log(x[near] / 2.0) + _series(_ARCFUNC_COEFFS, e[near], False)
    xi = x[inside]
    s = numpy.sqrt((1.0 - xi) * (1.0 + xi))
    out[inside] = (
        numpy.log1p(-(xi**2.0) / (2.0 * (1.0 + s)))
        - xi**2.0 * numpy.log(xi / 2.0) / (1.0 + s)
    ) / s
    xo = x[outside]
    s = numpy.sqrt((xo - 1.0) * (xo + 1.0))
    out[outside] = numpy.log(xo / 2.0) + numpy.arctan(s) / s
    return 2.0 * out[()]


def _circular(pot, x, y, hess):
    """
    Deflection or Hessian in closed form of a component with an NFW or Hernquist profile whose projection is circular.

    Parameters
    ----------
    pot : TriaxialNFWPotential, TriaxialHernquistPotential, or _SphericalProfile
        Component with one of these two profiles.
    x, y : numpy.ndarray
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.

    Returns
    -------
    list of numpy.ndarray or None
        [alpha_x, alpha_y] or [psi_xx, psi_xy, psi_yy]; None if the projection of the component is not circular (it is for a spherical component, and for an axisymmetric one seen along its symmetry axis) or its profile is not one of the two.

    Notes
    -----
    For a circular surface density the deflection is radial and equal to 4 M(<R) / R in terms of the projected mass within R, and the Hessian follows from it and the surface density, psi_RR = 8 pi Sigma - alpha / R; see _circular_mass for the projected masses.

    - 2026-12-23 - Written - Bovy (UofT)

    """
    kind = _kind(pot)
    if not issubclass(kind, (TriaxialNFWPotential, TriaxialHernquistPotential)):
        return None
    P, prefac = _projected_shape(pot)
    if P[0, 1] != 0.0 or P[0, 0] != P[1, 1]:
        return None
    hernquist = issubclass(kind, TriaxialHernquistPotential)
    norm = 4.0 * numpy.pi * pot._amp * prefac
    R = numpy.sqrt(x**2.0 + y**2.0)
    xi = R / numpy.sqrt(P[0, 0])
    # alpha / R
    aR = (
        2.0
        * norm
        * P[0, 0]
        * pot.a**3.0
        * _circular_mass(xi / pot.a, hernquist)
        / R**2.0
    )
    if not hess:
        return [aR * x, aR * y]
    # psi_RR - alpha / R
    diff = 2.0 * (norm * _abel_nfw_hernquist(pot, xi, False, hernquist) - aR)
    cx, sy = x / R, y / R
    return [aR + diff * cx * cx, diff * cx * sy, aR + diff * sy * sy]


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
    if hernquist:
        return 0.5 * _circular_mass(x, False)
    e = (x - 1.0) * (x + 1.0)
    near = numpy.fabs(e) < _SERIES_EMAX
    F = numpy.where(
        near,
        _series(_ARCFUNC_COEFFS, numpy.where(near, e, 0.0), False),
        _arcfunc(numpy.where(near, 2.0, x)),
    )
    inside = (x < 1.0) & ~near
    xi = numpy.where(inside, x, 0.5)
    s = numpy.sqrt((1.0 - xi) * (1.0 + xi))
    return numpy.where(
        inside,
        numpy.log1p(-(xi**2.0) / (2.0 * (1.0 + s)))
        * numpy.log(xi**2.0 / (2.0 * (1.0 + s))),
        numpy.log(x / 2.0) ** 2.0 + e * F**2.0,
    )


def _elliptical_hernquist_potential(pot, x, y):
    """
    Lensing potential in closed form of a component with a Hernquist profile whose projection is not circular.

    Parameters
    ----------
    pot : TriaxialHernquistPotential
        Component with a Hernquist profile and a projection that is not circular.
    x, y : numpy.ndarray
        Lens-plane positions.

    Returns
    -------
    numpy.ndarray
        Lensing potential, zero at the center.

    Notes
    -----
    Not from a paper. The density of the Hernquist profile, 1 / (m [m+s]^3), is -1/2 times the derivative with respect to the scale s of that of the NFW profile, 1 / (m [m+s]^2); the deflection of the NFW lens with a fixed density normalization is s^2 times a function of x / s, and the lensing potential is linear in the density, so that the potential of the Hernquist lens is

    psi_H = x.alpha_N / 2

    with alpha_N the deflection of the NFW lens with the same amplitude, scale and shape (_elliptical_nfw; derived for this module and checked against the one-dimensional integral at 30 digits; its gradient is the Hernquist deflection to 1e-34 at 50 digits).

    - 2026-12-24 - Written - Bovy (UofT)

    """
    center = (x == 0.0) & (y == 0.0)
    xs = numpy.where(center, 1.0, x)
    ax, ay = _elliptical_nfw(pot, xs, y, False, any_profile=True)
    return numpy.where(center, 0.0, 0.5 * (xs * ax + y * ay))


# Nodes and weights on [0, 1] of the short step of _elliptical_nfw_potential,
# and the |Y| below which it is used
_NFW_POTENTIAL_NODES, _NFW_POTENTIAL_WEIGHTS = (
    0.5 * (numpy.polynomial.legendre.leggauss(12)[0] + 1.0),
    0.5 * numpy.polynomial.legendre.leggauss(12)[1],
)
_NFW_POTENTIAL_SMALL = 0.1


def _elliptical_nfw_potential(pot, x, y):
    """
    Lensing potential in closed form of a component with an NFW profile whose projection is not circular.

    Parameters
    ----------
    pot : TriaxialNFWPotential
        Component with an NFW profile and a projection that is not circular.
    x, y : numpy.ndarray
        Lens-plane positions.

    Returns
    -------
    numpy.ndarray
        Lensing potential, zero at the center.

    Notes
    -----
    Not from a paper. In the frame of the major axis, with positions in units of the semi-major axis of the projected scale ellipse, folded to the first quadrant (the potential is even in both coordinates), and with z = x1 + i x2, zeta = q x1 + i x2 / q, m^2 = x1^2 + x2^2 / q^2 and w = sqrt(1 - m^2), the potential of the lens with convergence 2 kappa_s (1 - F[m]) / (m^2 - 1) is

    psi = 2 q kappa_s Re{ pi^2/6 + Li2(u0) - Li2(u0 + Y) - Li2(1 - Y) } ,  u0 = (zeta - z) / (zeta + z) ,  Y = (1 - w) z / (zeta + z) ,

    with the principal dilogarithm; it is even in w, so that the sign of the root outside m = 1 is immaterial, and regular at the foci (where u0 + Y = 0).

    Derivation: the potential is the sum over homoeoids of semi-major axis t, each of which contributes Re ln([z + sqrt(z^2 - S^2 t^2)] / [t (1 + q)]) inside its ellipse and nothing outside (S^2 = 1 - q^2; Bourassa & Kantowski 1975, ApJ 195, 13, for the complex formulation), so that with the projected mass M(t) = 2 [ln(t/2) + F(t)] of the circular profile, after an integration by parts, psi = 4 q Re int_0^m [ln(t/2) + F(t)] z dt / (t sqrt[z^2 - S^2 t^2]). The variable (1 - sqrt[1 - t^2]) / (1 + sqrt[1 - S^2 t^2 / z^2]) makes both roots rational and turns every term into a logarithm times the differential of a logarithm, which integrates to dilogarithms; the five-term relation and the reflection formula reduce them to the three above. For q -> 1 this becomes 2 kappa_s ln([1-w]/2) ln([1+w]/2), the circular form (_circular_potential).

    As written the terms cancel towards the center (Y -> 0). For |Y| < 0.1 the equivalent

    pi^2/6 - Li2(1 - Y) = Li2(Y) + ln(Y) ln(1 - Y) ,  Li2(u0) - Li2(u0 + Y) = int_0^Y ln(1 - u0 - t) / (u0 + t) dt

    is used, with the short integral from a 12-point Gauss-Legendre rule (its integrand is smooth: |u0| <= 1 and the logarithm is that of a number near one when the denominator is small).

    Checks: the formula agrees with the one-dimensional integral over the projected mass (see _potential_integral) evaluated at 50 digits, to the precision of that reference, for axis ratios 0.3 to 0.95 and radii from 1e-3 to 1e3 scale radii, including the foci and the ellipse m = 1. This implementation agrees with the formula in arbitrary precision (raised towards the center) to 3e-15 for axis ratios from 0.3 to 1 - 1e-12 and to 1.2e-14 for an axis ratio of 0.05, at radii from 1e-150 to 1e30 scale radii, and with _potential_integral to its accuracy (1e-13) for rotated and inclined shapes (tests: test_elliptical_nfw_potential_closed_form).

    - 2026-12-26 - Written - Bovy (UofT)

    """
    P, mean, diff, q2 = _gaussian_shape(pot)
    _, prefac = _projected_shape(pot)
    kappas = 4.0 * numpy.pi * pot._amp * prefac * pot.a
    q = numpy.sqrt(q2)
    major = pot.a * numpy.sqrt(mean + diff)
    rot = numpy.exp(0.5j * numpy.arctan2(2.0 * P[0, 1], P[0, 0] - P[1, 1]))
    shape = numpy.shape(x + y)
    z = numpy.atleast_1d((x + 1j * y) * numpy.conj(rot) / major).ravel()
    x1, x2 = numpy.fabs(z.real), numpy.fabs(z.imag)
    center = (x1 == 0.0) & (x2 == 0.0)
    # A position that is not a number gives nan, without numerical warnings
    nan = numpy.isnan(x1) | numpy.isnan(x2)
    x1 = numpy.where(center | nan, 1.0, x1)
    x2 = numpy.where(nan, 0.0, x2)
    z = x1 + 1j * x2
    m = numpy.hypot(x1, x2 / q)
    w = numpy.sqrt((1.0 - m) * (1.0 + m) + 0.0j)
    d = (1.0 + q) * (x1 + 1j * x2 / q)
    u0 = -(1.0 - q) * (x1 - 1j * x2 / q) / d
    # (z / d is of order one: no product of three small numbers)
    Y = m * (m / (1.0 + w)) * (z / d)
    small = numpy.absolute(Y) < _NFW_POTENTIAL_SMALL
    out = numpy.empty(z.shape)
    if not numpy.all(small):
        b = ~small
        out[b] = (
            numpy.pi**2.0 / 6.0
            + _dilog(u0[b])
            - _dilog(u0[b] + Y[b])
            - _dilog((q * x1[b] + 1j * x2[b] / q + w[b] * z[b]) / d[b])
        ).real
    if numpy.any(small):
        us, Ys = u0[small], Y[small]
        t = us[:, None] + Ys[:, None] * _NFW_POTENTIAL_NODES
        step = Ys * numpy.sum(_NFW_POTENTIAL_WEIGHTS * _clog1p(-t) / t, axis=1)
        out[small] = (step + _dilog(Ys) + numpy.log(Ys) * _clog1p(-Ys)).real
    out = 2.0 * q * kappas * major**2.0 * numpy.where(center, 0.0, out)
    return numpy.where(nan, numpy.nan, out).reshape(shape)[()]


def _potential_integral(pot, x, y, nu):
    # (Not used by the module itself since the closed forms
    # _elliptical_nfw_potential and _elliptical_hernquist_potential: kept as
    # the independent check of both in the tests.)
    # Lensing potential of a component with an NFW or Hernquist profile as
    # the integral over u of M(<xi[u]) / u (see _fast_potential), and the
    # integral of the absolute value of its integrand
    P, prefac = _projected_shape(pot)
    us, wu, _, _, xiu, _ = _u_integrand_geometry(P, x, y, nu)
    integrand = (
        4.0
        * numpy.pi
        * pot._amp
        * prefac
        * pot.a**3.0
        * wu
        / us
        * _circular_mass(
            xiu / pot.a, issubclass(_kind(pot), TriaxialHernquistPotential)
        )
    )
    return numpy.sum(integrand, axis=-1), numpy.sum(numpy.fabs(integrand), axis=-1)


def _circular_jaffe_functions(x, potential):
    # For the projected Jaffe profile S of _abel_jaffe with a = 1:
    # - the integral of S(x') x' dx' from 0 to x (the projected mass within
    #   x, divided by 2 pi), x [pi - 2 x F(x)] (checked against the nearly
    #   round elliptical lens; F as in _arcfunc), divided by x: g = pi - 2 x F;
    # - or, if potential, the integral of g from 0 to x (the lensing
    #   potential up to its normalization),
    #     P = pi x - 2 [e F + ln(2/x)] ,  e = x^2-1
    #   (from int x F dx = e F - ln x, by parts with d arccos(1/x) / dx
    #   = 1 / [x sqrt(e)]).
    # Written so that nothing cancels at small and large x, with
    # s = sqrt(|e|):
    #   x > 1:  g = [2 x arctan(1/s) - pi / (s+x)] / s ,
    #           P = pi / (s+x) + 2 s arctan(1/s) + 2 ln(x/2)
    #   x < 1:  g = pi - 2 x ln([1+s]/x) / s ,
    #           P = pi x - 2 (x^2 ln([1+s]/x) / [1+s] - log1p[-x^2 / (2 [1+s])])
    # and from the series of F in e near x = 1
    x = numpy.asarray(x, dtype=float)
    e = (x - 1.0) * (x + 1.0)
    near = numpy.fabs(e) < _SERIES_EMAX
    outside = ~near & (x > 1.0)
    Fn = _series(_ARCFUNC_COEFFS, numpy.where(near, e, 0.0), False)
    xo = numpy.where(outside, x, 2.0)
    so = numpy.sqrt((xo - 1.0) * (xo + 1.0))
    xi = numpy.where(near | outside, 0.5, x)
    si = numpy.sqrt((1.0 - xi) * (1.0 + xi))
    with numpy.errstate(divide="ignore", invalid="ignore"):
        Li = numpy.log((1.0 + si) / xi)
        if potential:
            return numpy.where(
                near,
                numpy.pi * x
                - 2.0 * (e * Fn + numpy.log(2.0 / numpy.where(near, x, 1.0))),
                numpy.where(
                    outside,
                    numpy.pi / (so + xo)
                    + 2.0 * so * numpy.arctan(1.0 / so)
                    + 2.0 * numpy.log(xo / 2.0),
                    numpy.pi * xi
                    - 2.0
                    * (
                        xi**2.0 * Li / (1.0 + si)
                        - numpy.log1p(-(xi**2.0) / (2.0 * (1.0 + si)))
                    ),
                ),
            )
        return numpy.where(
            near,
            numpy.pi - 2.0 * x * Fn,
            numpy.where(
                outside,
                (2.0 * xo * numpy.arctan(1.0 / so) - numpy.pi / (so + xo)) / so,
                numpy.pi - 2.0 * xi * Li / si,
            ),
        )


def _circular_jaffe(pot, x, y, hess, potential=False):
    """
    Deflection, Hessian, or lensing potential in closed form of a component with a Jaffe profile whose projection is circular.

    Parameters
    ----------
    pot : TriaxialJaffePotential or _SphericalProfile
        Component with a Jaffe profile.
    x, y : numpy.ndarray
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.
    potential : bool, optional
        If True, return the lensing potential (zero at the center) instead.

    Returns
    -------
    list of numpy.ndarray, numpy.ndarray, or None
        [alpha_x, alpha_y], [psi_xx, psi_xy, psi_yy], or psi; None if the component does not have a Jaffe profile or if its projection is not circular. A projection with an axis ratio q with 1-q^2 < _GAUSSIAN_ROUND counts as circular, with the mean of its two widths: rotating a spherical component leaves a shape matrix that is round only up to rounding, for which the closed form of the elliptical lens (_elliptical_jaffe) divides by zero.

    Notes
    -----
    As for the NFW and Hernquist profiles (_circular): the deflection is 4 M(<R) / R in terms of the projected mass within R, the Hessian follows from it and the surface density, and the lensing potential is the integral of the deflection. The functions of the Jaffe profile are in _circular_jaffe_functions; they are written such that the far field, alpha -> 4 M (1 - pi a / [4 R]) / R, and the center, alpha -> constant, do not cancel.

    - 2026-12-25 - Written - Bovy (UofT)

    """
    if not issubclass(_kind(pot), TriaxialJaffePotential):
        return None
    P, mean, diff, q2 = _gaussian_shape(pot)
    if diff != 0.0 and 1.0 - q2 >= _GAUSSIAN_ROUND:
        return None
    _, prefac = _projected_shape(pot)
    norm = 4.0 * numpy.pi * pot._amp * prefac
    R = numpy.sqrt(x**2.0 + y**2.0)
    xi = R / numpy.sqrt(mean)
    if potential:
        return (
            2.0 * norm * mean * pot.a**3.0 * _circular_jaffe_functions(xi / pot.a, True)
        )
    # alpha / R
    aR = (
        2.0
        * norm
        * numpy.sqrt(mean)
        * pot.a**2.0
        * _circular_jaffe_functions(xi / pot.a, False)
        / R
    )
    if not hess:
        return [aR * x, aR * y]
    # psi_RR - alpha / R
    diff = 2.0 * (norm * _abel_jaffe(pot, xi, False) - aR)
    cx, sy = x / R, y / R
    return [aR + diff * cx * cx, diff * cx * sy, aR + diff * sy * sy]


def _fast_potential(pot, x, y, nu=None):
    """
    Lensing potential of a component that has it in closed form or as a one-dimensional integral, up to a constant.

    Parameters
    ----------
    pot : EllipsoidalPotential or _SphericalProfile
        Component in the form that _as_ellipsoidal returns.
    x, y : numpy.ndarray
        Lens-plane positions.
    nu : int, optional
        Number of nodes of the one-dimensional integral (default: 64).

    Returns
    -------
    numpy.ndarray or None
        Potential of which the deflection of this module is the gradient, with an arbitrary zero point (differences are what is defined); None if the component has neither: a power-law profile at any orientation and an NFW or Hernquist profile with a circular projection have a closed form, an NFW or Hernquist profile at any other orientation the integral.

    Notes
    -----
    Power law (PowerTriaxialPotential and PowerSphericalPotential, 1 < alpha < 3): the deflection is homogeneous of degree 2 - alpha in the position, so the potential is (x alpha_x + y alpha_y) / (3 - alpha) (Euler's theorem; Tessore & Metcalf 2015, A&A 580, A79, eq. 15, for the elliptical power law). Circular NFW and Hernquist: the integral of the deflection 4 M(<R) / R over R, see _circular_potential. NFW and Hernquist otherwise: closed forms, see _elliptical_nfw_potential and _elliptical_hernquist_potential; ``nu`` is not used. They are tested against a one-dimensional integral (_potential_integral): in the integral over u for the deflection (see deflection), the position only enters through B^-1 r kappa(xi) with xi^2 = u r^T B^-1 r, which is the gradient of M(xi) / u with M(xi) the integral of kappa(xi') xi' dxi' from 0 to xi; the potential is therefore the same integral over u of M(xi) / u, zero at the center, with the projected mass M of the circular profile (see _circular_mass).

    - 2026-12-23 - Written - Bovy (UofT)

    """
    kind = _kind(pot)
    if issubclass(kind, PowerTriaxialPotential):
        ax, ay = _power_law(pot, x, y, False)
        return (x * ax + y * ay) / (3.0 - pot.alpha)
    if issubclass(kind, TriaxialJaffePotential):
        # rho_J = rho' - a d rho'/d a with rho' = amp a^2 [1/m^2 - 1/(m [m+a])]
        # (isothermal minus generator), whose potential is homogeneous of
        # degree one in (x, y, a): psi_J = x.alpha' (see _elliptical_jaffe)
        out = _circular_jaffe(pot, x, y, False, potential=True)
        if out is not None:
            return out
        xs, ys, bad = _within_range(pot, x, y)
        part = _elliptical_jaffe(pot, xs, ys, False, without_nfw=True)
        if part is None:
            return None
        return _nan_outside_range(xs * part[0] + ys * part[1], bad)
    if not issubclass(kind, (TriaxialNFWPotential, TriaxialHernquistPotential)):
        return None
    P, prefac = _projected_shape(pot)
    hernquist = issubclass(kind, TriaxialHernquistPotential)
    if P[0, 1] != 0.0 or P[0, 0] != P[1, 1]:
        if hernquist:
            xs, ys, bad = _within_range(pot, x, y)
            return _nan_outside_range(_elliptical_hernquist_potential(pot, xs, ys), bad)
        xs, ys, bad = _within_range(pot, x, y)
        return _nan_outside_range(_elliptical_nfw_potential(pot, xs, ys), bad)
    return (
        8.0
        * numpy.pi
        * pot._amp
        * prefac
        * P[0, 0]
        * pot.a**3.0
        * _circular_potential(
            numpy.sqrt((x**2.0 + y**2.0) / P[0, 0]) / pot.a, hernquist
        )
    )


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
    norm = numpy.amax(numpy.array(norm), axis=0)
    for name, half in halves.items():
        nbad, maxdiff = 0, 0.0
        for f, h in zip(full, half):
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
                f"galpy.lensing.ellipsoidal: the {which} is not converged at {nbad} of {full[0].size} positions: {fewer} changes the result by up to {maxdiff:.1e} (relative to the integral of the absolute value of the integrand; tolerance {_HALF_RULE_TOL:.0e}). The error of the result is smaller than this when the quadrature is converging, but of the same order when it is not; increase {name}",
                galpyWarning,
            )


def _deflection_and_hessian(pot, x, y, nu, n, hess):
    # The deflection, or the Hessian when hess is True, and the integrals of
    # the absolute value of the integrands over u
    P, prefac = _projected_shape(pot)
    us, wu, Brx, Bry, xiu, Binv = _u_integrand_geometry(P, x, y, nu)
    norm = 4.0 * numpy.pi * pot._amp * prefac
    kappa = norm * _abel(pot, xiu, n)
    if not hess:
        integrands = [wu * kappa * Brx, wu * kappa * Bry]
    else:
        # d kappa(xi[u]) / d r_j = kappa'(xi) u (B^-1 r)_j / xi
        dkappa = norm * _abel(pot, xiu, n, deriv=True) * us / xiu
        integrands = [
            wu * (dkappa * Brx * Brx + kappa * Binv[0]),
            wu * (dkappa * Brx * Bry + kappa * Binv[1]),
            wu * (dkappa * Bry * Bry + kappa * Binv[2]),
        ]
    return (
        [numpy.sum(integrand, axis=-1) for integrand in integrands],
        [numpy.sum(numpy.fabs(integrand), axis=-1) for integrand in integrands],
    )


# Largest number of elements of the (components x nodes, positions) arrays
# of the Gaussian kernel; positions are processed in blocks of this size
# over the number of rows
_GAUSSIAN_BLOCK = 2**20


def _gaussian_rows(pots, nu):
    """
    The quantities of the Gaussian kernel that depend on the component and the node, but not on the position.

    Parameters
    ----------
    pots : list of TriaxialGaussianPotential
        Gaussian components.
    nu : int
        Number of nodes of the integral over u.

    Returns
    -------
    tuple of numpy.ndarray
        (expo, W, absW, f, i00, i01, i11): expo has shape (M, 3) and the others (M,), with M = len(pots) x nu rows. The integrand of row k at (x,y) is W_k exp(-expo_k . [x^2, x y, y^2]) times B_k^-1 r for the deflection, with B_k^-1 = [[i00, i01], [i01, i11]]; f = 2 u / (2 sigma^2) is the factor of the derivative of the exponential; absW is W for the absolute value of the amplitude.

    Notes
    -----
    This is the integrand of the header of this file for kappa(xi) = norm sqrt(2 pi) sigma exp(-xi^2 / [2 sigma^2]), for which xi(u)^2 = u r^T B^-1 r is a quadratic form in the position.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    us, ws = _u_rule(nu)
    rows = []
    for pot in pots:
        P, prefac = _projected_shape(pot)
        detP = numpy.linalg.det(P)
        s = numpy.sqrt(detP)
        B00 = us * P[0, 0] + s * (1.0 - us)
        B11 = us * P[1, 1] + s * (1.0 - us)
        B01 = us * P[0, 1]
        detB = B00 * B11 - B01**2.0
        i00, i01, i11 = B11 / detB, -B01 / detB, B00 / detB
        # weight of the node times kappa at xi = 0 without the amplitude
        w = (
            ws
            * detP
            / numpy.sqrt(detB)
            * 4.0
            * numpy.pi
            * prefac
            * numpy.sqrt(numpy.pi * pot._twosigma2)
        )
        f = 2.0 * us / pot._twosigma2
        rows.append(
            (
                numpy.stack((0.5 * f * i00, f * i01, 0.5 * f * i11), axis=-1),
                pot._amp * w,
                numpy.fabs(pot._amp) * w,
                f,
                i00,
                i01,
                i11,
            )
        )
    return tuple(numpy.concatenate([row[ii] for row in rows]) for ii in range(7))


def _gaussian_kernel(pots, x, y, nu, hess, near=None):
    """
    The deflection or the Hessian of a sum of Gaussian components, for all components and nodes at once.

    Parameters
    ----------
    pots : list of TriaxialGaussianPotential
        Gaussian components.
    x, y : numpy.ndarray
        Lens-plane positions.
    nu : int
        Number of nodes of the integral over u.
    hess : bool
        If True, return the Hessian instead of the deflection.
    near : numpy.ndarray, optional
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
    expo, W, absW, f, i00, i01, i11 = _gaussian_rows(pots, nu)
    if not hess:
        weights = numpy.stack(
            (W * i00, W * i01, W * i11, absW * i00, absW * i01, absW * i11)
        )
    else:
        weights = numpy.stack(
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
    x, y = x.ravel(), y.ravel()
    block = max(_GAUSSIAN_BLOCK // expo.shape[0], 1)
    parts = []
    for start in range(0, x.shape[0], block):
        xb, yb = x[start : start + block], y[start : start + block]
        E = numpy.exp(-numpy.dot(expo, numpy.stack((xb**2.0, xb * yb, yb**2.0))))
        if near is not None:
            E = E * numpy.repeat(near[:, start : start + block], nu, axis=0)
        parts.append(numpy.dot(weights, E))
    A = (
        numpy.concatenate(parts, axis=-1)
        if len(parts) > 0
        else numpy.zeros((weights.shape[0], 0))
    )
    if not hess:
        out = [x * A[0] + y * A[1], x * A[1] + y * A[2]]
        norm = numpy.sqrt(
            0.5 * ((x * A[3] + y * A[4]) ** 2.0 + (x * A[4] + y * A[5]) ** 2.0)
        )
    else:
        x2, xy, y2 = x**2.0, x * y, y**2.0
        out = [
            A[ii] + x2 * A[3 + ii] + xy * A[6 + ii] + y2 * A[9 + ii] for ii in range(3)
        ]
        norm = 0.5 * (A[12] + x2 * A[13] + xy * A[14] + y2 * A[15])
    return [o.reshape(shape) for o in out], norm.reshape(shape)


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
    x, y : numpy.ndarray
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.

    Returns
    -------
    tuple
        (list of the components of the deflection or of the Hessian summed over the components that each position is far from, norm of that sum for the convergence check, array of shape (components, positions) that is one for the pairs that a_re not far and zero for those that a_re).

    Notes
    -----
    With z = x + i y, the deflection of a surface density Sigma is alpha_x - i alpha_y = 4 int d^2w Sigma(w) / (z - w) (the field 4 M / z of a point mass, summed), which outside the mass is the multipole series 4 sum_n mu_n / z^(n+1) with mu_n = int d^2w Sigma(w) w^n. For an elliptical Gaussian with covariance sigma^2 P, w = x + i y is a linear combination of Gaussian variables, so by Wick's theorem mu_n = M (n-1)!! D^(n/2) for even n and zero for odd n, with D = <w^2> = sigma^2 (P_xx - P_yy + 2 i P_xy):

        alpha_x - i alpha_y = (4 M / z) sum_k (2k-1)!! (D / z^2)^k ,

    and the derivative with respect to z gives the Hessian, (psi_xx - psi_yy)/2 - i psi_xy = -(4 M / z^2) sum_k (2k+1)!! (D / z^2)^k, with psi_xx + psi_yy = 0 because the surface density at the position is neglected. These moments a_re those of a line of rms sqrt(D) along the major axis: the series is the large-argument expansion of the closed form in terms of the complex error function (e.g., Shajib 2019, MNRAS, 488, 1387), and it is asymptotic: because a Gaussian has no edge, the terms decrease until k ~ |z|^2 / (2 |D|) and grow afterwards, and what is left out is of order exp(-R^2 / [2 sigma_major^2]). Derived for this module; no code was consulted.

    The series is used where R is at least _GAUSSIAN_FAR = 10 times the projected major-axis width, with terms up to k = _GAUSSIAN_FAR_TERMS = 20 (there the terms still decrease, the last being below 2e-17, and exp(-50) is left out). Measured against the integral over u with 1024 nodes for projected axis ratios 0.81 to 0.066: 1e-14 for the deflection and the Hessian at 10, 12, 16 and 24 widths; at 8 widths 2e-13 and 5e-12, at 6 widths 3e-8 and 1e-6, and more terms make it worse there, so the radius and the number of terms have to be changed together.

    The series is evaluated in real arithmetic by Horner's rule, for all (component, position) pairs; for the pairs that a_re not far, a position on the unit circle and D = 0 a_re substituted before the evaluation, so that every intermediate value is finite.

    - 2026-12-22 - Written - Bovy (UofT)

    """
    shape = x.shape
    x, y = x.ravel(), y.ravel()
    mass, Dre, Dim, far2 = [], [], [], []
    for pot in pots:
        P, _ = _projected_shape(pot)
        mass.append(
            pot._amp
            * (numpy.pi * pot._twosigma2) ** 1.5
            * numpy.sqrt(pot._b2 * pot._c2)
        )
        Dre.append(0.5 * pot._twosigma2 * (P[0, 0] - P[1, 1]))
        Dim.append(pot._twosigma2 * P[0, 1])
        # largest eigenvalue of sigma^2 P: the square of the major-axis width
        far2.append(
            _GAUSSIAN_FAR**2.0
            * 0.5
            * pot._twosigma2
            * (
                0.5 * (P[0, 0] + P[1, 1])
                + numpy.sqrt(0.25 * (P[0, 0] - P[1, 1]) ** 2.0 + P[0, 1] ** 2.0)
            )
        )
    mass, Dre, Dim, far2 = (numpy.stack(a)[:, None] for a in (mass, Dre, Dim, far2))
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
        xf, yf = numpy.where(far, xb, 1.0), numpy.where(far, yb, 0.0)
        r2 = xf**2.0 + yf**2.0
        # 1/z and t = D / z^2, zero for the pairs that a_re not far
        zinv_re, zinv_im = xf / r2, -yf / r2
        zinv2_re, zinv2_im = zinv_re**2.0 - zinv_im**2.0, 2.0 * zinv_re * zinv_im
        D_re, D_im = numpy.where(far, Dre, 0.0), numpy.where(far, Dim, 0.0)
        t_re, t_im = (
            D_re * zinv2_re - D_im * zinv2_im,
            D_re * zinv2_im + D_im * zinv2_re,
        )
        S_re, S_im = coeffs[-1] + 0.0 * t_re, 0.0 * t_re
        for c in coeffs[-2::-1]:
            S_re, S_im = S_re * t_re - S_im * t_im + c, S_re * t_im + S_im * t_re
        fmass = numpy.where(far, mass, 0.0)
        if not hess:
            # alpha_x - i alpha_y = 4 M S / z
            a_re, a_im = (
                4.0 * (S_re * zinv_re - S_im * zinv_im),
                4.0 * (S_re * zinv_im + S_im * zinv_re),
            )
            outs[0].append(numpy.sum(fmass * a_re, axis=0))
            outs[1].append(-numpy.sum(fmass * a_im, axis=0))
            outs[2].append(
                numpy.sqrt(
                    0.5
                    * (
                        numpy.sum(numpy.fabs(fmass) * a_re, axis=0) ** 2.0
                        + numpy.sum(numpy.fabs(fmass) * a_im, axis=0) ** 2.0
                    )
                )
            )
        else:
            # (psi_xx - psi_yy)/2 - i psi_xy = -4 M S / z^2
            d_re, d_im = (
                -4.0 * (S_re * zinv2_re - S_im * zinv2_im),
                -4.0 * (S_re * zinv2_im + S_im * zinv2_re),
            )
            outs[0].append(numpy.sum(fmass * d_re, axis=0))
            outs[1].append(-numpy.sum(fmass * d_im, axis=0))
            outs[2].append(-numpy.sum(fmass * d_re, axis=0))
            outs[3].append(numpy.sum(numpy.fabs(fmass) * 4.0 / r2, axis=0))
        nears.append(numpy.where(far, 0.0, 1.0))
    if len(nears) == 0:
        zero = numpy.zeros(shape)
        return [zero for _ in outs[:-1]], zero, numpy.ones((len(pots), 0))
    outs = [numpy.concatenate(o).reshape(shape) for o in outs]
    return outs[:-1], outs[-1], numpy.concatenate(nears, axis=-1)


# Closed form of Gaussian components (see _gaussian_closed_form): used for a
# projected axis ratio q with 1-q^2 of at least _GAUSSIAN_CLOSED_MIN (its
# error is about 2e-13 / [1-q^2]); rounder ones go through the integral over
# u, except those round to _GAUSSIAN_ROUND, which have the closed form of a
# circular Gaussian. The form with the Dawson function is used where the
# larger of the two imaginary parts is below _GAUSSIAN_DAWSON_YMAX
_GAUSSIAN_CLOSED_MIN = 1e-2
_GAUSSIAN_ROUND = 1e-13
_GAUSSIAN_DAWSON_YMAX = 0.5


def _gaussian_shape(pot):
    # Mean and half-difference of the eigenvalues of the projected shape
    # matrix (the squared major and minor widths are sigma^2 times their
    # sum and difference) and q^2, the square of the projected axis ratio
    P, _ = _projected_shape(pot)
    mean = 0.5 * (P[0, 0] + P[1, 1])
    diff = numpy.sqrt(0.25 * (P[0, 0] - P[1, 1]) ** 2.0 + P[0, 1] ** 2.0)
    return P, mean, diff, (mean - diff) / (mean + diff)


def _gaussian_closed_form(pot, x, y, hess):
    """
    Deflection or Hessian of a Gaussian component in closed form.

    Parameters
    ----------
    pot : TriaxialGaussianPotential
        Gaussian component.
    x, y : numpy.ndarray
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.

    Returns
    -------
    list of numpy.ndarray or None
        [alpha_x, alpha_y] or [psi_xx, psi_xy, psi_yy]; None for a component whose projection is nearly, but not exactly, round, which has to go through the integral over u.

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

    Measured against a 50-digit evaluation: deflection 1e-13 to 5e-13 for q <= 0.8 and 1e-12 to 9e-12 for q = 0.99, from 1e-9 to 30 widths including the neighborhoods of both axes and of the switch between the two forms; each component of the deflection and the Hessian relative to itself to 3e-12 and 5e-11 for q <= 0.95. The error grows as about 2e-13 / (1-q^2) (1e-9 at q = 0.9999), hence _GAUSSIAN_CLOSED_MIN. A component whose projection is round has alpha = kappa_0 (1 - exp[-t]) / t (x, y) with t = R^2 / (2 s^2).

    For ten components at 10,000 positions this takes 0.07 s for the deflection and 0.08 s for the Hessian, against 0.5 to 0.6 s for the integral over u with its convergence check.

    - 2026-12-24 - Written - Bovy (UofT)

    """
    P, mean, diff, q2 = _gaussian_shape(pot)
    if _GAUSSIAN_ROUND <= 1.0 - q2 < _GAUSSIAN_CLOSED_MIN:
        return None
    if not hess:
        return _gaussian_closed_form_near(pot, x, y, hess)
    shape = x.shape
    x, y = x.ravel(), y.ravel()
    far = x**2.0 + y**2.0 >= _GAUSSIAN_FAR**2.0 * 0.5 * pot._twosigma2 * (mean + diff)
    near = ~far
    out = [numpy.empty(x.shape) for _ in range(3)]
    for o, c in zip(out, _gaussian_closed_form_near(pot, x[near], y[near], hess)):
        o[near] = c
    if numpy.any(far):
        for o, c in zip(out, _gaussian_far_field([pot], x[far], y[far], hess)[0]):
            o[far] = c
    return [o.reshape(shape) for o in out]


def _gaussian_closed_form_near(pot, x, y, hess):
    # The closed form itself (see _gaussian_closed_form), without the far
    # field of the Hessian
    P, mean, diff, q2 = _gaussian_shape(pot)
    _, prefac = _projected_shape(pot)
    kappa0 = 4.0 * numpy.pi * pot._amp * prefac * numpy.sqrt(numpy.pi * pot._twosigma2)
    s2 = 0.5 * pot._twosigma2 * (mean - diff)
    if 1.0 - q2 < _GAUSSIAN_ROUND:
        R2 = x**2.0 + y**2.0
        center = R2 == 0.0
        t = numpy.where(center, 1.0, R2 / (2.0 * s2))
        g = kappa0 * numpy.where(center, 1.0, -numpy.expm1(-t) / t)
        if not hess:
            return [g * x, g * y]
        kappa = kappa0 * numpy.exp(-R2 / (2.0 * s2))
        dg = numpy.where(center, 0.0, (kappa - g) / numpy.where(center, 1.0, R2))
        return [g + 2.0 * x**2.0 * dg, 2.0 * x * y * dg, g + 2.0 * y**2.0 * dg]
    q = numpy.sqrt(q2)
    rot = numpy.exp(0.5j * numpy.arctan2(2.0 * P[0, 1], P[0, 0] - P[1, 1]))
    z = (x + 1j * y) * numpy.conj(rot)
    xr, ya = z.real, numpy.fabs(z.imag)
    scale = q / numpy.sqrt(2.0 * s2 * (1.0 - q2))
    Z = scale * (xr + 1j * ya)
    Zp = q * Z.real + 1j * Z.imag / q
    E = numpy.exp(-(q2 * xr**2.0 + ya**2.0) / (2.0 * s2))
    low = Zp.imag < _GAUSSIAN_DAWSON_YMAX
    high = ~low
    vs = numpy.empty(Z.shape, dtype=complex)
    vs[low] = (
        2.0
        / numpy.sqrt(numpy.pi)
        * (special.dawsn(Z[low]) - E[low] * special.dawsn(Zp[low]))
    )
    vs[high] = -1.0j * (special.wofz(Z[high]) - E[high] * special.wofz(Zp[high]))
    # varsigma at the position itself rather than at |y|
    vs = numpy.where(z.imag < 0.0, numpy.conj(vs), vs)
    if not hess:
        alpha = (
            kappa0 * numpy.sqrt(2.0 * numpy.pi * s2 / (1.0 - q2)) * numpy.conj(vs) * rot
        )
        return [alpha.real, alpha.imag]
    kappa = kappa0 * E
    gamma = (
        -numpy.conj(
            (1.0 + q2) * kappa
            - 2.0 * q * kappa0
            + 2.0 * numpy.sqrt(numpy.pi) * q * kappa0 * scale * z * vs
        )
        / (1.0 - q2)
        * rot**2.0
    )
    return [kappa + gamma.real, gamma.imag, kappa - gamma.real]


def _checked_gaussians(pots, x, y, nu, hess):
    # The closed form for the components that have one; the far-field
    # series and the integral over u for the others
    closed = [_gaussian_closed_form(pot, x, y, hess) for pot in pots]
    rest = [pot for pot, c in zip(pots, closed) if c is None]
    total = [numpy.zeros(x.shape) for _ in range(3 if hess else 2)]
    for c in closed:
        if c is not None:
            total = [t + cc for t, cc in zip(total, c)]
    if len(rest) == 0:
        return total
    far, farnorm, near = _gaussian_far_field(rest, x, y, hess)
    out, norm = _gaussian_kernel(rest, x, y, nu, hess, near=near)
    # Three quarters of the nodes rather than half: half of the default is
    # too few for flat, nearly edge-on Gaussians where the default itself
    # is accurate
    fewer, _ = _gaussian_kernel(rest, x, y, (3 * nu) // 4, hess, near=near)
    _warn_if_not_converged(
        out, [norm + farnorm], {"nu": fewer}, fewer="using three quarters of the nodes"
    )
    return [o + f + t for o, f, t in zip(out, far, total)]


def _checked_sum(pots, x, y, nu, n, hess):
    # All Gaussian components in one call of the Gaussian kernel (a single
    # Gaussian is a batch of one), every other component by itself; grouped
    # by class only
    gaussians = [pot for pot in pots if type(pot) is TriaxialGaussianPotential]
    others = [pot for pot in pots if type(pot) is not TriaxialGaussianPotential]
    out = [numpy.zeros(x.shape) for _ in range(3 if hess else 2)]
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


# Closed forms of the elliptical NFW and Hernquist lenses (_elliptical_nfw,
# _elliptical_hernquist): within this distance of a focus of the scale
# ellipse, in units of its semi-major axis, the forms that are regular at
# the foci are used instead of the direct ones
_NFW_FOCUS = 0.1


def _elliptical_nfw(pot, x, y, hess, any_profile=False):
    """
    Deflection or Hessian in closed form of a component with an NFW profile whose projection is not circular.

    Parameters
    ----------
    pot : TriaxialNFWPotential
        Component with an NFW profile.
    x, y : numpy.ndarray
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.
    any_profile : bool, optional
        If True, compute the NFW lens with the amplitude, scale and shape of pot whatever its profile (for the potential of the Hernquist lens).

    Returns
    -------
    list or None
        [alpha_x, alpha_y] or [psi_xx, psi_xy, psi_yy]; None for another profile or a circular projection.

    Notes
    -----
    Heyrovsky & Karamazov (2024; A&A 690, A19) give the deflection and the shear of a lens with convergence kappa(a) = 2 kappa_s (1-F[a]) / (a^2-1), a^2 = x1^2 + x2^2 / (1-e^2), in terms of

    f1 = F(a) / sqrt(1-e^2) ,  f2 = ln(sqrt[x1^2+x2^2] / [1 + sqrt(1-e^2)]) ,  f3 = arctan(x1 x2 [1 - sqrt(1-e^2)] / [x1^2 sqrt(1-e^2) + x2^2])    (eq. 32)

    as their eqs. 30 and 31 (deflection) and 35 and 36 (shear), with positions in units of the projected scale semi-major axis and the major axis along x1. They are implemented as printed, except that

    - F and kappa near a = 1 come from their series in a^2-1, and the function f0 of the shear (eq. 37), which is 0/0 at a = 1 as printed, is written as f0 = 1 - sqrt(1-e^2)/2 + (1 - e^2 x1^2) kappa / (4 sqrt[1-e^2] kappa_s), which is the same function (not in the paper).
    - Near the foci (+-e, 0) the expressions are differences of terms that are larger by (focus distance)^-2 for the deflection and ^-3 for the shear (measured: 2e-16 / d^2 and 3e-15 / d^3), so within _NFW_FOCUS of a focus a form that is regular there is used instead (_elliptical_regular). The paper gives the values at the foci (its App. B) but not near them.

    Measured against the integral over u with 256 nodes, from 1e-6 to 1e4 scale lengths: deflection 2e-14 to 2e-13, Hessian 3e-13 to 2e-12, for axis ratios 0.95 to 0.3. For 10,000 positions the deflection takes 2 ms and the Hessian 3 ms, against 0.17 s and 0.32 s for the integral with its convergence check.

    - 2026-12-24 - Written - Bovy (UofT)

    """
    if not (any_profile or issubclass(_kind(pot), TriaxialNFWPotential)):
        return None
    P, mean, diff, q2 = _gaussian_shape(pot)
    if diff == 0.0:
        return None
    _, prefac = _projected_shape(pot)
    kappas = 4.0 * numpy.pi * pot._amp * prefac * pot.a
    q, e2 = numpy.sqrt(q2), 1.0 - q2
    e = numpy.sqrt(e2)
    major = pot.a * numpy.sqrt(mean + diff)
    rot = numpy.exp(0.5j * numpy.arctan2(2.0 * P[0, 1], P[0, 0] - P[1, 1]))
    z = (x + 1j * y) * numpy.conj(rot) / major
    x1, x2 = z.real, z.imag
    x12, x22 = x1**2.0, x2**2.0
    r2 = x12 + x22
    # kappa / kappa_s and F on the ellipse through the position
    a = numpy.sqrt(x12 + x22 / q2)
    u = (a - 1.0) * (a + 1.0)
    near = numpy.fabs(u) < _SERIES_EMAX
    un = numpy.where(near, u, 0.0)
    kappa = 2.0 * numpy.where(
        near,
        _series(_NFW_COEFFS, un, False),
        (1.0 - _arcfunc(numpy.where(near, 2.0, a))) / numpy.where(near, 1.0, u),
    )
    F = numpy.where(
        near,
        _series(_ARCFUNC_COEFFS, un, False),
        _arcfunc(numpy.where(near, 2.0, a)),
    )
    f1 = F / q
    f2 = numpy.log(numpy.sqrt(r2) / (1.0 + q))
    f3 = numpy.arctan(x1 * x2 * (1.0 - q) / (x12 * q + x22))
    D1, D2 = (x1 - e) ** 2.0 + x22, (x1 + e) ** 2.0 + x22
    focus = numpy.minimum(D1, D2) < _NFW_FOCUS**2.0
    D = numpy.where(focus, 1.0, D1 * D2)
    if not hess:
        pre = 4.0 * q / D * kappas * major
        alpha = (
            pre
            * (
                x1 * ((x12 - e2) * (1.0 - e2) + x22 * (1.0 + e2)) * f1
                + x1 * (r2 - e2) * f2
                - x2 * (r2 + e2) * f3
                + 1.0j
                * (
                    x2 * (x12 * (1.0 - 2.0 * e2) + x22 + e2) * f1
                    + x2 * (r2 + e2) * f2
                    + x1 * (r2 - e2) * f3
                )
            )
            * rot
        )
        return _regular_at_foci(
            [alpha.real, alpha.imag], focus, z, q, kappas * major, rot, False, False
        )
    f0 = 1.0 - 0.5 * q + (1.0 - e2 * x12) * kappa / (4.0 * q)
    w, s = x12 - x22 - e2, r2 + e2
    B = w * (r2**2.0 - e2**2.0) - 8.0 * e2 * x12 * x22
    C = s**2.0 - 4.0 * e2 * (x22 + e2)
    gamma = (
        4.0
        * q
        / D**2.0
        * kappas
        * (
            D * w * f0
            + (
                2.0 * e2 * (x12 - 1.0) * (w**2.0 - 4.0 * x12 * x22)
                - w**3.0 * (3.0 + e2) / 2.0
                + 6.0 * x12 * x22 * (e2 - 1.0) * w
            )
            * f1
            - B * f2
            + 2.0 * x1 * x2 * C * f3
            + 1.0j
            * (
                2.0 * x1 * x2 * D * f0
                + x1
                * x2
                * (
                    s
                    * (
                        (5.0 * e2 - 3.0) * x12
                        - 3.0 * (1.0 + e2) * x22
                        + (5.0 - 3.0 * e2) * e2
                    )
                    - 4.0 * e2 * x12 * (1.0 + e2)
                )
                * f1
                - 2.0 * x1 * x2 * C * f2
                - B * f3
            )
        )
        * rot**2.0
    )
    kappa = kappas * kappa
    return _regular_at_foci(
        [kappa + gamma.real, gamma.imag, kappa - gamma.real],
        focus,
        z,
        q,
        kappas,
        rot,
        True,
        False,
    )


# E = (1 - a^2 F) / (a^2-1) = sum_k _HERNQUIST_E_COEFFS[k] e^k with e = a^2-1,
# and (2 F + 3 E) / e, which is 0/0 at a = 1 (see _elliptical_hernquist)
_HERNQUIST_E_COEFFS = -2.0 * (-1.0) ** _KS / ((2.0 * _KS + 1.0) * (2.0 * _KS + 3.0))
_HERNQUIST_DE_COEFFS = (
    -4.0 * (-1.0) ** _KS * (_KS + 1.0) / ((2.0 * _KS + 3.0) * (2.0 * _KS + 5.0))
)


def _elliptical_hernquist(pot, x, y, hess):
    """
    Deflection or Hessian in closed form of a component with a Hernquist profile whose projection is not circular.

    Parameters
    ----------
    pot : TriaxialHernquistPotential
        Component with a Hernquist profile.
    x, y : numpy.ndarray
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.

    Returns
    -------
    list or None
        [alpha_x, alpha_y] or [psi_xx, psi_xy, psi_yy]; None for another profile or a circular projection.

    Notes
    -----
    Not from a paper: derived for galpy from the deflection of the elliptical NFW lens of Heyrovsky & Karamazov (2024; A&A 690, A19), which in complex form (their eq. 25) is, with z = x1 + i x2 in units of the projected scale semi-major axis, major axis along x1, axis ratio q, e^2 = 1 - q^2, a^2 = x1^2 + x2^2 / q^2, and convergence 2 kappa_s (1-F[a]) / (a^2-1),

    alpha_1 - i alpha_2 = 4 q kappa_s z B / (z^2 - e^2) ,  B = S F(a) + ln(a / [1+S]) ,  S = (q x1 + i x2 / q) / z .

    The density of the Hernquist profile, 1 / (m [m+s]^3) for a scale s, is -1/2 times the derivative with respect to s of that of the NFW profile, 1 / (m [m+s]^2), and the lensing quantities are linear in the density. With every length in units of s this gives, for the lens with convergence kappa_h ([2+a^2] F - 3) / (a^2-1)^2, the deflection (1 + x.grad) / 2 of the NFW one,

    alpha_1 - i alpha_2 = 2 q kappa_h z / w [1 + S E - 2 e^2 B / w] ,  w = z^2 - e^2 ,  E = (1 - a^2 F) / (a^2-1) ,

    and the shear as its derivative with respect to z,

    gamma_1 - i gamma_2 = 2 q kappa_h { -(z^2+e^2) (1 + S E) / w^2 + z / w (S_z E + S E' a_z) + 2 e^2 (3 z^2+e^2) B / w^3 - 2 e^2 z B_z / w^2 } ,

    with a_z = (x1 - i x2 / q^2) / (2 a), S_z = ([q + 1/q] / 2 - S) / z, E' = -a (2 F + 3 E) / (a^2-1) and B_z = S_z F + (S E + 1) a_z / a - S_z / (1+S). (Derived for this module and checked against the one-dimensional integrals of Keeton 2001 at 30 digits; checked again against galpy's integral, see below.) F, E and E' / a come from their series in a^2-1 near a = 1. As for the NFW lens, the expressions lose digits near the foci (+-e, 0); within _NFW_FOCUS of a focus a form that is regular there is used (_elliptical_regular).

    Measured against the integral over u with 512 nodes, from 1e-4 to 1e4 scale lengths for axis ratios 0.9 to 0.2: deflection 1e-14 to 5e-14, Hessian 1e-13 to 4e-13.

    - 2026-12-24 - Written - Bovy (UofT)

    """
    if not issubclass(_kind(pot), TriaxialHernquistPotential):
        return None
    P, mean, diff, q2 = _gaussian_shape(pot)
    if diff == 0.0:
        return None
    _, prefac = _projected_shape(pot)
    kappah = 4.0 * numpy.pi * pot._amp * prefac * pot.a
    q, e2 = numpy.sqrt(q2), 1.0 - q2
    major = pot.a * numpy.sqrt(mean + diff)
    rot = numpy.exp(0.5j * numpy.arctan2(2.0 * P[0, 1], P[0, 0] - P[1, 1]))
    z = (x + 1j * y) * numpy.conj(rot) / major
    # (a complex division by nan warns, which a position that is not a
    # number did not do before there was a closed form)
    nan = numpy.isnan(z)
    z = numpy.where(nan, 3.0, z)
    x1, x2 = z.real, z.imag
    a = numpy.sqrt(x1**2.0 + x2**2.0 / q2)
    u = (a - 1.0) * (a + 1.0)
    near = numpy.fabs(u) < _SERIES_EMAX
    un, uf = numpy.where(near, u, 0.0), numpy.where(near, 1.0, u)
    Ff = _arcfunc(numpy.where(near, 2.0, a))
    F = numpy.where(near, _series(_ARCFUNC_COEFFS, un, False), Ff)
    E = numpy.where(
        near, _series(_HERNQUIST_E_COEFFS, un, False), (1.0 - a**2.0 * Ff) / uf
    )
    e = numpy.sqrt(e2)
    D1, D2 = (x1 - e) ** 2.0 + x2**2.0, (x1 + e) ** 2.0 + x2**2.0
    focus = numpy.minimum(D1, D2) < _NFW_FOCUS**2.0
    zall, z = z, numpy.where(focus, 2.0, z)
    S = (q * z.real + 1j * z.imag / q) / z
    w = z**2.0 - e2
    B = S * F + numpy.log(a / (1.0 + S))
    if not hess:
        alpha = (
            2.0
            * q
            * kappah
            * major
            * numpy.conj(z / w * (1.0 + S * E - 2.0 * e2 * B / w))
            * rot
        )
        return _regular_at_foci(
            [numpy.where(nan, numpy.nan, o) for o in (alpha.real, alpha.imag)],
            focus,
            zall,
            q,
            kappah * major,
            rot,
            False,
            True,
        )
    # E' / a
    dE = -numpy.where(
        near,
        _series(_HERNQUIST_DE_COEFFS, un, False),
        (2.0 * Ff + 3.0 * (1.0 - a**2.0 * Ff) / uf) / uf,
    )
    kappa = kappah * numpy.where(
        near,
        _series(_HERNQUIST_COEFFS, un, False),
        ((3.0 + uf) * Ff - 3.0) / uf**2.0,
    )
    # a a_z, and S_z
    aaz = 0.5 * (z.real - 1j * z.imag / q2)
    Sz = (0.5 * (q + 1.0 / q) - S) / z
    Bz = Sz * F + (S * E + 1.0) * aaz / a**2.0 - Sz / (1.0 + S)
    gamma = (
        2.0
        * q
        * kappah
        * numpy.conj(
            -(z**2.0 + e2) * (1.0 + S * E) / w**2.0
            + z / w * (Sz * E + S * dE * aaz)
            + 2.0 * e2 * (3.0 * z**2.0 + e2) * B / w**3.0
            - 2.0 * e2 * z * Bz / w**2.0
        )
        * rot**2.0
    )
    return _regular_at_foci(
        [
            numpy.where(nan, numpy.nan, o)
            for o in (kappa + gamma.real, gamma.imag, kappa - gamma.real)
        ],
        focus,
        zall,
        q,
        kappah,
        rot,
        True,
        True,
    )


# Nodes and weights on [0,1] of the integral for the forms that are regular
# at the foci (see _elliptical_regular)
_FOCUS_NODES, _FOCUS_WEIGHTS = numpy.polynomial.legendre.leggauss(48)
_FOCUS_NODES, _FOCUS_WEIGHTS = 0.5 * (_FOCUS_NODES + 1.0), 0.5 * _FOCUS_WEIGHTS


def _elliptical_regular(z, q, hess, hernquist):
    """
    Deflection or shear of an elliptical NFW or Hernquist lens from an expression that is regular at the foci.

    Parameters
    ----------
    z : numpy.ndarray
        Complex positions x1 + i x2 in units of the projected scale semi-major axis, with the major axis along x1 (one-dimensional array).
    q : float
        Projected axis ratio.
    hess : bool
        If True, return the convergence and the shear instead of the deflection.
    hernquist : bool
        Hernquist instead of NFW profile.

    Returns
    -------
    numpy.ndarray or tuple
        alpha_1 - i alpha_2, or (kappa, gamma_1 - i gamma_2), for kappa_s = 1 (NFW: kappa = 2 [1-F] / [a^2-1]) or kappa_h = 1 (Hernquist: kappa = ([2+a^2] F - 3) / [a^2-1]^2).

    Notes
    -----
    Not from a paper. The deflection of the elliptical NFW lens, alpha_1 - i alpha_2 = 4 q kappa_s z B / (z^2 - e^2) with B = S F(a) + ln(a / [1+S]) and S = (q x1 + i x2 / q) / z (Heyrovsky & Karamazov 2024, eq. 25), is 0/0 at the foci z = +-e, where B = 0. With c = 1 - a^2, z^2 - e^2 = z^2 (S^2 - c) / a^2 and

    B / (S^2 - c) = C(S, c) = int_0^1 dt t / ([1 + S t] [1 - c t^2])

    (both sides are sum_ik (-S)^i c^k / (i + 2k + 2); derived for this module), in which nothing is 0/0 at the foci or on the scale ellipse and which is differentiable there. Then

    alpha_1 - i alpha_2 = 4 q kappa_s a^2 C / z   (NFW) ,   4 q kappa_h a^2 (C - a^2 C_c) / z   (Hernquist; (1 + x.grad) / 2 of the NFW one, see _elliptical_hernquist),

    and the shear is the derivative with respect to z at fixed conj(z), with S_z = ([q + 1/q]/2 - S) / z, c_z = -2 a a_z, a a_z = (x1 - i x2/q^2) / 2 and the derivatives of C with respect to S and c, which are the same integral with further powers of t, 1 / (1 + S t) and 1 / (1 - c t^2).

    The integral: 1 / (1 - c t^2) is peaked at t = 1 for small a, so 1 - t = (a^2/2) (e^s - 1) with Gauss-Legendre nodes in s on [0, ln(1 + 2/a^2)], and 1 - c t^2 = a^2 + c (1-t) (1+t). With 48 nodes, measured against 90 digits at 1e-10 to 0.1 from a focus and within 1e-14 to 0.1 of the scale ellipse next to a focus: 5e-15 (deflection) and 1e-14 to 4e-14 (Hessian) for axis ratios from 0.01 up. The range of s grows as ln(1/a^2) and the 48 nodes are not enough for small a (1e-13 at a = 1e-5, 1e-10 at 1e-10, 6e-5 at 1e-150), which is within reach of the foci only for nearly round lenses: those use _elliptical_regular_closed.

    - 2026-12-24 - Written - Bovy (UofT)

    """
    a2 = z.real**2.0 + (z.imag / q) ** 2.0
    c = 1.0 - a2
    S = (q * z.real + 1j * z.imag / q) / z
    smax = numpy.log1p(2.0 / a2)
    s = _FOCUS_NODES * smax[..., None]
    # 1 - t, t and the weights of dt
    omt = 0.5 * a2[..., None] * numpy.expm1(s)
    t = 1.0 - omt
    w = _FOCUS_WEIGHTS * (0.5 * a2 * smax)[..., None] * numpy.exp(s)
    A = 1.0 / (1.0 + S[..., None] * t)
    D = 1.0 / (a2[..., None] + c[..., None] * omt * (2.0 - omt))

    def integral(k, i, j):
        return numpy.sum(w * t**k * A**i * D**j, axis=-1)

    C, Cc = integral(1, 1, 1), integral(3, 1, 2)
    N = C - a2 * Cc if hernquist else C
    alpha = 4.0 * q * a2 * N / z
    if not hess:
        return alpha
    aaz = 0.5 * (z.real - 1j * z.imag / q**2.0)
    Sz = (0.5 * (q + 1.0 / q) - S) / z
    cz = -2.0 * aaz
    CS = -integral(2, 2, 1)
    Nz = CS * Sz + Cc * cz
    F = _arcfunc_all(numpy.sqrt(a2))
    if hernquist:
        CSc, Ccc = -integral(4, 2, 2), 2.0 * integral(5, 1, 3)
        Nz = Nz - 2.0 * aaz * Cc - a2 * (CSc * Sz + Ccc * cz)
        kappa = F[2]
    else:
        kappa = 2.0 * F[1]
    gamma = 4.0 * q * (2.0 * aaz * N / z - a2 * N / z**2.0 + a2 / z * Nz)
    return kappa, gamma


def _arcfunc_all(a):
    # F(a), (1 - F) / (a^2-1) and ([2+a^2] F - 3) / (a^2-1)^2, from their
    # series near a = 1
    u = (a - 1.0) * (a + 1.0)
    near = numpy.fabs(u) < _SERIES_EMAX
    un, uf = numpy.where(near, u, 0.0), numpy.where(near, 1.0, u)
    Ff = _arcfunc(numpy.where(near, 2.0, a))
    return (
        numpy.where(near, _series(_ARCFUNC_COEFFS, un, False), Ff),
        numpy.where(near, _series(_NFW_COEFFS, un, False), (1.0 - Ff) / uf),
        numpy.where(
            near,
            _series(_HERNQUIST_COEFFS, un, False),
            ((3.0 + uf) * Ff - 3.0) / uf**2.0,
        ),
    )


# Series of R(d) = (d - ln[1+d] - d^2/2) / d^3 and of the derivative of
# L(d) = ln(1+d) / d, and where they are used, for the closed forms that are
# regular at the foci (see _elliptical_regular_closed), which are used for
# axis ratios above _REGULAR_CLOSED_QMIN (foci within 0.2 of the center)
_KL = numpy.arange(20)
_LOG1P_R_COEFFS = -((-1.0) ** _KL) / (_KL + 3.0)
_LOG1P_DL_COEFFS = -((-1.0) ** _KL) * (_KL + 1.0) / (_KL + 2.0)
_LOG1P_SERIES_MAX = 0.1
_REGULAR_CLOSED_QMIN = 0.98


def _elliptical_regular_closed(z, q, hess, hernquist):
    """
    Deflection or shear of an elliptical NFW or Hernquist lens from closed-form expressions that are regular at the foci, for nearly round lenses.

    Parameters
    ----------
    z : numpy.ndarray
        Complex positions x1 + i x2 in units of the projected scale semi-major axis, with the major axis along x1.
    q : float
        Projected axis ratio.
    hess : bool
        If True, return the convergence and the shear instead of the deflection.
    hernquist : bool
        Hernquist instead of NFW profile.

    Returns
    -------
    numpy.ndarray or tuple
        alpha_1 - i alpha_2, or (kappa, gamma_1 - i gamma_2), for kappa_s = 1 (NFW: kappa = 2 [1-F] / [a^2-1]) or kappa_h = 1 (Hernquist: kappa = ([2+a^2] F - 3) / [a^2-1]^2).

    Notes
    -----
    Not from a paper. The deflection of the elliptical NFW lens, alpha_1 - i alpha_2 = 4 q kappa_s z B / (z^2 - e^2) with B = S F(a) + ln(a / [1+S]) and S = (q x1 + i x2 / q) / z (Heyrovsky & Karamazov 2024, eq. 25), is 0/0 at the foci z = +-e, where B = 0. With g = sqrt(1 - a^2) (i sqrt[a^2-1] for a > 1), T = S + g and d = (S - g) / (1 + g), for which z^2 - e^2 = z^2 T (S - g) / a^2 and d = 0 at the foci, it is the same as

    alpha_1 - i alpha_2 = 4 q kappa_s a^2 G / (z T) ,  G = F(a) - L(d) / (1+g) ,  L(d) = ln(1+d) / d ,

    in which nothing cancels at the foci. Applying (1 + x.grad) / 2 (see _elliptical_hernquist) gives the Hernquist lens,

    alpha_1 - i alpha_2 = 2 q kappa_h a^2 N / (z T) ,  N = h W / T + Phi - F - 2 (1 - S^2) M(d) / (T [1+g]^2) ,

    with Phi = (F-1) / (1-a^2), h = g Phi + 1 / (1+g), W = 1 + 2 g S + g^2 and M(d) = (d - ln[1+d]) / d^2. (Derived for this module and checked at 60 digits; checked independently at 50 digits: d[alpha_1 - i alpha_2]/d conj(z) = kappa.) M comes from M = 1/2 + d R(d) with the series of R for small |d|, and F - 1 = g^2 Phi, so that G = g^2 Phi + (g + d M) / (1+g).

    The shear is the derivative with respect to z at fixed conj(z), by the chain rule through a, S, g and d, with a_z = (x1 - i x2/q^2) / (2 a), S_z = ([q + 1/q]/2 - S) / z and g_z = -a a_z / g. The last one is infinite on the scale ellipse, where g = 0, but the terms that multiply it add up to g times a regular function, which is used in that form (the algebra for the Hernquist lens with sympy): for the NFW lens

    gamma_1 - i gamma_2 = (alpha_1 - i alpha_2) (2 a_z / a - 1/z - S_z / T) + 4 q kappa_s a^2 / (z T) [F_z - L'(d) S_z / (1+g)^2 - a a_z C_N] ,  C_N = (-g Phi + [2 d R - g] / [1+g]^2) / T ,

    and for the Hernquist lens the same with 2 q kappa_h, N_z at fixed g instead of the first two terms in the brackets, and

    C_H = 2 (Phi [1+g]^3 [2 S^2 + 2 S g + g^2 - 1] - 4 R [1 - S^2] + [1 - g^2] [S - 1]) / (T^2 [1+g]^3) .

    These are used for nearly round lenses only (axis ratio > _REGULAR_CLOSED_QMIN), for which the neighborhood of the foci includes the center, where the integral of _elliptical_regular needs many nodes, and stays far from the scale ellipse. For flat lenses terms of N cancel near the foci (measured for the Hernquist lens: 4e-12 / 4e-10 in deflection / Hessian at an axis ratio of 0.1, 6e-11 / 4e-9 at 0.01), which the integral does not have. Measured for axis ratios from _REGULAR_CLOSED_QMIN to 1 - 1e-12: see the pull request and the tests.

    - 2026-12-24 - Written - Bovy (UofT)

    """
    a = numpy.sqrt(z.real**2.0 + (z.imag / q) ** 2.0)
    u = (a - 1.0) * (a + 1.0)
    S = (q * z.real + 1j * z.imag / q) / z
    g = numpy.sqrt(-u + 0.0j)
    near = numpy.fabs(u) < _SERIES_EMAX
    un, uf = numpy.where(near, u, 0.0), numpy.where(near, 1.0, u)
    Ff = _arcfunc(numpy.where(near, 2.0, a))
    F = numpy.where(near, _series(_ARCFUNC_COEFFS, un, False), Ff)
    Phi = numpy.where(near, _series(_NFW_COEFFS, un, False), (1.0 - Ff) / uf)
    d = (S - g) / (1.0 + g)
    small = numpy.absolute(d) < _LOG1P_SERIES_MAX
    ds, df = numpy.where(small, d, 0.0), numpy.where(small, 1.0, d)
    log = numpy.log(1.0 + df)
    R = numpy.where(
        small,
        _series(_LOG1P_R_COEFFS, ds, False),
        ((df - log) / df**2.0 - 0.5) / df,
    )
    M = 0.5 + d * R
    T = S + g
    if hernquist:
        W = 1.0 + 2.0 * g * S + g**2.0
        h = g * Phi + 1.0 / (1.0 + g)
        om = (1.0 - q**2.0) * (a / z) ** 2.0
        N = h * W / T + Phi - F - 2.0 * om * M / (T * (1.0 + g) ** 2.0)
        alpha = 2.0 * q * a**2.0 * N / (z * T)
    else:
        alpha = 4.0 * q * a**2.0 * (g**2.0 * Phi + (g + d * M) / (1.0 + g)) / (z * T)
    if not hess:
        return alpha
    az = (z.real - 1j * z.imag / q**2.0) / (2.0 * a)
    Sz = (0.5 * (q + 1.0 / q) - S) / z
    Fz = (Phi - F) / a * az
    common = 2.0 * az / a - 1.0 / z - Sz / T
    if not hernquist:
        Lp = numpy.where(
            small,
            _series(_LOG1P_DL_COEFFS, ds, False),
            (1.0 / (1.0 + df) - log / df) / df,
        )
        CN = (-g * Phi + (2.0 * d * R - g) / (1.0 + g) ** 2.0) / T
        gamma = alpha * common + 4.0 * q * a**2.0 / (z * T) * (
            Fz - Lp * Sz / (1.0 + g) ** 2.0 - a * az * CN
        )
        return 2.0 * Phi, gamma
    kappa = numpy.where(
        near, _series(_HERNQUIST_COEFFS, un, False), ((3.0 + uf) * Ff - 3.0) / uf**2.0
    )
    # M'(d) from (1+d) M' = -1 - 2 R (1+d)
    Mp = -1.0 / (1.0 + d) - 2.0 * R
    Phiz = (kappa - 2.0 * Phi) * az / a
    Nz = (
        g * Phiz * W / T
        + 2.0 * h * g * Sz / T
        - h * W * Sz / T**2.0
        + Phiz
        - Fz
        - 2.0
        / (T * (1.0 + g) ** 2.0)
        * (-2.0 * S * Sz * M + om * Mp * Sz / (1.0 + g) - om * M * Sz / T)
    )
    CH = (
        2.0
        * (
            Phi * (1.0 + g) ** 3.0 * (2.0 * S**2.0 + 2.0 * S * g + g**2.0 - 1.0)
            - 4.0 * R * om
            + (1.0 - g**2.0) * (S - 1.0)
        )
        / (T**2.0 * (1.0 + g) ** 3.0)
    )
    gamma = alpha * common + 2.0 * q * a**2.0 / (z * T) * (Nz - a * az * CH)
    return kappa, gamma


def _regular_at_foci(out, focus, z, q, scale, rot, hess, hernquist):
    # Replace the results of the direct closed forms at the positions near
    # the foci by those of a form that is regular there: an integral, or
    # for nearly round lenses closed forms
    if not numpy.any(focus):
        return out
    out = [numpy.array(o) for o in out]
    regular = (
        _elliptical_regular_closed if q > _REGULAR_CLOSED_QMIN else _elliptical_regular
    )
    if hess:
        kappa, gamma = regular(z[focus], q, True, hernquist)
        gamma = numpy.conj(gamma) * rot**2.0
        new = [kappa + gamma.real, gamma.imag, kappa - gamma.real]
    else:
        alpha = numpy.conj(regular(z[focus], q, False, hernquist)) * rot
        new = [alpha.real, alpha.imag]
    for o, v in zip(out, new):
        o[focus] = scale * v
    return out


# Closed form of the elliptical lens with rho = 1 / [m (m + a)]
# (_generator_bracket): the series of the Legendre chi function,
# chi2(u) = sum_k u^(2k+1) / (2k+1)^2, used inside |u| <= 0.5; the size of a
# reduced argument below which an argument counts as near +-1; the size of
# 1 - b+ below which the paired forms are used; and the Gauss-Legendre rule
# of the one form that integrates artanh(u)/u along a step
_CHI2_COEFFS = 1.0 / (2.0 * numpy.arange(28) + 1.0) ** 2.0
_CHI2_SMALL = 0.5
# Coefficients -(2^(2k) - 2) B_2k / [(2k)! 2 (2k+1)] of chi2(u) = X sum_k c_k
# X^(2k), X = 2 artanh(u) (see _chi2), and the largest |X| for which the 44
# terms are used (they reach 1e-17 there)
_CHI2_ARTANH = 2.0
_CHI2_ARTANH_COEFFS = (
    0.5,
    -0.027777777777777776,
    0.0019444444444444444,
    -0.0001464474678760393,
    1.1665931804820694e-05,
    -9.69820256436418e-07,
    8.32056708761023e-08,
    -7.30775711485588e-09,
    6.533509074682475e-10,
    -5.923072314623123e-11,
    5.429787549337669e-12,
    -5.023135126303688e-13,
    4.6823408057863895e-14,
    -4.392780869128194e-15,
    4.1438646817650617e-16,
    -3.9277345135200514e-17,
    3.738437580860984e-18,
    -3.571381824044352e-19,
    3.422968156306642e-20,
    -3.290335859312763e-21,
    3.171182495132924e-22,
    -3.0636340749002114e-23,
    2.966149849063435e-24,
    -2.8774514064988874e-25,
    2.796469137112175e-26,
    -2.7223012914867045e-27,
    2.6541823100583757e-28,
    -2.591458062301174e-29,
    2.5335662987282234e-30,
    -2.4800210787692166e-31,
    2.4304002620281676e-32,
    -2.3843353821704522e-33,
    2.3415033902576012e-34,
    -2.3016198768991118e-35,
    2.264433473171599e-36,
    -2.229721197872432e-37,
    2.1972845696191877e-38,
    -2.1669463410238452e-39,
    2.1385477418373594e-40,
    -2.1119461408674632e-41,
    2.087013054289277e-42,
    -2.0636324419211577e-43,
    2.0416992440363413e-44,
    -2.02111812000361e-45,
)
_GENERATOR_REDUCED = 0.4
_GENERATOR_PAIRED = 0.1
_GENERATOR_GL = numpy.polynomial.legendre.leggauss(8)


def _clog1p(d):
    # ln(1 + d) of a complex d, accurate for small |d| (see _dilog)
    return 0.5 * numpy.log1p(
        d.real * (2.0 + d.real) + d.imag * d.imag
    ) + 1j * numpy.arctan2(d.imag, 1.0 + d.real)


def _chi2_series(u):
    # chi2(u), |u| <= _CHI2_SMALL
    w = u * u
    out = numpy.full_like(w, _CHI2_COEFFS[-1])
    for c in _CHI2_COEFFS[-2::-1]:
        out = out * w + c
    return u * out


def _chi2_step(t, delta):
    # chi2(t + delta) - chi2(t) for |t|, |t + delta| <= _CHI2_SMALL, as
    # delta times the divided difference of the series, which does not
    # subtract the two values
    w1 = t * t
    dw = delta * (2.0 * t + delta)
    w2 = w1 + dw
    b = numpy.full_like(w1, _CHI2_COEFFS[-1])
    d = numpy.zeros_like(w1)
    for c in _CHI2_COEFFS[-2::-1]:
        d = d * w1 + b
        b = b * w2 + c
    return delta * b + t * dw * d


def _chi2_path(u, step):
    # chi2(u + step) - chi2(u) as the integral of artanh(t)/t along the
    # straight step, for a step that is short compared to the distance of
    # u from +-1 (where the integrand has its logarithmic singularities)
    integral = numpy.zeros_like(u)
    for xk, wk in zip(*_GENERATOR_GL):
        t = u + 0.5 * step * (1.0 + xk)
        integral = integral + wk * 0.5 * (_clog1p(t) - _clog1p(-t)) / t
    return 0.5 * step * integral


def _chi2(u):
    # Legendre chi function chi2(u) = [Li2(u) - Li2(-u)] / 2:
    # - |u| <= _CHI2_SMALL: its power series;
    # - otherwise, for |u| <= 1: chi2(u) = (1/2) int_0^X y / sinh(y) dy with
    #   X = 2 artanh(u), as the series of y / sinh(y) = sum_k -(2^(2k) - 2)
    #   B_2k y^(2k) / (2k)! integrated term by term, which converges for
    #   |X| < pi; used for |X| <= _CHI2_ARTANH (the arguments that
    #   _chi2_reduced leaves have |X| < 1.82);
    # - |u| > 1: chi2(u) = pi^2/4 +- (i pi / 2) ln(u) - chi2(1/u), + in the
    #   upper half plane and on the real axis, - in the lower (the
    #   derivative of chi2(u) + chi2(1/u) is [artanh(u) - artanh(1/u)] / u =
    #   +- i pi / (2 u), and the sum vanishes at u = +- i);
    # - anything left: from two dilogarithms
    out = numpy.empty_like(u)
    small = numpy.abs(u) <= _CHI2_SMALL
    out[small] = _chi2_series(u[small])
    big = ~small
    if not big.any():
        return out
    ub = u[big]
    inv = numpy.abs(ub) > 1.0
    v = numpy.where(inv, 1.0 / ub, ub)
    res = numpy.empty_like(v)
    vsmall = numpy.abs(v) <= _CHI2_SMALL
    res[vsmall] = _chi2_series(v[vsmall])
    vv = v[~vsmall]
    X = _clog1p(vv) - _clog1p(-vv)
    X2 = X * X
    acc = numpy.zeros_like(X)
    for c in _CHI2_ARTANH_COEFFS[::-1]:
        acc = acc * X2 + c
    res[~vsmall] = X * acc
    res = numpy.where(
        inv,
        numpy.pi**2 / 4.0
        + numpy.where(ub.imag >= 0.0, 0.5j, -0.5j) * numpy.pi * numpy.log(ub)
        - res,
        res,
    )
    far = numpy.zeros(v.shape, dtype=bool)
    far[~vsmall] = numpy.abs(X) > _CHI2_ARTANH
    if far.any():
        res[far] = 0.5 * (_dilog(ub[far]) - _dilog(-ub[far]))
    out[big] = res
    return out


def _chi2_reduced(x, om, op):
    # chi2(x) = n pi^2/8 + rem, from x, 1 - x and 1 + x: near x = 1 and
    # x = -1 through chi2(x) + chi2(t) = pi^2/8 + ln(x) ln(1/t) / 2 with
    # t = (1-x)/(1+x) (Lewin 1981, eq. 1.67) and chi2(-x) = -chi2(x)
    n = numpy.zeros(x.shape, dtype=int)
    rem = numpy.empty_like(x)
    with numpy.errstate(divide="ignore", invalid="ignore", over="ignore"):
        tp, tm = om / op, op / om
    plus = numpy.abs(tp) < _GENERATOR_REDUCED
    minus = ~plus & (numpy.abs(tm) < _GENERATOR_REDUCED)
    neither = ~plus & ~minus
    n[plus], n[minus] = 1, -1
    rem[plus] = -0.5 * _clog1p(-om[plus]) * numpy.log(tp[plus]) - _chi2_series(tp[plus])
    rem[minus] = 0.5 * _clog1p(-op[minus]) * numpy.log(tm[minus]) + _chi2_series(
        tm[minus]
    )
    rem[neither] = _chi2(x[neither])
    return n, rem


def _generator_bracket(z, q, isothermal=False):
    """
    The combination of Legendre chi functions of the closed-form deflection of the elliptical lens with rho = 1 / [m (m + a)].

    Parameters
    ----------
    z : numpy.ndarray
        Complex positions x1 + i x2 in units of the scale semi-major axis, major axis along x1, in the first quadrant (x1, x2 >= 0, not both zero), finite; one-dimensional.
    q : float
        Axis ratio of the projection, 0 < q < 1.
    isothermal : bool, optional
        If True, return instead W = -(i pi / 2) ln([zeta + i S m] / z) - B, the same combination for the singular isothermal lens with kappa = pi / m minus this lens: (4q/S) W is the deflection of the difference, which falls as ln(r) / r while the two terms do not, so that beyond the scale ellipse W is evaluated in forms in which the terms of order one have been cancelled analytically (see the comments in the code; used by _elliptical_jaffe).

    Returns
    -------
    numpy.ndarray
        B = pi^2/8 + chi2(a) - chi2(b+) - chi2(b-), with S = sqrt(1-q^2), zeta = q x1 + i x2 / q, m^2 = x1^2 + x2^2/q^2, w = sqrt(1-m^2) and a = (z-S)/(z+S), b+- = (zeta +- S w)/(z+S). The deflection alpha_x - i alpha_y of the lens with convergence kappa(m) = 2 arccosh(1/m) / sqrt(1-m^2) is (4q/S) B.

    Notes
    -----
    The form of B follows from the deflection integral of a lens with a convergence that is constant on similar ellipses (Bourassa & Kantowski 1975, ApJ 195, 13; Bray 1984, MNRAS 208, 511), alpha* = 2 q int_0^m kappa(m') m' dm' / sqrt(z^2 - S^2 m'^2), and was checked against that integral to 30 digits. As written it cannot be used in double precision: at the centre and for a nearly round lens the four terms are +-pi^2/8 and cancel, to a relative 1/r and 1/(1-q^2). Here

    - each chi2(x) with x near +-1 is written as n pi^2/8 plus a remainder (_chi2_reduced) with 1-x and 1+x formed without a cancellation, and the integers n are summed exactly;
    - the arguments obey a = b+ b- exactly (because zeta^2 + S^2 m^2 = z^2), so that ln(a) = ln(b+) + ln(b-), and for the reduced arguments t = (1-x)/(1+x) that artanh(t_a) = artanh(t_b) + artanh(t_c). Where b+ is near 1 (the centre, a nearly round lens, and large radii) two of the three chi2 are therefore nearly equal: their difference is computed as a short step (_chi2_step) and the large logarithms are combined before they are multiplied.

    Measured against the same expression in arbitrary precision, raised with the cancellation: relative error at most 1e-15 for q from 0.05 to 1-1e-14, radii from 1e-200 to 1e200 scale lengths and directions down to 1e-9 from either axis.

    A Legendre chi function also appears in the deflection of the elliptical broken power-law lens when one of its slopes is two (Du et al. 2020, ApJ 892, 62, eqs. 20 and 21, written there as [Li2(sqrt z) - Li2(-sqrt z)] / [2 sqrt z]); that is a different mass model and its form is not used here.

    - 2026-12-25 - Written - Bovy (UofT)

    """
    S = numpy.sqrt((1.0 - q) * (1.0 + q))
    x1, x2 = z.real, z.imag
    zeta = q * x1 + 1j * x2 / q
    m = numpy.hypot(x1, x2 / q)
    with numpy.errstate(divide="ignore", invalid="ignore", over="ignore"):
        w = numpy.where(
            m <= 1.0,
            numpy.sqrt((1.0 - m) * (1.0 + m) + 0j),
            1j * m * numpy.sqrt((1.0 - 1.0 / m) * (1.0 + 1.0 / m) + 0j),
        )
        # 1 - w without the cancellation at the centre
        omw = m / (1.0 + w) * m
        D = z + S
        zmz = (1.0 - q) * x1 + 1j * x2 * (q - 1.0) / q
        zpz = (1.0 + q) * x1 + 1j * x2 * (q + 1.0) / q
        # 1 - b+, 1 + b+, 1 - b-, 1 + b-
        om_b, op_b = (S * omw + zmz) / D, (zpz + S * (1.0 + w)) / D
        om_c, op_c = (zmz + S * (1.0 + w)) / D, (S * omw + zpz) / D
        tb = om_b / op_b
        tc_p, tc_m = om_c / op_c, op_c / om_c
    paired = (numpy.abs(tb) < _GENERATOR_REDUCED) & (
        numpy.abs(om_b) < _GENERATOR_PAIRED
    )
    centre = paired & (numpy.abs(tc_m) < _GENERATOR_REDUCED)
    outer = paired & (numpy.abs(tc_p) < _GENERATOR_REDUCED)
    between = paired & ~centre & ~outer
    plain = ~paired
    out = numpy.empty_like(z)
    done = numpy.zeros(z.shape, dtype=bool)
    if centre.any():
        # a and b- near -1: t_a = z / S = t_c + delta
        tbi, tc = tb[centre], tc_m[centre]
        delta = tbi * (1.0 - tc * tc) / (1.0 + tbi * tc)
        ta = z[centre] / S
        with numpy.errstate(divide="ignore", invalid="ignore"):
            lr = numpy.where(
                numpy.abs(delta) < 0.5 * numpy.abs(tc),
                _clog1p(delta / tc),
                numpy.log(ta / tc),
            )
        out[centre] = (
            _chi2_step(tc, delta)
            + _chi2_series(tbi)
            + 0.5 * _clog1p(-om_b[centre]) * (numpy.log(ta) + numpy.log(tbi))
            + 0.5 * _clog1p(-op_c[centre]) * lr
        )
    if outer.any():
        # a and b- near 1: t_a = S / z = t_c + delta
        tbi, tc = tb[outer], tc_p[outer]
        ta = S / z[outer]
        lb = _clog1p(-om_b[outer])
        far = numpy.abs(ta) < 0.1 * numpy.abs(tc)
        res = numpy.empty_like(tc)
        near = ~far
        if near.any():
            tbn, tcn, tan = tbi[near], tc[near], ta[near]
            delta = tbn * (1.0 - tcn * tcn) / (1.0 + tbn * tcn)
            with numpy.errstate(divide="ignore", invalid="ignore"):
                lr = numpy.where(
                    numpy.abs(delta) < 0.5 * numpy.abs(tcn),
                    _clog1p(delta / tcn),
                    numpy.log(tan / tcn),
                )
            res[near] = (
                -_chi2_step(tcn, delta)
                + _chi2_series(tbn)
                + 0.5 * lb[near] * numpy.log(tbn / tan)
                - 0.5 * _clog1p(-om_c[outer][near]) * lr
            )
        if far.any():
            # large radii: t_a is the small one, t_b + t_c = t_a (1 + t_b t_c)
            tbf, tcf, taf = tbi[far], tc[far], ta[far]
            lbc, lca = numpy.log(tbf / tcf), numpy.log(tcf / taf)
            k = numpy.rint((numpy.log(tbf / taf) - lbc - lca).imag / (2.0 * numpy.pi))
            res[far] = (
                _chi2_step(-tcf, taf * (1.0 + tbf * tcf))
                - _chi2_series(taf)
                + 0.5 * lb[far] * (lbc + 2j * numpy.pi * k)
                + 0.5 * _clog1p(-2.0 * S / D[outer][far]) * lca
            )
            if isothermal:
                # ln(t_b / t_c) = eps + i pi sigma with eps small; for
                # sigma = -1 the term -i pi ln(b+) / 2 of B cancels the
                # isothermal term to a relative S / z, so the two
                # logarithms are combined: ln(L / b+) with L = (zeta +
                # i S m) / z the argument of the isothermal logarithm
                idx = numpy.flatnonzero(outer)[far]
                eps = _clog1p(-taf * (1.0 + tbf * tcf) / tcf)
                sigma = numpy.rint((lbc + 2j * numpy.pi * k - eps).imag / numpy.pi)
                mf, wf, zf, zef = m[idx], w[idx], z[idx], zeta[idx]
                # i m - w, small beyond the scale ellipse
                imw = numpy.where(
                    mf > 1.0,
                    1j
                    / (
                        mf
                        * (
                            1.0
                            + numpy.sqrt(
                                numpy.fabs((1.0 - 1.0 / mf) * (1.0 + 1.0 / mf))
                            )
                        )
                    ),
                    1j * mf - wf,
                )
                rel = S * (zef + 1j * S * mf + zf * imw) / (zf * (zef + S * wf))
                liso = _clog1p((1j * S * mf - zmz[idx]) / zf)
                both = numpy.where(sigma == -1.0, _clog1p(rel), liso + sigma * lb[far])
                res[far] = (
                    -0.5j * numpy.pi * both
                    - _chi2_step(-tcf, taf * (1.0 + tbf * tcf))
                    + _chi2_series(taf)
                    - 0.5 * lb[far] * eps
                    - 0.5 * _clog1p(-2.0 * S / D[outer][far]) * lca
                )
                done[idx] = True
        out[outer] = res
    if between.any():
        # b+ near 1, a and b- away from +-1: chi2(a) - chi2(b-) is the
        # integral of artanh(u)/u from b- to a = b- b+
        bm = (zeta[between] - S * w[between]) / D[between]
        ob = om_b[between]
        out[between] = (
            _chi2_path(bm, -bm * ob)
            + 0.5 * _clog1p(-ob) * numpy.log(tb[between])
            + _chi2_series(tb[between])
        )
    if plain.any():
        zz, DD, ww, ze = z[plain], D[plain], w[plain], zeta[plain]
        na, ra = _chi2_reduced((zz - S) / DD, 2.0 * S / DD, 2.0 * zz / DD)
        nb, rb = _chi2_reduced((ze + S * ww) / DD, om_b[plain], op_b[plain])
        nc, rc = _chi2_reduced((ze - S * ww) / DD, om_c[plain], op_c[plain])
        out[plain] = (1 + na - nb - nc) * numpy.pi**2 / 8.0 + ra - rb - rc
        if isothermal:
            # beyond the scale ellipse b- is close to 1 / b+, and chi2(b+) +
            # chi2(1/b+) = pi^2/4 + (i pi / 2) ln(b+) there (the inversion
            # formula, Lewin 1981, eq. 1.68, on the branch of these
            # arguments), which cancels the isothermal term up to
            # ln(L / b+), L = (zeta + i S m) / z; with chi2(a) reduced,
            # W = -(i pi / 2) ln(L / b+) + ln(a) ln(t_a) / 2 + chi2(t_a)
            #     + chi2(b-) - chi2(1 / b+) ,   t_a = S / z,
            # exactly, and the last difference is a short step
            num = ze + S * ww
            step = -2.0 * S / num
            inv = (
                (m[plain] > 1.0)
                & (
                    numpy.abs(step)
                    < 0.5
                    * numpy.minimum(
                        numpy.abs(1.0 - DD / num), numpy.abs(1.0 + DD / num)
                    )
                )
                & (numpy.abs(S / zz) < _CHI2_SMALL)
            )
            if inv.any():
                idx = numpy.flatnonzero(plain)[inv]
                mi, zi, zei, numi = m[idx], z[idx], zeta[idx], num[inv]
                imw = 1j / (
                    mi * (1.0 + numpy.sqrt((1.0 - 1.0 / mi) * (1.0 + 1.0 / mi)))
                )
                rel = S * (zei + 1j * S * mi + zi * imw) / (zi * numi)
                liso = _clog1p((1j * S * mi - zmz[idx]) / zi)
                both = numpy.where(
                    numpy.abs(rel) < 0.5,
                    _clog1p(numpy.where(numpy.abs(rel) < 0.5, rel, 0.0)),
                    liso - numpy.log(numi / D[idx]),
                )
                ta = S / zi
                out[idx] = (
                    -0.5j * numpy.pi * both
                    + 0.5 * _clog1p(-2.0 * S / D[idx]) * numpy.log(ta)
                    + _chi2_series(ta)
                    + _chi2_path(D[idx] / numi, step[inv])
                )
                done[idx] = True
    if isothermal:
        # W = -(i pi / 2) ln([zeta + i S m] / z) - B
        direct = ~done
        out[direct] = (
            -0.5j * numpy.pi * _clog1p((1j * S * m[direct] - zmz[direct]) / z[direct])
            - out[direct]
        )
    return out


def _elliptical_jaffe(pot, x, y, hess, without_nfw=False):
    """
    Deflection or Hessian in closed form of a component with a Jaffe profile whose projection is not circular.

    Parameters
    ----------
    pot : TriaxialJaffePotential
        Component with a Jaffe profile.
    x, y : numpy.ndarray
        Lens-plane positions.
    hess : bool
        If True, return the Hessian instead of the deflection.
    without_nfw : bool, optional
        If True, return the deflection of the isothermal minus the generator part alone (see Notes), of which the lensing potential is built (_fast_potential).

    Returns
    -------
    list or None
        [alpha_x, alpha_y] or [psi_xx, psi_xy, psi_yy]; None for another profile or a circular projection.

    Notes
    -----
    Not from a paper. With m the elliptical radius and a the scale, the Jaffe density is a sum of three that have closed forms,

    a^2 / (m^2 [m+a]^2) = 1 / m^2 - 1 / (m [m+a]) - a / (m [m+a]^2) ,

    the singular isothermal, the "generator" 1 / (m [m+a]) and the NFW density, all with the same shape. In the frame of the major axis of the projection, in units of its scale semi-major axis, with z = x + i y, zeta = q x + i y / q, S = sqrt(1-q^2) and kappa_s as for the NFW lens (_elliptical_nfw):

    - isothermal: kappa = pi kappa_s / m, alpha_x - i alpha_y = -2 pi i (q / S) kappa_s ln([zeta + i S m] / z) (the elliptical isothermal lens of Kormann, Schneider & Bartelmann 1994, A&A 284, 285, in complex form);
    - generator: kappa = 2 kappa_s F(m) with F the function of the NFW lens (_arcfunc), alpha_x - i alpha_y = (4 q / S) kappa_s B with B the combination of Legendre chi functions of _generator_bracket;
    - NFW: _elliptical_nfw.

    The first two are each of order kappa_s at all radii while their difference falls as ln(r) / r, so _generator_bracket returns the difference in forms without that cancellation. The deflection is evaluated in the first quadrant and continued by the symmetry of the lens; at the center it has no limit (it depends on the direction) and nan is returned.

    Hessian: the densities of the first two parts are homogeneous of degree -2 in (m, a) and their deflections of degree zero in (x, y, a), and a times the derivative with respect to a of the density of their difference is the NFW density, so that (x d/dx + y d/dy) alpha' = -alpha_NFW for the deflection alpha' of the difference. With the trace 2 kappa' this fixes its Hessian,

    psi'_xx = (y alpha_NFW,y - x alpha_NFW,x + 2 kappa' y^2) / r^2 ,  psi'_xy = -(y alpha_NFW,x + x alpha_NFW,y + 2 kappa' x y) / r^2 ,

    and that of the NFW part is subtracted. kappa' / kappa_s = pi / m - 2 F(m) is written beyond the scale ellipse as (2 m arcsin[1/m] - pi / [sqrt(m^2-1) + m]) / (m sqrt[m^2-1]), which does not cancel.

    Checked against quadrature of the one-dimensional deflection integral at 40 digits for axis ratios from 0.1 to 0.9999 and radii from 1e-8 to 1e7 scales: deflection, Hessian and potential agree to about 1e-14 or better (tests: test_elliptical_jaffe_closed_form). Range: squares of the position are formed here and in the NFW part, which under- or overflow far from the scale radius; the public functions return nan outside 1e-150 to 1e30 scale radii (see _within_range), although _generator_bracket itself holds from 1e-200 to 1e200.

    - 2026-12-25 - Written - Bovy (UofT)

    """
    if not issubclass(_kind(pot), TriaxialJaffePotential):
        return None
    P, mean, diff, q2 = _gaussian_shape(pot)
    if diff == 0.0 or 1.0 - q2 < _GAUSSIAN_ROUND:
        # Round, also when rounding in a rotation leaves a shape matrix that
        # is not exactly a multiple of the identity (then S = 0 below)
        return None
    _, prefac = _projected_shape(pot)
    kappas = 4.0 * numpy.pi * pot._amp * prefac * pot.a
    q = numpy.sqrt(q2)
    S = numpy.sqrt((1.0 - q) * (1.0 + q))
    major = pot.a * numpy.sqrt(mean + diff)
    rot = numpy.exp(0.5j * numpy.arctan2(2.0 * P[0, 1], P[0, 0] - P[1, 1]))
    x, y = numpy.asarray(x, dtype=float), numpy.asarray(y, dtype=float)
    z = (x + 1j * y) * numpy.conj(rot) / major
    if not hess:
        shape = z.shape
        z = z.ravel()
        x1, x2 = numpy.fabs(z.real), numpy.fabs(z.imag)
        astar = numpy.zeros(z.shape, dtype=complex)
        do = (x1 > 0.0) | (x2 > 0.0)
        zq = x1[do] + 1j * x2[do]
        # isothermal lens with rho = amp (a/m)^2, kappa = pi kappa_s / m:
        # alpha* = -2 pi i (q/S) ln([zeta + i S m] / z), with zeta - z small
        # for a nearly round lens
        astar[do] = 4.0 * _generator_bracket(zq, q, isothermal=True)
        # alpha_x is odd in x1 and even in x2, alpha_y the other way around
        alpha = (
            q
            / S
            * kappas
            * major
            * (numpy.sign(z.real) * astar.real - 1j * numpy.sign(z.imag) * astar.imag)
            * rot
        ).reshape(shape)
        if without_nfw:
            return [alpha.real[()], alpha.imag[()]]
        nx, ny = _elliptical_nfw(pot, x, y, False, any_profile=True)
        return [alpha.real[()] - nx, alpha.imag[()] - ny]
    # kappa of (isothermal - generator) over kappa_s: pi/m - 2 F(m), which
    # falls as 2/m^2; beyond the scale ellipse written without the
    # cancellation of the two terms
    m = numpy.sqrt(z.real**2.0 + z.imag**2.0 / q2)
    u = (m - 1.0) * (m + 1.0)
    near = numpy.fabs(u) < _SERIES_EMAX
    outside = ~near & (m > 1.0)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        ms = numpy.where(outside, m, 2.0)
        root = numpy.sqrt((ms - 1.0) * (ms + 1.0))
        kappa = kappas * numpy.where(
            outside,
            (2.0 * ms * numpy.arcsin(1.0 / ms) - numpy.pi / (root + ms)) / (ms * root),
            numpy.pi / m
            - 2.0
            * numpy.where(
                near,
                _series(_ARCFUNC_COEFFS, numpy.where(near, u, 0.0), False),
                _arcfunc(numpy.where(near | outside, 0.5, m)),
            ),
        )
        # (H_isothermal - H_generator) r = -alpha_NFW, trace 2 kappa
        nx, ny = _elliptical_nfw(pot, x, y, False, any_profile=True)
        nxx, nxy, nyy = _elliptical_nfw(pot, x, y, True, any_profile=True)
        r2 = x**2.0 + y**2.0
        pxx = (y * ny - x * nx + 2.0 * kappa * y**2.0) / r2
        pxy = -(y * nx + x * ny + 2.0 * kappa * x * y) / r2
    return [pxx - nxx, pxy - nxy, 2.0 * kappa - pxx - nyy]


# Range of radii, in units of the scale radius, over which the closed forms of
# the elliptical NFW, Hernquist and Jaffe lenses are returned; outside it they
# form powers of the position that under- or overflow
_CLOSED_FORM_RMIN = 1e-150
_CLOSED_FORM_RMAX = 1e30


def _within_range(pot, x, y):
    """
    Positions at which the closed forms of the elliptical NFW, Hernquist and Jaffe lenses can be evaluated, and those at which they cannot.

    Parameters
    ----------
    pot : TwoPowerTriaxialPotential
        Component with an NFW, Hernquist or Jaffe profile.
    x, y : numpy.ndarray
        Lens-plane positions.

    Returns
    -------
    tuple
        (x, y, bad): the positions with those whose radius is nonzero and below 1e-150 or above 1e30 scale radii replaced by (a, 0), and the mask of the replaced positions (None if there are none).

    Notes
    -----
    The closed forms form powers of the position, which under- or overflow far from the scale radius; the results are then nan in most places but wrong without a sign of it in some (for example, the Hessian of the NFW lens beyond 1e38 scale radii, where it is of order one in error, and its deflection beyond 1e74, where it is zero). Measured against quadrature at 50 + 5 |log10 r| digits (q = 0.7): deflection and Hessian of the three lenses are within 1e-15 (NFW, Hernquist) and 3e-14 (Jaffe) from 1e-149.5 to 1e36 scale radii, and the potentials of the Hernquist and Jaffe lenses within 3e-15 of the line integral of the deflection from 1e-100 to 1e36. The lower limit is where the squares of the position start to underflow (the nearly round forms are tested at 1e-150 itself); the upper limit leaves eight decades to where the Hessian of the NFW lens fails. The center itself is left alone. See _nan_outside_range.

    - 2026-12-25 - Written - Bovy (UofT)

    """
    r = numpy.hypot(x, y) / pot.a
    # The limits themselves are within the range, also when the rounding of
    # the radius (which differs between platforms) puts it just beyond one
    bad = (r != 0.0) & (
        (r < _CLOSED_FORM_RMIN * (1.0 - 1e-12))
        | (r > _CLOSED_FORM_RMAX * (1.0 + 1e-12))
    )
    if not numpy.any(bad):
        return x, y, None
    return numpy.where(bad, pot.a, x), numpy.where(bad, 0.0, y), bad


def _nan_outside_range(out, bad):
    # Results of a closed form evaluated at the positions of _within_range,
    # nan at the positions that it replaced
    if out is None or bad is None:
        return out
    if isinstance(out, list):
        return [numpy.where(bad, numpy.nan, o)[()] for o in out]
    return numpy.where(bad, numpy.nan, out)[()]


def _checked(pot, x, y, nu, n, hess):
    if issubclass(_kind(pot), PowerTriaxialPotential):
        # Closed form: nothing to check
        return _power_law(pot, x, y, hess)
    out = _circular(pot, x, y, hess)
    if out is None:
        out = _circular_jaffe(pot, x, y, hess)
    if out is not None:
        # Closed form as well
        return out
    if issubclass(
        _kind(pot),
        (TriaxialNFWPotential, TriaxialHernquistPotential, TriaxialJaffePotential),
    ):
        xs, ys, bad = _within_range(pot, x, y)
        out = _elliptical_nfw(pot, xs, ys, hess)
        if out is None:
            out = _elliptical_hernquist(pot, xs, ys, hess)
        if out is None:
            out = _elliptical_jaffe(pot, xs, ys, hess)
        if out is not None:
            # Closed form as well
            return _nan_outside_range(out, bad)
    return _integrated(pot, x, y, nu, n, hess)


def _integrated(pot, x, y, nu, n, hess):
    out, norm = _deflection_and_hessian(pot, x, y, nu, n, hess)
    halves = {"nu": _deflection_and_hessian(pot, x, y, nu // 2, n, hess)[0]}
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
    x, y : float, numpy.ndarray, or Quantity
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
    x, y, scalar = _parse_xy(x, y)
    x, y = _clamp(x, y, rmin)
    ax, ay = _checked_sum(pots, x, y, nu, n, False)
    return (ax[()], ay[()]) if scalar else (ax, ay)


def _hessian(pot, x, y, nu=None, n=_DEFAULT_NLOS, rmin=_DEFAULT_RMIN, ro=None, vo=None):
    r"""
    Hessian of the lensing potential of an ellipsoidal potential in internal units, from one-dimensional integrals over its projected surface density.

    Parameters
    ----------
    pot : EllipsoidalPotential
        A single potential with a density that is constant on similar ellipsoids (e.g., TriaxialNFWPotential), at any orientation (``zvec`` and ``pa``).
    x, y : float, numpy.ndarray, or Quantity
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
    x, y, scalar = _parse_xy(x, y)
    x, y = _clamp(x, y, rmin)
    pxx, pxy, pyy = _checked_sum(pots, x, y, nu, n, True)
    return (pxx[()], pxy[()], pyy[()]) if scalar else (pxx, pxy, pyy)


#
# Public functions: the above with galpy's handling of physical output
#
surface_density = _physical_output("surfacedensity", name="surface_density")(
    _surface_density
)
deflection = _physical_output("velocity2", "velocity2", name="deflection")(_deflection)
hessian = _physical_output("force", "force", "force", name="hessian")(_hessian)

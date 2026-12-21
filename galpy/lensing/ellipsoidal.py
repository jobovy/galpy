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
#   resulting slow convergence. S(xi) and dS/dxi use the whole-line rule of
#   galpy.lensing.projection with xi as the scale. All nodes are fixed, so
#   everything is evaluated in vectorized expressions (in blocks, to bound
#   the memory use).
#
#   Accuracy with the defaults (nu=48 nodes in v, n=100 line-of-sight nodes
#   per side), measured against nu=400, n=400 at projected radii R = 1e-3
#   to 100 for rotated triaxial models with projected axis ratios of about
#   0.4 to 0.6, relative error of the deflection (the Hessian is within a
#   factor of ten of these):
#
#     * cuspy models (NFW, Hernquist with scale 1.2, two-power with inner
#       slope 1.8): < 1e-12 already with nu=32 for R <= 12, 2e-11 at
#       R = 100 (nu=32), < 1e-13 everywhere with nu=40;
#     * cored model (perfect ellipsoid, scale 0.7, also with axis ratios
#       0.4 and 0.1), which converges more slowly:
#
#           nu=32: < 9e-9 for R <= 12, 7e-6 at R = 100
#           nu=40: < 1e-10,            2e-7
#           nu=48: < 2e-11,            3e-9  (Hessian: 5e-8)
#           nu=64: < 1e-12,            5e-12
#
#   With u = v^4 instead of v^8 the errors at nu=32 are up to 1e-7
#   (Hernquist), 2e-5 (perfect ellipsoid), and 3e-6 (two-power) over the
#   same radii. The surface density itself is good to < 1e-12 with n=100
#   (1e-9 with n=50). There is no convergence warning yet: check by
#   doubling nu and n.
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

import numpy

from ..potential.EllipsoidalPotential import EllipsoidalPotential
from .projection import _DEFAULT_RMIN, _parse_xy, _whole_line_rule

_DEFAULT_NU = 48
_DEFAULT_NLOS = 100
# Number of elliptical radii for which the density is evaluated at once
_ABEL_BLOCK = 2**14


def _check_ellipsoidal(pot):
    if not isinstance(pot, EllipsoidalPotential):
        raise TypeError(
            "galpy.lensing.ellipsoidal functions require a single EllipsoidalPotential instance (e.g., TriaxialNFWPotential)"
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


def _abel(pot, xi, n, deriv=False):
    """
    Line-of-sight integral of the density of an EllipsoidalPotential, or its derivative with respect to xi, as a function of the elliptical radius xi.

    Parameters
    ----------
    pot : EllipsoidalPotential
        Potential; its _mdens (and _mdens_deriv when deriv is True) is used.
    xi : numpy.ndarray
        Elliptical radius, > 0.
    n : int
        Number of quadrature nodes on each side of the plane of the sky.
    deriv : bool, optional
        If True, return dS/dxi instead of S.

    Returns
    -------
    numpy.ndarray
        S(xi) = int ds rho(sqrt[xi^2+s^2]) (without the amplitude of the potential), or its derivative, with the shape of xi.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    nodes, weights = _whole_line_rule(n)
    fac = numpy.sqrt(1.0 + nodes**2.0)
    if deriv:
        # d rho(m)/d xi = rho'(m) xi / m
        func, weights = pot._mdens_deriv, weights / fac
    else:
        func = pot._mdens
    # In blocks of elliptical radii to bound the memory use (radii x nodes)
    flat = numpy.ravel(xi)
    out = numpy.empty_like(flat)
    for start in range(0, flat.size, _ABEL_BLOCK):
        block = flat[start : start + _ABEL_BLOCK]
        out[start : start + _ABEL_BLOCK] = (
            numpy.sum(weights * func(block[:, None] * fac), axis=-1) * block
        )
    return numpy.reshape(out, numpy.shape(xi))


@functools.lru_cache(maxsize=32)  # fixed per nu: once, not per call
def _u_rule(nu):
    # Gauss-Legendre in v on [0,1] with u = v^8
    vs, ws = numpy.polynomial.legendre.leggauss(nu)
    vs, ws = 0.5 * (vs + 1.0), 0.5 * ws
    return vs**8.0, 8.0 * vs**7.0 * ws


def _clamp(x, y, rmin):
    R = numpy.sqrt(x**2.0 + y**2.0)
    scale = numpy.where(R < rmin, rmin / numpy.where(R > 0.0, R, 1.0), 1.0)
    x = numpy.where(R > 0.0, x * scale, rmin)
    y = numpy.where(R > 0.0, y * scale, 0.0)
    return x, y


def surface_density(pot, x, y, n=_DEFAULT_NLOS, rmin=_DEFAULT_RMIN):
    r"""
    Surface density of an ellipsoidal potential projected along the line of sight (the z axis), from the projection of its ellipsoids.

    Parameters
    ----------
    pot : EllipsoidalPotential
        A single potential with a density that is constant on similar ellipsoids (e.g., TriaxialNFWPotential), at any orientation (``zvec`` and ``pa``).
    x, y : float or numpy.ndarray
        Lens-plane position(s) in internal units (can be arrays that broadcast against each other).
    n : int, optional
        Number of quadrature nodes on each side of the plane of the sky for the line-of-sight integral of the density (default: 100).
    rmin : float, optional
        Positions closer to the center than rmin are evaluated at projected radius rmin (default: 1e-8).

    Returns
    -------
    float or numpy.ndarray
        Surface density in internal units; agrees with ``galpy.lensing.surface_density``.

    Notes
    -----
    Computes :math:`\Sigma(x,y) = \sqrt{\det C/\det P}\,\int \mathrm{d}s\,\rho\left(\sqrt{\xi^2+s^2}\right)` with :math:`\xi^2 = \mathbf{r}^T P^{-1} \mathbf{r}`; see the header of ``galpy/lensing/ellipsoidal.py`` for the definition of the matrices and the references (Contopoulos 1956; Stark 1977; Binney 1985).

    - 2026-12-21 - Written - Bovy (UofT)

    """
    _check_ellipsoidal(pot)
    x, y, scalar = _parse_xy(x, y)
    x, y = _clamp(x, y, rmin)
    P, prefac = _projected_shape(pot)
    Pinv = numpy.linalg.inv(P)
    xi = numpy.sqrt(
        Pinv[0, 0] * x**2.0 + 2.0 * Pinv[0, 1] * x * y + Pinv[1, 1] * y**2.0
    )
    out = pot._amp * prefac * _abel(pot, xi, n)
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


def deflection(pot, x, y, nu=_DEFAULT_NU, n=_DEFAULT_NLOS, rmin=_DEFAULT_RMIN):
    r"""
    Deflection by an ellipsoidal potential in internal units, from a one-dimensional integral over its projected surface density.

    Parameters
    ----------
    pot : EllipsoidalPotential
        A single potential with a density that is constant on similar ellipsoids (e.g., TriaxialNFWPotential), at any orientation (``zvec`` and ``pa``).
    x, y : float or numpy.ndarray
        Lens-plane position(s) in internal units (can be arrays that broadcast against each other).
    nu : int, optional
        Number of Gauss-Legendre nodes of the one-dimensional integral over the surface density (default: 48).
    n : int, optional
        Number of quadrature nodes on each side of the plane of the sky for the line-of-sight integral of the density (default: 100).
    rmin : float, optional
        Positions closer to the center than rmin are evaluated at projected radius rmin (default: 1e-8).

    Returns
    -------
    tuple of float or numpy.ndarray
        (alpha_x, alpha_y) in internal units, in the convention of ``galpy.lensing.deflection`` (twice the line-of-sight integral of the transverse gradient of the potential), with which it agrees.

    Notes
    -----
    Implements the one-dimensional integral for the deflection of a surface density on similar ellipses of Schramm (1990) and Keeton (2001; arXiv:astro-ph/0102341, eqs. 6-8), written for a general projected shape matrix; see the header of ``galpy/lensing/ellipsoidal.py``.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    _check_ellipsoidal(pot)
    x, y, scalar = _parse_xy(x, y)
    x, y = _clamp(x, y, rmin)
    P, prefac = _projected_shape(pot)
    _, wu, Brx, Bry, xiu, _ = _u_integrand_geometry(P, x, y, nu)
    kappa = 4.0 * numpy.pi * pot._amp * prefac * _abel(pot, xiu, n)
    ax = numpy.sum(wu * kappa * Brx, axis=-1)
    ay = numpy.sum(wu * kappa * Bry, axis=-1)
    return (ax[()], ay[()]) if scalar else (ax, ay)


def hessian(pot, x, y, nu=_DEFAULT_NU, n=_DEFAULT_NLOS, rmin=_DEFAULT_RMIN):
    r"""
    Hessian of the lensing potential of an ellipsoidal potential in internal units, from one-dimensional integrals over its projected surface density.

    Parameters
    ----------
    pot : EllipsoidalPotential
        A single potential with a density that is constant on similar ellipsoids (e.g., TriaxialNFWPotential), at any orientation (``zvec`` and ``pa``).
    x, y : float or numpy.ndarray
        Lens-plane position(s) in internal units (can be arrays that broadcast against each other).
    nu : int, optional
        Number of Gauss-Legendre nodes of the one-dimensional integral over the surface density (default: 48).
    n : int, optional
        Number of quadrature nodes on each side of the plane of the sky for the line-of-sight integral of the density (default: 100).
    rmin : float, optional
        Positions closer to the center than rmin are evaluated at projected radius rmin (default: 1e-8).

    Returns
    -------
    tuple of float or numpy.ndarray
        (psi_xx, psi_xy, psi_yy) in internal units, in the convention of ``galpy.lensing.hessian``, with which it agrees.

    Notes
    -----
    The derivative with respect to position of the deflection integral of ``galpy.lensing.ellipsoidal.deflection``, taken under the integral sign (equivalent to the K integrals of Keeton 2001; arXiv:astro-ph/0102341, eqs. 9-11, for an axis-aligned ellipse); it uses the derivative of the density with respect to m.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    _check_ellipsoidal(pot)
    x, y, scalar = _parse_xy(x, y)
    x, y = _clamp(x, y, rmin)
    P, prefac = _projected_shape(pot)
    us, wu, Brx, Bry, xiu, Binv = _u_integrand_geometry(P, x, y, nu)
    norm = 4.0 * numpy.pi * pot._amp * prefac
    kappa = norm * _abel(pot, xiu, n)
    # d kappa(xi[u]) / d r_j = kappa'(xi) u (B^-1 r)_j / xi
    dkappa = norm * _abel(pot, xiu, n, deriv=True) * us / xiu
    pxx = numpy.sum(wu * (dkappa * Brx * Brx + kappa * Binv[0]), axis=-1)
    pxy = numpy.sum(wu * (dkappa * Brx * Bry + kappa * Binv[1]), axis=-1)
    pyy = numpy.sum(wu * (dkappa * Bry * Bry + kappa * Binv[2]), axis=-1)
    return (pxx[()], pxy[()], pyy[()]) if scalar else (pxx, pxy, pyy)

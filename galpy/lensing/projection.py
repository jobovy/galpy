###############################################################################
#   galpy.lensing.projection: line-of-sight projections of a galpy potential
#   that give its gravitational-lensing properties
#
#   Notation, signs, and derivations follow chapter 15 ("Gravitational
#   lensing") of Bovy, "Dynamics and Astrophysics of Galaxies"
#   (galaxiesbook.org); docstrings refer to its sections.
#
#   This is the generic, slow-but-general path: every quantity is obtained by
#   quadrature along the line of sight, for any potential that implements
#   the density, the forces, and the second derivatives. It is the reference
#   that faster, potential-specific paths are tested against.
#
#   Conventions:
#
#     * The line of sight is the z axis of the potential and the lens plane
#       is its (x,y) plane. To view a galaxy from another direction, orient
#       it with RotateAndTiltWrapperPotential (inclination, sky_pa, ... or
#       zvec); no second rotation convention is defined here.
#     * Everything is in galpy's internal units and no factor of the speed of
#       light or of the angular-diameter distances is applied: these
#       functions return pure projections of the potential.
#
#   Quadrature. All integrals are of the form int_{-inf}^{inf} dz f(x,y,z)
#   at fixed lens-plane position, with R = sqrt(x^2+y^2). Along z, f is
#   smooth through z=0, varies on the scale R (where r=sqrt(R^2+z^2) starts
#   to grow) and on the intrinsic scales of the potential, which can be much
#   smaller than R (a thin disk seen face-on) or much larger (the core of a
#   halo seen close to its center), and decays as a power law at large |z|:
#   as the density itself for the surface density, and as z^-3 (finite mass)
#   or z^-2 (isothermal) for the transverse forces and second derivatives.
#   Each half line is therefore mapped with the double-exponential
#   ('exp-sinh') transformation of Takahasi & Mori (1974, Publ. RIMS Kyoto
#   Univ. 9, 721),
#
#       z = +/- R exp( pi/2 sinh(u) ) ,
#
#   and integrated with the trapezoidal rule with 2n+1 equally-spaced nodes
#   on -tmax <= u <= tmax (so 4n+2 nodes in total). The nodes are
#   logarithmically spaced in |z|, densest around |z| = R and reaching
#   R exp(+/- pi/2 sinh(tmax)) (R x 1e+/-13.7 for tmax=3.7), so structure on
#   a wide range of scales is resolved without knowing those scales, and the
#   trapezoidal rule converges exponentially with n for integrands that are
#   analytic along z. Measured against adaptive quadrature and closed forms
#   for cuspy, cored, flattened, and thin-disk potentials, the default n=100
#   gives relative errors < 1e-9 when the intrinsic scales of the potential
#   are within a factor of 1e4 of R, degrading to ~1e-5 at a factor of 1e8;
#   increase n for more extreme ratios (n=150: < 1e-8 at a factor of 1e8).
#   What the fixed nodes do not resolve by default is structure that is
#   narrow compared to R but located at |z| ~ R or beyond, because the node
#   spacing there is ~0.08 |z| (100/n): a disk of thickness h seen at an
#   inclination, at R >> h, where the line of sight crosses the disk plane
#   far from z=0. The default n is then NOT sufficient, and the surface
#   density is affected most (the forces are smoother along the line of
#   sight). For a Miyamoto-Nagai disk with scale length a and b = 0.1 a at
#   an inclination of 63 degrees, the error of the surface density with
#   n=100 is 2e-5 to 6e-2 at R = 1 to 2.5 a, and a factor of a few at
#   R = 10 to 30 a on the line of nodes' perpendicular (where the crossing
#   is farthest from z=0); that of the deflection is at most 4e-4. With
#   n=200 the surface density at R <= 2.5 a is good to 2e-9, with n=800 to
#   1e-15 there and 2e-4 at R = 30 a. Use a large n for inclined disks.
#   The nodes and weights are fixed, so the integrand is evaluated in a
#   single vectorized call for all positions and all nodes.
#
#   Error estimate. Every other node is itself an exp-sinh rule with twice
#   the step, so the difference between the two sums comes for free. Because
#   the rule converges exponentially, once it is converging the error of
#   the full rule is roughly the square of that difference (measured: a
#   difference of 1e-6 of the integral of |f| goes with an error ~1e-12,
#   1e-4 with ~1e-8, 3e-3 with ~1e-5). When the difference is not small,
#   the rule is not converging and the error is of the order of the
#   difference itself, or larger. A galpyWarning that gives the largest
#   difference and the number of positions affected is issued when the
#   difference exceeds 1e-4 at any position.
###############################################################################
import warnings

import numpy

from ..potential import (
    evaluateDensities,
    evaluatephi2derivs,
    evaluatephitorques,
    evaluateR2derivs,
    evaluateRforces,
    evaluateRphiderivs,
)
from ..util import galpyWarning

_DEFAULT_N = 100
_DEFAULT_TMAX = 3.7
_DEFAULT_RMIN = 1e-8
# Warn when the rule with twice the step differs by more than this
_HALF_RULE_TOL = 1e-4
_DEFAULT_NPATH = 32


def _exp_sinh_rule(n, tmax):
    """
    Nodes and weights of the two-sided double-exponential (exp-sinh) rule for the real line.

    Parameters
    ----------
    n : int
        The rule has 2n+1 nodes on each half line.
    tmax : float
        Range of the transformed variable u: -tmax <= u <= tmax.

    Returns
    -------
    tuple of numpy.ndarray
        (nodes, weights), each of length 4n+2, such that int_{-inf}^{inf} dz f(z) ~ sum(weights * f(nodes)).

    Notes
    -----
    - 2026-12-21 - Written, from Takahasi & Mori (1974) - Bovy (UofT)

    """
    us = numpy.linspace(-tmax, tmax, 2 * n + 1)
    zs = numpy.exp(0.5 * numpy.pi * numpy.sinh(us))
    ws = 0.5 * numpy.pi * numpy.cosh(us) * zs * (tmax / n)
    return (numpy.concatenate((-zs[::-1], zs)), numpy.concatenate((ws[::-1], ws)))


def _evaluate_on_nodes(func, Pot, R, z, phi, t):
    # Evaluate func for arrays; potentials that only accept scalars (e.g.,
    # RotateAndTiltWrapperPotential) are evaluated one point at a time
    try:
        out = func(Pot, R, z, phi=phi, t=t, use_physical=False)
    except TypeError as e:
        if "do not accept array inputs" not in str(e):
            raise
        out = numpy.array(
            [
                func(Pot, tR, tz, phi=tphi, t=t, use_physical=False)
                for tR, tz, tphi in zip(R, z, phi)
            ]
        )
    # broadcast_to: e.g., the torque of an axisymmetric potential is a scalar
    return numpy.broadcast_to(out, R.shape)


def _los_integrate(funcs, Pot, x, y, t, n, tmax, rmin):
    """
    Integrate functions of (R,z,phi,t) of a potential along the line of sight (the z axis) at lens-plane positions (x,y).

    Parameters
    ----------
    funcs : list of callable
        Functions with signature func(Pot,R,z,phi=,t=,use_physical=) to integrate, e.g., galpy.potential.evaluateRforces.
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…).
    x, y : numpy.ndarray
        Lens-plane positions, arrays of the same shape.
    t : float
        Time.
    n : int
        Sets the number of quadrature nodes, 4n+2.
    tmax : float
        Range of the transformed integration variable.
    rmin : float
        Positions with R < rmin are evaluated at R=rmin.

    Returns
    -------
    tuple
        (list with the integral of each function with the shape of x, R, phi) where R and phi are the polar coordinates at which the integrals were evaluated.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    R = numpy.sqrt(x**2.0 + y**2.0)
    phi = numpy.arctan2(y, x)
    R = numpy.where(R < rmin, rmin, R)
    nodes, weights = _exp_sinh_rule(n, tmax)
    # Positions along the leading axes, nodes along the last axis
    Rn = R[..., None] + 0.0 * nodes
    phin = phi[..., None] + 0.0 * nodes
    zn = R[..., None] * nodes
    wn = R[..., None] * weights
    # Every other node on each half line: the same rule with twice the step
    half = numpy.arange(0, 2 * n + 1, 2)
    half = numpy.concatenate((half, 2 * n + 1 + half))
    out, nbad, maxdiff = [], 0, 0.0
    for func in funcs:
        integrand = wn * numpy.reshape(
            _evaluate_on_nodes(func, Pot, Rn.ravel(), zn.ravel(), phin.ravel(), t),
            zn.shape,
        )
        full = numpy.sum(integrand, axis=-1)
        absint = numpy.sum(numpy.fabs(integrand), axis=-1)
        diff = numpy.fabs(full - 2.0 * numpy.sum(integrand[..., half], axis=-1))
        # Relative to the integral of |f|; zero when the integrand is zero
        diff = diff / numpy.where(absint > 0.0, absint, 1.0)
        nbad = max(nbad, numpy.sum(diff > _HALF_RULE_TOL))
        maxdiff = max(maxdiff, numpy.amax(diff, initial=0.0))
        out.append(full)
    if nbad > 0:
        warnings.warn(
            f"galpy.lensing: the line-of-sight quadrature is not converged at {nbad} of {R.size} positions: halving the number of nodes changes the result by up to {maxdiff:.1e} (relative to the integral of the absolute value of the integrand; tolerance {_HALF_RULE_TOL:.0e}). The error is about the square of this when it is small and as large as this, or larger, when it is not; increase n",
            galpyWarning,
        )
    return out, R, phi


def _parse_xy(x, y):
    x, y = numpy.broadcast_arrays(
        numpy.asarray(x, dtype="float64"), numpy.asarray(y, dtype="float64")
    )
    return x, y, x.ndim == 0


def surface_density(
    Pot, x, y, t=0.0, n=_DEFAULT_N, tmax=_DEFAULT_TMAX, rmin=_DEFAULT_RMIN
):
    r"""
    Surface density of a potential projected along the line of sight (the z axis).

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); orient it relative to the line of sight with RotateAndTiltWrapperPotential.
    x, y : float or numpy.ndarray
        Lens-plane position(s) in internal units (can be arrays that broadcast against each other).
    t : float, optional
        Time (default: 0.0).
    n : int, optional
        Sets the number of line-of-sight quadrature nodes, 4n+2 (default: 100); a much larger n is needed for thin disks seen at an inclination, see the header of ``galpy/lensing/projection.py``.
    tmax : float, optional
        Range of the transformed line-of-sight integration variable (default: 3.7).
    rmin : float, optional
        Positions closer to the center than rmin are evaluated at projected radius rmin (default: 1e-8).

    Returns
    -------
    float or numpy.ndarray
        Surface density in internal units.

    Notes
    -----
    Computes

    .. math::

        \Sigma(x,y) = \int_{-\infty}^{\infty} \mathrm{d}z\,\rho(x,y,z)\,,

    the surface density that sets the convergence :math:`\kappa = \Sigma/\Sigma_\mathrm{crit}` (galaxiesbook.org, Sec. 15.2.3, "The critical surface density"). The line-of-sight integral is computed with a double-exponential quadrature rule; see the header of ``galpy/lensing/projection.py``.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    x, y, scalar = _parse_xy(x, y)
    (sigma,), _, _ = _los_integrate([evaluateDensities], Pot, x, y, t, n, tmax, rmin)
    return sigma[()] if scalar else sigma


def deflection(Pot, x, y, t=0.0, n=_DEFAULT_N, tmax=_DEFAULT_TMAX, rmin=_DEFAULT_RMIN):
    r"""
    Deflection of a light ray by a potential, in internal units and without the factor of the speed of light: twice the line-of-sight integral of the transverse gradient of the potential.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); orient it relative to the line of sight with RotateAndTiltWrapperPotential.
    x, y : float or numpy.ndarray
        Lens-plane position(s) in internal units (can be arrays that broadcast against each other).
    t : float, optional
        Time (default: 0.0).
    n : int, optional
        Sets the number of line-of-sight quadrature nodes, 4n+2 (default: 100); a much larger n is needed for thin disks seen at an inclination, see the header of ``galpy/lensing/projection.py``.
    tmax : float, optional
        Range of the transformed line-of-sight integration variable (default: 3.7).
    rmin : float, optional
        Positions closer to the center than rmin are evaluated at projected radius rmin (default: 1e-8).

    Returns
    -------
    tuple of float or numpy.ndarray
        (x component, y component) of the deflection in internal units.

    Notes
    -----
    Computes

    .. math::

        c^2\,\hat{\boldsymbol{\alpha}}(x,y) = 2\int_{-\infty}^{\infty} \mathrm{d}z\,\nabla_\perp\Phi(x,y,z)\,,

    with :math:`\nabla_\perp = (\partial/\partial x,\partial/\partial y)` (galaxiesbook.org, Sec. 15.1.1, "The deflection angle"). The deflection angle :math:`\hat{\boldsymbol{\alpha}}` follows by dividing by the square of the speed of light in internal units; it points away from the lens, such that the lens equation is :math:`\boldsymbol{\beta} = \boldsymbol{\theta}-(D_\mathrm{LS}/D_\mathrm{S})\,\hat{\boldsymbol{\alpha}}` (Sec. 15.1.2). The gradient is obtained from the potential's radial force and azimuthal torque.

    - 2026-12-21 - Written, vectorized version of the function in the book - Bovy (UofT)

    """
    x, y, scalar = _parse_xy(x, y)
    (int_Rforce, int_phitorque), R, phi = _los_integrate(
        [evaluateRforces, evaluatephitorques], Pot, x, y, t, n, tmax, rmin
    )
    cp, sp = numpy.cos(phi), numpy.sin(phi)
    ax = -2.0 * (int_Rforce * cp - int_phitorque * sp / R)
    ay = -2.0 * (int_Rforce * sp + int_phitorque * cp / R)
    return (ax[()], ay[()]) if scalar else (ax, ay)


def hessian(Pot, x, y, t=0.0, n=_DEFAULT_N, tmax=_DEFAULT_TMAX, rmin=_DEFAULT_RMIN):
    r"""
    Lens-plane Hessian of the projected potential, in internal units and without the factor of the speed of light: twice the line-of-sight integral of the transverse second derivatives of the potential.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); orient it relative to the line of sight with RotateAndTiltWrapperPotential.
    x, y : float or numpy.ndarray
        Lens-plane position(s) in internal units (can be arrays that broadcast against each other).
    t : float, optional
        Time (default: 0.0).
    n : int, optional
        Sets the number of line-of-sight quadrature nodes, 4n+2 (default: 100); a much larger n is needed for thin disks seen at an inclination, see the header of ``galpy/lensing/projection.py``.
    tmax : float, optional
        Range of the transformed line-of-sight integration variable (default: 3.7).
    rmin : float, optional
        Positions closer to the center than rmin are evaluated at projected radius rmin (default: 1e-8).

    Returns
    -------
    tuple of float or numpy.ndarray
        (xx, xy, yy) components of the Hessian in internal units.

    Notes
    -----
    Computes

    .. math::

        H_{ij}(x,y) = 2\int_{-\infty}^{\infty} \mathrm{d}z\,\frac{\partial^2\Phi}{\partial x_i\,\partial x_j}(x,y,z)\,,\quad x_i \in (x,y)\,,

    which is the derivative of the deflection returned by :func:`deflection` and which gives the convergence and shear of galaxiesbook.org, Sec. 15.3.3 ("Convergence and shear"): :math:`\kappa \propto (H_{xx}+H_{yy})/2`, :math:`\gamma_1 \propto (H_{xx}-H_{yy})/2`, and :math:`\gamma_2 \propto H_{xy}`. From the Poisson equation, :math:`H_{xx}+H_{yy} = 8\pi G\,\Sigma`. The second derivatives are obtained analytically from the potential's cylindrical forces and second derivatives.

    - 2026-12-21 - Written, vectorized version of the function in the book - Bovy (UofT)

    """
    x, y, scalar = _parse_xy(x, y)
    (
        (int_Rforce, int_phitorque, int_R2deriv, int_phi2deriv, int_Rphideriv),
        R,
        phi,
    ) = _los_integrate(
        [
            evaluateRforces,
            evaluatephitorques,
            evaluateR2derivs,
            evaluatephi2derivs,
            evaluateRphiderivs,
        ],
        Pot,
        x,
        y,
        t,
        n,
        tmax,
        rmin,
    )
    cp, sp = numpy.cos(phi), numpy.sin(phi)
    cp2, sp2, cpsp = cp**2.0, sp**2.0, cp * sp
    hxx = 2.0 * (
        int_R2deriv * cp2
        - 2.0 * int_Rphideriv * cpsp / R
        + int_phi2deriv * sp2 / R**2.0
        - int_Rforce * sp2 / R
        - 2.0 * int_phitorque * cpsp / R**2.0
    )
    hyy = 2.0 * (
        int_R2deriv * sp2
        + 2.0 * int_Rphideriv * cpsp / R
        + int_phi2deriv * cp2 / R**2.0
        - int_Rforce * cp2 / R
        + 2.0 * int_phitorque * cpsp / R**2.0
    )
    hxy = 2.0 * (
        int_R2deriv * cpsp
        + int_Rphideriv * (cp2 - sp2) / R
        - int_phi2deriv * cpsp / R**2.0
        + int_Rforce * cpsp / R
        + int_phitorque * (cp2 - sp2) / R**2.0
    )
    return (hxx[()], hxy[()], hyy[()]) if scalar else (hxx, hxy, hyy)


def lensing_potential(
    Pot,
    x,
    y,
    ref=(1.0, 0.0),
    t=0.0,
    n=_DEFAULT_N,
    tmax=_DEFAULT_TMAX,
    rmin=_DEFAULT_RMIN,
    npath=_DEFAULT_NPATH,
):
    r"""
    Projected potential that gives the lensing potential, relative to its value at a reference position, in internal units and without the factor of the speed of light: twice the line-of-sight integral of the potential.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); orient it relative to the line of sight with RotateAndTiltWrapperPotential.
    x, y : float or numpy.ndarray
        Lens-plane position(s) in internal units (can be arrays that broadcast against each other).
    ref : tuple of float, optional
        Lens-plane position (x,y) in internal units where the result is zero; cannot be the center (default: (1.0, 0.0)).
    t : float, optional
        Time (default: 0.0).
    n : int, optional
        Sets the number of line-of-sight quadrature nodes, 4n+2 (default: 100).
    tmax : float, optional
        Range of the transformed line-of-sight integration variable (default: 3.7).
    rmin : float, optional
        Positions closer to the center than rmin are evaluated at projected radius rmin (default: 1e-8).
    npath : int, optional
        Order of the two Gauss-Legendre quadratures along the lens-plane path from the reference position (default: 32); there is no convergence check on this quadrature, see the Notes for its measured accuracy.

    Returns
    -------
    float or numpy.ndarray
        Projected potential in internal units, minus its value at ref.

    Notes
    -----
    Computes

    .. math::

        \Psi(x,y) = 2\int_{-\infty}^{\infty} \mathrm{d}z\,\left[\Phi(x,y,z)-\Phi(x_\mathrm{ref},y_\mathrm{ref},z)\right]\,,

    which gives the lensing potential :math:`\psi` of galaxiesbook.org, Sec. 15.2.1 ("The lensing potential") after multiplying by :math:`D_\mathrm{LS}/(D_\mathrm{S}\,D_\mathrm{L}\,c^2)`. The line-of-sight integral of the potential itself diverges logarithmically for any mass distribution with non-zero total mass, so only differences are defined; these are all that is observable, because only differences of the Fermat potential between images enter time delays (Sec. 15.2.2), and the reference position drops out of them.

    The difference is computed as the line integral of the deflection returned by :func:`deflection`, of which :math:`\Psi` is the potential, along a path in the lens plane from the reference position that does not cross the center: first along the circle through the reference position to the azimuth of (x,y), then radially. The radial leg is integrated in :math:`\ln R`, in which the integrand is smooth for cusps and power-law tails. This also holds for potentials that do not go to zero at infinity (e.g., LogarithmicHaloPotential), for which subtracting the potential at the two positions along the line of sight loses all precision at large distances.

    The path quadrature has a fixed order and, unlike the line-of-sight quadrature, no error estimate. Measured error relative to the largest value, against ``npath=96``, with ``ref=(1,0)`` and positions at radii 0.03 to 2.5: for a Miyamoto-Nagai disk (a=0.5, b=0.3) at an inclination of 63 degrees and for a perfect ellipsoid with axis ratios 1:0.3:0.2, 2e-5 (``npath=8``), 7e-10 (16), and < 1e-14 (32); for a thin Miyamoto-Nagai disk (a=0.5, b=0.05) seen edge-on, 2e-3 (8), 4e-5 (16), 3e-8 (32), and 1e-11 (48). Increase ``npath`` for strongly flattened lenses seen close to edge-on; the line-of-sight quadrature of each deflection along the path still issues its own warning.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    x, y, scalar = _parse_xy(x, y)
    R = numpy.sqrt(x**2.0 + y**2.0)
    phi = numpy.arctan2(y, x)
    R = numpy.where(R < rmin, rmin, R)
    Rref = numpy.sqrt(ref[0] ** 2.0 + ref[1] ** 2.0)
    phiref = numpy.arctan2(ref[1], ref[0])
    # Gauss-Legendre nodes on [0,1] along the trailing axis
    glx, glw = numpy.polynomial.legendre.leggauss(npath)
    glx, glw = 0.5 * (glx + 1.0), 0.5 * glw
    # Leg 1: along the circle R=Rref from phiref to phi, the short way around
    dphi = numpy.arctan2(numpy.sin(phi - phiref), numpy.cos(phi - phiref))
    phis = phiref + dphi[..., None] * glx
    ax, ay = deflection(
        Pot,
        Rref * numpy.cos(phis),
        Rref * numpy.sin(phis),
        t=t,
        n=n,
        tmax=tmax,
        rmin=rmin,
    )
    out = numpy.sum(glw * (-ax * numpy.sin(phis) + ay * numpy.cos(phis)), axis=-1) * (
        Rref * dphi
    )
    # Leg 2: radially from Rref to R at fixed phi, in ln R
    dlnR = numpy.log(R / Rref)
    Rs = Rref * numpy.exp(dlnR[..., None] * glx)
    cp, sp = numpy.cos(phi)[..., None], numpy.sin(phi)[..., None]
    ax, ay = deflection(Pot, Rs * cp, Rs * sp, t=t, n=n, tmax=tmax, rmin=rmin)
    out = out + numpy.sum(glw * (ax * cp + ay * sp) * Rs, axis=-1) * dlnR
    return out[()] if scalar else out

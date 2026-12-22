###############################################################################
#   galpy.lensing.distances: the dimensionless lensing quantities that
#   depend on the angular-diameter distances between observer, deflector,
#   and source
#
#   The projections of galpy.lensing.projection are pure projections of the
#   potential. For an observer, a deflector at angular-diameter distance
#   D_d, and a source at D_s, with D_ds that from the deflector to the
#   source, lensing is described by (chapter 15 of Bovy, "Dynamics and
#   Astrophysics of Galaxies", galaxiesbook.org; e.g., Schneider, Ehlers, &
#   Falco 1992, "Gravitational Lenses", chapter 5):
#
#     * the critical surface density
#           Sigma_cr = c^2 D_s / (4 pi G D_d D_ds) ;
#     * the convergence kappa = Sigma / Sigma_cr;
#     * the second derivatives with respect to angle of the lensing
#       potential psi(theta),
#           psi_ij = (D_d D_ds / [c^2 D_s]) x 2 int dz d^2 Phi / dx_i dx_j ,
#       with psi_xx + psi_yy = 2 kappa, the shear
#           gamma_1 = (psi_xx - psi_yy) / 2 ,   gamma_2 = psi_xy ,
#       and the (signed) magnification
#           mu = 1 / ([1 - kappa]^2 - gamma_1^2 - gamma_2^2) ;
#     * the reduced deflection angle that enters the lens equation
#       beta = theta - alpha(theta),
#           alpha = (D_ds / [c^2 D_s]) x 2 int dz grad_perp Phi .
#
#   Everything here is in galpy's internal units: lens-plane positions are
#   lengths in the lens plane (x = D_d theta_x) and the distances are
#   lengths, all in units of ro or given as astropy Quantities with units
#   of length (angles are not accepted as positions). The speed of light in
#   internal units is c / vo, which is the only place where the velocity
#   scale enters; the Hubble constant and the
#   cosmology only enter through the distances, which are always given
#   explicitly.
###############################################################################
import math

from ..backend import (
    coerce_coords,
    get_namespace,
    has_concrete_truth_value,
    is_backend_array,
)
from ..util import conversion
from . import projection


def _lensing_strength(Pot, Dd, Ds, Dds, ro=None, vo=None):
    """
    The combination D_d D_ds / (c^2 D_s) in internal units.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential that sets the default ro and vo.
    Dd : float or Quantity
        Angular-diameter distance from the observer to the deflector.
    Ds : float or Quantity
        Angular-diameter distance from the observer to the source.
    Dds : float or Quantity
        Angular-diameter distance from the deflector to the source.
    ro : float or Quantity, optional
        Distance scale in kpc (default: that of Pot).
    vo : float or Quantity, optional
        Velocity scale in km/s (default: that of Pot).

    Returns
    -------
    tuple
        (D_d D_ds / [c^2 D_s], D_d) in internal units, and ro and vo.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    phys = conversion.get_physical(Pot)
    ro = phys["ro"] if ro is None else conversion.parse_length_kpc(ro)
    vo = phys["vo"] if vo is None else conversion.parse_velocity_kms(vo)
    Dd = conversion.parse_length(Dd, ro=ro, vo=vo)
    Ds = conversion.parse_length(Ds, ro=ro, vo=vo)
    Dds = conversion.parse_length(Dds, ro=ro, vo=vo)
    # (traced distances have no values to check)
    if any(has_concrete_truth_value(D > 0.0) and not D > 0.0 for D in (Dd, Ds, Dds)):
        raise ValueError(
            "galpy.lensing: the angular-diameter distances Dd, Ds, and Dds must be positive"
        )
    # Speed of light in internal units
    c = conversion._CIN10p5KMS * 1e5 / vo
    return Dd * Dds / Ds / c**2.0, Dd, ro, vo


def _parse_positions(Pot, x, y, kwargs, ro, vo, strength):
    # Lengths with units to internal units with the ro and vo in use here,
    # which may differ from those of Pot that the projections would use
    x, y = projection._parse_lengths(Pot, x, y, ro=ro, vo=vo)
    if "rmin" in kwargs:
        kwargs = dict(kwargs)
        (kwargs["rmin"],) = projection._parse_lengths(Pot, kwargs["rmin"], ro=ro, vo=vo)
    if is_backend_array(strength):  # backend distances, ro, or vo
        x, y = coerce_coords(get_namespace(strength), x, y)
    return x, y, kwargs


def critical_surface_density(Pot, Dd, Ds, Dds, ro=None, vo=None):
    """
    The critical surface density for lensing.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential that sets the default ro and vo (the critical surface density does not otherwise depend on it).
    Dd : float or Quantity
        Angular-diameter distance from the observer to the deflector.
    Ds : float or Quantity
        Angular-diameter distance from the observer to the source.
    Dds : float or Quantity
        Angular-diameter distance from the deflector to the source.
    ro : float or Quantity, optional
        Distance scale in kpc (default: that of Pot).
    vo : float or Quantity, optional
        Velocity scale in km/s (default: that of Pot).

    Returns
    -------
    float
        Sigma_cr = c^2 D_s / (4 pi G D_d D_ds) in internal units (multiply by galpy.util.conversion.surfdens_in_msolpc2(vo,ro) for Msun/pc^2).

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    strength = _lensing_strength(Pot, Dd, Ds, Dds, ro=ro, vo=vo)[0]
    return 1.0 / (4.0 * math.pi * strength)


def convergence(Pot, x, y, Dd, Ds, Dds, ro=None, vo=None, **kwargs):
    """
    The convergence kappa = Sigma / Sigma_cr.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); the line of sight is its z axis.
    x : float, array, or Quantity
        Lens-plane x position, a length in the lens plane (D_d times the angle), in internal units or as a Quantity with units of length.
    y : float, array, or Quantity
        Lens-plane y position, as x.
    Dd : float or Quantity
        Angular-diameter distance from the observer to the deflector.
    Ds : float or Quantity
        Angular-diameter distance from the observer to the source.
    Dds : float or Quantity
        Angular-diameter distance from the deflector to the source.
    ro : float or Quantity, optional
        Distance scale in kpc (default: that of Pot).
    vo : float or Quantity, optional
        Velocity scale in km/s (default: that of Pot).
    **kwargs
        Keywords of galpy.lensing.surface_density (t, n, rmin, method, n_ellipsoidal).

    Returns
    -------
    float or numpy.ndarray
        The (dimensionless) convergence.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    strength, _, ro, vo = _lensing_strength(Pot, Dd, Ds, Dds, ro=ro, vo=vo)
    x, y, kwargs = _parse_positions(Pot, x, y, kwargs, ro, vo, strength)
    return (4.0 * math.pi * strength) * projection.surface_density(Pot, x, y, **kwargs)


def reduced_deflection(Pot, x, y, Dd, Ds, Dds, ro=None, vo=None, **kwargs):
    """
    The reduced deflection angle alpha of the lens equation beta = theta - alpha(theta).

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); the line of sight is its z axis.
    x : float, array, or Quantity
        Lens-plane x position, a length in the lens plane (D_d times the angle), in internal units or as a Quantity with units of length.
    y : float, array, or Quantity
        Lens-plane y position, as x.
    Dd : float or Quantity
        Angular-diameter distance from the observer to the deflector.
    Ds : float or Quantity
        Angular-diameter distance from the observer to the source.
    Dds : float or Quantity
        Angular-diameter distance from the deflector to the source.
    ro : float or Quantity, optional
        Distance scale in kpc (default: that of Pot).
    vo : float or Quantity, optional
        Velocity scale in km/s (default: that of Pot).
    **kwargs
        Keywords of galpy.lensing.deflection (t, n, rmin, method, nu, n_ellipsoidal).

    Returns
    -------
    tuple of floats or numpy.ndarrays
        (alpha_x, alpha_y) in radians.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    strength, Dd, ro, vo = _lensing_strength(Pot, Dd, Ds, Dds, ro=ro, vo=vo)
    x, y, kwargs = _parse_positions(Pot, x, y, kwargs, ro, vo, strength)
    ax, ay = projection.deflection(Pot, x, y, **kwargs)
    return strength / Dd * ax, strength / Dd * ay


def shear(Pot, x, y, Dd, Ds, Dds, ro=None, vo=None, **kwargs):
    """
    The shear (gamma_1, gamma_2).

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); the line of sight is its z axis.
    x : float, array, or Quantity
        Lens-plane x position, a length in the lens plane (D_d times the angle), in internal units or as a Quantity with units of length.
    y : float, array, or Quantity
        Lens-plane y position, as x.
    Dd : float or Quantity
        Angular-diameter distance from the observer to the deflector.
    Ds : float or Quantity
        Angular-diameter distance from the observer to the source.
    Dds : float or Quantity
        Angular-diameter distance from the deflector to the source.
    ro : float or Quantity, optional
        Distance scale in kpc (default: that of Pot).
    vo : float or Quantity, optional
        Velocity scale in km/s (default: that of Pot).
    **kwargs
        Keywords of galpy.lensing.hessian (t, n, rmin, method, nu, n_ellipsoidal).

    Returns
    -------
    tuple of floats or numpy.ndarrays
        (gamma_1, gamma_2) = ([psi_xx - psi_yy] / 2, psi_xy), dimensionless.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    strength, _, ro, vo = _lensing_strength(Pot, Dd, Ds, Dds, ro=ro, vo=vo)
    x, y, kwargs = _parse_positions(Pot, x, y, kwargs, ro, vo, strength)
    hxx, hxy, hyy = projection.hessian(Pot, x, y, **kwargs)
    return 0.5 * strength * (hxx - hyy), strength * hxy


def magnification(Pot, x, y, Dd, Ds, Dds, ro=None, vo=None, **kwargs):
    """
    The signed magnification of a point-like image.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); the line of sight is its z axis.
    x : float, array, or Quantity
        Lens-plane x position, a length in the lens plane (D_d times the angle), in internal units or as a Quantity with units of length.
    y : float, array, or Quantity
        Lens-plane y position, as x.
    Dd : float or Quantity
        Angular-diameter distance from the observer to the deflector.
    Ds : float or Quantity
        Angular-diameter distance from the observer to the source.
    Dds : float or Quantity
        Angular-diameter distance from the deflector to the source.
    ro : float or Quantity, optional
        Distance scale in kpc (default: that of Pot).
    vo : float or Quantity, optional
        Velocity scale in km/s (default: that of Pot).
    **kwargs
        Keywords of galpy.lensing.hessian (t, n, rmin, method, nu, n_ellipsoidal).

    Returns
    -------
    float or numpy.ndarray
        mu = 1 / det(delta_ij - psi_ij) = 1 / ([1 - kappa]^2 - gamma_1^2 - gamma_2^2); negative for images of negative parity. The convergence used here is half the trace of psi_ij, so the result comes from the Hessian alone.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    strength, _, ro, vo = _lensing_strength(Pot, Dd, Ds, Dds, ro=ro, vo=vo)
    x, y, kwargs = _parse_positions(Pot, x, y, kwargs, ro, vo, strength)
    hxx, hxy, hyy = projection.hessian(Pot, x, y, **kwargs)
    return 1.0 / (
        (1.0 - strength * hxx) * (1.0 - strength * hyy) - (strength * hxy) ** 2.0
    )

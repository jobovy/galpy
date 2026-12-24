###############################################################################
#   galpy.lensing.Lens: a gravitational lens: a potential seen along its z
#   axis, the angular-diameter distances between observer, deflector, and
#   source, and external shear and convergence
#
#   All positions of this class are angles on the sky. With theta the
#   angular position, the lensing potential psi(theta) is that of the
#   potential (see galpy.lensing.distances) plus the external term
#
#       psi_ext = kappa_ext |theta|^2 / 2 + gamma_1 (theta_x^2 - theta_y^2) / 2
#                 + gamma_2 theta_x theta_y ,
#
#   so that the reduced deflection alpha = grad psi, the lens equation
#   beta = theta - alpha(theta), psi_xx + psi_yy = 2 kappa, the shear is
#   ([psi_xx - psi_yy] / 2, psi_xy), and the external terms add kappa_ext to
#   the convergence and (gamma_1, gamma_2) to the shear everywhere
#   (chapter 15 of Bovy, "Dynamics and Astrophysics of Galaxies",
#   galaxiesbook.org; e.g., Schneider, Ehlers, & Falco 1992, "Gravitational
#   Lenses", chapter 5; external shear: e.g., Keeton, Kochanek, & Seljak
#   1997, ApJ 482, 604). gamma_1 > 0 stretches images along x.
#
#   The Fermat potential of a ray seen at theta from a source at beta is
#
#       phi(theta; beta) = |theta - beta|^2 / 2 - psi(theta) ,
#
#   and its arrival time is t = (1 + z_d) (D_d D_s / [c D_ds]) phi, up to a
#   constant that is the same for all images of a source (e.g., Schneider,
#   Ehlers, & Falco 1992, section 5.1; Refsdal 1964, MNRAS 128, 307 for the
#   time delay). The lensing potential is only defined up to a constant
#   (it is computed relative to a reference position, because the
#   projection of the potential itself diverges for a lens of non-zero
#   mass), so only differences of the Fermat potential and of the arrival
#   time between positions have a meaning.
#
#   The computations are in functions of this module that take all inputs
#   explicitly; the methods of Lens only parse units and call them.
###############################################################################
import numpy

from ..backend import coerce_coords, get_namespace, is_backend_array
from ..potential.Potential import _pot_data_namespace
from ..util import conversion
from ..util.conversion import (
    physical_compatible,
    physical_conversion,
    physical_conversion_tuple,
)
from . import distances, projection


def _convergence(Pot, tx, ty, Dd, strength, kappa_ext, **kwargs):
    # kappa = Sigma / Sigma_cr + kappa_ext at angles (tx,ty) in radians;
    # strength = D_d D_ds / (c^2 D_s) and Dd in internal units
    return (
        4.0
        * numpy.pi
        * strength
        * projection._surface_density(Pot, Dd * tx, Dd * ty, **kwargs)
        + kappa_ext
    )


def _deflection(Pot, tx, ty, Dd, strength, shear, kappa_ext, **kwargs):
    # Reduced deflection alpha = grad psi in radians
    ax, ay = projection._deflection(Pot, Dd * tx, Dd * ty, **kwargs)
    return (
        strength / Dd * ax + (kappa_ext + shear[0]) * tx + shear[1] * ty,
        strength / Dd * ay + shear[1] * tx + (kappa_ext - shear[0]) * ty,
    )


def _hessian(Pot, tx, ty, Dd, strength, shear, kappa_ext, **kwargs):
    # (psi_xx, psi_xy, psi_yy), dimensionless
    hxx, hxy, hyy = projection._hessian(Pot, Dd * tx, Dd * ty, **kwargs)
    return (
        strength * hxx + (kappa_ext + shear[0]),
        strength * hxy + shear[1],
        strength * hyy + (kappa_ext - shear[0]),
    )


def _lensing_potential(Pot, tx, ty, Dd, strength, shear, kappa_ext, ref, **kwargs):
    # psi(theta) in radians^2, zero at the angle ref: alpha = grad_theta psi
    # with alpha = (strength / Dd) grad_x Psi and x = Dd theta gives
    # psi = strength Psi / Dd^2
    def external(ax, ay):
        return (
            0.5 * kappa_ext * (ax**2.0 + ay**2.0)
            + 0.5 * shear[0] * (ax**2.0 - ay**2.0)
            + shear[1] * ax * ay
        )

    return (
        strength
        / Dd**2.0
        * projection._lensing_potential(
            Pot, Dd * tx, Dd * ty, ref=(Dd * ref[0], Dd * ref[1]), **kwargs
        )
        + external(tx, ty)
        - external(ref[0], ref[1])
    )


def _fermat_potential(
    Pot, tx, ty, bx, by, Dd, strength, shear, kappa_ext, ref, **kwargs
):
    # phi = |theta - beta|^2 / 2 - psi(theta) in radians^2
    return 0.5 * ((tx - bx) ** 2.0 + (ty - by) ** 2.0) - _lensing_potential(
        Pot, tx, ty, Dd, strength, shear, kappa_ext, ref, **kwargs
    )


def _time_delay_distance(Dd, Ds, Dds, zd, vo):
    # (1 + z_d) D_d D_s / (c D_ds) in internal units of time
    c = conversion._CIN10p5KMS * 1e5 / vo
    return (1.0 + zd) * Dd * Ds / Dds / c


class Lens:
    """A gravitational lens: a potential, the distances to the deflector and the source, and external shear and convergence"""

    def __init__(
        self,
        pot,
        Dd,
        Ds,
        Dds,
        shear=(0.0, 0.0),
        kappa_ext=0.0,
        zd=None,
        ro=None,
        vo=None,
    ):
        """
        Initialize a gravitational lens.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…)
            Potential of the deflector; the line of sight is its z axis (orient it with RotateAndTiltWrapperPotential or zvec/pa).
        Dd : float or Quantity
            Angular-diameter distance from the observer to the deflector.
        Ds : float or Quantity
            Angular-diameter distance from the observer to the source.
        Dds : float or Quantity
            Angular-diameter distance from the deflector to the source.
        shear : tuple of float, optional
            External shear (gamma_1, gamma_2); gamma_1 > 0 stretches images along x (default: none).
        kappa_ext : float, optional
            External convergence (default: 0).
        zd : float, optional
            Redshift of the deflector; only needed for arrival times and time delays. The distances are not checked against it.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default: that of pot).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default: that of pot).

        Notes
        -----
        Positions. All positions given to the methods of this class are angles on the sky: floats are in radians and Quantities can be angles or lengths in the lens plane (the latter are divided by Dd). This differs from the functions of galpy.lensing, for which floats are lengths in the lens plane in internal units. When ro and vo are set (for pot or here), angles are returned in arcseconds, as for galpy's physical output elsewhere; ``use_physical=False`` gives radians.

        Distances are always given explicitly: nothing here assumes a cosmology. As floats they are in units of ro.

        External shear and convergence describe the effect of mass outside pot for this one source distance: they multiply angles and do not scale with the distances given here. They enter everything that follows from the lensing potential through psi_ext (see the header of ``galpy/lensing/Lens.py``).

        - 2026-12-21 - Written - Bovy (UofT)

        """
        self._pot = pot
        # Units as for galpy's DFs: those given, otherwise those of pot
        phys = conversion.get_physical(pot, include_set=True)
        if ro is None:
            self._ro, self._roSet = phys["ro"], phys["roSet"]
        else:
            self._ro, self._roSet = conversion.parse_length_kpc(ro), True
        if vo is None:
            self._vo, self._voSet = phys["vo"], phys["voSet"]
        else:
            self._vo, self._voSet = conversion.parse_velocity_kms(vo), True
        assert physical_compatible(self, self._pot), (
            "Physical conversion for the Lens object is not consistent with that of the Potential given to it"
        )
        self._Dd = conversion.parse_length(Dd, ro=self._ro, vo=self._vo)
        self._Ds = conversion.parse_length(Ds, ro=self._ro, vo=self._vo)
        self._Dds = conversion.parse_length(Dds, ro=self._ro, vo=self._vo)
        distances._check_distances(self._Dd, self._Ds, self._Dds)
        # D_d D_ds / (c^2 D_s) with the speed of light in internal units
        c = conversion._CIN10p5KMS * 1e5 / self._vo
        self._strength = self._Dd * self._Dds / self._Ds / c**2.0
        self._shear = (shear[0], shear[1])
        self._kappa_ext = kappa_ext
        self._zd = zd
        return None

    def _parse_angles(self, x, y, kwargs):
        # Angles in radians from floats (radians), angles, or lengths in the
        # lens plane; removes the physical-output keywords from kwargs and
        # converts rmin, which is a length for the projections
        def parse(pos):
            if conversion._APY_LOADED and isinstance(pos, conversion.units.Quantity):
                if pos.unit.physical_type == "angle":
                    return conversion.parse_angle(pos)
                return conversion.parse_length(pos, ro=self._ro, vo=self._vo) / self._Dd
            return pos

        kwargs = dict(kwargs)
        conversion.extract_physical_kwargs(kwargs)
        if "rmin" in kwargs:
            kwargs["rmin"] = parse(kwargs["rmin"]) * self._Dd
        if "ref" in kwargs:
            kwargs["ref"] = (parse(kwargs["ref"][0]), parse(kwargs["ref"][1]))
        x, y = parse(x), parse(y)
        # On the backend when the positions, the lens, or the potential is
        xp = _pot_data_namespace(
            (self._pot,), x, y, self._strength, self._kappa_ext, *self._shear
        )
        if xp is not numpy:
            x, y = coerce_coords(xp, x, y)
        return x, y, kwargs

    def _parse_source(self, tx, ty, xs, ys, kwargs):
        # Source position in radians; that of each ray when none is given.
        # kwargs are those of the lensing potential: its path quadrature
        # and reference do not apply to the deflection
        if xs is None or ys is None:
            kwargs = {
                key: value
                for key, value in kwargs.items()
                if key not in ("ref", "npath")
            }
            ax, ay = _deflection(
                self._pot,
                tx,
                ty,
                self._Dd,
                self._strength,
                self._shear,
                self._kappa_ext,
                **kwargs,
            )
            return tx - ax, ty - ay
        bx, by, _ = self._parse_angles(xs, ys, {})
        if is_backend_array(tx):
            _, bx, by = coerce_coords(get_namespace(tx), tx, bx, by)
        return bx, by

    def _fermat_potential(self, x, y, xs, ys, kwargs):
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        bx, by = self._parse_source(tx, ty, xs, ys, kwargs)
        # Default reference: the lens-plane length of one internal unit
        ref = kwargs.pop("ref", (1.0 / self._Dd, 0.0))
        return _fermat_potential(
            self._pot,
            tx,
            ty,
            bx,
            by,
            self._Dd,
            self._strength,
            self._shear,
            self._kappa_ext,
            ref,
            **kwargs,
        )

    @physical_conversion("surfacedensity", pop=True)
    def critical_surface_density(self):
        """
        The critical surface density Sigma_cr = c^2 D_s / (4 pi G D_d D_ds).

        Returns
        -------
        float or Quantity
            Critical surface density (in Msun/pc^2 when ro and vo are set).

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        return 1.0 / (4.0 * numpy.pi * self._strength)

    @physical_conversion("dimensionless")
    def convergence(self, x, y, **kwargs):
        """
        The convergence, including the external convergence.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.surface_density (t, n, rmin, method, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        float or array
            kappa = Sigma / Sigma_cr + kappa_ext (dimensionless).

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        return _convergence(
            self._pot, tx, ty, self._Dd, self._strength, self._kappa_ext, **kwargs
        )

    @physical_conversion_tuple(["angle-arcsec", "angle-arcsec"])
    def deflection(self, x, y, **kwargs):
        """
        The reduced deflection angle alpha of the lens equation beta = theta - alpha(theta), including external shear and convergence.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.deflection (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        tuple of floats or arrays
            (alpha_x, alpha_y) in radians, or in arcseconds when ro and vo are set.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        return _deflection(
            self._pot,
            tx,
            ty,
            self._Dd,
            self._strength,
            self._shear,
            self._kappa_ext,
            **kwargs,
        )

    @physical_conversion_tuple(["angle-arcsec", "angle-arcsec"])
    def source_position(self, x, y, **kwargs):
        """
        The position in the source plane beta = theta - alpha(theta) of a ray seen at theta.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.deflection (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        tuple of floats or arrays
            (beta_x, beta_y) in radians, or in arcseconds when ro and vo are set.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        ax, ay = _deflection(
            self._pot,
            tx,
            ty,
            self._Dd,
            self._strength,
            self._shear,
            self._kappa_ext,
            **kwargs,
        )
        return tx - ax, ty - ay

    def _hessian(self, x, y, kwargs):
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        return _hessian(
            self._pot,
            tx,
            ty,
            self._Dd,
            self._strength,
            self._shear,
            self._kappa_ext,
            **kwargs,
        )

    @physical_conversion_tuple(["dimensionless", "dimensionless", "dimensionless"])
    def hessian(self, x, y, **kwargs):
        """
        The second derivatives with respect to angle of the lensing potential, including external shear and convergence.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.hessian (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        tuple of floats or arrays
            (psi_xx, psi_xy, psi_yy), dimensionless.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        return self._hessian(x, y, kwargs)

    @physical_conversion_tuple(["dimensionless", "dimensionless"])
    def shear(self, x, y, **kwargs):
        """
        The shear, including the external shear.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.hessian (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        tuple of floats or arrays
            (gamma_1, gamma_2) = ([psi_xx - psi_yy] / 2, psi_xy), dimensionless.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        pxx, pxy, pyy = self._hessian(x, y, kwargs)
        return 0.5 * (pxx - pyy), pxy

    @physical_conversion("dimensionless")
    def magnification(self, x, y, **kwargs):
        """
        The signed magnification of a point-like image.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.hessian (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        float or array
            mu = 1 / det(delta_ij - psi_ij); negative for images of negative parity.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        pxx, pxy, pyy = self._hessian(x, y, kwargs)
        return 1.0 / ((1.0 - pxx) * (1.0 - pyy) - pxy**2.0)

    @physical_conversion("angle2-arcsec2")
    def lensing_potential(self, x, y, **kwargs):
        """
        The lensing potential psi, including external shear and convergence, relative to a reference position.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            ref: tuple of angles (as x, y) where the result is zero; cannot be the center (default: the angle of one internal unit of length in the lens plane along x). Also the keywords of galpy.lensing.lensing_potential (t, n, rmin, npath, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        float or array
            psi(theta) - psi(ref) in radians^2, or in arcseconds^2 when ro and vo are set. Its gradient with respect to angle is the reduced deflection.

        Notes
        -----
        Only differences of the lensing potential have a meaning: the projection of the potential itself diverges for a lens of non-zero mass, so a constant is subtracted.

        - 2026-12-21 - Written - Bovy (UofT)

        """
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        ref = kwargs.pop("ref", (1.0 / self._Dd, 0.0))
        return _lensing_potential(
            self._pot,
            tx,
            ty,
            self._Dd,
            self._strength,
            self._shear,
            self._kappa_ext,
            ref,
            **kwargs,
        )

    @physical_conversion("angle2-arcsec2")
    def fermat_potential(self, x, y, xs=None, ys=None, **kwargs):
        """
        The Fermat potential phi = |theta - beta|^2 / 2 - psi(theta) of rays seen at theta from a source at beta.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        xs : float, array, or Quantity, optional
            Source position along x, as x (default: the source position of each ray, beta = theta - alpha(theta)).
        ys : float, array, or Quantity, optional
            Source position along y, as xs.
        **kwargs
            Keywords of Lens.lensing_potential (ref, t, n, rmin, npath, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        float or array
            Fermat potential in radians^2, or in arcseconds^2 when ro and vo are set, up to a constant: only differences between positions (e.g., between the images of one source) have a meaning, and these do not depend on ref.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        return self._fermat_potential(x, y, xs, ys, kwargs)

    @physical_conversion("time")
    def arrival_time(self, x, y, xs=None, ys=None, **kwargs):
        """
        The arrival time t = (1 + z_d) (D_d D_s / [c D_ds]) phi of rays seen at theta from a source at beta, up to a constant.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        xs : float, array, or Quantity, optional
            Source position along x, as x (default: the source position of each ray, beta = theta - alpha(theta)).
        ys : float, array, or Quantity, optional
            Source position along y, as xs.
        **kwargs
            Keywords of Lens.lensing_potential (ref, t, n, rmin, npath, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        float or array
            Arrival time in internal units, or in Gyr when ro and vo are set, up to a constant: only differences between the images of one source have a meaning (see Lens.time_delays).

        Notes
        -----
        Requires the deflector redshift zd to have been given to Lens.

        - 2026-12-21 - Written - Bovy (UofT)

        """
        return self._time_delay_distance() * self._fermat_potential(
            x, y, xs, ys, kwargs
        )

    def _time_delay_distance(self):
        if self._zd is None:
            raise ValueError(
                "galpy.lensing.Lens: arrival times and time delays require the deflector redshift; give zd= when setting up the Lens"
            )
        return _time_delay_distance(self._Dd, self._Ds, self._Dds, self._zd, self._vo)

    @physical_conversion("time")
    def time_delays(self, x, y, xs=None, ys=None, **kwargs):
        """
        The time delays between the images of a source, relative to the first image given.

        Parameters
        ----------
        x : array or Quantity
            Angles on the sky along x of the images: radians as floats, or a Quantity with units of angle or of length in the lens plane; the images are along the last axis.
        y : array or Quantity
            Angles on the sky along y of the images, as x.
        xs : float, array, or Quantity, optional
            Source position along x, as x (default: the source position of each ray, beta = theta - alpha(theta), which is the same for all images of one source).
        ys : float, array, or Quantity, optional
            Source position along y, as xs.
        **kwargs
            Keywords of Lens.lensing_potential (ref, t, n, rmin, npath, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        array
            Arrival time of each image minus that of the first one, in internal units, or in Gyr when ro and vo are set; positive for images that arrive later. With ``quantity=True``, use ``.to("day")`` for days.

        Notes
        -----
        Requires the deflector redshift zd to have been given to Lens. External convergence enters through the lensing potential only: the distances are those given to Lens.

        - 2026-12-21 - Written - Bovy (UofT)

        """
        arrival = self._time_delay_distance() * self._fermat_potential(
            x, y, xs, ys, kwargs
        )
        return arrival - arrival[..., :1]

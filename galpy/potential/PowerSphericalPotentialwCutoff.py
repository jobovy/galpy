###############################################################################
#   PowerSphericalPotentialwCutoff.py: spherical power-law potential w/ cutoff
#
#                                     amp
#                          rho(r)= ---------   e^{-(r/rc)^2}
#                                   r^\alpha
###############################################################################
import numpy
from scipy import special

from ..backend import coerce_coords, get_namespace, radial_limits, scalar_like
from ..backend._coerce import fill_where, where
from ..backend._namespaces import namespace_from_arrays
from ..backend.special import gamma as _gamma
from ..backend.special import gammainc as _gammainc
from ..util import conversion
from ..util._optional_deps import _JAX_LOADED
from .Potential import Potential, _normalize_requested, kms_to_kpcGyrDecorator

if _JAX_LOADED:
    import jax.numpy as jnp
    import jax.scipy.special as jspecial

# the second derivatives _quantities computes
_SECOND_RZ = {"R2deriv", "Rzderiv", "z2deriv"}


class PowerSphericalPotentialwCutoff(Potential):
    """Class that implements spherical potentials that are derived from
    power-law density models

    .. math::

        \\rho(r) = \\mathrm{amp}\\,\\left(\\frac{r_1}{r}\\right)^\\alpha\\,\\exp\\left(-(r/rc)^2\\right)

    """

    def __init__(
        self, amp=1.0, alpha=1.0, rc=1.0, normalize=False, r1=1.0, ro=None, vo=None
    ):
        """
        Initialize a power-law-density potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential. Can be a Quantity with units of mass density or Gxmass density.
        alpha : float, optional
            Inner power.
        rc : float or Quantity, optional
            Cut-off radius.
        r1 : float or Quantity, optional
            Reference radius for amplitude. Default is 1.0. Can be Quantity.
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        ro : float, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2013-06-28 - Written - Bovy (IAS)
        """
        Potential.__init__(self, amp=amp, ro=ro, vo=vo, amp_units="density")
        r1 = conversion.parse_length(r1, ro=self._ro)
        rc = conversion.parse_length(rc, ro=self._ro)
        self.alpha = alpha
        # Back to old definition
        self._amp = self._amp * (r1**self.alpha)
        self.rc = rc
        self._scale = self.rc
        self._backend_compatible = True
        if _normalize_requested(normalize):  # pragma: no cover
            self.normalize(normalize)
        self.hasC = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True
        self._nemo_accname = "PowSphwCut"

    def _c_args(self):
        """Return the parameters for C, without the amplitude: those of the
        density and the constants in the enclosed mass."""
        alpha, rc = float(self.alpha), float(self.rc)
        a = 1.5 - 0.5 * alpha
        return [alpha, rc, a, special.gamma(a), 2.0 * numpy.pi * rc ** (3.0 - alpha)]

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        # Phi(inf) = 2 pi rc^(2-alpha) Gamma(1-alpha/2): gammainc's slope at
        # x=inf is 0 times an infinite d x / d rc
        return radial_limits(
            xp.sqrt(R**2.0 + z**2.0),
            self._revaluate_body,
            atinf=2.0
            * numpy.pi
            * self.rc ** (2.0 - self.alpha)
            * scalar_like(R, _gamma(1.0 - self.alpha / 2.0)),
        )

    def _revaluate_body(self, r):
        xp = get_namespace(r)
        # guard r=0 in the dead branch (the 1/r term -> 0/0=NaN there) so the
        # xp.where stays finite under autodiff/jit; the value at r=0 is 0.
        rsafe = where(xp, r == 0, 1.0, r)
        out = (
            2.0
            * numpy.pi
            * self.rc ** (3.0 - self.alpha)
            * (
                1
                / self.rc
                * scalar_like(r, _gamma(1.0 - self.alpha / 2.0))
                * _gammainc(1.0 - self.alpha / 2.0, (rsafe / self.rc) ** 2.0)
                - scalar_like(r, _gamma(1.5 - self.alpha / 2.0))
                * _gammainc(1.5 - self.alpha / 2.0, (rsafe / self.rc) ** 2.0)
                / rsafe
            )
        )
        return where(xp, r == 0, 0.0, out)

    def _rforce(self, r):
        # Radial force (amp-free): -M(<r)/r^2. The enclosed mass is written with
        # the regularized lower incomplete gamma P(a,x)=gammainc(a,x), so the
        # whole force path is backend-agnostic and jit-clean -- gammainc and
        # gamma are native (and reliable) on numpy/jax/torch, unlike the
        # hyp1f1 form of _mass (which only the numpy mass API still uses).
        return (
            -2.0
            * numpy.pi
            * self.rc ** (3.0 - self.alpha)
            * scalar_like(r, _gamma(1.5 - 0.5 * self.alpha))
            * _gammainc(1.5 - 0.5 * self.alpha, (r / self.rc) ** 2.0)
            / r**2.0
        )

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R * R + z * z)
        return self._rforce(r) * R / r

    def _zforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R * R + z * z)
        return self._rforce(r) * z / r

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R * R + z * z)
        return 4.0 * numpy.pi * r ** (-2.0 - self.alpha) * xp.exp(
            -((r / self.rc) ** 2.0)
        ) * R**2.0 + self._mass(r) / r**5.0 * (z**2.0 - 2.0 * R**2.0)

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R * R + z * z)
        return 4.0 * numpy.pi * r ** (-2.0 - self.alpha) * xp.exp(
            -((r / self.rc) ** 2.0)
        ) * z**2.0 + self._mass(r) / r**5.0 * (R**2.0 - 2.0 * z**2.0)

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R * R + z * z)
        return (
            R
            * z
            * (
                4.0
                * numpy.pi
                * r ** (-2.0 - self.alpha)
                * xp.exp(-((r / self.rc) ** 2.0))
                - 3.0 * self._mass(r) / r**5.0
            )
        )

    def _quantities(self, R, z, phi=0.0, t=0.0, *, which):
        # Phi, the forces and the second derivatives in R and z, amp-free: on
        # a backend from one evaluation of the two incomplete gamma functions
        # (the separate methods each take their own, which a compiler does
        # not merge); numpy, and the phi derivatives: the separate methods
        xp = get_namespace(R, z)
        need = set(which)
        if xp is numpy or not need & {"Phi", "Rforce", "zforce", *_SECOND_RZ}:
            return {}
        R, z = coerce_coords(xp, R, z)
        a1, a2 = 1.0 - self.alpha / 2.0, 1.5 - self.alpha / 2.0
        r = xp.sqrt(R * R + z * z)
        # (at a benign radius where r is 0 or infinite, whose limits are
        # selected as _evaluate's and _mass's radial_limits select them)
        r0, rinf = r == 0.0, xp.isinf(r)
        rs = fill_where(xp, r0 | rinf, r, 1.0)
        x = (rs / self.rc) ** 2.0
        c = 2.0 * numpy.pi * self.rc ** (3.0 - self.alpha)
        Ga2 = scalar_like(r, _gamma(a2))
        G2 = _gammainc(a2, x)
        rforce = -c * Ga2 * G2 / r**2.0
        out = {"Rforce": rforce * R / r, "zforce": rforce * z / r}
        if "Phi" in need:
            Ga1 = scalar_like(r, _gamma(a1))
            Phi = c * (1 / self.rc * Ga1 * _gammainc(a1, x) - Ga2 * G2 / rs)
            out["Phi"] = where(
                xp,
                r0,
                0.0,
                where(
                    xp, rinf, 2.0 * numpy.pi * self.rc ** (2.0 - self.alpha) * Ga1, Phi
                ),
            )
        if need & _SECOND_RZ:
            mass = where(xp, r0, 0.0, c * Ga2 * where(xp, rinf, 1.0, G2))
            dterm = (
                4.0
                * numpy.pi
                * r ** (-2.0 - self.alpha)
                * xp.exp(-((r / self.rc) ** 2.0))
            )
            m5 = mass / r**5.0
            out["R2deriv"] = dterm * R**2.0 + m5 * (z**2.0 - 2.0 * R**2.0)
            out["Rzderiv"] = R * z * (dterm - 3.0 * m5)
            out["z2deriv"] = dterm * z**2.0 + m5 * (R**2.0 - 2.0 * z**2.0)
        return out

    def _rforce_jax(self, r):
        if not _JAX_LOADED:  # pragma: no cover
            raise ImportError(
                "Making use of the _rforce_jax function requires the google/jax library"
            )
        return (
            -self._amp
            * 2.0
            * numpy.pi
            * self.rc ** (3.0 - self.alpha)
            * jspecial.gammainc(1.5 - 0.5 * self.alpha, (r / self.rc) ** 2.0)
            * numpy.exp(jspecial.gammaln(1.5 - 0.5 * self.alpha))
            / r**2
        )

    def _ddensdr(self, r, t=0.0):
        # data-first (dispatch on r's own namespace): consumed via jax/torch
        # autodiff by the spherical DF machinery, which may pass a tracer under a
        # forced other backend.
        xp = namespace_from_arrays((r,)) or numpy
        return (
            -scalar_like(r, self._amp)
            * r ** (-1.0 - self.alpha)
            * xp.exp(-((r / self.rc) ** 2.0))
            * (2.0 * r**2.0 / self.rc**2.0 + self.alpha)
        )

    def _d2densdr2(self, r, t=0.0):
        xp = get_namespace(r)
        return (
            scalar_like(r, self._amp)
            * r ** (-2.0 - self.alpha)
            * xp.exp(-((r / self.rc) ** 2))
            * (
                self.alpha**2.0
                + self.alpha
                + 4 * self.alpha * r**2.0 / self.rc**2.0
                - 2.0 * r**2.0 / self.rc**2.0
                + 4.0 * r**4.0 / self.rc**4.0
            )
        )

    def _ddenstwobetadr(self, r, beta=0):
        """
        Evaluate the radial density derivative x r^(2beta) for this potential.

        Parameters
        ----------
        r : float
            Spherical radius.
        beta : int, optional
            Power of r in the density derivative. Default is 0.

        Returns
        -------
        float
            The derivative of rho x r^{2beta} / d r.

        Notes
        -----
        - 2021-03-15 - Written - Lane (UofT)
        """
        # data-first (dispatch on r's own namespace): consumed via jax/torch
        # autodiff by the spherical DF machinery, which may pass a tracer under a
        # forced other backend.
        xp = namespace_from_arrays((r,)) or numpy
        return (
            -scalar_like(r, self._amp)
            * xp.exp(-((r / self.rc) ** 2.0))
            / r ** (self.alpha - 2.0 * beta)
            * ((self.alpha - 2.0 * beta) / r + 2.0 * r / self.rc**2.0)
        )

    def _dens(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        return radial_limits(
            xp.sqrt(R**2.0 + z**2.0),
            lambda r: 1.0 / r**self.alpha * xp.exp(-((r / self.rc) ** 2.0)),
            atinf=0.0,
        )

    def _mass(self, R, z=None, t=0.0):
        if z is not None:
            raise AttributeError  # use general implementation
        # M(<R) via the regularized lower incomplete gamma P(a,x)=gammainc(a,x).
        # This is backend-agnostic/jit-clean and needs no separate R=inf branch:
        # gammainc(a, inf)=1 recovers the total mass automatically. (The previous
        # hyp1f1 form is an equivalent representation; values agree to ~1e-15.)
        # gammainc(a, x) has an infinite slope at x=0 (a<1) and a zero one at
        # x=inf, each against a zero / infinite d x / d rc
        total = (
            2.0
            * numpy.pi
            * self.rc ** (3.0 - self.alpha)
            * scalar_like(R, _gamma(1.5 - 0.5 * self.alpha))
        )
        return radial_limits(
            R,
            lambda R: (
                2.0
                * numpy.pi
                * self.rc ** (3.0 - self.alpha)
                * scalar_like(R, _gamma(1.5 - 0.5 * self.alpha))
                * _gammainc(1.5 - 0.5 * self.alpha, (R / self.rc) ** 2.0)
            ),
            at0=0.0,
            atinf=total,
        )

    @kms_to_kpcGyrDecorator
    def _nemo_accpars(self, vo, ro):
        ampl = self._amp * vo**2.0 * ro ** (self.alpha - 2.0)
        return f"0,{ampl},{self.alpha},{self.rc * ro}"

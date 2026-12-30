###############################################################################
#   TriaxialGaussianPotential.py: Potential of a triaxial Gaussian stratified
#                                 on similar ellipsoids
#
#                                 \rho(x,y,z) ~ exp(-m^2/[2\sigma^2])
#
#                                 with m^2 = x^2+y^2/b^2+z^2/c^2
#
###############################################################################
import numpy
from scipy import optimize, special

from ..util import conversion
from ..util._optional_deps import _JAX_LOADED
from .EllipsoidalPotential import EllipsoidalPotential

if _JAX_LOADED:
    import jax.numpy as jnp
    from jax.scipy.special import erf as _jax_erf


class TriaxialGaussianPotential(EllipsoidalPotential):
    """Potential of a triaxial Gaussian (`Emsellem et al. 1994 <https://ui.adsabs.harvard.edu/abs/1994A%26A...285..723E/abstract>`__):

    .. math::

        \\rho(x,y,z) = \\frac{\\mathrm{amp}}{(2\\pi\\,\\sigma)^{3/2}\\,b\\,c}\\,e^{-\\frac{m^2}{2\\sigma^2}}

    where :math:`\\mathrm{amp} = GM` is the total mass and :math:`m^2 = x^2+y^2/b^2+z^2/c^2`.
    """

    def __init__(
        self,
        amp=1.0,
        sigma=5.0,
        b=1.0,
        c=1.0,
        zvec=None,
        pa=None,
        glorder=50,
        normalize=False,
        ro=None,
        vo=None,
    ):
        """
        Initialize a triaxial Gaussian potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or Gxmass.
        sigma : float or Quantity, optional
            Gaussian dispersion scale.
        b : float, optional
            y-to-x axis ratio of the density.
        c : float, optional
            z-to-x axis ratio of the density.
        zvec : numpy.ndarray, optional
            If set, a unit vector that corresponds to the z axis.
        pa : float or Quantity, optional
            If set, the position angle of the x axis.
        glorder : int, optional
            If set, compute the relevant force and potential integrals with Gaussian quadrature of this order.
        normalize : bool or float, optional
            If True, normalize the potential (default: False). If a float, normalize the potential to this value.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2020-08-18 - Started - Bovy (UofT)

        """
        EllipsoidalPotential.__init__(
            self,
            amp=amp,
            b=b,
            c=c,
            zvec=zvec,
            pa=pa,
            glorder=glorder,
            ro=ro,
            vo=vo,
            amp_units="mass",
        )
        sigma = conversion.parse_length(sigma, ro=self._ro)
        self._sigma = sigma
        self._twosigma2 = 2.0 * self._sigma**2
        self._scale = self._sigma
        # exp(-m^2/[2 sigma^2]) < 3e-18 beyond 9 sigma
        self._mcut2 = 81.0 * self._sigma**2.0
        # Adjust amp
        self._amp /= (2.0 * numpy.pi) ** 1.5 * self._sigma**3.0 * self._b * self._c
        if normalize or (
            isinstance(normalize, (int, float)) and not isinstance(normalize, bool)
        ):  # pragma: no cover
            self.normalize(normalize)
        self.hasC = not self._glorder is None
        self.hasC_dxdv = self.hasC and self._aligned
        # full 3D Hessian in C via the EllipsoidalPotential GL angle integral
        # (aligned frame only)
        self.hasC_dxdv3d = self.hasC_dxdv
        self.hasC_dens = self.hasC  # works if mdens is defined, necessary for hasC
        return None

    def _setup_gl(self, glorder, inner_slope=0.0):
        # The nodes of EllipsoidalPotential are for densities that fall as a
        # power law: they turn the cut-off of a Gaussian at s ~ sigma / r into
        # an edge, while Gauss-Legendre in s resolves it. For a
        # very flattened Gaussian, the factors 1 - e^2 s^2, e^2 = 1 - q^2 with
        # q = min(1,b,c), are too close to zero at s = 1 for this; then use
        #
        #   s = tanh(k v) / tanh(k)
        #
        # with the smallest k that moves their zero from s = 1/e to v = v0,
        # where glorder nodes in v integrate them to ~exp(-30)
        self._glorder = glorder
        if self._glorder is None:
            self._glx, self._glw = None, None
            return None
        v, w = numpy.polynomial.legendre.leggauss(self._glorder)
        self._glx, self._glw = 0.5 * v + 0.5, w * 0.5
        e = numpy.sqrt(1.0 - min(1.0, self._b, self._c) ** 2.0)
        v0 = 0.5 + 0.5 * numpy.cosh(15.0 / self._glorder)
        if e * v0 > 1.0:
            k = optimize.brentq(
                lambda k: e * numpy.tanh(k * v0) - numpy.tanh(k),
                1e-8,
                numpy.arctanh(e),
            )
            self._glw *= k / numpy.tanh(k) / numpy.cosh(k * self._glx) ** 2.0
            self._glx = numpy.tanh(k * self._glx) / numpy.tanh(k)
        return None

    def _psi(self, m):
        """\\psi(m) = -\\int_m^\\infty d m^2 \rho(m^2)"""
        return -self._twosigma2 * numpy.exp(-(m**2.0) / self._twosigma2)

    def _mdens(self, m):
        """Density as a function of m"""
        return numpy.exp(-(m**2) / self._twosigma2)

    def _mdens_deriv(self, m):
        """Derivative of the density as a function of m"""
        return -2.0 * m * numpy.exp(-(m**2) / self._twosigma2) / self._twosigma2

    def _check_spherical_jax(self, name):
        if not _JAX_LOADED:  # pragma: no cover
            raise ImportError(f"Making use of {name} requires the google/jax library")
        if self._b != 1.0 or self._c != 1.0:
            raise NotImplementedError(
                f"{name} of TriaxialGaussianPotential is only implemented for a spherical Gaussian (b = c = 1)"
            )

    def _rforce_jax(self, r):
        """
        Evaluate the radial force of a spherical Gaussian (b = c = 1) with JAX.

        Parameters
        ----------
        r : float or jax array
            Spherical radius.

        Returns
        -------
        float or jax array
            The radial force -G M(<r) / r^2, with the amplitude.

        Notes
        -----
        - With u = r / (sqrt(2) sigma): M(<r) / M = erf(u) - 2 u exp(-u^2) / sqrt(pi), whose two terms cancel at small u; for u < 1/2 the series (4 / sqrt(pi)) sum_n (-1)^n u^(2n+3) / [n! (2n+3)] of the same function is used, to 12 terms.
        - 2026-12-30 - Written - Bovy (UofT)

        """
        self._check_spherical_jax("_rforce_jax")
        # self._amp is the mass over (2 pi)^(3/2) sigma^3
        mass = self._amp * (2.0 * numpy.pi) ** 1.5 * self._sigma**3.0
        u = r / (numpy.sqrt(2.0) * self._sigma)
        small = u < 0.5
        ubig = jnp.where(small, 1.0, u)  # keeps the dead branches finite
        usmall = jnp.where(small, u, 0.25)
        closed = _jax_erf(ubig) - 2.0 * ubig * jnp.exp(-(ubig**2.0)) / numpy.sqrt(
            numpy.pi
        )
        # series of the enclosed-mass fraction over u^3
        series, term = 0.0, 1.0
        for n in range(12):
            series = series + term / (2.0 * n + 3.0)
            term = -term * usmall**2.0 / (n + 1.0)
        series = 4.0 / numpy.sqrt(numpy.pi) * series
        # -M(<r) / r^2 = -M frac / (2 sigma^2 u^2)
        return (
            -mass
            / self._twosigma2
            * jnp.where(small, series * usmall, closed / ubig**2.0)
        )

    def _ddenstwobetadr(self, r, beta=0):
        """
        Evaluate the radial density derivative x r^(2beta) of a spherical Gaussian (b = c = 1).

        Parameters
        ----------
        r : float or jax array
            Spherical radius.
        beta : float, optional
            Power of r in the density derivative. Default is 0.

        Returns
        -------
        float or jax array
            The derivative of the density times r^(2beta).

        Notes
        -----
        - 2026-12-30 - Written - Bovy (UofT)

        """
        self._check_spherical_jax("_ddenstwobetadr")
        return (
            self._amp
            * jnp.exp(-(r**2.0) / self._twosigma2)
            * r ** (2.0 * beta - 1.0)
            * (2.0 * beta - r**2.0 / self._sigma**2.0)
        )

    def _mass(self, R, z=None, t=0.0):
        if not z is None:
            raise AttributeError  # Hack to fall back to general
        return (
            numpy.pi
            * self._b
            * self._c
            * self._twosigma2
            * self._sigma
            * (
                numpy.sqrt(2.0 * numpy.pi)
                * special.erf(R / self._sigma / numpy.sqrt(2.0))
                - 2.0 * R / self._sigma * numpy.exp(-(R**2.0) / self._twosigma2)
            )
        )

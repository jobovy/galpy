###############################################################################
#   TriaxialGaussianPotential.py: Potential of a triaxial Gaussian stratified
#                                 on similar ellipsoids
#
#                                 \rho(x,y,z) ~ exp(-m^2/[2\sigma^2])
#
#                                 with m^2 = x^2+y^2/b^2+z^2/c^2
#
###############################################################################
import math

import numpy
from scipy import optimize

from ..backend import (
    as_backend_constant,
    coerce_coords,
    concretely_true,
    get_namespace,
    is_backend_array,
)
from ..backend import special as _bspecial
from ..backend._namespaces import namespace_from_arrays, requires_backend_grad
from ..util import conversion
from ..util._optional_deps import _JAX_LOADED
from .EllipsoidalPotential import EllipsoidalPotential
from .Potential import _normalize_requested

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
        self._amp = self._amp / (
            (2.0 * numpy.pi) ** 1.5 * self._sigma**3.0 * self._b * self._c
        )
        self._backend_compatible = True
        if _normalize_requested(normalize):  # pragma: no cover
            self.normalize(normalize)
        self.hasC = not self._glorder is None
        self.hasC_dxdv = self.hasC and self._aligned
        # full 3D Hessian in C via the EllipsoidalPotential GL angle integral
        # (aligned frame only)
        self.hasC_dxdv3d = self.hasC_dxdv
        self.hasC_dens = self.hasC  # works if mdens is defined, necessary for hasC
        # (axis ratios that are traced or differentiated are not fixed to 1)
        self._spherical = not requires_backend_grad(self._b, self._c) and all(
            concretely_true(q == 1.0) for q in (self._b, self._c)
        )
        return None

    @staticmethod
    def _gl_nodes(glorder, b, c, inner_slope, maxp=numpy.inf):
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
        v, w = numpy.polynomial.legendre.leggauss(glorder)
        v, w = 0.5 * v + 0.5, w * 0.5
        v0 = 0.5 + 0.5 * math.cosh(15.0 / glorder)
        params = [p for p in (b, c) if is_backend_array(p)]
        if len(params) == 0:
            e = numpy.sqrt(1.0 - min(1.0, b, c) ** 2.0)
            if e * v0 <= 1.0:
                return v, w
            k = optimize.brentq(
                lambda k: e * numpy.tanh(k * v0) - numpy.tanh(k),
                1e-8,
                numpy.arctanh(e),
            )
            w = w * (k / numpy.tanh(k) / numpy.cosh(k * v) ** 2.0)
            return numpy.tanh(k * v) / numpy.tanh(k), w
        # the same for values that are not known (jax.jit, vmap); a few
        # bisections are enough, because every k gives a valid rule
        xp = get_namespace(*params)
        b, c = coerce_coords(xp, b, c)
        q = xp.where(b < c, b, c)
        q = xp.where(q < 1.0, q, 1.0)
        e = xp.sqrt(1.0 - q**2.0)
        stretch = e * v0 > 1.0
        e = xp.where(stretch, e, 0.99)
        low, high = 0.0 * e, xp.atanh(e)
        for _ in range(12):
            k = 0.5 * (low + high)
            above = e * xp.tanh(k * v0) > xp.tanh(k)
            low, high = xp.where(above, k, low), xp.where(above, high, k)
        v, w = (as_backend_constant(xp, a, e) for a in (v, w))
        x = xp.where(stretch, xp.tanh(high * v) / xp.tanh(high), v)
        w = xp.where(stretch, w * high / xp.tanh(high) / xp.cosh(high * v) ** 2.0, w)
        return x, w

    def _psi(self, m):
        """\\psi(m) = -\\int_m^\\infty d m^2 \rho(m^2)"""
        xp = get_namespace(m)
        return -self._twosigma2 * xp.exp(-(m**2.0) / self._twosigma2)

    def _mdens(self, m):
        """Density as a function of m"""
        xp = get_namespace(m)
        return xp.exp(-(m**2) / self._twosigma2)

    def _mdens_deriv(self, m):
        """Derivative of the density as a function of m"""
        xp = get_namespace(m)
        return -2.0 * m * xp.exp(-(m**2) / self._twosigma2) / self._twosigma2

    # The hooks that galpy.df.constantbetadf asks of a potential only exist for a
    # spherical Gaussian (properties, so that a copy with other parameters, as
    # host_copy makes, uses its own)
    @property
    def _rforce_jax(self):
        return self._spherical_hook("_rforce_jax")

    @property
    def _ddenstwobetadr(self):
        return self._spherical_hook("_ddenstwobetadr")

    def _spherical_hook(self, name):
        if not self._spherical or (name == "_rforce_jax" and not _JAX_LOADED):
            raise AttributeError(
                f"{name} is only available for a spherical TriaxialGaussianPotential"
            )
        return getattr(self, f"{name}_spherical")

    def _rforce_jax_spherical(self, r):
        """
        Evaluate the radial force of a spherical Gaussian (b = c = 1) with JAX; available as _rforce_jax for a spherical Gaussian only.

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

    def _ddenstwobetadr_spherical(self, r, beta=0):
        """
        Evaluate the radial density derivative x r^(2beta) of a spherical Gaussian (b = c = 1); available as _ddenstwobetadr for a spherical Gaussian only.

        Parameters
        ----------
        r : float or array
            Spherical radius.
        beta : float, optional
            Power of r in the density derivative. Default is 0.

        Returns
        -------
        float or array
            The derivative of the density times r^(2beta).

        Notes
        -----
        - 2026-12-30 - Written - Bovy (UofT)

        """
        # (r's own namespace: a jax tracer also when another backend is forced)
        xp = namespace_from_arrays((r, self._twosigma2)) or numpy
        return (
            self._amp
            * xp.exp(-(r**2.0) / self._twosigma2)
            * r ** (2.0 * beta - 1.0)
            * (2.0 * beta - r**2.0 / self._sigma**2.0)
        )

    def _mass(self, R, z=None, t=0.0):
        if not z is None:
            raise AttributeError  # Hack to fall back to general
        xp = get_namespace(R)
        return (
            numpy.pi
            * self._b
            * self._c
            * self._twosigma2
            * self._sigma
            * (
                numpy.sqrt(2.0 * numpy.pi)
                * _bspecial.erf(R / self._sigma / numpy.sqrt(2.0))
                - 2.0 * R / self._sigma * xp.exp(-(R**2.0) / self._twosigma2)
            )
        )

###############################################################################
#   IsochronePotential.py: The isochrone potential
#
#                                     - amp
#                          Phi(r)= ---------------------
#                                   b + sqrt{b^2+r^2}
###############################################################################
import math

import numpy

from ..backend import coerce_coords, get_namespace, radial_limits
from ..backend._coerce import as_backend_constant
from ..util import conversion
from .Potential import Potential, _normalize_requested

# Gauss-Legendre rule on [0,1] for the surface density
_SURFDENS_NODES, _SURFDENS_WEIGHTS = numpy.polynomial.legendre.leggauss(16)
_SURFDENS_NODES = 0.5 * (_SURFDENS_NODES + 1.0)
_SURFDENS_WEIGHTS = 0.5 * _SURFDENS_WEIGHTS


class IsochronePotential(Potential):
    """Class that implements the Isochrone potential

    .. math::

        \\Phi(r) = -\\frac{\\mathrm{amp}}{b+\\sqrt{b^2+r^2}}

    with :math:`\\mathrm{amp} = GM` the total mass.
    """

    def __init__(self, amp=1.0, b=1.0, normalize=False, ro=None, vo=None):
        """
        Initialize an isochrone potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential, the total mass. Can be a Quantity with units of mass or Gxmass.
        b : float or Quantity, optional
            Scale radius of the isochrone potential.
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1. Default is False.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2013-09-08 - Written - Bovy (IAS)
        """
        Potential.__init__(self, amp=amp, ro=ro, vo=vo, amp_units="mass")
        b = conversion.parse_length(b, ro=self._ro)
        self.b = b
        self._scale = self.b
        self.b2 = self.b**2.0
        self._backend_compatible = True
        if _normalize_requested(normalize):  # pragma: no cover
            self.normalize(normalize)
        self.hasC = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r2 = R**2.0 + z**2.0
        rb = xp.sqrt(r2 + self.b2)
        return -1.0 / (self.b + rb)

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r2 = R**2.0 + z**2.0
        rb = xp.sqrt(r2 + self.b2)
        dPhidrr = -1.0 / rb / (self.b + rb) ** 2.0
        return dPhidrr * R

    def _zforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r2 = R**2.0 + z**2.0
        rb = xp.sqrt(r2 + self.b2)
        dPhidrr = -1.0 / rb / (self.b + rb) ** 2.0
        return dPhidrr * z

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r2 = R**2.0 + z**2.0
        rb = xp.sqrt(r2 + self.b2)
        return (
            -(
                -(self.b**3.0)
                - self.b * z**2.0
                + (2.0 * R**2.0 - z**2.0 - self.b**2.0) * rb
            )
            / rb**3.0
            / (self.b + rb) ** 3.0
        )

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r2 = R**2.0 + z**2.0
        rb = xp.sqrt(r2 + self.b2)
        return (
            -(
                -(self.b**3.0)
                - self.b * R**2.0
                - (R**2.0 - 2.0 * z**2.0 + self.b**2.0) * rb
            )
            / rb**3.0
            / (self.b + rb) ** 3.0
        )

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r2 = R**2.0 + z**2.0
        rb = xp.sqrt(r2 + self.b2)
        return -R * z * (self.b + 3.0 * rb) / rb**3.0 / (self.b + rb) ** 3.0

    def _dens(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r2 = R**2.0 + z**2.0

        def dens(r2):
            rb = xp.sqrt(r2 + self.b2)
            # = [3 (b + rb) rb^2 - r^2 (b + 3 rb)] / [4 pi rb^3 (b + rb)^3],
            # in which the numerator cancels at r >> b
            return (
                self.b
                * (2.0 * rb + self.b)
                / rb**3.0
                / (self.b + rb) ** 2.0
                / 4.0
                / math.pi
            )

        # inf - inf at r = inf, where the density is 0
        return radial_limits(
            r2, lambda x: dens(r2 if x is r2 else x), atinf=0.0, numpy_too=True
        )

    def _surfdens(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        if xp is not numpy:
            return self._surfdens_quadrature_backend(xp, *coerce_coords(xp, R, z))
        # The closed form has a factor R^-3 in front of terms that cancel at
        # R << b (relative error 1e-12 at R = 0.1 b, 3e-7 at 1e-3 b, order
        # one at 1e-6 b), so it is used for R >= b, where it is at
        # round-off, and the integral is done numerically for R < b
        if numpy.ndim(R) == 0 and numpy.ndim(z) == 0:
            if R >= self.b:
                return self._surfdens_closed(R, z)
            return self._surfdens_quadrature(R, z)
        R, z = numpy.broadcast_arrays(
            numpy.asarray(R, dtype="float"), numpy.asarray(z, dtype="float")
        )
        outer = R >= self.b
        inner = ~outer
        out = numpy.empty(R.shape)
        if numpy.any(outer):
            out[outer] = self._surfdens_closed(R[outer], z[outer])
        if numpy.any(inner):
            out[inner] = self._surfdens_quadrature(R[inner], z[inner])
        return out

    def _surfdens_closed(self, R, z):
        # Sigma(R,z) in closed form; for an infinite z its limit, with the
        # sign of z
        infinite = numpy.isinf(z)
        anyinfinite = numpy.any(infinite)
        if anyinfinite:
            limit = numpy.sign(z) * (
                self.b
                * (
                    numpy.pi / 2.0
                    - numpy.arctan(self.b / R)
                    - self.b * R / (self.b**2 + R**2)
                )
                / R**3
                / 2.0
                / numpy.pi
            )
            if numpy.ndim(z) == 0:
                return limit
            z = numpy.where(infinite, 1.0, z)
        r2 = R**2.0 + z**2.0
        rb = numpy.sqrt(r2 + self.b2)
        out = (
            self.b
            * (
                (R * z) / r2
                - (self.b * R * z * (self.b**2 + 2.0 * R**2 + z**2))
                / ((self.b**2 + R**2) * r2 * rb)
                + numpy.arctan(z / R)
                - numpy.arctan(self.b * z / R / rb)
            )
            / R**3
            / 2.0
            / numpy.pi
        )
        return numpy.where(infinite, limit, out) if anyinfinite else out

    def _surfdens_quadrature(self, R, z):
        # With beta^2 = b^2 + R^2, rho = b (2 s + b) / [4 pi (b + s)^2 s^3]
        # depends on z through s = sqrt(beta^2 + z^2). With z = beta sinh(u)
        # and t = tanh(u/2), A = beta + b, B = beta - b, T = z / (s + beta):
        #
        #   Sigma = b / (pi beta^2) int_0^T dt (1 - t^2)^2
        #           [(2 beta + b) + (2 beta - b) t^2] / [(A + B t^2) (1 + t^2)]^2
        #
        # The integrand has its poles at +/- i and +/- i sqrt(A/B), at
        # least at distance one from [0, T] for all R and z (B >= 0), so the
        # error of an n-point Gauss-Legendre rule decreases at least as
        # 4.6^(-2n): the 16 nodes used give round-off everywhere. An infinite
        # z is T = +/- 1
        scalar = numpy.ndim(R) == 0 and numpy.ndim(z) == 0
        if scalar:
            # Plain floats: much less overhead than arrays of one element
            R, z = float(R), float(z)
            beta = numpy.sqrt(self.b2 + R * R)
            if numpy.isinf(z):
                T = numpy.sign(z)
            else:
                T = z / (numpy.sqrt(beta * beta + z * z) + beta)
            Tn = T
        else:
            R, z = numpy.broadcast_arrays(
                numpy.asarray(R, dtype="float"), numpy.asarray(z, dtype="float")
            )
            beta = numpy.sqrt(self.b2 + R * R)
            infinite = numpy.isinf(z)
            if numpy.any(infinite):
                zf = numpy.where(infinite, 1.0, z)
                T = numpy.where(
                    infinite,
                    numpy.sign(z),
                    zf / (numpy.sqrt(beta * beta + zf * zf) + beta),
                )
            else:
                T = z / (numpy.sqrt(beta * beta + z * z) + beta)
            R, beta, Tn = R[..., None], beta[..., None], T[..., None]
        A = beta + self.b
        # beta - b without cancellation
        B = R * R / A
        t2 = Tn * _SURFDENS_NODES
        t2 = t2 * t2
        # (factor by factor: no overflow at large R)
        f = (1.0 - t2) / (A + B * t2) / (1.0 + t2)
        return (
            self.b
            / numpy.pi
            * T
            * numpy.sum(
                _SURFDENS_WEIGHTS
                * f
                * f
                * ((2.0 + self.b / beta) + (2.0 - self.b / beta) * t2)
                / beta,
                axis=-1,
            )
        )

    def _surfdens_quadrature_backend(self, xp, R, z):
        # _surfdens_quadrature for jax and torch, used at any R: it is at
        # round-off for R >= b as well
        beta = xp.sqrt(self.b2 + R * R)
        infinite = xp.isinf(z)
        zf = xp.where(infinite, 1.0, z)
        T = xp.where(infinite, xp.sign(z), zf / (xp.sqrt(beta * beta + zf * zf) + beta))
        nodes, weights = (
            as_backend_constant(xp, v, T) for v in (_SURFDENS_NODES, _SURFDENS_WEIGHTS)
        )
        A = (beta + self.b)[..., None]
        B = (R * R)[..., None] / A
        t2 = (T[..., None] * nodes) ** 2.0
        f = (1.0 - t2) / (A + B * t2) / (1.0 + t2)
        bb = (self.b / beta)[..., None]
        out = xp.sum(weights * f * f * ((2.0 + bb) + (2.0 - bb) * t2), axis=-1)
        return self.b / math.pi * T * out / beta

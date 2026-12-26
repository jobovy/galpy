###############################################################################
#   BurkertPotential.py: Potential with a Burkert density
###############################################################################
import numpy
from scipy import special

from ..util import conversion
from ._smallr import radial_limits, small_r_select
from .Potential import _surfdens_at_infinite_height
from .SphericalPotential import SphericalPotential

# Below this x = r/a, Phi and the radial force use cancellation-free forms (the
# closed forms lose eps/x and eps/x^3 there); 10 terms of the force series
# reach ~1e-24 at x = 0.25. Above it the original formulas. BurkertPotential.c
# does the same.
_BURKERT_SMALL_X = 0.25
_BURKERT_NTERMS = 10

# Below this |y|, arctan(sqrt(y)) / sqrt(y) is its series in y, of which 12
# terms reach round-off
_ARCTANC_SMALL_Y = 0.05
_ARCTANC_COEFFS = tuple((-1.0) ** k / (2 * k + 1) for k in range(12))


class BurkertPotential(SphericalPotential):
    """BurkertPotential.py: Potential with a Burkert density

    .. math::

        \\rho(r) = \\frac{\\mathrm{amp}}{(1+r/a)\\,(1+[r/a]^2)}

    """

    def __init__(self, amp=1.0, a=2.0, normalize=False, ro=None, vo=None):
        """
        Initialize a Burkert-density potential [1]_.

        Parameters
        ----------
        amp : float or Quantity
            Amplitude to be applied to the potential. Can be a Quantity with units of mass density or Gxmass density.
        a : float or Quantity
            Scale radius.
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1. Default is False.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2013-04-10 - Written - Bovy (IAS)
        - 2020-03-30 - Re-implemented using SphericalPotential - Bovy (UofT)

        References
        ----------
        .. [1] Burkert (1995), Astrophysical Journal, 447, L25. ADS: https://ui.adsabs.harvard.edu/abs/1995ApJ...447L..25B.
        """
        SphericalPotential.__init__(self, amp=amp, ro=ro, vo=vo, amp_units="density")
        a = conversion.parse_length(a, ro=self._ro, vo=self._vo)
        self.a = a
        self._scale = self.a
        if normalize or (
            isinstance(normalize, (int, float)) and not isinstance(normalize, bool)
        ):  # pragma: no cover
            self.normalize(normalize)
        self.hasC = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True
        return None

    def _revaluate(self, r, t=0.0):
        """Potential as a function of r and time"""
        # Phi(0) = -pi^2 a^2 (the closed form's 0 * inf there was NaN)
        return radial_limits(
            r,
            lambda r: small_r_select(
                r,
                _BURKERT_SMALL_X * self.a,
                self._revaluate_small,
                self._revaluate_generic,
                0.05 * self.a,
            ),
            at0=-(numpy.pi**2.0) * self.a**2.0,
        )

    def _revaluate_small(self, r):
        # the -pi/x and 2 arctan(1/x)/x terms of the generic form cancel (eps/x
        # lost at x << 1); with arctan(1/x) = pi/2 - arctan(x) none exceeds O(1)
        x = r / self.a
        return (
            -(self.a**2.0)
            * numpy.pi
            * (
                numpy.pi
                - 2.0 * (1.0 / x + 1.0) * numpy.arctan(x)
                + (1.0 / x + 1.0) * (2.0 * numpy.log1p(x) - numpy.log1p(x**2.0))
                + 2.0 / x * numpy.log1p(x**2.0)
            )
        )

    def _revaluate_generic(self, r):
        x = r / self.a
        return (
            -(self.a**2.0)
            * numpy.pi
            * (
                -numpy.pi / x
                + 2.0 * (1.0 / x + 1) * numpy.arctan(1 / x)
                + (1.0 / x + 1) * numpy.log((1.0 + 1.0 / x) ** 2.0 / (1.0 + 1 / x**2.0))
                + special.xlogy(2.0 / x, 1.0 + x**2.0)
            )
        )

    # Previous way, not stable as r -> infty
    # return -self.a**2.*numpy.pi/x*(-numpy.pi+2.*(1.+x)*numpy.arctan(1/x)
    #                                +2.*(1.+x)*numpy.log(1.+x)
    #                                +(1.-x)*numpy.log(1.+x**2.))

    def _rforce(self, r, t=0.0):
        return small_r_select(
            r,
            _BURKERT_SMALL_X * self.a,
            self._rforce_small,
            self._rforce_generic,
            0.05 * self.a,
        )

    def _rforce_small(self, r):
        # the generic bracket cancels to O(x^3) (eps/x^3 lost at x << 1): its
        # series 2 atan(x) - 2 log1p(x) - log1p(x^2)
        # = x^3 sum_j (x^4)^j [-4/(4j+3) + x/(j+1)], divided by x^2
        x = r / self.a
        y = x**4.0
        series = -4.0 / (4 * _BURKERT_NTERMS - 1) + x / _BURKERT_NTERMS
        for j in range(_BURKERT_NTERMS - 2, -1, -1):
            series = series * y + (-4.0 / (4 * j + 3) + x / (j + 1))
        return numpy.pi * r * series

    def _rforce_generic(self, r):
        x = r / self.a
        return (
            self.a
            * numpy.pi
            / x**2.0
            * (
                numpy.pi
                - 2.0 * numpy.arctan(1.0 / x)
                - 2.0 * numpy.log(1.0 + x)
                - numpy.log(1.0 + x**2.0)
            )
        )

    def _r2deriv(self, r, t=0.0):
        x = r / self.a
        return (
            4.0 * numpy.pi / (1.0 + x**2.0) / (1.0 + x)
            + 2.0 * self._rforce(r) / x / self.a
        )

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        r = numpy.sqrt(R**2.0 + z**2.0)
        return small_r_select(
            r,
            _BURKERT_SMALL_X * self.a,
            lambda rr: R * z / rr**2.0 * self._r2deriv_minus_rforce_small(rr),
            lambda _: SphericalPotential._Rzderiv(self, R, z, phi=phi, t=t),
            0.05 * self.a,
        )

    def _r2deriv_minus_rforce_small(self, r):
        # Phi'' - Phi'/r = 4 pi rho - 3 M/r^3 cancels to O(x) at x << 1; with
        # rho = (1-x)/(1-x^4) = sum_n d_n x^n it is 4 pi sum_n d_n n/(n+3) x^n
        x = r / self.a
        y = x**4.0
        out = 4.0 * (_BURKERT_NTERMS - 1) / (4.0 * _BURKERT_NTERMS - 1.0) - x * (
            4.0 * _BURKERT_NTERMS - 3.0
        ) / (4.0 * _BURKERT_NTERMS)
        for j in range(_BURKERT_NTERMS - 2, -1, -1):
            out = out * y + (
                4.0 * j / (4.0 * j + 3.0) - x * (4.0 * j + 1.0) / (4.0 * j + 4.0)
            )
        return 4.0 * numpy.pi * out

    def _mass(self, R, z=None, t=0.0):
        if z is not None:
            raise AttributeError  # use general implementation
        # 0 at the center, log-divergent at infinity (both 0 * inf NaN before)
        return radial_limits(
            R,
            lambda r: SphericalPotential._mass(self, r, t=t),
            at0=0.0,
            atinf=numpy.inf,
        )

    def _rdens(self, r, t=0.0):
        x = r / self.a
        return 1.0 / (1.0 + x) / (1.0 + x**2.0)

    # With r^2 = R^2 + z^2, p^2 = R^2 + a^2, and m^2 = R^2 - a^2, the surface
    # density is a^2 {[arcsinh(v) + arctan(z / p)] / p - arctan(s m) / m} with
    #
    #   v = a z / [R sqrt(r^2 + a^2)] and s = z / (R^2 + a r),
    #
    # where arctan(s m) / m is a function of m^2 that is regular at R = a, and
    # equal to arcsinh(u |m|) / |m| with u = z / [R (r + a)] for R < a. These
    # forms do not cancel at r = a or for R -> 0
    def _surfdens_terms(self, R, s, u, v, arctan_zp):
        m2 = (R - self.a) * (R + self.a)
        y = s**2.0 * m2
        small = numpy.fabs(y) < _ARCTANC_SMALL_Y

        def series():
            out = 0.0
            for c in _ARCTANC_COEFFS[::-1]:
                out = out * y + c
            return s * out

        def closed():
            # (a stand-in where the series is used)
            m = numpy.sqrt(numpy.where(small, 1.0, numpy.fabs(m2)))
            return numpy.where(m2 > 0.0, numpy.arctan(s * m), numpy.arcsinh(u * m)) / m

        if numpy.ndim(y) == 0:  # (without the overhead of arrays)
            if small:
                arctanc = series()
            else:
                m = numpy.sqrt(numpy.fabs(m2))
                arctanc = (
                    numpy.arctan(s * m) if m2 > 0.0 else numpy.arcsinh(u * m)
                ) / m
        else:
            arctanc = numpy.where(small, series(), closed())
        return self.a**2.0 * (
            (numpy.arcsinh(v) + arctan_zp) / numpy.sqrt(R**2.0 + self.a**2.0) - arctanc
        )

    def _surfdens_offaxis(self, R):
        # (u and v diverge on the axis, but the surface density differs from
        # its value there by O(R^2 ln R) only)
        if numpy.ndim(R) == 0:
            return max(float(R), 1e-20 * self.a)
        return numpy.maximum(R, 1e-20 * self.a)

    def _surfdens_infinite(self, R):
        # The limit z -> +infinity of _surfdens: the projection along the
        # entire line of sight
        R = self._surfdens_offaxis(R)
        return self._surfdens_terms(
            R, 1.0 / self.a, 1.0 / R, self.a / R, numpy.pi / 2.0
        )

    def _surfdens(self, R, z, phi=0.0, t=0.0):
        if numpy.any(numpy.isinf(z)):
            return _surfdens_at_infinite_height(self, R, z, phi, t)
        R = self._surfdens_offaxis(R)
        r = numpy.sqrt(R**2.0 + z**2.0)
        return self._surfdens_terms(
            R,
            z / (R**2.0 + self.a * r),
            z / R / (r + self.a),
            self.a * z / R / numpy.sqrt(r**2.0 + self.a**2.0),
            numpy.arctan(z / numpy.sqrt(R**2.0 + self.a**2.0)),
        )

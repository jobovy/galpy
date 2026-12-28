###############################################################################
#   BurkertPotential.py: Potential with a Burkert density
###############################################################################
import math

import numpy

from ..backend import branch_where, coerce_coords, get_namespace, radial_limits
from ..backend._coerce import fill_where, mask_where
from ..util import conversion
from .Potential import _normalize_requested, _surfdens_all_heights
from .SphericalPotential import SphericalPotential

# Below this x = r/a, Phi and the radial force use cancellation-free forms (the
# closed forms lose eps/x and eps/x^3 there); 10 terms of the force series
# reach ~1e-24 at x = 0.25. Above it the original formulas.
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
        self._backend_compatible = True
        if _normalize_requested(normalize):  # pragma: no cover
            self.normalize(normalize)
        self.hasC = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True
        return None

    def _revaluate(self, r, t=0.0):
        """Potential as a function of r and time"""
        # Phi(0) = -pi^2 a^2 (numpy's 0 * inf there was NaN)
        return radial_limits(
            r,
            self._revaluate_body,
            at0=-(math.pi**2) * self.a**2.0,
            atinf=0.0,
            numpy_too=True,
        )

    def _revaluate_body(self, r):
        xp = get_namespace(r)
        small = r < _BURKERT_SMALL_X * self.a
        return branch_where(
            xp, small, lambda: self._phi_small(xp, r, small), lambda: self._phi(xp, r)
        )

    def _phi(self, xp, r):
        x = r / self.a
        # special.xlogy(2/x, 1+x**2) == (2/x)*log(1+x**2), but with the convention
        # that it is 0 where the prefactor is 0 (i.e. as x -> infty, where the bare
        # product would be 0*inf = NaN). Reproduce that backend-agnostically: the
        # prefactor 2/x only vanishes at x == infty, so guard exactly that point.
        pref = 2.0 / x
        # safe argument so the (dead) finite branch cannot make log(inf) at x==inf
        safe_x2 = fill_where(xp, xp.isinf(x), x**2.0, 1.0)
        xlogy_term = fill_where(xp, xp.isinf(x), pref * xp.log(1.0 + safe_x2), 0.0)
        return (
            -(self.a**2.0)
            * math.pi
            * (
                -math.pi / x
                + 2.0 * (1.0 / x + 1) * xp.arctan(1 / x)
                + (1.0 / x + 1) * xp.log((1.0 + 1.0 / x) ** 2.0 / (1.0 + 1 / x**2.0))
                + xlogy_term
            )
        )

    def _phi_small(self, xp, r, small):
        # the -pi/x and 2 arctan(1/x)/x terms above cancel (eps/x lost at
        # x << 1); with arctan(1/x) = pi/2 - arctan(x) no term exceeds O(1).
        # r masked before dividing by a: d(r/a)/da = -inf at r = inf would NaN
        # the dead branch's backward
        xs = mask_where(xp, small, r, 0.05 * self.a) / self.a
        return (
            -(self.a**2.0)
            * math.pi
            * (
                math.pi
                - 2.0 * (1.0 / xs + 1.0) * xp.arctan(xs)
                + (1.0 / xs + 1.0) * (2.0 * xp.log1p(xs) - xp.log1p(xs**2.0))
                + 2.0 / xs * xp.log1p(xs**2.0)
            )
        )

    # Previous way, not stable as r -> infty
    # return -self.a**2.*numpy.pi/x*(-numpy.pi+2.*(1.+x)*numpy.arctan(1/x)
    #                                +2.*(1.+x)*numpy.log(1.+x)
    #                                +(1.-x)*numpy.log(1.+x**2.))

    def _rforce(self, r, t=0.0):
        xp = get_namespace(r)
        small = r < _BURKERT_SMALL_X * self.a
        return branch_where(
            xp,
            small,
            lambda: self._rforce_small(xp, r, small),
            lambda: self._rforce_generic(xp, r),
        )

    def _rforce_generic(self, xp, r):
        x = r / self.a
        return (
            self.a
            * math.pi
            / x**2.0
            * (
                math.pi
                - 2.0 * xp.arctan(1.0 / x)
                - 2.0 * xp.log(1.0 + x)
                - xp.log(1.0 + x**2.0)
            )
        )

    def _rforce_small(self, xp, r, small):
        # the generic bracket cancels to O(x^3) (eps/x^3 lost at x << 1): its
        # series 2 atan(x) - 2 log1p(x) - log1p(x^2) = x^3 sum_j (x^4)^j [-4/(4j+3) + x/(j+1)],
        # divided by x^2. r masked before dividing by a (see _phi_small)
        rs = mask_where(xp, small, r, 0.05 * self.a)
        x = rs / self.a
        y = x**4.0
        # Horner in y = x^4 with x-dependent coefficients, in the order of the
        # numpy formula (byte-identical to it)
        series = -4.0 / (4 * _BURKERT_NTERMS - 1) + x / _BURKERT_NTERMS
        for j in range(_BURKERT_NTERMS - 2, -1, -1):
            series = series * y + (-4.0 / (4 * j + 3) + x / (j + 1))
        # pi r S(r/a), not a pi x S: that form's d/da cancels (a * x) in fp
        return math.pi * rs * series

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        r = xp.sqrt(R**2.0 + z**2.0)
        small = r < _BURKERT_SMALL_X * self.a

        def series():  # R z (Phi'' - Phi'/r) / r^2
            rs = mask_where(xp, small, r, 0.05 * self.a)
            return R * z / rs**2.0 * self._r2deriv_minus_rforce_small(rs)

        return branch_where(
            xp,
            small,
            series,
            lambda: SphericalPotential._Rzderiv(self, R, z, phi=phi, t=t),
        )

    def _r2deriv_minus_rforce_small(self, r):
        # Phi'' - Phi'/r = 4 pi rho - 3 M/r^3 cancels to O(x) at x << 1; with
        # rho = (1-x)/(1-x^4) = sum_n d_n x^n it is 4 pi sum_n d_n n/(n+3) x^n
        # (Horner in y = x^4, in the order of the numpy formula)
        x = r / self.a
        y = x**4.0
        out = 4.0 * (_BURKERT_NTERMS - 1) / (4.0 * _BURKERT_NTERMS - 1.0) - x * (
            4.0 * _BURKERT_NTERMS - 3.0
        ) / (4.0 * _BURKERT_NTERMS)
        for j in range(_BURKERT_NTERMS - 2, -1, -1):
            out = out * y + (
                4.0 * j / (4.0 * j + 3.0) - x * (4.0 * j + 1.0) / (4.0 * j + 4.0)
            )
        return 4.0 * math.pi * out

    def _mass(self, R, z=None, t=0.0):
        if z is not None:
            raise AttributeError  # use general implementation
        # 0 at the center, log-divergent at infinity (both 0*inf NaN before)
        return radial_limits(
            R,
            lambda r: SphericalPotential._mass(self, r, t=t),
            at0=0.0,
            atinf=numpy.inf,
            numpy_too=True,
        )

    def _r2deriv(self, r, t=0.0):
        x = r / self.a
        return (
            4.0 * math.pi / (1.0 + x**2.0) / (1.0 + x)
            + 2.0 * self._rforce(r) / x / self.a
        )

    def _rdens(self, r, t=0.0):
        def dens(r):
            x = r / self.a
            return 1.0 / (1.0 + x) / (1.0 + x**2.0)

        return radial_limits(r, dens, atinf=0.0)

    # With r^2 = R^2 + z^2, p^2 = R^2 + a^2, and m^2 = R^2 - a^2, the surface
    # density is a^2 {[arcsinh(v) + arctan(z / p)] / p - arctan(s m) / m} with
    #
    #   v = a z / [R sqrt(r^2 + a^2)] and s = z / (R^2 + a r),
    #
    # where arctan(s m) / m is a function of m^2 that is regular at R = a, and
    # equal to arcsinh(u |m|) / |m| with u = z / [R (r + a)] for R < a. These
    # forms do not cancel at r = a or for R -> 0
    def _surfdens_terms(self, xp, R, s, u, v, arctan_zp):
        m2 = (R - self.a) * (R + self.a)
        y = s**2.0 * m2
        small = xp.abs(y) < _ARCTANC_SMALL_Y

        def series():
            out = 0.0
            for c in _ARCTANC_COEFFS[::-1]:
                out = out * y + c
            return s * out

        def closed():
            # (stand-ins where another expression is used)
            m = xp.sqrt(xp.where(small, 1.0, xp.abs(m2)))
            return xp.where(m2 > 0.0, xp.arctan(s * m), xp.arcsinh(u * m)) / m

        return self.a**2.0 * (
            (xp.arcsinh(v) + arctan_zp) / xp.sqrt(R**2.0 + self.a**2.0)
            - branch_where(xp, small, series, closed)
        )

    def _surfdens_offaxis(self, xp, R):
        # (u and v diverge on the axis, but the surface density differs from
        # its value there by O(R^2 ln R) only)
        return xp.where(R < 1e-20 * self.a, 1e-20 * self.a, R)

    def _surfdens_infinite(self, R):
        # The limit z -> +infinity of _surfdens: the projection along the
        # entire line of sight
        xp = get_namespace(R, self.a)
        R = self._surfdens_offaxis(xp, R)
        return self._surfdens_terms(
            xp, R, 1.0 / self.a, 1.0 / R, self.a / R, math.pi / 2.0
        )

    def _surfdens(self, R, z, phi=0.0, t=0.0):
        return _surfdens_all_heights(self, R, z)

    def _surfdens_finite(self, R, z):
        xp = get_namespace(R, z)
        R = self._surfdens_offaxis(xp, R)
        r = xp.sqrt(R**2.0 + z**2.0)
        return self._surfdens_terms(
            xp,
            R,
            z / (R**2.0 + self.a * r),
            z / R / (r + self.a),
            self.a * z / R / xp.sqrt(r**2.0 + self.a**2.0),
            xp.arctan(z / xp.sqrt(R**2.0 + self.a**2.0)),
        )

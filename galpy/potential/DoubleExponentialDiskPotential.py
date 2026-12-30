###############################################################################
#   DoubleExponentialDiskPotential.py: class that implements the double
#                                      exponential disk potential
#
#                                      rho(R,z) = rho_0 e^-R/h_R e^-|z|/h_z
###############################################################################
import numpy
from scipy import special

from ..backend import coerce_coords, match_input_dtype
from ..backend._coerce import exprel
from ..backend._namespaces import (
    as_numpy,
    at_least_float64,
    has_concrete_truth_value,
    like,
    namespace_from_arrays,
    stop_gradient,
)
from ..util import conversion
from .Potential import Potential, _normalize_requested, _pot_data_namespace

# Integrals of f(k) J_nu(kR) over 0 < k < inf: Gauss-Legendre panels in
# arcsinh(k/kscale) up to kR = _KR_SPLIT; beyond, J_nu = Re H_nu and the path turns to
# kR = _KR_SPLIT + iy, where H_nu decays as e^-y (Gauss-Laguerre in y). kscale is the
# smallest scale of f: that of alpha, beta, and (far above the disk) 1/|z|.
# Derivation: doc/source/notes/doubleexpdisk.rst.
# DoubleExponentialDiskPotential.c uses the same rule, with the nodes from here.
_KR_SPLIT = 10.0
_PANEL_WIDTH = 1.5
_MAX_KSCALE = 1e15  # largest k/alpha needed, for R -> 0
_BETA_SCALE = 4.0  # kscale is at most this times beta
_Z_SCALE = 10.0  # and at most this over |z|
_N_NODES = 24
_GL_X, _GL_W = numpy.polynomial.legendre.leggauss(_N_NODES)
_TAIL_Y, _TAIL_W = special.roots_laguerre(_N_NODES)
_TAIL_KR = _KR_SPLIT + 1j * _TAIL_Y
_TAIL_H = [
    1j * _TAIL_W * numpy.exp(1j * _KR_SPLIT) * special.hankel1e(nu, _TAIL_KR)
    for nu in range(2)
]
# In the order of _bessels: J0(x), J1(x), and -J0''(x) = J0(x) - J1(x)/x
_TAIL_H.append(_TAIL_H[0] - _TAIL_H[1] / _TAIL_KR)
# jax and torch: J0(x) = <cos(x sin[theta])>, J1 = -J0', and -J0'' for x < _KR_SPLIT, to
# round-off with the mean over 40 angles, of which 11 are different
_BESSEL_SIN = numpy.sin(numpy.pi * numpy.arange(11) / 20.0)
_BESSEL_W = numpy.array([1.0] + [2.0] * 9 + [1.0]) / 20.0
# and the number of panels when smax is traced, enough for any R
_N_PANELS_TRACED = int(numpy.ceil(numpy.arcsinh(_MAX_KSCALE) / _PANEL_WIDTH))


def _bessels(kind, x):
    if kind == 0:
        return special.j0(x)
    elif kind == 1:
        return special.j1(x)
    return (special.j0(x) - special.jv(2, x)) / 2.0


def _bessels_backend(xp, kind, x):
    sin, w = like(x, _BESSEL_SIN, _BESSEL_W)
    x = x[..., None] * sin
    return xp.sum(w * sin**kind * (xp.sin(x) if kind == 1 else xp.cos(x)), axis=-1)


class DoubleExponentialDiskPotential(Potential):
    """Class that implements the double exponential disk potential

    .. math::

        \\rho(R,z) = \\mathrm{amp}\\,\\exp\\left(-R/h_R-|z|/h_z\\right)

    """

    def __init__(
        self,
        amp=1.0,
        hr=1.0 / 3.0,
        hz=1.0 / 16.0,
        normalize=False,
        ro=None,
        vo=None,
    ):
        """
        Initialize a double exponential disk potential

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass density or Gxmass density.
        hr : float or Quantity, optional
            Disk scale-length.
        hz : float or Quantity, optional
            Scale-height.
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        ro : float, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2010-04-16 - Written - Bovy (NYU)
        - 2013-01-01 - Re-implemented using faster integration techniques - Bovy (IAS)
        - 2020-12-24 - Re-implemented again using more accurate integration techniques for Bessel integrals - Bovy (UofT)
        - 2026-12-27 - Integrate along the real axis and a complex contour, accurate at any (R,z) - Bovy (UofT)
        """
        Potential.__init__(self, amp=amp, ro=ro, vo=vo, amp_units="density")
        hr = conversion.parse_length(hr, ro=self._ro)
        hz = conversion.parse_length(hz, ro=self._ro)
        self.hasC = True
        self._backend_compatible = True
        self.hasC_dxdv = True  # planar (2D) R2deriv in C
        self.hasC_dxdv3d = True  # full 3D Hessian (R2deriv/z2deriv/Rzderiv) in C
        self.hasC_dens = True
        self._hr = hr
        self._scale = self._hr
        self._hz = hz
        self._alpha = 1.0 / self._hr
        self._beta = 1.0 / self._hz
        xp = namespace_from_arrays((hr, hz)) or numpy
        a, b = stop_gradient(self._alpha), _BETA_SCALE * stop_gradient(self._beta)
        self._kscale = min(a, b) if xp is numpy else xp.where(a < b, a, b)
        self._zforceNotSetUp = True  # We have not calculated a typical Kz yet
        # Normalize?
        if _normalize_requested(normalize):  # pragma: no cover
            self.normalize(normalize)

    def _integral(self, R, z, func, kind):
        """int_0^inf dk func(k,k_diff,e^-beta|z|) B(kR) / (alpha^2+k^2)^1.5 / (beta+k)

        with k_diff = (e^-k|z|-e^-beta|z|)/(beta-k) and B given by kind (see _bessels).
        """
        xp = _pot_data_namespace((self,), R, z)
        if xp is not numpy:
            return self._integral_backend(xp, R, z, func, kind)
        coords = (R, z)
        alpha, beta = self._alpha, self._beta
        R, z = numpy.broadcast_arrays(
            numpy.minimum(numpy.fabs(R), 1e300), numpy.minimum(numpy.fabs(z), 1e250)
        )
        R, z = R[..., None], z[..., None]
        expbz = numpy.exp(-beta * z)

        def integrand(k):
            q = beta - k
            up = numpy.real(q) <= 0.0
            # The larger exponential in front, so that nothing overflows
            aq = numpy.where(up, -q, q)
            aq0 = aq == 0.0
            diff = numpy.where(up, expbz, numpy.exp(-k * z)) * numpy.where(
                aq0, z, -numpy.expm1(-aq * z) / numpy.where(aq0, 1.0, aq)
            )
            return func(k, diff, expbz) / (alpha**2.0 + k**2.0) ** 1.5 / (beta + k)

        Rmin = _KR_SPLIT / _MAX_KSCALE / alpha
        ksplit = _KR_SPLIT / numpy.maximum(R, Rmin)
        kscale = self._kscale / numpy.maximum(1.0, self._kscale * z / _Z_SCALE)
        smax = numpy.arcsinh(ksplit / kscale)
        npanels = max(1, int(numpy.ceil(numpy.amax(smax, initial=0.0) / _PANEL_WIDTH)))
        s = (
            smax
            * (numpy.arange(npanels)[:, None] + (1.0 + _GL_X) / 2.0).ravel()
            / npanels
        )
        k = kscale * numpy.sinh(s)
        out = numpy.sum(
            numpy.tile(_GL_W / 2.0 / npanels, npanels)
            * smax
            * kscale
            * numpy.cosh(s)
            * integrand(k)
            * _bessels(kind, k * R),
            axis=-1,
        )
        # The rest is negligible where ksplit has been limited
        tail = R > Rmin
        Rt = numpy.where(tail, R, 1.0)
        out = out + numpy.where(
            tail[..., 0],
            numpy.sum((_TAIL_H[kind] * integrand(_TAIL_KR / Rt)).real / Rt, axis=-1),
            0.0,
        )
        return match_input_dtype(out, *coords)

    def _integral_backend(self, xp, R, z, func, kind):
        """_integral on jax and torch; R and z must be >= 0, in either case with the
        derivatives of that side at 0"""
        coords = (R, z)
        R, z = at_least_float64(*coerce_coords(xp, R, z))
        R, z = xp.broadcast_arrays(R, z)
        R, z = xp.clip(R, None, 1e300)[..., None], xp.clip(z, None, 1e250)[..., None]
        alpha, beta = self._alpha, self._beta
        expbz = xp.exp(-beta * z)

        def integrand(k):
            q = beta - k
            up = (
                xp.real(q) <= 0.0
                if xp.isdtype(q.dtype, "complex floating")
                else q <= 0.0
            )
            # (torch's where has no gradient for a mix of real and complex)
            diff = xp.where(up, xp.astype(expbz, k.dtype), xp.exp(-k * z)) * z
            diff = diff * exprel(xp, xp.where(up, q, -q) * z)
            return func(k, diff, expbz) / (alpha**2.0 + k**2.0) ** 1.5 / (beta + k)

        # The derivatives follow the split and the tail, but not the choice of kscale
        Rmin = _KR_SPLIT / _MAX_KSCALE / stop_gradient(alpha)
        tail = R > Rmin
        Rt = xp.where(tail, R, xp.ones_like(R))
        ksplit = _KR_SPLIT / xp.where(tail, R, Rmin * xp.ones_like(R))
        kscale = self._kscale * stop_gradient(z) / _Z_SCALE
        kscale = self._kscale / xp.where(kscale > 1.0, kscale, xp.ones_like(z))
        smax = xp.asinh(ksplit / kscale)
        npanels = _N_PANELS_TRACED
        if has_concrete_truth_value(smax):
            npanels = max(
                1, int(numpy.ceil(as_numpy(xp.max(stop_gradient(smax))) / _PANEL_WIDTH))
            )
        x, w = like(
            R,
            (numpy.arange(npanels)[:, None] + (1.0 + _GL_X) / 2.0).ravel() / npanels,
            numpy.tile(_GL_W / 2.0 / npanels, npanels),
        )
        k = kscale * xp.sinh(smax * x)
        out = xp.sum(
            w
            * smax
            * kscale
            * xp.cosh(smax * x)
            * integrand(k)
            * _bessels_backend(xp, kind, k * R),
            axis=-1,
        )
        kr, h = like(R, _TAIL_KR, _TAIL_H[kind])
        # (the exponentials vanish there; only so that nothing overflows)
        rest = xp.sum(xp.real(h * integrand(kr / Rt)) / Rt, axis=-1)
        out = out + xp.where(tail[..., 0], rest, xp.zeros_like(rest))
        return match_input_dtype(out, *coords)

    def _sides(self, R, z):
        """|R|, |z|, and the sign of z; on jax and torch, z = 0 is on the side of z > 0,
        such that |z| and the sign have derivatives there"""
        xp = _pot_data_namespace((self,), R, z)
        if xp is numpy:
            return numpy.fabs(R), numpy.fabs(z), numpy.sign(z)
        R, z = coerce_coords(xp, R, z)
        sign = xp.where(z >= 0.0, xp.ones_like(z), -xp.ones_like(z))
        return xp.abs(R), z * sign, sign

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the potential at (R,z)

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius
        z : float
            Vertical height
        phi : float, optional
            Azimuth (default: 0.0)
        t : float, optional
            Time (default: 0.0)

        Returns
        -------
        float
            Potential at (R,z)
        """
        R, z, sign = self._sides(R, z)
        return (
            -4.0
            * numpy.pi
            * self._alpha
            * self._integral(R, z, lambda k, d, e: e + self._beta * d, 0)
        )

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate radial force K_R (R,z)

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius
        z : float
            Vertical height
        phi : float, optional
            Azimuth (default: 0.0)
        t : float, optional
            Time (default: 0.0)

        Returns
        -------
        float
            Radial force (R,z)
        """
        R, z, sign = self._sides(R, z)
        return (
            -4.0
            * numpy.pi
            * self._alpha
            * self._integral(R, z, lambda k, d, e: k * (e + self._beta * d), 1)
        )

    def _zforce(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate vertical force K_z (R,z)

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius
        z : float
            Vertical height
        phi : float, optional
            Azimuth (default: 0.0)
        t : float, optional
            Time (default: 0.0)

        Returns
        -------
        float
            Vertical force (R,z)
        """
        R, z, sign = self._sides(R, z)
        return (
            -4.0
            * numpy.pi
            * self._alpha
            * self._beta
            * sign
            * self._integral(R, z, lambda k, d, e: k * d, 0)
        )

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the second radial derivative of the potential

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius
        z : float
            Vertical height
        phi : float, optional
            Azimuth (default: 0.0)
        t : float, optional
            Time (default: 0.0)

        Returns
        -------
        float
            d2Phi/dR2
        """
        R, z, sign = self._sides(R, z)
        return (
            4.0
            * numpy.pi
            * self._alpha
            * self._integral(R, z, lambda k, d, e: k**2.0 * (e + self._beta * d), 2)
        )

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the second vertical derivative of the potential

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius
        z : float
            Vertical height
        phi : float, optional
            Azimuth (default: 0.0)
        t : float, optional
            Time (default: 0.0)

        Returns
        -------
        float
            d2Phi/dz2
        """
        R, z, sign = self._sides(R, z)
        return (
            4.0
            * numpy.pi
            * self._alpha
            * self._beta
            * self._integral(R, z, lambda k, d, e: k * (e - k * d), 0)
        )

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the mixed R,z derivative of the potential

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius
        z : float
            Vertical height
        phi : float, optional
            Azimuth (default: 0.0)
        t : float, optional
            Time (default: 0.0)

        Returns
        -------
        float
            d2Phi/dRdz
        """
        R, z, sign = self._sides(R, z)
        return (
            -4.0
            * numpy.pi
            * self._alpha
            * self._beta
            * sign
            * self._integral(R, z, lambda k, d, e: k**2.0 * d, 1)
        )

    def _dens(self, R, z, phi=0.0, t=0.0):
        xp = _pot_data_namespace((self,), R, z)
        R, z = coerce_coords(xp, R, z)
        return xp.exp(-self._alpha * R - self._beta * xp.abs(z))

    def _surfdens(self, R, z, phi=0.0, t=0.0):
        xp = _pot_data_namespace((self,), R, z)
        R, z = coerce_coords(xp, R, z)
        return (
            2.0
            * xp.exp(-self._alpha * R)
            / self._beta
            * (1.0 - xp.exp(-self._beta * xp.abs(z)))
        )

    def _c_args(self):
        """The arguments of the C implementation: parameters, then the nodes and weights"""
        return numpy.concatenate(
            (
                [
                    self._amp,
                    -4.0 * numpy.pi * self._alpha * self._amp,
                    self._alpha,
                    self._beta,
                    _N_NODES,
                    _KR_SPLIT,
                    _PANEL_WIDTH,
                    _MAX_KSCALE,
                    self._kscale,
                    _Z_SCALE,
                ],
                (1.0 + _GL_X) / 2.0,
                _GL_W / 2.0,
                _TAIL_Y,
                *[part for h in _TAIL_H for part in (h.real, h.imag)],
            )
        )

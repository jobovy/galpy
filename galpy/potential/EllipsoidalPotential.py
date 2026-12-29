###############################################################################
#   EllipsoidalPotential.py: base class for potentials corresponding to
#                            density profiles that are stratified on
#                            ellipsoids:
#
#                            \rho(x,y,z) ~ \rho(m)
#
#                            with m^2 = x^2+y^2/b^2+z^2/c^2
#
###############################################################################
import numpy
from scipy import integrate

from ..util import _array_cache_key, _rotate_to_arbitrary_vector, conversion, coords
from .Potential import Potential

# number of (position, quadrature node) pairs that are evaluated at once
_GLBLOCK = 30000


class EllipsoidalPotential(Potential):
    """Base class for potentials corresponding to density profiles that are stratified on ellipsoids:

    .. math::

        \\rho(x,y,z) \\equiv \\rho(m^2)

    where :math:`m^2 = x^2+y^2/b^2+z^2/c^2`. Note that :math:`b` and :math:`c` are defined to be the axis ratios (rather than using :math:`m^2 = x^2/a^2+y^2/b^2+z^2/c^2` as is common).

    Implement a specific density distribution with this form by inheriting from this class and defining functions ``_mdens(self,m)`` (the density as a function of ``m``), ``_mdens_deriv(self,m)`` (the derivative of the density as a function of ``m``), and ``_psi(self,m)``, which is:

    .. math::

        \\psi(m) = -\\int_{m^2}^\\infty d m^2 \\rho(m^2)

    See PerfectEllipsoidPotential for an example and `Merritt & Fridman (1996) <http://adsabs.harvard.edu/abs/1996ApJ...460..136M>`_ for the formalism.

    Note that rotated instances (non-trivial ``zvec``/``pa``) do not support C-based variational integration (``Orbit.integrate_dxdv``; ``hasC_dxdv3d=False``): wrap the aligned potential in a ``RotateAndTiltWrapperPotential`` instead, which implements identical physics with full 3D dxdv support.
    """

    def __init__(
        self,
        amp=1.0,
        b=1.0,
        c=1.0,
        zvec=None,
        pa=None,
        glorder=50,
        ro=None,
        vo=None,
        amp_units=None,
        inner_slope=0.0,
    ):
        """
        Initialize an ellipsoidal potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units that depend on the specific spheroidal potential.
        b : float, optional
            y-to-x axis ratio of the density.
        c : float, optional
            z-to-x axis ratio of the density.
        zvec : numpy.ndarray, optional
            If set, a unit vector that corresponds to the z axis.
        pa : float or Quantity, optional
            If set, the position angle of the x axis (rad or Quantity).
        glorder : int, optional
            If set, compute the relevant force and potential integrals with Gaussian quadrature of this order.
        ro : float, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float, optional
            Velocity scale for translation into internal units (default from configuration file).
        amp_units : str, optional
            Type of units that amp should have if it has units (passed to Potential.__init__).
        inner_slope : float, optional
            Slope alpha < 3 of the central density, m^-alpha, for which the quadrature is set up; only necessary for non-integer slopes (default: 0).

        Notes
        -----
        - 2018-08-06 - Started - Bovy (UofT)

        """
        Potential.__init__(self, amp=amp, ro=ro, vo=vo, amp_units=amp_units)
        # Setup axis ratios
        self._b = b
        self._c = c
        self._b2 = self._b**2.0
        self._c2 = self._c**2.0
        self._force_hash = None
        self._2ndderiv_hash = None
        # Setup rotation
        self._setup_zvec_pa(zvec, pa)
        # Setup integration
        self._mcut2 = 0.0  # set by densities that are zero beyond m^2 = _mcut2
        self._setup_gl(glorder, inner_slope)
        if not self._aligned or numpy.fabs(self._b - 1.0) > 10.0**-10.0:
            self.isNonAxi = True
        return None

    def _scale_to_cutoff(self, x, y, z):
        """
        Scaling of a position in the aligned frame by which the integrals cover only the range in which the density contributes.

        Parameters
        ----------
        x, y, z : float or numpy.ndarray
            Position in the aligned frame.

        Returns
        -------
        tuple
            (f, f x, f y, f z, b2, c2): the integral over s in [0,f] at (x,y,z) is, with s = f v, f times that over v in [0,1] at (f x, f y, f z) for axis ratios squared 1+(b^2-1)f^2 and 1+(c^2-1)f^2. Unscaled (f=1) when the density has no cutoff.

        Notes
        -----
        - The integrand is a function of m(s) >= s r / sqrt(1 + [q^2-1] s^2) with q = max(1,b,c), which is larger than the cutoff for s > f.
        - 2026-12-24 - Written - Bovy (UofT)

        """
        if self._mcut2 == 0.0:
            return 1.0, x, y, z, self._b2, self._c2
        r2 = x**2.0 + y**2.0 + z**2.0
        q2 = max(1.0, self._b2, self._c2)
        far = (r2 > q2 * self._mcut2) & numpy.isfinite(r2)
        if not numpy.any(far):
            return 1.0, x, y, z, self._b2, self._c2
        # ([()]: scalars for a scalar position)
        f2 = numpy.where(
            far,
            self._mcut2 / numpy.where(far, r2 - (q2 - 1.0) * self._mcut2, 1.0),
            1.0,
        )[()]
        f = numpy.sqrt(f2)
        return (
            f,
            f * x,
            f * y,
            f * z,
            numpy.where(far, 1.0 + (self._b2 - 1.0) * f2, self._b2)[()],
            numpy.where(far, 1.0 + (self._c2 - 1.0) * f2, self._c2)[()],
        )

    def _setup_zvec_pa(self, zvec, pa):
        if not pa is None:
            pa = conversion.parse_angle(pa)
        if zvec is None and (pa is None or numpy.fabs(pa) < 10.0**-10.0):
            self._aligned = True
        else:
            self._aligned = False
            if not pa is None:
                pa_rot = numpy.array(
                    [
                        [numpy.cos(pa), numpy.sin(pa), 0.0],
                        [-numpy.sin(pa), numpy.cos(pa), 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                )
            else:
                pa_rot = numpy.eye(3)
            if not zvec is None:
                # a float copy: an integer zvec cannot be normalized in place,
                # and the caller's array is not to be modified
                zvec = numpy.array(zvec, dtype=float)
                zvec /= numpy.sqrt(numpy.sum(zvec**2.0))
                zvec_rot = _rotate_to_arbitrary_vector(
                    numpy.array([[0.0, 0.0, 1.0]]), zvec, inv=True
                )[0]
            else:
                zvec_rot = numpy.eye(3)
            self._rot = numpy.dot(pa_rot, zvec_rot)
        return None

    def _setup_gl(self, glorder, inner_slope=0.0):
        # Nodes and weights for the integrals over s in [0,1], also used in C.
        # Gauss-Legendre in u in [0,1] after the substitution
        #
        #   s = 1 / sqrt(1 + q^2 sinh^2[p ln u]) ,  q = min(1,b,c)
        #
        # For s -> 0 (small m), s ~ u^p: with p >= 4 and p (3-alpha) an
        # integer, a density ~ m^-alpha gives a smooth integrand, and small m
        # is resolved far outside the scale radius. The sinh resolves the
        # factors 1 - (1-c^2) s^2 of a flattened potential for s -> 1.
        self._glorder = glorder
        if self._glorder is None:
            self._glx, self._glw = None, None
            return None
        u, w = numpy.polynomial.legendre.leggauss(self._glorder)
        u, w = 0.5 * u + 0.5, 0.5 * w
        p = 4.0
        if inner_slope < 3.0:
            p = numpy.ceil(4.0 * (3.0 - inner_slope)) / (3.0 - inner_slope)
            # rho' / m ~ m^-(alpha+2) must not overflow
            p = min(p, -250.0 / (max(inner_slope, 0.0) + 2.0) / numpy.log10(u[0]))
        q = min(1.0, self._b, self._c)
        qsinh = q * numpy.sinh(-p * numpy.log(u))
        self._glx = 1.0 / numpy.sqrt(1.0 + qsinh**2.0)
        self._glw = (
            w * p / u * self._glx**3.0 * qsinh * q * numpy.cosh(p * numpy.log(u))
        )
        return None

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        if not self.isNonAxi:
            phi = 0.0
        x, y, z = coords.cyl_to_rect(R, phi, z)
        if numpy.ndim(R) == 0:
            if numpy.isinf(R):
                y = 0.0
        else:
            y = numpy.where(numpy.isinf(R), 0.0, y)
        if self._aligned:
            return self._evaluate_xyz(x, y, z)
        else:
            xyzp = numpy.tensordot(self._rot, numpy.array([x, y, z]), axes=1)
            return self._evaluate_xyz(xyzp[0], xyzp[1], xyzp[2])

    def _evaluate_xyz(self, x, y, z):
        """Evaluation of the potential as a function of (x,y,z) in the
        aligned coordinate frame"""
        f, x, y, z, b2, c2 = self._scale_to_cutoff(x, y, z)
        return (
            2.0
            * numpy.pi
            * self._b
            * self._c
            * f
            * _potInt(x, y, z, self._psi, b2, c2, glx=self._glx, glw=self._glw)
        )

    def _compute_forces(self, x, y, z):
        """Compute and cache all three force components in the aligned frame"""
        new_hash = _array_cache_key(numpy.array(numpy.broadcast_arrays(x, y, z)))
        if new_hash != self._force_hash:
            if self._aligned:
                xp, yp, zp = x, y, z
            else:
                xyzp = numpy.tensordot(self._rot, numpy.array([x, y, z]), axes=1)
                xp, yp, zp = xyzp[0], xyzp[1], xyzp[2]
            f, xp, yp, zp, b2, c2 = self._scale_to_cutoff(xp, yp, zp)
            prefac = -4.0 * numpy.pi * self._b * self._c * f**2.0
            Fx, Fy, Fz = _forceInt_all(
                xp,
                yp,
                zp,
                lambda m: self._mdens(m),
                b2,
                c2,
                glx=self._glx,
                glw=self._glw,
            )
            self._cached_Fx = prefac * Fx
            self._cached_Fy = prefac * Fy
            self._cached_Fz = prefac * Fz
            self._force_hash = new_hash

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        if not self.isNonAxi:
            phi = 0.0
        x, y, z = coords.cyl_to_rect(R, phi, z)
        self._compute_forces(x, y, z)
        Fx = self._cached_Fx
        Fy = self._cached_Fy
        if not self._aligned:
            Fxyz = numpy.tensordot(
                self._rot.T, numpy.array([Fx, Fy, self._cached_Fz]), axes=1
            )
            Fx, Fy = Fxyz[0], Fxyz[1]
        return numpy.cos(phi) * Fx + numpy.sin(phi) * Fy

    def _phitorque(self, R, z, phi=0.0, t=0.0):
        if not self.isNonAxi:
            phi = 0.0
        x, y, z = coords.cyl_to_rect(R, phi, z)
        self._compute_forces(x, y, z)
        Fx = self._cached_Fx
        Fy = self._cached_Fy
        if not self._aligned:
            Fxyz = numpy.tensordot(
                self._rot.T, numpy.array([Fx, Fy, self._cached_Fz]), axes=1
            )
            Fx, Fy = Fxyz[0], Fxyz[1]
        return R * (-numpy.sin(phi) * Fx + numpy.cos(phi) * Fy)

    def _zforce(self, R, z, phi=0.0, t=0.0):
        if not self.isNonAxi:
            phi = 0.0
        x, y, z = coords.cyl_to_rect(R, phi, z)
        self._compute_forces(x, y, z)
        Fz = self._cached_Fz
        if not self._aligned:
            Fxyz = numpy.tensordot(
                self._rot.T,
                numpy.array([self._cached_Fx, self._cached_Fy, Fz]),
                axes=1,
            )
            Fz = Fxyz[2]
        return Fz

    def _compute_2ndderivs(self, x, y, z):
        """Compute and cache all six unique 2nd-derivative components in the
        aligned frame"""
        new_hash = _array_cache_key(numpy.array(numpy.broadcast_arrays(x, y, z)))
        if new_hash != self._2ndderiv_hash:
            f, x, y, z, b2, c2 = self._scale_to_cutoff(x, y, z)
            prefac = 4.0 * numpy.pi * self._b * self._c * f**3.0
            xx, xy, xz, yy, yz, zz = _2ndDerivInt_all(
                x,
                y,
                z,
                lambda m: self._mdens(m),
                lambda m: self._mdens_deriv(m),
                b2,
                c2,
                glx=self._glx,
                glw=self._glw,
            )
            self._cached_2nd_xx = prefac * xx
            self._cached_2nd_xy = prefac * xy
            self._cached_2nd_xz = prefac * xz
            self._cached_2nd_yy = prefac * yy
            self._cached_2nd_yz = prefac * yz
            self._cached_2nd_zz = prefac * zz
            self._2ndderiv_hash = new_hash

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        if not self.isNonAxi:
            phi = 0.0
        x, y, z = coords.cyl_to_rect(R, phi, z)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        self._compute_2ndderivs(x, y, z)
        phixx = self._cached_2nd_xx
        phixy = self._cached_2nd_xy
        phiyy = self._cached_2nd_yy
        return (
            numpy.cos(phi) ** 2.0 * phixx
            + numpy.sin(phi) ** 2.0 * phiyy
            + 2.0 * numpy.cos(phi) * numpy.sin(phi) * phixy
        )

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        if not self.isNonAxi:
            phi = 0.0
        x, y, z = coords.cyl_to_rect(R, phi, z)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        self._compute_2ndderivs(x, y, z)
        phixz = self._cached_2nd_xz
        phiyz = self._cached_2nd_yz
        return numpy.cos(phi) * phixz + numpy.sin(phi) * phiyz

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        if not self.isNonAxi:
            phi = 0.0
        x, y, z = coords.cyl_to_rect(R, phi, z)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        self._compute_2ndderivs(x, y, z)
        return self._cached_2nd_zz

    def _phi2deriv(self, R, z, phi=0.0, t=0.0):
        if not self.isNonAxi:
            phi = 0.0
        x, y, z = coords.cyl_to_rect(R, phi, z)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        self._compute_forces(x, y, z)
        Fx = self._cached_Fx
        Fy = self._cached_Fy
        self._compute_2ndderivs(x, y, z)
        phixx = self._cached_2nd_xx
        phixy = self._cached_2nd_xy
        phiyy = self._cached_2nd_yy
        return R**2.0 * (
            numpy.sin(phi) ** 2.0 * phixx
            + numpy.cos(phi) ** 2.0 * phiyy
            - 2.0 * numpy.cos(phi) * numpy.sin(phi) * phixy
        ) + R * (numpy.cos(phi) * Fx + numpy.sin(phi) * Fy)

    def _Rphideriv(self, R, z, phi=0.0, t=0.0):
        if not self.isNonAxi:
            phi = 0.0
        x, y, z = coords.cyl_to_rect(R, phi, z)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        self._compute_forces(x, y, z)
        Fx = self._cached_Fx
        Fy = self._cached_Fy
        self._compute_2ndderivs(x, y, z)
        phixx = self._cached_2nd_xx
        phixy = self._cached_2nd_xy
        phiyy = self._cached_2nd_yy
        return (
            R * numpy.cos(phi) * numpy.sin(phi) * (phiyy - phixx)
            + R * numpy.cos(2.0 * phi) * phixy
            + numpy.sin(phi) * Fx
            - numpy.cos(phi) * Fy
        )

    def _phizderiv(self, R, z, phi=0.0, t=0.0):
        if not self.isNonAxi:
            phi = 0.0
        x, y, z = coords.cyl_to_rect(R, phi, z)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        self._compute_2ndderivs(x, y, z)
        phixz = self._cached_2nd_xz
        phiyz = self._cached_2nd_yz
        return R * (numpy.cos(phi) * phiyz - numpy.sin(phi) * phixz)

    def _dens(self, R, z, phi=0.0, t=0.0):
        x, y, z = coords.cyl_to_rect(R, phi, z)
        if self._aligned:
            xp, yp, zp = x, y, z
        else:
            xyzp = numpy.tensordot(self._rot, numpy.array([x, y, z]), axes=1)
            xp, yp, zp = xyzp[0], xyzp[1], xyzp[2]
        m = numpy.sqrt(xp**2.0 + yp**2.0 / self._b2 + zp**2.0 / self._c2)
        return self._mdens(m)

    def _mass(self, R, z=None, t=0.0):
        if not z is None:
            raise AttributeError  # Hack to fall back to general
        return (
            4.0
            * numpy.pi
            * self._b
            * self._c
            * integrate.quad(lambda m: m**2.0 * self._mdens(m), 0, R)[0]
        )

    def OmegaP(self):
        return 0.0


def _sum(a):
    """Sum over the first axis, without a copy if there is only one element"""
    return a[0] if len(a) == 1 else numpy.sum(a, axis=0)


def _gl_blocks(x, y, z, b2, c2, glx, glw):
    """Quadrature nodes along a new first axis, in blocks: all at once for a few
    positions, which is much faster than one by one, and one by one for many, which
    does not need more memory. Yields m at the nodes, 1/(1+t), 1/(b^2+t), and
    1/(c^2+t) with t = 1/s^2-1, and the weights with the common denominator"""
    ndim = max(numpy.ndim(a) for a in (x, y, z, b2, c2))
    size = max(numpy.size(a) for a in (x, y, z, b2, c2))
    n = max(1, _GLBLOCK // max(size, 1))
    x2, y2, z2 = x**2, y**2, z**2
    for k in range(0, len(glx), n):
        s2 = glx[k : k + n].reshape((-1,) + (1,) * ndim) ** 2
        w = glw[k : k + n].reshape(s2.shape)
        t = 1.0 / s2 - 1.0
        inv1t, invb2t, invc2t = 1.0 / (1.0 + t), 1.0 / (b2 + t), 1.0 / (c2 + t)
        m = numpy.sqrt(x2 * inv1t + y2 * invb2t + z2 * invc2t)
        denom = numpy.sqrt((1.0 + (b2 - 1.0) * s2) * (1.0 + (c2 - 1.0) * s2))
        yield m, inv1t, invb2t, invc2t, w / denom


def _potInt(x, y, z, psi, b2, c2, glx=None, glw=None):
    r"""int_0^\infty [psi(m)-psi(\infy)]/sqrt([1+tau]x[b^2+tau]x[c^2+tau])dtau"""

    def integrand(s):
        t = 1 / s**2.0 - 1.0
        return psi(
            numpy.sqrt(x**2.0 / (1.0 + t) + y**2.0 / (b2 + t) + z**2.0 / (c2 + t))
        ) / numpy.sqrt((1.0 + (b2 - 1.0) * s**2.0) * (1.0 + (c2 - 1.0) * s**2.0))

    if glx is None:
        return integrate.quad(integrand, 0.0, 1.0)[0]
    result = 0.0
    for m, _, _, _, w in _gl_blocks(x, y, z, b2, c2, glx, glw):
        result += _sum(w * psi(m))
    return result


def _forceInt(x, y, z, dens, b2, c2, i):
    """Force integral fallback using scipy.integrate.quad (scalar inputs only).
    Used by _forceInt_all when glorder is None."""

    def integrand(s):
        t = 1 / s**2.0 - 1.0
        return (
            dens(numpy.sqrt(x**2.0 / (1.0 + t) + y**2.0 / (b2 + t) + z**2.0 / (c2 + t)))
            * (
                x / (1.0 + t) * (i == 0)
                + y / (b2 + t) * (i == 1)
                + z / (c2 + t) * (i == 2)
            )
            / numpy.sqrt((1.0 + (b2 - 1.0) * s**2.0) * (1.0 + (c2 - 1.0) * s**2.0))
        )

    return integrate.quad(integrand, 0.0, 1.0)[0]


def _forceInt_all(x, y, z, dens, b2, c2, glx=None, glw=None):
    """Compute all three force integral components in a single pass."""
    if glx is None:
        return (
            _forceInt(x, y, z, dens, b2, c2, 0),
            _forceInt(x, y, z, dens, b2, c2, 1),
            _forceInt(x, y, z, dens, b2, c2, 2),
        )
    Fx = Fy = Fz = 0.0
    for m, inv1t, invb2t, invc2t, w in _gl_blocks(x, y, z, b2, c2, glx, glw):
        common = w * dens(m)
        Fx += x * _sum(common * inv1t)
        Fy += y * _sum(common * invb2t)
        Fz += z * _sum(common * invc2t)
    return Fx, Fy, Fz


def _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, i, j):
    """2nd-derivative integral fallback using scipy.integrate.quad (scalar inputs
    only). Used by _2ndDerivInt_all when glorder is None."""

    def integrand(s):
        t = 1 / s**2.0 - 1.0
        m = numpy.sqrt(x**2.0 / (1.0 + t) + y**2.0 / (b2 + t) + z**2.0 / (c2 + t))
        return (
            densDeriv(m)
            * (
                x / (1.0 + t) * (i == 0)
                + y / (b2 + t) * (i == 1)
                + z / (c2 + t) * (i == 2)
            )
            * (
                x / (1.0 + t) * (j == 0)
                + y / (b2 + t) * (j == 1)
                + z / (c2 + t) * (j == 2)
            )
            / m
            + dens(m)
            * (i == j)
            * (
                1.0 / (1.0 + t) * (i == 0)
                + 1.0 / (b2 + t) * (i == 1)
                + 1.0 / (c2 + t) * (i == 2)
            )
        ) / numpy.sqrt((1.0 + (b2 - 1.0) * s**2.0) * (1.0 + (c2 - 1.0) * s**2.0))

    return integrate.quad(integrand, 0.0, 1.0)[0]


def _2ndDerivInt_all(x, y, z, dens, densDeriv, b2, c2, glx=None, glw=None):
    """Compute all six unique 2nd derivative integrals in a single pass.
    Returns (xx, xy, xz, yy, yz, zz)."""
    if glx is None:
        return (
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 0, 0),
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 0, 1),
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 0, 2),
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 1, 1),
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 1, 2),
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 2, 2),
        )
    xx = xy = xz = yy = yz = zz = 0.0
    for m, inv1t, invb2t, invc2t, w in _gl_blocks(x, y, z, b2, c2, glx, glw):
        wdens = w * dens(m)
        wderiv = w * densDeriv(m) / m
        xi, yi, zi = x * inv1t, y * invb2t, z * invc2t
        xx += _sum(wderiv * xi * xi + wdens * inv1t)
        xy += _sum(wderiv * xi * yi)
        xz += _sum(wderiv * xi * zi)
        yy += _sum(wderiv * yi * yi + wdens * invb2t)
        yz += _sum(wderiv * yi * zi)
        zz += _sum(wderiv * zi * zi + wdens * invc2t)
    return xx, xy, xz, yy, yz, zz

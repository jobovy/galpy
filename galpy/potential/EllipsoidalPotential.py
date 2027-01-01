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
import math

import numpy
from scipy import integrate

from ..backend import (
    as_backend_constant,
    coerce_coords,
    get_namespace,
    is_backend_array,
)
from ..backend._namespaces import (
    as_numpy,
    concretely_true,
    eager_value_memo,
    has_concrete_truth_value,
    requires_backend_grad,
    stop_gradient,
    under_trace,
)
from ..backend.quadrature import quad as bquad
from ..util import _array_cache_key, _zvec_pa_rotation, conversion
from .Potential import Potential

# number of (position, quadrature node) pairs that are evaluated at once
_GLBLOCK = 30000


def _anchor_phi(phi, R, xp):
    """Anchor a scalar ``phi`` in the array namespace ``xp``.

    ``phi`` reaches the compute methods below as a python float both when the
    caller leaves it at its default and when the axisymmetric branch (``not
    self.isNonAxi``) resets it to ``0.0`` -- the latter even when the caller
    passed a backend array. torch's ``cos``/``sin`` only accept tensors, so
    such scalars are anchored as ``xp.asarray(phi, dtype=R.dtype)`` (input-
    dtype anchoring, so float32 inputs are not promoted through the backend's
    default dtype). ``R.dtype`` is only trusted when ``R`` is itself a backend
    array (its dtype is then a valid ``xp`` dtype); when ``R`` is a plain python
    scalar (no dtype -- e.g. the un-coerced ``Rforce(1.,0.)`` that ``normalize()``
    issues from within ``__init__``, before the backend-compat flag is set so
    the input boundary does not lift the coordinates) OR a numpy array (whose
    numpy dtype ``torch.asarray``/``jax`` would reject), ``phi`` is anchored to
    ``xp.float64`` (galpy's interior precision) rather than the backend default
    (torch's float32), so the resulting amplitude does not silently drop to
    float32. The numpy path returns ``phi`` untouched (byte-identical), as do
    already-backend ``phi`` arrays (no silent cast/detach of user tensors, which
    would break autodiff w.r.t. ``phi``)."""
    if xp is numpy or is_backend_array(phi):
        return phi
    dtype = R.dtype if is_backend_array(R) else None
    if dtype is None:
        dtype = xp.float64
    return xp.asarray(phi, dtype=dtype)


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
        # a traced (or mapped) or grad-tracking b is never taken as axisymmetric
        # (b = 1 would drop phi, and with it d/db)
        if (
            not self._aligned
            or under_trace(b)
            or requires_backend_grad(b)
            or not concretely_true(abs(self._b - 1.0) <= 10.0**-10.0)
        ):
            self.isNonAxi = True
        return None

    def _scale_to_cutoff(self, x, y, z, xp):
        """
        Scaling of a position in the aligned frame by which the integrals cover only the range in which the density contributes.

        Parameters
        ----------
        x, y, z : float or array
            Position in the aligned frame.
        xp : module
            Array namespace of the position.

        Returns
        -------
        tuple
            (f, f x, f y, f z, b2, c2): the integral over s in [0,f] at (x,y,z) is, with s = f v, f times that over v in [0,1] at (f x, f y, f z) for axis ratios squared 1+(b^2-1)f^2 and 1+(c^2-1)f^2. Unscaled (f=1) when the density has no cutoff.

        Notes
        -----
        - The integrand is a function of m(s) >= s r / sqrt(1 + [q^2-1] s^2) with q = max(1,b,c), which is larger than the cutoff for s > f.
        - f carries no derivatives: the integral does not depend on where in the range without density it ends.
        - 2026-12-24 - Written - Bovy (UofT)

        """
        b2, c2 = self._b2, self._c2
        if not is_backend_array(self._mcut2) and self._mcut2 == 0.0:
            return 1.0, x, y, z, b2, c2
        *xyz, b20, c20, mcut2 = map(stop_gradient, (x, y, z, b2, c2, self._mcut2))
        if xp is numpy:
            b20, c20, mcut2 = map(as_numpy, (b20, c20, mcut2))
        r2 = xyz[0] ** 2.0 + xyz[1] ** 2.0 + xyz[2] ** 2.0
        if is_backend_array(b20) or is_backend_array(c20):
            q2 = xp.ones_like(r2)
            for a in (b20, c20):
                q2 = xp.where(q2 > a, q2, a)
        else:
            q2 = max(1.0, b20, c20)
        far = (r2 > q2 * mcut2) & xp.isfinite(r2)
        if not under_trace(far) and concretely_true(~xp.any(far)):
            return 1.0, x, y, z, b2, c2
        # ([()]: scalars for a scalar position)
        f2 = xp.where(far, mcut2 / xp.where(far, r2 - (q2 - 1.0) * mcut2, 1.0), 1.0)[()]
        f = xp.sqrt(f2)
        return (
            f,
            f * x,
            f * y,
            f * z,
            xp.where(far, 1.0 + (b2 - 1.0) * f2, b2)[()],
            xp.where(far, 1.0 + (c2 - 1.0) * f2, c2)[()],
        )

    def _setup_zvec_pa(self, zvec, pa):
        if not pa is None:
            pa = conversion.parse_angle(pa)
        # a differentiated pa keeps the rotation even at pa = 0
        if zvec is None and (
            pa is None
            or (
                not (under_trace(pa) or requires_backend_grad(pa))
                and concretely_true(abs(pa) < 10.0**-10.0)
            )
        ):
            self._aligned = True
        else:
            self._aligned = False
            self._rot = _zvec_pa_rotation(zvec, pa)
        return None

    @staticmethod
    def _gl_nodes(glorder, b, c, inner_slope, maxp=numpy.inf):
        return _gl_nodes(glorder, b, c, inner_slope, maxp=maxp)

    def _setup_gl(self, glorder, inner_slope=0.0):
        self._glorder = glorder
        if self._glorder is None:
            self._glx, self._glw = None, None
            return None
        # the nodes only depend on the parameters to resolve the integrand: they
        # carry no derivative, and are numpy unless a value is not known
        params = tuple(stop_gradient(p) for p in (self._b, self._c, inner_slope))
        if all(has_concrete_truth_value(p < 3.0) for p in params):
            params = tuple(as_numpy(p) for p in params)
        self._glx, self._glw = self._gl_nodes(self._glorder, *params)
        # nodes at which the potential and forces, and the second derivatives,
        # and their derivatives do not overflow in float32
        self._gl_float32 = tuple(
            self._gl_nodes(self._glorder, *params, maxp=maxp) for maxp in (2.0, 1.0)
        )
        return None

    def _gl(self, *coords, second=False):
        """The nodes and weights for coordinates of this precision, for the
        potential and forces or for the second derivatives"""
        if self._glorder is not None and any(
            is_backend_array(x) and "float32" in str(x.dtype) for x in coords
        ):
            return self._gl_float32[second]
        return self._glx, self._glw

    def _rotate_to_aligned(self, x, y, z, xp):
        """Rotate (x,y,z) into the aligned density frame using ``self._rot``.

        Written as explicit (constant) component products so that it is pure
        arithmetic and backend-agnostic (numpy values unchanged from the former
        ``numpy.dot(self._rot, numpy.array([x, y, z]))``)."""
        rot = self._rot
        xp_ = rot[0, 0] * x + rot[0, 1] * y + rot[0, 2] * z
        yp_ = rot[1, 0] * x + rot[1, 1] * y + rot[1, 2] * z
        zp_ = rot[2, 0] * x + rot[2, 1] * y + rot[2, 2] * z
        return xp_, yp_, zp_

    def _rotate_force_back(self, Fx, Fy, Fz, xp):
        """Rotate a force triple from the aligned frame back to the data frame
        using ``self._rot.T`` (pure arithmetic, backend-agnostic)."""
        rot = self._rot
        Fx_ = rot[0, 0] * Fx + rot[1, 0] * Fy + rot[2, 0] * Fz
        Fy_ = rot[0, 1] * Fx + rot[1, 1] * Fy + rot[2, 1] * Fz
        Fz_ = rot[0, 2] * Fx + rot[1, 2] * Fy + rot[2, 2] * Fz
        return Fx_, Fy_, Fz_

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        R, z = coerce_coords(xp, R, z)
        if not self.isNonAxi:
            phi = 0.0
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        # When R is infinite, y = R*sin(phi) is inf/nan; force it to 0 (the
        # potential along the axis). Shape-polymorphic so it works on scalars
        # and arrays in every backend.
        y = xp.where(xp.isinf(R), 0.0, y)
        if self._aligned:
            return self._evaluate_xyz(x, y, z, xp)
        else:
            xp_, yp_, zp_ = self._rotate_to_aligned(x, y, z, xp)
            return self._evaluate_xyz(xp_, yp_, zp_, xp)

    def _evaluate_xyz(self, x, y, z, xp=None):
        """Evaluation of the potential as a function of (x,y,z) in the
        aligned coordinate frame"""
        if xp is None:
            xp = get_namespace(x, y, z)
        glx, glw = self._gl(x, y, z)
        f, x, y, z, b2, c2 = self._scale_to_cutoff(x, y, z, xp)
        return (
            2.0
            * math.pi
            * self._b
            * self._c
            * f
            * _potInt(x, y, z, self._psi, b2, c2, xp, glx=glx, glw=glw)
        )

    def _compute_forces(self, x, y, z, xp):
        """Compute all three force components in the aligned frame.

        Returns ``(Fx, Fy, Fz)`` already rotated back into the data frame. The
        shared force integral is computed as a local; for the numpy backend the
        result is also stored in a per-instance cache (keyed on the input hash)
        so the three public force methods evaluated at the same point reuse a
        single quadrature, exactly as before. Eager jax/torch reuse it through
        ``eager_value_memo``; the traced path never touches state."""
        if xp is numpy:
            new_hash = _array_cache_key(numpy.array(numpy.broadcast_arrays(x, y, z)))
            if new_hash == self._force_hash:
                return self._cached_Fx, self._cached_Fy, self._cached_Fz
        else:
            return eager_value_memo(
                self, "forces", (x, y, z), lambda: self._forces_xyz(x, y, z, xp)
            )
        return self._forces_xyz(x, y, z, xp, new_hash)

    def _forces_xyz(self, x, y, z, xp, new_hash=None):
        if self._aligned:
            xa, ya, za = x, y, z
        else:
            xa, ya, za = self._rotate_to_aligned(x, y, z, xp)
        glx, glw = self._gl(x, y, z)
        f, xa, ya, za, b2, c2 = self._scale_to_cutoff(xa, ya, za, xp)
        prefac = -4.0 * math.pi * self._b * self._c * f**2.0
        Fx, Fy, Fz = _forceInt_all(
            xa,
            ya,
            za,
            lambda m: self._mdens(m),
            b2,
            c2,
            xp,
            glx=glx,
            glw=glw,
        )
        Fx = prefac * Fx
        Fy = prefac * Fy
        Fz = prefac * Fz
        if not self._aligned:
            Fx, Fy, Fz = self._rotate_force_back(Fx, Fy, Fz, xp)
        if xp is numpy:
            self._cached_Fx, self._cached_Fy, self._cached_Fz = Fx, Fy, Fz
            self._force_hash = new_hash
        return Fx, Fy, Fz

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        if not self.isNonAxi:
            phi = 0.0
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        Fx, Fy, _ = self._compute_forces(x, y, z, xp)
        return xp.cos(phi) * Fx + xp.sin(phi) * Fy

    def _phitorque(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        if not self.isNonAxi:
            phi = 0.0
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        Fx, Fy, _ = self._compute_forces(x, y, z, xp)
        return R * (-xp.sin(phi) * Fx + xp.cos(phi) * Fy)

    def _zforce(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        if not self.isNonAxi:
            phi = 0.0
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        _, _, Fz = self._compute_forces(x, y, z, xp)
        return Fz

    def _compute_2ndderivs(self, x, y, z, xp):
        """Compute all six unique 2nd-derivative components in the aligned frame.

        Returns ``(xx, xy, xz, yy, yz, zz)``. The shared quadrature is computed
        as a local; for the numpy backend the result is also cached on the
        instance (keyed on the input hash) so methods sharing a point reuse it;
        eager jax/torch through ``eager_value_memo``, and the traced path never
        touches state. Only used for the aligned case (the public methods raise
        for rotated frames)."""
        if xp is numpy:
            new_hash = _array_cache_key(numpy.array(numpy.broadcast_arrays(x, y, z)))
            if new_hash == self._2ndderiv_hash:
                return (
                    self._cached_2nd_xx,
                    self._cached_2nd_xy,
                    self._cached_2nd_xz,
                    self._cached_2nd_yy,
                    self._cached_2nd_yz,
                    self._cached_2nd_zz,
                )
        else:
            return eager_value_memo(
                self, "2ndderivs", (x, y, z), lambda: self._2ndderivs_xyz(x, y, z, xp)
            )
        return self._2ndderivs_xyz(x, y, z, xp, new_hash)

    def _2ndderivs_xyz(self, x, y, z, xp, new_hash=None):
        glx, glw = self._gl(x, y, z, second=True)
        f, x, y, z, b2, c2 = self._scale_to_cutoff(x, y, z, xp)
        prefac = 4.0 * math.pi * self._b * self._c * f**3.0
        xx, xy, xz, yy, yz, zz = _2ndDerivInt_all(
            x,
            y,
            z,
            lambda m: self._mdens(m),
            lambda m: self._mdens_deriv(m),
            b2,
            c2,
            xp,
            glx=glx,
            glw=glw,
        )
        xx = prefac * xx
        xy = prefac * xy
        xz = prefac * xz
        yy = prefac * yy
        yz = prefac * yz
        zz = prefac * zz
        if xp is numpy:
            self._cached_2nd_xx = xx
            self._cached_2nd_xy = xy
            self._cached_2nd_xz = xz
            self._cached_2nd_yy = yy
            self._cached_2nd_yz = yz
            self._cached_2nd_zz = zz
            self._2ndderiv_hash = new_hash
        return xx, xy, xz, yy, yz, zz

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        if not self.isNonAxi:
            phi = 0.0
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        phixx, phixy, _, phiyy, _, _ = self._compute_2ndderivs(x, y, z, xp)
        return (
            xp.cos(phi) ** 2.0 * phixx
            + xp.sin(phi) ** 2.0 * phiyy
            + 2.0 * xp.cos(phi) * xp.sin(phi) * phixy
        )

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        if not self.isNonAxi:
            phi = 0.0
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        _, _, phixz, _, phiyz, _ = self._compute_2ndderivs(x, y, z, xp)
        return xp.cos(phi) * phixz + xp.sin(phi) * phiyz

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        if not self.isNonAxi:
            phi = 0.0
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        _, _, _, _, _, phizz = self._compute_2ndderivs(x, y, z, xp)
        return phizz

    def _phi2deriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        if not self.isNonAxi:
            phi = 0.0
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        Fx, Fy, _ = self._compute_forces(x, y, z, xp)
        phixx, phixy, _, phiyy, _, _ = self._compute_2ndderivs(x, y, z, xp)
        return R**2.0 * (
            xp.sin(phi) ** 2.0 * phixx
            + xp.cos(phi) ** 2.0 * phiyy
            - 2.0 * xp.cos(phi) * xp.sin(phi) * phixy
        ) + R * (xp.cos(phi) * Fx + xp.sin(phi) * Fy)

    def _Rphideriv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        if not self.isNonAxi:
            phi = 0.0
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        Fx, Fy, _ = self._compute_forces(x, y, z, xp)
        phixx, phixy, _, phiyy, _, _ = self._compute_2ndderivs(x, y, z, xp)
        return (
            R * xp.cos(phi) * xp.sin(phi) * (phiyy - phixx)
            + R * xp.cos(2.0 * phi) * phixy
            + xp.sin(phi) * Fx
            - xp.cos(phi) * Fy
        )

    def _phizderiv(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        if not self.isNonAxi:
            phi = 0.0
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        if not self._aligned:
            raise NotImplementedError(
                "2nd potential derivatives of TwoPowerTriaxialPotential not implemented for rotated coordinated frames (non-trivial zvec and pa); use RotateAndTiltWrapperPotential for this functionality instead"
            )
        _, _, phixz, _, phiyz, _ = self._compute_2ndderivs(x, y, z, xp)
        return R * (xp.cos(phi) * phiyz - xp.sin(phi) * phixz)

    def _dens(self, R, z, phi=0.0, t=0.0):
        xp = get_namespace(R, z)
        phi = _anchor_phi(phi, R, xp)
        x, y = R * xp.cos(phi), R * xp.sin(phi)
        if self._aligned:
            xa, ya, za = x, y, z
        else:
            xa, ya, za = self._rotate_to_aligned(x, y, z, xp)
        m = xp.sqrt(xa**2.0 + ya**2.0 / self._b2 + za**2.0 / self._c2)
        return self._mdens(m)

    def _mass(self, R, z=None, t=0.0):
        if not z is None:
            raise AttributeError  # Hack to fall back to general
        # Pspecial-blocked: the generic ellipsoidal mass uses an adaptive
        # scipy.integrate.quad over the density, which has no backend-agnostic
        # (jax/torch) replacement -> numpy only.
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


def _gl_nodes(glorder, b, c, inner_slope, maxp=numpy.inf):
    # Nodes and weights for the integrals over s in [0,1], also used in C.
    # Gauss-Legendre in u in [0,1] after the substitution
    #
    #   s = 1 / sqrt(1 + q^2 sinh^2[p ln u]) ,  q = min(1,b,c)
    #
    # For s -> 0 (small m), s ~ u^p: with p >= 4 and p (3-alpha) an
    # integer, a density ~ m^-alpha gives a smooth integrand, and small m
    # is resolved far outside the scale radius. The sinh resolves the
    # factors 1 - (1-c^2) s^2 of a flattened potential for s -> 1.
    # rho' / m ~ m^-(alpha+2) must not overflow.
    u, w = numpy.polynomial.legendre.leggauss(glorder)
    u, w = 0.5 * u + 0.5, 0.5 * w
    params = [p for p in (b, c, inner_slope) if is_backend_array(p)]
    if len(params) == 0:
        p = 4.0
        if inner_slope < 3.0:
            p = numpy.ceil(4.0 * (3.0 - inner_slope)) / (3.0 - inner_slope)
            p = min(p, -250.0 / (max(inner_slope, 0.0) + 2.0) / numpy.log10(u[0]))
        p = min(p, maxp)
        q = min(1.0, b, c)
        qsinh = q * numpy.sinh(-p * numpy.log(u))
        x = 1.0 / numpy.sqrt(1.0 + qsinh**2.0)
        return x, w * p / u * x**3.0 * qsinh * q * numpy.cosh(p * numpy.log(u))
    # the same for values that are not known (jax.jit, vmap)
    xp = get_namespace(*params)
    b, c, slope = coerce_coords(xp, b, c, inner_slope)
    below = xp.where(slope < 3.0, 3.0 - slope, 1.0)
    p = xp.ceil(4.0 * below) / below
    limit = -250.0 / (xp.where(slope > 0.0, slope, 0.0) + 2.0) / math.log10(u[0])
    p = xp.where(p < limit, p, limit)
    p = xp.where(p < maxp, p, maxp)
    q = xp.where(b < c, b, c)
    q = xp.where(q < 1.0, q, 1.0)
    logu, winv = (as_backend_constant(xp, a, p) for a in (numpy.log(u), w / u))
    qsinh = q * xp.sinh(-p * logu)
    x = 1.0 / xp.sqrt(1.0 + qsinh**2.0)
    return x, winv * p * x**3.0 * qsinh * q * xp.cosh(p * logu)


def _gl_node_factors(xp, ref, glx, glw, b2, c2):
    # Backend node factors for the vectorised GL sum, each an (nglx,) backend
    # array anchored on ``ref``: the combined weight/denominator and the three
    # 1/(axis^2 + tau) shells. glx/glw/b2/c2 are all numpy constants, so the
    # per-node factors are numpy -> as_backend_constant (a genuine array, not a
    # weak scalar, so exact backend dtype is intended).
    s2 = glx**2
    if any(is_backend_array(a) for a in (b2, c2, glx)):
        # differentiable in b and c, which can differ between points (see
        # EllipsoidalPotential._scale_to_cutoff)
        b2, c2 = (a[..., None] if is_backend_array(a) else a for a in (b2, c2))
        s2 = as_backend_constant(xp, s2, ref)
        t = 1.0 / s2 - 1.0
        denom = xp.sqrt((1.0 + (b2 - 1.0) * s2) * (1.0 + (c2 - 1.0) * s2))
        return (
            as_backend_constant(xp, glw, ref) / denom,
            1.0 / (1.0 + t),
            1.0 / (b2 + t),
            1.0 / (c2 + t),
        )
    t = 1.0 / s2 - 1.0
    denom = numpy.sqrt((1.0 + (b2 - 1.0) * s2) * (1.0 + (c2 - 1.0) * s2))
    return (
        as_backend_constant(xp, glw / denom, ref),
        as_backend_constant(xp, 1.0 / (1.0 + t), ref),
        as_backend_constant(xp, 1.0 / (b2 + t), ref),
        as_backend_constant(xp, 1.0 / (c2 + t), ref),
    )


def _potInt(x, y, z, psi, b2, c2, xp=numpy, glx=None, glw=None):
    r"""int_0^\infty [psi(m)-psi(\infy)]/sqrt([1+tau]x[b^2+tau]x[c^2+tau])dtau"""

    def integrand(s, x=x, y=y, z=z):
        t = 1 / s**2.0 - 1.0
        return psi(
            xp.sqrt(x**2.0 / (1.0 + t) + y**2.0 / (b2 + t) + z**2.0 / (c2 + t))
        ) / xp.sqrt((1.0 + (b2 - 1.0) * s**2.0) * (1.0 + (c2 - 1.0) * s**2.0))

    if glx is None:
        # glorder=None: adaptive quadrature. bquad delegates to
        # scipy.integrate.quad for numpy (byte-identical) and uses fixed-order
        # Gauss-Legendre for jax/torch, which scipy's adaptive quad cannot be:
        # it drives a Python callable with concrete floats. Coordinates go
        # through args= (not just the closure) because bquad's dispatch follows
        # the limits and args.
        return bquad(integrand, 0.0, 1.0, args=(x, y, z))
    if is_backend_array(x) or is_backend_array(y) or is_backend_array(z):
        # Backend (jax/torch): evaluate all nglx nodes at once on a trailing node
        # axis (psi broadcasts) -> one xp.sum, collapsing the nglx-copy Python
        # loop into a single vectorised graph. numpy keeps the loop (byte-identical).
        wfac, inv1t, invb2t, invc2t = _gl_node_factors(xp, x, glx, glw, b2, c2)
        x2 = xp.asarray(x)[..., None] ** 2
        y2 = xp.asarray(y)[..., None] ** 2
        z2 = xp.asarray(z)[..., None] ** 2
        m = xp.sqrt(x2 * inv1t + y2 * invb2t + z2 * invc2t)
        return xp.sum(wfac * psi(m), axis=-1)
    result = 0.0
    for m, _, _, _, w in _gl_blocks(x, y, z, b2, c2, glx, glw):
        result += _sum(w * psi(m))
    return result


def _forceInt(x, y, z, dens, b2, c2, i, xp=numpy):
    """Force integral for glorder=None (see _potInt for the bquad rationale)."""

    def integrand(s, x=x, y=y, z=z):
        t = 1 / s**2.0 - 1.0
        return (
            dens(xp.sqrt(x**2.0 / (1.0 + t) + y**2.0 / (b2 + t) + z**2.0 / (c2 + t)))
            * (
                x / (1.0 + t) * (i == 0)
                + y / (b2 + t) * (i == 1)
                + z / (c2 + t) * (i == 2)
            )
            / xp.sqrt((1.0 + (b2 - 1.0) * s**2.0) * (1.0 + (c2 - 1.0) * s**2.0))
        )

    return bquad(integrand, 0.0, 1.0, args=(x, y, z))


def _forceInt_all(x, y, z, dens, b2, c2, xp=numpy, glx=None, glw=None):
    """Compute all three force integral components in a single pass."""
    if glx is None:
        # scipy.integrate fallback (glorder=None): numpy-only, deferred to Pspecial
        return (
            _forceInt(x, y, z, dens, b2, c2, 0, xp),
            _forceInt(x, y, z, dens, b2, c2, 1, xp),
            _forceInt(x, y, z, dens, b2, c2, 2, xp),
        )
    if is_backend_array(x) or is_backend_array(y) or is_backend_array(z):
        # Backend: all nglx nodes at once (see _potInt); numpy keeps the loop.
        wfac, inv1t, invb2t, invc2t = _gl_node_factors(xp, x, glx, glw, b2, c2)
        xb = xp.asarray(x)[..., None]
        yb = xp.asarray(y)[..., None]
        zb = xp.asarray(z)[..., None]
        m = xp.sqrt(xb**2 * inv1t + yb**2 * invb2t + zb**2 * invc2t)
        common = wfac * dens(m)
        Fx = xp.sum(common * xb * inv1t, axis=-1)
        Fy = xp.sum(common * yb * invb2t, axis=-1)
        Fz = xp.sum(common * zb * invc2t, axis=-1)
        return Fx, Fy, Fz
    Fx = Fy = Fz = 0.0
    for m, inv1t, invb2t, invc2t, w in _gl_blocks(x, y, z, b2, c2, glx, glw):
        common = w * dens(m)
        Fx += x * _sum(common * inv1t)
        Fy += y * _sum(common * invb2t)
        Fz += z * _sum(common * invc2t)
    return Fx, Fy, Fz


def _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, i, j, xp=numpy):
    """2nd-derivative integral for glorder=None (see _potInt for the rationale)."""

    def integrand(s, x=x, y=y, z=z):
        t = 1 / s**2.0 - 1.0
        m = xp.sqrt(x**2.0 / (1.0 + t) + y**2.0 / (b2 + t) + z**2.0 / (c2 + t))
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
        ) / xp.sqrt((1.0 + (b2 - 1.0) * s**2.0) * (1.0 + (c2 - 1.0) * s**2.0))

    return bquad(integrand, 0.0, 1.0, args=(x, y, z))


def _2ndDerivInt_all(x, y, z, dens, densDeriv, b2, c2, xp=numpy, glx=None, glw=None):
    """Compute all six unique 2nd derivative integrals in a single pass.
    Returns (xx, xy, xz, yy, yz, zz)."""
    if glx is None:
        # scipy.integrate fallback (glorder=None): numpy-only, deferred to Pspecial
        return (
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 0, 0, xp),
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 0, 1, xp),
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 0, 2, xp),
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 1, 1, xp),
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 1, 2, xp),
            _2ndDerivInt(x, y, z, dens, densDeriv, b2, c2, 2, 2, xp),
        )
    if is_backend_array(x) or is_backend_array(y) or is_backend_array(z):
        # Backend: all nglx nodes at once (see _potInt); numpy keeps the loop.
        wfac, inv1t, invb2t, invc2t = _gl_node_factors(xp, x, glx, glw, b2, c2)
        xb = xp.asarray(x)[..., None]
        yb = xp.asarray(y)[..., None]
        zb = xp.asarray(z)[..., None]
        m = xp.sqrt(xb**2 * inv1t + yb**2 * invb2t + zb**2 * invc2t)
        dens_val = dens(m)
        dd = wfac * densDeriv(m) / m
        xi = xb * inv1t
        yi = yb * invb2t
        zi = zb * invc2t
        dd_xi = dd * xi
        dd_yi = dd * yi
        dd_zi = dd * zi
        return (
            xp.sum(dd_xi * xi + wfac * dens_val * inv1t, axis=-1),
            xp.sum(dd_xi * yi, axis=-1),
            xp.sum(dd_xi * zi, axis=-1),
            xp.sum(dd_yi * yi + wfac * dens_val * invb2t, axis=-1),
            xp.sum(dd_yi * zi, axis=-1),
            xp.sum(dd_zi * zi + wfac * dens_val * invc2t, axis=-1),
        )
    # the two-term sums are parenthesized: `xx += a + b` is `xx + (a + b)`,
    # which keeps the numpy result byte-identical to the pre-backend loop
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

###############################################################################
#   TriaxialStaeckelWrapperPotential.py: Wrapper to turn a triaxial potential
#                                        into a triaxial Staeckel potential
#
#   A Staeckel potential in ellipsoidal coordinates (lambda,mu,nu) with foci at
#   Dx = delta1^2 + delta2^2 and Dy = delta2^2 is
#
#      Phi = sum_a F(a) / [(a-b) (a-c)],   a = lambda, mu, nu; (b,c) = the others
#
#   F for a = lambda, mu, and nu is that of the wrapped potential along the three
#   lines through a reference point on which only a varies. These three functions
#   differ in value and derivatives where they meet, at lambda = mu = Dx and at
#   mu = nu = Dy, unless the potential is of Staeckel form, and Phi would then
#   diverge there: corrections remove the jumps in the value and the first two
#   derivatives, such that the force is continuous.
###############################################################################
import copy
from functools import partial, wraps

import numpy

from ..backend import (
    coerce_coords,
    concretely_true,
    get_namespace,
    use,
)
from ..backend._coerce import cotangent_cut, lazy_cond, positive_sqrt
from ..backend._input import _grad_param
from ..backend._namespaces import (
    device_of,
    eager_value_memo,
    like,
    namespace_from_arrays,
    under_trace,
)
from ..util import conversion
from .Potential import (
    _evaluate_quantities,
    _evaluatephitorques,
    _evaluatePotentials,
    _evaluateRforces,
    _evaluatezforces,
    _pot_backend_namespace,
    evaluatephi2derivs,
    evaluatephizderivs,
    evaluateR2derivs,
    evaluateRphiderivs,
    evaluateRzderivs,
    evaluatez2derivs,
)
from .WrapperPotential import parentWrapperPotential


def _cartesian_derivs(pot, R, z, phi):
    """The gradient and the second derivatives of a potential in (x,y,z)"""
    xp = get_namespace(R, z, phi)
    c, s = xp.cos(phi), xp.sin(phi)
    if xp is numpy:
        pR, pphi, pz = (
            -_call(func, pot, R, z, phi)
            for func in (_evaluateRforces, _evaluatephitorques, _evaluatezforces)
        )
        pRR, pzz, pRz, pphiphi, pRphi, pphiz = (
            _call(partial(func, use_physical=False), pot, R, z, phi)
            for func in (
                evaluateR2derivs,
                evaluatez2derivs,
                evaluateRzderivs,
                evaluatephi2derivs,
                evaluateRphiderivs,
                evaluatephizderivs,
            )
        )
    else:
        out = _evaluate_quantities(pot, R, z, phi=phi, which=_FORCES + _DERIVS)
        pR, pphi, pz = (-f for f in out[:3])
        pRR, pzz, pRz, pphiphi, pRphi, pphiz = out[3:]
    # in the local (R,phi) directions
    tt = pphiphi / R**2.0 + pR / R
    Rt = pRphi / R - pphi / R**2.0
    xy = c * s * (pRR - tt) + (c**2.0 - s**2.0) * Rt
    xz, yz = c * pRz - s / R * pphiz, s * pRz + c / R * pphiz
    xx = c**2.0 * pRR + s**2.0 * tt - 2.0 * c * s * Rt
    yy = s**2.0 * pRR + c**2.0 * tt + 2.0 * c * s * Rt
    return (
        (c * pR - s * pphi / R, s * pR + c * pphi / R, pz),
        ((xx, xy, xz), (xy, yy, yz), (xz, yz, pzz)),
    )


def _cyl_forces(xp, R, phi, grad):
    """Functions for the forces in R, phi (torque), and z from the gradient in (x,y,z)"""
    (dx, dy, dz), c, s = grad, xp.cos(phi), xp.sin(phi)
    return {
        "Rforce": lambda: -c * dx - s * dy,
        "phitorque": lambda: R * (s * dx - c * dy),
        "zforce": lambda: -dz,
    }


def _cyl_2ndderivs(xp, R, phi, grad, h):
    """Functions for the second derivatives in R, z, and phi from the gradient and the
    second derivatives in (x,y,z)"""
    (dx, dy, _), c, s = grad, xp.cos(phi), xp.sin(phi)
    return {
        "R2deriv": lambda: c**2.0 * h[0][0] + s**2.0 * h[1][1] + 2.0 * c * s * h[0][1],
        "z2deriv": lambda: h[2][2],
        "Rzderiv": lambda: c * h[0][2] + s * h[1][2],
        "phi2deriv": lambda: (
            R**2.0 * (s**2.0 * h[0][0] + c**2.0 * h[1][1] - 2.0 * c * s * h[0][1])
            - R * (c * dx + s * dy)
        ),
        "Rphideriv": lambda: (
            R * (c * s * (h[1][1] - h[0][0]) + (c**2.0 - s**2.0) * h[0][1])
            - s * dx
            + c * dy
        ),
        "phizderiv": lambda: R * (c * h[1][2] - s * h[0][2]),
    }


def _points(R, z, phi):
    """The namespace, the shape of the output, and at least one-dimensional arrays (one-
    dimensional on jax/torch)"""
    xp = get_namespace(R, z, phi)
    if xp is numpy:
        shape = numpy.broadcast(R, z, phi).shape
        return xp, shape, *numpy.broadcast_arrays(*map(numpy.atleast_1d, (R, z, phi)))
    arrays = xp.broadcast_arrays(*coerce_coords(xp, R, z, phi))
    return xp, tuple(arrays[0].shape), *(xp.reshape(a, (-1,)) for a in arrays)


def _constants(xp, ref, *arrays):
    """numpy arrays as constants with the type of ref"""
    return [xp.asarray(like(ref, a), dtype=ref.dtype) for a in arrays]


def _shaped(xp, out, shape):
    """The output with the shape from _points"""
    out = xp.reshape(out, shape)
    return out[()] if xp is numpy else out


def _polar(xp, x):
    """R and phi of (x,y,z)"""
    return xp.hypot(x[0], x[1]), xp.arctan2(x[1], x[0])


def _call(func, pot, R, z, phi, t=0.0):
    """A function of the wrapped potential for arrays, point by point for
    potentials that only accept scalars (on numpy)"""
    if get_namespace(R, z, phi) is not numpy:
        return func(pot, R, z, phi=phi, t=t)
    try:
        return func(pot, R, z, phi=phi, t=t)
    except (TypeError, ValueError):
        args = numpy.broadcast_arrays(R, z, phi)
        return numpy.reshape(
            [
                float(func(pot, *a[:2], phi=a[2], t=t))
                for a in zip(*(a.ravel() for a in args))
            ],
            args[0].shape,
        )


def _where(xp, cond, a, b):
    """xp.where, also for a condition that is a number, for which it is a or b"""
    if isinstance(cond, (bool, numpy.bool_)):
        return a if cond else b
    return xp.where(cond, a, b)


def _larger(xp, a, b):
    """The larger of an array and a number or array, or of two numbers"""
    if xp is numpy and numpy.ndim(a) > 0:
        return numpy.maximum(a, b)
    return _where(xp, a > b, a, b)


def _smaller(xp, a, b):
    """The smaller of an array and a number or array, or of two numbers"""
    if xp is numpy and numpy.ndim(a) > 0:
        return numpy.minimum(a, b)
    return _where(xp, a < b, a, b)


# Names of the forces and second derivatives of _evaluate_quantities
_FORCES = ("Rforce", "phitorque", "zforce")
_DERIVS = ("R2deriv", "z2deriv", "Rzderiv", "phi2deriv", "Rphideriv", "phizderiv")
# Attributes with the parameters of the functions F
_SETUP = ("_foci", "_ref", "_F0", "_corr", "_corr_mu", "_curv_mu", "_line_mu")
# Number of nodes for the derivatives of F at the foci
_NNODES = 12
# Smallest difference between two coordinates, relative to delta1^2+delta2^2,
_APART = 4e-5
# and to the distances between the foci
_APARTFOCI = 0.01
# Difference between two coordinates, relative to delta1^2+delta2^2, below which that of
# F is the integral of its derivative, and the nodes and weights on (0,1) for this
_NEAR = 1e-3
_GAUSS = tuple(
    (0.5 * (a + b)).tolist()
    for a, b in zip(numpy.polynomial.legendre.leggauss(5), (1.0, 0.0))
)
# Smallest coordinate for the first and for the second derivatives along the lines
_MINX = 1e-6
_MINX2 = 1e-3


def _cut_params(method):
    """Decorator that cuts the cotangents of traced parameters for each call of a method:
    otherwise, XLA fuses those of all of their uses, which is slow to compile"""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if not under_trace(self._foci[0], self._ref[0]):
            return method(self, *args, **kwargs)
        xp = get_namespace(self._foci[0], self._ref[0])
        cut = lambda v: (
            type(v)(cut(x) for x in v)
            if isinstance(v, (tuple, list))
            else cotangent_cut(xp, v)
        )
        new = copy.copy(self)
        for name in _SETUP:
            if name in self.__dict__:
                new.__dict__[name] = cut(self.__dict__[name])
        return method(new, *args, **kwargs)

    return wrapped


def _endpoint_weights(n):
    """The n Chebyshev nodes on (0,1) and the weights of the values of a function at
    these for the value and the derivative at 0 of the polynomial through them"""
    x = numpy.sin(numpy.pi * (2.0 * numpy.arange(n) + 1.0) / 4.0 / n) ** 2.0
    # sum_k c_k T_k(2x-1), with T_k(-1) = (-1)^k and dT_k/dx(-1) = -(-1)^k k^2
    k = numpy.arange(n)[:, None]
    coeffs = 2.0 / n * numpy.cos(k * numpy.arccos(2.0 * x - 1.0)) * (-1.0) ** k
    coeffs[0] /= 2.0
    return x, numpy.sum(coeffs, axis=0), -2.0 * numpy.sum(k**2.0 * coeffs, axis=0)


class TriaxialStaeckelWrapperPotential(parentWrapperPotential):
    r"""Potential wrapper class that approximates a given triaxial potential as a triaxial Staeckel potential

    .. math::

        \Phi(\lambda,\mu,\nu) = {F_\lambda(\lambda) \over (\lambda-\mu)\,(\lambda-\nu)}+{F_\mu(\mu) \over (\mu-\lambda)\,(\mu-\nu)}+{F_\nu(\nu) \over (\nu-\lambda)\,(\nu-\mu)}

    in the ellipsoidal coordinate system :math:`(\lambda,\mu,\nu)` with focal lengths :math:`\Delta_1` in the (x,y) plane and :math:`\Delta_2` in the (y,z) plane. Without corrections, the three functions are such that the potential is equal to the wrapped potential along the three lines through a reference point on which only one of the coordinates varies, as in the triaxial Staeckel approximation of `Sanders & Binney (2015) <https://ui.adsabs.harvard.edu/abs/2015MNRAS.447.2479S/abstract>`__, but the functions are corrected such that their values and first two derivatives join at the foci, where the potential would diverge otherwise, such that the force is continuous; the correction of :math:`F_\lambda` is zero from slightly outside the reference ellipsoid. There are no corrections for a potential of Staeckel form. This is the triaxial version of OblateStaeckelWrapperPotential, which it approaches for an axisymmetric potential and small delta1, except for the correction close to the focus. The potential is only close to the wrapped one near the reference ellipsoid: for a potential that is far from Staeckel form, it can be very different close to the foci, at distances from the center of about delta1 and delta2, with steep gradients and even local minima, if the reference ellipsoid is much larger than these. Orbits that go close to the center therefore need a reference close to the foci (small u0). For delta1 smaller than about 0.001 times delta2, the forces within a few times delta1 of the z axis are not accurate because of round-off. The potential has to be static and symmetric about the planes x=0, y=0, and z=0, with x the long and z the short axis.
    """

    def __init__(
        self,
        amp=1.0,
        pot=None,
        delta1=0.3,
        delta2=0.4,
        u0=None,
        p0=None,
        q0=0.0,
        ro=None,
        vo=None,
    ):
        """Initialize a TriaxialStaeckelWrapperPotential.

        Parameters
        ----------
        amp : float, optional
            Amplitude to be applied to the potential. Default is 1.0.
        pot : Potential or a combined potential formed using addition (pot1+pot2+…)
            Potential instance or a combined potential formed using addition (pot1+pot2+…); this potential is made into a triaxial Staeckel potential.
        delta1 : float or Quantity, optional
            Focal length in the (x,y) plane, as for actionAngleStaeckelTriaxial. Default is 0.3.
        delta2 : float or Quantity, optional
            Focal length in the (y,z) plane, as for actionAngleStaeckelTriaxial. Default is 0.4.
        u0 : float, optional
            Reference value of u, with lambda = delta1^2 cosh^2(u) + delta2^2; the reference ellipsoid crosses the x axis at x = delta1 sinh(u0). Default is that for x = 1. The approximation is best close to this ellipsoid, so it should be close to the orbits of interest.
        p0 : float, optional
            Reference value of p between 0 and pi/2, with mu = delta1^2 sin^2(p) + delta2^2. Default is that for sin^2(p) = 0.3.
        q0 : float, optional
            Reference value of q between 0 and pi/2, with nu = delta2^2 sin^2(q). Default is 0, which is the (x,y) plane.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2026-12-22 - Started - Bovy (UofT)
        """
        self._delta1 = conversion.parse_length(delta1, ro=self._ro)
        self._delta2 = conversion.parse_length(delta2, ro=self._ro)
        if any(
            concretely_true(d <= 0.0) or concretely_true(d != d)  # (or nan)
            for d in (self._delta1, self._delta2)
        ):
            raise ValueError("delta1 and delta2 have to be positive")
        # not axisymmetric for any delta1, also if the wrapped potential is
        self.isNonAxi = True
        if u0 is None:
            u0 = (namespace_from_arrays((self._delta1,)) or numpy).arcsinh(
                1.0 / self._delta1
            )
        p0 = numpy.arcsin(numpy.sqrt(0.3)) if p0 is None else p0
        # a jax/torch parameter, also of the wrapped potential, keeps the functions F
        # on its backend; without one, they are set up with numpy
        params = (self._delta1, self._delta2, u0, p0, q0)
        xp = namespace_from_arrays(params) or _pot_backend_namespace(self._pot)
        if xp is None:
            with use("numpy", force=True):
                self._check_symmetry(numpy)
                self._set_reference(u0, p0, q0)
            # numbers without a type, such that 32-bit input gives 32-bit output on jax
            untyped = lambda v: (
                type(v)(map(untyped, v)) if isinstance(v, (tuple, list)) else float(v)
            )
            for name in _SETUP:
                setattr(self, name, untyped(getattr(self, name)))
        else:
            # (a parameter of the potential can be on a GPU when the others are numbers)
            device = device_of(_grad_param(self._pot), *params)
            self._delta1, self._delta2, u0, p0, q0 = coerce_coords(
                xp, *params, device=device
            )
            self._check_symmetry(xp)
            self._set_reference(u0, p0, q0)
        self.hasC = self._value_in_c()
        # (planar orbits use the 3D implementation at z = 0)
        self.hasC_planar = False
        # (that recurses into the wrapped potential, as for hasC)
        self.hasC_dxdv = self.hasC
        self.hasC_dxdv3d = self.hasC
        self._backend_compatible = True
        return None

    def _value_in_c(self):
        """Whether the value of the wrapped potential is implemented in C, which the
        forces of this one need, and not just its forces"""
        from ..actionAngle.actionAngleStaeckelTriaxial_c import potential_in_c
        from ..util._load_extension_libs import load_libgalpy
        from .Potential import _check_c

        return bool(
            load_libgalpy()[1] and _check_c(self._pot) and potential_in_c(self._pot)
        )

    def _set_reference(self, u0, p0, q0):
        """Set up the functions F for the reference point (u0,p0,q0); arrays of
        shape (n,1) give each row of the coordinates in _potential_tau its own"""
        xp = get_namespace(u0, p0, q0)
        self._u0, self._p0, self._q0 = u0, p0, q0
        first = (
            (lambda a: xp.reshape(a, (-1,))[0])
            if numpy.ndim(u0) == 0
            else (lambda a: a)
        )
        d1, Dy = self._delta1**2.0, self._delta2**2.0
        self._foci = (d1 + Dy, Dy, 0.0)
        self._ref = (
            Dy + d1 * xp.cosh(self._u0) ** 2.0,
            Dy + d1 * xp.sin(self._p0) ** 2.0,
            Dy * xp.sin(self._q0) ** 2.0,
        )
        if any(
            concretely_true(xp.any(xp.asarray(high <= low)))
            for high, low in (
                (self._foci[0], self._ref[1]),
                (self._ref[1], Dy),
                (Dy, self._ref[2]),
            )
        ):
            raise ValueError("p0 has to be between 0 and pi/2 and q0 less than pi/2")
        # F(lambda0) without the terms of the gauge F(mu0) = F(nu0) = 0
        self._F0 = 0.0
        lam0 = xp.asarray(self._ref[0])
        self._F0 = first(
            self._line(0, lam0 if lam0.ndim else xp.reshape(lam0, (1,)))[0]
        )
        # Corrections that remove the jumps in F and dF/dtau at the foci, from
        # F(lambda) and F(nu) by (a+b*x)*(1-x/L)^4 at distances x < L from the focus.
        # For small delta1, the slope of F(mu) is not well determined: the jumps in F
        # are then removed from F(mu) instead, by a linear function, such that its mean
        # slope is that between F(nu) and F(lambda), as is the part of the remaining
        # jump in the slope that is the same at both foci, by a polynomial that is zero
        # at both, with second derivatives that are zero there. Both vanish for
        # delta1 -> 0
        jumps = [
            [first(m - f) for m, f in zip(*sides)]
            for sides in self._at_foci(
                ((1, self._foci[0], -1.0), (0, self._foci[0], 1.0)),
                ((1, Dy, 1.0), (2, Dy, -1.0)),
            )
        ]
        frac = 1.0 / (1.0 + 10.0 * d1 / Dy)
        frac_line = 1.0 / (1.0 + (10.0 * d1 / Dy) ** 2.0)
        self._line_mu = (-frac_line * jumps[1][0], -frac_line * jumps[0][0])
        jumps = [
            (
                (1.0 - frac_line) * jump,
                slope + (self._line_mu[1] - self._line_mu[0]) / d1,
                curv,
            )
            for jump, slope, curv in jumps
        ]
        self._corr_mu = -0.5 * frac * (jumps[0][1] + jumps[1][1])
        self._corr, curvs = [], []
        for (jump, slope, curv), focus, sign, L in (
            (jumps[0], self._foci[0], 1.0, self._ref[0] - Dy),
            (jumps[1], Dy, -1.0, Dy),
        ):
            b = sign * (slope + self._corr_mu) + 4.0 / L * jump
            self._corr.append((focus, sign, L, jump, b))
            curvs.append(12.0 / L**2.0 * jump - 8.0 / L * b - curv)
        # The jump in the second derivative is removed from F(mu), at Dy and at Dx,
        # over a range of min(delta1^2,delta2^2), because this changes F by little: by
        # at most 0.02 times the square of this range times the jump
        self._curv_mu = tuple(curvs[::-1])
        return None

    def _at_foci(self, *pairs):
        """F_k and its first two derivatives at a focus, for pairs of (k, focus, side),
        with coordinate k on one side of the focus; the derivatives are those of the
        polynomial through dF/dtau at nodes close to the focus: not all potentials have
        second derivatives"""
        points = [point for pair in pairs for point in pair]
        ks = [k for k, _, _ in points]
        widths = [
            0.3 * (self._foci[0] - self._foci[1] if k == 1 else self._foci[1])
            for k in ks
        ]
        node, value, deriv = _endpoint_weights(_NNODES)
        # (the reference points can be on a backend when the focal lengths are not)
        ref = self._ref[0]
        xp = get_namespace(ref)
        if xp is not numpy:
            node, value, deriv = _constants(xp, ref, node, value, deriv)
        # (the potential along the line as one row)
        rows = numpy.ones((self._u0.shape[0] if numpy.ndim(self._u0) else 1, 1))
        row = rows if xp is numpy else _constants(xp, ref, rows)[0]
        at = self._each(
            self._line, ks, [focus * row for _, focus, _ in points], deriv=False
        )
        near = self._each(
            self._line,
            ks,
            [
                focus + side * width * node * row
                for (_, focus, side), width in zip(points, widths)
            ],
        )
        out = [
            (F, (dF @ value)[:, None], side / width * (dF @ deriv)[:, None])
            for (F, _), (_, dF), (_, _, side), width in zip(at, near, points, widths)
        ]
        return list(zip(out[::2], out[1::2]))

    def __copy__(self):
        """A shallow copy; without this, wrappers are copied by setting them up again,
        which takes much longer"""
        out = object.__new__(type(self))
        out.__dict__.update(self.__dict__)
        return out

    def _select(self, indx):
        """The potential with the rows indx of its arrays of reference points"""
        rows = lambda a: a[indx] if numpy.ndim(a) > 0 else a
        out = copy.copy(self)
        for name in ("_ref", "_line_mu", "_curv_mu"):
            setattr(out, name, tuple(map(rows, getattr(self, name))))
        out._F0, out._corr_mu = rows(self._F0), rows(self._corr_mu)
        out._corr = [tuple(map(rows, c)) for c in self._corr]
        return out

    def _check_symmetry(self, xp):
        """Check that the wrapped potential is static and has the symmetry"""
        R, z = numpy.array([0.7, 1.3]), numpy.array([0.4, 0.2])
        phi = numpy.array([0.4, 1.1])
        if xp is not numpy:
            R, z, phi = like(self._delta1, R, z, phi)
        ref = _call(_evaluatePotentials, self._pot, R, z, phi)
        for zz, pp, t in (
            (-z, phi, 0.0),
            (z, -phi, 0.0),
            (z, numpy.pi - phi, 0.0),
            (z, phi, 1.3),
        ):
            diff = _call(_evaluatePotentials, self._pot, R, zz, pp, t=t) - ref
            # (a traced parameter has no value to check)
            if concretely_true(xp.any(xp.abs(diff) > 1e-8 + 1e-8 * xp.abs(ref))):
                raise ValueError(
                    "TriaxialStaeckelWrapperPotential requires a static potential that "
                    "is symmetric about the planes x=0, y=0, and z=0"
                )
        return None

    def _each(self, method, ks, taus, **kwargs):
        """method(k, tau) for several coordinates k, on jax/torch from one evaluation
        for all of them, for the time to compile it"""
        xp = get_namespace(*taus)
        if xp is numpy:
            return [method(k, tau, **kwargs) for k, tau in zip(ks, taus)]
        sizes = [tau.shape[-1] for tau in taus]
        out = method(numpy.repeat(ks, sizes), xp.concat(taus, axis=-1), **kwargs)
        ends = numpy.cumsum(sizes).tolist()
        split = lambda a: [
            None if a is None else a[..., end - size : end]
            for end, size in zip(ends, sizes)
        ]
        return list(zip(*map(split, out))) if isinstance(out, tuple) else split(out)

    def _others(self, k, tau):
        """The reference values of the two coordinates other than k, which is an array
        for a different one for each tau, and the slopes of the squares of (x,y,z),
        which are linear in tau"""
        if numpy.ndim(k) == 0:
            others = [self._ref[i] for i in range(3) if i != k]
        else:
            index = numpy.array([[1, 2], [0, 2], [0, 1]])[k]
            xp = get_namespace(tau)
            if namespace_from_arrays(self._ref) is None:
                others = _constants(xp, tau, *numpy.array(self._ref)[index.T])
            else:
                ref = (
                    xp.concat(self._ref, axis=-1)
                    if numpy.ndim(self._ref[0])
                    else xp.stack(self._ref)
                )
                others = [xp.take(ref, like(ref, i), axis=-1) for i in index.T]
        return others, self._slopes_of_squares(others)

    def _slopes_of_squares(self, others):
        """The slopes in tau of the squares of (x,y,z) where the two other coordinates
        are others"""
        slopes = []
        for i, e in enumerate(self._foci):
            e1, e2 = (self._foci[j] for j in range(3) if j != i)
            slopes.append((others[0] - e) * (others[1] - e) / (e1 - e) / (e2 - e))
        return slopes

    @_cut_params
    def _line(self, k, tau, deriv=True):
        """F and dF/dtau from the wrapped potential on the line on which
        coordinate k varies, without the corrections; dF/dtau is None for
        deriv=False"""
        xp = get_namespace(tau)
        others, slope = self._others(k, tau)
        # (for k > 0, others[0] is lambda0)
        if numpy.ndim(k) == 0:
            fac = self._F0 / (others[0] - others[1]) if k > 0 else 0.0
        else:
            fac = (
                _constants(xp, tau, 1.0 * (k > 0))[0]
                * self._F0
                / (others[0] - others[1])
            )
        return self._on_line(tau, others, slope, fac, deriv)

    def _on_line(self, tau, others, slope, fac, deriv):
        """_line, where the two other coordinates are others, the squares of (x,y,z)
        have slopes slope, and F(lambda0) contributes the slope fac"""
        xp = get_namespace(tau)
        x = [positive_sqrt(xp, sl * (tau - e)) for sl, e in zip(slope, self._foci)]
        R, phi = _polar(xp, x)
        Phi = _call(_evaluatePotentials, self._pot, R, x[2], phi)
        a, b = tau - others[0], tau - others[1]
        F = a * b * Phi + b * fac
        if not deriv:
            return F, None
        # (coordinates that vary are not exactly zero, because of the division below)
        x = [
            _where(xp, sl == 0.0, xi, _larger(xp, xi, _MINX))
            for xi, sl in zip(x, slope)
        ]
        R, phi = _polar(xp, x)
        if xp is numpy:
            FR = _call(_evaluateRforces, self._pot, R, x[2], phi)
            Fphi = _call(_evaluatephitorques, self._pot, R, x[2], phi) / R
            Fz = _call(_evaluatezforces, self._pot, R, x[2], phi)
        else:
            FR, Fphi, Fz = _evaluate_quantities(
                self._pot, R, x[2], phi=phi, which=_FORCES
            )
            Fphi = Fphi / R
        c, s = x[0] / R, x[1] / R
        dPhi = -0.5 * sum(
            sl * force / _larger(xp, xi, _MINX)
            for sl, force, xi in zip(
                slope, (c * FR - s * Fphi, s * FR + c * Fphi, Fz), x
            )
        )
        return F, (a + b) * Phi + a * b * dPhi + fac

    @_cut_params
    def _line_2ndderiv(self, k, tau, extrapolate=True):
        """d^2F/dtau^2 on the line of _line, without the corrections"""
        xp = get_namespace(tau)
        others, slope = self._others(k, tau)
        x2, shift = [], 0.0
        for i, e in enumerate(self._foci):
            x2.append(slope[i] * (tau - e))
            # distance from a focus at which the coordinate that is zero there is large
            # enough for the divisions below
            zero = slope[i] == 0.0
            sl = _where(xp, zero, 1.0, slope[i])
            low = _where(xp, zero, numpy.inf, x2[i]) < 0.5 * _MINX2**2.0
            shift = shift + _where(xp, low, (_MINX2**2.0 - x2[i]) / sl, 0.0 * tau)
        if xp is not numpy and extrapolate:
            # as below; the points without a shift are only evaluated once
            near = self._line_2ndderiv(k, tau + shift, extrapolate=False)
            shifted = shift != 0.0
            far = lazy_cond(
                xp,
                xp.any(shifted),
                lambda: self._line_2ndderiv(k, tau + 2.0 * shift, extrapolate=False),
                lambda: near * 1.0,
            )
            return xp.where(shifted, 2.0 * near - far, near)
        elif xp is numpy and numpy.any(shift != 0.0):
            # linear extrapolation from there
            near, far = (self._line_2ndderiv(k, tau + n * shift) for n in (1.0, 2.0))
            return 2.0 * near - far
        # (coordinates that do not vary can be zero, but do not contribute)
        x = [positive_sqrt(xp, xx) for xx in x2]
        div = [_larger(xp, xi, 0.5 * _MINX2) for xi in x]
        R, phi = _polar(xp, x)
        Phi = _call(_evaluatePotentials, self._pot, R, x[2], phi)
        grad, hess = _cartesian_derivs(self._pot, R, x[2], phi)
        # derivatives with respect to the squares of (x,y,z)
        first = [g / 2.0 / xi for g, xi in zip(grad, div)]
        dPhi = sum(sl * d for sl, d in zip(slope, first))
        d2Phi = sum(
            slope[i]
            * slope[j]
            * (hess[i][j] - (2.0 * first[i] if i == j else 0.0))
            / (4.0 * div[i] * div[j])
            for i in range(3)
            for j in range(3)
        )
        a, b = tau - others[0], tau - others[1]
        return 2.0 * Phi + 2.0 * (a + b) * dPhi + a * b * d2Phi

    @_cut_params
    def _correct_2ndderiv(self, k, tau, out):
        """The second derivative of F_k from that without the corrections"""
        xp = get_namespace(tau)
        if k == 1:
            d1 = self._foci[0] - self._foci[1]
            x = (tau - self._foci[1]) / d1
            L = _smaller(get_namespace(d1), d1, self._foci[1])
            for c, y in zip(self._curv_mu, (x, 1.0 - x)):
                y = _smaller(xp, y * d1 / L, 1.0)
                out = out + c * (1.0 - y) * (1.0 - 8.0 * y + 10.0 * y**2.0)
            return out - 60.0 * self._corr_mu / d1 * x * (1.0 - x) * (1.0 - 2.0 * x)
        focus, sign, L, a, b = self._corr[k // 2]
        x = sign * (tau - focus)
        y = _larger(xp, 1.0 - x / L, 0.0)
        return out + (12.0 / L * (a + b * x) - 8.0 * b * y) / L * y**2.0

    @_cut_params
    def _correct(self, k, tau, F, dF):
        """F_k and its derivative, unless that is None, from those without the
        corrections"""
        if k == 1:
            return self._correct_mu(
                tau, F, dF, *self._curv_mu, self._corr_mu, *self._line_mu
            )
        return self._correct_end(tau, F, dF, *self._corr[k // 2])

    def _correct_mu(self, tau, F, dF, c0, c1, corr, line0, line1):
        """_correct for mu"""
        xp, deriv = get_namespace(tau), dF is not None
        d1 = self._foci[0] - self._foci[1]
        x = (tau - self._foci[1]) / d1
        L = _smaller(get_namespace(d1), d1, self._foci[1])
        # x^2 (1-x)^3 / 2 has a second derivative of 1 at x=0
        x0, x1 = (_smaller(xp, y * d1 / L, 1.0) for y in (x, 1.0 - x))
        h = lambda x: x**2.0 * (1.0 - x) ** 3.0 / 2.0
        dh = lambda x: x * (1.0 - x) ** 2.0 * (2.0 - 5.0 * x) / 2.0
        F = F + L**2.0 * (c0 * h(x0) + c1 * h(x1))
        if deriv:
            dF = dF + L * (c0 * dh(x0) - c1 * dh(x1))
        y = x * (1.0 - x)
        F = F + corr * d1 * y * (1.0 - 2.0 * x) * (1.0 + 3.0 * y)
        F = F + line0 * (1.0 - x) + line1 * x
        if deriv:
            dF = dF + corr * (1.0 - 30.0 * y**2.0)
            dF = dF + (line1 - line0) / d1
        return F, dF

    def _correct_end(self, tau, F, dF, focus, sign, L, a, b):
        """_correct for lambda or nu, which end at focus"""
        x = sign * (tau - focus)
        y = _larger(get_namespace(tau), 1.0 - x / L, 0.0)
        F = F + (a + b * x) * y**4.0
        if dF is not None:
            dF = dF + sign * (b * y - 4.0 / L * (a + b * x)) * y**3.0
        return F, dF

    def _F(self, ks, taus, deriv=True):
        """F_k and its derivative, which is None for deriv=False, for several k"""
        lines = self._each(self._line, ks, taus, deriv=deriv)
        return [self._correct(k, t, *line) for k, t, line in zip(ks, taus, lines)]

    def _d2F(self, ks, taus):
        """The second derivatives of F_k for several k"""
        lines = self._each(self._line_2ndderiv, ks, taus)
        return [
            self._correct_2ndderiv(k, t, line) for k, t, line in zip(ks, taus, lines)
        ]

    def _coords(self, R, z, phi):
        """(x,y,z) and (lambda,mu,nu)"""
        Dx, Dy, _ = self._foci
        xp = get_namespace(R, z, phi)
        if xp is not numpy:
            return self._coords_backend(xp, (R * xp.cos(phi), R * xp.sin(phi), z))
        x = numpy.array([R * numpy.cos(phi), R * numpy.sin(phi), z])
        # the eigenvalues of diag(Dx,Dy,0) + x x^T
        matrix = x.T[..., :, None] * x.T[..., None, :] + numpy.diag(self._foci)
        nu, mu, lam = numpy.moveaxis(numpy.linalg.eigvalsh(matrix), -1, 0)
        # mu from its distance to the closest focus, which follows from its product with
        # that of lambda or nu if it is the smaller one: more precise than the eigenvalue
        d1 = Dx - Dy
        mux, muy = Dx - mu, mu - Dy
        for far, close, product in (
            (lam - Dx, mux, x[0].T ** 2.0 * d1 * Dx / numpy.maximum(Dx - nu, d1)),
            (Dy - nu, muy, x[1].T ** 2.0 * d1 * Dy / numpy.maximum(lam - Dy, d1)),
        ):
            small = far > numpy.maximum(close, 0.0)
            close[small] = product[small] / far[small]
        mu = numpy.where(muy > mux, Dx - mux, Dy + muy)
        return x, self._apart(lam.T, mu.T, nu.T)

    @_cut_params
    def _coords_backend(self, xp, x):
        """_coords on jax/torch"""
        Dx, Dy, _ = self._foci
        d1 = Dx - Dy
        xy, xz, yz = x[0] * x[1], x[0] * x[2], x[1] * x[2]
        rows = (
            (x[0] ** 2.0 + Dx, xy, xz),
            (xy, x[1] ** 2.0 + Dy, yz),
            (xz, yz, x[2] ** 2.0),
        )
        ev = xp.linalg.eigvalsh(
            xp.reshape(xp.stack(sum(rows, ()), axis=-1), (-1, 3, 3))
        )
        nu, mu, lam = (ev[..., k] for k in range(3))
        pairs = []
        for far, close, product in (
            (lam - Dx, Dx - mu, x[0] ** 2.0 * d1 * Dx / _larger(xp, Dx - nu, d1)),
            (Dy - nu, mu - Dy, x[1] ** 2.0 * d1 * Dy / _larger(xp, lam - Dy, d1)),
        ):
            small = far > _larger(xp, close, 0.0)
            pairs.append(
                xp.where(small, product / xp.where(small, far, 1.0 + 0.0 * far), close)
            )
        mux, muy = pairs
        mu = xp.where(muy > mux, Dx - mux, Dy + muy)
        return x, self._apart(lam, mu, nu)

    @_cut_params
    def _apart(self, lam, mu, nu):
        """The coordinates, kept apart where two meet at a focus, by little compared
        to the distances between the foci, such that they stay in their ranges"""
        Dx, Dy, _ = self._foci
        xp = get_namespace(lam, mu, nu)
        low, high = partial(_larger, xp), partial(_smaller, xp)
        closest = partial(_smaller, get_namespace(Dx, Dy))
        eps = closest(0.5 * _APART * Dx, _APARTFOCI * closest(Dx - Dy, Dy))
        lam, nu = low(lam, Dx), high(low(nu, 0.0), Dy)
        mu = high(low(mu, Dy), Dx)
        dx = low(eps - (lam - mu) / 2.0, 0.0)
        dy = low(eps - (mu - nu) / 2.0, 0.0)
        return lam + dx, mu - dx + dy, nu - dy

    def _slopes(self, tau, F):
        """[F_k(tau_k)-F_{k+1}(tau_{k+1})]/(tau_k-tau_{k+1}) for k = 0 and 1; for close
        coordinates the mean of dF/dtau between them, without the cancellation"""

        def mean(k, diff, nodes):
            return (sum(w * dF for _, w, (_, dF) in nodes) / diff,)

        out = [((F[k] - F[k + 1]) / (tau[k] - tau[k + 1]),) for k in range(2)]
        return [o[0] for o in self._if_close(tau, self._F, mean, out)]

    def _curvatures(self, tau, dF, slopes):
        """The divided differences F[tau_k,tau_k,tau_{k+1}] and
        F[tau_k,tau_{k+1},tau_{k+1}] for k = 0 and 1; for close coordinates weighted means
        of d^2F/dtau^2 between them, without the cancellation"""

        def means(k, diff, nodes):
            return (
                sum(w * d * (at - tau[k + 1]) for at, w, d in nodes) / diff**2.0,
                sum(w * d * (tau[k] - at) for at, w, d in nodes) / diff**2.0,
            )

        out = []
        for k in range(2):
            diff = tau[k] - tau[k + 1]
            out.append(((dF[k] - slopes[k]) / diff, (slopes[k] - dF[k + 1]) / diff))
        return self._if_close(tau, self._d2F, means, out)

    def _if_close(self, tau, func, means, out):
        """out[k], a tuple for each pair of coordinates (k,k+1), replaced where these are
        close by means(k, difference, nodes), with the coordinate, the weight, and func at
        the nodes between them; func is only used if any are close"""
        xp = get_namespace(*tau)
        diff = [tau[k] - tau[k + 1] for k in range(2)]
        near = [d < _NEAR * self._foci[0] for d in diff]
        result = []
        # on jax/torch, both pairs from one evaluation, for the time to compile it
        for ks in ((0,), (1,)) if xp is numpy else ((0, 1),):

            def replaced(ks=ks):
                return tuple(
                    xp.where(near[k], m, o)
                    for k, nodes in zip(ks, self._between(ks, tau, func))
                    for m, o in zip(means(k, diff[k], nodes), out[k])
                )

            result.extend(
                lazy_cond(
                    xp,
                    xp.any(near[ks[0]] | near[ks[-1]]),
                    replaced,
                    lambda ks=ks: tuple(o * 1.0 for k in ks for o in out[k]),
                )
            )
        n = len(out[0])
        return [tuple(result[:n]), tuple(result[n:])]

    def _between(self, ks, tau, func):
        """For each k, the nodes between the coordinates k and k+1 and the focus between
        them: the coordinate, the weight, and func there"""
        xp = get_namespace(*tau)
        index = [i for k in ks for i in (k, k + 1)]
        foci = [self._foci[k] for k in ks for _ in range(2)]
        at = [[f + x * (tau[i] - f) for x in _GAUSS[0]] for i, f in zip(index, foci)]
        n = len(_GAUSS[0])
        if xp is numpy:
            values = func([i for i in index for _ in range(n)], sum(at, []))
            values = [values[n * j : n * (j + 1)] for j in range(len(at))]
        else:
            shape = tuple(tau[0].shape)
            split = lambda v: xp.unstack(xp.reshape(v, (*shape, n)), axis=-1)
            values = [
                list(zip(*map(split, v))) if isinstance(v, tuple) else split(v)
                for v in func(
                    index,
                    [xp.reshape(xp.stack(a, axis=-1), (*shape[:-1], -1)) for a in at],
                )
            ]
        nodes = [
            (a, w * xp.abs(tau[i] - f), v)
            for i, f, ats, vs in zip(index, foci, at, values)
            for a, w, v in zip(ats, _GAUSS[1], vs)
        ]
        return [nodes[2 * n * j : 2 * n * (j + 1)] for j in range(len(ks))]

    def _potential_tau(self, lam, mu, nu):
        """The potential, without its amplitude, at (lambda,mu,nu)"""
        tau = self._apart(lam, mu, nu)
        F = [F for F, _ in self._F(range(3), tau, deriv=False)]
        s0, s1 = self._slopes(tau, F)
        return (s0 - s1) / (tau[0] - tau[2])

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        xp, shape, R, z, phi = _points(R, z, phi)
        return _shaped(xp, self._potential_tau(*self._coords(R, z, phi)[1]), shape)

    @_cut_params
    def _gradient(self, R, z, phi):
        """dPhi/dx, dPhi/dy, and dPhi/dz"""
        x, tau = self._coords(R, z, phi)
        F, dF = zip(*self._F(range(3), tau))
        # Phi = (s0-s1)/(lambda-nu) for the slopes s0 and s1 between the coordinates
        s0, s1 = self._slopes(tau, F)
        d0, d1, d2 = tau[0] - tau[1], tau[1] - tau[2], tau[0] - tau[2]
        Phi = (s0 - s1) / d2
        dPhi = (
            ((dF[0] - s0) / d0 - Phi) / d2,
            ((s0 - dF[1]) / d0 - (dF[1] - s1) / d1) / d2,
            (Phi - (s1 - dF[2]) / d1) / d2,
        )
        den = (d0 * d2, -d0 * d1, d1 * d2)
        out = [0.0, 0.0, 0.0]
        for k in range(3):
            for i in range(3):
                # dtau_k/dx_i, from its product form
                e1, e2 = self._foci[i - 1], self._foci[i - 2]
                out[i] = out[i] + (
                    dPhi[k] * 2.0 * x[i] * (tau[k] - e1) * (tau[k] - e2) / den[k]
                )
        return out

    @_cut_params
    def _hessian(self, R, z, phi):
        """The gradient and the second derivatives in (x,y,z)"""
        xp = get_namespace(R)
        # (cut between the steps, as the parameters: see _cut_params)
        cut = lambda arrays: [cotangent_cut(xp, a) for a in arrays]
        x, tau = map(cut, self._coords(R, z, phi))
        F, dF = map(cut, zip(*self._F(range(3), tau)))
        # Half of the second derivatives, the divided differences F[tau_k,tau_k,tau_k]
        hF = cut(0.5 * d for d in self._d2F(range(3), tau))
        # The potential is the divided difference F[lambda,mu,nu], and its derivatives
        # are those with repeated coordinates
        s0, s1 = cut(self._slopes(tau, F))
        tau = cut(tau)
        d0, d1, d2 = cut((tau[0] - tau[1], tau[1] - tau[2], tau[0] - tau[2]))
        Phi = (s0 - s1) / d2
        (llm, lmm), (mmn, mnn) = map(cut, self._curvatures(tau, dF, (s0, s1)))
        dPhi = cut(((llm - Phi) / d2, (lmm - mmn) / d2, (Phi - mnn) / d2))
        mixed = (((llm - lmm) / d0 - dPhi[1]) / d2, (dPhi[1] - (mmn - mnn) / d1) / d2)
        d2Phi = [
            [
                2.0 * ((hF[0] - llm) / d0 - dPhi[0]) / d2,
                mixed[0],
                (dPhi[0] - dPhi[2]) / d2,
            ],
            [
                mixed[0],
                2.0 * ((lmm - hF[1]) / d0 - (hF[1] - mmn) / d1) / d2,
                mixed[1],
            ],
            [
                (dPhi[0] - dPhi[2]) / d2,
                mixed[1],
                2.0 * (dPhi[2] - (mnn - hF[2]) / d1) / d2,
            ],
        ]
        # dtau_k/dx_i, from its product form, and the derivatives of that
        x, tau = cut(x), cut(tau)
        den = cut((d0 * d2, -d0 * d1, d1 * d2))
        e = self._foci
        prod = [cut((t - e[i - 1]) * (t - e[i - 2]) for i in range(3)) for t in tau]
        dtau = [
            cut(2.0 * x[i] * prod[k][i] / den[k] for i in range(3)) for k in range(3)
        ]
        grad = [sum(dPhi[k] * dtau[k][i] for k in range(3)) for i in range(3)]
        stack = lambda a: xp.stack([xp.stack(tuple(row)) for row in a])
        hess = xp.einsum(
            "kl...,ki...,lj...->ij...", stack(d2Phi), stack(dtau), stack(dtau)
        )
        hess = [[hess[i, j] for j in range(3)] for i in range(3)]
        for k in range(3):
            for i in range(3):
                hess[i][i] = hess[i][i] + dPhi[k] * 2.0 * prod[k][i] / den[k]
                for j in range(3):
                    dlog = -sum(
                        (dtau[k][j] - dtau[l][j]) / (tau[k] - tau[l])
                        for l in range(3)
                        if l != k
                    )
                    hess[i][j] = hess[i][j] + dPhi[k] * (
                        dtau[k][i] * dlog
                        + 2.0
                        * x[i]
                        * (2.0 * tau[k] - e[i - 1] - e[i - 2])
                        * dtau[k][j]
                        / den[k]
                    )
        return grad, hess

    def _2ndderiv(self, component, R, z, phi):
        """The second derivatives in R, z, and phi"""
        xp, shape, R, z, phi = _points(R, z, phi)
        derivs = self._shared(xp, "_hessian", R, z, phi)
        return _shaped(xp, _cyl_2ndderivs(xp, R, phi, *derivs)[component](), shape)

    def _shared(self, xp, name, R, z, phi):
        """The method name at (R,z,phi), on jax/torch shared by the components"""
        compute = lambda: getattr(self, name)(R, z, phi)
        if xp is numpy:
            return compute()
        return eager_value_memo(self, name, (R, z, phi), compute)

    def _forces(self, components, R, z, phi):
        """Components of the force from one evaluation"""
        xp, shape, R, z, phi = _points(R, z, phi)
        out = _cyl_forces(xp, R, phi, self._shared(xp, "_gradient", R, z, phi))
        return tuple(_shaped(xp, out[name](), shape) for name in components)

    def _cyl_forces(self, R, z, phi=0.0, t=0.0):
        return self._forces(_FORCES, R, z, phi)

    def _quantities(self, R, z, phi=0.0, t=0.0, *, which):
        # on jax/torch, the forces and second derivatives from one evaluation
        xp, shape, R, z, phi = _points(R, z, phi)
        if xp is numpy or not set(which) & {*_FORCES, *_DERIVS}:
            return {}
        if set(which) & set(_DERIVS):
            grad, hess = self._shared(xp, "_hessian", R, z, phi)
            out = _cyl_2ndderivs(xp, R, phi, grad, hess)
        else:
            grad, out = self._shared(xp, "_gradient", R, z, phi), {}
        out.update(_cyl_forces(xp, R, phi, grad))
        return {name: _shaped(xp, out[name](), shape) for name in which if name in out}

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        return self._forces(("Rforce",), R, z, phi)[0]

    def _zforce(self, R, z, phi=0.0, t=0.0):
        return self._forces(("zforce",), R, z, phi)[0]

    def _phitorque(self, R, z, phi=0.0, t=0.0):
        return self._forces(("phitorque",), R, z, phi)[0]

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("R2deriv", R, z, phi)

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("z2deriv", R, z, phi)

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("Rzderiv", R, z, phi)

    def _phi2deriv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("phi2deriv", R, z, phi)

    def _Rphideriv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("Rphideriv", R, z, phi)

    def _phizderiv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("phizderiv", R, z, phi)

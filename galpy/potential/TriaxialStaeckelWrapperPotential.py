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
from functools import partial

import numpy

from ..util import conversion
from .Potential import (
    _evaluatephitorques,
    _evaluatePotentials,
    _evaluateRforces,
    _evaluatezforces,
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
    c, s = numpy.cos(phi), numpy.sin(phi)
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


def _call(func, pot, R, z, phi, t=0.0):
    """A function of the wrapped potential for arrays, point by point for
    potentials that only accept scalars"""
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
    0.5 * (a + b) for a, b in zip(numpy.polynomial.legendre.leggauss(5), (1.0, 0.0))
)
# Smallest coordinate for the first and for the second derivatives along the lines
_MINX = 1e-6
_MINX2 = 1e-3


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
        if not (self._delta1 > 0.0 and self._delta2 > 0.0):
            raise ValueError("delta1 and delta2 have to be positive")
        # not axisymmetric for any delta1, also if the wrapped potential is
        self.isNonAxi = True
        self._check_symmetry()
        self._set_reference(
            numpy.arcsinh(1.0 / self._delta1) if u0 is None else u0,
            numpy.arcsin(numpy.sqrt(0.3)) if p0 is None else p0,
            q0,
        )
        self.hasC = self._value_in_c()
        # (planar orbits use the 3D implementation at z = 0)
        self.hasC_planar = False
        # (that recurses into the wrapped potential, as for hasC)
        self.hasC_dxdv = self.hasC
        self.hasC_dxdv3d = self.hasC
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
        self._u0, self._p0, self._q0 = u0, p0, q0
        first = (lambda a: numpy.ravel(a)[0]) if numpy.ndim(u0) == 0 else (lambda a: a)
        d1, Dy = self._delta1**2.0, self._delta2**2.0
        self._foci = (d1 + Dy, Dy, 0.0)
        self._ref = (
            Dy + d1 * numpy.cosh(self._u0) ** 2.0,
            Dy + d1 * numpy.sin(self._p0) ** 2.0,
            Dy * numpy.sin(self._q0) ** 2.0,
        )
        if not numpy.all(
            (self._foci[0] > self._ref[1]) & (self._ref[1] > Dy) & (Dy > self._ref[2])
        ):
            raise ValueError("p0 has to be between 0 and pi/2 and q0 less than pi/2")
        # F(lambda0) without the terms of the gauge F(mu0) = F(nu0) = 0
        self._F0 = 0.0
        self._F0 = first(self._line(0, numpy.atleast_1d(self._ref[0]))[0])
        # Corrections that remove the jumps in F and dF/dtau at the foci, from
        # F(lambda) and F(nu) by (a+b*x)*(1-x/L)^4 at distances x < L from the focus.
        # For small delta1, the slope of F(mu) is not well determined: the jumps in F
        # are then removed from F(mu) instead, by a linear function, such that its mean
        # slope is that between F(nu) and F(lambda), as is the part of the remaining
        # jump in the slope that is the same at both foci, by a polynomial that is zero
        # at both, with second derivatives that are zero there. Both vanish for
        # delta1 -> 0
        jumps = [
            [
                first(m - f)
                for m, f in zip(
                    self._at_focus(1, focus, side), self._at_focus(k, focus, -side)
                )
            ]
            for k, focus, side in ((0, self._foci[0], -1.0), (2, Dy, 1.0))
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

    def _at_focus(self, k, focus, side):
        """F_k and its first two derivatives at a focus, for coordinate k on one side
        of it; the derivatives are those of the polynomial through dF/dtau at nodes
        close to the focus: not all potentials have second derivatives"""
        width = 0.3 * (self._foci[0] - self._foci[1] if k == 1 else self._foci[1])
        node, value, deriv = _endpoint_weights(_NNODES)
        rows = numpy.ones((len(numpy.atleast_1d(self._u0)), 1))
        dF = self._line(k, focus + side * width * node * rows)[1]
        return (
            self._line(k, focus * rows, deriv=False)[0],
            (dF @ value)[:, None],
            side / width * (dF @ deriv)[:, None],
        )

    def __copy__(self):
        """A shallow copy; without this, wrappers are copied by setting them up again,
        which takes much longer"""
        out = object.__new__(type(self))
        out.__dict__.update(self.__dict__)
        return out

    def _select(self, indx):
        """The potential with the rows indx of its arrays of reference points"""
        out = copy.copy(self)
        out._ref = tuple(a[indx] for a in self._ref)
        out._F0, out._corr_mu = self._F0[indx], self._corr_mu[indx]
        out._curv_mu = tuple(c[indx] for c in self._curv_mu)
        out._line_mu = tuple(c[indx] for c in self._line_mu)
        out._corr = [
            (*c[:2], *(a[indx] if numpy.ndim(a) > 0 else a for a in c[2:]))
            for c in self._corr
        ]
        return out

    def _check_symmetry(self):
        """Check that the wrapped potential is static and has the symmetry"""
        R, z = numpy.array([0.7, 1.3]), numpy.array([0.4, 0.2])
        phi = numpy.array([0.4, 1.1])
        ref = _call(_evaluatePotentials, self._pot, R, z, phi)
        for zz, pp, t in (
            (-z, phi, 0.0),
            (z, -phi, 0.0),
            (z, numpy.pi - phi, 0.0),
            (z, phi, 1.3),
        ):
            if not numpy.allclose(
                _call(_evaluatePotentials, self._pot, R, zz, pp, t=t), ref, rtol=1e-8
            ):
                raise ValueError(
                    "TriaxialStaeckelWrapperPotential requires a static potential that "
                    "is symmetric about the planes x=0, y=0, and z=0"
                )
        return None

    def _line(self, k, tau, deriv=True):
        """F and dF/dtau from the wrapped potential on the line on which
        coordinate k varies, without the corrections; dF/dtau is None for
        deriv=False"""
        # the squares of (x,y,z) are linear in tau
        others = [self._ref[i] for i in range(3) if i != k]
        x, slope = [], []
        for i, e in enumerate(self._foci):
            e1, e2 = (self._foci[j] for j in range(3) if j != i)
            slope.append((others[0] - e) * (others[1] - e) / (e1 - e) / (e2 - e))
            x.append(numpy.sqrt(numpy.maximum(slope[i] * (tau - e), 0.0)))
        R, phi = numpy.hypot(x[0], x[1]), numpy.arctan2(x[1], x[0])
        Phi = _call(_evaluatePotentials, self._pot, R, x[2], phi)
        a, b = tau - others[0], tau - others[1]
        # (for k > 0, others[0] is lambda0)
        fac = self._F0 / (others[0] - others[1]) if k > 0 else 0.0
        F = a * b * Phi + b * fac
        if not deriv:
            return F, None
        # (coordinates that vary are not exactly zero, because of the division below)
        x = [
            numpy.where(sl == 0.0, xi, numpy.maximum(xi, _MINX))
            for xi, sl in zip(x, slope)
        ]
        R, phi = numpy.hypot(x[0], x[1]), numpy.arctan2(x[1], x[0])
        FR = _call(_evaluateRforces, self._pot, R, x[2], phi)
        Fphi = _call(_evaluatephitorques, self._pot, R, x[2], phi) / R
        Fz = _call(_evaluatezforces, self._pot, R, x[2], phi)
        c, s = x[0] / R, x[1] / R
        dPhi = -0.5 * sum(
            sl * force / numpy.maximum(xi, _MINX)
            for sl, force, xi in zip(
                slope, (c * FR - s * Fphi, s * FR + c * Fphi, Fz), x
            )
        )
        return F, (a + b) * Phi + a * b * dPhi + fac

    def _line_2ndderiv(self, k, tau):
        """d^2F/dtau^2 on the line of _line, without the corrections"""
        others = [self._ref[i] for i in range(3) if i != k]
        x2, slope, shift = [], [], 0.0
        for i, e in enumerate(self._foci):
            e1, e2 = (self._foci[j] for j in range(3) if j != i)
            slope.append((others[0] - e) * (others[1] - e) / (e1 - e) / (e2 - e))
            x2.append(slope[i] * (tau - e))
            # distance from a focus at which the coordinate that is zero there is large
            # enough for the divisions below
            sl = numpy.where(slope[i] == 0.0, 1.0, slope[i])
            low = (slope[i] != 0.0) & (x2[i] < 0.5 * _MINX2**2.0)
            shift = shift + numpy.where(low, (_MINX2**2.0 - x2[i]) / sl, 0.0)
        if numpy.any(shift != 0.0):
            # linear extrapolation from there
            near, far = (self._line_2ndderiv(k, tau + n * shift) for n in (1.0, 2.0))
            return 2.0 * near - far
        # (coordinates that do not vary can be zero, but do not contribute)
        x = [numpy.sqrt(numpy.maximum(xx, 0.0)) for xx in x2]
        div = [numpy.maximum(xi, 0.5 * _MINX2) for xi in x]
        R, phi = numpy.hypot(x[0], x[1]), numpy.arctan2(x[1], x[0])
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

    def _d2F(self, k, tau):
        """The second derivative of F_k"""
        out = self._line_2ndderiv(k, tau)
        if k == 1:
            d1 = self._foci[0] - self._foci[1]
            x = (tau - self._foci[1]) / d1
            L = numpy.minimum(d1, self._foci[1])
            for c, y in zip(self._curv_mu, (x, 1.0 - x)):
                y = numpy.minimum(y * d1 / L, 1.0)
                out = out + c * (1.0 - y) * (1.0 - 8.0 * y + 10.0 * y**2.0)
            return out - 60.0 * self._corr_mu / d1 * x * (1.0 - x) * (1.0 - 2.0 * x)
        focus, sign, L, a, b = self._corr[k // 2]
        x = sign * (tau - focus)
        y = numpy.maximum(1.0 - x / L, 0.0)
        return out + (12.0 / L * (a + b * x) - 8.0 * b * y) / L * y**2.0

    def _F(self, k, tau, deriv=True):
        """F_k and its derivative, which is None for deriv=False"""
        F, dF = self._line(k, tau, deriv=deriv)
        if k == 1:
            d1 = self._foci[0] - self._foci[1]
            x = (tau - self._foci[1]) / d1
            c0, c1 = self._curv_mu
            L = numpy.minimum(d1, self._foci[1])
            # x^2 (1-x)^3 / 2 has a second derivative of 1 at x=0
            x0, x1 = (numpy.minimum(y * d1 / L, 1.0) for y in (x, 1.0 - x))
            h = lambda x: x**2.0 * (1.0 - x) ** 3.0 / 2.0
            dh = lambda x: x * (1.0 - x) ** 2.0 * (2.0 - 5.0 * x) / 2.0
            F = F + L**2.0 * (c0 * h(x0) + c1 * h(x1))
            if deriv:
                dF = dF + L * (c0 * dh(x0) - c1 * dh(x1))
            y = x * (1.0 - x)
            F = F + self._corr_mu * d1 * y * (1.0 - 2.0 * x) * (1.0 + 3.0 * y)
            F = F + self._line_mu[0] * (1.0 - x) + self._line_mu[1] * x
            if deriv:
                dF = dF + self._corr_mu * (1.0 - 30.0 * y**2.0)
                dF = dF + (self._line_mu[1] - self._line_mu[0]) / d1
        else:
            focus, sign, L, a, b = self._corr[k // 2]
            x = sign * (tau - focus)
            y = numpy.maximum(1.0 - x / L, 0.0)
            F = F + (a + b * x) * y**4.0
            if deriv:
                dF = dF + sign * (b * y - 4.0 / L * (a + b * x)) * y**3.0
        return F, dF

    def _coords(self, R, z, phi):
        """(x,y,z) and (lambda,mu,nu)"""
        x = numpy.array([R * numpy.cos(phi), R * numpy.sin(phi), z])
        Dx, Dy, _ = self._foci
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

    def _apart(self, lam, mu, nu):
        """The coordinates, kept apart where two meet at a focus, by little compared
        to the distances between the foci, such that they stay in their ranges"""
        Dx, Dy, _ = self._foci
        eps = min(0.5 * _APART * Dx, _APARTFOCI * min(Dx - Dy, Dy))
        lam, nu = numpy.maximum(lam, Dx), numpy.clip(nu, 0.0, Dy)
        mu = numpy.clip(mu, Dy, Dx)
        dx = numpy.maximum(eps - (lam - mu) / 2.0, 0.0)
        dy = numpy.maximum(eps - (mu - nu) / 2.0, 0.0)
        return lam + dx, mu - dx + dy, nu - dy

    def _slope(self, k, tau, F):
        """[F_k(tau_k)-F_{k+1}(tau_{k+1})]/(tau_k-tau_{k+1}) for k = 0 or 1; for close
        coordinates the mean of dF/dtau between them, without the cancellation"""
        focus, diff = self._foci[k], tau[k] - tau[k + 1]
        out = (F[k] - F[k + 1]) / diff
        near = diff < _NEAR * self._foci[0]
        if numpy.any(near):
            mean = 0.0
            for i, end in ((k, tau[k]), (k + 1, tau[k + 1])):
                for node, weight in zip(*_GAUSS):
                    mean = (
                        mean
                        + weight
                        * numpy.fabs(end - focus)
                        * (self._F(i, focus + node * (end - focus))[1])
                    )
            out = numpy.where(near, mean / diff, out)
        return out

    def _potential_tau(self, lam, mu, nu):
        """The potential, without its amplitude, at (lambda,mu,nu)"""
        tau = self._apart(lam, mu, nu)
        F = [self._F(k, tau[k], deriv=False)[0] for k in range(3)]
        return (self._slope(0, tau, F) - self._slope(1, tau, F)) / (tau[0] - tau[2])

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        shape = numpy.broadcast(R, z, phi).shape
        R, z, phi = numpy.broadcast_arrays(*(numpy.atleast_1d(a) for a in (R, z, phi)))
        return numpy.reshape(self._potential_tau(*self._coords(R, z, phi)[1]), shape)[
            ()
        ]

    def _gradient(self, R, z, phi):
        """dPhi/dx, dPhi/dy, and dPhi/dz"""
        R, z, phi = numpy.broadcast_arrays(*(numpy.atleast_1d(a) for a in (R, z, phi)))
        x, tau = self._coords(R, z, phi)
        F, dF = zip(*(self._F(k, tau[k]) for k in range(3)))
        # Phi = (s0-s1)/(lambda-nu) for the slopes s0 and s1 between the coordinates
        s0, s1 = self._slope(0, tau, F), self._slope(1, tau, F)
        d0, d1, d2 = tau[0] - tau[1], tau[1] - tau[2], tau[0] - tau[2]
        Phi = (s0 - s1) / d2
        dPhi = (
            ((dF[0] - s0) / d0 - Phi) / d2,
            ((s0 - dF[1]) / d0 - (dF[1] - s1) / d1) / d2,
            (Phi - (s1 - dF[2]) / d1) / d2,
        )
        den = (d0 * d2, -d0 * d1, d1 * d2)
        out = numpy.zeros((3, *x[0].shape))
        for k in range(3):
            for i in range(3):
                # dtau_k/dx_i, from its product form
                e1, e2 = self._foci[i - 1], self._foci[i - 2]
                out[i] += dPhi[k] * 2.0 * x[i] * (tau[k] - e1) * (tau[k] - e2) / den[k]
        return out

    def _hessian(self, R, z, phi):
        """The gradient and the second derivatives in (x,y,z)"""
        R, z, phi = numpy.broadcast_arrays(*(numpy.atleast_1d(a) for a in (R, z, phi)))
        x, tau = self._coords(R, z, phi)
        F, dF = zip(*(self._F(k, tau[k]) for k in range(3)))
        # Half of the second derivatives, the divided differences F[tau_k,tau_k,tau_k]
        hF = [0.5 * self._d2F(k, tau[k]) for k in range(3)]
        # The potential is the divided difference F[lambda,mu,nu], and its derivatives
        # are those with repeated coordinates
        s0, s1 = self._slope(0, tau, F), self._slope(1, tau, F)
        d0, d1, d2 = tau[0] - tau[1], tau[1] - tau[2], tau[0] - tau[2]
        Phi = (s0 - s1) / d2
        llm, lmm = self._curvature(0, tau, dF, s0)
        mmn, mnn = self._curvature(1, tau, dF, s1)
        dPhi = ((llm - Phi) / d2, (lmm - mmn) / d2, (Phi - mnn) / d2)
        mixed = (((llm - lmm) / d0 - dPhi[1]) / d2, (dPhi[1] - (mmn - mnn) / d1) / d2)
        d2Phi = numpy.array(
            [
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
        )
        # dtau_k/dx_i, from its product form, and the derivatives of that
        den = (d0 * d2, -d0 * d1, d1 * d2)
        e = self._foci
        prod = [[(t - e[i - 1]) * (t - e[i - 2]) for i in range(3)] for t in tau]
        dtau = numpy.array(
            [[2.0 * x[i] * prod[k][i] / den[k] for i in range(3)] for k in range(3)]
        )
        grad = sum(dPhi[k] * dtau[k] for k in range(3))
        hess = numpy.einsum("kl...,ki...,lj...->ij...", d2Phi, dtau, dtau)
        for k in range(3):
            for i in range(3):
                hess[i, i] += dPhi[k] * 2.0 * prod[k][i] / den[k]
                for j in range(3):
                    dlog = -sum(
                        (dtau[k, j] - dtau[l, j]) / (tau[k] - tau[l])
                        for l in range(3)
                        if l != k
                    )
                    hess[i, j] += dPhi[k] * (
                        dtau[k, i] * dlog
                        + 2.0
                        * x[i]
                        * (2.0 * tau[k] - e[i - 1] - e[i - 2])
                        * dtau[k, j]
                        / den[k]
                    )
        return grad, hess

    def _curvature(self, k, tau, dF, slope):
        """The divided differences F[tau_k,tau_k,tau_{k+1}] and
        F[tau_k,tau_{k+1},tau_{k+1}]; for close coordinates weighted means of
        d^2F/dtau^2 between them, without the cancellation"""
        focus, diff = self._foci[k], tau[k] - tau[k + 1]
        out = [(dF[k] - slope) / diff, (slope - dF[k + 1]) / diff]
        near = diff < _NEAR * self._foci[0]
        if numpy.any(near):
            mean = [0.0, 0.0]
            for i, end in ((k, tau[k]), (k + 1, tau[k + 1])):
                for node, weight in zip(*_GAUSS):
                    at = focus + node * (end - focus)
                    d2F = weight * numpy.fabs(end - focus) * self._d2F(i, at)
                    mean[0] = mean[0] + d2F * (at - tau[k + 1])
                    mean[1] = mean[1] + d2F * (tau[k] - at)
            out = [numpy.where(near, m / diff**2.0, o) for m, o in zip(mean, out)]
        return out

    def _2ndderiv(self, component, R, z, phi):
        """The second derivatives in R, z, and phi"""
        shape = numpy.broadcast(R, z, phi).shape
        (dx, dy, _), h = self._hessian(R, z, phi)
        R, phi = numpy.atleast_1d(R), numpy.atleast_1d(phi)
        c, s = numpy.cos(phi), numpy.sin(phi)
        out = {
            "R2": lambda: c**2.0 * h[0, 0] + s**2.0 * h[1, 1] + 2.0 * c * s * h[0, 1],
            "z2": lambda: h[2, 2],
            "Rz": lambda: c * h[0, 2] + s * h[1, 2],
            "phi2": lambda: (
                R**2.0 * (s**2.0 * h[0, 0] + c**2.0 * h[1, 1] - 2.0 * c * s * h[0, 1])
                - R * (c * dx + s * dy)
            ),
            "Rphi": lambda: (
                R * (c * s * (h[1, 1] - h[0, 0]) + (c**2.0 - s**2.0) * h[0, 1])
                - s * dx
                + c * dy
            ),
            "phiz": lambda: R * (c * h[1, 2] - s * h[0, 2]),
        }[component]()
        return numpy.reshape(out, shape)[()]

    def _force(self, component, R, z, phi):
        """The force in R, phi (torque), or z"""
        shape = numpy.broadcast(R, z, phi).shape
        dx, dy, dz = self._gradient(R, z, phi)
        c, s = numpy.cos(phi), numpy.sin(phi)
        out = {
            "R": lambda: -c * dx - s * dy,
            "phi": lambda: R * (s * dx - c * dy),
            "z": lambda: -dz,
        }[component]()
        return numpy.reshape(out, shape)[()]

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        return self._force("R", R, z, phi)

    def _zforce(self, R, z, phi=0.0, t=0.0):
        return self._force("z", R, z, phi)

    def _phitorque(self, R, z, phi=0.0, t=0.0):
        return self._force("phi", R, z, phi)

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("R2", R, z, phi)

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("z2", R, z, phi)

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("Rz", R, z, phi)

    def _phi2deriv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("phi2", R, z, phi)

    def _Rphideriv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("Rphi", R, z, phi)

    def _phizderiv(self, R, z, phi=0.0, t=0.0):
        return self._2ndderiv("phiz", R, z, phi)

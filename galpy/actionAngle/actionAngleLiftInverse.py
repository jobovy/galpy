###############################################################################
# actionAngleLiftInverse.py: inverse action-angle transformation for a
#   general axisymmetric potential: the torus with given actions is the
#   solution K(theta_R, theta_z) = (R, z, p_R, p_z) of the invariance
#   equation X_H(K) = Omega . dK/dtheta (the flow of the potential moves
#   along the torus at constant frequencies), found by Newton's method on
#   the torus as a whole, started from the torus with the same actions of
#   the Staeckel approximation (actionAngleStaeckelInverse). In the frame of
#   the torus's tangent vectors and their symplectic conjugates, a Newton
#   step is two equations of the form Omega . du/dtheta = v, which are
#   diagonal in the Fourier modes of the angles, so that a step costs one evaluation of the
#   forces and of the second derivatives of the potential on the torus's
#   grid and a few FFTs; the actions are held fixed and the frequencies are
#   part of the solution. The torus is stored as a Fourier series in the
#   vertical angle and in a Kepler-like anomaly of the radial angle, in
#   which the series of an eccentric torus is short.
###############################################################################
import copy
import warnings
from math import gcd

import numpy
from numpy.polynomial import chebyshev

from ..backend import (
    as_numpy,
    asarray_on_device,
    at_least_float64,
    concretely_true,
    device_of,
    get_namespace,
    has_concrete_truth_value,
    lazy_cond,
    use,
)
from ..backend._namespaces import (
    host_copy,
    is_backend_array,
    requires_backend_grad,
    set_at,
    stop_gradient,
    under_jax_trace,
    under_trace,
)
from ..backend.linalg import generalized_eig
from ..backend.optimize import iterate_bracket, iterate_to_fixed_point
from ..potential import (
    evaluatePotentials,
    evaluateR2derivs,
    evaluateRforces,
    evaluateRzderivs,
    evaluatez2derivs,
    evaluatezforces,
    rl,
)
from ..potential.OblateStaeckelWrapperPotential import OblateStaeckelWrapperPotential
from ..potential.Potential import (
    _check_potential_list_and_deprecate,
    _pot_data_namespace,
    _pot_grad_namespace,
)
from ..util import conversion, galpyWarning
from .actionAngleInverse import actionAngleInverse
from .actionAngleStaeckel import _focal_length_of, estimateDeltaStaeckel
from .actionAngleStaeckelInverse import actionAngleStaeckelInverse

# the tables of a family that its evaluation needs
_FAMILY_TABLES = (
    "coeffs",
    "Om",
    "hessian",
    "terms",
    "Om_tied",
    "coeffs_tied",
    "Om_terms",
)


def _shear(g, tau, deriv=False, xp=numpy):
    """The shear g(tau) = g[0] sin(tau) + g[1] sin(2 tau) of the vertical
    angle, or its derivative"""
    if deriv:
        return g[0] * xp.cos(tau) + 2.0 * g[1] * xp.cos(2.0 * tau)
    return g[0] * xp.sin(tau) + g[1] * xp.sin(2.0 * tau)


def _window(x, deriv=False, xp=numpy):
    """A smooth step in |x|: zero at 0, exactly one from 1 on, and
    infinitely differentiable; with deriv also its derivative with respect
    to |x|"""
    x = xp.abs(x)
    # (exp(-1/x) underflows below 1e-3: the step is exactly 0 or 1 there)
    inner = (x > 1e-3) & (x < 1.0 - 1e-3)
    xi = xp.where(inner, x, 0.5)
    up, down = xp.exp(-1.0 / xi), xp.exp(-1.0 / (1.0 - xi))
    w = up / (up + down)
    out = xp.where(inner, w, xp.where(x > 0.5, xp.ones_like(x), xp.zeros_like(x)))
    if not deriv:
        return out
    dw = w * (1.0 - w) * (1.0 / xi**2 + 1.0 / (1.0 - xi) ** 2)
    return out, xp.where(inner, dw, 0.0)


def _resonances_of(modes):
    """The primitive modes (n_R, n_z) of the resonances of modes, and their
    pairs, as indices"""
    bases = sorted({(n // gcd(n, abs(m)), m // gcd(n, abs(m))) for n, m in modes})
    k = range(len(bases))
    return bases, [(b, c) for b in k for c in k[b + 1 :]]


class _TorusGrid:
    """The grid of a torus, uniform in (tau, zeta) with the angles
    theta_R = tau - e sin(tau) and theta_z = zeta + g(tau). The Kepler-like
    anomaly tau keeps the Fourier series of an eccentric torus short (e = 0
    is the angle itself). The shear g follows the curve in the angles on
    which the torus crosses z = 0: the vertical force changes abruptly
    there in a potential with a thin disk, and in zeta that happens at the
    same place for every tau, so that the radial series stays short (g = 0
    is the angle itself). Derivatives with respect to the angles, torus
    averages, the truncation to the modes that the torus holds, and the
    solve of Omega . du/dtheta = v; in the namespace xp (on the device dev)"""

    def __init__(self, nmodes, oversample, e=0.0, shear=(0.0, 0.0), xp=numpy, dev=None):
        self.xp, self.dev = xp, dev
        self.Mr, self.Mz = nmodes
        self.Nr, self.Nz = oversample[0] * self.Mr, oversample[1] * self.Mz
        self.e, self.shear = e, tuple(shear)
        tau, zeta = numpy.meshgrid(
            2.0 * numpy.pi * numpy.arange(self.Nr) / self.Nr,
            2.0 * numpy.pi * numpy.arange(self.Nz) / self.Nz,
            indexing="ij",
        )
        if xp is numpy:
            on = lambda a: a  # noqa: E731
        else:
            on = lambda a: a if is_backend_array(a) else asarray_on_device(xp, a, dev)  # noqa: E731
        # (e or the shear traced, under jax.jit: the parts of the grid that
        # depend on them in xp)
        trig = (xp, on(tau)) if is_backend_array(e) else (numpy, tau)
        tr = trig[1] - e * trig[0].sin(trig[1])
        c = 1.0 - e * trig[0].cos(trig[1])  # dtheta_R / dtau
        traced = any(is_backend_array(g) for g in self.shear)
        trig = (xp, on(tau), on(zeta)) if traced else (numpy, tau, zeta)
        tz = trig[2] + _shear(self.shear, trig[1], xp=trig[0])
        dg = _shear(self.shear, trig[1], deriv=True, xp=trig[0])  # dtheta_z / dtau
        # (on a backend: whether the radial modes depend on Omega)
        self._sheared = traced or any(self.shear)
        nr = numpy.fft.fftfreq(self.Nr, 1.0 / self.Nr)[:, None]
        nz = numpy.fft.fftfreq(self.Nz, 1.0 / self.Nz)[None, :]
        # the modes that the torus holds, and those of a correction: twice
        # as many, because a correction multiplies the frame
        keep = (numpy.fabs(nr) <= self.Mr) & (numpy.fabs(nz) <= self.Mz)
        ir = numpy.argsort(nr[:, 0])
        ir = ir[numpy.fabs(nr[ir, 0]) <= 2 * self.Mr]
        iz = numpy.flatnonzero(numpy.fabs(nz[0]) <= 2 * self.Mz)
        self._modes, self._nsolve = {} if xp is numpy else None, nr[ir, 0]
        # for the transforms of real functions, which hold half of the
        # vertical modes: the mode numbers of a derivative (that of the
        # highest mode of an even grid is zero) and the modes kept
        half = self.Nz // 2 + 1
        dr = numpy.where(2 * numpy.fabs(nr) == self.Nr, 0.0, 1j * nr)
        dz = numpy.where(2 * numpy.fabs(nz) == self.Nz, 0.0, 1j * nz)[:, :half]
        self._phases = self._facs = (None, None)
        # the kept modes' rows and columns, in the order of fftfreq
        kr = numpy.flatnonzero(numpy.fabs(nr[:, 0]) <= self.Mr)
        kz = numpy.flatnonzero(numpy.fabs(nz[0]) <= self.Mz)
        self.nr_kept, self.nz_kept = nr[kr, 0], nz[0, kz]
        # the outer quarter of the kept modes of each angle
        tr_ = numpy.flatnonzero(numpy.fabs(self.nr_kept) > 0.75 * self.Mr)
        tz_ = numpy.flatnonzero(numpy.fabs(self.nz_kept) > 0.75 * self.Mz)
        (
            self.tr,
            self.tz,
            self.c,
            self._dg,
            self.nr,
            self.nz,
            self.keep,
            self._ir,
            self._iz,
            self._kr,
            self._kz,
            self._U0,
            self._tail_r,
            self._tail_z,
            self._dr,
            self._dz,
        ) = (
            on(a)
            for a in (
                tr,
                tz,
                c,
                dg,
                nr,
                nz,
                keep[:, :half],
                ir,
                iz,
                kr,
                kz,
                numpy.zeros((self.Nr, self.Nz), dtype="complex"),
                tr_,
                tz_,
                dr,
                dz,
            )
        )

    def _radial_modes(self, Om):
        """In (tau, zeta) the equation Omega . du/dtheta = v is
        Omega_R du/dtau + (Omega_z c - Omega_R g') du/dzeta = c v: for the
        Fourier modes (n, m), i (Omega_R N + m Omega_z B) u = C v, with N
        the diagonal matrix of the n and B and C the banded matrices of the
        multiplications by b = c - (Omega_R / Omega_z) g' and by c. The
        generalized eigenvectors X of (N, B), N X = B X diag(lam) with
        X^T B X = 1, diagonalize it for every m: they are the modes of the
        radial angle itself, with mode numbers lam (b is the rate of zeta
        along the flow over Omega_z, which is positive when the shear
        follows the torus; for the frequencies of an iterate far from a
        torus it may not be, and the eigenvectors are then those of the
        general problem) -> lam, X, and X^-1 B^-1"""
        xp = self.xp
        if xp is numpy:
            ratio = Om[0] / Om[1] if any(self.shear) else 0.0
            if ratio not in self._modes:
                nsolve = len(self._ir)
                band = [
                    1.0,
                    -0.5 * (self.e + ratio * self.shear[0]),
                    -ratio * self.shear[1],
                ]
                B = sum(
                    b
                    * (numpy.eye(nsolve, k=k) + numpy.eye(nsolve, k=-k))
                    / (1 + (k == 0))
                    for k, b in enumerate(band)
                )
                N = numpy.diag(self.nr[self._ir, 0])
                self._modes = {ratio: generalized_eig(N, B)}
            return self._modes[ratio]
        # (on a backend: without a shear once, with one for each Omega,
        # which carries the derivative, once for the solves that share it)
        key = Om if self._sheared else None
        if self._modes is None or self._modes[0] is not key:
            ratio = Om[0] / Om[1] if self._sheared else 0.0
            nsolve = len(self._nsolve)
            band = [
                1.0,
                -0.5 * (self.e + ratio * self.shear[0]),
                -ratio * self.shear[1],
            ]
            on = (
                (lambda a: asarray_on_device(xp, a, self.dev))
                if any(is_backend_array(b) for b in band)
                else (lambda a: a)
            )
            B = sum(
                b
                * on(
                    (numpy.eye(nsolve, k=k) + numpy.eye(nsolve, k=-k)) / (1 + (k == 0))
                )
                for k, b in enumerate(band)
            )
            modes = generalized_eig(on(numpy.diag(self._nsolve)), B)
            self._modes = (
                key,
                tuple(
                    t
                    if is_backend_array(t)
                    # (torch multiplies a matrix by a complex one of its own dtype
                    # only)
                    else asarray_on_device(
                        xp, t if i == 0 else t.astype("complex"), self.dev
                    )
                    for i, t in enumerate(modes)
                ),
            )
        return self._modes[1]

    def d(self, f):
        """(df/dtheta_R, df/dtheta_z)"""
        xp = self.xp
        F = xp.fft.rfft2(f)
        dz = xp.fft.irfft2(self._dz * F, s=f.shape[-2:])
        dr = xp.fft.irfft2(self._dr * F, s=f.shape[-2:])
        return (dr - self._dg * dz) / self.c, dz

    def mean(self, f):
        """The average of f[..., Nr, Nz] over the torus, uniform in the angles"""
        return self.xp.mean(f * self.c, axis=(-2, -1))

    def trunc(self, f):
        """f with only the modes that the torus holds"""
        xp = self.xp
        return xp.fft.irfft2(xp.where(self.keep, xp.fft.rfft2(f), 0.0), s=f.shape[-2:])

    def without(self, f, modes):
        """f[..., Nr, Nz] without the Fourier modes (n_R, n_z) of the angles
        in modes and their conjugates"""
        modes = tuple(modes)
        if self.xp is numpy:
            if modes and self._phases[0] != modes:
                # (the same modes are taken out many times in a row)
                self._phases = (
                    modes,
                    [numpy.exp(1j * (n * self.tr + m * self.tz)) for n, m in modes],
                )
            for ph in self._phases[1] if modes else ():
                f = f - 2.0 * (self.mean(f * numpy.conj(ph))[..., None, None] * ph).real
            return f
        return f - self.series(self.project(f, modes), modes) if modes else f

    def _factors(self, modes):
        """The factors [modes, Nr] and [modes, Nz] of the Fourier modes of
        the angles: exp(i [n theta_R + m theta_z]) is a function of tau times
        exp(i m zeta)"""
        xp, modes = self.xp, tuple(modes)
        if self._facs[0] != modes:
            nm = numpy.array(modes, dtype="float")
            if xp is not numpy:
                nm = asarray_on_device(xp, nm, self.dev)
            er = xp.exp(1j * (nm[:, :1] * self.tr[:, 0] + nm[:, 1:] * self.tz[:, 0]))
            ez = xp.exp(1j * nm[:, 1:] * (self.tz[0] - self.tz[0, 0]))
            # (those computed in a trace are not valid after it)
            self._facs = (None if under_trace(er, ez) else modes, er, ez)
        return self._facs[1:]

    def project(self, f, modes):
        """The Fourier coefficients [..., modes] of the real f[..., Nr, Nz]
        in the angles"""
        xp = self.xp
        er, ez = self._factors(modes)
        A = _cast(xp, f * self.c, ez.dtype) @ xp.conj(ez).T
        return xp.sum(A * xp.conj(er).T, axis=-2) / (self.Nr * self.Nz)

    def series(self, F, modes):
        """The real function with the Fourier coefficients F [..., modes] in
        the angles (and their conjugates at the opposite modes)"""
        er, ez = self._factors(modes)
        return 2.0 * self.xp.real((F[..., None, :] * er.T) @ ez)

    def _solve_modes(self, f):
        """The Fourier transform of f at the modes of a correction"""
        xp = self.xp
        return xp.take(xp.take(xp.fft.fft2(f), self._ir, axis=-2), self._iz, axis=-1)

    def _mode_signs(self, lam, modes):
        """Whether the modes of a correction are those in modes, as
        [n, m, modes]: 1, -1 for their conjugates, else 0"""
        xp = self.xp
        a, b = numpy.array(modes, dtype="float").reshape((-1, 2)).T
        if xp is not numpy:
            a, b = (asarray_on_device(xp, t, self.dev) for t in (a, b))
        n = xp.round(xp.real(stop_gradient(lam)))[:, None, None]
        m = xp.take(self.nz, self._iz, axis=1)[0][None, :, None]
        plus, minus = (n == a) & (m == b), (n == -a) & (m == -b)
        return xp.where(plus, 1.0, xp.where(minus, -1.0, 0.0))

    def solve(self, v, Om, cut, drop=(), band=None, tied=None, pinned=(), restore=None):
        """u with Omega . du/dtheta = v - <v> and <u> = 0; modes of the
        angles whose divisor is below cut |Omega| and the modes in drop are
        left out. With band, no mode is left out for its divisor d: a mode
        with |d| < band |Omega| instead obeys the equation with the weight
        w = _window(d / band / |Omega|) and, with the weight 1 - w, is tied
        to the value that leaves u + tied without it (tied=None: to zero),
        w (i d u - v) + (1 - w) |Omega| (u + tied) = 0; the modes outside
        the band obey the equation itself; the modes (n_R, n_z) in pinned
        (n_R the nearest integer to the mode number of the radial angle)
        are tied fully, whatever their divisor. With restore = (modes, k, s),
        each of these modes (n_R, n_z), which is k times the primitive mode
        of its resonance, is instead divided by i k |Omega| and multiplied
        by s: by its divisor without the distance of the resonance
        n . Omega / |Omega| / k, which then enters as 1 / s"""
        xp = self.xp
        W = self._solve_modes(self.c * self.without(v - self.mean(v), drop))
        lam, X, Xinv = self._radial_modes(Om)
        div = Om[0] * lam[:, None] + Om[1] * xp.take(self.nz, self._iz, axis=1)
        size = xp.hypot(Om[0], Om[1])
        if band is None:
            ok = xp.abs(div) > cut * size
            a = xp.where(ok, (Xinv @ W) / xp.where(ok, 1j * div, 1.0), 0.0)
            if restore is not None:
                signs = self._mode_signs(lam, restore[0])
                there = xp.any(signs != 0.0, axis=-1)
                k = xp.where(there, xp.sum(xp.abs(signs) * restore[1], axis=-1), 1.0)
                fac = xp.sum(signs * restore[2], axis=-1)
                a = xp.where(there, fac * (Xinv @ W) / (1j * k * size), a)
        else:
            w = _window(div / band / size, xp=xp)
            if pinned:
                there = xp.any(self._mode_signs(lam, pinned) != 0.0, axis=-1)
                w = xp.where(there, 0.0, w)
            a = w * (Xinv @ W)
            if tied is not None:
                a = a - (1.0 - w) * size * xp.linalg.solve(
                    X, self._solve_modes(tied - self.mean(tied))
                )
            a = a / (w * 1j * div + (1.0 - w) * size)
        U = set_at(xp, self._U0, (self._ir[:, None], self._iz[None, :]), X @ a)
        u = xp.real(xp.fft.ifft2(U))
        return self.without(u - self.mean(u), drop)

    def coefficients(self, f):
        """The Fourier coefficients in (tau, zeta) of the kept modes of f[..., Nr, Nz], as
        [..., 2 Mr + 1, 2 Mz + 1] in the order of fftfreq"""
        xp = self.xp
        F = xp.fft.fft2(f) / (self.Nr * self.Nz)
        return (
            xp.take(xp.take(F, self._kr, axis=-2), self._kz, axis=-1),
            self.nr_kept,
            self.nz_kept,
        )

    def tails(self, K):
        """The largest amplitude among the outer quarter of the radial and
        of the vertical modes that the torus K holds, relative to the
        largest amplitude of all"""
        xp = self.xp
        F = xp.max(xp.abs(self.coefficients(K)[0]), axis=0)
        return (
            xp.max(xp.take(F, self._tail_r, axis=0)) / xp.max(F),
            xp.max(xp.take(F, self._tail_z, axis=1)) / xp.max(F),
        )

    def resample(self, K, grid):
        """The torus K on another grid with the same anomaly and shear"""
        xp = self.xp
        F, nr, nz = self.coefficients(K)
        shape = tuple(K.shape[:-2]) + (grid.Nr, grid.Nz)
        on = lambda a: a if xp is numpy else asarray_on_device(xp, a, self.dev)  # noqa: E731
        F2 = set_at(
            xp,
            numpy.zeros(shape, dtype="complex")
            if xp is numpy
            else xp.zeros(shape, dtype=xp.complex128, device=self.dev),
            (
                Ellipsis,
                on(nr.astype("int") % grid.Nr)[:, None],
                on(nz.astype("int") % grid.Nz)[None, :],
            ),
            F,
        )
        return xp.real(xp.fft.ifft2(F2)) * grid.Nr * grid.Nz


def _concat(xp):
    """xp's concatenate (numpy's for numpy < 2)"""
    return getattr(xp, "concat", None) or xp.concatenate


def _as64(xp, a, dev):
    """a in xp in double precision: Python floats through NumPy, because
    torch rounds them to its default precision"""
    return at_least_float64(
        asarray_on_device(xp, a if is_backend_array(a) else numpy.asarray(a), dev)
    )


def _cast(xp, a, dtype):
    """a as dtype for a matrix product (NumPy needs no cast)"""
    return a if xp is numpy else xp.astype(a, dtype)


def _anomaly(e, th, xp=numpy):
    """The anomaly tau at the radial angles th = tau - e sin(tau) (Kepler's
    equation; on a backend, the last Newton step gives dtau/dth)"""
    if xp is numpy:
        tau = th + e * numpy.sin(th)
        for _ in range(50):
            tau -= (tau - e * numpy.sin(tau) - th) / (1.0 - e * numpy.cos(tau))
        return tau
    sth = stop_gradient(th)
    tau = iterate_bracket(
        lambda t: t - (t - e * xp.sin(t) - sth) / (1.0 - e * xp.cos(t)),
        sth + e * xp.sin(sth),
        49,
    )
    return tau - (tau - e * xp.sin(tau) - th) / (1.0 - e * xp.cos(tau))


def _fourier_sum(F, er, ez):
    """sum_ij F[c, i, j] er[t, i] ez[t, j] as [c, t]: the series of one
    torus at the points t, a matrix product for the radial factors and
    then a sum over the vertical ones"""
    part = (er @ F.transpose((1, 0, 2)).reshape((F.shape[1], -1))).reshape(
        (len(er), F.shape[0], F.shape[2])
    )
    return numpy.einsum("tcj,tj->ct", part, ez)


def _no_grad(x):
    """x without derivative: a host float, or under a trace the stopped
    tracer"""
    x = stop_gradient(x)
    return x if under_trace(x) else float(as_numpy(x))


def _floor(err, floor, xp):
    """The smaller of two errors (elementwise under a trace)"""
    if under_trace(err, floor):
        return xp.where(err < floor, err, floor)
    return min(err, floor)


def _island(n, h, Om, T, xp=numpy):
    """The divisor |n . Omega| of the resonance n = (n_R, n_z) in units of
    the half-width of its island, 2 sqrt(2 |h| |n^T T n|), with h the
    Fourier coefficient of the Hamiltonian that drives it and T the
    derivative of the frequencies (Omega_R, Omega_z) with respect to the
    actions"""
    nv = numpy.array(n, dtype="float")
    if xp is not numpy:
        nv = asarray_on_device(xp, nv, device_of(Om))
    with numpy.errstate(divide="ignore"):
        return xp.abs(nv @ Om) / (2.0 * xp.sqrt(2.0 * xp.abs(h) * xp.abs(nv @ T @ nv)))


def _symp(a, b):
    """a^T J b for phase-space vectors a, b = (q, p) on the grid"""
    return a[0] * b[2] + a[1] * b[3] - a[2] * b[0] - a[3] * b[1]


class _LiftedTorus:
    """One torus of an axisymmetric potential at fixed L_z: the Newton
    iteration on the invariance equation and the lifted torus's Fourier
    series"""

    def __init__(self, pot, Lz, grid):
        self.pot, self.Lz, self.G = pot, Lz, grid
        self.xp = grid.xp
        # the flow and the tangent vectors of the last torus: an iteration
        # asks for those of each iterate more than once
        self._last = {}

    def _memo(self, name, K, func):
        if self._last.get(name, (None,))[0] is not K:
            self._last[name] = (K, func(K))
        return self._last[name][1]

    def _pot(self, func, K):
        xp = self.xp
        return xp.reshape(
            xp.asarray(
                func(
                    self.pot,
                    xp.reshape(K[0], (-1,)),
                    xp.reshape(K[1], (-1,)),
                    use_physical=False,
                )
            ),
            K[0].shape,
        )

    def flow(self, K):
        """X_H(K) = (p_R, p_z, F_R + L_z^2 / R^3, F_z)"""
        return self._memo(
            "flow",
            K,
            lambda K: self.xp.stack(
                [
                    K[2],
                    K[3],
                    self._pot(evaluateRforces, K) + self.Lz**2 / K[0] ** 3,
                    self._pot(evaluatezforces, K),
                ]
            ),
        )

    def tangent(self, K):
        """dK/dtheta as [4, 2, Nr, Nz]"""
        xp = self.xp
        return self._memo(
            "tangent",
            K,
            lambda K: xp.stack([xp.stack(self.G.d(K[c])) for c in range(4)]),
        )

    def actions(self, K):
        """(J_R, J_z) = <p . dq/dtheta>"""
        xp = self.xp
        D = self.tangent(K)
        return xp.stack(
            [self.G.mean(K[2] * D[0, i] + K[3] * D[1, i]) for i in range(2)]
        )

    def frequencies(self, K):
        """The frequencies that minimize the invariance error of K"""
        xp = self.xp
        D, X = self.tangent(K), self.flow(K)
        A = xp.einsum("ciab,cjab,ab->ij", D, D, self.G.c)
        return xp.linalg.solve(A, xp.einsum("ciab,cab,ab->i", D, X, self.G.c))

    def frame(self, D):
        """The conjugate normal vectors N = -J M D (D^T M D)^-1 of the
        tangent vectors D, with (D^T M D)^-1, J M D, and the diagonal of M.
        The metric M weighs positions and momenta by the inverse of the
        mean squares of their tangent vectors, so that the frame does not
        depend on the units of length and velocity (with M = 1 the frame
        degenerates for tori much smaller or larger than the unit of
        length)"""
        xp, G = self.xp, self.G
        wq = 1.0 / G.mean(xp.sum(D[:2] ** 2, axis=(0, 1)))
        wp = 1.0 / G.mean(xp.sum(D[2:] ** 2, axis=(0, 1)))
        w = xp.stack([wq, wq, wp, wp])[:, None, None, None]
        MD = w * D
        gram = xp.einsum("ci...,cj...->ij...", D, MD)
        ginv = xp.stack(
            [
                xp.stack([gram[1, 1], -gram[0, 1]]),
                xp.stack([-gram[1, 0], gram[0, 0]]),
            ]
        ) / (gram[0, 0] * gram[1, 1] - gram[0, 1] * gram[1, 0])
        JD = xp.stack([MD[2], MD[3], -MD[0], -MD[1]])
        return -xp.einsum("ci...,ij...->cj...", JD, ginv), ginv, JD, w

    def error(self, K, Om, drop=()):
        """rms of the kept modes of X_H(K) - Omega . dK/dtheta, relative to
        the rms flow; the terms in drop, which the iteration leaves in
        place, do not count"""
        xp = self.xp
        D, X = self.tangent(K), self.flow(K)
        E = X - Om[0] * D[:, 0] - Om[1] * D[:, 1]
        if drop:
            # they are modes of the error's components in the torus's frame
            N = self.frame(D)[0]
            for F, sign in ((D, -1.0), (N, 1.0)):
                other = N if F is D else D
                comp = sign * xp.stack([_symp(other[:, i], E) for i in range(2)])
                E = E - xp.einsum(
                    "ci...,i...->c...", F, comp - self.G.without(comp, drop)
                )
        E = self.G.trunc(E)
        return xp.sqrt(
            self.G.mean(xp.sum(E**2, axis=0)) / self.G.mean(xp.sum(X**2, axis=0))
        )

    def terms(self, K, modes):
        """The Fourier coefficients h_n of the Hamiltonian on the torus K
        for the modes n = (n_R, n_z) of the angles in modes (they vanish on
        an invariant torus)"""
        xp = self.xp
        H = 0.5 * (K[2] ** 2 + K[3] ** 2 + self.Lz**2 / K[0] ** 2) + self._pot(
            evaluatePotentials, K
        )
        H = H - self.G.mean(H)
        if xp is not numpy and modes:
            return self.G.project(H, modes)
        hs = [
            self.G.mean(H * xp.exp(-1j * (n * self.G.tr + m * self.G.tz)))
            for n, m in modes
        ]
        if xp is numpy:
            return numpy.array(hs)
        return asarray_on_device(xp, numpy.zeros(0, dtype=complex), device_of(K))

    def resonances(self, K, Om, Tm, nmax=12):
        """The resonances n = (n_R, n_z) up to order nmax that are active
        at the torus K: those with |n . Omega| below the half-width of the
        resonance's island, 2 sqrt(2 |h_n| |n^T <T> n|), with h_n the
        Fourier coefficient of the Hamiltonian on K (the term that drives
        the resonance) and <T> = Tm the derivative of the frequencies with
        respect to the actions"""
        xp = self.xp

        def host(x):
            # (the active resonances are a choice of the terms left out)
            return x if xp is numpy else as_numpy(stop_gradient(x))

        Om, Tm = host(Om), host(Tm)
        # tori are symmetric in z: only even n_z occur
        modes = [
            (n, m)
            for n in range(nmax + 1)
            for m in range(-nmax + nmax % 2, nmax + 1, 2)
            if (n > 0 or m > 0)
            and numpy.fabs(n * Om[0] + m * Om[1]) < 0.2 * numpy.hypot(*Om)
        ]
        return [
            n
            for n, h in zip(modes, host(self.terms(K, modes)))
            if _island(n, h, Om, Tm) < 1.0
        ]

    def torsion(self, K, Om):
        """The tangent vectors D, the conjugate normal vectors N, and the
        torsion T = N^T Hess(H) N + N^T J (Omega . dN/dtheta) of the torus
        K, whose average is the derivative of the frequencies with respect
        to the actions"""
        xp, G = self.xp, self.G
        D = self.tangent(K)
        N, ginv, JD, w = self.frame(D)
        # Omega . dN/dtheta from the derivatives of D, which the grid
        # resolves (N itself is not a trigonometric polynomial)
        dD = xp.stack(
            [xp.stack([xp.stack(G.d(D[c, i])) for i in range(2)]) for c in range(4)]
        )
        dOD = Om[0] * dD[:, :, 0] + Om[1] * dD[:, :, 1]
        dgram = xp.einsum("ci...,cj...->ij...", dOD, w * D)
        dginv = -xp.einsum(
            "ij...,jk...,kl...->il...", ginv, dgram + xp.swapaxes(dgram, 0, 1), ginv
        )
        MdOD = w * dOD
        JdD = xp.stack([MdOD[2], MdOD[3], -MdOD[0], -MdOD[1]])
        dON = -xp.einsum("ci...,ij...->cj...", JdD, ginv) - xp.einsum(
            "ci...,ij...->cj...", JD, dginv
        )
        HRR = self._pot(evaluateR2derivs, K) + 3.0 * self.Lz**2 / K[0] ** 4
        HRz = self._pot(evaluateRzderivs, K)
        Hzz = self._pot(evaluatez2derivs, K)
        HN = xp.stack([HRR * N[0] + HRz * N[1], HRz * N[0] + Hzz * N[1], N[2], N[3]])
        T = xp.stack(
            [
                xp.stack(
                    [
                        xp.sum(N[:, i] * HN[:, j], axis=0) + _symp(N[:, i], dON[:, j])
                        for j in range(2)
                    ]
                )
                for i in range(2)
            ]
        )
        return D, N, T

    def step(
        self,
        K,
        Om,
        J,
        cut,
        drop=(),
        detect=False,
        band=None,
        ref=None,
        pinned=(),
        lagrangian=False,
    ):
        """One Newton step at the actions J -> the corrections of K and of
        the frequencies, and the terms left out: those in drop and, with
        detect, the resonances that are active at K. With band, the modes
        with a divisor within the band are tied to those of the torus ref
        (see _TorusGrid.solve). With lagrangian, the modes in drop of the
        displacement along the normals, which the invariance equation
        leaves free, are those that take these modes out of
        omega(dK/dtheta_R, dK/dtheta_z): the torus is then Lagrangian in
        the terms left out as well"""
        xp, G = self.xp, self.G
        D, N, T = self.torsion(K, Om)
        E = self.flow(K) - Om[0] * D[:, 0] - Om[1] * D[:, 1]
        ED = -xp.stack([_symp(N[:, i], E) for i in range(2)])
        EN = xp.stack([_symp(D[:, i], E) for i in range(2)])
        if detect:
            drop = sorted(set(drop) | set(self.resonances(K, Om, G.mean(T))))
        # the normal part moves the torus: its mean is the change of the
        # actions; the tangential part moves the points along it
        tied = [[None, None], [None, None]]
        if band is not None:
            # the torus relative to ref, in the torus's frame
            tied = [
                [_symp(D[:, i], K - ref) for i in range(2)],
                [-_symp(N[:, i], K - ref) for i in range(2)],
            ]
        eta = xp.stack(
            [G.solve(EN[i], Om, cut, drop, band, tied[0][i], pinned) for i in range(2)]
        )
        if lagrangian and drop:
            # eta = (-d psi / d theta_z, d psi / d theta_R) changes
            # omega(D_R, D_z) by the Laplacian of psi
            n, m = numpy.array(drop, dtype="float").T
            if xp is not numpy:
                n, m = (asarray_on_device(xp, t, G.dev) for t in (n, m))
            psi = -G.project(_symp(D[:, 0], D[:, 1]), drop) / (n * n + m * m)
            eta = eta + G.series(xp.stack([-1j * m * psi, 1j * n * psi]), drop)
        eta = eta + (J - self.actions(K))[:, None, None]
        rhs = xp.einsum("ij...,j...->i...", T, eta) + ED
        dOm = G.mean(rhs)
        xi = xp.stack(
            [G.solve(rhs[i], Om, cut, drop, band, tied[1][i], pinned) for i in range(2)]
        )
        dK = xp.einsum("ci...,i...->c...", D, xi) + xp.einsum(
            "ci...,i...->c...", N, eta
        )
        return dK, dOm, drop

    def lift(self, K0, J, tol, maxiter, cut, drop=(), detect=False):
        """Newton's iteration from the torus K0 at the actions J -> K, the
        frequencies, the invariance errors of the iterates, and the terms
        left out. A step that does not lower the error by a tenth is
        halved, down to a quarter. The iteration stops when the error is
        below tol, when no step lowers it, or after maxiter steps. The
        terms in drop and, with detect, those of the resonances that become
        active are left out of the steps and of the error"""
        if self.xp is not numpy:
            return self._lift_backend(K0, J, tol, maxiter, cut, drop, detect)
        K = self.G.trunc(K0)
        Om = self.frequencies(K)
        out = tuple(drop)
        errs = [self.error(K, Om, out)]
        for _ in range(maxiter):
            if errs[-1] < tol:
                break
            dK, dOm, new = self.step(K, Om, J, cut, out, detect)
            if tuple(new) != out:
                out = tuple(new)
                errs[-1] = self.error(K, Om, out)
            for alpha in (1.0, 0.5, 0.25):
                Kn, Omn = self.G.trunc(K + alpha * dK), Om + alpha * dOm
                with numpy.errstate(all="ignore"):
                    # (a step that leaves the potential's domain gives nan)
                    en = self.error(Kn, Omn, out)
                if en < 0.9 * errs[-1]:
                    break
            else:
                break
            K, Om = Kn, Omn
            errs.append(en)
        return K, Om, numpy.array(errs), list(out)

    def _lift_backend(self, K0, J, tol, maxiter, cut, drop, detect):
        """lift in jax/torch: the iteration on derivative-free iterates (a
        while_loop under a jax trace), then one Newton step with no value,
        which gives the torus's derivatives in the potential's parameters
        and in the actions (Newton's map is stationary at its solution).
        Under a trace the errors are padded with NaN to maxiter + 1; the
        resonant terms left out (with detect) are chosen on concrete iterates"""
        xp, G = self.xp, self.G
        out = tuple(drop)
        sJ = stop_gradient(J)
        K = G.trunc(stop_gradient(K0))
        Om = stop_gradient(self.frequencies(K))
        n = 16 * G.Nr * G.Nz
        steps = asarray_on_device(xp, numpy.arange(maxiter + 1.0), device_of(K))

        # the state: K with its flow and tangent vectors, Omega, the error,
        # whether done, the number of steps, and the errors of the iterates
        def pack(Ks, Om, e, done, it, errs):
            return _concat(xp)([Ks, Om, xp.stack([e, done, it]), errs])

        def with_vectors(K):
            return _concat(xp)(
                [xp.reshape(t, (-1,)) for t in (K, self.flow(K), self.tangent(K))]
            )

        def unpack(s):
            g = xp.reshape(s[:n], (16, G.Nr, G.Nz))
            K, X, D = g[:4], g[4:8], xp.reshape(g[8:], (4, 2, G.Nr, G.Nz))
            self._last = {"flow": (K, X), "tangent": (K, D)}
            return K

        def step(s):
            nonlocal out
            K, Om, e = unpack(s), s[n : n + 2], s[n + 2]
            it, errs = s[n + 4], s[n + 5 :]
            dK, dOm, new = self.step(K, Om, sJ, cut, out, detect)
            if tuple(new) != out:
                out = tuple(new)
                e = self.error(K, Om, out)
                errs = xp.where(steps == it, e, errs)

            def trial(alphas):
                # the first of the shortened steps that lowers the error by
                # a tenth (else the last)
                Kn, Omn = G.trunc(K + alphas[0] * dK), Om + alphas[0] * dOm
                en = self.error(Kn, Omn, out)
                Ks = with_vectors(Kn)
                if len(alphas) == 1:
                    return Ks, Omn, en
                return lazy_cond(
                    xp, en < 0.9 * e, lambda: (Ks, Omn, en), lambda: trial(alphas[1:])
                )

            Ks, Omn, en = trial((1.0, 0.5, 0.25))
            # no step that lowers the error (or that stays in the potential's
            # domain) ends the iteration at the last iterate
            ok = en < 0.9 * e
            return stop_gradient(
                xp.where(
                    ok,
                    pack(
                        Ks,
                        Omn,
                        en,
                        xp.astype(en < tol, en.dtype),
                        it + 1.0,
                        xp.where(steps == it + 1.0, en, errs),
                    ),
                    pack(s[:n], Om, e, xp.ones_like(e), it, errs),
                )
            )

        e0 = stop_gradient(self.error(K, Om, out))
        s = iterate_to_fixed_point(
            step,
            pack(
                stop_gradient(with_vectors(K)),
                Om,
                e0,
                xp.astype(e0 < tol, e0.dtype),
                0.0 * e0,
                xp.where(steps == 0.0, e0, xp.nan),
            ),
            maxiter,
            done=lambda s: s[n + 3] > 0.5,
            done_first=True,
        )
        K, Om, errs = unpack(s), s[n : n + 2], s[n + 5 :]
        # (the flow again, with its derivative in the potential's parameters)
        self._last.pop("flow")
        if has_concrete_truth_value(s[n + 4]):
            errs = errs[: int(as_numpy(s[n + 4])) + 1]
        dK, dOm, _ = self.step(K, Om, J, cut, out)
        return (
            K + G.trunc(dK - stop_gradient(dK)),
            Om + (dOm - stop_gradient(dOm)),
            errs,
            list(out),
        )

    def lift_tied(self, K0, ref, J, tol, maxiter, band, pinned=(), depth=8):
        """The iteration of lift from K0 with the modes whose divisor lies
        within band |Omega| of zero, and the modes in pinned, tied to those of
        the torus ref (see _TorusGrid.solve) -> K, the frequencies, the invariance errors of
        the iterates, and the sizes of the steps (rms over the torus
        relative to the rms of ref; on a backend only the last one). Near a
        resonance the invariance error does not go to zero, and the
        iteration is that of a fixed point, accelerated with the last depth
        steps while these shrink slowly (Anderson, 1965); it stops when a
        step is smaller than tol or after maxiter steps, and, when a step is
        as large as the torus itself or not finite (the iteration diverges),
        at the iterate with the smallest step"""
        G = self.G
        if self.xp is not numpy:
            ref = G.trunc(stop_gradient(ref))
            K, Om, errs, size = self._fixed_point_backend(
                lambda K, Om, J: self.step(
                    K, Om, J, 0.0, band=band, ref=ref, pinned=pinned
                ),
                K0,
                stop_gradient(self.frequencies(G.trunc(stop_gradient(K0)))),
                J,
                tol,
                maxiter,
                depth,
                ref=ref,
            )
            return K, Om, errs, size[None]
        K, ref = G.trunc(K0), G.trunc(ref)
        Om = self.frequencies(K)
        scale = numpy.sqrt(G.mean((ref**2).sum(axis=0)))
        errs, steps, xs, fs = [self.error(K, Om)], [], [], []
        best = (numpy.inf, K, Om)
        for _ in range(maxiter):
            dK, dOm, _ = self.step(K, Om, J, 0.0, band=band, ref=ref, pinned=pinned)
            dK = G.trunc(dK)
            steps.append(numpy.sqrt(G.mean((dK**2).sum(axis=0))) / scale)
            if steps[-1] < best[0]:
                best = (steps[-1], K, Om)
            if not steps[-1] < 1.0:
                K, Om = best[1:]
                errs.append(self.error(K, Om))
                break
            if len(steps) > 1 and steps[-1] < 0.1 * steps[-2]:
                # (steps that shrink this fast are Newton's own)
                xs, fs = [], []
            xs.append(numpy.concatenate([K.ravel(), Om]))
            fs.append(numpy.concatenate([dK.ravel(), dOm]))
            del xs[: -depth - 1], fs[: -depth - 1]
            x = xs[-1] + fs[-1]
            if len(xs) > 1:
                # the combination of the last steps with the smallest step
                dX, dF = numpy.diff(xs, axis=0).T, numpy.diff(fs, axis=0).T
                x -= (dX + dF) @ numpy.linalg.lstsq(dF, fs[-1], rcond=1e-10)[0]
            K, Om = x[:-2].reshape(K.shape), x[-2:]
            errs.append(self.error(K, Om))
            if not steps[-1] > tol:
                break
        return K, Om, numpy.array(errs), numpy.array(steps)

    def lift_without(self, K, Om, J, tol, maxiter, cut, drop, depth=5):
        """The iteration of lift from the torus K with the frequencies Om
        (that of lift_tied) to the torus that satisfies the invariance
        equation apart from the terms in drop and that is Lagrangian (see
        step): the torus on which the Hamiltonian is a function of the
        resonant angles of these terms alone. Full steps, accelerated with
        the last depth steps (Anderson, 1965) -> K, the frequencies, the
        invariance errors without the terms of the iterates, and the size
        of the smallest step (rms over the torus relative to the rms of K),
        whose torus is returned; the iteration stops when a step is smaller
        than tol, when the steps grow, after three steps that are not smaller
        than the smallest by a tenth (the steps end at a floor, set by the
        modes that the torus holds, along which rounding would decide on the
        smallest one), or after maxiter steps"""
        G = self.G
        if self.xp is not numpy:
            K0, Om0 = stop_gradient(K), stop_gradient(Om)
            e0 = stop_gradient(self.error(K0, Om0, drop))
            K, Om, _, size = self._fixed_point_backend(
                lambda K, Om, J: self.step(K, Om, J, cut, drop, lagrangian=True),
                K0,
                Om0,
                J,
                tol,
                maxiter,
                depth,
            )
            return K, Om, self.xp.stack([e0, self.error(K, Om, drop)]), size
        scale = numpy.sqrt(G.mean((K**2).sum(axis=0)))
        errs, xs, fs, best = [self.error(K, Om, drop)], [], [], (numpy.inf, K, Om)
        stalled = 0
        for _ in range(maxiter):
            dK, dOm, _ = self.step(K, Om, J, cut, drop, lagrangian=True)
            dK = G.trunc(dK)
            size = numpy.sqrt(G.mean((dK**2).sum(axis=0))) / scale
            stalled += 1
            if size < 0.9 * best[0]:
                best, stalled = (size, K, Om), 0
            if size < tol or not size < 30.0 * best[0] or stalled == 3:
                break
            xs.append(numpy.concatenate([K.ravel(), Om]))
            fs.append(numpy.concatenate([dK.ravel(), dOm]))
            del xs[: -depth - 1], fs[: -depth - 1]
            x = xs[-1] + fs[-1]
            if len(xs) > 1:
                dX, dF = numpy.diff(xs, axis=0).T, numpy.diff(fs, axis=0).T
                x -= (dX + dF) @ numpy.linalg.lstsq(dF, fs[-1], rcond=1e-10)[0]
            K, Om = x[:-2].reshape(K.shape), x[-2:]
        errs.append(self.error(best[1], best[2], drop))
        return best[1], best[2], numpy.array(errs), best[0]

    def _fixed_point_backend(self, step, K0, Om, J, tol, maxiter, depth, ref=None):
        """The iterations of lift_tied (with ref) and of lift_without in
        jax/torch -> K, the frequencies, the errors of the iterates (with
        ref), and the size of the last step (of the smallest without ref):
        the iteration on derivative-free iterates (a while_loop under a jax
        trace), then steps with no value for the derivatives (at a fixed start
        and ref). The step is not Newton's own here, so that one step does not
        give the full derivative: each further one adds a term of the series
        in the derivative of the step, which shrinks like the steps do. Under a
        trace the errors are padded with NaN to maxiter + 1"""
        xp, G = self.xp, self.G
        sJ, K = stop_gradient(J), G.trunc(stop_gradient(K0))
        scale = xp.sqrt(G.mean(xp.sum((K if ref is None else ref) ** 2, axis=0)))
        its, ages = (
            asarray_on_device(xp, a, device_of(K))
            for a in (numpy.arange(maxiter + 1.0), numpy.arange(1.0, depth + 1.0))
        )
        join, shape = _concat(xp), K.shape
        n, nh = 4 * G.Nr * G.Nz + 2, depth + 1

        def flat(K, Om):
            return join([xp.reshape(K, (-1,)), Om])

        def split(x):
            return xp.reshape(x[:-2], shape), x[-2:]

        def increment(x, J):
            dK, dOm, _ = step(*split(x), J)
            return flat(G.trunc(dK), dOm)

        # the state: the iterate, that with the smallest step, the last
        # iterates and their steps (newest first), how many differences
        # between these there are, the smallest and the last step, whether
        # done, the number of steps, that since the smallest one, and the errors
        # of the iterates
        def unpack(s):
            hist = xp.reshape(s[2 * n : (2 + 2 * nh) * n], (2, nh, n))
            return s[:n], s[n : 2 * n], hist[0], hist[1], s[(2 + 2 * nh) * n :]

        def pack(x, best, xs, fs, rest, errs):
            return join(
                [x, best, xp.reshape(xs, (-1,)), xp.reshape(fs, (-1,))]
                + [xp.stack(rest), errs]
            )

        def iterate(s):
            x, best, xs, fs, rest = unpack(s)
            nold, smin, last, it, stalled = (rest[i] for i in (0, 1, 2, 4, 5))
            f = increment(x, sJ)
            size = xp.sqrt(G.mean(xp.sum(split(f)[0] ** 2, axis=0))) / scale
            better = size < (0.9 if ref is None else 1.0) * smin
            best = xp.where(better, x, best)
            smin = xp.where(better, size, smin)
            stalled = xp.where(better, 0.0, stalled + 1.0)
            if ref is None:
                on = (size >= tol) & (size < 30.0 * smin) & (stalled < 3.0)
                done = ~on
            else:
                on = size < 1.0
                done = ~on | (size <= tol)
                # (steps that shrink this fast are Newton's own)
                nold = xp.where(size < 0.1 * last, 0.0, nold)
            f = xp.where(on, f, 0.0)
            xs, fs = (join([a[None], b[:-1]]) for a, b in ((x, xs), (f, fs)))
            # the combination of the last steps with the smallest step (the
            # rows of differences that there are not zero: their coefficients
            # are then zero in the solution of least norm)
            there = (ages <= nold)[:, None]
            dX, dF = (xp.where(there, a[:-1] - a[1:], 0.0) for a in (xs, fs))
            c = f @ xp.linalg.pinv(dF, rtol=1e-10)
            x = xp.where(on, x + f - c @ (dX + dF), best)
            errs = rest[6:]
            if ref is not None:
                errs = xp.where(its == it + 1.0, self.error(*split(x)), errs)
            nold = xp.clip(nold + 1.0, max=float(depth))
            rest = [nold, smin, size, xp.astype(done, size.dtype), it + 1.0, stalled]
            return stop_gradient(pack(x, best, xs, fs, rest, errs))

        x, e = flat(K, Om), stop_gradient(self.error(K, Om))
        zero, hist = 0.0 * e, xp.stack([0.0 * x] * nh)
        s = iterate_to_fixed_point(
            iterate,
            pack(
                x,
                x,
                hist,
                hist,
                [zero, zero + xp.inf, zero, zero, zero, zero],
                xp.where(its == 0.0, e, xp.nan),
            ),
            maxiter,
            done=lambda s: unpack(s)[-1][3] > 0.5,
        )
        x, best, _, _, rest = unpack(s)
        if ref is None:
            x = best
        size, it, errs = rest[1 if ref is None else 2], rest[4], rest[6:]

        def attach(y):
            # x with the derivatives of a step from y
            y = y + increment(y, J)
            return x + (y - stop_gradient(y))

        self._last = {}
        if has_concrete_truth_value(it):
            nsteps, y = int(as_numpy(it)), x
            errs = errs[: nsteps + 1]
            for _ in range(nsteps):
                y = attach(y)
                if not (under_trace(y) or requires_backend_grad(y)):
                    break
        else:
            from ..backend._jax.cond import scan

            y = scan(lambda y, _: (attach(y), None), x, xp.arange(8))[0]
        # (nothing of a trace's body is valid after it)
        self._last = {}
        return *split(y), errs, size

    def restoration(self, K, Om, J, cut, pinned):
        """The torus one Newton step from the torus K with the tied modes
        pinned, as a function of the distances d_b = n_b . Omega / |Omega|
        of the resonances b (the primitive modes n_b of those in pinned)
        from the torus: the step is a polynomial of second degree in the
        1 / d_b, whose coefficients are smooth functions of the actions
        across the resonances, unlike the step itself -> its terms as the
        Fourier coefficients of the torus with phi - theta_phi [terms, 5, n,
        m] and the frequencies (R, phi, z) [terms, 3]: the term without a
        resonance, those of each 1 / d_b, those of each 1 / d_b^2, and those
        of each pair 1 / d_b / d_c"""
        xp, G = self.xp, self.G
        bases, pairs = _resonances_of(pinned)
        k = numpy.array([gcd(n, abs(m)) for n, m in pinned], dtype="float")
        of = [
            bases.index((n // gcd(n, abs(m)), m // gcd(n, abs(m)))) for n, m in pinned
        ]
        D, N, T = self.torsion(K, Om)
        E = self.flow(K) - Om[0] * D[:, 0] - Om[1] * D[:, 1]
        ED = -xp.stack([_symp(N[:, i], E) for i in range(2)])
        EN = xp.stack([_symp(D[:, i], E) for i in range(2)])
        dJ = (J - self.actions(K))[:, None, None]
        # the resonances' factors: none, one or the other sign of each, pairs
        unit = numpy.eye(len(bases))
        s = numpy.concatenate(
            [0.0 * unit[:1], unit, -unit]
            + [(unit[b] + unit[c])[None] for b, c in pairs]
        )[:, of]
        if xp is not numpy:
            k, s = (asarray_on_device(xp, t, device_of(K)) for t in (k, s))
            # (once, outside of a scan's body)
            G._radial_modes(Om)

        def moved(s):
            # the step with the modes of resonance b multiplied by its factor
            def solve(v, Om):
                return G.solve(v, Om, cut, restore=(pinned, k, s))

            eta = xp.stack([solve(EN[i], Om) for i in range(2)]) + dJ
            rhs = xp.einsum("ij...,j...->i...", T, eta) + ED
            xi = xp.stack([solve(rhs[i], Om) for i in range(2)])
            Kn = K + G.trunc(
                xp.einsum("ci...,i...->c...", D, xi)
                + xp.einsum("ci...,i...->c...", N, eta)
            )
            Omn = Om + G.mean(rhs)
            rate = self.Lz / Kn[0] ** 2
            dphi = solve(rate, Omn)
            return (
                G.coefficients(_concat(xp)([Kn, dphi[None]]))[0],
                xp.stack([Omn[0], G.mean(rate), Omn[1]]),
            )

        if under_jax_trace(K, s):
            from ..backend._jax.cond import scan

            C, O = scan(lambda _, s: (None, moved(s)), None, s)[1]
        else:
            C, O = (xp.stack(t) for t in zip(*[moved(t) for t in s]))

        nb = len(bases)

        def combine(t):
            zero, plus, minus = t[:1], t[1 : 1 + nb], t[1 + nb : 1 + 2 * nb]
            first, second = 0.5 * (plus - minus), 0.5 * (plus + minus) - zero
            cross = [
                t[1 + 2 * nb + p][None]
                - zero
                - sum(u[i : i + 1] for u in (first, second) for i in pair)
                for p, pair in enumerate(pairs)
            ]
            return _concat(xp)([zero, first, second, *cross])

        return combine(C), combine(O)

    def derivatives(self, K, Om, cut, drop=(), band=None, pinned=()):
        """The derivatives of the torus K and of its frequencies with
        respect to (J_R, L_z, J_z): dK as [3, 4, Nr, Nz] and the Hessian
        dOmega_i / dJ_j of the Hamiltonian in the actions in the order
        (R, phi, z). A change of an action moves the torus along its
        normal vectors by a constant; a change of L_z changes the flow.
        Each is one linearized invariance equation (with band, the tied
        modes stay as they are)"""
        xp, G = self.xp, self.G
        D, N, T = self.torsion(K, Om)
        dK, hess = [], []
        for i in (0, None, 1):
            if i is None:
                zero = 0.0 * K[0]
                dX = xp.stack([zero, zero, 2.0 * self.Lz / K[0] ** 3, zero])
                eta = xp.stack(
                    [
                        G.solve(_symp(D[:, j], dX), Om, cut, drop, band, None, pinned)
                        for j in range(2)
                    ]
                )
                src = -xp.stack([_symp(N[:, j], dX) for j in range(2)])
            else:
                eta = xp.stack(
                    [
                        xp.ones_like(K[0]) if j == i else xp.zeros_like(K[0])
                        for j in range(2)
                    ]
                )
                src = 0.0
            rhs = xp.einsum("ij...,j...->i...", T, eta) + src
            xi = xp.stack(
                [G.solve(rhs[j], Om, cut, drop, band, None, pinned) for j in range(2)]
            )
            dK.append(
                xp.einsum("ci...,i...->c...", D, xi)
                + xp.einsum("ci...,i...->c...", N, eta)
            )
            # Omega_phi = <L_z / R^2>
            mrhs = G.mean(rhs)
            hess.append(
                xp.stack(
                    [
                        mrhs[0],
                        G.mean(
                            -2.0 * self.Lz / K[0] ** 3 * dK[-1][0]
                            + float(i is None) / K[0] ** 2
                        ),
                        mrhs[1],
                    ]
                )
            )
        return xp.stack(dK), xp.stack(hess, axis=1)

    def azimuth(self, K, Om, cut, band=None):
        """Omega_phi = <L_z / R^2> and the periodic part of phi - theta_phi"""
        rate = self.Lz / K[0] ** 2
        return self.G.mean(rate), self.G.solve(rate, Om, cut, band=band)


class actionAngleLiftInverse(actionAngleInverse):
    """Inverse action-angle transformation for a general axisymmetric potential: the potential's own tori, from the tori of its Staeckel approximation by Newton's method on the invariance equation

    .. note::
       The tori are set up natively under jax/torch (under a forced backend, for jax/torch actions, or for a potential with jax/torch parameters), differentiably in the actions and in the potential's parameters, and the evaluation is differentiable in the angles and traceable under ``jax.jit``.
    """

    def __init__(
        self,
        pot=None,
        jrs=None,
        Lzs=None,
        jzs=None,
        delta=None,
        start="staeckel",
        setup_interp=False,
        nnodes=(5, 5, 5),
        resonant_terms=None,
        nmodes=None,
        shear=True,
        oversample=(4, 8),
        maxmodes=(128, 160),
        mode_tol=1e-7,
        tol=1e-10,
        maxiter=20,
        cut=1e-3,
        resonance_band=None,
        ro=None,
        vo=None,
    ):
        """
        Initialize an actionAngleLiftInverse object.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…)
            An axisymmetric potential with second derivatives.
        jrs, Lzs, jzs : float, numpy.ndarray or Quantity
            Radial action, angular momentum, and vertical action of the tori to set up (they broadcast against each other). With setup_interp, the two edges of the family's box in each (J_R and J_z positive, L_z of one sign).
        delta : float, Quantity, numpy.ndarray, 'fit' or callable, optional
            Focal length of the Staeckel approximation that each torus starts from (one, or one per torus). By default it is estimated for each torus from the torus of the Staeckel approximation itself (estimateDeltaStaeckel along it); a potential of Staeckel form supplies its own. A callable delta(E, Lz, f) is a rule for the focal length of each torus, as for actionAngleStaeckelInverse (e.g., the delta method of one of its families with delta='fit'). 'fit' (with setup_interp=True) fits such a rule once, on a family of actionAngleStaeckelInverse that spans the box, and starts all tori of the family from it. The focal length only sets the start: the tori do not depend on it.
        start : str or actionAngleLiftInverse, optional
            Where the iteration of each torus starts: "staeckel" (default), the torus of the Staeckel approximation with the same actions; a family of tori (an actionAngleLiftInverse instance set up with setup_interp=True), the family's torus with the same actions, on the family's grid (e.g., the potential's own tori from a family without the terms of a resonance; a torus for which this fails starts from the Staeckel approximation); or "previous", the previous torus of (jrs, Lzs, jzs), moved to the new actions with its derivatives with respect to the actions and kept on its grid (the first torus, and any torus for which this fails, starts from the Staeckel approximation). A sequence of tori in small steps of the actions is then set up faster, and reaches tori that the Staeckel approximation is too far from.
        setup_interp : bool, optional
            If True, set up a family of tori in the box of actions with the edges (jrs, Lzs, jzs) and interpolate between them: the instance then evaluates tori with any actions in the box. The tori are set up at Chebyshev nodes in (sqrt J_R, L_z, sqrt J_z), each started from a neighboring one, with the same modes and the same anomaly of the radial angle, and their Fourier coefficients, frequencies, and Hessians are interpolated with polynomials through all nodes. A node whose torus did not converge like the others, or that lies within a resonance, is left out with a warning: the family is then the polynomial of one degree less in each action that fits the other nodes best. Tori with every term do not vary smoothly across a resonance: keep the box clear of the low-order ones, or leave their terms out with resonant_terms=.
        nnodes : tuple of int, optional
            Number of nodes of a family in (J_R, L_z, J_z); at least two in each.
        resonant_terms : list of tuple, optional
            Fourier terms (n_R, n_z) of the Hamiltonian in the angles to leave out of all tori: those of resonances n_R Omega_R + n_z Omega_z = 0 that the tori lie close to (with their harmonics, e.g., [(2, -2), (4, -4)] for the 1:1 resonance of a potential that is symmetric in z). The tori are then those of the potential without these terms, which vary smoothly across the resonance, so that a family can contain it; they differ from the potential's own tori near the resonance (see resonance_distance). Each torus then starts from the Staeckel approximation.
        nmodes : tuple of int, optional
            Number of Fourier modes of the radial and of the vertical angle that a torus holds (for a family: all of its tori; by default those that the torus with the largest J_R and J_z and the smallest |L_z| needs). By default, each torus starts with 32 in each angle and the number in an angle is doubled until the outer quarter of the torus's modes in that angle falls below mode_tol or maxmodes is reached, each refinement starting from the previous torus.
        shear : bool, optional
            If True (default), the vertical angle of a torus's grid is sheared along the curve on which the torus of the Staeckel approximation crosses z = 0. The force changes abruptly there in a potential with a thin disk, and the shear keeps the radial Fourier series of the torus short. If False, the grid is uniform in the vertical angle itself.
        oversample : tuple of int, optional
            Number of grid points per mode in the radial and in the vertical angle. The forces along a torus that crosses a thin disk have many more harmonics than the torus itself, so that the grid must be finer than the modes kept.
        maxmodes : tuple of int, optional
            Largest number of modes of the radial and of the vertical angle when nmodes is not given.
        mode_tol : float, optional
            Largest amplitude allowed among the outer quarter of a torus's modes in each angle, relative to its largest amplitude, when nmodes is not given.
        tol : float, optional
            Invariance error (rms of the two sides of the invariance equation over the torus, relative to the rms flow) at which the iteration stops.
        maxiter : int, optional
            Maximum number of Newton steps.
        cut : float, optional
            Fourier modes whose divisor n . Omega is smaller than cut times the size of the frequencies are left out of a Newton step.
        resonance_band : float, optional
            If set, a torus is set up at any actions, also at a resonance: a Fourier mode whose divisor d = n . Omega is within resonance_band times the size of the frequencies of zero is tied to that mode of the torus of the Staeckel approximation, smoothly and fully at d = 0, and no mode is left out (cut is not used). The modes outside the band obey the invariance equation itself, so that away from resonances the torus is that of the potential to within the modes inside the band that it holds; near a resonance it is a torus close to the orbits, and invariance_error tells how far it is from one of the potential; the iteration stops when a step changes the torus by less than ten times tol. Derivatives (hessianFreqs and those of jax/torch) hold the tied modes fixed. For tori from start="staeckel", without resonant_terms unless setup_interp. With setup_interp, the modes (n_R, n_z) up to n_R = 16 whose divisor comes within 2.5 resonance_band of zero at any node are tied at all nodes (resonances returns them), so that the family is smooth across the resonances in its box; its tori are then those of the potential without the terms of these resonances. With setup_interp and resonant_terms as well, each node's torus is taken further, to the torus that satisfies the invariance equation apart from the terms of all multiples of the tied resonances and of those of resonant_terms: on the family's tori the Hamiltonian is then a function of the resonant angles of these resonances alone, to within the interpolation between the nodes, the tied modes are not restored, and a node counts as converged by its invariance error without these terms (nmodes should resolve the vertical angle well; resonances returns the resonances).
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2026-12-06 - Written - Bovy (UofT)
        - 2026-12-22 - Added resonance_band - Bovy (UofT)
        """
        actionAngleInverse.__init__(self, ro=ro, vo=vo)
        if pot is None:
            raise OSError("Must specify pot= for actionAngleLiftInverse")
        self._pot = _check_potential_list_and_deprecate(pot)
        if jrs is None or Lzs is None or jzs is None:
            raise OSError(
                "Must specify jrs=, Lzs=, and jzs= for actionAngleLiftInverse"
            )
        # a potential of Staeckel form supplies its own focal length (as
        # actionAngleStaeckelInverse decides)
        self._staeckel = isinstance(self._pot, OblateStaeckelWrapperPotential) or (
            _focal_length_of(self._pot) is not None
        )
        self._nmodes, self._oversample, self._shear = nmodes, oversample, shear
        self._maxmodes, self._mode_tol = maxmodes, mode_tol
        self._tol, self._maxiter, self._cut = tol, maxiter, cut
        self._band, self._pinned = resonance_band, ()
        if resonance_band is not None and (
            start != "staeckel" or (resonant_terms and not setup_interp)
        ):
            raise ValueError(
                'resonance_band= is for tori from start="staeckel", with '
                "resonant_terms= only for a family (setup_interp=True)"
            )
        self._terms = tuple(
            sorted(
                (int(n), int(m))
                for n, m in ([] if resonant_terms is None else resonant_terms)
            )
        )
        if not getattr(start, "_interp", False) and start not in (
            "staeckel",
            "previous",
        ):
            raise ValueError(
                'start= must be "staeckel", "previous", or a family of tori'
            )
        if isinstance(delta, str) and (delta != "fit" or not setup_interp):
            raise ValueError(
                "the only string value delta= accepts is 'fit', for a family of "
                "tori (setup_interp=True); tori from their actions take a rule, "
                "e.g., the delta method of an actionAngleStaeckelInverse family"
            )
        # A forced backend, jax/torch actions, or a potential with jax/torch
        # parameters set the tori up natively
        xp = _pot_data_namespace([self._pot], jrs, Lzs, jzs)
        self._bk, self._interp, order = None, setup_interp, None
        if xp is not numpy:
            self._init_backend(xp, jrs, Lzs, jzs, delta, start, nnodes)
            return None
        jrs, Lzs, jzs = (
            numpy.atleast_1d(
                conversion.parse_angmom(
                    t if hasattr(t, "unit") else numpy.asarray(t, dtype="float"),
                    ro=self._ro,
                    vo=self._vo,
                )
            )
            for t in (jrs, Lzs, jzs)
        )
        if setup_interp:
            jrs, Lzs, jzs, order = self._family_nodes(jrs, Lzs, jzs, nnodes)
        jrs, Lzs, jzs = numpy.broadcast_arrays(jrs, Lzs, jzs)
        self._jrs, self._Lzs, self._jzs = (
            numpy.array(t, dtype="float").ravel() for t in (jrs, Lzs, jzs)
        )
        self._tori = self._setup_tori(
            self._jrs, self._Lzs, self._jzs, delta, start, order
        )

    def _parse_delta(self, delta, n):
        """The focal length that each of n tori starts from (None, a rule, and
        'fit' are the same for all), on the host: it carries no derivative"""
        if delta is None or callable(delta) or isinstance(delta, str):
            return [delta] * n
        return numpy.broadcast_to(
            conversion.parse_length(
                delta
                if hasattr(delta, "unit")
                else numpy.asarray(as_numpy(stop_gradient(delta)), dtype="float"),
                ro=self._ro,
            ),
            (n,),
        )

    def _setup_tori(self, jrs, Lzs, jzs, delta, start, order, xp=numpy, dev=None):
        """The tori with the actions (jrs, Lzs, jzs), each started from the
        previous one for start="previous" and in a family, whose tori share
        the anomaly and the modes and whose tables are then set up"""
        tori, prev, e, modes = [], None, None, None
        family = start if getattr(start, "_interp", False) else None
        delta = self._parse_delta(delta, len(jrs))
        if self._interp:
            # one anomaly and one shear for the family: those of the torus
            # in its middle
            mid = self._family["box"].mean(axis=1) ** 2.0
            mid[1] = self._family["box"][1].mean()
            if xp is not numpy:
                mid = [asarray_on_device(xp, t, dev) for t in mid]
            aAI = None
            given = family is not None and xp is not numpy and self._traced_pot()
            if isinstance(delta[0], str):
                fit = None if given else self._fit_delta(jrs, Lzs, jzs, xp, dev)
                delta = [fit] * len(delta)
            if given:
                # (under jax.jit with traced parameters: the start family's)
                fdelta = family._family["delta"]
                e = (family._family["e"], family._family["shear"])
            elif xp is numpy:
                fdelta, *e = self._start_parameters(*mid, delta[0])
            else:
                fdelta, e, *_, aAI = self._bk_start(*mid, delta[0], xp, dev)
            if callable(fdelta):
                # the forward transformation's start takes one focal length:
                # that of the potential along the middle torus
                fdelta = self._torus_delta(*mid, fdelta, xp, dev, aAI)
            self._family["delta"] = fdelta if xp is numpy else _no_grad(fdelta)
            if self._band is not None:
                pinned, delta = self._family_pinned(delta, e, xp)
                self._pinned = tuple(sorted(set(pinned) | set(self._terms)))
        # (under jax.jit: the tori after the first of a chain as a lax.scan,
        # whose body the program holds once)
        chain = start == "previous" or (
            self._interp and not self._terms and self._band is None
        )
        # (the focal length of the Staeckel start is a host value: one for
        # all tori of a scan)
        traced = (
            xp is not numpy
            and under_jax_trace(jrs, Lzs, jzs)
            and all(d is delta[0] or bool(d == delta[0]) for d in delta)
        )
        n = (1 if chain and family is None else 0) if traced else len(delta)
        for i in range(n):
            if family is not None:
                prev = family._family_state(
                    jrs[i], Lzs[i], jzs[i], self._oversample, xp, dev
                )
            torus, state = self._setup_torus(
                jrs[i], Lzs[i], jzs[i], delta[i], xp, dev, prev=prev, e=e, nmodes=modes
            )
            tori.append(torus)
            if chain:
                # (the part of a torus in the terms left out is that of its
                # start: only the Staeckel approximation's is a function of
                # the actions)
                prev = state if state["usable"] else None
            if self._interp:
                # all tori of a family hold the modes of the first
                modes = (state["G"].Mr, state["G"].Mz)
        if traced and n < len(delta):
            tori += self._scan_tori(
                jrs[n:], Lzs[n:], jzs[n:], delta[n:], family, prev, e, modes, xp, dev
            )
        if self._interp:
            self._setup_family(order, tori, xp)
        return tori

    def _scan_tori(self, jrs, Lzs, jzs, delta, family, prev, e, modes, xp, dev):
        """_setup_tori's tori under jax.jit as one lax.scan, each started
        from the family, from the previous torus's state (prev, that of the
        torus before the first), or from the Staeckel approximation"""
        from ..backend._jax.cond import scan

        def leaf(v):
            return is_backend_array(v) or (
                isinstance(v, tuple) and all(is_backend_array(t) for t in v)
            )

        static = {}

        def body(carry, x):
            jr, Lz, jz = x
            if family is not None:
                p = family._family_state(jr, Lz, jz, self._oversample, xp, dev)
            elif prev is not None:
                p = dict(prev, K=carry[0], dK=carry[1], J=carry[2], floor=carry[3])
            else:
                p = None
            torus, state = self._setup_torus(
                jr,
                Lz,
                jz,
                delta[0],
                xp,
                dev,
                prev=p,
                e=e,
                nmodes=modes,
            )
            static.update({k: v for k, v in torus.items() if not leaf(v)})
            if prev is not None and family is None:
                carry = (state["K"], state["dK"], state["J"], state["floor"])
            return carry, {k: v for k, v in torus.items() if leaf(v)}

        carry = (
            (prev["K"], prev["dK"], prev["J"], prev["floor"])
            if prev is not None and family is None
            else ()
        )
        ys = scan(body, carry, (jrs, Lzs, jzs))[1]
        return [
            dict(
                static,
                **{
                    k: tuple(t[i] for t in v) if isinstance(v, tuple) else v[i]
                    for k, v in ys.items()
                },
            )
            for i in range(jrs.shape[0])
        ]

    def _family_nodes(self, jrs, Lzs, jzs, nnodes):
        """The nodes of a family in the box with the edges (jrs, Lzs, jzs):
        Chebyshev points (with the edges) in (sqrt J_R, L_z, sqrt J_z), in
        which a torus is smooth down to J = 0 (its Fourier coefficients are
        power series in the square roots of the actions there) -> the
        actions of the nodes along a path whose consecutive nodes are
        neighbors, starting from the torus that needs the most modes, and
        the path's indices"""
        if (
            any(len(t) != 2 for t in (jrs, Lzs, jzs))
            or min(jrs.min(), jzs.min()) <= 0.0
            or Lzs[0] * Lzs[1] <= 0.0
            or min(nnodes) < 2
        ):
            raise ValueError(
                "A family needs two edges in each of jrs=, Lzs=, and jzs= (J_R and "
                "J_z positive, L_z of one sign) and at least two nodes in each"
            )
        box = numpy.array(
            [numpy.sort(numpy.sqrt(jrs)), numpy.sort(Lzs), numpy.sort(numpy.sqrt(jzs))]
        )
        x = [-numpy.cos(numpy.pi * numpy.arange(n) / (n - 1)) for n in nnodes]
        u = [0.5 * (lo + hi) + 0.5 * (hi - lo) * xx for (lo, hi), xx in zip(box, x)]
        self._family = dict(box=box, x=x)
        # from the largest J_R and J_z and the smallest |L_z|
        ia = range(nnodes[0])[::-1]
        ib = range(nnodes[1])[:: 1 if box[1, 0] > 0.0 else -1]
        ic = range(nnodes[2])[::-1]
        order, line = [], 0
        for ka, a in enumerate(ia):
            for b in ib[:: 1 if ka % 2 == 0 else -1]:
                order += [(a, b, c) for c in ic[:: 1 if line % 2 == 0 else -1]]
                line += 1
        a, b, c = numpy.array(order).T
        nodes = (u[0][a] ** 2.0, u[1][b], u[2][c] ** 2.0)
        self._family["nodes"] = nodes
        return *nodes, order

    def _family_pinned(self, delta, e, xp=numpy):
        """The modes (n_R, n_z) that all tori of a family with
        resonance_band tie to the Staeckel approximation: those up to n_R =
        16 and |n_z| = 32 (n_z even: the potential is symmetric in z) whose
        divisor, at the frequencies of the Staeckel approximation, comes
        within 2.5 resonance_band |Omega| of zero at a node or changes sign
        between nodes (the nodes include the corners of the box). A mode is
        then either tied at all nodes or at none, and the tori vary
        smoothly over the box -> the modes, and the focal lengths of the
        nodes' starts (estimated here where not given)"""
        if xp is not numpy:
            # (a choice: on the host; a rule for the focal length may be one
            # in xp)
            host = copy.copy(self)
            host._pot = host_copy(self._start_pot())
            mid = self._family["box"].mean(axis=1) ** 2.0
            mid[1] = self._family["box"][1].mean()
            given = [None if callable(d) else d for d in delta]
            with use("numpy", force=True):
                e = host._start_parameters(*mid, given[0])[1:]
                pinned, found = host._family_pinned(given, e)
            return pinned, [d if callable(d) else f for d, f in zip(delta, found)]
        G = _TorusGrid((16, 16), (3, 3), *e)
        n, m = numpy.meshgrid(numpy.arange(17), numpy.arange(-32, 33, 2), indexing="ij")
        div, found = [], []
        for jr, Lz, jz, d in zip(*self._family["nodes"], delta):
            d = self._start_parameters(jr, Lz, jz, d)[0]
            Om = _LiftedTorus(self._pot, Lz, G).frequencies(
                self._staeckel_torus(jr, Lz, jz, d, G)
            )
            found.append(d)
            div.append((n * Om[0] + m * Om[1]) / numpy.hypot(*Om))
        div = numpy.array(div)
        near = (div.min(axis=0) < 2.5 * self._band) & (
            div.max(axis=0) > -2.5 * self._band
        )
        near &= (n > 0) | (m > 0)
        return tuple(zip(n[near].tolist(), m[near].tolist())), found

    def _left_out(self, G):
        """The terms left out of the tori of a family with resonant_terms
        and resonance_band: all multiples of the tied resonances among the
        modes of the corrections on the grid G, which have twice the modes
        of the torus"""
        return tuple(
            sorted(
                (k * n, k * m)
                for n, m in _resonances_of(self._pinned)[0]
                for k in range(1, 2 * max(G.Mr, G.Mz) + 1)
                if k * n <= 2 * G.Mr and abs(k * m) <= 2 * G.Mz
            )
        )

    def _setup_family(self, order, tori, xp=numpy):
        """The tables of a family from its tori: Fourier coefficients,
        frequencies, and Hessians at the nodes, in the order of the grid"""
        fam = self._family
        shape = tuple(len(x) for x in fam["x"])
        idx = numpy.empty(shape, dtype="int")
        idx[tuple(numpy.array(order).T)] = numpy.arange(len(order))
        dev = device_of(tori[0]["coeffs"])

        def table(ts):
            return xp.take(
                xp.stack(ts), asarray_on_device(xp, idx.ravel(), dev), axis=0
            )

        coeffs = table([t["coeffs"] for t in tori])

        def row(t):
            r = [t["terms"][t["resonances"].index(n)] for n in self._terms]
            return xp.stack(r) if r else asarray_on_device(xp, numpy.zeros(0), dev)

        # the tori are real: the modes with n_R >= 0 suffice, those with
        # n_R > 0 counted twice
        nr, nz = tori[0]["nr"], tori[0]["nz"]
        fam.update(
            e=tori[0]["e"],
            shear=tori[0]["shear"],
            n=nr[nr >= 0],
            m=nz,
            weight=numpy.where(nr[nr >= 0] == 0, 1.0, 2.0),
            coeffs=xp.take(
                coeffs, asarray_on_device(xp, numpy.flatnonzero(nr >= 0), dev), axis=2
            ),
            Om=table([xp.stack(t["Om"]) for t in tori]),
            hessian=table([t["hessian"] for t in tori]),
            error=max(
                t["errors"][-1]
                if xp is numpy
                else float(as_numpy(stop_gradient(t["errors"][-1])))
                for t in tori
            )
            if not under_trace(tori[0]["errors"])
            else xp.max(stop_gradient(xp.stack([t["errors"][-1] for t in tori]))),
            # the terms left out of all tori (a node within another
            # resonance has warned)
            terms=table([row(t) for t in tori]),
        )
        if self._pinned and not self._terms:
            # (one table of the nodes for each term in turn)
            half = asarray_on_device(xp, numpy.flatnonzero(nr >= 0), dev)
            C, O = (
                xp.moveaxis(table([t["restore"][k] for t in tori]), 1, 0)
                for k in (1, 2)
            )
            fam.update(
                Om_tied=table([t["restore"][0] for t in tori]),
                coeffs_tied=xp.reshape(
                    xp.take(C, half, axis=3), (-1, *fam["coeffs"].shape[1:])
                ),
                Om_terms=xp.reshape(O, (-1, 3)),
            )

        # A node counts if its torus converged like the family's tori do and
        # is a torus of the family's Hamiltonian: not one that did not
        # converge, and not one within a resonance whose terms the family
        # keeps (the family's level is the median error of its nodes: tori
        # with many modes converge to the truncation of their series, not to
        # tol)
        idx = idx.ravel()
        errs = [t["errors"][-1] for t in tori]
        inside = numpy.array(
            [bool(set(t["resonances"]) - set(self._terms)) for t in tori]
        )[idx]
        if xp is not numpy:
            errs = stop_gradient(xp.stack(errs))
            if under_trace(errs):
                conv = None
                if self._band is not None:
                    inside = inside & False
                    if not self._terms:
                        conv = xp.stack([t["converged"] for t in tori])
                return self._bk_family_fit(
                    xp, [t["errors"] for t in tori], idx, inside, shape, conv
                )
            errs = as_numpy(errs)
        errs = numpy.array(errs)[idx]
        good = (errs <= 30.0 * max(numpy.median(errs), self._tol)) & ~inside
        if self._band is not None and self._terms:
            # (the terms left out are those of all tied resonances)
            good = errs <= 30.0 * max(numpy.median(errs), self._tol)
        elif self._band is not None:
            # (tori with tied modes are not tori of the potential: their
            # errors are the tied terms)
            good = numpy.array([t["converged"] for t in tori])[idx]
        fam["good"] = good
        if good.all():
            return
        # The family is then the polynomial of one degree less in each
        # action that fits the other nodes best
        fam["degree"] = [max(1, n - 2) for n in shape]
        grid = numpy.array(numpy.meshgrid(*fam["x"], indexing="ij")).reshape((3, -1))
        if good.any():
            basis = self._family_basis(grid[:, good])[0]
        if not good.any() or numpy.linalg.matrix_rank(basis) < basis.shape[1]:
            raise RuntimeError(
                f"Only {good.sum()} of the {len(good)} tori of the family converged "
                "outside of resonances: too few for a family; use a smaller box, a "
                "box that avoids the resonance, or resonant_terms="
            )
        fam["fit"] = numpy.linalg.pinv(basis)
        fam["error"] = errs[good].max()
        warnings.warn(
            f"{(~good).sum()} of the {len(good)} tori of the family did not converge "
            "or lie within a resonance: the family is fit to the other tori",
            galpyWarning,
        )

    def _bk_family_fit(self, xp, errs, idx, inside, shape, conv=None):
        """_setup_family's fit under a trace, where the nodes that count are
        not known: the fit to them (NaN with too few), and whether all count
        (the family then interpolates through all nodes); errs are the tori's
        errors, padded with NaN after their last, smallest one; with conv,
        whether each converged, the nodes that did count"""
        fam = self._family
        errs = stop_gradient(
            xp.stack([xp.min(xp.where(xp.isnan(e), xp.inf, e)) for e in errs])
        )
        dev = device_of(errs)
        errs = xp.take(errs, asarray_on_device(xp, idx, dev), axis=0)
        s, k = xp.sort(errs), len(idx)
        level = xp.clip(0.5 * (s[(k - 1) // 2] + s[k // 2]), min=self._tol)
        good = (errs <= 30.0 * level) & asarray_on_device(xp, ~inside, dev)
        if conv is not None:
            good = xp.take(conv, asarray_on_device(xp, idx, dev), axis=0)
        fam["degree"] = [max(1, n - 2) for n in shape]
        grid = numpy.array(numpy.meshgrid(*fam["x"], indexing="ij")).reshape((3, -1))
        basis = asarray_on_device(xp, self._family_basis(grid)[0], dev)
        mask = xp.astype(good, basis.dtype)
        A = basis * mask[:, None]
        fam.update(
            good=good,
            all=xp.all(good),
            # (the columns of the nodes left out exactly zero)
            fit=xp.where(
                xp.linalg.matrix_rank(A) < basis.shape[1],
                xp.nan,
                xp.linalg.pinv(A) * mask,
            ),
            error=xp.max(xp.where(good, errs, 0.0)),
        )

    def _family_basis(self, xs, xp=numpy):
        """The products of Chebyshev polynomials up to the degrees of a
        fitted family at xs [3, N], as [N, terms], and their derivatives
        with respect to xs[0] and xs[2]"""
        V, dV = [], []
        for x, d in zip(xs, self._family["degree"]):
            if xp is numpy:
                V.append(chebyshev.chebvander(x, d))
                dV.append(
                    numpy.array(
                        [
                            chebyshev.chebval(x, chebyshev.chebder(numpy.eye(d + 1)[k]))
                            for k in range(d + 1)
                        ]
                    ).T
                )
                continue
            # (chebvander's recurrence; the derivatives with chebder's
            # coefficients)
            v = [xp.ones_like(x), x]
            for _ in range(2, d + 1):
                v.append(v[-1] * (2.0 * x) - v[-2])
            V.append(xp.stack(v[: d + 1], axis=1))
            D = numpy.array(
                [numpy.pad(chebyshev.chebder(c), (0, 1)) for c in numpy.eye(d + 1)]
            ).T
            dV.append(V[-1] @ asarray_on_device(xp, D, device_of(x)))

        def tensor(a, b, c):
            return xp.reshape(xp.einsum("ta,tb,tc->tabc", a, b, c), (xs.shape[1], -1))

        return (
            tensor(V[0], V[1], V[2]),
            tensor(dV[0], V[1], V[2]),
            tensor(V[0], V[1], dV[2]),
        )

    def _family_weights(self, jr, jphi, jz, xp=numpy, deriv=False):
        """The weights [N, nodes] of the family's nodes at the actions [N];
        with deriv also their derivatives with respect to J_R and J_z
        (outside of the box under a trace: the polynomials extrapolated)"""
        fam = self._family
        with numpy.errstate(all="ignore"):
            u = xp.stack([xp.sqrt(jr), jphi, xp.sqrt(jz)])
        box = asarray_on_device(xp, fam["box"], device_of(u))
        lo, hi = box[:, :1], box[:, 1:]
        xs = (2.0 * u - lo - hi) / (hi - lo)
        inside = xp.all(xp.abs(xs) <= 1.0 + 1e-10)
        if has_concrete_truth_value(inside) and not concretely_true(inside):
            raise ValueError("Actions outside of the box of the family of tori")
        # x is linear in sqrt J
        dxr, dxz = (1.0 / (hi[i] - lo[i]) / xp.sqrt(J) for i, J in ((0, jr), (2, jz)))
        fit = None
        if "fit" in fam:
            # a family fit to the nodes that converged
            if xp is not numpy:
                F = fam["fit"]
                if "all" not in fam:
                    # (its columns at all nodes)
                    F = numpy.zeros((len(F), len(fam["good"])))
                    F[:, fam["good"]] = fam["fit"]
                F = asarray_on_device(xp, F, device_of(u))
            fit = []
            for B, dx in zip(
                self._family_basis(xs, xp)[: 3 if deriv else 1], (1.0, dxr, dxz)
            ):
                if xp is numpy:
                    W = numpy.zeros((len(jr), len(fam["good"])))
                    W[:, fam["good"]] = (B * numpy.reshape(dx, (-1, 1))) @ fam["fit"]
                else:
                    W = (B if isinstance(dx, float) else B * dx[:, None]) @ F
                fit.append(W)
            if "all" not in fam:
                return tuple(fit) if deriv else fit[0]
        ws, dws = [], []
        for nodes, x in zip(fam["x"], xs):
            n = len(nodes)
            w, dw = [], []
            for j in range(n):
                wj = xp.ones_like(x)
                for k in range(n):
                    if k != j:
                        wj = wj * ((x - nodes[k]) / (nodes[j] - nodes[k]))
                w.append(wj)
                dwj = xp.zeros_like(x)
                for q in range(n if deriv else 0):
                    if q != j:
                        term = xp.full_like(x, 1.0 / (nodes[j] - nodes[q]))
                        for k in range(n):
                            if k not in (j, q):
                                term = term * ((x - nodes[k]) / (nodes[j] - nodes[k]))
                        dwj = dwj + term
                dw.append(dwj)
            ws.append(xp.stack(w, axis=1))
            dws.append(xp.stack(dw, axis=1))

        def tensor(a, b, c):
            return xp.reshape(xp.einsum("ta,tb,tc->tabc", a, b, c), (jr.shape[0], -1))

        out = (tensor(*ws),)
        if deriv:
            out += (
                tensor(dws[0] * dxr[:, None], ws[1], ws[2]),
                tensor(ws[0], ws[1], dws[2] * dxz[:, None]),
            )
        if fit is not None:
            # (under a trace: the fit unless all nodes count)
            out = tuple(xp.where(fam["all"], w, f) for w, f in zip(out, fit))
        return out if deriv else out[0]

    def _family_tori(self, W, dWs=(), xp=numpy, fam=None):
        """The family's tori at the weights W [N, nodes] of its nodes, from
        its tables fam: their Fourier coefficients [N, 5, n, m] and
        frequencies [N, 3], and the derivatives of the coefficients for the
        derivatives dWs of the weights. For a family with tied modes, these
        are restored here: each term of the nodes' Newton step enters with its
        power of g_b = w(d_b / resonance_band) / d_b, with d_b the distance of
        the torus from resonance b and w the smooth step that is exactly one
        for |d_b| > resonance_band, where the step is then Newton's own, and
        zero at the resonance, where the tied modes stay those of the Staeckel
        approximation"""
        fam = self._family if fam is None else fam

        def contract(W, table):
            flat = xp.reshape(table, (table.shape[0], -1))
            return xp.reshape(_cast(xp, W, flat.dtype) @ flat, (-1, *table.shape[1:]))

        C, Om = contract(W, fam["coeffs"]), W @ fam["Om"]
        dC = [contract(dW, fam["coeffs"]) for dW in dWs]
        if "Om_tied" not in fam:
            return C, Om, dC
        bases, pairs = _resonances_of(self._pinned)
        nT = asarray_on_device(xp, numpy.array(bases, dtype="float").T, device_of(W))
        # the distance of each resonance and its power of each term: g_b,
        # g_b^2, g_b g_c
        Om_t = (W @ fam["Om_tied"])[:, ::2]
        size = xp.sqrt(xp.sum(Om_t**2, axis=1))[:, None]
        d = Om_t @ nT / size
        w, dw = _window(d / self._band, deriv=True, xp=xp)
        safe = xp.where(d == 0.0, 1.0, d)
        g = w / safe
        # (dw is with respect to |d| / resonance_band)
        dg = (dw * xp.sign(d) / self._band - g) / safe
        b, c = numpy.array(pairs, dtype="int").reshape((-1, 2)).T
        if xp is not numpy:
            b, c = (asarray_on_device(xp, t, device_of(W)) for t in (b, c))
        gb, gc = xp.take(g, b, axis=1), xp.take(g, c, axis=1)
        gam = _concat(xp)([g, g**2, gb * gc], axis=1)

        def weights(gam, W):
            return xp.reshape(gam[:, :, None] * W[:, None, :], (W.shape[0], -1))

        V = weights(gam, W)
        C = C + contract(V, fam["coeffs_tied"])
        Om = Om + V @ fam["Om_terms"]
        for k, dW in enumerate(dWs):
            dOt = (dW @ fam["Om_tied"])[:, ::2]
            dgk = (
                dg * (dOt @ nT - d * xp.sum(Om_t * dOt, axis=1)[:, None] / size) / size
            )
            dgam = [
                dgk,
                2.0 * g * dgk,
                xp.take(dgk, b, axis=1) * gc + gb * xp.take(dgk, c, axis=1),
            ]
            dV = weights(gam, dW) + weights(_concat(xp)(dgam, axis=1), W)
            dC[k] = dC[k] + contract(dV, fam["coeffs_tied"])
        return C, Om, dC

    def _family_state(self, jr, Lz, jz, oversample, xp=numpy, dev=None):
        """The family's torus with these actions as the state that a torus
        starts from: on a grid with the family's modes and anomaly"""
        fam = self._family
        G = _TorusGrid(
            (int(fam["n"].max()), int(fam["m"].max())),
            oversample,
            fam["e"],
            fam["shear"],
            xp=xp,
            dev=dev,
        )
        if xp is not numpy:
            return self._bk_family_state(xp, dev, G, jr, Lz, jz)
        W = self._family_weights(*(numpy.atleast_1d(t) for t in (jr, Lz, jz)))
        half = self._family_tori(W)[0][0, :4]
        F = numpy.zeros((4, G.Nr, G.Nz), dtype="complex")
        n, m = fam["n"].astype("int"), fam["m"].astype("int")
        F[:, n[:, None], m[None, :]] = half
        F[:, -n[1:, None], -m[None, :]] = numpy.conj(half[:, 1:])
        return dict(
            G=G,
            K=numpy.fft.ifft2(F).real * G.Nr * G.Nz,
            dK=numpy.zeros((3, 4, G.Nr, G.Nz)),
            J=numpy.array([jr, Lz, jz]),
            # (judged against the error level of the family's nodes)
            floor=fam["error"],
        )

    def _bk_family_state(self, xp, dev, G, jr, Lz, jz):
        """_family_state in jax/torch (the start: no derivatives)"""
        fam, ftab = self._family, self._bk_tables(xp, dev)["family"]
        W = self._family_weights(*(xp.reshape(t, (1,)) for t in (jr, Lz, jz)), xp)
        half = self._family_tori(W, xp=xp, fam=ftab)[0][0, :4]
        n, m = (asarray_on_device(xp, fam[k].astype("int"), dev) for k in ("n", "m"))
        F = xp.zeros((4, G.Nr, G.Nz), dtype=xp.complex128, device=dev)
        F = set_at(xp, F, (slice(None), n[:, None], m[None, :]), half)
        F = set_at(
            xp, F, (slice(None), -n[1:, None], -m[None, :]), xp.conj(half[:, 1:])
        )
        return dict(
            G=G,
            K=stop_gradient(xp.real(xp.fft.ifft2(F)) * G.Nr * G.Nz),
            dK=xp.zeros((3, 4, G.Nr, G.Nz), dtype=xp.float64, device=dev),
            J=xp.stack([jr, Lz, jz]),
            floor=fam["error"],
        )

    def _family_point(self, jr, Lz, jz, thr, thz):
        """The family's tori at each point's actions and angles: (R, z,
        p_R, p_z, phi - theta_phi) [5, N], the derivatives of the first
        four with respect to (J_R, J_z, theta_R, theta_z) [4, 4, N], and
        the frequencies [3, N]"""
        fam = self._family
        W, dWr, dWz = self._family_weights(jr, Lz, jz, deriv=True)
        x, dx = numpy.empty((5, len(jr))), numpy.empty((4, 4, len(jr)))
        Om = numpy.empty((3, len(jr)))
        for ii in range(0, len(jr), 256):
            sel = slice(ii, ii + 256)
            tau = _anomaly(fam["e"], thr[sel])
            zeta = thz[sel] - _shear(fam["shear"], tau)
            er = fam["weight"] * numpy.exp(1j * fam["n"] * tau[:, None])
            ez = numpy.exp(1j * fam["m"] * zeta[:, None])

            def torus(coeffs, er, ez):
                # each point's torus, summed over its modes
                return numpy.einsum(
                    "tcj,tj->ct", numpy.einsum("tcij,ti->tcj", coeffs, er), ez
                ).real

            C, Omsel, (dCr, dCz) = self._family_tori(W[sel], (dWr[sel], dWz[sel]))
            Om[:, sel] = Omsel.T
            x[:, sel] = torus(C, er, ez)
            dx[:, 0, sel] = torus(dCr, er, ez)[:4]
            dx[:, 1, sel] = torus(dCz, er, ez)[:4]
            dx[:, 3, sel] = torus(C, er, ez * 1j * fam["m"])[:4]
            dx[:, 2, sel] = (
                torus(C, er * 1j * fam["n"], ez)[:4]
                - _shear(fam["shear"], tau, deriv=True) * dx[:, 3, sel]
            ) / (1.0 - fam["e"] * numpy.cos(tau))
        return x, dx, Om

    def _bk_family_point(self, xp, ftab, jr, Lz, jz, thr, thz, deriv=True):
        """_family_point in jax/torch, from the family's tables ftab there:
        (R, z, p_R, p_z, phi - theta_phi) [5, N], with deriv the derivatives
        of all five with respect to (J_R, J_z, theta_R, theta_z) [5, 4, N],
        and the frequencies [N, 3]"""
        fam, dev = self._family, device_of(thr)
        n, m, weight = (
            asarray_on_device(xp, fam[k], dev) for k in ("n", "m", "weight")
        )
        W = self._family_weights(jr, Lz, jz, xp, deriv=deriv)
        if deriv:
            W, dWr, dWz = W
        tau = _anomaly(fam["e"], thr, xp)
        er = weight * xp.exp(1j * n * tau[:, None])
        ez = xp.exp(1j * m * (thz - _shear(fam["shear"], tau, xp=xp))[:, None])

        if "Om_tied" in ftab:
            # (the restored terms: each point's torus first)
            C, Om, dC = self._family_tori(
                W, (dWr, dWz) if deriv else (), xp=xp, fam=ftab
            )

            def torus(C, er, ez):
                return xp.real(xp.einsum("tcij,ti,tj->ct", C, er, ez))

            x = torus(C, er, ez)
            if not deriv:
                return x, None, Om
            dz = torus(C, er, ez * 1j * m)
            dr = torus(C, er * 1j * n, ez)
            dr = dr - _shear(fam["shear"], tau, deriv=True, xp=xp) * dz
            dr = dr / (1.0 - fam["e"] * xp.cos(tau))
            return x, xp.stack([*(torus(c, er, ez) for c in dC), dr, dz], axis=1), Om

        def series(er, ez):
            # the tori of the nodes at the points, summed over the modes
            return xp.real(xp.einsum("kcij,ti,tj->tkc", ftab["coeffs"], er, ez))

        X = series(er, ez)
        x, Om = xp.einsum("tk,tkc->ct", W, X), W @ ftab["Om"]
        if not deriv:
            return x, None, Om
        dz = xp.einsum("tk,tkc->ct", W, series(er, ez * 1j * m))
        dx = xp.stack(
            [
                xp.einsum("tk,tkc->ct", dWr, X),
                xp.einsum("tk,tkc->ct", dWz, X),
                (
                    xp.einsum("tk,tkc->ct", W, series(er * 1j * n, ez))
                    - _shear(fam["shear"], tau, deriv=True, xp=xp) * dz
                )
                / (1.0 - fam["e"] * xp.cos(tau)),
                dz,
            ],
            axis=1,
        )
        return x, dx, Om

    def _start_parameters(self, jr, Lz, jz, delta):
        """The focal length of the Staeckel approximation that a torus
        starts from, the eccentricity of its radial anomaly, and the shear
        of its vertical angle"""
        coarse = _TorusGrid((8, 4), (4, 4))
        if delta is None and not self._staeckel:
            # the focal length that the potential has along the torus of
            # the Staeckel approximation, starting from that of the circular
            # orbit's neighbourhood
            Rc = rl(self._pot, numpy.fabs(Lz), use_physical=False)
            delta = estimateDeltaStaeckel(
                self._pot, Rc * numpy.array([0.9, 1.1]), Rc * numpy.array([0.1, 0.2])
            )
            for _ in range(2):
                delta = self._torus_delta(jr, Lz, jz, delta)
        # the eccentricity of the radial anomaly, from the range of the
        # torus in spherical radius
        r = numpy.hypot(*self._staeckel_torus(jr, Lz, jz, delta, coarse)[:2])
        e = (r.max() - r.min()) / (r.max() + r.min())
        if not self._shear:
            return delta, e, (0.0, 0.0)
        # the shear, from the curve theta_z(tau) on which the torus of the
        # Staeckel approximation crosses z = 0 upward: its first two
        # harmonics (the curve is odd in tau)
        G = _TorusGrid((8, 16), (4, 4), e)
        Z = numpy.fft.fft(self._staeckel_torus(jr, Lz, jz, delta, G)[1], axis=1) / G.Nz
        m = G.nz[0]
        th = numpy.linspace(-1.5, 1.5, 61)
        z = (Z @ numpy.exp(1j * numpy.outer(m, th))).real
        up = (z[:, :-1] < 0.0) & (z[:, 1:] >= 0.0)
        ii = numpy.argmin(numpy.where(up, numpy.fabs(th[:-1] + th[1:]), numpy.inf), 1)
        th = 0.5 * (th[ii] + th[ii + 1])
        for _ in range(8):
            ph = Z * numpy.exp(1j * numpy.outer(th, m))
            th = th - ph.sum(axis=1).real / (1j * m * ph).sum(axis=1).real
        # (no shear at a tau without a crossing near theta_z = 0)
        th = numpy.where(up.any(axis=1), th, 0.0)
        tau = 2.0 * numpy.pi * numpy.arange(G.Nr) / G.Nr
        return (
            delta,
            e,
            tuple(2.0 * (th * numpy.sin(k * tau)).mean() for k in (1, 2)),
        )

    def _bk_start(self, jr, Lz, jz, delta, xp, dev, modes=None, e=None):
        """_start_parameters in jax/torch, and with modes also the start on
        its grid -> (delta, (e, the shear), the grid, the torus on it, the
        Staeckel approximation); e = (e, the shear) fixes them. Each Staeckel
        approximation is set up once: the last one gives e, the shear, and
        the start"""
        coarse = _TorusGrid((8, 4), (4, 4), xp=xp, dev=dev)
        if delta is None and not self._staeckel:
            pot = self._start_pot()
            Rc = rl(pot, xp.abs(stop_gradient(Lz)), use_physical=False)
            delta = estimateDeltaStaeckel(
                pot,
                Rc * _as64(xp, [0.9, 1.1], dev),
                Rc * _as64(xp, [0.1, 0.2], dev),
            )
            if under_jax_trace(delta):
                # (the Staeckel approximation tabulates on the host)
                raise ValueError(
                    "Tori set up under jax.jit need the focal length of their "
                    "start: set delta= to a number or a rule"
                )
            for _ in range(2):
                delta = self._torus_delta(jr, Lz, jz, delta, xp, dev)
        aAI = self._staeckel_inverse(jr, Lz, jz, delta, xp)
        if e is None:
            r = xp.hypot(*self._staeckel_torus(jr, Lz, jz, delta, coarse, aAI)[:2])
            e = _no_grad((xp.max(r) - xp.min(r)) / (xp.max(r) + xp.min(r)))
            e = (
                e,
                self._bk_shear(jr, Lz, jz, delta, e, aAI, xp, dev)
                if self._shear
                else (0.0, 0.0),
            )
        if not modes:
            return delta, e, None, None, aAI
        G, K = self._start_torus(jr, Lz, jz, delta, modes, e, xp, dev, aAI)
        return delta, e, G, K, aAI

    def _bk_shear(self, jr, Lz, jz, delta, e, aAI, xp, dev):
        """The shear of _start_parameters in jax/torch, from the Staeckel
        approximation aAI"""
        G = _TorusGrid((8, 16), (4, 4), e, xp=xp, dev=dev)
        Z = (
            xp.fft.fft(self._staeckel_torus(jr, Lz, jz, delta, G, aAI)[1], axis=1)
            / G.Nz
        )
        m = G.nz[0]
        th = asarray_on_device(xp, numpy.linspace(-1.5, 1.5, 61), dev)
        z = xp.real(Z @ xp.exp(1j * m[:, None] * th[None, :]))
        up = (z[:, :-1] < 0.0) & (z[:, 1:] >= 0.0)
        ii = xp.argmin(xp.where(up, xp.abs(th[:-1] + th[1:]), xp.inf), axis=1)
        th = 0.5 * (xp.take(th, ii) + xp.take(th, ii + 1))
        for _ in range(8):
            ph = Z * xp.exp(1j * th[:, None] * m[None, :])
            th = th - xp.real(xp.sum(ph, axis=1)) / xp.real(xp.sum(1j * m * ph, axis=1))
        # (no shear at a tau without a crossing near theta_z = 0)
        th = xp.where(xp.any(up, axis=1), th, 0.0)
        tau = asarray_on_device(xp, 2.0 * numpy.pi * numpy.arange(G.Nr) / G.Nr, dev)
        return tuple(_no_grad(2.0 * xp.mean(th * xp.sin(k * tau))) for k in (1, 2))

    def _torus_delta(self, jr, Lz, jz, delta, xp=numpy, dev=None, aAI=None):
        """The focal length that the potential has along the torus of the
        Staeckel approximation of focal length delta with these actions (or
        of aAI)"""
        coarse = _TorusGrid((8, 4), (4, 4), xp=xp, dev=dev)
        K = self._staeckel_torus(jr, Lz, jz, delta, coarse, aAI)
        return estimateDeltaStaeckel(
            self._start_pot(), xp.reshape(K[0], (-1,)), xp.reshape(K[1], (-1,))
        )

    def _fit_delta(self, jrs, Lzs, jzs, xp, dev):
        """The rule delta(E, Lz, f) of the focal lengths fitted to the tori
        of the Staeckel approximation (actionAngleStaeckelInverse with
        delta='fit'), on a family that spans the box of this one: the
        circular orbits of its angular momenta, and energies up to that of
        the planar orbit that reaches well beyond its largest torus (the
        first node)"""
        args, aAI = (jrs[0], Lzs[0], jzs[0]), None
        if xp is numpy:
            delta = self._start_parameters(*args, None)[0]
        else:
            delta, *_, aAI = self._bk_start(*args, None, xp, dev)
        coarse = _TorusGrid((8, 4), (4, 4), xp=xp, dev=dev)
        K0 = self._staeckel_torus(*args, delta, coarse, aAI)
        pot, aLz = self._start_pot(), xp.abs(stop_gradient(Lzs))
        Rc = [_no_grad(rl(pot, f(aLz), use_physical=False)) for f in (xp.min, xp.max)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", galpyWarning)
            return actionAngleStaeckelInverse(
                pot=pot,
                delta="fit",
                setup_interp=True,
                Rmin=0.8 * Rc[0],
                Rmax=1.2 * Rc[1],
                Rinf=2.0 * _no_grad(xp.max(xp.hypot(K0[0], K0[1]))),
                progressbar=False,
            ).delta

    def _staeckel_inverse(self, jr, Lz, jz, delta, xp=numpy):
        """The Staeckel approximation of focal length delta with these
        actions (an actionAngleStaeckelInverse)"""
        pot = self._pot
        if xp is not numpy:
            # the start carries no derivative (and the Staeckel inverse sets
            # up tori from their actions in a model without differentiated
            # parameters only)
            jr, Lz, jz = (stop_gradient(t) for t in (jr, Lz, jz))
            pot = self._start_pot()
            # (an estimated focal length as a float, like a given one: eager
            # jax then compiles the approximation's operations only once)
            if delta is not None and not callable(delta):
                delta = _no_grad(delta)
        with warnings.catch_warnings():
            # the start need not be a converged torus of the approximation
            warnings.simplefilter("ignore", galpyWarning)
            return actionAngleStaeckelInverse(
                pot=pot,
                **({} if delta is None else dict(delta=delta, u0="torus")),
                jrs=jr,
                Lzs=xp.abs(Lz),
                jzs=jz,
                progressbar=False,
            )

    def _staeckel_torus(self, jr, Lz, jz, delta, grid, aAI=None):
        """The torus of the Staeckel approximation of focal length delta
        with these actions (or of aAI), as (R, z, p_R, p_z) on the grid"""
        xp = grid.xp
        if aAI is None:
            aAI = self._staeckel_inverse(jr, Lz, jz, delta, xp)
        if xp is not numpy:
            jr, Lz, jz = (stop_gradient(t) for t in (jr, Lz, jz))
        o = xp.ones_like(xp.reshape(grid.tr, (-1,)))
        R, vR, _, z, vz, _ = (
            xp.reshape(asarray_on_device(xp, x, device_of(o)), grid.tr.shape)
            for x in aAI(
                jr * o,
                xp.abs(Lz) * o,
                jz * o,
                xp.reshape(grid.tr, (-1,)),
                0.0 * o,
                xp.reshape(grid.tz, (-1,)),
            )
        )
        return xp.stack([R, z, vR, vz])

    def _start_torus(self, jr, Lz, jz, delta, modes, e, xp, dev, aAI=None):
        """The grid with these modes and the torus of the Staeckel
        approximation on it, cut to the modes that the grid's tori hold:
        evaluated with three points per mode, which keep the modes up to
        twice those out of them"""
        G = _TorusGrid(modes, self._oversample, *e, xp=xp, dev=dev)
        Gs = _TorusGrid(
            modes, [min(o, 3) for o in self._oversample], *e, xp=xp, dev=dev
        )
        return G, Gs.resample(self._staeckel_torus(jr, Lz, jz, delta, Gs, aAI), G)

    def _setup_torus(
        self, jr, Lz, jz, delta, xp=numpy, dev=None, prev=None, e=None, nmodes=None
    ):
        """Lift one torus -> its record (Fourier series, frequencies,
        errors) and its state (grid, torus on the grid, derivatives with
        respect to the actions) for a next torus to start from; prev is
        such a state; e and nmodes fix the eccentricity of the radial
        anomaly with the shear of the vertical angle and the modes (those
        of a family)"""
        fixed = nmodes or self._nmodes
        auto, modes = fixed is None, fixed or (32, 32)

        def more(tails, tol):
            # the modes after doubling those of an angle whose tail is above tol
            if not auto:
                return modes
            if xp is not numpy:
                tails = (float(as_numpy(stop_gradient(t))) for t in tails)
            return tuple(
                min(2 * m, mx) if t > tol else m
                for m, mx, t in zip(modes, self._maxmodes, tails)
            )

        if auto and under_jax_trace(jr, Lz, jz):
            raise ValueError("Tori set up under jax.jit need their modes: set nmodes=")
        efam = e
        if prev is None:
            if xp is numpy:
                delta, *e = self._start_parameters(jr, Lz, jz, delta)
                if efam is not None:
                    e = efam
                K0 = aAI = None
            else:
                delta, e, G0, K0, aAI = self._bk_start(
                    jr, Lz, jz, delta, xp, dev, modes, efam
                )
            # the start, with modes that hold it: a Newton step needs them
            while True:
                if K0 is None:
                    G0, K0 = self._start_torus(
                        jr, Lz, jz, delta, modes, e, xp, dev, aAI
                    )
                new = more(G0.tails(K0), 100.0 * self._mode_tol)
                if new == modes:
                    break
                modes, K0 = new, None
        else:
            # the previous torus moved to these actions, on its grid
            G0, e = prev["G"], (prev["G"].e, prev["G"].shear)
            modes = (G0.Mr, G0.Mz)
            K0 = prev["K"] + xp.einsum(
                "icab,i->cab", prev["dK"], xp.stack([jr, Lz, jz]) - prev["J"]
            )
        J = xp.stack([jr, jz])
        # (a family's tori are tied in the same modes everywhere; outside
        # these only the smallest divisors are, or, for a family with
        # resonant_terms, those within half the band: next to the resonance
        # of such a family the other modes near it would otherwise grow)
        band, converged = self._band, True
        if self._interp and band is not None:
            band = 0.5 * band if self._terms else self._cut

        def lift(detect):
            # the iteration at each number of modes -> the grid, the torus,
            # its frequencies, the errors of all iterates, the terms left out
            nonlocal modes, converged
            G, K, errs, drop = G0, K0, None, self._terms
            modes = (G0.Mr, G0.Mz)
            while True:
                torus = _LiftedTorus(self._pot, Lz, G)
                if band is None:
                    K, Om, err, drop = torus.lift(
                        K, J, self._tol, self._maxiter, self._cut, drop, detect
                    )
                else:
                    ref = K0
                    if G is not G0:
                        ref = self._start_torus(
                            jr, Lz, jz, delta, modes, e, xp, dev, aAI
                        )[1]
                    # (a step is the error of the iterate before it)
                    K, Om, err, steps = torus.lift_tied(
                        K, ref, J, 10.0 * self._tol, self._maxiter, band, self._pinned
                    )
                    if self._terms:
                        # then to the torus without the terms of the tied
                        # resonances, on which the Hamiltonian is a function
                        # of their resonant angles alone
                        drop = self._left_out(G)
                        K, Om, err2, size = torus.lift_without(
                            K, Om, J, self._tol, self._maxiter, self._cut, drop
                        )
                        err, steps = _concat(xp)([err, err2]), [size]
                errs = err if errs is None else _concat(xp)([errs, err[1:]])
                new = more(G.tails(K), self._mode_tol)
                if new == modes:
                    if band is not None:
                        converged = steps[-1] <= 10.0 * self._tol
                        if has_concrete_truth_value(converged):
                            converged = concretely_true(converged)
                            if not converged:
                                warnings.warn(
                                    f"The torus (J_R, L_z, J_z) = ({jrf}, {Lzf}, {jzf}) "
                                    "did not converge: its last step is "
                                    f"{float(as_numpy(steps[-1])):.1e}",
                                    galpyWarning,
                                )
                    return torus, K, Om, errs, drop
                modes, coarse = new, G
                G = _TorusGrid(modes, self._oversample, *e, xp=xp, dev=dev)
                K = coarse.resample(K, G)

        def failed(errs):
            # (not known under a trace)
            return has_concrete_truth_value(errs[-1]) and concretely_true(
                (errs[-1] > 1e3 * self._tol) & (errs[-1] > 0.03 * errs[0])
            )

        jrf, Lzf, jzf = (t if xp is numpy else _no_grad(t) for t in (jr, Lz, jz))
        torus, K, Om, errs, resonances = lift(False)
        if (
            prev is not None
            and has_concrete_truth_value(errs[-1])
            and not errs[-1] < max(self._tol, 10.0 * prev["floor"])
        ):
            # not converged to the level of the tori that this one descends
            # from (the smallest error among them since the last start
            # from the Staeckel approximation, so that the level cannot
            # creep up along a sequence): then also from the Staeckel
            # approximation, and the better of the two
            other = self._setup_torus(jr, Lz, jz, delta, xp, dev, e=efam, nmodes=nmodes)
            if not errs[-1] < other[0]["errors"][-1]:
                return other
        if prev is None and band is None and failed(errs):
            # near a resonance there may be no torus to converge to: again
            # without the terms of the resonances that are active
            again = lift(True)
            if set(again[4]) - set(self._terms) and not failed(again[3]):
                torus, K, Om, errs, resonances = again
                warnings.warn(
                    f"The torus (J_R, L_z, J_z) = ({jrf}, {Lzf}, {jzf}) lies within the "
                    "resonance(s) (n_R, n_z) = "
                    + ", ".join(str(n) for n in resonances)
                    + ": the torus returned is that of the potential without the "
                    "resonant terms; orbits here are trapped and librate around it",
                    galpyWarning,
                )
            else:
                e0, e1 = (
                    float(as_numpy(stop_gradient(x))) for x in (errs[0], errs[-1])
                )
                warnings.warn(
                    f"The torus (J_R, L_z, J_z) = ({jrf}, {Lzf}, {jzf}) did not converge: "
                    f"its invariance error is {e1:.1e} (from {e0:.1e} for "
                    "the torus of the Staeckel approximation); it may lie at a "
                    "resonance or need more modes",
                    galpyWarning,
                )
        G = torus.G
        if self._terms:
            # (the torus without its terms is not one with tied modes)
            band = None
        Omphi, dphi = torus.azimuth(K, Om, self._cut, band)
        # (a ten times larger cut on the divisors: a mode just above the
        # cut would otherwise put the torus's truncation error, amplified,
        # into the derivatives that a next torus starts from)
        dK, hess = torus.derivatives(
            K,
            Om,
            10.0 * self._cut,
            resonances,
            band,
            () if band is None else self._pinned,
        )
        coeffs, nr, nz = G.coefficients(_concat(xp)([K, dphi[None]]))
        Om3, restore = (Om[0], Omphi, Om[1]), ()
        if self._pinned and not self._terms:
            # the terms of one Newton step from the tied torus, which
            # restores the tied modes away from their resonances when the
            # family is evaluated
            C, O = torus.restoration(K, Om, J, self._cut, self._pinned)
            restore = (xp.stack(Om3), C[1:], O[1:])
            coeffs, Om3 = C[0], tuple(O[0, c] for c in range(3))
        return dict(
            coeffs=coeffs,
            nr=nr,
            nz=nz,
            e=G.e,
            shear=G.shear,
            Om=Om3,
            restore=restore,
            errors=errs,
            hessian=hess,
            resonances=[tuple(int(k) for k in n) for n in resonances],
            converged=converged,
            terms=xp.abs(torus.terms(K, resonances)),
        ), dict(
            G=G,
            K=K,
            dK=dK,
            J=xp.stack([jr, Lz, jz]),
            floor=_floor(
                errs[-1] if xp is numpy else _no_grad(errs[-1]),
                prev["floor"] if prev is not None else numpy.inf,
                xp,
            ),
            # (a torus that did not converge, or whose resonant terms were
            # left out, is not one to start the next torus from)
            usable=not (set(resonances) - set(self._terms))
            and not (prev is None and failed(errs)),
        )

    def _start_pot(self):
        """The potential of the start (and of its focal length) on a
        backend, which carries no derivative: a host copy of a potential
        with differentiated parameters (the Staeckel inverse sets up tori
        from their actions in a model without them only)"""
        if _pot_grad_namespace(self._pot) is not None:
            if self._traced_pot():
                raise ValueError(
                    "Tori set up under jax.jit from a potential with traced "
                    "parameters start from a family set up beforehand: "
                    "start=<family>"
                )
            return host_copy(self._pot)
        return self._pot

    def _traced_pot(self):
        """Whether the potential's parameters have no value (a jax.jit
        trace's)"""
        from ..backend._input import _grad_param

        par = _grad_param(self._pot)
        return par is not None and under_jax_trace(stop_gradient(par))

    def _init_backend(self, xp, jrs, Lzs, jzs, delta, start, nnodes):
        """The set-up (as __init__) natively in xp, each torus by _setup_torus
        on a grid in xp"""
        from ..backend._input import _grad_param

        par = _grad_param(self._pot)
        acts = [t for t in (jrs, Lzs, jzs) if hasattr(t, "shape")]
        dev = device_of(par if par is not None else (acts[0] if acts else None))

        def on(t, parse, **kw):
            t = parse(t, **kw) if hasattr(t, "unit") else t
            t = _as64(xp, t, dev)
            return xp.reshape(t, (1,)) if t.ndim == 0 else t

        order = None
        if self._interp:
            # (the nodes of a family, a grid: on the host, from the inputs as
            # given, constants of a jax.jit trace once in jax)
            *nodes, order = self._family_nodes(
                *(
                    numpy.atleast_1d(
                        numpy.array(
                            as_numpy(stop_gradient(t)) if is_backend_array(t) else t,
                            dtype="float",
                        )
                    )
                    for t in (
                        conversion.parse_angmom(t, ro=self._ro, vo=self._vo)
                        if hasattr(t, "unit")
                        else t
                        for t in (jrs, Lzs, jzs)
                    )
                ),
                nnodes,
            )
            jrs, Lzs, jzs = (asarray_on_device(xp, t, dev) for t in nodes)
        else:
            jrs, Lzs, jzs = (
                on(t, conversion.parse_angmom, ro=self._ro, vo=self._vo)
                for t in (jrs, Lzs, jzs)
            )
        jrs, Lzs, jzs = (
            xp.reshape(t, (-1,)) for t in xp.broadcast_arrays(jrs, Lzs, jzs)
        )
        tori = self._setup_tori(jrs, Lzs, jzs, delta, start, order, xp, device_of(jrs))
        self._bk = {
            "xp": xp,
            "dev": device_of(jrs),
            "jrs": jrs,
            "Lzs": Lzs,
            "jzs": jzs,
            "coeffs": [t["coeffs"] for t in tori],
            "nr": [t["nr"] for t in tori],
            "nz": [t["nz"] for t in tori],
            "e": xp.stack([_as64(xp, t["e"], device_of(jrs)) for t in tori]),
            "shear": xp.stack(
                [
                    xp.stack([_as64(xp, g, device_of(jrs)) for g in t["shear"]])
                    for t in tori
                ]
            ),
            "Om": xp.stack([xp.stack(t["Om"]) for t in tori]),
            "errors": [t["errors"] for t in tori],
            "hessian": xp.stack([t["hessian"] for t in tori]),
            "resonances": [t["resonances"] for t in tori],
            "terms": [t["terms"] for t in tori],
        }
        if self._interp:
            self._bk["family"] = {
                k: self._family[k] for k in _FAMILY_TABLES if k in self._family
            }
        if has_concrete_truth_value(jrs[0]):
            self._jrs, self._Lzs, self._jzs = (
                numpy.array(as_numpy(stop_gradient(t))) for t in (jrs, Lzs, jzs)
            )

    def _match(self, jr, jphi, jz):
        """The index of the set-up torus with these actions"""
        dev = (
            numpy.fabs(self._jrs - jr)
            + numpy.fabs(self._Lzs - jphi)
            + numpy.fabs(self._jzs - jz)
        )
        ii = numpy.argmin(dev)
        if dev[ii] > 1e-8 * (1.0 + numpy.fabs(jr) + numpy.fabs(jphi) + numpy.fabs(jz)):
            raise ValueError(
                f"(J_R, L_z, J_z) = ({jr}, {jphi}, {jz}) is not one of the set-up tori"
            )
        return ii

    def _unique_tori(self, jr, jphi, jz):
        """The distinct tori among actions that broadcast against each
        other -> their indices among the set-up tori, the index of the
        torus of each element, and the broadcast shape"""
        jr, jphi, jz = numpy.broadcast_arrays(
            *(numpy.atleast_1d(numpy.asarray(t, dtype="float")) for t in (jr, jphi, jz))
        )
        acts, inv = numpy.unique(
            numpy.stack([t.ravel() for t in (jr, jphi, jz)], axis=1),
            axis=0,
            return_inverse=True,
        )
        return [self._match(*a) for a in acts], inv.ravel(), jr.shape

    def _evaluate(self, jr, jphi, jz, angler, anglephi, anglez, **kwargs):
        return self._xvFreqs(jr, jphi, jz, angler, anglephi, anglez, **kwargs)[:6]

    def _xvFreqs(self, jr, jphi, jz, angler, anglephi, anglez, **kwargs):
        xp = self._namespace(get_namespace(jr, jphi, jz, angler, anglephi, anglez))
        if xp is not numpy:
            return self._bk_xvFreqs(xp, jr, jphi, jz, angler, anglephi, anglez)
        scalar = all(numpy.ndim(t) == 0 for t in (jr, jphi, jz))
        shape = numpy.broadcast_shapes(
            *(numpy.shape(t) for t in (jr, jphi, jz, angler, anglephi, anglez))
        )
        jr, jphi, jz, angler, anglephi, anglez = numpy.broadcast_arrays(
            *(
                numpy.atleast_1d(numpy.asarray(t, dtype="float"))
                for t in (jr, jphi, jz, angler, anglephi, anglez)
            )
        )
        out = numpy.empty((9, jr.size))
        thr, thp, thz = angler.ravel(), anglephi.ravel(), anglez.ravel()
        if self._interp:
            fam, Lz = self._family, jphi.ravel()
            # the distinct tori among the points: the family's torus is
            # contracted over the nodes once for each of them, and then
            # summed over its modes at each of its points
            acts, inv = numpy.unique(
                numpy.stack([jr.ravel(), Lz, jz.ravel()], axis=1),
                axis=0,
                return_inverse=True,
            )
            inv = inv.ravel()
            order = numpy.argsort(inv, kind="stable")
            first = numpy.searchsorted(inv[order], numpy.arange(len(acts) + 1))

            def series(sel, coeffs, Om):
                # the tori coeffs (one, or one for each point) at the points sel
                tau = _anomaly(fam["e"], thr[sel])
                zeta = thz[sel] - _shear(fam["shear"], tau)
                er = fam["weight"] * numpy.exp(1j * fam["n"] * tau[:, None])
                ez = numpy.exp(1j * fam["m"] * zeta[:, None])
                if coeffs.ndim == 3:
                    vals = _fourier_sum(coeffs, er, ez)
                else:
                    vals = numpy.einsum(
                        "tcj,tj->ct", numpy.einsum("tcij,ti->tcj", coeffs, er), ez
                    )
                R, z, pR, pz, dphi = vals.real
                out[:6, sel] = (R, pR, Lz[sel] / R, z, pz, thp[sel] + dphi)
                out[6:, sel] = Om.T

            for u0 in range(0, len(acts), 256):
                W = self._family_weights(*acts[u0 : u0 + 256].T)
                coeffs, Om, _ = self._family_tori(W)
                pts = order[first[u0] : first[u0 + len(W)]]
                u = inv[pts] - u0
                many = numpy.diff(first[u0 : u0 + len(W) + 1])[u] >= 16
                # tori with few points, in batches of points
                few, ufew = pts[~many], u[~many]
                for ii in range(0, len(few), 256):
                    uu = ufew[ii : ii + 256]
                    series(few[ii : ii + 256], coeffs[uu], Om[uu])
                # tori with many points, one at a time
                for uu in numpy.unique(u[many]):
                    mine = pts[many][u[many] == uu]
                    for ii in range(0, len(mine), 4096):
                        series(mine[ii : ii + 4096], coeffs[uu], Om[uu][None])
            tori = []
        else:
            tori, inv, _ = self._unique_tori(jr, jphi, jz)
        for k, ii in enumerate(tori):
            sel = inv == k
            t = self._tori[ii]
            tau = _anomaly(t["e"], thr[sel])
            zeta = thz[sel] - _shear(t["shear"], tau)
            er = numpy.exp(1j * t["nr"][None, :] * tau[:, None])
            ez = numpy.exp(1j * t["nz"][None, :] * zeta[:, None])
            R, z, pR, pz, dphi = _fourier_sum(t["coeffs"], er, ez).real
            out[:6, sel] = (R, pR, self._Lzs[ii] / R, z, pz, thp[sel] + dphi)
            out[6:, sel] = numpy.array(t["Om"])[:, None]
        xv = tuple(o.reshape(shape) for o in out[:6])
        if scalar:
            return xv + tuple(out[6:, 0])
        return xv + tuple(o.reshape(shape) for o in out[6:])

    def _Freqs(self, jr, jphi, jz, **kwargs):
        xp = self._namespace(get_namespace(jr, jphi, jz))
        if xp is not numpy:
            return self._bk_Freqs(xp, jr, jphi, jz)
        scalar = all(numpy.ndim(t) == 0 for t in (jr, jphi, jz))
        shape = numpy.broadcast_shapes(*(numpy.shape(t) for t in (jr, jphi, jz)))
        if self._interp:
            acts = numpy.broadcast_arrays(
                *(
                    numpy.atleast_1d(numpy.asarray(t, dtype="float"))
                    for t in (jr, jphi, jz)
                )
            )
            W = self._family_weights(*(t.ravel() for t in acts))
            Om = self._family_tori(W)[1].T
        else:
            tori, inv, _ = self._unique_tori(jr, jphi, jz)
            Om = numpy.array([self._tori[ii]["Om"] for ii in tori]).T[:, inv]
        if scalar:
            return tuple(Om[:, 0])
        return tuple(o.reshape(shape) for o in Om)

    def hessianFreqs(self, jr, jphi, jz, nosym=False):
        """
        Return the Hessian d Omega / d J and the frequencies of a set-up torus.

        Parameters
        ----------
        jr : float or Quantity
            Radial action.
        jphi : float or Quantity
            Azimuthal action.
        jz : float or Quantity
            Vertical action.
        nosym : bool, optional
            If True, do not explicitly symmetrize the Hessian (its asymmetry measures its error). Default is False.

        Returns
        -------
        tuple
            Tuple containing:
            - dO/dJ, the matrix of second derivatives of the Hamiltonian with respect to the actions in the order (R, phi, z), in internal units
            - Omegar
            - Omegaphi
            - Omegaz

        Notes
        -----
        - The Hessian comes from the torus itself (the linearized invariance equation for a change of each action), not from differences between tori.
        - 2026-12-07 - Written - Bovy (UofT)
        """
        acts = [
            conversion.parse_angmom(t, ro=self._ro, vo=self._vo) for t in (jr, jphi, jz)
        ]
        xp = self._namespace(get_namespace(*acts))
        if xp is numpy and self._interp:
            W = self._family_weights(*(numpy.atleast_1d(t) for t in acts))[0]
            hess = numpy.einsum("k,kij->ij", W, self._family["hessian"])
            Om = tuple(self._family_tori(W[None])[1][0])
        elif xp is numpy:
            t = self._torus(*acts)
            hess, Om = t["hessian"], t["Om"]
        else:
            (jr, jphi, jz), _, tabs = self._bk_inputs(xp, *acts)
            if self._interp:
                W = self._family_weights(jr, jphi, jz, xp)[0]
                hess = xp.einsum("k,kij->ij", W, tabs["family"]["hessian"])
                Om = self._family_tori(W[None], xp=xp, fam=tabs["family"])[1][0]
            else:
                ii = self._bk_match(xp, tabs, jr, jphi, jz)[:1]
                hess = xp.take(tabs["hessian"], ii, axis=0)[0]
                Om = xp.take(tabs["Om"], ii, axis=0)[0]
            Om = tuple(Om[c] for c in range(3))
        if not nosym:
            hess = 0.5 * (hess + hess.T)
        elif xp is numpy:
            hess = hess.copy()
        return (hess, *Om)

    def invariance_error(self, jr, jphi, jz):
        """
        Return the invariance error of a set-up torus after each Newton step.

        Parameters
        ----------
        jr : float or Quantity
            Radial action.
        jphi : float or Quantity
            Azimuthal action.
        jz : float or Quantity
            Vertical action.

        Returns
        -------
        numpy.ndarray
            The rms over the torus of the difference between the flow of the potential and the motion along the torus at its frequencies, relative to the rms flow, within the modes that the torus holds: for the torus of the Staeckel approximation that the iteration starts from and after each Newton step.

        Notes
        -----
        - 2026-12-06 - Written - Bovy (UofT)
        """
        return self._torus(jr, jphi, jz)["errors"]

    def _torus(self, jr, jphi, jz):
        """The record of the set-up torus with these actions"""
        acts = [
            conversion.parse_angmom(t, ro=self._ro, vo=self._vo) for t in (jr, jphi, jz)
        ]
        if self._bk is not None:
            xp = self._bk["xp"]
            (jr, jphi, jz), _, tabs = self._bk_inputs(xp, *acts)
            k = int(as_numpy(self._bk_match(xp, tabs, jr, jphi, jz)[0]))
            return {
                key: self._bk[key][k]
                for key in ("errors", "resonances", "terms", "Om", "hessian")
            }
        return self._tori[self._match(*acts)]

    def resonances(self, jr, jphi, jz):
        """
        Return the resonances whose terms were left out of a set-up torus.

        Parameters
        ----------
        jr : float or Quantity
            Radial action.
        jphi : float or Quantity
            Azimuthal action.
        jz : float or Quantity
            Vertical action.

        Returns
        -------
        list of tuple
            The resonances (n_R, n_z), with n_R Omega_R + n_z Omega_z close to zero, whose terms were left out: those of resonant_terms= and those within whose islands the torus was found to lie; empty for a torus of the potential itself; for a family with resonance_band=, the modes that are tied to the Staeckel approximation at all nodes. A torus within an island does not exist in the potential; the torus that is set up is that of the potential without the Fourier terms (n_R, n_z) of the Hamiltonian, around which the trapped orbits librate. For a family: the terms of resonant_terms=.

        Notes
        -----
        - 2026-12-07 - Written - Bovy (UofT)
        """
        if self._interp:
            return list(self._pinned or self._terms)
        return self._torus(jr, jphi, jz)["resonances"]

    def resonance_distance(self, jr, jphi, jz):
        """
        Return how far a torus is from the resonances whose terms were left out, in units of the half-widths of their islands.

        Parameters
        ----------
        jr : float or Quantity
            Radial action.
        jphi : float or Quantity
            Azimuthal action.
        jz : float or Quantity
            Vertical action.

        Returns
        -------
        numpy.ndarray
            For each of the terms n = (n_R, n_z) of resonances(): |n_R Omega_R + n_z Omega_z| divided by the half-width of the resonance's island, 2 sqrt(2 |h_n| |n^T dOmega/dJ n|), where h_n is the Fourier coefficient of the Hamiltonian on the torus that was left out. Below about one, orbits with these actions are trapped by the resonance and librate around the torus; within a few half-widths the torus differs noticeably from the potential's own torus; far away the term left out is negligible. The half-width is good to tens of percent.

        Notes
        -----
        - 2026-12-07 - Written - Bovy (UofT)
        """
        acts = [
            conversion.parse_angmom(t, ro=self._ro, vo=self._vo) for t in (jr, jphi, jz)
        ]
        if self._interp:
            xp = self._namespace(get_namespace(*acts))
            if xp is numpy:
                fam = self._family
                W = self._family_weights(*(numpy.atleast_1d(t) for t in acts))[0]
            else:
                (jr, jphi, jz), _, tabs = self._bk_inputs(xp, *acts)
                fam = tabs["family"]
                W = self._family_weights(jr, jphi, jz, xp)[0]
            Om, terms = W @ fam["Om"], W @ fam["terms"]
            hess = xp.einsum("k,kij->ij", W, fam["hessian"])
            modes = self._terms
        else:
            t = self._torus(*acts)
            Om, hess, terms, modes = t["Om"], t["hessian"], t["terms"], t["resonances"]
            xp = get_namespace(hess)
        if xp is numpy:
            return numpy.array(
                [
                    _island(n, h, numpy.array(Om)[::2], hess[::2, ::2])
                    for n, h in zip(modes, terms)
                ]
            )
        if not modes:
            return asarray_on_device(xp, numpy.zeros(0), device_of(hess))
        return xp.stack(
            [_island(n, h, Om[::2], hess[::2, ::2], xp) for n, h in zip(modes, terms)]
        )

    # --- jax/torch evaluation -------------------------------------------------
    def _namespace(self, xp):
        """Tori set up on a backend evaluate there whatever the inputs, so
        derivatives in the potential's parameters reach every output"""
        return xp if self._bk is None else self._bk["xp"]

    def _bk_tables(self, xp, dev, traced=False):
        """The tori in xp: the backend-built ones, or the numpy ones copied
        over (kept, unless copied under a trace, whose arrays they are)"""
        if self._bk is not None:
            return self._bk
        key = (getattr(xp, "__name__", ""), str(dev))
        cache = self.__dict__.setdefault("_bk_tables_on", {})
        if traced and key not in cache:
            cache = {}
        if key not in cache:
            on = lambda a: asarray_on_device(xp, numpy.asarray(a), dev)  # noqa: E731
            cache[key] = {
                "jrs": on(self._jrs),
                "Lzs": on(self._Lzs),
                "jzs": on(self._jzs),
                "coeffs": [on(t["coeffs"]) for t in self._tori],
                "nr": [t["nr"] for t in self._tori],
                "nz": [t["nz"] for t in self._tori],
                "e": on(numpy.array([t["e"] for t in self._tori])),
                "shear": on(numpy.array([t["shear"] for t in self._tori])),
                "Om": on(numpy.array([t["Om"] for t in self._tori])),
                "hessian": on(numpy.array([t["hessian"] for t in self._tori])),
            }
            if self._interp:
                cache[key]["family"] = {
                    k: on(self._family[k]) for k in _FAMILY_TABLES if k in self._family
                }
            if under_trace(cache[key]["e"]):
                # (constants of a jax.jit trace: not kept)
                return cache.pop(key)
        return cache[key]

    def _bk_inputs(self, xp, *ts):
        """The inputs as float64 arrays of xp, broadcast against each other
        and flattened -> the flat arrays, their shape, and the tables"""
        dev = self._bk["dev"] if self._bk is not None else None
        if dev is None:
            dev = next(
                (device_of(t) for t in ts if hasattr(t, "shape") and device_of(t)),
                None,
            )
        ts = xp.broadcast_arrays(*(_as64(xp, t, dev) for t in ts))
        shape = tuple(ts[0].shape)
        tabs = self._bk_tables(xp, dev, under_trace(*ts))
        return [xp.reshape(t, (-1,)) for t in ts], shape, tabs

    def _bk_match(self, xp, tabs, jr, jphi, jz):
        """The index of the set-up torus of each element of the actions
        (raises for concrete actions that are not one; the nearest under a
        trace)"""
        dev = (
            xp.abs(tabs["jrs"][None] - jr[:, None])
            + xp.abs(tabs["Lzs"][None] - jphi[:, None])
            + xp.abs(tabs["jzs"][None] - jz[:, None])
        )
        ii = xp.argmin(stop_gradient(dev), axis=1)
        bad = xp.min(dev, axis=1) > 1e-8 * (
            1.0 + xp.abs(jr) + xp.abs(jphi) + xp.abs(jz)
        )
        anybad = xp.any(bad)
        if has_concrete_truth_value(anybad) and concretely_true(anybad):
            kk = int(numpy.argmax(as_numpy(stop_gradient(bad))))
            jrf, jphif, jzf = (
                float(as_numpy(stop_gradient(t[kk]))) for t in (jr, jphi, jz)
            )
            raise ValueError(
                f"(J_R, L_z, J_z) = ({jrf}, {jphif}, {jzf}) is not one of the set-up tori"
            )
        return ii

    def _bk_xvFreqs(self, xp, jr, jphi, jz, angler, anglephi, anglez):
        """_xvFreqs in jax/torch: each element's torus series, summed in the
        angles"""
        scalar = all(len(getattr(t, "shape", ())) == 0 for t in (jr, jphi, jz))
        (jr, jphi, jz, thr, thp, thz), shape, tabs = self._bk_inputs(
            xp, jr, jphi, jz, angler, anglephi, anglez
        )
        if self._interp:
            out, _, Om = self._bk_family_point(
                xp, tabs["family"], jr, jphi, jz, thr, thz, deriv=False
            )
            Lz = jphi
        else:
            ii = self._bk_match(xp, tabs, jr, jphi, jz)
            dev = device_of(tabs["coeffs"][0])

            def series(k, coeffs, e, g):
                nr = asarray_on_device(xp, tabs["nr"][k], dev)
                nz = asarray_on_device(xp, tabs["nz"][k], dev)
                tau = _anomaly(e, thr, xp)
                ez = xp.exp(1j * nz[None, :] * (thz - _shear(g, tau, xp=xp))[:, None])
                er = xp.exp(1j * nr[None, :] * tau[:, None])
                return xp.real(xp.einsum("cij,ti,tj->ct", coeffs, er, ez))

            T = len(tabs["coeffs"])
            if (
                T > 1
                and under_jax_trace(thr)
                and all(
                    tabs["coeffs"][k].shape == tabs["coeffs"][0].shape for k in range(T)
                )
            ):
                # (under jax.jit, tori with the same modes: one torus's series
                # in a lax.scan over them)
                from ..backend._jax.cond import scan

                out = scan(
                    lambda out, x: (xp.where(ii == x[3], series(0, *x[:3]), out), None),
                    xp.zeros((5, thr.shape[0]), dtype=thr.dtype, device=dev),
                    (xp.stack(tabs["coeffs"]), tabs["e"], tabs["shear"], xp.arange(T)),
                )[0]
            else:
                out = None
                for k in range(T):
                    # (the tori may hold different numbers of modes)
                    vk = series(k, tabs["coeffs"][k], tabs["e"][k], tabs["shear"][k])
                    out = vk if out is None else xp.where(ii == k, vk, out)
            Lz = xp.take(tabs["Lzs"], ii)
            Om = xp.take(tabs["Om"], ii, axis=0)
        R, z, pR, pz, dphi = (out[c] for c in range(5))
        xv = tuple(xp.reshape(o, shape) for o in (R, pR, Lz / R, z, pz, thp + dphi))
        if scalar:
            return xv + tuple(Om[0, c] for c in range(3))
        return xv + tuple(xp.reshape(Om[:, c], shape) for c in range(3))

    def _bk_Freqs(self, xp, jr, jphi, jz):
        """_Freqs in jax/torch"""
        scalar = all(len(getattr(t, "shape", ())) == 0 for t in (jr, jphi, jz))
        (jr, jphi, jz), shape, tabs = self._bk_inputs(xp, jr, jphi, jz)
        if self._interp:
            W = self._family_weights(jr, jphi, jz, xp)
            Om = self._family_tori(W, xp=xp, fam=tabs["family"])[1]
        else:
            Om = xp.take(tabs["Om"], self._bk_match(xp, tabs, jr, jphi, jz), axis=0)
        if scalar:
            return tuple(Om[0, c] for c in range(3))
        return tuple(xp.reshape(Om[:, c], shape) for c in range(3))

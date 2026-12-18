###############################################################################
# actionAngleLiftInverse.py: the tori of a general axisymmetric potential for
#   the inverse action-angle transformation: the torus with given actions is the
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
import numpy

from ..backend import (
    as_numpy,
    asarray_on_device,
    device_of,
    has_concrete_truth_value,
    lazy_cond,
)
from ..backend._namespaces import is_backend_array, set_at, stop_gradient
from ..backend.linalg import generalized_eig
from ..backend.optimize import iterate_bracket, iterate_to_fixed_point
from ..potential import (
    evaluateR2derivs,
    evaluateRforces,
    evaluateRzderivs,
    evaluatez2derivs,
    evaluatezforces,
)


def _shear(g, tau, deriv=False, xp=numpy):
    """The shear g(tau) = g[0] sin(tau) + g[1] sin(2 tau) of the vertical
    angle, or its derivative"""
    if deriv:
        return g[0] * xp.cos(tau) + 2.0 * g[1] * xp.cos(2.0 * tau)
    return g[0] * xp.sin(tau) + g[1] * xp.sin(2.0 * tau)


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
        ir = numpy.argsort(nr[:, 0])[
            self.Nr // 2 - 2 * self.Mr : self.Nr // 2 + 2 * self.Mr + 1
        ]
        iz = numpy.flatnonzero(numpy.fabs(nz[0]) <= 2 * self.Mz)
        self._modes, self._nsolve = {} if xp is numpy else None, nr[ir, 0]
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
        ) = (
            on(a)
            for a in (
                tr,
                tz,
                c,
                dg,
                nr,
                nz,
                keep,
                ir,
                iz,
                kr,
                kz,
                numpy.zeros((self.Nr, self.Nz), dtype="complex"),
                tr_,
                tz_,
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
        F = xp.fft.fft2(f)
        dz = xp.real(xp.fft.ifft2(1j * self.nz * F))
        return (xp.real(xp.fft.ifft2(1j * self.nr * F)) - self._dg * dz) / self.c, dz

    def mean(self, f):
        """The average of f[..., Nr, Nz] over the torus, uniform in the angles"""
        return self.xp.mean(f * self.c, axis=(-2, -1))

    def trunc(self, f):
        """f with only the modes that the torus holds"""
        xp = self.xp
        return xp.real(xp.fft.ifft2(xp.where(self.keep, xp.fft.fft2(f), 0.0)))

    def solve(self, v, Om, cut):
        """u with Omega . du/dtheta = v - <v> and <u> = 0; modes of the
        angles whose divisor is below cut |Omega| are left out"""
        xp = self.xp
        W = xp.take(
            xp.take(
                xp.fft.fft2(self.c * (v - self.mean(v))),
                self._ir,
                axis=-2,
            ),
            self._iz,
            axis=-1,
        )
        lam, X, Xinv = self._radial_modes(Om)
        div = Om[0] * lam[:, None] + Om[1] * xp.take(self.nz, self._iz, axis=1)
        ok = xp.abs(div) > cut * xp.hypot(Om[0], Om[1])
        U = set_at(
            xp,
            self._U0,
            (self._ir[:, None], self._iz[None, :]),
            X @ xp.where(ok, (Xinv @ W) / xp.where(ok, 1j * div, 1.0), 0.0),
        )
        u = xp.real(xp.fft.ifft2(U))
        return u - self.mean(u)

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
        return self.xp.stack(
            [
                K[2],
                K[3],
                self._pot(evaluateRforces, K) + self.Lz**2 / K[0] ** 3,
                self._pot(evaluatezforces, K),
            ]
        )

    def tangent(self, K):
        """dK/dtheta as [4, 2, Nr, Nz]"""
        xp = self.xp
        return xp.stack([xp.stack(self.G.d(K[c])) for c in range(4)])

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

    def error(self, K, Om):
        """rms of the kept modes of X_H(K) - Omega . dK/dtheta, relative to
        the rms flow"""
        xp = self.xp
        D, X = self.tangent(K), self.flow(K)
        E = self.G.trunc(X - Om[0] * D[:, 0] - Om[1] * D[:, 1])
        return xp.sqrt(
            self.G.mean(xp.sum(E**2, axis=0)) / self.G.mean(xp.sum(X**2, axis=0))
        )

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

    def step(self, K, Om, J, cut):
        """One Newton step at the actions J -> the corrections of K and of
        the frequencies"""
        xp, G = self.xp, self.G
        D, N, T = self.torsion(K, Om)
        E = self.flow(K) - Om[0] * D[:, 0] - Om[1] * D[:, 1]
        ED = -xp.stack([_symp(N[:, i], E) for i in range(2)])
        EN = xp.stack([_symp(D[:, i], E) for i in range(2)])
        # the normal part moves the torus: its mean is the change of the
        # actions; the tangential part moves the points along it
        eta = xp.stack([G.solve(EN[i], Om, cut) for i in range(2)])
        eta = eta + (J - self.actions(K))[:, None, None]
        rhs = xp.einsum("ij...,j...->i...", T, eta) + ED
        dOm = G.mean(rhs)
        xi = xp.stack([G.solve(rhs[i], Om, cut) for i in range(2)])
        dK = xp.einsum("ci...,i...->c...", D, xi) + xp.einsum(
            "ci...,i...->c...", N, eta
        )
        return dK, dOm

    def lift(self, K0, J, tol, maxiter, cut):
        """Newton's iteration from the torus K0 at the actions J -> K, the
        frequencies, and the invariance errors of the iterates. A step that does not lower the error by a tenth is
        halved, down to a quarter. The iteration stops when the error is
        below tol, when no step lowers it, or after maxiter steps"""
        if self.xp is not numpy:
            return self._lift_backend(K0, J, tol, maxiter, cut)
        K = self.G.trunc(K0)
        Om = self.frequencies(K)
        errs = [self.error(K, Om)]
        for _ in range(maxiter):
            if errs[-1] < tol:
                break
            dK, dOm = self.step(K, Om, J, cut)
            for alpha in (1.0, 0.5, 0.25):
                Kn, Omn = self.G.trunc(K + alpha * dK), Om + alpha * dOm
                with numpy.errstate(all="ignore"):
                    # (a step that leaves the potential's domain gives nan)
                    en = self.error(Kn, Omn)
                if en < 0.9 * errs[-1]:
                    break
            else:
                break
            K, Om = Kn, Omn
            errs.append(en)
        return K, Om, numpy.array(errs)

    def _lift_backend(self, K0, J, tol, maxiter, cut):
        """lift in jax/torch: the iteration on derivative-free iterates (a
        while_loop under a jax trace), then one Newton step with no value,
        which gives the torus's derivatives in the potential's parameters
        and in the actions (Newton's map is stationary at its solution).
        Under a trace the errors are padded with NaN to maxiter + 1"""
        xp, G = self.xp, self.G
        sJ = stop_gradient(J)
        K = G.trunc(stop_gradient(K0))
        Om = stop_gradient(self.frequencies(K))
        n = K.shape[0] * K.shape[1] * K.shape[2]
        steps = asarray_on_device(xp, numpy.arange(maxiter + 1.0), device_of(K))

        # the state: K, Omega, the error, whether done, the number of steps,
        # and the errors of the iterates
        def pack(K, Om, e, done, it, errs):
            return _concat(xp)(
                [xp.reshape(K, (-1,)), Om, xp.stack([e, done, it]), errs]
            )

        def step(s):
            K, Om, e = xp.reshape(s[:n], (4, G.Nr, G.Nz)), s[n : n + 2], s[n + 2]
            it, errs = s[n + 4], s[n + 5 :]
            dK, dOm = self.step(K, Om, sJ, cut)

            def trial(alphas):
                # the first of the shortened steps that lowers the error by
                # a tenth (else the last)
                Kn, Omn = G.trunc(K + alphas[0] * dK), Om + alphas[0] * dOm
                en = self.error(Kn, Omn)
                if len(alphas) == 1:
                    return Kn, Omn, en
                return lazy_cond(
                    xp, en < 0.9 * e, lambda: (Kn, Omn, en), lambda: trial(alphas[1:])
                )

            Kn, Omn, en = trial((1.0, 0.5, 0.25))
            # no step that lowers the error (or that stays in the potential's
            # domain) ends the iteration at the last iterate
            ok = en < 0.9 * e
            return stop_gradient(
                xp.where(
                    ok,
                    pack(
                        Kn,
                        Omn,
                        en,
                        xp.astype(en < tol, en.dtype),
                        it + 1.0,
                        xp.where(steps == it + 1.0, en, errs),
                    ),
                    pack(K, Om, e, xp.ones_like(e), it, errs),
                )
            )

        e0 = stop_gradient(self.error(K, Om))
        s = iterate_to_fixed_point(
            step,
            pack(
                K,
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
        K, Om, errs = xp.reshape(s[:n], (4, G.Nr, G.Nz)), s[n : n + 2], s[n + 5 :]
        if has_concrete_truth_value(s[n + 4]):
            errs = errs[: int(as_numpy(s[n + 4])) + 1]
        dK, dOm = self.step(K, Om, J, cut)
        return (
            K + G.trunc(dK - stop_gradient(dK)),
            Om + (dOm - stop_gradient(dOm)),
            errs,
        )

    def derivatives(self, K, Om, cut):
        """The derivatives of the torus K and of its frequencies with
        respect to (J_R, L_z, J_z): dK as [3, 4, Nr, Nz] and the Hessian
        dOmega_i / dJ_j of the Hamiltonian in the actions in the order
        (R, phi, z). A change of an action moves the torus along its
        normal vectors by a constant; a change of L_z changes the flow.
        Each is one linearized invariance equation"""
        xp, G = self.xp, self.G
        D, N, T = self.torsion(K, Om)
        dK, hess = [], []
        for i in (0, None, 1):
            if i is None:
                zero = 0.0 * K[0]
                dX = xp.stack([zero, zero, 2.0 * self.Lz / K[0] ** 3, zero])
                eta = xp.stack([G.solve(_symp(D[:, j], dX), Om, cut) for j in range(2)])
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
            xi = xp.stack([G.solve(rhs[j], Om, cut) for j in range(2)])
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

    def azimuth(self, K, Om, cut):
        """Omega_phi = <L_z / R^2> and the periodic part of phi - theta_phi"""
        rate = self.Lz / K[0] ** 2
        return self.G.mean(rate), self.G.solve(rate, Om, cut)

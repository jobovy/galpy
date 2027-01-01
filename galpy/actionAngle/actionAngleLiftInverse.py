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
import contextlib
import warnings
from math import gcd

import numpy
from numpy.polynomial import chebyshev
from scipy import integrate, interpolate, linalg, optimize

from ..potential import (
    evaluatePotentials,
    evaluateR2derivs,
    evaluateRforces,
    evaluateRzderivs,
    evaluatez2derivs,
    evaluatezforces,
    rl,
)
from ..potential.Potential import _check_potential_list_and_deprecate
from ..util import conversion, galpyWarning, galpyWarningVerbose
from .actionAngleInverse import actionAngleInverse
from .actionAngleStaeckel import estimateDeltaStaeckel
from .actionAngleStaeckelInverse import actionAngleStaeckelInverse


def _shear(g, tau, deriv=False):
    """The shear g(tau) = g[0] sin(tau) + g[1] sin(2 tau) of the vertical
    angle, or its derivative"""
    if deriv:
        return g[0] * numpy.cos(tau) + 2.0 * g[1] * numpy.cos(2.0 * tau)
    return g[0] * numpy.sin(tau) + g[1] * numpy.sin(2.0 * tau)


def _window(x, deriv=False):
    """A smooth step in |x|: zero at 0, exactly one from 1 on, and
    infinitely differentiable; with deriv also its derivative with respect
    to |x|"""
    x = numpy.clip(numpy.abs(x), 0.0, 1.0)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        up, down = numpy.exp(-1.0 / x), numpy.exp(-1.0 / (1.0 - x))
        w = up / (up + down)
        if not deriv:
            return w
        dw = w * (1.0 - w) * (1.0 / x**2 + 1.0 / (1.0 - x) ** 2)
    return w, numpy.where((x > 0.0) & (x < 1.0), dw, 0.0)


def _fit_orbit(orbit, e, shear, maxmodes, tol=1e-6):
    """The torus of an orbit (a _SeedOrbit that starts at a pericenter in
    the plane z = 0, moving up) as a Fourier series in the radial anomaly
    tau and the sheared vertical angle zeta = theta_z - g(tau) -> the
    frequencies (Omega_R, Omega_z), the coefficients [4, radial modes,
    vertical modes] of (R, z, p_R, p_z), the mode numbers of both, and the
    rms residual of the fit; None when the orbit does not cross the lines
    of the fit in turn. The frequencies are those of the largest lines of r(t) and z(t), which are located next
    to the mean rates of the apocenters and of the upward crossings of the
    plane; the series is a least-squares fit in tau on each of a set of
    lines of constant zeta, which the orbit crosses once per vertical
    period, and a Fourier transform over the lines. The modes of each
    angle are doubled, up to maxmodes, while the outer quarter of them is
    above tol relative to the largest"""
    tc = orbit.section(2048)[0]
    ts = numpy.linspace(0.0, tc[-1], 64 * len(tc) + 1)
    X = orbit._xv(ts)
    r = numpy.hypot(X[0], X[1])
    ka = numpy.flatnonzero((r[1:-1] > r[:-2]) & (r[1:-1] >= r[2:])) + 1
    win = numpy.sin(numpy.pi * numpy.arange(len(ts)) / (len(ts) - 1)) ** 4

    def line(x, period):
        x = (x - x.mean()) * win
        om = 2.0 * numpy.pi / period
        return optimize.minimize_scalar(
            lambda o: -numpy.abs((x * numpy.exp(-1j * o * ts)).sum()),
            bounds=(om - 6.0 / ts[-1], om + 6.0 / ts[-1]),
            method="bounded",
            options=dict(xatol=1e-13 * om),
        ).x

    Oz = line(X[1], numpy.polyfit(numpy.arange(len(tc)), tc, 1)[0])
    Or = line(r, numpy.polyfit(numpy.arange(len(ka)), ts[ka], 1)[0])
    bound = numpy.fabs(_shear(shear, numpy.linspace(0.0, 2.0 * numpy.pi, 257))).max()
    Mr, Np = 32, 64
    while True:
        # the times at which the orbit is on the lines zeta = 2 pi j / Np,
        # over enough vertical periods to cover the radial anomaly
        nl = int(4 * (2 * Mr + 1) / max(1.0 - e, 0.25))
        target = (
            2.0 * numpy.pi * numpy.add.outer(numpy.arange(nl), numpy.arange(Np) / Np)
        )
        t = target / Oz
        for _ in range(8):
            tau = _anomaly(e, Or * t)
            t = t - (Oz * t - _shear(shear, tau) - target) / (
                Oz - _shear(shear, tau, deriv=True) * Or / (1.0 - e * numpy.cos(tau))
            )
        if not numpy.fabs(Oz * t - target).max() < 2.0 * bound + 1e-8:
            # the orbit does not cross the lines one after the other (the
            # iteration for the times then runs away)
            return None
        X = orbit._xv(t.ravel()).reshape((4,) + t.shape)
        k = numpy.arange(-Mr, Mr + 1)
        C = numpy.empty((4, 2 * Mr + 1, Np), dtype="complex")
        res = numpy.empty(X.shape)
        for j in range(Np):
            A = numpy.exp(1j * numpy.outer(_anomaly(e, Or * t[:, j]), k))
            C[:, :, j] = linalg.lstsq(
                A, X[:, :, j].T.astype("complex"), lapack_driver="gelsy"
            )[0].T
            res[:, :, j] = (numpy.einsum("lk,ck->cl", A, C[:, :, j]) - X[:, :, j]).real
        res = numpy.sqrt((res**2).mean())
        c = numpy.fft.fft(C, axis=2) / Np
        m = numpy.fft.fftfreq(Np, 1.0 / Np)
        a = numpy.abs(c)
        tails = (
            a[:, numpy.fabs(k) > 0.75 * Mr].max() / a.max(),
            a[:, :, numpy.fabs(m) > 0.375 * Np].max() / a.max(),
        )
        new = tuple(
            min(2 * n, mx) if tail > tol else n
            for n, mx, tail in zip((Mr, Np), (maxmodes[0], 4 * maxmodes[1]), tails)
        )
        if new == (Mr, Np):
            return numpy.array([Or, Oz]), c, k, m, res
        Mr, Np = new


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
    solve of Omega . du/dtheta = v"""

    def __init__(self, nmodes, oversample, e=0.0, shear=(0.0, 0.0)):
        self.Mr, self.Mz = nmodes
        self.Nr, self.Nz = oversample[0] * self.Mr, oversample[1] * self.Mz
        self.e, self.shear = e, tuple(shear)
        tau, zeta = numpy.meshgrid(
            2.0 * numpy.pi * numpy.arange(self.Nr) / self.Nr,
            2.0 * numpy.pi * numpy.arange(self.Nz) / self.Nz,
            indexing="ij",
        )
        self.tr = tau - e * numpy.sin(tau)
        self.tz = zeta + _shear(self.shear, tau)
        self.c = 1.0 - e * numpy.cos(tau)  # dtheta_R / dtau
        self._dg = _shear(self.shear, tau, deriv=True)  # dtheta_z / dtau
        self.nr = numpy.fft.fftfreq(self.Nr, 1.0 / self.Nr)[:, None]
        self.nz = numpy.fft.fftfreq(self.Nz, 1.0 / self.Nz)[None, :]
        # the modes that the torus holds, and those of a correction: twice
        # as many, because a correction multiplies the frame
        self.keep = (numpy.fabs(self.nr) <= self.Mr) & (numpy.fabs(self.nz) <= self.Mz)
        self._ir = numpy.argsort(self.nr[:, 0])
        self._ir = self._ir[numpy.fabs(self.nr[self._ir, 0]) <= 2 * self.Mr]
        self._iz = numpy.flatnonzero(numpy.fabs(self.nz[0]) <= 2 * self.Mz)
        self._modes = {}
        # for the transforms of real functions, which hold half of the
        # vertical modes: the mode numbers of a derivative (that of the
        # highest mode of an even grid is zero) and the modes kept
        half = self.Nz // 2 + 1
        self._dr = numpy.where(2 * numpy.fabs(self.nr) == self.Nr, 0.0, 1j * self.nr)
        self._dz = numpy.where(
            2 * numpy.fabs(self.nz) == self.Nz, 0.0, 1j * numpy.fabs(self.nz)
        )[:, :half]
        self._keep = self.keep[:, :half]
        self._phases = ((), None)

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
        ratio = Om[0] / Om[1] if any(self.shear) else 0.0
        if ratio not in self._modes:
            nsolve = len(self._ir)
            band = [
                1.0,
                -0.5 * (self.e + ratio * self.shear[0]),
                -ratio * self.shear[1],
            ]
            B = sum(
                b * (numpy.eye(nsolve, k=k) + numpy.eye(nsolve, k=-k)) / (1 + (k == 0))
                for k, b in enumerate(band)
            )
            N = numpy.diag(self.nr[self._ir, 0])
            try:
                lam, X = linalg.eigh(N, B)
                self._modes = {ratio: (lam, X, X.T)}
            except linalg.LinAlgError:
                lam, X = linalg.eig(N, B)
                self._modes = {ratio: (lam, X, numpy.linalg.inv(B @ X))}
        return self._modes[ratio]

    def d(self, f):
        """(df/dtheta_R, df/dtheta_z)"""
        F = numpy.fft.rfft2(f)
        dz = numpy.fft.irfft2(self._dz * F, s=f.shape[-2:])
        dr = numpy.fft.irfft2(self._dr * F, s=f.shape[-2:])
        return (dr - self._dg * dz) / self.c, dz

    def mean(self, f):
        """The average of f[..., Nr, Nz] over the torus, uniform in the angles"""
        return (f * self.c).mean(axis=(-2, -1))

    def trunc(self, f):
        """f with only the modes that the torus holds"""
        return numpy.fft.irfft2(
            numpy.where(self._keep, numpy.fft.rfft2(f), 0.0), s=f.shape[-2:]
        )

    def without(self, f, modes):
        """f[..., Nr, Nz] without the Fourier modes (n_R, n_z) of the angles
        in modes and their conjugates"""
        modes = tuple(modes)
        if modes and self._phases[0] != modes:
            # (the same modes are taken out many times in a row)
            self._phases = (
                modes,
                [numpy.exp(1j * (n * self.tr + m * self.tz)) for n, m in modes],
            )
        for ph in self._phases[1] if modes else ():
            f = f - 2.0 * (self.mean(f * numpy.conj(ph))[..., None, None] * ph).real
        return f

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
        are tied fully, whatever their divisor. With restore, a list of
        (n_R, n_z, k, s), the mode (n_R, n_z), which is k times the
        primitive mode of its resonance, is instead divided by i k |Omega|
        and multiplied by s: by its divisor without the distance of the
        resonance n . Omega / |Omega| / k, which then enters as 1 / s"""
        W = numpy.fft.fft2(self.c * self.without(v - self.mean(v), drop))[
            self._ir[:, None], self._iz[None, :]
        ]
        lam, X, Xinv = self._radial_modes(Om)
        div = Om[0] * lam[:, None] + Om[1] * self.nz[:, self._iz]
        size = numpy.hypot(*Om)
        if band is None:
            ok = numpy.abs(div) > cut * size
            a = numpy.where(ok, (Xinv @ W) / numpy.where(ok, 1j * div, 1.0), 0.0)
            n, m = numpy.rint(lam)[:, None], self.nz[:, self._iz]
            for nn, mm, k, fac in restore or ():
                for sign in (1.0, -1.0):
                    a = numpy.where(
                        (n == sign * nn) & (m == sign * mm),
                        sign * fac * (Xinv @ W) / (1j * k * size),
                        a,
                    )
        else:
            w = _window(div / band / size)
            n, m = numpy.rint(lam)[:, None], self.nz[:, self._iz]
            for a, b in pinned:
                w = numpy.where(((n == a) & (m == b)) | ((n == -a) & (m == -b)), 0.0, w)
            a = w * (Xinv @ W)
            if tied is not None:
                a -= (
                    (1.0 - w)
                    * size
                    * numpy.linalg.solve(
                        X,
                        numpy.fft.fft2(tied - self.mean(tied))[
                            self._ir[:, None], self._iz[None, :]
                        ],
                    )
                )
            a /= w * 1j * div + (1.0 - w) * size
        U = numpy.zeros((self.Nr, self.Nz), dtype="complex")
        U[self._ir[:, None], self._iz[None, :]] = X @ a
        u = numpy.fft.ifft2(U).real
        return self.without(u - self.mean(u), drop)

    def coefficients(self, f):
        """The Fourier coefficients in (tau, zeta) of the kept modes of f[..., Nr, Nz], as
        [..., 2 Mr + 1, 2 Mz + 1] in the order of fftfreq"""
        F = numpy.fft.fft2(f) / (self.Nr * self.Nz)
        ir = numpy.flatnonzero(numpy.fabs(self.nr[:, 0]) <= self.Mr)
        iz = numpy.flatnonzero(numpy.fabs(self.nz[0]) <= self.Mz)
        return F[..., ir[:, None], iz[None, :]], self.nr[ir, 0], self.nz[0, iz]

    def tails(self, K):
        """The largest amplitude among the outer quarter of the radial and
        of the vertical modes that the torus K holds, relative to the
        largest amplitude of all"""
        F, nr, nz = self.coefficients(K)
        F = numpy.abs(F).max(axis=0)
        return (
            F[numpy.fabs(nr) > 0.75 * self.Mr].max() / F.max(),
            F[:, numpy.fabs(nz) > 0.75 * self.Mz].max() / F.max(),
        )

    def resample(self, K, grid):
        """The torus K on another grid with the same anomaly and shear"""
        F, nr, nz = self.coefficients(K)
        F2 = numpy.zeros(K.shape[:-2] + (grid.Nr, grid.Nz), dtype="complex")
        F2[..., nr.astype("int")[:, None], nz.astype("int")[None, :]] = F
        return numpy.fft.ifft2(F2).real * grid.Nr * grid.Nz


def _anomaly(e, th):
    """The anomaly tau at the radial angles th = tau - e sin(tau) (Kepler's
    equation)"""
    tau = th + e * numpy.sin(th)
    for _ in range(50):
        tau -= (tau - e * numpy.sin(tau) - th) / (1.0 - e * numpy.cos(tau))
    return tau


def _fourier_sum(F, er, ez):
    """sum_ij F[c, i, j] er[t, i] ez[t, j] as [c, t]: the series of one
    torus at the points t, a matrix product for the radial factors and
    then a sum over the vertical ones"""
    part = (er @ F.transpose((1, 0, 2)).reshape((F.shape[1], -1))).reshape(
        (len(er), F.shape[0], F.shape[2])
    )
    return numpy.einsum("tcj,tj->ct", part, ez)


def _island(n, h, Om, T):
    """The divisor |n . Omega| of the resonance n = (n_R, n_z) in units of
    the half-width of its island, 2 sqrt(2 |h| |n^T T n|), with h the
    Fourier coefficient of the Hamiltonian that drives it and T the
    derivative of the frequencies (Omega_R, Omega_z) with respect to the
    actions"""
    nv = numpy.array(n, dtype="float")
    with numpy.errstate(divide="ignore"):
        return numpy.fabs(nv @ Om) / (
            2.0 * numpy.sqrt(2.0 * numpy.abs(h) * numpy.fabs(nv @ T @ nv))
        )


def _symp(a, b):
    """a^T J b for phase-space vectors a, b = (q, p) on the grid"""
    return a[0] * b[2] + a[1] * b[3] - a[2] * b[0] - a[3] * b[1]


class _LiftedTorus:
    """One torus of an axisymmetric potential at fixed L_z: the Newton
    iteration on the invariance equation and the lifted torus's Fourier
    series"""

    def __init__(self, pot, Lz, grid):
        self.pot, self.Lz, self.G = pot, Lz, grid
        # the flow and the tangent vectors of the last torus: an iteration
        # asks for those of each iterate more than once
        self._last = {}

    def _memo(self, name, K, func):
        if self._last.get(name, (None,))[0] is not K:
            self._last[name] = (K, func(K))
        return self._last[name][1]

    def _pot(self, func, K):
        return numpy.asarray(
            func(self.pot, K[0].ravel(), K[1].ravel(), use_physical=False)
        ).reshape(K[0].shape)

    def flow(self, K):
        """X_H(K) = (p_R, p_z, F_R + L_z^2 / R^3, F_z)"""
        return self._memo(
            "flow",
            K,
            lambda K: numpy.array(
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
        return self._memo(
            "tangent", K, lambda K: numpy.array([self.G.d(K[c]) for c in range(4)])
        )

    def actions(self, K):
        """(J_R, J_z) = <p . dq/dtheta>"""
        D = self.tangent(K)
        return numpy.array(
            [self.G.mean(K[2] * D[0, i] + K[3] * D[1, i]) for i in range(2)]
        )

    def frequencies(self, K):
        """The frequencies that minimize the invariance error of K"""
        D, X = self.tangent(K), self.flow(K)
        A = numpy.einsum("ciab,cjab,ab->ij", D, D, self.G.c)
        return numpy.linalg.solve(A, numpy.einsum("ciab,cab,ab->i", D, X, self.G.c))

    def frame(self, D):
        """The conjugate normal vectors N = -J M D (D^T M D)^-1 of the
        tangent vectors D, with (D^T M D)^-1, J M D, and the diagonal of M.
        The metric M weighs positions and momenta by the inverse of the
        mean squares of their tangent vectors, so that the frame does not
        depend on the units of length and velocity (with M = 1 the frame
        degenerates for tori much smaller or larger than the unit of
        length)"""
        G = self.G
        wq = 1.0 / G.mean((D[:2] ** 2).sum(axis=(0, 1)))
        wp = 1.0 / G.mean((D[2:] ** 2).sum(axis=(0, 1)))
        w = numpy.array([wq, wq, wp, wp])[:, None, None, None]
        MD = w * D
        gram = numpy.einsum("ci...,cj...->ij...", D, MD)
        ginv = numpy.array([[gram[1, 1], -gram[0, 1]], [-gram[1, 0], gram[0, 0]]]) / (
            gram[0, 0] * gram[1, 1] - gram[0, 1] * gram[1, 0]
        )
        JD = numpy.array([MD[2], MD[3], -MD[0], -MD[1]])
        return -numpy.einsum("ci...,ij...->cj...", JD, ginv), ginv, JD, w

    def error(self, K, Om, drop=()):
        """rms of the kept modes of X_H(K) - Omega . dK/dtheta, relative to
        the rms flow; the terms in drop, which the iteration leaves in
        place, do not count"""
        D, X = self.tangent(K), self.flow(K)
        E = X - Om[0] * D[:, 0] - Om[1] * D[:, 1]
        if drop:
            # they are modes of the error's components in the torus's frame
            N = self.frame(D)[0]
            for F, sign in ((D, -1.0), (N, 1.0)):
                other = N if F is D else D
                comp = sign * numpy.array([_symp(other[:, i], E) for i in range(2)])
                E = E - numpy.einsum(
                    "ci...,i...->c...", F, comp - self.G.without(comp, drop)
                )
        E = self.G.trunc(E)
        return numpy.sqrt(
            self.G.mean((E**2).sum(axis=0)) / self.G.mean((X**2).sum(axis=0))
        )

    def terms(self, K, modes):
        """The Fourier coefficients h_n of the Hamiltonian on the torus K
        for the modes n = (n_R, n_z) of the angles in modes (they vanish on
        an invariant torus)"""
        H = 0.5 * (K[2] ** 2 + K[3] ** 2 + self.Lz**2 / K[0] ** 2) + self._pot(
            evaluatePotentials, K
        )
        H = H - self.G.mean(H)
        return numpy.array(
            [
                self.G.mean(H * numpy.exp(-1j * (n * self.G.tr + m * self.G.tz)))
                for n, m in modes
            ]
        )

    def resonances(self, K, Om, Tm, nmax=12):
        """The resonances n = (n_R, n_z) up to order nmax that are active
        at the torus K: those with |n . Omega| below the half-width of the
        resonance's island, 2 sqrt(2 |h_n| |n^T <T> n|), with h_n the
        Fourier coefficient of the Hamiltonian on K (the term that drives
        the resonance) and <T> = Tm the derivative of the frequencies with
        respect to the actions"""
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
            for n, h in zip(modes, self.terms(K, modes))
            if _island(n, h, Om, Tm) < 1.0
        ]

    def torsion(self, K, Om):
        """The tangent vectors D, the conjugate normal vectors N, and the
        torsion T = N^T Hess(H) N + N^T J (Omega . dN/dtheta) of the torus
        K, whose average is the derivative of the frequencies with respect
        to the actions"""
        G = self.G
        D = self.tangent(K)
        N, ginv, JD, w = self.frame(D)
        # Omega . dN/dtheta from the derivatives of D, which the grid
        # resolves (N itself is not a trigonometric polynomial)
        dD = numpy.array([[G.d(D[c, i]) for i in range(2)] for c in range(4)])
        dOD = Om[0] * dD[:, :, 0] + Om[1] * dD[:, :, 1]
        dgram = numpy.einsum("ci...,cj...->ij...", dOD, w * D)
        dginv = -numpy.einsum(
            "ij...,jk...,kl...->il...", ginv, dgram + numpy.swapaxes(dgram, 0, 1), ginv
        )
        MdOD = w * dOD
        JdD = numpy.array([MdOD[2], MdOD[3], -MdOD[0], -MdOD[1]])
        dON = -numpy.einsum("ci...,ij...->cj...", JdD, ginv) - numpy.einsum(
            "ci...,ij...->cj...", JD, dginv
        )
        HRR = self._pot(evaluateR2derivs, K) + 3.0 * self.Lz**2 / K[0] ** 4
        HRz = self._pot(evaluateRzderivs, K)
        Hzz = self._pot(evaluatez2derivs, K)
        HN = numpy.array([HRR * N[0] + HRz * N[1], HRz * N[0] + Hzz * N[1], N[2], N[3]])
        T = numpy.array(
            [
                [
                    (N[:, i] * HN[:, j]).sum(axis=0) + _symp(N[:, i], dON[:, j])
                    for j in range(2)
                ]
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
        G = self.G
        D, N, T = self.torsion(K, Om)
        E = self.flow(K) - Om[0] * D[:, 0] - Om[1] * D[:, 1]
        ED = -numpy.array([_symp(N[:, i], E) for i in range(2)])
        EN = numpy.array([_symp(D[:, i], E) for i in range(2)])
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
        eta = numpy.array(
            [G.solve(EN[i], Om, cut, drop, band, tied[0][i], pinned) for i in range(2)]
        )
        if lagrangian:
            # eta = (-d psi / d theta_z, d psi / d theta_R) changes
            # omega(D_R, D_z) by the Laplacian of psi
            L = _symp(D[:, 0], D[:, 1])
            for n, m in drop:
                ph = numpy.exp(1j * (n * G.tr + m * G.tz))
                psi = -G.mean(L * numpy.conj(ph)) / (n * n + m * m) * ph
                eta[0] += 2.0 * (-1j * m * psi).real
                eta[1] += 2.0 * (1j * n * psi).real
        eta += (J - self.actions(K))[:, None, None]
        rhs = numpy.einsum("ij...,j...->i...", T, eta) + ED
        dOm = G.mean(rhs)
        xi = numpy.array(
            [G.solve(rhs[i], Om, cut, drop, band, tied[1][i], pinned) for i in range(2)]
        )
        dK = numpy.einsum("ci...,i...->c...", D, xi) + numpy.einsum(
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

    def lift_tied(self, K0, ref, J, tol, maxiter, band, pinned=(), depth=8):
        """The iteration of lift from K0 with the modes whose divisor lies
        within band |Omega| of zero, and the modes in pinned, tied to those
        of the torus ref (see _TorusGrid.solve) -> K, the frequencies, the invariance errors of
        the iterates, and the sizes of the steps (rms over the torus
        relative to the rms of ref). Near a resonance the invariance error
        does not go to zero, and the iteration is that of a fixed point,
        accelerated with the last depth steps while these shrink slowly
        (Anderson, 1965); it stops
        when a step is smaller than tol or after maxiter steps, and, when
        a step is as large as the torus itself or not finite (the
        iteration diverges), at the iterate with the smallest step"""
        G = self.G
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
        than tol, when the steps grow, after three steps in a row that are
        not smaller than 0.9 times the smallest one before them, or after
        maxiter steps"""
        G = self.G
        scale = numpy.sqrt(G.mean((K**2).sum(axis=0)))
        errs, xs, fs, best = [self.error(K, Om, drop)], [], [], (numpy.inf, K, Om)
        stalled = 0
        for _ in range(maxiter):
            dK, dOm, _ = self.step(K, Om, J, cut, drop, lagrangian=True)
            dK = G.trunc(dK)
            size = numpy.sqrt(G.mean((dK**2).sum(axis=0))) / scale
            # (steps that stop shrinking have reached their floor: further
            # ones only move the torus along the directions that the
            # equation leaves free, by rounding)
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

    def restoration(self, K, Om, J, cut, pinned):
        """The torus one Newton step from the torus K with the tied modes
        pinned, as a function of the distances d_b = n_b . Omega / |Omega|
        of the resonances b (the primitive modes n_b of those in pinned)
        from the torus: the step is a polynomial of second degree in the
        1 / d_b, whose coefficients are smooth functions of the actions
        across the resonances, unlike the step itself -> the resonances,
        their pairs, and the terms as (torus with phi - theta_phi [5, Nr,
        Nz], frequencies (R, phi, z)): the term without a resonance, those
        of each 1 / d_b, those of each 1 / d_b^2, and those of each pair
        1 / d_b / d_c"""
        G = self.G
        prim = [(n // gcd(n, abs(m)), m // gcd(n, abs(m))) for n, m in pinned]
        bases = sorted(set(prim))
        pairs = [(b, c) for b in range(len(bases)) for c in range(b + 1, len(bases))]
        D, N, T = self.torsion(K, Om)
        E = self.flow(K) - Om[0] * D[:, 0] - Om[1] * D[:, 1]
        ED = -numpy.array([_symp(N[:, i], E) for i in range(2)])
        EN = numpy.array([_symp(D[:, i], E) for i in range(2)])
        dJ = (J - self.actions(K))[:, None, None]

        def moved(s):
            # the step with the modes of resonance b multiplied by s[b]
            restore = [
                (n, m, gcd(n, abs(m)), s[bases.index(b)])
                for (n, m), b in zip(pinned, prim)
            ]
            eta = (
                numpy.array(
                    [G.solve(EN[i], Om, cut, restore=restore) for i in range(2)]
                )
                + dJ
            )
            rhs = numpy.einsum("ij...,j...->i...", T, eta) + ED
            xi = numpy.array(
                [G.solve(rhs[i], Om, cut, restore=restore) for i in range(2)]
            )
            Kn = K + G.trunc(
                numpy.einsum("ci...,i...->c...", D, xi)
                + numpy.einsum("ci...,i...->c...", N, eta)
            )
            Omn = Om + G.mean(rhs)
            rate = self.Lz / Kn[0] ** 2
            dphi = G.solve(rate, Omn, cut, restore=restore)
            return (
                numpy.concatenate([Kn, dphi[None]]),
                numpy.array([Omn[0], G.mean(rate), Omn[1]]),
            )

        def combine(terms):
            return tuple(sum(c * t[i] for c, t in terms) for i in range(2))

        unit = numpy.eye(len(bases))
        zero = moved(0.0 * unit[0])
        plus = [moved(e) for e in unit]
        minus = [moved(-e) for e in unit]
        first = [combine([(0.5, p), (-0.5, q)]) for p, q in zip(plus, minus)]
        second = [
            combine([(0.5, p), (0.5, q), (-1.0, zero)]) for p, q in zip(plus, minus)
        ]
        cross = [
            combine(
                [(1.0, moved(unit[b] + unit[c])), (-1.0, zero)]
                + [(-1.0, t[i]) for t in (first, second) for i in (b, c)]
            )
            for b, c in pairs
        ]
        return bases, pairs, [zero] + first + second + cross

    def derivatives(self, K, Om, cut, drop=(), band=None, pinned=()):
        """The derivatives of the torus K and of its frequencies with
        respect to (J_R, L_z, J_z): dK as [3, 4, Nr, Nz] and the Hessian
        dOmega_i / dJ_j of the Hamiltonian in the actions in the order
        (R, phi, z). A change of an action moves the torus along its
        normal vectors by a constant; a change of L_z changes the flow.
        Each is one linearized invariance equation"""
        G = self.G
        D, N, T = self.torsion(K, Om)
        dK, hess = [], numpy.empty((3, 3))
        for col, i in enumerate((0, None, 1)):
            if i is None:
                dX = numpy.array(
                    [0.0 * K[0], 0.0 * K[0], 2.0 * self.Lz / K[0] ** 3, 0.0 * K[0]]
                )
                eta = numpy.array(
                    [
                        G.solve(_symp(D[:, j], dX), Om, cut, drop, band, None, pinned)
                        for j in range(2)
                    ]
                )
                src = -numpy.array([_symp(N[:, j], dX) for j in range(2)])
            else:
                eta = numpy.zeros((2,) + K[0].shape)
                eta[i] = 1.0
                src = 0.0
            rhs = numpy.einsum("ij...,j...->i...", T, eta) + src
            xi = numpy.array(
                [G.solve(rhs[j], Om, cut, drop, band, None, pinned) for j in range(2)]
            )
            dK.append(
                numpy.einsum("ci...,i...->c...", D, xi)
                + numpy.einsum("ci...,i...->c...", N, eta)
            )
            # Omega_phi = <L_z / R^2>
            hess[::2, col] = G.mean(rhs)
            hess[1, col] = G.mean(
                -2.0 * self.Lz / K[0] ** 3 * dK[-1][0] + (i is None) / K[0] ** 2
            )
        return numpy.array(dK), hess

    def azimuth(self, K, Om, cut, band=None):
        """Omega_phi = <L_z / R^2> and the periodic part of phi - theta_phi"""
        rate = self.Lz / K[0] ** 2
        return self.G.mean(rate), self.G.solve(rate, Om, cut, band=band)


class _ResonantChart:
    """The motion at a resonance n = (n_R, n_z) on the tori of a family that
    leaves the resonance's terms out, at given L_z and fast action
    F = J_z - (n_z / n_R) J_R. At each point of a family torus, the flow of
    the potential is written as rates of the family's actions and angles;
    averaged over the fast angle (theta_z at fixed psi = theta_R +
    (n_z / n_R) theta_z) they are the slow flow of (I = J_R, psi), with
    the rates of the fast angle and of theta_phi along it, and their
    parts that vary with the fast angle are periodic shifts of the
    angles"""

    def __init__(self, aA, n, Lz, F, ngrid):
        fam = aA._family
        NI, NP, NF = ngrid
        self.aA, self.Lz, self.F, self.c = aA, Lz, F, n[1] / n[0]
        # the fast angle closes after this many turns of theta_z at fixed psi
        self.a = abs(n[0]) // numpy.gcd(n[0], n[1])
        NF = NF * self.a
        lo, hi = fam["box"][::2, 0] ** 2, fam["box"][::2, 1] ** 2
        # the part of the line J_z = F + c J_R within the box
        ends = numpy.sort((numpy.array([lo[1], hi[1]]) - F) / self.c)
        pad = 1e-6 * (hi[0] - lo[0])
        self.I = numpy.linspace(
            max(lo[0], ends[0]) + pad, min(hi[0], ends[1]) - pad, NI
        )
        psi = 2.0 * numpy.pi * numpy.arange(NP) / NP
        thf = 2.0 * numpy.pi * self.a * numpy.arange(NF) / NF
        thr = (psi[:, None] - self.c * thf).ravel()
        thz = numpy.tile(thf, NP)
        tau = _anomaly(fam["e"], thr)
        er = fam["weight"] * numpy.exp(1j * fam["n"] * tau[:, None])
        ez = numpy.exp(1j * fam["m"] * (thz - _shear(fam["shear"], tau))[:, None])
        dtau = 1.0 / (1.0 - fam["e"] * numpy.cos(tau))
        dshear = _shear(fam["shear"], tau, deriv=True)
        rates = numpy.empty((NI, 4, NP, NF))
        Ws = aA._family_weights(self.I, Lz + 0.0 * self.I, F + self.c * self.I, True)
        for ii in range(NI):
            C, _, (dCr, dCz) = aA._family_tori(
                Ws[0][ii : ii + 1], (Ws[1][ii : ii + 1], Ws[2][ii : ii + 1])
            )
            R, z, pR, pz, _ = _fourier_sum(C[0], er, ez).real
            # derivatives with respect to (J_R, J_z, theta_R, theta_z)
            dx = numpy.empty((5, 4, len(thr)))
            dx[:, 0] = _fourier_sum(dCr[0], er, ez).real
            dx[:, 1] = _fourier_sum(dCz[0], er, ez).real
            dx[:, 3] = _fourier_sum(C[0], er, ez * 1j * fam["m"]).real
            dx[:, 2] = (
                _fourier_sum(C[0], er * 1j * fam["n"], ez).real - dshear * dx[:, 3]
            ) * dtau
            flow = numpy.array(
                [
                    pR,
                    pz,
                    evaluateRforces(aA._pot, R, z, use_physical=False) + Lz**2 / R**3,
                    evaluatezforces(aA._pot, R, z, use_physical=False),
                ]
            )
            r = numpy.linalg.solve(dx[:4].transpose((2, 0, 1)), flow.T[:, :, None])[
                :, :, 0
            ].T
            # of I, psi, the fast angle, and theta_phi
            rates[ii] = numpy.array(
                [
                    r[0],
                    r[2] + self.c * r[3],
                    r[3],
                    Lz / R**2 - (dx[4] * r).sum(axis=0),
                ]
            ).reshape((4, NP, NF))
        # splines on (I, psi), periodic in psi
        wrap = numpy.arange(-8, NP + 9)
        self._psi = 2.0 * numpy.pi * wrap / NP

        def spline(q):
            return interpolate.RectBivariateSpline(
                self.I, self._psi, q[:, wrap % NP], kx=5, ky=5
            )

        avg = rates.mean(axis=3)
        self._slow = [spline(avg[:, k]) for k in range(4)]
        # the angles' shifts g: psidot dg/dpsi + fastdot dg/dfast = the
        # rates' parts that vary with the fast angle, for each harmonic
        # exp(i j fast)
        self._j = numpy.arange(1, NF // 2)
        cf = numpy.fft.rfft(rates[:, 1:], axis=3)[..., 1 : NF // 2] / NF
        D = numpy.fft.ifft(
            1j
            * numpy.fft.fftfreq(NP, 1.0 / NP)[:, None]
            * numpy.fft.fft(numpy.eye(NP), axis=0),
            axis=0,
        )
        g = numpy.empty_like(cf)
        for ii in range(NI):
            for j in self._j:
                A = avg[ii, 1][:, None] * D + numpy.diag(1j * j / self.a * avg[ii, 2])
                g[ii, :, :, j - 1] = (
                    2.0 * numpy.linalg.solve(A, cf[ii, :, :, j - 1].T).T
                )
        self._shift = [
            [
                (spline(g[:, k, :, j].real), spline(g[:, k, :, j].imag))
                for j in range(len(self._j))
            ]
            for k in range(3)
        ]

    def rates(self, t, y):
        psi = numpy.mod(y[1], 2.0 * numpy.pi)
        return [float(s.ev(y[0], psi)) for s in self._slow]

    def shifts(self, I, psi, fast):
        """The shifts of (psi, the fast angle, theta_phi) at these points"""
        psi = numpy.mod(psi, 2.0 * numpy.pi)
        return [
            sum(
                (
                    (re.ev(I, psi) + 1j * im.ev(I, psi))
                    * numpy.exp(1j * j / self.a * fast)
                ).real
                for j, (re, im) in zip(self._j, shift)
            )
            for shift in self._shift
        ]


@conversion.physical_conversion_actionAngleInverse("Freqs", pop=True)
def _physical_freqs(aA, Om):
    """Frequencies in the units of aA's outputs"""
    return Om


class _ResonantTorus:
    """A torus of the potential at a resonance of a family: the solution of
    the slow flow of a _ResonantChart through (I0, psi0), on which psi
    either circulates or librates (trapped)"""

    def __init__(self, chart, I0, psi0):
        self._chart = chart
        start = [I0, psi0, 0.0, 0.0]
        self._sgn = numpy.sign(chart.rates(0.0, start)[1])
        period = 2.0 * numpy.pi / numpy.fabs(chart.rates(0.0, start)[2])

        def circulated(t, y):
            return y[1] - psi0 - self._sgn * 2.0 * numpy.pi

        def returned(t, y):
            return y[1] - psi0

        circulated.terminal = True
        returned.direction = self._sgn
        self._sol = integrate.solve_ivp(
            chart.rates,
            (0.0, 2000.0 * period),
            start,
            events=(circulated, returned),
            dense_output=True,
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        )
        ends = numpy.append(
            self._sol.t_events[0],
            self._sol.t_events[1][self._sol.t_events[1] > 1e-3 * period],
        )
        if (
            len(ends) == 0
            or self._sol.y[0].min() < chart.I[0]
            or self._sol.y[0].max() > chart.I[-1]
        ):
            raise ValueError(
                "The torus leaves the box of the family of tori, or does not "
                "close (at the edge of the resonance's island)"
            )
        self.trapped = len(self._sol.t_events[0]) == 0
        self._T = ends.min()
        end = self._sol.sol(self._T)
        self._Os = 2.0 * numpy.pi * (1.0 if self.trapped else self._sgn) / self._T
        self._Of, self._Op = end[2] / self._T, end[3] / self._T

    def Freqs(self, **kwargs):
        """
        Return the torus's frequencies.

        Parameters
        ----------
        **kwargs : dict, optional
            use_physical=, ro=, and vo= as for the instance that the torus is from.

        Returns
        -------
        tuple
            (Omega_R, Omega_phi, Omega_z) of a torus that is not trapped; for a trapped torus (Omega_l, Omega_phi, Omega_z): the frequency of the libration, and those of the azimuthal and vertical angles.

        Notes
        -----
        - 2026-12-23 - Written - Bovy (UofT)
        """
        Or = self._Os if self.trapped else self._Os - self._chart.c * self._Of
        return _physical_freqs(self._chart.aA, (Or, self._Op, self._Of), **kwargs)

    def __call__(self, angle1, anglephi, anglez, **kwargs):
        """
        Evaluate the torus.

        Parameters
        ----------
        angle1 : numpy.ndarray
            Radial angle; for a trapped torus the angle of the libration.
        anglephi : numpy.ndarray
            Azimuthal angle.
        anglez : numpy.ndarray
            Vertical angle.

        Returns
        -------
        tuple
            (R, vR, vT, z, vz, phi)

        Notes
        -----
        - 2026-12-23 - Written - Bovy (UofT)
        """
        chart = self._chart
        a1, ap, az = (
            numpy.asarray(a, dtype="float")
            for a in numpy.broadcast_arrays(angle1, anglephi, anglez)
        )
        # the time along the slow solution, within its period
        ts = (a1 if self.trapped else a1 + chart.c * az) / self._Os
        k = numpy.floor(ts / self._T)
        t = ts - k * self._T
        I, psi, fast, phi = self._sol.sol(t.ravel())
        if not self.trapped:
            psi = psi + k.ravel() * self._sgn * 2.0 * numpy.pi
        fast = az.ravel() + fast - self._Of * t.ravel()
        dpsi, dfast, dphi = chart.shifts(I, psi, fast)
        fast = fast + dfast
        out = chart.aA(
            I,
            chart.Lz + 0.0 * I,
            chart.F + chart.c * I,
            psi + dpsi - chart.c * fast,
            ap.ravel() + phi - self._Op * t.ravel() + dphi,
            fast,
            **kwargs,
        )
        return tuple(o.reshape(a1.shape) for o in out)


class actionAngleLiftInverse(actionAngleInverse):
    """Inverse action-angle transformation for a general axisymmetric potential: the potential's own tori, from the tori of its Staeckel approximation by Newton's method on the invariance equation"""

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
        orbit_start=True,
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
            If set, a torus is set up at any actions, also at a resonance: a Fourier mode whose divisor d = n . Omega is within resonance_band times the size of the frequencies of zero is tied to that mode of the torus of the Staeckel approximation, smoothly and fully at d = 0, and no mode is left out (cut is not used). The modes outside the band obey the invariance equation itself, so that away from resonances the torus is that of the potential to within the modes inside the band that it holds; near a resonance it is a torus close to the orbits, and invariance_error tells how far it is from one of the potential; the iteration stops when a step changes the torus by less than ten times tol. For tori from start="staeckel", without resonant_terms unless setup_interp. With setup_interp, the modes (n_R, n_z) up to n_R = 16 whose divisor comes within 2.5 resonance_band of zero at any node are tied at all nodes (resonances returns them), so that the family is smooth across the resonances in its box; its tori are then those of the potential without the terms of these resonances. With setup_interp and resonant_terms as well, each node's torus is taken further, to the torus that satisfies the invariance equation apart from the terms of all multiples of the tied resonances and of those of resonant_terms: on the family's tori the Hamiltonian is then a function of the resonant angles of these resonances alone, to within the interpolation between the nodes, the tied modes are not restored, and a node counts as converged by its invariance error without these terms (nmodes should resolve the vertical angle well; resonances returns the resonances).
        orbit_start : bool, optional
            If True (default), a torus that does not converge from the Staeckel approximation (with automatic modes) is set up from the torus of an integrated orbit, fitted and moved to the actions asked for; this can take minutes for a torus and is announced with a warning. If False, this is skipped and such a torus is returned with the warning of the earlier starts.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2026-12-06 - Written - Bovy (UofT)
        - 2026-12-22 - Added resonance_band - Bovy (UofT)
        - 2026-12-28 - Added orbit_start - Bovy (UofT)
        """
        actionAngleInverse.__init__(self, ro=ro, vo=vo)
        if pot is None:
            raise OSError("Must specify pot= for actionAngleLiftInverse")
        self._pot = _check_potential_list_and_deprecate(pot)
        if jrs is None or Lzs is None or jzs is None:
            raise OSError(
                "Must specify jrs=, Lzs=, and jzs= for actionAngleLiftInverse"
            )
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
        self._interp = setup_interp
        if setup_interp:
            jrs, Lzs, jzs, order = self._family_nodes(jrs, Lzs, jzs, nnodes)
        jrs, Lzs, jzs = numpy.broadcast_arrays(jrs, Lzs, jzs)
        self._jrs, self._Lzs, self._jzs = (
            numpy.array(t, dtype="float").ravel() for t in (jrs, Lzs, jzs)
        )
        if min(self._jrs.min(), self._jzs.min()) <= 0.0:
            raise ValueError(
                "jrs= and jzs= must be positive: tori with J_R = 0 or J_z = 0 "
                "have fewer angles and are not lifted; use a small action "
                "instead (e.g., 1e-6 of L_z)"
            )
        if isinstance(delta, str) and (delta != "fit" or not setup_interp):
            raise ValueError(
                "the only string value delta= accepts is 'fit', for a family of "
                "tori (setup_interp=True); tori from their actions take a rule, "
                "e.g., the delta method of an actionAngleStaeckelInverse family"
            )
        fit = isinstance(delta, str)
        if delta is None or fit or callable(delta):
            delta = [None if fit else delta] * len(self._jrs)
        else:
            delta = numpy.broadcast_to(
                conversion.parse_length(
                    delta
                    if hasattr(delta, "unit")
                    else numpy.asarray(delta, dtype="float"),
                    ro=self._ro,
                ),
                self._jrs.shape,
            )
        # a potential of Staeckel form supplies its own focal length
        try:
            actionAngleStaeckelInverse(
                pot=self._pot, jrs=0.01, Lzs=1.0, jzs=0.01, progressbar=False
            )
            self._staeckel = True
        except OSError:
            self._staeckel = False
        self._nmodes, self._oversample, self._shear = nmodes, oversample, shear
        self._maxmodes, self._mode_tol = maxmodes, mode_tol
        self._tol, self._maxiter, self._cut = tol, maxiter, cut
        self._band, self._orbit_start = resonance_band, orbit_start
        self._pinned = ()
        self._charts = {}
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
        family = start if getattr(start, "_interp", False) else None
        if family is None and start not in ("staeckel", "previous"):
            raise ValueError(
                'start= must be "staeckel", "previous", or a family of tori'
            )
        self._tori, prev, e, modes = [], None, None, None
        if fit:
            delta = [self._fit_delta()] * len(self._jrs)
        if setup_interp:
            # one anomaly and one shear for the family: those of the torus
            # in its middle
            mid = self._family["box"].mean(axis=1) ** 2.0
            mid[1] = self._family["box"][1].mean()
            self._family["delta"], *e = self._start_parameters(*mid, delta[0])
            if callable(delta[0]):
                # the forward transformation's start takes one focal length:
                # that of the potential along the middle torus
                K0 = self._staeckel_torus(*mid, delta[0], _TorusGrid((8, 4), (4, 4)))
                self._family["delta"] = estimateDeltaStaeckel(
                    self._pot, K0[0].ravel(), K0[1].ravel()
                )
            if self._band is not None:
                self._pinned = tuple(
                    sorted(set(self._family_pinned(delta, e)) | set(self._terms))
                )
        for args in zip(self._jrs, self._Lzs, self._jzs, delta):
            if family is not None:
                prev = family._family_state(*args[:3], self._oversample)
            torus, state = self._setup_torus(*args, prev=prev, e=e, nmodes=modes)
            self._tori.append(torus)
            if start == "previous" or (
                setup_interp and not self._terms and self._band is None
            ):
                # (the part of a torus in the terms left out is that of its
                # start: only the Staeckel approximation's is a function of
                # the actions)
                prev = state if state["usable"] else None
            if setup_interp:
                # all tori of a family hold the modes of the first
                modes = (state["G"].Mr, state["G"].Mz)
        if setup_interp:
            self._setup_family(order)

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
        return u[0][a] ** 2.0, u[1][b], u[2][c] ** 2.0, order

    def _family_pinned(self, delta, e):
        """The modes (n_R, n_z) that all tori of a family with
        resonance_band tie to the Staeckel approximation: those up to n_R =
        16 and |n_z| = 32 (n_z even: the potential is symmetric in z) whose
        divisor, at the frequencies of the Staeckel approximation, comes
        within 2.5 resonance_band |Omega| of zero at a node or changes sign
        between nodes (the nodes include the corners of the box). A mode is
        then either tied at all nodes or at none, and the tori vary
        smoothly over the box"""
        G = _TorusGrid((16, 16), (3, 3), *e)
        n, m = numpy.meshgrid(numpy.arange(17), numpy.arange(-32, 33, 2), indexing="ij")
        div = []
        for jr, Lz, jz, d in zip(self._jrs, self._Lzs, self._jzs, delta):
            d = self._start_parameters(jr, Lz, jz, d)[0]
            Om = _LiftedTorus(self._pot, Lz, G).frequencies(
                self._staeckel_torus(jr, Lz, jz, d, G)
            )
            div.append((n * Om[0] + m * Om[1]) / numpy.hypot(*Om))
        div = numpy.array(div)
        near = (div.min(axis=0) < 2.5 * self._band) & (
            div.max(axis=0) > -2.5 * self._band
        )
        near &= (n > 0) | (m > 0)
        return tuple(zip(n[near].tolist(), m[near].tolist()))

    def _left_out(self, G):
        """The terms left out of the tori of a family with resonant_terms
        and resonance_band: all multiples of the tied resonances among the
        modes of the corrections on the grid G, which have twice the modes
        of the torus"""
        prim = {(n // gcd(n, abs(m)), m // gcd(n, abs(m))) for n, m in self._pinned}
        return tuple(
            sorted(
                (k * n, k * m)
                for n, m in prim
                for k in range(1, 2 * max(G.Mr, G.Mz) + 1)
                if k * n <= 2 * G.Mr and abs(k * m) <= 2 * G.Mz
            )
        )

    def _setup_family(self, order):
        """The tables of a family from its tori: Fourier coefficients,
        frequencies, and Hessians at the nodes, in the order of the grid"""
        fam = self._family
        shape = tuple(len(x) for x in fam["x"])
        idx = numpy.empty(shape, dtype="int")
        idx[tuple(numpy.array(order).T)] = numpy.arange(len(order))
        idx = idx.ravel()
        coeffs = numpy.array([t["coeffs"] for t in self._tori])[idx]
        # the tori are real: the modes with n_R >= 0 suffice, those with
        # n_R > 0 counted twice
        nr, nz = self._tori[0]["nr"], self._tori[0]["nz"]
        fam.update(
            e=self._tori[0]["e"],
            shear=self._tori[0]["shear"],
            n=nr[nr >= 0],
            m=nz,
            weight=numpy.where(nr[nr >= 0] == 0, 1.0, 2.0),
            coeffs=coeffs[:, :, nr >= 0],
            Om=numpy.array([t["Om"] for t in self._tori])[idx],
            hessian=numpy.array([t["hessian"] for t in self._tori])[idx],
            error=max(t["errors"][-1] for t in self._tori),
            # the terms left out of all tori (a node within another
            # resonance has warned)
            terms=numpy.array(
                [
                    [t["terms"][t["resonances"].index(n)] for n in self._terms]
                    for t in self._tori
                ]
            ).reshape((len(self._tori), len(self._terms)))[idx],
        )

        if self._pinned and not self._terms:
            r = [t["restore"] for t in self._tori]
            fam["restore"] = dict(
                bases=numpy.array(r[0]["bases"], dtype="float"),
                pairs=r[0]["pairs"],
                Om_tied=numpy.array([t["Om_tied"] for t in r])[idx],
                # [terms, nodes, ...]
                coeffs=numpy.array([t["coeffs"] for t in r])[idx][
                    :, :, :, nr >= 0
                ].swapaxes(0, 1),
                Om=numpy.array([t["Om"] for t in r])[idx].swapaxes(0, 1),
            )
        # A node counts if its torus converged like the family's tori do and
        # is a torus of the family's Hamiltonian: not one that did not
        # converge, and not one within a resonance whose terms the family
        # keeps (the family's level is the median error of its nodes: tori
        # with many modes converge to the truncation of their series, not to
        # tol)
        errs = numpy.array([t["errors"][-1] for t in self._tori])[idx]
        inside = numpy.array(
            [bool(set(t["resonances"]) - set(self._terms)) for t in self._tori]
        )[idx]
        good = (errs <= 30.0 * max(numpy.median(errs), self._tol)) & ~inside
        if self._band is not None and self._terms:
            # (the terms left out are those of all tied resonances)
            good = errs <= 30.0 * max(numpy.median(errs), self._tol)
        elif self._band is not None:
            # (tori with tied modes are not tori of the potential: their
            # errors are the tied terms)
            good = numpy.array([t["converged"] for t in self._tori])[idx]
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

    def _family_basis(self, xs):
        """The products of Chebyshev polynomials up to the degrees of a
        fitted family at xs [3, N], as [N, terms], and their derivatives
        with respect to xs[0] and xs[2]"""
        V, dV = [], []
        for x, d in zip(xs, self._family["degree"]):
            V.append(chebyshev.chebvander(x, d))
            dV.append(
                numpy.array(
                    [
                        chebyshev.chebval(x, chebyshev.chebder(numpy.eye(d + 1)[k]))
                        for k in range(d + 1)
                    ]
                ).T
            )

        def tensor(a, b, c):
            return numpy.einsum("ta,tb,tc->tabc", a, b, c).reshape((xs.shape[1], -1))

        return (
            tensor(V[0], V[1], V[2]),
            tensor(dV[0], V[1], V[2]),
            tensor(V[0], V[1], dV[2]),
        )

    def _family_weights(self, jr, jphi, jz, deriv=False):
        """The weights [N, nodes] of the family's nodes at the actions [N];
        with deriv also their derivatives with respect to J_R and J_z"""
        fam = self._family
        with numpy.errstate(all="ignore"):
            u = numpy.array([numpy.sqrt(jr), jphi, numpy.sqrt(jz)])
        lo, hi = fam["box"][:, :1], fam["box"][:, 1:]
        xs = (2.0 * u - lo - hi) / (hi - lo)
        if not numpy.all(numpy.fabs(xs) <= 1.0 + 1e-10):
            raise ValueError("Actions outside of the box of the family of tori")
        # x is linear in sqrt J
        dxr, dxz = (
            1.0 / (hi[i] - lo[i]) / numpy.sqrt(J) for i, J in ((0, jr), (2, jz))
        )
        if "fit" in fam:
            # a family fit to the nodes that converged
            out = []
            for B, dx in zip(
                self._family_basis(xs)[: 3 if deriv else 1], (1.0, dxr, dxz)
            ):
                W = numpy.zeros((len(jr), len(fam["good"])))
                W[:, fam["good"]] = (B * numpy.reshape(dx, (-1, 1))) @ fam["fit"]
                out.append(W)
            return tuple(out) if deriv else out[0]
        ws, dws = [], []
        for nodes, x in zip(fam["x"], xs):
            n = len(nodes)
            w, dw = numpy.ones((len(x), n)), numpy.zeros((len(x), n))
            for j in range(n):
                for k in range(n):
                    if k != j:
                        w[:, j] *= (x - nodes[k]) / (nodes[j] - nodes[k])
                for q in range(n if deriv else 0):
                    if q != j:
                        term = numpy.full(len(x), 1.0 / (nodes[j] - nodes[q]))
                        for k in range(n):
                            if k not in (j, q):
                                term *= (x - nodes[k]) / (nodes[j] - nodes[k])
                        dw[:, j] += term
            ws.append(w)
            dws.append(dw)

        def tensor(a, b, c):
            return numpy.einsum("ta,tb,tc->tabc", a, b, c).reshape((len(jr), -1))

        W = tensor(*ws)
        if not deriv:
            return W
        return (
            W,
            tensor(dws[0] * dxr[:, None], ws[1], ws[2]),
            tensor(ws[0], ws[1], dws[2] * dxz[:, None]),
        )

    def _family_tori(self, W, dWs=()):
        """The family's tori at the weights W [N, nodes] of its nodes:
        their Fourier coefficients [N, 5, n, m] and frequencies [N, 3],
        and the derivatives of the coefficients for the derivatives dWs of
        the weights. For a family with tied modes, these are restored
        here: each term of the nodes' Newton step enters with its power of
        g_b = w(d_b / resonance_band) / d_b, with d_b the distance of the
        torus from resonance b and w the smooth step that is exactly one
        for |d_b| > resonance_band, where the step is then Newton's own,
        and zero at the resonance, where the tied modes stay those of the
        Staeckel approximation"""
        fam = self._family
        shape = (-1,) + fam["coeffs"].shape[1:]
        flat = fam["coeffs"].reshape((W.shape[1], -1))
        C, Om = W @ flat, W @ fam["Om"]
        dC = [dW @ flat for dW in dWs]
        if "restore" in fam:
            r = fam["restore"]
            nb = len(r["bases"])

            def powers(g):
                # of each term: g_b, g_b^2, g_b g_c
                return numpy.concatenate(
                    [g, g**2] + [(g[:, b] * g[:, c])[:, None] for b, c in r["pairs"]],
                    axis=1,
                )

            def distance(W):
                Otied = (W @ r["Om_tied"])[:, ::2]
                size = numpy.sqrt((Otied**2).sum(axis=1))[:, None]
                return Otied, size, Otied @ r["bases"].T / size

            Otied, size, d = distance(W)
            w, dw = _window(d / self._band, deriv=True)
            safe = numpy.where(d == 0.0, 1.0, d)
            g = w / safe
            # (dw is with respect to |d| / resonance_band)
            dg = (dw * numpy.sign(d) / self._band - g) / safe
            gam = powers(g)
            dgam = numpy.concatenate([dg, 2.0 * g * dg], axis=1)
            for p in range(gam.shape[1]):
                fp = r["coeffs"][p].reshape((W.shape[1], -1))
                Cp = W @ fp
                C += gam[:, p, None] * Cp
                Om += gam[:, p, None] * (W @ r["Om"][p])
                for k, dW in enumerate(dWs):
                    dOt = (dW @ r["Om_tied"])[:, ::2]
                    dd = (
                        dOt @ r["bases"].T
                        - d * (Otied * dOt).sum(axis=1)[:, None] / size
                    ) / size
                    if p < 2 * nb:
                        dgp = dgam[:, p] * dd[:, p % nb]
                    else:
                        b, c = r["pairs"][p - 2 * nb]
                        dgp = (
                            dg[:, b] * dd[:, b] * g[:, c]
                            + g[:, b] * dg[:, c] * dd[:, c]
                        )
                    dC[k] += gam[:, p, None] * (dW @ fp) + dgp[:, None] * Cp
        return C.reshape(shape), Om, [c.reshape(shape) for c in dC]

    def _family_state(self, jr, Lz, jz, oversample):
        """The family's torus with these actions as the state that a torus
        starts from: on a grid with the family's modes and anomaly"""
        fam = self._family
        G = _TorusGrid(
            (int(fam["n"].max()), int(fam["m"].max())),
            oversample,
            fam["e"],
            fam["shear"],
        )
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
                K0 = self._staeckel_torus(jr, Lz, jz, delta, coarse)
                delta = estimateDeltaStaeckel(self._pot, K0[0].ravel(), K0[1].ravel())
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

    def _orbit_torus(self, jr, Lz, jz, delta, e):
        """The torus with these actions from that of an orbit: the pericenter
        in the plane whose orbit has these actions is searched for from
        that of the torus of the Staeckel approximation, with the actions of
        integrated orbits (_SeedOrbit.actions); the torus of that orbit is
        fitted (_fit_orbit), made a solution of the invariance equation at
        its own actions, and moved to the actions asked for, started from
        its displacement along its normal vectors -> the iteration, the
        torus, its frequencies, and the errors of the iterates, or None
        when no orbit has these actions (inside a resonance), the orbit has
        no torus, or the actions are not reached"""
        # (imported here: that module imports this one)
        from .actionAngleIslandInverse import _SeedOrbit

        J = numpy.array([jr, jz])

        def more(G, K, tol):
            return tuple(
                min(2 * n, mx) if t > tol else n
                for n, mx, t in zip((G.Mr, G.Mz), self._maxmodes, G.tails(K))
            )

        def refine(torus, K, J, limit):
            # the iteration at each number of modes, while it gets below limit
            errs = numpy.empty(0)
            while True:
                K, Om, err, _ = torus.lift(K, J, self._tol, self._maxiter, self._cut)
                errs = numpy.append(errs, err)
                new = more(torus.G, K, self._mode_tol)
                if new == (torus.G.Mr, torus.G.Mz) or not err[-1] < limit:
                    return torus, K, Om, errs
                G = _TorusGrid(new, self._oversample, *e)
                torus, K = _LiftedTorus(self._pot, Lz, G), torus.G.resample(K, G)

        def seed(x0):
            # the torus of the orbit through the pericenter x0 = (R, p_z) in
            # the plane -> the iteration, the torus, its frequencies, and
            # the errors of the iterates, or None when the orbit has none
            fit = _fit_orbit(
                _SeedOrbit(self._pot, [x0[0], 0.0, Lz / x0[0], 0.0, x0[1]]),
                *e,
                self._maxmodes,
            )
            if fit is None:
                return None
            Om, c, k, m, _ = fit
            # the fitted series on the grid, with modes that hold it: those whose
            # outer quarter is below a hundred times the tolerance of the modes
            a = numpy.abs(c).max(axis=0)
            big = a > 100.0 * self._mode_tol * a.max()
            modes = tuple(
                int(min(mx, 32 * 2 ** max(numpy.ceil(numpy.log2(n / 24.0)), 0)))
                for n, mx in zip(
                    (
                        numpy.fabs(k)[big.any(axis=1)].max(),
                        numpy.fabs(m)[big.any(axis=0)].max(),
                    ),
                    self._maxmodes,
                )
            )
            G = _TorusGrid(modes, self._oversample, *e)
            keep = numpy.fabs(m) < min(G.Nz, len(m)) / 2.0
            K = numpy.zeros((4, G.Nr, G.Nz), dtype="complex")
            K[:, :, m[keep].astype("int")] = numpy.einsum(
                "ik,ckm->cim",
                numpy.exp(2j * numpy.pi * numpy.outer(numpy.arange(G.Nr), k) / G.Nr),
                c[:, :, keep],
            )
            K = G.trunc(numpy.fft.ifft(K, axis=2).real * G.Nz)
            torus = _LiftedTorus(self._pot, Lz, G)
            return refine(torus, K, torus.actions(K), numpy.inf)

        def march(torus, K, Om, errs):
            # the torus moved toward the actions asked for -> the last torus
            # and whether it is there
            J0 = torus.actions(K)
            # (a step is accepted at the level of the orbit's torus)
            accept = max(1e-7, 2.0 * errs[-1])
            f, h = 0.0, 1.0
            while f < 1.0 and h > 0.1:
                Jn = J0 + (J - J0) * min(f + h, 1.0)
                tn, Kn, Omn, err = refine(
                    torus,
                    torus.G.trunc(
                        K
                        + numpy.einsum(
                            "cj...,j->c...",
                            torus.torsion(K, Om)[1],
                            Jn - torus.actions(K),
                        )
                    ),
                    Jn,
                    accept,
                )
                if err[-1] < accept:
                    torus, K, Om, errs = tn, Kn, Omn, numpy.append(errs, err)
                    f, h = min(f + h, 1.0), 2.0 * h
                else:
                    h = 0.5 * h
            return (torus, K, Om, errs), f >= 1.0

        def search(x0):
            # the pericenter whose orbit has the actions asked for, from the
            # actions of integrated orbits (damped Broyden steps, each
            # accepted when the actions move as predicted: they jump across
            # a resonance) -> the pericenter, or None when there is none
            def actions(x):
                if not x[0] > 0.0:
                    return numpy.full(2, numpy.nan)
                return _SeedOrbit(
                    self._pot, [x[0], 0.0, Lz / x[0], 0.0, x[1]]
                ).actions()

            for nudge in ((1.0, 1.0), (1.0, 1.02), (1.0, 0.98), (1.02, 1.0)):
                x = x0 * numpy.array(nudge)
                Jx = actions(x)
                if numpy.isfinite(Jx).all():
                    break
            # (a probe or a step that lands on a narrow resonance, where an
            # orbit has no actions, is replaced by one of another length)
            B = numpy.empty((2, 2))
            for i in range(2):
                for h in (0.02, -0.02, 0.01, -0.01, 0.04):
                    d = h * x * numpy.eye(2)[i]
                    B[:, i] = (actions(x + d) - Jx) / d[i]
                    if numpy.isfinite(B[:, i]).all():
                        break
            for _ in range(25):
                if numpy.fabs(Jx - J).max() < 2e-5:
                    break
                dx = numpy.linalg.solve(B, J - Jx)
                full = dx * min(1.0, 0.2 / numpy.fabs(dx / x).max())
                for h in (1.0, 0.5, 1.5, 0.25, 2.0, 0.125, 0.0625, 0.03125):
                    dx = h * full
                    Jn, moved = actions(x + dx), B @ dx
                    if (
                        numpy.fabs(Jn - Jx - moved).max()
                        < 0.5 * numpy.fabs(moved).max() + 1e-4
                    ):
                        break
                else:
                    break
                B += numpy.outer(Jn - Jx - moved, dx) / (dx @ dx)
                x, Jx = x + dx, Jn
            # (near enough for the steps from the orbit's torus)
            return x if numpy.fabs(Jx - J).max() < 2e-4 else None

        x0 = self._staeckel_torus(jr, Lz, jz, delta, _TorusGrid((8, 4), (4, 4), *e))
        x0 = search(x0[::3, 0, 0])
        if x0 is None:
            return None
        found = seed(x0)
        if found is not None and found[3][-1] < 5e-6:
            found, there = march(*found)
            if there:
                return found
        return None

    def _refit_delta(self, jr, Lz, jz):
        """The focal length at which the energy varies least over the torus
        of the Staeckel approximation, among focal lengths between a
        twentieth of and three times the radius of the circular orbit"""
        G = _TorusGrid((8, 4), (4, 4))

        def spread(lnd):
            K = self._staeckel_torus(jr, Lz, jz, numpy.exp(lnd), G)
            E = (
                evaluatePotentials(self._pot, K[0], K[1], use_physical=False)
                + 0.5 * (K[2] ** 2 + K[3] ** 2)
                + 0.5 * Lz**2 / K[0] ** 2
            )
            return E.std()

        Rc = rl(self._pot, numpy.fabs(Lz), use_physical=False)
        return numpy.exp(
            optimize.minimize_scalar(
                spread,
                bounds=numpy.log(Rc * numpy.array([0.05, 3.0])),
                method="bounded",
                options=dict(xatol=0.02),
            ).x
        )

    def _fit_delta(self):
        """The rule delta(E, Lz, f) of the focal lengths fitted to the tori
        of the Staeckel approximation (actionAngleStaeckelInverse with
        delta='fit'), on a family that spans the box of this one: the
        circular orbits of its angular momenta, and energies up to that of
        the planar orbit that reaches well beyond its largest torus"""
        k = numpy.argmax(self._jrs + self._jzs - numpy.fabs(self._Lzs))
        args = self._jrs[k], self._Lzs[k], self._jzs[k]
        coarse = _TorusGrid((8, 4), (4, 4))
        K0 = self._staeckel_torus(*args, self._start_parameters(*args, None)[0], coarse)
        Rc = [
            rl(self._pot, f(numpy.fabs(self._Lzs)), use_physical=False)
            for f in (numpy.amin, numpy.amax)
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", galpyWarning)
            return actionAngleStaeckelInverse(
                pot=self._pot,
                delta="fit",
                setup_interp=True,
                Rmin=0.8 * Rc[0],
                Rmax=1.2 * Rc[1],
                Rinf=2.0 * numpy.hypot(K0[0], K0[1]).max(),
                progressbar=False,
            ).delta

    def _staeckel_torus(self, jr, Lz, jz, delta, grid):
        """The torus of the Staeckel approximation of focal length delta
        with these actions, as (R, z, p_R, p_z) on the grid"""
        with warnings.catch_warnings():
            # the start need not be a converged torus of the approximation
            warnings.simplefilter("ignore", galpyWarning)
            for npt in (32, 64, 128, 256, 512):
                # (a very eccentric torus needs more harmonics in the maps
                # of the approximation than their default: its error for too
                # few of them is only raised for the last number)
                with contextlib.suppress(*((RuntimeError,) if npt < 512 else ())):
                    aAI = actionAngleStaeckelInverse(
                        pot=self._pot,
                        **({} if delta is None else dict(delta=delta, u0="torus")),
                        jrs=jr,
                        Lzs=numpy.fabs(Lz),
                        jzs=jz,
                        mm_npt=npt,
                        progressbar=False,
                    )
                    break
        o = numpy.ones(grid.tr.size)
        R, vR, _, z, vz, _ = (
            x.reshape(grid.tr.shape)
            for x in aAI(
                jr * o,
                numpy.fabs(Lz) * o,
                jz * o,
                grid.tr.ravel(),
                0.0 * o,
                grid.tz.ravel(),
            )
        )
        return numpy.array([R, z, vR, vz])

    def _setup_torus(self, jr, Lz, jz, delta, prev=None, e=None, nmodes=None):
        """Lift one torus -> its record (Fourier series, frequencies,
        errors) and its state (grid, torus on the grid, derivatives with
        respect to the actions) for a next torus to start from; prev is
        such a state; e and nmodes fix the eccentricity of the radial
        anomaly with the shear of the vertical angle and the modes (those
        of a family)"""
        fixed = nmodes or self._nmodes
        auto, modes = fixed is None, fixed or (32, 32)
        free = auto and tuple(self._maxmodes) != modes

        def more(tails, tol):
            # the modes after doubling those of an angle whose tail is above tol
            if not auto:
                return modes
            return tuple(
                min(2 * m, mx) if t > tol else m
                for m, mx, t in zip(modes, self._maxmodes, tails)
            )

        def start(G):
            # the torus of the Staeckel approximation, cut to the modes that
            # the torus holds: three points per mode keep the modes up to
            # twice those out of them
            Gs = _TorusGrid((G.Mr, G.Mz), [min(o, 3) for o in self._oversample], *e)
            return Gs.resample(self._staeckel_torus(jr, Lz, jz, delta, Gs), G)

        efam, refit = e, delta is None and not self._staeckel
        if prev is None:
            delta, *e = self._start_parameters(jr, Lz, jz, delta)
            if efam is not None:
                e = efam
            # the start, with modes that hold it: a Newton step needs them
            while True:
                G0 = _TorusGrid(modes, self._oversample, *e)
                K0 = start(G0)
                new = more(G0.tails(K0), 100.0 * self._mode_tol)
                if new == modes:
                    break
                modes = new
        else:
            # the previous torus moved to these actions, on its grid
            G0, e = prev["G"], (prev["G"].e, prev["G"].shear)
            modes = (G0.Mr, G0.Mz)
            K0 = prev["K"] + numpy.einsum(
                "icab,i->cab", prev["dK"], numpy.array([jr, Lz, jz]) - prev["J"]
            )
        J = numpy.array([jr, jz])

        # (a family's tori are tied in the same modes everywhere; outside
        # these only the smallest divisors are, or, for a family with
        # resonant_terms, those within half the band: next to the resonance
        # of such a family the other modes near it would otherwise grow)
        band = self._band
        if self._interp and self._band is not None:
            band = 0.5 * self._band if self._terms else self._cut
        converged = True

        def lift(detect):
            # the iteration at each number of modes -> the grid, the torus,
            # its frequencies, the errors of all iterates, the terms left out
            nonlocal modes
            G, K, errs, drop = G0, K0, numpy.empty(0), self._terms
            modes = (G0.Mr, G0.Mz)
            while True:
                torus = _LiftedTorus(self._pot, Lz, G)
                if self._band is None:
                    K, Om, err, drop = torus.lift(
                        K, J, self._tol, self._maxiter, self._cut, drop, detect
                    )
                else:
                    K, Om, err, steps = torus.lift_tied(
                        K,
                        K0 if G is G0 else start(G),
                        J,
                        # (a step is the error of the iterate before it)
                        10.0 * self._tol,
                        self._maxiter,
                        band,
                        self._pinned,
                    )
                if self._band is not None and self._terms:
                    # then to the torus without the terms of the tied
                    # resonances, on which the Hamiltonian is a function
                    # of their resonant angles alone
                    drop = self._left_out(G)
                    K, Om, err2, size = torus.lift_without(
                        K, Om, J, self._tol, self._maxiter, self._cut, drop
                    )
                    err, steps = numpy.append(err, err2), [size]
                errs = numpy.append(errs, err[len(errs) > 0 :])
                new = more(G.tails(K), self._mode_tol)
                if new == modes:
                    if self._band is not None and not steps[-1] <= 10.0 * self._tol:
                        nonlocal converged
                        converged = False
                        warnings.warn(
                            f"The torus (J_R, L_z, J_z) = ({jr}, {Lz}, {jz}) did "
                            f"not converge: its last step is {steps[-1]:.1e}",
                            galpyWarning,
                        )
                    return torus, K, Om, errs, drop
                modes, coarse = new, G
                G = _TorusGrid(modes, self._oversample, *e)
                K = coarse.resample(K, G)

        def stalled(errs):
            return errs[-1] > 1e3 * self._tol and errs[-1] > 0.03 * errs[0]

        def failed(errs):
            # (with the modes set by hand, or no more of them allowed than
            # the torus starts with, a torus that ends at the level of its
            # truncation is not one that failed)
            return errs[-1] > 1e3 * self._tol and (free or stalled(errs))

        torus, K, Om, errs, resonances = lift(False)
        kept = False
        if prev is not None and not errs[-1] < max(self._tol, 10.0 * prev["floor"]):
            # not converged to the level of the tori that this one descends
            # from (the smallest error among them since the last start
            # from the Staeckel approximation, so that the level cannot
            # creep up along a sequence): then also from the Staeckel
            # approximation, and the better of the two
            other = self._setup_torus(jr, Lz, jz, delta, e=efam, nmodes=nmodes)
            if not errs[-1] < other[0]["errors"][-1]:
                return other
        if prev is None and self._band is None and failed(errs) and refit:
            # the focal length that the potential has along the torus may be
            # far from that at which the Staeckel approximation is closest
            # to the torus (e.g., in a potential with very thin disks): then
            # also from the focal length at which the energy varies least
            # over the torus of the Staeckel approximation, and the better
            # of the two
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                other = self._setup_torus(
                    jr, Lz, jz, self._refit_delta(jr, Lz, jz), e=efam, nmodes=nmodes
                )
            caught = [w for w in caught if issubclass(w.category, galpyWarning)]
            better = other[0]["errors"][-1] < errs[-1]
            if better and not caught:
                return other
            # and then from the torus of an orbit, moved to these actions
            found = None
            if auto and self._orbit_start:
                warnings.warn(
                    f"The torus (J_R, L_z, J_z) = ({jr}, {Lz}, {jz}) does not "
                    "converge from the Staeckel approximation: it is now set up "
                    "from an integrated orbit, which can take minutes "
                    "(orbit_start=False skips this)",
                    galpyWarning,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", galpyWarningVerbose)
                    found = self._orbit_torus(jr, Lz, jz, delta, e)
            if found is not None:
                torus, K, Om, errs = found
                kept = True
                if errs[-1] > 1e3 * self._tol:
                    # (kept: it follows its orbit; e.g., in a potential
                    # that is not smooth, whose tori have long series)
                    warnings.warn(
                        f"The torus (J_R, L_z, J_z) = ({jr}, {Lz}, {jz}) from the "
                        f"integrated orbit has an invariance error of {errs[-1]:.1e}"
                        ", above 1000 tol",
                        galpyWarning,
                    )
            elif better:
                for w in caught:
                    warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
                return other
        if prev is None and self._band is None and failed(errs) and not kept:
            # near a resonance there may be no torus to converge to: again
            # without the terms of the resonances that are active
            again = lift(True)
            if set(again[4]) - set(self._terms) and not stalled(again[3]):
                torus, K, Om, errs, resonances = again
                warnings.warn(
                    f"The torus (J_R, L_z, J_z) = ({jr}, {Lz}, {jz}) lies within the "
                    "resonance(s) (n_R, n_z) = "
                    + ", ".join(str(n) for n in resonances)
                    + ": the torus returned is that of the potential without the "
                    "resonant terms; orbits here are trapped and librate around it",
                    galpyWarning,
                )
            else:
                warnings.warn(
                    f"The torus (J_R, L_z, J_z) = ({jr}, {Lz}, {jz}) did not converge: "
                    f"its invariance error is {errs[-1]:.1e} (from {errs[0]:.1e} for "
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
            K, Om, 10.0 * self._cut, resonances, band, self._pinned if band else ()
        )
        coeffs, nr, nz = G.coefficients(numpy.concatenate([K, dphi[None]]))
        Om, restore = (Om[0], Omphi, Om[1]), None
        if self._pinned and not self._terms:
            # the terms of one Newton step from the tied torus, which
            # restores the tied modes away from their resonances when the
            # family is evaluated
            bases, pairs, terms = torus.restoration(
                K, Om[::2], J, self._cut, self._pinned
            )
            restore = dict(
                bases=bases,
                pairs=pairs,
                Om_tied=Om,
                coeffs=numpy.array([G.coefficients(t[0])[0] for t in terms[1:]]),
                Om=numpy.array([t[1] for t in terms[1:]]),
            )
            coeffs, Om = G.coefficients(terms[0][0])[0], tuple(terms[0][1])
        return dict(
            coeffs=coeffs,
            nr=nr,
            nz=nz,
            e=G.e,
            shear=G.shear,
            Om=Om,
            restore=restore,
            errors=errs,
            hessian=hess,
            resonances=[tuple(int(k) for k in n) for n in resonances],
            converged=converged,
            terms=numpy.abs(torus.terms(K, resonances)),
        ), dict(
            G=G,
            K=K,
            dK=dK,
            J=numpy.array([jr, Lz, jz]),
            floor=min(errs[-1], prev["floor"] if prev is not None else numpy.inf),
            # (a torus that did not converge, or whose resonant terms were
            # left out, is not one to start the next torus from)
            usable=not (set(resonances) - set(self._terms))
            and not (prev is None and failed(errs)),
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
        scalar = all(numpy.ndim(t) == 0 for t in (jr, jphi, jz))
        shape = numpy.broadcast_shapes(*(numpy.shape(t) for t in (jr, jphi, jz)))
        if self._interp:
            acts = numpy.broadcast_arrays(
                *(
                    numpy.atleast_1d(numpy.asarray(t, dtype="float"))
                    for t in (jr, jphi, jz)
                )
            )
            Om = self._family_tori(self._family_weights(*(t.ravel() for t in acts)))[
                1
            ].T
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
        if self._interp:
            W = self._family_weights(
                *(
                    numpy.atleast_1d(
                        conversion.parse_angmom(t, ro=self._ro, vo=self._vo)
                    )
                    for t in (jr, jphi, jz)
                )
            )[0]
            hess = numpy.einsum("k,kij->ij", W, self._family["hessian"])
            Om = tuple(self._family_tori(W[None])[1][0])
        else:
            t = self._torus(jr, jphi, jz)
            hess, Om = t["hessian"], t["Om"]
        return (hess.copy() if nosym else 0.5 * (hess + hess.T), *Om)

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
        return self._tori[
            self._match(
                *(
                    conversion.parse_angmom(t, ro=self._ro, vo=self._vo)
                    for t in (jr, jphi, jz)
                )
            )
        ]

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

    def resonant_torus(self, jr, jphi, jz, angle=0.0, term=None, ngrid=(49, 128, 16)):
        """
        Return the torus of the potential at a resonance of a family set up with resonant_terms=.

        Parameters
        ----------
        jr : float or Quantity
            Radial action of the family's torus through which the torus passes.
        jphi : float or Quantity
            Azimuthal action.
        jz : float or Quantity
            Vertical action of the family's torus through which the torus passes.
        angle : float, optional
            Resonant angle n_R theta_R + n_z theta_z at which the torus passes through this torus of the family.
        term : tuple, optional
            The resonance (n_R, n_z), one of resonant_terms=; by default the one that the family's torus is closest to.
        ngrid : tuple, optional
            Numbers of points of the grid on which the motion at the resonance is tabulated: in the radial action, in the resonant angle, and in the vertical angle per turn (at fixed resonant angle the tori close after ``|n_R| / gcd(n_R, n_z)`` turns of the vertical angle, and the grid covers them all).

        Returns
        -------
        object
            The torus: called with angles (angle1, anglephi, anglez) it returns (R, vR, vT, z, vz, phi), and its Freqs() returns the frequencies of these angles. Its attribute trapped tells whether the torus is trapped by the resonance. For a torus that is not trapped, the angles are (theta_R, theta_phi, theta_z) and the torus is that of the potential, also where the family's own torus is not because it leaves the resonance's terms out. For a trapped torus angle1 is the angle of the libration around the resonance and anglez runs along the resonant orbit.

        Notes
        -----
        - On the family's tori, which leave the resonance's terms out, the potential moves an orbit slowly from torus to torus at a fixed value of J_z - (n_z / n_R) J_R. This slow motion is tabulated once for each L_z and each such value, from the flow of the potential at points of the family's tori averaged over the vertical angle at fixed resonant angle (over all of its turns until the torus closes), and the torus is its solution through the given point. The family's box must hold the whole torus. The torus is as accurate as the family's interpolation between its nodes.
        - 2026-12-23 - Written - Bovy (UofT)
        """
        if not (self._interp and self._terms):
            raise ValueError("resonant_torus needs a family with resonant_terms=")
        jr, Lz, jz = (
            float(conversion.parse_angmom(t, ro=self._ro, vo=self._vo))
            for t in (jr, jphi, jz)
        )
        if term is None:
            Om = self._Freqs(jr, Lz, jz)
            term = min(self._terms, key=lambda n: abs(n[0] * Om[0] + n[1] * Om[2]))
        term = tuple(term)
        key = (term, Lz, jz - term[1] / term[0] * jr, tuple(ngrid))
        if key not in self._charts:
            self._charts[key] = _ResonantChart(self, *key)
        return _ResonantTorus(self._charts[key], jr, angle / term[0])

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
        if self._interp:
            W = self._family_weights(
                *(
                    numpy.atleast_1d(
                        conversion.parse_angmom(t, ro=self._ro, vo=self._vo)
                    )
                    for t in (jr, jphi, jz)
                )
            )[0]
            Om, terms = W @ self._family["Om"], W @ self._family["terms"]
            hess = numpy.einsum("k,kij->ij", W, self._family["hessian"])
            modes = self._terms
        else:
            t = self._torus(jr, jphi, jz)
            Om, hess, terms, modes = t["Om"], t["hessian"], t["terms"], t["resonances"]
        return numpy.array(
            [
                _island(n, h, numpy.array(Om)[::2], hess[::2, ::2])
                for n, h in zip(modes, terms)
            ]
        )

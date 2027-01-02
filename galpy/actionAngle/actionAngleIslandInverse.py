###############################################################################
# actionAngleIslandInverse.py: inverse action-angle transformation for the
#   tori of a resonant island of a general axisymmetric potential. An orbit
#   that is trapped by a resonance of the radial and vertical motions
#   closes, in the meridional plane, into a loop that is repeated with a
#   slow libration around the resonant periodic orbit: it lies on a torus
#   whose two angles are those of the libration and of the loop, and which
#   has no counterpart among the tori of actionAngleLiftInverse. That torus
#   is set up from one trapped orbit: the two frequencies are fitted to the
#   integrated orbit, the orbit is expanded in a Fourier series in the two
#   angles, and the series is then made a solution of the invariance
#   equation X_H(K) = Omega . dK/dtheta by the Newton iteration of
#   actionAngleLiftInverse on the torus as a whole.
###############################################################################
import copy
import warnings

import numpy
from scipy import optimize

from ..backend import (
    as_numpy,
    asarray_on_device,
    device_of,
    get_namespace,
    map_row_chunks,
    use,
)
from ..backend._input import _grad_param
from ..backend._namespaces import host_copy, stop_gradient, under_trace
from ..potential import vcirc
from ..potential.Potential import (
    _check_potential_list_and_deprecate,
    _pot_data_namespace,
)
from ..util import conversion, galpyWarning
from .actionAngleInverse import actionAngleInverse
from .actionAngleLiftInverse import _as64, _cast, _concat, _LiftedTorus, _TorusGrid


def _loop_crossings(R, vR, nmax=32, frac=0.8):
    """The number of crossings of the surface of section per loop of a
    trapped orbit, from (R, vR) at its crossings: the smallest n > 1 for
    which every n-th crossing stays in one island of the section (a spread
    below frac of that of all crossings, which the first half of the
    crossings has as well: the crossings of a torus whose rotation is
    close to 1/n drift apart instead), and otherwise 1"""
    x = numpy.array([(R - R.mean()) / R.std(), (vR - vR.mean()) / vR.std()])

    def spread(x, n):
        return max(
            numpy.sqrt(
                ((x[:, i::n] - x[:, i::n].mean(axis=1, keepdims=True)) ** 2)
                .sum(axis=0)
                .mean()
                / 2.0
            )
            for i in range(n)
        )

    for n in range(2, nmax + 1):
        s = spread(x, n)
        if s < frac and spread(x[:, : x.shape[1] // 2], n) > 0.75 * s:
            return n
    return 1


def _peak(power, lo):
    """The position of the highest line of a spectrum from the index lo on,
    refined with a parabola through the logarithms of its three points"""
    k = numpy.argmax(power[lo:-1]) + lo
    la, lb, lc = numpy.log(power[k - 1 : k + 2])
    return k + 0.5 * (la - lc) / (la - 2.0 * lb + lc)


class _SeedOrbit:
    """A trapped orbit of an axisymmetric potential, sampled along its loops"""

    def __init__(self, pot, vxvv):
        # (imported here: the orbit module imports galpy.actionAngle)
        from ..orbit import Orbit

        self.pot = pot
        self.o = Orbit([*vxvv, 0.0])
        self.xv0 = numpy.array([vxvv[i] for i in (0, 3, 1, 4)])

    def _xv(self, ts):
        self.o.integrate(ts, self.pot, method="dop853_c", rtol=1e-12, atol=1e-12)
        return numpy.array(
            [
                f(ts, use_physical=False)
                for f in (self.o.R, self.o.z, self.o.vR, self.o.vz)
            ]
        )

    def section(self, ncross):
        """The times and (R, vR) of about ncross crossings of z = 0 with vz > 0"""
        r = numpy.hypot(self.o.R(use_physical=False), self.o.z(use_physical=False))
        dt = 2.0 * numpy.pi * r / vcirc(self.pot, r, use_physical=False) / 256.0
        nt = 64 * 256
        for _ in range(2):
            ts = numpy.arange(nt) * dt
            R, z, vR, _ = self._xv(ts)
            k = numpy.flatnonzero((z[:-1] < 0.0) & (z[1:] >= 0.0))
            # (the second pass: ncross crossings at 64 points per crossing)
            dt, nt = ts[-1] / max(len(k), 1) / 64.0, ncross * 64
        f = -z[k] / (z[k + 1] - z[k])
        return (
            ts[k] + f * ts[1],
            R[k] + f * (R[k + 1] - R[k]),
            vR[k] + f * (vR[k + 1] - vR[k]),
        )

    def actions(self, ncross=512, modes=24, fine=1024):
        """The actions (J_R, J_z) of the orbit: J_R is the area of its curve
        in the surface of section z = 0, from a Fourier series in the
        rotation angle fitted to ncross crossings (located from fine points
        per crossing), and J_z follows from the mean of v_R^2 + v_z^2 =
        Omega_R J_R + Omega_z J_z -> the actions, or NaN when the crossings
        do not trace a smooth curve (trapped and chaotic orbits)"""
        r = numpy.hypot(self.o.R(use_physical=False), self.o.z(use_physical=False))
        dt = 2.0 * numpy.pi * r / vcirc(self.pot, r, use_physical=False) / 256.0
        nt = 64 * 256
        for _ in range(2):
            ts = numpy.arange(nt) * dt
            R, z, vR, vz = self._xv(ts)
            k = numpy.flatnonzero((z[:-1] < 0.0) & (z[1:] >= 0.0))
            k = k[(k > 0) & (k < nt - 2)]
            dt, nt = ts[-1] / max(len(k), 1) / fine, ncross * fine
        # (the apocenters of the spherical radius: the cylindrical radius of
        # an orbit that rises far above the plane has further maxima)
        vr = R * vR + z * vz
        kr = numpy.flatnonzero((vr[:-1] > 0.0) & (vr[1:] <= 0.0))
        if min(len(k), len(kr)) < ncross // 4:
            return numpy.full(2, numpy.nan)
        # the crossings, from the cubic through the four points around each
        f = -z[k] / (z[k + 1] - z[k])
        for _ in range(4):
            w = numpy.array(
                [
                    -f * (f - 1.0) * (f - 2.0) / 6.0,
                    (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0,
                    -(f + 1.0) * f * (f - 2.0) / 2.0,
                    (f + 1.0) * f * (f - 1.0) / 6.0,
                ]
            )
            dw = numpy.array(
                [
                    -(3.0 * f**2 - 6.0 * f + 2.0) / 6.0,
                    (3.0 * f**2 - 4.0 * f - 1.0) / 2.0,
                    -(3.0 * f**2 - 2.0 * f - 2.0) / 2.0,
                    (3.0 * f**2 - 1.0) / 6.0,
                ]
            )
            near = k[None, :] + numpy.arange(-1, 3)[:, None]
            f = f - (w * z[near]).sum(axis=0) / (dw * z[near]).sum(axis=0)
        X = numpy.array([(w * R[near]).sum(axis=0), (w * vR[near]).sum(axis=0)]).T
        # the frequencies: the crossings and the apocenters are evenly spaced
        n = numpy.arange(len(k))
        Oz = 2.0 * numpy.pi / numpy.polyfit(n, ts[k] + f * ts[1], 1)[0]
        tr = ts[kr] + ts[1] * vr[kr] / (vr[kr] - vr[kr + 1])
        rot = 2.0 * numpy.pi / numpy.polyfit(numpy.arange(len(kr)), tr, 1)[0] / Oz
        # (as many modes as the rotation angles of the crossings hold)
        angle = numpy.sort(numpy.mod(n * rot, 1.0))
        room = 0.4 / numpy.diff(angle, append=angle[0] + 1.0).max()

        def fit(rot):
            A = numpy.exp(2j * numpy.pi * rot * numpy.outer(n, m))
            c = numpy.linalg.lstsq(A, X, rcond=None)[0]
            return c, numpy.sqrt(numpy.mean((A @ c - X).real ** 2))

        # (more modes while the series does not hold the curve)
        for modes in (modes, 2 * modes, 4 * modes):
            modes = int(min(modes, room))
            m = numpy.arange(-modes, modes + 1)
            # (the rotation number that the series fits best)
            h = 0.5 / len(n) / max(modes, 1)
            for _ in range(20):
                lo, mid, hi = (fit(rot + d)[1] for d in (-h, 0.0, h))
                if lo + hi > 2.0 * mid:
                    rot += numpy.clip(
                        0.5 * h * (lo - hi) / (lo + hi - 2.0 * mid), -h, h
                    )
                h *= 0.7
            c, res = fit(rot)
            if res < 1e-3:
                break
        if modes < 6 or not res < 1e-3:
            return numpy.full(2, numpy.nan)
        Jr = numpy.fabs(numpy.sum(m * (c[:, 0] * numpy.conj(c[:, 1])).imag))
        # (a window that vanishes smoothly at both ends of the integration)
        u = (numpy.arange(nt) + 0.5) / nt
        w = numpy.exp(-1.0 / u / (1.0 - u))
        mean = numpy.sum(w * (vR**2 + vz**2)) / numpy.sum(w)
        return numpy.array([Jr, (mean - rot * Oz * Jr) / Oz])

    def sample(self, w0, nloops, nphase):
        """The orbit at nphase phases of each of nloops loops of the
        frequency w0 -> the times [loops, phases], (R, z, vR, vz)[4, loops,
        phases]"""
        ts = (
            (numpy.arange(nloops)[:, None] + numpy.arange(nphase)[None, :] / nphase)
            * 2.0
            * numpy.pi
            / w0
        )
        return ts, self._xv(ts.ravel()).reshape((4,) + ts.shape)


def _libration_series(ts, X, Ol, M):
    """The Fourier series in the libration angle Ol t, with the modes up to
    M, of the orbit X[4, loops, phases] at each phase of the loop (the
    times ts[loops, phases] of one phase differ by whole loops) -> the
    coefficients [4, 2 M + 1, phases] and the residuals [4, loops, phases]"""
    k = numpy.arange(-M, M + 1)
    A = numpy.exp(1j * Ol * ts[:, 0, None] * k)
    C = numpy.einsum("kl,clj->ckj", numpy.linalg.pinv(A), X)
    # (the phases of the loop share A up to a phase of each mode)
    shift = numpy.exp(-1j * Ol * (ts[0] - ts[0, 0])[None, :] * k[:, None])
    return C * shift, (numpy.einsum("lk,ckj->clj", A, C) - X).real


class actionAngleIslandInverse(actionAngleInverse):
    """Inverse action-angle transformation for the tori of a resonant island of a general axisymmetric potential: the tori of orbits that are trapped by a resonance of the radial and vertical motions, set up from one such orbit

    .. note::
       With jax/torch (under a forced backend, or for an orbit or a potential with jax/torch parameters), the torus is fitted to the orbit with NumPy and its derivatives in the orbit's initial point and in the potential's parameters are those of its own invariance equation; the evaluation is native and differentiable in the angles and, for a family, in the libration action (the other actions, and all actions without a family, only select the torus: they carry no derivative).
    """

    def __init__(
        self,
        pot=None,
        orbit=None,
        nmodes=None,
        nloops=None,
        amplitudes=None,
        nnodes=17,
        tol=1e-10,
        maxiter=20,
        cut=1e-3,
        maxmodes=(256, 1024),
        mode_tol=1e-7,
        ro=None,
        vo=None,
    ):
        """
        Initialize an actionAngleIslandInverse object.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…)
            An axisymmetric potential with second derivatives.
        orbit : Orbit
            An orbit that is trapped by a resonance of its radial and vertical motions (a single orbit; it need not be integrated). The instance evaluates the torus that this orbit lies on.
        nmodes : tuple of int, optional
            Number of Fourier modes of the torus in its two angles: that of the libration around the resonant periodic orbit and that of the loop (the orbit's path in the meridional plane, which nearly closes after a few radial and vertical periods). By default, the torus starts with (32, 128) (more in the loop's angle for a loop of more than four crossings of the plane) and the number in an angle is doubled until the outer quarter of the torus's modes in that angle falls below mode_tol, maxmodes is reached, or a doubling no longer brings the invariance error down tenfold while that error is above ten thousand times tol (the orbit's torus is then out of reach of these angles, e.g., that of an orbit that is not trapped and very eccentric).
        nloops : int, optional
            Number of loops of the orbit that the torus is fitted to; at least a few times the number of coefficients in the libration angle, 2 nmodes[0] + 1 (default: 12 nmodes[0] + 16).
        amplitudes : tuple of float, optional
            If set, the range (lowest, highest) of a family of tori of the island with the orbit's angular momentum and loop action: libration amplitudes relative to that of the orbit's torus (the libration action is proportional to the amplitude squared), e.g., (0.5, 1.5). The instance then evaluates the tori with libration actions in this range.
        nnodes : int, optional
            Number of tori of the family, at amplitudes that are uniform over the range; each is set up from the previous one, away from the orbit's torus in both directions, and the family is interpolated between them (the interpolation error decreases as the fourth power of the spacing).
        tol : float, optional
            Invariance error at which the Newton iteration stops. A torus of the family is kept when its error is below tol or below ten times the error of the orbit's torus.
        maxiter : int, optional
            Maximum number of Newton steps.
        cut : float, optional
            Fourier modes whose divisor n . Omega is below cut |Omega| are left out of a Newton step.
        maxmodes : tuple of int, optional
            Largest number of modes in the two angles that the default nmodes grows to.
        mode_tol : float, optional
            Relative amplitude below which the outer quarter of the modes in an angle must fall for the default nmodes to stop growing.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - The actions of the torus are (J_l, L_z, J_f): the action of the libration, the angular momentum, and the action of the loop; they and the angles of the orbit's initial point are the attributes ``actions`` and ``angles`` (internal units). The libration action is positive; the libration frequency has the sign of the derivative of the energy with respect to it and can be negative.
        - A torus of the family that does not converge is left out with a warning; the attribute ``amplitudes`` holds the amplitudes of the family's tori (that of the orbit's torus, 1, is always among them). Close to the edge of the island the tori do not converge.
        - The methods take the actions and angles in the order of the other inverse transformations, (jr, jphi, jz, angler, anglephi, anglez), with the libration in the place of the radial motion and the loop in that of the vertical motion.
        - 2026-12-26 - Written - Bovy (UofT)

        """
        actionAngleInverse.__init__(self, ro=ro, vo=vo)
        if pot is None:
            raise OSError("Must specify pot= for actionAngleIslandInverse")
        self._pot = _check_potential_list_and_deprecate(pot)
        self._cut, self._bk = cut, None
        args = (nmodes, nloops, amplitudes, nnodes, tol, maxiter, maxmodes, mode_tol)
        # the orbit's (R, vR, vT, z, vz, phi)
        xv = [
            getattr(orbit, q)(use_physical=False) for q in ("R", "vR", "vT", "z", "vz")
        ] + [orbit.phi(use_physical=False) if orbit.phasedim() == 6 else 0.0]
        xp = _pot_data_namespace([self._pot], *xv)
        if xp is numpy:
            self._setup([float(x) for x in xv], *args)
            return None
        # the torus with NumPy, then its derivatives
        par = _grad_param(self._pot)
        xvh = [stop_gradient(x) for x in xv]
        if under_trace(*xvh, *(() if par is None else (stop_gradient(par),))):
            raise ValueError(
                "actionAngleIslandInverse integrates its orbit, which cannot be "
                "done under jax.jit: set the instance up beforehand"
            )
        host = copy.copy(self)
        host._pot = host_copy(self._pot)
        with use("numpy", force=True):
            nodes, th = host._setup([float(as_numpy(x)) for x in xvh], *args)
        self._init_backend(xp, device_of(*xv, par), xv, host, nodes, th)

    def _setup(
        self, xv, nmodes, nloops, amplitudes, nnodes, tol, maxiter, maxmodes, mode_tol
    ):
        """The tori with NumPy from the orbit's initial point xv -> the tori
        (amplitude: K, frequencies, errors) and the angles (libration, loop)
        of xv on the orbit's torus"""
        cut = self._cut
        auto = nmodes is None
        seed = _SeedOrbit(self._pot, xv[:5])
        Lz = xv[0] * xv[2]
        # the loop: the crossings of z = 0 that the orbit repeats, and their period
        tc, Rc, vRc = seed.section(2048)
        ncross = _loop_crossings(Rc, vRc)
        tc = tc[::ncross]
        # (a loop of many crossings starts with more modes in its angle)
        Ml, Mf = nmodes or (32, max(128, 32 * 2 ** int(numpy.ceil(numpy.log2(ncross)))))
        w0 = 2.0 * numpy.pi / numpy.polyfit(numpy.arange(len(tc)), tc, 1)[0]
        # the libration: the strongest line of R at fixed phases of the loop
        _, X = seed.sample(w0, 1024, 8)
        power = (
            numpy.abs(
                numpy.fft.rfft(
                    (X[0] - X[0].mean(axis=0)) * numpy.hanning(1024)[:, None], axis=0
                )
            )
            ** 2.0
        ).sum(axis=1)
        p = numpy.array([w0, _peak(power, 3) / 1024.0 * w0])
        last = numpy.inf
        while True:
            # the loop and libration frequencies from nl loops of the orbit
            nl = nloops or 12 * Ml + 16

            def residual(p, nl=nl, Ml=Ml):
                ts, X = seed.sample(p[0], nl, 4)
                return _libration_series(ts, X, p[1], min(Ml, 8))[1].ravel()

            p = optimize.least_squares(
                residual,
                p,
                method="lm",
                x_scale=numpy.fabs(p) / nl,
                xtol=1e-12,
                ftol=1e-12,
                max_nfev=60,
            ).x
            w0, Ol = p
            G = _TorusGrid((Ml, Mf), (4, 4))
            ts, X = seed.sample(w0, nl, G.Nz)
            C, _ = _libration_series(ts, X, Ol, Ml)
            k = numpy.arange(-Ml, Ml + 1)
            K = numpy.einsum("ckj,lk->clj", C, numpy.exp(1j * G.tr[:, :1] * k)).real
            LT = _LiftedTorus(self._pot, Lz, G)
            if LT.actions(K)[0] < 0.0:
                # the libration angle runs the way that makes its action positive
                K, Ol = K[:, -numpy.arange(G.Nr)], -Ol
            K = G.trunc(K)
            K, Om, errors, _ = LT.lift(K, LT.actions(K), tol, maxiter, cut)
            # (by default: more modes in an angle whose series has not ended,
            # as long as more modes bring the error down tenfold or the
            # error is within ten thousand times the tolerance)
            more = tuple(
                min(2 * m, mx) if t > mode_tol else m
                for m, mx, t in zip((Ml, Mf), maxmodes, G.tails(K))
            )
            if not auto or more == (Ml, Mf) or errors[-1] > max(0.1 * last, 1e4 * tol):
                break
            (Ml, Mf), last = more, errors[-1]

        def offset():
            # the orbit's initial point from the torus's origin, along the
            # tangent vectors (angles) and the normal vectors (actions)
            D, N, _ = LT.torsion(K, Om)
            return numpy.linalg.solve(
                numpy.hstack([D[:, :, 0, 0], N[:, :, 0, 0]]), seed.xv0 - K[:, 0, 0]
            ).reshape((2, 2))

        for _ in range(3):
            # the torus that passes through the orbit's initial point, with
            # its origin moved next to that point, unless the step toward it
            # spoils a torus that did not converge
            K = self._shifted(G, K, offset()[0])
            dK, dOm, _ = LT.step(K, Om, LT.actions(K) + offset()[1], cut)
            Kn, Omn = G.trunc(K + dK), Om + dOm
            err = LT.error(Kn, Omn)
            if not err < max(tol, 10.0 * errors[-1]):
                break
            K, Om, errors = Kn, Omn, numpy.append(errors, err)

        def newton(K, Om, J, tol):
            # full Newton steps at the actions J, until the error no longer
            # halves -> the best iterate (error, K, Om) and the errors
            errs, best = [], (numpy.inf, K, Om)
            for _ in range(maxiter):
                with numpy.errstate(all="ignore"):
                    dK, dOm, _ = LT.step(K, Om, J, cut)
                    K, Om = G.trunc(K + dK), Om + dOm
                    errs.append(LT.error(K, Om))
                if errs[-1] < best[0]:
                    best = (errs[-1], K, Om)
                if errs[-1] < tol or not errs[-1] < 0.5 * max(errs[-2:-1] + [1.0]):
                    break
            return best, errs

        th = offset()[0]
        if not errors[-1] < tol:
            warnings.warn(
                "actionAngleIslandInverse: the torus did not converge (invariance "
                f"error {errors[-1]:.1e}, tol={tol:g}); if the orbit is trapped by "
                "a resonance, its torus needs more modes (nmodes=) or more loops "
                "of the orbit (nloops=)",
                galpyWarning,
            )
        J = LT.actions(K)
        self.actions = numpy.array([J[0], Lz, J[1]])
        # the family's tori, from the orbit's torus outwards and inwards
        nodes = {1.0: (K, Om, errors)}
        amps = numpy.linspace(*(amplitudes or (1.0, 1.0)), nnodes)
        node_tol = max(tol, 10.0 * errors[-1])
        for line in (amps[amps > 1.0], amps[amps < 1.0][::-1]):
            good = [1.0]
            for a in line:
                # from the last torus, with its libration harmonics scaled,
                # and when that fails from the ones before it
                Ja = J * numpy.array([a * a, 1.0])
                for a0 in good[::-1][:3]:
                    best, errs = newton(
                        self._scaled(G, nodes[a0][0], a / a0), nodes[a0][1], Ja, tol
                    )
                    if best[0] < node_tol:
                        nodes[a] = (best[1], best[2], numpy.array(errs))
                        good.append(a)
                        break
        if len(nodes) < len(set(amps) | {1.0}):
            warnings.warn(
                "actionAngleIslandInverse: the family's tori at the amplitudes "
                f"{[round(float(a), 6) for a in sorted(set(amps) - set(nodes))]} did not "
                "converge and are left out",
                galpyWarning,
            )
        self.amplitudes = numpy.array(sorted(nodes))
        self._node_errors = [nodes[a][2] for a in self.amplitudes]
        coeffs, Oms = [], []
        for a in self.amplitudes:
            Omphi, dphi = LT.azimuth(nodes[a][0], nodes[a][1], cut)
            c, self._nl, self._nf = G.coefficients(numpy.array([*nodes[a][0], dphi]))
            coeffs.append(c / self._power(a))
            Oms.append([nodes[a][1][0], Omphi, nodes[a][1][1]])
        self._coeffs, self._Oms = numpy.array(coeffs), numpy.array(Oms)
        # the angles of the orbit's initial point, next to the origin
        dphi = LT.azimuth(K, Om, cut)[1]
        dphi0 = dphi[0, 0] + sum(d[0, 0] * t for d, t in zip(G.d(dphi), th))
        self.angles = numpy.array([th[0], xv[5] - dphi0, th[1]])
        self._LT = LT
        return nodes, th

    def _init_backend(self, xp, dev, xv, host, nodes, th):
        """The tori of host (set up with NumPy) in xp, with their derivatives:
        each is one Newton step at its actions, which has no value but that
        gives the derivatives (Newton's map is stationary at its solution),
        and the actions are those of the torus through the initial point xv"""
        on = lambda a: _as64(xp, a, dev)  # noqa: E731
        sg, cut = stop_gradient, self._cut
        xv = [xp.reshape(on(x), ()) for x in xv]
        Gh, amps = host._LT.G, host.amplitudes
        G = _TorusGrid((Gh.Mr, Gh.Mz), (4, 4), xp=xp, dev=dev)
        LT = _LiftedTorus(self._pot, xv[0] * xv[2], G)

        def torus(a, J, shift=None):
            K, Om = on(nodes[a][0]), on(nodes[a][1])
            dK, dOm, _ = LT.step(K, Om, J, cut)
            dK = G.trunc(dK)
            if shift is not None:
                dK = dK + xp.einsum("ci...,i->c...", sg(LT.tangent(K)), shift)
            return K + (dK - sg(dK)), Om + (dOm - sg(dOm))

        # the changes of the angles and of the actions at which the torus passes
        # through xv, by the derivatives of the torus with respect to them: as
        # in _setup, the origin of the angles moves with xv
        K1, Om1, _ = nodes[1.0]
        with use("numpy", force=True):
            dKdJ = host._LT.derivatives(K1, Om1, cut)[0][::2, :, 0, 0]
            dKdth = host._LT.tangent(K1)[:, :, 0, 0]
        inv = numpy.linalg.inv(numpy.hstack([dKdth, dKdJ.T]))
        J = on(host.actions[::2])
        d = xp.stack([xv[i] for i in (0, 3, 1, 4)]) - torus(1.0, J)[0][:, 0, 0]
        d = on(inv) @ (d - sg(d))
        J = J + d[2:]
        coeffs, Oms = [], []
        for a in amps:
            K, Om = torus(a, J * on([a * a, 1.0]), d[:2])
            Omphi, dphi = LT.azimuth(K, Om, cut)
            c, *_ = G.coefficients(_concat(xp)([K, dphi[None]]))
            coeffs.append(c / on(host._power(a)))
            Oms.append(xp.stack([Om[0], Omphi, Om[1]]))
            if a == 1.0:
                dphi0 = dphi[0, 0] + sum(x[0, 0] * t for x, t in zip(G.d(dphi), th))
        self.amplitudes, self._node_errors = amps, host._node_errors
        self._nl, self._nf = host._nl, host._nf
        self.actions = xp.stack([J[0], LT.Lz, J[1]])
        self.angles = xp.stack([on(th[0]), xv[5] - dphi0, on(th[1])])
        self._bk = xp, dev
        self._coeffs, self._Oms = xp.stack(coeffs), xp.stack(Oms)

    def _power(self, a):
        """a^min(|k|, 8) for the libration harmonics k: the size of a
        harmonic as a function of the libration amplitude"""
        return a ** numpy.minimum(numpy.fabs(self._nl), 8.0)[None, :, None]

    @staticmethod
    def _shifted(G, K, th):
        """The torus K with its origin moved to the angles th"""
        F, nl, nf = G.coefficients(K)
        F = F * numpy.exp(1j * (nl[:, None] * th[0] + nf[None, :] * th[1]))
        out = numpy.zeros(K.shape, dtype="complex")
        out[:, nl.astype("int")[:, None], nf.astype("int")[None, :]] = F
        return numpy.fft.ifft2(out).real * G.Nr * G.Nz

    @staticmethod
    def _scaled(G, K, s):
        """The torus K with its libration harmonic k scaled by s^min(|k|, 8)"""
        F, nl, nf = G.coefficients(K)
        F = F * s ** numpy.minimum(numpy.fabs(nl), 8.0)[None, :, None]
        out = numpy.zeros(K.shape, dtype="complex")
        out[:, nl.astype("int")[:, None], nf.astype("int")[None, :]] = F
        return numpy.fft.ifft2(out).real * G.Nr * G.Nz

    def _inputs(self, *ts):
        """The namespace of the evaluation (that of the set-up, or that of the
        inputs), whether the actions are those of one torus, the shape of the
        output, and the inputs as flat arrays"""
        xp, dev = self._bk or (get_namespace(*ts), None)
        one = all(numpy.ndim(t) == 0 for t in ts[:3])
        if xp is numpy:
            ts = [numpy.asarray(t, dtype="float") for t in ts]
        else:
            dev = dev or device_of(*ts)
            ts = [_as64(xp, t, dev) for t in ts]
        ts = xp.broadcast_arrays(*ts)
        ts = [xp.reshape(t, (-1,)) for t in ts], tuple(ts[0].shape)
        self._check_actions(*ts[0][:3])
        return xp, one, ts[1], ts[0]

    def _check_actions(self, jr, jphi, jz):
        """Raise an error for actions outside of the family (where known)"""
        if under_trace(jr, jphi, jz):
            return None
        J, jr, jphi, jz = (
            as_numpy(stop_gradient(t)) for t in (self.actions, jr, jphi, jz)
        )
        lo, hi = J[0] * self.amplitudes[[0, -1]] ** 2.0
        if not (
            numpy.allclose(jphi, J[1], rtol=1e-8, atol=1e-12)
            and numpy.allclose(jz, J[2], rtol=1e-8, atol=1e-12)
            and numpy.all(jr >= lo * (1.0 - 1e-8))
            and numpy.all(jr <= hi * (1.0 + 1e-8))
        ):
            raise ValueError(
                "actionAngleIslandInverse evaluates the tori of its orbit's island "
                "with the angular momentum and the loop action of the attribute "
                "actions, and with a libration action in the family's range (that "
                "of the orbit's torus alone without amplitudes=)"
            )

    def _tori(self, xp, jr, coeffs=True):
        """The Fourier coefficients (also None) and the frequencies of the tori
        with the libration actions jr: those of the four nearest tori of the
        family, with the harmonics' powers of the amplitude divided out,
        interpolated in the libration action"""
        dev = device_of(jr)
        on = lambda a: asarray_on_device(xp, a, dev)  # noqa: E731
        x, xs = jr / on(self.actions)[0], on(self.amplitudes**2.0)
        if len(xs) == 1:
            x = stop_gradient(x)
        near = xp.argsort(xp.abs(xs[None] - stop_gradient(x)[:, None]), axis=1)[:, :4]
        xn, eye = xs[near], on(numpy.eye(near.shape[1]))
        w = xp.prod(
            (
                x[:, None, None]
                - xn[:, None, :]
                + eye * (1.0 - x[:, None, None] + xn[:, None, :])
            )
            / (xn[:, :, None] - xn[:, None, :] + eye),
            axis=2,
        )
        # the weights of all tori of the family
        n = on(numpy.arange(len(self.amplitudes)))
        w = xp.sum(w[:, :, None] * (near[:, :, None] == n), axis=1)
        C = None
        if coeffs:
            C = on(self._coeffs)
            C = xp.tensordot(_cast(xp, w, C.dtype), C, axes=1)
            k = on(numpy.minimum(numpy.fabs(self._nl), 8.0))
            C = C * (xp.sqrt(x)[:, None] ** k[None, :])[:, None, :, None]
        return C, w @ on(self._Oms)

    def _evaluate(self, jr, jphi, jz, angler, anglephi, anglez, **kwargs):
        return self._xvFreqs(jr, jphi, jz, angler, anglephi, anglez, **kwargs)[:6]

    def _xvFreqs(self, jr, jphi, jz, angler, anglephi, anglez, **kwargs):
        xp, one, shape, (jl, _, _, thl, thp, thf) = self._inputs(
            jr, jphi, jz, angler, anglephi, anglez
        )
        nl, nf = (asarray_on_device(xp, n, device_of(jl)) for n in (self._nl, self._nf))
        nC = 5 * len(self._nf)

        def series(C, thl, thf):
            # the series C[1 or points, ...] at the points
            el = xp.exp(1j * nl[None, :] * thl[:, None])
            ef = xp.exp(1j * nf[None, :] * thf[:, None])
            if C.shape[0] == 1:
                C = xp.reshape(xp.permute_dims(C[0], (1, 0, 2)), (len(self._nl), -1))
                part = xp.reshape(el @ C, (-1, 5, len(self._nf)))
            else:
                part = xp.einsum("tcij,ti->tcj", C, el)
            return xp.real(xp.einsum("tcj,tj->tc", part, ef))

        def torus(jl, thl, thf):
            # the points of one torus
            C, Om = self._tori(xp, jl)
            (out,) = map_row_chunks(
                xp, lambda *th: (series(C, *th),), (thl, thf), max(4_000_000 // nC, 1)
            )
            return out, xp.broadcast_to(Om, (thl.shape[0], 3))

        def points(jl, thl, thf):
            # a torus for each point
            C, Om = self._tori(xp, jl)
            return series(C, thl, thf), Om

        if one:
            out, Om = torus(jl[:1], thl, thf)
        elif xp is numpy:
            out, Om = numpy.empty((len(jl), 5)), numpy.empty((len(jl), 3))
            jls, inv = numpy.unique(jl, return_inverse=True)
            for k in range(len(jls)):
                sel = numpy.flatnonzero(inv == k)
                out[sel], Om[sel] = torus(jls[k : k + 1], thl[sel], thf[sel])
        else:
            out, Om = map_row_chunks(
                xp, points, (jl, thl, thf), max(4_000_000 // (nC * len(self._nl)), 1)
            )
        R, z, pR, pz, dphi = (out[:, c] for c in range(5))
        xv = (R, pR, self.actions[1] / R, z, pz, thp + dphi)
        return tuple(xp.reshape(x, shape) for x in xv) + tuple(
            Om[0, c] if one else xp.reshape(Om[:, c], shape) for c in range(3)
        )

    def _Freqs(self, jr, jphi, jz, **kwargs):
        xp, _, shape, (jl, *_) = self._inputs(jr, jphi, jz)
        Om = self._tori(xp, jl, coeffs=False)[1]
        return tuple(
            Om[0, c] if shape == () else xp.reshape(Om[:, c], shape) for c in range(3)
        )

    def invariance_error(self, jr, jphi, jz):
        """
        Return the invariance error of a torus after each Newton step.

        Parameters
        ----------
        jr : float or Quantity
            Libration action.
        jphi : float or Quantity
            Angular momentum.
        jz : float or Quantity
            Action of the loop.

        Returns
        -------
        numpy.ndarray
            The rms over the torus of the difference between the flow of the potential and the motion along the torus at its frequencies, relative to the rms flow, within the modes that the torus holds: for the orbit's torus, for the torus fitted to the orbit and after each Newton step (the last two steps move the torus onto the orbit's initial point); for another torus of a family, of the family's nearest torus: after the step from the previous torus and after each further Newton step.

        Notes
        -----
        - 2026-12-26 - Written - Bovy (UofT)
        """
        J = [
            conversion.parse_angmom(t, ro=self._ro, vo=self._vo) for t in (jr, jphi, jz)
        ]
        xp, _, _, (jl, *_) = self._inputs(*J)
        x = float(as_numpy(stop_gradient(jl[0] / self.actions[0])))
        errs = self._node_errors[numpy.argmin(numpy.fabs(self.amplitudes**2.0 - x))]
        return errs if xp is numpy else asarray_on_device(xp, errs, device_of(jl))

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
import warnings

import numpy
from scipy import optimize

from ..potential import vcirc
from ..potential.Potential import _check_potential_list_and_deprecate
from ..util import galpyWarning
from .actionAngleInverse import actionAngleInverse
from .actionAngleLiftInverse import _fourier_sum, _LiftedTorus, _TorusGrid


def _loop_crossings(R, vR, nmax=12, frac=0.8):
    """The number of crossings of the surface of section per loop of a
    trapped orbit, from (R, vR) at its crossings: the smallest n > 1 for
    which every n-th crossing stays in one island of the section (a spread
    below frac of that of all crossings), and otherwise 1"""
    x = numpy.array([(R - R.mean()) / R.std(), (vR - vR.mean()) / vR.std()])
    for n in range(2, nmax + 1):
        spread = [
            ((x[:, i::n] - x[:, i::n].mean(axis=1, keepdims=True)) ** 2).sum(axis=0)
            for i in range(n)
        ]
        if max(numpy.sqrt(s.mean() / 2.0) for s in spread) < frac:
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
    """Inverse action-angle transformation for the tori of a resonant island of a general axisymmetric potential: the tori of orbits that are trapped by a resonance of the radial and vertical motions, set up from one such orbit"""

    def __init__(
        self,
        pot=None,
        orbit=None,
        nmodes=(32, 512),
        nloops=400,
        tol=1e-10,
        maxiter=20,
        cut=1e-3,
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
            Number of Fourier modes of the torus in its two angles: that of the libration around the resonant periodic orbit and that of the loop (the orbit's path in the meridional plane, which nearly closes after a few radial and vertical periods).
        nloops : int, optional
            Number of loops of the orbit that the torus is fitted to; at least a few times the number of coefficients in the libration angle, 2 nmodes[0] + 1.
        tol : float, optional
            Invariance error at which the Newton iteration stops.
        maxiter : int, optional
            Maximum number of Newton steps.
        cut : float, optional
            Fourier modes whose divisor n . Omega is below cut |Omega| are left out of a Newton step.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - The actions of the torus are (J_l, L_z, J_f): the action of the libration, the angular momentum, and the action of the loop; they and the angles of the orbit's initial point are the attributes ``actions`` and ``angles`` (internal units). The libration action is positive; the libration frequency has the sign of the derivative of the energy with respect to it and can be negative.
        - The methods take the actions and angles in the order of the other inverse transformations, (jr, jphi, jz, angler, anglephi, anglez), with the libration in the place of the radial motion and the loop in that of the vertical motion.
        - 2026-12-26 - Written - Bovy (UofT)

        """
        actionAngleInverse.__init__(self, ro=ro, vo=vo)
        if pot is None:
            raise OSError("Must specify pot= for actionAngleIslandInverse")
        self._pot = _check_potential_list_and_deprecate(pot)
        Ml, Mf = nmodes
        G = _TorusGrid((Ml, Mf), (4, 4))
        seed = _SeedOrbit(
            self._pot,
            [
                getattr(orbit, q)(use_physical=False)
                for q in ("R", "vR", "vT", "z", "vz")
            ],
        )
        Lz = float(orbit.R(use_physical=False) * orbit.vT(use_physical=False))
        # the loop: the crossings of z = 0 that the orbit repeats, and their period
        tc, Rc, vRc = seed.section(2048)
        tc = tc[:: _loop_crossings(Rc, vRc)]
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
        p0 = numpy.array([w0, _peak(power, 3) / 1024.0 * w0])

        def residual(p):
            ts, X = seed.sample(p[0], nloops, 4)
            return _libration_series(ts, X, p[1], min(Ml, 8))[1].ravel()

        w0, Ol = optimize.least_squares(
            residual, p0, method="lm", x_scale=p0 / nloops, xtol=1e-14, ftol=1e-14
        ).x
        ts, X = seed.sample(w0, nloops, G.Nz)
        C, _ = _libration_series(ts, X, Ol, Ml)
        k = numpy.arange(-Ml, Ml + 1)
        K = numpy.einsum("ckj,lk->clj", C, numpy.exp(1j * G.tr[:, :1] * k)).real
        LT = _LiftedTorus(self._pot, Lz, G)
        if LT.actions(K)[0] < 0.0:
            # the libration angle runs the way that makes its action positive
            K, Ol = K[:, -numpy.arange(G.Nr)], -Ol
        K = G.trunc(K)
        K, Om, errors, _ = LT.lift(K, LT.actions(K), tol, maxiter, cut)

        def offset():
            # the orbit's initial point from the torus's origin, along the
            # tangent vectors (angles) and the normal vectors (actions)
            D, N, _ = LT.torsion(K, Om)
            return numpy.linalg.solve(
                numpy.hstack([D[:, :, 0, 0], N[:, :, 0, 0]]), seed.xv0 - K[:, 0, 0]
            ).reshape((2, 2))

        for _ in range(2):
            # the torus that passes through the orbit's initial point
            dK, dOm, _ = LT.step(K, Om, LT.actions(K) + offset()[1], cut)
            K, Om = G.trunc(K + dK), Om + dOm
            errors = numpy.append(errors, LT.error(K, Om))
        th = offset()[0]
        if not errors[-1] < tol:
            warnings.warn(
                "actionAngleIslandInverse: the torus did not converge (invariance "
                f"error {errors[-1]:.1e}, tol={tol:g}); if the orbit is trapped by "
                "a resonance, its torus needs more modes (nmodes=) or more loops "
                "of the orbit (nloops=)",
                galpyWarning,
            )
        Omphi, dphi = LT.azimuth(K, Om, cut)
        J = LT.actions(K)
        self._errors = errors
        self._coeffs, self._nl, self._nf = G.coefficients(numpy.array([*K, dphi]))
        self._Om = numpy.array([Om[0], Omphi, Om[1]])
        self.actions = numpy.array([J[0], Lz, J[1]])
        # the angles of the orbit's initial point, next to the origin
        phi0 = orbit.phi(use_physical=False) if orbit.phasedim() == 6 else 0.0
        dphi0 = dphi[0, 0] + sum(d[0, 0] * t for d, t in zip(G.d(dphi), th))
        self.angles = numpy.array([th[0], phi0 - dphi0, th[1]])

    def _check_actions(self, jr, jphi, jz):
        if not all(
            numpy.allclose(j, a, rtol=1e-8, atol=1e-12)
            for j, a in zip((jr, jphi, jz), self.actions)
        ):
            raise ValueError(
                "actionAngleIslandInverse evaluates the torus of its orbit: the "
                "actions must be those of the attribute actions"
            )

    def _evaluate(self, jr, jphi, jz, angler, anglephi, anglez, **kwargs):
        return self._xvFreqs(jr, jphi, jz, angler, anglephi, anglez, **kwargs)[:6]

    def _xvFreqs(self, jr, jphi, jz, angler, anglephi, anglez, **kwargs):
        self._check_actions(jr, jphi, jz)
        shape = numpy.broadcast_shapes(
            *(numpy.shape(t) for t in (jr, jphi, jz, angler, anglephi, anglez))
        )
        thl, thp, thf = (
            numpy.broadcast_to(numpy.asarray(t, dtype="float"), shape).ravel()
            for t in (angler, anglephi, anglez)
        )
        out = numpy.empty((5, thl.size))
        for ii in range(0, thl.size, 4096):
            sel = slice(ii, ii + 4096)
            out[:, sel] = _fourier_sum(
                self._coeffs,
                numpy.exp(1j * self._nl[None, :] * thl[sel, None]),
                numpy.exp(1j * self._nf[None, :] * thf[sel, None]),
            ).real
        R, z, pR, pz, dphi = (o.reshape(shape) for o in out)
        return (R, pR, self.actions[1] / R, z, pz, thp.reshape(shape) + dphi) + (
            self._Freqs(jr, jphi, jz)
        )

    def _Freqs(self, jr, jphi, jz, **kwargs):
        self._check_actions(jr, jphi, jz)
        shape = numpy.broadcast_shapes(*(numpy.shape(t) for t in (jr, jphi, jz)))
        if shape == ():
            return tuple(self._Om)
        return tuple(numpy.full(shape, o) for o in self._Om)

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
            The rms over the torus of the difference between the flow of the potential and the motion along the torus at its frequencies, relative to the rms flow, within the modes that the torus holds: for the torus fitted to the orbit and after each Newton step (the last two steps move the torus onto the orbit's initial point).

        Notes
        -----
        - 2026-12-26 - Written - Bovy (UofT)
        """
        self._check_actions(jr, jphi, jz)
        return self._errors

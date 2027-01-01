###############################################################################
# actionAngleIslandInverse.py: the integrated orbits that tori are set up from
###############################################################################
import numpy

from ..potential import vcirc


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

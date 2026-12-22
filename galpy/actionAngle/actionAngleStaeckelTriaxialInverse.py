###############################################################################
# actionAngleStaeckelTriaxialInverse.py: inverse action-angle transformation
#   for triaxial potentials in the Staeckel approximation
#
#      methods:
#             __call__: returns (R,vR,vT,z,vz,phi)
#             xvFreqs: returns (R,vR,vT,z,vz,phi,Or,Op,Oz)
#             Freqs: returns (Or,Op,Oz)
###############################################################################
# In the coordinates (u,p,q) of actionAngleStaeckelTriaxial, each torus is one
# of a Staeckel potential with
#
#   p_k^2 = 2 w_k [E (tau-Dx) (tau-Dy) + I2 (tau-Dy) + I3 - F_k(tau)]
#
# for tau = (lambda,mu,nu) and w = (1/lambda,-1/mu,1/(Dx-nu)). It equals the
# potential along three lines: that of varying lambda at (mu,nu) = (Dy,0), the
# x axis, or, for the long-axis tubes, at (Dx,Dy), the z axis; that of varying
# mu at (lambda0,nu); and that of varying nu at (lambda0,mu0). Each coordinate
# librates, y = c + a sin(psi), or rotates, psi = y, and
#
#   theta_j = sum_kI dI_I/dJ_j int dpsi_k dp_k/dI_I dy_k/dpsi_k.
import numpy
from scipy.interpolate import PPoly
from scipy.optimize import brentq, minimize_scalar

from ..potential.Potential import _check_potential_list_and_deprecate
from ..util import conversion
from ..util._hermite import quintic_hermite_coeffs
from .actionAngleInverse import actionAngleInverse
from .actionAngleStaeckelTriaxial import _MIN_DELTA, actionAngleStaeckelTriaxial

_HALFPI = numpy.pi / 2.0
# the motion in (u,p,q) of each class: librations about zero ("plane"), about
# pi/2 ("mirror"), or away from the symmetry planes ("radial"), and rotations
_MOTIONS = {
    "box": ("plane", "plane", "plane"),
    "short-axis tube": ("radial", "rotation", "plane"),
    "inner long-axis tube": ("plane", "radial", "rotation"),
    "outer long-axis tube": ("radial", "mirror", "rotation"),
}
# lambda0 and mu0 as fractions of the torus's extent in lambda and mu. For a box,
# lambda0 is then close to Dx, where F_lambda and F_mu have to agree
_FLAMBDA, _FMU = 0.02, 0.3
# scan for the turning points: range of u and number of steps in every coordinate
_UMAX = 25.0
_NSCAN = 500
# numbers of samples of a period, doubled until the Fourier series is resolved
_NMIN, _NMAX = 128, 4096


class _NoTorus(Exception):
    """There is no torus of the orbit class with the requested integrals"""


class actionAngleStaeckelTriaxialInverse(actionAngleInverse):
    """Inverse action-angle transformation for triaxial potentials in the Staeckel approximation"""

    def __init__(self, *args, **kwargs):
        """
        Initialize an actionAngleStaeckelTriaxialInverse object.

        Parameters
        ----------
        pot : potential or a combined potential formed using addition (pot1+pot2+…) (3D)
            The potential; must be static and symmetric about the planes x=0, y=0, and z=0.
        delta1 : float or Quantity
            Focal length of the ellipsoidal coordinate system in the (x,y) plane, as for actionAngleStaeckelTriaxial.
        delta2 : float or Quantity
            Focal length of the ellipsoidal coordinate system in the (y,z) plane, as for actionAngleStaeckelTriaxial.
        orbit_class : str
            Class of the orbits: 'box', 'short-axis tube', 'inner long-axis tube', or 'outer long-axis tube' (see actionAngleStaeckelTriaxial.orbit_class).
        jrs : float, array-like, or Quantity
            Radial actions J_lambda of the tori to set up.
        jphis : float, array-like, or Quantity
            Azimuthal actions J_mu of the tori to set up; its sign is the sense of rotation of short-axis tubes.
        jzs : float, array-like, or Quantity
            Vertical actions J_nu of the tori to set up; its sign is the sense of rotation of long-axis tubes.
        maxiter : int, optional
            Maximum number of iterations of the solutions for the integrals and for the phases. Default is 100.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - The actions and angles are those of actionAngleStaeckelTriaxial. In a Staeckel potential, for which delta1 and delta2 are its focal lengths, the transformation is exact. In other potentials, every torus is that of a Staeckel potential that approximates the potential along three lines.
        - All actions have to be non-zero.
        - delta1 and delta2 smaller than 1e-4 (in internal units) are set to 1e-4.
        - 2026-12-22 - Started - Bovy (UofT).
        """
        actionAngleInverse.__init__(self, *args, **kwargs)
        for name in ("pot", "delta1", "delta2", "orbit_class", "jrs", "jphis", "jzs"):
            if name not in kwargs:
                raise OSError(
                    f"Must specify {name}= for actionAngleStaeckelTriaxialInverse"
                )
        self._pot = _check_potential_list_and_deprecate(kwargs["pot"])
        self._class = kwargs["orbit_class"]
        if self._class not in _MOTIONS:
            raise ValueError(f"orbit_class has to be one of {', '.join(_MOTIONS)}")
        self._maxiter = kwargs.get("maxiter", 100)
        # also checks the symmetry of the potential and the units
        self._aA = actionAngleStaeckelTriaxial(
            pot=self._pot,
            delta1=kwargs["delta1"],
            delta2=kwargs["delta2"],
            **{k: kwargs[k] for k in ("ro", "vo") if k in kwargs},
        )
        self._check_consistent_units()
        self._js = numpy.array(
            numpy.broadcast_arrays(
                *(
                    conversion._parse_grid_quantity(
                        kwargs[name], conversion.parse_angmom, ro=self._ro, vo=self._vo
                    )
                    for name in ("jrs", "jphis", "jzs")
                )
            ),
            dtype="float64",
        ).reshape((3, -1))
        # only the action of the rotation can be negative
        sign = numpy.array(
            [1.0 if m != "rotation" else -1.0 for m in _MOTIONS[self._class]]
        )
        if numpy.any(self._js == 0.0) or numpy.any(
            (self._js < 0.0) & (sign[:, None] > 0.0)
        ):
            raise ValueError(
                "The actions have to be positive, except for that of the rotation "
                "of a tube, which has to be non-zero"
            )
        self._sample = None
        self._tori = [self._setup_torus(j) for j in self._js.T]
        self._sample = None
        return None

    def _setup_torus(self, j):
        """The torus with actions j"""
        for start in self._starting_points(j):
            try:
                return _Torus(self._aA, self._class, *start, numpy.sign(j)).solve(
                    j, self._maxiter
                )
            except _NoTorus:
                continue
        raise RuntimeError(
            f"No {self._class} found with actions (jr,jphi,jz) = ({j[0]:g},{j[1]:g},"
            f"{j[2]:g}): these may be outside the range of the actions of this class"
        )

    def _search(self, x, v):
        """The points (x,v) that are on orbits of the class, and the
        logarithms of their actions"""
        R, phi = numpy.hypot(x[0], x[1]), numpy.arctan2(x[1], x[0])
        c, s = numpy.cos(phi), numpy.sin(phi)
        xv = (R, v[0] * c + v[1] * s, v[1] * c - v[0] * s, x[2], v[2], phi)
        indx = self._aA.orbit_class(*xv) == self._class
        with numpy.errstate(all="ignore"):
            logjs = numpy.log(
                numpy.fabs(self._aA(*(a[indx] for a in xv), use_physical=False))
            )
        return numpy.vstack((x, v))[:, indx], logjs

    def _starting_points(self, j, nbest=20):
        """(u,p,q) and their momenta for points on orbits of the class with
        the actions closest to j, found by random search"""
        rng = numpy.random.RandomState(1)
        phix = lambda r: self._aA._potential(r, 0.0 * r, 0.0 * r)
        if self._sample is None:
            # energies equal to the potential at r on the x axis: bound
            r = 10.0 ** rng.uniform(-3.0, 3.0, 4000)
            x = rng.normal(size=(3, 4000))
            x *= r * rng.uniform(size=4000) / numpy.sqrt(numpy.sum(x**2.0, axis=0))
            v = rng.normal(size=(3, 4000))
            v *= numpy.sqrt(
                2.0 * numpy.maximum(phix(r) - self._aA._potential(*x), 0.0)
            ) / numpy.sqrt(numpy.sum(v**2.0, axis=0))
            self._sample = self._search(x, v)
        points, logjs = self._sample
        for width in (0.3, 0.1, 0.03, 0.01, None):
            dist = numpy.sum((logjs - numpy.log(numpy.fabs(j))[:, None]) ** 2.0, axis=0)
            # (nan and inf are sorted to the end)
            best = numpy.argsort(dist, kind="stable")[:nbest]
            points, logjs = points[:, best], logjs[:, best]
            if width is None:
                break
            new = points[:, rng.randint(points.shape[1], size=500)]
            new = new * (1.0 + width * rng.normal(size=new.shape))
            x, v = new[:3], new[3:]
            bound = numpy.sum(v**2.0, axis=0) / 2.0 + self._aA._potential(*x) < phix(
                numpy.array([1e4])
            )
            new = self._search(x[:, bound], v[:, bound])
            points, logjs = (numpy.hstack((a, b)) for a, b in zip((points, logjs), new))
        for x in points.T:
            R, phi = numpy.hypot(x[0], x[1]), numpy.arctan2(x[1], x[0])
            c, s = numpy.cos(phi), numpy.sin(phi)
            setup = self._aA._setup(
                (R, x[3] * c + x[4] * s, x[4] * c - x[3] * s, x[2], x[5], phi), {}
            )
            yield (
                numpy.array([y[0] for y in setup["coords"]]),
                numpy.array([p[0] for p in setup["momenta"]]),
            )

    def _torus(self, j):
        """The torus that was set up with actions j"""
        dev = numpy.max(numpy.fabs(self._js - j[:, None]), axis=0)
        ii = numpy.argmin(dev)
        if not dev[ii] <= 1e-10 * (1.0 + numpy.max(numpy.fabs(j))):
            raise ValueError(
                f"(jr,jphi,jz) = ({j[0]},{j[1]},{j[2]}) is not one of the set-up tori"
            )
        return self._tori[ii]

    def _evaluate(self, *args, **kwargs):
        """(R,vR,vT,z,vz,phi) at (jr,jphi,jz,angler,anglephi,anglez)"""
        return self._xvFreqs(*args, **kwargs)[:6]

    def _xvFreqs(self, jr, jphi, jz, angler, anglephi, anglez, **kwargs):
        """(R,vR,vT,z,vz,phi,Omegar,Omegaphi,Omegaz)"""
        scalar = all(numpy.ndim(j) == 0 for j in (jr, jphi, jz))
        args = numpy.broadcast_arrays(
            *(
                numpy.atleast_1d(numpy.asarray(a, dtype="float64"))
                for a in (jr, jphi, jz, angler, anglephi, anglez)
            )
        )
        shape = args[0].shape
        args = numpy.array([a.ravel() for a in args])
        out = numpy.empty((9, args.shape[1]))
        tori, inv = numpy.unique(args[:3], axis=1, return_inverse=True)
        for ii, j in enumerate(tori.T):
            indx = inv.ravel() == ii
            torus = self._torus(j)
            out[:6, indx] = torus(args[3:, indx], self._maxiter)
            out[6:, indx] = torus.Omega[:, None]
        if scalar:
            return (
                *(o.reshape(shape) for o in out[:6]),
                *self._torus(tori[:, 0]).Omega,
            )
        return tuple(o.reshape(shape) for o in out)

    def _Freqs(self, jr, jphi, jz, **kwargs):
        """(Omegar,Omegaphi,Omegaz)"""
        j = numpy.broadcast_arrays(jr, jphi, jz)
        out = numpy.array(
            [self._torus(numpy.array(t)).Omega for t in zip(*(a.ravel() for a in j))]
        ).T
        return tuple(o.reshape(j[0].shape) if j[0].ndim > 0 else o[0] for o in out)


class _Torus:
    """A torus of the Staeckel model of a potential"""

    def __init__(self, aA, orbit_class, y, p, sign):
        """The torus through the coordinates y = (u,p,q) and momenta p"""
        self._potential, self._motions = aA._potential, _MOTIONS[orbit_class]
        self._class, self._sign = orbit_class, sign
        self.Dx, self.Dy, self.d1 = _foci(aA)
        self._xaxis, self._scan = "long-axis" not in orbit_class, {}
        self._reference(y[0], y[1])
        self._set(self._integrals(y, p))

    def _reference(self, u0, p0):
        """Set (u,p) of the reference lines"""
        self._u0, self._p0 = u0, p0
        # (the lambda line is always the same)
        self._scan = {k: v for k, v in self._scan.items() if k[0] == 0}
        self._Fu0 = self._F(0, u0)
        self._Fp0 = self._F(1, p0)

    # the coordinates, with differences between tau and the foci in forms that
    # are accurate close to these
    def _tau(self, k, y):
        """tau, tau-Dx, and tau-Dy"""
        d1, Dx, Dy = self.d1, self.Dx, self.Dy
        if k == 0:
            tx = d1 * numpy.sinh(y) ** 2.0
            return Dx + tx, tx, d1 * numpy.cosh(y) ** 2.0
        elif k == 1:
            ty = d1 * numpy.sin(y) ** 2.0
            return Dy + ty, -d1 * numpy.cos(y) ** 2.0, ty
        t = Dy * numpy.sin(y) ** 2.0
        return t, t - Dx, -Dy * numpy.cos(y) ** 2.0

    def _x(self, u, p, q):
        """The Cartesian position"""
        su, cu = numpy.sinh(u), numpy.cosh(u)
        lam, mu, nu = (self._tau(k, y)[0] for k, y in enumerate((u, p, q)))
        return numpy.array(
            [
                numpy.sqrt(self.d1 * (self.Dx - nu) / self.Dx) * su * numpy.cos(p),
                numpy.sqrt(self.d1) * cu * numpy.sin(p) * numpy.cos(q),
                numpy.sqrt(lam * mu / self.Dx) * numpy.sin(q),
            ]
        )

    def _F(self, k, y):
        """F_k in the gauge F_mu(M) = F_nu(N) = 0 for the lambda line at (M,N)"""
        y = numpy.asarray(y, dtype="float64")
        one = numpy.ones_like(y)
        t, tx, ty = self._tau(k, y)
        pM, tN = (0.0, t) if self._xaxis else (_HALFPI, ty)
        if k == 0:
            return (ty if self._xaxis else tx) * tN * self._Phi(y, pM * one, pM * one)
        lam0 = self._tau(0, self._u0)[0]
        N = 0.0 if self._xaxis else self.Dy
        if k == 1:
            phi = self._Phi(self._u0 * one, y, pM * one)
            return (t - lam0) * tN * phi + tN * self._Fu0 / (lam0 - N)
        mu0 = self._tau(1, self._p0)[0]
        phi = self._Phi(self._u0 * one, self._p0 * one, y)
        return (
            (t - lam0) * (t - mu0) * phi
            + (t - mu0) * self._Fu0 / (lam0 - mu0)
            - (t - lam0) * self._Fp0 / (lam0 - mu0)
        )

    def _Phi(self, u, p, q):
        """The potential at (u,p,q)"""
        x = self._x(u, p, q)
        return self._potential(*(a.ravel() for a in x)).reshape(x[0].shape)

    def _w(self, k, t):
        return 1.0 / t if k == 0 else -1.0 / t if k == 1 else 1.0 / (self.Dx - t)

    def _basis(self, k, y):
        """The coefficients of (E,I2,I3) in p_k^2/2"""
        t, tx, ty = self._tau(k, y)
        return self._w(k, t) * numpy.array([tx * ty, ty, numpy.ones_like(t)])

    def _integrals(self, y, p):
        """(E,I2,I3) of the coordinates y with momenta p"""
        rows, rhs = [], []
        for k in range(3):
            rows.append(self._basis(k, y[k]))
            w = self._w(k, self._tau(k, y[k])[0])
            rhs.append(p[k] ** 2.0 / 2.0 + w * self._F(k, y[k]))
        return numpy.linalg.solve(numpy.array(rows), numpy.array(rhs))

    def _p2(self, k, y, F=None):
        """p_k^2 at y"""
        F = self._F(k, y) if F is None else F
        kinetic = numpy.tensordot(self._I, self._basis(k, y), axes=1)
        return 2.0 * (kinetic - self._w(k, self._tau(k, y)[0]) * F)

    def _limits(self, k):
        """Center and amplitude of the libration of y_k (of pi/2-y_k when it
        is about pi/2)"""
        motion = self._motions[k]
        end = _UMAX if k == 0 else _HALFPI
        coord = (lambda y: _HALFPI - y) if motion == "mirror" else (lambda y: y)
        if (k, motion) not in self._scan:
            y = numpy.linspace(0.0, end, _NSCAN + 1)
            self._scan[k, motion] = y, self._F(k, coord(y))
        y, F = self._scan[k, motion]
        func = lambda x: float(self._p2(k, coord(x)))
        p2 = self._p2(k, coord(y), F=F)
        top = 0
        if motion == "radial":
            top = numpy.argmax(p2)
            if p2[top] <= 0.0:
                # a libration that is narrower than the steps of the scan
                step = y[1]
                xtop = minimize_scalar(
                    lambda x: -func(x),
                    bounds=(max(y[top] - step, 0.0), min(y[top] + step, end)),
                    method="bounded",
                    options={"xatol": 1e-12},
                ).x
                y, p2 = numpy.append(y, xtop), numpy.append(p2, func(xtop))
                indx = numpy.argsort(y)
                y, p2 = y[indx], p2[indx]
                top = numpy.argmax(p2)
        above, below = (
            numpy.flatnonzero(p2[top:] <= 0.0),
            numpy.flatnonzero(p2[:top] <= 0.0),
        )
        if (
            not p2[top] > 0.0
            or len(above) == 0
            or (motion == "radial" and len(below) == 0)
        ):
            raise _NoTorus()
        find = lambda lo, hi: brentq(func, y[lo], y[hi], xtol=1e-15, rtol=1e-15)
        up = find(top + above[0] - 1, top + above[0])
        if motion != "radial":
            return 0.0, up
        low = find(below[-1], below[-1] + 1)
        return 0.5 * (low + up), 0.5 * (up - low)

    def _coord(self, k, psi):
        """y_k at the phase psi"""
        c, a = self._ca[k]
        if self._motions[k] == "rotation":
            return psi
        y = c + a * numpy.sin(psi)
        return _HALFPI - y if self._motions[k] == "mirror" else y

    def _set(self, I):
        """Set up the torus with integrals I = (E,I2,I3)"""
        self._I = I
        self._ca, self._series, J, dJdI = [], [], [], []
        for k, motion in enumerate(self._motions):
            rot = motion == "rotation"
            self._ca.append((0.0, 1.0) if rot else self._limits(k))
            N, tail = _NMIN, numpy.inf
            while True:
                psi = 2.0 * numpy.pi * (numpy.arange(N) + 0.5) / N
                cos = 1.0 if rot else numpy.cos(psi)
                y = self._coord(k, psi)
                p2 = self._p2(k, y)
                if not numpy.all(p2 > 0.0):
                    raise _NoTorus()
                # p_k = P cos(psi) (P for a rotation) and dp_k/dI dy_k/dpsi
                P = numpy.sqrt(p2) / numpy.fabs(cos)
                g = self._ca[k][1] / P * self._basis(k, y)
                n = numpy.arange(N // 2 + 1)
                co = numpy.fft.rfft(numpy.vstack((g, P)), axis=1) / N
                co *= numpy.exp(-1j * n * numpy.pi / N)
                size = numpy.max(numpy.abs(co) / numpy.abs(co[:, :1]), axis=0)
                last, tail = tail, numpy.max(size[-N // 8 :])
                # (or down to the round-off in the momenta)
                if tail < 1e-13 or N >= _NMAX or 1e-8 > tail > 0.5 * last:
                    break
                N *= 2
            sign = self._sign[k]
            J.append(sign * self._ca[k][1] * numpy.mean(P * cos**2.0))
            dJdI.append(sign * co[:3, 0].real)
            self._series.append(co[:, : N // 2])
        self.J, self._dJdI = numpy.array(J), numpy.array(dJdI)
        self._dIdJ = numpy.linalg.inv(self._dJdI)
        self.Omega = self._dIdJ[0]
        return self

    def solve(self, j, maxiter):
        """Change this torus to that with actions j"""
        for _ in range(maxiter):
            self._solve_integrals(j, maxiter)
            # move the reference lines to their place for this torus
            u, p = (
                numpy.sort(self._coord(k, numpy.array([-_HALFPI, 0.0, _HALFPI])))
                for k in range(2)
            )
            lo, hi = (
                numpy.array([max(u[0], 0.0), max(p[0], 0.0)]),
                numpy.array([u[-1], min(p[-1], _HALFPI)]),
            )
            if self._motions[1] == "rotation":
                lo[1], hi[1] = 0.0, _HALFPI
            s2 = numpy.sinh([lo[0], hi[0]]) ** 2.0
            u0 = numpy.arcsinh(numpy.sqrt(s2[0] + _FLAMBDA * (s2[1] - s2[0])))
            s2 = numpy.sin([lo[1], hi[1]]) ** 2.0
            p0 = numpy.arcsin(numpy.sqrt(s2[0] + _FMU * (s2[1] - s2[0])))
            if max(abs(u0 - self._u0), abs(p0 - self._p0)) < 1e-6:
                break
            y = numpy.array([self._coord(k, 0.7) for k in range(3)])
            mom = numpy.sqrt([self._p2(k, y[k]) for k in range(3)])
            self._reference(u0, p0)
            self._set(self._integrals(y, mom))
        self._tabulate()
        return self

    def _solve_integrals(self, j, maxiter):
        """Newton's method for the integrals of the torus with actions j"""
        scale = numpy.sum(numpy.fabs(j))
        for _ in range(maxiter):
            I, dj = self._I, j - self.J
            dist = numpy.max(numpy.fabs(dj))
            if dist < 1e-11 * scale:
                return None
            step, frac = numpy.linalg.solve(self._dJdI, dj), 1.0
            while True:
                try:
                    self._set(I + frac * step)
                    if numpy.max(numpy.fabs(j - self.J)) < dist:
                        break
                except _NoTorus:
                    pass
                frac /= 2.0
                if frac < 1e-6:
                    raise _NoTorus()
        raise _NoTorus()

    def _tabulate(self):
        """Tables of int_0^psi dpsi dp_k/dI dy_k/dpsi, less its secular part,
        and of P for every coordinate, from their Fourier series"""
        self._int, self._dint, self._P, self._start = [], [], [], []
        for k in range(3):
            co = self._series[k]
            n = numpy.arange(co.shape[1])
            N = 16 * co.shape[1]
            psi = 2.0 * numpy.pi * numpy.arange(N + 1) / N
            on_grid = lambda c: (
                numpy.take(
                    numpy.fft.irfft(c * N, n=N, axis=1),
                    range(N + 1),
                    axis=1,
                    mode="wrap",
                ).T
            )
            coeffs = lambda *d: quintic_hermite_coeffs(numpy, *d, numpy.diff(psi))
            g = co[:3].copy()
            g[:, 0] = 0.0
            G = g / (1j * numpy.maximum(n, 1))
            self._int.append(
                PPoly(
                    coeffs(on_grid(G), on_grid(g), on_grid(1j * n * g)),
                    psi,
                    extrapolate="periodic",
                )
            )
            self._dint.append(self._int[k].derivative())
            P = co[3:]
            self._P.append(
                PPoly(
                    coeffs(on_grid(P), on_grid(1j * n * P), on_grid(-(n**2.0) * P)),
                    psi,
                    extrapolate="periodic",
                )
            )
            # starting values for the inversion in _phase
            psi = self._zero(k) + numpy.pi * numpy.linspace(0.0, 1.0, N // 2 + 1)
            self._start.append(
                (self._integral(k, psi)[2] / self._series[k][2, 0].real, psi)
            )
        return None

    def _zero(self, k):
        """The phase of y_k at which its contribution to the angles vanishes"""
        return -_HALFPI if self._motions[k] == "radial" else 0.0

    def _integral(self, k, psi):
        """int dpsi dp_k/dI dy_k/dpsi from _zero to psi"""
        zero = self._zero(k)
        return (
            self._series[k][:3, :1].real * (psi - zero)
            + (self._int[k](psi) - self._int[k](zero)).T
        )

    def _phase(self, k, x):
        """psi_k at which the I3 component of _integral, which is monotonic,
        is x times its mean slope"""
        mean = self._series[k][2, 0].real
        turn = numpy.pi * numpy.floor(x / numpy.pi)
        lo = self._zero(k) + turn
        hi = lo + numpy.pi
        psi = turn + numpy.interp(x - turn, *self._start[k])
        for _ in range(60):
            diff = self._integral(k, psi)[2] / mean - x
            lo, hi = (
                numpy.where(diff < 0.0, psi, lo),
                numpy.where(diff < 0.0, hi, psi),
            )
            new = psi - diff / (1.0 + self._dint[k](psi)[:, 2] / mean)
            # (a converged point is at an edge of its bracket)
            new = numpy.where((new < lo) | (new > hi), 0.5 * (lo + hi), new)
            change = numpy.max(numpy.fabs(new - psi) / (1.0 + numpy.fabs(psi)))
            psi = new
            # (Newton's method converges quadratically)
            if change < 1e-9:
                break
        return psi

    def __call__(self, theta, maxiter):
        """(R,vR,vT,z,vz,phi) at angles theta [3,n]"""
        # Newton's method in the I3 components of the integrals over the
        # phases: these are monotonic, and the matrix is then bounded also
        # close to the boundaries between the orbit classes
        theta = (theta + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        mean = numpy.array([self._series[k][2, 0].real for k in range(3)])

        def residual(x):
            psi = [self._phase(k, x[k]) for k in range(3)]
            total = sum(self._sign[k] * self._integral(k, psi[k]) for k in range(3))
            return psi, self._dIdJ.T @ total - theta

        x = self._sign[:, None] * theta
        psi, res = residual(x)
        size = numpy.full(theta.shape[1], numpy.inf)
        for _ in range(maxiter):
            last, size = size, numpy.max(numpy.fabs(res), axis=0)
            # to 1e-12, or until it no longer improves because of round-off
            if numpy.all((size < 1e-12) | ((size < 1e-9) & (size > 0.5 * last))):
                break
            matrix = []
            for k in range(3):
                _, tx, ty = self._tau(k, self._coord(k, psi[k]))
                matrix.append(
                    self._sign[k]
                    * mean[k]
                    * self._dIdJ.T
                    @ numpy.array([tx * ty, ty, numpy.ones_like(ty)])
                )
            step = numpy.linalg.solve(
                numpy.array(matrix).transpose(2, 1, 0), res.T[:, :, None]
            )[:, :, 0].T
            frac = numpy.minimum(
                1.0, 1.5 / numpy.maximum(numpy.max(numpy.fabs(step), axis=0), 1.5)
            )
            for _ in range(20):
                psi, new = residual(x - frac * step)
                worse = (numpy.max(numpy.fabs(new), axis=0) > size) & (size > 1e-10)
                if not numpy.any(worse):
                    break
                frac = numpy.where(worse, frac / 2.0, frac)
            x, res = x - frac * step, new
        y = [self._coord(k, psi[k]) for k in range(3)]
        p = []
        for k, motion in enumerate(self._motions):
            mom = self._sign[k] * self._P[k](psi[k])[:, 0]
            if motion != "rotation":
                mom = mom * numpy.cos(psi[k])
            p.append(-mom if motion == "mirror" else mom)
        return self._xv(y, p)

    def _xv(self, y, p):
        """(R,vR,vT,z,vz,phi) at the coordinates y = (u,p,q) with momenta p"""
        x = self._x(*y)
        (su, sp, sq), (cu, cp, cq) = (
            (numpy.sinh(y[0]), numpy.sin(y[1]), numpy.sin(y[2])),
            (numpy.cosh(y[0]), numpy.cos(y[1]), numpy.cos(y[2])),
        )
        lam, mu, nu = (self._tau(k, y[k])[0] for k in range(3))
        d1, Dx, Dy = self.d1, self.Dx, self.Dy
        rd1 = numpy.sqrt(d1)
        f, g = numpy.sqrt((Dx - nu) / Dx), numpy.sqrt(lam * mu / Dx)
        dx = numpy.array(
            [
                [rd1 * cu * cp * f, rd1 * su * sp * cq, sq * g * d1 * su * cu / lam],
                [-rd1 * su * sp * f, rd1 * cu * cp * cq, sq * g * d1 * sp * cp / mu],
                [-rd1 * su * cp * Dy * sq * cq / (Dx * f), -rd1 * cu * sp * sq, g * cq],
            ]
        )
        v = sum(p[k] * dx[k] / numpy.sum(dx[k] ** 2.0, axis=0) for k in range(3))
        R, phi = numpy.hypot(x[0], x[1]), numpy.arctan2(x[1], x[0])
        c, s = numpy.cos(phi), numpy.sin(phi)
        return numpy.array(
            [R, v[0] * c + v[1] * s, v[1] * c - v[0] * s, x[2], v[2], phi]
        )


def _foci(aA):
    """Dx, Dy, and delta1^2 of an actionAngleStaeckelTriaxial instance"""
    d1, Dy = (max(d, _MIN_DELTA) ** 2.0 for d in (aA._delta1, aA._delta2))
    return d1 + Dy, Dy, d1

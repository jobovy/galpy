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
#
# A torus is specified by its three turning points: that p_k = 0 at each is a
# linear system for (E,I2,I3), lambda0 and mu0 are functions of them, and they
# can be chosen independently of each other in every orbit class.
import numpy
from scipy.interpolate import PPoly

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
# numbers of samples of a period, doubled until the Fourier series is resolved
_NMIN, _NMAX = 128, 4096
# number of starting points tried in the search for a torus with given actions
_NSTART = 4


class _NoTorus(Exception):
    """There is no torus of the orbit class with the requested turning points or
    actions"""


# (a singular matrix: two turning points that coincide)
_FAILURES = (_NoTorus, numpy.linalg.LinAlgError)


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
        self._tori = [self._setup_torus(j) for j in self._js.T]
        return None

    def _setup_torus(self, j):
        """The torus with actions j"""
        try:
            return _Torus(self._aA, self._class, numpy.sign(j)).solve(j, self._maxiter)
        except _FAILURES:
            raise RuntimeError(
                f"No {self._class} found with actions (jr,jphi,jz) = ({j[0]:g},"
                f"{j[1]:g},{j[2]:g}): these may be outside the range of the actions "
                "of this class"
            ) from None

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

    def __init__(self, aA, orbit_class, sign):
        self._potential, self._motions = aA._potential, _MOTIONS[orbit_class]
        self._class, self._sign = orbit_class, sign
        self.Dx, self.Dy, self.d1 = _foci(aA)
        self._xaxis = "long-axis" not in orbit_class

    def _turning_points(self, labels):
        """The limits of (u,p,q) at the labels: the logarithm of the largest
        sinh(u) and, as ln[x/(1-x)], two numbers x between 0 and 1, which are
        e^2 for a radial libration, with (1-e)/(1+e) the ratio of sinh^2(u) or
        sin^2(p) at its two turning points, or sin^2 of the amplitude of another
        libration. An action that vanishes is proportional to its x"""
        x = 1.0 / (1.0 + numpy.exp(-labels[1:]))
        ratio = 1.0 / (1.0 + numpy.exp(labels[1])) / (1.0 + numpy.sqrt(x[0])) ** 2.0
        angle = lambda s2: numpy.arcsin(numpy.sqrt(s2))
        su = numpy.exp(labels[0])
        limits = [[0.0, numpy.arcsinh(su)], [0.0, _HALFPI], [0.0, _HALFPI]]
        if self._motions[0] == "radial":
            limits[0][0] = numpy.arcsinh(su * numpy.sqrt(ratio))
        if self._motions[1] == "plane":
            limits[1][1] = angle(x[0])
        elif self._motions[1] == "radial":
            limits[1] = [angle(ratio * x[1]), angle(x[1])]
        elif self._motions[1] == "mirror":
            limits[1][0] = _HALFPI - angle(x[1])
        if self._motions[2] == "plane":
            limits[2][1] = angle(x[1])
        return numpy.array(limits)

    def _set_labels(self, labels):
        """Set up the torus with these labels (see _turning_points)"""
        limits = self._turning_points(labels)
        s2 = numpy.sinh(limits[0]) ** 2.0
        self._u0 = numpy.arcsinh(numpy.sqrt(s2[0] + _FLAMBDA * (s2[1] - s2[0])))
        s2 = numpy.sin(limits[1]) ** 2.0
        self._p0 = numpy.arcsin(numpy.sqrt(s2[0] + _FMU * (s2[1] - s2[0])))
        self._Fu0 = self._F(0, self._u0)
        self._Fp0 = self._F(1, self._p0)
        self._ca, rows, rhs = [], [], []
        for k, (motion, (lo, hi)) in enumerate(zip(self._motions, limits)):
            # center and amplitude of y_k, or of pi/2-y_k for "mirror"
            self._ca.append(
                {
                    "plane": (0.0, hi),
                    "mirror": (0.0, _HALFPI - lo),
                    "radial": (0.5 * (lo + hi), 0.5 * (hi - lo)),
                    "rotation": (0.0, 1.0),
                }[motion]
            )
            ends = {"plane": [hi], "mirror": [lo], "radial": [lo, hi], "rotation": []}
            for y in ends[motion]:
                rows.append(self._basis(k, y))
                rhs.append(self._w(k, self._tau(k, y)[0]) * self._F(k, y))
        return self._set(numpy.linalg.solve(numpy.array(rows), numpy.array(rhs)))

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

    def _p2(self, k, y):
        """p_k^2 at y"""
        kinetic = numpy.tensordot(self._I, self._basis(k, y), axes=1)
        return 2.0 * (kinetic - self._w(k, self._tau(k, y)[0]) * self._F(k, y))

    def _rounding(self, k, y):
        """The round-off in p_k^2: that in the terms that it is the sum of"""
        terms = numpy.fabs(self._I[:, None] * self._basis(k, y))
        return 64.0 * numpy.finfo(float).eps * numpy.max(terms)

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
        self._series, J, dJdI = [], [], []
        for k, motion in enumerate(self._motions):
            rot = motion == "rotation"
            N, tail = _NMIN, numpy.inf
            while True:
                psi = 2.0 * numpy.pi * (numpy.arange(N) + 0.5) / N
                y = self._coord(k, psi)
                p2 = self._p2(k, y)
                if not numpy.all(p2 > 0.0):
                    # (for an oscillation of very small amplitude, only because of
                    # the round-off close to the turning points)
                    if N > _NMIN and numpy.min(p2) > -self._rounding(k, y):
                        break
                    raise _NoTorus()
                # p_k = P cos(psi) (P for a rotation) and dp_k/dI dy_k/dpsi
                cos = 1.0 if rot else numpy.cos(psi)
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
            self._series.append(co[:, :-1])
        self.J, self._dJdI = numpy.array(J), numpy.array(dJdI)
        self._dIdJ = numpy.linalg.inv(self._dJdI)
        self.Omega = self._dIdJ[0]
        return self

    def solve(self, j, maxiter):
        """Set up the torus with actions j: Newton's method for the logarithms
        of the actions in the labels"""
        target, scale = numpy.log(numpy.fabs(j)), numpy.sum(numpy.fabs(j))

        def residual(labels):
            try:
                return numpy.log(numpy.fabs(self._set_labels(labels).J)) - target
            except _FAILURES:
                return numpy.full(3, numpy.inf)

        # the round-off in the logarithm of an action: that in the largest
        noise = 1e-13 * scale / numpy.fabs(j)
        misfit = lambda res: numpy.sum((res * (numpy.fabs(res) > noise)) ** 2.0)
        # start from the shape that the relative sizes of the actions suggest
        # and the sizes of the orbit that give the closest actions
        frac = numpy.fabs(j) / scale
        shape = {
            "box": frac[1:],
            "short-axis tube": frac[[0, 2]],
            "inner long-axis tube": numpy.array([frac[1], 0.5]),
            "outer long-axis tube": frac[:2],
        }[self._class]
        shape = numpy.log(shape / (1.0 - shape))
        starts = [numpy.append(x, shape) for x in numpy.linspace(-6.0, 6.0, 13)]
        starts = sorted(((x, residual(x)) for x in starts), key=lambda s: misfit(s[1]))
        for labels, res in starts[:_NSTART]:
            if numpy.all(numpy.isfinite(res)) and self._newton(
                residual, labels, res, noise, maxiter
            ):
                self._tabulate()
                return self
        raise _NoTorus()

    def _newton(self, residual, labels, res, noise, maxiter):
        """Newton's method for the labels at which residual vanishes, from labels
        with the residual res; returns whether it converged"""
        for _ in range(maxiter):
            if numpy.all(numpy.fabs(res) < 10.0 * noise):
                residual(labels)
                return True
            # (the round-off is then at most 1e-9/|J_k| times the largest action)
            eps = 1e-4
            jac = [(residual(labels + eps * e) - res) / eps for e in numpy.eye(3)]
            if not numpy.all(numpy.isfinite(jac)):
                return False
            inverse = numpy.linalg.pinv(numpy.array(jac).T)
            step = -inverse @ res
            frac = 1.0 / max(1.0, numpy.max(numpy.fabs(step)) / 2.0)
            # Progress is that in the labels, through the matrix of this step: the
            # logarithm of a small action can vary much faster than the others
            clean = lambda res: numpy.where(numpy.fabs(res) > noise, res, 0.0)
            misfit = lambda res: (
                numpy.sum((inverse @ clean(res)) ** 2.0)
                if numpy.all(numpy.isfinite(res))
                else numpy.inf
            )
            dist = misfit(res)
            new = residual(labels + frac * step)
            while not misfit(new) < dist:
                frac /= 2.0
                if frac < 1e-6:
                    return False
                new = residual(labels + frac * step)
            labels, res = labels + frac * step, new
        return False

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

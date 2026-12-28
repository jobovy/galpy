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
# for tau = (lambda,mu,nu) and w = (1/lambda,-1/mu,1/(Dx-nu)): that of
# TriaxialStaeckelWrapperPotential, which equals the potential along three lines
# through a reference point, up to small corrections, for a reference point that
# follows the torus (_reference). Each coordinate
# librates, y = c + a sin(psi), or rotates, psi = y, and
#
#   theta_j = sum_kI dI_I/dJ_j int dpsi_k dp_k/dI_I dy_k/dpsi_k.
#
# A torus is specified by its three turning points: that p_k = 0 at each is a
# linear system for (E,I2,I3), the reference point is a function of them, and they
# can be chosen independently of each other in every orbit class.
#
# An interpolated family generates the transformation with sum_k S_k(y_k,J),
#
#   S_k = 2 J_k [chi/2 - sin(2 chi)/4], chi = x + sum_n m_n sin(n x), x = psi + pi/2
#
# for a libration (the action of a harmonic oscillator at the anomaly chi) and
# S_k = J_k y_k + sum_n s_n sin(2 n y_k) for a rotation. (c,a^2/J_k,m_n) and s_n
# are interpolated in labels of the turning points. The angles use the derivatives
# of the interpolants, so that the transformation is canonical for any tables.
import copy
import functools
import warnings

import numpy
from numpy.polynomial import chebyshev
from scipy.interpolate import PPoly

from ..potential.Potential import (
    _check_potential_list_and_deprecate,
    _evaluatePotentials,
)
from ..potential.TriaxialStaeckelWrapperPotential import (
    TriaxialStaeckelWrapperPotential,
)
from ..util import conversion, galpyWarning
from ..util._hermite import quintic_hermite_coeffs
from .actionAngleInverse import actionAngleInverse
from .actionAngleStaeckelTriaxial import (
    _MIN_DELTA,
    _reference,
    actionAngleStaeckelTriaxial,
)

_HALFPI = numpy.pi / 2.0
# the motion in (u,p,q) of each class: librations about zero ("plane"), about
# pi/2 ("mirror"), or away from the symmetry planes ("radial"), and rotations
_MOTIONS = {
    "box": ("plane", "plane", "plane"),
    "short-axis tube": ("radial", "rotation", "plane"),
    "inner long-axis tube": ("plane", "radial", "rotation"),
    "outer long-axis tube": ("radial", "mirror", "rotation"),
}
# numbers of samples of a period, doubled until the Fourier series is resolved
_NMIN, _NMAX = 128, 4096
# Estimated relative error of the frequencies of a family above which there is a warning,
# and the typical ratio of successive orders of the interpolation in the size
_MAXERROR, _SIZE_RATIO = 0.1, 0.15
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
        setup_interp : bool, optional
            If True, set up a family of tori that can be evaluated at any actions in its range, instead of tori with given actions; jrs, jphis, and jzs are not used then.
        Rmin, Rmax : float or Quantity, optional
            Range of sizes of the tori of a family: the distance along the x axis that corresponds to the turning point in lambda, or, for a radial libration in lambda, to the mean of the squares of those of its two turning points. Defaults are 0.5 and 2.
        nR : int, optional
            Number of sizes of the tori of a family. Default is 6.
        nshape : int, optional
            Number of values of each of the two labels of the shape of the tori of a family; 1.5 times as many are used for the second label of inner long-axis tubes, which is between two boundaries. Default is 9.
        shape_max : float, optional
            Largest value of the labels of the shape, which are between 0, where an action vanishes, and 1, at a boundary between orbit classes, where the interpolation is singular. Default is 0.9. With the default grid, the frequencies are then typically accurate to about 0.1% in Staeckel potentials and to 1% to 3% at worst, close to the largest shape; the largest errors of the actions are 1e-4 to 2e-4 of their sum. Values closer to 1 need more shapes and harmonics, for example nshape=13 and mm_npt=64: the largest errors of the frequencies are then about 1% for short-axis tubes at 0.99, but 10% to more than 50% for boxes and outer long-axis tubes at 0.97 to 0.99, for a small fraction of the tori very close to the largest shape, for which the angles can also have large errors or be NaN; those of inner long-axis tubes are not reliable close to the largest shape above 0.9. There is a warning if the frequencies are estimated to have errors of more than 10% for 1% of the tori or of more than 30% for any. This estimate is rough: with few sizes (nR=4) over a large range, the errors at the smallest sizes can be two to three times larger than estimated.
        mm_npt : int, optional
            Highest harmonic of the anomaly maps of the tori of a family. Default is 32.
        maxiter : int, optional
            Maximum number of iterations of the solutions for the integrals and for the phases. Default is 100.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - The actions and angles are those of actionAngleStaeckelTriaxial. In a Staeckel potential, for which delta1 and delta2 are its focal lengths, the transformation is exact. In other potentials, every torus is that of a TriaxialStaeckelWrapperPotential of the potential, with a reference point that follows the torus. The actions are then not exactly those that actionAngleStaeckelTriaxial(pot=...) gives, because its approximation is that at each phase-space point: there can be no torus with such actions, especially for inner long-axis tubes, for which the range of possible actions is small. Actions for which there is a torus are those of actionAngleStaeckelTriaxial.from_inverse, which are exactly those of this class.
        - Tori with given actions reproduce actionAngleStaeckelTriaxial point by point, each in its own approximation of the potential. Outside Staeckel potentials, the transformation is therefore not canonical across tori. That of a family (setup_interp=True) is canonical in any potential, with the frequencies the derivatives of the mean energy of its tori, but its angles and frequencies then differ from those of actionAngleStaeckelTriaxial.
        - The frequencies of tori with given actions are those of each torus's own fixed Staeckel potential, like those of actionAngleStaeckelTriaxial, so outside Staeckel potentials they have the error of this approximation: a few percent for the vertical frequency in a disk and a halo. Those of a family are much closer to the frequencies of orbits, so use a family to follow orbits with the angles.
        - Points for which the solution for the phases does not converge in maxiter iterations are NaN, with a warning.
        - All actions have to be non-zero.
        - delta1 has to suit the potential: if it is too large, orbits that start on a torus of boxes can be short-axis tubes (see actionAngleStaeckelTriaxial).
        - delta1 and delta2 smaller than 1e-4 (in internal units) are set to 1e-4.
        - 2026-12-22 - Started - Bovy (UofT).
        """
        actionAngleInverse.__init__(self, *args, **kwargs)
        self._interp = kwargs.get("setup_interp", False)
        for name in ("pot", "orbit_class") + (
            () if self._interp else ("jrs", "jphis", "jzs")
        ):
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
            **{k: kwargs[k] for k in ("delta1", "delta2", "ro", "vo") if k in kwargs},
        )
        self._check_consistent_units()
        if self._interp:
            self._family = _Family(
                self._aA,
                self._class,
                *(
                    conversion.parse_length(kwargs.get(name, R), ro=self._ro)
                    for name, R in (("Rmin", 0.5), ("Rmax", 2.0))
                ),
                kwargs.get("nR", 6),
                kwargs.get("nshape", 9),
                kwargs.get("shape_max", 0.9),
                kwargs.get("mm_npt", 32),
            )
            return None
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
        if self._interp:
            out = self._family(args[:3], args[3:], self._maxiter)
            if scalar:
                return (*(o.reshape(shape) for o in out[:6]), *out[6:, 0])
            return tuple(o.reshape(shape) for o in out)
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
        if self._interp:
            out = self._family.Freqs(numpy.array([a.ravel() for a in j], dtype=float))
            return tuple(o.reshape(j[0].shape) if j[0].ndim > 0 else o[0] for o in out)
        out = numpy.array(
            [self._torus(numpy.array(t)).Omega for t in zip(*(a.ravel() for a in j))]
        ).T
        return tuple(o.reshape(j[0].shape) if j[0].ndim > 0 else o[0] for o in out)


def _mask_unconverged(xv, bad):
    """Set the phase-space points for which the solution for the phases did not
    converge to NaN, with a warning"""
    if numpy.any(bad):
        warnings.warn(
            f"The solution for the phases did not converge for {numpy.sum(bad)} of "
            f"the {len(bad)} points, which are set to NaN; increase maxiter",
            galpyWarning,
        )
        xv[:, bad] = numpy.nan
    return xv


class _Torus:
    """A torus of the Staeckel model of a potential"""

    def __init__(self, aA, orbit_class, sign, model=None):
        self._motions = _MOTIONS[orbit_class]
        self._class, self._sign = orbit_class, sign
        self.Dx, self.Dy, self.d1 = _foci(aA)
        # (model is that of another torus, to not set it up again)
        self._model = (
            TriaxialStaeckelWrapperPotential(
                pot=aA._pot, delta1=numpy.sqrt(self.d1), delta2=numpy.sqrt(self.Dy)
            )
            if model is None
            else copy.copy(model)
        )
        self._long_axis = "long-axis" in orbit_class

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
        self._model._set_reference(*_reference(*limits, self._long_axis))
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
        """F_k of the Staeckel model"""
        y = numpy.asarray(y, dtype="float64")
        tau = numpy.atleast_1d(self._tau(k, y)[0])
        return self._model._F(k, tau, deriv=False)[0].reshape(y.shape)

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
            # (no step in a direction in which there is no torus)
            jac = numpy.where(numpy.isfinite(jac), jac, 0.0)
            inverse = numpy.linalg.pinv(jac.T)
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

    def tables(self, nmax):
        """(c,a^2/J_k,m_n) or s_n for every coordinate, with n up to nmax, for
        the interpolation between tori"""
        out = []
        n = numpy.arange(1, nmax + 1)
        x = numpy.pi * (numpy.arange(8 * nmax) + 0.5) / (8 * nmax)
        for k, motion in enumerate(self._motions):
            co = self._series[k][3]
            if motion == "rotation":
                s = numpy.zeros(nmax)
                even = co[2::2].real[:nmax]
                s[: len(even)] = even / n[: len(even)]
                out.append(s)
                continue
            c, a = self._ca[k]
            J = numpy.fabs(self.J[k])
            flux = a * (2.0 * (_phases(nmax, len(co)) @ co).real - co[0].real)
            sin, dsin = _harmonics(motion, nmax, x)
            m = numpy.zeros(nmax)
            for _ in range(30):
                chi, dchi = x + sin @ m, 1.0 + dsin @ m
                h = numpy.sin(chi) / numpy.sin(x)
                dh = 2.0 * h * numpy.cos(chi) / numpy.sin(x) * dchi
                matrix = 2.0 * J * (h[:, None] ** 2.0 * dsin + dh[:, None] * sin)
                step = numpy.linalg.lstsq(
                    matrix, flux - 2.0 * J * h**2.0 * dchi, rcond=None
                )[0]
                m += step
                if numpy.max(numpy.fabs(step)) < 1e-13:
                    break
            out.append(numpy.append([c, a**2.0 / J], m))
        return out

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
            # (Newton's method converges quadratically; the angles are computed from
            # the phases, so any error left here is part of the residual in __call__)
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
        for ii in range(maxiter + 1):
            last, size = size, numpy.max(numpy.fabs(res), axis=0)
            # to 1e-12, or until it no longer improves because of round-off
            bad = ~((size < 1e-12) | ((size < 1e-9) & (size > 0.5 * last)))
            if not numpy.any(bad):
                break
            if ii == maxiter:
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
        return _mask_unconverged(self._xv(y, p), bad)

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


@functools.lru_cache(maxsize=8)
def _phases(nmax, n):
    """exp(i k (x - pi/2)) for k < n at the 8 nmax phases x of _Torus.tables"""
    x = numpy.pi * (numpy.arange(8 * nmax) + 0.5) / (8 * nmax)
    return numpy.exp(1j * numpy.outer(x - _HALFPI, numpy.arange(n)))


def _harmonics(motion, nmax, x):
    """sin(n x) and its derivative for the harmonics of an anomaly map: only the
    even ones for a libration about a symmetry plane"""
    n = numpy.arange(1, nmax + 1) * (1 if motion == "radial" else 2)
    nx = numpy.multiply.outer(x, n)
    return numpy.sin(nx), n * numpy.cos(nx)


class _Family:
    """Interpolated family of the tori of an orbit class

    The labels of a torus are ln(m) and two shapes a, with sinh^2(u) = m at the
    turning point in u or m (1+-sqrt(a)) at those of a radial libration. The other
    shapes are sin^2 of the amplitude of another libration. For the libration in p of
    the inner long-axis tubes, tan^2(p) = m' (1+-sqrt(a)) and the other shape is
    m'/(1+m'). The tables are analytic in these where an action vanishes, J_k ~ a,
    and are interpolated with Chebyshev polynomials in t(a). For librations about
    the plane z = 0, t is close to logarithmic for a above that of the height over
    which the potential changes, which can be small for disks."""

    def __init__(self, aA, orbit_class, Rmin, Rmax, nR, nshape, shape_max, nmax):
        self._class, self._motions = orbit_class, _MOTIONS[orbit_class]
        self._inner, self._nmax = orbit_class == "inner long-axis tube", nmax
        # the shape to which each action is proportional
        self._vanish = {
            "box": (None, 0, 1),
            "short-axis tube": (0, None, 1),
            "inner long-axis tube": (None, 0, None),
            "outer long-axis tube": (0, 1, None),
        }[orbit_class]
        d1 = _foci(aA)[2]
        t = 1.0 - (1.0 - shape_max) ** (1.0 / 3.0)
        self._n = (nR, nshape, nshape)
        self._lo = numpy.array([numpy.log(Rmin**2.0 / d1), 0.0, 0.0])
        self._hi = numpy.array([numpy.log(Rmax**2.0 / d1), t, t])
        self._height = None
        if self._motions[2] == "plane":
            self._height = self._height_scale(aA, Rmin * Rmax)
            self._hi[2] = numpy.log1p(t / self._height)
        if self._inner:
            self._hi[2] = numpy.log(shape_max / (1.0 - shape_max))
            self._lo[2] = -self._hi[2]
            # (this label is between two boundaries)
            self._n = (nR, nshape, (3 * nshape + 1) // 2)
        nodes = [numpy.cos(numpy.pi * (numpy.arange(n) + 0.5) / n) for n in self._n]
        grid = numpy.array(numpy.meshgrid(*nodes, indexing="ij")).reshape((3, -1))
        x = 0.5 * (self._lo + self._hi + (self._hi - self._lo) * grid.T).T
        shapes = self._shapes(x)[0]
        tori, missing = [], []
        for ii in range(x.shape[1]):
            model = tori[0]._model if ii > 0 else None
            tori.append(_Torus(aA, orbit_class, numpy.ones(3), model=model))
            try:
                tori[ii]._set_labels(self._torus_labels(x[0, ii], *shapes[:, ii]))
            except _FAILURES:
                missing.append(ii)
        if missing:
            size = numpy.sqrt(d1 * numpy.exp(x[0, missing]))
            largest = numpy.max(shapes, axis=0)
            exist = largest[largest < numpy.min(largest[missing])]
            raise RuntimeError(
                f"There is no {orbit_class} for {len(missing)} of the family's "
                f"{len(tori)} tori, of sizes {numpy.min(size):.3g} to "
                f"{numpy.max(size):.3g}; all tori of which both labels of the shape "
                f"are at most {numpy.max(exist, initial=0.0):.3g} exist: decrease "
                "shape_max to about that or change the range of sizes Rmin to Rmax"
            )
        values = []
        for torus, a in zip(tori, shapes.T):
            lead = [1.0 if v is None else a[v] for v in self._vanish]
            tables = torus.tables(nmax)
            values.append(
                numpy.concatenate((numpy.log(torus.J / lead), torus._I[:1], *tables))
            )
        self._split = numpy.cumsum([4] + [len(t) for t in tables])[:-1]
        self._coeffs = numpy.linalg.solve(
            chebyshev.chebvander3d(*grid, [n - 1 for n in self._n]), numpy.array(values)
        )
        # for its coordinates
        self._torus = torus
        out, deriv = self._interpolate(x)
        inverse = numpy.linalg.inv(deriv[:, :, :3].transpose((1, 2, 0)))
        self._nodes = (x, out[:, :3].T, inverse.transpose((0, 2, 1)))
        # The frequencies are the derivatives of the energy, so it has to be accurate
        # between tori: replace that of the Staeckel model of each torus, of which the
        # error varies from torus to torus, by the mean of the Hamiltonian over the torus
        self._coeffs[:, 3] = numpy.linalg.solve(
            chebyshev.chebvander3d(*grid, [n - 1 for n in self._n]),
            self._mean_energy(aA._pot, grid),
        )
        self._check_grid()

    def _check_grid(self):
        """Warn if, at or between the tori of the grid, an anomaly map folds, a
        rotation reverses, or two tori have the same actions, or if the frequencies
        are not accurate"""
        z = [
            numpy.cos(numpy.pi * (numpy.arange(2 * n) + 0.5) / (2 * n)) for n in self._n
        ]
        z = numpy.array(numpy.meshgrid(*z, indexing="ij")).reshape((3, -1))
        x = 0.5 * (self._lo + self._hi + (self._hi - self._lo) * z.T).T
        out, deriv = self._interpolate(x)
        phase = numpy.pi * numpy.linspace(0.0, 1.0, 4 * self._nmax + 1)
        det = numpy.linalg.det(deriv[:, :, :3].transpose((1, 0, 2)))
        folds = det * numpy.median(det) <= 0.0
        tables = numpy.split(out, self._split, axis=1)[1:]
        for k, (motion, t) in enumerate(zip(self._motions, tables)):
            if motion == "rotation":
                n = 2.0 * numpy.arange(1, self._nmax + 1)
                slope = numpy.exp(out[:, k : k + 1]) + (t * n) @ numpy.cos(
                    numpy.outer(n, phase)
                )
            else:
                slope = 1.0 + t[:, 2:] @ _harmonics(motion, self._nmax, phase)[1].T
            folds |= numpy.min(slope, axis=1) <= 0.0
        if numpy.any(folds):
            warnings.warn(
                "The map to the auxiliary torus folds, or the actions are not unique, "
                f"for {numpy.sum(folds)} of the "
                f"{len(folds)} tori at which the family was checked, so points on such "
                "tori are wrong; increase mm_npt, nR, and nshape or decrease shape_max",
                galpyWarning,
            )
            return None
        # (a grid with fewer than 3 tori in one direction is always too coarse)
        error, largest = 1.0, 1.0
        if min(self._n) > 2:
            error, largest = numpy.minimum(
                numpy.percentile(self._frequency_error(x), [99, 100]), 1.0
            )
        # (large errors can be limited to fewer tori, at the largest shapes)
        if error > _MAXERROR or largest > 3.0 * _MAXERROR:
            warnings.warn(
                "The frequencies of the family are estimated to have errors of "
                f"{100 * error:.0f}% or more for 1% of its tori and of up to "
                f"{100 * largest:.0f}%{' or more' if largest == 1.0 else ''}, from the "
                "interpolation between the tori that were set up, typically close to "
                "the largest shapes or the smallest and largest sizes; increase nshape "
                "and nR, or decrease shape_max or the range of sizes",
                galpyWarning,
            )
        return None

    def _frequency_error(self, x):
        """An estimate of the relative error of the frequencies at the labels x, from
        the change without the highest orders of the interpolation"""
        coeffs = self._coeffs[:, :4].reshape((*self._n, 4))

        def frequencies(axis=0, drop=0):
            """dE/dJ without the highest orders for one of the labels"""
            c = numpy.moveaxis(coeffs.copy(), axis, 0)
            c[len(c) - drop :] = 0.0
            out, deriv = self._interpolate(
                x, numpy.moveaxis(c, 0, axis).reshape((-1, 4))
            )
            dEdlnJ = numpy.linalg.solve(
                deriv[:, :, :3].transpose((1, 0, 2)), deriv[:, :, 3].T[:, :, None]
            )[:, :, 0]
            return dEdlnJ / numpy.exp(out[:, :3])

        change = lambda a, b: numpy.max(numpy.fabs(a / b - 1.0), axis=1)
        full = frequencies()
        errors = []
        for axis in range(3):
            lower = frequencies(axis, 1)
            errors.append(change(lower, full))
            # the next order is smaller by about the ratio of the last two (if there are
            # enough to determine it)
            if self._n[axis] > 3:
                lowest = change(frequencies(axis, 2), lower)
                ratio = numpy.percentile(errors[axis], 95) / numpy.percentile(
                    lowest, 95
                )
                # (for the sizes, which can have a large range, this is less regular)
                errors[axis] *= min(1.0, ratio if axis > 0 else max(ratio, 0.5))
            elif axis == 0:
                errors[axis] *= _SIZE_RATIO
        return numpy.max(errors, axis=0)

    def _mean_energy(self, pot, grid):
        """The mean of the Hamiltonian over the angles of the tori of the grid"""
        x = 0.5 * (self._lo + self._hi + (self._hi - self._lo) * grid.T).T
        js, out, deriv = self._tables_at(x)
        energy = numpy.empty(js.shape[1])
        for i in range(len(energy)):
            torus = (js[:, i : i + 1], out[i : i + 1], deriv[:, i : i + 1])
            # double the number of points in each phase until the mean converges,
            # with few points in the other two phases: close to a boundary between
            # orbit classes or in a disk, some phases need many
            few = numpy.array([12, 12, 12])
            first, n = self._torus_energy(pot, *torus, few)[0], few.copy()
            for k in range(3):
                trial, last = few.copy(), first
                change, kinetic = numpy.inf, 0.0
                while change > 1e-6 * kinetic and trial[k] < 192:
                    trial[k] *= 2
                    mean, kinetic = self._torus_energy(pot, *torus, trial)
                    change, last = numpy.fabs(mean - last), mean
                # (the number before the last doubling was sufficient)
                n[k] = trial[k] // 2 if change <= 1e-6 * kinetic else trial[k]
            energy[i] = self._torus_energy(pot, *torus, n)[0]
        return energy

    def _torus_energy(self, pot, js, out, deriv, n):
        """The means of the Hamiltonian and of the kinetic energy over the angles
        of a torus, with n[k] points per period of phase k"""
        # (all but the radial librations repeat after half a period by symmetry)
        size = [
            nk if motion == "radial" else nk // 2
            for nk, motion in zip(n, self._motions)
        ]
        psi = 2.0 * numpy.pi * (numpy.arange(max(size)) + 0.5) / n[:, None]
        # each coordinate and its derivatives only depend on its own phase
        _, matrix, y, p = self._angles(
            numpy.repeat(js, max(size), axis=1),
            numpy.split(out, self._split, axis=1)[1:],
            numpy.split(deriv, self._split, axis=2)[1:],
            psi,
        )
        grid = [g.ravel() for g in numpy.indices(size)]
        y, p = ([v[k][grid[k]] for k in range(3)] for v in (y, p))
        matrix = numpy.array([matrix[:, k, grid[k]] for k in range(3)])
        R, vR, vT, z, vz, phi = self._torus._xv(y, p)
        K = (vR**2.0 + vT**2.0 + vz**2.0) / 2.0
        # d(angles) = det(matrix) d(phases)
        weight = numpy.sum(matrix[0] * numpy.cross(*matrix[1:], axis=0), axis=0)
        weight /= numpy.sum(weight)
        H = K + _evaluatePotentials(pot, R, z, phi=phi)
        return numpy.sum(weight * H), numpy.sum(weight * K)

    @staticmethod
    def _height_scale(aA, r2):
        """The scale in the shape a = nu/Dy of the variation of the potential with
        height at a distance squared r2, from where its difference with that in the
        plane divided by a is half of that close to the plane"""
        Dx, Dy, d1 = _foci(aA)
        a = numpy.append(0.0, numpy.geomspace(1e-5, 1.0 - 1e-5, 200))
        one = numpy.ones_like(a)
        pot = aA._potential_ellipsoidal(
            (Dx + r2) * one,
            (Dy + d1 / 2.0) * one,
            Dy * a,
            {"Dx": Dx * one, "Dy": Dy * one, "d1": d1 * one},
        )
        slope = (pot[1:] - pot[0]) / a[1:]
        below = slope < slope[0] / 2.0
        if not numpy.any(below):
            return 1.0
        return max(a[1:][numpy.argmax(below)] / 4.0, 1e-3)

    def _shapes(self, x):
        """The two shapes and their derivatives with respect to their labels"""
        t, dt = x[1:].copy(), numpy.ones_like(x[1:])
        if self._height is not None:
            t[1], dt[1] = (
                self._height * numpy.expm1(t[1]),
                self._height * numpy.exp(t[1]),
            )
        a, da = 1.0 - (1.0 - t) ** 3.0, 3.0 * (1.0 - t) ** 2.0 * dt
        if self._inner:
            a[1] = 1.0 / (1.0 + numpy.exp(-x[2]))
            da[1] = a[1] * (1.0 - a[1])
        return a, da

    def _torus_labels(self, logm, a1, a2):
        """The labels of _Torus"""
        logit = lambda x: numpy.log(x / (1.0 - x))
        e = numpy.sqrt(a1)
        if self._motions[0] == "radial":
            logm += numpy.log(1.0 + e)
        x = [logit(a1), logit(a2)]
        if self._inner:
            tan2 = a2 / (1.0 - a2) * numpy.array([1.0 - e, 1.0 + e])
            low, high = tan2 / (1.0 + tan2)
            x = [numpy.log((high - low) ** 2.0 / (4.0 * low * high)), logit(high)]
        return numpy.array([0.5 * logm, *x])

    def _interpolate(self, x, coeffs=None):
        """(ln J, E, tables) at the labels x and their derivatives [3,...]; or only
        the first of these, with other coefficients of the interpolation"""
        coeffs = self._coeffs if coeffs is None else coeffs
        z = (2.0 * x - (self._lo + self._hi)[:, None]) / (self._hi - self._lo)[:, None]
        basis, dbasis = [], []
        for zz, n, width in zip(z, self._n, self._hi - self._lo):
            basis.append(chebyshev.chebvander(zz, n - 1))
            dbasis.append(
                2.0 / width * chebyshev.chebval(zz, chebyshev.chebder(numpy.eye(n))).T
            )
        evaluate = lambda b: (
            numpy.einsum("pi,pj,pk->pijk", *b).reshape((x.shape[1], -1)) @ coeffs
        )
        out = evaluate(basis)
        deriv = numpy.array(
            [
                evaluate([dbasis[i] if i == j else basis[i] for i in range(3)])
                for j in range(3)
            ]
        )
        a, da = self._shapes(x)
        for k, v in enumerate(self._vanish):
            if v is not None:
                out[:, k] += numpy.log(a[v])
                deriv[v + 1, :, k] += da[v] / a[v]
        return out, deriv

    def middle(self):
        """The absolute values of the actions of a torus in the middle of the range"""
        mid = 0.5 * (self._lo + self._hi)[:, None]
        return numpy.exp(self._interpolate(mid)[0][:, :3].T)

    def evaluate(self, js, theta):
        """(R,vR,vT,z,vz,phi), NaN for actions outside of the range of the family"""
        bad = self._find_labels(numpy.fabs(js))[1]
        xv = self(numpy.where(bad, self.middle(), js), theta, 100)[:6]
        xv[:, bad] = numpy.nan
        return xv

    def _labels(self, js):
        """The labels of the tori with (positive) actions js"""
        x, bad = self._find_labels(js)
        if numpy.any(bad):
            j = js[:, numpy.argmax(bad)]
            raise ValueError(
                f"Actions (|jr|,|jphi|,|jz|) = ({j[0]:g},{j[1]:g},{j[2]:g}) are outside "
                "the range of the family of tori"
            )
        return x

    def _find_labels(self, js):
        """The labels of the tori with (positive) actions js and whether these are
        outside of the range of the family"""
        # start from the tori of the grid from which the first step is smallest
        nodes, logj, inverse = self._nodes
        starts = []
        # (in blocks to limit the memory)
        for block in numpy.array_split(numpy.log(js), js.shape[1] // 1000 + 1, axis=1):
            step = numpy.einsum(
                "nij,ipn->jpn", inverse, block[:, :, None] - logj[:, None]
            )
            step /= (self._hi - self._lo)[:, None, None]
            dist = numpy.sum(step**2.0, axis=0)
            starts.append(numpy.argsort(dist, axis=1)[:, : 2 * _NSTART])
        starts = numpy.concatenate(starts)
        x, bad = nodes[:, starts[:, 0]], numpy.ones(js.shape[1], dtype=bool)
        for start in starts.T:
            todo = numpy.flatnonzero(bad)
            if len(todo) == 0:
                break
            x[:, todo], bad[todo] = self._newton_labels(
                js[:, todo], nodes[:, start[todo]]
            )
        return x, bad

    def _newton_labels(self, js, x, maxiter=30):
        """Newton's method for the labels of the tori with actions js from x, and
        whether it did not converge"""
        lo, hi = self._lo[:, None], self._hi[:, None]
        vanish = [v is not None for v in self._vanish]
        for _ in range(maxiter):
            out, deriv = self._interpolate(x)
            diff = numpy.log(js) - out[:, :3].T
            # an action that vanishes at one of the shapes is linear in it there,
            # the others are close to a power of the size
            diff[vanish] = numpy.expm1(diff[vanish])
            step = numpy.linalg.solve(
                deriv[:, :, :3].transpose((1, 2, 0)), diff.T[:, :, None]
            )[:, :, 0].T
            limit = 0.25 * (hi - lo)
            # (away from the shape 0, where the logarithm of an action diverges)
            new = numpy.clip(
                x + numpy.clip(step, -limit, limit), lo + 1e-12 * (hi - lo), hi
            )
            change, x = numpy.max(numpy.fabs(new - x) / (hi - lo)), new
            if change < 1e-13:
                break
        out = self._interpolate(x)[0][:, :3].T
        return x, numpy.any(numpy.fabs(out - numpy.log(js)) > 1e-9, axis=0)

    def _tables(self, js):
        """The energy and the tables of the tori with actions js, and their
        derivatives with respect to the actions"""
        sign = numpy.array([[m == "rotation"] for m in self._motions])
        if numpy.any(js == 0.0) or numpy.any((js < 0.0) & ~sign):
            raise ValueError(
                "The actions have to be positive, except for that of the rotation "
                "of a tube, which has to be non-zero"
            )
        return self._tables_at(self._labels(numpy.fabs(js)))

    def _tables_at(self, x):
        """The actions and the output of _tables of the tori with labels x"""
        out, deriv = self._interpolate(x)
        js = numpy.exp(out[:, :3].T)
        dJdx = (js.T * deriv[:, :, :3]).transpose((1, 2, 0))
        deriv = numpy.einsum("pij,ipt->jpt", numpy.linalg.inv(dJdx), deriv)
        return js, out, deriv

    def Freqs(self, js):
        """The derivatives of the energy with respect to the actions"""
        return self._tables(js)[2][:, :, 3] * numpy.sign(js)

    def __call__(self, js, theta, maxiter):
        """(R,vR,vT,z,vz,phi,Omegar,Omegaphi,Omegaz)"""
        sign = numpy.sign(js)
        theta = sign * theta
        js, out, deriv = self._tables(js)
        tables = numpy.split(out, self._split, axis=1)[1:]
        dtables = numpy.split(deriv, self._split, axis=2)[1:]
        psi = numpy.array(
            [
                t - _HALFPI if motion == "radial" else t
                for t, motion in zip(theta, self._motions)
            ]
        )
        wrap = lambda x: (x + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        angles, matrix, y, p = self._angles(js, tables, dtables, psi)
        for ii in range(maxiter + 1):
            res = wrap(angles - theta)
            size = numpy.max(numpy.fabs(res), axis=0)
            bad = ~(size < 1e-11)
            if not numpy.any(bad) or ii == maxiter:
                break
            step = numpy.linalg.solve(matrix.transpose((2, 0, 1)), res.T[:, :, None])[
                :, :, 0
            ].T
            frac = 1.0 / numpy.maximum(1.0, numpy.max(numpy.fabs(step), axis=0))
            for _ in range(20):
                new = self._angles(js, tables, dtables, psi - frac * step)
                worse = numpy.max(numpy.fabs(wrap(new[0] - theta)), axis=0) > size
                worse &= size > 1e-10
                if not numpy.any(worse):
                    break
                frac = numpy.where(worse, frac / 2.0, frac)
            psi = psi - frac * step
            angles, matrix, y, p = new
        xv = _mask_unconverged(self._torus._xv(y, p), bad)
        # the other sense of rotation: (y,vy) -> -(y,vy) for short-axis tubes and
        # (z,vz) -> -(z,vz) for long-axis tubes
        xv[[2, 5]] *= sign[1]
        xv[[3, 4]] *= sign[2]
        return numpy.vstack((xv, deriv[:, :, 3] * sign))

    def _angles(self, js, tables, dtables, psi):
        """The angles, their derivatives with respect to the phases [angle,phase],
        and the coordinates and momenta"""
        theta, matrix = numpy.zeros_like(js), numpy.empty((3, *js.shape))
        ys, ps = [], []
        n = numpy.arange(1, self._nmax + 1)
        for k, motion in enumerate(self._motions):
            t, dt = tables[k], dtables[k]
            if motion == "rotation":
                sin, cos = (
                    f(2.0 * numpy.outer(psi[k], n)) for f in (numpy.sin, numpy.cos)
                )
                ys.append(psi[k])
                ps.append(js[k] + numpy.sum(2.0 * n * t * cos, axis=1))
                theta += numpy.sum(dt * sin, axis=2)
                theta[k] += psi[k]
                matrix[:, k] = numpy.sum(2.0 * n * dt * cos, axis=2)
                matrix[k, k] += 1.0
                continue
            x = psi[k] + _HALFPI
            sin, dsin = _harmonics(motion, self._nmax, x)
            harm = n * (1 if motion == "radial" else 2)
            m, dm = t[:, 2:], dt[:, :, 2:]
            chi, dchi = (
                x + numpy.sum(m * sin, axis=1),
                1.0 + numpy.sum(m * dsin, axis=1),
            )
            d2chi = -numpy.sum(m * harm**2.0 * sin, axis=1)
            # derivatives with respect to the actions at fixed phase
            chij, dchij = numpy.sum(dm * sin, axis=2), numpy.sum(dm * dsin, axis=2)
            a = numpy.sqrt(js[k] * t[:, 1])
            aj = js[k] * dt[:, :, 1]
            aj[k] += t[:, 1]
            aj /= 2.0 * a
            # y = c - a cos(x), p = 2 J h^2 dchi/dx sin(x) / a, h = sin(chi)/sin(x)
            sx, cx = numpy.sin(x), numpy.cos(x)
            # (0/0 at the turning points, where h -> dchi/dx)
            small = numpy.fabs(sx) < 1e-8
            safe = numpy.where(small, 1.0, sx)
            h = numpy.where(small, dchi, numpy.sin(chi) / safe)
            flux = 2.0 * js[k] * numpy.sin(chi) ** 2.0 * dchi
            mom = 2.0 * js[k] * h * h * dchi * sx / a
            yj = dt[:, :, 0] - aj * cx
            theta += 2.0 * js[k] * numpy.sin(chi) ** 2.0 * chij - mom * yj
            theta[k] += chi - numpy.sin(2.0 * chi) / 2.0
            if motion != "radial":
                theta[k] -= _HALFPI
            # d2 S/dJ/dpsi at fixed y = d(p dy/dpsi)/dJ - d(p dy/dJ)/dpsi
            fluxj = (
                2.0
                * js[k]
                * (numpy.sin(2.0 * chi) * chij * dchi + numpy.sin(chi) ** 2.0 * dchij)
            )
            fluxj[k] += flux / js[k]
            dflux = (
                2.0
                * js[k]
                * (numpy.sin(2.0 * chi) * dchi**2.0 + numpy.sin(chi) ** 2.0 * d2chi)
            )
            dmom = numpy.where(
                small,
                2.0 * js[k] * dchi**3.0 * cx / a,
                (dflux / safe - mom * a * cx / safe) / a,
            )
            matrix[:, k] = fluxj - dmom * yj - mom * aj * sx
            y = t[:, 0] - a * cx
            ys.append(_HALFPI - y if motion == "mirror" else y)
            ps.append(-mom if motion == "mirror" else mom)
        return theta, matrix, ys, ps


def _foci(aA):
    """Dx, Dy, and delta1^2 of an actionAngleStaeckelTriaxial instance"""
    d1, Dy = (max(d, _MIN_DELTA) ** 2.0 for d in (aA._delta1, aA._delta2))
    return d1 + Dy, Dy, d1

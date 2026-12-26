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
# The momenta of the tori of an interpolated family are
#
#   p_k^2 (dy_k/dtau)^2 = |Q(tau) G_k(tau) / [2 tau (tau-Dx) (tau-Dy)]|,
#
# Q = (tau-r_1) (tau-r_2) (tau-r_3), for the turning points r_i, which are functions of
# the labels x of the torus: ln of a size and two shapes between 0 and 1. All that is
# singular at the boundaries between the orbit classes, where turning points and foci
# coincide, is in the known factors, so ln G_k is interpolated in (tau,x) up to these.
# The generating function S = sum_k int p_k dy_k gives the actions, as integrals over
# a period, and theta_j = sum_l dS/dx_l dx_l/dJ_j with the derivatives of the
# interpolants, so that the transformation is canonical for any tables. The integrals are
# Fourier series in the phase of the elliptic function that maps tau between its limits.
# The frequencies are those of the mean energy, which is that of the model of the torus
# plus a polynomial in the labels.
import copy
import warnings

import numpy
from numpy.polynomial import chebyshev
from scipy.fft import dct
from scipy.special import ellipkm1, elliprf

from ..potential.Potential import (
    _check_potential_list_and_deprecate,
    _evaluatePotentials,
)
from ..potential.TriaxialStaeckelWrapperPotential import (
    TriaxialStaeckelWrapperPotential,
)
from ..util import conversion, coords, galpyWarning
from ..util._hermite import quintic_hermite_coeffs
from .actionAngleInverse import actionAngleInverse
from .actionAngleStaeckelTriaxial import (
    _MIN_DELTA,
    _parse_rotation,
    _reference,
    _rotate,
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
_NMIN, _NMAX = 128, 16384
# relative size of the last terms of the Fourier series above which there is a warning
_MAXTAIL = 1e-6
# Estimated relative error of the frequencies of a family above which there is a warning,
# and the typical ratio of successive orders of the interpolation in the size
_MAXERROR, _SIZE_RATIO = 0.1, 0.15
# largest number of tori of a family that are kept for the next evaluation
_MAXKEEP = 5000
# For families: number of coefficients of ln G in tau and in each shape for the correction
# of the energy, and of points in the elliptic phase, doubled until the series converge
_NTAU, _NENERGY = 16, 5
_NPHASE, _NPHASEMAX = 32, 256
# number of starting points tried in the search for a torus with given actions
_NSTART = 4
# changes of the starting phases when Newton's method fails from the angles
_STARTS = [
    (0.5 * a, 0.5 * b, 0.5 * c) for a in (1, -1) for b in (1, -1) for c in (1, -1)
]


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
            The potential; must be static and symmetric about the planes x=0, y=0, and z=0, or about those of the axes given by rotation.
        delta1 : float or Quantity
            Focal length of the ellipsoidal coordinate system in the (x,y) plane, as for actionAngleStaeckelTriaxial.
        delta2 : float or Quantity
            Focal length of the ellipsoidal coordinate system in the (y,z) plane, as for actionAngleStaeckelTriaxial.
        rotation : numpy.ndarray or str, optional
            Directions of the axes of the potential, for one with axes that are not (x,y,z), as for actionAngleStaeckelTriaxial.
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
            Number of values of each of the two labels of the shape of the tori of a family. Default is 9.
        shape_max : float, optional
            Largest value of the labels of the shape, which are between 0, where an action vanishes, and 1, at a boundary between orbit classes. Default is 1, so that a family covers all shapes for which none of the actions is zero; smaller values are only necessary if the potential has no tori of the class close to the boundary, for which there is an error. The frequencies mainly depend on nR: with the default grid, the errors for 99% of the tori are about 1% or less (3% for inner long-axis tubes in a logarithmic halo; they are larger for some tori within about 0.01 of a boundary, up to 20% for outer long-axis tubes), while nR=3 gives errors of 10% to 20%. There is a warning if the frequencies are estimated to have errors, relative to the largest frequency of the torus, of more than 10% for 1% of the tori or of more than 30% for any. This estimate is rough, and can be too small for inner long-axis tubes for which both labels are close to 0.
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
        - Points on tori of a family that are very close to the boundary with another class can be on orbits of that class because of the error of the interpolation. In a test in a Staeckel potential with the default grid, this was so for 2% to 6% of the points for labels of the shape within 0.001 of a boundary and for none farther away, except for inner long-axis tubes: 14% within 0.001 and 6% between 0.001 and 0.01. This does not happen for tori with given actions, except for those that are so close to a boundary (typically within a relative distance of 1e-6 to 1e-7) that their Fourier series do not converge, for which there is a warning.
        - All actions have to be non-zero.
        - Tori that are much smaller than the core of the potential are less accurate, because of the round-off in the potential: in a perfect ellipsoid, the errors of the frequencies are up to about 1e-5 for tori with a size of 0.003 times the scale length and 1e-3 for 1e-4 times, where some tori are not found.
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
        self._rotation = _parse_rotation(kwargs.get("rotation", None), self._pot)
        # The tori are those of the potential along its axes. This also checks the
        # symmetry of the potential, with a warning only if there is a rotation, and
        # the units
        self._aA = actionAngleStaeckelTriaxial(
            **(
                {"pot": self._pot}
                if self._rotation is None
                else {
                    "pot": _rotate(self._pot, self._rotation),
                    "rotation": numpy.eye(3),
                }
            ),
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
                kwargs.get("shape_max", 1.0),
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
            torus = _Torus(self._aA, self._class, numpy.sign(j)).solve(j, self._maxiter)
        except _FAILURES:
            raise RuntimeError(
                f"No {self._class} found with actions (jr,jphi,jz) = ({j[0]:g},"
                f"{j[1]:g},{j[2]:g}): these may be outside the range of the actions "
                "of this class"
            ) from None
        if torus.tail > _MAXTAIL:
            warnings.warn(
                f"The Fourier series of the {self._class} with actions (jr,jphi,jz) = "
                f"({j[0]:g},{j[1]:g},{j[2]:g}) did not converge, so its positions, "
                "velocities, and frequencies are not accurate, and some points can be on "
                "orbits of another class; the torus is extremely close to the boundary "
                "with another class or extremely small",
                galpyWarning,
            )
        return torus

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
            out[:6] = self._rotate_back(out[:6])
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
        out[:6] = self._rotate_back(out[:6])
        if scalar:
            return (
                *(o.reshape(shape) for o in out[:6]),
                *self._torus(tori[:, 0]).Omega,
            )
        return tuple(o.reshape(shape) for o in out)

    def _rotate_back(self, xv):
        """(R,vR,vT,z,vz,phi) from that along the axes of the potential"""
        if self._rotation is None:
            return xv
        R, vR, vT, z, vz, phi = xv
        x = coords.cyl_to_rect(R, phi, z)
        v = coords.cyl_to_rect_vec(vR, vT, vz, phi)
        R, phi, z = coords.rect_to_cyl(*numpy.dot(self._rotation.T, x))
        vR, vT, vz = coords.rect_to_cyl_vec(
            *numpy.dot(self._rotation.T, v), R, phi, z, cyl=True
        )
        return R, vR, vT, z, vz, phi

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
        self._series, J, dJdI, rounding, p2max, tails = [], [], [], [], [], []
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
                # (or down to the round-off in the momenta: a series that converges
                # has a much smaller tail for twice the number of terms)
                if tail < 1e-13 or N >= _NMAX or 1e-5 > tail > 0.5 * last:
                    break
                N *= 2
            tails.append(tail)
            rounding.append(self._rounding(k, y))
            p2max.append(numpy.max(p2))
            sign = self._sign[k]
            J.append(sign * self._ca[k][1] * numpy.mean(P * cos**2.0))
            dJdI.append(sign * co[:3, 0].real)
            self._series.append(co[:, :-1])
        self.J, self._dJdI = numpy.array(J), numpy.array(dJdI)
        # the relative round-off in the actions: that in p_k^2, which the integrals
        # pass on from each coordinate to the others
        self._noise = numpy.max(rounding) / numpy.array(p2max)
        self._dIdJ = numpy.linalg.inv(self._dJdI)
        self.Omega = self._dIdJ[0]
        self.tail = max(tails)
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
        # (relative to delta1, but up to sizes much larger than one for a small delta1)
        largest = 7.0 + numpy.ceil(max(0.0, -0.5 * numpy.log(self.d1)))
        starts = [numpy.append(x, shape) for x in numpy.arange(-6.0, largest)]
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
            if not misfit(new) < dist:
                # no progress because of the round-off, which is large for a small torus
                # close to the center and for a small delta1?
                residual(labels)
                if numpy.all(numpy.fabs(res) < numpy.maximum(self._noise, 1e-9)):
                    return True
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
        self._int, self._intzero, self._P, self._start = [], [], [], []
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
                _Periodic(coeffs(on_grid(G), on_grid(g), on_grid(1j * n * g)))
            )
            self._intzero.append(self._int[k](self._zero(k)))
            P = co[3:]
            self._P.append(
                _Periodic(
                    coeffs(on_grid(P), on_grid(1j * n * P), on_grid(-(n**2.0) * P))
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
        return (
            self._series[k][:3, :1].real * (psi - self._zero(k))
            + (self._int[k](psi) - self._intzero[k]).T
        )

    def _phase(self, k, x):
        """psi_k at which the I3 component of _integral, which is monotonic,
        is x times its mean slope"""
        mean, zero = self._series[k][2, 0].real, self._zero(k)
        turn = numpy.pi * numpy.floor(x / numpy.pi)
        lo = zero + turn
        hi = lo + numpy.pi
        psi = turn + numpy.interp(x - turn, *self._start[k])
        for _ in range(60):
            value, slope = self._int[k].component(2, psi)
            diff = psi - zero + (value - self._intzero[k][2]) / mean - x
            lo, hi = (
                numpy.where(diff < 0.0, psi, lo),
                numpy.where(diff < 0.0, hi, psi),
            )
            new = psi - diff / (1.0 + slope / mean)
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


class _Family:
    """Interpolated family of the tori of an orbit class

    With r_i the turning points and Q = (tau-r_1)(tau-r_2)(tau-r_3),

        p_k dy_k = [|Q| G_k / (2 |tau (tau-Dx) (tau-Dy)|)]^1/2 dtau,

    where G_k is smooth, also for turning points at the foci, the boundaries of the
    orbit classes. Therefore, only ln G_k is interpolated, as polynomials in tau and
    in the labels x of the torus. The transformation is generated by the integral S of
    this over the coordinates, so it is canonical for any G_k; the integrals over the
    coordinates are Fourier series in the time of an elliptic motion between the
    turning points, of which the numbers of terms remain small up to the boundaries.

    The labels are ln(m) and two shapes between 0, where an action vanishes, and 1, at
    a boundary, with sinh^2(u) = m at the turning point in u or m (1+-sqrt(a)) at those
    of a radial libration. The other shapes are sin^2 of the amplitude of another
    libration. For the libration in p of the inner long-axis tubes between p1 and p2,
    sin(p1) sin(p2) = sqrt(1-a) b and cos(p1) cos(p2) = sqrt(1-a) (1-b), with
    boundaries at a = 1, b = 0, and b = 1; G_k is then a polynomial in the squares of
    these. For librations about the plane z = 0, polynomials are in a function of b that
    is close to logarithmic above the height over which the potential changes, which can
    be small for disks."""

    def __init__(self, aA, orbit_class, Rmin, Rmax, nR, nshape, shape_max):
        self._motions = _MOTIONS[orbit_class]
        self._inner = orbit_class == "inner long-axis tube"
        self.Dx, self.Dy, self.d1 = _foci(aA)
        self._torus = _Torus(aA, orbit_class, numpy.ones(3))
        self._lo = numpy.array([numpy.log(Rmin**2.0 / self.d1), 0.0, 0.0])
        self._hi = numpy.array([numpy.log(Rmax**2.0 / self.d1), shape_max, shape_max])
        if self._inner:
            self._lo[2], self._hi[2] = 0.5 - 0.5 * shape_max, 0.5 + 0.5 * shape_max
        self._height = None
        if self._motions[2] == "plane":
            self._height = self._height_scale(aA, Rmin * Rmax)
        self._n = (nR, nshape, nshape)
        x = self._grid(self._n)
        self._coeffs = numpy.linalg.lstsq(
            self._basis(x, self._n)[0], self._model_tables(x), rcond=1e-14
        )[0]
        # The frequencies are the derivatives of the energy, so it has to be accurate
        # between tori: add the difference between the mean of the Hamiltonian over each
        # torus and the energy of its Staeckel model. This is singular at the
        # boundaries (first-order perturbation theory), so use a low order
        self._nenergy = (nR, min(nshape, _NENERGY), min(nshape, _NENERGY))
        z = self._grid(self._nenergy)
        self._energy = numpy.linalg.lstsq(
            self._basis(z, self._nenergy)[0],
            self._energy_differences(aA._pot, z),
            rcond=1e-14,
        )[0]
        # starting points for the labels of tori with given actions
        t = self._tori(x)
        self._nodes = (x, t["J"], t["dxdJ"])
        self._last = (None, None)
        self._check_grid()

    def _grid(self, n):
        """The labels at the Chebyshev nodes"""
        nodes = [numpy.cos(numpy.pi * (numpy.arange(k) + 0.5) / k) for k in n]
        z = numpy.array(numpy.meshgrid(*nodes, indexing="ij")).reshape((3, -1))
        lo, hi = (
            numpy.append(v[:2], self._stretch(v[2])[0]) for v in (self._lo, self._hi)
        )
        x = 0.5 * (lo + hi + (hi - lo) * z.T).T
        if self._height is not None:
            x[2] = self._height * numpy.expm1(x[2])
        return x

    def _stretch(self, b):
        """The function of the last label in which the tables are polynomials"""
        if self._height is None:
            return b, numpy.ones_like(b)
        return numpy.log1p(b / self._height), 1.0 / (self._height + b)

    # the tables: ln G_k at Chebyshev nodes in tau and the energy of the model

    def _model_tables(self, x):
        """The energy and the coefficients of ln G_k of the tori of the Staeckel
        models with labels x"""
        r = self._turning_points(x)
        tau = [
            numpy.array(
                [(0.0, self.Dy, self.Dx)[focus] + offset for focus, offset in rk]
            ).reshape((len(rk), x.shape[1]))
            for rk in r
        ]
        # the limits of (u,p,q)
        zero, one = numpy.zeros_like(x[0]), numpy.ones_like(x[0])
        u, p, q = (
            f(numpy.sqrt(numpy.clip((t - t0) / width, 0.0, top)))
            for f, t, t0, width, top in zip(
                (numpy.arcsinh, numpy.arcsin, numpy.arcsin),
                tau,
                (self.Dx, self.Dy, 0.0),
                (self.d1, self.d1, self.Dy),
                (numpy.inf, 1.0, 1.0),
            )
        )
        half = _HALFPI * one
        limits = [
            u if len(u) == 2 else (zero, u[0]),
            {
                "plane": lambda: (zero, p[0]),
                "mirror": lambda: (p[0], half),
                "radial": lambda: p,
                "rotation": lambda: (zero, half),
            }[self._motions[1]](),
            (zero, q[0]) if len(q) == 1 else (zero, half),
        ]
        model = copy.copy(self._torus._model)
        model._set_reference(
            *numpy.array(
                [
                    r0 * one
                    for r0 in _reference(*limits, "long-axis" in self._torus._class)
                ]
            )[:, :, None]
        )
        F = lambda k, t: model._F(k, t, deriv=False)[0]
        # (E,I2,I3) from that the momenta vanish at the turning points
        t = numpy.concatenate(tau).T
        rows = numpy.stack(
            ((t - self.Dx) * (t - self.Dy), t - self.Dy, numpy.ones_like(t)), axis=-1
        )
        rhs = numpy.concatenate(
            [F(k, tau[k].T).T for k in range(3) if len(tau[k]) > 0]
        ).T
        E, I2, I3 = numpy.linalg.solve(rows, rhs[:, :, None])[:, :, 0].T[:, :, None]
        nodes = numpy.cos(numpy.pi * (numpy.arange(_NTAU) + 0.5) / _NTAU)
        out, missing = [E], numpy.zeros(x.shape[1], dtype=bool)
        for k in range(3):
            scale = self._scale(k, x)[0][:, None] * 0.5 * (1.0 + nodes)
            tk = [self.Dx + scale, self.Dy + scale, scale][k]
            if k == 1 and self._motions[1] == "mirror":
                tk = self.Dx - scale
            diff = tk[:, :, None] - t[:, None, :]
            # (a node at a turning point)
            close = numpy.any(numpy.fabs(diff) < 1e-9 * self.Dx, axis=2)
            tk = tk + 1e-8 * self.Dx * close
            diff = tk[:, :, None] - t[:, None, :]
            G = (
                F(k, tk)
                - E * (tk - self.Dx) * (tk - self.Dy)
                - I2 * (tk - self.Dy)
                - I3
            ) / numpy.prod(diff, axis=2)
            missing |= ~numpy.all(G > 0.0, axis=1)
            G = numpy.where(G > 0.0, G, 1.0)
            out.append(
                numpy.linalg.solve(
                    chebyshev.chebvander(nodes, _NTAU - 1), numpy.log(G).T
                ).T
            )
        if numpy.any(missing):
            size = numpy.sqrt(self.d1 * numpy.exp(x[0, missing]))
            largest = numpy.max(
                numpy.fabs(2.0 * x[1:] - 1.0) if self._inner else x[1:], axis=0
            )
            exist = largest[largest < numpy.min(largest[missing])]
            raise RuntimeError(
                f"There is no {self._torus._class} for {numpy.sum(missing)} of the "
                f"family's {len(missing)} tori, of sizes {numpy.min(size):.3g} to "
                f"{numpy.max(size):.3g}; all tori of which both labels of the shape "
                f"are at most {numpy.max(exist, initial=0.0):.3g} exist: decrease "
                "shape_max to about that or change the range of sizes Rmin to Rmax"
            )
        return numpy.concatenate(out, axis=1)

    def _basis(self, x, n):
        """The polynomials of n orders in the labels of which the tables are sums, and
        their derivatives with respect to the labels"""
        lo, hi = self._lo.copy(), self._hi.copy()
        outer = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape((len(a), -1))
        y, dy = x.copy(), numpy.ones_like(x)
        if not self._inner:
            y[2], dy[2] = self._stretch(x[2])
            lo[2], hi[2] = self._stretch(lo[2])[0], self._stretch(hi[2])[0]
            f, df = [], []
            for k in range(3):
                poly = _chebyshev((2.0 * y[k] - lo[k] - hi[k]) / (hi[k] - lo[k]), n[k])
                f.append(poly[0].T)
                df.append(poly[1].T * (2.0 / (hi[k] - lo[k]) * dy[k])[:, None])
            shapes = outer(f[1], f[2])
            return outer(f[0], shapes), numpy.array(
                [
                    outer(df[0], shapes),
                    outer(f[0], outer(df[1], f[2])),
                    outer(f[0], outer(f[1], df[2])),
                ]
            )
        polys = lambda z, n: (g.T for g in _chebyshev(z, n))
        width = hi[0] - lo[0]
        size, dsize = polys((2.0 * x[0] - lo[0] - hi[0]) / width, n[0])
        dsize = 2.0 / width * dsize
        _, a, b = x
        f, df = polys(2.0 * (1.0 - a) * b**2.0 - 1.0, n[1])
        g, dg = polys(2.0 * (1.0 - a) * (1.0 - b) ** 2.0 - 1.0, n[1])
        i, j = _triangle(n[1])
        fdg, gdf = f[:, i] * dg[:, j], g[:, j] * df[:, i]
        da = -2.0 * ((b**2.0)[:, None] * gdf + ((1.0 - b) ** 2.0)[:, None] * fdg)
        db = 4.0 * (1.0 - a)[:, None] * (b[:, None] * gdf - (1.0 - b)[:, None] * fdg)
        fg = f[:, i] * g[:, j]
        return outer(size, fg), numpy.array(
            [outer(dsize, fg), outer(size, da), outer(size, db)]
        )

    # the geometry of the tori

    def _turning_points(self, x):
        """The turning points in lambda, mu, and nu as (index of a focus, difference
        with that focus), for foci (0,Dy,Dx), with that at the boundary at which a
        turning point is at a focus, for accuracy close to this boundary"""
        d1, Dy = self.d1, self.Dy
        X = d1 * numpy.exp(x[0])
        _, a, b = x
        lam, mu, nu = [(2, X)], [], []
        if self._motions[0] == "radial":
            e = numpy.sqrt(a)
            lam = [(2, X * (1.0 - a) / (1.0 + e)), (2, X * (1.0 + e))]
        if self._motions[1] == "plane":
            mu = [(2, -d1 * (1.0 - a))]
        elif self._motions[1] == "mirror":
            mu = [(1, d1 * (1.0 - b))]
        elif self._motions[1] == "radial":
            rho = numpy.sqrt(1.0 - a)
            diff = numpy.arctan2(numpy.sqrt(a), rho)
            total = numpy.arccos(rho * (1.0 - 2.0 * b))
            p1, p2 = 0.5 * (total - diff), 0.5 * (total + diff)
            mu = [
                (1, d1 * (rho * b / numpy.sin(p2)) ** 2.0),
                (2, -d1 * (rho * (1.0 - b) / numpy.cos(p1)) ** 2.0),
            ]
        if self._motions[2] == "plane":
            nu = [(1, -Dy * (1.0 - b))]
        return lam, mu, nu

    def _difference(self, p, q):
        """The difference between two points (index of a focus, difference)"""
        between = {(2, 1): self.d1, (1, 2): -self.d1}
        foci = (0.0, self.Dy, self.Dx)
        return between.get((p[0], q[0]), foci[p[0]] - foci[q[0]]) + (p[1] - q[1])

    def _scale(self, k, x):
        """The range of tau of the tables, and the derivatives of its logarithm"""
        deriv = numpy.zeros_like(x)
        one = numpy.ones_like(x[0])
        if k == 0:
            deriv[0] = 1.0
            radial = self._motions[0] == "radial"
            return self.d1 * numpy.exp(x[0]) * (2.0 if radial else 1.0), deriv
        label = {"plane": k, "mirror": 2}.get(self._motions[k])
        width = self.d1 if k == 1 else self.Dy
        if label is None:
            return width * one, deriv
        deriv[label] = 1.0 / x[label]
        return width * x[label], deriv

    def _tori(self, x, coeffs=None, integrals=False):
        """The tori with labels x: their actions, the derivatives of the labels with
        respect to these [torus,label,action], and the energy; and, if integrals, the
        series that _angles needs"""
        basis, dbasis = self._basis(x, self._n)
        coeffs = self._coeffs if coeffs is None else coeffs
        tables, dtables = basis @ coeffs, dbasis @ coeffs
        lam, mu, nu = self._turning_points(x)
        zero = numpy.zeros_like(x[0])
        # the branch points in increasing order
        points = [(0, zero), *nu, (1, zero), *mu, (2, zero), *lam]
        t = {
            "x": x,
            "points": points,
            "foci": [0, 1 + len(nu), 2 + len(nu) + len(mu)],
            "table": [tables[:, 1 + k * _NTAU :][:, :_NTAU] for k in range(3)],
            "dtable": [dtables[:, :, 1 + k * _NTAU :][:, :, :_NTAU] for k in range(3)],
            "motion": [],
        }
        for k in range(3):
            # each coordinate is between two adjacent branch points
            i = 4 - 2 * k
            diff = lambda a, b: self._difference(points[a], points[b])
            s0 = diff(i, i - 1) / diff(i + 1, i - 1) if i > 0 else 1.0 + zero
            m1 = s0 * (diff(i + 2, i + 1) / diff(i + 2, i) if i < 4 else 1.0)
            t["motion"].append((diff(i + 1, i), s0, m1, ellipkm1(m1)))
        series = [self._series(k, t) for k in range(3)]
        t["J"] = numpy.array([s[0][:, 0] for s in series])
        dJdx = numpy.array([s[1][:, :, 0] for s in series])
        t["dxdJ"] = numpy.linalg.inv(dJdx.transpose((2, 0, 1)))
        t["E"], t["dEdx"] = tables[:, 0], dtables[:, :, 0]
        if integrals:
            t["series"] = [s[1] for s in series]
        return t

    def _series(self, k, t):
        """The Fourier series, in the phase of y_k, of the derivatives of S with
        respect to the phase and also to the labels"""
        n = t["x"].shape[1]
        todo, N = numpy.arange(n), _NPHASE
        out = numpy.zeros((4, n, N))
        while True:
            sub = _take_tori(t, todo) if len(todo) < n else t
            phase = numpy.broadcast_to((numpy.arange(N) + 0.5) / N, (len(todo), N))
            f = self._momentum(k, sub, phase, deriv=True)
            co = dct(f, type=2, axis=-1) / N
            co[:, :, 0] /= 2.0
            if N > out.shape[2]:
                out = numpy.concatenate(
                    (out, numpy.zeros((4, n, N - out.shape[2]))), axis=2
                )
            out[:, todo, :N] = co
            size = numpy.max(numpy.fabs(co), axis=2)
            tail = numpy.max(
                numpy.max(numpy.fabs(co[:, :, -N // 4 :]), axis=2)
                / numpy.where(size > 0.0, size, 1.0),
                axis=0,
            )
            todo = todo[tail > 1e-11]
            if len(todo) == 0 or N >= _NPHASEMAX:
                break
            N *= 2
        # a period of the phase is two (radial) or four times the range of tau
        out *= (1.0 if self._motions[k] == "radial" else 2.0) / numpy.pi
        if self._motions[k] == "mirror":
            out[:, :, 1::2] *= -1.0
        return out[0], out[1:]

    def _momentum(self, k, t, phase, deriv=False):
        """At phases between 0 and 1 of the elliptic motion from e1 to e2: the
        derivatives of S with respect to the phase, and of that with respect to the
        labels at fixed tau; or the absolute value of p_k, and those of sinh(u) and
        cosh(u) or sin(y_k) and cos(y_k) up to the same factor"""
        x, i = t["x"], 4 - 2 * k
        width, s0, m1, K = (v[:, None] for v in t["motion"][k])
        sn, cn, dn = _jacobi(K * phase, m1, K)
        den = cn**2.0 + s0 * sn**2.0
        from1, to2 = width * s0 * sn**2.0 / den, width * cn**2.0 / den
        points = t["points"]
        # tau - branch points, accurate close to both e1 and e2
        diff = [
            from1
            if j == i
            else -to2
            if j == i + 1
            else numpy.where(
                from1 < to2,
                from1 + self._difference(points[i], points[j])[:, None],
                self._difference(points[i + 1], points[j])[:, None] - to2,
            )
            for j in range(6)
        ]
        tau, ty, tx = (diff[j] for j in t["foci"])
        # (in the order lambda, mu, nu)
        r = [diff[j] for j in (5, 4, 3, 2, 1) if j not in t["foci"]]
        logG, dlogG = self._logG(
            k, x, tau, tx, ty, t["table"][k], t["dtable"][k] if deriv else None
        )
        QG = numpy.fabs(r[0] * r[1] * r[2]) * numpy.exp(logG)
        if not deriv:
            p = numpy.sqrt(2.0 * QG / numpy.fabs(tau if k < 2 else tx))
            sin, cos = ((tx, ty), (ty, tx), (tau, ty))[k]
            return p, numpy.sqrt(numpy.fabs(sin)), numpy.sqrt(numpy.fabs(cos))
        dtau = 2.0 * width * s0 * sn * cn * dn / den**2.0 * K
        f = numpy.sqrt(QG / (2.0 * numpy.fabs(tau * tx * ty))) * dtau
        for q, dq in self._factors(x, r, tx, ty):
            dlogG += dq / q
        return numpy.concatenate((f[None], 0.5 * f * dlogG))

    def _factors(self, x, r, tx, ty):
        """Factors of Q that are smooth functions of the labels, as (factor, its
        derivatives with respect to the labels at fixed tau), from tau - r_i in the
        order (lambda,mu,nu)"""
        _, a, b = (v[:, None] for v in x)
        d1, zero = self.d1, numpy.zeros_like(tx)
        X = d1 * numpy.exp(x[0])[:, None] + zero
        r = list(r)
        out = []
        if self._motions[0] == "radial":
            # (tau-r_1) (tau-r_2) = (tau-Dx-X)^2 - a X^2
            deriv = (-2.0 * X * (tx - X + a * X), -(X**2.0), zero)
            out.append((r.pop(0) * r.pop(0), deriv))
        else:
            out.append((r.pop(0), (-X, zero, zero)))
        if self._motions[1] == "plane":
            out.append((r.pop(0), (zero, zero - d1, zero)))
        elif self._motions[1] == "mirror":
            out.append((r.pop(0), (zero, zero, zero + d1)))
        elif self._motions[1] == "radial":
            # d1^2 [s^2 - s (1 + pi - kappa) + pi], s = (tau-Dy)/d1, pi = (1-a) b^2 and
            # kappa = (1-a) (1-b)^2
            s = ty / d1
            deriv = (
                zero,
                -(d1**2.0) * ((1.0 - s) * b**2.0 + s * (1.0 - b) ** 2.0),
                2.0 * d1**2.0 * (1.0 - a) * (b - s),
            )
            out.append((r.pop(0) * r.pop(0), deriv))
        if self._motions[2] == "plane":
            out.append((r.pop(0), (zero, zero, zero - self.Dy)))
        return [(q, numpy.array(deriv)) for q, deriv in out]

    def _logG(self, k, x, tau, tx, ty, table, dtable=None):
        """ln G_k and, if dtable is given, its derivatives with respect to the labels
        at fixed tau"""
        scale, dscale = self._scale(k, x)
        mirror = k == 1 and self._motions[1] == "mirror"
        s = (tx if k == 0 else -tx if mirror else ty if k == 1 else tau) / scale[
            :, None
        ]
        # (constant beyond the range of the tables, which only occurs in _momenta2)
        inside = s <= 1.0
        poly, dpoly = _chebyshev(2.0 * numpy.minimum(s, 1.0) - 1.0, _NTAU)
        logG = numpy.einsum("tpn,pt->pn", poly, table)
        if dtable is None:
            return logG, None
        slope = 2.0 * s * inside * numpy.einsum("tpn,pt->pn", dpoly, table)
        return logG, numpy.einsum("tpn,lpt->lpn", poly, dtable) - (
            slope * dscale[:, :, None]
        )

    # the transformation

    def _angles(self, t, phi, which=None):
        """The angles at the phases phi of the coordinates and their derivatives
        [angle,phase], for tori t, or t[which] for each point"""
        dSdx = numpy.zeros_like(phi)
        matrix = numpy.empty((3, *phi.shape))
        for k, motion in enumerate(self._motions):
            series = t["series"][k]
            series = series if which is None else series[:, which]
            n = numpy.arange(1, series.shape[2]) * (1.0 if motion == "radial" else 2.0)
            nphi = phi[k][:, None] * n
            dSdx += series[:, :, 0] * phi[k] + numpy.einsum(
                "lpn,pn->lp", series[:, :, 1:] / n, numpy.sin(nphi)
            )
            matrix[:, k] = series[:, :, 0] + numpy.einsum(
                "lpn,pn->lp", series[:, :, 1:], numpy.cos(nphi)
            )
        dxdJ = t["dxdJ"] if which is None else t["dxdJ"][which]
        return numpy.einsum("plj,lp->jp", dxdJ, dSdx), numpy.einsum(
            "plj,lkp->jkp", dxdJ, matrix
        )

    def _coordinates(self, t, phi):
        """(u,p,q) and their momenta at the phases phi for tori t"""
        ys, ps = [], []
        for k, motion in enumerate(self._motions):
            # the phase of the elliptic motion, in a half or a quarter of the period
            v = phi[k] % (2.0 * numpy.pi)
            back = numpy.where(v < numpy.pi, 1.0, -1.0)
            v = numpy.minimum(v, 2.0 * numpy.pi - v)
            if motion == "radial":
                phase = v / numpy.pi
            else:
                forth = numpy.where(v < _HALFPI, 1.0, -1.0)
                phase = numpy.minimum(v, numpy.pi - v) / _HALFPI
                phase = 1.0 - phase if motion == "mirror" else phase
            p, sin, cos = (
                f[:, 0]
                for f in self._momentum(k, t, numpy.clip(phase, 0.0, 1.0)[:, None])
            )
            y = numpy.arctanh(sin / cos) if k == 0 else numpy.arctan2(sin, cos)
            if motion == "radial":
                p = back * p
            elif motion == "plane":
                y, p = back * y, forth * p
            elif motion == "mirror":
                y, p = _HALFPI - back * (_HALFPI - y), -forth * p
            else:
                y = back * numpy.where(forth > 0.0, y, numpy.pi - y)
            ys.append(y)
            ps.append(p)
        return ys, ps

    def __call__(self, js, theta, maxiter):
        """(R,vR,vT,z,vz,phi,Omegar,Omegaphi,Omegaz)"""
        t, which = self._tori_actions(js)
        return self._evaluate(t, which, numpy.sign(js), theta, maxiter)

    def _tori_actions(self, js):
        """The different tori with actions js and which of these is that of each js,
        keeping the last ones, because the same tori are often used again, for example
        for their positions at different times"""
        self._check_actions(js)
        unique, which = numpy.unique(numpy.fabs(js), axis=1, return_inverse=True)
        last, t = self._last
        if not numpy.array_equal(last, unique):
            t = self._tori(self._labels(unique), integrals=True)
            if unique.shape[1] <= _MAXKEEP:
                self._last = (unique, t)
        return t, which.ravel()

    def _phases(self, t, which, theta, phi, maxiter):
        """The phases at which the angles of the tori t[which] are theta, with Newton's
        method from phi, and whether it did not converge"""
        wrap = lambda x: (x + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        phi = phi.copy()
        angles, matrix = self._angles(t, phi, which)
        res = wrap(angles - theta)
        size = numpy.max(numpy.fabs(res), axis=0)
        todo = numpy.flatnonzero(~(size < 1e-11))
        stalled = numpy.zeros(len(size), dtype=bool)
        for _ in range(maxiter):
            if len(todo) == 0:
                break
            step = numpy.linalg.solve(
                matrix[:, :, todo].transpose((2, 0, 1)), res[:, todo].T[:, :, None]
            )[:, :, 0].T
            step /= numpy.maximum(1.0, numpy.max(numpy.fabs(step), axis=0))
            # half of a step that makes the difference larger
            moved = numpy.zeros(len(todo), dtype=bool)
            left = numpy.arange(len(todo))
            for _ in range(20):
                idx = todo[left]
                new = phi[:, idx] - step[:, left]
                angles, mnew = self._angles(t, new, which[idx])
                rnew = wrap(angles - theta[:, idx])
                snew = numpy.max(numpy.fabs(rnew), axis=0)
                ok = snew < size[idx]
                good = idx[ok]
                phi[:, good], res[:, good], size[good] = (
                    new[:, ok],
                    rnew[:, ok],
                    snew[ok],
                )
                matrix[:, :, good] = mnew[:, :, ok]
                moved[left[ok]] = True
                # (already at round-off)
                left = left[~ok & (size[idx] > 1e-10)]
                if len(left) == 0:
                    break
                step[:, left] /= 2.0
            stalled[todo[~moved]] = True
            todo = todo[moved & ~(size[todo] < 1e-11)]
        # (round-off is larger than 1e-11 for tori very close to a boundary)
        return phi, ~(size < numpy.where(stalled, 1e-8, 1e-11))

    def _evaluate(self, t, which, sign, theta, maxiter):
        """Output of __call__ for tori t[which] and the signs of the actions"""
        theta = sign * theta
        phi, bad = self._phases(t, which, theta, theta, maxiter)
        # (the first of some other starting points that works)
        for start in _STARTS:
            todo = numpy.flatnonzero(bad)
            if len(todo) == 0:
                break
            phi[:, todo], bad[todo] = self._phases(
                t,
                which[todo],
                theta[:, todo],
                theta[:, todo] + numpy.array(start)[:, None],
                maxiter,
            )
        xv = self._torus._xv(*self._coordinates(_take_tori(t, which), phi))
        xv = _mask_unconverged(xv, bad)
        # the other sense of rotation: (y,vy) -> -(y,vy) for short-axis tubes and
        # (z,vz) -> -(z,vz) for long-axis tubes
        xv[[2, 5]] *= sign[1]
        xv[[3, 4]] *= sign[2]
        return numpy.vstack((xv, self._frequencies(t)[:, which] * sign))

    def _frequencies(self, t, energy=None):
        """The derivatives of the energy with respect to the actions"""
        energy = self._energy if energy is None else energy
        dEdx = t["dEdx"] + self._basis(t["x"], self._nenergy)[1] @ energy
        return numpy.einsum("plj,lp->jp", t["dxdJ"], dEdx)

    def Freqs(self, js):
        """The derivatives of the energy with respect to the actions"""
        t, which = self._tori_actions(js)
        return self._frequencies(t)[:, which] * numpy.sign(js)

    # the tori with given actions

    def _check_actions(self, js):
        sign = numpy.array([[m == "rotation"] for m in self._motions])
        if numpy.any(js == 0.0) or numpy.any((js < 0.0) & ~sign):
            raise ValueError(
                "The actions have to be positive, except for that of the rotation "
                "of a tube, which has to be non-zero"
            )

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
        nodes, J, inverse = self._nodes
        starts = []
        # (in blocks to limit the memory)
        for block in numpy.array_split(js, js.shape[1] // 1000 + 1, axis=1):
            step = numpy.einsum("nij,jpn->ipn", inverse, block[:, :, None] - J[:, None])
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

    def _newton_labels(self, js, x, maxiter=25):
        """Newton's method for the labels of the tori with actions js from x, and
        whether it did not converge"""
        lo, hi = self._edges()
        x, bad = x.copy(), numpy.ones(js.shape[1], dtype=bool)
        todo = numpy.arange(js.shape[1])
        for _ in range(maxiter):
            now = x[:, todo]
            t = self._tori(now)
            diff = t["J"] - js[:, todo]
            done = numpy.max(numpy.fabs(diff), axis=0) < 1e-13 * numpy.sum(
                js[:, todo], axis=0
            )
            step = numpy.einsum("pij,jp->ip", t["dxdJ"], diff)
            limit = 0.25 * (hi - lo)
            new = self._inside(now, now - numpy.clip(step, -limit, limit), lo, hi)
            # (or until the labels no longer change because of round-off)
            still = numpy.max(numpy.fabs(new - now) / (hi - lo), axis=0) < 1e-15
            close = numpy.max(numpy.fabs(diff), axis=0) < 1e-10 * numpy.sum(
                js[:, todo], axis=0
            )
            bad[todo] = ~close
            x[:, todo] = numpy.where(done, now, new)
            todo = todo[~(done | still)]
            if len(todo) == 0:
                break
        return x, bad

    # the torus through a point

    def invert(self, y, p, signs, limits):
        """(J,Omega,theta), NaN if there is no torus of the family, at coordinates
        (u,p,q) and momenta y and p for a point reflected to x,y,z >= 0 by signs, from
        the limits of (u,p,q) in a similar potential"""
        # the tori: p_k^2(y_k;x) = p_k^2
        x, bad = self._find_torus(numpy.array(y), numpy.array(p) ** 2.0, limits)
        t = self._tori(x, integrals=True)
        # the coordinates and momenta for the positive sense of rotation
        signs = signs.copy()
        rotates = self._motions.index("rotation") if "rotation" in self._motions else 0
        pair = signs[1] * signs[0 if rotates == 1 else 2]
        rotation = numpy.where(pair * p[rotates] < 0.0, -1.0, 1.0)
        sign = numpy.ones_like(x)
        if rotates > 0:
            sign[rotates] = rotation
            signs[rotates] *= rotation
        phi = numpy.empty_like(x)
        for k, motion in enumerate(self._motions):
            width, s0, m1, K = t["motion"][k]
            tau, tx, ty = self._torus._tau(k, y[k])
            from1, to2 = (
                numpy.clip(side * ((tau, ty, tx)[focus] - offset), 0.0, width)
                for side, (focus, offset) in zip(
                    (1.0, -1.0), t["points"][4 - 2 * k : 6 - 2 * k]
                )
            )
            # the phase of the elliptic motion at tau
            sn2 = from1 / (from1 + s0 * to2)
            cn2 = s0 * to2 / (from1 + s0 * to2)
            phase = numpy.sqrt(sn2) * elliprf(cn2, cn2 + m1 * sn2, 1.0) / K
            # and in the whole period
            if motion == "radial":
                phi[k] = numpy.pi * numpy.where(p[k] < 0.0, 2.0 - phase, phase)
                continue
            # signs of the coordinate, and of the momentum or cosine
            if motion == "plane":
                back, forth = signs[k], signs[k] * p[k]
            elif motion == "mirror":
                phase, back, forth = 1.0 - phase, signs[0], -signs[0] * p[k]
            else:
                back, forth = signs[k], signs[k - 1]
            v = _HALFPI * numpy.where(forth < 0.0, 2.0 - phase, phase)
            phi[k] = numpy.where(back < 0.0, 2.0 * numpy.pi - v, v)
        out = numpy.vstack(
            (
                t["J"] * sign,
                self._frequencies(t) * sign,
                (self._angles(t, phi)[0] * sign) % (2.0 * numpy.pi),
            )
        )
        out[:, bad] = numpy.nan
        return out

    def _momenta2(self, x, y):
        """p_k^2 at y_k and the derivatives with respect to the labels [k,label]"""
        basis, dbasis = self._basis(x, self._n)
        tables, dtables = basis @ self._coeffs, dbasis @ self._coeffs
        points = [p for rk in self._turning_points(x) for p in rk]
        p2, dp2 = numpy.empty_like(x), numpy.empty((3, *x.shape))
        for k in range(3):
            tau, tx, ty = (v[:, None] for v in self._torus._tau(k, y[k]))
            start = 1 + k * _NTAU
            logG, dlogG = self._logG(
                k,
                x,
                tau,
                tx,
                ty,
                tables[:, start : start + _NTAU],
                dtables[:, :, start : start + _NTAU],
            )
            near = (tau, ty, tx)
            r = [near[focus] - offset[:, None] for focus, offset in points]
            factors = self._factors(x, r, tx, ty)
            Q = numpy.prod([q for q, _ in factors], axis=0)
            dQ = sum(
                dq
                * numpy.prod([o for j, (o, _) in enumerate(factors) if j != i], axis=0)
                for i, (_, dq) in enumerate(factors)
            )
            weight = -2.0 * self._torus._w(k, tau) * numpy.exp(logG)
            p2[k] = (weight * Q)[:, 0]
            dp2[k] = (weight * (dQ + Q * dlogG))[:, :, 0]
        return p2, dp2

    def _find_torus(self, y, target, limits):
        """The labels of the tori with p_k^2 = target at y_k, and whether there are
        none, with Newton's method from the labels that correspond to the limits and
        then from the tori of the grid that are closest"""
        x, bad = self._newton_torus(y, target, self._limits_labels(limits))
        todo = numpy.flatnonzero(bad)
        if len(todo) > 0:
            nodes = self._nodes[0]
            n = nodes.shape[1]
            misfit = []
            for i in todo:
                p2, dp2 = self._momenta2(
                    nodes, numpy.repeat(y[:, i : i + 1], n, axis=1)
                )
                size = numpy.sum(numpy.fabs(dp2), axis=1)
                misfit.append(
                    numpy.sum(((p2 - target[:, i : i + 1]) / size) ** 2.0, axis=0)
                )
            starts = numpy.argsort(misfit, axis=1)[:, : 8 * _NSTART]
            for start in starts.T:
                left = bad[todo]
                if numpy.any(left):
                    idx = todo[left]
                    x[:, idx], bad[idx] = self._newton_torus(
                        y[:, idx], target[:, idx], nodes[:, start[left]]
                    )
        return x, bad

    def _newton_torus(self, y, target, x, maxiter=50):
        """Newton's method for _find_torus from the labels x"""
        lo, hi = self._edges()
        x = numpy.clip(x, lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo))
        p2, dp2 = self._momenta2(x, y)
        size = numpy.sum(numpy.fabs(dp2), axis=1)
        misfit = lambda p2, i: numpy.max(
            numpy.fabs(p2 - target[:, i]) / size[:, i], axis=0
        )
        res = misfit(p2, numpy.arange(x.shape[1]))
        limit = 0.25 * (hi - lo)
        todo = numpy.flatnonzero(~(res < 1e-14))
        for _ in range(maxiter):
            if len(todo) == 0:
                break
            step = numpy.linalg.solve(
                dp2[:, :, todo].transpose((2, 0, 1)),
                (p2 - target)[:, todo].T[:, :, None],
            )[:, :, 0].T
            step = numpy.clip(step, -limit, limit)
            # a third of a step that makes the difference larger; points for which no
            # step improves it have converged to round-off, or do not converge
            moved = numpy.zeros(len(todo), dtype=bool)
            left = numpy.arange(len(todo))
            for _ in range(10):
                idx = todo[left]
                new = self._inside(x[:, idx], x[:, idx] - step[:, left], lo, hi)
                p2new, dp2new = self._momenta2(new, y[:, idx])
                resnew = misfit(p2new, idx)
                ok = resnew < res[idx]
                good = idx[ok]
                x[:, good], p2[:, good] = new[:, ok], p2new[:, ok]
                dp2[:, :, good], res[good] = dp2new[:, :, ok], resnew[ok]
                moved[left[ok]] = True
                # (already at round-off)
                left = left[~ok & (res[idx] > 1e-12)]
                if len(left) == 0:
                    break
                step[:, left] /= 3.0
            todo = todo[moved & ~(res[todo] < 1e-14)]
        return x, ~(res < 1e-10)

    def _edges(self):
        """The range of the labels, but not a boundary itself, to which 1-a and, for
        the second label of the inner long-axis tubes, b^2 are the distances"""
        edge = numpy.array([0.0, 1e-12, 1e-7 if self._inner else 1e-12])
        return (self._lo + edge)[:, None], (self._hi - edge)[:, None]

    @staticmethod
    def _inside(x, new, lo, hi):
        """New labels limited to the range, and the shapes to 95% of the way from x to
        an edge, where an action or its derivatives are singular"""
        new = numpy.clip(new, lo, hi)
        new[1:] = numpy.clip(
            new[1:],
            lo[1:] + 0.05 * (x[1:] - lo[1:]),
            hi[1:] - 0.05 * (hi[1:] - x[1:]),
        )
        return new

    def _limits_labels(self, limits):
        """The labels of the torus with these limits of (u,p,q)"""
        (u1, u2), (p1, p2), (_, q2) = limits
        X, a, b = numpy.sinh(u2) ** 2.0, numpy.sin(p2) ** 2.0, numpy.sin(q2) ** 2.0
        if self._motions[0] == "radial":
            X1 = numpy.sinh(u1) ** 2.0
            X, a = 0.5 * (X1 + X), ((X - X1) / (X + X1)) ** 2.0
        if self._motions[1] == "mirror":
            b = numpy.cos(p1) ** 2.0
        elif self._motions[1] == "radial":
            a = numpy.sin(p2 - p1) ** 2.0
            b = 0.5 - 0.5 * numpy.cos(p1 + p2) / numpy.cos(p2 - p1)
        return numpy.array([numpy.log(numpy.maximum(X, 1e-300)), a, b])

    # the energy

    def _energy_differences(self, pot, x):
        """The differences between the mean of the Hamiltonian over the angles of tori
        with labels x and the energy of their Staeckel models"""
        tori = self._tori(x, integrals=True)
        energy = numpy.empty(x.shape[1])
        for i in range(len(energy)):
            # double the number of points in each phase until the mean converges,
            # with few points in the other two phases: in a disk, some phases need many
            few, means = numpy.array([12, 12, 12]), {}

            def mean_energy(n):
                """_torus_energy, kept for numbers of points that are used again"""
                if tuple(n) not in means:
                    means[tuple(n)] = self._torus_energy(pot, tori, i, n)
                return means[tuple(n)]

            first, n = mean_energy(few)[0], few.copy()
            for k in range(3):
                trial, last = few.copy(), first
                change, kinetic = numpy.inf, 0.0
                while change > 1e-6 * kinetic and trial[k] < 192:
                    trial[k] *= 2
                    mean, kinetic = mean_energy(trial)
                    change, last = numpy.fabs(mean - last), mean
                # (the number before the last doubling was sufficient)
                n[k] = trial[k] // 2 if change <= 1e-6 * kinetic else trial[k]
            energy[i] = mean_energy(n)[0]
        return energy - tori["E"]

    def _torus_energy(self, pot, tori, i, n):
        """The means of the Hamiltonian and of the kinetic energy over the angles
        of torus i, with n[k] points per period of phase k"""
        # (all but the radial librations repeat after half a period by symmetry)
        size = [
            nk if motion == "radial" else nk // 2
            for nk, motion in zip(n, self._motions)
        ]
        phi = 2.0 * numpy.pi * (numpy.arange(max(size)) + 0.5) / n[:, None]
        # each coordinate and its derivatives only depend on its own phase
        which = numpy.full(max(size), i)
        matrix = self._angles(tori, phi, which)[1]
        y, p = self._coordinates(_take_tori(tori, which), phi)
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
            numpy.arcsinh(numpy.sqrt(r2 / d1)) * one,
            numpy.pi / 4.0 * one,
            numpy.arcsin(numpy.sqrt(a)),
            {"Dx": Dx * one, "Dy": Dy * one, "d1": d1 * one},
        )
        slope = (pot[1:] - pot[0]) / a[1:]
        below = slope < slope[0] / 2.0
        if not numpy.any(below):
            return 1.0
        return max(a[1:][numpy.argmax(below)] / 4.0, 1e-3)

    # the accuracy

    def _check_grid(self):
        """Warn if the frequencies are not accurate, or if two tori at or between
        those of the grid have the same actions"""
        x = self._grid([2 * n for n in self._n])
        t = self._tori(x)
        det = numpy.linalg.det(t["dxdJ"])
        error, largest = 1.0, 1.0
        # (a grid with fewer than 3 tori in one direction is always too coarse)
        if min(self._n) > 2 and numpy.all(det * det[0] > 0.0):
            error, largest = numpy.minimum(
                numpy.percentile(self._frequency_error(t), [99, 100]), 1.0
            )
        # (large errors can be limited to fewer tori, at the largest shapes)
        if error > _MAXERROR or largest > 3.0 * _MAXERROR:
            warnings.warn(
                "The frequencies of the family are estimated to have errors of "
                f"{100 * error:.0f}% or more for 1% of its tori and of up to "
                f"{100 * largest:.0f}%{' or more' if largest == 1.0 else ''}, from the "
                "interpolation between the tori that were set up; increase nshape and "
                "nR, or decrease the range of sizes or shape_max",
                galpyWarning,
            )

    def _frequency_error(self, t):
        """An estimate of the error of the frequencies of the tori t, relative to the
        largest frequency of each torus (one of them can be zero), from the change
        without the highest orders of the interpolation"""
        orders = numpy.indices(self._n).reshape((3, -1))
        if self._inner:
            # (all combinations of shapes up to the same total order)
            i, j = _triangle(self._n[1])
            orders = numpy.array(
                [
                    numpy.repeat(numpy.arange(self._n[0]), len(i)),
                    numpy.tile(i + j, self._n[0]),
                ]
            )

            basis = self._basis(self._nodes[0], self._n)[0]
            tables = basis @ self._coeffs

        def frequencies(axis, drop):
            """The frequencies without the highest orders for one of the labels"""
            keep = orders[axis] < self._n[axis] - drop
            coeffs = numpy.where(keep[:, None], self._coeffs, 0.0)
            if self._inner:
                # (fit again, because these polynomials are not orthogonal)
                coeffs[keep] = numpy.linalg.lstsq(basis[:, keep], tables, rcond=1e-14)[
                    0
                ]
            return self._frequencies(self._tori(t["x"], coeffs=coeffs))

        change = lambda a, b: (
            numpy.max(numpy.fabs(a - b), axis=0) / numpy.max(numpy.fabs(b), axis=0)
        )
        full = self._frequencies(t)
        errors = []
        for axis in range(len(orders)):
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


class _Periodic:
    """Piecewise polynomials with period 2 pi on a regular grid, from their
    coefficients [order,interval,component], as for scipy's PPoly, which has to search
    the interval of each point"""

    def __init__(self, coeffs):
        self._coeffs = coeffs
        # the coefficients of each component, together in memory for each interval
        self._components = numpy.ascontiguousarray(coeffs.transpose((2, 1, 0)))
        self._n = coeffs.shape[1]
        self._width = 2.0 * numpy.pi / self._n

    def _interval(self, x):
        """The interval of each x and the position in it"""
        x = x % (2.0 * numpy.pi)
        i = numpy.minimum((x / self._width).astype(int), self._n - 1)
        return i, x - i * self._width

    def __call__(self, x):
        """All components [...,component]"""
        i, dx = self._interval(numpy.asarray(x))
        dx, out = dx[..., None], self._coeffs[0][i]
        for c in self._coeffs[1:]:
            out = out * dx + c[i]
        return out

    def component(self, m, x):
        """Component m and its derivative"""
        i, dx = self._interval(x)
        coeffs = self._components[m][i].T
        out, deriv = coeffs[0], numpy.zeros_like(dx)
        for c in coeffs[1:]:
            deriv = deriv * dx + out
            out = out * dx + c
        return out, deriv


def _take_tori(t, which):
    """The tori t[which] of _Family._tori, without their integrals"""
    return {
        "x": t["x"][:, which],
        "points": [(focus, offset[which]) for focus, offset in t["points"]],
        "foci": t["foci"],
        "table": [table[which] for table in t["table"]],
        "dtable": [table[:, which] for table in t["dtable"]],
        "motion": [tuple(v[which] for v in motion) for motion in t["motion"]],
    }


def _triangle(n):
    """The pairs of orders of which the sum is less than n"""
    return numpy.nonzero(numpy.add.outer(numpy.arange(n), numpy.arange(n)) < n)


def _chebyshev(z, n):
    """The first n Chebyshev polynomials and their derivatives at z: [n,...]"""
    f, df = numpy.empty((2, n, *z.shape))
    f[0], df[0] = 1.0, 0.0
    if n > 1:
        f[1], df[1] = z, 1.0
    twoz = 2.0 * z
    for k in range(2, n):
        f[k] = twoz * f[k - 1] - f[k - 2]
        df[k] = 2.0 * f[k - 1] + twoz * df[k - 1] - df[k - 2]
    return f, df


def _jacobi(u, m1, K):
    """The Jacobi elliptic functions sn, cn, and dn for 0 <= u <= K, with 1-m = m1 and
    K the complete integral, accurate also for m1 -> 0"""
    far = u > K / 2.0
    root = numpy.sqrt(m1)
    a, g = numpy.ones_like(m1), root
    ratios = []
    # arithmetic-geometric mean (converges quadratically, so the next ratio is < 1e-16)
    while len(ratios) == 0 or numpy.max(ratios[-1]) > 1e-8:
        c, a, g = 0.5 * (a - g), 0.5 * (a + g), numpy.sqrt(a * g)
        ratios.append(c / a)
    phase = 2.0 ** len(ratios) * a * numpy.where(far, K - u, u)
    for ratio in ratios[::-1]:
        phase = 0.5 * (phase + numpy.arcsin(ratio * numpy.sin(phase)))
    s, c = numpy.sin(phase), numpy.cos(phase)
    d = numpy.sqrt(c**2.0 + m1 * s**2.0)
    return (
        numpy.where(far, c / d, s),
        numpy.where(far, root * s / d, c),
        numpy.where(far, root / d, d),
    )


def _foci(aA):
    """Dx, Dy, and delta1^2 of an actionAngleStaeckelTriaxial instance"""
    d1, Dy = (max(d, _MIN_DELTA) ** 2.0 for d in (aA._delta1, aA._delta2))
    return d1 + Dy, Dy, d1

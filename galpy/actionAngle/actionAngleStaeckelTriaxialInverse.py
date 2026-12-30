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
# On jax/torch, all tori are set up and evaluated at once: see
# actionAngleStaeckelTriaxialInverse_backend
import copy
import warnings

import numpy

from ..backend import coerce_coords, concretely_true, device_of, get_namespace, use
from ..backend._namespaces import (
    as_numpy_constant,
    at_least_float64,
    is_backend_array,
    match_input_dtype,
    namespace_from_arrays,
    param_grad_array,
)
from ..potential.Potential import (
    _check_potential_list_and_deprecate,
    _pot_backend_namespace,
)
from ..potential.TriaxialStaeckelWrapperPotential import (
    TriaxialStaeckelWrapperPotential,
)
from ..util import conversion, coords, galpyWarning
from ..util._hermite import quintic_hermite_coeffs
from . import actionAngleStaeckelTriaxialInverse_backend as _bk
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
# number of starting points tried in the search for a torus with given actions
_NSTART = 4
# number of iterations for each orbit class before trying the next one
_NCLASS = 12
_SIGNERROR = (
    "The actions have to be positive, except for that of the rotation of a tube, which "
    "has to be non-zero"
)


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
        orbit_class : str, optional
            Class of the orbits: 'box', 'short-axis tube', 'inner long-axis tube', or 'outer long-axis tube' (see actionAngleStaeckelTriaxial.orbit_class). The default is to find the class of each torus from its actions; the set-up is faster if it is given. Very close to the boundary between two classes, a torus of each can have the same actions: the default then gives one of them, so give the class there.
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
        - The actions and angles are those of actionAngleStaeckelTriaxial. In a Staeckel potential, for which delta1 and delta2 are its focal lengths, the transformation is exact. In other potentials, every torus is that of a TriaxialStaeckelWrapperPotential of the potential, with a reference point that follows the torus. The actions are then not exactly those that actionAngleStaeckelTriaxial(pot=...) gives, because its approximation is that at each phase-space point: there can be no torus with such actions, especially for inner long-axis tubes, for which the range of possible actions is small. Actions for which there is a torus are those of actionAngleStaeckelTriaxial.from_inverse, which are exactly those of this class.
        - Tori with given actions reproduce actionAngleStaeckelTriaxial point by point, each in its own approximation of the potential. Outside Staeckel potentials, the transformation is therefore not canonical across tori.
        - The frequencies of tori with given actions are those of each torus's own fixed Staeckel potential, like those of actionAngleStaeckelTriaxial, so outside Staeckel potentials they have the error of this approximation: a few percent for the vertical frequency in a disk and a halo.
        - Points for which the solution for the phases does not converge in maxiter iterations are NaN, with a warning.
        - Tori that are so close to a boundary between classes (typically within a relative distance of 1e-6 to 1e-7) that their Fourier series do not converge can have points on orbits of the other class; there is a warning for these.
        - All actions have to be non-zero.
        - Tori that are much smaller than the core of the potential are less accurate, because of the round-off in the potential: in a perfect ellipsoid, the errors of the frequencies are up to about 1e-5 for tori with a size of 0.003 times the scale length and 1e-3 for 1e-4 times, where some tori are not found.
        - delta1 has to suit the potential: if it is too large, orbits that start on a torus of boxes can be short-axis tubes (see actionAngleStaeckelTriaxial).
        - delta1 and delta2 smaller than 1e-4 (in internal units) are set to 1e-4.
        - jax and torch actions, angles, focal lengths, and parameters of the potential are supported: the output has first derivatives with respect to all of these, for actions both those that the tori are set up for and those at which they are evaluated. The class of a torus found from its actions does not have derivatives. Under jax.jit, the Fourier series have a fixed length that is only enough for tori that are not very close to a boundary between classes (relative distances larger than about 1e-3), and actions without a torus give NaN instead of an error.
        - 2026-12-22 - Started - Bovy (UofT).
        """
        actionAngleInverse.__init__(self, *args, **kwargs)
        for name in ("pot", "jrs", "jphis", "jzs"):
            if name not in kwargs:
                raise OSError(
                    f"Must specify {name}= for actionAngleStaeckelTriaxialInverse"
                )
        self._pot = _check_potential_list_and_deprecate(kwargs["pot"])
        # (None if it is not given, until tori with given actions are set up)
        self._class = kwargs.get("orbit_class")
        if self._class is not None and self._class not in _MOTIONS:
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
        # (_parse_grid_quantity gives numpy arrays)
        js = [
            kwargs[name]
            if is_backend_array(kwargs[name])
            else conversion._parse_grid_quantity(
                kwargs[name], conversion.parse_angmom, ro=self._ro, vo=self._vo
            )
            for name in ("jrs", "jphis", "jzs")
        ]
        # On jax/torch if any of the parameters or actions are, or if forced
        self._params = [
            a
            for a in (self._aA._delta1, self._aA._delta2, param_grad_array(self._pot))
            if is_backend_array(a)
        ]
        xp = (
            namespace_from_arrays(
                [a for a in (*js, *self._params) if is_backend_array(a)]
            )
            or _pot_backend_namespace(self._pot)
            or get_namespace(*js)
        )
        # (the tori on numpy, and those on jax/torch)
        self._tori, self._set = None, None
        if xp is not numpy:
            self._set = self._setup_backend(xp, js)
            return None
        self._js = numpy.array(numpy.broadcast_arrays(*js), dtype="float64").reshape(
            (3, -1)
        )
        if numpy.any(self._js == 0.0) or not all(
            map(self._possible_classes, self._js.T)
        ):
            raise ValueError(_SIGNERROR)
        self._tori = [self._setup_torus(j) for j in self._js.T]
        if len({torus._class for torus in self._tori}) == 1:
            self._class = self._tori[0]._class
        return None

    def _setup_backend(self, xp, js):
        """Set up the tori with actions js on jax/torch"""
        js = coerce_coords(xp, *js, device=device_of(*js, *self._params))
        js = at_least_float64(*js)
        js = xp.stack([xp.reshape(j, (-1,)) for j in xp.broadcast_arrays(*js)], axis=1)
        which = None if self._class is None else list(_MOTIONS).index(self._class)
        tori = _bk.TorusSet(xp, self._solver(), js, self._params)
        if not tori.possible(which):
            raise ValueError(_SIGNERROR)
        missing = tori.solve(which, self._maxiter)
        if missing is not None:
            raise RuntimeError(self._no_torus(missing))
        classes = tori.known_classes()
        if len(set(classes)) == 1:
            self._class = classes[0]
        for ii in tori.unresolved(_MAXTAIL):
            self._warn_tail(classes[ii], as_numpy_constant(js[ii]))
        return tori

    def _solver(self):
        # (Python floats, which do not change the type of the actions)
        Dx, Dy, d1 = (
            at_least_float64(d) if is_backend_array(d) else float(d)
            for d in _foci(self._aA)
        )
        model = TriaxialStaeckelWrapperPotential(
            pot=self._aA._pot, delta1=d1**0.5, delta2=Dy**0.5
        )
        return _bk.Tori(
            model, (Dx, Dy, d1), _MOTIONS, _tau, (_NMIN, _NMAX, _NSTART, _NCLASS)
        )

    def _on_backend(self, *args):
        """The set of tori to use for the arguments if that is on jax/torch, else None"""
        if self._set is None and get_namespace(*args) is not numpy:
            # tables of the tori that were set up with numpy
            with use("numpy", force=True):
                self._set = _bk.TorusSet(numpy, self._solver(), self._js.T, ())
                self._set.from_labels(
                    numpy.array([torus._labels for torus in self._tori]),
                    [torus._class for torus in self._tori],
                )
        return None if get_namespace(*args) is numpy and self._tori else self._set

    def _no_torus(self, j):
        return (
            f"No {self._class or 'torus'} found with actions (jr,jphi,jz) = "
            f"({j[0]:g},{j[1]:g},{j[2]:g}): these may be outside the range of the "
            f"actions of {'any' if self._class is None else 'this'} class"
        )

    def _warn_tail(self, orbit_class, j):
        warnings.warn(
            f"The Fourier series of the {orbit_class} with actions (jr,jphi,jz) = "
            f"({j[0]:g},{j[1]:g},{j[2]:g}) did not converge, so its positions, "
            "velocities, and frequencies are not accurate, and some points can be on "
            "orbits of another class; the torus is extremely close to the boundary "
            "with another class or extremely small",
            galpyWarning,
        )

    def _xvFreqs_backend(self, tori, js, angles):
        """_xvFreqs on jax/torch"""
        scalar = all(numpy.ndim(j) == 0 for j in js)
        xp, y, p, found, Omega, shape = tori(js, angles, self._maxiter)
        if concretely_true(~xp.all(found)):
            _warn_unconverged(int(xp.sum(~found)), len(found))
        _, Dy, d1 = _foci(self._aA)
        xv = _phase_space(*([a[:, k] for k in range(3)] for a in (y, p)), d1, Dy)
        xv = self._rotate_back([xp.where(found, a, numpy.nan) for a in xv])
        out = (
            *(xp.reshape(a, shape or (1,)) for a in xv),
            *(
                Omega[0, k] if scalar else xp.reshape(Omega[:, k], shape)
                for k in range(3)
            ),
        )
        ins = [a for a in (*js, *angles) if is_backend_array(a)]
        return tuple(match_input_dtype(a, *ins) for a in out)

    def _possible_classes(self, j):
        """The orbit classes that tori with actions j can have from their signs: only the
        action of the rotation can be negative"""
        return [
            c
            for c in (_MOTIONS if self._class is None else (self._class,))
            if all(jk > 0.0 or m == "rotation" for jk, m in zip(j, _MOTIONS[c]))
        ]

    def _setup_torus(self, j):
        """The torus with actions j"""
        tori = [
            _Torus(self._aA, c, numpy.sign(j)).start(j)
            for c in self._possible_classes(j)
        ]
        # The class for which the starting point is closest first. It takes much longer to
        # find that there is no torus than to find one, so first with few iterations
        tori.sort(key=lambda torus: torus.distance)
        searches = [(self._maxiter, _NSTART)]
        if len(tori) > 1:
            searches.insert(0, (min(_NCLASS, self._maxiter), 1))
        torus = next((t for args in searches for t in tori if t.solve(*args)), None)
        if torus is None:
            raise RuntimeError(self._no_torus(j))
        if torus.tail > _MAXTAIL:
            self._warn_tail(torus._class, j)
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
        tori = self._on_backend(jr, jphi, jz, angler, anglephi, anglez)
        if tori is not None:
            return self._xvFreqs_backend(
                tori, (jr, jphi, jz), (angler, anglephi, anglez)
            )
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
        if get_namespace(R) is numpy:
            x, v = (numpy.dot(self._rotation.T, a) for a in (x, v))
        else:
            x, v = (
                [sum(row[i] * a[i] for i in range(3)) for row in self._rotation.T]
                for a in (x, v)
            )
        R, phi, z = coords.rect_to_cyl(*x)
        vR, vT, vz = coords.rect_to_cyl_vec(*v, R, phi, z, cyl=True)
        return R, vR, vT, z, vz, phi

    def _Freqs(self, jr, jphi, jz, **kwargs):
        """(Omegar,Omegaphi,Omegaz)"""
        tori = self._on_backend(jr, jphi, jz)
        if tori is not None:
            return tori.Freqs((jr, jphi, jz))
        j = numpy.broadcast_arrays(jr, jphi, jz)
        out = numpy.array(
            [self._torus(numpy.array(t)).Omega for t in zip(*(a.ravel() for a in j))]
        ).T
        return tuple(o.reshape(j[0].shape) if j[0].ndim > 0 else o[0] for o in out)


def _mask_unconverged(xv, bad):
    """Set the phase-space points for which the solution for the phases did not
    converge to NaN, with a warning"""
    if numpy.any(bad):
        _warn_unconverged(numpy.sum(bad), len(bad))
        xv[:, bad] = numpy.nan
    return xv


def _warn_unconverged(nbad, n):
    warnings.warn(
        f"The solution for the phases did not converge for {nbad} of "
        f"the {n} points, which are set to NaN; increase maxiter",
        galpyWarning,
    )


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
        self._labels, limits = labels, self._turning_points(labels)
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
        return _tau(k, y, self.d1, self.Dy)

    def _F(self, k, y):
        """F_k of the Staeckel model"""
        y = numpy.asarray(y, dtype="float64")
        tau = numpy.atleast_1d(self._tau(k, y)[0])
        return self._model._F((k,), (tau,), deriv=False)[0][0].reshape(y.shape)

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

    def start(self, j):
        """Find starting points for the labels of the torus with actions j"""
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
        self.distance = misfit(starts[0][1])
        self._search = residual, starts, noise
        return self

    def solve(self, maxiter, nstart):
        """Set up the torus with the actions of start: Newton's method for the logarithms
        of the actions in the labels; returns whether there is one"""
        residual, starts, noise = self._search
        for labels, res in starts[:nstart]:
            if numpy.all(numpy.isfinite(res)) and self._newton(
                residual, labels, res, noise, maxiter
            ):
                self._tabulate()
                # (a local function, with which the torus cannot be pickled)
                del self._search
                return True
        return False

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
        return _phase_space(y, p, self.d1, self.Dy)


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


def _tau(k, y, d1, Dy):
    """tau, tau-Dx, and tau-Dy at coordinate k = (u,p,q)[k] = y"""
    xp = get_namespace(y)
    if k == 0:
        tx = d1 * xp.sinh(y) ** 2.0
        return d1 + Dy + tx, tx, d1 * xp.cosh(y) ** 2.0
    elif k == 1:
        ty = d1 * xp.sin(y) ** 2.0
        return Dy + ty, -d1 * xp.cos(y) ** 2.0, ty
    t = Dy * xp.sin(y) ** 2.0
    return t, t - d1 - Dy, -Dy * xp.cos(y) ** 2.0


def _position(y, d1, Dy):
    """(x,y,z) at the coordinates y = (u,p,q)"""
    xp = get_namespace(y[0])
    lam, mu, nu = (_tau(k, y[k], d1, Dy)[0] for k in range(3))
    Dx = d1 + Dy
    return xp.stack(
        [
            xp.sqrt(d1 * (Dx - nu) / Dx) * xp.sinh(y[0]) * xp.cos(y[1]),
            _sqrt(d1) * xp.cosh(y[0]) * xp.sin(y[1]) * xp.cos(y[2]),
            xp.sqrt(lam * mu / Dx) * xp.sin(y[2]),
        ]
    )


def _sqrt(a):
    """The square root of a number or an array"""
    return (get_namespace(a) if is_backend_array(a) else numpy).sqrt(a)


def _tangents(y, d1, Dy):
    """The derivatives of (x,y,z) with respect to the coordinates y = (u,p,q)"""
    xp = get_namespace(y[0])
    (su, sp, sq), (cu, cp, cq) = (
        (xp.sinh(y[0]), xp.sin(y[1]), xp.sin(y[2])),
        (xp.cosh(y[0]), xp.cos(y[1]), xp.cos(y[2])),
    )
    lam, mu, nu = (_tau(k, y[k], d1, Dy)[0] for k in range(3))
    Dx, rd1 = d1 + Dy, _sqrt(d1)
    f, g = xp.sqrt((Dx - nu) / Dx), xp.sqrt(lam * mu / Dx)
    return xp.stack(
        [
            xp.stack(
                [rd1 * cu * cp * f, rd1 * su * sp * cq, sq * g * d1 * su * cu / lam]
            ),
            xp.stack(
                [-rd1 * su * sp * f, rd1 * cu * cp * cq, sq * g * d1 * sp * cp / mu]
            ),
            xp.stack(
                [-rd1 * su * cp * Dy * sq * cq / (Dx * f), -rd1 * cu * sp * sq, g * cq]
            ),
        ]
    )


def _velocity(y, p, d1, Dy):
    """(vx,vy,vz) at the coordinates y = (u,p,q) with momenta p"""
    dx = _tangents(y, d1, Dy)
    return sum(p[k] * dx[k] / sum(d**2.0 for d in dx[k]) for k in range(3))


def _phase_space(y, p, d1, Dy):
    """(R,vR,vT,z,vz,phi) at the coordinates y = (u,p,q) with momenta p"""
    xp = get_namespace(y[0])
    x, v = _position(y, d1, Dy), _velocity(y, p, d1, Dy)
    R, phi = xp.hypot(x[0], x[1]), xp.arctan2(x[1], x[0])
    c, s = xp.cos(phi), xp.sin(phi)
    return xp.stack([R, v[0] * c + v[1] * s, v[1] * c - v[0] * s, x[2], v[2], phi])


def _foci(aA):
    """Dx, Dy, and delta1^2 of an actionAngleStaeckelTriaxial instance"""
    d1, Dy = (
        get_namespace(d).where(d > _MIN_DELTA, d, 0.0 * d + _MIN_DELTA) ** 2.0
        if is_backend_array(d)
        else max(d, _MIN_DELTA) ** 2.0
        for d in (aA._delta1, aA._delta2)
    )
    return d1 + Dy, Dy, d1

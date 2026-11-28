import copy
import functools
import math
import types

import numpy

from ..backend._coerce import backend_point_1d
from ..backend._namespaces import (
    device_of,
    is_backend_array,
    namespace_from_arrays,
    requires_backend_grad,
    under_trace,
)
from ..backend.special._fallback.gammainc import rolled_on_cpu
from ..util import config, conversion
from ..util.conversion import (
    actionAngle_physical_input,
    physical_compatible,
    physical_conversion_actionAngle,
)

# Gauss-Legendre order for the backend (jax/torch) action/freq/angle quadratures,
# shared by the action-angle classes so the choice is made in one place.
#
# For ACTIONS, 50 matches scipy's adaptive quadrature to <1e-7 over the physical
# orbit range (incl. near-radial L/Lcirc~1e-2: <1e-12 vs a tight reference); only
# at pathological L/Lcirc<~1e-4 does scipy's own adaptive quad fail to ~1e-5.
#
# For ANGLES the floor is ~2e-6, i.e. ~20x looser, because the angle integrand
# keeps the sqrt turning-point behaviour on a partial interval. Measured on
# test_actionAngleSpherical_linear_angles: the deviation is 3.3e-6 at n=50,
# 1.8e-6 at n=200, and 3.5e-6 at n=400 -- it does NOT converge, and round-off in
# the larger node sum eventually makes it worse. Raising this constant is
# therefore not a way to close a backend-vs-numpy angle gap.
_BACKEND_GL_ORDER = 50


def _concrete_param_namespace(pot, *params):
    """The namespace of a backend parameter of ``pot`` or of ``params`` (delta,
    gamma) -- a backend input turns the backend on -- else None."""
    from ..potential.Potential import _pot_backend_namespace

    xp = _pot_backend_namespace(pot)
    if xp is None:
        bk = [p for p in params if is_backend_array(p)]
        xp = namespace_from_arrays(tuple(bk)) if bk else None
    return xp


def _c_cannot_carry(pot, *params):
    """True if a derivative is requested that the C-native Jacobians cannot
    carry: w.r.t. a parameter of ``pot`` or one of ``params`` (delta, gamma)."""
    from ..potential.Potential import _pot_grad_namespace

    return _pot_grad_namespace(pot) is not None or any(
        under_trace(p) or requires_backend_grad(p) for p in params
    )


# Metaclass for copying docstrings from subclass methods, first func
# to copy func
def copyfunc(func):
    return types.FunctionType(
        func.__code__,
        func.__globals__,
        name=func.__name__,
        argdefs=func.__defaults__,
        closure=func.__closure__,
    )


class MetaActionAngle(type):
    """Metaclass to assign subclass' docstrings for methods _evaluate, _actionsFreqs, _actionsFreqsAngles, and _EccZmaxRperiRap to their public cousins __call__, actionsFreqs, etc."""

    def __new__(meta, name, bases, attrs):
        # (a set-up stages its special functions as transformations do: see
        # _forward)
        if "__init__" in attrs:
            attrs["__init__"] = _rolled(attrs["__init__"])
        for key in copy.copy(attrs):  # copy bc size changes
            if key[0] == "_":
                skey = copy.copy(key[1:])
                if skey == "evaluate":
                    skey = "__call__"
                for base in bases:
                    original = getattr(base, skey, None)
                    if original is not None:
                        funccopy = copyfunc(original)
                        funccopy.__doc__ = attrs[key].__doc__
                        attrs[skey] = funccopy
                        break
        return type.__new__(meta, name, bases, attrs)


def _lift_args(obj, args, point_1d=False):
    """Python/numpy phase-space inputs onto the backend of a backend-array
    input (a differentiated coordinate next to plain ones) or else of a
    differentiated parameter of ``obj`` (its potential, b, omega, ...), as
    ``@backend_input`` lifts a potential's coordinates; a forced numpy backend
    still wins. Unchanged otherwise: on the numpy path one cached flag lookup."""
    from ..backend._input import _coerce_one, _lift_param

    if not all(
        is_backend_array(a) or isinstance(a, (int, float, numpy.number, numpy.ndarray))
        for a in args
    ):
        return args
    bk = [a for a in args if is_backend_array(a)]
    if len(bk) == len(args):
        return args
    if bk:
        xp, dev = namespace_from_arrays(tuple(bk)), device_of(*bk)
    else:
        p = _lift_param(obj)
        if p is None:
            return args
        xp, dev = namespace_from_arrays((p,)), device_of(p)
    out = tuple(a if is_backend_array(a) else _coerce_one(xp, a, dev) for a in args)
    # forward classes: a lifted scalar point as shape (1,), like numpy.array([x])
    return backend_point_1d(*out) if point_1d else out


def _is_scalar_point(args):
    """A single phase-space point of Python/0-d scalars (not an Orbit)."""
    return len(args) in (2, 5, 6) and all(
        isinstance(a, (int, float, numpy.number)) or getattr(a, "ndim", None) == 0
        for a in args
    )


def _rolled(f):
    """f with jax's incomplete gamma functions staged with rolled loops on
    the CPU (rolled_on_cpu): an action-angle transformation evaluates the
    potential at dozens of call sites, each of which would compile unrolled
    ones"""

    @functools.wraps(f)
    def wrapped(*args, **kwargs):
        with rolled_on_cpu():
            return f(*args, **kwargs)

    return wrapped


def _forward(obj, method, args, kwargs):
    """``method`` at ``args`` lifted onto the backend; a scalar point's backend
    outputs take the shape numpy gives it (the class's ``_scalar_point_ndim``:
    0 or 1; unset -- the lifted (1,) -- for most); staged as _rolled"""
    with rolled_on_cpu():
        out = method(*_point_1d(_lift_args(obj, args, point_1d=True)), **kwargs)
    ndim = getattr(obj, "_scalar_point_ndim", None)
    if ndim is None or not _is_scalar_point(args):
        return out
    shape = () if ndim == 0 else (1,)

    def fix(o):
        if is_backend_array(o) and o.ndim != ndim and math.prod(o.shape) == 1:
            return o.reshape(shape)
        return o

    return tuple(fix(o) for o in out) if isinstance(out, tuple) else fix(out)


def _point_1d(args):
    """A (R,vR,vT,z,vz[,phi]) point of 0-d backend arrays (e.g., a single orbit's
    accessors under a forced backend) -> shape (1,), as for float input."""
    if len(args) in (5, 6):
        return backend_point_1d(*args)
    return args


# Python 2 & 3 compatible way to have a metaclass
class actionAngle(metaclass=MetaActionAngle):
    """Top-level class for actionAngle classes"""

    def __init__(self, ro=None, vo=None):
        """
        Initialize an actionAngle object.

        Parameters
        ----------
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2016-02-18 - Written - Bovy (UofT)
        """
        # Parse ro and vo
        if ro is None:
            self._ro = config.__config__.getfloat("normalization", "ro")
            self._roSet = False
        else:
            self._ro = conversion.parse_length_kpc(ro)
            self._roSet = True
        if vo is None:
            self._vo = config.__config__.getfloat("normalization", "vo")
            self._voSet = False
        else:
            self._vo = conversion.parse_velocity_kms(vo)
            self._voSet = True
        return None

    def _check_consistent_units(self):
        """Internal function to check that the set of units for this object is consistent with that for the potential"""
        assert physical_compatible(self, self._pot), (
            "Physical conversion for the actionAngle object is not consistent with that of the Potential given to it"
        )

    def _check_consistent_units_orbitInput(self, orb):
        """Internal function to check that the set of units for this object is consistent with that for an input orbit"""
        assert physical_compatible(self, orb), (
            "Physical conversion for the actionAngle object is not consistent with that of the Orbit given to it"
        )

    def turn_physical_off(self):
        """
        Turn off automatic returning of outputs in physical units.

        Notes
        ------
        - 2017-06-05 - Written - Bovy (UofT)
        """
        self._roSet = False
        self._voSet = False
        return None

    def turn_physical_on(self, ro=None, vo=None):
        """
        Turn on automatic returning of outputs in physical units.

        Parameters
        ----------
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2016-06-05 - Written - Bovy (UofT)
        - 2020-04-22 - Don't turn on a parameter when it is False - Bovy (UofT)
        """
        if not ro is False:
            self._roSet = True
            ro = conversion.parse_length_kpc(ro)
            if not ro is None:
                self._ro = ro
        if not vo is False:
            self._voSet = True
            vo = conversion.parse_velocity_kms(vo)
            if not vo is None:
                self._vo = vo
        return None

    def _parse_eval_args(self, *args, **kwargs):
        if len(args) == 5:  # R,vR.vT, z, vz
            R, vR, vT, z, vz = args
            self._eval_R = R
            self._eval_vR = vR
            self._eval_vT = vT
            self._eval_z = z
            self._eval_vz = vz
        elif len(args) == 6:  # R,vR.vT, z, vz, phi
            R, vR, vT, z, vz, phi = args
            self._eval_R = R
            self._eval_vR = vR
            self._eval_vT = vT
            self._eval_z = z
            self._eval_vz = vz
            self._eval_phi = phi
        else:  # Orbit instance
            if not kwargs.get("_noOrbUnitsCheck", False):
                self._check_consistent_units_orbitInput(args[0])
            if len(args) == 2:
                orb = args[0](args[1])
            else:
                orb = args[0]
            if len(orb.shape) > 1:
                raise RuntimeError(
                    "Evaluating actionAngle methods with Orbit instances with multi-dimensional shapes is not supported"
                )
            # the orbit's own storage (numpy for a numpy orbit, whatever the
            # forced backend; the backend for a backend orbit)
            kw = dict(use_physical=False, _stored=True)
            self._eval_R = orb.R(**kw)
            self._eval_vR = orb.vR(**kw)
            self._eval_vT = orb.vT(**kw)
            if args[0].phasedim() > 4:
                self._eval_z = orb.z(**kw)
                self._eval_vz = orb.vz(**kw)
                if args[0].phasedim() > 5:
                    self._eval_phi = orb.phi(**kw)
            else:
                if args[0].phasedim() > 3:
                    self._eval_phi = orb.phi(**kw)
                xp = namespace_from_arrays([self._eval_R]) or numpy
                self._eval_z = xp.zeros_like(self._eval_R)
                self._eval_vz = xp.zeros_like(self._eval_R)
        if hasattr(self, "_eval_z"):  # calculate the polar angle
            xp = namespace_from_arrays([self._eval_R, self._eval_z]) or numpy
            self._eval_theta = xp.arctan2(self._eval_R, self._eval_z)
        return None

    @actionAngle_physical_input
    @physical_conversion_actionAngle("__call__", pop=True)
    def __call__(self, *args, **kwargs):
        """
        Evaluate the actions (jr,lz,jz)

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz[,phi]:
                1) floats: phase-space value for single object (phi is optional) (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        **kwargs : dict
            Any other keyword arguments are passed to the _evaluate method.

        Returns
        -------
        tuple
            (jr,lz,jz)

        Notes
        -----
        - 2014-01-03 - Written for top level - Bovy (IAS)
        """
        # Only a MISSING method means "not implemented"; look the attribute up
        # separately so an AttributeError raised INSIDE it keeps its own traceback.
        try:
            method = self._evaluate
        except AttributeError:
            raise NotImplementedError(
                "'__call__' method not implemented for this actionAngle module"
            )
        return _forward(self, method, args, kwargs)

    @actionAngle_physical_input
    @physical_conversion_actionAngle("actionsFreqs", pop=True)
    def actionsFreqs(self, *args, **kwargs):
        """
        Evaluate the actions and frequencies (jr,lz,jz,Omegar,Omegaphi,Omegaz)

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz[,phi]:
                1) floats: phase-space value for single object (phi is optional) (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        **kwargs : dict
            Any other keyword arguments are passed to the _actionsFreqs method.

        Returns
        -------
        tuple
            (jr,lz,jz,Omegar,Omegaphi,Omegaz)

        Notes
        -----
        - 2014-01-03 - Written for top level - Bovy (IAS)

        """
        # Only a MISSING method means "not implemented"; look the attribute up
        # separately so an AttributeError raised INSIDE it keeps its own traceback.
        try:
            method = self._actionsFreqs
        except AttributeError:
            raise NotImplementedError(
                "'actionsFreqs' method not implemented for this actionAngle module"
            )
        return _forward(self, method, args, kwargs)

    @actionAngle_physical_input
    @physical_conversion_actionAngle("actionsFreqsAngles", pop=True)
    def actionsFreqsAngles(self, *args, **kwargs):
        """
        Evaluate the actions, frequencies, and angles (jr,lz,jz,Omegar,Omegaphi,Omegaz,angler,anglephi,anglez)

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (phi is optional) (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        **kwargs : dict
            Additional keyword arguments to be passed to _actionsFreqsAngles method.

        Returns
        -------
        tuple
            (jr,lz,jz,Omegar,Omegaphi,Omegaz,angler,anglephi,anglez)

        Notes
        -----
        - 2014-01-03 - Written for top level - Bovy (IAS)
        """
        # Only a MISSING method means "not implemented"; look the attribute up
        # separately so an AttributeError raised INSIDE it keeps its own traceback.
        try:
            method = self._actionsFreqsAngles
        except AttributeError:
            raise NotImplementedError(
                "'actionsFreqsAngles' method not implemented for this actionAngle module"
            )
        return _forward(self, method, args, kwargs)

    @actionAngle_physical_input
    @physical_conversion_actionAngle("EccZmaxRperiRap", pop=True)
    def EccZmaxRperiRap(self, *args, **kwargs):
        """
        Evaluate the eccentricity, maximum height above the plane, peri- and apocenter.

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (phi is optional) (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        **kwargs : dict
            A dictionary of keyword arguments.

        Returns
        -------
        tuple
            (eccentricity, maximum height above the plane, peri-, and apocenter)

        Notes
        -----
        - 2017-12-12 - Written - Bovy (UofT)
        """
        # Only a MISSING method means "not implemented"; look the attribute up
        # separately so an AttributeError raised INSIDE it keeps its own traceback.
        try:
            method = self._EccZmaxRperiRap
        except AttributeError:
            raise NotImplementedError(
                "'EccZmaxRperiRap' method not implemented for this actionAngle module"
            )
        return _forward(self, method, args, kwargs)


class UnboundError(Exception):  # pragma: no cover
    def __init__(self, value):
        self.value = value

    def __str__(self):
        return repr(self.value)

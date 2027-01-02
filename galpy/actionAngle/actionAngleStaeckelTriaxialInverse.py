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
#
# On jax/torch, all tori with given actions are set up and evaluated at once: see
# actionAngleStaeckelTriaxialInverse_backend
import copy
import warnings

import numpy
from numpy.polynomial import chebyshev
from scipy.fft import dct
from scipy.interpolate import CubicSpline

from ..backend import (
    coerce_coords,
    concretely_true,
    device_of,
    get_namespace,
    special,
    use,
)
from ..backend._input import _grad_param
from ..backend._namespaces import (
    as_numpy,
    as_numpy_constant,
    at_least_float64,
    eager_memo_applies,
    host_copy,
    is_backend_array,
    like,
    match_input_dtype,
    namespace_from_arrays,
    param_grad_array,
    under_trace,
)
from ..potential.Potential import (
    _check_potential_list_and_deprecate,
    _evaluatePotentials,
    _pot_backend_namespace,
)
from ..potential.TriaxialStaeckelWrapperPotential import (
    TriaxialStaeckelWrapperPotential,
)
from ..util import conversion, coords, galpyWarning
from ..util._hermite import quintic_hermite_coeffs
from . import actionAngleStaeckelTriaxialFamily_backend as _bk_family
from . import actionAngleStaeckelTriaxialInverse_backend as _bk
from .actionAngleInverse import actionAngleInverse
from .actionAngleStaeckelTriaxial import (
    _MIN_DELTA,
    _F_partials,
    _focal_lengths_of,
    _nearby_models,
    _parse_rotation,
    _reference,
    _reference_partials,
    _rotate,
    actionAngleStaeckelTriaxial,
    estimateDeltaStaeckelTriaxial,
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
# numbers of points per period of each phase for the mean energy of a torus, and how much
# closer than on average they are to each other where the phase is zero (when positive) or
# half a period of the motion later (when negative): the time spent close to apocenter by
# orbits that are large compared to the focal lengths, and the potential of a thin disk
# close to the plane, change over a small part of the period
_NPHASES = {
    "box": (128, 48, 64),
    "short-axis tube": (64, 48, 96),
    "inner long-axis tube": (144, 24, 144),
    "outer long-axis tube": (48, 48, 96),
}
_CROWDING = (-0.7, 0.0, 0.85)
# number of orders of the polynomials for the focal lengths of a family in each label,
# number of fits, and strength of the preference for the polynomials of the previous fit
_NFOCI, _NFIT, _FITPRIOR = 3, 2, 0.3
# fractions of the dependence of the fit on the shapes that are tried if some tori do
# not exist or cross
_FITFRACTIONS = (0.8, 0.6, 0.4, 0.2, 0.0)
# For families of all classes: the action that vanishes where each shape does, the
# numbers of sizes and of tori between two corners for the outline of a class, that of
# the interpolation of this in the size, and the distance to an outline (in the logarithm
# of the ratios of the actions) within which its accuracy is not relied on
_VANISH = {
    "box": (1, 2),
    "short-axis tube": (0, 2),
    "inner long-axis tube": (1, None),
    "outer long-axis tube": (0, 1),
}
_NOUTSIZE, _NOUTSHAPE, _NOUTLINE, _OUTTOL = 8, 20, 64, 0.01
# largest fraction of points at which tori may cross
_MAXCROSS = 1e-4
# number of starting points tried in the search for a torus with given actions
_NSTART = 4
# Margin in ln(size^2) around the range of sizes for which tori of other classes are tried
_SIZEMARGIN = 0.2
# number of iterations for each orbit class before trying the next one
_NCLASS = 12
_SIGNERROR = (
    "The actions have to be positive, except for that of the rotation of a tube, which "
    "has to be non-zero"
)


# differences between the starting phases of Newton's method and the angles, and number of
# iterations after which the next one is tried first
_STARTS = [(0.0, 0.0, 0.0)] + [
    (0.5 * a, 0.5 * b, 0.5 * c) for a in (1, -1) for b in (1, -1) for c in (1, -1)
]
_NTRY = 10


class _NoTorus(Exception):
    """There is no torus of the orbit class with the requested turning points or
    actions"""


# (a singular matrix: two turning points that coincide)
_FAILURES = (_NoTorus, numpy.linalg.LinAlgError)


class actionAngleStaeckelTriaxialInverse(actionAngleInverse):
    """Inverse action-angle transformation for triaxial potentials in the Staeckel approximation"""

    # whether this is only used for (x,v) -> (J,theta), see _TriaxialRules
    _forward = False

    def __init__(self, *args, **kwargs):
        """
        Initialize an actionAngleStaeckelTriaxialInverse object.

        Parameters
        ----------
        pot : potential or a combined potential formed using addition (pot1+pot2+…) (3D)
            The potential; must be static and symmetric about the planes x=0, y=0, and z=0, or about those of the axes given by rotation.
        delta1 : float, Quantity, or 'fit'
            Focal length of the ellipsoidal coordinate system in the (x,y) plane, as for actionAngleStaeckelTriaxial. If delta1 and delta2 are both 'fit', which requires setup_interp=True and orbit_class, the focal lengths are smooth functions of the torus that are fitted to minimize the variation of the Hamiltonian over each torus.
        delta2 : float, Quantity, or 'fit'
            Focal length of the ellipsoidal coordinate system in the (y,z) plane, as for actionAngleStaeckelTriaxial, or 'fit' (see delta1).
        rotation : numpy.ndarray or str, optional
            Directions of the axes of the potential, for one with axes that are not (x,y,z), as for actionAngleStaeckelTriaxial.
        orbit_class : str, optional
            Class of the orbits: 'box', 'short-axis tube', 'inner long-axis tube', or 'outer long-axis tube' (see actionAngleStaeckelTriaxial.orbit_class). The default is to find the class of each torus from its actions; the set-up is faster if it is given. For setup_interp=True, the default is to set up the families of all four classes, without those that the potential does not have over the range of the family (with a warning). Very close to the boundary between two classes, a torus of each can have the same actions: the default then gives one of them, so give the class there.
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
            Number of values of each of the two labels of the shape of the tori of a family, which are between 0, where an action vanishes, and 1, at a boundary between orbit classes. Default is 9. A family covers all shapes for which none of the actions is zero; there is an error if the potential does not have tori of all of these. The frequencies mainly depend on nR: with the default grid, the errors for 99% of the tori are about 1% or less (3% for inner long-axis tubes in a logarithmic halo; they are larger for some tori within about 0.01 of a boundary, up to 20% for outer long-axis tubes), while nR=3 gives errors of 10% to 20%. There is a warning if the frequencies are estimated to have errors, relative to the largest frequency of the torus, of more than 10% for 1% of the tori or of more than 30% for any. This estimate is rough, and can be too small for inner long-axis tubes for which both labels are close to 0.
        maxiter : int, optional
            Maximum number of iterations of the solutions for the integrals and for the phases. Default is 100.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - The actions and angles are those of actionAngleStaeckelTriaxial. In a Staeckel potential, for which delta1 and delta2 are its focal lengths, the transformation is exact. In other potentials, every torus is that of a TriaxialStaeckelWrapperPotential of the potential, with a reference point that follows the torus. The actions are then not exactly those that actionAngleStaeckelTriaxial(pot=...) gives, because its approximation is that at each phase-space point: there can be no torus with such actions, especially for inner long-axis tubes, for which the range of possible actions is small. Actions for which there is a torus are those of actionAngleStaeckelTriaxial.from_inverse, which are exactly those of this class.
        - The transformation is canonical in any potential, both for tori with given actions and for a family (setup_interp=True): each torus is a torus of its own Staeckel approximation of the potential, and the angles and frequencies include how the approximation changes from torus to torus. Outside Staeckel potentials, they therefore differ from those of actionAngleStaeckelTriaxial(pot=...), but are those of actionAngleStaeckelTriaxial.from_inverse.
        - For a family with delta1='fit' and delta2='fit', neighboring tori cross if the focal lengths vary too fast from torus to torus, so their dependence on the shape of the torus is reduced until fewer than 1 in 10,000 points are on tori that cross, or until they only depend on the size. The latter is often so for inner long-axis tubes, for which the fit improves little; some tori very close to a boundary can then still cross. In a logarithmic halo and in an NFW halo with a disk, the variation of the Hamiltonian over tori of the other classes was typically 1.5 to 2.5 times smaller than for constant focal lengths, but larger for up to about 10% of the tori. The set-up takes about a minute or more.
        - The frequencies of tori with given actions are the derivatives with respect to the actions of the energy of each torus in its own Staeckel approximation, so outside Staeckel potentials they have the error of this energy: typically a few percent, but up to about 20% for the radial frequency of some long-axis tubes. Those of a family are the derivatives of the mean energy of its tori and are much closer to the frequencies of orbits, so use a family to follow orbits with the angles.
        - Points for which the solution for the phases does not converge in maxiter iterations are NaN, with a warning.
        - Points on tori of a family that are very close to the boundary with another class can be on orbits of that class because of the error of the interpolation. In a test in a Staeckel potential with the default grid, this was so for 2% to 6% of the points for labels of the shape within 0.001 of a boundary and for none farther away, except for inner long-axis tubes: 14% within 0.001 and 6% between 0.001 and 0.01. This does not happen for tori with given actions, except for those that are so close to a boundary (typically within a relative distance of 1e-6 to 1e-7) that their Fourier series do not converge, for which there is a warning.
        - For the families of all orbit classes (setup_interp=True without orbit_class), the class of each torus is found from the ranges of the actions of the families, which takes a fraction of a millisecond for most tori and a few milliseconds close to a boundary between classes. In potentials other than Staeckel potentials, the ranges of different classes overlap slightly or have small gaps between them: actions in a gap have no torus, for which there is an error, as for all actions outside the range of the families. The focal lengths have to be constant then: if they are fitted for each class, tori of different classes overlap.
        - All actions have to be non-zero.
        - Tori that are much smaller than the core of the potential are less accurate, because of the round-off in the potential: in a perfect ellipsoid, the errors of the frequencies are up to about 1e-5 for tori with a size of 0.003 times the scale length and 1e-3 for 1e-4 times, where some tori are not found.
        - delta1 has to suit the potential: if it is too large, orbits that start on a torus of boxes can be short-axis tubes (see actionAngleStaeckelTriaxial).
        - delta1 and delta2 smaller than 1e-4 (in internal units) are set to 1e-4.
        - For tori with given actions, jax and torch actions, angles, focal lengths, and parameters of the potential are supported: the output has first derivatives with respect to all of these, for actions both those that the tori are set up for and those at which they are evaluated. The class of a torus found from its actions does not have derivatives. Under jax.jit, the Fourier series have a fixed length that is only enough for tori that are not very close to a boundary between classes (relative distances larger than about 1e-3), and actions without a torus give NaN instead of an error.
        - A family of tori can also be set up for jax and torch focal lengths and parameters of the potential, and evaluated at jax and torch actions and angles, with first derivatives with respect to all of these, but not with respect to Rmin and Rmax. For fitted focal lengths, these are the derivatives for the fit that was done, and jax transformations of the parameters are not supported. Under jax.jit, a family without tori gives NaN instead of an error, and the accuracy of a family is not checked. For jax, the first call for inputs of a given shape compiles the evaluation, which takes much longer than the evaluation itself; use jax.jit for derivatives, because without it, these are compiled for every call. With torch, use backpropagation (``backward`` or ``torch.autograd.grad``) or forward mode (``torch.func.jvp`` or ``jacfwd``) for derivatives through the set-up of a family: ``torch.func.grad`` and derivatives of a backward pass (such as ``torch.autograd.functional.jvp``) need tens of GB of memory for the default grid.
        - 2026-12-22 - Started - Bovy (UofT).
        """
        actionAngleInverse.__init__(self, *args, **kwargs)
        self._interp = kwargs.get("setup_interp", False)
        for name in ("pot",) + (() if self._interp else ("jrs", "jphis", "jzs")):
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
        deltas = [kwargs.get(name) for name in ("delta1", "delta2")]
        fits = [isinstance(d, str) for d in deltas]
        fit = any(fits)
        if fit and (deltas != ["fit", "fit"] or not self._interp):
            raise ValueError(
                "delta1 and delta2 can only be strings if both are 'fit' and "
                "setup_interp=True"
            )
        if fit and self._class is None and not self._forward:
            raise ValueError(
                "delta1='fit' and delta2='fit' require orbit_class=, because the "
                "focal lengths are fitted for each orbit class and tori of different "
                "classes would then overlap"
            )
        size = [
            conversion.parse_length(kwargs.get(name, R), ro=self._ro)
            for name, R in (("Rmin", 0.5), ("Rmax", 2.0))
        ]
        if fit:
            # (starting values for the focal lengths)
            deltas = _estimate_foci(self._pot, self._rotation, *size)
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
            **{
                k: kwargs[k]
                for k in ("delta1", "delta2", "ro", "vo")
                if k in kwargs and not (fit and "delta" in k)
            },
            **({"delta1": deltas[0], "delta2": deltas[1]} if fit else {}),
        )
        self._check_consistent_units()
        if self._interp and "_family" in kwargs:
            # (see from_forward)
            self._family = kwargs["_family"]
            return None
        if self._interp:
            if any(
                is_backend_array(a) and not eager_memo_applies(None, a) for a in size
            ):
                raise NotImplementedError(
                    "Families of tori do not support derivatives with respect to Rmin "
                    "and Rmax"
                )
            size = [float(as_numpy(a)) for a in size]
            self._family = self._setup_family(
                [
                    a
                    for a in (*deltas, param_grad_array(self._pot))
                    if is_backend_array(a)
                ],
                (*size, kwargs.get("nR", 6), kwargs.get("nshape", 9)),
                fit,
            )
            return None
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

    def _setup_family(self, params, grid, fit):
        """The family of tori, or those of all classes, for parameters params of the
        potential and focal lengths that are on jax/torch"""
        traced = under_trace(*params)
        if traced and fit:
            raise NotImplementedError(
                "delta1='fit' and delta2='fit' are not supported under jax transformations "
                "of the parameters of the potential"
            )
        set_up = lambda family: _bk_family.set_up(family, self._aA, params[0])
        if traced:
            setup = lambda orbit_class: set_up(
                _Family(self._aA, orbit_class, *grid, ref=params[0])
            )
            return _Families(setup) if self._class is None else setup(self._class)
        aA = host_copy(self._aA)
        setup = lambda orbit_class: _Family(
            aA, orbit_class, *grid, fit=fit, forward=self._forward
        )
        if self._forward:
            derivs = len(params) > 0 and not eager_memo_applies(None, *params)
            return _FamiliesOnDemand(setup, set_up if derivs else None)
        with use("numpy", force=True):
            family = _Families(setup) if self._class is None else setup(self._class)
        if params and not eager_memo_applies(None, *params):
            # the same tables with derivatives
            if self._class is not None:
                return set_up(family)
            family._families = [set_up(f) for f in family._families]
        return family

    def _setup_backend(self, xp, js):
        """Set up the tori with actions js on jax/torch"""
        device = device_of(*js, *self._params, _grad_param(self._pot))
        js = coerce_coords(xp, *js, device=device)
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

    @classmethod
    def from_forward(cls, aA, orbit_class=None, **kwargs):
        """
        Set up the transformation (J,theta) -> (x,v) that inverts that of an actionAngleStaeckelTriaxial instance.

        Parameters
        ----------
        aA : actionAngleStaeckelTriaxial instance
            The transformation (x,v) -> (J,theta), which supplies the potential, the focal lengths, and the rotation. All points along a torus have to be transformed in the same Staeckel potential: the instance has to be set up with delta1='fit' and delta2='fit' or with from_inverse, or the potential has to be of Staeckel form with the focal lengths of the instance. Otherwise, the approximation is that at each point itself, such that there are no tori to invert.
        orbit_class : str, optional
            Class of the orbits, as for the set-up of an instance. Required for delta1='fit' and delta2='fit', because the focal lengths are fitted for each orbit class.
        **kwargs
            Other keywords of actionAngleStaeckelTriaxialInverse. If the instance has a family of tori (from delta1='fit' and delta2='fit' or from the inverse of from_inverse), this family is used, and only maxiter=, ro=, and vo= can be given. Otherwise, these have to include the tori (jrs=, jphis=, and jzs=) or setup_interp=True.

        Returns
        -------
        actionAngleStaeckelTriaxialInverse instance
            Such that aA(x,v) returns (J,theta) for its (x,v) at (J,theta).

        Notes
        -----
        - For delta1='fit' and delta2='fit', points that the instance transforms with constant focal lengths, because they are not on a torus of the fit, are not on the tori of the inverse (there is a warning for these points in the forward transformation). A point close to a boundary between classes can also be on a torus of another class.
        - 2026-12-30 - Written - Bovy (UofT)
        """
        if not isinstance(aA, actionAngleStaeckelTriaxial):
            raise TypeError(
                "from_forward requires an actionAngleStaeckelTriaxial instance"
            )
        family = aA._family if aA._fit is None else aA._fit._family
        supplied = ("pot", "delta1", "delta2", "rotation")
        if family is not None:
            supplied += ("setup_interp", "Rmin", "Rmax", "nR", "nshape")
            supplied += ("jrs", "jphis", "jzs")
        for key in supplied:
            if key in kwargs:
                raise TypeError(
                    f"{key}= cannot be given to from_forward: the forward "
                    "transformation supplies it"
                )
        setup = {"delta1": aA._delta1, "delta2": aA._delta2}
        if aA._fit is not None:
            if orbit_class not in _MOTIONS:
                raise ValueError(
                    "from_forward requires orbit_class= for an instance with "
                    f"delta1='fit' and delta2='fit': one of {', '.join(_MOTIONS)}"
                )
            family = family.complete(orbit_class)
        elif family is not None:
            if orbit_class not in (None, aA._class):
                raise ValueError(
                    "orbit_class= is not that of the family of this instance"
                )
            orbit_class = aA._class
        elif aA._model is None and not _uses_own_foci(aA):
            raise ValueError(
                "This actionAngleStaeckelTriaxial instance uses a different Staeckel "
                "potential for each point along an orbit, such that it has no inverse; "
                "set it up with delta1='fit' and delta2='fit', or set up an "
                "actionAngleStaeckelTriaxialInverse instance and use "
                "actionAngleStaeckelTriaxial.from_inverse"
            )
        if family is not None:
            setup.update(setup_interp=True, _family=family)
        if aA._roSet:
            kwargs.setdefault("ro", aA._ro)
        if aA._voSet:
            kwargs.setdefault("vo", aA._vo)
        return cls(
            pot=aA._pot,
            rotation=aA._rotation,
            orbit_class=orbit_class,
            **setup,
            **kwargs,
        )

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
        jr, jphi, jz, angler, anglephi, anglez = _lists_to_arrays(
            jr, jphi, jz, angler, anglephi, anglez
        )
        if self._interp:
            return self._xvFreqs_family(jr, jphi, jz, angler, anglephi, anglez)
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

    def _xvFreqs_family(self, *args):
        """_xvFreqs for a family of tori"""
        if get_namespace(*args) is not numpy:
            return self._xvFreqs_family_backend(args[:3], args[3:])
        scalar = all(numpy.ndim(j) == 0 for j in args[:3])
        args = numpy.broadcast_arrays(
            *(numpy.atleast_1d(numpy.asarray(a, dtype="float64")) for a in args)
        )
        shape = args[0].shape
        args = numpy.array([a.ravel() for a in args])
        out = self._family(args[:3], args[3:], self._maxiter)
        out[:6] = self._rotate_back(out[:6])
        if scalar:
            return (*(o.reshape(shape) for o in out[:6]), *out[6:, 0])
        return tuple(o.reshape(shape) for o in out)

    def _family_tori(self, js, ref):
        """The families on jax/torch, their tori with actions js [n,3], and an error if
        one of these does not exist"""
        family = _bk_family.families(
            self, self._family, ref, (self._maxiter, numpy.array(_STARTS), _OUTTOL)
        )
        tori = family.tori(js)
        j, fine = family.missing(js, tori[1])
        if j is not None:
            raise ValueError(self._family.no_torus(j) if fine else _SIGNERROR)
        return family, tori

    def _xvFreqs_family_backend(self, js, angles):
        """_xvFreqs_family on jax/torch"""
        scalar = all(numpy.ndim(j) == 0 for j in js)
        ins = [a for a in (*js, *angles) if is_backend_array(a)]
        xp = get_namespace(*js, *angles)
        args = at_least_float64(*coerce_coords(xp, *js, *angles))
        js = xp.broadcast_arrays(*args[:3])
        # each torus once, with the number of that of each point
        which = numpy.arange(int(numpy.prod(js[0].shape))).reshape(tuple(js[0].shape))
        js = xp.stack([xp.reshape(j, (-1,)) for j in js], axis=1)
        if eager_memo_applies(None, js):
            _, first, back = numpy.unique(
                as_numpy(js), axis=0, return_index=True, return_inverse=True
            )
            js, which = xp.take(js, like(js, first), axis=0), back.reshape(which.shape)
        theta = xp.broadcast_arrays(*args[3:])
        shape = numpy.broadcast_shapes(which.shape, tuple(theta[0].shape))
        which = numpy.broadcast_to(which, shape).flatten()
        theta = xp.stack(
            [xp.reshape(xp.broadcast_to(a, shape), (-1,)) for a in theta], axis=1
        )
        family, tori = self._family_tori(js, js)
        out = family(js, which, theta, tori)
        found = out[:, 9] != 0.0
        if concretely_true(~xp.all(found)):
            _warn_unconverged(int(xp.sum(~found)), len(found))
        xv = [xp.where(found, out[:, k], numpy.nan) for k in range(6)]
        out = (
            *(xp.reshape(a, shape or (1,)) for a in self._rotate_back(xv)),
            *(
                out[0, k] if scalar else xp.reshape(out[:, k], shape)
                for k in range(6, 9)
            ),
        )
        return tuple(match_input_dtype(a, *ins) for a in out)

    def _Freqs_family(self, *js):
        xp = get_namespace(*js)
        if xp is not numpy:
            ins = [j for j in js if is_backend_array(j)]
            js = xp.broadcast_arrays(*at_least_float64(*coerce_coords(xp, *js)))
            shape = tuple(js[0].shape)
            js = xp.stack([xp.reshape(j, (-1,)) for j in js], axis=1)
            family, tori = self._family_tori(js, js)
            out = family.Freqs(js, tori)
            return tuple(
                match_input_dtype(xp.reshape(out[:, k], shape), *ins) for k in range(3)
            )
        j = numpy.broadcast_arrays(*js)
        out = self._family.Freqs(numpy.array([a.ravel() for a in j], dtype=float))
        return tuple(o.reshape(j[0].shape) if j[0].ndim > 0 else o[0] for o in out)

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
        jr, jphi, jz = _lists_to_arrays(jr, jphi, jz)
        if self._interp:
            return self._Freqs_family(jr, jphi, jz)
        tori = self._on_backend(jr, jphi, jz)
        if tori is not None:
            return tori.Freqs((jr, jphi, jz))
        j = numpy.broadcast_arrays(jr, jphi, jz)
        out = numpy.array(
            [self._torus(numpy.array(t)).Omega for t in zip(*(a.ravel() for a in j))]
        ).T
        return tuple(o.reshape(j[0].shape) if j[0].ndim > 0 else o[0] for o in out)


def _lists_to_arrays(*args):
    return tuple(numpy.array(a) if isinstance(a, (list, tuple)) else a for a in args)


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
                pot=aA._pot,
                **{
                    name: d**0.5 if is_backend_array(d) else numpy.sqrt(d)
                    for name, d in (("delta1", self.d1), ("delta2", self.Dy))
                },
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
        self._add_reference_partials()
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
            g = co[[0, 1, 2, 4, 5, 6]]
            g[:, 0] = 0.0
            G = g / (1j * numpy.maximum(n, 1))
            self._int.append(
                _Periodic(coeffs(on_grid(G), on_grid(g), on_grid(1j * n * g)))
            )
            self._intzero.append(self._int[k](self._zero(k)))
            P = co[3:4]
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

    def _add_reference_partials(self):
        """Add dp_k/dI dy_k/dpsi with the change of the Staeckel potential from torus to
        torus to the series: only with this are the angles those of a canonical
        transformation, and the frequencies the derivatives of the energy of the tori"""
        model, col = copy.copy(self._model), lambda x: numpy.array([[x]])
        model._set_reference(*map(col, (model._u0, model._p0, model._q0)))
        nearby = _nearby_models(model)
        partials = lambda k, t: _F_partials(k, t[None], nearby)[:, 0]
        limits = []
        for k, motion in enumerate(self._motions):
            c, a = self._ca[k]
            lo, hi = {
                "plane": (0.0, a),
                "mirror": (_HALFPI - a, _HALFPI),
                "radial": (c - a, c + a),
                "rotation": (0.0, _HALFPI),
            }[motion]
            limits.append(
                (
                    *(numpy.atleast_1d(self._tau(k, y)[0]) for y in (lo, hi)),
                    numpy.array([motion in ("mirror", "radial")]),
                    numpy.array([motion in ("plane", "radial")]),
                )
            )

        def slope(k, t):
            E, I2, _ = self._I
            return (
                E * (2.0 * t - self.Dx - self.Dy)
                + I2
                - model._F([k], [t[None]])[0][1][0]
            )

        dref = _reference_partials(
            limits, (self.Dx, self.Dy), self._long_axis, slope, partials
        )[0]
        for k, co in enumerate(self._series):
            N = 2 * co.shape[1]
            psi = 2.0 * numpy.pi * (numpy.arange(N) + 0.5) / N
            y = self._coord(k, psi)
            t = self._tau(k, y)[0]
            cos = 1.0 if self._motions[k] == "rotation" else numpy.fabs(numpy.cos(psi))
            P = numpy.sqrt(self._p2(k, y)) / cos
            change = -self._ca[k][1] / P * self._w(k, t) * (dref.T @ partials(k, t))
            n = numpy.arange(co.shape[1])
            change = numpy.fft.rfft(change, axis=1)[:, :-1] / N
            change = change * numpy.exp(-1j * n * numpy.pi / N)
            self._series[k] = numpy.vstack((co, co[:3] + change))
            self._dJdI[k] += self._sign[k] * change[:, 0].real
        self._dIdJ = numpy.linalg.inv(self._dJdI)
        self.Omega = self._dIdJ[0]
        return None

    def _zero(self, k):
        """The phase of y_k at which its contribution to the angles vanishes"""
        return -_HALFPI if self._motions[k] == "radial" else 0.0

    def _integral(self, k, psi):
        """int dpsi dp_k/dI dy_k/dpsi from _zero to psi, in the fixed Staeckel potential
        of the torus and along the tori, each with its own"""
        return (
            self._series[k][[0, 1, 2, 4, 5, 6], :1].real * (psi - self._zero(k))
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
            return psi, self._dIdJ.T @ total[3:] - theta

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
                slope = [
                    self._series[k][m, 0].real + self._int[k].component(l, psi[k])[1]
                    for m, l in ((2, 2), (4, 3), (5, 4), (6, 5))
                ]
                matrix.append(
                    self._sign[k]
                    * mean[k]
                    * self._dIdJ.T
                    @ (numpy.array(slope[1:]) / slope[0])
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

    def __init__(
        self,
        aA,
        orbit_class,
        Rmin,
        Rmax,
        nR,
        nshape,
        fit=False,
        ref=None,
        forward=False,
    ):
        self._motions = _MOTIONS[orbit_class]
        self._inner = orbit_class == "inner long-axis tube"
        self.Dx, self.Dy, self.d1 = _foci(aA)
        self._torus = _Torus(aA, orbit_class, numpy.ones(3))
        self._foci_rule = None
        self._lo = numpy.array([2.0 * numpy.log(Rmin), 0.0, 0.0])
        self._hi = numpy.array([2.0 * numpy.log(Rmax), 1.0, 1.0])
        self._height = None
        if self._motions[2] == "plane":
            self._height = self._height_scale(aA, Rmin * Rmax, ref)
        if fit:
            self._foci_rule = _FociFit(self, aA._pot)
        self._n = (nR, nshape, nshape)
        self._nenergy = (nR, min(nshape, _NENERGY), min(nshape, _NENERGY))
        self._outline, self._exists = None, True
        if ref is not None:
            # (the rest is set up on the backend)
            return None
        x = self._grid(self._n)
        missing = self._set_tables(x)
        if fit:
            # The smallest change of the fit for which all tori exist and different tori
            # do not cross
            for frac in _FITFRACTIONS:
                if not numpy.any(missing) and not self._cross():
                    break
                self._foci_rule.blend(frac)
                missing = self._set_tables(x)
        if numpy.any(missing):
            size = numpy.exp(x[0, missing] / 2.0)
            raise RuntimeError(
                f"There is no {self._torus._class} for {numpy.sum(missing)} of the "
                f"family's {len(missing)} tori, of sizes {numpy.min(size):.3g} to "
                f"{numpy.max(size):.3g}; change the range of sizes Rmin to Rmax or the "
                "focal lengths"
                + ("" if fit else " (delta1='fit' and delta2='fit' may work)")
            )
        self._pot, self._energy = aA._pot, None
        # starting points for the labels of tori with given actions
        t = self._tori(x)
        self._nodes = (x, t["J"], t["dxdJ"])
        self._last = (None, None)
        # (for (x,v) -> (J,theta), the energy is only set up if it is necessary)
        self._complete = False
        if not forward:
            self.complete()

    def complete(self):
        """Set up the energy and check the frequencies, if this was not done yet"""
        if not self._complete:
            if self._energy is None:
                self._set_energy()
            self._check_grid()
            self._complete = True

    def _set_energy(self):
        """Set up the energy as a function of the labels"""
        nR, nshape = self._n[:2]
        # The frequencies are the derivatives of the energy, so it has to be accurate
        # between tori: add the difference between the mean of the Hamiltonian over each
        # torus and the energy of its Staeckel model. This is singular at the
        # boundaries (first-order perturbation theory), so use a low order
        z = self._grid(self._nenergy)
        self._energy = numpy.linalg.lstsq(
            self._basis(z, self._nenergy)[0],
            self._energy_differences(self._pot, z),
            rcond=1e-14,
        )[0]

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
            return b, 0.0 * b + 1.0
        return get_namespace(b).log1p(b / self._height), 1.0 / (self._height + b)

    def _set_tables(self, x):
        """Set up the polynomials of the tables from the tori with labels x, and return
        which of these do not exist"""
        tables = self._model_tables if self._foci_rule is None else self._fitted_tables
        tables, missing = tables(self._variables(x)[0])
        tables = numpy.where(missing[:, None], 0.0, tables)
        self._coeffs = numpy.linalg.lstsq(
            self._basis(x, self._n)[0], tables, rcond=1e-14
        )[0]
        return missing

    def _between(self):
        """The labels of tori at and between those of the grid"""
        return self._grid([2 * n for n in self._n])

    @staticmethod
    def _folds(t):
        """Whether two of or between the tori t have the same actions"""
        det = numpy.linalg.det(t["dJdx"].transpose((2, 0, 1)))
        return not numpy.all(det * det[0] > 0.0)

    def _cross(self, npoints=16):
        """Whether tori cross, because of focal lengths that depend on the torus: the
        actions and angles are then not unique functions of the labels and phases"""
        x = self._between()
        t = self._tori(x, integrals=True)
        n = x.shape[1]
        phi = (
            2.0 * numpy.pi * numpy.random.RandomState(2).uniform(size=(3, n * npoints))
        )
        matrix = self._angles(t, phi, numpy.repeat(numpy.arange(n), npoints))[1]
        det = numpy.linalg.det(matrix.transpose((2, 0, 1)))
        return self._folds(t) or numpy.mean(det <= 0.0) > _MAXCROSS

    # the focal lengths

    def _variables(self, x):
        """(ln m, the two shapes, d1, Dy) of the tori with labels x, for the squares d1
        and Dy of the focal lengths, and the derivatives of these with respect to the
        labels (of the logarithms of d1 and Dy), which is None for fixed ones"""
        xp = get_namespace(x)
        if self._foci_rule is None:
            one = xp.ones_like(x[0])
            d1, Dy = self.d1 * one, self.Dy * one
            return xp.stack([x[0] - xp.log(d1), x[1], x[2], d1, Dy]), None
        logs, dlogs = self._foci_rule(x)
        one = xp.ones_like(x[0])
        rows = [[one * (i == j) for j in range(3)] for i in range(3)]
        rows[0] = [a - b for a, b in zip(rows[0], dlogs[0])]
        chain = xp.stack([xp.stack(list(row)) for row in (*rows, *dlogs)])
        foci = xp.exp(logs)
        return xp.stack([x[0] - logs[0], x[1], x[2], foci[0], foci[1]]), chain

    # the tables: ln G_k at Chebyshev nodes in tau and the energy of the model

    def _fitted_tables(self, v):
        """_model_tables, without tori for focal lengths from a fit that are extreme
        compared to the size or each other"""
        with numpy.errstate(divide="ignore", invalid="ignore"):
            size = numpy.fabs([v[0], numpy.log(v[3] / v[4])])
        extreme = ~(numpy.max(size, axis=0) < 9.0) | ~numpy.all(
            numpy.isfinite(v), axis=0
        )
        v = numpy.where(extreme, numpy.array([0.0, 0.5, 0.5, 1.0, 1.0])[:, None], v)
        tables, missing = self._model_tables(v)
        return tables, missing | extreme

    def _model_tables(self, v):
        """The energy and the coefficients of ln G_k of the tori of the Staeckel
        models with _variables v, and which tori do not exist"""
        xp = get_namespace(v)
        d1, Dy = v[3], v[4]
        Dx = d1 + Dy
        r = self._turning_points(v)
        tau = [[(0.0, Dy, Dx)[focus] + offset for focus, offset in rk] for rk in r]
        # the limits of (u,p,q)
        zero, one = xp.zeros_like(d1), xp.ones_like(d1)
        u, p, q = (
            [f(xp.sqrt(xp.clip((t - t0) / width, 0.0, top))) for t in tk]
            for f, tk, t0, width, top in zip(
                (xp.arcsinh, xp.arcsin, xp.arcsin),
                tau,
                (Dx, Dy, 0.0),
                (d1, d1, Dy),
                (None, 1.0, 1.0),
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
        d1, Dy, Dx = d1[:, None], Dy[:, None], Dx[:, None]
        model._delta1, model._delta2 = xp.sqrt(d1), xp.sqrt(Dy)
        limits = [xp.stack(list(lims)) for lims in limits]
        long_axis = "long-axis" in self._torus._class
        reference = _reference(
            *limits, long_axis if xp is numpy else one > 1.5 - long_axis
        )
        model._set_reference(*((r0 * one)[:, None] for r0 in reference))
        F = lambda k, t: model._F((k,), (t,), deriv=False)[0][0]
        # (E,I2,I3) from that the momenta vanish at the turning points
        t = xp.stack([tj for tk in tau for tj in tk], axis=1)
        rows = xp.stack([(t - Dx) * (t - Dy), t - Dy, xp.ones_like(t)], axis=-1)
        rhs = [F(k, xp.stack(tau[k], axis=1)) for k in range(3) if len(tau[k]) > 0]
        E, I2, I3 = (
            _solve(
                rows, xp.concat(rhs, axis=1) if xp is not numpy else numpy.hstack(rhs)
            )
        ).T[:, :, None]
        nodes = numpy.cos(numpy.pi * (numpy.arange(_NTAU) + 0.5) / _NTAU)
        vander = chebyshev.chebvander(nodes, _NTAU - 1)
        nodes = nodes if xp is numpy else like(t, nodes)
        out, missing = [E], xp.any(t != t, axis=1)
        for k in range(3):
            scale = self._scale(k, v)[0][:, None] * 0.5 * (1.0 + nodes)
            tk = [Dx + scale, Dy + scale, scale][k]
            if k == 1 and self._motions[1] == "mirror":
                tk = Dx - scale
            diff = tk[:, :, None] - t[:, None, :]
            # (a node at a turning point)
            close = xp.any(xp.abs(diff) < 1e-9 * Dx[:, :, None], axis=2)
            tk = tk + 1e-8 * Dx * close
            diff = tk[:, :, None] - t[:, None, :]
            G = (F(k, tk) - E * (tk - Dx) * (tk - Dy) - I2 * (tk - Dy) - I3) / xp.prod(
                diff, axis=2
            )
            missing = missing | ~xp.all(G > 0.0, axis=1)
            logG = xp.log(xp.where(G > 0.0, G, 1.0))
            out.append(
                numpy.linalg.solve(vander, logG.T).T
                if xp is numpy
                else logG @ like(t, numpy.linalg.inv(vander).T)
            )
        return (numpy.concatenate if xp is numpy else xp.concat)(out, axis=1), missing

    def _basis(self, x, n):
        """The polynomials of n orders in the labels of which the tables are sums, and
        their derivatives with respect to the labels"""
        xp = get_namespace(x)
        outer = lambda a, b: xp.reshape(a[:, :, None] * b[:, None, :], (len(a), -1))
        polys = lambda z, n: (g.T for g in _chebyshev(z, n))
        lo, hi = self._lo, self._hi
        width = hi[0] - lo[0]
        size, dsize = polys((2.0 * x[0] - lo[0] - hi[0]) / width, n[0])
        dsize = dsize * (2.0 / width)
        if not self._inner:
            a, da = polys((2.0 * x[1] - lo[1] - hi[1]) / (hi[1] - lo[1]), n[1])
            y, dy = self._stretch(x[2])
            h = self._height
            ends = [
                v[2]
                if h is None
                else (xp if is_backend_array(h) else numpy).log1p(v[2] / h)
                for v in (lo, hi)
            ]
            b, db = polys(
                (2.0 * y - ends[0] - ends[1]) / (ends[1] - ends[0]),
                n[2],
            )
            db = db * (2.0 / (ends[1] - ends[0]) * dy)[:, None]
            shapes = outer(a, b)
            return outer(size, shapes), xp.stack(
                [
                    outer(dsize, shapes),
                    outer(size, outer(da * (2.0 / (hi[1] - lo[1])), b)),
                    outer(size, outer(a, db)),
                ]
            )
        _, a, b = x
        f, df = polys(2.0 * (1.0 - a) * b**2.0 - 1.0, n[1])
        g, dg = polys(2.0 * (1.0 - a) * (1.0 - b) ** 2.0 - 1.0, n[1])
        i, j = _triangle(n[1])
        i, j = i.tolist(), j.tolist()
        fdg, gdf = f[:, i] * dg[:, j], g[:, j] * df[:, i]
        da = -2.0 * ((b**2.0)[:, None] * gdf + ((1.0 - b) ** 2.0)[:, None] * fdg)
        db = 4.0 * (1.0 - a)[:, None] * (b[:, None] * gdf - (1.0 - b)[:, None] * fdg)
        fg = f[:, i] * g[:, j]
        return outer(size, fg), xp.stack(
            [outer(dsize, fg), outer(size, da), outer(size, db)]
        )

    # the geometry of the tori

    def _turning_points(self, v):
        """The turning points in lambda, mu, and nu as (index of a focus, difference
        with that focus), for foci (0,Dy,Dx), with that at the boundary at which a
        turning point is at a focus, for accuracy close to this boundary"""
        xp = get_namespace(v)
        logm, a, b, d1, Dy = v
        X = d1 * xp.exp(logm)
        lam, mu, nu = [(2, X)], [], []
        if self._motions[0] == "radial":
            e = xp.sqrt(a)
            lam = [(2, X * (1.0 - a) / (1.0 + e)), (2, X * (1.0 + e))]
        if self._motions[1] == "plane":
            mu = [(2, -d1 * (1.0 - a))]
        elif self._motions[1] == "mirror":
            mu = [(1, d1 * (1.0 - b))]
        elif self._motions[1] == "radial":
            rho = xp.sqrt(1.0 - a)
            diff = xp.arctan2(xp.sqrt(a), rho)
            total = xp.arccos(rho * (1.0 - 2.0 * b))
            p1, p2 = 0.5 * (total - diff), 0.5 * (total + diff)
            mu = [
                (1, d1 * (rho * b / xp.sin(p2)) ** 2.0),
                (2, -d1 * (rho * (1.0 - b) / xp.cos(p1)) ** 2.0),
            ]
        if self._motions[2] == "plane":
            nu = [(1, -Dy * (1.0 - b))]
        return lam, mu, nu

    @staticmethod
    def _difference(p, q, d1, Dy):
        """The difference between two points (index of a focus, difference)"""
        between = {(2, 1): d1, (1, 2): -d1}
        foci = (0.0, Dy, d1 + Dy)
        return between.get((p[0], q[0]), foci[p[0]] - foci[q[0]]) + (p[1] - q[1])

    def _scale(self, k, v):
        """The range of tau of the tables, and the derivatives of its logarithm with
        respect to (ln m, the shapes)"""
        xp = get_namespace(v)
        zero, d1, Dy = xp.zeros_like(v[0]), v[3], v[4]
        deriv = [zero, zero, zero]
        if k == 0:
            deriv[0] = zero + 1.0
            radial = self._motions[0] == "radial"
            return d1 * xp.exp(v[0]) * (2.0 if radial else 1.0), xp.stack(deriv)
        label = {"plane": k, "mirror": 2}.get(self._motions[k])
        width = d1 if k == 1 else Dy
        if label is None:
            return width, xp.stack(deriv)
        deriv[label] = 1.0 / v[label]
        return width * v[label], xp.stack(deriv)

    def _tori(self, x, coeffs=None, integrals=False):
        """The tori with labels x: their actions, the derivatives of the labels with
        respect to these [torus,label,action], and the energy; and, if integrals, the
        series that _angles needs"""
        basis, dbasis = self._basis(x, self._n)
        coeffs = self._coeffs if coeffs is None else coeffs
        t = self._set_tori(
            x, *self._variables(x), basis @ coeffs, dbasis @ coeffs, integrals
        )
        t["dxdJ"] = _inverse(t["dJdx"])
        return t

    def _set_tori(self, x, v, chain, tables, dtables, integrals=False):
        """_tori from the values of _variables and of the tables and their derivatives,
        without the derivatives of the labels"""
        lam, mu, nu = self._turning_points(v)
        xp = get_namespace(x)
        zero = xp.zeros_like(x[0])
        # the branch points in increasing order
        points = [(0, zero), *nu, (1, zero), *mu, (2, zero), *lam]
        t = {
            "x": x,
            "variables": v,
            "chain": chain,
            "points": points,
            "foci": [0, 1 + len(nu), 2 + len(nu) + len(mu)],
            "table": [tables[:, 1 + k * _NTAU :][:, :_NTAU] for k in range(3)],
            "dtable": [dtables[:, :, 1 + k * _NTAU :][:, :, :_NTAU] for k in range(3)],
            "motion": [],
        }
        for k in range(3):
            # each coordinate is between two adjacent branch points
            i = 4 - 2 * k
            diff = lambda a, b: self._difference(points[a], points[b], *v[3:])
            s0 = diff(i, i - 1) / diff(i + 1, i - 1) if i > 0 else 1.0 + zero
            m1 = s0 * (diff(i + 2, i + 1) / diff(i + 2, i) if i < 4 else 1.0)
            t["motion"].append((diff(i + 1, i), s0, m1, special.ellipkm1(m1)))
        series = [self._series(k, t) for k in range(3)]
        t["J"] = xp.stack([s[0][:, 0] for s in series])
        t["dJdx"] = xp.stack([s[1][:, :, 0] for s in series])
        t["E"], t["dEdx"] = tables[:, 0], dtables[:, :, 0]
        if integrals:
            t["series"] = [s[1] for s in series]
        return t

    def _series(self, k, t):
        """The Fourier series, in the phase of y_k, of the derivatives of S with
        respect to the phase and also to the labels"""
        if get_namespace(t["x"]) is not numpy:
            return _bk_family.series(self, k, t, (_NPHASE, _NPHASEMAX))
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
        labels at fixed (u,p,q); or the absolute value of p_k, and those of sinh(u) and
        cosh(u) or sin(y_k) and cos(y_k) up to the same factor"""
        xp = get_namespace(phase)
        i, foci = 4 - 2 * k, t["variables"][3:]
        width, s0, m1, K = (v[:, None] for v in t["motion"][k])
        sn, cn, dn = _jacobi(phase, m1, K)
        den = cn**2.0 + s0 * sn**2.0
        from1, to2 = width * s0 * sn**2.0 / den, width * cn**2.0 / den
        # (the roots of these, which have derivatives where they are zero)
        roots = {i: sn * xp.sqrt(width * s0 / den), i + 1: cn * xp.sqrt(width / den)}
        points = t["points"]
        # tau - branch points, accurate close to both e1 and e2
        diff = [
            from1
            if j == i
            else -to2
            if j == i + 1
            else xp.where(
                from1 < to2,
                from1 + self._difference(points[i], points[j], *foci)[:, None],
                self._difference(points[i + 1], points[j], *foci)[:, None] - to2,
            )
            for j in range(6)
        ]
        tau, ty, tx = (diff[j] for j in t["foci"])
        # (in the order lambda, mu, nu)
        turning = [j for j in (5, 4, 3, 2, 1) if j not in t["foci"]]
        r = [diff[j] for j in turning]
        logG, dlogG = self._logG(
            k,
            t["variables"],
            t["chain"],
            (tau, tx, ty),
            t["table"][k],
            t["dtable"][k] if deriv else None,
        )
        if not deriv:
            root = lambda j: roots[j] if j in roots else xp.sqrt(xp.abs(diff[j]))
            p = root(turning[0]) * root(turning[1]) * root(turning[2])
            p = p * xp.sqrt(2.0 * xp.exp(logG) / xp.abs(tau if k < 2 else tx))
            # (indices of (tau,ty,tx) in foci)
            sin, cos = ((2, 1), (1, 2), (0, 1))[k]
            return p, root(t["foci"][sin]), root(t["foci"][cos])
        QG = xp.abs(r[0] * r[1] * r[2]) * xp.exp(logG)
        dtau = 2.0 * width * s0 * sn * cn * dn / den**2.0 * K
        f = xp.sqrt(QG / (2.0 * xp.abs(tau * tx * ty))) * dtau
        dlogs = sum(dq / q for q, dq in self._factors(k, t, r, tx, ty))
        if t["chain"] is not None:
            inertia = self._dlog_inertia(k, t["variables"], tau, tx, ty)
            dlogs = xp.stack([*dlogs[:3], *(dlogs[3:] - inertia)])
        dlogG = dlogG + _chain_rule(t["chain"], dlogs)
        return xp.stack([f, *(0.5 * f * dlogG)])

    def _factors(self, k, t, r, tx, ty):
        """Factors of Q that are smooth functions of the labels, as (factor, its
        derivatives with respect to _variables at fixed (u,p,q)), from tau - r_i in the
        order (lambda,mu,nu)"""
        xp = get_namespace(tx)
        logm, a, b, d1, Dy = (v[:, None] for v in t["variables"])
        zero = xp.zeros_like(tx)
        X = d1 * xp.exp(logm) + zero
        r = list(r)
        out = []

        def add(deriv, *diffs, nu=False):
            """Add the product of tau-r_i in diffs, with derivatives with respect to
            the first three variables"""
            q = diffs[0] if len(diffs) == 1 else diffs[0] * diffs[1]
            if t["chain"] is not None:
                # of tau-r_i with respect to ln d1 and ln Dy
                if k < 2:
                    dfoci = lambda d: (ty, d - ty) if nu else (d, zero)
                else:
                    dfoci = lambda d: (zero, d) if nu else (d - ty, ty)
                terms = [dfoci(d) for d in diffs]
                if len(diffs) == 2:
                    terms = [
                        [diffs[1] * c for c in terms[0]],
                        [diffs[0] * c for c in terms[1]],
                    ]
                deriv = (*deriv, *(sum(c) for c in zip(*terms)))
            out.append((q, xp.stack(deriv)))

        if self._motions[0] == "radial":
            # (tau-r_1) (tau-r_2) = (tau-Dx-X)^2 - a X^2
            deriv = (-2.0 * X * (tx - X + a * X), -(X**2.0), zero)
            add(deriv, r.pop(0), r.pop(0))
        else:
            add((-X, zero, zero), r.pop(0))
        if self._motions[1] == "plane":
            add((zero, zero - d1, zero), r.pop(0))
        elif self._motions[1] == "mirror":
            add((zero, zero, zero + d1), r.pop(0))
        elif self._motions[1] == "radial":
            # d1^2 [s^2 - s (1 + pi - kappa) + pi], s = (tau-Dy)/d1, pi = (1-a) b^2 and
            # kappa = (1-a) (1-b)^2
            s = ty / d1
            deriv = (
                zero,
                -(d1**2.0) * ((1.0 - s) * b**2.0 + s * (1.0 - b) ** 2.0),
                2.0 * d1**2.0 * (1.0 - a) * (b - s),
            )
            add(deriv, r.pop(0), r.pop(0))
        if self._motions[2] == "plane":
            add((zero, zero, zero - Dy), r.pop(0), nu=True)
        return out

    @staticmethod
    def _dlog_inertia(k, v, tau, tx, ty):
        """The derivatives of ln(1/w_k) with respect to ln d1 and ln Dy at fixed
        (u,p,q)"""
        xp = get_namespace(tau)
        d1, Dy = (f[:, None] for f in v[3:])
        if k < 2:
            return xp.stack([ty / tau, Dy / tau])
        return xp.stack([-d1 / tx, ty / tx])

    def _logG(self, k, v, chain, taus, table, dtable=None):
        """ln G_k and, if dtable is given, its derivatives with respect to the labels
        at fixed (u,p,q), at taus = (tau,tau-Dx,tau-Dy)"""
        tau, tx, ty = taus
        xp = get_namespace(tau)
        scale, dscale = self._scale(k, v)
        zero = xp.zeros_like(scale)
        dscale = _chain_rule(chain, xp.stack([*dscale, zero, zero]))
        mirror = k == 1 and self._motions[1] == "mirror"
        s = (tx if k == 0 else -tx if mirror else ty if k == 1 else tau) / scale[
            :, None
        ]
        # (constant beyond the range of the tables, which only occurs in _momenta2)
        inside = s <= 1.0
        poly, dpoly = _chebyshev(2.0 * xp.where(inside, s, 1.0) - 1.0, _NTAU)
        logG = xp.einsum("tpn,pt->pn", poly, table)
        if dtable is None:
            return logG, None
        slope = 2.0 * s * inside * xp.einsum("tpn,pt->pn", dpoly, table)
        return logG, xp.einsum("tpn,lpt->lpn", poly, dtable) - (
            slope * dscale[:, :, None]
        )

    # the transformation

    def _angles(self, t, phi, which=None):
        """The angles at the phases phi of the coordinates and their derivatives
        [angle,phase], for tori t, or t[which] for each point"""
        xp = get_namespace(phi)
        dSdx, matrix = 0.0, []
        for k, motion in enumerate(self._motions):
            series = t["series"][k]
            series = series if which is None else _take(series, which, 1)
            n = xp.arange(1, series.shape[2], dtype=phi.dtype, device=device_of(phi))
            n = n * (1.0 if motion == "radial" else 2.0)
            nphi = phi[k][:, None] * n
            dSdx = dSdx + (
                series[:, :, 0] * phi[k]
                + xp.einsum("lpn,pn->lp", series[:, :, 1:] / n, xp.sin(nphi))
            )
            matrix.append(
                series[:, :, 0]
                + xp.einsum("lpn,pn->lp", series[:, :, 1:], xp.cos(nphi))
            )
        matrix = xp.stack(matrix, axis=1)
        if t["chain"] is not None:
            shift, dshift = self._foci_shift(
                t if which is None else _take_tori(t, which), phi
            )
            dSdx = dSdx + shift
            matrix = matrix + dshift
        dxdJ = t["dxdJ"] if which is None else _take(t["dxdJ"], which)
        return xp.einsum("plj,lp->jp", dxdJ, dSdx), xp.einsum(
            "plj,lkp->jkp", dxdJ, matrix
        )

    def _foci_shift(self, t, phi):
        """The derivatives of S with respect to the labels at fixed (x,y,z) less those
        at fixed (u,p,q), for focal lengths that depend on the labels, and their
        derivatives with respect to the phases [label,phase]"""
        shift = lambda phi, t=t: _foci_shift(
            *self._coordinates(t, phi), t["variables"][3:], t["chain"][3:]
        )
        if get_namespace(phi) is not numpy:
            return _bk_family.foci_shift(shift, t, phi)
        eps = 1e-4
        dshift = []
        for k in range(3):
            step = eps * numpy.eye(3)[k][:, None]
            # (fourth order)
            dshift.append(
                (
                    8.0 * (shift(phi + step) - shift(phi - step))
                    - shift(phi + 2.0 * step)
                    + shift(phi - 2.0 * step)
                )
                / (12.0 * eps)
            )
        return shift(phi), numpy.array(dshift).transpose((1, 0, 2))

    def _coordinates(self, t, phi):
        """(u,p,q) and their momenta at the phases phi for tori t"""
        xp = get_namespace(phi[0])
        ys, ps = [], []
        for k, motion in enumerate(self._motions):
            # the phase of the elliptic motion, in a half or a quarter of the period
            v = phi[k] % (2.0 * numpy.pi)
            back = xp.where(v < numpy.pi, 1.0, -1.0)
            v = xp.where(v < numpy.pi, v, 2.0 * numpy.pi - v)
            if motion == "radial":
                phase = v / numpy.pi
            else:
                forth = xp.where(v < _HALFPI, 1.0, -1.0)
                phase = xp.where(v < _HALFPI, v, numpy.pi - v) / _HALFPI
                phase = 1.0 - phase if motion == "mirror" else phase
            p, sin, cos = (
                f[:, 0] for f in self._momentum(k, t, xp.clip(phase, 0.0, 1.0)[:, None])
            )
            y = xp.arctanh(sin / cos) if k == 0 else xp.arctan2(sin, cos)
            if motion == "radial":
                p = back * p
            elif motion == "plane":
                y, p = back * y, forth * p
            elif motion == "mirror":
                y, p = _HALFPI - back * (_HALFPI - y), -forth * p
            else:
                y = back * xp.where(forth > 0.0, y, numpy.pi - y)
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
        phi, bad = theta.copy(), numpy.ones(theta.shape[1], dtype=bool)
        # The first of the starting points that works, with few iterations at first:
        # most points need fewer, and this is much faster for a point that gets stuck
        for niter in sorted({min(_NTRY, maxiter), maxiter}):
            for start in _STARTS:
                todo = numpy.flatnonzero(bad)
                if len(todo) == 0:
                    break
                phi[:, todo], bad[todo] = self._phases(
                    t,
                    which[todo],
                    theta[:, todo],
                    theta[:, todo] + numpy.array(start)[:, None],
                    niter,
                )
        sub = _take_tori(t, which)
        xv = _phase_space(*self._coordinates(sub, phi), *sub["variables"][3:])
        xv = _mask_unconverged(xv, bad)
        # the other sense of rotation: (y,vy) -> -(y,vy) for short-axis tubes and
        # (z,vz) -> -(z,vz) for long-axis tubes
        xv[[2, 5]] *= sign[1]
        xv[[3, 4]] *= sign[2]
        return numpy.vstack((xv, self._frequencies(t)[:, which] * sign))

    def _frequencies(self, t, energy=None):
        """The derivatives of the energy with respect to the actions"""
        if energy is None:
            if self._energy is None:
                self._set_energy()
            energy = self._energy
        dEdx = t["dEdx"] + self._basis(t["x"], self._nenergy)[1] @ energy
        return get_namespace(dEdx).einsum("plj,lp->jp", t["dxdJ"], dEdx)

    def Freqs(self, js):
        """The derivatives of the energy with respect to the actions"""
        t, which = self._tori_actions(js)
        return self._frequencies(t)[:, which] * numpy.sign(js)

    # the tori with given actions

    @staticmethod
    def no_torus(j):
        j = numpy.fabs(j)
        return (
            f"Actions (|jr|,|jphi|,|jz|) = ({j[0]:g},{j[1]:g},{j[2]:g}) are outside "
            "the range of the family of tori"
        )

    def allowed(self, js):
        """Whether the actions js have the signs that those of this class can have"""
        sign = numpy.array([[m == "rotation"] for m in self._motions])
        return numpy.all((js > 0.0) | ((js < 0.0) & sign), axis=0)

    def _check_actions(self, js):
        if not numpy.all(self.allowed(js)):
            raise ValueError(_SIGNERROR)

    def _labels(self, js):
        """The labels of the tori with (positive) actions js"""
        x, bad = self._find_labels(js)
        if numpy.any(bad):
            j = js[:, numpy.argmax(bad)]
            raise ValueError(self.no_torus(j))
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

    def invert(self, y, p, signs, limits, nout=9, search=True):
        """The first nout of (J,Omega,theta), NaN if there is no torus of the family, at coordinates
        (u,p,q) and momenta y and p for a point reflected to x,y,z >= 0 by signs, from
        the limits of (u,p,q) in a similar potential; without search, only for tori that
        are found directly from these limits"""
        # the tori: p_k^2(y_k;x) = p_k^2
        point = numpy.array([y, p])
        if self._foci_rule is not None:
            foci = (self.d1, self.Dy)
            point = numpy.array([_position(y, *foci), _velocity(y, p, *foci)])
        x, bad = self._find_torus(point, limits, search)
        t = self._tori(x, integrals=nout > 3)
        y, p = self._point(point, t["variables"][3:])
        # the coordinates and momenta for the positive sense of rotation
        signs = signs.copy()
        rotates = self._motions.index("rotation") if "rotation" in self._motions else 0
        pair = signs[1] * signs[0 if rotates == 1 else 2]
        rotation = numpy.where(pair * p[rotates] < 0.0, -1.0, 1.0)
        sign = numpy.ones_like(x)
        if rotates > 0:
            sign[rotates] = rotation
            signs[rotates] *= rotation
        out = [t["J"] * sign]
        if nout > 3:
            out.append(self._frequencies(t) * sign)
        if nout > 6:
            phi = self._phases_at(t, y, p, signs)
            out.append((self._angles(t, phi)[0] * sign) % (2.0 * numpy.pi))
        out = numpy.vstack(out)
        out[:, bad] = numpy.nan
        return out

    def _phases_at(self, t, y, p, signs):
        """The phases of the tori t at coordinates y with momenta p, for points that
        are reflected by signs"""
        xp, phi = get_namespace(t["x"]), []
        for k, motion in enumerate(self._motions):
            width, s0, m1, K = t["motion"][k]
            tau, tx, ty = _tau(k, y[k], *t["variables"][3:])
            from1, to2 = (
                xp.minimum(
                    xp.clip(side * ((tau, ty, tx)[focus] - offset), 0.0, None), width
                )
                for side, (focus, offset) in zip(
                    (1.0, -1.0), t["points"][4 - 2 * k : 6 - 2 * k]
                )
            )
            # the phase of the elliptic motion at tau
            sn2 = from1 / (from1 + s0 * to2)
            cn2 = s0 * to2 / (from1 + s0 * to2)
            phase = (
                xp.sqrt(sn2)
                * special.elliprf(cn2, cn2 + m1 * sn2, xp.ones_like(cn2))
                / K
            )
            # and in the whole period
            if motion == "radial":
                phi.append(numpy.pi * xp.where(p[k] < 0.0, 2.0 - phase, phase))
                continue
            # signs of the coordinate, and of the momentum or cosine
            if motion == "plane":
                back, forth = signs[k], signs[k] * p[k]
            elif motion == "mirror":
                phase, back, forth = 1.0 - phase, signs[0], -signs[0] * p[k]
            else:
                back, forth = signs[k], signs[k - 1]
            v = _HALFPI * xp.where(forth < 0.0, 2.0 - phase, phase)
            phi.append(xp.where(back < 0.0, 2.0 * numpy.pi - v, v))
        return xp.stack(phi)

    def _momenta2(self, x, y):
        """p_k^2 at y_k and the derivatives with respect to the labels [k,label]"""
        xp = get_namespace(x)
        basis, dbasis = self._basis(x, self._n)
        tables, dtables = basis @ self._coeffs, dbasis @ self._coeffs
        v, chain = self._variables(x)
        t = {"variables": v, "chain": chain}
        points = [p for rk in self._turning_points(v) for p in rk]
        p2, dp2 = [], []
        for k in range(3):
            tau, tx, ty = (f[:, None] for f in _tau(k, y[k], v[3], v[4]))
            start = 1 + k * _NTAU
            logG, dlogG = self._logG(
                k,
                v,
                chain,
                (tau, tx, ty),
                tables[:, start : start + _NTAU],
                dtables[:, :, start : start + _NTAU],
            )
            near = (tau, ty, tx)
            r = [near[focus] - offset[:, None] for focus, offset in points]
            Q, dQ = 1.0, 0.0
            for q, dq in self._factors(k, t, r, tx, ty):
                Q, dQ = Q * q, dQ * q + Q * dq
            if chain is not None:
                inertia = self._dlog_inertia(k, v, tau, tx, ty)
                dQ = xp.stack([*dQ[:3], *(dQ[3:] - Q * inertia)])
            dQ = _chain_rule(chain, dQ)
            weight = 2.0 * xp.exp(logG) / (-tau, tau, tx)[k]
            p2.append((weight * Q)[:, 0])
            dp2.append((weight * (dQ + Q * dlogG))[:, :, 0])
        return xp.stack(p2), xp.stack(dp2)

    def _point(self, point, foci):
        """The coordinates (u,p,q) and momenta of the points [2,3,n], for the focal
        lengths of each if these depend on the torus: the points are then (x,v)"""
        return point if self._foci_rule is None else _ellipsoidal(*point, *foci)

    def _misfit(self, x, point):
        """The differences between p_k^2 of the tori with labels x and those of the
        points, and the derivatives with respect to the labels [k,label]"""
        v, chain = self._variables(x)
        y, p = self._point(point, v[3:])
        p2, dp2 = self._momenta2(x, y)
        diff = p2 - p**2.0
        if chain is not None:
            # and with the coordinates of the point, by finite differences
            for f in (0, 1):
                eps = 1e-6
                foci = [v[3 + g] * (1.0 + eps * (f == g)) for g in range(2)]
                y, p = self._point(point, foci)
                change = (self._momenta2(x, y)[0] - p**2.0 - diff) / eps
                dp2 = dp2 + change[:, None] * chain[3 + f]
        return diff, dp2

    def _find_torus(self, point, limits, search=True):
        """The labels of the tori through the points, and whether there are none, with
        Newton's method from the labels that correspond to the limits and then from the
        tori of the grid that are closest"""
        x, bad = self._newton_torus(point, self._limits_labels(limits))
        nodes, todo = self._nodes[0], numpy.flatnonzero(bad & search)
        n = nodes.shape[1]
        # (a number of points at a time, to limit the memory)
        for i in range(0, len(todo), 64):
            some = todo[i : i + 64]
            diff, deriv = self._misfit(
                numpy.tile(nodes, len(some)), numpy.repeat(point[..., some], n, axis=2)
            )
            size = numpy.sum(numpy.fabs(deriv), axis=1)
            misfit = numpy.sum((diff / size) ** 2.0, axis=0).reshape((-1, n))
            starts = numpy.argsort(misfit, axis=1)[:, : 8 * _NSTART]
            # the first start that works, with a number of them at a time
            for group in numpy.split(starts, (1, _NSTART), axis=1):
                left = bad[some]
                if numpy.any(left):
                    idx, m = some[left], group.shape[1]
                    new, failed = self._newton_torus(
                        numpy.repeat(point[..., idx], m, axis=2),
                        nodes[:, group[left].ravel()],
                    )
                    failed = failed.reshape((-1, m))
                    first = numpy.argmin(failed, axis=1) + m * numpy.arange(len(idx))
                    x[:, idx], bad[idx] = new[:, first], failed.ravel()[first]
        return x, bad

    def _newton_torus(self, point, x, maxiter=50):
        """Newton's method for _find_torus from the labels x"""
        lo, hi = self._edges()
        x = numpy.clip(x, lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo))
        diff, deriv = self._misfit(x, point)
        size = numpy.sum(numpy.fabs(deriv), axis=1)
        misfit = lambda diff, i: numpy.max(numpy.fabs(diff) / size[:, i], axis=0)
        res = misfit(diff, numpy.arange(x.shape[1]))
        limit = 0.25 * (hi - lo)
        todo = numpy.flatnonzero(~(res < 1e-14))
        for _ in range(maxiter):
            if len(todo) == 0:
                break
            step = numpy.linalg.solve(
                deriv[:, :, todo].transpose((2, 0, 1)),
                diff[:, todo].T[:, :, None],
            )[:, :, 0].T
            step = numpy.clip(step, -limit, limit)
            # a third of a step that makes the difference larger; points for which no
            # step improves it have converged to round-off, or do not converge
            moved = numpy.zeros(len(todo), dtype=bool)
            left = numpy.arange(len(todo))
            for _ in range(10):
                idx = todo[left]
                new = self._inside(x[:, idx], x[:, idx] - step[:, left], lo, hi)
                dnew, derivnew = self._misfit(new, point[:, :, idx])
                resnew = misfit(dnew, idx)
                ok = resnew < res[idx]
                good = idx[ok]
                x[:, good], diff[:, good] = new[:, ok], dnew[:, ok]
                deriv[:, :, good], res[good] = derivnew[:, :, ok], resnew[ok]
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
        xp = get_namespace(u2)
        X, a, b = xp.sinh(u2) ** 2.0, xp.sin(p2) ** 2.0, xp.sin(q2) ** 2.0
        if self._motions[0] == "radial":
            X1 = xp.sinh(u1) ** 2.0
            X, a = 0.5 * (X1 + X), ((X - X1) / (X + X1)) ** 2.0
        if self._motions[1] == "mirror":
            b = xp.cos(p1) ** 2.0
        elif self._motions[1] == "radial":
            a = xp.sin(p2 - p1) ** 2.0
            b = 0.5 - 0.5 * xp.cos(p1 + p2) / xp.cos(p2 - p1)
        return xp.stack([xp.log(self.d1 * xp.clip(X, 1e-300, None)), a, b])

    # the range of the actions

    def set_outline(self):
        """Set up the outline of the family in the logarithms of the ratios of the
        actions, that of its tori at the edges of the range of the shapes, at values of
        the logarithm of the sum of the actions"""
        lo, hi = (edge[:, 0] for edge in self._edges())
        vanish = _VANISH[self._torus._class]
        # close together at the ends and in between
        t = 1.0 / (1.0 + numpy.exp(-numpy.linspace(-9.0, 9.0, _NOUTSHAPE)))
        t = numpy.sort(numpy.append(t, (numpy.arange(_NOUTSHAPE) + 0.5) / _NOUTSHAPE))
        n = len(t)
        # around the range, not quite from zero: a vanishing action is made very small
        square = numpy.ones((2, 4, n))
        square[0, 0], square[0, 2], square[0, 3] = t, t[::-1], 0.0
        square[1, 0], square[1, 1], square[1, 3] = 0.0, t, t[::-1]
        shapes = square.reshape((2, -1))
        for shape, which in zip(shapes, vanish):
            if which is not None:
                numpy.maximum(shape, t[0], out=shape)
        shapes = lo[1:, None] + (hi - lo)[1:, None] * shapes
        x = numpy.array(
            numpy.broadcast_arrays(
                numpy.linspace(lo[0], hi[0], _NOUTSIZE)[:, None], *shapes[:, None]
            )
        )
        J = self._tori(x.reshape((3, -1)))["J"].reshape(x.shape)
        size, ratios = numpy.log(numpy.sum(J, axis=0)), numpy.log(J)
        for side, which in ((3, vanish[0]), (0, vanish[1])):
            if which is not None:
                ratios[which, :, side * n : (side + 1) * n] -= 60.0
        ratios = ratios[:2] - ratios[2]
        # (for tori that are so inaccurate that their actions do not increase with their
        # size, there is no outline, and the class is always that with the torus)
        self._outline = None
        if not numpy.all(numpy.diff(size, axis=0) > 0.0):
            return None
        self._outsize = numpy.linspace(numpy.min(size), numpy.max(size), _NOUTLINE)
        self._outline = numpy.empty((_NOUTLINE, 4 * n, 2))
        for k in range(4 * n):
            curve = CubicSpline(size[:, k], ratios[:, :, k].T)
            at = numpy.clip(self._outsize, size[0, k], size[-1, k])
            self._outline[:, k] = (
                curve(at) + curve(at, 1) * ((self._outsize - at)[:, None])
            )
        return None

    def distance(self, js):
        """The distance in the logarithms of the ratios of the actions to the outline of
        the family, which is positive inside of it"""
        out = numpy.zeros(js.shape[1])
        if self._outline is None:
            return out
        point = numpy.log(js[:2] / js[2]).T
        step = self._outsize[1] - self._outsize[0]
        x = (numpy.log(numpy.sum(js, axis=0)) - self._outsize[0]) / step
        # (at the end for larger or smaller tori, which are outside of the family)
        x = numpy.clip(x, 0.0, len(self._outsize) - 1.0)
        low = numpy.minimum(x.astype(int), len(self._outsize) - 2)
        x -= low
        # (a number of points at a time, to limit the memory)
        for i in range(0, len(out), 1000):
            some = slice(i, i + 1000)
            frac = x[some, None, None]
            start = (1.0 - frac) * self._outline[low[some]]
            start += frac * self._outline[low[some] + 1] - point[some, None]
            side = numpy.roll(start, -1, axis=1) - start
            # the closest point of each side
            length = numpy.maximum(numpy.sum(side**2.0, axis=2), 1e-300)
            at = numpy.clip(-numpy.sum(start * side, axis=2) / length, 0.0, 1.0)
            dist = numpy.sum((start + at[..., None] * side) ** 2.0, axis=2)
            # inside if a line from the point crosses the outline an odd number of times
            end = start[..., 1] + side[..., 1]
            cross = (start[..., 1] > 0.0) != (end > 0.0)
            right = start[..., 0] * side[..., 1] > start[..., 1] * side[..., 0]
            odd = numpy.sum(cross & (right == (side[..., 1] > 0.0)), axis=1) % 2
            out[some] = (2.0 * odd - 1.0) * numpy.sqrt(numpy.min(dist, axis=1))
        return out

    # the energy

    def _energy_differences(self, pot, x):
        """The differences between the mean of the Hamiltonian over the angles of tori
        with labels x and the energy of their Staeckel models"""
        tori = self._tori(x, integrals=True)
        n = numpy.array(_NPHASES[self._torus._class])
        energy = [self._torus_energy(pot, tori, i, n) for i in range(x.shape[1])]
        return numpy.array(energy) - tori["E"]

    def _torus_energy(self, pot, tori, i, n):
        """The mean of the Hamiltonian over the angles of torus i, with n[k] points per
        period of phase k. The points are regular in t, with phase k equal to
        t - _CROWDING[k] sin(mt)/m, with m = 1 for radial librations and 2 otherwise"""
        # (all but the radial librations repeat after half a period by symmetry)
        size = [
            nk if motion == "radial" else nk // 2
            for nk, motion in zip(n, self._motions)
        ]
        phi = 2.0 * numpy.pi * (numpy.arange(max(size)) + 0.5) / n[:, None]
        order = numpy.array([[1.0 if m == "radial" else 2.0] for m in self._motions])
        crowding = numpy.array(_CROWDING)[:, None]
        # d(phase) / dt
        dphi = 1.0 - crowding * numpy.cos(order * phi)
        phi -= crowding * numpy.sin(order * phi) / order
        # each coordinate and its derivatives only depend on its own phase
        which = numpy.full(max(size), i)
        # (without the part for focal lengths that depend on the labels)
        fixed = dict(tori, chain=None)
        matrix = self._angles(fixed, phi, which)[1]
        y, p = self._coordinates(_take_tori(fixed, which), phi)
        grid = [g.ravel() for g in numpy.indices(size)]
        y, p = ([v[k][grid[k]] for k in range(3)] for v in (y, p))
        # matrix[k,j]: the derivative of angle j with respect to phase k
        matrix = numpy.array([matrix[:, k, grid[k]] for k in range(3)])
        dphi = numpy.array([dphi[k][grid[k]] for k in range(3)])
        foci = tori["variables"][3:, i]
        if tori["chain"] is not None:
            # (periodic on the grid, so that its derivatives follow from its Fourier
            # transform)
            shift = _foci_shift(y, p, foci, tori["chain"][3:, :, i, None])
            shift = numpy.fft.fftn(shift.reshape((3, *size)), axes=(1, 2, 3))
            for k, motion in enumerate(self._motions):
                order = numpy.fft.fftfreq(size[k], 1.0 / size[k])
                order[numpy.fabs(order) == size[k] / 2] = 0.0
                order *= 1.0 if motion == "radial" else 2.0
                order = order.reshape([-1 if m == k else 1 for m in range(3)])
                deriv = numpy.fft.ifftn(1j * order * shift, axes=(1, 2, 3)).real
                matrix[k] += tori["dxdJ"][i].T @ (deriv.reshape((3, -1)) / dphi[k])
        R, vR, vT, z, vz, phi = _phase_space(y, p, *foci)
        K = (vR**2.0 + vT**2.0 + vz**2.0) / 2.0
        # d(angles) = det(matrix) d(phases)
        weight = numpy.sum(matrix[0] * numpy.cross(*matrix[1:], axis=0), axis=0)
        weight *= numpy.prod(dphi, axis=0)
        H = K + _evaluatePotentials(pot, R, z, phi=phi)
        return numpy.sum(weight * H) / numpy.sum(weight)

    @staticmethod
    def _height_scale(aA, r2, ref=None):
        """The scale in the shape a = nu/Dy of the variation of the potential with
        height at a distance squared r2, from where its difference with that in the
        plane divided by a is half of that close to the plane"""
        Dx, Dy, d1 = _foci(aA)
        a = numpy.append(0.0, numpy.geomspace(1e-5, 1.0 - 1e-5, 200))
        if ref is not None:
            return _bk_family.height_scale(aA, r2, (Dx, Dy, d1), like(ref, a))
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
        t = self._tori(self._between())
        error, largest = 1.0, 1.0
        # (a grid with fewer than 3 tori in one direction is always too coarse)
        if min(self._n) > 2 and not self._folds(t):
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
                "nR, or decrease the range of sizes",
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


class _Families:
    """The families of all orbit classes

    The actions of different classes do not overlap in a Staeckel potential, so the class
    of a torus follows from its actions. In other potentials, this is also the case except
    very close to a boundary, because each torus has its own Staeckel model. Each family
    has the outline of the range of its actions, which gives the class except close to it;
    there, it is that of the family that has a torus with these actions."""

    def __init__(self, setup):
        self._families, missing = [], []
        for orbit_class in _MOTIONS:
            try:
                family = setup(orbit_class)
            except RuntimeError as err:
                missing.append((orbit_class, err))
            else:
                if family._outline is None and not is_backend_array(family._coeffs):
                    family.set_outline()
                self._families.append(family)
        if len(self._families) == 0:
            raise missing[0][1]
        for orbit_class, err in missing:
            warnings.warn(
                f"The family of the {orbit_class} class could not be set up, so there "
                f"are no tori of this class: {err}",
                galpyWarning,
            )

    @staticmethod
    def no_torus(j):
        return (
            f"There is no torus with actions (jr,jphi,jz) = ({j[0]:g},{j[1]:g},{j[2]:g}) "
            "in the families of any of the orbit classes"
        )

    def _which(self, js):
        """The index of the family that has the torus with each of the actions js"""
        if numpy.any(js == 0.0) or numpy.any(numpy.sum(js < 0.0, axis=0) > 1):
            raise ValueError(_SIGNERROR)
        unique, back = numpy.unique(js, axis=1, return_inverse=True)
        dist = numpy.full((len(self._families), unique.shape[1]), -numpy.inf)
        size = numpy.fabs(unique)
        for d, family in zip(dist, self._families):
            ok = family.allowed(unique)
            d[ok] = family.distance(size[:, ok])
        if numpy.any(numpy.all(dist == -numpy.inf, axis=0)):
            raise ValueError(_SIGNERROR)
        order = numpy.argsort(-dist, axis=0)
        sort = numpy.take_along_axis(dist, order, axis=0)
        which = numpy.where(sort[0] > _OUTTOL, order[0], -1)
        if len(self._families) > 1:
            which[sort[1] > -_OUTTOL] = -1
        # close to an outline: the first family that has the torus
        for best in order:
            for k, family in enumerate(self._families):
                todo = numpy.flatnonzero(
                    (which < 0) & (best == k) & (dist[k] > -_OUTTOL)
                )
                if len(todo) > 0:
                    bad = family._find_labels(size[:, todo])[1]
                    which[todo[~bad]] = k
        if numpy.any(which < 0):
            j = unique[:, numpy.argmax(which < 0)]
            raise ValueError(self.no_torus(j))
        return which[back.ravel()]

    def _combine(self, nout, which, evaluate):
        """The output of evaluate(family,points) for the points of each family"""
        out = numpy.empty((nout, len(which)))
        for k, family in enumerate(self._families):
            idx = numpy.flatnonzero(which == k)
            if len(idx) > 0:
                out[:, idx] = evaluate(family, idx)
        return out

    def __call__(self, js, theta, maxiter):
        """(R,vR,vT,z,vz,phi,Omegar,Omegaphi,Omegaz)"""
        return self._combine(
            9, self._which(js), lambda f, idx: f(js[:, idx], theta[:, idx], maxiter)
        )

    def Freqs(self, js):
        """The derivatives of the energy with respect to the actions"""
        return self._combine(3, self._which(js), lambda f, idx: f.Freqs(js[:, idx]))

    def invert(self, y, p, signs, limits, nout=9):
        """_Family.invert, first for the family of the class with the limits, and then
        for the others if this has no torus through a point"""
        out = numpy.full((nout, len(y[0])), numpy.nan)
        y, p = numpy.array(y), numpy.array(p)
        likely = [_likely(f._motions, limits) for f in self._families]
        for first in (True, False):
            for family, this in zip(self._families, likely):
                idx = numpy.flatnonzero(numpy.isnan(out[0]) & (this == first))
                if len(idx) > 0:
                    out[:, idx] = family.invert(
                        y[:, idx],
                        p[:, idx],
                        signs[:, idx],
                        [[lim[idx] for lim in lims] for lims in limits],
                        nout,
                    )
        return out


def _likely(motions, limits):
    """Whether points with these limits of (u,p,q) are of the class with the motions"""
    return ((limits[0][0] > 0.0) == (motions[0] == "radial")) & (
        (limits[2][1] >= _HALFPI) == (motions[2] == "rotation")
    )


class _FamiliesOnDemand:
    """The families of all orbit classes for (x,v) -> (J,theta), each set up when it is
    first necessary. The output does not depend on which families are already set up"""

    def __init__(self, setup, set_up=None):
        # (set_up gives a family derivatives with respect to the parameters of the
        # potential, on jax/torch)
        self._setup, self._families = setup, {}
        self._set_up = set_up

    def _get(self, orbit_class):
        """The family of a class, or the error if the potential does not have it"""
        if orbit_class not in self._families:
            try:
                with use("numpy", force=True):
                    self._families[orbit_class] = self._setup(orbit_class)
            except RuntimeError as err:
                self._families[orbit_class] = err
        return self._families[orbit_class]

    def backend(self, orbit_class):
        """The family of a class for jax/torch, with its energy"""
        family = self._get(orbit_class)
        if isinstance(family, RuntimeError):
            return family
        with use("numpy", force=True):
            if family._energy is None:
                family._set_energy()
        return family if self._set_up is None else self._set_up(family)

    def complete(self, orbit_class):
        """The family of a class for (J,theta) -> (x,v)"""
        family = self._get(orbit_class)
        if isinstance(family, RuntimeError):
            raise family
        with use("numpy", force=True):
            family.complete()
        return family if self._set_up is None else self._set_up(family)

    @staticmethod
    def warn_failed(orbit_class, err):
        warnings.warn(
            f"The fit for the {orbit_class} class failed, so its points are "
            f"transformed with constant focal lengths: {err}",
            galpyWarning,
        )

    def invert(self, y, p, signs, limits, nout=9):
        """_Family.invert, first for the family of the class with the limits, and then
        for the others if no torus is found through a point: close to a boundary between
        classes, the class of the limits is often not that of the torus. This is not
        done for orbits with sizes that are well outside of the range of the families.
        A slower search that does not start from the limits finds the torus of less than
        one in a hundred additional points, so it is not used"""
        out = numpy.full((nout, len(y[0])), numpy.nan)
        y, p = numpy.array(y), numpy.array(p)
        likely = {c: _likely(motions, limits) for c, motions in _MOTIONS.items()}
        inside = numpy.ones(len(y[0]), dtype=bool)
        for first in (True, False):
            for orbit_class in _MOTIONS:
                idx = numpy.flatnonzero(
                    numpy.isnan(out[0]) & (likely[orbit_class] == first) & inside
                )
                if len(idx) == 0:
                    continue
                family = self._get(orbit_class)
                if isinstance(family, RuntimeError):
                    if first:
                        self.warn_failed(orbit_class, family)
                    continue
                lims = [[lim[idx] for lim in ls] for ls in limits]
                out[:, idx] = family.invert(
                    y[:, idx], p[:, idx], signs[:, idx], lims, nout, search=False
                )
                if first:
                    size = family._limits_labels(lims)[0]
                    inside[idx] = (size > family._lo[0] - _SIZEMARGIN) & (
                        size < family._hi[0] + _SIZEMARGIN
                    )
        return out


class _TriaxialRules(actionAngleStaeckelTriaxialInverse):
    """Fitted focal lengths for actionAngleStaeckelTriaxial"""

    _forward = True


class _FociFit:
    """Focal lengths of the tori of a family that minimize the variation of the
    Hamiltonian over each torus: ln(delta1^2) and ln(delta2^2) are polynomials in the
    labels, fitted to those of some tori

    The minimum is that for given actions, because tori with the same labels, but
    different focal lengths, are different orbits. For n tori at a time, this uses the
    Gauss-Newton method for the differences between the Hamiltonian at a number of
    points and its mean, with the labels eliminated through the actions."""

    def __init__(self, family, pot, npoints=200):
        self._family, self._pot = family, pot
        self._phi = (
            2.0 * numpy.pi * numpy.random.RandomState(1).uniform(size=(3, npoints))
        )
        # start from estimates that only depend on the size
        size = numpy.linspace(family._lo[0], family._hi[0], _NFOCI + 2)
        foci = [_estimate_foci(pot, None, *(2 * [numpy.exp(s / 2.0)])) for s in size]
        basis = self._basis(numpy.array([size, 0.5 + 0.0 * size, 0.5 + 0.0 * size]))[0]
        # (the polynomials of the orders 0 and 1 in the size and 0 in the shapes)
        first = [0, basis.shape[1] // _NFOCI]
        self._coeffs = numpy.zeros((basis.shape[1], 2))
        self._coeffs[first] = numpy.linalg.lstsq(
            basis[:, first], 2.0 * numpy.log(foci), rcond=None
        )[0]
        self._start = self._coeffs
        x = family._grid((_NFOCI + 1, _NFOCI + 2, _NFOCI + 2))
        for _ in range(_NFIT):
            tori = self._minimize(x, self(x)[0])
            self._fit(*tori)
        self._fitted = self._coeffs
        # and the best focal lengths that only depend on the size
        self._coeffs = self._start
        self._fit(*tori, use=numpy.arange(_NFOCI) * (basis.shape[1] // _NFOCI))
        self._start, self._coeffs = self._coeffs, self._fitted

    def blend(self, frac):
        """Use a fraction frac of the dependence of the fit on the shapes"""
        self._coeffs = frac * self._fitted + (1.0 - frac) * self._start

    def _basis(self, x):
        """The polynomials and their derivatives [label,torus,polynomial], in the same
        functions of the labels as for the tables of the family"""
        return self._family._basis(x, 3 * (_NFOCI,))

    def __call__(self, x):
        """ln(delta1^2) and ln(delta2^2) of the tori with labels x and their
        derivatives with respect to the labels [foci,label]"""
        basis, dbasis = self._basis(x)
        logs, dlogs = basis @ self._coeffs, dbasis @ self._coeffs
        return logs.T, get_namespace(x).stack([dlogs[:, :, k] for k in range(2)])

    def _fit(self, x, foci, good, weight, use=slice(None)):
        """Least-squares polynomials for the foci of the good tori, with weights that
        follow from the relative second derivatives of the variance of the Hamiltonian
        [torus,foci,foci]: close to one if these are large, but small for combinations
        of the focal lengths that hardly matter for a torus, for example one that is
        close to a plane, for which the previous polynomials are preferred. Tori with
        focal lengths that are far from the polynomials get less weight"""
        prior = self(x[:, good])[0]
        basis = self._basis(x[:, good])[0][:, use]
        values, vectors = numpy.linalg.eigh(weight[good])
        values = numpy.maximum(values, 0.0)
        weight = (vectors * (values / (1.0 + values))[:, None]) @ vectors.transpose(
            (0, 2, 1)
        )
        n = basis.shape[1]
        floor = _FITPRIOR * numpy.eye(2)
        target, robust = foci[:, good] - prior, numpy.ones(numpy.sum(good))
        for _ in range(10):
            scaled = robust[:, None, None] * weight
            matrix = numpy.einsum("pi,pab,pj->iajb", basis, scaled + floor, basis)
            rhs = numpy.einsum("pi,pab,bp->ia", basis, scaled, target)
            change = numpy.linalg.solve(
                matrix.reshape((2 * n, 2 * n)), rhs.ravel()
            ).reshape((n, 2))
            diff = target - (basis @ change).T
            dist = numpy.sqrt(numpy.einsum("ap,pab,bp->p", diff, weight, diff))
            robust = 1.0 / numpy.maximum(1.0, dist / (1.5 * numpy.median(dist) + 1e-10))
        self._coeffs = self._coeffs.copy()
        self._coeffs[use] += change

    def _differences(self, z):
        """The differences of the Hamiltonian with its mean over the points, relative to
        twice the mean kinetic energy and such that the sum of their squares is the
        variance, and the logarithms of the actions, of tori with labels z[:3] and
        ln(delta1^2,delta2^2) z[3:]; these are infinite if there is no torus"""
        n, m = z.shape[1], self._phi.shape[1]
        out, lnJ = numpy.full((n, m), numpy.inf), numpy.full((3, n), numpy.inf)
        v = numpy.array([z[0] - z[3], *z[1:3], *numpy.exp(z[3:])])
        tables, missing = self._family._fitted_tables(v)
        ok = numpy.flatnonzero(~missing & numpy.all(numpy.isfinite(tables), axis=1))
        if len(ok) > 0:
            t = self._family._set_tori(
                z[:3, ok],
                v[:, ok],
                None,
                tables[ok],
                numpy.zeros((3, *tables[ok].shape)),
            )
            sub = _take_tori(t, numpy.repeat(numpy.arange(len(ok)), m))
            y, p = self._family._coordinates(sub, numpy.tile(self._phi, (1, len(ok))))
            R, vR, vT, zz, vz, phi = _phase_space(y, p, *sub["variables"][3:])
            K = (vR**2.0 + vT**2.0 + vz**2.0).reshape((-1, m)) / 2.0
            H = K + _evaluatePotentials(self._pot, R, zz, phi=phi).reshape((-1, m))
            out[ok] = (H - numpy.mean(H, axis=1)[:, None]) / (
                2.0 * numpy.mean(K, axis=1)[:, None] * numpy.sqrt(m)
            )
            lnJ[:, ok] = numpy.log(t["J"])
        return out, lnJ

    def _move(self, x, step):
        """New labels, with the shapes at most 90% of the way to an edge"""
        new = x + numpy.clip(step, -0.7, 0.7)
        new[1:] = numpy.clip(new[1:], 0.1 * x[1:], 1.0 - 0.1 * (1.0 - x[1:]))
        new[1:] = numpy.clip(new[1:], 1e-6, 1.0 - 1e-6)
        return new

    def _minimize(self, x, foci, maxiter=25, eps=1e-4):
        """The labels and ln(delta1^2,delta2^2) that minimize the variation of the
        Hamiltonian of the tori with the actions of those with labels x and foci, and
        whether this worked, and the relative second derivatives of the variation"""
        z = numpy.vstack((x, foci))
        diff, lnJ = self._differences(z)
        target = lnJ.copy()
        worst = lambda lnJ, i: numpy.max(numpy.fabs(lnJ - target[:, i]), axis=0)
        # (the actions have to remain the same)
        merit = lambda diff, dev: numpy.sqrt(numpy.sum(diff**2.0, axis=1)) + 0.3 * dev
        value = merit(diff, 0.0)
        good = numpy.isfinite(value)
        damping, todo = numpy.full(len(value), 1e-3), numpy.flatnonzero(good)
        weight = numpy.zeros((len(value), 2, 2))
        for _ in range(maxiter):
            if len(todo) == 0:
                break
            # derivatives with respect to the labels and foci by finite differences
            n = len(todo)
            h = numpy.full((5, n), eps)
            h[1:3] *= numpy.where(z[1:3, todo] > 0.5, -1.0, 1.0)
            h[1:3] *= numpy.minimum(
                1.0, 100.0 * numpy.minimum(z[1:3, todo], 1.0 - z[1:3, todo])
            )
            shifted = (z[:, todo] + h * numpy.eye(5)[:, :, None]).transpose((1, 0, 2))
            dnew, Jnew = self._differences(shifted.reshape((5, -1)))
            with numpy.errstate(invalid="ignore"):
                ddiff = (dnew.reshape((5, n, -1)) - diff[todo]) / h[:, :, None]
                dlnJ = (Jnew.reshape((3, 5, n)) - lnJ[:, None, todo]) / h
            ok = numpy.all(numpy.isfinite(ddiff), axis=(0, 2)) & numpy.all(
                numpy.isfinite(dlnJ), axis=(0, 1)
            )
            todo, ddiff, dlnJ = todo[ok], ddiff[:, ok], dlnJ[:, :, ok]
            A = dlnJ[:, :3].transpose((2, 0, 1))
            inverse = -numpy.linalg.pinv(A, rcond=1e-10)
            # the change of the labels: that to the actions, and with the foci
            back = lnJ[:, todo] - target[:, todo]
            back = (inverse @ back.T[:, :, None])[:, :, 0]
            along = inverse @ dlnJ[:, 3:].transpose((2, 0, 1))
            grad = numpy.einsum("mpi,pml->pil", ddiff[:3], along)
            grad += ddiff[3:].transpose((1, 2, 0))
            now = diff[todo] + numpy.einsum("mpi,pm->pi", ddiff[:3], back)
            matrix = numpy.einsum("pil,pim->plm", grad, grad)
            rhs = numpy.einsum("pil,pi->pl", grad, now)
            trace = numpy.trace(matrix, axis1=1, axis2=2)
            weight[todo] = matrix / numpy.sum(diff[todo] ** 2.0, axis=1)[:, None, None]
            left, moved = numpy.arange(len(todo)), numpy.zeros(len(todo), dtype=bool)
            for _ in range(5):
                idx = todo[left]
                damped = matrix[left] + (
                    (damping[idx] * trace[left])[:, None, None] * numpy.eye(2)
                )
                step = -numpy.linalg.solve(damped, rhs[left][:, :, None])[:, :, 0].T
                step /= numpy.maximum(1.0, numpy.max(numpy.fabs(step), axis=0) / 0.8)
                xstep = back[left].T + numpy.einsum("pml,lp->mp", along[left], step)
                new = numpy.vstack((self._move(z[:3, idx], xstep), z[3:, idx] + step))
                dnew, Jnew = self._differences(new)
                dev = worst(Jnew, idx)
                for _ in range(3):
                    far = numpy.flatnonzero((dev > 1e-4) & numpy.isfinite(dev))
                    if len(far) == 0:
                        break
                    res = (Jnew[:, far] - target[:, idx[far]]).T[:, :, None]
                    xstep = (inverse[left[far]] @ res)[:, :, 0].T
                    trial = numpy.vstack(
                        (self._move(new[:3, far], xstep), new[3:, far])
                    )
                    dtrial, Jtrial = self._differences(trial)
                    devtrial = worst(Jtrial, idx[far])
                    better = devtrial < dev[far]
                    far = far[better]
                    new[:, far], dev[far] = trial[:, better], devtrial[better]
                    dnew[far], Jnew[:, far] = dtrial[better], Jtrial[:, better]
                vnew = merit(dnew, dev)
                better = vnew < value[idx]
                i = idx[better]
                # (converged if it hardly changes)
                moved[left[better]] = vnew[better] < 0.997 * value[i]
                z[:, i], diff[i], lnJ[:, i] = (
                    new[:, better],
                    dnew[better],
                    Jnew[:, better],
                )
                value[i] = vnew[better]
                damping[i] *= 0.3
                left = left[~better]
                if len(left) == 0:
                    break
                damping[todo[left]] = numpy.maximum(10.0 * damping[todo[left]], 1e-2)
            todo = todo[moved]
        good[good] = worst(lnJ[:, good], good) < 1e-2
        # (without tori that have moved far from the sizes of the family)
        good &= numpy.fabs(z[0] - x[0]) < 0.2
        return z[:3], z[3:], good, weight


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


def _solve(matrix, rhs):
    """The solutions [n,i] for matrices [n,i,j] and rhs [n,j]"""
    if get_namespace(matrix) is numpy:
        return numpy.linalg.solve(matrix, rhs[:, :, None])[:, :, 0]
    return _bk_family.solve_precise(matrix, rhs)


def _inverse(matrix):
    """The inverses [n,j,i] of matrices [i,j,n], transposed"""
    if get_namespace(matrix) is numpy:
        return numpy.linalg.inv(matrix.transpose((2, 0, 1)))
    xp = get_namespace(matrix)
    return _bk._inverse3(xp, xp.permute_dims(matrix, (2, 0, 1)))


def _take(a, which, axis=0):
    """a[which] along an axis (torch cannot index with an array under vmap)"""
    if get_namespace(a) is not numpy:
        return get_namespace(a).take(a, which, axis=axis)
    return a[which] if axis == 0 else a[(slice(None),) * axis + (which,)]


def _take_tori(t, which):
    """The tori t[which] of _Family._tori, without their integrals"""
    return {
        "x": _take(t["x"], which, 1),
        "variables": _take(t["variables"], which, 1),
        "chain": None if t["chain"] is None else _take(t["chain"], which, 2),
        "points": [(focus, _take(offset, which)) for focus, offset in t["points"]],
        "foci": t["foci"],
        "table": [_take(table, which) for table in t["table"]],
        "dtable": [_take(table, which, 1) for table in t["dtable"]],
        "motion": [tuple(_take(v, which) for v in motion) for motion in t["motion"]],
    }


def _triangle(n):
    """The pairs of orders of which the sum is less than n"""
    return numpy.nonzero(numpy.add.outer(numpy.arange(n), numpy.arange(n)) < n)


def _chebyshev(z, n):
    """The first n Chebyshev polynomials and their derivatives at z: [n,...]"""
    if get_namespace(z) is not numpy:
        return _bk_family.chebyshev(z, n)
    f, df = numpy.empty((2, n, *z.shape))
    f[0], df[0] = 1.0, 0.0
    if n > 1:
        f[1], df[1] = z, 1.0
    twoz = 2.0 * z
    for k in range(2, n):
        f[k] = twoz * f[k - 1] - f[k - 2]
        df[k] = 2.0 * f[k - 1] + twoz * df[k - 1] - df[k - 2]
    return f, df


def _jacobi(phase, m1, K):
    """The Jacobi elliptic functions sn, cn, and dn of K phase for 0 <= phase <= 1, with
    1-m = m1 and K the complete integral, accurate also for m1 -> 0"""
    if get_namespace(phase) is not numpy:
        return _bk_family.jacobi(phase, m1)
    u = K * phase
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


def _dx_dfoci(y, d1, Dy):
    """The derivatives of (x,y,z) with respect to ln d1 and ln Dy at the coordinates
    y = (u,p,q)"""
    xp = get_namespace(y[0])
    (lam, tx, lamy), (mu, _, muy), (_, nux, nuy) = (
        _tau(k, y[k], d1, Dy) for k in range(3)
    )
    f1, f2 = d1 / (d1 + Dy), Dy / (d1 + Dy)
    x = _position(y, d1, Dy)
    rows = (
        (1.0 - d1 / nux - f1, 1.0, lamy / lam + muy / mu - f1),
        (nuy / nux - f2, 0.0, Dy / lam + Dy / mu - f2),
    )
    return xp.stack([xp.stack([0.5 * r[i] * x[i] for i in range(3)]) for r in rows])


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


def _ellipsoidal(x, v, d1, Dy):
    """The coordinates (u,p,q) and their momenta at positions x with x,y,z >= 0 and
    velocities v"""
    if get_namespace(x) is not numpy:
        return _bk_family.ellipsoidal(x, v, d1, Dy)
    Dx, x2 = d1 + Dy, x**2.0
    matrix = x.T[:, :, None] * x.T[:, None, :]
    matrix[:, 0, 0] += Dx
    matrix[:, 1, 1] += Dy
    lam, mu = numpy.linalg.eigvalsh(matrix).T[:0:-1]
    # the differences with the foci that are small from the products of these, for
    # which the eigenvalues are not precise
    nu = numpy.minimum(x2[2] * Dx * Dy / (lam * mu), Dy)
    tx, mux = numpy.maximum(lam - Dx, 0.0), numpy.maximum(Dx - mu, 0.0)
    muy, nuy = numpy.maximum(mu - Dy, 0.0), Dy - nu
    xprod, yprod = x2[0] * d1 * Dx / (Dx - nu), x2[1] * d1 * Dy / (lam - Dy)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        tx, mux = (
            numpy.where(tx < mux, xprod / mux, tx),
            numpy.where(tx < mux, mux, xprod / tx),
        )
        nuy, muy = (
            numpy.where(nuy < muy, yprod / muy, nuy),
            numpy.where(nuy < muy, muy, yprod / nuy),
        )
    y = numpy.array(
        [
            numpy.arcsinh(numpy.sqrt(tx / d1)),
            numpy.arctan2(numpy.sqrt(muy), numpy.sqrt(mux)),
            numpy.arctan2(numpy.sqrt(nu), numpy.sqrt(nuy)),
        ]
    )
    return y, numpy.einsum("ip,kip->kp", v, _tangents(y, d1, Dy))


def _foci_shift(y, p, foci, dfoci):
    """The derivatives of S with respect to the labels at fixed (x,y,z) less those at
    fixed (u,p,q), for derivatives dfoci of the logarithms of foci = (d1,Dy): dS =
    sum_k p_k dy_k = -v.dx, for the change dx of the position at fixed (u,p,q)"""
    xp = get_namespace(y[0])
    return -xp.einsum(
        "ip,fip,flp->lp",
        _velocity(y, p, *foci),
        _dx_dfoci(y, *foci),
        xp.broadcast_to(dfoci, (2, 3, len(y[0]))),
    )


def _phase_space(y, p, d1, Dy):
    """(R,vR,vT,z,vz,phi) at the coordinates y = (u,p,q) with momenta p"""
    xp = get_namespace(y[0])
    x, v = _position(y, d1, Dy), _velocity(y, p, d1, Dy)
    R, phi = xp.hypot(x[0], x[1]), xp.arctan2(x[1], x[0])
    c, s = xp.cos(phi), xp.sin(phi)
    return xp.stack([R, v[0] * c + v[1] * s, v[1] * c - v[0] * s, x[2], v[2], phi])


def _chain_rule(chain, deriv):
    """Derivatives with respect to the labels of a family from those with respect to
    its _variables (the first three for fixed focal lengths)"""
    if chain is None:
        return deriv[:3]
    return get_namespace(deriv).einsum(
        "vlp,vpn->lpn" if deriv.ndim == 3 else "vlp,vp->lp", chain, deriv
    )


def _estimate_foci(pot, rotation, Rmin, Rmax):
    """Focal lengths for all tori with sizes between Rmin and Rmax"""
    cos, phi = numpy.linspace(0.1, 0.9, 5), numpy.pi / 2.0 * numpy.linspace(0.1, 0.9, 5)
    r, cos, phi = numpy.meshgrid(numpy.geomspace(Rmin, Rmax, 5), cos, phi)
    return estimateDeltaStaeckelTriaxial(
        pot,
        (r * numpy.sqrt(1.0 - cos**2.0)).ravel(),
        (r * cos).ravel(),
        phi=phi.ravel(),
        delta0=0.05 * Rmin,
        rotation=rotation,
        use_physical=False,
    )


def _uses_own_foci(aA):
    """Whether an actionAngleStaeckelTriaxial instance uses the focal lengths of a
    potential of Staeckel form"""
    own = _focal_lengths_of(aA._pot, aA._rotation is not None)
    return all(
        o is not None
        and numpy.all(numpy.fabs(as_numpy(d) - as_numpy(o)) <= 1e-14 * as_numpy(o))
        for d, o in zip((aA._delta1, aA._delta2), own)
    )


def _foci(aA):
    """Dx, Dy, and delta1^2 of an actionAngleStaeckelTriaxial instance"""
    d1, Dy = (
        get_namespace(d).where(d > _MIN_DELTA, d, 0.0 * d + _MIN_DELTA) ** 2.0
        if is_backend_array(d)
        else max(d, _MIN_DELTA) ** 2.0
        for d in (aA._delta1, aA._delta2)
    )
    return d1 + Dy, Dy, d1

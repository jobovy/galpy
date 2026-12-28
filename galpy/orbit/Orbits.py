import os
import sys

_PY3 = sys.version > "3"
import copy
import json
import string
import time
import warnings
from functools import wraps
from random import choice
from string import ascii_lowercase

import numpy
import scipy
from packaging.version import parse as parse_version
from scipy import interpolate, optimize

_SCIPY_VERSION = parse_version(scipy.__version__)
if _SCIPY_VERSION < parse_version("0.10"):  # pragma: no cover
    from scipy.maxentropy import logsumexp
elif _SCIPY_VERSION < parse_version("0.19"):  # pragma: no cover
    from scipy.misc import logsumexp
else:
    from scipy.special import logsumexp

from ..backend import (
    as_numpy,
    asarray_on_device,
    co_like,
    coerce_coords,
    device_of,
    float64_default_if_torch_args,
    forced_backend,
    get_namespace,
    is_backend_array,
    like,
    name_of_namespace,
    on_host,
    to_host,
)
from ..backend import use as _use_backend
from ..backend._namespaces import (
    compilable_singledispatchmethod,
    concretely_true,
    device_type,
    has_concrete_truth_value,
    host_copy,
    inbackend_ode_method,
    namespace_from_arrays,
    param_grad_array,
    requires_backend_grad,
    set_at,
    stop_gradient,
    under_jax_trace,
    under_trace,
    untraceable_setup,
)
from ..backend.special import logsumexp as _backend_logsumexp
from ..potential import (
    _INF,
    CompositePotential,
    Force,
    LcE,
    PotentialError,
    _isNonAxi,
    evaluatelinearPotentials,
    evaluateplanarPotentials,
    evaluatePotentials,
    linearCompositePotential,
    linearPotential,
    planarCompositePotential,
    planarForce,
    rE,
    rl,
    toPlanarPotential,
)
from ..potential.DissipativeForce import _isConservative

# the in-backend constant-step symplectic integrators (method name -> order)
_INBACKEND_SYMPLECTIC = {
    "leapfrog_jax": 2,
    "leapfrog_torch": 2,
    "symplec4_jax": 4,
    "symplec4_torch": 4,
    "symplec6_jax": 6,
    "symplec6_torch": 6,
}
from ..potential.planarPotential import planarPotential
from ..potential.Potential import (
    Potential,
    _check_c,
    _check_potential_list_and_deprecate,
    _pot_data_namespace,
    _pot_grad_namespace,
)
from ..util import conversion, coords, galpyWarning, galpyWarningVerbose, plot
from ..util._optional_deps import (
    _APY3,
    _APY_COORD_LOADED,
    _APY_GE_31,
    _APY_LOADED,
    _APY_UNITS,
    _AQ_GT_47,
    _ASTROQUERY_LOADED,
    _NUMEXPR_LOADED,
    _SIMBAD_BUSY_ERRORS,
    _SIMBAD_CONNECTION_ERRORS,
    _SIMBAD_WRAPPER_ERRORS,
)
from ..util.conversion import (
    physical_compatible,
    physical_conversion,
    physical_conversion_tuple,
)
from ..util.coords import _K
from .integrateFullOrbit import (
    integrateFullOrbit,
    integrateFullOrbit_c,
    integrateFullOrbit_dxdv,
    integrateFullOrbit_sos,
    integrateFullOrbit_sos_c,
)
from .integrateLinearOrbit import (
    _ext_loaded,
    integrateLinearOrbit,
    integrateLinearOrbit_c,
    integrateLinearOrbit_dxdv,
)
from .integratePlanarOrbit import (
    integratePlanarOrbit,
    integratePlanarOrbit_c,
    integratePlanarOrbit_dxdv,
    integratePlanarOrbit_sos,
    integratePlanarOrbit_sos_c,
)

ext_loaded = _ext_loaded
_LIST_OF_TIMES_ERROR = (
    "Times t must be an array (numpy array, Quantity, or JAX/PyTorch array), not a list"
)
if _APY_LOADED:
    from astropy import units
# Separate like this, because coordinates don't work in Pyodide astropy (2/25/22)
if _APY_COORD_LOADED:
    from astropy import coordinates
    from astropy.coordinates import SkyCoord
if _ASTROQUERY_LOADED:
    from astroquery.simbad import Simbad

from ..util import config

if _APY_LOADED:
    vxvv_units = [
        units.kpc,
        units.km / units.s,
        units.km / units.s,
        units.kpc,
        units.km / units.s,
        units.rad,
    ]
# Set default numcores for integrate w/ parallel map using OMP_NUM_THREADS
try:
    _NUMCORES = int(os.environ["OMP_NUM_THREADS"])
except KeyError:
    import multiprocessing

    _NUMCORES = multiprocessing.cpu_count()

# Plot labeling dictionaries
_labeldict_physical = {
    "t": r"$t\ (\mathrm{Gyr})$",
    "R": r"$R\ (\mathrm{kpc})$",
    "vR": r"$v_R\ (\mathrm{km\,s}^{-1})$",
    "vT": r"$v_T\ (\mathrm{km\,s}^{-1})$",
    "z": r"$z\ (\mathrm{kpc})$",
    "vz": r"$v_z\ (\mathrm{km\,s}^{-1})$",
    "phi": r"$\phi$",
    "r": r"$r\ (\mathrm{kpc})$",
    "x": r"$x\ (\mathrm{kpc})$",
    "y": r"$y\ (\mathrm{kpc})$",
    "vx": r"$v_x\ (\mathrm{km\,s}^{-1})$",
    "vy": r"$v_y\ (\mathrm{km\,s}^{-1})$",
    "E": r"$E\,(\mathrm{km}^2\,\mathrm{s}^{-2})$",
    "Ez": r"$E_z\,(\mathrm{km}^2\,\mathrm{s}^{-2})$",
    "ER": r"$E_R\,(\mathrm{km}^2\,\mathrm{s}^{-2})$",
    "Enorm": r"$E(t)/E(0.)$",
    "Eznorm": r"$E_z(t)/E_z(0.)$",
    "ERnorm": r"$E_R(t)/E_R(0.)$",
    "Jacobi": r"$E-\Omega_p\,L\,(\mathrm{km}^2\,\mathrm{s}^{-2})$",
    "Jacobinorm": r"$(E-\Omega_p\,L)(t)/(E-\Omega_p\,L)(0)$",
}
_labeldict_internal = {
    "t": r"$t$",
    "R": r"$R$",
    "vR": r"$v_R$",
    "vT": r"$v_T$",
    "z": r"$z$",
    "vz": r"$v_z$",
    "phi": r"$\phi$",
    "r": r"$r$",
    "x": r"$x$",
    "y": r"$y$",
    "vx": r"$v_x$",
    "vy": r"$v_y$",
    "E": r"$E$",
    "Enorm": r"$E(t)/E(0.)$",
    "Ez": r"$E_z$",
    "Eznorm": r"$E_z(t)/E_z(0.)$",
    "ER": r"$E_R$",
    "ERnorm": r"$E_R(t)/E_R(0.)$",
    "Jacobi": r"$E-\Omega_p\,L$",
    "Jacobinorm": r"$(E-\Omega_p\,L)(t)/(E-\Omega_p\,L)(0)$",
}
_labeldict_radec = {
    "ra": r"$\alpha\ (\mathrm{deg})$",
    "dec": r"$\delta\ (\mathrm{deg})$",
    "ll": r"$l\ (\mathrm{deg})$",
    "bb": r"$b\ (\mathrm{deg})$",
    "phi1": r"$\phi_1\ (\mathrm{deg})$",
    "phi2": r"$\phi_2\ (\mathrm{deg})$",
    "dist": r"$d\ (\mathrm{kpc})$",
    "pmra": r"$\mu_\alpha\ (\mathrm{mas\,yr}^{-1})$",
    "pmdec": r"$\mu_\delta\ (\mathrm{mas\,yr}^{-1})$",
    "pmll": r"$\mu_l\ (\mathrm{mas\,yr}^{-1})$",
    "pmbb": r"$\mu_b\ (\mathrm{mas\,yr}^{-1})$",
    "pmphi1": r"$\mu_{\phi_1}\ (\mathrm{mas\,yr}^{-1})$",
    "pmphi2": r"$\mu_{\phi_2}\ (\mathrm{mas\,yr}^{-1})$",
    "vlos": r"$v_\mathrm{los}\ (\mathrm{km\,s}^{-1})$",
    "helioX": r"$X\ (\mathrm{kpc})$",
    "helioY": r"$Y\ (\mathrm{kpc})$",
    "helioZ": r"$Z\ (\mathrm{kpc})$",
    "U": r"$U\ (\mathrm{km\,s}^{-1})$",
    "V": r"$V\ (\mathrm{km\,s}^{-1})$",
    "W": r"$W\ (\mathrm{km\,s}^{-1})$",
}


# named_objects file
def _named_objects_key_formatting(name):
    # Remove punctuation, spaces, and make lowercase
    if _PY3:
        out_name = (
            name.translate(str.maketrans("", "", string.punctuation))
            .replace(" ", "")
            .lower()
        )
    else:  # pragma: no cover
        out_name = (
            str(name).translate(None, string.punctuation).replace(" ", "").lower()
        )
    return out_name


_known_objects = None
_known_objects_original_keys = None  # these are use for auto-completion
_known_objects_collections_original_keys = None
_known_objects_synonyms_original_keys = None
_known_objects_keys_updated = False


def _load_named_objects():
    global _known_objects
    global _known_objects_original_keys
    global _known_objects_collections_original_keys
    global _known_objects_synonyms_original_keys
    if not _known_objects:
        with open(
            os.path.join(
                os.path.dirname(os.path.realpath(__file__)), "named_objects.json"
            )
        ) as jsonfile:
            _known_objects = json.load(jsonfile)
        # Save original keys for auto-completion
        _known_objects_original_keys = copy.copy(list(_known_objects.keys()))
        _known_objects_collections_original_keys = copy.copy(
            list(_known_objects["_collections"].keys())
        )
        _known_objects_synonyms_original_keys = copy.copy(
            list(_known_objects["_synonyms"].keys())
        )
        # Add synonyms as duplicates
        for name in _known_objects["_synonyms"]:
            _known_objects[name] = _known_objects[_known_objects["_synonyms"][name]]
    return None


def _update_keys_named_objects():
    global _known_objects_keys_updated
    if not _known_objects_keys_updated:
        # Format the keys of the known objects dictionary, first collections
        old_keys = list(_known_objects["_collections"].keys())
        for old_key in old_keys:
            _known_objects["_collections"][_named_objects_key_formatting(old_key)] = (
                _known_objects["_collections"].pop(old_key)
            )
        # Then the objects themselves
        old_keys = list(_known_objects.keys())
        old_keys.remove("_collections")
        old_keys.remove("_synonyms")
        for old_key in old_keys:
            _known_objects[_named_objects_key_formatting(old_key)] = _known_objects.pop(
                old_key
            )
        _known_objects_keys_updated = True


# Auto-completion
try:  # pragma: no cover
    from IPython import get_ipython

    _load_named_objects()

    def name_completer(ipython, event):
        try:  # encapsulate in try/except to avoid *any* error
            out = copy.copy(_known_objects_original_keys)
            out.remove("_collections")
            out.remove("_synonyms")
            out.extend(_known_objects_collections_original_keys)
            out.extend(_known_objects_synonyms_original_keys)
            out.extend(["ro=", "vo=", "zo=", "solarmotion="])
        except:
            pass
        return out

    get_ipython().set_hook("complete_command", name_completer, re_key=".*from_name")
except:
    pass


def _refuse_numpy_integrator_on_cuda(method):
    """The numpy (python) integrators read every force on the host, which
    cannot read the CUDA arrays a forced torch backend on a GPU returns; the
    in-backend integrators run on the GPU instead."""
    xp = get_namespace()
    if name_of_namespace(xp) != "torch" or device_type(xp.asarray(0.0)) != "cuda":
        return None
    raise ValueError(
        f"method='{method}' integrates with numpy on the host, which cannot read "
        "the CUDA forces of a forced torch backend on a GPU; use the in-backend "
        "method='torchode' or method='torchdiffeq' instead"
    )


def _vectorized_backend_root(orb, pot, x):
    """rguiding/rE/LcE's backend route, as ``(xp, x on xp)``, else None: one
    vectorized root for a backend ``x`` (a forced backend's included), or for a
    numpy ``x`` in a backend potential (``x`` lifted onto its backend)."""
    if is_backend_array(x):
        return namespace_from_arrays((x,)), x
    pp = param_grad_array(pot, any_backend=True)
    if pp is None:
        return None
    return namespace_from_arrays((pp,)), like(pp, numpy.atleast_1d(x))


def _resolve_accessor_namespace(thiso):
    """Resolve the array namespace for a derived time-evaluation accessor.

    Returns ``(xp, thiso)`` where ``xp`` is the namespace resolved from
    ``thiso`` (``get_namespace``) and ``thiso`` is coerced onto ``xp`` via
    ``xp.asarray``. This keeps the numpy production path byte-identical
    (``get_namespace(numpy)`` -> numpy and ``numpy.asarray`` on a numpy array is
    a no-op), while ensuring that under a *forced* backend the unary backend
    ufuncs (cos/sin/sqrt/abs/arctan2) receive a backend tensor instead of a raw
    numpy array (which torch rejects). For an in-backend orbit ``thiso`` is
    already a jax/torch array, so ``xp.asarray`` is a no-op there too.
    """
    xp = get_namespace(thiso)
    # a backend orbit read under a numpy pin comes to the host (a CUDA one too)
    return xp, xp.asarray(to_host(thiso) if xp is numpy else thiso)


def _accessor_out(x, kwargs):
    """A stored-coordinate accessor's result: on the accessor namespace (see
    ``_resolve_accessor_namespace``), or as stored for an internal reader that
    passes ``_stored=True`` (keeps a numpy orbit's internals on numpy)."""
    return x if kwargs.get("_stored", False) else _resolve_accessor_namespace(x)[1]


def _backend_safe_copy(x):
    """Defensive copy of a backend (jax/torch) array that does not alias the
    Orbit's internal storage, so a caller cannot mutate ``self.orbit`` through a
    value returned by ``getOrbit``/``_call_internal`` (the numpy paths already
    return ``.copy()``). jax arrays are immutable, so the returned array can never
    be mutated in place -> return as-is; a torch tensor is mutable and the backend
    returns are views (``permute_dims``/``self.orbit``), so ``.clone()`` -- which,
    unlike numpy's ``.copy()``, stays in the autograd graph -- gives an independent
    copy. ``x`` is always a backend array here (guarded by ``is_backend_array``).
    """
    return x.clone() if hasattr(x, "clone") else x  # torch has .clone(); jax does not


def _copy_for_continuation(x):
    """Independent copy of a stored trajectory for the continuation merge,
    whatever namespace it is on. numpy and jax arrays have ``.copy()``; a torch
    tensor has ``.clone()`` instead, which (unlike a detached copy) stays in the
    autograd graph."""
    return x.clone() if hasattr(x, "clone") else x.copy()


def _python_number_ic(vxvv):
    """True if ``vxvv`` is a (nested) list/tuple of plain Python numbers only
    (numpy scalars are numpy data; Quantities, Orbits and None are not numbers)."""
    if isinstance(vxvv, (list, tuple)):
        return len(vxvv) > 0 and all(_python_number_ic(v) for v in vxvv)
    return type(vxvv) in (int, float)


def _backend_scalar_ic(vxvv):
    """True if ``vxvv`` is a flat [R, vR, ...] list of numbers and 0-d backend
    arrays, at least one of them a backend array that is traced/grad-requiring
    or given outside a forced backend (a forced backend keeps concrete lists as
    a numpy IC, as for Python numbers)."""
    forced = get_namespace(numpy.zeros(1)) is not numpy
    return (
        isinstance(vxvv, (list, tuple))
        and any(
            is_backend_array(v)
            and (not forced or under_trace(v) or requires_backend_grad(v))
            for v in vxvv
        )
        and all(
            (is_backend_array(v) and v.ndim == 0)
            or isinstance(v, (int, float, numpy.number))
            for v in vxvv
        )
    )


def _maybe_differs(a, b):
    """``numpy.any(a != b)``; True when a traced comparison cannot decide it
    (rebuilding a cached object is always safe)."""
    if not (is_backend_array(a) or is_backend_array(b)):
        return numpy.any(a != b)
    d = a != b
    d = get_namespace(d).any(d) if is_backend_array(d) else numpy.any(d)
    return not has_concrete_truth_value(d) or bool(d)


def _args_differ(a, b):
    """Whether two optional arguments (numbers, arrays, strings, or None) differ"""
    if is_backend_array(a) or is_backend_array(b):
        if a is None or b is None or numpy.shape(a) != numpy.shape(b):
            return True
        return a is not b and _maybe_differs(a, b)
    return not numpy.array_equal(a, b)


def _flip_velocity_columns(a, phasedim):
    """Negate the velocity columns of a phase-space block (vR, vT and vz).

    numpy is flipped IN PLACE and returned, so the numpy path is byte-identical
    to the item assignment this replaces. A backend array is immutable, so it is
    rebuilt by multiplying with a sign vector -- which also keeps it connected to
    a gradient, where an in-place write could not exist at all.
    """
    cols = [1]
    if phasedim > 2:
        cols.append(2)
    if phasedim > 4:
        cols.append(4)
    if not is_backend_array(a):
        for c in cols:
            a[..., c] = -a[..., c]
        return a
    sgn = numpy.ones(a.shape[-1])
    sgn[cols] = -1.0
    xp = get_namespace(a)
    return a * xp.asarray(sgn, dtype=a.dtype)


def _backend_T(x):
    """Backend-safe ``x.T`` (reverse all axes). numpy/jax keep ``.T`` (numpy path
    byte-identical); a torch tensor of ndim != 2 emits a deprecation warning for
    ``.T``, so reverse its axes explicitly via the namespace's ``permute_dims``."""
    if hasattr(x, "clone") and getattr(x, "ndim", 2) != 2:  # torch tensor, ndim != 2
        xp = namespace_from_arrays((x,))
        return xp.permute_dims(x, tuple(range(x.ndim))[::-1])
    return x.T


def shapeDecorator(func):
    """Decorator to return Orbits outputs with the correct shape"""

    @wraps(func)
    def shape_wrapper(*args, **kwargs):
        dontreshape = kwargs.get("dontreshape", False)
        result = func(*args, **kwargs)
        if dontreshape:
            return result
        elif args[0].shape == ():
            return result[0]
        else:
            newshape = args[0].shape + tuple(result.shape[1:])
            if is_backend_array(result):
                # numpy.reshape forwards order='C', which torch's .reshape rejects
                # (and triggers a numpy-2 __array_wrap__ deprecation); use the
                # array's own reshape (jax/torch), preserving the autodiff graph.
                return result.reshape(newshape)
            return numpy.reshape(result, args[0].shape + result.shape[1:])

    return shape_wrapper


class Orbit:
    """
    Class representing single and multiple orbits.
    """

    def __init__(
        self,
        vxvv=None,
        ro=None,
        vo=None,
        zo=None,
        solarmotion=None,
        radec=False,
        uvw=False,
        lb=False,
    ):
        """
        Initialize an Orbit instance.

        Parameters
        ----------
        vxvv : numpy.ndarray, optional
            Initial conditions (must all have the same phase-space dimension); can be either:

            - astropy (>v3.0) SkyCoord with arbitrary shape, including velocities (note that this turns *on* physical output even if ro and vo are not given)
            - array of arbitrary shape (shape,phasedim) (shape of the orbits, followed by the phase-space dimension of the orbit); shape information is retained and used in outputs; elements can be either:
                1. In Galactocentric cylindrical coordinates with phase-space coordinates arranged as [R,vR,vT(,z,vz,phi)]; needs to be in internal units (for Quantity input; see 'list' option below)
                2. [ra,dec,d,mu_ra, mu_dec,vlos] in [deg,deg,kpc,mas/yr,mas/yr,km/s] (ICRS; mu_ra = mu_ra * cos dec); (for Quantity input, see 'list' option below);
                3. [ra,dec,d,U,V,W] in [deg,deg,kpc,km/s,km/s,kms]; (for Quantity input; see 'list' option below); ICRS frame
                4. (l,b,d,mu_l, mu_b, vlos) in [deg,deg,kpc,mas/yr,mas/yr,km/s) (mu_l = mu_l * cos b); (for Quantity input; see 'list' option below)
                5. [l,b,d,U,V,W] in [deg,deg,kpc,km/s,km/s,kms]; (for Quantity input; see 'list' option below)
                6. And 5) also work when leaving out b and mu_b/W
            - lists of initial conditions, entries can be:
                1. Individual Orbit instances (of single objects)
                2. Regular or Quantity arrays arranged as in section 2) above (so things like [R,vR,vT,z,vz,phi], where R, vR, ... can be arbitrary shape Quantity arrays)
                3. List of Quantities (so things like [R1,vR1,..,], where R1, vR1, ... are scalar Quantities
                4. None: assumed to be the Sun; if None occurs in a list it is assumed to be the Sun *and all other items in the list are assumed to be [ra,dec,...]*; cannot be combined with Quantity lists (2 and 3 above)
                5. Lists of scalar phase-space coordinates arranged as in b) (so things like [R,vR,...] where R,vR are scalars in internal units
        ro : float or Quantity, optional
            Distance from vantage point to Galactic center (kpc; can be an array with the same shape as the Orbit itself).
        vo : float or Quantity, optional
            Circular velocity at ro (km/s; can be an array with the same shape as the Orbit itself).
        zo : float or Quantity, optional
            Offset toward the NGP of the Sun wrt the plane in kpc; default = 20.8 pc from Bennett & Bovy 2019). Can be an array with the same shape as the Orbit itself
        solarmotion : str, numpy.ndarray or Quantity, optional
            'hogg' or 'dehnen', or 'schoenrich', or value in [-U,V,W] in km/s. Can be an array with the same shape as the Orbit itself
        radec : bool, optional
            If set, treat input as being in ICRS coordinates [ra,dec,d,mu_ra, mu_dec,vlos] in [deg,deg,kpc,mas/yr,mas/yr,km/s] (mu_ra = mu_ra * cos dec).
        lb : bool, optional
            If set, treat input as being in Galactic coordinates (l,b,d,mu_l, mu_b, vlos) in [deg,deg,kpc,mas/yr,mas/yr,km/s) (mu_l = mu_l * cos b).
        uvw : bool, optional
            If set, treat velocity part of radec or lb input as [U,V,W] in km/s.

        Returns
        -------
        instance

        Notes
        -----
        - 2010-07-XX - Original version started - Bovy (NYU)
        - 2018-10-13 - Start of re-write to allow multiple orbits - Mathew Bub (UofT)
        - 2019-01-01 - Better handling of unit/coordinate-conversion parameters and consistency checks - Bovy (UofT)
        - 2019-02-01 - Handle array of SkyCoords in a faster way by making use of the fact that array of SkyCoords is processed correctly by Orbit
        - 2019-03-19 - Allow array vxvv and arbitrary shapes - Bovy (UofT)
        - 2023-07-20 - Allowed ro/zo/vo/solarmotion input to be arrays with the same shape as the Orbit itself - Bovy (UofT)
        """
        # Capture a backend-array (jax/torch) initial condition before the numpy
        # coercion below, so the differentiable in-backend integrator
        # (method='diffrax'/'torchdiffeq') can use the original (possibly traced)
        # array. is_backend_array is False for numpy/Quantity/list/tuple/SkyCoord/
        # scalar/None, so every existing input is left untouched and the numpy
        # path stays byte-identical. self.vxvv (numpy) is kept only for shape/
        # phasedim bookkeeping; the real differentiable IC lives in _ic_backend.
        self._ic_backend = None
        # Whether self.vxvv holds the IC's real (concrete) values. True unless the
        # backend IC is traced/grad-tracking (jax tracer / grad-requiring tensor),
        # in which case numpy.asarray fails and self.vxvv is a shape-only zeros
        # placeholder -- then only method='diffrax'/'torchdiffeq' can integrate it.
        self._ic_backend_concrete = True
        # A list of Python numbers has no array to dispatch on, so an unforced
        # use()/config default backend applies, as for a potential evaluated at
        # Python floats: the IC becomes that backend's array. A forced default
        # keeps the numpy IC (the forced-suite harness builds orbits from lists).
        if isinstance(vxvv, (list, tuple)):
            _dxp = get_namespace()
            if (
                _dxp is not numpy
                and get_namespace(numpy.zeros(1)) is numpy  # not forced
                and _python_number_ic(vxvv)
            ):
                vxvv = _dxp.asarray(numpy.asarray(vxvv, dtype=numpy.float64))
            elif _backend_scalar_ic(vxvv):  # e.g. one differentiated coordinate
                ref = next(v for v in vxvv if is_backend_array(v))
                vxvv = get_namespace(ref).stack(
                    [
                        v if is_backend_array(v) else like(ref, numpy.float64(v))
                        for v in vxvv
                    ]
                )
        if is_backend_array(vxvv):
            self._ic_backend = vxvv
            # self.vxvv (numpy) is bookkeeping only; the differentiable IC lives
            # in _ic_backend. A CONCRETE (eager) backend IC keeps its real values
            # in self.vxvv, so the numpy/C integrators still run on it (this is how
            # the existing suite is driven under a forced jax/torch backend). Only
            # a traced / grad-requiring IC -- where the values are genuinely absent
            # -- falls back to a placeholder and is restricted to the in-backend
            # methods.
            try:
                # A grad-requiring tensor has no usable concrete value. Eagerly
                # numpy.asarray raises on it anyway, but under torch.compile dynamo
                # TRACES numpy.asarray without that check, so the IC was taken as
                # concrete and integrated in numpy -- silently detached.
                if requires_backend_grad(vxvv):
                    raise ValueError("grad-requiring backend IC")
                # .copy(): asarray on a jax array is a READ-ONLY view, and vxvv is
                # writable bookkeeping (cf. the as_numpy(...).copy() sites below).
                vxvv = numpy.asarray(to_host(vxvv)).copy()
            except Exception:  # traced (jax.grad/jit/vmap) or grad-requiring tensor
                self._ic_backend_concrete = False
                vxvv = numpy.zeros(tuple(vxvv.shape))
        # First deal with None = Sun
        if vxvv is None:  # Assume one wants the Sun
            vxvv = numpy.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            radec = True
            self._name = numpy.array(["Sun"])
        elif isinstance(vxvv, (list, tuple)):
            # Robust way to check for None in case of a list of arrays (None in
            # doesn't work then for some reason)
            if any(elem is None for elem in vxvv):
                vxvv = [
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] if tvxvv is None else tvxvv
                    for tvxvv in vxvv
                ]
                radec = True
        # Set ro, vo, zo, solarmotion based on input, SkyCoord vxvv, ...
        self._setup_parse_coordtransform(vxvv, ro, vo, zo, solarmotion, radec, lb)
        # Determine and record input shape and flatten for further processing
        if _APY_COORD_LOADED and isinstance(vxvv, SkyCoord):
            input_shape = vxvv.shape
            vxvv = vxvv.flatten()
        elif isinstance(vxvv, numpy.ndarray):
            input_shape = vxvv.shape[:-1]
            vxvv = numpy.atleast_2d(vxvv)
            vxvv = vxvv.reshape((numpy.prod(vxvv.shape[:-1]), vxvv.shape[-1]))
        elif isinstance(vxvv, (list, tuple)):
            raise_diffphasedim_error = False
            if isinstance(vxvv[0], Orbit):
                try:
                    vxvv = self._setup_parse_listofOrbits(vxvv, ro, vo, zo, solarmotion)
                    input_shape = (len(vxvv),)
                    vxvv = numpy.array(vxvv)
                except ValueError:
                    raise_diffphasedim_error = True
            elif _APY_LOADED and isinstance(vxvv[0], units.Quantity):
                # Case where vxvv= [R,vR,...] or [ra,dec,...] with Quantities
                input_shape = vxvv[0].shape
                vxvv = [s.flatten() for s in vxvv]
                # Keep as list, is fine later...
            elif (
                _APY_LOADED
                and isinstance(vxvv[0], list)
                and isinstance(vxvv[0][0], units.Quantity)
            ):
                # Case where vxvv= [[R1,vR1,...],[R2,vR2,...]]
                # or [[ra1,dec1,...],[ra2,dec2,...]] with Quantities
                input_shape = (len(vxvv),)
                pdim = len(vxvv[0])
                stack = []
                for pp in range(pdim):
                    stack.append(
                        numpy.array(
                            [tvxvv[pp].to(vxvv[0][pp].unit).value for tvxvv in vxvv]
                        )
                        * vxvv[0][pp].unit
                    )
                vxvv = stack
                # Keep as list, is fine later...
            elif numpy.ndim(to_host(vxvv[0])) == 0:  # Scalar, so assume single object
                vxvv = [vxvv]
                input_shape = ()
                vxvv = numpy.array(to_host(vxvv))
            elif isinstance(vxvv[0], numpy.ndarray):
                input_shape = vxvv[0].shape
                vxvv = numpy.array(vxvv).T
            elif is_backend_array(vxvv[0]):  # [R, vR, ...] accessor outputs
                input_shape = tuple(vxvv[0].shape)
                vxvv = numpy.array(to_host(list(vxvv))).T
            else:
                input_shape = (len(vxvv),)
                try:
                    vxvv = numpy.array(to_host(vxvv))
                except ValueError:
                    raise_diffphasedim_error = True
            if (
                isinstance(vxvv, numpy.ndarray) and vxvv.dtype == "object"
            ) or raise_diffphasedim_error:
                # if diff. phasedim, object array is created
                raise RuntimeError(
                    "All individual orbits in an Orbit class must have the same phase-space dimensionality"
                )
        #: Tuple of Orbit dimensions
        self.shape = input_shape
        # Check that ro/zo/vo/solarmotion have the same shape as the vxvv inputs (if they are arrays)
        for attr in ["_ro", "_zo", "_vo"]:
            if (
                isinstance(self.__dict__[attr], numpy.ndarray)
                and self.__dict__[attr].ndim > 0
            ):
                if self.__dict__[attr].shape != self.shape:
                    raise RuntimeError(
                        f"{attr[1:]} must have the same shape as the input orbits for an array of orbits"
                    )
                else:
                    self.__dict__[attr] = self.__dict__[attr].flatten()
        if isinstance(self._solarmotion, numpy.ndarray) and self._solarmotion.ndim > 1:
            if self._solarmotion.shape[1:] != self.shape:
                raise RuntimeError(
                    "solarmotion must have the shape [3,...] where the ... matches the shape of the input orbits for an array of orbits"
                )
            else:
                self._solarmotion = self._solarmotion.reshape(
                    (
                        self._solarmotion.shape[0],
                        numpy.prod(self._solarmotion.shape[1:]),
                    )
                )
        if radec or lb:
            # vxvv is numpy bookkeeping: keep the sky->galactocentric chain on
            # numpy rather than the forced backend (which CUDA cannot read back)
            with _use_backend("numpy", force=True):
                self._setup_parse_vxvv(vxvv, radec, lb, uvw)
            if self._ic_backend is not None:
                # the backend IC is (ra, dec, ...): convert it on its namespace,
                # so gradients reach the sky coordinates
                ic = self._ic_backend
                xp = get_namespace(ic)
                flat = xp.reshape(ic, (-1, ic.shape[-1]))
                conv = self._sky_to_galcen(
                    xp.permute_dims(flat, (1, 0)), radec, lb, uvw
                )
                self._ic_backend = xp.reshape(
                    xp.permute_dims(conv, (1, 0)),
                    tuple(ic.shape[:-1]) + (conv.shape[0],),
                )
        else:
            self._setup_parse_vxvv(vxvv, radec, lb, uvw)
        # Check that we have a valid phase-space dim (often messed up by not
        # transposing the input array to the correct shape)
        if self.phasedim() < 2 or self.phasedim() > 6:
            if len(self.vxvv) > 1 and len(self.vxvv) < 7:
                raise RuntimeError(
                    f"Invalid phase-space dimension {self.phasedim():d} for {len(self.vxvv):d} objects; perhaps you meant to transpose the input?"
                )
            else:
                raise RuntimeError(
                    f"Invalid phase-space dimension: phasedim = {self.phasedim():d}, but should be between 2 and 6"
                )
        #: Total number of elements in the Orbit instance
        self.size = 1 if self.shape == () else len(self.vxvv)
        if self.dim() == 1:
            # For the 1D case, solar position/velocity is not used currently
            self._zo = None
            self._solarmotion = None

    # the named solar motions [-U, V, W] (km/s)
    _SOLARMOTIONS = {
        "hogg": [-10.1, 4.0, 6.7],
        "dehnen": [-10.0, 5.25, 7.17],
        "schoenrich": [-11.1, 12.24, 7.25],
    }

    @classmethod
    def _parse_solarmotion(cls, solarmotion):
        """The solar motion [-U, V, W] in km/s from 'hogg', 'dehnen',
        'schoenrich' (None is 'schoenrich'), or a value in km/s or a Quantity
        (also used by StreamTrack)"""
        if solarmotion is None:
            solarmotion = "schoenrich"
        if isinstance(solarmotion, str) and solarmotion.lower() in cls._SOLARMOTIONS:
            return numpy.array(cls._SOLARMOTIONS[solarmotion.lower()])
        return numpy.array(
            conversion.parse_velocity_kms(
                numpy.array(solarmotion)
                if isinstance(solarmotion, list)
                else solarmotion
            )
        )

    def _setup_parse_coordtransform(self, vxvv, ro, vo, zo, solarmotion, radec, lb):
        # Parse coordinate-transformation inputs with units
        ro = conversion.parse_length_kpc(ro)
        zo = conversion.parse_length_kpc(zo)
        vo = conversion.parse_velocity_kms(vo)
        # if vxvv is SkyCoord, preferentially use its ro and zo
        if _APY_COORD_LOADED and isinstance(vxvv, SkyCoord):
            if not _APY3:  # pragma: no cover
                raise ImportError(
                    "Orbit initialization using an astropy SkyCoord requires astropy >3.0"
                )
            # Print warning when SkyCoord doesn't come with values for galcen_distance, z_sun, and galcen_v_sun (issue #709)
            if (
                vxvv.z_sun is None
                or vxvv.galcen_distance is None
                or vxvv.galcen_v_sun is None
            ):
                apy_coordframe_warning = "Supplied SkyCoord does not contain ("
                apy_coordframe_warning_keywords = ""
                print_apy_coordframe_warning = 0
                print_apy_coordframe_warning_dict = {
                    "are": "is",
                    "these": "this",
                    "were": "was",
                    "values": "value",
                }
                if vxvv.galcen_distance is None and ro is None:
                    apy_coordframe_warning += "galcen_distance, "
                    apy_coordframe_warning_keywords += "ro, "
                    print_apy_coordframe_warning += 1
                if vxvv.z_sun is None and zo is None:
                    apy_coordframe_warning += "z_sun, "
                    apy_coordframe_warning_keywords += "zo, "
                    print_apy_coordframe_warning += 1
                if vxvv.galcen_v_sun is None and solarmotion is None:
                    apy_coordframe_warning += "galcen_v_sun, "
                    apy_coordframe_warning_keywords += "vo, solarmotion, "
                    print_apy_coordframe_warning += 1
                if print_apy_coordframe_warning:
                    if print_apy_coordframe_warning > 1:
                        print_apy_coordframe_warning_dict = {
                            "are": "are",
                            "these": "these",
                            "were": "were",
                            "values": "values",
                        }
                    warnings.warn(
                        apy_coordframe_warning[:-2]
                        + f") and {print_apy_coordframe_warning_dict['these']} {print_apy_coordframe_warning_dict['were']} not explicitly set in the Orbit initialization using the keywords ({apy_coordframe_warning_keywords[:-2]}); {print_apy_coordframe_warning_dict['these']} {print_apy_coordframe_warning_dict['are']} required for Orbit initialization; proceeding with default {print_apy_coordframe_warning_dict['values']}",
                        galpyWarning,
                    )
            if zo is None and not vxvv.z_sun is None:
                zo = vxvv.z_sun.to(units.kpc).value
            elif not vxvv.z_sun is None:
                if numpy.fabs(zo - vxvv.z_sun.to(units.kpc).value) > 1e-8:
                    raise ValueError(
                        "Orbit initialization's zo different from SkyCoord's z_sun; these should be the same for consistency"
                    )
            elif zo is None and not vxvv.galcen_distance is None:
                zo = 0.0
            if ro is None and not vxvv.galcen_distance is None:
                ro = numpy.sqrt(
                    vxvv.galcen_distance.to(units.kpc).value ** 2.0 - zo**2.0
                )
            elif (
                not vxvv.galcen_distance is None
                and numpy.fabs(
                    ro**2.0 + zo**2.0 - vxvv.galcen_distance.to(units.kpc).value ** 2.0
                )
                > 1e-10
            ):
                warnings.warn(
                    "Orbit's initialization normalization ro and zo are incompatible with SkyCoord's galcen_distance (should have galcen_distance^2 = ro^2 + zo^2)",
                    galpyWarning,
                )
        # If at this point ro/vo not set, use default from config
        if (_APY_COORD_LOADED and isinstance(vxvv, SkyCoord)) or radec or lb:
            if ro is None:
                ro = config.__config__.getfloat("normalization", "ro")
            if vo is None:
                vo = config.__config__.getfloat("normalization", "vo")
        # If at this point zo not set, use default
        if zo is None:
            zo = 0.0208
        # if vxvv is SkyCoord, preferentially use its solarmotion
        if (
            _APY_COORD_LOADED
            and isinstance(vxvv, SkyCoord)
            and not vxvv.galcen_v_sun is None
        ):
            # astropy < 8 exposes galcen_v_sun as a CartesianDifferential (.d_xyz);
            # astropy >= 8 (astropy/astropy#18362) as a CartesianRepresentation (.xyz)
            _galcen_v_sun = vxvv.galcen_v_sun
            sc_solarmotion = getattr(_galcen_v_sun, "d_xyz", None)
            if sc_solarmotion is None:
                sc_solarmotion = _galcen_v_sun.xyz
            sc_solarmotion = sc_solarmotion.to(units.km / units.s).value
            sc_solarmotion[0] = -sc_solarmotion[0]  # right->left
            sc_solarmotion[1] -= vo
            if solarmotion is None:
                solarmotion = sc_solarmotion
        # If at this point solarmotion not set, the default
        vsolar = self._parse_solarmotion(solarmotion)
        # If both vxvv SkyCoord with vsun and solarmotion set, check the same
        if (
            _APY_COORD_LOADED
            and isinstance(vxvv, SkyCoord)
            and not vxvv.galcen_v_sun is None
        ):
            if numpy.any(numpy.fabs(sc_solarmotion - vsolar) > 1e-8):
                raise ValueError(
                    "Orbit initialization's solarmotion parameter not compatible with SkyCoord's galcen_v_sun; these should be the same for consistency (this may be because you did not set vo; galcen_v_sun = solarmotion+vo for consistency)"
                )
        # Now store all coordinate-transformation parameters and save whether
        # ro/vo are set (they are considered to be set if they have been
        # determined at this point, even if they were not explicitly set
        if vo is None:
            self._vo = config.__config__.getfloat("normalization", "vo")
            self._voSet = False
        else:
            self._vo = vo
            self._voSet = True
        if ro is None:
            self._ro = config.__config__.getfloat("normalization", "ro")
            self._roSet = False
        else:
            self._ro = ro
            self._roSet = True
        self._zo = zo
        self._solarmotion = vsolar
        return None

    def _setup_parse_listofOrbits(self, vxvv, ro, vo, zo, solarmotion):
        # Only implement lists of scalar Orbit for now
        if not numpy.all([o.shape == () for o in vxvv]):
            raise RuntimeError(
                "Initializing an Orbit instance with a list of Orbit instances only supports lists of single Orbit instances"
            )
        # Need to check that coordinate-transformation parameters are
        # consistent between given orbits and between this instance's
        # initialization and the given orbits; if not explicitly given
        # for this instance, fall back onto list's parameters
        ros = numpy.array([o._ro for o in vxvv])
        vos = numpy.array([o._vo for o in vxvv])
        zos = numpy.array([o._zo for o in vxvv])
        solarmotions = numpy.array([o._solarmotion for o in vxvv])
        if numpy.any(numpy.fabs(ros - ros[0]) > 1e-10):
            raise RuntimeError(
                "All individual orbits given to an Orbit class when initializing with a list of Orbits must have the same ro unit-conversion parameter"
            )
        if numpy.any(numpy.fabs(vos - vos[0]) > 1e-10):
            raise RuntimeError(
                "All individual orbits given to an Orbit class when initializing with a list of Orbits must have the same vo unit-conversion parameter"
            )
        if not zos[0] is None and numpy.any(numpy.fabs(zos - zos[0]) > 1e-10):
            raise RuntimeError(
                "All individual orbits given to an Orbit class when initializing with a list of Orbits must have the same zo solar offset"
            )
        if not solarmotions[0] is None and numpy.any(
            numpy.fabs(solarmotions - solarmotions[0]) > 1e-10
        ):
            raise RuntimeError(
                "All individual orbits given to an Orbit class when initializing with a list of Orbits must have the same solar motion"
            )
        if self._roSet:
            if numpy.fabs(ros[0] - self._ro) > 1e-10:
                raise RuntimeError(
                    "All individual orbits given to an Orbit class must have the same ro unit-conversion parameter as used in the initialization call"
                )
        else:
            self._ro = vxvv[0]._ro
            self._roSet = vxvv[0]._roSet
        if self._voSet:
            if numpy.fabs(vos[0] - self._vo) > 1e-10:
                raise RuntimeError(
                    "All individual orbits given to an Orbit class must have the same vo unit-conversion parameter as used in the initialization call"
                )
        else:
            self._vo = vxvv[0]._vo
            self._voSet = vxvv[0]._voSet
        if not zo is None:
            if numpy.fabs(zos[0] - self._zo) > 1e-10:
                raise RuntimeError(
                    "All individual orbits given to an Orbit class must have the same zo solar offset parameter as used in the initialization call"
                )
        else:
            self._zo = vxvv[0]._zo
        if not solarmotion is None:
            if numpy.any(numpy.fabs(solarmotions[0] - self._solarmotion) > 1e-10):
                raise RuntimeError(
                    "All individual orbits given to an Orbit class must have the same solar motion as used in the initialization call"
                )
        else:
            self._solarmotion = vxvv[0]._solarmotion
        # shape of o.vxvv is (1,phasedim) due to internal storage
        return [list(o.vxvv[0]) for o in vxvv]

    def _sky_to_galcen(self, vxvv, radec, lb, uvw):
        """(phasedim, norb) sky coordinates (radec, or lb) -> galactocentric
        [R, vR, vT, z, vz, phi] (or [R, vR, vT, phi] for planar lb), on vxvv's
        namespace: a backend IC converts differentiably."""
        xp = get_namespace(vxvv) if is_backend_array(vxvv) else numpy
        dev = device_of(vxvv)

        def _c(v):  # per-orbit ro/vo/zo/solarmotion arrays onto vxvv's device
            if xp is numpy or not isinstance(v, numpy.ndarray):
                return v
            return asarray_on_device(xp, v, dev, dtype=vxvv.dtype)

        if radec:
            if _APY_LOADED and isinstance(vxvv[0], units.Quantity):
                ra, dec = vxvv[0].to(units.deg).value, vxvv[1].to(units.deg).value
            else:
                ra, dec = vxvv[0], vxvv[1]
            l, b = coords.radec_to_lb(ra, dec, degree=True, epoch=None).T
            _extra_rot = True
        elif len(vxvv) == 4:
            l, b = vxvv[0], xp.zeros_like(vxvv[0])
            _extra_rot = False
        else:
            l, b = vxvv[0], vxvv[1]
            _extra_rot = True
        if _APY_LOADED and isinstance(l, units.Quantity):
            l = l.to(units.deg).value
        if _APY_LOADED and isinstance(b, units.Quantity):
            b = b.to(units.deg).value
        if uvw:
            if _APY_LOADED and isinstance(vxvv[2], units.Quantity):
                X, Y, Z = coords.lbd_to_XYZ(
                    l, b, vxvv[2].to(units.kpc).value, degree=True
                ).T
            else:
                X, Y, Z = coords.lbd_to_XYZ(l, b, vxvv[2], degree=True).T
            vx = conversion.parse_velocity_kms(vxvv[3])
            vy = conversion.parse_velocity_kms(vxvv[4])
            vz = conversion.parse_velocity_kms(vxvv[5])
        else:
            if radec:
                if _APY_LOADED and isinstance(vxvv[3], units.Quantity):
                    pmra, pmdec = (
                        vxvv[3].to(units.mas / units.yr).value,
                        vxvv[4].to(units.mas / units.yr).value,
                    )
                else:
                    pmra, pmdec = vxvv[3], vxvv[4]
                pmll, pmbb = coords.pmrapmdec_to_pmllpmbb(
                    pmra, pmdec, ra, dec, degree=True, epoch=None
                ).T
                d, vlos = vxvv[2], vxvv[5]
            elif len(vxvv) == 4:
                pmll, pmbb = vxvv[2], xp.zeros_like(vxvv[2])
                d, vlos = vxvv[1], vxvv[3]
            else:
                pmll, pmbb = vxvv[3], vxvv[4]
                d, vlos = vxvv[2], vxvv[5]
            d = conversion.parse_length_kpc(d)
            vlos = conversion.parse_velocity_kms(vlos)
            if _APY_LOADED and isinstance(pmll, units.Quantity):
                pmll = pmll.to(units.mas / units.yr).value
            if _APY_LOADED and isinstance(pmbb, units.Quantity):
                pmbb = pmbb.to(units.mas / units.yr).value
            X, Y, Z, vx, vy, vz = coords.sphergal_to_rectgal(
                l, b, d, vlos, pmll, pmbb, degree=True
            ).T
        ro, vo, zo = (_c(v) for v in (self._ro, self._vo, self._zo))
        X, Y, Z = X / ro, Y / ro, Z / ro
        vx, vy, vz = vx / vo, vy / vo, vz / vo
        vsun = numpy.array(
            [
                self._solarmotion[0] / self._vo,
                1.0 + self._solarmotion[1] / self._vo,
                self._solarmotion[2] / self._vo,
            ]
        )
        vsun = _c(vsun)
        R, phi, z = coords.XYZ_to_galcencyl(
            X, Y, Z, Zsun=zo / ro, _extra_rot=_extra_rot
        ).T
        vR, vT, vz = coords.vxvyvz_to_galcencyl(
            vx,
            vy,
            vz,
            R,
            phi,
            z,
            vsun=vsun,
            Xsun=1.0,
            Zsun=zo / ro,
            galcen=True,
            _extra_rot=_extra_rot,
        ).T
        pack = numpy.array if xp is numpy else xp.stack
        if lb and len(vxvv) == 4:
            return pack([R, vR, vT, phi])
        return pack([R, vR, vT, z, vz, phi])

    def _setup_parse_vxvv(self, vxvv, radec, lb, uvw):
        if _APY_COORD_LOADED and isinstance(vxvv, SkyCoord):
            galcen_v_sun = coordinates.CartesianDifferential(
                numpy.array(
                    [
                        -self._solarmotion[0],
                        self._solarmotion[1] + self._vo,
                        self._solarmotion[2],
                    ]
                )
                * units.km
                / units.s
            )
            gc_frame = coordinates.Galactocentric(
                galcen_distance=numpy.sqrt(self._ro**2.0 + self._zo**2.0) * units.kpc,
                z_sun=self._zo * units.kpc,
                galcen_v_sun=galcen_v_sun,
            )
            vxvvg = vxvv.transform_to(gc_frame)
            if _APY_GE_31:
                vxvvg.representation_type = "cylindrical"
            else:  # pragma: no cover
                vxvvg.representation = "cylindrical"
            R = vxvvg.rho.to(units.kpc).value / self._ro
            phi = numpy.pi - vxvvg.phi.to(units.rad).value
            z = vxvvg.z.to(units.kpc).value / self._ro
            try:
                vR = vxvvg.d_rho.to(units.km / units.s).value / self._vo
            except TypeError:
                raise TypeError(
                    "SkyCoord given to Orbit initialization does not have velocity data, which is required to setup an Orbit"
                )
            vT = (
                -(vxvvg.d_phi * vxvvg.rho)
                .to(units.km / units.s, equivalencies=units.dimensionless_angles())
                .value
                / self._vo
            )
            vz = vxvvg.d_z.to(units.km / units.s).value / self._vo
            vxvv = numpy.array([R, vR, vT, z, vz, phi])
            # Make sure radec and lb are False (issue #402)
            radec = False
            lb = False
        elif not isinstance(vxvv, (list, tuple)):
            vxvv = vxvv.T  # (norb,phasedim) --> (phasedim,norb) easier later
        if not (_APY_COORD_LOADED and isinstance(vxvv, SkyCoord)) and (radec or lb):
            vxvv = self._sky_to_galcen(vxvv, radec, lb, uvw)
        # Parse vxvv if it consists of Quantities
        if _APY_LOADED and isinstance(vxvv[0], units.Quantity):
            # Need to set ro and vo, default if not specified, so need to
            # turn them on
            self._roSet = True
            self._voSet = True
            new_vxvv = [
                vxvv[0].to(vxvv_units[0]).value / self._ro,
                vxvv[1].to(vxvv_units[1]).value / self._vo,
            ]
            if len(vxvv) > 2:
                new_vxvv.append(vxvv[2].to(vxvv_units[2]).value / self._vo)
            if len(vxvv) == 4:
                new_vxvv.append(vxvv[3].to(vxvv_units[5]).value)
            elif len(vxvv) > 4:
                new_vxvv.append(vxvv[3].to(vxvv_units[3]).value / self._ro)
                new_vxvv.append(vxvv[4].to(vxvv_units[4]).value / self._vo)
                if len(vxvv) == 6:
                    new_vxvv.append(vxvv[5].to(vxvv_units[5]).value)
            vxvv = numpy.array(new_vxvv)
        # (phasedim,norb) --> (norb,phasedim) again and store
        self.vxvv = vxvv.T
        return None

    @classmethod
    def from_name(cls, *args, **kwargs):
        """
        Construct an orbit from the name of an object or a list of names.

        Objects that are not in galpy's list of known objects are looked up in SIMBAD through astroquery, on the mirror configured there (``astroquery.simbad.conf.server``) or, when that one cannot be reached, on the other SIMBAD mirrors that astroquery knows.

        Parameters
        ----------
        name : str or list
            The name of the object or list of names. When loading a collection of objects (like 'mwglobularclusters'), lists are not allowed.
        ro : float or Quantity, optional
            Distance from vantage point to Galactic center (kpc).
        vo : float or Quantity, optional
            Circular velocity at ro (km/s; can be Quantity).
        zo : float or Quantity, optional
            Offset toward the NGP of the Sun wrt the plane in kpc; default = 20.8 pc from Bennett & Bovy 2019).
        solarmotion : str, numpy.ndarray or Quantity, optional
            Solar motion. Can be 'hogg' or 'dehnen', or 'schoenrich', or value in [-U,V,W] in km/s.

        Returns
        -------
        Orbit
            An orbit containing the phase space coordinates of the named object.

        Notes
        -----
        - 2018-07-15: Written - Mathew Bub (UofT)
        - 2019-05-21: Generalized to multiple objects and incorporated into Orbits - Bovy (UofT)
        - 2026-10-28: Fall back on the other SIMBAD mirrors when the configured one cannot be reached - Bovy (UofT)

        """
        if not _APY_LOADED:  # pragma: no cover
            raise ImportError("astropy needs to be installed to use Orbit.from_name")
        _load_named_objects()
        _update_keys_named_objects()
        # Stack coordinate-transform parameters, so they can be changed...
        obs = numpy.array(
            [
                kwargs.get("ro", None),
                kwargs.get("vo", None),
                kwargs.get("zo", None),
                kwargs.get("solarmotion", None),
            ],
            dtype="object",
        )
        if len(args) > 1:
            name = [*args]
        elif isinstance(args[0], list):
            name = args[0]
        else:
            this_name = _named_objects_key_formatting(args[0])
            if this_name in _known_objects["_collections"].keys():
                name = _known_objects["_collections"][this_name]
            else:
                name = args[0]
        if isinstance(name, str):
            out = cls(
                vxvv=_from_name_oneobject(name, obs),
                radec=True,
                ro=obs[0],
                vo=obs[1],
                zo=obs[2],
                solarmotion=obs[3],
            )
        else:  # assume list
            all_vxvv = []
            for tname in name:
                all_vxvv.append(_from_name_oneobject(tname, obs))
            out = cls(
                vxvv=all_vxvv,
                radec=True,
                ro=obs[0],
                vo=obs[1],
                zo=obs[2],
                solarmotion=obs[3],
            )
        # ndmin=1 matches numpy.char.array's scalar->1-d promotion (name may be a
        # single string), so the name property's shape_wrapper indexing still works.
        out._name = numpy.array(name, ndmin=1)
        return out

    @property
    @shapeDecorator
    def name(self):
        return self._name

    @classmethod
    def from_fit(
        cls,
        init_vxvv,
        vxvv,
        vxvv_err=None,
        pot=None,
        radec=False,
        lb=False,
        customsky=False,
        lb_to_customsky=None,
        pmllpmbb_to_customsky=None,
        tintJ=10,
        ntintJ=1000,
        integrate_method="dopr54_c",
        ro=None,
        vo=None,
        zo=None,
        solarmotion=None,
        disp=False,
    ):
        """
        Initialize an Orbit using a fit to data.

        Parameters
        ----------
        init_vxvv : numpy.ndarray
            Initial guess for the fit (same representation [e.g.,radec=True] as vxvv data, except when customsky, then init_vxvv is assumed to be ra,dec).
        vxvv : numpy.ndarray
            [:,6] array of positions and velocities along the orbit (if not lb=True or radec=True, these need to be in natural units [/ro,/vo], cannot be Quantities).
        vxvv_err : numpy.ndarray, optional
            [:,6] array of errors on positions and velocities along the orbit (if None, these are set to 0.01) (if not lb=True or radec=True, these need to be in natural units [/ro,/vo], cannot be Quantities).
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…), optional
            Gravitational field to integrate orbits in.

        radec : bool, optional
            If set, treat input as being in ICRS coordinates [ra,dec,d,mu_ra, mu_dec,vlos] in [deg,deg,kpc,mas/yr,mas/yr,km/s] (mu_ra = mu_ra * cos dec).
        lb : bool, optional
            If set, treat input as being in Galactic coordinates (l,b,d,mu_l, mu_b, vlos) in [deg,deg,kpc,mas/yr,mas/yr,km/s) (mu_l = mu_l * cos b).
        customsky : bool, optional
            If True, input vxvv and vxvv_err are [custom long,custom lat,d,mu_customll, mu_custombb,vlos] in [deg,deg,kpc,mas/yr,mas/yr,km/s] (mu_ll = mu_ll * cos lat) where custom longitude and custom latitude are a custom set of sky coordinates (e.g., ecliptic) and the proper motions are also expressed in these coordinates; you need to provide the functions lb_to_customsky and pmllpmbb_to_customsky to convert to the custom sky coordinates (these should have the same inputs and outputs as lb_to_radec and pmllpmbb_to_pmrapmdec); the attributes of the current Orbit are used to convert between these coordinates and Galactocentric coordinates.
        lb_to_customsky : function, optional
            Function that converts l,b,degree=False to the custom sky coordinates (like lb_to_radec); needs to be given when customsky=True.
        pmllpmbb_to_customsky : function, optional
            Function that converts pmll,pmbb,l,b,degree=False to proper motions in the custom sky coordinates (like pmllpmbb_to_pmrapmdec); needs to be given when customsky=True.

        tintJ : float, optional
            Time to integrate orbits for fitting the orbit (can be Quantity).
        ntintJ : int, optional
            Number of time-integration points.
        integrate_method : str, optional
            Integration method to use (default: 'dopr54_c'; see galpy.orbit.Orbit.integrate).

        ro : float or Quantity, optional
            Distance from vantage point to Galactic center (kpc).
        vo : float or Quantity, optional
            Circular velocity at ro (km/s; can be Quantity).
        zo : float or Quantity, optional
            Offset toward the NGP of the Sun wrt the plane in pc; default = 20.8 pc from Bennett & Bovy 2019).
        solarmotion : str, numpy.ndarray or Quantity, optional
            'hogg' or 'dehnen', or 'schoenrich', or value in [-U,V,W] in km/s.

        disp : bool, optional
            Display the optimizer's convergence message.

        Returns
        -------
        Orbit
            An orbit that is the best fit to the given data.

        Notes
        -----
        - 2014-06-17 - Written - Bovy (IAS)
        - 2019-05-22 - Incorporated into new Orbit class as from_fit -  Bovy (UofT)

        See Also
        --------
        galpy.orbit.Orbit.integrate

        """
        pot = _check_potential_list_and_deprecate(pot)
        # Setup Orbit instance for initialization to, among other things,
        # parse the coordinate-transformation keywords
        init_orbit = cls(
            init_vxvv,
            radec=radec or customsky,
            lb=lb,
            ro=ro,
            vo=vo,
            zo=zo,
            solarmotion=solarmotion,
        )
        _check_potential_dim(init_orbit, pot)
        _check_consistent_units(init_orbit, pot)
        if radec or lb or customsky:
            obs, ro, vo = _parse_radec_kwargs(
                init_orbit,
                {"ro": init_orbit._ro, "vo": init_orbit._vo},
                vel=True,
                dontpop=True,
            )
        else:
            obs, ro, vo = None, None, None
        if customsky and (lb_to_customsky is None or pmllpmbb_to_customsky is None):
            raise OSError(
                "if customsky=True, the functions lb_to_customsky and pmllpmbb_to_customsky need to be given"
            )
        new_vxvv, maxLogL = _fit_orbit(
            init_orbit,
            vxvv,
            vxvv_err,
            pot,
            radec=radec,
            lb=lb,
            customsky=customsky,
            lb_to_customsky=lb_to_customsky,
            pmllpmbb_to_customsky=pmllpmbb_to_customsky,
            tintJ=tintJ,
            ntintJ=ntintJ,
            integrate_method=integrate_method,
            ro=ro,
            vo=vo,
            obs=obs,
            disp=disp,
        )
        # Setup with these new initial conditions
        return cls(new_vxvv, ro=ro, vo=vo, zo=zo, solarmotion=solarmotion)

    def __len__(self):
        return 1 if self.shape == () else self.shape[0]

    def dim(self):
        """
        Return the dimension of the Orbit.

        Returns
        -------
        int
            Dimension of the orbit.

        Notes
        -----
        - 2011-02-03 - Written - Bovy (NYU)
        """
        pdim = self.phasedim()
        if pdim == 2:
            return 1
        elif pdim == 3 or pdim == 4:
            return 2
        elif pdim == 5 or pdim == 6:
            return 3

    def phasedim(self):
        """
        Return the phase-space dimension of the problem.

        Returns
        -------
        int
            Phase-space dimension (2 for 1D, 3 for 2D-axi, 4 for 2D, 5 for 3D-axi, 6 for 3D).

        Notes
        -----
        - 2018-12-20: Written by Bovy (UofT).

        """
        return self.vxvv.shape[-1]

    def __getattr__(self, name):
        """
        Get or evaluate an attribute for this Orbit instance.

        Parameters
        ----------
        name : str
            Name of the attribute.

        Returns
        -------
        function or list
            If the attribute is callable, a function to evaluate the attribute for each Orbit; otherwise a list of attributes.

        Notes
        -----
        - 2018-10-13 - Written - Mathew Bub (UofT)
        - 2019-02-28 - Implement all plotting function - Bovy (UofT)

        """
        # Catch all plotting functions
        if "plot" in name:

            def _plot(*args, **kwargs):
                kwargs["d1"] = kwargs.get("d1", "t")
                kwargs["d2"] = name.split("plot")[1]
                if ("E" in kwargs["d2"] or kwargs["d2"] == "Jacobi") and kwargs.pop(
                    "normed", False
                ):
                    kwargs["d2"] += "norm"
                return self.plot(*args, **kwargs)

            # Assign documentation
            if "E" in name or "Jacobi" in name:
                Estring = """pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…), optional
                Gravitational field to use. Default is the gravitational field used to integrate the orbit.
            normed : bool, optional
                if set, plot {quant}(t)/{quant}(0) rather than {quant}(t)
            """.format(quant=name.split("plot")[1])
            else:
                Estring = ""
            _plot.__doc__ = """Plot {quant}(t) along the orbit.

            Parameters
            ----------
            d1 : str or callable, optional
                First dimension to plot. Can be a string ('x', 'y', 'R', 'vR', 'vT', 'z', 'vz', ...), an expression like 'R*vR', or a user-defined function of time (e.g., lambda t: o.R(t) for R). Default is determined by the number of dimensions in the orbit.
            {Estring}ro : float or Quantity, optional
                Physical scale in kpc for distances to use to convert. Default is object-wide default.
            vo : float or Quantity, optional
                Physical scale in km/s for velocities to use to convert. Default is object-wide default.
            use_physical : bool, optional
                Use to override object-wide default for using a physical scale for output.
            *args : optional
                Additional arguments to pass to galpy.util.plot.plot.
            **kwargs : optional
                Additional keyword arguments to pass to galpy.util.plot.plot.

            Returns
            -------
            None
                Sends plot to output device.

            Notes
            -----
            - 2019-04-13 - Written - Bovy (UofT)

            """.format(quant=name.split("plot")[1], Estring=Estring)
            return _plot
        else:
            raise AttributeError(
                "'{}' object has no attribute '{}'".format(
                    self.__class__.__name__, name
                )
            )

    def __getitem__(self, key):
        """
        Get a subset of this instance's orbits.

        Parameters
        ----------
        key : slice
            The slice of the orbits to get.

        Returns
        -------
        Orbit
            A new Orbit instance with the subset of orbits.

        Notes
        -----
        - 2018-12-31: Written by Bovy (UofT).

        """
        indx_array = numpy.arange(self.size).reshape(self.shape)
        indx_array = indx_array[key]
        flat_indx_array = indx_array.flatten()
        orbits_list = self.vxvv[flat_indx_array]
        # Transfer new shape
        shape_kwargs = {}
        shape_kwargs["shape"] = indx_array.shape
        # Transfer physical
        physical_kwargs = {}
        physical_kwargs["_roSet"] = self._roSet
        physical_kwargs["_voSet"] = self._voSet
        physical_kwargs["_ro"] = self._ro
        physical_kwargs["_vo"] = self._vo
        physical_kwargs["_zo"] = self._zo
        physical_kwargs["_solarmotion"] = self._solarmotion
        physical_indx = (
            flat_indx_array[0] if indx_array.shape == () else flat_indx_array
        )
        for attr in ["_ro", "_vo", "_zo"]:
            if numpy.ndim(physical_kwargs[attr]) > 0:
                physical_kwargs[attr] = physical_kwargs[attr][physical_indx]
        if numpy.ndim(self._solarmotion) > 1:
            physical_kwargs["_solarmotion"] = numpy.take(
                self._solarmotion, physical_indx, axis=1
            )
        # Also transfer all attributes related to integration
        if hasattr(self, "orbit"):
            integrate_kwargs = {}
            # Single vs. individual time arrays
            if len(self.t.shape) < len(self.orbit.shape) - 1:
                integrate_kwargs["t"] = self.t
            else:
                integrate_kwargs["t"] = self.t[flat_indx_array]
            integrate_kwargs["_integrate_t_asQuantity"] = self._integrate_t_asQuantity
            integrate_kwargs["orbit"] = copy.deepcopy(self.orbit[flat_indx_array])
            integrate_kwargs["_pot"] = self._pot
        else:
            integrate_kwargs = None
        # Other things to transfer
        misc_kwargs = {}
        if hasattr(self, "_name"):
            misc_kwargs["_name"] = self._name[flat_indx_array]
        return self._from_slice(
            orbits_list, integrate_kwargs, shape_kwargs, physical_kwargs, misc_kwargs
        )

    @classmethod
    def _from_slice(
        cls, orbits_list, integrate_kwargs, shape_kwargs, physical_kwargs, misc_kwargs
    ):
        out = cls(vxvv=orbits_list)
        # Set shape
        out.shape = shape_kwargs["shape"]
        # Transfer attributes related to physical
        for kw in physical_kwargs:
            out.__dict__[kw] = physical_kwargs[kw]
        # Also transfer all attributes related to integration
        if not integrate_kwargs is None:
            for kw in integrate_kwargs:
                out.__dict__[kw] = integrate_kwargs[kw]
        # Transfer miscellaneous attributes
        for kw in misc_kwargs:
            out.__dict__[kw] = misc_kwargs[kw]
        return out

    def reshape(self, newshape):
        """
        Change the shape of the Orbit instance.

        Parameters
        ----------
        newshape : int or tuple of ints
            New shape (see numpy.reshape).

        Returns
        -------
        None
            Re-shaping is done in-place.

        Notes
        -----
        - 2019-03-20: Written by Bovy (UofT).

        """
        # We reshape a dummy numpy array to use numpy.reshape's parsing
        dummy = numpy.empty(self.shape)
        try:
            dummy = dummy.reshape(newshape)
        except ValueError:
            raise (
                ValueError(
                    "cannot reshape Orbit of shape %s into shape %s"
                    % (self.shape, newshape)
                )
            ) from None
        self.shape = dummy.shape
        return None

    ############################ CUSTOM IMPLEMENTED ORBIT FUNCTIONS################
    def turn_physical_off(self):
        """
        Turn off automatic returning of outputs in physical units.

        Parameters
        ----------
        None

        Returns
        -------
        None

        Notes
        -----
        - 2019-02-28 - Written - Bovy (UofT)

        """
        self._roSet = False
        self._voSet = False
        return None

    def turn_physical_on(self, ro=None, vo=None):
        """
        Turn on automatic returning of outputs in physical units.

        Parameters
        ----------
        ro : float, Quantity or bool, optional
            Physical scale in kpc for distances to use to convert. If False, do not set.
        vo : float, Quantity or bool, optional
            Physical scale for velocities in km/s to use to convert. If False, do not set.

        Returns
        -------
        None

        Notes
        -----
        - 2019-02-28: Written by Bovy (UofT).
        - 2020-04-22: Don't turn on a parameter when it is False - Bovy (UofT).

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

    @staticmethod
    def check_integrator(method, no_symplec=False, allow_c_symplec=False):
        valid_methods = [
            "odeint",
            "leapfrog",
            "dop853",
            "leapfrog_c",
            "symplec4_c",
            "symplec6_c",
            "rk4_c",
            "rk6_c",
            "dopr54_c",
            "dop853_c",
            "ias15_c",
        ]
        if no_symplec:
            # The pure-Python leapfrog and ias15_c have no variational (dxdv)
            # path; the C symplectic integrators (leapfrog_c/symplec4_c/
            # symplec6_c) do, so integrate_dxdv keeps them via allow_c_symplec.
            symplec_methods = [
                "leapfrog",
                "ias15_c",  # practically speaking, ias15 has the same limitations as symplectic integrators in galpy
            ]
            if not allow_c_symplec:
                symplec_methods += ["leapfrog_c", "symplec4_c", "symplec6_c"]
            [valid_methods.remove(symplec_method) for symplec_method in symplec_methods]
        if method.lower() not in valid_methods:
            raise ValueError(f"{method:s} is not a valid `method`")
        return None

    @staticmethod
    def _check_method_c_compatible(method, pot):
        if "_c" in method:
            if not ext_loaded or not _check_c(pot):
                if "leapfrog" in method or "symplec" in method:
                    method = "leapfrog"
                else:
                    method = "odeint"
                if not ext_loaded:  # pragma: no cover
                    warnings.warn(
                        "Cannot use C integration because C extension not loaded (using %s instead)"
                        % (method),
                        galpyWarning,
                    )
                else:
                    warnings.warn(
                        "Cannot use C integration because some of the potentials are not implemented in C (using %s instead)"
                        % (method),
                        galpyWarning,
                    )
        return method

    @staticmethod
    def _check_method_dissipative_compatible(method, pot):
        # symplectic integration needs forces that derive from a potential, which
        # some dissipative forces do (NonInertialFrameForce without rotation)
        if not _isConservative(pot) and ("leapfrog" in method or "symplec" in method):
            if "_c" in method:
                method = "dopr54_c"
            else:
                method = "odeint"
            warnings.warn(
                "Cannot use symplectic integration because some of the included forces do not derive from a potential (using non-symplectic integrator %s instead)"
                % (method),
                galpyWarning,
            )
        return method

    @staticmethod
    def _check_array_evenlyspaced(t, method):  # for ODE integrators
        if method in ["odeint", "dop853", "dop853_c"]:
            return True
        else:
            diffs = numpy.diff(t, axis=-1)
            return numpy.all(
                numpy.isclose(diffs, numpy.expand_dims(diffs[..., 0], axis=-1))
            )

    @staticmethod
    def _compare_potentials(p1, p2):
        """Compare two potentials, handling planar wrappers."""
        if type(p1) is not type(p2):
            return False
        if hasattr(p1, "_Pot") and hasattr(p2, "_Pot"):
            # This is a wrapper, compare the underlying potential
            return p1._Pot == p2._Pot
        else:
            return p1 == p2

    def _should_continue_integration(self, t, pot):
        """
        Check if the new integration should continue from a previous integration.

        Returns
        -------
        tuple
            (should_continue, is_forward, pot_changed) where should_continue is True
            if we should continue the integration, is_forward indicates the direction,
            and pot_changed indicates if the potential has changed.
        """
        # Check if continuation is disabled or orbit has not been integrated before
        if (
            hasattr(self, "_cannot_continue_integration")
            and self._cannot_continue_integration
        ):
            return False, True, False
        if not hasattr(self, "t") or not hasattr(self, "_pot"):
            return False, True, False
        # Continuation is not supported for per-orbit time arrays (either the
        # new t is per-orbit, or the stored self.t is from a previous per-orbit
        # integration — the time-comparison logic below assumes a shared 1D t).
        if numpy.ndim(t) > 1 or numpy.ndim(self.t) > 1:
            return False, True, False

        # Check if potentials are the same
        pot_changed = False

        # Convert to lists for uniform handling
        pot_list = list(pot) if isinstance(pot, CompositePotential) else [pot]
        old_pot_list = (
            list(self._orig_pot)
            if isinstance(self._orig_pot, CompositePotential)
            else [self._orig_pot]
        )

        # Check if list lengths differ
        if len(pot_list) != len(old_pot_list):
            pot_changed = True
        else:
            # Compare element by element
            for p1, p2 in zip(pot_list, old_pot_list):
                if not self._compare_potentials(p1, p2):
                    pot_changed = True
                    break

        # Determine if we should continue and in which direction
        should_continue = False
        is_forward = True

        # Check if new time array continues from end of previous (forward)
        if numpy.isclose(t[0], self.t[-1]):
            # Check direction is consistent (both increasing or both decreasing)
            old_direction = self.t[-1] > self.t[0]
            new_direction = t[-1] > t[0] if len(t) > 1 else old_direction
            if old_direction == new_direction:
                should_continue = True
                is_forward = True

        # Check if new time array continues from start of previous (backward)
        elif numpy.isclose(t[0], self.t[0]):
            # Check direction is opposite
            old_direction = self.t[-1] > self.t[0]
            new_direction = t[-1] > t[0] if len(t) > 1 else (not old_direction)
            if old_direction != new_direction:
                should_continue = True
                is_forward = False

        return should_continue, is_forward, pot_changed

    def _calculate_dynamical_time(self, pot, r_init):
        """
        Calculate the dynamical time at the initial position.

        Parameters
        ----------
        pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
            The gravitational potential(s).
        r_init : float
            Initial spherical radius.

        Returns
        -------
        float
            Dynamical time at the initial position.

        Raises
        ------
        ValueError
            If dynamical time cannot be calculated (all methods fail).

        Notes
        -----
        - First tries to use pot.tdyn(r) for the potential
        - Then falls back to 2π·r/vcirc if tdyn fails
        - Handles non-axisymmetric potentials that don't support tdyn
        """
        # Try to calculate tdyn with full potential first
        tdyn = 0.0
        try:
            return pot.tdyn(r_init, use_physical=False)
        except (NotImplementedError, AttributeError, TypeError):
            # If the full potential doesn't support tdyn, try with individual components
            for p in pot:
                try:
                    tdyn += 1.0 / p.tdyn(r_init, use_physical=False) ** 2.0
                except (NotImplementedError, AttributeError, TypeError):
                    pass
            tdyn = numpy.sqrt(1.0 / to_host(tdyn)) if tdyn > 0.0 else 0.0
        if tdyn > 0.0:
            return tdyn
        # If all fail, fallback to vcirc -- but only where a circular velocity is
        # DEFINED. vcirc exists on a non-axisymmetric potential and raises from
        # inside (TypeError on a None force), which the except below used to
        # absorb. Under a traced backend that TypeError surfaces as the
        # framework's own error (torch._dynamo TorchRuntimeError), which no
        # except clause here catches, so the ValueError below never got raised.
        # Feature-detect instead of probing: ask whether the potential is
        # axisymmetric rather than calling and catching.
        vc = 0.0
        if not _isNonAxi(pot):
            try:
                vc = pot.vcirc(r_init, use_physical=False)
            except (NotImplementedError, AttributeError, TypeError):
                vc = 0.0
        if not vc > 0.0:
            # A non-axisymmetric COMBINATION can still contain axisymmetric
            # components that do define a circular velocity, so fall back to
            # summing those -- skipping the non-axisymmetric ones by predicate
            # rather than by calling them and catching.
            vc2 = 0.0
            for p in pot if hasattr(pot, "__iter__") else [pot]:
                if _isNonAxi(p):
                    continue
                try:
                    vc2 += p.vcirc(r_init, use_physical=False) ** 2.0
                except (NotImplementedError, AttributeError, TypeError):
                    pass
            vc = numpy.sqrt(to_host(vc2))
        if vc > 0.0:
            return 2.0 * numpy.pi * r_init / vc

        # If nothing works, raise error
        raise ValueError(
            "Cannot calculate dynamical time: potential does not support tdyn() "
            "and fallback to vcirc failed. This may occur with non-axisymmetric "
            "potentials or potentials without these methods implemented."
        )

    def _generate_auto_time_array(self, pot, N_tdyn=10):
        """
        Generate automatic time array for integration.

        Parameters
        ----------
        pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
            The gravitational potential(s).
        N_tdyn : int, optional
            Number of dynamical times to integrate (can be negative for backward integration).
            Default is 5.

        Returns
        -------
        numpy.ndarray
            Time array from 0 to N×tdyn with 101 points per dynamical time.

        Raises
        ------
        ValueError
            If orbit is 1D (not supported), r=0, or dynamical time cannot be calculated.

        Notes
        -----
        - For 2D orbits, uses r = R (cylindrical radius)
        - For 3D orbits, uses r = sqrt(R² + z²) (spherical radius)
        - For multiple orbits, uses max(r) for conservative time period
        - Generates 101 points per dynamical time
        """
        # Check if orbit is 1D (not supported)
        if self.dim() == 1:
            raise ValueError(
                "Automatic time determination is not supported for 1D orbits. "
                "Please provide an explicit time array."
            )

        # Get initial spherical radius
        if self.dim() == 2:
            # For 2D orbits, r = R (first component of vxvv)
            r_init = self.R(use_physical=False)
        else:
            # For 3D orbits, r = sqrt(R² + z²)
            r_init = self.r(use_physical=False)

        # For multiple orbits, use max radius for conservative time period
        r_init = float(numpy.amax(numpy.atleast_1d(to_host(r_init))))

        # Handle edge case: r ≈ 0
        if r_init < 1e-10:
            raise ValueError(
                "Cannot determine automatic integration time for orbit at r ≈ 0. "
                "Please provide an explicit time array."
            )

        # Calculate dynamical time
        tdyn_val = self._calculate_dynamical_time(pot, r_init)

        # Generate time array: 101 points per dynamical time,
        # negative N is okay to integrate backwards
        n_points = 101 * abs(N_tdyn) + 1

        # (numpy >= 2.6 does not take a torch tensor)
        return numpy.linspace(
            0, N_tdyn * numpy.asarray(to_host(tdyn_val))[()], n_points
        )

    @float64_default_if_torch_args
    def _integrate_impl(
        self,
        t,
        pot,
        method="symplec4_c",
        progressbar=True,
        dt=None,
        numcores=_NUMCORES,
        force_map=False,
        rtol=None,
        atol=None,
        inbackend_kwargs=None,
    ):
        """
        Core implementation of orbit integration.

        This is the actual integration logic, called by all dispatch variants
        of the integrate() method.

        Parameters are the same as integrate().
        """
        # Parse Quantity output times up-front. A Quantity is always concrete
        # (never a traced backend array), so handling it before the in-backend
        # dispatch is safe for jax/torch too and keeps Quantity parsing in ONE
        # place -- _integrate_inbackend then only ever sees numpy/backend times (a
        # traced backend-array t is not a Quantity, so it is left untouched here).
        if _APY_LOADED and isinstance(t, units.Quantity):
            self._integrate_t_asQuantity = True
            t = conversion.parse_time(t, ro=self._ro, vo=self._vo)
        else:
            self._integrate_t_asQuantity = False
        # In-backend differentiable ODE integrators (jax->diffrax, torch->
        # torchdiffeq / torchode). Intercept BEFORE check_integrator (which would reject
        # these names) and before any numpy coercion of t / the IC, so the
        # entire numpy/C/scipy path below is dead code for these methods and
        # byte-identical for every existing method.
        # A differentiated potential parameter with a numpy IC (Python floats, or a
        # list IC under a forced backend): lift the IC onto the parameter's backend
        # so the differentiable routes below take it, rather than the numpy/C path
        # dropping the parameter's gradient.
        # a traced or grad-tracking parameter (the C-STM carries d/d(IC) only)
        _dparam = param_grad_array(pot)
        # ... and so does any backend parameter (a backend input makes a backend
        # orbit); only a differentiated one must avoid the C-STM below
        _bparam = (
            _dparam
            if _dparam is not None or forced_backend() is not None
            else param_grad_array(pot, any_backend=True)
        )
        if _bparam is not None and getattr(self, "_ic_backend", None) is None:
            self._ic_backend = like(
                _bparam, self.vxvv.reshape(self.shape + self.vxvv.shape[-1:])
            )
        if method.lower() in ("diffrax", "torchdiffeq", "torchode") or (
            method.lower() in _INBACKEND_SYMPLECTIC
        ):
            # the same list check every other method gets below
            pot = _check_potential_list_and_deprecate(pot)
            if _APY_LOADED and isinstance(dt, units.Quantity):
                dt = conversion.parse_time(dt, ro=self._ro, vo=self._vo)
            return self._integrate_backend_continued(
                lambda: self._integrate_inbackend(
                    t, pot, method, rtol, atol, inbackend_kwargs, dt=dt
                ),
                t,
                pot,
            )
        # Differentiable FAST-C path: a jax/torch IC + a dxdv-capable C integrator
        # routes through the variational state-transition matrix (jax.custom_vjp /
        # torch.autograd.Function), so getOrbit()/accessors are backend arrays
        # differentiable w.r.t. the IC. A 6D orbit whose potential has the full C
        # 3D Hessian uses the C-STM; otherwise (or non-6D) it falls back to the
        # in-backend ODE solver (still differentiable). numpy/list ICs have
        # _ic_backend is None and are untouched -> the numpy/C path is unchanged.
        ic_backend = getattr(self, "_ic_backend", None)
        _plain_c = False  # a C-STM-eligible concrete IC: the plain C path below
        if ic_backend is not None:
            from ..backend._reference.inbackend_stm import (
                _C_RK_METHODS,
                _C_SYMPLEC_METHODS,
            )

            if _dparam is not None and method.lower() not in (
                _C_RK_METHODS + _C_SYMPLEC_METHODS
            ):
                raise ValueError(
                    f"method='{method}' integrates in numpy, which cannot carry the "
                    "gradient of a differentiated potential parameter; use one of "
                    "the C methods rk4_c, rk6_c, dopr54_c, dop853_c, leapfrog_c, "
                    "symplec4_c or symplec6_c (which then integrate in the backend), "
                    "or method='diffrax' (jax) / 'torchdiffeq' (torch)"
                )

            # Runge-Kutta dxdv methods auto-route for ANY backend IC; a CONCRETE one
            # that the C-STM would take integrates with the plain C integrator
            # below instead (nothing can differentiate it, so its STM would go
            # unused). Symplectic dxdv methods (incl. galpy's DEFAULT symplec4_c)
            # route ONLY for a grad-tracking IC: a CONCRETE backend IC has real
            # values in self.vxvv and keeps the numpy/C path below, so a
            # forced-backend internal default-method integration is never silently
            # rerouted to the C-STM (bit #1094). A grad-tracking IC has no concrete
            # values to integrate on numpy, so it needs the differentiable C-STM --
            # which supports the symplectic dxdv integrators via the per-column
            # drift/kick tangent maps (the alternative for these was to raise below).
            _ml = method.lower()
            _concrete = getattr(self, "_ic_backend_concrete", True)
            # A differentiated parameter or t routes every dxdv method: the numpy/C
            # path would drop its gradient.
            _tgrad = under_jax_trace(t) or requires_backend_grad(t)
            if _ml in _C_RK_METHODS or (
                _ml in _C_SYMPLEC_METHODS
                and (not _concrete or _dparam is not None or _tgrad)
            ):
                _potl = _check_potential_list_and_deprecate(pot)
                _inbk = inbackend_ode_method(get_namespace(ic_backend))
                # C-STM eligibility by phase-space dim: 6D needs the full C 3D
                # Hessian (dxdv3d); planar (4D) and 1D (2D) need the C dxdv Hessian
                # (hasC_dxdv). Otherwise fall back to the in-backend ODE solver.
                _pdim = self.phasedim()
                # The C-STM carries d/d(IC) only: a differentiated t or potential
                # parameter must reach the in-backend ODE (a jax tracer dies in
                # the C parser; an eager torch one would be silently detached).
                if (
                    _check_c(_potl)
                    # a traced (jax) or grad-tracking (torch) t; a torch.compile
                    # trace is fine: the C-STM runs eagerly as an opaque call
                    # (_integrate_cstm is @untraceable_setup)
                    and not _tgrad
                    and _dparam is None
                    and (
                        _check_c(_potl, dxdv3d=True)
                        if _pdim == 6
                        else _check_c(_potl, dxdv=True)
                        if _pdim in (2, 4)
                        else False
                    )
                ):
                    if _concrete:
                        _plain_c = True
                    else:
                        return self._integrate_backend_continued(
                            lambda: self._integrate_cstm(t, _potl, _ml, rtol, atol),
                            t,
                            _potl,
                        )
                # Pass the deprecation-checked/composed potential (_potl), matching
                # the C-STM and numpy paths, so a legacy list reaches the in-backend
                # integrator as a composite rather than a raw list.
                if not _plain_c:
                    return self._integrate_backend_continued(
                        lambda: self._integrate_inbackend(
                            t, _potl, _inbk, rtol, atol, inbackend_kwargs
                        ),
                        t,
                        _potl,
                    )
        if getattr(self, "_ic_backend", None) is not None and not getattr(
            self, "_ic_backend_concrete", True
        ):
            # A TRACED / grad-tracking backend IC has no concrete values (self.vxvv
            # is a placeholder), so a numpy/C integrator would silently integrate
            # degenerate values -- refuse and point at the differentiable methods.
            # A concrete backend IC keeps its real values and falls through to the
            # normal (byte-identical) numpy/C path below.
            raise ValueError(
                "this Orbit was built from a traced / grad-tracking jax/torch "
                "initial condition (no concrete values), so it requires a "
                "differentiable integrator; use method='diffrax' (jax) or "
                f"method='torchdiffeq' (torch), not method='{method}'"
            )
        if ic_backend is not None and not _plain_c:
            # Reaching here means every differentiable route above declined this
            # method (in-backend solver, C-STM), so the trajectory is COMPUTED in
            # numpy/C. It is handed back on the IC's backend (the exit cast at the
            # end of this method), so nothing is demoted -- but the arithmetic that
            # produced it was numpy's, so it carries no gradient and this method
            # would refuse a grad-tracking IC outright. That distinction is
            # invisible in the returned type, so say it.
            warnings.warn(
                f"this Orbit has a jax/torch initial condition, but method="
                f"'{method}' integrates in numpy: the trajectory is returned on "
                "the backend but is not differentiable. Use method='diffrax' (jax) "
                "or method='torchdiffeq' (torch) to integrate in the backend, or "
                "one of the Runge-Kutta C methods (dop853_c, rk4_c, rk6_c, "
                "dopr54_c) to keep the differentiable C state-transition path",
                galpyWarning,
            )
        self.check_integrator(method)
        pot = _check_potential_list_and_deprecate(pot)
        _check_potential_dim(self, pot)
        _check_consistent_units(self, pot)
        t = numpy.asarray(to_host(t))
        # Per-orbit time arrays: t has shape self.shape + (nt,) instead of (nt,)
        indiv_t = t.ndim > 1
        if indiv_t:
            if t.shape[:-1] != self.shape:
                raise ValueError(
                    f"Input time array shape {t.shape} does not match Orbit shape "
                    f"{self.shape} + (nt,); per-orbit time arrays must have leading "
                    f"dimensions matching the Orbit instance shape"
                )
            # Flatten to (self.size, nt) for the C/Python integrators
            t_for_int = t.reshape(self.size, t.shape[-1])
        else:
            t_for_int = t
        # Check that t is evenly spaced if not using odeint (axis=-1 handles per-orbit)
        if not self._check_array_evenlyspaced(t, method):
            raise ValueError(
                f"Input time array must be equally spaced for method {method}, use method='dop853_c', method='dop853', or method='odeint' instead for non-equispaced time arrays"
            )

        if _APY_LOADED and not dt is None and isinstance(dt, units.Quantity):
            dt = conversion.parse_time(dt, ro=self._ro, vo=self._vo)

        from ..potential import MWPotential

        if pot == MWPotential:
            warnings.warn(
                "Use of MWPotential as a Milky-Way-like potential is deprecated; galpy.potential.MWPotential2014, a potential fit to a large variety of dynamical constraints (see Bovy 2015), is the preferred Milky-Way-like potential in galpy",
                galpyWarning,
            )
        if not _check_integrate_dt(t, dt):
            raise ValueError(
                "dt input (integrator stepsize) for Orbit.integrate must be an integer divisor of the output stepsize"
            )

        # Check if we should continue from a previous integration. Per-orbit
        # time arrays (either the input t or a stored 2D self.t from a previous
        # per-orbit run) disable continuation; that's enforced inside
        # _should_continue_integration.
        should_continue, is_forward, pot_changed = self._should_continue_integration(
            numpy.array(t), pot
        )

        # Prepare potential for comparison
        if self.dim() == 2:
            thispot = toPlanarPotential(pot)
        else:
            thispot = pot

        # Warn if continuing with a different potential
        if should_continue and pot_changed:
            warnings.warn(
                "Continuing orbit integration with a different potential than the previous integration; this may lead to unphysical results",
                galpyWarning,
            )

        # Store old orbit data and vxvv if continuing
        if should_continue:
            old_t = self.t.copy()
            old_orbit = _copy_for_continuation(self.orbit)
            old_vxvv = self.vxvv.copy()
            # Update initial conditions to be the final state of previous integration.
            # self.vxvv is the numpy bookkeeping the C/scipy integrators restart
            # from, so it stays numpy even when the stored orbit is a backend array.
            if is_forward:
                # For forward continuation, start from the last state
                self.vxvv = as_numpy(self.orbit[:, -1, :]).copy()
            else:
                # For backward continuation, start from the first state
                self.vxvv = as_numpy(self.orbit[:, 0, :]).copy()

        # Delete attributes for interpolation and rperi etc. determination
        if hasattr(self, "_orbInterp"):
            delattr(self, "_orbInterp")

        self.t = numpy.array(t_for_int) if indiv_t else numpy.array(t)
        self._pot = thispot
        self._orig_pot = pot  # differs from self._pot if planar wrapper used
        method = self._check_method_c_compatible(method, self._pot)
        method = self._check_method_dissipative_compatible(method, self._pot)
        # Implementation with parallel_map in Python
        if not "_c" in method or not ext_loaded or force_map:
            _refuse_numpy_integrator_on_cuda(method)
            if self.dim() == 1:
                out, msg = integrateLinearOrbit(
                    self._pot,
                    self.vxvv,
                    t_for_int,
                    method,
                    progressbar=progressbar,
                    numcores=numcores,
                    dt=dt,
                    rtol=rtol,
                    atol=atol,
                )
            elif self.dim() == 2:
                out, msg = integratePlanarOrbit(
                    self._pot,
                    self.vxvv,
                    t_for_int,
                    method,
                    progressbar=progressbar,
                    numcores=numcores,
                    dt=dt,
                    rtol=rtol,
                    atol=atol,
                )
            else:
                out, msg = integrateFullOrbit(
                    self._pot,
                    self.vxvv,
                    t_for_int,
                    method,
                    progressbar=progressbar,
                    numcores=numcores,
                    dt=dt,
                    rtol=rtol,
                    atol=atol,
                )

        else:
            warnings.warn(
                "Using C implementation to integrate orbits", galpyWarningVerbose
            )
            if self.dim() == 1:
                out, msg = integrateLinearOrbit_c(
                    self._pot,
                    numpy.copy(self.vxvv),
                    t_for_int,
                    method,
                    progressbar=progressbar,
                    dt=dt,
                    rtol=rtol,
                    atol=atol,
                )
            else:
                if self.phasedim() == 3 or self.phasedim() == 5:
                    # We hack this by putting in a dummy phi=0
                    vxvvs = numpy.pad(
                        self.vxvv, ((0, 0), (0, 1)), "constant", constant_values=0
                    )
                else:
                    vxvvs = numpy.copy(self.vxvv)
                if self.dim() == 2:
                    out, msg = integratePlanarOrbit_c(
                        self._pot,
                        vxvvs,
                        t_for_int,
                        method,
                        progressbar=progressbar,
                        dt=dt,
                        rtol=rtol,
                        atol=atol,
                    )
                else:
                    out, msg = integrateFullOrbit_c(
                        self._pot,
                        vxvvs,
                        t_for_int,
                        method,
                        progressbar=progressbar,
                        dt=dt,
                        rtol=rtol,
                        atol=atol,
                    )

                if self.phasedim() == 3 or self.phasedim() == 5:
                    out = out[:, :, :-1]
        # Store orbit internally
        self.orbit = out

        # Merge with old orbit if continuing integration
        if should_continue:
            # The stored orbit is a backend array whenever the IC was one, so the
            # merge runs on its namespace (numpy's own for a numpy orbit, so that
            # path is byte-identical).
            _xp = get_namespace(self.orbit) if is_backend_array(self.orbit) else numpy
            if _xp is numpy:  # a backend first leg (CUDA) merges on the host
                old_orbit = to_host(old_orbit)
            if is_forward:
                # Forward continuation: merge old and new, skip duplicate time point
                self.t = numpy.concatenate(
                    [to_host(old_t), to_host(self.t[1:])], axis=-1
                )
                self.orbit = _xp.concatenate([old_orbit, self.orbit[:, 1:]], axis=1)
            else:
                # Backward continuation: prepend new orbit to old (reversed), skip duplicate time point
                # New times go from t[0] to t[-1] in decreasing order (e.g., 0 to -10)
                # We want the result to be monotonic, so reverse the new times/orbit
                self.t = numpy.concatenate(
                    [to_host(self.t[:0:-1]), to_host(old_t)], axis=-1
                )
                # self.orbit[:, :0:-1] in namespace-agnostic form: torch has no
                # negative-step slicing, and flip is exact on every namespace.
                self.orbit = _xp.concatenate(
                    [_xp.flip(self.orbit[:, 1:], axis=1), old_orbit], axis=1
                )
            # Restore original initial conditions
            self.vxvv = old_vxvv

        # A backend IC that reaches here is CONCRETE (a traced / grad-tracking one
        # was refused above), so there is no gradient to carry -- but it is still a
        # backend orbit, and handing back numpy would make every accessor below it
        # a silent numpy island. Cast the finished trajectory onto the IC's
        # namespace. The integration itself ran on numpy/C and is untouched, so the
        # VALUES are exactly the numpy ones.
        if ic_backend is not None:
            self.orbit = asarray_on_device(
                get_namespace(ic_backend), self.orbit, device_of(ic_backend)
            )

        # Check whether r ever < minr if dynamical friction is included
        # and warn if so
        # or if using interpSphericalPotential and r < rmin or r > rmax
        from ..potential import (
            ChandrasekharDynamicalFrictionForce,
            FDMDynamicalFrictionForce,
            interpSphericalPotential,
        )

        if isinstance(
            pot,
            (CompositePotential, planarCompositePotential, linearCompositePotential),
        ) and numpy.any(
            [isinstance(p, ChandrasekharDynamicalFrictionForce) for p in pot]
        ):
            cdf_indx = numpy.arange(len(pot))[
                numpy.array(
                    [isinstance(p, ChandrasekharDynamicalFrictionForce) for p in pot],
                    dtype="bool",
                )
            ][0]
            _cdf_r = self.r(self.t, use_physical=False)
            if get_namespace(_cdf_r).any(_cdf_r < pot[cdf_indx]._minr):
                warnings.warn(
                    """Orbit integration with """
                    """ChandrasekharDynamicalFrictionForce """
                    """entered domain where r < minr and """
                    """ChandrasekharDynamicalFrictionForce is """
                    """turned off; initialize """
                    """ChandrasekharDynamicalFrictionForce with a """
                    """smaller minr to avoid this if you wish """
                    """(but note that you want to turn it off """
                    """close to the center for an object that """
                    """sinks all the way to r=0, to avoid """
                    """numerical instabilities)""",
                    galpyWarning,
                )
        if isinstance(
            pot,
            (CompositePotential, planarCompositePotential, linearCompositePotential),
        ) and numpy.any(
            [isinstance(p, FDMDynamicalFrictionForce) for p in pot]
        ):  # make sure pot=list
            cdf_indx = numpy.arange(len(pot))[
                numpy.array(
                    [isinstance(p, FDMDynamicalFrictionForce) for p in pot],
                    dtype="bool",
                )
            ][0]
            _cdf_r = self.r(self.t, use_physical=False)
            if get_namespace(_cdf_r).any(_cdf_r < pot[cdf_indx]._minr):
                warnings.warn(
                    """Orbit integration with """
                    """FDMDynamicalFrictionForce """
                    """entered domain where r < minr and """
                    """FDMDynamicalFrictionForce is """
                    """turned off; initialize """
                    """FDMDynamicalFrictionForce with a """
                    """smaller minr to avoid this if you wish """
                    """(but note that you want to turn it off """
                    """close to the center for an object that """
                    """sinks all the way to r=0, to avoid """
                    """numerical instabilities)""",
                    galpyWarning,
                )
        if (
            isinstance(
                pot,
                (
                    CompositePotential,
                    planarCompositePotential,
                    linearCompositePotential,
                ),
            )
            and numpy.any([isinstance(p, interpSphericalPotential) for p in pot])
        ) or isinstance(pot, interpSphericalPotential):  # make sure pot=list
            if isinstance(pot, interpSphericalPotential):
                lpot = [pot]
            else:
                lpot = pot
            isp_indx = numpy.arange(len(lpot))[
                numpy.array(
                    [isinstance(p, interpSphericalPotential) for p in lpot],
                    dtype="bool",
                )
            ][0]
            self._warn_radii_outside_interpolation_range(
                lpot[isp_indx]._rmin,
                lpot[isp_indx]._rmax,
                "interpSphericalPotential",
            )
        from ..potential import MultipoleExpansionPotential

        if (
            isinstance(
                pot,
                (
                    CompositePotential,
                    planarCompositePotential,
                    linearCompositePotential,
                ),
            )
            and numpy.any([isinstance(p, MultipoleExpansionPotential) for p in pot])
        ) or isinstance(pot, MultipoleExpansionPotential):
            if isinstance(pot, MultipoleExpansionPotential):
                lpot = [pot]
            else:
                lpot = pot
            mep_indx = numpy.arange(len(lpot))[
                numpy.array(
                    [isinstance(p, MultipoleExpansionPotential) for p in lpot],
                    dtype="bool",
                )
            ][0]
            self._warn_radii_outside_interpolation_range(
                lpot[mep_indx]._rgrid[0],
                lpot[mep_indx]._rgrid[-1],
                "MultipoleExpansionPotential",
            )
        return None

    def _integrate_inbackend(
        self, t, pot, method, rtol, atol, inbackend_kwargs=None, dt=None
    ):
        """Integrate one orbit OR a batch of orbits with the in-backend
        differentiable ODE integrator (diffrax for jax, torchdiffeq for torch).

        ``inbackend_kwargs`` is an optional dict of extra options forwarded to the
        in-backend solver (``max_steps``, ``solver``, ``adjoint`` -- see
        ``galpy.backend._reference.integrate_orbit``); e.g.
        ``{"adjoint": "direct", "max_steps": 4096}`` enables jax second derivatives.
        method='leapfrog_jax'/'leapfrog_torch' instead integrates with the
        constant-step leapfrog, and 'symplec4_jax'/'symplec4_torch' and
        'symplec6_jax'/'symplec6_torch' with the fourth- and sixth-order
        symplectic integrators (``galpy.backend._reference.integrate_orbit_symplectic``),
        which take ``nsteps`` and ``nblock`` (or ``dt``) and ignore rtol/atol.

        Autodiff-friendly counterpart of the C/scipy integrators, selected by
        method='diffrax'/'torchdiffeq'. Requires the Orbit to have been built from
        a jax/torch initial condition (captured in self._ic_backend) and stores
        the trajectory as a backend array in self.orbit, so gradients w.r.t. the
        initial conditions (and backend-array potential parameters) flow through
        getOrbit(). Time-evaluation accessors (o.R(t), o.E(t), o(t), ...) work --
        on the integrated grid and off-grid via the in-backend differentiable
        spline, single orbit and batch; in-place mutators (flip(inplace=True), SOS)
        on such an orbit are a follow-up and raise NotImplementedError for now. Any
        Orbit shape: a multi-orbit Orbit integrates all orbits in ONE batched solve
        (on a single shared time grid). Any of the usual phase-space dimensions
        (2 [x,vx]; 3 [R,vR,vT]; 4 [R,vR,vT,phi]; 5 [R,vR,vT,z,vz];
        6 [R,vR,vT,z,vz,phi]). 1D (phasedim 2) needs a linearPotential; 2D/3D need
        a (3D) Potential -- the in-backend path runs planar orbits through the 3D
        rectangular EOM with z=vz=0 (dropping the z,vz outputs). The values match
        galpy's *separate* 2-D planar C integrator (which has its own 4-state EOM,
        not a z=vz=0 3-D one) because z stays 0 in the plane of a symmetric
        potential.
        """
        ic = getattr(self, "_ic_backend", None)
        if ic is None:
            raise ValueError(
                f"method='{method}' requires a jax/torch initial condition; "
                "construct the Orbit from a jax or torch array, e.g. "
                "Orbit(jax.numpy.array([R,vR,vT,z,vz,phi]))"
            )
        # Enforce the routing rule (no mixing): integrate_orbit picks the solver
        # from the IC namespace, so cross-check it against the requested method.
        xp = get_namespace(ic)
        name = xp.__name__
        if method.lower() == "diffrax" and "jax" not in name:
            raise ValueError(
                "method='diffrax' requires a jax initial condition; use "
                "method='torchdiffeq' for a torch initial condition"
            )
        if method.lower() in ("torchdiffeq", "torchode") and "torch" not in name:
            raise ValueError(
                f"method='{method.lower()}' requires a torch initial condition; "
                "use method='diffrax' for a jax initial condition"
            )
        if method.lower() in _INBACKEND_SYMPLECTIC:
            _base, _want = method.lower().rsplit("_", 1)
            if _want not in name:
                _other = "torch" if _want == "jax" else "jax"
                raise ValueError(
                    f"method='{_base}_{_want}' requires a {_want} initial condition; "
                    f"use method='{_base}_{_other}' for a {_other} initial condition"
                )
        if method.lower() == "torchode":
            _engine = {"engine": "torchode"}
        else:
            _engine = {}
        # Output times onto the IC's backend. _integrate_impl has already parsed
        # any Quantity time to numpy floats (and set _integrate_t_asQuantity), so
        # here t is either a backend array -- kept on its backend, possibly traced
        # when differentiating w.r.t. the integration times or under jax.jit, so
        # the solver call stays inside the trace -- or a list/numpy array moved
        # onto the IC's backend.
        _leapfrog = method.lower() in _INBACKEND_SYMPLECTIC
        if is_backend_array(t):
            ts = t
        else:
            t = numpy.atleast_1d(numpy.asarray(t, dtype=float))
            # the leapfrog keeps numpy times numpy: concrete (checkable) under jit
            ts = t if _leapfrog else xp.asarray(t)
        from ..backend._reference import integrate_orbit, integrate_orbit_symplectic

        _rtol = 1e-12 if rtol is None else rtol
        _atol = 1e-12 if atol is None else atol
        # rtol/atol are in-backend solver options like max_steps/solver/adjoint, so
        # accept them through inbackend_kwargs too (they are the only route callers
        # that expose just that dict -- e.g. actionAngleIsochroneApprox's
        # integrate_kwargs -- have to the tolerance). Pop rather than splat: they
        # are also passed explicitly below, and duplicating a keyword raises.
        _ibk = dict(inbackend_kwargs or {})
        _rtol = _ibk.pop("rtol", _rtol)
        _atol = _ibk.pop("atol", _atol)
        if _leapfrog:
            _lf = {k: _ibk.pop(k) for k in ("nsteps", "nblock") if k in _ibk}
            if _ibk:
                raise ValueError(
                    f"method='{method.lower()}' takes inbackend_kwargs 'nsteps' "
                    f"and 'nblock', not {sorted(_ibk)}"
                )

            _order = _INBACKEND_SYMPLECTIC[method.lower()]

            def integrate_orbit(pot, ic, ts, **_):  # the solve calls below
                return integrate_orbit_symplectic(
                    pot, ic, ts, order=_order, dt=dt, **_lf
                )

        # ts is either the shared 1-D output grid (nt,) -- all orbits integrated in
        # ONE solve -- or a PER-ORBIT grid of shape self.shape + (nt,): each orbit
        # its own times (same length nt), as the C integrators' indiv_t (used by
        # streamspraydf). Per-orbit grids give each orbit its own saveat/span.
        per_orbit_t = ts.ndim > 1
        if per_orbit_t and ts.shape[:-1] != self.shape:
            raise ValueError(
                f"Input time array shape {tuple(ts.shape)} does not match Orbit "
                f"shape {self.shape} + (nt,); per-orbit time arrays must have "
                "leading dimensions matching the Orbit instance shape"
            )
        # Default rtol/atol = 1e-12, matching galpy's C integrators (_parse_tol),
        # so method='diffrax'/'torchdiffeq' integrates to the same accuracy.
        if self.shape == ():
            # single orbit: ic (phasedim,), ts (nt,) -> result (nt, phasedim)
            result = integrate_orbit(
                pot, ic, ts, rtol=_rtol, atol=_atol, **_engine, **_ibk
            )
            self.orbit = result[None, ...]  # (1, nt, phasedim), the C layout
        else:
            # batch: flatten the raw backend IC to (size, phasedim) -- mirroring
            # the numpy self.vxvv flatten and the C-STM path. A shared (nt,) grid
            # integrates all orbits in ONE solve; a per-orbit (size, nt) grid gives
            # each orbit its own saveat (vmap on jax, loop on torch). Either way the
            # result is (nt, size, phasedim) -> canonical (size, nt, phasedim).
            ic2d = xp.reshape(ic, (-1, ic.shape[-1]))
            # (method reshape: the leapfrog keeps numpy times numpy)
            ts_int = ts.reshape(-1, ts.shape[-1]) if per_orbit_t else ts
            result = integrate_orbit(
                pot, ic2d, ts_int, rtol=_rtol, atol=_atol, **_engine, **_ibk
            )
            assert result.shape[0] == ts.shape[-1]  # (nt, size, phasedim)
            self.orbit = xp.moveaxis(result, 0, 1)  # (size, nt, phasedim)
        # store a per-orbit t FLATTENED to (size, nt) (mirroring the numpy indiv_t
        # path) so it aligns with the flattened self.orbit for the accessors.
        self.t = t.reshape(self.size, t.shape[-1]) if per_orbit_t else t
        self._pot = pot
        self._orig_pot = pot
        return None

    def _integrate_backend_continued(self, route, t, pot):
        """Run one of the backend integration routes (C-STM or in-backend ODE),
        honouring a continuation.

        The numpy/C path merges a second ``integrate`` onto the first when the new
        times pick up where the old ones left off (``_should_continue_integration``),
        but the backend routes return from ``_integrate_impl`` long before that
        bookkeeping, so they used to REPLACE the stored orbit -- silently, with no
        error and a trajectory one leg short. This wraps them in the same
        prologue/epilogue: restart from the edge of the previous leg, integrate,
        merge. The restart state is taken from the stored orbit ON THE BACKEND, so
        a grad-tracking IC keeps both legs in one autograd graph and gradients
        w.r.t. the original IC still flow through the merged trajectory.
        """
        try:
            t_np = numpy.asarray(as_numpy(t))
        except Exception:  # traced (jax.grad/jit/vmap) integration times
            # No concrete times to compare against the stored grid, so there is no
            # continuation to detect -- and forcing them through numpy would break
            # the trace this route exists to stay inside.
            return route()
        should_continue, is_forward, pot_changed = self._should_continue_integration(
            t_np, pot
        )
        if not should_continue:
            return route()
        if pot_changed:
            warnings.warn(
                "Continuing orbit integration with a different potential than the previous integration; this may lead to unphysical results",
                galpyWarning,
            )
        xp = get_namespace(self.orbit)
        old_t = numpy.asarray(as_numpy(self.t)).copy()
        old_orbit = _copy_for_continuation(self.orbit)
        old_ic_backend = self._ic_backend
        old_vxvv = self.vxvv.copy()
        # Restart from the last state (forward) or the first (backward).
        edge = self.orbit[:, -1, :] if is_forward else self.orbit[:, 0, :]
        self._ic_backend = xp.reshape(edge, old_ic_backend.shape)
        # self.vxvv is the numpy shape/phasedim bookkeeping; keep it in step. A
        # grad-tracking IC has no concrete values, so it keeps its placeholder.
        if getattr(self, "_ic_backend_concrete", True):
            self.vxvv = as_numpy(edge).copy()
        try:
            route()
        finally:
            self._ic_backend = old_ic_backend
            self.vxvv = old_vxvv
        new_t = numpy.asarray(as_numpy(self.t))
        if is_forward:
            self.t = numpy.concatenate([old_t, new_t[1:]], axis=-1)
            self.orbit = xp.concatenate([old_orbit, self.orbit[:, 1:]], axis=1)
        else:
            # new times run t[0] -> t[-1] decreasing, so reverse them onto the
            # front; flip is the namespace-agnostic form of [:, :0:-1].
            self.t = numpy.concatenate([new_t[:0:-1], old_t], axis=-1)
            self.orbit = xp.concatenate(
                [xp.flip(self.orbit[:, 1:], axis=1), old_orbit], axis=1
            )
        return None

    @untraceable_setup  # torch.compile: the C integration runs eagerly (opaque)
    def _integrate_cstm(self, t, pot, method, rtol, atol):
        """Differentiable FAST-C orbit integration via the dxdv state-transition
        matrix.

        The forward solve is galpy's compiled C variational integrator wrapped in
        a jax.custom_vjp / torch.autograd.Function (galpy.backend._jax|_torch.
        orbit_stm): it returns the trajectory plus the STM M(t)=dx(t)/dx(0), and
        the IC gradient is M(t)^T applied to the output cotangent (no backward C
        call). Routed here from integrate() for a 6D orbit built from a traced or
        grad-tracking jax/torch IC (a concrete one takes the plain C integrator)
        with a dxdv-capable C method (rk4_c/rk6_c/dopr54_c/dop853_c) whose
        potential has the full C 3D Hessian. The trajectory is stored as a backend
        array in self.orbit, so getOrbit()/the accessors are backend arrays
        differentiable w.r.t. the initial conditions (gradients w.r.t. potential
        PARAMETERS need the in-backend ODE path -- the C integrator carries no
        d x / d theta sensitivity). Single OR multiple orbits: a multi-orbit
        backend IC is integrated in ONE stacked C-STM call (the wrapper and
        c_stm_forward batch ``(N,6) -> (N,nt,6)``), so ``Orbit(N-backend-ICs).
        integrate(<dxdv-C-method>)`` is differentiable w.r.t. all N ICs at once.
        """
        ic = self._ic_backend
        xp = namespace_from_arrays((ic,))  # the IC's own, not a forced one
        if is_backend_array(t):
            ts = t
        else:
            t = numpy.atleast_1d(numpy.asarray(t, dtype=float))
            # Keep a numpy t NUMPY (both orbit_stm backends accept it): xp.asarray
            # inside a trace lifts the constant to a tracer, which the C-STM's
            # static ts cannot take.
            ts = t
        if name_of_namespace(xp) == "jax":
            from ..backend._jax import orbit_stm
        else:
            from ..backend._torch import orbit_stm
        # Default rtol/atol = 1e-12 matches galpy's C integrators (_parse_tol).
        _rtol = 1e-12 if rtol is None else rtol
        _atol = 1e-12 if atol is None else atol
        if self.shape == ():
            # Single orbit: (nt, 6) -> stored as (1, nt, 6), matching the C layout.
            result = orbit_stm.integrate(
                pot, ic, ts, method=method, rtol=_rtol, atol=_atol
            )
            self.orbit = result[None, ...]
        else:
            # Multiple orbits: flatten to (size, 6), one stacked differentiable
            # C-STM solve -> (size, nt, 6); getOrbit/accessors reshape on access.
            ic2d = xp.reshape(ic, (-1, ic.shape[-1]))
            result = orbit_stm.integrate(
                pot, ic2d, ts, method=method, rtol=_rtol, atol=_atol
            )
            self.orbit = result
        self.t = t
        self._pot = pot
        self._orig_pot = pot
        return None

    def _warn_radii_outside_interpolation_range(self, rmin, rmax, potname):
        """Warn if the integrated orbit(s) visited radii outside of the
        interpolation range [rmin, rmax] of the potential potname"""
        rs = self.r(self.t, use_physical=False)
        xp = get_namespace(rs)
        (rs,) = coerce_coords(xp, rs)
        outside = xp.any((rs < rmin) | (rs > rmax), axis=-1)
        if not xp.any(outside):
            return
        if self.shape == ():
            warnings.warn(
                f"Orbit integration with {potname} visited radii "
                f"outside of the interpolation range; initialize "
                f"{potname} with a wider radial range to avoid this "
                f"if you wish (min/max r = "
                f"{self.rperi():.3f},{self.rap():.3f})",
                galpyWarning,
            )
        else:
            warnings.warn(
                f"Orbit integration with {potname} visited radii "
                f"outside of the interpolation range for "
                f"{int(xp.sum(outside))} out of {self.size} orbits; "
                f"initialize {potname} with a wider radial range to "
                f"avoid this if you wish (min/max r = "
                f"{float(xp.min(self.rperi())):.3f},"
                f"{float(xp.max(self.rap())):.3f}, which is the full "
                f"range over all orbits)",
                galpyWarning,
            )

    @compilable_singledispatchmethod
    def integrate(
        self,
        t,
        pot,
        method="symplec4_c",
        progressbar=True,
        dt=None,
        numcores=_NUMCORES,
        force_map=False,
        rtol=None,
        atol=None,
        inbackend_kwargs=None,
    ):
        """
        Integrate the orbit instance.

        This method supports two call patterns:

        1. **Explicit time array**: ``integrate(t, pot, ...)`` - integrate for the specified time array t
        2. **Auto-time default**: ``integrate(pot, ...)`` - Integrate for 10 dynamical times (default)

        Parameters
        ----------
        t : numpy.ndarray, Quantity, or Potential
            - If an array: equispaced times at which to compute the orbit. The initial condition is t[0]. (note that for method='odeint', method='dop853', and method='dop853_c', the time array can be non-equispaced). If the orbit has already been integrated and the new time array continues from the end point of the previous integration (t[0] equals the last time of the previous integration), the orbit will be continued and the two integrations will be merged. Similarly, if t[0] equals the first time of a previous integration and the new time array goes in the opposite direction, the orbit will be integrated backward and prepended to the existing integration. The time array can also be per-orbit, with shape ``orbit.shape + (nt,)`` (each orbit integrated on its own grid and, for the in-backend adaptive solvers under jax, with its own step-size control; see the Notes); in this case continuation is not supported and the new integration always starts from the original initial conditions. Continuation is also disabled after a ``bruteSOS`` or ``SOS`` call, which rewrite ``self.t`` into a non-standard form.
            - If Potential: Integrate for 10 dynamical times (default auto-time behavior). In this case, this parameter is the potential and the second parameter (pot) becomes method.
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
            Gravitational field to integrate the orbit in.
        method : str, optional
            Integration method to use. Default is 'symplec4_c'. See Notes for more information.
        progressbar : bool, optional
            If True, display a tqdm progress bar when integrating multiple orbits (requires tqdm to be installed!). Default is True.
        dt : int or Quantity, optional
            If set, force the integrator to use this basic stepsize; must be an integer divisor of output stepsize (only works for the C integrators that use a fixed stepsize and for method='leapfrog_jax'/'leapfrog_torch'). Can be Quantity.
        numcores : int, optional
            Number of cores to use for Python-based multiprocessing (pure Python or using force_map=True). Default is OMP_NUM_THREADS.
        force_map : bool, optional
            If True, force use of Python-based multiprocessing (not recommended). Default is False.
        rtol : float, optional
            Relative tolerance. Default is None.
        atol : float, optional
            Absolute tolerance. Default is None.
        inbackend_kwargs : dict, optional
            Extra options for the in-backend differentiable ODE solver (only used by method='diffrax'/'torchdiffeq'/'torchode', or a jax/torch initial condition that falls back to it): 'rtol', 'atol', 'max_steps', 'solver', and (jax) 'adjoint'. 'rtol'/'atol' here override the rtol/atol arguments. Pass inbackend_kwargs={'adjoint': 'direct', 'max_steps': 4096} to enable jax SECOND derivatives (jax.hessian / nested jacrev) through the integration; the default 'recursive' adjoint is reverse-mode first-order only, and forward mode (jax.jvp/jacfwd/hessian) switches to 'direct' automatically -- except for the jvp of a jax.jit-compiled function, where 'direct' must be passed. On a GPU, the 'recursive' adjoint recomputes the adaptive steps and needs that recomputation to round exactly as the forward solve did, which XLA's per-process autotuning does not guarantee: it can compile the forward solve's and the recompute's Runge-Kutta stage reduction with different fusion emitters, which round differently (gradients through an integration varied by ~6e-4 between runs on an H100). To make it deterministic, set the environment variable XLA_FLAGS=--xla_gpu_deterministic_ops=true before jax is first imported: either in the shell before starting Python (export XLA_FLAGS=--xla_gpu_deterministic_ops=true) or at the top of the script with os.environ['XLA_FLAGS'] = os.environ.get('XLA_FLAGS', '') + ' --xla_gpu_deterministic_ops=true' (appending keeps any flags already set). Setting it after jax has been imported has no effect. For method='leapfrog_jax'/'leapfrog_torch': 'nsteps', the number of constant steps from t[0] to t[-1] (a multiple of len(t)-1, so every output time is a step; or give the step as dt), and 'nblock', the number of checkpointed blocks the steps are split into (a divisor of nsteps that is a divisor or a multiple of len(t)-1; default: the largest such divisor not above max(sqrt(nsteps), len(t)-1)), so that reverse-mode derivatives store about nblock + nsteps/nblock steps instead of nsteps. Ignored by all other (C/scipy) methods.

        Returns
        -------
        None
            Get the actual orbit using getOrbit() or access the individual attributes (e.g., R, vR, etc.).

        Notes
        -----
        - Possible integration methods are:

          - 'odeint' for scipy's odeint
          - 'leapfrog' for a simple leapfrog implementation
          - 'leapfrog_c' for a simple leapfrog implementation in C
          -  'symplec4_c' for a 4th order symplectic integrator in C
          -  'symplec6_c' for a 6th order symplectic integrator in C
          -  'rk4_c' for a 4th-order Runge-Kutta integrator in C
          -  'rk6_c' for a 6-th order Runge-Kutta integrator in C
          -  'dopr54_c' for a 5-4 Dormand-Prince integrator in C
          -  'dop853' for a 8-5-3 Dormand-Prince integrator in Python
          -  'dop853_c' for a 8-5-3 Dormand-Prince integrator in C
          -  'ias15_c' for an adaptive 15th order integrator using Gauß-Radau quadrature (see IAS15 paper) in C
          -  'diffrax' (jax), 'torchdiffeq' or 'torchode' (torch) for the in-backend differentiable ODE integrators; these require a jax/torch initial condition, and 'torchode' can be compiled with torch.compile. A batch of orbits on one shared time array is integrated under jax as a single diffrax solve with one adaptive step-size controller for the whole batch (its error norm runs over all orbits, so the step sequence is common to them); a per-orbit time array of shape ``orbit.shape + (nt,)`` instead gives each orbit its own solve and its own step-size control (jax.vmap over single-orbit solves), as does a user's own jax.vmap over single-orbit integrations. 'torchode' controls the steps per orbit in either case; 'torchdiffeq' shares one controller like the jax batch
          -  'leapfrog_jax' (jax) or 'leapfrog_torch' (torch) for an in-backend, differentiable kick-drift-kick leapfrog with a constant step (set by inbackend_kwargs={'nsteps': ...} or dt) and one force evaluation per step, for forces that derive from a potential (including a NonInertialFrameForce without rotation); requires a jax or torch initial condition, respectively, and equally-spaced times
          -  'symplec4_jax'/'symplec6_jax' (jax) or 'symplec4_torch'/'symplec6_torch' (torch) for the in-backend, differentiable fourth- and sixth-order symplectic integrators with a constant step (the same options and requirements as the leapfrog; three and seven force evaluations per step), and ignores rtol/atol

        - When continuing an integration, the time arrays do not need to have the same number of points or the same spacing. However, for methods that require equispaced times, each individual time array must be equispaced.

        - 2018-10-13 - Written as parallel_map applied to regular Orbit integration - Mathew Bub (UofT)
        - 2018-12-26 - Written to use OpenMP C implementation - Bovy (UofT)
        - 2024-11-10 - Added support for continuing integrations - Bovy (UofT)
        - 2026-02-09 - Added automatic time determination - Bovy (UofT)
        """
        # Default implementation for array-like t (numpy arrays, Quantities, etc.)
        return self._integrate_impl(
            t,
            pot,
            method,
            progressbar,
            dt,
            numcores,
            force_map,
            rtol,
            atol,
            inbackend_kwargs,
        )

    @integrate.register(Potential)
    @integrate.register(planarPotential)
    def _(
        self,
        pot,
        method="symplec4_c",
        progressbar=True,
        dt=None,
        numcores=_NUMCORES,
        force_map=False,
        rtol=None,
        atol=None,
        inbackend_kwargs=None,
    ):
        """Integrate for 10 dynamical times (default auto-time)."""
        t = self._generate_auto_time_array(pot, N_tdyn=10)
        return self._integrate_impl(
            t,
            pot,
            method,
            progressbar,
            dt,
            numcores,
            force_map,
            rtol,
            atol,
            inbackend_kwargs,
        )

    @integrate.register(list)
    def _(self, t, *args, **kwargs):
        """Lists are not accepted: neither times (use an array) nor potentials
        (combine them with +)."""
        if t and isinstance(t[0], (Force, planarForce, linearPotential, list)):
            _check_potential_list_and_deprecate(t)
        raise TypeError(_LIST_OF_TIMES_ERROR)

    @float64_default_if_torch_args
    def integrate_SOS(
        self,
        psi,
        pot,
        surface=None,
        t0=0.0,
        method="dop853_c",
        progressbar=True,
        numcores=_NUMCORES,
        force_map=False,
        rtol=None,
        atol=None,
    ):
        """
        Integrate this Orbit instance using an independent variable suitable to creating surfaces-of-section.

        Parameters
        ----------
        psi : list, numpy.ndarray or Quantity
            Equispaced list of increment angles over which to integrate [increments wrt initial angle].  (note that for method='odeint', method='dop853', and method='dop853_c', the psi array can be non-equispaced).
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
            Gravitational field to integrate the orbit in.
        surface : str, optional
            Surface to punch through (this has no effect in 3D, where the surface is always z=0, but in 2D it can be 'x' or 'y' for x=0 or y=0).
        t0 : float or Quantity, optional
            Initial time.
        method : {'odeint', 'dop853_c', 'dop853', 'rk4_c', 'rk6_c', 'dop54_c'}, optional
            Integration method to use. Default is 'dop853_c'. See Notes for more information.
        progressbar : bool, optional
            If True, display a tqdm progress bar when integrating multiple orbits (requires tqdm to be installed!).
        numcores : int, optional
            Number of cores to use for Python-based multiprocessing (pure Python or using force_map=True); default = OMP_NUM_THREADS.
        force_map : bool, optional
            If True, force use of Python-based multiprocessing (not recommended).
        rtol : float, optional
            Relative tolerance. Default is None.
        atol : float, optional
            Absolute tolerance. Default is None.

        Returns
        -------
        None
            Get the actual orbit using getOrbit() or access the individual attributes (e.g., R, vR, etc.).

        Notes
        -----
        - Possible integration methods are:

          - 'odeint' for scipy's odeint
          -  'rk4_c' for a 4th-order Runge-Kutta integrator in C
          -  'rk6_c' for a 6-th order Runge-Kutta integrator in C
          -  'dopr54_c' for a 5-4 Dormand-Prince integrator in C
          -  'dop853' for a 8-5-3 Dormand-Prince integrator in Python
          -  'dop853_c' for a 8-5-3 Dormand-Prince integrator in C

        - 2023-03-16 - Written - Bovy (UofT)

        """
        if self.dim() == 1:
            raise NotImplementedError("SOS integration is not supported for 1D orbits")
        self.check_integrator(method, no_symplec=True)
        pot = _check_potential_list_and_deprecate(pot)
        _check_potential_dim(self, pot)
        _check_consistent_units(self, pot)
        # Parse psi
        if _APY_LOADED and isinstance(psi, units.Quantity):
            psi = conversion.parse_angle(psi)
        # Check that psi is evenly spaced
        if not self._check_array_evenlyspaced(psi, method):
            raise ValueError(
                f"Input psi array must be equally spaced for method {method}, use method='dop853_c', method='dop853', or method='odeint' instead for non-equispaced psi arrays"
            )
        if _APY_LOADED and isinstance(t0, units.Quantity):
            t0 = conversion.parse_time(t0, ro=self._ro, vo=self._vo)
        self._integrate_t_asQuantity = False
        from ..potential import MWPotential

        if pot == MWPotential:
            warnings.warn(
                "Use of MWPotential as a Milky-Way-like potential is deprecated; galpy.potential.MWPotential2014, a potential fit to a large variety of dynamical constraints (see Bovy 2015), is the preferred Milky-Way-like potential in galpy",
                galpyWarning,
            )
        # Delete attributes for interpolation and rperi etc. determination
        if hasattr(self, "_orbInterp"):
            delattr(self, "_orbInterp")
        if self.dim() == 2:
            thispot = toPlanarPotential(pot)
        else:
            thispot = pot
        self._psi = numpy.array(psi)
        self._pot = thispot
        method = self._check_method_c_compatible(method, self._pot)
        method = self._check_method_dissipative_compatible(method, self._pot)

        # Implementation with parallel_map in Python
        if not "_c" in method or not ext_loaded or force_map:
            if self.dim() == 2:
                out, msg = integratePlanarOrbit_sos(
                    self._pot,
                    self.vxvv,
                    self._psi,
                    t0,
                    method,
                    surface=surface,
                    progressbar=progressbar,
                    numcores=numcores,
                    rtol=rtol,
                    atol=atol,
                )
            else:
                out, msg = integrateFullOrbit_sos(
                    self._pot,
                    self.vxvv,
                    self._psi,
                    t0,
                    method,
                    progressbar=progressbar,
                    numcores=numcores,
                    rtol=rtol,
                    atol=atol,
                )
        else:
            warnings.warn(
                "Using C implementation to integrate orbits", galpyWarningVerbose
            )
            if self.phasedim() == 3 or self.phasedim() == 5:
                # We hack this by putting in a dummy phi=0
                vxvvs = numpy.pad(
                    self.vxvv, ((0, 0), (0, 1)), "constant", constant_values=0
                )
            else:
                vxvvs = numpy.copy(self.vxvv)
            if self.dim() == 2:
                out, msg = integratePlanarOrbit_sos_c(
                    self._pot,
                    vxvvs,
                    self._psi,
                    t0,
                    method,
                    surface=surface,
                    progressbar=progressbar,
                    rtol=rtol,
                    atol=atol,
                )
            else:
                out, msg = integrateFullOrbit_sos_c(
                    self._pot,
                    vxvvs,
                    self._psi,
                    t0,
                    method,
                    progressbar=progressbar,
                    rtol=rtol,
                    atol=atol,
                )

            if self.phasedim() == 3 or self.phasedim() == 5:
                phi_mask = numpy.ones(out.shape[2], dtype="bool")
                phi_mask[3 + 2 * (self.phasedim() == 5)] = False
                out = out[:, :, phi_mask]
        # Store orbit internally
        self.orbit = out[:, :, :-1]
        self.t = out[:, :, -1]
        # Quick check that all is well in terms of psi increasing with time
        assert numpy.all(
            (numpy.roll(self.t, -1, axis=1) - self.t)[:, :-1]
            * (numpy.roll(self._psi.T, -1, axis=0) - self._psi.T)[:-1].T
            > 0.0
        ), (
            "SOS integration failed (time does not monotonically increase with increasing psi)"
        )
        return None

    @float64_default_if_torch_args
    def integrate_dxdv(
        self,
        dxdv,
        t,
        pot,
        method="dopr54_c",
        progressbar=True,
        dt=None,
        numcores=_NUMCORES,
        force_map=False,
        rectIn=False,
        rectOut=False,
        rtol=None,
        atol=None,
    ):
        r"""
        Integrate the orbit and a small area of phase space.

        Parameters
        ----------
        dxdv : numpy.ndarray
            Initial conditions for the phase-space deviation in cylindrical or rectangular coordinates. The shape of the array should be (\*input_shape, 4) for planar (4D) orbits and (\*input_shape, 6) for 3D (6D) orbits.
        t : numpy.ndarray or Quantity
            Equispaced times at which to compute the orbit. The initial condition is t[0].  (note that for method='odeint', method='dop853', and method='dop853_c', the time array can be non-equispaced).
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
            Gravitational field to integrate the orbit in.
        method : str, optional
            Integration method. Default is 'dopr54_c'. See Notes for more information.
        progressbar : bool, optional
            If True, display a tqdm progress bar when integrating multiple orbits (requires tqdm to be installed!). Default is True.
        dt : float, optional
            If set, force the integrator to use this basic stepsize; must be an integer divisor of output stepsize (only works for the C integrators that use a fixed stepsize) (can be Quantity).
        numcores : int, optional
            Number of cores to use for Python-based multiprocessing (pure Python or using force_map=True); default = OMP_NUM_THREADS.
        force_map : bool, optional
            If True, force use of Python-based multiprocessing (not recommended). Default is False.
        rectIn : bool, optional
            If True, input dxdv is in rectangular coordinates. Default is False.
        rectOut : bool, optional
            If True, output dxdv (that in orbit_dxdv) is in rectangular coordinates. Default is False.
        rtol : float, optional
            Relative tolerance. Default is None.
        atol : float, optional
            Absolute tolerance. Default is None.

        Returns
        -------
        None
            Get the actual orbit using getOrbit_dxdv(), the orbit that is integrated alongside with dxdv is stored as usual, any previous regular orbit integration will be erased!

        Notes
        -----
        - Possible integration methods are:

          - 'odeint' for scipy's odeint
          -  'rk4_c' for a 4th-order Runge-Kutta integrator in C
          -  'rk6_c' for a 6-th order Runge-Kutta integrator in C
          -  'dopr54_c' for a 5-4 Dormand-Prince integrator in C
          -  'dop853' for a 8-5-3 Dormand-Prince integrator in Python
          -  'dop853_c' for a 8-5-3 Dormand-Prince integrator in C
          -  'leapfrog_c' for a 2nd-order symplectic integrator in C
          -  'symplec4_c' for a 4th-order symplectic integrator in C
          -  'symplec6_c' for a 6th-order symplectic integrator in C

          The symplectic methods carry the phase-space deviation through the
          exact drift/kick tangent maps of the discrete integrator, so the
          propagated deviation is symplectic to machine precision (but they
          only support conservative forces, as for plain integration).

        - For 3D (6D) orbits, dissipative (velocity-dependent) forces are
          supported by the C-based methods for forces with a C implementation
          of the velocity-dependent force Jacobian (dF/dx, dF/dv), advertised
          by ``hasC_dxdv3d=True``. The phase-space-volume evolution follows
          det M(t) = exp(int tr(dF/dv) dt'): < 1 for friction, but exactly 1
          for non-inertial frames (``NonInertialFrameForce``'s
          dF/dv = -2 [Omega]_x is antisymmetric, so a rotating frame
          preserves phase-space volume). The pure-Python methods ('odeint',
          'dop853') raise a ``NotImplementedError`` for dissipative forces.

        - Rotated ``EllipsoidalPotential`` instances (non-trivial ``zvec``/``pa``)
          do not support C-based variational integration directly
          (``hasC_dxdv3d=False``); wrap the aligned potential in a
          ``RotateAndTiltWrapperPotential`` instead (identical physics, full 3D
          dxdv support).

        - 2011-10-17 - Written - Bovy (IAS)
        - 2014-06-29 - Added rectIn and rectOut - Bovy (IAS)
        - 2019-05-21 - Parallelized and incorporated into new Orbits class - Bovy (UofT)
        - 2026-06-09 - Dissipative-force support in C (3D) - Bovy (UofT)

        """
        if isinstance(t, list):
            raise TypeError(_LIST_OF_TIMES_ERROR)
        if not (self.phasedim() == 2 or self.phasedim() == 4 or self.phasedim() == 6):
            raise AttributeError(
                "integrate_dxdv is only implemented for 2D (linear), 4D (planar) and 6D (3D) orbits"
            )
        # The C symplectic integrators (leapfrog_c/symplec4_c/symplec6_c) carry
        # the deviation via exact drift/kick tangent maps, so they are allowed
        # for linear (2D), planar (4D) and 3D (6D) orbits (allow_c_symplec); the
        # pure-Python 'leapfrog'/'ias15_c' have no dxdv path, so those remain
        # rejected.
        self.check_integrator(
            method, no_symplec=True, allow_c_symplec=self.phasedim() in (2, 4, 6)
        )
        pot = _check_potential_list_and_deprecate(pot)
        _check_potential_dim(self, pot)
        _check_consistent_units(self, pot)
        # The symplectic kick needs forces that derive from a potential, so (as
        # for plain integration) reroute symplectic + non-conservative forces to
        # a non-symplectic C/Python integrator.
        method = self._check_method_dissipative_compatible(method, pot)
        # Parse t
        if _APY_LOADED and isinstance(t, units.Quantity):
            self._integrate_t_asQuantity = True
            t = conversion.parse_time(t, ro=self._ro, vo=self._vo)
        else:
            self._integrate_t_asQuantity = False
        # Check that t is evenly spaced
        if not self._check_array_evenlyspaced(t, method):
            raise ValueError(
                f"Input time array must be equally spaced for method {method}, use method='dop853_c', method='dop853', or method='odeint' instead for non-equispaced time arrays"
            )
        if not dt is None:
            dt = conversion.parse_time(dt, ro=self._ro, vo=self._vo)
        # Parse dxdv
        dxdv = numpy.array(dxdv)
        if dxdv.ndim > 1:
            dxdv = dxdv.reshape((numpy.prod(dxdv.shape[:-1]), dxdv.shape[-1]))
        else:
            dxdv = numpy.atleast_2d(dxdv)
        # Delete attributes for interpolation and rperi etc. determination
        if hasattr(self, "_orbInterp"):
            delattr(self, "_orbInterp")
        if self.dim() == 2:
            thispot = toPlanarPotential(pot)
        else:
            thispot = pot
        self.t = numpy.array(t)
        self._pot_dxdv = thispot
        self._pot = thispot
        # First check that the potential has C
        if "_c" in method:
            if self.phasedim() == 6:
                # The 3D variational equations use the FULL 3D Hessian in C
                # (R2deriv/z2deriv/Rzderiv[/zphideriv]); the planar 2D Hessian
                # (hasC_dxdv) is a separate capability that the 3D C path does not use,
                # so requiring it here would needlessly disqualify a potential whose 3D
                # Hessian is wired but whose planar R2deriv is not. Gate on hasC_dxdv3d
                # instead: without it a potential lacking the 3D Hessian would hit the
                # NULL-safe C aggregators (silently 0) and produce a wrong variational
                # result, so fall back to the (general, correct) Python integrator then.
                allHasC = _check_c(pot) and _check_c(pot, dxdv3d=True)
            else:
                allHasC = _check_c(pot) and _check_c(pot, dxdv=True)
            # No pure-Python symplectic variational integrator exists, so (like
            # the RK methods) fall back to odeint when the potential lacks the
            # adequate C implementation for phase-space-volume integration.
            if not ext_loaded or not allHasC:
                method = "odeint"
                if not ext_loaded:  # pragma: no cover
                    warnings.warn(
                        "Cannot use C integration because C extension not loaded (using %s instead)"
                        % (method),
                        galpyWarning,
                    )
                else:
                    warnings.warn(
                        "Using odeint because not all used potential have adequate C implementations to integrate phase-space volumes",
                        galpyWarning,
                    )
        # Implementation with parallel_map in Python
        if True or not "_c" in method or not ext_loaded or force_map:
            if "_c" not in method:  # the python dxdv integrators read on the host
                _refuse_numpy_integrator_on_cuda(method)
            if self.dim() == 1:
                # 1D (linear) orbit: the deviation is a raw [dx,dv] 2-vector,
                # so rectIn/rectOut (cyl<->rect) are moot and not passed.
                out, msg = integrateLinearOrbit_dxdv(
                    self._pot,
                    self.vxvv,
                    dxdv,
                    t,
                    method,
                    progressbar=progressbar,
                    numcores=numcores,
                    dt=dt,
                    rtol=rtol,
                    atol=atol,
                )
            elif self.dim() == 2:
                out, msg = integratePlanarOrbit_dxdv(
                    self._pot,
                    self.vxvv,
                    dxdv,
                    t,
                    method,
                    rectIn,
                    rectOut,
                    progressbar=progressbar,
                    numcores=numcores,
                    dt=dt,
                    rtol=rtol,
                    atol=atol,
                )
            else:
                out, msg = integrateFullOrbit_dxdv(
                    self._pot,
                    self.vxvv,
                    dxdv,
                    t,
                    method,
                    rectIn,
                    rectOut,
                    progressbar=progressbar,
                    numcores=numcores,
                    dt=dt,
                    rtol=rtol,
                    atol=atol,
                )
        # Store orbit internally
        self.orbit_dxdv = out
        self.orbit = self.orbit_dxdv[..., : self.phasedim()]
        return None

    @physical_conversion("frequency")
    @shapeDecorator
    def lyapunov(
        self,
        ts,
        pot=None,
        method="dop853_c",
        renorm_every=10,
        dxdv0=None,
        spectrum=False,
        progressbar=False,
        dt=None,
        numcores=1,
        force_map=False,
        rtol=None,
        atol=None,
        **kwargs,
    ):
        r"""
        Estimate the largest Lyapunov exponent (or the full Lyapunov spectrum)
        using the variational equations.

        The deviation vector is propagated with the linearized (variational)
        equations of motion (see ``integrate_dxdv``) and renormalized to its
        initial norm every ``renorm_every`` output times (Benettin et al. 1980
        method). The running estimate

        .. math:: \lambda(t) = \frac{1}{t-t_0}\,\sum \ln \frac{|\delta x|}{|\delta x_0|}

        is returned at all output times, such that its convergence can be
        assessed; the final value is the best estimate of the largest Lyapunov
        exponent. For regular orbits, :math:`\lambda(t)` decays as
        :math:`\ln(t)/t`, while for chaotic orbits it converges to a positive
        value.

        When ``spectrum=True``, the full Lyapunov spectrum (all ``phasedim``
        exponents) is computed instead, using the classic generalization of
        the renormalization method (Benettin et al. 1980, part 2; Shimada &
        Nagashima 1979): an orthonormal set of ``phasedim`` deviation vectors
        is propagated simultaneously and re-orthonormalized with a QR
        decomposition every ``renorm_every`` output times; the running
        estimate of the :math:`i`-th exponent is the accumulated
        :math:`\sum \ln |R_{ii}|` of the QR growth factors divided by the
        elapsed time.

        Parameters
        ----------
        ts : list, numpy.ndarray or Quantity
            List of equispaced times at which to compute the running Lyapunov estimate. The initial condition is ts[0]. (note that for method='odeint', method='dop853', and method='dop853_c', the time array can be non-equispaced).
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…), optional
            Gravitational field to integrate the orbit in. Default is the gravitational field used in the last orbit integration.
        method : str, optional
            Integration method; see ``integrate_dxdv`` for the possible (non-symplectic) methods. Default is 'dop853_c'.
        renorm_every : int, optional
            Renormalize the deviation vector to its initial norm every ``renorm_every`` output time intervals. Default is 10.
        dxdv0 : numpy.ndarray, optional
            Initial phase-space deviation vector in *rectangular* coordinates [dx,dy,dvx,dvy] (planar orbits) or [dx,dy,dz,dvx,dvy,dvz] (3D orbits); shape (phasedim,) [same deviation for all orbits] or (\*input_shape, phasedim). Because the variational equations are linear, the overall normalization is irrelevant. Default is the unit vector with equal components along all phase-space directions. When ``spectrum=True``, the (normalized) ``dxdv0`` is used as the *first* deviation vector and completed to an orthonormal basis; the default initial basis is the identity.
        spectrum : bool, optional
            If True, compute the full Lyapunov spectrum (all ``phasedim`` exponents) instead of only the largest exponent; see the Returns section for the output format. Default is False.
        progressbar : bool, optional
            If True, display a tqdm progress bar when integrating multiple orbits (requires tqdm to be installed!); shown for each renormalization segment. Default is False.
        dt : float, optional
            If set, force the integrator to use this basic stepsize; must be an integer divisor of output stepsize (only works for the C integrators that use a fixed stepsize) (can be Quantity).
        numcores : int, optional
            Number of cores to use for Python-based multiprocessing (pure Python or using force_map=True). Default is 1 (serial), unlike elsewhere in galpy: the Lyapunov calculation integrates the variational equations in many short segments (one per ``renorm_every``), so each parallel task is far shorter than the ~10 ms it costs to fork a worker for it, and forking makes the calculation ~100x slower. Raise it only if each segment is genuinely long.
        force_map : bool, optional
            If True, force use of Python-based multiprocessing (not recommended). Default is False.
        rtol : float, optional
            Relative tolerance. Default is None.
        atol : float, optional
            Absolute tolerance. Default is None.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        numpy.ndarray or Quantity [\*input_shape,nt] or [\*input_shape,phasedim,nt]
            For ``spectrum=False`` (default): running estimate :math:`\lambda(t)` of the largest Lyapunov exponent at the output times. For ``spectrum=True``: running estimates :math:`\lambda_i(t)` of all ``phasedim`` Lyapunov exponents, such that ``out[...,i,:]`` is the running estimate of the :math:`i`-th exponent; the exponents are ordered from largest to smallest by construction of the algorithm (asymptotically; finite-time estimates of nearly-degenerate exponents may transiently swap). In both cases, the entry for the initial time ts[0] is NaN (no elapsed time yet).

        Notes
        -----
        - Only implemented for 4D (planar) and 6D (3D) orbits.
        - The previously integrated orbit stored in this instance (if any) is not affected.
        - For ``spectrum=True``, the absolute values :math:`|R_{ii}|` of the diagonal of the QR decomposition are used as the growth factors, so the sign convention of the QR routine is irrelevant. For the Hamiltonian flows integrated here, the exponents obey :math:`\sum_i \lambda_i = 0` (phase-space volume conservation) and come in :math:`\pm` pairs (:math:`\lambda_i = -\lambda_{\mathrm{phasedim}+1-i}`); the deviation of the computed spectrum from these relations is a useful convergence/accuracy check.
        - References: Benettin et al. (1980, Meccanica 15, 9 and Meccanica 15, 21); Shimada & Nagashima (1979, Prog. Theor. Phys. 61, 1605); see also Skokos (2010, Lect. Notes Phys. 790, 63).
        - 2026-06-09 - Written - Bovy (UofT)
        - 2026-06-10 - Added spectrum= option - Bovy (UofT)

        """
        if not (self.phasedim() == 4 or self.phasedim() == 6):
            raise AttributeError(
                "lyapunov is only implemented for 4D (planar) and 6D (3D) orbits"
            )
        self.check_integrator(method, no_symplec=True)
        if pot is None:
            try:
                pot = self._pot
            except AttributeError:
                raise AttributeError("Integrate orbit first or specify pot=")
        pot = _check_potential_list_and_deprecate(pot)
        _check_potential_dim(self, pot)
        _check_consistent_units(self, pot)
        # Parse ts
        if _APY_LOADED and isinstance(ts, units.Quantity):
            ts = conversion.parse_time(ts, ro=self._ro, vo=self._vo)
        ts = numpy.array(ts, dtype="float64")
        if len(ts) < 2:
            raise ValueError("Input time array must have at least two times")
        if not dt is None:
            dt = conversion.parse_time(dt, ro=self._ro, vo=self._vo)
        renorm_every = int(renorm_every)
        if renorm_every < 1:
            raise ValueError("renorm_every must be a positive integer")
        # Resolve the C-capability fallback once here, such that the
        # warning is not emitted for every renormalization segment;
        # this mirrors the check in integrate_dxdv
        if "_c" in method:
            if self.phasedim() == 6:
                allHasC = _check_c(pot) and _check_c(pot, dxdv3d=True)
            else:
                allHasC = _check_c(pot) and _check_c(pot, dxdv=True)
            if not ext_loaded or not allHasC:
                method = "odeint"
                if not ext_loaded:  # pragma: no cover
                    warnings.warn(
                        "Cannot use C integration because C extension not loaded (using %s instead)"
                        % (method),
                        galpyWarning,
                    )
                else:
                    warnings.warn(
                        "Using odeint because not all used potential have adequate C implementations to integrate phase-space volumes",
                        galpyWarning,
                    )
        phasedim = self.phasedim()
        norb = self.vxvv.shape[0]
        nt = len(ts)
        # Parse the initial deviation vector (rectangular coordinates)
        if not (spectrum and dxdv0 is None):
            if dxdv0 is None:
                dxdv0 = numpy.ones(phasedim) / numpy.sqrt(phasedim)
            dxdv0 = numpy.array(dxdv0, dtype="float64")
            if dxdv0.ndim == 1:
                dxdv0 = numpy.tile(dxdv0, (norb, 1))
            else:
                dxdv0 = dxdv0.reshape((-1, dxdv0.shape[-1]))
            if dxdv0.shape != (norb, phasedim):
                raise ValueError(
                    "Input dxdv0 must have shape (phasedim,) or (*input_shape,phasedim)"
                )
            d0norm = numpy.linalg.norm(dxdv0, axis=-1)
            if numpy.any(d0norm == 0.0):
                raise ValueError("Input dxdv0 must have non-zero norm")
        if spectrum:
            # Full Lyapunov spectrum (Benettin et al. 1980, part 2; Shimada &
            # Nagashima 1979): propagate an orthonormal basis of phasedim
            # deviation vectors over segments of renorm_every output
            # intervals, QR-orthonormalize the basis at the end of each
            # segment, and accumulate the per-direction log growth factors
            # log|R_ii| (absolute values, such that the sign convention of the
            # QR routine is irrelevant)
            if dxdv0 is None:
                # Default initial basis: the identity
                cur_Q = numpy.tile(numpy.eye(phasedim), (norb, 1, 1))
            else:
                # Use the supplied dxdv0 (normalized) as the first deviation
                # vector and complete it to an orthonormal basis: the QR
                # factorization of [dxdv0,I] has full rank for any non-zero
                # dxdv0 and its first Q column is +/- dxdv0/|dxdv0|
                cur_Q = numpy.linalg.qr(
                    numpy.concatenate(
                        (
                            dxdv0[:, :, None],
                            numpy.tile(numpy.eye(phasedim), (norb, 1, 1)),
                        ),
                        axis=-1,
                    )
                )[0]
            elapsed = ts - ts[0]
            lam = numpy.empty((norb, phasedim, nt))
            lam[:, :, 0] = numpy.nan
            logsum = numpy.zeros((norb, phasedim))
            cur_vxvv = self.vxvv.copy()
            ii = 0
            while ii < nt - 1:
                jj = min(ii + renorm_every, nt - 1)
                # Stack the phasedim basis vectors of each orbit as phasedim
                # copies of that orbit, such that a single integrate_dxdv call
                # per segment propagates the entire basis
                tmpo = Orbit(numpy.repeat(cur_vxvv, phasedim, axis=0))
                tmpo.integrate_dxdv(
                    cur_Q.transpose(0, 2, 1).reshape((norb * phasedim, phasedim)),
                    ts[ii : jj + 1],
                    pot,
                    method=method,
                    progressbar=progressbar,
                    dt=dt,
                    numcores=numcores,
                    force_map=force_map,
                    rectIn=True,
                    rectOut=True,
                    rtol=rtol,
                    atol=atol,
                )
                dev = tmpo.orbit_dxdv[:, :, phasedim:]
                # devmat[o,t,c,k] = component c of propagated basis vector k
                # of orbit o at output time t of this segment
                devmat = dev.reshape((norb, phasedim, jj + 1 - ii, phasedim)).transpose(
                    0, 2, 3, 1
                )
                # Because each segment starts from an orthonormal basis,
                # log|R_kk(t)| of the QR factorization at output time t is the
                # log growth factor along direction k since the segment start
                qq, rr = numpy.linalg.qr(devmat[:, 1:])
                logr = numpy.log(numpy.fabs(numpy.diagonal(rr, axis1=-2, axis2=-1)))
                # Running estimate at the output times in this segment
                lam[:, :, ii + 1 : jj + 1] = (
                    (logsum[:, None] + logr) / elapsed[None, ii + 1 : jj + 1, None]
                ).transpose(0, 2, 1)
                logsum += logr[:, -1]
                # Restart from the orthonormalized basis at the segment end
                cur_Q = qq[:, -1]
                cur_vxvv = tmpo.orbit[::phasedim, -1, :]
                ii = jj
            return lam
        # Benettin et al. (1980) loop: integrate the deviation vector over
        # segments of renorm_every output intervals, renormalizing it to its
        # initial norm at the end of each segment and accumulating the log
        # growth factors
        elapsed = ts - ts[0]
        lam = numpy.empty((norb, nt))
        lam[:, 0] = numpy.nan
        logsum = numpy.zeros(norb)
        cur_vxvv = self.vxvv.copy()
        cur_dxdv = dxdv0.copy()
        ii = 0
        while ii < nt - 1:
            jj = min(ii + renorm_every, nt - 1)
            tmpo = Orbit(cur_vxvv)
            tmpo.integrate_dxdv(
                cur_dxdv,
                ts[ii : jj + 1],
                pot,
                method=method,
                progressbar=progressbar,
                dt=dt,
                numcores=numcores,
                force_map=force_map,
                rectIn=True,
                rectOut=True,
                rtol=rtol,
                atol=atol,
            )
            dev = tmpo.orbit_dxdv[:, :, phasedim:]
            devnorm = numpy.linalg.norm(dev, axis=-1)
            # Running estimate at the output times in this segment
            lam[:, ii + 1 : jj + 1] = (
                logsum[:, None] + numpy.log(devnorm[:, 1:] / d0norm[:, None])
            ) / elapsed[None, ii + 1 : jj + 1]
            # Renormalize the deviation vector to its initial norm
            endnorm = devnorm[:, -1]
            logsum += numpy.log(endnorm / d0norm)
            cur_dxdv = dev[:, -1, :] * (d0norm / endnorm)[:, None]
            cur_vxvv = tmpo.orbit[:, -1, :]
            ii = jj
        return lam

    def flip(self, inplace=False):
        """
        Flip an orbit's initial conditions such that the velocities are minus the original velocities.

        Parameters
        ----------
        inplace : bool, optional
            If True, flip the orbit in-place, that is, without returning a new instance and also flip the velocities of the integrated orbit (if it exists). Default is False.

        Returns
        -------
        Orbit
            If inplace=False, returns a new Orbit instance that has the velocities of the current orbit flipped. If inplace=True, flips all velocities of current instance.

        Notes
        -----
        - 2019-03-02 - Written - Bovy (UofT)

        """
        if inplace:
            _pd = self.phasedim()
            self.vxvv = _flip_velocity_columns(self.vxvv, _pd)
            # vxvv is only phasedim bookkeeping for a backend Orbit -- the IC the
            # integrator actually uses is _ic_backend, so flipping vxvv alone
            # leaves the orbit integrating UNFLIPPED (silently, with no error).
            if getattr(self, "_ic_backend", None) is not None:
                self._ic_backend = _flip_velocity_columns(self._ic_backend, _pd)
            if hasattr(self, "orbit"):
                self.orbit = _flip_velocity_columns(self.orbit, _pd)
                if hasattr(self, "_orbInterp"):
                    delattr(self, "_orbInterp")
            return None
        orbSetupKwargs = {
            "ro": self._ro,
            "vo": self._vo,
            "zo": self._zo,
            "solarmotion": self._solarmotion,
        }
        if getattr(self, "_ic_backend", None) is not None:
            # build from the BACKEND IC: going through self.vxvv would rebuild
            # from the numpy bookkeeping and silently drop both the backend
            # values and the gradient attached to them
            out = Orbit(
                _flip_velocity_columns(self._ic_backend, self.phasedim()),
                **orbSetupKwargs,
            )
            out._roSet = self._roSet
            out._voSet = self._voSet
            out.reshape(self.shape)
            return out
        if self.phasedim() == 2:
            orbSetupKwargs.pop("zo", None)
            orbSetupKwargs.pop("solarmotion", None)
            out = Orbit(
                numpy.array([self.vxvv[..., 0], -self.vxvv[..., 1]]).T, **orbSetupKwargs
            )
        elif self.phasedim() == 3:
            out = Orbit(
                numpy.array(
                    [self.vxvv[..., 0], -self.vxvv[..., 1], -self.vxvv[..., 2]]
                ).T,
                **orbSetupKwargs,
            )
        elif self.phasedim() == 4:
            out = Orbit(
                numpy.array(
                    [
                        self.vxvv[..., 0],
                        -self.vxvv[..., 1],
                        -self.vxvv[..., 2],
                        self.vxvv[..., 3],
                    ]
                ).T,
                **orbSetupKwargs,
            )
        elif self.phasedim() == 5:
            out = Orbit(
                numpy.array(
                    [
                        self.vxvv[..., 0],
                        -self.vxvv[..., 1],
                        -self.vxvv[..., 2],
                        self.vxvv[..., 3],
                        -self.vxvv[..., 4],
                    ]
                ).T,
                **orbSetupKwargs,
            )
        elif self.phasedim() == 6:
            out = Orbit(
                numpy.array(
                    [
                        self.vxvv[..., 0],
                        -self.vxvv[..., 1],
                        -self.vxvv[..., 2],
                        self.vxvv[..., 3],
                        -self.vxvv[..., 4],
                        self.vxvv[..., 5],
                    ]
                ).T,
                **orbSetupKwargs,
            )
        out._roSet = self._roSet
        out._voSet = self._voSet
        # Make sure the output has the same shape as the original Orbit
        out.reshape(self.shape)
        return out

    @shapeDecorator
    def getOrbit(self):
        r"""
        Return previously calculated orbits.

        Returns
        -------
        numpy.ndarray [\*input_shape,nt,nphasedim]
            Integrated orbit.

        Notes
        -----
        - 2019-03-02 - Written - Bovy (UofT)
        """
        # A backend (jax/torch) orbit from an in-backend integrator is returned
        # as-is (preserving the autodiff graph; torch tensors also lack .copy()).
        if is_backend_array(self.orbit):
            return _backend_safe_copy(self.orbit)
        return self.orbit.copy()

    @shapeDecorator
    def getOrbit_dxdv(self):
        r"""
        Return a previously calculated integration of a small phase-space volume (with integrate_dxdv).

        Returns
        -------
        numpy.ndarray [\*input_shape,nt,nphasedim]
            Integrated orbit's phase-space volume.

        Notes
        -----
        - 2019-05-21: Written by Bovy (UofT)

        """
        return self.orbit_dxdv[..., self.phasedim() :].copy()

    @physical_conversion("energy")
    @shapeDecorator
    def E(self, *args, **kwargs):
        r"""
        Calculate the energy.

        Parameters
        ----------
        t : numeric, numpy.ndarray, or Quantity, optional
            Time at which to get the energy. Default is the initial time.
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…), optional
            Gravitational potential to use to compute the energy (DissipativeForce instances are ignored). Default is the gravitational field used to integrate the orbit.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Energy.

        Notes
        -----
        - 2019-03-01 - Written - Bovy (UofT)

        """
        if not kwargs.get("pot", None) is None:
            kwargs["pot"] = _check_potential_list_and_deprecate(kwargs.get("pot"))
        _check_consistent_units(self, kwargs.get("pot", None))
        if not "pot" in kwargs or kwargs["pot"] is None:
            try:
                pot = self._pot
            except AttributeError:
                raise AttributeError("Integrate orbits or specify pot=")
            if "pot" in kwargs and kwargs["pot"] is None:
                kwargs.pop("pot")
        else:
            pot = kwargs.pop("pot")
        if self.dim() == 2:
            pot = toPlanarPotential(pot)
        if len(args) > 0:
            t = args[0]
        else:
            t = 0.0
        # Get orbit
        thiso = self._call_internal(*args, **kwargs)
        onet = len(thiso.shape) == 2
        # a backend time (possibly traced) is shaped on its own namespace
        _txp = get_namespace(t) if is_backend_array(t) else numpy
        if onet:
            thiso = thiso[:, numpy.newaxis, :]
            t = numpy.atleast_1d(t) if _txp is numpy else _txp.reshape(t, (-1,))
        # kinetic terms on the potential's (forced) namespace: a CUDA potential
        # cannot be added to a numpy thiso
        _, _tk = _resolve_accessor_namespace(thiso)
        # ... and on a backend potential parameter's: a numpy thiso plus a torch
        # potential term drops to numpy
        _pp = param_grad_array(pot, any_backend=forced_backend() is None)
        if _pp is not None and not is_backend_array(_tk):
            (_tk,) = coerce_coords(
                namespace_from_arrays((_pp,)), _tk, device=device_of(_pp)
            )

        def _E_flat(evaluator, coords, phi=None):
            # the fallback on a backend: one call on the flattened (time, orbit)
            # grid (a potential may refuse 2D arrays), not a per-point numpy loop
            xpk = namespace_from_arrays((_tk,))
            shape = tuple(coords[0].shape)
            tt = xpk.broadcast_to(xpk.reshape(like(_tk, t), (-1, 1)), shape)
            kw = {} if phi is None else {"phi": xpk.reshape(phi, (-1,))}
            flat = [xpk.reshape(c, (-1,)) for c in coords]
            tt = xpk.reshape(tt, (-1,))
            try:
                out = evaluator(pot, *flat, t=tt, use_physical=False, **kw)
            except (ValueError, TypeError, IndexError, RuntimeError):
                # a scalar-only potential: per point, stacked on the backend
                out = xpk.stack(
                    [
                        evaluator(
                            pot,
                            *[c[ii] for c in flat],
                            t=tt[ii],
                            use_physical=False,
                            **{k: v[ii] for k, v in kw.items()},
                        )
                        for ii in range(flat[0].shape[0])
                    ]
                )
            return xpk.reshape(out, shape).T

        if self.phasedim() == 2:
            try:
                out = (
                    evaluatelinearPotentials(
                        pot,
                        thiso[0],
                        t=_txp.tile(t, thiso[0].T.shape[:-1] + (1,)).T,
                        use_physical=False,
                    )
                    + _tk[1] ** 2.0 / 2.0
                ).T
            except (ValueError, TypeError, IndexError, RuntimeError):
                if is_backend_array(_tk):
                    out = (
                        _E_flat(evaluatelinearPotentials, (_tk[0],))
                        + (_tk[1] ** 2.0 / 2.0).T
                    )
                else:
                    out = (
                        numpy.array(
                            to_host(
                                [
                                    [
                                        evaluatelinearPotentials(
                                            pot,
                                            thiso[0][ii][jj],
                                            t=t[ii],
                                            use_physical=False,
                                        )
                                        for ii in range(len(thiso[0]))
                                    ]
                                    for jj in range(self.size)
                                ]
                            )
                        )
                        + (thiso[1] ** 2.0 / 2.0).T
                    )
        elif self.phasedim() == 3:
            try:
                out = (
                    evaluateplanarPotentials(
                        pot,
                        thiso[0],
                        t=_txp.tile(t, thiso[0].T.shape[:-1] + (1,)).T,
                        use_physical=False,
                    )
                    + _tk[1] ** 2.0 / 2.0
                    + _tk[2] ** 2.0 / 2.0
                ).T
            except (ValueError, TypeError, IndexError, RuntimeError):
                if is_backend_array(_tk):
                    out = (
                        _E_flat(evaluateplanarPotentials, (_tk[0],))
                        + (_tk[1] ** 2.0 / 2.0 + _tk[2] ** 2.0 / 2.0).T
                    )
                else:
                    out = (
                        numpy.array(
                            to_host(
                                [
                                    [
                                        evaluateplanarPotentials(
                                            pot,
                                            thiso[0][ii][jj],
                                            t=t[ii],
                                            use_physical=False,
                                        )
                                        for ii in range(len(thiso[0]))
                                    ]
                                    for jj in range(self.size)
                                ]
                            )
                        )
                        + (thiso[1] ** 2.0 / 2.0 + thiso[2] ** 2.0 / 2.0).T
                    )
        elif self.phasedim() == 4:
            try:
                out = (
                    evaluateplanarPotentials(
                        pot,
                        thiso[0],
                        phi=thiso[-1],
                        t=_txp.tile(t, thiso[0].T.shape[:-1] + (1,)).T,
                        use_physical=False,
                    )
                    + _tk[1] ** 2.0 / 2.0
                    + _tk[2] ** 2.0 / 2.0
                ).T
            except (ValueError, TypeError, IndexError, RuntimeError):
                if is_backend_array(_tk):
                    out = (
                        _E_flat(evaluateplanarPotentials, (_tk[0],), phi=_tk[-1])
                        + (_tk[1] ** 2.0 / 2.0 + _tk[2] ** 2.0 / 2.0).T
                    )
                else:
                    out = (
                        numpy.array(
                            to_host(
                                [
                                    [
                                        evaluateplanarPotentials(
                                            pot,
                                            thiso[0][ii][jj],
                                            t=t[ii],
                                            phi=thiso[-1][ii][jj],
                                            use_physical=False,
                                        )
                                        for ii in range(len(thiso[0]))
                                    ]
                                    for jj in range(self.size)
                                ]
                            )
                        )
                        + (thiso[1] ** 2.0 / 2.0 + thiso[2] ** 2.0 / 2.0).T
                    )
        elif self.phasedim() == 5:
            z = kwargs.get("_z", 1.0) * thiso[3]  # For ER and Ez
            vz = kwargs.get("_vz", 1.0) * thiso[4]  # For ER and Ez
            _zk = kwargs.get("_z", 1.0) * _tk[3]
            _vzk = kwargs.get("_vz", 1.0) * _tk[4]
            try:
                out = (
                    evaluatePotentials(
                        pot,
                        thiso[0],
                        z,
                        t=_txp.tile(t, thiso[0].T.shape[:-1] + (1,)).T,
                        use_physical=False,
                    )
                    + _tk[1] ** 2.0 / 2.0
                    + _tk[2] ** 2.0 / 2.0
                    + (kwargs.get("_vz", 1.0) * _tk[4]) ** 2.0 / 2.0
                ).T
            except (ValueError, TypeError, IndexError, RuntimeError):
                if is_backend_array(_tk):
                    out = (
                        _E_flat(evaluatePotentials, (_tk[0], _zk))
                        + (
                            _tk[1] ** 2.0 / 2.0 + _tk[2] ** 2.0 / 2.0 + _vzk**2.0 / 2.0
                        ).T
                    )
                else:
                    out = (
                        numpy.array(
                            to_host(
                                [
                                    [
                                        evaluatePotentials(
                                            pot,
                                            thiso[0][ii][jj],
                                            z[ii][jj],
                                            t=t[ii],
                                            use_physical=False,
                                        )
                                        for ii in range(len(thiso[0]))
                                    ]
                                    for jj in range(self.size)
                                ]
                            )
                        )
                        + (
                            thiso[1] ** 2.0 / 2.0
                            + thiso[2] ** 2.0 / 2.0
                            + vz**2.0 / 2.0
                        ).T
                    )
        elif self.phasedim() == 6:
            z = kwargs.get("_z", 1.0) * thiso[3]  # For ER and Ez
            vz = kwargs.get("_vz", 1.0) * thiso[4]  # For ER and Ez
            _zk = kwargs.get("_z", 1.0) * _tk[3]
            _vzk = kwargs.get("_vz", 1.0) * _tk[4]
            try:
                out = (
                    evaluatePotentials(
                        pot,
                        thiso[0],
                        z,
                        phi=thiso[-1],
                        t=_txp.tile(t, thiso[0].T.shape[:-1] + (1,)).T,
                        use_physical=False,
                    )
                    + _tk[1] ** 2.0 / 2.0
                    + _tk[2] ** 2.0 / 2.0
                    + (kwargs.get("_vz", 1.0) * _tk[4]) ** 2.0 / 2.0
                ).T
            except (ValueError, TypeError, IndexError, RuntimeError):
                if is_backend_array(_tk):
                    out = (
                        _E_flat(evaluatePotentials, (_tk[0], _zk), phi=_tk[-1])
                        + (
                            _tk[1] ** 2.0 / 2.0 + _tk[2] ** 2.0 / 2.0 + _vzk**2.0 / 2.0
                        ).T
                    )
                else:
                    out = (
                        numpy.array(
                            to_host(
                                [
                                    [
                                        evaluatePotentials(
                                            pot,
                                            thiso[0][ii][jj],
                                            z[ii][jj],
                                            t=t[ii],
                                            phi=thiso[-1][ii][jj],
                                            use_physical=False,
                                        )
                                        for ii in range(len(thiso[0]))
                                    ]
                                    for jj in range(self.size)
                                ]
                            )
                        )
                        + (
                            thiso[1] ** 2.0 / 2.0
                            + thiso[2] ** 2.0 / 2.0
                            + vz**2.0 / 2.0
                        ).T
                    )
        if onet:
            return out[:, 0]
        else:
            return out

    @physical_conversion("action")
    @shapeDecorator
    def L(self, *args, **kwargs):
        r"""
        Calculate the angular momentum at time t.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the angular momentum. Default is the initial time.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt,3]
            Angular momentum.

        Notes
        -----
        - 2019-03-01 - Written - Bovy (UofT)

        """
        if self.dim() == 1:
            raise AttributeError("'linear Orbit has no angular momentum")
        # Get orbit
        if self.dim() == 2:
            thiso = self._call_internal(*args, **kwargs)
            return (thiso[0] * thiso[2]).T
        elif self.phasedim() == 5:
            raise AttributeError(
                "You must track the azimuth to get the angular momentum of a 3D Orbit"
            )
        else:  # phasedim == 6
            old_physical = kwargs.get("use_physical", None)
            kwargs["use_physical"] = False
            kwargs["dontreshape"] = True
            vx = self.vx(*args, **kwargs)
            vy = self.vy(*args, **kwargs)
            vz = self.vz(*args, **kwargs)
            x = self.x(*args, **kwargs)
            y = self.y(*args, **kwargs)
            z = self.z(*args, **kwargs)
            # Resolve a single namespace from all six components: under a forced
            # backend some accessors return a backend Tensor while others stay
            # numpy, so coerce them onto xp before the cross-product (no-op when
            # xp is numpy -> numpy path stays byte-identical).
            xp = get_namespace(x, y, z, vx, vy, vz)
            if xp is not numpy:
                x, y, z = xp.asarray(x), xp.asarray(y), xp.asarray(z)
                vx, vy, vz = xp.asarray(vx), xp.asarray(vy), xp.asarray(vz)
            out = xp.stack([y * vz - z * vy, z * vx - x * vz, x * vy - y * vx], axis=-1)
            if xp is numpy:
                # stack(axis=-1) of the F-contiguous accessor outputs is not
                # C-contiguous for ensemble shapes; restore the historical
                # numpy.zeros()+assign C-contiguous layout so the numpy result is
                # byte-identical in BOTH data and flags. No-op (no copy) when the
                # result is already C-contiguous (the common single-orbit case).
                out = numpy.ascontiguousarray(out)
            if not old_physical is None:
                kwargs["use_physical"] = old_physical
            else:
                kwargs.pop("use_physical")
            kwargs.pop("dontreshape")
            return out

    @physical_conversion("action")
    @shapeDecorator
    def Lz(self, *args, **kwargs):
        r"""
        Calculate the z-component of the angular momentum at time t.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the angular momentum. Default is the initial time.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            z-component of the angular momentum.

        Notes
        -----
        - 2019-03-01 - Written - Bovy (UofT)

        """
        thiso = self._call_internal(*args, **kwargs)
        return _backend_T(_accessor_out(thiso[0] * thiso[2], kwargs))

    @physical_conversion("energy")
    @shapeDecorator
    def ER(self, *args, **kwargs):
        r"""
        Calculate the radial energy.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the radial energy. Default is the initial time.
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
            Gravitational potential to use for the calculation (DissipativeForce instances are ignored). Default is the gravitational field used to integrate the orbit.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Radial energy.

        Notes
        -----
        - 2019-03-01 - Written - Bovy (UofT)

        """
        old_physical = kwargs.get("use_physical", None)
        kwargs["use_physical"] = False
        kwargs["_z"] = 0.0
        kwargs["_vz"] = 0.0
        kwargs["dontreshape"] = True
        out = self.E(*args, **kwargs)
        if not old_physical is None:
            kwargs["use_physical"] = old_physical
        else:
            kwargs.pop("use_physical")
        kwargs.pop("_z")
        kwargs.pop("_vz")
        kwargs.pop("dontreshape")
        return out

    @physical_conversion("energy")
    @shapeDecorator
    def Ez(self, *args, **kwargs):
        r"""
        Calculate the vertical energy.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the vertical energy. Default is the initial time.
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
            Gravity potential to use for the calculation (DissipativeForce instances are ignored). Default is the gravitational field used to integrate the orbit.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Vertical energy.

        Notes
        -----
        - 2019-03-01 - Written - Bovy (UofT)

        """
        old_physical = kwargs.get("use_physical", None)
        kwargs["use_physical"] = False
        kwargs["dontreshape"] = True
        tE = self.E(*args, **kwargs)
        kwargs["_z"] = 0.0
        kwargs["_vz"] = 0.0
        out = tE - self.E(*args, **kwargs)
        if not old_physical is None:
            kwargs["use_physical"] = old_physical
        else:
            kwargs.pop("use_physical")
        kwargs.pop("_z")
        kwargs.pop("_vz")
        kwargs.pop("dontreshape")
        return out

    @physical_conversion("energy")
    @shapeDecorator
    def Jacobi(self, *args, **kwargs):
        r"""
        Calculate the Jacobi integral E - Omega L.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the Jacobi integral. Default is the initial time.
        OmegaP : numeric or Quantity, optional
            Pattern speed.
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
            Gravity potential to use for the calculation (DissipativeForce instances are ignored). Default is the gravitational field used to integrate the orbit.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Jacobi integral.

        Notes
        -----
        - 2019-03-01 - Written - Bovy (UofT)

        """
        if not kwargs.get("pot", None) is None:
            kwargs["pot"] = _check_potential_list_and_deprecate(kwargs.get("pot"))
        _check_consistent_units(self, kwargs.get("pot", None))
        if not "OmegaP" in kwargs or kwargs["OmegaP"] is None:
            OmegaP = 1.0
            if not "pot" in kwargs or kwargs["pot"] is None:
                try:
                    pot = self._pot
                except AttributeError:
                    raise AttributeError("Integrate orbit or specify pot=")
            else:
                pot = kwargs["pot"]
            if isinstance(pot, (CompositePotential, planarCompositePotential)):
                for p in pot:
                    if hasattr(p, "OmegaP"):
                        OmegaP = p.OmegaP()
                        break
            else:
                if hasattr(pot, "OmegaP"):
                    OmegaP = pot.OmegaP()
            kwargs.pop("OmegaP", None)
        else:
            OmegaP = kwargs.pop("OmegaP")
        OmegaP = conversion.parse_frequency(
            numpy.array(OmegaP) if isinstance(OmegaP, list) else OmegaP,
            ro=self._ro,
            vo=self._vo,
        )
        # Make sure you are not using physical coordinates
        old_physical = kwargs.get("use_physical", None)
        kwargs["use_physical"] = False
        kwargs["dontreshape"] = True
        # a backend potential's pattern speed is a 0-d array, not a 3-vector
        if getattr(OmegaP, "ndim", 0) == 1 and len(OmegaP) == 3:
            thisOmegaP = OmegaP
            tL = self.L(*args, **kwargs)
            E = self.E(*args, **kwargs)
            _bk = tuple(a for a in (E, tL) if is_backend_array(a))
            if _bk:  # Omega . L on the backend (matmul over the last axis)
                E, tL = co_like(E, tL)
                out = E - namespace_from_arrays(_bk).matmul(tL, like(tL, thisOmegaP))
            elif len(tL.shape) == 2:  # 1 time
                out = E - numpy.einsum("i,ji->j", thisOmegaP, tL)
            else:
                out = E - numpy.einsum("i,jki->jk", thisOmegaP, tL)
        else:
            E, Lz = self.E(*args, **kwargs), self.Lz(*args, **kwargs)
            if (
                is_backend_array(E)
                and not is_backend_array(Lz)
                and (requires_backend_grad(E) or forced_backend() is None)
            ):
                # a backend potential (parameter): Lz joins E (an ndarray minus
                # a tensor drops to numpy)
                Lz = like(E, Lz)
            elif not is_backend_array(Lz):  # a numpy orbit: E, OmegaP on the host
                E, OmegaP = to_host(E), to_host(OmegaP)
            else:  # a per-orbit OmegaP: onto Lz's backend
                if isinstance(OmegaP, numpy.ndarray):
                    OmegaP = like(Lz, OmegaP)
            out = E - OmegaP * Lz
        if not old_physical is None:
            kwargs["use_physical"] = old_physical
        else:
            kwargs.pop("use_physical")
        kwargs.pop("dontreshape")
        return out

    def _setupaA(self, pot=None, type="staeckel", **kwargs):
        """
        Set up an actionAngle module for this Orbit.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential to use for the calculation (DissipativeForce instances are ignored). Default is the gravitational field used to integrate the orbit.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'spherical', 'isochroneApprox'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
            Options are:
                1) 'adiabatic'
                2) 'staeckel'
                3) 'isochroneApprox'
                4) 'spherical'
                5) 'staeckelTriaxial', which requires delta1= and delta2=, unless the potential supplies them, and takes rotation= for a potential with other axes (see actionAngleStaeckelTriaxial)

        Returns
        -------
        None

        Notes
        -----
        - With type='staeckel' and no delta=, delta is estimated automagically at the orbit's phase-space point(s); derivatives (jax/torch) treat that estimate as a constant, i.e., they are taken at fixed delta.
        - 2019-02-25 - Written based on OrbitTop._setupaA - Bovy (UofT)

        """
        from .. import actionAngle

        if not pot is None:
            pot = _check_potential_list_and_deprecate(pot)
        if self.dim() == 2 and (type == "staeckel" or type == "adiabatic"):
            # No reason to do Staeckel or adiabatic...
            type = "spherical"
        elif self.dim() == 1:
            raise RuntimeError(
                "Orbit action-angle methods are not supported for 1D orbits"
            )
        if type.lower() == "staeckeltriaxial" and (
            self.dim() != 3 or self.phasedim() != 6
        ):
            raise RuntimeError(
                "type='staeckelTriaxial' is only supported for 3D orbits that track the azimuth"
            )
        for name in ("delta1", "delta2"):
            if name in kwargs:
                kwargs[name] = conversion.parse_length(kwargs[name], ro=self._ro)
        # copies, because these are compared with those of the next call
        for name in ("delta1", "delta2", "rotation"):
            if name in kwargs and not is_backend_array(kwargs[name]):
                kwargs[name] = copy.deepcopy(kwargs[name])
        delta = kwargs.pop("delta", None)
        if not delta is None:
            delta = conversion.parse_length(delta, ro=self._ro)
            if numpy.ndim(delta) > 0 and not is_backend_array(delta):
                # a copy, because it is compared with that of the next call
                delta = numpy.array(delta)
        b = kwargs.pop("b", None)
        if not b is None:
            b = conversion.parse_length(b, ro=self._ro)
        if pot is None:
            try:
                pot = self._pot
            except AttributeError:
                raise AttributeError("Integrate orbit or specify pot=")
        if hasattr(self, "_aA"):
            if (
                (not pot is None and pot != self._aAPot)
                or (
                    not type is None
                    and type != self._aAType
                    and type != getattr(self, "_aA_fallback_for", None)
                )
                or (
                    not delta is None
                    and hasattr(self._aA, "_delta")
                    and _maybe_differs(delta, self._aA._delta)
                )
                or (
                    delta is None
                    and hasattr(self, "_aA_delta_automagic")
                    and not self._aA_delta_automagic
                )
                or (
                    not b is None
                    and hasattr(self._aA, "_aAI")
                    and _maybe_differs(b, self._aA._aAI.b)
                )
                or any(
                    # (also when these were given before and are not now)
                    _args_differ(kwargs.get(name), value)
                    for name, value in self._aA_triaxial_args.items()
                )
                or (
                    "ip" in kwargs
                    and hasattr(self._aA, "_aAI")
                    and (
                        _maybe_differs(kwargs["ip"].b, self._aA._aAI.b)
                        or _maybe_differs(kwargs["ip"]._amp, self._aA._aAI.amp)
                    )
                )
            ):
                for attr in list(self.__dict__):
                    if "_aA" in attr:
                        delattr(self, attr)
            else:
                return None
        _check_consistent_units(self, pot)
        self._aAPot = pot
        self._aAType = type
        self._aA_triaxial_args = {
            name: kwargs.get(name) for name in ("delta1", "delta2", "rotation")
        }
        # Setup
        if self._aAType.lower() == "adiabatic":
            self._aA = actionAngle.actionAngleAdiabatic(pot=self._aAPot, **kwargs)
        elif self._aAType.lower() == "staeckel":
            # try to make sure this is not 0
            _z = self.z(use_physical=False, dontreshape=True, _stored=True)
            # numpy.fabs on a backend array goes through Tensor.__array_wrap__,
            # which raises on the numpy/torch combination CI pins; the numpy call
            # is kept for numpy input so that path stays byte-identical.
            _absz = _z.__abs__() if is_backend_array(_z) else numpy.fabs(_z)
            tz = _z + (_absz < 1e-8) * (2.0 * (_z >= 0) - 1.0) * 1e-10
            self._aA_delta_automagic = False
            if delta is None:
                self._aA_delta_automagic = True
                try:
                    delta = actionAngle.estimateDeltaStaeckel(
                        self._aAPot,
                        self.R(use_physical=False, dontreshape=True, _stored=True),
                        tz,
                        no_median=True,
                        use_physical=False,
                    )
                except PotentialError as e:
                    if "deriv" in str(e):
                        raise PotentialError(
                            "Automagic calculation of delta parameter for Staeckel approximation failed because the necessary second derivatives of the given potential are not implemented; set delta= explicitly (to a single value or an array with the same shape as the orbits"
                        )
                    elif "non-axi" in str(e):
                        raise PotentialError(
                            "Automagic calculation of delta parameter for Staeckel approximation failed because the given potential is not axisymmetric; pass an axisymmetric potential instead"
                        )
                    else:  # pragma: no cover
                        raise
                # Decision: the automagic delta is a constant in derivatives.
                # It is a numerical choice of coordinate system, not part of the
                # model, so d/d(IC) and d/d(potential parameter) are taken at
                # fixed delta (and C keeps its native IC Jacobian).
                delta = stop_gradient(delta)
            # A delta that is still traced (jax.jit; jax.grad keeps a stopped
            # tracer) cannot go to numpy: keep it on the backend and clip it
            # functionally; everything else goes back to a writable numpy
            # array, because as_numpy's jax view is read-only and the clip below
            # is in place. No-op for numpy -> that path stays byte-identical.
            # ... and so does a backend delta the caller passed (a backend input
            # turns the backend on); the automagic one is a numpy constant
            delta_grad = (
                under_trace(delta)
                or requires_backend_grad(delta)
                or (
                    is_backend_array(delta)
                    and not self._aA_delta_automagic
                    and forced_backend() is None
                )
            )
            if is_backend_array(delta) and not delta_grad:
                delta = numpy.array(as_numpy(delta))
            # a jit-traced delta cannot pick the spherical fallback; Staeckel at
            # the clipped delta agrees with it to ~1e-10
            if (
                concretely_true((delta == 1e-6).all())
                if delta_grad
                else numpy.all(delta == 1e-6)
            ):
                self._setupaA(pot=pot, type="spherical")
                # stands in for the requested type: a repeat request reuses it
                # (else every e/rperi/rap call rebuilt it and its cached results)
                self._aA_fallback_for = type
            else:
                if hasattr(delta, "__len__"):
                    if delta_grad:
                        xp = get_namespace(delta)
                        delta = xp.where(delta < 1e-6, 1e-6, delta)
                    else:
                        delta[delta < 1e-6] = 1e-6
                self._aA = actionAngle.actionAngleStaeckel(
                    pot=self._aAPot, delta=delta, **kwargs
                )
        elif self._aAType.lower() == "isochroneapprox":
            from ..actionAngle import actionAngleIsochroneApprox

            self._aA = actionAngleIsochroneApprox(pot=self._aAPot, b=b, **kwargs)
        elif self._aAType.lower() == "spherical":
            self._aA = actionAngle.actionAngleSpherical(pot=self._aAPot, **kwargs)
        elif self._aAType.lower() == "staeckeltriaxial":
            self._aA = actionAngle.actionAngleStaeckelTriaxial(
                pot=self._aAPot, **kwargs
            )
        return None

    def _unbound_indx_and_aAkwargs(self):
        """Internal function to compute the index of unbound orbits"""
        if self.dim() == 2:
            Einf = evaluateplanarPotentials(
                toPlanarPotential(self._aAPot), _INF, use_physical=False
            )
        elif self.dim() == 3:
            Einf = evaluatePotentials(
                self._aAPot, _INF, 0.0, phi=0.0, use_physical=False
            )
        E = self.E(pot=self._aAPot, use_physical=False, dontreshape=True)
        # The unbound mask is a discrete selection that carries no gradient and
        # cannot be concretized from a differentiated energy (w.r.t. the
        # potential parameters or the phase-space point): indx=None then tells
        # the callers to evaluate every orbit (an unbound one raises there,
        # loudly, rather than being silently dropped).
        if under_trace(Einf, E) or requires_backend_grad(Einf, E):
            return None, {
                name: getattr(self._aA, f"_{name}")
                for name in ("delta", "delta1", "delta2")
                if hasattr(self._aA, f"_{name}")
            }
        # Otherwise a concrete numpy mask (no-op for numpy -> byte-identical).
        if is_backend_array(Einf):
            Einf = as_numpy(Einf)
        if numpy.isnan(Einf):
            Einf = numpy.inf  # Just try to proceed as best as possible, don't make assumptions about the potential
        indx = as_numpy(E) < Einf
        if hasattr(self._aA, "_delta"):
            # a 0-d backend delta has __len__ but cannot be indexed
            if hasattr(self._aA._delta, "__len__") and numpy.ndim(self._aA._delta):
                aAkwargs = {"delta": self._aA._delta[indx]}
            else:
                aAkwargs = {"delta": self._aA._delta}
        else:
            aAkwargs = {
                name: getattr(self._aA, f"_{name}")
                for name in ("delta1", "delta2")
                if hasattr(self._aA, f"_{name}")
            }
            for name, delta in aAkwargs.items():
                if numpy.ndim(delta) > 0:
                    aAkwargs[name] = (
                        delta.reshape(-1)
                        if is_backend_array(delta)
                        else numpy.ravel(delta)
                    )[indx]
        return indx, aAkwargs

    def _setup_EccZmaxRperiRap(self, pot=None, **kwargs):
        """Internal function to compute e,zmax,rperi,rap and cache it for reuse"""
        self._setupaA(pot=pot, **kwargs)
        if hasattr(self, "_aA_ecc"):
            return None
        R = self.R(use_physical=False, dontreshape=True)
        vR = self.vR(use_physical=False, dontreshape=True)
        vT = self.vT(use_physical=False, dontreshape=True)
        if self.dim() == 3:
            # try to make sure this is not 0
            _z = self.z(use_physical=False, dontreshape=True)
            # numpy.fabs on a backend array goes through Tensor.__array_wrap__,
            # which raises on the numpy/torch combination CI pins; the numpy call
            # is kept for numpy input so that path stays byte-identical.
            _absz = _z.__abs__() if is_backend_array(_z) else numpy.fabs(_z)
            tz = _z + (_absz < 1e-8) * (2.0 * (_z >= 0) - 1.0) * 1e-10
            tvz = self.vz(use_physical=False, dontreshape=True)
        elif self.dim() == 2:
            tz = numpy.zeros(self.size)
            tvz = numpy.zeros(self.size)
        # self.dim() == 1 error caught by _setupaA
        # A backend orbit (or a forced backend) runs on the backend, where the
        # aA classes' backend EccZmaxRperiRap paths carry the gradient; numpy
        # is a strict pass-through.
        xp = get_namespace(R, vR, vT, tz, tvz)
        R, vR, vT, tz, tvz = coerce_coords(xp, R, vR, vT, tz, tvz)
        # Exclude unbound orbits (aAkwargs deals with delta processing)
        indx, aAkwargs = self._unbound_indx_and_aAkwargs()
        # only non-axisymmetric methods need the azimuth
        phi = (
            coerce_coords(
                xp,
                self.phi(use_physical=False, dontreshape=True),
                device=device_of(R),
            )
            if "delta1" in aAkwargs
            else ()
        )
        if indx is None or (xp is not numpy and indx.all()):
            # differentiated (no mask) or all bound on a backend: every orbit
            (
                self._aA_ecc,
                self._aA_zmax,
                self._aA_rperi,
                self._aA_rap,
            ) = self._aA.EccZmaxRperiRap(
                R, vR, vT, tz, tvz, *phi, use_physical=False, **aAkwargs
            )
            return None
        # masked path: nan for the unbound orbits
        out = [xp.zeros_like(R) + numpy.nan for _ in range(4)]
        if numpy.sum(indx) > 0:
            res = self._aA.EccZmaxRperiRap(
                R[indx],
                vR[indx],
                vT[indx],
                tz[indx],
                tvz[indx],
                *(p[indx] for p in phi),
                use_physical=False,
                **aAkwargs,
            )
            # a differentiated aA parameter (delta) puts the results on its backend
            bk = tuple(r for r in res if is_backend_array(r))
            if xp is numpy and bk:
                xp = namespace_from_arrays(bk)
                out = [like(bk[0], o) for o in out]
            out = [set_at(xp, o, indx, r) for o, r in zip(out, res)]
        self._aA_ecc, self._aA_zmax, self._aA_rperi, self._aA_rap = out
        return None

    def _setup_actionsFreqsAngles(self, pot=None, **kwargs):
        """Internal function to compute the actions, frequencies, and angles and cache them for reuse"""
        # _stored=True: the actionAngle input is the orbit's own storage (the
        # accessors' forced-backend lift is for the caller, at the return)
        self._setupaA(pot=pot, **kwargs)
        if hasattr(self, "_aA_jr"):
            return None
        if self.dim() == 3:
            # try to make sure this is not 0
            _z = self.z(use_physical=False, dontreshape=True, _stored=True)
            # numpy.fabs on a backend array goes through Tensor.__array_wrap__,
            # which raises on the numpy/torch combination CI pins; the numpy call
            # is kept for numpy input so that path stays byte-identical.
            _absz = _z.__abs__() if is_backend_array(_z) else numpy.fabs(_z)
            tz = _z + (_absz < 1e-8) * (2.0 * (_z >= 0) - 1.0) * 1e-10
            tvz = self.vz(use_physical=False, dontreshape=True, _stored=True)
        elif self.dim() == 2:
            tz = numpy.zeros(self.size)
            tvz = numpy.zeros(self.size)
        # self.dim() == 1 error caught by _setupaA
        R = self.R(use_physical=False, dontreshape=True, _stored=True)
        vR = self.vR(use_physical=False, dontreshape=True, _stored=True)
        vT = self.vT(use_physical=False, dontreshape=True, _stored=True)
        phi = self.phi(use_physical=False, dontreshape=True, _stored=True)
        # Exclude unbound orbits (aAkwargs deals with delta processing)
        indx, aAkwargs = self._unbound_indx_and_aAkwargs()
        # a backend orbit or delta runs on the backend (data, not a forced default,
        # decides: a forced backend lifts the result at the accessor)
        _vals = (R, vR, vT, tz, tvz, phi, *aAkwargs.values())
        _bk = [x for x in _vals if is_backend_array(x)]
        if not _bk and forced_backend() is None:  # ... or a backend parameter
            _p = param_grad_array(self._aA, any_backend=True)
            _bk = [] if _p is None else [_p]
        xp = namespace_from_arrays(_bk[:1]) if _bk else numpy
        if xp is not numpy:
            R, vR, vT, tz, tvz, phi = coerce_coords(xp, R, vR, vT, tz, tvz, phi)
        _names = ("jr", "jp", "jz", "Or", "Op", "Oz", "wr", "wp", "wz")
        if indx is None or (xp is not numpy and indx.all()):
            # differentiated (no mask) or all bound on a backend: every orbit
            out = self._aA.actionsFreqsAngles(
                R, vR, vT, tz, tvz, phi, use_physical=False, **aAkwargs
            )
            for n, o in zip(_names, out):
                setattr(self, f"_aA_{n}", o)
            return None
        if xp is not numpy:  # backend masked path: nan for the unbound orbits
            out = [xp.zeros_like(R) + numpy.nan for _ in _names]
            if numpy.sum(indx) > 0:
                res = self._aA.actionsFreqsAngles(
                    R[indx],
                    vR[indx],
                    vT[indx],
                    tz[indx],
                    tvz[indx],
                    phi[indx],
                    use_physical=False,
                    **aAkwargs,
                )
                out = [set_at(xp, o, indx, r) for o, r in zip(out, res)]
            for n, o in zip(_names, out):
                setattr(self, f"_aA_{n}", o)
            return None
        # numpy masked path: preallocate the nan-filled outputs
        (
            self._aA_jr,
            self._aA_jp,
            self._aA_jz,
            self._aA_Or,
            self._aA_Op,
            self._aA_Oz,
            self._aA_wr,
            self._aA_wp,
            self._aA_wz,
        ) = tuple(numpy.zeros_like(R) + numpy.nan for _ in range(9))
        if numpy.sum(indx) > 0:
            (
                self._aA_jr[indx],
                self._aA_jp[indx],
                self._aA_jz[indx],
                self._aA_Or[indx],
                self._aA_Op[indx],
                self._aA_Oz[indx],
                self._aA_wr[indx],
                self._aA_wp[indx],
                self._aA_wz[indx],
            ) = on_host(self._aA.actionsFreqsAngles)(
                R[indx],
                vR[indx],
                vT[indx],
                tz[indx],
                tvz[indx],
                phi[indx],
                use_physical=False,
                **aAkwargs,
            )
        return None

    @shapeDecorator
    def e(self, analytic=False, pot=None, **kwargs):
        r"""
        Calculate the eccentricity, either numerically from the numerical orbit integration or using analytical means.

        Parameters
        ----------
        analytic : bool, optional
            If True, compute this analytically. Default is False.
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential to use for analytical calculation. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'spherical'}, optional
            Type of actionAngle module to use when analytic=True. Default is 'staeckel'.

        Returns
        -------
        float or numpy.ndarray [\*input_shape]
            Eccentricity of the orbit.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-25 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleSpherical

        """
        if analytic:
            self._setup_EccZmaxRperiRap(pot=pot, **kwargs)
            return self._aA_ecc
        if not hasattr(self, "orbit"):
            raise AttributeError(
                "Integrate the orbit first or use analytic=True for approximate eccentricity"
            )
        rs = self.r(self.t, use_physical=False, dontreshape=True)
        xp = get_namespace(rs)
        (rs,) = coerce_coords(xp, rs)
        return (xp.max(rs, axis=-1) - xp.min(rs, axis=-1)) / (
            xp.max(rs, axis=-1) + xp.min(rs, axis=-1)
        )

    @physical_conversion("position")
    @shapeDecorator
    def rap(self, analytic=False, pot=None, **kwargs):
        r"""
        Calculate the apocenter radius, either numerically from the numerical orbit integration or using analytical means.

        Parameters
        ----------
        analytic : bool, optional
            If True, compute this analytically. Default is False.
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravity potential to use for analytical calculation. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'spherical'}, optional
            Type of actionAngle module to use when analytic=True. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Apocenter radius of the orbit.

        Notes
        -----
        - 2019-02-25 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleSpherical

        """
        if analytic:
            self._setup_EccZmaxRperiRap(pot=pot, **kwargs)
            return self._aA_rap
        if not hasattr(self, "orbit"):
            raise AttributeError(
                "Integrate the orbit first or use analytic=True for approximate eccentricity"
            )
        rs = self.r(self.t, use_physical=False, dontreshape=True)
        xp = get_namespace(rs)
        (rs,) = coerce_coords(xp, rs)
        return xp.max(rs, axis=-1)

    @physical_conversion("position")
    @shapeDecorator
    def rperi(self, analytic=False, pot=None, **kwargs):
        r"""
        Calculate the pericenter radius, either numerically from the numerical orbit integration or using analytical means.

        Parameters
        ----------
        analytic : bool, optional
            If True, compute this analytically. Default is False.
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravity potential to use for analytical calculation. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'spherical'}, optional
            Type of actionAngle module to use when analytic=True. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Pericenter radius of the orbit.

        Notes
        -----
        - 2019-02-25 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleSpherical

        """
        if analytic:
            self._setup_EccZmaxRperiRap(pot=pot, **kwargs)
            return self._aA_rperi
        if not hasattr(self, "orbit"):
            raise AttributeError(
                "Integrate the orbit first or use analytic=True for approximate eccentricity"
            )
        rs = self.r(self.t, use_physical=False, dontreshape=True)
        xp = get_namespace(rs)
        (rs,) = coerce_coords(xp, rs)
        return xp.min(rs, axis=-1)

    @physical_conversion("position")
    @shapeDecorator
    def rguiding(self, *args, **kwargs):
        r"""
        Calculate the guiding-center radius (the radius of a circular orbit with the same angular momentum).

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Guiding-center radius of the orbit.

        Notes
        -----
        - 2019-03-02 - Written as thin wrapper around Potential.rl - Bovy (UofT)

        See Also
        --------
        galpy.potential.Potential.rl

        """
        pot = kwargs.get("pot", self.__dict__.get("_pot", None))
        if pot is None:
            raise RuntimeError(
                "You need to specify the potential as pot= to compute the guiding-center radius"
            )
        _check_potential_list_and_deprecate(pot)
        if _isNonAxi(pot):
            raise RuntimeError(
                "Potential given to rguiding is non-axisymmetric, but rguiding requires an axisymmetric potential"
            )
        _check_consistent_units(self, pot)
        _Lz = self.Lz(*args, use_physical=False, dontreshape=True)
        bk = _vectorized_backend_root(self, pot, _Lz)
        if bk is not None:  # one backend root over all Lz
            xpl, Lzb = bk
            out = rl(pot, xpl.reshape(Lzb, (-1,)), use_physical=False)
            return xpl.reshape(out, tuple(Lzb.shape) or (1,))
        Lz = numpy.atleast_1d(to_host(_Lz))
        Lz_shape = Lz.shape
        Lz = Lz.flatten()
        if len(Lz) > 500:
            # Build interpolation grid, 500 ~ 1s
            precomputergLzgrid = numpy.linspace(numpy.nanmin(Lz), numpy.nanmax(Lz), 500)
            rls = numpy.array(
                [rl(pot, lz, use_physical=False) for lz in precomputergLzgrid]
            )
            # Spline interpolate
            out = interpolate.InterpolatedUnivariateSpline(
                precomputergLzgrid, rls, k=3
            )(Lz).reshape(Lz_shape)
            return _resolve_accessor_namespace(out)[1]
        else:
            rls = [rl(pot, lz, use_physical=False) for lz in Lz]
            out = numpy.array([to_host(v) for v in rls]).reshape(Lz_shape)
            return _resolve_accessor_namespace(out)[1]

    @physical_conversion("position")
    @shapeDecorator
    def rE(self, *args, **kwargs):
        r"""
        Calculate the radius of a circular orbit with the same energy.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the radius. Default is the initial time.
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Radius of a circular orbit with the same energy.

        Notes
        -----
        - 2022-04-07 - Written as thin wrapper around Potential.rE - Bovy (UofT)

        """
        pot = kwargs.get("pot", self.__dict__.get("_pot", None))
        if pot is None:
            raise RuntimeError(
                "You need to specify the potential as pot= to compute rE"
            )
        _check_potential_list_and_deprecate(pot)
        if _isNonAxi(pot):
            raise RuntimeError(
                "Potential given to rE is non-axisymmetric, but rE requires an axisymmetric potential"
            )
        _check_consistent_units(self, pot)
        _E = self.E(*args, pot=pot, use_physical=False, dontreshape=True)
        bk = _vectorized_backend_root(self, pot, _E)
        if bk is not None:  # one backend root over all E
            xpE, Eb = bk
            out = rE(pot, xpE.reshape(Eb, (-1,)), use_physical=False)
            return xpE.reshape(out, tuple(Eb.shape) or (1,))
        E = numpy.atleast_1d(to_host(_E))
        E_shape = E.shape
        E = E.flatten()
        if len(E) > 500:
            # Build interpolation grid
            precomputerEEgrid = numpy.linspace(numpy.nanmin(E), numpy.nanmax(E), 500)
            rEs = numpy.array(
                to_host([rE(pot, tE, use_physical=False) for tE in precomputerEEgrid])
            )
            # Spline interpolate
            out = interpolate.InterpolatedUnivariateSpline(precomputerEEgrid, rEs, k=3)(
                E
            ).reshape(E_shape)
            return _resolve_accessor_namespace(out)[1]
        else:
            vals = [rE(pot, tE, use_physical=False) for tE in E]
            out = numpy.array(to_host(vals)).reshape(E_shape)
            return _resolve_accessor_namespace(out)[1]

    @physical_conversion("action")
    @shapeDecorator
    def LcE(self, *args, **kwargs):
        r"""
        Calculate the angular momentum of a circular orbit with the same energy.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the radius. Default is the initial time.
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Angular momentum of a circular orbit with the same energy.

        Notes
        -----
        - 2022-04-07 - Written - Bovy (UofT)

        """
        pot = kwargs.pop("pot", self.__dict__.get("_pot", None))
        if pot is None:
            raise RuntimeError(
                "You need to specify the potential as pot= to compute LcE"
            )
        _check_potential_list_and_deprecate(pot)
        if _isNonAxi(pot):
            raise RuntimeError(
                "Potential given to LcE is non-axisymmetric, but LcE requires an axisymmetric potential"
            )
        _check_consistent_units(self, pot)
        _E = self.E(*args, pot=pot, use_physical=False, dontreshape=True)
        bk = _vectorized_backend_root(self, pot, _E)
        if bk is not None:  # one backend root over all E
            xpE, Eb = bk
            out = LcE(pot, xpE.reshape(Eb, (-1,)), use_physical=False)
            return xpE.reshape(out, tuple(Eb.shape) or (1,))
        E = numpy.atleast_1d(to_host(_E))
        E_shape = E.shape
        E = E.flatten()
        if len(E) > 500:
            # Build interpolation grid
            precomputeLcEEgrid = numpy.linspace(numpy.nanmin(E), numpy.nanmax(E), 500)
            LcEs = numpy.array(
                to_host([LcE(pot, tE, use_physical=False) for tE in precomputeLcEEgrid])
            )
            # Spline interpolate
            out = interpolate.InterpolatedUnivariateSpline(
                precomputeLcEEgrid, LcEs, k=3
            )(E).reshape(E_shape)
            return _resolve_accessor_namespace(out)[1]
        else:
            vals = [LcE(pot, tE, use_physical=False) for tE in E]
            out = numpy.array(to_host(vals)).reshape(E_shape)
            return _resolve_accessor_namespace(out)[1]

    @physical_conversion("position")
    @shapeDecorator
    def zmax(self, analytic=False, pot=None, **kwargs):
        r"""
        Calculate the maximum vertical height, either numerically from the numerical orbit integration or using analytical means.

        Parameters
        ----------
        analytic : bool, optional
            Compute this analytically. Default is False.
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential for the analytical calculation. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'spherical'}, optional
            Type of actionAngle module to use for 3D orbits when analytic=True. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Maximum vertical height.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-25 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleSpherical
        """
        if analytic:
            self._setup_EccZmaxRperiRap(pot=pot, **kwargs)
            return self._aA_zmax
        if not hasattr(self, "orbit"):
            raise AttributeError(
                "Integrate the orbit first or use analytic=True for approximate eccentricity"
            )
        zs = self.z(self.t, use_physical=False, dontreshape=True)
        xp = get_namespace(zs)
        (zs,) = coerce_coords(xp, zs)
        return xp.max(xp.abs(zs), axis=-1)

    @physical_conversion("action")
    @shapeDecorator
    def jr(self, pot=None, **kwargs):
        r"""
        Calculate the radial action.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Radial action.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(self._aA_jr)[1]

    @physical_conversion("action")
    @shapeDecorator
    def jp(self, pot=None, **kwargs):
        r"""
        Calculate the azimuthal action.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Azimuthal action; for type='staeckelTriaxial', the second action, whose meaning depends on the orbit class (see actionAngleStaeckelTriaxial).

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-26 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(self._aA_jp)[1]

    @physical_conversion("action")
    @shapeDecorator
    def jz(self, pot=None, **kwargs):
        r"""
        Calculate the vertical action.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Vertical action.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(self._aA_jz)[1]

    @physical_conversion("angle")
    @shapeDecorator
    def wr(self, pot=None, **kwargs):
        r"""
        Calculate the radial angle.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Radial angle.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(self._aA_wr)[1]

    @physical_conversion("angle")
    @shapeDecorator
    def wp(self, pot=None, **kwargs):
        r"""
        Calculate the azimuthal angle.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Azimuthal angle.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(self._aA_wp)[1]

    @physical_conversion("angle")
    @shapeDecorator
    def wz(self, pot=None, **kwargs):
        r"""
        Calculate the vertical angle.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Vertical angle.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(self._aA_wz)[1]

    @physical_conversion("time")
    @shapeDecorator
    def Tr(self, pot=None, **kwargs):
        r"""
        Calculate the radial period.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Radial period.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(2.0 * numpy.pi / self._aA_Or)[1]

    @physical_conversion("time")
    @shapeDecorator
    def Tp(self, pot=None, **kwargs):
        r"""
        Calculate the azimuthal period.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Azimuthal period.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(2.0 * numpy.pi / self._aA_Op)[1]

    @shapeDecorator
    def TrTp(self, pot=None, **kwargs):
        r"""
        Calculate the ratio between the radial and azimuthal period Tr/Tphi*pi.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        +actionAngle module setup kwargs

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Ratio between the radial and azimuthal period Tr/Tphi*pi

        Notes
        -----
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(self._aA_Op / self._aA_Or * numpy.pi)[1]

    @physical_conversion("time")
    @shapeDecorator
    def Tz(self, pot=None, **kwargs):
        r"""
        Calculate the vertical period.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale in km/s for velocities to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Vertical period.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(2.0 * numpy.pi / self._aA_Oz)[1]

    @physical_conversion("frequency")
    @shapeDecorator
    def Or(self, pot=None, **kwargs):
        r"""
        Calculate the radial frequency.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Radial frequency.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(self._aA_Or)[1]

    @physical_conversion("frequency")
    @shapeDecorator
    def Op(self, pot=None, **kwargs):
        r"""
        Calculate the azimuthal frequency.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Azimuthal frequency.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(self._aA_Op)[1]

    @physical_conversion("frequency")
    @shapeDecorator
    def Oz(self, pot=None, **kwargs):
        r"""
        Calculate the vertical frequency.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…), optional
            Gravitational potential. Default is the gravitational field used for the orbit integration.
        type : {'staeckel', 'staeckelTriaxial', 'adiabatic', 'isochroneApprox', 'spherical'}, optional
            Type of actionAngle module to use. Default is 'staeckel'.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape]
            Vertical frequency.

        Notes
        -----
        - Keyword arguments also include the actionAngle module setup kwargs for the corresponding actionAngle modules
        - 2019-02-27 - Written - Bovy (UofT)

        See Also
        --------
        galpy.actionAngle.actionAngleStaeckel
        galpy.actionAngle.actionAngleStaeckelTriaxial
        galpy.actionAngle.actionAngleAdiabatic
        galpy.actionAngle.actionAngleIsochroneApprox
        galpy.actionAngle.actionAngleSpherical
        """
        self._setup_actionsFreqsAngles(pot=pot, **kwargs)
        return _resolve_accessor_namespace(self._aA_Oz)[1]

    @physical_conversion("time")
    def time(self, *args, **kwargs):
        r"""
        Return the times at which the orbit is sampled.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the time (for consistency reasons). Default is to return the list of times at which the orbit is sampled.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Times at which the orbit is sampled.

        Notes
        -----
        - 2019-02-28 - Written - Bovy (UofT)

        """
        if len(args) == 0:
            try:
                t_out = numpy.asarray(to_host(self.t))
                if t_out.ndim > 1:
                    # Per-orbit storage is (size, nt); reshape to (*self.shape, nt)
                    return t_out.reshape(self.shape + (t_out.shape[-1],)).copy()
                return self.t.copy()
            except AttributeError:
                return 0.0
        else:
            out = args[0]
            return conversion.parse_time(out, ro=self._ro, vo=self._vo)

    @physical_conversion("position")
    @shapeDecorator
    def R(self, *args, **kwargs):
        r"""
        Return cylindrical radius at time t.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the radius. Default is the initial time.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Cylindrical radius.

        Notes
        -----
        - 2019-02-01 - Written - Bovy (UofT)

        """
        out = _accessor_out(self._call_internal(*args, **kwargs)[0], kwargs)
        return _backend_T(out)

    @physical_conversion("position")
    @shapeDecorator
    def r(self, *args, **kwargs):
        r"""
        Return spherical radius at time t.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the radius. Default is the initial time.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Spherical radius.

        Notes
        -----
        - 2019-02-20: Written by Bovy (UofT).

        """
        thiso = self._call_internal(*args, **kwargs)
        xp, thiso = _resolve_accessor_namespace(thiso)
        if self.dim() == 3:
            return _backend_T(xp.sqrt(thiso[0] ** 2.0 + thiso[3] ** 2.0))
        else:
            return _backend_T(xp.abs(thiso[0]))

    @physical_conversion("velocity")
    @shapeDecorator
    def vR(self, *args, **kwargs):
        r"""
        Return radial velocity at time t.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the radial velocity. Default is the initial time.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Radial velocity.

        Notes
        -----
        - 2019-02-20 - Written - Bovy (UofT)

        """
        out = _accessor_out(self._call_internal(*args, **kwargs)[1], kwargs)
        return _backend_T(out)

    @physical_conversion("velocity")
    @shapeDecorator
    def vT(self, *args, **kwargs):
        r"""
        Return rotational velocity at time t.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the rotational velocity. Default is the initial time.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Rotational velocity.

        Notes
        -----
        - 2019-02-20 - Written by Bovy (UofT).

        """
        out = _accessor_out(self._call_internal(*args, **kwargs)[2], kwargs)
        return _backend_T(out)

    @physical_conversion("position")
    @shapeDecorator
    def z(self, *args, **kwargs):
        r"""
        Return vertical height.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the vertical height. Default is the initial time.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Vertical height.

        Notes
        -----
        - 2019-02-20: Written by Bovy (UofT).

        """
        if self.dim() < 3:
            raise AttributeError("linear and planar orbits do not have z()")
        out = _accessor_out(self._call_internal(*args, **kwargs)[3], kwargs)
        return _backend_T(out)

    @physical_conversion("velocity")
    @shapeDecorator
    def vz(self, *args, **kwargs):
        r"""
        Return vertical velocity.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the vertical velocity. Default is the initial time.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Vertical velocity.

        Notes
        -----
        - 2019-02-20 - Written - Bovy (UofT)

        """
        if self.dim() < 3:
            raise AttributeError("linear and planar orbits do not have vz()")
        out = _accessor_out(self._call_internal(*args, **kwargs)[4], kwargs)
        return _backend_T(out)

    @physical_conversion("angle")
    @shapeDecorator
    def phi(self, *args, **kwargs):
        r"""
        Return azimuth.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the azimuth. Default is the initial time.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Azimuth in [-pi,pi].

        Notes
        -----
        - 2019-02-20: Written by Bovy (UofT).

        """
        if self.phasedim() != 4 and self.phasedim() != 6:
            raise AttributeError("Orbit must track azimuth to use phi()")
        out = _accessor_out(self._call_internal(*args, **kwargs)[-1], kwargs)
        return _backend_T(out)

    @physical_conversion("position")
    @shapeDecorator
    def x(self, *args, **kwargs):
        r"""
        Return x.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the x-coordinate. Default is the initial time.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            x-coordinate.

        Notes
        -----
        - 2019-02-20 - Written - Bovy (UofT)

        """
        thiso = self._call_internal(*args, **kwargs)
        xp, thiso = _resolve_accessor_namespace(thiso)
        if self.dim() == 1:
            return _backend_T(thiso[0])
        elif self.phasedim() != 4 and self.phasedim() != 6:
            raise AttributeError("Orbit must track azimuth to use x()")
        else:
            return _backend_T(thiso[0] * xp.cos(thiso[-1, :]))

    @physical_conversion("position")
    @shapeDecorator
    def y(self, *args, **kwargs):
        r"""
        Return y.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the y-coordinate. Default is the initial time.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            y-coordinate.

        Notes
        -----
        - 2019-02-20 - Written - Bovy (UofT)

        """
        thiso = self._call_internal(*args, **kwargs)
        xp, thiso = _resolve_accessor_namespace(thiso)
        if self.phasedim() != 4 and self.phasedim() != 6:
            raise AttributeError("Orbit must track azimuth to use y()")
        else:
            return _backend_T(thiso[0] * xp.sin(thiso[-1, :]))

    @physical_conversion("velocity")
    @shapeDecorator
    def vx(self, *args, **kwargs):
        r"""
        Return x velocity at time t.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the x-velocity. Default is the initial time.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            x-velocity.

        Notes
        -----
        - 2019-02-20: Written by Bovy (UofT).

        """
        thiso = self._call_internal(*args, **kwargs)
        xp, thiso = _resolve_accessor_namespace(thiso)
        if self.dim() == 1:
            return _backend_T(thiso[1])
        elif self.phasedim() != 4 and self.phasedim() != 6:
            raise AttributeError("Orbit must track azimuth to use vx()")
        else:
            return _backend_T(
                thiso[1] * xp.cos(thiso[-1]) - thiso[2] * xp.sin(thiso[-1])
            )

    @physical_conversion("velocity")
    @shapeDecorator
    def vy(self, *args, **kwargs):
        r"""
        Return y velocity at time t.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the y-velocity. Default is the initial time.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            y-velocity.

        Notes
        -----
        - 2019-02-20 - Written - Bovy (UofT)

        """
        thiso = self._call_internal(*args, **kwargs)
        xp, thiso = _resolve_accessor_namespace(thiso)
        if self.phasedim() != 4 and self.phasedim() != 6:
            raise AttributeError("Orbit must track azimuth to use vy()")
        else:
            return _backend_T(
                thiso[2] * xp.cos(thiso[-1]) + thiso[1] * xp.sin(thiso[-1])
            )

    @physical_conversion("frequency-kmskpc")
    @shapeDecorator
    def vphi(self, *args, **kwargs):
        r"""
        Return angular velocity.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the angular velocity. Default is the initial time.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Angular velocity.

        Notes
        -----
        - 2019-02-20 - Written - Bovy (UofT)

        """
        thiso = self._call_internal(*args, **kwargs)
        return _backend_T(_accessor_out(thiso[2] / thiso[0], kwargs))

    @physical_conversion("velocity")
    @shapeDecorator
    def vr(self, *args, **kwargs):
        r"""
        Return spherical radial velocity. For < 3 dimensions returns vR.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the radial velocity. Default is the initial time.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Radial velocity.

        Notes
        -----
        - 2020-07-01: Written by James Lane (UofT).

        """
        thiso = self._call_internal(*args, **kwargs)
        xp, thiso = _resolve_accessor_namespace(thiso)
        if self.dim() == 3:
            r = xp.sqrt(thiso[0] ** 2.0 + thiso[3] ** 2.0)
            return _backend_T((thiso[0] * thiso[1] + thiso[3] * thiso[4]) / r)
        else:
            return _backend_T(thiso[1])

    @physical_conversion("velocity")
    @shapeDecorator
    def vtheta(self, *args, **kwargs):
        r"""
        Return spherical polar velocity.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the theta velocity. Default is the initial time.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Spherical polar velocity.

        Notes
        -----
        - 2020-07-01: Written by James Lane (UofT).

        """
        thiso = self._call_internal(*args, **kwargs)
        xp, thiso = _resolve_accessor_namespace(thiso)
        if not self.dim() == 3:
            raise AttributeError("Orbit must be 3D to use vtheta()")
        else:
            r = xp.sqrt(thiso[0] ** 2.0 + thiso[3] ** 2.0)
            return _backend_T((thiso[1] * thiso[3] - thiso[0] * thiso[4]) / r)

    @physical_conversion("angle")
    @shapeDecorator
    def theta(self, *args, **kwargs):
        r"""
        Return spherical polar angle.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the angle. Default is the initial time.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Spherical polar angle.

        Notes
        -----
        - 2020-07-01 - Written - James Lane (UofT)

        """
        thiso = self._call_internal(*args, **kwargs)
        xp, thiso = _resolve_accessor_namespace(thiso)
        if self.dim() != 3:
            raise AttributeError("Orbit must be 3D to use theta()")
        else:
            return _backend_T(xp.arctan2(thiso[0], thiso[3]))

    def align_to_orbit(self, center_phi1=180.0):
        r"""
        Return a sky rotation matrix aligned with this orbit's orbital plane.

        The matrix is also stashed on this Orbit as
        ``self._custom_transform`` so that ``self.phi1()``,
        ``self.phi2()``, ``self.pmphi1()``, ``self.pmphi2()`` (and
        ``self.plot(d1='phi1', d2='phi2')``) work without ``T=``.

        Parameters
        ----------
        center_phi1 : float, optional
            Longitude at which to place the orbit in the custom frame,
            in degrees. Default 180.0.

        Returns
        -------
        numpy.ndarray
            3x3 rotation matrix.

        Notes
        -----
        - 2026-04-23: Written by Bovy (UofT).
        """
        # Use internal units (Sun at Xsun=1, Zsun=zo/ro). The rotation
        # matrix is scale-invariant since L = r x v only matters up to
        # overall magnitude.
        xv = [
            getattr(self, c)(use_physical=False)
            for c in ("x", "y", "z", "vx", "vy", "vz")
        ]
        if not any(is_backend_array(c) for c in xv):
            xv = [float(c) for c in xv]
        T = coords.align_to_orbit(
            *xv,
            Xsun=1.0,
            Zsun=self._zo / self._ro,
            center_phi1=center_phi1,
        )
        self._custom_transform = T
        return T

    @physical_conversion("angle_deg")
    @shapeDecorator
    def ra(self, *args, **kwargs):
        r"""
        Return the right ascension.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the right ascension. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position of observer (in kpc, arranged as [X,Y,Z]; default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Right ascension.

        Notes
        -----
        - 2019-02-21: Written by Bovy (UofT).

        """
        _check_roSet(self, kwargs, "ra")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _radec(self, thiso, *args, **kwargs).T[0].reshape(thiso_shape[1:]).T

    @physical_conversion("angle_deg")
    @shapeDecorator
    def dec(self, *args, **kwargs):
        r"""
        Return the declination.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the declination. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position of observer (in kpc, arranged as [X,Y,Z]; default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Declination.

        Notes
        -----
        - 2019-02-21: Written by Bovy (UofT).

        """
        _check_roSet(self, kwargs, "dec")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _radec(self, thiso, *args, **kwargs).T[1].reshape(thiso_shape[1:]).T

    @physical_conversion("angle_deg")
    @shapeDecorator
    def ll(self, *args, **kwargs):
        r"""
        Return Galactic longitude.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the Galactic longitude. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position of observer (in kpc, arranged as [X,Y,Z]; default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Galactic longitude.

        Notes
        -----
        - 2019-02-21 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "ll")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _lbd(self, thiso, *args, **kwargs).T[0].reshape(thiso_shape[1:]).T

    @physical_conversion("angle_deg")
    @shapeDecorator
    def bb(self, *args, **kwargs):
        r"""
        Return Galactic latitude.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the Galactic latitude. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position of observer (in kpc, arranged as [X,Y,Z]; default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Galactic latitude.

        Notes
        -----
        - 2019-02-21 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "bb")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _lbd(self, thiso, *args, **kwargs).T[1].reshape(thiso_shape[1:]).T

    @physical_conversion("position_kpc")
    @shapeDecorator
    def dist(self, *args, **kwargs):
        r"""
        Return distance from the observer in kpc.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the distance. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position of observer (in kpc, arranged as [X,Y,Z]; default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Distance in kpc.

        Notes
        -----
        - 2019-02-21: Written by Bovy (UofT).

        """
        _check_roSet(self, kwargs, "dist")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _lbd(self, thiso, *args, **kwargs).T[2].reshape(thiso_shape[1:]).T

    @physical_conversion("proper-motion_masyr")
    @shapeDecorator
    def pmra(self, *args, **kwargs):
        r"""
        Return proper motion in right ascension (in mas/yr).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the proper motion. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer (in kpc and km/s, arranged as [X,Y,Z,vx,vy,vz]; default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Proper motion in right ascension in mas/yr.

        Notes
        -----
        - 2019-02-21 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "pmra")
        _check_voSet(self, kwargs, "pmra")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _pmrapmdec(self, thiso, *args, **kwargs).T[0].reshape(thiso_shape[1:]).T

    @physical_conversion("proper-motion_masyr")
    @shapeDecorator
    def pmdec(self, *args, **kwargs):
        r"""
        Return proper motion in declination (in mas/yr).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the proper motion. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer (in kpc and km/s, arranged as [X,Y,Z,vx,vy,vz]; default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Proper motion in declination in mas/yr.

        Notes
        -----
        - 2019-02-21 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "pmdec")
        _check_voSet(self, kwargs, "pmdec")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _pmrapmdec(self, thiso, *args, **kwargs).T[1].reshape(thiso_shape[1:]).T

    def _resolve_custom_transform(self, kwargs, name):
        """Pop ``T=`` off ``kwargs`` and fall back to ``self._custom_transform``.
        Raises ``RuntimeError`` if neither is available — both phi1/phi2 and
        their proper-motion counterparts share the same lookup."""
        T = kwargs.pop("T", None)
        if T is None:
            T = getattr(self, "_custom_transform", None)
        if T is None:
            raise RuntimeError(
                f"{name}() needs a custom-frame rotation matrix; either "
                "call self.align_to_orbit() first to stash one, or pass "
                "T=<3x3 matrix> explicitly."
            )
        return T if is_backend_array(T) else numpy.asarray(T)

    @physical_conversion("angle_deg")
    @shapeDecorator
    def phi1(self, *args, **kwargs):
        r"""
        Return the longitude in a custom sky frame (in deg).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get phi1. Default is the initial time.
        T : numpy.ndarray, optional
            3x3 rotation matrix from (ra, dec) to (phi1, phi2). Default
            is the matrix stored by a previous call to
            :meth:`align_to_orbit`. Required if no such call was made.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position of observer (in kpc, arranged as [X,Y,Z]; default=object-wide default).
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Longitude in the custom sky frame in degrees.

        Notes
        -----
        - 2026-05-01: Written by Bovy (UofT).
        """
        _check_roSet(self, kwargs, "phi1")
        T = self._resolve_custom_transform(kwargs, "phi1")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        radec = _radec(self, thiso, *args, **kwargs)
        p12 = coords.radec_to_custom(radec[:, 0], radec[:, 1], T=T, degree=True)
        return p12[:, 0].reshape(thiso_shape[1:]).T

    @physical_conversion("angle_deg")
    @shapeDecorator
    def phi2(self, *args, **kwargs):
        r"""
        Return the latitude in a custom sky frame (in deg).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get phi2. Default is the initial time.
        T : numpy.ndarray, optional
            3x3 rotation matrix from (ra, dec) to (phi1, phi2). Default
            is the matrix stored by a previous call to
            :meth:`align_to_orbit`. Required if no such call was made.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position of observer (in kpc, arranged as [X,Y,Z]; default=object-wide default).
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Latitude in the custom sky frame in degrees.

        Notes
        -----
        - 2026-05-01: Written by Bovy (UofT).
        """
        _check_roSet(self, kwargs, "phi2")
        T = self._resolve_custom_transform(kwargs, "phi2")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        radec = _radec(self, thiso, *args, **kwargs)
        p12 = coords.radec_to_custom(radec[:, 0], radec[:, 1], T=T, degree=True)
        return p12[:, 1].reshape(thiso_shape[1:]).T

    @physical_conversion("proper-motion_masyr")
    @shapeDecorator
    def pmphi1(self, *args, **kwargs):
        r"""
        Return proper motion in custom-frame longitude (in mas/yr, includes ``cos(phi2)``).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get pmphi1. Default is the initial time.
        T : numpy.ndarray, optional
            3x3 rotation matrix from (ra, dec) to (phi1, phi2). Default
            is the matrix stored by a previous call to
            :meth:`align_to_orbit`. Required if no such call was made.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer (in kpc and km/s, arranged as [X,Y,Z,vx,vy,vz]; default=object-wide default).
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Proper motion in phi1 in mas/yr.

        Notes
        -----
        - 2026-05-01: Written by Bovy (UofT).
        """
        _check_roSet(self, kwargs, "pmphi1")
        _check_voSet(self, kwargs, "pmphi1")
        T = self._resolve_custom_transform(kwargs, "pmphi1")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        radec = _radec(self, thiso, *args, **kwargs)
        pmrapmdec = _pmrapmdec(self, thiso, *args, **kwargs)
        pm12 = coords.pmrapmdec_to_custom(
            pmrapmdec[:, 0], pmrapmdec[:, 1], radec[:, 0], radec[:, 1], T=T, degree=True
        )
        return pm12[:, 0].reshape(thiso_shape[1:]).T

    @physical_conversion("proper-motion_masyr")
    @shapeDecorator
    def pmphi2(self, *args, **kwargs):
        r"""
        Return proper motion in custom-frame latitude (in mas/yr).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get pmphi2. Default is the initial time.
        T : numpy.ndarray, optional
            3x3 rotation matrix from (ra, dec) to (phi1, phi2). Default
            is the matrix stored by a previous call to
            :meth:`align_to_orbit`. Required if no such call was made.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer (in kpc and km/s, arranged as [X,Y,Z,vx,vy,vz]; default=object-wide default).
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Proper motion in phi2 in mas/yr.

        Notes
        -----
        - 2026-05-01: Written by Bovy (UofT).
        """
        _check_roSet(self, kwargs, "pmphi2")
        _check_voSet(self, kwargs, "pmphi2")
        T = self._resolve_custom_transform(kwargs, "pmphi2")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        radec = _radec(self, thiso, *args, **kwargs)
        pmrapmdec = _pmrapmdec(self, thiso, *args, **kwargs)
        pm12 = coords.pmrapmdec_to_custom(
            pmrapmdec[:, 0], pmrapmdec[:, 1], radec[:, 0], radec[:, 1], T=T, degree=True
        )
        return pm12[:, 1].reshape(thiso_shape[1:]).T

    @physical_conversion("proper-motion_masyr")
    @shapeDecorator
    def pmll(self, *args, **kwargs):
        r"""
        Return proper motion in Galactic longitude (in mas/yr).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the proper motion. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer (in kpc and km/s, arranged as [X,Y,Z,vx,vy,vz]; default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Proper motion in Galactic longitude in mas/yr.

        Notes
        -----
        - 2019-02-21 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "pmll")
        _check_voSet(self, kwargs, "pmll")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return (
            _lbdvrpmllpmbb(self, thiso, *args, **kwargs).T[4].reshape(thiso_shape[1:]).T
        )

    @physical_conversion("proper-motion_masyr")
    @shapeDecorator
    def pmbb(self, *args, **kwargs):
        r"""
        Return proper motion in Galactic latitude (in mas/yr).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the proper motion. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer (in kpc and km/s, arranged as [X,Y,Z,vx,vy,vz]; default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Proper motion in Galactic latitude in mas/yr.

        Notes
        -----
        This method returns the proper motion in Galactic latitude (in mas/yr).

        - 2019-02-21 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "pmbb")
        _check_voSet(self, kwargs, "pmbb")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return (
            _lbdvrpmllpmbb(self, thiso, *args, **kwargs).T[5].reshape(thiso_shape[1:]).T
        )

    @physical_conversion("velocity_kms")
    @shapeDecorator
    def vlos(self, *args, **kwargs):
        r"""
        Return the line-of-sight velocity (in km/s).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the line-of-sight velocity. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer (in kpc and km/s, arranged as [X,Y,Z,vx,vy,vz]; default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            Line-of-sight velocity in km/s.

        Notes
        -----
        - 2019-02-21 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "vlos")
        _check_voSet(self, kwargs, "vlos")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return (
            _lbdvrpmllpmbb(self, thiso, *args, **kwargs).T[3].reshape(thiso_shape[1:]).T
        )

    @shapeDecorator
    def vra(self, *args, **kwargs):
        r"""
        Return velocity in right ascension (km/s).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get vra. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        numpy.ndarray or Quantity [\*input_shape]
            v_ra(t) in km/s.

        Notes
        -----
        - 2019-02-28 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "vra")
        _check_voSet(self, kwargs, "vra")
        kwargs["dontreshape"] = True
        dist = self.dist(*args, **kwargs)
        if _APY_UNITS and isinstance(dist, units.Quantity):
            result = units.Quantity(
                dist.to(units.kpc).value
                * _K
                * self.pmra(*args, **kwargs).to(units.mas / units.yr).value,
                unit=units.km / units.s,
            )
        else:
            result = dist * _K * self.pmra(*args, **kwargs)
        kwargs.pop("dontreshape")
        return result

    @shapeDecorator
    def vdec(self, *args, **kwargs):
        r"""
        Return velocity in declination (km/s).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get vdec. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        numpy.ndarray or Quantity [\*input_shape]
            v_dec(t) in km/s.

        Notes
        -----
        - 2019-02-28 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "vdec")
        _check_voSet(self, kwargs, "vdec")
        kwargs["dontreshape"] = True
        dist = self.dist(*args, **kwargs)
        if _APY_UNITS and isinstance(dist, units.Quantity):
            result = units.Quantity(
                dist.to(units.kpc).value
                * _K
                * self.pmdec(*args, **kwargs).to(units.mas / units.yr).value,
                unit=units.km / units.s,
            )
        else:
            result = dist * _K * self.pmdec(*args, **kwargs)
        kwargs.pop("dontreshape")
        return result

    @shapeDecorator
    def vll(self, *args, **kwargs):
        r"""
        Return the velocity in Galactic longitude (km/s).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get vll. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        numpy.ndarray or Quantity [\*input_shape]
            v_l(t) in km/s.

        Notes
        -----
        - 2019-02-28 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "vll")
        _check_voSet(self, kwargs, "vll")
        kwargs["dontreshape"] = True
        dist = self.dist(*args, **kwargs)
        if _APY_UNITS and isinstance(dist, units.Quantity):
            result = units.Quantity(
                dist.to(units.kpc).value
                * _K
                * self.pmll(*args, **kwargs).to(units.mas / units.yr).value,
                unit=units.km / units.s,
            )
        else:
            result = dist * _K * self.pmll(*args, **kwargs)
        kwargs.pop("dontreshape")
        return result

    @shapeDecorator
    def vbb(self, *args, **kwargs):
        r"""
        Return velocity in Galactic latitude (km/s).

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get vbb. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        numpy.ndarray or Quantity [\*input_shape]
            v_b(t) in km/s.

        Notes
        -----
        - Written on 2019-02-28 by Bovy (UofT)

        """
        _check_roSet(self, kwargs, "vbb")
        _check_voSet(self, kwargs, "vbb")
        kwargs["dontreshape"] = True
        dist = self.dist(*args, **kwargs)
        if _APY_UNITS and isinstance(dist, units.Quantity):
            result = units.Quantity(
                dist.to(units.kpc).value
                * _K
                * self.pmbb(*args, **kwargs).to(units.mas / units.yr).value,
                unit=units.km / units.s,
            )
        else:
            result = dist * _K * self.pmbb(*args, **kwargs)
        kwargs.pop("dontreshape")
        return result

    @physical_conversion("position_kpc")
    @shapeDecorator
    def helioX(self, *args, **kwargs):
        r"""
        Return Heliocentric Galactic rectangular x-coordinate (aka "X").

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get X. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            helioX(t) in kpc.

        Notes
        -----
        - 2019-02-21 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "helioX")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _helioXYZ(self, thiso, *args, **kwargs)[0].reshape(thiso_shape[1:]).T

    @physical_conversion("position_kpc")
    @shapeDecorator
    def helioY(self, *args, **kwargs):
        r"""
        Return Heliocentric Galactic rectangular y-coordinate (aka "Y").

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get Y. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            helioY(t) in kpc.

        Notes
        -----
        - 2019-02-21 - Written - Bovy (UofT)

        """
        _check_roSet(self, kwargs, "helioY")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _helioXYZ(self, thiso, *args, **kwargs)[1].reshape(thiso_shape[1:]).T

    @physical_conversion("position_kpc")
    @shapeDecorator
    def helioZ(self, *args, **kwargs):
        r"""
        Return Heliocentric Galactic rectangular z-coordinate (aka "Z").

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get Z. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            helioZ(t) in kpc.

        Notes
        -----
        - Written on 2019-02-21 by Bovy (UofT)

        """
        _check_roSet(self, kwargs, "helioZ")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _helioXYZ(self, thiso, *args, **kwargs)[2].reshape(thiso_shape[1:]).T

    @physical_conversion("velocity_kms")
    @shapeDecorator
    def U(self, *args, **kwargs):
        r"""
        Return Heliocentric Galactic rectangular x-velocity (aka "U").

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get U. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            U(t) in km/s.

        Notes
        -----
        - 2019-02-21: Written by Bovy (UofT)

        """
        _check_roSet(self, kwargs, "U")
        _check_voSet(self, kwargs, "U")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _XYZvxvyvz(self, thiso, *args, **kwargs)[3].reshape(thiso_shape[1:]).T

    @physical_conversion("velocity_kms")
    @shapeDecorator
    def V(self, *args, **kwargs):
        r"""
        Return Heliocentric Galactic rectangular y-velocity (aka "V").

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get V. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            V(t) in km/s.

        Notes
        -----
        - 2019-02-21: Written.

        """
        _check_roSet(self, kwargs, "V")
        _check_voSet(self, kwargs, "V")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _XYZvxvyvz(self, thiso, *args, **kwargs)[4].reshape(thiso_shape[1:]).T

    @physical_conversion("velocity_kms")
    @shapeDecorator
    def W(self, *args, **kwargs):
        r"""
        Return Heliocentric Galactic rectangular z-velocity (aka "W").

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get W. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer. Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        float, numpy.ndarray or Quantity [\*input_shape,nt]
            W(t) in km/s.

        Notes
        -----
        - Written by Bovy (UofT) on 2019-02-21.

        """
        _check_roSet(self, kwargs, "W")
        _check_voSet(self, kwargs, "W")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        return _XYZvxvyvz(self, thiso, *args, **kwargs)[5].reshape(thiso_shape[1:]).T

    @shapeDecorator
    def SkyCoord(self, *args, **kwargs):
        r"""
        Return the positions and velocities as an astropy SkyCoord.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the position. Default is the initial time.
        obs : numpy.ndarray, Quantity or Orbit, optional
            Position and velocity of observer in the Galactocentric frame (in kpc and km/s; arranged as [x,y,z,vx,vy,vz]) (default=object-wide default) OR Orbit object that corresponds to the orbit of the observer.
            Note that when Y is non-zero, the coordinate system is rotated around z such that Y'=0.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        quantity : bool, optional
            If True, return an Astropy Quantity object. Default from configuration file.

        Returns
        -------
        SkyCoord [\*input_shape,nt]
            SkyCoord(t).

        Notes
        -----
        - 2019-02-21: Written - Bovy (UofT)

        """
        kwargs.pop("quantity", None)  # rm useless keyword to no conflict later
        kwargs["dontreshape"] = True
        _check_roSet(self, kwargs, "SkyCoord")
        thiso = self._call_internal(*args, **kwargs)
        thiso_shape = thiso.shape
        thiso = thiso.reshape((thiso_shape[0], -1))
        # astropy consumes these: read them on the host
        radec = to_host(_radec(self, thiso, *args, **kwargs)).T.reshape(
            (2,) + thiso_shape[1:]
        )
        tdist = to_host(self.dist(quantity=False, *args, **kwargs)).T
        if not _APY3:  # pragma: no cover
            kwargs.pop("dontreshape")
            return coordinates.SkyCoord(
                radec[0] * units.degree,
                radec[1] * units.degree,
                distance=tdist * units.kpc,
                frame="icrs",
            ).T
        _check_voSet(self, kwargs, "SkyCoord")
        pmrapmdec = to_host(_pmrapmdec(self, thiso, *args, **kwargs)).T.reshape(
            (2,) + thiso_shape[1:]
        )
        tvlos = to_host(self.vlos(quantity=False, *args, **kwargs)).T
        kwargs.pop("dontreshape")
        # Also return the Galactocentric frame used
        v_sun = coordinates.CartesianDifferential(
            numpy.array(
                [
                    -self._solarmotion[0],
                    self._solarmotion[1] + self._vo,
                    self._solarmotion[2],
                ]
            )
            * units.km
            / units.s
        )
        return coordinates.SkyCoord(
            radec[0] * units.degree,
            radec[1] * units.degree,
            distance=tdist * units.kpc,
            pm_ra_cosdec=pmrapmdec[0] * units.mas / units.yr,
            pm_dec=pmrapmdec[1] * units.mas / units.yr,
            radial_velocity=tvlos * units.km / units.s,
            frame="icrs",
            galcen_distance=numpy.sqrt(self._ro**2.0 + self._zo**2.0) * units.kpc,
            z_sun=self._zo * units.kpc,
            galcen_v_sun=v_sun,
        ).T

    @physical_conversion_tuple(["position", "velocity"])
    def SOS(
        self,
        pot,
        ncross=500,
        surface=None,
        t0=0.0,
        method="dop853_c",
        skip=100,
        progressbar=True,
        numcores=_NUMCORES,
        force_map=False,
        rtol=None,
        atol=None,
        **kwargs,
    ):
        """
        Calculate the surface of section of the orbit.

        Parameters
        ----------
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
            Gravitational field to integrate the orbit in.
        ncross : int, optional
            Number of times to cross the surface. Default is 500.
        surface : str, optional
            Surface to punch through. This has no effect in 3D, where the surface is always z=0, but in 2D it can be 'x' or 'y' for x=0 or y=0. Default is None.

        Other Parameters
        ----------------
        t0 : float or Quantity, optional
            Time of the initial condition. Default is 0.
        method : {'odeint', 'dop853_c', 'dop853', 'rk4_c', 'rk6_c', 'dop54_c'}, optional
            Integration method. Default is 'dop853_c'. See Notes for more information.
        skip : int, optional
            For non-adaptive integrators, the number of basic steps to take between crossings (these are further refined in the code, but only up to a maximum refinement, so you can use skip to get finer integration in cases where more accuracy is needed). Default is 100.
        progressbar : bool, optional
            If True, display a tqdm progress bar when integrating multiple orbits (requires tqdm to be installed!). Default is True.
        numcores : int, optional
            Number of cores to use for Python-based multiprocessing (pure Python or using force_map=True). Default is OMP_NUM_THREADS.
        force_map : bool, optional
            If True, force use of Python-based multiprocessing (not recommended). Default is False.
        rtol : float, optional
            Relative tolerance. Default is None.
        atol : float, optional
            Absolute tolerance. Default is None.

        Returns
        -------
        tuple
            (R,vR) for 3D orbits, (y,vy) for 2D orbits when surface=='x', (x,vx) for 2D orbits when surface=='y'.

        Notes
        -----
        - Possible integration methods are:

          - 'odeint' for scipy's odeint
          -  'rk4_c' for a 4th-order Runge-Kutta integrator in C
          -  'rk6_c' for a 6-th order Runge-Kutta integrator in C
          -  'dopr54_c' for a 5-4 Dormand-Prince integrator in C
          -  'dop853' for a 8-5-3 Dormand-Prince integrator in Python
          -  'dop853_c' for a 8-5-3 Dormand-Prince integrator in C


        - 2023-03-16 - Written - Bovy (UofT)

        """
        if self.dim() == 3:
            _sos_q, _sos_v = self.z(use_physical=False), self.vz(use_physical=False)
        elif self.phasedim() == 4:
            if not surface is None and surface.lower() == "y":
                _sos_q, _sos_v = self.y(use_physical=False), self.vy(use_physical=False)
            else:
                _sos_q, _sos_v = self.x(use_physical=False), self.vx(use_physical=False)
        else:
            raise NotImplementedError(
                "SOS not implemented for 1D orbits or 2D orbits without phi"
            )
        # build init_psis in the orbit's own namespace; coerce the IC accessor
        # values onto it (under a forced backend the no-time accessors can return
        # numpy). numpy.atan2 == arctan2 byte-for-byte; xp.asarray is a no-op on numpy.
        xp = get_namespace(_sos_q, _sos_v)
        _sos_q, _sos_v = xp.asarray(_sos_q), xp.asarray(_sos_v)
        init_psis = xp.atan2(_sos_q, _sos_v)
        # Let's check that v(x/y/z) != 0 for orbits that are already on the SOS
        if (
            (
                self.dim() == 3
                and not xp.all((_sos_v != 0.0) + (xp.abs(init_psis % numpy.pi) > 1e-10))
            )
            or (
                self.dim() == 2
                and not surface is None
                and surface.lower() == "y"
                and not xp.all((_sos_v != 0.0) + (xp.abs(init_psis % numpy.pi) > 1e-10))
            )
            or (
                self.dim() == 2
                and (surface is None or surface.lower() == "x")
                and not xp.all((_sos_v != 0.0) + (xp.abs(init_psis % numpy.pi) > 1e-10))
            )
        ):
            raise RuntimeError(
                "An orbit appears to be within the SOS surface. Refusing to perform specialized SOS integration, please use normal integration instead"
            )
        if xp.any(xp.abs(init_psis) > 1e-10):
            # Integrate to the next crossing
            init_psis = numpy.atleast_1d(
                to_host((init_psis + 2.0 * numpy.pi) % (2.0 * numpy.pi))
            )
            psis = numpy.array(
                [
                    numpy.linspace(0.0, 2.0 * numpy.pi - init_psi, 101)
                    for init_psi in init_psis
                ]
            )
            self.integrate_SOS(
                psis,
                pot,
                surface=surface,
                t0=t0,
                method=method,
                progressbar=progressbar,
                numcores=numcores,
                force_map=force_map,
                rtol=rtol,
                atol=atol,
            )
            old_vxvv = self.vxvv
            self.vxvv = self.orbit[:, -1]
        if method == "rk4_c" or method == "rk6_c":
            # Because these are non-adaptive, we need to make sure we
            # integrate finely enough
            iskip = skip
        else:
            iskip = 1
        psis = numpy.arange(ncross * iskip) * 2 * numpy.pi / iskip
        self.integrate_SOS(
            psis,
            pot,
            surface=surface,
            t0=t0,
            method=method,
            progressbar=progressbar,
            numcores=numcores,
            force_map=force_map,
            rtol=rtol,
            atol=atol,
        )
        self.t = self.t[:, ::iskip]
        self.orbit = self.orbit[:, ::iskip]
        if self.dim() == 3:
            out = (
                self.R(self.t, use_physical=False),
                self.vR(self.t, use_physical=False),
            )
        elif not surface is None and surface.lower() == "y":
            out = (
                self.x(self.t, use_physical=False),
                self.vx(self.t, use_physical=False),
            )
        else:
            out = (
                self.y(self.t, use_physical=False),
                self.vy(self.t, use_physical=False),
            )
        # (init_psis stays a backend array when no orbit is moved)
        if numpy.any(numpy.fabs(as_numpy(init_psis)) > 1e-7):
            self.vxvv = old_vxvv
        return out

    @float64_default_if_torch_args
    @physical_conversion_tuple(["position", "velocity"])
    def bruteSOS(
        self,
        t,
        pot,
        surface=None,
        method="dop853_c",
        dt=None,
        progressbar=True,
        numcores=_NUMCORES,
        force_map=False,
        rtol=None,
        atol=None,
    ):
        """
        Calculate the surface of section of the orbit using a brute-force integration approach.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the position. Default is the initial time.
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
            Gravitational field to integrate the orbit in.
        surface : str, optional
            Surface to punch through (this has no effect in 3D, where the surface is always z=0, but in 2D it can be 'x' or 'y' for x=0 or y=0), by default None.
        method : str, optional
            Integration method to use. Default is 'dop853_c'. See Notes for more information.
        dt : float, optional
            If set, force the integrator to use this basic stepsize; must be an integer divisor of output stepsize (only works for the C integrators that use a fixed stepsize) (can be Quantity), by default None.
        progressbar : bool, optional
            If True, display a tqdm progress bar when integrating multiple orbits (requires tqdm to be installed!), by default True.
        numcores : int, optional
            Number of cores to use for Python-based multiprocessing (pure Python or using force_map=True); default = OMP_NUM_THREADS, by default _NUMCORES.
        force_map : bool, optional
            If True, force use of Python-based multiprocessing (not recommended), by default False.
        rtol : float, optional
            Relative tolerance. Default is None.
        atol : float, optional
            Absolute. Default is None.

        Returns
        -------
        tuple
            (R,vR) for 3D orbits, (y,vy) for 2D orbits when surface=='x', (x,vx) for 2D orbits when surface=='y'

        Notes
        -----
        - Possible integration methods are:

          - 'odeint' for scipy's odeint
          - 'leapfrog' for a simple leapfrog implementation
          - 'leapfrog_c' for a simple leapfrog implementation in C
          -  'symplec4_c' for a 4th order symplectic integrator in C
          -  'symplec6_c' for a 6th order symplectic integrator in C
          -  'rk4_c' for a 4th-order Runge-Kutta integrator in C
          -  'rk6_c' for a 6-th order Runge-Kutta integrator in C
          -  'dopr54_c' for a 5-4 Dormand-Prince integrator in C
          -  'dop853' for a 8-5-3 Dormand-Prince integrator in Python
          -  'dop853_c' for a 8-5-3 Dormand-Prince integrator in C
          -  'ias15_c' for an adaptive 15th order integrator using Gauß-Radau quadrature (see IAS15 paper) in C

        - 2023-05-31 - Written - Bovy (UofT)

        """
        if not self.dim() == 3 and not self.phasedim() == 4:
            raise NotImplementedError(
                "SOS not implemented for 1D orbits or 2D orbits without phi"
            )
        # Integrate the Orbit
        self.integrate(
            t,
            pot,
            method=method,
            progressbar=progressbar,
            dt=dt,
            numcores=numcores,
            force_map=force_map,
            rtol=rtol,
            atol=atol,
        )
        # Find the crossings
        if self.dim() == 3:
            cross = self.z(self.t, use_physical=False, dontreshape=True)
        else:  # phasedim == 4 from check about
            if not surface is None and surface.lower() == "y":
                cross = self.y(self.t, use_physical=False, dontreshape=True)
            else:
                cross = self.x(self.t, use_physical=False, dontreshape=True)
        # numpy-based crossing detection below; forced-backend cross -> numpy
        cross = as_numpy(cross)
        shifts = numpy.roll(cross, -1, axis=1)
        crossindx = (cross[:, :-1] < 0.0) * (shifts[:, :-1] > 0.0)
        anycrossindx = numpy.sum(crossindx, axis=0).astype("bool")
        self.t = numpy.tile(self.t, (self.size, 1))[:, :-1]
        self.t = self.t[:, anycrossindx]
        self.orbit = self.orbit[:, :-1][:, anycrossindx]
        self.t[~crossindx[:, anycrossindx]] = numpy.nan
        self.orbit[~crossindx[:, anycrossindx]] = numpy.nan
        # Disable continuation because we've modified t in a non-standard way
        self._cannot_continue_integration = True
        if self.dim() == 3:
            return (
                self.R(self.t, use_physical=False),
                self.vR(self.t, use_physical=False),
            )
        else:
            if not surface is None and surface.lower() == "y":
                return (
                    self.x(self.t, use_physical=False),
                    self.vx(self.t, use_physical=False),
                )
            else:
                return (
                    self.y(self.t, use_physical=False),
                    self.vy(self.t, use_physical=False),
                )

    def __call__(self, *args, **kwargs):
        """
        Return the orbits at time t.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity
            Desired time. Default is the initial time.

        Returns
        -------
        Orbit
            An Orbit instance with initial conditions set to the
            phase-space at time t; shape of new Orbit is (shape_old,nt).

        Notes
        -----
        - 2019-03-05 - Written - Bovy (UofT)
        - 2019-03-20 - Implemented multiple times --> Orbits - Bovy (UofT)

        """
        orbSetupKwargs = {
            "ro": self._ro,
            "vo": self._vo,
            "zo": self._zo,
            "solarmotion": self._solarmotion,
        }
        thiso = self._call_internal(*args, **kwargs)
        # Reshape on whatever namespace the state came back on, so a backend
        # orbit stays one; numpy keeps numpy.reshape / .T exactly.
        thisoT = _backend_T(thiso)
        _xp = get_namespace(thiso) if is_backend_array(thiso) else numpy
        out = Orbit(
            vxvv=_xp.reshape(thisoT, self.shape + tuple(thisoT.shape[1:])),
            **orbSetupKwargs,
        )
        out._roSet = self._roSet
        out._voSet = self._voSet
        return out

    def _call_internal(self, *args, **kwargs):
        """
        Return the orbits vector at time t

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity
            Desired time. Default is the initial time.

        Returns
        -------
        ndarray
            [R,vR,vT,z,vz(,phi)] or [R,vR,vT(,phi)] depending on the orbit; shape = [phasedim,nt,norb]

        Notes
        -----
        - 2019-02-01 - Started - Bovy (UofT)
        - 2019-02-18 - Written interpolation part - Bovy (UofT)

        """
        if len(args) == 0 and "t" in kwargs:
            args = [kwargs.pop("t")]
        # In-backend (diffrax/torchdiffeq) orbits store self.orbit as a jax/torch
        # array. The phase-space accessors keep it on its backend (so o.R(t)/...
        # stay differentiable); exact-grid times index it directly and off-grid
        # times go through the in-backend differentiable cubic spline
        # (_call_internal_backend_interp), never scipy.
        _orbit_is_backend = is_backend_array(getattr(self, "orbit", None))
        if len(args) == 0 or (not hasattr(self, "t") and args[0] == 0.0):
            ic_backend = getattr(self, "_ic_backend", None)
            if ic_backend is None:
                return numpy.array(self.vxvv).T
            # self.vxvv is the numpy shape/phasedim BOOKKEEPING; the IC's real
            # values live on the backend. Returning the numpy copy here made the
            # no-time accessors disagree with the timed ones for the same orbit
            # -- o.R() came back numpy while o.R(t), o.R(0.0) and o.E() all came
            # back on the backend -- and it is what made o() launder a backend
            # orbit into a numpy one, which streamdf._progenitor_setup then
            # inherits for its whole setup (progenitor() is its first line).
            _xp = namespace_from_arrays((ic_backend,))
            return _backend_T(_xp.reshape(ic_backend, tuple(numpy.shape(self.vxvv))))
        elif not hasattr(self, "t"):
            raise ValueError(
                "Integrate instance before evaluating it at a specific time"
            )
        else:
            t = args[0]
        # The integration-time grid is structural (it selects which stored times
        # to return) and not differentiated, so compare/select against a numpy
        # view of it -- self.t may itself be a (concrete) jax/torch array for an
        # in-backend orbit. The returned orbit values stay on their backend.
        # self.t is TRACED when the orbit was integrated on traced times (e.g.
        # streamdf's track grid, which depends on theta). Only its ndim/len are
        # used structurally below; the value comparison is already guarded by a
        # try/except that falls through to the in-backend interpolator.
        # (or carries an eager torch graph: numpy would refuse it, and the
        # times' gradient must reach the in-backend interpolator)
        _self_t = (
            self.t
            if under_trace(self.t) or requires_backend_grad(self.t)
            else numpy.asarray(to_host(self.t))
        )
        # A 0-d array is a scalar time (the pure-Python dop853 integrator, for
        # one, passes the current time as one), but it has __len__ and len()
        # raises for it, so take its value
        if (
            isinstance(t, numpy.ndarray)
            and not (_APY_LOADED and isinstance(t, units.Quantity))
            and t.ndim == 0
        ):
            t = t[()]
        # If self.t is per-orbit (2D), dispatch to the per-orbit evaluator
        if _self_t.ndim > 1:
            return self._call_internal_indiv_t(t)
        # Parse t, first check whether we are dealing with the common case
        # where one wants all integrated times
        # 2nd line: scalar Quantities have __len__, but raise TypeError
        # for scalars. A 0-d jax/torch query time ALSO has __len__ but its len()
        # raises, so for a backend array use numpy.ndim (reads .ndim, no len()
        # call): a 0-d/scalar backend time then falls through to the backend
        # interpolator instead of crashing. numpy/Quantity inputs keep the exact
        # original hasattr check, so the numpy path stays byte-identical.
        # Remove NaN times from consideration, these are used in internally in  bruteSOS
        _t_has_len = numpy.ndim(t) > 0 if is_backend_array(t) else hasattr(t, "__len__")
        t_exact_integration_times = (
            not (_APY_LOADED and isinstance(t, units.Quantity))
            and _t_has_len
            and (len(t) == len(_self_t))
        )
        if t_exact_integration_times and t is self.t:
            # Queried at the very grid we integrated on (streamdf asks its track
            # orbit for exactly its _trackts). Identical object => identical
            # values, so skip the comparison -- which is the only step that needs
            # a concrete t, and so the only thing standing between a traced grid
            # and the stored trajectory.
            pass
        elif t_exact_integration_times:
            # The value match needs a concrete t; a traced (jit) backend evaluation
            # time cannot be compared to the grid -> fall through to the in-backend
            # differentiable interpolator (mirrors _call_internal_backend_interp).
            try:
                t_exact_integration_times = bool(
                    numpy.all((numpy.asarray(t) == _self_t)[~numpy.isnan(_self_t)])
                )
            except Exception:  # noqa: BLE001 -- traced backend evaluation time
                t_exact_integration_times = False
        if _APY_LOADED and isinstance(t, units.Quantity):
            t = conversion.parse_time(t, ro=self._ro, vo=self._vo)
            # Need to re-evaluate now that t has changed...
            t_exact_integration_times = (
                hasattr(t, "__len__")
                and (len(t) == len(_self_t))
                and numpy.all((numpy.asarray(t) == _self_t)[~numpy.isnan(_self_t)])
            )
        elif (
            "_integrate_t_asQuantity" in self.__dict__
            and self._integrate_t_asQuantity
            and not t_exact_integration_times
        ):
            # Not doing hasattr in above elif, bc currently slow due to overwrite of __getattribute__
            warnings.warn(
                "You specified integration times as a Quantity, but are evaluating at times not specified as a Quantity; assuming that time given is in natural (internal) units (multiply time by unit to get output at physical time)",
                galpyWarning,
            )
        if (
            t_exact_integration_times
        ):  # Common case where one wants all integrated times
            if (
                _orbit_is_backend
            ):  # keep on the backend; defensive clone, not numpy .copy()
                # the data's own namespace: a forced numpy pin must not win
                xp = namespace_from_arrays((self.orbit,))
                return _backend_safe_copy(
                    xp.permute_dims(self.orbit, tuple(range(self.orbit.ndim))[::-1])
                )
            return self.orbit.T.copy()
        elif (
            isinstance(t, (int, float, numpy.number))
            and hasattr(self, "t")
            and not under_trace(_self_t)  # traced grid: interpolate below
            and t in list(_self_t)
        ):
            sl = self.orbit[:, list(_self_t).index(t), :]
            if _orbit_is_backend:
                xp = namespace_from_arrays((sl,))
                return _backend_safe_copy(
                    xp.permute_dims(sl, tuple(range(sl.ndim))[::-1])
                )
            return numpy.array(sl).T
        else:
            if _orbit_is_backend:
                # Off-grid times: interpolate the backend trajectory with the
                # in-backend differentiable cubic spline (no scipy).
                return self._call_internal_backend_interp(t)
            # a numpy orbit at a traced scalar/1-D time, or a concrete 1-D backend
            # time: spline in-backend (a higher-dim t raises below, as on numpy,
            # for the caller's fallback)
            if (under_trace(t) and t.ndim <= 1) or (
                is_backend_array(t) and t.ndim == 1
            ):
                return self._call_internal_backend_interp(t, like(t, self.orbit))
            if isinstance(t, (int, float, numpy.number)) or getattr(t, "ndim", 1) == 0:
                # A 0-d backend (jax/torch) query time has __len__ but its len()
                # raises (like a numpy 0-d array); treat it as a scalar.
                nt = 1
                t = numpy.atleast_1d(to_host(t))  # a CUDA query time too
            else:
                nt = len(t)
            if numpy.any(t > numpy.nanmax(self.t)) or numpy.any(
                t < numpy.nanmin(self.t)
            ):
                raise ValueError("Found time value not in the integration time domain")
            try:
                self._setupOrbitInterp()
            except:
                out = numpy.zeros((self.phasedim(), nt, self.size))
                for jj in range(nt):
                    try:
                        indx = list(self.t).index(t[jj])
                    except ValueError:
                        raise LookupError(
                            "Orbit interpolaton failed; integrate on finer grid"
                        )
                    out[:, jj] = self.orbit[:, indx].T
                return out  # should always have nt > 1, bc otherwise covered by above
            out = numpy.empty((self.phasedim(), nt, self.size))
            # Evaluating RectBivariateSpline on grid requires sorted arrays
            sindx = numpy.argsort(t)
            t = t[sindx]
            usindx = numpy.argsort(sindx)  # to later unsort
            if self.phasedim() == 4 or self.phasedim() == 6:
                # Unpack interpolated x and y to R and phi
                x = self._orbInterp[0](t, self._orb_indx_4orbInterp)
                y = self._orbInterp[-1](t, self._orb_indx_4orbInterp)
                out[0] = numpy.sqrt(x * x + y * y)
                out[-1] = numpy.arctan2(y, x)
                for ii in range(1, self.phasedim() - 1):
                    out[ii] = self._orbInterp[ii](t, self._orb_indx_4orbInterp)
            else:
                for ii in range(self.phasedim()):
                    out[ii] = self._orbInterp[ii](t, self._orb_indx_4orbInterp)
            if nt == 1:
                return out[:, 0]
            else:
                t = t[usindx]
                return out[:, usindx]

    def _call_internal_indiv_t(self, t):
        """
        Evaluate the orbits at time t when self.t is per-orbit (2D).

        For per-orbit-integrated Orbit instances, t must have shape that
        matches the Orbit shape (one time per orbit) or the Orbit shape with
        an extra trailing time axis (nt_q times per orbit). A scalar applies
        the same time to every orbit. There is no 1D "shared" broadcasting.

        Output shape mirrors _call_internal: (phasedim, nt_q, size) when t has
        a trailing time axis, or (phasedim, size) when it does not (scalar
        or one-time-per-orbit).
        """
        if _APY_LOADED and isinstance(t, units.Quantity):
            t = conversion.parse_time(t, ro=self._ro, vo=self._vo)
        elif (
            "_integrate_t_asQuantity" in self.__dict__ and self._integrate_t_asQuantity
        ):
            warnings.warn(
                "You specified integration times as a Quantity, but are evaluating at times not specified as a Quantity; assuming that time given is in natural (internal) units (multiply time by unit to get output at physical time)",
                galpyWarning,
            )
        self_t = numpy.asarray(to_host(self.t))
        # Parse user-supplied t into a (size, nt_q) array; remember whether
        # the caller passed a trailing time axis (and so expects one back).
        # Accepted forms (reshaped Orbit shape OR internal flat-leading shape):
        #   scalar                                         - same time everywhere
        #   t.shape == self.shape                          - one time / orbit
        #   t.shape == self.shape + (nt_q,)                - nt_q times / orbit
        #   t.shape == (self.size,) [if != self.shape]     - flat one-time-per-orbit
        #   t.shape == (self.size, nt_q)                   - flat per-orbit grid
        if isinstance(t, (int, float, numpy.number)):
            t_arr = numpy.full((self.size, 1), float(t))
            has_time_axis = False
        else:
            t_in = numpy.asarray(to_host(t), dtype=float)
            if t_in.shape == self.shape:
                t_arr = t_in.reshape(self.size, 1)
                has_time_axis = False
            elif t_in.ndim == len(self.shape) + 1 and t_in.shape[:-1] == self.shape:
                t_arr = t_in.reshape(self.size, t_in.shape[-1])
                has_time_axis = True
            elif t_in.shape == (self.size,):
                t_arr = t_in.reshape(self.size, 1)
                has_time_axis = False
            elif t_in.ndim == 2 and t_in.shape[0] == self.size:
                t_arr = t_in
                has_time_axis = True
            else:
                raise ValueError(
                    "Time-array shape {} is incompatible with per-orbit-"
                    "integrated Orbit (shape {}); expected a scalar, an array "
                    "of shape {!r}, or {!r}".format(
                        t_in.shape, self.shape, self.shape, self.shape + ("nt_q",)
                    )
                )
        nt_q = t_arr.shape[-1]
        # Fast path: t exactly matches the stored integration grid (NaN
        # entries — used by bruteSOS to pad short rows — are ignored).
        if (
            has_time_axis
            and self_t.shape == t_arr.shape
            and numpy.all((self_t == t_arr)[~numpy.isnan(self_t)])
        ):
            if is_backend_array(self.orbit):
                # (size,nt,phasedim) -> (phasedim,nt,size), namespace-agnostic
                # (torch has no 3-arg transpose / .copy()); stays a backend array.
                xp = namespace_from_arrays((self.orbit,))
                return _backend_safe_copy(xp.permute_dims(self.orbit, (2, 1, 0)))
            return self.orbit.transpose(2, 1, 0).copy()
        # Some orbits may have stored grids that are too short to interpolate
        # (bruteSOS leaves an all-NaN row for any orbit that never crossed the
        # SOS surface). Fail with a clear message here rather than letting
        # scipy raise an opaque "fpcurf0:m=0" inside the spline build below.
        valid_counts = numpy.sum(~numpy.isnan(self_t), axis=-1)
        short = numpy.where(valid_counts < 2)[0]
        if short.size:
            raise ValueError(
                f"Cannot evaluate orbit(s) {short.tolist()} at the requested "
                "time(s): their stored integration grid has fewer than 2 valid "
                "times (e.g. because they never crossed the SOS surface during "
                "bruteSOS); only queries that exactly match the stored grid are "
                "supported for these orbits."
            )
        # Bounds check (per-orbit, against each row's own integration window).
        if numpy.any(t_arr > numpy.nanmax(self_t, axis=-1, keepdims=True)) or numpy.any(
            t_arr < numpy.nanmin(self_t, axis=-1, keepdims=True)
        ):
            raise ValueError("Found time value not in the integration time domain")
        # Backend (jax/torch) per-orbit orbit: interpolate IN-BACKEND (one
        # differentiable cubic per orbit on its own grid) so the result stays on
        # the backend and differentiable w.r.t. the orbit, instead of the scipy
        # path (which would coerce to numpy / crash on a traced orbit).
        if is_backend_array(self.orbit):
            return self._indiv_t_backend_interp(t_arr, has_time_axis)
        # Build per-orbit interpolators and evaluate
        self._setupOrbitInterp()
        out = numpy.empty((self.phasedim(), nt_q, self.size))
        for kk in range(self.size):
            tk = t_arr[kk]
            vals = self._orbInterp[kk](tk)  # (nt_q, phasedim), one call
            if self.phasedim() == 4 or self.phasedim() == 6:
                x_vals, y_vals = vals[:, 0], vals[:, -1]
                out[0, :, kk] = numpy.sqrt(x_vals * x_vals + y_vals * y_vals)
                out[-1, :, kk] = numpy.arctan2(y_vals, x_vals)
                for ii in range(1, self.phasedim() - 1):
                    out[ii, :, kk] = vals[:, ii]
            else:
                for ii in range(self.phasedim()):
                    out[ii, :, kk] = vals[:, ii]
        if not has_time_axis:
            return out[:, 0]
        return out

    def _backend_spline_orbit(self, orb, grid, tq):
        """Spline ONE orbit's ``(nt_grid, phasedim)`` backend trajectory ``orb`` on
        the ascending host grid ``grid`` with the in-backend differentiable cubic
        and evaluate at backend times ``tq`` -> ``(phasedim, nt_q)``. For phasedim
        4/6 the Cartesian x,y (not R,phi) are interpolated to dodge the 2pi wrap.
        Differentiable w.r.t. ``orb``; the per-orbit-grid backend off-grid
        evaluator (``_indiv_t_backend_interp``)."""
        return self._backend_spline_orbit_eval(
            self._backend_spline_orbit_prep(orb, grid), tq
        )

    def _backend_spline_orbit_prep(self, orb, grid):
        """The spline of ``_backend_spline_orbit``, built once: ``(grid, ncols,
        coeffs)``."""
        from ..backend.interpolate import cubic_spline_coeffs, linear_spline_coeffs

        xp = namespace_from_arrays((orb,))
        pd = self.phasedim()

        # The columns to spline (x,y instead of R,phi for pd 4/6 to dodge the 2pi
        # wrap), all on the SAME grid.
        if pd == 4 or pd == 6:
            ycols = [orb[:, 0] * xp.cos(orb[:, -1]), orb[:, 0] * xp.sin(orb[:, -1])]
            ycols += [orb[:, ii] for ii in range(1, pd - 1)]
        else:
            ycols = [orb[:, ii] for ii in range(pd)]

        # One multi-RHS fit for ALL columns at once (a line for a <=3-point
        # grid), the same arithmetic as the shared-grid fit (_backend_interp_prep)
        ycols = xp.stack(ycols, axis=-1)
        if grid.shape[0] > 3:
            fit = cubic_spline_coeffs(xp, grid, ycols, bc="not-a-knot")
        else:
            fit = linear_spline_coeffs(xp, grid, ycols)
        return grid, ycols.shape[-1], fit

    def _backend_spline_orbit_eval(self, prep, tq):
        from ..backend.interpolate import eval_ppoly

        grid, ncols, fit = prep
        pd = self.phasedim()
        # (ext=0 is the eval_ppoly default, extrapolate=True)
        vals = eval_ppoly(namespace_from_arrays((fit,)), grid, fit, tq)  # (nt_q, ncols)
        splined = [vals[..., j] for j in range(ncols)]
        xp = namespace_from_arrays((splined[0],))

        if pd == 4 or pd == 6:
            xv, yv = splined[0], splined[1]
            cols = [xp.sqrt(xv * xv + yv * yv), *splined[2:], xp.arctan2(yv, xv)]
        else:
            cols = splined
        return xp.stack(cols)  # (phasedim, nt_q)

    def _indiv_t_backend_interp(self, t_arr, has_time_axis):
        """In-backend per-orbit off-grid interpolation: the per-orbit-grid analogue
        of ``_call_internal_backend_interp`` for a multi-orbit in-backend Orbit
        integrated on PER-ORBIT time grids (2-D ``self.t``). Each orbit is splined
        on its OWN grid and evaluated at its own query times ``t_arr[kk]``,
        differentiable w.r.t. the orbit. Returns ``(phasedim, nt_q, size)`` (or
        ``(phasedim, size)`` when the query has no trailing time axis)."""
        xp = namespace_from_arrays((self.orbit,))
        self_t = numpy.asarray(to_host(self.t))  # per-orbit grids (geometry; host)
        per_orbit = []
        for kk in range(self.size):
            gridi = self_t[kk]
            orb = self.orbit[kk]
            # ascending grid for the spline (flip a backward integration + orb)
            if gridi.shape[0] > 1 and gridi[1] < gridi[0]:
                gridi = numpy.array(gridi[::-1])
                orb = xp.flip(orb, axis=0)
            tq = xp.asarray(numpy.asarray(t_arr[kk], dtype=float))
            per_orbit.append(self._backend_spline_orbit(orb, gridi, tq))
        out = xp.stack(per_orbit, axis=-1)  # (phasedim, nt_q, size)
        if not has_time_axis:
            return out[:, 0]  # (phasedim, size)
        return out

    def toPlanar(self):
        """
        Convert 3D orbits into 2D orbits.

        Returns
        -------
        Orbit
            Planar Orbit instance.

        Notes
        -----
        - 2019-03-02 - Written - Bovy (UofT)

        """
        orbSetupKwargs = {
            "ro": self._ro,
            "vo": self._vo,
            "zo": self._zo,
            "solarmotion": self._solarmotion,
        }
        if self.phasedim() == 6:
            vxvv = self.vxvv[:, [0, 1, 2, 5]]
        elif self.phasedim() == 5:
            vxvv = self.vxvv[:, [0, 1, 2]]
        else:
            raise AttributeError(
                "planar or linear Orbit does not have the toPlanar attribute"
            )
        out = Orbit(vxvv=vxvv, **orbSetupKwargs)
        out._roSet = self._roSet
        out._voSet = self._voSet
        out.reshape(self.shape)
        return out

    def toLinear(self):
        """
        Convert 3D orbits into 1D orbits (z phase space).

        Returns
        -------
        Orbit
            Linear Orbit instance.

        Notes
        -----
        - 2019-03-02 - Written - Bovy (UofT)

        """
        orbSetupKwargs = {"ro": self._ro, "vo": self._vo}
        if self.dim() == 3:
            vxvv = self.vxvv[:, [3, 4]]
        else:
            raise AttributeError(
                "planar or linear Orbit does not have the toPlanar attribute"
            )
        out = Orbit(vxvv=vxvv, **orbSetupKwargs)
        out._roSet = self._roSet
        out._voSet = self._voSet
        out.reshape(self.shape)
        return out

    def _call_internal_backend_interp(self, t, orbit=None):
        """Off-grid time evaluation for an in-backend (diffrax/torchdiffeq) single
        orbit: interpolate each phase-space coordinate vs the integration grid
        with the in-backend differentiable cubic spline
        (galpy.backend.interpolate.Spline1D, mode 2 -- the same xp-native cubic
        used for parameter-dependent potential tables) and evaluate it at ``t``.
        The result is differentiable w.r.t. the orbit (its initial conditions /
        potential parameters) AND w.r.t. the evaluation times ``t``.

        Mirrors the numpy ``_setupOrbitInterp`` semantics: for phasedim 4/6 the
        Cartesian x=R cos(phi), y=R sin(phi) are interpolated (not R, phi) to avoid
        the 2pi wrap, with R, phi recovered at the query points; the other
        coordinates are interpolated directly. Works for a single orbit and for a
        multi-orbit (in-backend ODE batch or C-STM batch) Orbit: every orbit shares
        ONE integration grid (the batch is one solve), so all orbits are splined
        on that grid in one batched fit.
        Returns the same layout as ``_call_internal``'s off-grid branch:
        ``(phasedim, nt, size)`` for an array ``t`` (``(phasedim, size)`` for a
        scalar) -- ``size`` 1 for a single orbit.
        """
        # a prebuilt interpolant of this very trajectory (_cache_backend_interp)
        cache = getattr(self, "_backend_interp_cache", None)
        cached = (
            cache is not None
            and cache[0] is self.orbit
            and (orbit is None or not is_backend_array(self.orbit))
        )
        # orbit: the trajectory to spline (default self.orbit; a numpy orbit
        # queried at a traced time is lifted onto the time's backend)
        orbit = self.orbit if orbit is None else orbit
        xp = namespace_from_arrays((orbit,))
        # A TRACED grid (the orbit was integrated at traced times -- streamdf's
        # track grid depends on theta) cannot be compared or reversed concretely,
        # so order it with argsort instead. The concrete path keeps the exact
        # numpy reversal and stays byte-identical.
        grid_traced = under_trace(self.t) or requires_backend_grad(self.t)
        self_t = self.t if grid_traced else numpy.asarray(to_host(self.t))
        scalar = isinstance(t, (int, float, numpy.number)) or (
            is_backend_array(t) and getattr(t, "ndim", 1) == 0
        )
        # Structural bounds check against the integration window, matching the
        # numpy path's ValueError. A traced evaluation time (differentiating
        # w.r.t. t under jax) cannot be coerced to numpy -> skip the check and
        # rely on the spline's finite extrapolation.
        try:
            t_np = numpy.atleast_1d(numpy.asarray(t, dtype=float))
        except Exception:  # noqa: BLE001 -- traced backend evaluation time
            t_np = None
        if (
            t_np is not None
            and not grid_traced
            and (
                numpy.any(t_np > numpy.nanmax(self_t))
                or numpy.any(t_np < numpy.nanmin(self_t))
            )
        ):
            raise ValueError("Found time value not in the integration time domain")
        # Evaluation times onto the orbit's backend (a backend-array t is kept as
        # is, so the trace survives when differentiating w.r.t. t); reshape to 1D
        # so the per-coordinate splines return a flat (nt,) each.
        tq = t if is_backend_array(t) else xp.asarray(t_np)
        tq = xp.reshape(tq, (-1,))
        if not cached:
            prep = self._backend_interp_prep(orbit, self_t, grid_traced)
        elif is_backend_array(self.orbit):
            prep = cache[1]
        else:  # a numpy orbit's spline coefficients, onto the query's backend
            prep = (*cache[1][:2], like(tq, cache[1][2]))
        out = self._backend_interp_eval(prep, tq)
        if scalar:
            return out[:, 0]  # (phasedim, size)
        return out  # (phasedim, nt_query, size)

    def _backend_interp_prep(self, orbit, self_t, grid_traced):
        """The splines of ``_call_internal_backend_interp`` for the trajectory
        ``orbit`` on the grid ``self_t``, built once (arrays only, picklable)."""
        xp = namespace_from_arrays((orbit,))
        # The spline needs a strictly increasing grid; a backward integration
        # (decreasing self.t) is flipped to ascending (shared across the batch),
        # and each orbit with it (a differentiable reversal).
        if grid_traced:
            order = xp.argsort(self_t)
            grid = xp.take(self_t, order, axis=0)

            def _ascending(a, axis):
                return xp.take(a, order, axis=axis)

        else:
            # floats: dynamo under a CUDA default device mis-traces numpy's <
            descending = self_t.shape[0] > 1 and float(self_t[1]) < float(self_t[0])
            grid = numpy.array(self_t[::-1]) if descending else self_t

            def _ascending(a, axis):
                return xp.flip(a, axis=axis) if descending else a

        from ..backend.interpolate import cubic_spline_coeffs, linear_spline_coeffs

        size = orbit.shape[0]
        pd = self.phasedim()
        # All orbits share ONE grid, so all size*pd spline columns are fit at once
        # (one multi-RHS cubic solve; a line for a <=3-point grid), never in a
        # per-orbit loop, which a trace unrolls into a jaxpr growing with size.
        orb = _ascending(orbit, 1)
        if pd == 4 or pd == 6:  # spline x=Rcos(phi), y=Rsin(phi) (not R, phi)
            rr = orb[:, :, 0]
            ph = orb[:, :, -1]
            cols = [rr * xp.cos(ph), rr * xp.sin(ph)]
            cols += [orb[:, :, ii] for ii in range(1, pd - 1)]
        else:
            cols = [orb[:, :, ii] for ii in range(pd)]
        # (size, nt_grid, pd) -> (nt_grid, size*pd): one RHS matrix.
        Ycols = xp.reshape(
            xp.permute_dims(xp.stack(cols, axis=-1), (1, 0, 2)),
            (grid.shape[0], size * pd),
        )
        if grid.shape[0] > 3:
            coeffs = cubic_spline_coeffs(xp, grid, Ycols, bc="not-a-knot")
        else:
            coeffs = linear_spline_coeffs(xp, grid, Ycols)
        return grid, size, coeffs

    def _backend_interp_eval(self, prep, tq):
        from ..backend.interpolate import eval_ppoly

        grid, size, fit = prep
        xp = namespace_from_arrays((fit,))
        pd = self.phasedim()
        vals = xp.reshape(
            eval_ppoly(xp, grid, fit, tq), (tq.shape[0], size, pd)
        )  # (nt_query, size, pd)
        if pd == 4 or pd == 6:  # recover R, phi from the splined x, y
            xv, yv = vals[..., 0], vals[..., 1]
            rec = [xp.sqrt(xv * xv + yv * yv)]
            rec += [vals[..., j] for j in range(2, pd)]
            rec.append(xp.arctan2(yv, xv))
            return xp.stack(rec, axis=0)  # (phasedim, nt_query, size)
        return xp.permute_dims(vals, (2, 0, 1))  # (phasedim, nt_query, size)

    def _cache_backend_interp(self):
        """Prebuild the off-grid interpolant of an in-backend orbit for repeated
        queries (a MovingObjectPotential's every force evaluation), and that of
        a numpy orbit for its queries at backend times (in numpy, brought onto
        each query's backend). Filled only here, never lazily: a fill inside an
        ODE solve's trace leaks its tracers."""
        orbit = getattr(self, "orbit", None)
        if orbit is None or numpy.ndim(self.t) != 1 or numpy.shape(self.t)[0] < 2:
            return None
        if not is_backend_array(orbit):
            self._backend_interp_cache = (
                orbit,
                self._backend_interp_prep(
                    orbit, numpy.asarray(self.t, dtype=float), False
                ),
            )
            return None
        grid_traced = under_trace(self.t) or requires_backend_grad(self.t)
        self_t = self.t if grid_traced else numpy.asarray(to_host(self.t))
        self._backend_interp_cache = (
            self.orbit,
            self._backend_interp_prep(self.orbit, self_t, grid_traced),
        )

    def _setupOrbitInterp(self):
        from ..backend.interpolate import Spline1D

        if hasattr(self, "_orbInterp"):
            return None
        # Per-orbit integration grids: build a list of phasedim entries, each a
        # list of size 1D interpolators (one per orbit). Each row may contain
        # NaN padding (bruteSOS uses this when orbits have unequal numbers of
        # crossings) — drop those entries before fitting the spline.
        if hasattr(self, "t") and numpy.ndim(self.t) > 1:
            orbInterp = [None] * self.size
            for kk in range(self.size):
                tk = numpy.asarray(self.t[kk])
                ok = self.orbit[kk]
                # Drop NaN-padded entries (per-orbit short rows)
                valid = ~numpy.isnan(tk)
                if not numpy.all(valid):
                    tk = tk[valid]
                    ok = ok[valid]
                # Sort each orbit's grid ascending if needed
                if tk.size > 1 and not numpy.all(numpy.diff(tk) >= 0.0):
                    sindx = numpy.argsort(tk)
                    tk = tk[sindx]
                    ok = ok[sindx]
                # every phasedim of THIS orbit shares tk, so fit them as one
                # vector-valued spline rather than phasedim separate ones: one
                # object per orbit instead of size*phasedim, and one evaluation
                # per orbit below instead of phasedim of them. The columns keep
                # the same order and the same per-column scipy fit.
                cols = []
                for ii in range(self.phasedim()):
                    if (self.phasedim() == 4 or self.phasedim() == 6) and ii == 0:
                        cols.append(ok[:, 0] * numpy.cos(ok[:, -1]))
                    elif (
                        self.phasedim() == 4 or self.phasedim() == 6
                    ) and ii == self.phasedim() - 1:
                        cols.append(ok[:, 0] * numpy.sin(ok[:, -1]))
                    else:
                        cols.append(ok[:, ii])
                orbInterp[kk] = Spline1D(
                    tk,
                    numpy.column_stack(cols),
                    k=3 if tk.size > 3 else max(1, tk.size - 1),
                )
            self._orbInterp = orbInterp
            self._orb_indx_4orbInterp = numpy.arange(self.size)
            return None
        # Setup one interpolation / phasedim, for all orbits simultaneously
        # First check that times increase
        if hasattr(self, "t"):  # Orbit has been integrated
            if self.t[1] < self.t[0]:  # must be backward
                sindx = numpy.argsort(self.t)
                # sort
                self.t = self.t[sindx]
                self.orbit = self.orbit[:, sindx]
                usindx = numpy.argsort(sindx)  # to later unsort
        orbInterp = []
        orb_indx = numpy.arange(self.size)
        for ii in range(self.phasedim()):
            if (self.phasedim() == 4 or self.phasedim() == 6) and ii == 0:
                # Interpolate x and y rather than R and phi to avoid issues w/ phase wrapping
                if self.size == 1:
                    orbInterp.append(
                        _1DInterp(
                            self.t,
                            self.orbit[0, :, 0] * numpy.cos(self.orbit[0, :, -1]),
                        )
                    )
                else:
                    orbInterp.append(
                        interpolate.RectBivariateSpline(
                            self.t,
                            orb_indx,
                            (self.orbit[:, :, 0] * numpy.cos(self.orbit[:, :, -1])).T,
                            ky=1,
                            s=0.0,
                        )
                    )
            elif (
                self.phasedim() == 4 or self.phasedim() == 6
            ) and ii == self.phasedim() - 1:
                if self.size == 1:
                    orbInterp.append(
                        _1DInterp(
                            self.t,
                            self.orbit[0, :, 0] * numpy.sin(self.orbit[0, :, -1]),
                        )
                    )
                else:
                    orbInterp.append(
                        interpolate.RectBivariateSpline(
                            self.t,
                            orb_indx,
                            (self.orbit[:, :, 0] * numpy.sin(self.orbit[:, :, -1])).T,
                            ky=1,
                            s=0.0,
                        )
                    )
            else:
                if self.size == 1:
                    orbInterp.append(_1DInterp(self.t, self.orbit[0, :, ii]))
                else:
                    orbInterp.append(
                        interpolate.RectBivariateSpline(
                            self.t, orb_indx, self.orbit[:, :, ii].T, ky=1, s=0.0
                        )
                    )
        self._orbInterp = orbInterp
        self._orb_indx_4orbInterp = orb_indx
        try:  # unsort
            self.t = self.t[usindx]
            self.orbit = self.orbit[:, usindx]
        except:
            pass
        return None

    def _parse_plot_quantity(self, quant, **kwargs):
        """Internal function to parse a quantity to be plotted based on input data"""
        # Cannot be using Quantity output
        kwargs["quantity"] = False
        if callable(quant):
            out = quant(self.t)
            if out.shape == self.t.shape:
                out = numpy.tile(out, (len(self.vxvv), 1))
            return out

        def _eval(q):
            # Check those that don't have the exact name of the function
            if q == "t":
                # Typically expect this to have same shape as other quantities
                out = self.time(self.t, **kwargs)
                if len(self.t.shape) < len(self.orbit.shape) - 1:
                    out = numpy.tile(out, (len(self.vxvv), 1))
                return out
            elif q == "Enorm":
                return (self.E(self.t, **kwargs).T / self.E(0.0, **kwargs)).T
            elif q == "Eznorm":
                return (self.Ez(self.t, **kwargs).T / self.Ez(0.0, **kwargs)).T
            elif q == "ERnorm":
                return (self.ER(self.t, **kwargs).T / self.ER(0.0, **kwargs)).T
            elif q == "Jacobinorm":
                return (self.Jacobi(self.t, **kwargs).T / self.Jacobi(0.0, **kwargs)).T
            else:  # these are exact, e.g., 'x' for self.x
                return self.__getattribute__(q)(self.t, **kwargs)

        try:
            return _eval(quant)
        except AttributeError:
            pass
        if _NUMEXPR_LOADED:
            import numexpr
        else:  # pragma: no cover
            raise ImportError(
                "Parsing the quantity to be plotted failed; if you are trying to plot an expression, please make sure to install numexpr first"
            )
        # Figure out the variables in the expression to be computed to plot
        try:
            vars = numexpr.NumExpr(quant).input_names
        except TypeError as err:
            raise TypeError(
                f'Parsing the expression {quant} failed, with error message:\n"{err}"'
            )
        # Construct dictionary of necessary parameters
        vars_dict = {}
        for var in vars:
            vars_dict[var] = to_host(_eval(var))  # numexpr reads numpy
        return numexpr.evaluate(quant, local_dict=vars_dict)

    def plot(self, *args, **kwargs):
        """
        Plot a previously calculated orbit.

        Parameters
        ----------
        d1 : str or callable, optional
            First dimension to plot. Can be a string ('x', 'y', 'R', 'vR', 'vT', 'z', 'vz', ...), an expression like 'R*vR', or a user-defined function of time (e.g., lambda t: o.R(t) for R). Default is determined by the number of dimensions in the orbit.
        d2 : str or callable, optional
            Second dimension to plot. Same format as d1.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is the object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is the object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        *args : optional
            Additional arguments to pass to galpy.util.plot.plot.
        **kwargs : optional
            Additional keyword arguments to pass to galpy.util.plot.plot.

        Returns
        -------
        list
            A list of matplotlib.lines.Line2D objects representing the plotted data.

        Notes
        -----
        - 2010-07-26 - Written - Bovy (NYU)
        - 2010-09-22 - Adapted to more general framework - Bovy (NYU)
        - 2013-11-29 - Added ra,dec kwargs and other derived quantities - Bovy (IAS)
        - 2014-06-11 - Support for plotting in physical coordinates - Bovy (IAS)
        - 2017-11-28 - Allow arbitrary functions of time to be plotted - Bovy (UofT)
        - 2019-04-13 - Edited for multiple Orbits - Bovy (UofT)
        """
        if (kwargs.get("use_physical", False) and kwargs.get("ro", self._roSet)) or (
            not "use_physical" in kwargs and kwargs.get("ro", self._roSet)
        ):
            labeldict = _labeldict_physical.copy()
        else:
            labeldict = _labeldict_internal.copy()
        labeldict.update(_labeldict_radec.copy())
        # Cannot be using Quantity output
        kwargs["quantity"] = False
        # Defaults
        if not "d1" in kwargs and not "d2" in kwargs:
            if self.phasedim() == 3:
                d1 = "R"
                d2 = "vR"
            elif self.phasedim() == 4:
                d1 = "x"
                d2 = "y"
            elif self.phasedim() == 2:
                d1 = "x"
                d2 = "vx"
            elif self.phasedim() == 5 or self.phasedim() == 6:
                d1 = "R"
                d2 = "z"
        elif not "d1" in kwargs:
            d2 = kwargs.pop("d2")
            d1 = "t"
        elif not "d2" in kwargs:
            d1 = kwargs.pop("d1")
            d2 = "t"
        else:
            d1 = kwargs.pop("d1")
            d2 = kwargs.pop("d2")
        kwargs["dontreshape"] = True
        x = numpy.atleast_2d(to_host(self._parse_plot_quantity(d1, **kwargs)))
        y = numpy.atleast_2d(to_host(self._parse_plot_quantity(d2, **kwargs)))
        kwargs.pop("dontreshape")
        kwargs.pop("ro", None)
        kwargs.pop("vo", None)
        kwargs.pop("obs", None)
        kwargs.pop("use_physical", None)
        kwargs.pop("pot", None)
        kwargs.pop("OmegaP", None)
        kwargs.pop("quantity", None)
        auto_scale = (
            not "xrange" in kwargs
            and not "yrange" in kwargs
            and not kwargs.get("overplot", False)
        )
        labels = kwargs.pop("label", [f"Orbit {ii + 1}" for ii in range(self.size)])
        if self.size == 1 and isinstance(labels, str):
            labels = [labels]
        # Plot
        if not "xlabel" in kwargs:
            kwargs["xlabel"] = labeldict.get(d1, rf"${d1}$")
        if not "ylabel" in kwargs:
            kwargs["ylabel"] = labeldict.get(d2, rf"${d2}$")
        for ii, (tx, ty) in enumerate(zip(x, y)):
            kwargs["label"] = labels[ii]
            line2d = plot.plot(tx, ty, *args, **kwargs)[0]
            kwargs["overplot"] = True
        if auto_scale:
            line2d.axes.autoscale(enable=True)
        plot._add_ticks()
        return [line2d]

    def plot3d(self, *args, **kwargs):
        """
        Plot 3D aspects of an Orbit.

        Parameters
        ----------
        d1 : str or callable
            First dimension to plot ('x', 'y', 'R', 'vR', 'vT', 'z', 'vz', ...); can also be an expression, like 'R*vR', or a user-defined function of time (e.g., lambda t: o.R(t) for R).
        d2 : str or callable
            Second dimension to plot. Same format as d1.
        d3 : str or callable
            Third dimension to plot. Same format as d1.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is the object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is the object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.
        *args : optional
            Additional arguments to pass to galpy.util.plot.plot3d.
        **kwargs : optional
            Additional keyword arguments to pass to galpy.util.plot.plot3d.

        Returns
        -------
        list
            A list of matplotlib.lines.Line3D objects representing the plotted data.

        Notes
        -----
        - 2010-07-26 - Written - Bovy (NYU)
        - 2010-09-22 - Adapted to more general framework - Bovy (NYU)
        - 2010-01-08 - Adapted to 3D - Bovy (NYU)
        - 2013-11-29 - Added ra,dec kwargs and other derived quantities - Bovy (IAS)
        - 2014-06-11 - Support for plotting in physical coordinates - Bovy (IAS)
        - 2017-11-28 - Allow arbitrary functions of time to be plotted - Bovy (UofT)
        - 2019-04-13 - Adapted for multiple orbits - Bovy (UofT)

        """
        if (kwargs.get("use_physical", False) and kwargs.get("ro", self._roSet)) or (
            not "use_physical" in kwargs and kwargs.get("ro", self._roSet)
        ):
            labeldict = _labeldict_physical.copy()
        else:
            labeldict = _labeldict_internal.copy()
        labeldict.update(_labeldict_radec.copy())
        # Cannot be using Quantity output
        kwargs["quantity"] = False
        # Defaults
        if not "d1" in kwargs and not "d2" in kwargs and not "d3" in kwargs:
            if self.phasedim() == 3:
                d1 = "R"
                d2 = "vR"
                d3 = "vT"
            elif self.phasedim() == 4:
                d1 = "x"
                d2 = "y"
                d3 = "vR"
            elif self.phasedim() == 2:
                raise AttributeError("Cannot plot 3D aspects of 1D orbits")
            elif self.phasedim() == 5:
                d1 = "R"
                d2 = "vR"
                d3 = "z"
            elif self.phasedim() == 6:
                d1 = "x"
                d2 = "y"
                d3 = "z"
        elif not ("d1" in kwargs and "d2" in kwargs and "d3" in kwargs):
            raise AttributeError("Please provide 'd1', 'd2', and 'd3'")
        else:
            d1 = kwargs.pop("d1")
            d2 = kwargs.pop("d2")
            d3 = kwargs.pop("d3")
        kwargs["dontreshape"] = True
        x = numpy.atleast_2d(to_host(self._parse_plot_quantity(d1, **kwargs)))
        y = numpy.atleast_2d(to_host(self._parse_plot_quantity(d2, **kwargs)))
        z = numpy.atleast_2d(to_host(self._parse_plot_quantity(d3, **kwargs)))
        kwargs.pop("dontreshape")
        kwargs.pop("ro", None)
        kwargs.pop("vo", None)
        kwargs.pop("obs", None)
        kwargs.pop("use_physical", None)
        kwargs.pop("quantity", None)
        auto_scale = (
            not "xrange" in kwargs
            and not "yrange" in kwargs
            and not "zrange" in kwargs
            and not kwargs.get("overplot", False)
        )
        # Plot
        if not "xlabel" in kwargs:
            kwargs["xlabel"] = labeldict.get(d1, rf"${d1}$")
        if not "ylabel" in kwargs:
            kwargs["ylabel"] = labeldict.get(d2, rf"${d2}$")
        if not "zlabel" in kwargs:
            kwargs["zlabel"] = labeldict.get(d3, rf"${d3}$")
        for tx, ty, tz in zip(x, y, z):
            line3d = plot.plot3d(tx, ty, tz, *args, **kwargs)[0]
            kwargs["overplot"] = True
        if auto_scale:
            line3d.axes.autoscale(enable=True)
        plot._add_ticks()
        return [line3d]

    def plotSOS(
        self,
        pot,
        *args,
        ncross=500,
        surface=None,
        t0=0.0,
        method="dop853_c",
        skip=100,
        progressbar=True,
        rtol=None,
        atol=None,
        **kwargs,
    ):
        """
        Calculate and plot a surface of section of the orbit.

        Parameters
        ----------
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
            Gravitational field to integrate the orbit in.
        ncross : int, optional
            Number of times to cross the surface. The default is 500.
        surface : str, optional
            Surface to punch through (this has no effect in 3D, where the surface is always z=0, but in 2D it can be 'x' or 'y' for x=0 or y=0). The default is None.
        t0 : float or Quantity, optional
            Time of the initial condition. The default is 0.0.
        method : {'odeint', 'dop853_c', 'dop853', 'dop54_c', 'rk4_c', 'rk6_c'}, optional
            Method to integrate the orbit. The default is 'dop853_c'.
        skip : int, optional
            For non-adaptive integrators, the number of basic steps to take between crossings (these are further refined in the code, but only up to a maximum refinement, so you can use skip to get finer integration in cases where more accuracy is needed). The default is 100.
        progressbar : bool, optional
            If True, display a tqdm progress bar when integrating multiple orbits (requires tqdm to be installed!). The default is True.
        rtol : float, optional
            Relative tolerance. Default is None.
        atol : float, optional
            Absolute tolerance. Default is None.
        *args : optional
            Additional arguments to pass to galpy.util.plot.plot.
        **kwargs : optional
            Additional keyword arguments to pass to galpy.util.plot.plot.

        Notes
        -----
        - 2023-03-16 - Written - Bovy (UofT)

        """
        if (kwargs.get("use_physical", False) and kwargs.get("ro", self._roSet)) or (
            not "use_physical" in kwargs and kwargs.get("ro", self._roSet)
        ):
            labeldict = _labeldict_physical.copy()
        else:
            labeldict = _labeldict_internal.copy()
        labeldict.update(_labeldict_radec.copy())
        if self.dim() == 3:
            d1 = "R"
            d2 = "vR"
        elif not surface is None and surface.lower() == "y":
            d1 = "x"
            d2 = "vx"
        else:
            d1 = "y"
            d2 = "vy"
        kwargs["quantity"] = False
        x, y = self.SOS(
            pot,
            ncross=ncross,
            surface=surface,
            t0=t0,
            method=method,
            skip=skip,
            progressbar=progressbar,
            rtol=rtol,
            atol=atol,
            **kwargs,
        )
        x = numpy.atleast_2d(to_host(x))
        y = numpy.atleast_2d(to_host(y))
        kwargs.pop("ro", None)
        kwargs.pop("vo", None)
        kwargs.pop("use_physical", None)
        kwargs.pop("quantity", None)
        auto_scale = (
            not "xrange" in kwargs
            and not "yrange" in kwargs
            and not kwargs.get("overplot", False)
        )
        labels = kwargs.pop("label", [f"Orbit {ii + 1}" for ii in range(self.size)])
        if self.size == 1 and isinstance(labels, str):
            labels = [labels]
        # Plot
        if not "xlabel" in kwargs:
            kwargs["xlabel"] = labeldict.get(d1, rf"${d1}$")
        if not "ylabel" in kwargs:
            kwargs["ylabel"] = labeldict.get(d2, rf"${d2}$")
        if not "ls" in kwargs:
            kwargs["ls"] = "none"
            if not "marker" in kwargs:
                kwargs["marker"] = "."
        for ii, (tx, ty) in enumerate(zip(x, y)):
            kwargs["label"] = labels[ii]
            line2d = plot.plot(tx, ty, *args, **kwargs)[0]
            kwargs["overplot"] = True
        if auto_scale:
            line2d.axes.autoscale(enable=True)
        plot._add_ticks()
        return [line2d]

    def plotBruteSOS(
        self,
        t,
        pot,
        *args,
        surface=None,
        method="dop853_c",
        progressbar=True,
        rtol=None,
        atol=None,
        **kwargs,
    ):
        """
        Calculate and plot a surface of section of the orbit computed using bruteSOS.

        Parameters
        ----------
        t : numeric, numpy.ndarray or Quantity, optional
            Time at which to get the position. Default is the initial time.
        pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
            Gravitational field to integrate the orbit in.
        surface : str, optional
            Surface to punch through (this has no effect in 3D, where the surface is always z=0, but in 2D it can be 'x' or 'y' for x=0 or y=0), by default None.
        method : str, optional
            Integration method to use. Default is 'dop853_c'. See Notes for more information.
        progressbar : bool, optional
            If True, display a tqdm progress bar when integrating multiple orbits (requires tqdm to be installed!) (default is True).
        rtol : float, optional
            Relative tolerance. Default is None.
        atol : float, optional
            Absolute tolerance. Default is None.
        *args : optional
            Additional arguments to pass to galpy.util.plot.plot.
        **kwargs : dict
            Additional keyword arguments to pass to galpy.util.plot.plot.

        Returns
        -------
        list
            A list of the plotted line objects.

        Other Parameters
        ----------------
        matplotlib.plot inputs+galpy.util.plot.plot inputs

        Notes
        -----
        - Possible integration methods are:

          - 'odeint' for scipy's odeint
          - 'leapfrog' for a simple leapfrog implementation
          - 'leapfrog_c' for a simple leapfrog implementation in C
          -  'symplec4_c' for a 4th order symplectic integrator in C
          -  'symplec6_c' for a 6th order symplectic integrator in C
          -  'rk4_c' for a 4th-order Runge-Kutta integrator in C
          -  'rk6_c' for a 6-th order Runge-Kutta integrator in C
          -  'dopr54_c' for a 5-4 Dormand-Prince integrator in C
          -  'dop853' for a 8-5-3 Dormand-Prince integrator in Python
          -  'dop853_c' for a 8-5-3 Dormand-Prince integrator in C
          -  'ias15_c' for an adaptive 15th order integrator using Gauß-Radau quadrature (see IAS15 paper) in C

        - 2023-05-31 - Written - Bovy (UofT)

        """
        x, y = self.bruteSOS(
            t,
            pot,
            surface=surface,
            method=method,
            progressbar=progressbar,
            rtol=rtol,
            atol=atol,
        )
        return self._base_plotSOS(x, y, surface, *args, **kwargs)

    def _base_plotSOS(self, x, y, surface, *args, **kwargs):
        """Shared code between plotSOS and plotBruteSOS"""
        if (kwargs.get("use_physical", False) and kwargs.get("ro", self._roSet)) or (
            not "use_physical" in kwargs and kwargs.get("ro", self._roSet)
        ):
            labeldict = _labeldict_physical.copy()
        else:
            labeldict = _labeldict_internal.copy()
        labeldict.update(_labeldict_radec.copy())
        if self.dim() == 3:
            d1 = "R"
            d2 = "vR"
        elif not surface is None and surface.lower() == "y":
            d1 = "x"
            d2 = "vx"
        else:
            d1 = "y"
            d2 = "vy"
        kwargs["quantity"] = False
        x = numpy.atleast_2d(to_host(x))
        y = numpy.atleast_2d(to_host(y))
        kwargs.pop("ro", None)
        kwargs.pop("vo", None)
        kwargs.pop("use_physical", None)
        kwargs.pop("quantity", None)
        auto_scale = (
            not "xrange" in kwargs
            and not "yrange" in kwargs
            and not kwargs.get("overplot", False)
        )
        labels = kwargs.pop("label", [f"Orbit {ii + 1}" for ii in range(self.size)])
        if self.size == 1 and isinstance(labels, str):
            labels = [labels]
        # Plot
        if not "xlabel" in kwargs:
            kwargs["xlabel"] = labeldict.get(d1, rf"${d1}$")
        if not "ylabel" in kwargs:
            kwargs["ylabel"] = labeldict.get(d2, rf"${d2}$")
        if not "ls" in kwargs:
            kwargs["ls"] = "none"
            if not "marker" in kwargs:
                kwargs["marker"] = "."
        for ii, (tx, ty) in enumerate(zip(x, y)):
            kwargs["label"] = labels[ii]
            line2d = plot.plot(tx, ty, *args, **kwargs)[0]
            kwargs["overplot"] = True
        if auto_scale:
            line2d.axes.autoscale(enable=True)
        plot._add_ticks()
        return [line2d]

    def animate(self, **kwargs):  # pragma: no cover
        """
        Animate a previously calculated orbit.

        Parameters
        ----------
        d1 : str or callable or list
            First dimension to plot ('x', 'y', 'R', 'vR', 'vT', 'z', 'vz', ...).
            Can be a list with up to three entries for three subplots. Each entry
            can also be an expression like 'R*vR' or a  user-defined function of time
            (e.g., lambda t: o.R(t) for R).
        d2 : str or callable or list
            Second dimension to plot. Same format as d1.
        width : int, optional
            Width of output div in pixels. Default is 600.
        height : int, optional
            Height of output div in pixels. Default is 400.
        xlabel : str or list, optional
            Label for the first dimension (or list of labels if d1 is a list).
            Should only have to be specified when using a function as d1 and can
            then specify as, e.g., [None,'YOUR LABEL',None] if d1 is a list of
            three xs and the first and last are standard entries).
        ylabel : str or list, optional
            Label for the second dimension. Same format as xlabel.
        json_filename : str, optional
            If set, save the data necessary for the figure in this filename (e.g.,
            json_filename= 'orbit_data/orbit.json'). This path is also used in the
            output HTML, so needs to be accessible.
        staticPlot : bool, optional
            If True, create a static plot that doesn't allow zooming, panning, etc.
            Default is False.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert. Default is the object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert. Default is the object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.

        Returns
        -------
        IPython.display.HTML
            Object with code to animate the orbit. Can be directly shown in
            Jupyter notebook or embedded in HTML pages. Get a text version of the
            HTML using the _repr_html_() function.

        Notes
        -----
        - 2017-09-17 - Written - Bovy (UofT)
        - 2019-03-11 - Adapted for multiple orbits - Bovy (UofT)
        """
        try:
            from IPython.display import HTML
        except ImportError:
            raise ImportError("Orbit.animate requires ipython/jupyter to be installed")
        if (kwargs.get("use_physical", False) and kwargs.get("ro", self._roSet)) or (
            not "use_physical" in kwargs and kwargs.get("ro", self._roSet)
        ):
            labeldict = {
                "t": "t (Gyr)",
                "R": "R (kpc)",
                "vR": "v_R (km/s)",
                "vT": "v_T (km/s)",
                "z": "z (kpc)",
                "vz": "v_z (km/s)",
                "phi": "azimuthal angle",
                "r": "r (kpc)",
                "x": "x (kpc)",
                "y": "y (kpc)",
                "vx": "v_x (km/s)",
                "vy": "v_y (km/s)",
                "E": "E (km^2/s^2)",
                "Ez": "E_z (km^2/s^2)",
                "ER": "E_R (km^2/s^2)",
                "Enorm": "E(t)/E(0.)",
                "Eznorm": "E_z(t)/E_z(0.)",
                "ERnorm": "E_R(t)/E_R(0.)",
                "Jacobi": "E-Omega_p L (km^2/s^2)",
                "Jacobinorm": "(E-Omega_p L)(t)/(E-Omega_p L)(0)",
            }
        else:
            labeldict = {
                "t": "t",
                "R": "R",
                "vR": "v_R",
                "vT": "v_T",
                "z": "z",
                "vz": "v_z",
                "phi": r"azimuthal angle",
                "r": "r",
                "x": "x",
                "y": "y",
                "vx": "v_x",
                "vy": "v_y",
                "E": "E",
                "Enorm": "E(t)/E(0.)",
                "Ez": "E_z",
                "Eznorm": "E_z(t)/E_z(0.)",
                "ER": r"E_R",
                "ERnorm": r"E_R(t)/E_R(0.)",
                "Jacobi": r"E-Omega_p L",
                "Jacobinorm": r"(E-Omega_p L)(t)/(E-Omega_p L)(0)",
            }
        labeldict.update(
            {
                "ra": "RA (deg)",
                "dec": "Dec (deg)",
                "ll": "Galactic lon (deg)",
                "bb": "Galactic lat (deg)",
                "dist": "distance (kpc)",
                "pmra": "pmRA (mas/yr)",
                "pmdec": "pmDec (mas/yr)",
                "pmll": "pmGlon (mas/yr)",
                "pmbb": "pmGlat (mas/yr)",
                "vlos": "line-of-sight vel (km/s)",
                "helioX": "X (kpc)",
                "helioY": "Y (kpc)",
                "helioZ": "Z (kpc)",
                "U": "U (km/s)",
                "V": "V (km/s)",
                "W": "W (km/s)",
            }
        )
        # Cannot be using Quantity output
        kwargs["quantity"] = False
        # Defaults
        if not "d1" in kwargs and not "d2" in kwargs:
            if self.phasedim() == 3:
                d1 = "R"
                d2 = "vR"
            elif self.phasedim() == 4:
                d1 = "x"
                d2 = "y"
            elif self.phasedim() == 2:
                d1 = "x"
                d2 = "vx"
            elif self.dim() == 3:
                d1 = "R"
                d2 = "z"
        elif not "d1" in kwargs:
            d2 = kwargs.pop("d2")
            d1 = "t"
        elif not "d2" in kwargs:
            d1 = kwargs.pop("d1")
            d2 = "t"
        else:
            d1 = kwargs.pop("d1")
            d2 = kwargs.pop("d2")
        xs = []
        ys = []
        xlabels = []
        ylabels = []
        tlabel = labeldict.get("t")
        if hasattr(self, "name"):  # name for display
            names = (
                self.name
                if isinstance(self.name, list) or isinstance(self.name, numpy.ndarray)
                else [self.name]
            )
        else:
            names = [f"Object {i}" for i in range(self.size)]
        if isinstance(d1, str) or callable(d1):
            d1s = [d1]
            d2s = [d2]
        else:
            d1s = d1
            d2s = d2
        if len(d1s) > 3:
            raise ValueError("Orbit.animate only works for up to three subplots")
        all_xlabel = kwargs.get("xlabel", [None for d in d1])
        all_ylabel = kwargs.get("ylabel", [None for d in d2])
        for d1, d2, xlabel, ylabel in zip(d1s, d2s, all_xlabel, all_ylabel):
            # Get x and y for each subplot
            kwargs["dontreshape"] = True
            x = self._parse_plot_quantity(d1, **kwargs)
            y = self._parse_plot_quantity(d2, **kwargs)
            kwargs.pop("dontreshape")
            xs.append(x)
            ys.append(y)
            if xlabel is None:
                xlabels.append(labeldict.get(d1, r"\mathrm{No\ xlabel\ specified}"))
            else:
                xlabels.append(xlabel)
            if ylabel is None:
                ylabels.append(labeldict.get(d2, r"\mathrm{No\ ylabel\ specified}"))
            else:
                ylabels.append(ylabel)
        kwargs.pop("ro", None)
        kwargs.pop("vo", None)
        kwargs.pop("obs", None)
        kwargs.pop("use_physical", None)
        kwargs.pop("pot", None)
        kwargs.pop("OmegaP", None)
        kwargs.pop("quantity", None)
        width = kwargs.pop("width", 600)
        height = kwargs.pop("height", 400)
        # Dump data to HTML
        nplots = len(xs)
        jsonDict = {}
        for ii in range(nplots):
            for jj in range(self.size):
                jsonDict["x%i_%i" % (ii + 1, jj)] = xs[ii][jj].tolist()
                jsonDict["y%i_%i" % (ii + 1, jj)] = ys[ii][jj].tolist()
        jsonDict["time"] = self._parse_plot_quantity("t", **kwargs)[0].tolist()
        json_filename = kwargs.pop("json_filename", None)
        if json_filename is None:
            jd = json.dumps(jsonDict)
            json_code = f"""  let data= JSON.parse('{jd}');"""
            close_json_code = ""
        else:
            with open(json_filename, "w") as jfile:
                json.dump(jsonDict, jfile)
            json_code = f"""Plotly.d3.json('{json_filename}',function(data){{"""
            close_json_code = "});"
        self.divid = "".join(choice(ascii_lowercase) for i in range(24))
        button_width = 419.51 + 4.0 * 10.0
        button_margin_left = int(numpy.round((width - button_width) / 2.0))
        if button_margin_left < 0:
            button_margin_left = 0
        # Configuration options
        config = """{{staticPlot: {staticPlot}}}""".format(
            staticPlot="true" if kwargs.pop("staticPlot", False) else "false"
        )
        # Layout for multiple plots
        if len(d1s) == 1:
            xmin = [0, 0, 0]
            xmax = [1, 1, 1]
        elif len(d1s) == 2:
            xmin = [0, 0.55, 0]
            xmax = [0.45, 1, 1]
        elif len(d1s) == 3:
            xmin = [0, 0.365, 0.73]
            xmax = [0.27, 0.635, 1]
        # Colors
        line_colors = [
            "#1f77b4",  # muted blue
            "#ff7f0e",  # safety orange
            "#2ca02c",  # cooked asparagus green
            "#d62728",  # brick red
            "#9467bd",  # muted purple
            "#8c564b",  # chestnut brown
            "#e377c2",  # raspberry yogurt pink
            "#7f7f7f",  # middle gray
            "#bcbd22",  # curry yellow-green
            "#17becf",
        ]  # blue-teal
        # When there are more than these # of colors needed, make up randoms
        if self.size > len(line_colors):
            line_colors.extend(
                [
                    "#%06x" % numpy.random.randint(0, 0xFFFFFF)
                    for ii in range(self.size - len(line_colors))
                ]
            )
        layout = """{{
  xaxis: {{
    title: '{xlabel}',
    domain: [{xmin},{xmax}],
}},
  yaxis: {{title: '{ylabel}'}},
  margin: {{t: 20}},
  hovermode: 'closest',
  showlegend: false,
""".format(xlabel=xlabels[0], ylabel=ylabels[0], xmin=xmin[0], xmax=xmax[0])
        hovertemplate = lambda name, xlabel, ylabel, tlabel: (
            f"""'<b>{name}</b>' + '<br><b>{xlabel}</b>: %{{x:.2f}}' + '<br><b>{ylabel}</b>: %{{y:.2f}}' + '<br><b>{tlabel}</b>: %{{customdata:.2f}}'"""
        )
        hovertemplate_current = lambda name, xlabel, ylabel, tlabel: (
            f"""'<b>{name} (Current location)</b>' + '<br><b>{xlabel}</b>: %{{x:.2f}}' + '<br><b>{ylabel}</b>: %{{y:.2f}}' + '<br><b>{tlabel}</b>: %{{customdata:.2f}}'"""
        )
        for ii in range(1, nplots):
            layout += """  xaxis{idx}: {{
    title: '{xlabel}',
    anchor: 'y{idx}',
    domain: [{xmin},{xmax}],
}},
  yaxis{idx}: {{
    title: '{ylabel}',
    anchor: 'x{idx}',
}},
""".format(
                idx=ii + 1,
                xlabel=xlabels[ii],
                ylabel=ylabels[ii],
                xmin=xmin[ii],
                xmax=xmax[ii],
            )
        layout += """}"""
        # First plot
        setup_trace1 = """
    let trace1= {{
      x: data.x1_0.slice(0,numPerFrame),
      y: data.y1_0.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate},
      name: '',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 0.8,
        color: '{line_color}',
       }},
      type: "scattergl",
    }};

    let trace2= {{
      x: data.x1_0.slice(0,numPerFrame),
      y: data.y1_0.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate_current},
      name: '',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 3.,
        color: '{line_color}',
        }},
      type: "scattergl",
    }};
""".format(
            line_color=line_colors[0],
            hovertemplate=hovertemplate(names[0], xlabels[0], ylabels[0], tlabel),
            hovertemplate_current=hovertemplate_current(
                names[0], xlabels[0], ylabels[0], tlabel
            ),
        )
        traces_cumul = """trace1,trace2"""
        for ii in range(1, self.size):
            setup_trace1 += """
    let trace{trace_num_1}= {{
      x: data.x1_{trace_indx}.slice(0,numPerFrame),
      y: data.y1_{trace_indx}.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate},
      name: '',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 0.8,
        color: '{line_color}',
       }},
      type: "scattergl",
    }};

    let trace{trace_num_2}= {{
      x: data.x1_{trace_indx}.slice(0,numPerFrame),
      y: data.y1_{trace_indx}.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate_current},
      name: '',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 3.,
        color: '{line_color}',
        }},
      type: "scattergl",
    }};
""".format(
                trace_indx=str(ii),
                trace_num_1=str(2 * ii + 1),
                trace_num_2=str(2 * ii + 2),
                line_color=line_colors[ii],
                hovertemplate=hovertemplate(names[ii], xlabels[0], ylabels[0], tlabel),
                hovertemplate_current=hovertemplate_current(
                    names[ii], xlabels[0], ylabels[0], tlabel
                ),
            )
            traces_cumul += f""",trace{str(2 * ii + 1)},trace{str(2 * ii + 2)}"""
        x_data_list = """"""
        y_data_list = """"""
        t_data_list = """"""
        trace_num_10_list = """"""
        trace_num_20_list = """"""
        for jj in range(len(d1s)):
            for ii in range(0, self.size):
                x_data_list += """data.x{jj}_{trace_indx}.slice(trace_slice_begin,trace_slice_end), """.format(
                    jj=jj + 1, trace_indx=str(ii)
                )
                y_data_list += """data.y{jj}_{trace_indx}.slice(trace_slice_begin,trace_slice_end), """.format(
                    jj=jj + 1, trace_indx=str(ii)
                )
                t_data_list += (
                    """data.time.slice(trace_slice_begin,trace_slice_end), """
                )
                trace_num_10_list += f"""{str(2 * jj * self.size + 2 * ii + 1 - 1)}, """
                trace_num_20_list += f"""{str(2 * jj * self.size + 2 * ii + 2 - 1)}, """
        # Additional traces for additional plots
        if len(d1s) > 1:
            setup_trace2 = """
    let trace{trace_num_1}= {{
      x: data.x2_0.slice(0,numPerFrame),
      y: data.y2_0.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate},
      name: '',
      xaxis: 'x2',
      yaxis: 'y2',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 0.8,
        color: '{line_color}',
      }},
      type: "scattergl",
    }};

    let trace{trace_num_2}= {{
      x: data.x2_0.slice(0,numPerFrame),
      y: data.y2_0.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate_current},
      name: '',
      xaxis: 'x2',
      yaxis: 'y2',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 3.,
        color: '{line_color}',
      }},
      type: "scattergl",
    }};
""".format(
                line_color=line_colors[0],
                trace_num_1=str(2 * self.size + 1),
                trace_num_2=str(2 * self.size + 2),
                hovertemplate=hovertemplate(names[0], xlabels[1], ylabels[1], tlabel),
                hovertemplate_current=hovertemplate_current(
                    names[0], xlabels[1], ylabels[1], tlabel
                ),
            )
            traces_cumul += (
                f""",trace{str(2 * self.size + 1)},trace{str(2 * self.size + 2)}"""
            )
            for ii in range(1, self.size):
                setup_trace2 += """
    let trace{trace_num_1}= {{
      x: data.x2_{trace_indx}.slice(0,numPerFrame),
      y: data.y2_{trace_indx}.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate},
      name: '',
      xaxis: 'x2',
      yaxis: 'y2',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 0.8,
        color: '{line_color}',
      }},
      type: "scattergl",
    }};

    let trace{trace_num_2}= {{
      x: data.x2_{trace_indx}.slice(0,numPerFrame),
      y: data.y2_{trace_indx}.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate_current},
      name: '',
      xaxis: 'x2',
      yaxis: 'y2',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 3.,
        color: '{line_color}',
      }},
      type: "scattergl",
    }};
""".format(
                    line_color=line_colors[ii],
                    trace_indx=str(ii),
                    trace_num_1=str(2 * self.size + 2 * ii + 1),
                    trace_num_2=str(2 * self.size + 2 * ii + 2),
                    hovertemplate=hovertemplate(
                        names[ii], xlabels[1], ylabels[1], tlabel
                    ),
                    hovertemplate_current=hovertemplate_current(
                        names[ii], xlabels[1], ylabels[1], tlabel
                    ),
                )
                traces_cumul += f""",trace{str(2 * self.size + 2 * ii + 1)},trace{str(2 * self.size + 2 * ii + 2)}"""
        else:  # else for "if there is a 2nd panel"
            setup_trace2 = """
    let traces= [{traces_cumul}];
""".format(traces_cumul=traces_cumul)
        if len(d1s) > 2:
            setup_trace3 = """
    let trace{trace_num_1}= {{
      x: data.x3_0.slice(0,numPerFrame),
      y: data.y3_0.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate},
      name: '',
      xaxis: 'x3',
      yaxis: 'y3',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 0.8,
        color: '{line_color}',
      }},
      type: "scattergl",
    }};

    let trace{trace_num_2}= {{
      x: data.x3_0.slice(0,numPerFrame),
      y: data.y3_0.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate_current},
      name: '',
      xaxis: 'x3',
      yaxis: 'y3',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 3.,
        color: '{line_color}',
      }},
      type: "scattergl",
    }};
""".format(
                line_color=line_colors[0],
                trace_num_1=str(4 * self.size + 1),
                trace_num_2=str(4 * self.size + 2),
                hovertemplate=hovertemplate(names[0], xlabels[2], ylabels[2], tlabel),
                hovertemplate_current=hovertemplate_current(
                    names[0], xlabels[2], ylabels[2], tlabel
                ),
            )
            traces_cumul += (
                f""",trace{str(4 * self.size + 1)},trace{str(4 * self.size + 2)}"""
            )
            for ii in range(1, self.size):
                setup_trace3 += """
    let trace{trace_num_1}= {{
      x: data.x3_{trace_indx}.slice(0,numPerFrame),
      y: data.y3_{trace_indx}.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate},
      name: '',
      xaxis: 'x3',
      yaxis: 'y3',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 0.8,
        color: '{line_color}',
      }},
      type: "scattergl",
    }};

    let trace{trace_num_2}= {{
      x: data.x3_{trace_indx}.slice(0,numPerFrame),
      y: data.y3_{trace_indx}.slice(0,numPerFrame),
      customdata: data.time,
      hovertemplate: {hovertemplate_current},
      name: '',
      xaxis: 'x3',
      yaxis: 'y3',
      mode: 'lines',
      line: {{
        shape: 'spline',
        width: 3.,
        color: '{line_color}',
      }},
      type: "scattergl",
    }};
""".format(
                    line_color=line_colors[ii],
                    trace_indx=str(ii),
                    trace_num_1=str(4 * self.size + 2 * ii + 1),
                    trace_num_2=str(4 * self.size + 2 * ii + 2),
                    trace_num_10=str(4 * self.size + 2 * ii + 1 - 1),
                    trace_num_20=str(4 * self.size + 2 * ii + 2 - 1),
                    hovertemplate=hovertemplate(
                        names[ii], xlabels[2], ylabels[2], tlabel
                    ),
                    hovertemplate_current=hovertemplate_current(
                        names[ii], xlabels[2], ylabels[0], tlabel
                    ),
                )
                traces_cumul += f""",trace{str(4 * self.size + 2 * ii + 1)},trace{str(4 * self.size + 2 * ii + 2)}"""
            setup_trace3 += """
            let traces= [{traces_cumul}];
            """.format(traces_cumul=traces_cumul)
        elif len(d1s) > 1:  # elif for "if there is a 3rd panel
            setup_trace3 = """
    let traces= [{traces_cumul}];
""".format(traces_cumul=traces_cumul)
        else:  # else for "if there is a 3rd or 2nd panel" (don't think we can get here!)
            setup_trace3 = ""
        return HTML(
            """
<script>
if (!document.getElementById("galpy-orbit-animations-style")) {{
    const style = document.createElement("style");
    style.id = "galpy-orbit-animations-style";
    style.textContent = `
        .galpybutton {{
            background-color:#ffffff;
            -moz-border-radius:16px;
            -webkit-border-radius:16px;
            border-radius:16px;
            border:1px solid #1f77b4;
            display:inline-block;
            cursor:pointer;
            color:#1f77b4;
            font-family:Courier;
            font-size:17px;
            padding:8px 10px;
            text-decoration:none;
            text-shadow:0px 1px 0px #2f6627;
        }}
        .galpybutton:hover {{
            background-color:#ffffff;
        }}
        .galpybutton:active {{
            position:relative;
            top:1px;
        }}
        .galpybutton:focus{{
            outline:0;
        }}
    `;
    document.head.appendChild(style);
}}
</script>

<div id='galpy-{divid}' style='width:{width}px;height:{height}px;'></div>
<div class="controlbutton" id="galpy-{divid}-play" style="margin-left:{button_margin_left}px;display: inline-block;">
<button class="galpybutton" id="galpy-{divid}-playpause" style='width: 108px !important'>Play</button></div>
<div class="controlbutton" id="galpy-{divid}-timestwo" style="margin-left:10px;display: inline-block;">
<button class="galpybutton">Speed<font face="Arial">&thinsp;</font>x<font face="Arial">&thinsp;</font>2</button></div>
<div class="controlbutton" id="galpy-{divid}-timeshalf" style="margin-left:10px;display: inline-block;">
<button class="galpybutton">Speed<font face="Arial">&thinsp;</font>/<font face="Arial">&thinsp;</font>2</button></div>
<div class="controlbutton" id="galpy-{divid}-replay" style="margin-left:10px;display: inline-block;">
<button class="galpybutton">Replay</button></div>

<script>
function galpy_{divid}_animation () {{
require.config({{
  paths: {{
    jquery: 'https://ajax.googleapis.com/ajax/libs/jquery/3.6.1/jquery.min',
    Plotly: 'https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.16.4/plotly.min',
  }}
}});
require(['jquery','Plotly'], function ($,Plotly) {{
{json_code}
  let layout = {layout};
  let numPerFrame= 5;
  let cnt= 1;
  let interval;
  let trace_slice_len;
  let trace_slice_begin;
  let trace_slice_end;

  setup_trace();

  $('.controlbutton button').click(function() {{
    let button_type= this.parentNode.id;
    if ( button_type === 'galpy-{divid}-play' ) {{
      clearInterval(interval);
      interval= animate_trace();
      document.querySelector('#galpy-{divid}-playpause').textContent = 'Pause';
      document.getElementById('galpy-{divid}-play').id = 'galpy-{divid}-pause';
    }}
    else if ( button_type === 'galpy-{divid}-pause' ) {{
        clearInterval(interval);
        document.querySelector('#galpy-{divid}-playpause').textContent = 'Resume';
        document.getElementById('galpy-{divid}-pause').id = 'galpy-{divid}-play';
        }}
    else if ( button_type === 'galpy-{divid}-timestwo' ) {{
      cnt/= 2;
      numPerFrame*= 2;
    }}
    else if ( button_type === 'galpy-{divid}-timeshalf' ) {{
      cnt*= 2;
      numPerFrame/= 2;
    }}
    else if ( button_type === 'galpy-{divid}-replay' ) {{
      $("#galpy-{divid}-playpause").removeAttr('disabled');
      document.querySelector('#galpy-{divid}-playpause').textContent = 'Pause';
      try {{ // doesn't exist if replay with pressing pause
      document.getElementById('galpy-{divid}-play').id = 'galpy-{divid}-pause';
      }}
      catch (err) {{
      }}
      cnt= 1;
      try {{ // doesn't exist if animation has already ended
        Plotly.deleteTraces('galpy-{divid}',[{trace_num_20_list}]);
      }}
      catch (err) {{
      }}
        Plotly.deleteTraces('galpy-{divid}', {trace_num_list});
      clearInterval(interval);
      setup_trace();
      interval= animate_trace();
    }}
  }});

  function setup_trace() {{
    {setup_trace1}

    {setup_trace2}

    {setup_trace3}

    Plotly.newPlot('galpy-{divid}',traces,layout,{config});
  }}

  function animate_trace() {{
    return setInterval(function() {{
      // Make sure narrow and thick trace end in the same
      // and the highlighted length has constant length
      trace_slice_len= Math.floor(numPerFrame);
      if ( trace_slice_len < 1) trace_slice_len= 1;
      trace_slice_begin= Math.floor(cnt*numPerFrame);
      trace_slice_end= Math.floor(Math.min(cnt*numPerFrame+trace_slice_len,data.x1_0.length-1));
      traces = {{x: [{x_data_list}], y: [{y_data_list}], customdata:[{t_data_list}]}};
      Plotly.extendTraces('galpy-{divid}', traces, [{trace_num_10_list}]);
      trace_slice_begin-= trace_slice_len;
      traces = {{x: [{x_data_list}], y: [{y_data_list}], customdata:[{t_data_list}]}};
      Plotly.restyle('galpy-{divid}', traces, [{trace_num_20_list}]);
      cnt+= 1;
      // need to clearInterval here otherwise the pan/zoom/rotate is bugged somehow at the end of play
      if (cnt*numPerFrame+trace_slice_len>data.x1_0.length) {{
          document.getElementById("galpy-{divid}-playpause").disabled = "disabled";
          document.querySelector('#galpy-{divid}-playpause').textContent = 'Finished!';
          // making sure the whole orbits is plotted when finished
          trace_slice_begin = trace_slice_end;
          trace_slice_end = -1;
          traces = {{x: [{x_data_list}], y: [{y_data_list}], customdata:[{t_data_list}]}};
          Plotly.extendTraces('galpy-{divid}', traces, [{trace_num_10_list}]);
          // make sure trace heads are gone when finished playing, sometimes they will stay around
          Plotly.deleteTraces('galpy-{divid}', [{trace_num_20_list}]);
          clearInterval(interval);
      }};
        }}, 30);
    }}
{close_json_code}}});
}}
if ( typeof window.require == 'undefined' ) {{
  var require_script = document.createElement('script');
  require_script.src = 'https://cdnjs.cloudflare.com/ajax/libs/require.js/2.3.6/require.min.js';
  require_script.addEventListener('load', () => {{
    galpy_{divid}_animation();
  }});
  document.body.appendChild(require_script);
}} else {{
  galpy_{divid}_animation();
}}
</script>""".format(
                json_code=json_code,
                close_json_code=close_json_code,
                divid=self.divid,
                width=width,
                height=height,
                button_margin_left=button_margin_left,
                config=config,
                layout=layout,
                x_data_list=x_data_list,
                y_data_list=y_data_list,
                t_data_list=t_data_list,
                trace_num_10_list=trace_num_10_list,
                trace_num_20_list=trace_num_20_list,
                setup_trace1=setup_trace1,
                setup_trace2=setup_trace2,
                setup_trace3=setup_trace3,
                trace_num_list=[*range(self.size * len(d1s))],
            )
        )

    def animate3d(self, mw_plane_bg=False, **kwargs):  # pragma: no cover
        """
        Animate a previously calculated orbit in 3D (with reasonable defaults).

        Parameters
        ----------
        d1 : str
            First dimension to plot ('x', 'y', 'R', 'vR', 'vT', 'z', 'vz', ...), can only be a single entry.
        d2 : str
            Second dimension to plot. Same format as d1.
        d3 : str
            Third dimension to plot. Same format as d1.
        width : int, optional
            Width of output div in px, by default 800.
        height : int, optional
            Height of output div in px, by default 600.
        mw_plane_bg : bool, optional
            Whether to add a Milky Way plane when plotting x, y, z, by default False.
        xlabel : str or list, optional
            Label for the first dimension; should only have to be specified when using a function as d1.
        ylabel : str or list, optional
            Label for the second dimension; should only have to be specified when using a function as d2.
        zlabel : str or list, optional
            Label for the third dimension; should only have to be specified when using a function as d3.
        json_filename : str, optional
            If set, save the data necessary for the figure in this filename (e.g.,  json_filename= 'orbit_data/orbit.json'); this path is also used in the output HTML, so needs to be accessible, by default None.
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert, Default is the object-wide default.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert, by default None. Default is the object-wide default.
        use_physical : bool, optional
            Use to override object-wide default for using a physical scale for output.

        Returns
        -------
        IPython.display.HTML
            Object with code to animate the orbit; can be directly shown in jupyter notebook or embedded in HTML pages; get a text version of the HTML using the _repr_html_() function.

        Notes
        -----
        - 2022-12-09 - Written - Henry Leung (UofT)

        """
        try:
            from IPython.display import HTML
        except ImportError:
            raise ImportError("Orbit.animate requires ipython/jupyter to be installed")
        if (kwargs.get("use_physical", False) and kwargs.get("ro", self._roSet)) or (
            not "use_physical" in kwargs and kwargs.get("ro", self._roSet)
        ):
            labeldict = {
                "t": "t (Gyr)",
                "R": "R (kpc)",
                "vR": "v_R (km/s)",
                "vT": "v_T (km/s)",
                "z": "z (kpc)",
                "vz": "v_z (km/s)",
                "phi": "azimuthal angle",
                "r": "r (kpc)",
                "x": "x (kpc)",
                "y": "y (kpc)",
                "vx": "v_x (km/s)",
                "vy": "v_y (km/s)",
                "E": "E (km^2/s^2)",
                "Ez": "E_z (km^2/s^2)",
                "ER": "E_R (km^2/s^2)",
                "Enorm": "E(t)/E(0.)",
                "Eznorm": "E_z(t)/E_z(0.)",
                "ERnorm": "E_R(t)/E_R(0.)",
                "Jacobi": "E-Omega_p L (km^2/s^2)",
                "Jacobinorm": "(E-Omega_p L)(t)/(E-Omega_p L)(0)",
            }
        else:
            labeldict = {
                "t": "t",
                "R": "R",
                "vR": "v_R",
                "vT": "v_T",
                "z": "z",
                "vz": "v_z",
                "phi": r"azimuthal angle",
                "r": "r",
                "x": "x",
                "y": "y",
                "vx": "v_x",
                "vy": "v_y",
                "E": "E",
                "Enorm": "E(t)/E(0.)",
                "Ez": "E_z",
                "Eznorm": "E_z(t)/E_z(0.)",
                "ER": r"E_R",
                "ERnorm": r"E_R(t)/E_R(0.)",
                "Jacobi": r"E-Omega_p L",
                "Jacobinorm": r"(E-Omega_p L)(t)/(E-Omega_p L)(0)",
            }
        labeldict.update(
            {
                "ra": "RA (deg)",
                "dec": "Dec (deg)",
                "ll": "Galactic lon (deg)",
                "bb": "Galactic lat (deg)",
                "dist": "distance (kpc)",
                "pmra": "pmRA (mas/yr)",
                "pmdec": "pmDec (mas/yr)",
                "pmll": "pmGlon (mas/yr)",
                "pmbb": "pmGlat (mas/yr)",
                "vlos": "line-of-sight vel (km/s)",
                "helioX": "X (kpc)",
                "helioY": "Y (kpc)",
                "helioZ": "Z (kpc)",
                "U": "U (km/s)",
                "V": "V (km/s)",
                "W": "W (km/s)",
            }
        )
        # Cannot be using Quantity output
        kwargs["quantity"] = False
        # Defaults
        if not "d1" in kwargs and not "d2" in kwargs and not "d3" in kwargs:
            if self.phasedim() == 3:
                d1 = "R"
                d2 = "vR"
                d3 = "vT"
            elif self.phasedim() == 4:
                d1 = "x"
                d2 = "y"
                d3 = "vR"
            elif self.phasedim() == 2:
                raise AttributeError("Cannot do 3D animation with 1D orbits")
            elif self.phasedim() == 5:
                d1 = "R"
                d2 = "vR"
                d3 = "z"
            elif self.phasedim() == 6:
                d1 = "x"
                d2 = "y"
                d3 = "z"
        elif not "d1" in kwargs:
            d2 = kwargs.pop("d2")
            d1 = "t"
        elif not "d2" in kwargs:
            d1 = kwargs.pop("d1")
            d2 = "t"
        else:
            d1 = kwargs.pop("d1")
            d2 = kwargs.pop("d2")
            d3 = kwargs.pop("d3")
        xs = []
        ys = []
        zs = []
        xlabels = []
        ylabels = []
        zlabels = []
        tlabel = labeldict.get("t")
        if hasattr(self, "name"):  # name for display
            names = (
                self.name
                if isinstance(self.name, list) or isinstance(self.name, numpy.ndarray)
                else [self.name]
            )
        else:
            names = [f"Object {i}" for i in range(self.size)]
        if isinstance(d1, str) or callable(d1):
            d1s = [d1]
            d2s = [d2]
            d3s = [d3]
        else:
            d1s = d1
            d2s = d2
            d3s = d3
        if len(d1s) > 1:
            raise ValueError("Orbit.animate3d only works for one subplot")
        all_xlabel = kwargs.get("xlabel", [None for d in d1])
        all_ylabel = kwargs.get("ylabel", [None for d in d2])
        all_zlabel = kwargs.get("zlabel", [None for d in d3])
        for d1, d2, d3, xlabel, ylabel, zlabel in zip(
            d1s, d2s, d3s, all_xlabel, all_ylabel, all_zlabel
        ):
            # Get x and y for each subplot
            kwargs["dontreshape"] = True
            x = self._parse_plot_quantity(d1, **kwargs)
            y = self._parse_plot_quantity(d2, **kwargs)
            z = self._parse_plot_quantity(d3, **kwargs)
            kwargs.pop("dontreshape")
            xs.append(x)
            ys.append(y)
            zs.append(z)
            if xlabel is None:
                xlabels.append(labeldict.get(d1, r"\mathrm{No\ xlabel\ specified}"))
            else:
                xlabels.append(xlabel)
            if ylabel is None:
                ylabels.append(labeldict.get(d2, r"\mathrm{No\ ylabel\ specified}"))
            else:
                ylabels.append(ylabel)
            if zlabel is None:
                zlabels.append(labeldict.get(d3, r"\mathrm{No\ ylabel\ specified}"))
            else:
                zlabels.append(zlabel)
        kwargs.pop("ro", None)
        kwargs.pop("vo", None)
        kwargs.pop("obs", None)
        kwargs.pop("use_physical", None)
        kwargs.pop("pot", None)
        kwargs.pop("OmegaP", None)
        kwargs.pop("quantity", None)
        width = kwargs.pop("width", 800)
        height = kwargs.pop("height", 600)
        # Dump data to HTML
        nplots = len(xs)
        jsonDict = {}
        for ii in range(nplots):
            for jj in range(self.size):
                jsonDict["x%i_%i" % (ii + 1, jj)] = xs[ii][jj].tolist()
                jsonDict["y%i_%i" % (ii + 1, jj)] = ys[ii][jj].tolist()
                jsonDict["z%i_%i" % (ii + 1, jj)] = zs[ii][jj].tolist()
        jsonDict["time"] = self._parse_plot_quantity("t", **kwargs)[0].tolist()
        json_filename = kwargs.pop("json_filename", None)
        if json_filename is None:
            jd = json.dumps(jsonDict)
            json_code = f"""  let data= JSON.parse('{jd}');"""
            close_json_code = ""
        else:
            with open(json_filename, "w") as jfile:
                json.dump(jsonDict, jfile)
            json_code = f"""Plotly.d3.json('{json_filename}',function(data){{"""
            close_json_code = "});"
        self.divid3d = "".join(choice(ascii_lowercase) for i in range(24))
        button_width = 419.51 + 4.0 * 10.0
        button_margin_left = int(numpy.round((width - button_width) / 2.0))
        if button_margin_left < 0:
            button_margin_left = 0
        # Layout for multiple plots
        if len(d1s) == 1:
            xmin = [0, 0, 0]
            xmax = [1, 1, 1]
        elif len(d1s) == 2:
            xmin = [0, 0.55, 0]
            xmax = [0.45, 1, 1]
        elif len(d1s) == 3:
            xmin = [0, 0.365, 0.73]
            xmax = [0.27, 0.635, 1]
        # Colors
        line_colors = [
            "#1f77b4",  # muted blue
            "#ff7f0e",  # safety orange
            "#2ca02c",  # cooked asparagus green
            "#d62728",  # brick red
            "#9467bd",  # muted purple
            "#8c564b",  # chestnut brown
            "#e377c2",  # raspberry yogurt pink
            "#7f7f7f",  # middle gray
            "#bcbd22",  # curry yellow-green
            "#17becf",
        ]  # blue-teal
        # When there are more than these # of colors needed, make up randoms
        if self.size > len(line_colors):
            line_colors.extend(
                [
                    "#%06x" % numpy.random.randint(0, 0xFFFFFF)
                    for ii in range(self.size - len(line_colors))
                ]
            )
        hovertemplate = lambda name, xlabel, ylabel, zlabel, tlabel: (
            f"""'<b>{name}</b>' + '<br><b>{xlabel}</b>: %{{x:.2f}}' + '<br><b>{ylabel}</b>: %{{y:.2f}}' + '<br><b>{zlabel}</b>: %{{z:.2f}}' + '<br><b>{tlabel}</b>: %{{customdata:.2f}}'"""
        )
        hovertemplate_current = lambda name, xlabel, ylabel, zlabel, tlabel: (
            f"""'<b>{name} (Current location)</b>' + '<br><b>{xlabel}</b>: %{{x:.2f}}' + '<br><b>{ylabel}</b>: %{{y:.2f}}' + '<br><b>{zlabel}</b>: %{{z:.2f}}' + '<br><b>{tlabel}</b>: %{{customdata:.2f}}'"""
        )
        layout = """{{
            scene:{{
                // force the scene always look like a cube
                aspectmode: 'cube',
                xaxis: {{
                    title: '{xlabel}',
                    domain: [{xmin},{xmax}],
                        }},
                yaxis: {{title: '{ylabel}'}},
                zaxis: {{title: '{zlabel}'}},}},
                margin: {{t: 20}},
                hovermode: 'closest',
                showlegend: false,
                """.format(
            xlabel=xlabels[0],
            ylabel=ylabels[0],
            zlabel=zlabels[0],
            xmin=xmin[0],
            xmax=xmax[0],
        )
        layout += """}"""
        # First plot
        setup_trace1 = """
    let trace1= {{
        x: data.x1_0.slice(0,numPerFrame),
        y: data.y1_0.slice(0,numPerFrame),
        z: data.z1_0.slice(0,numPerFrame),
        customdata: data.time,
        hovertemplate: {hovertemplate},
        mode: 'lines',
        name: '',
        line: {{
        shape: 'spline',
        width: 3.,
        color: '{line_color}',
        }},
        type: "scatter3d",
    }};

    let trace2= {{
        x: data.x1_0.slice(0,numPerFrame),
        y: data.y1_0.slice(0,numPerFrame),
        z: data.z1_0.slice(0,numPerFrame),
        customdata: data.time,
        hovertemplate: {hovertemplate_current},
        mode: 'lines',
        name: '',
        line: {{
        shape: 'spline',
        width: 8.,
        color: '{line_color}',
        }},
        type: "scatter3d",
    }};
    """.format(
            line_color=line_colors[0],
            hovertemplate=hovertemplate(
                names[0], xlabels[0], ylabels[0], zlabels[0], tlabel
            ),
            hovertemplate_current=hovertemplate_current(
                names[0], xlabels[0], ylabels[0], zlabels[0], tlabel
            ),
        )
        traces_cumul = """trace1,trace2"""
        # milkyway plane surface
        # kpc or internal unit, because we need to scale the img correctly
        is_kpc = (
            True
            if "kpc" in labeldict.get(d1, r"\mathrm{No\ xlabel\ specified}")
            else False
        )
        mw_bg_surface_scale = 20.775
        if not is_kpc:
            mw_bg_surface_scale /= self._ro
        mw_bg_surface = f"""let mw_bg = {{
            x: {json.dumps((numpy.linspace(-1, 1, 50) * mw_bg_surface_scale).tolist())},
            y: {json.dumps((numpy.linspace(-1, 1, 50) * mw_bg_surface_scale).tolist())},
            z: {json.dumps((numpy.zeros((50, 50))).tolist())},
            colorscale: [[0.0,"rgba(0, 0, 0, 1)"],[0.09090909090909091,"rgba(16, 16, 16, 1)"],[0.18181818181818182,"rgba(38, 38, 38, 0.9)"],[0.2727272727272727,"rgba(59, 59, 59, 0.8)"],[0.36363636363636365,"rgba(81, 80, 80, 0.7)"],[0.45454545454545453,"rgba(102, 101, 101, 0.6)"],[0.5454545454545454,"rgba(124, 123, 122, 0.5)"],[0.6363636363636364,"rgba(146, 146, 145, 0.4)"],[0.7272727272727273,"rgba(171, 171, 170, 0.3)"],[0.8181818181818182,"rgba(197, 197, 195, 0.2)"],[0.9090909090909091,"rgba(224, 224, 223, 0.1)"],[1.0,"rgba(254, 254, 253, 0.05)"]],
            surfacecolor: [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 253, 252, 254, 252, 251, 251, 249, 249, 253, 254, 253, 251, 251, 249, 250, 253, 255, 254, 254, 255, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 253, 252, 251, 247, 242, 238, 236, 235, 228, 230, 229, 224, 225, 228, 227, 236, 239, 233, 227, 239, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 253, 251, 247, 243, 239, 233, 230, 229, 225, 228, 227, 229, 230, 220, 218, 223, 225, 235, 239, 231, 223, 214, 233, 248, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 252, 250, 247, 241, 236, 232, 231, 235, 235, 229, 229, 229, 228, 228, 232, 233, 233, 233, 236, 236, 238, 236, 220, 202, 227, 248, 250, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 251, 248, 245, 241, 238, 236, 236, 237, 232, 227, 221, 217, 217, 215, 217, 222, 225, 227, 230, 232, 235, 235, 236, 216, 212, 235, 245, 248, 251, 252, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 254, 253, 250, 247, 245, 241, 240, 238, 235, 231, 231, 226, 220, 217, 213, 210, 209, 208, 212, 215, 218, 222, 226, 230, 232, 233, 220, 207, 233, 247, 246, 249, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 253, 252, 249, 246, 243, 239, 236, 233, 229, 227, 225, 223, 222, 218, 216, 216, 211, 205, 203, 205, 202, 206, 215, 221, 223, 228, 228, 211, 219, 241, 244, 246, 248, 251, 254, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 254, 253, 251, 247, 243, 239, 234, 230, 227, 224, 222, 220, 218, 216, 214, 209, 205, 210, 208, 202, 196, 192, 193, 197, 198, 207, 218, 224, 225, 209, 223, 240, 244, 245, 248, 252, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 254, 255, 255, 254, 253, 249, 244, 239, 234, 229, 225, 222, 219, 216, 212, 212, 210, 209, 208, 200, 200, 205, 201, 194, 189, 186, 183, 178, 173, 189, 208, 222, 214, 215, 235, 239, 243, 246, 249, 253, 254, 255, 254, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 254, 251, 246, 241, 234, 227, 224, 221, 217, 216, 212, 209, 206, 203, 199, 196, 201, 200, 199, 197, 196, 192, 185, 181, 176, 168, 160, 175, 203, 221, 226, 228, 230, 236, 244, 247, 252, 253, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 252, 248, 244, 237, 230, 225, 220, 217, 212, 203, 197, 189, 181, 180, 173, 162, 169, 178, 175, 189, 197, 194, 195, 189, 177, 175, 147, 136, 177, 209, 226, 226, 217, 225, 243, 245, 249, 252, 254, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 253, 249, 245, 238, 231, 226, 219, 215, 211, 200, 178, 180, 177, 175, 178, 172, 161, 154, 159, 156, 155, 177, 186, 185, 192, 186, 173, 159, 140, 141, 189, 216, 225, 210, 212, 236, 242, 246, 252, 254, 255, 254, 255, 255],
            [255, 255, 255, 255, 255, 254, 251, 246, 241, 234, 227, 222, 216, 211, 205, 193, 190, 192, 191, 188, 183, 179, 181, 180, 176, 177, 159, 149, 168, 162, 178, 193, 183, 167, 152, 123, 142, 198, 221, 219, 210, 226, 242, 244, 249, 253, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 253, 248, 242, 236, 229, 223, 218, 209, 194, 189, 197, 191, 182, 172, 161, 151, 142, 142, 144, 148, 169, 180, 169, 173, 170, 153, 171, 186, 178, 166, 140, 100, 152, 211, 224, 206, 211, 239, 244, 247, 252, 255, 254, 255, 255],
            [255, 255, 255, 255, 254, 251, 245, 238, 233, 225, 218, 200, 186, 189, 191, 187, 170, 152, 132, 122, 120, 113, 105, 98, 89, 103, 125, 154, 171, 176, 158, 137, 173, 185, 168, 154, 127, 138, 188, 219, 207, 205, 235, 240, 245, 250, 254, 255, 255, 255],
            [255, 255, 255, 255, 253, 247, 243, 235, 227, 216, 197, 184, 192, 197, 189, 161, 134, 121, 117, 119, 129, 135, 132, 126, 119, 105, 92, 95, 124, 162, 176, 136, 151, 189, 174, 155, 149, 140, 170, 209, 213, 211, 229, 237, 243, 248, 253, 255, 255, 255],
            [255, 255, 255, 255, 251, 245, 239, 231, 221, 205, 193, 198, 200, 191, 158, 104, 100, 124, 134, 145, 160, 160, 162, 166, 165, 154, 134, 102, 90, 105, 151, 156, 155, 180, 177, 165, 148, 124, 153, 199, 208, 205, 226, 235, 241, 248, 252, 255, 255, 255],
            [255, 255, 255, 254, 248, 243, 235, 227, 214, 201, 202, 205, 197, 165, 112, 103, 127, 151, 159, 169, 161, 153, 161, 147, 161, 171, 172, 151, 120, 73, 110, 158, 160, 170, 177, 169, 153, 115, 137, 190, 199, 204, 223, 232, 239, 245, 251, 254, 255, 255],
            [255, 255, 255, 253, 247, 241, 233, 222, 207, 203, 206, 201, 177, 135, 116, 145, 161, 162, 156, 143, 139, 132, 152, 174, 173, 161, 162, 179, 156, 108, 90, 139, 158, 158, 175, 169, 151, 134, 143, 176, 199, 204, 219, 230, 237, 243, 250, 254, 255, 255],
            [255, 255, 255, 251, 246, 238, 231, 216, 206, 208, 206, 186, 125, 120, 154, 163, 167, 163, 139, 129, 124, 78, 92, 167, 177, 179, 151, 171, 176, 139, 92, 116, 147, 145, 175, 166, 144, 138, 140, 171, 196, 200, 216, 228, 234, 242, 249, 254, 255, 255],
            [255, 255, 255, 250, 244, 235, 228, 214, 209, 209, 200, 150, 112, 133, 161, 170, 170, 148, 144, 142, 60, 25, 68, 124, 147, 172, 182, 162, 171, 165, 116, 109, 135, 138, 172, 166, 143, 117, 130, 173, 195, 204, 216, 228, 234, 241, 247, 252, 255, 255],
            [255, 255, 255, 249, 242, 233, 224, 213, 208, 208, 179, 126, 131, 156, 162, 175, 154, 125, 148, 94, 67, 59, 38, 76, 119, 128, 154, 173, 161, 172, 117, 91, 133, 130, 164, 158, 141, 118, 126, 168, 196, 210, 216, 227, 234, 240, 246, 252, 255, 255],
            [255, 255, 255, 249, 242, 233, 220, 211, 211, 205, 158, 131, 151, 164, 173, 173, 133, 132, 133, 81, 129, 115, 39, 15, 31, 64, 106, 165, 170, 163, 115, 79, 132, 142, 163, 148, 146, 120, 127, 174, 191, 210, 220, 226, 232, 241, 246, 252, 255, 255],
            [255, 254, 253, 248, 242, 232, 215, 208, 215, 191, 140, 134, 154, 168, 177, 165, 130, 144, 91, 93, 162, 153, 89, 17, 0, 8, 54, 127, 170, 156, 122, 99, 131, 158, 147, 144, 142, 123, 145, 174, 194, 208, 219, 226, 232, 240, 246, 252, 255, 255],
            [255, 255, 253, 247, 242, 231, 214, 211, 215, 182, 131, 139, 157, 170, 175, 156, 129, 144, 99, 115, 170, 175, 127, 59, 4, 0, 21, 83, 145, 156, 121, 117, 125, 149, 140, 137, 142, 131, 150, 178, 198, 209, 217, 227, 233, 240, 246, 252, 255, 255],
            [255, 255, 253, 248, 242, 231, 216, 214, 213, 184, 136, 137, 161, 171, 177, 158, 142, 139, 97, 136, 165, 175, 155, 120, 70, 27, 12, 40, 113, 145, 100, 111, 126, 138, 146, 153, 119, 118, 156, 187, 196, 208, 219, 226, 232, 241, 248, 252, 255, 255],
            [255, 255, 253, 249, 241, 231, 219, 216, 211, 183, 140, 137, 168, 171, 176, 160, 145, 145, 88, 119, 162, 173, 183, 149, 136, 113, 67, 40, 81, 95, 79, 113, 131, 140, 154, 141, 102, 123, 167, 192, 192, 201, 220, 227, 235, 241, 247, 253, 255, 255],
            [255, 254, 253, 249, 242, 231, 221, 220, 215, 181, 133, 140, 164, 173, 176, 155, 149, 156, 92, 97, 160, 166, 184, 184, 164, 148, 126, 67, 33, 49, 106, 137, 146, 162, 156, 125, 120, 154, 184, 190, 180, 199, 222, 229, 235, 242, 249, 252, 255, 255],
            [255, 255, 254, 250, 243, 232, 222, 223, 216, 190, 125, 128, 166, 176, 173, 165, 161, 160, 108, 83, 139, 164, 155, 180, 195, 183, 169, 120, 50, 86, 127, 140, 160, 155, 126, 107, 124, 167, 184, 163, 178, 215, 226, 229, 236, 243, 248, 255, 255, 255],
            [254, 255, 254, 250, 244, 234, 223, 222, 219, 193, 140, 141, 157, 175, 174, 173, 171, 165, 142, 97, 102, 148, 156, 146, 166, 179, 191, 172, 128, 107, 127, 148, 144, 131, 114, 117, 141, 168, 175, 176, 205, 221, 225, 232, 238, 245, 250, 253, 255, 255],
            [255, 255, 254, 251, 245, 237, 224, 219, 222, 199, 161, 134, 148, 169, 175, 179, 176, 168, 157, 132, 95, 104, 150, 156, 140, 145, 147, 153, 154, 144, 147, 143, 121, 91, 108, 158, 171, 174, 181, 205, 215, 221, 228, 233, 240, 245, 250, 255, 255, 255],
            [255, 255, 255, 252, 246, 239, 229, 223, 222, 210, 165, 128, 150, 165, 178, 185, 181, 170, 150, 154, 133, 87, 91, 123, 141, 151, 147, 144, 145, 139, 129, 106, 91, 113, 149, 180, 191, 186, 192, 211, 218, 224, 229, 236, 242, 248, 253, 255, 255, 255],
            [255, 255, 254, 252, 247, 241, 233, 227, 225, 217, 184, 145, 140, 159, 176, 187, 184, 180, 143, 150, 164, 134, 96, 86, 91, 97, 112, 116, 104, 90, 84, 108, 138, 170, 189, 190, 179, 169, 199, 215, 221, 226, 232, 239, 244, 250, 254, 255, 255, 255],
            [255, 255, 254, 252, 248, 243, 236, 231, 227, 221, 201, 161, 142, 159, 170, 184, 188, 186, 168, 149, 158, 164, 154, 129, 113, 94, 96, 108, 111, 105, 123, 168, 185, 187, 180, 170, 170, 188, 211, 220, 225, 229, 235, 242, 247, 252, 255, 255, 255, 255],
            [255, 254, 254, 253, 249, 245, 239, 234, 231, 226, 213, 180, 152, 158, 168, 179, 188, 188, 190, 165, 143, 145, 161, 168, 169, 170, 159, 161, 175, 179, 190, 187, 170, 163, 163, 181, 201, 214, 218, 221, 227, 232, 239, 245, 250, 254, 255, 255, 255, 255],
            [255, 255, 255, 254, 252, 249, 243, 237, 234, 230, 222, 204, 164, 135, 163, 175, 183, 189, 193, 187, 169, 169, 170, 148, 159, 177, 174, 178, 180, 185, 185, 181, 177, 179, 194, 210, 212, 216, 219, 225, 230, 236, 243, 248, 253, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 254, 252, 248, 241, 236, 234, 229, 219, 191, 151, 152, 163, 175, 182, 188, 194, 188, 183, 190, 177, 158, 165, 173, 161, 161, 173, 184, 188, 199, 207, 209, 211, 214, 220, 224, 228, 234, 241, 246, 251, 254, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 254, 252, 246, 240, 236, 234, 229, 214, 187, 144, 147, 173, 176, 180, 186, 186, 182, 187, 195, 194, 188, 188, 184, 181, 191, 198, 202, 205, 208, 212, 215, 222, 223, 229, 233, 239, 245, 249, 253, 254, 255, 255, 255, 255, 255],
            [255, 254, 255, 255, 255, 255, 254, 251, 245, 241, 237, 235, 227, 207, 173, 151, 151, 162, 177, 178, 180, 185, 187, 192, 197, 199, 198, 201, 203, 202, 205, 207, 210, 214, 216, 221, 223, 228, 233, 239, 243, 248, 252, 254, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 251, 245, 241, 239, 236, 226, 206, 184, 149, 141, 168, 176, 180, 185, 189, 190, 193, 197, 200, 205, 207, 209, 210, 211, 214, 215, 217, 221, 227, 233, 237, 242, 246, 251, 254, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 253, 250, 247, 244, 241, 236, 226, 214, 198, 177, 169, 166, 175, 186, 194, 191, 194, 196, 198, 205, 212, 215, 215, 213, 213, 214, 218, 225, 232, 238, 241, 245, 249, 253, 254, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 252, 249, 246, 242, 238, 231, 223, 215, 201, 190, 188, 184, 186, 196, 199, 201, 202, 207, 212, 214, 215, 215, 217, 218, 225, 234, 239, 242, 245, 248, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 253, 251, 248, 245, 240, 234, 228, 222, 218, 217, 211, 203, 205, 207, 206, 204, 206, 211, 216, 220, 223, 226, 228, 234, 240, 244, 246, 249, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 252, 250, 247, 244, 238, 234, 231, 227, 225, 224, 219, 217, 216, 214, 216, 221, 226, 230, 232, 235, 238, 242, 245, 248, 250, 252, 253, 254, 255, 255, 255, 255, 255, 255, 254, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 253, 252, 250, 247, 244, 241, 240, 236, 235, 232, 230, 230, 231, 232, 234, 236, 238, 239, 242, 246, 249, 250, 252, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254, 252, 253, 250, 247, 246, 245, 244, 244, 243, 243, 243, 244, 245, 247, 247, 250, 252, 253, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 253, 252, 251, 252, 250, 251, 250, 251, 252, 253, 253, 254, 254, 254, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]
        ],
            hoverinfo:"skip",
            showscale:false,
            cmax:255,
            cmin:0,
            type: 'surface',
            }};"""
        setup_trace1 += mw_bg_surface
        for ii in range(1, self.size):
            setup_trace1 += """
    let trace{trace_num_1}= {{
        x: data.x1_{trace_indx}.slice(0,numPerFrame),
        y: data.y1_{trace_indx}.slice(0,numPerFrame),
        z: data.z1_{trace_indx}.slice(0,numPerFrame),
        customdata: data.time,
        hovertemplate: {hovertemplate},
        name: '',
        mode: 'lines',
        line: {{
        shape: 'spline',
        width: 3.,
        color: '{line_color}',
        }},
        type: "scatter3d",
    }};

    let trace{trace_num_2}= {{
        x: data.x1_{trace_indx}.slice(0,numPerFrame),
        y: data.y1_{trace_indx}.slice(0,numPerFrame),
        z: data.z1_{trace_indx}.slice(0,numPerFrame),
        customdata: data.time,
        hovertemplate: {hovertemplate_current},
        name: '',
        mode: 'lines',
        line: {{
        shape: 'spline',
        width: 8.,
        color: '{line_color}',
        }},
        type: "scatter3d",
    }};
    """.format(
                trace_indx=str(ii),
                trace_num_1=str(2 * ii + 1),
                trace_num_2=str(2 * ii + 2),
                line_color=line_colors[ii],
                hovertemplate=hovertemplate(
                    names[ii], xlabels[0], ylabels[0], zlabels[0], tlabel
                ),
                hovertemplate_current=hovertemplate_current(
                    names[ii], xlabels[0], ylabels[0], zlabels[0], tlabel
                ),
            )
            traces_cumul += f""",trace{str(2 * ii + 1)},trace{str(2 * ii + 2)}"""
        x_data_list = """"""
        y_data_list = """"""
        z_data_list = """"""
        t_data_list = """"""
        trace_num_10_list = """"""
        trace_num_20_list = """"""
        if (
            mw_plane_bg and d1 == "x" and d2 == "y" and d3 == "z"
        ):  # only add when its true
            traces_cumul += """,mw_bg"""
        for jj in range(len(d1s)):
            for ii in range(0, self.size):
                x_data_list += """data.x{jj}_{trace_indx}.slice(trace_slice_begin,trace_slice_end), """.format(
                    jj=jj + 1, trace_indx=str(ii)
                )
                y_data_list += """data.y{jj}_{trace_indx}.slice(trace_slice_begin,trace_slice_end), """.format(
                    jj=jj + 1, trace_indx=str(ii)
                )
                z_data_list += """data.z{jj}_{trace_indx}.slice(trace_slice_begin,trace_slice_end), """.format(
                    jj=jj + 1, trace_indx=str(ii)
                )
                t_data_list += (
                    """data.time.slice(trace_slice_begin,trace_slice_end), """
                )
                trace_num_10_list += f"""{str(2 * jj * self.size + 2 * ii + 1 - 1)}, """
                trace_num_20_list += f"""{str(2 * jj * self.size + 2 * ii + 2 - 1)}, """
        return HTML(
            """
    <style>
    .galpybutton {{
    background-color:#ffffff;
    -moz-border-radius:16px;
    -webkit-border-radius:16px;
    border-radius:16px;
    border:1px solid #1f77b4;
    display:inline-block;
    cursor:pointer;
    color:#1f77b4;
    font-family:Courier;
    font-size:17px;
    padding:8px 10px;
    text-decoration:none;
    text-shadow:0px 1px 0px #2f6627;
    }}
    .galpybutton:hover {{
    background-color:#ffffff;
    }}
    .galpybutton:active {{
    position:relative;
    top:1px;
    }}
    .galpybutton:focus{{
    outline:0;
    }}
    </style>

    <div id='galpy-{divid3d}' style='width:{width}px;height:{height}px;'></div>
    <div class="controlbutton" id="galpy-{divid3d}-play" style="margin-left:{button_margin_left}px;display: inline-block;">
    <button class="galpybutton" id="galpy-{divid3d}-playpause" style='width: 108px !important'>Play</button></div>
    <div class="controlbutton" id="galpy-{divid3d}-timestwo" style="margin-left:10px;display: inline-block;">
    <button class="galpybutton">Speed<font face="Arial">&thinsp;</font>x<font face="Arial">&thinsp;</font>2</button></div>
    <div class="controlbutton" id="galpy-{divid3d}-timeshalf" style="margin-left:10px;display: inline-block;">
    <button class="galpybutton">Speed<font face="Arial">&thinsp;</font>/<font face="Arial">&thinsp;</font>2</button></div>
    <div class="controlbutton" id="galpy-{divid3d}-replay" style="margin-left:10px;display: inline-block;">
    <button class="galpybutton">Replay</button></div>

    <script>
    function galpy_{divid3d}_animation () {{
    require.config({{
    paths: {{
        jquery: 'https://ajax.googleapis.com/ajax/libs/jquery/3.6.1/jquery.min',
        Plotly: 'https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.16.4/plotly.min',
    }}
    }});
    require(['jquery','Plotly'], function ($,Plotly) {{
    {json_code}
    let layout = {layout};
    let numPerFrame= 5;
    let cnt= 1;
    let interval;
    let trace_slice_len;
    let trace_slice_begin;
    let trace_slice_end;

    // guess on plotly current axis limit
    let xaxis_min_guess;
    let xaxis_max_guess;
    let yaxis_min_guess;
    let yaxis_max_guess;
    let zaxis_min_guess;
    let zaxis_max_guess;

    setup_trace();

    $('.controlbutton button').click(function() {{
    let button_type= this.parentNode.id;
    if ( button_type === 'galpy-{divid3d}-play' ) {{
        clearInterval(interval);
        interval= animate_trace();
        document.querySelector('#galpy-{divid3d}-playpause').textContent = 'Pause';
        document.getElementById('galpy-{divid3d}-play').id = 'galpy-{divid3d}-pause';
    }}
    else if ( button_type === 'galpy-{divid3d}-pause' ) {{
        clearInterval(interval);
        document.querySelector('#galpy-{divid3d}-playpause').textContent = 'Resume';
        document.getElementById('galpy-{divid3d}-pause').id = 'galpy-{divid3d}-play';
        }}
    else if ( button_type === 'galpy-{divid3d}-timestwo' ) {{
        cnt/= 2;
        numPerFrame*= 2;
    }}
    else if ( button_type === 'galpy-{divid3d}-timeshalf' ) {{
        cnt*= 2;
        numPerFrame/= 2;
    }}
    else if ( button_type === 'galpy-{divid3d}-replay' ) {{
        $("#galpy-{divid3d}-playpause").removeAttr('disabled');
        document.querySelector('#galpy-{divid3d}-playpause').textContent = 'Pause';
        try {{ // doesn't exist if replay with pressing pause
        document.getElementById('galpy-{divid3d}-play').id = 'galpy-{divid3d}-pause';
        }}
        catch (err) {{
        }}
        cnt= 1;
        try {{ // doesn't exist if animation has already ended
        Plotly.deleteTraces('galpy-{divid3d}',[{trace_num_20_list}]);
        }}
        catch (err) {{
        }}
        Plotly.deleteTraces('galpy-{divid3d}', {trace_num_list});
        clearInterval(interval);
        setup_trace();
        interval= animate_trace();
    }}
    }});

    function setup_trace() {{
    {setup_trace1}

    let traces= [{traces_cumul}];

    Plotly.newPlot('galpy-{divid3d}',traces,layout);
    }}

    function animate_trace() {{
    return setInterval(function() {{
        // Make sure narrow and thick trace end in the same
        // and the highlighted length has constant length
        trace_slice_len= Math.floor(numPerFrame);
        if ( trace_slice_len < 1) trace_slice_len= 1;
        trace_slice_begin= Math.floor(cnt*numPerFrame);
        trace_slice_end= Math.floor(Math.min(cnt*numPerFrame+trace_slice_len,data.x1_0.length-1));
        traces = {{x: [{x_data_list}], y: [{y_data_list}], z: [{z_data_list}], customdata:[{t_data_list}]}};
        Plotly.extendTraces('galpy-{divid3d}', traces, [{trace_num_10_list}]);
        trace_slice_begin-= trace_slice_len;
        traces = {{x: [{x_data_list}], y: [{y_data_list}], z: [{z_data_list}], customdata:[{t_data_list}]}};
        Plotly.restyle('galpy-{divid3d}', traces, [{trace_num_20_list}]);
        cnt+= 1;
        // need to clearInterval here otherwise the pan/zoom/rotate is bugged somehow at the end of play
        if (cnt*numPerFrame+trace_slice_len>data.x1_0.length) {{
            document.getElementById("galpy-{divid3d}-playpause").disabled = "disabled";
            document.querySelector('#galpy-{divid3d}-playpause').textContent = 'Finished!';
            // making sure the whole orbits is plotted when finished
            trace_slice_begin = trace_slice_end;
            trace_slice_end = -1;
            traces = {{x: [{x_data_list}], y: [{y_data_list}], z: [{z_data_list}], customdata:[{t_data_list}]}};
            Plotly.extendTraces('galpy-{divid3d}', traces, [{trace_num_10_list}]);
            // make sure trace heads are gone when finished playing, sometimes they will stay around
            Plotly.deleteTraces('galpy-{divid3d}', [{trace_num_20_list}]);
            clearInterval(interval);
        }};
    }}, 100);
    }}
    {close_json_code}}});
    }}
    if ( typeof window.require == 'undefined' ) {{
    var require_script = document.createElement('script');
    require_script.src = 'https://cdnjs.cloudflare.com/ajax/libs/require.js/2.3.6/require.min.js';
    require_script.addEventListener('load', () => {{
        galpy_{divid3d}_animation();
    }});
    document.body.appendChild(require_script);
    }} else {{
    galpy_{divid3d}_animation();
    }}
    </script>""".format(
                json_code=json_code,
                close_json_code=close_json_code,
                divid3d=self.divid3d,
                width=width,
                height=height,
                button_margin_left=button_margin_left,
                layout=layout,
                x_data_list=x_data_list,
                y_data_list=y_data_list,
                z_data_list=z_data_list,
                t_data_list=t_data_list,
                trace_num_10_list=trace_num_10_list,
                trace_num_20_list=trace_num_20_list,
                setup_trace1=setup_trace1,
                traces_cumul=traces_cumul,
                trace_num_list=[*range(self.size * len(d1s))],
            )
        )


class _1DInterp:
    """Class to simulate 2D interpolation when using a single orbit"""

    def __init__(self, t, y, k=3):
        self._ip = interpolate.InterpolatedUnivariateSpline(t, y, k=k)

    def __call__(self, t, indx):
        return self._ip(t)[:, None]


def _obs_asnumpy(obs):
    """Land a user-supplied ``obs=`` sequence on numpy.

    ``obs`` is a reference position, and under a forced backend a user builds it
    the natural way -- ``obs=[o.x(t), o.y(t), 0.]`` -- which yields backend
    arrays while the integrated orbit state stays numpy. The branches that
    consume it are written in numpy (``numpy.arctan2``/``numpy.sqrt``/
    ``numpy.zeros_like``), so a backend element there raises ndarray-vs-Tensor.

    This makes ``obs=`` ACCEPT backend arrays; it does not migrate those
    accessors, which stay numpy by construction. A no-op for numpy input, so the
    numpy path is byte-identical, and a read-only cast is fine because obs is
    only ever read here.
    """
    return [as_numpy(o) if is_backend_array(o) else o for o in obs]


# The SIMBAD mirror that answered the last lookup in this process; it is tried
# first, so that a process does not wait for an unreachable mirror's connection
# timeout at every lookup
_SIMBAD_SERVER = None
# The SIMBAD mirrors (as CDS lists them on 2026-11-19), tried after those that
# astroquery lists, which may lack some (astroquery <= 0.4.11 does not list the
# IDIA one)
_SIMBAD_MIRRORS = ("simbad.cds.unistra.fr", "simbad.harvard.edu", "simbad.idia.ac.za")
# When a mirror was too busy to run the query, the mirrors are tried again after
# these waits (s)
_SIMBAD_BUSY_WAITS = (1.0, 2.0, 4.0, 8.0)


def _simbad_servers():
    """
    List the SIMBAD mirrors in the order in which Orbit.from_name tries them.

    Returns
    -------
    list
        The mirror that answered the last lookup, astroquery's configured mirror (astroquery.simbad.conf.server), the other mirrors that astroquery knows (astroquery.simbad.conf.servers_list) and then those that galpy knows (_SIMBAD_MIRRORS), without repeats.

    Notes
    -----
    - 2026-10-28 - Written - Bovy (UofT)
    - 2026-11-19 - Also the mirrors that astroquery does not list - Bovy (UofT)

    """
    from astroquery.simbad import conf

    servers = [
        _SIMBAD_SERVER,
        conf.server,
        *getattr(conf, "servers_list", ()),
        *_SIMBAD_MIRRORS,
    ]
    return [
        s for ii, s in enumerate(servers) if s is not None and s not in servers[:ii]
    ]


def _simbad_connection_error(exc):
    """
    Decide whether an exception raised by astroquery means that the SIMBAD mirror could not be reached or could not run the query.

    Parameters
    ----------
    exc : Exception
        The exception.

    Returns
    -------
    Exception or None
        The error that means so, or None: requests' errors (OSError), pyvo's DALServiceError, pyvo's DALQueryError (the mirror reports that it could not run the query, e.g., because it is too busy) and urllib3's ProtocolError and TimeoutError (a response cut short), also when pyvo wraps one of those in a DALFormatError, as it does for any error of a TAP query (sent after the mirror's capabilities were read). Only pyvo's wrapper is looked through: Python attaches any exception that the caller is handling to a new exception as its context, which says nothing about SIMBAD.

    Notes
    -----
    - 2026-10-28 - Written - Bovy (UofT)
    - 2026-12-16 - Also a mirror that could not run the query; return the error - Bovy (UofT)

    """
    while not isinstance(exc, _SIMBAD_CONNECTION_ERRORS):
        if not isinstance(exc, _SIMBAD_WRAPPER_ERRORS):
            return None
        exc = exc.cause
    return exc


def _from_name_oneobject(name, obs):
    """
    Query Simbad for the phase-space coordinates of one object.

    Parameters
    ----------
    name : str
        Name of the object.
    obs : numpy.ndarray, optional
        Array of [ro, vo, zo, solarmotion] that can be altered.

    Returns
    -------
    list
        A list of [ra, dec, dist, pmra, pmdec, vlos].

    Notes
    -----
    - 2018-07-15 - Written - Mathew Bub (UofT)
    - 2019-06-16 - Added named_objects - Bovy (UofT)
    - 2026-10-28 - Fall back on the other SIMBAD mirrors when one cannot be reached - Bovy (UofT)
    - 2026-12-16 - Also when one cannot run the query (too busy), and try again when one was too busy - Bovy (UofT)

    """
    global _SIMBAD_SERVER
    # First check whether this is a named_object
    this_name = _named_objects_key_formatting(name)
    # Find the object in the file?
    if this_name in _known_objects.keys():
        if "ra" in _known_objects[this_name].keys():
            vxvv = [
                _known_objects[this_name]["ra"],
                _known_objects[this_name]["dec"],
                _known_objects[this_name]["distance"],
                _known_objects[this_name]["pmra"],
                _known_objects[this_name]["pmdec"],
                _known_objects[this_name]["vlos"],
            ]
        # If you add another way, need to convert to ra,dec,... bc from_name
        # expects that
        if obs[0] is None and "ro" in _known_objects[this_name].keys():
            obs[0] = _known_objects[this_name]["ro"]
        if obs[1] is None and "vo" in _known_objects[this_name].keys():
            obs[1] = _known_objects[this_name]["vo"]
        if obs[2] is None and "zo" in _known_objects[this_name].keys():
            obs[2] = _known_objects[this_name]["zo"]
        if obs[3] is None and "solarmotion" in _known_objects[this_name].keys():
            obs[3] = _known_objects[this_name]["solarmotion"]
        return vxvv
    if not _ASTROQUERY_LOADED:  # pragma: no cover
        raise ImportError(
            "astroquery needs to be installed to use "
            "Orbit.from_name when not using a known "
            "object (i.e., when querying Simbad)"
        )
    # Look the object up on the first SIMBAD mirror that can be reached and
    # runs the query; the mirrors hold the same data, so falling back on
    # another one is silent. When one was too busy, try them again a little later
    servers = _simbad_servers()
    failure = None
    for wait in (0.0, *_SIMBAD_BUSY_WAITS):
        time.sleep(wait)
        busy = False
        for server in servers:
            try:
                vxvv = _from_name_simbad(name, server)
            except Exception as exc:
                error = _simbad_connection_error(exc)
                if error is not None:
                    failure = exc
                    busy = busy or isinstance(error, _SIMBAD_BUSY_ERRORS)
                    continue
                # The mirror answered: remember it, then report the problem
                _SIMBAD_SERVER = server
                raise
            _SIMBAD_SERVER = server
            return vxvv
        if not busy:
            break
    raise OSError(
        f"failed to connect to SIMBAD (tried {', '.join(servers)})"
    ) from failure


def _simbad_set_server(simbad, server):
    """
    Point a SIMBAD query at a mirror, also one that astroquery does not list.

    Parameters
    ----------
    simbad : astroquery.simbad.SimbadClass
        The SIMBAD query.
    server : str
        Host name of the SIMBAD mirror.

    Notes
    -----
    - 2026-11-19 - Written - Bovy (UofT)

    """
    from astroquery.simbad import conf

    # astroquery accepts only the mirrors in its list, so a mirror that it
    # does not list is in the list while it is set, and only then
    unlisted = server not in conf.servers_list
    if unlisted:
        conf.servers_list.append(server)
    try:
        simbad.server = server
    finally:
        if unlisted:
            conf.servers_list.remove(server)
    return None


def _from_name_simbad(name, server):
    """
    Look up the phase-space coordinates of one object on one SIMBAD mirror.

    Parameters
    ----------
    name : str
        Name of the object.
    server : str
        Host name of the SIMBAD mirror.

    Returns
    -------
    list
        A list of [ra, dec, dist, pmra, pmdec, vlos].

    Raises
    ------
    ValueError
        When the object or some of its coordinates are not in SIMBAD.
    OSError or pyvo.dal.exceptions.DALServiceError
        When the mirror cannot be reached.

    Notes
    -----
    - 2026-10-28 - Split off from _from_name_oneobject - Bovy (UofT)
    - 2026-11-19 - Also a mirror that astroquery does not list - Bovy (UofT)

    """
    # setup a SIMBAD query with the appropriate fields
    simbad = Simbad()
    if _AQ_GT_47:
        if simbad.server != server:
            _simbad_set_server(simbad, server)
    else:  # pragma: no cover
        simbad.SIMBAD_URL = f"https://{server}/simbad/sim-script"
    simbad.add_votable_fields(
        "ra" if _AQ_GT_47 else "ra(d)",
        "dec" if _AQ_GT_47 else "dec(d)",
        "pmra",
        "pmdec",
        "rvz_radvel" if _AQ_GT_47 else "rv_value",
    )
    if not _AQ_GT_47:  # pragma: no cover
        simbad.add_votable_fields("plx", "distance")
    # query SIMBAD for the named object
    simbad_table = simbad.query_object(name)
    if not simbad_table:
        raise ValueError(f"failed to find {name} in SIMBAD")
    if _AQ_GT_47:
        # check that the necessary coordinates have been found
        missing = simbad_table.mask
        if any(missing["ra", "dec", "pmra", "pmdec", "rvz_radvel"][0]):
            raise ValueError(f"failed to find some coordinates for {name} in SIMBAD")
        ra, dec, pmra, pmdec, vlos = simbad_table[
            "ra", "dec", "pmra", "pmdec", "rvz_radvel"
        ][0]
        # get a distance value
        simbad.add_votable_fields("plx_value")
        simbad_table = simbad.query_object(name)
        if not simbad_table or (
            hasattr(simbad_table["plx_value"][0], "mask")
            and simbad_table["plx_value"][0].mask
        ):  # No parallax, try to find a distance
            simbad.reset_votable_fields()
            simbad.add_votable_fields("mesdistance")
            simbad_table = simbad.query_object(name)
            if not simbad_table or (
                hasattr(simbad_table["mesdistance.dist"][0], "mask")
                and simbad_table["mesdistance.dist"][0].mask
            ):  # pragma: no cover
                # I can't find an example of a case without both a plx and a distance, but with a pmra and pmdec
                raise ValueError(f"Failed to find a distance for {name} in SIMBAD")
            dist_str = (
                str(simbad_table["mesdistance.dist"][0])
                + simbad_table["mesdistance.unit"][0]
            )
            dist = units.Quantity(dist_str).to(units.kpc).value
        else:
            dist = 1.0 / simbad_table["plx_value"][0]
    else:  # pragma: no cover
        # check that the necessary coordinates have been found
        missing = simbad_table.mask
        if any(missing["RA_d", "DEC_d", "PMRA", "PMDEC", "RV_VALUE"][0]) or all(
            missing["PLX_VALUE", "Distance_distance"][0]
        ):
            raise ValueError(f"failed to find some coordinates for {name} in SIMBAD")
        ra, dec, pmra, pmdec, vlos = simbad_table[
            "RA_d", "DEC_d", "PMRA", "PMDEC", "RV_VALUE"
        ][0]
        # get a distance value
        if not missing["PLX_VALUE"][0]:
            dist = 1.0 / simbad_table["PLX_VALUE"][0]
        else:
            dist_str = (
                str(simbad_table["Distance_distance"][0])
                + simbad_table["Distance_unit"][0]
            )
            dist = units.Quantity(dist_str).to(units.kpc).value
    return [ra, dec, dist, pmra, pmdec, vlos]


def _fit_orbit(
    orb,
    vxvv,
    vxvv_err,
    pot,
    radec=False,
    lb=False,
    customsky=False,
    lb_to_customsky=None,
    pmllpmbb_to_customsky=None,
    tintJ=100,
    ntintJ=1000,
    integrate_method="dopr54_c",
    ro=None,
    vo=None,
    obs=None,
    disp=False,
):
    """Fit an orbit to data in a given potential"""
    # Need to turn this off for speed
    coords._APY_COORDS_ORIG = coords._APY_COORDS
    coords._APY_COORDS = False
    # Import here, because otherwise there is an infinite loop of imports
    from ..actionAngle import actionAngle, actionAngleIsochroneApprox

    # Mock this up, bc we want to use its orbit-integration routines
    class mockActionAngleIsochroneApprox(actionAngleIsochroneApprox):
        def __init__(self, tintJ, ntintJ, pot, integrate_method="dopr54_c"):
            actionAngle.__init__(self)
            self._tintJ = tintJ
            self._ntintJ = ntintJ
            self._tsJ = numpy.linspace(0.0, self._tintJ, self._ntintJ)
            self._integrate_dt = None
            self._pot = pot
            self._integrate_method = integrate_method
            return None

    tmockAA = mockActionAngleIsochroneApprox(
        tintJ, ntintJ, pot, integrate_method=integrate_method
    )
    xp = _fit_namespace(orb, vxvv, vxvv_err, pot, obs)
    if xp is not numpy:
        try:
            return _fit_orbit_backend(
                xp,
                orb,
                vxvv,
                vxvv_err,
                pot,
                (radec, lb, customsky, lb_to_customsky, pmllpmbb_to_customsky),
                tmockAA,
                ro,
                vo,
                obs,
                disp,
            )
        finally:
            coords._APY_COORDS = coords._APY_COORDS_ORIG
    opt_vxvv = optimize.fmin_powell(
        _fit_orbit_mlogl,
        orb.vxvv,
        args=(
            vxvv,
            vxvv_err,
            pot,
            radec,
            lb,
            customsky,
            lb_to_customsky,
            pmllpmbb_to_customsky,
            tmockAA,
            ro,
            vo,
            obs,
        ),
        disp=disp,
    )
    maxLogL = -_fit_orbit_mlogl(
        opt_vxvv,
        vxvv,
        vxvv_err,
        pot,
        radec,
        lb,
        customsky,
        lb_to_customsky,
        pmllpmbb_to_customsky,
        tmockAA,
        ro,
        vo,
        obs,
    )
    coords._APY_COORDS = coords._APY_COORDS_ORIG
    return (opt_vxvv, maxLogL)


def _fit_namespace(orb, vxvv, vxvv_err, pot, obs):
    """from_fit's namespace: a backend initial guess, data, errors, observer, or
    potential parameter, else the forced/context default (numpy otherwise)"""
    bk = [
        x
        for x in (getattr(orb, "_ic_backend", None), vxvv, vxvv_err, obs)
        if is_backend_array(x)
    ]
    if pot is None:  # the numpy path raises the PotentialError
        return numpy
    if bk:
        return namespace_from_arrays(bk)
    return _pot_data_namespace((pot,))


def _fit_orbit_backend(xp, orb, vxvv, vxvv_err, pot, sky, tmockAA, ro, vo, obs, disp):
    """from_fit on the backend: the likelihood and its gradient in xp, scipy's
    L-BFGS on their concrete values, then one Newton step in xp from the optimum
    (the Hessian a finite difference of the gradient, held constant), which
    carries the implicit-function derivative of the fit with respect to the
    data, their errors, and the potential's parameters"""

    def mlogl(p, data, err, pot=pot, aA=tmockAA):
        return _fit_orbit_mlogl(p, data, err, pot, *sky, aA, ro, vo, obs)

    # the optimizer's iterations need no derivative with respect to the
    # potential: run them with its concrete values (C integration)
    pot_live = _pot_grad_namespace(pot) is not None
    if pot_live:
        pot_host = host_copy(pot)
        aA_host = copy.copy(tmockAA)
        aA_host._pot = pot_host
    else:
        pot_host, aA_host = pot, tmockAA

    host = lambda a: None if a is None else as_numpy(stop_gradient(a))  # noqa: E731
    data0, err0 = host(vxvv), host(vxvv_err)
    ins = [
        x
        for x in (getattr(orb, "_ic_backend", None), vxvv, vxvv_err, obs)
        if x is not None
    ]
    anchor = next(
        (x for x in ins if is_backend_array(x)), param_grad_array(pot, any_backend=True)
    )

    def on_xp(a):
        return like(anchor, a) if anchor is not None else xp.asarray(a)

    aA_live = tmockAA
    if pot_live and name_of_namespace(xp) == "jax":
        # the Newton step differentiates the gradient once more, through the
        # in-backend solve: diffrax's direct adjoint (reverse over reverse)
        aA_live = copy.copy(tmockAA)
        aA_live._integrate_kwargs = {"adjoint": "direct", "max_steps": 4096}

    def value_and_grad(p, data, err, live=False):
        f = (
            (lambda p, d, e: mlogl(p, d, e, pot, aA_live))
            if live
            else (lambda p, d, e: mlogl(p, d, e, pot_host, aA_host))
        )
        if name_of_namespace(xp) == "jax":
            import jax

            return jax.value_and_grad(f)(p, data, err)
        import torch

        p = p if p.requires_grad else p.detach().requires_grad_(True)
        v = f(p, data, err)
        (g,) = torch.autograd.grad(v, p, create_graph=live)
        return v, g

    def fun(pnp):
        v, g = value_and_grad(on_xp(numpy.asarray(pnp, dtype=float)), data0, err0)
        return float(host(v)), numpy.asarray(host(g), dtype=float)

    if getattr(orb, "_ic_backend_concrete", True):
        p0 = numpy.asarray(orb.vxvv[0], dtype=float)
    else:  # a traced guess: its values through the accessors
        p0 = numpy.array(
            [
                float(host(getattr(orb, c)(use_physical=False)))
                for c in "R vR vT z vz phi".split()
            ]
        )
    res = optimize.minimize(
        fun,
        p0,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": 1000},
    )
    if disp:
        print(res.message)
    popt = numpy.asarray(res.x, dtype=float)
    maxLogL = -float(res.fun)
    live = pot_live or under_trace(*ins) or requires_backend_grad(*ins)
    if not live:
        return on_xp(popt), maxLogL
    # one Newton step from the optimum with the live inputs: its value is the
    # optimum (the gradient vanishes there), its derivative the implicit one
    h = 1e-6 * numpy.maximum(numpy.fabs(popt), 1.0)
    H = numpy.empty((6, 6))
    for ii in range(6):
        e = numpy.zeros(6)
        e[ii] = h[ii]
        H[:, ii] = (fun(popt + e)[1] - fun(popt - e)[1]) / (2.0 * h[ii])
    # the likelihood is flat along the orbit (the data constrain the orbit, not
    # the phase of its initial condition): a pseudo-inverse sets the fit's
    # derivative along that direction to zero
    w, V = numpy.linalg.eigh(0.5 * (H + H.T))
    winv = numpy.where(w > 1e-8 * numpy.max(numpy.fabs(w)), 1.0 / w, 0.0)
    Hinv = on_xp((V * winv) @ V.T)
    _, g = value_and_grad(on_xp(popt), vxvv, vxvv_err, live=True)
    return on_xp(popt) - Hinv @ g, maxLogL


def _fit_orbit_mlogl(
    new_vxvv,
    vxvv,
    vxvv_err,
    pot,
    radec,
    lb,
    customsky,
    lb_to_customsky,
    pmllpmbb_to_customsky,
    tmockAA,
    ro,
    vo,
    obs,
):
    """The log likelihood for fitting an orbit"""
    # Use this _parse_args routine, which does forward and backward integration
    iR, ivR, ivT, iz, ivz, iphi = tmockAA._parse_args(
        True,
        False,
        new_vxvv[0],
        new_vxvv[1],
        new_vxvv[2],
        new_vxvv[3],
        new_vxvv[4],
        new_vxvv[5],
    )
    if radec or lb or customsky:
        # Need to transform to (l,b), (ra,dec), or a custom set
        # First transform to X,Y,Z,vX,vY,vZ (Galactic)
        X, Y, Z = coords.galcencyl_to_XYZ(
            iR.flatten(),
            iphi.flatten(),
            iz.flatten(),
            Xsun=obs[0] / ro,
            Zsun=obs[2] / ro,
        ).T
        vX, vY, vZ = coords.galcencyl_to_vxvyvz(
            ivR.flatten(),
            ivT.flatten(),
            ivz.flatten(),
            iphi.flatten(),
            vsun=numpy.array(obs[3:6]) / vo,
            Xsun=obs[0] / ro,
            Zsun=obs[2] / ro,
        ).T
        # out-of-place: X is a backend array now that galcenrect_to_XYZ is
        # backend-native, and the old masked in-place add sat behind a
        # data-dependent Python branch. numpy values unchanged.
        bad_indx = (X == 0.0) * (Y == 0.0) * (Z == 0.0)
        X = get_namespace(X).where(bad_indx, X + ro / 10000.0, X)
        lbdvrpmllpmbb = coords.rectgal_to_sphergal(
            X * ro, Y * ro, Z * ro, vX * vo, vY * vo, vZ * vo, degree=True
        )
        if lb:
            orb_vxvv = _stack_cols(
                lbdvrpmllpmbb[:, 0],
                lbdvrpmllpmbb[:, 1],
                lbdvrpmllpmbb[:, 2],
                lbdvrpmllpmbb[:, 4],
                lbdvrpmllpmbb[:, 5],
                lbdvrpmllpmbb[:, 3],
            )
        elif radec:
            # Further transform to ra,dec,pmra,pmdec
            radec = coords.lb_to_radec(
                lbdvrpmllpmbb[:, 0], lbdvrpmllpmbb[:, 1], degree=True, epoch=None
            )
            pmrapmdec = coords.pmllpmbb_to_pmrapmdec(
                lbdvrpmllpmbb[:, 4],
                lbdvrpmllpmbb[:, 5],
                lbdvrpmllpmbb[:, 0],
                lbdvrpmllpmbb[:, 1],
                degree=True,
                epoch=None,
            )
            orb_vxvv = _stack_cols(
                radec[:, 0],
                radec[:, 1],
                lbdvrpmllpmbb[:, 2],
                pmrapmdec[:, 0],
                pmrapmdec[:, 1],
                lbdvrpmllpmbb[:, 3],
            )
        elif customsky:
            # Further transform to ra,dec,pmra,pmdec
            customradec = lb_to_customsky(
                lbdvrpmllpmbb[:, 0], lbdvrpmllpmbb[:, 1], degree=True
            )
            custompmrapmdec = pmllpmbb_to_customsky(
                lbdvrpmllpmbb[:, 4],
                lbdvrpmllpmbb[:, 5],
                lbdvrpmllpmbb[:, 0],
                lbdvrpmllpmbb[:, 1],
                degree=True,
            )
            orb_vxvv = _stack_cols(
                customradec[:, 0],
                customradec[:, 1],
                lbdvrpmllpmbb[:, 2],
                custompmrapmdec[:, 0],
                custompmrapmdec[:, 1],
                lbdvrpmllpmbb[:, 3],
            )
    else:
        # shape=(2tintJ-1,6)
        orb_vxvv = _stack_cols(
            iR.flatten(),
            ivR.flatten(),
            ivT.flatten(),
            iz.flatten(),
            ivz.flatten(),
            iphi.flatten(),
        )
    if is_backend_array(orb_vxvv):
        # all data points at once: (ndata, ntrack, 6)
        xp = namespace_from_arrays((orb_vxvv,))
        vxvv = like(orb_vxvv, vxvv)
        err = 0.01 if vxvv_err is None else like(orb_vxvv, vxvv_err)[:, None, :]
        chi2 = xp.sum(((orb_vxvv[None, :, :] - vxvv[:, None, :]) / err) ** 2.0, axis=2)
        return -xp.sum(_backend_logsumexp(-0.5 * chi2, axis=1))
    out = 0.0
    for ii in range(vxvv.shape[0]):
        sub_vxvv = (orb_vxvv - vxvv[ii, :].flatten()) ** 2.0
        # print(sub_vxvv[numpy.argmin(numpy.sum(sub_vxvv,axis=1))])
        if not vxvv_err is None:
            sub_vxvv /= vxvv_err[ii, :] ** 2.0
        else:
            sub_vxvv /= 0.01**2.0
        out += logsumexp(-0.5 * numpy.sum(sub_vxvv, axis=1))
    return -out


def _stack_cols(*cols):
    """(n, len(cols)) from columns: numpy's array(...).T, or a backend stack"""
    bk = tuple(c for c in cols if is_backend_array(c))
    if not bk:
        return numpy.array(cols).T
    return namespace_from_arrays(bk).stack(co_like(*cols), axis=1)


def _check_roSet(orb, kwargs, funcName):
    """Function to check whether ro is set, because it's required for funcName"""
    if not orb._roSet and kwargs.get("ro", None) is None:
        warnings.warn(
            f"Method {funcName}(.) requires ro to be given at Orbit initialization or at method evaluation; using default ro which is {orb._ro:f} kpc",
            galpyWarning,
        )


def _check_voSet(orb, kwargs, funcName):
    """Function to check whether vo is set, because it's required for funcName"""
    if not orb._voSet and kwargs.get("vo", None) is None:
        warnings.warn(
            f"Method {funcName}(.) requires vo to be given at Orbit initialization or at method evaluation; using default vo which is {orb._vo:f} km/s",
            galpyWarning,
        )


def _helioXYZ(orb, thiso, *args, **kwargs):
    """Calculate heliocentric rectangular coordinates"""
    obs, ro, vo = _parse_radec_kwargs(orb, kwargs, thiso=thiso)
    if len(thiso[:, 0]) != 4 and len(thiso[:, 0]) != 6:  # pragma: no cover
        raise AttributeError("orbit must track azimuth to use radeclbd functions")
    elif len(thiso[:, 0]) == 4:  # planarOrbit
        if isinstance(obs, (numpy.ndarray, list)):
            obs = _obs_asnumpy(obs)
            X, Y, Z = coords.galcencyl_to_XYZ(
                thiso[0],
                thiso[3] - numpy.arctan2(obs[1], obs[0]),
                numpy.zeros_like(thiso[0]),
                Xsun=numpy.sqrt(obs[0] ** 2.0 + obs[1] ** 2.0) / ro,
                Zsun=obs[2] / ro,
                _extra_rot=False,
            ).T
        else:  # Orbit instance
            obs.turn_physical_off()
            if obs.dim() == 2:
                X, Y, Z = coords.galcencyl_to_XYZ(
                    thiso[0, :],
                    thiso[3, :] - obs.phi(*args, **kwargs, _stored=True),
                    numpy.zeros_like(thiso[0]),
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=0.0,
                    _extra_rot=False,
                ).T
            else:
                X, Y, Z = coords.galcencyl_to_XYZ(
                    thiso[0, :],
                    thiso[3, :] - obs.phi(*args, **kwargs, _stored=True),
                    numpy.zeros_like(thiso[0]),
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=obs.z(*args, **kwargs, _stored=True),
                    _extra_rot=False,
                ).T
            obs.turn_physical_on()
    else:  # FullOrbit
        if isinstance(obs, (numpy.ndarray, list)):
            obs = _obs_asnumpy(obs)
            X, Y, Z = coords.galcencyl_to_XYZ(
                thiso[0, :],
                thiso[5, :] - numpy.arctan2(obs[1], obs[0]),
                thiso[3, :],
                Xsun=numpy.sqrt(obs[0] ** 2.0 + obs[1] ** 2.0) / ro,
                Zsun=obs[2] / ro,
            ).T
        else:  # Orbit instance
            obs.turn_physical_off()
            if obs.dim() == 2:
                X, Y, Z = coords.galcencyl_to_XYZ(
                    thiso[0, :],
                    thiso[5, :] - obs.phi(*args, **kwargs, _stored=True),
                    thiso[3, :],
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=0.0,
                ).T
            else:
                X, Y, Z = coords.galcencyl_to_XYZ(
                    thiso[0, :],
                    thiso[5, :] - obs.phi(*args, **kwargs, _stored=True),
                    thiso[3, :],
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=obs.z(*args, **kwargs, _stored=True),
                ).T
            obs.turn_physical_on()
    if isinstance(ro, numpy.ndarray):  # per-orbit ro follows the coordinates
        ro = like(X, ro)
    return (X * ro, Y * ro, Z * ro)


def _lbd(orb, thiso, *args, **kwargs):
    """Calculate l,b, and d"""
    obs, ro, vo = _parse_radec_kwargs(orb, kwargs, dontpop=True, thiso=thiso)
    X, Y, Z = _helioXYZ(orb, thiso, *args, **kwargs)
    # nudge the exact origin off itself so the l/b arctan2 is well defined.
    # Was `if True in bad_indx: X[bad_indx] += 1e-15` -- an in-place masked add
    # behind a data-dependent Python branch, and X is a backend array now that
    # galcenrect_to_XYZ is backend-native. xp.where is both out-of-place and
    # traceable; the numpy values are unchanged.
    bad_indx = (X == 0.0) * (Y == 0.0) * (Z == 0.0)
    xp = get_namespace(X)
    X = xp.where(bad_indx, X + 1e-15, X)
    return coords.XYZ_to_lbd(X, Y, Z, degree=True)


def _radec(orb, thiso, *args, **kwargs):
    """Calculate ra and dec"""
    lbd = _lbd(orb, thiso, *args, **kwargs)
    return coords.lb_to_radec(lbd[:, 0], lbd[:, 1], degree=True, epoch=None)


def _XYZvxvyvz(orb, thiso, *args, **kwargs):
    """Calculate X,Y,Z,U,V,W"""
    obs, ro, vo = _parse_radec_kwargs(orb, kwargs, vel=True, thiso=thiso)
    if len(thiso[:, 0]) != 4 and len(thiso[:, 0]) != 6:  # pragma: no cover
        raise AttributeError("orbit must track azimuth to use radeclbduvw functions")
    elif len(thiso[:, 0]) == 4:  # planarOrbit
        if isinstance(obs, (numpy.ndarray, list)):
            obs = _obs_asnumpy(obs)
            Xsun = numpy.sqrt(obs[0] ** 2.0 + obs[1] ** 2.0)
            X, Y, Z = coords.galcencyl_to_XYZ(
                thiso[0, :],
                thiso[3, :] - numpy.arctan2(obs[1], obs[0]),
                numpy.zeros_like(thiso[0]),
                Xsun=Xsun / ro,
                Zsun=obs[2] / ro,
                _extra_rot=False,
            ).T
            vX, vY, vZ = coords.galcencyl_to_vxvyvz(
                thiso[1, :],
                thiso[2, :],
                numpy.zeros_like(thiso[0]),
                thiso[3, :] - numpy.arctan2(obs[1], obs[0]),
                vsun=numpy.array(  # have to rotate
                    [
                        obs[3] * obs[0] / Xsun / vo + obs[4] * obs[1] / Xsun / vo,
                        -obs[3] * obs[1] / Xsun / vo + obs[4] * obs[0] / Xsun / vo,
                        obs[5]
                        * (
                            numpy.ones_like(Xsun)
                            if isinstance(Xsun, numpy.ndarray) and obs[5].ndim == 0
                            else 1.0
                        )
                        / vo,
                    ]
                ),
                Xsun=Xsun / ro,
                Zsun=obs[2] / ro,
                _extra_rot=False,
            ).T
        else:  # Orbit instance
            obs.turn_physical_off()
            if obs.dim() == 2:
                X, Y, Z = coords.galcencyl_to_XYZ(
                    thiso[0, :],
                    thiso[3, :] - obs.phi(*args, **kwargs, _stored=True),
                    numpy.zeros_like(thiso[0]),
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=0.0,
                    _extra_rot=False,
                ).T
                vX, vY, vZ = coords.galcencyl_to_vxvyvz(
                    thiso[1],
                    thiso[2],
                    numpy.zeros_like(thiso[0]),
                    thiso[3] - obs.phi(*args, **kwargs, _stored=True),
                    vsun=numpy.array(
                        [
                            obs.vR(*args, **kwargs, _stored=True),
                            obs.vT(*args, **kwargs, _stored=True),
                            numpy.zeros_like(obs.vR(*args, **kwargs, _stored=True)),
                        ]
                    ),
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=0.0,
                    _extra_rot=False,
                ).T
            else:
                X, Y, Z = coords.galcencyl_to_XYZ(
                    thiso[0, :],
                    thiso[3, :] - obs.phi(*args, **kwargs, _stored=True),
                    numpy.zeros_like(thiso[0]),
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=obs.z(*args, **kwargs, _stored=True),
                    _extra_rot=False,
                ).T
                vX, vY, vZ = coords.galcencyl_to_vxvyvz(
                    thiso[1, :],
                    thiso[2, :],
                    numpy.zeros_like(thiso[0]),
                    thiso[3, :] - obs.phi(*args, **kwargs, _stored=True),
                    vsun=numpy.array(
                        [
                            obs.vR(*args, **kwargs, _stored=True),
                            obs.vT(*args, **kwargs, _stored=True),
                            obs.vz(*args, **kwargs, _stored=True),
                        ]
                    ),
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=obs.z(*args, **kwargs, _stored=True),
                    _extra_rot=False,
                ).T
            obs.turn_physical_on()
    else:  # FullOrbit
        if isinstance(obs, (numpy.ndarray, list)):
            obs = _obs_asnumpy(obs)
            Xsun = numpy.sqrt(obs[0] ** 2.0 + obs[1] ** 2.0)
            X, Y, Z = coords.galcencyl_to_XYZ(
                thiso[0, :],
                thiso[5, :] - numpy.arctan2(obs[1], obs[0]),
                thiso[3, :],
                Xsun=Xsun / ro,
                Zsun=obs[2] / ro,
            ).T
            vX, vY, vZ = coords.galcencyl_to_vxvyvz(
                thiso[1, :],
                thiso[2, :],
                thiso[4, :],
                thiso[5, :] - numpy.arctan2(obs[1], obs[0]),
                vsun=numpy.array(  # have to rotate
                    [
                        obs[3] * obs[0] / Xsun / vo + obs[4] * obs[1] / Xsun / vo,
                        -obs[3] * obs[1] / Xsun / vo + obs[4] * obs[0] / Xsun / vo,
                        obs[5]
                        * (
                            numpy.ones_like(Xsun)
                            if isinstance(Xsun, numpy.ndarray) and obs[5].ndim == 0
                            else 1.0
                        )
                        / vo,
                    ]
                ),
                Xsun=Xsun / ro,
                Zsun=obs[2] / ro,
            ).T
        else:  # Orbit instance
            obs.turn_physical_off()
            if obs.dim() == 2:
                X, Y, Z = coords.galcencyl_to_XYZ(
                    thiso[0, :],
                    thiso[5, :] - obs.phi(*args, **kwargs, _stored=True),
                    thiso[3, :],
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=0.0,
                ).T
                vX, vY, vZ = coords.galcencyl_to_vxvyvz(
                    thiso[1, :],
                    thiso[2, :],
                    thiso[4, :],
                    thiso[5, :] - obs.phi(*args, **kwargs, _stored=True),
                    vsun=numpy.array(
                        [
                            obs.vR(*args, **kwargs, _stored=True),
                            obs.vT(*args, **kwargs, _stored=True),
                            0.0,
                        ]
                    ),
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=0.0,
                ).T
            else:
                X, Y, Z = coords.galcencyl_to_XYZ(
                    thiso[0, :],
                    thiso[5, :] - obs.phi(*args, **kwargs, _stored=True),
                    thiso[3, :],
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=obs.z(*args, **kwargs, _stored=True),
                ).T
                vX, vY, vZ = coords.galcencyl_to_vxvyvz(
                    thiso[1, :],
                    thiso[2, :],
                    thiso[4, :],
                    thiso[5, :] - obs.phi(*args, **kwargs, _stored=True),
                    vsun=numpy.array(
                        [
                            obs.vR(*args, **kwargs, _stored=True),
                            obs.vT(*args, **kwargs, _stored=True),
                            obs.vz(*args, **kwargs, _stored=True),
                        ]
                    ),
                    Xsun=obs.R(*args, **kwargs, _stored=True),
                    Zsun=obs.z(*args, **kwargs, _stored=True),
                ).T
            obs.turn_physical_on()
    if isinstance(ro, numpy.ndarray):  # per-orbit ro/vo follow the coordinates
        ro = like(X, ro)
    if isinstance(vo, numpy.ndarray):
        vo = like(vX, vo)
    return (X * ro, Y * ro, Z * ro, vX * vo, vY * vo, vZ * vo)


def _lbdvrpmllpmbb(orb, thiso, *args, **kwargs):
    """Calculate l,b,d,vr,pmll,pmbb"""
    obs, ro, vo = _parse_radec_kwargs(orb, kwargs, dontpop=True, thiso=thiso)
    X, Y, Z, vX, vY, vZ = _XYZvxvyvz(orb, thiso, *args, **kwargs)
    # out-of-place: X is a backend array now that galcenrect_to_XYZ is
    # backend-native, and the old masked in-place add sat behind a
    # data-dependent Python branch. numpy values unchanged.
    bad_indx = (X == 0.0) * (Y == 0.0) * (Z == 0.0)
    if isinstance(ro, numpy.ndarray):  # per-orbit ro follows the coordinates
        ro = like(X, ro)
    X = get_namespace(X).where(bad_indx, X + ro / 10000.0, X)
    return coords.rectgal_to_sphergal(X, Y, Z, vX, vY, vZ, degree=True)


def _pmrapmdec(orb, thiso, *args, **kwargs):
    """Calculate pmra and pmdec"""
    lbdvrpmllpmbb = _lbdvrpmllpmbb(orb, thiso, *args, **kwargs)
    return coords.pmllpmbb_to_pmrapmdec(
        lbdvrpmllpmbb[:, 4],
        lbdvrpmllpmbb[:, 5],
        lbdvrpmllpmbb[:, 0],
        lbdvrpmllpmbb[:, 1],
        degree=True,
        epoch=None,
    )


def _parse_radec_kwargs(orb, kwargs, vel=False, dontpop=False, thiso=None):
    if "obs" in kwargs:
        obs = kwargs["obs"]
        if not dontpop:
            kwargs.pop("obs")
        if isinstance(obs, (list, numpy.ndarray)):
            if len(obs) == 2:
                obs = [obs[0], obs[1], 0.0]
            elif len(obs) == 4:
                obs = [obs[0], obs[1], 0.0, obs[2], obs[3], 0.0]
            for ii in range(len(obs)):
                if _APY_LOADED and isinstance(obs[ii], units.Quantity):
                    if ii < 3:
                        obs[ii] = conversion.parse_length_kpc(obs[ii])
                    else:
                        obs[ii] = conversion.parse_velocity_kms(obs[ii])
    else:
        if vel:
            obs = [
                orb._ro,
                0.0,
                orb._zo,
                orb._solarmotion[0],
                orb._solarmotion[1] + orb._vo,
                orb._solarmotion[2],
            ]
        else:
            obs = [orb._ro, 0.0, orb._zo]
    if "ro" in kwargs:
        ro = conversion.parse_length_kpc(kwargs["ro"])
        if not dontpop:
            kwargs.pop("ro")
    else:
        ro = orb._ro
    if "vo" in kwargs:
        vo = conversion.parse_velocity_kms(kwargs["vo"])
        if not dontpop:
            kwargs.pop("vo")
    else:
        vo = orb._vo
    # Tile everything when thiso includes a time axis
    if isinstance(obs, list) and not thiso is None and thiso.shape[1] > orb.size:
        nt = thiso.shape[1] // orb.size
        obs = [
            (
                numpy.tile(obs[ii], nt)
                if isinstance(obs[ii], numpy.ndarray) and obs[ii].ndim > 0
                else obs[ii]
            )
            for ii in range(len(obs))
        ]
        ro = numpy.tile(ro, nt) if isinstance(ro, numpy.ndarray) and ro.ndim > 0 else ro
        vo = numpy.tile(vo, nt) if isinstance(vo, numpy.ndarray) and vo.ndim > 0 else vo
    return (obs, ro, vo)


def _check_integrate_dt(t, dt):
    """Check that the stepsize in t is an integer x dt (supports per-orbit 2D t)"""
    if dt is None:
        return True
    spacings = t[..., 1] - t[..., 0]
    mult = numpy.round(spacings / dt)
    return numpy.all(numpy.fabs(mult * dt - spacings) < 10.0**-10.0)


def _check_potential_dim(orb, pot):
    from ..potential import _dim

    # Don't deal with pot=None here, just dimensionality
    assert pot is None or orb.dim() <= _dim(pot), (
        "Orbit dimensionality is %i, but potential dimensionality is %i < %i; orbit needs to be of equal or lower dimensionality as the potential; you can reduce the dimensionality---if appropriate---of your orbit with orbit.toPlanar or orbit.toVertical"
        % (orb.dim(), _dim(pot), orb.dim())
    )
    assert pot is None or not (orb.dim() == 1 and _dim(pot) != 1), (
        "Orbit dimensionality is 1, but potential dimensionality is %i != 1; 1D orbits can only be integrated in 1D potentials; you convert your potential to a 1D potential---if appropriate---using potential.toVerticalPotential"
        % (_dim(pot))
    )


def _check_consistent_units(orb, pot):
    if pot is None:
        return None
    assert physical_compatible(orb, pot), (
        "Physical conversion for the Orbit object is not consistent with that of the Potential given to it"
    )

###############################################################################
#   Potential.py: top-level class for a full potential
#
#   Evaluate by calling the instance: Pot(R,z,phi)
#
#   API for Potentials:
#      function _evaluate(self,R,z,phi) returns Phi(R,z,phi)
#    for orbit integration you need
#      function _Rforce(self,R,z,phi) return -d Phi d R
#      function _zforce(self,R,z,phi) return - d Phi d Z
#    density
#      function _dens(self,R,z,phi) return BOVY??
#    for epicycle frequency
#      function _R2deriv(self,R,z,phi) return d2 Phi dR2
###############################################################################
import os
import os.path
import pickle
from functools import wraps

import numpy
from scipy import integrate, optimize

from ..backend import (
    as_numpy,
    backend_input,
    coerce_coords,
    device_of,
    forced_backend,
    get_namespace,
    is_backend_array,
    is_backend_compatible,
    like,
    on_host,
    prefer_backend_namespace,
    resolve_namespace,
    scalar_like,
    to_host,
    use,
)
from ..backend import quadrature as _bquad
from ..backend._coerce import where
from ..backend._input import params_changed
from ..backend._namespaces import (
    has_concrete_truth_value,
    namespace_from_arrays,
    param_grad_namespace,
    requires_backend_grad,
    under_trace,
)
from ..util import conversion, coords, galpyWarning, load_pickle, plot
from ..util._optional_deps import _APY_LOADED
from ..util.conversion import (
    freq_in_Gyr,
    get_physical,
    physical_conversion,
    potential_physical_input,
    velocity_in_kpcGyr,
)
from .DissipativeForce import DissipativeForce, _isDissipative
from .Force import Force

if _APY_LOADED:
    from astropy import units

_INF = 10**12.0


def _surfdens_all_heights(pot, R, z):
    """
    Evaluate the explicit surface density of a potential at finite and infinite heights.

    Parameters
    ----------
    pot : Potential
        Potential with a _surfdens_finite(R, z) method for finite heights and a _surfdens_infinite(R) method that gives its limit for z -> +infinity.
    R : float or array
        Cylindrical Galactocentric radius.
    z : float or array
        Vertical height; can be infinite.

    Returns
    -------
    float or array
        pot._surfdens_finite(R, z), with the limit at the infinite heights (with the sign of z, as the explicit surface densities are odd in z).

    Notes
    -----
    - 2026-12-24 - Written - Bovy (UofT)

    """
    xp = get_namespace(R, z)
    R, z = coerce_coords(xp, R, z)
    infinite = xp.isinf(z)
    # (traced heights: both expressions)
    if (xp is numpy or has_concrete_truth_value(infinite)) and not (
        infinite if isinstance(infinite, numpy.bool_) else xp.any(infinite)
    ):
        return pot._surfdens_finite(R, z)
    limit = xp.sign(z) * pot._surfdens_infinite(R)
    if xp is numpy and numpy.ndim(z) == 0:
        return limit
    return xp.where(
        infinite, limit, pot._surfdens_finite(R, where(xp, infinite, 1.0, z))
    )


def _normalize_requested(normalize):
    """Whether a constructor's ``normalize=`` asks for ``Potential.normalize``:
    True or any number (0 included). A backend array always does; testing its
    truth value instead would fail on a traced normalize under jit."""
    if is_backend_array(normalize):
        return True
    return bool(normalize) or (
        isinstance(normalize, (int, float)) and not isinstance(normalize, bool)
    )


def check_potential_inputs_not_arrays(func):
    """
    Decorator to check inputs and throw TypeError if any of the inputs are arrays for Potentials that do not support array evaluation.

    Parameters
    ----------
    func : function
        Function to be decorated.

    Returns
    -------
    function
        Decorated function.

    Notes
    -----
    - 2017-summer - Written for SpiralArmsPotential - Jack Hong (UBC)
    - 2019-05-23 - Moved to Potential for more general use - Bovy (UofT)

    """

    @wraps(func)
    def func_wrapper(self, R, z, phi, t):
        arrays = [
            x
            for x in (R, z, phi, t)
            if hasattr(x, "shape") and x.shape != () and len(x) > 1
        ]
        # Opt-in escape hatch: a potential whose BACKEND evaluation broadcasts
        # over a trailing node axis (``_backend_accepts_arrays``) may be handed
        # the whole Gauss-Legendre node array, which is what lets the traced
        # surfdens/mass quadratures evaluate it in one vectorised call instead
        # of unrolling one traced call per node. Gated on every array argument
        # being a BACKEND array, so the documented numpy contract -- these
        # methods take scalars -- is unchanged, and so a numpy array cannot
        # reach a potential that dispatches to bare-numpy/scipy internals for
        # non-backend input.
        if arrays and not (
            getattr(self, "_backend_accepts_arrays", False)
            and all(is_backend_array(x) for x in arrays)
        ):
            raise TypeError(
                f"Methods in {self.__class__.__name__} do not accept array inputs. Please input scalars"
            )
        # Migrated scalar-only methods still do real backend arithmetic on the
        # coordinates (xp.cos/sin/isinf/...), which torch rejects on a plain
        # python float under a forced backend. Bring R, z, phi onto the active
        # backend -- but ONLY for backend-compatible potentials, mirroring the
        # ``potential_physical_input`` gate: an unmigrated potential (e.g.
        # AnyAxisymmetricRazorThinDisk) keeps bare-numpy/scipy internals that
        # reject backend arrays, so it must stay on numpy. ``t`` is left
        # untouched (it may be used as a hashable cache key downstream). The
        # numpy path is byte-identical regardless (coerce_coords is an
        # object-identical pass-through when ``xp is numpy``).
        if getattr(self, "_backend_compatible", False):
            xp = get_namespace(R, z, phi)
            R, z, phi = coerce_coords(xp, R, z, phi)
        return func(self, R, z, phi, t)

    # Marker so the mass() numerical-integration dispatch can tell that this
    # potential's force methods are scalar-only and must NOT be fed the whole
    # Gauss-Legendre node array on the backend quadrature path (see
    # _force_accepts_arrays / Potential.mass).
    func_wrapper._galpy_scalar_only = True
    return func_wrapper


def potential_positional_arg(func):
    @wraps(func)
    def wrapper(Pot, /, *args, **kwargs):
        return func(Pot, *args, **kwargs)

    return wrapper


def _quad_needs_backend(xp, *coords):
    """True only when scipy.integrate.quad CANNOT be used: we are inside a trace.

    The backend Gauss-Legendre rule exists here for exactly one reason -- under a
    trace scipy is unusable, so the integral must be built from array ops.
    Outside a trace (numpy, and eager jax/torch alike) scipy is still the better
    tool: it is adaptive, and it calls the integrand node-by-node so scalar-only
    potentials keep working.

    Gating on tracedness rather than on "does this potential accept an array"
    matters because the latter is NOT decidable: `_force_accepts_arrays` sees only
    the top-level type, and a potential that composes or wraps a scalar-only one
    forwards through its own undecorated ``_Rforce`` and so looks array-safe.

    ``under_trace`` and NOT a concreteness probe: under ``torch.compile`` dynamo
    turns ``float(x)`` into a symbolic scalar, so a probe answers "concrete", the
    scipy branch runs inside the compiled region, and the result was silently
    wrong -- AnyAxisymmetricRazorThinDisk's surfdens came back 2.2e-15 instead of
    0.0662, order-dependently. ``under_trace`` asks
    ``torch.compiler.is_compiling()``, which dynamo cannot fool.

    Ask about EVERY coordinate that reaches the integrand, not just the
    integration limit. Gating on ``absz`` alone meant differentiating w.r.t. R
    at fixed z fell into scipy and raised a jax concretization error, while the
    same derivative w.r.t. z worked -- the integrand closes over R, phi and t
    just as much as the limits depend on z.
    """
    if xp is numpy:
        return False
    # under_trace OR grad-tracking: scipy cannot be evaluated at all on a
    # tracer, and silently DETACHES a grad-tracking tensor -- the value stays
    # right while the gradient comes back wrong (surfdens was 23% off in R and
    # 72% in z on eager torch). jax needs no second test: its grad IS a trace.
    return any(under_trace(c) or requires_backend_grad(c) for c in coords)


def _vertical_quad_needs_backend(
    xp, pot, *coords, methods=("_Rforce", "_zforce", "_rforce")
):
    """Whether the vertical surface-density integrals should use the backend rule.

    Under a trace, always -- scipy cannot be evaluated there at all, which is
    what `_quad_needs_backend` decides. Outside one, whenever the namespace is
    not numpy AND ``pot``'s forces broadcast: scipy's adaptive loop calls the
    integrand one scalar node at a time (~1100 calls for a wrapped
    MWPotential2014, ~48 ms each on eager jax), while the backend rule evaluates
    it ONCE on the whole node array. Measured against scipy on eager jax, over 3
    wrapper potentials x 18 (R, |z|, phi):

        mockOffsetMWP14Wrapper          worst 1.6e-14   147 s -> 7 s
        mockRotatedAndTiltedMWP14       worst 4.2e-15   171 s -> 2 s
        mockRotatedTiltedOffsetMWP14    worst 8.4e-16   140 s -> 2 s

    so it is 22-83x faster at the same accuracy, not a precision trade.

    Array-safety is asked in the terms `check_potential_inputs_not_arrays` itself
    uses. That guard rejects an array UNLESS the potential opts in with
    ``_backend_accepts_arrays`` and every array argument is a backend array --
    which is exactly the situation here, since ``xp`` is not numpy. So a
    potential carrying the opt-in is safe to batch even though its methods are
    marked scalar-only for the numpy contract, and asking only
    `_accepts_node_array` would wrongly exclude it: RotateAndTiltWrapper
    decorates all of its force methods and is the wrapper under every one of the
    measurements above.

    Potentials with neither the opt-in nor a scalar-only marker (the common case,
    and every plain analytic potential) broadcast anyway. What is left out is a
    potential that is marked scalar-only AND does not opt in -- e.g.
    AnySphericalPotential, whose force closes over ``scipy.integrate.quad`` with
    a scalar limit -- which keeps scipy, as it must.

    numpy always keeps scipy, so the numpy path is byte-identical. That is
    `_quad_needs_backend`'s OWN first line, so it is asked here rather than
    repeated: duplicating the check would leave the original unreachable.
    """
    return _quad_needs_backend(xp, *coords) or (
        xp is not numpy and _accepts_node_array_on_backend(pot, *methods)
    )


def _accepts_node_array_on_backend(pot, *methods):
    """Whether ``pot`` can be handed the whole node array on a BACKEND path.

    `check_potential_inputs_not_arrays` rejects an array UNLESS the potential
    opts in with ``_backend_accepts_arrays`` and every array argument is a
    backend array. So on a backend path the opt-in OVERRIDES the scalar-only
    marker, which states the numpy contract: RotateAndTiltWrapper decorates all
    of its force methods and still broadcasts here.

    Asking `_accepts_node_array` alone would wrongly exclude exactly those
    potentials -- which is what `Potential.mass` did until it used this.
    """
    return _accepts_node_array(pot, *methods, on_backend=True)


def _force_accepts_arrays(pot):
    """Whether ``pot``'s force methods broadcast over an array of positions.

    The numerical-integration (Gauss' theorem) path of :meth:`Potential.mass`
    used to delegate to ``scipy.integrate.quad``, which calls the force
    integrand node-by-node with scalars. The backend Gauss-Legendre quadrature
    instead calls the integrand ONCE with the whole node array, which breaks for
    potentials whose force methods are scalar-only -- either they raise on an
    array input (those decorated with :func:`check_potential_inputs_not_arrays`,
    e.g. ``DoubleExponentialDiskPotential``) or they silently return a wrong
    value for one (e.g. ``AnySphericalPotential``, whose force closes over
    ``scipy.integrate.quad`` with a scalar upper limit and so collapses an array
    ``r`` to ``r[0]``). For those, ``mass()`` must drive the backend quadrature
    node-by-node (``vectorized=False``); this helper detects them.

    Returns False if the instance carries ``_force_accepts_arrays = False`` or if
    any of its ``_Rforce``/``_zforce``/``_rforce`` carries the scalar-only marker
    set by :func:`check_potential_inputs_not_arrays`; True otherwise.
    """
    return _accepts_node_array(pot, "_Rforce", "_zforce", "_rforce")


def _accepts_node_array(pot, *methods, on_backend=False):
    """Whether ``pot``'s ``methods`` broadcast over an array of positions, for a
    combined potential or a wrapper also whether those of all of its components
    or of the wrapped potential do.

    The marker scan behind `_force_accepts_arrays`, taking the method names as
    an argument so a quadrature over the DENSITY can ask about ``_dens`` rather
    than about the force methods it never calls. For on_backend, see
    `_accepts_node_array_on_backend`.
    """
    from .CompositePotential import CompositePotential
    from .WrapperPotential import WrapperPotential

    if isinstance(pot, CompositePotential):
        return all(_accepts_node_array(p, *methods, on_backend=on_backend) for p in pot)
    if isinstance(pot, WrapperPotential) and not _accepts_node_array(
        pot._pot, *methods, on_backend=on_backend
    ):
        return False
    if on_backend and getattr(pot, "_backend_accepts_arrays", False):
        return True
    if not getattr(pot, "_force_accepts_arrays", True):
        return False
    for name in methods:
        meth = getattr(type(pot), name, None)
        if meth is not None and getattr(meth, "_galpy_scalar_only", False):
            return False
    return True


def _check_potential_list_and_deprecate(Pot):
    if isinstance(Pot, list):
        raise TypeError(
            "Lists of potentials/forces are no longer supported. "
            "Combine potentials with the + operator instead."
        )
    return Pot


def potential_list_of_potentials_input(func):
    """Decorator that raises a TypeError when passed a list of potentials
    (combine potentials with the + operator instead)."""

    @wraps(func)
    def wrapper(Pot, /, *args, **kwargs):
        Pot = _check_potential_list_and_deprecate(Pot)
        return func(Pot, *args, **kwargs)

    return wrapper


class Potential(Force):
    """Top-level class for a potential"""

    def __init__(self, amp=1.0, ro=None, vo=None, amp_units=None):
        """
        Initialize a Potential object.

        Parameters
        ----------
        amp : float, optional
            Amplitude to be applied when evaluating the potential and its forces.
        amp_units : str, optional
            Type of units that `amp` should have if it has units. Possible values are 'mass', 'velocity2', and 'density'.
        ro : float or Quantity, optional
            Physical distance scale (in kpc or as Quantity). Default is from the configuration file.
        vo : float or Quantity, optional
            Physical velocity scale (in km/s or as Quantity). Default is from the configuration file.

        """
        Force.__init__(self, amp=amp, ro=ro, vo=vo, amp_units=amp_units)
        self.dim = 3
        self.isRZ = True
        self.isNonAxi = False
        self.isDissipative = False
        self.isConservative = True
        self.hasC = False
        # Backend-aware compute methods (jax/torch)? Set True on migrated
        # potentials; gates coercion in potential_physical_input.
        self._backend_compatible = False
        self.hasC_dxdv = False
        # hasC_dxdv3d: the FULL 3D Hessian (R2deriv/z2deriv/Rzderiv and, for
        # non-axisymmetric potentials, phi2deriv/Rphideriv/zphideriv) is wired in
        # C, so the 3D variational equations (integrate_dxdv on a 6D orbit) can use
        # the C integrator. hasC_dxdv alone only guarantees the *planar* (2D) dxdv
        # Hessian, which is insufficient for the 3D path. Defaults False; set True
        # only on potentials whose complete 3D Hessian is implemented in C.
        self.hasC_dxdv3d = False
        self.hasC_dens = False
        # Whether the C implementation (if hasC) extends to the planar
        # (z=0) version of this potential obtained through toPlanar/
        # toPlanarPotential; classes with C support that is *not* hooked up
        # in the planar C integrator should set this to False
        self.hasC_planar = True
        return None

    @potential_physical_input
    @physical_conversion("energy", pop=True)
    @backend_input("R", "z", "phi", "t")
    def __call__(self, R, z, phi=0.0, t=0.0, dR=0, dphi=0):
        """
        Evaluate the potential at the specified position and time.

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).
        dR : int, optional
            Order of radial derivative (default: 0).
        dphi : int, optional
            Order of azimuthal derivative (default: 0).

        Returns
        -------
        float or Quantity
            The potential at the specified position and time.

        Notes
        -----
        - 2010-04-16 - Written - Bovy (NYU)

        """
        return self._call_nodecorator(R, z, phi=phi, t=t, dR=dR, dphi=dphi)

    def _call_nodecorator(self, R, z, phi=0.0, t=0.0, dR=0.0, dphi=0):
        if dR == 0 and dphi == 0:
            try:
                rawOut = self._evaluate(R, z, phi=phi, t=t)
            except AttributeError:  # pragma: no cover
                raise PotentialError(
                    "'_evaluate' function not implemented for this potential"
                )
            return (
                scalar_like(rawOut, self._amp) * rawOut
                if rawOut is not None
                else rawOut
            )
        elif dR == 1 and dphi == 0:
            return -self.Rforce(R, z, phi=phi, t=t, use_physical=False)
        elif dR == 0 and dphi == 1:
            return -self.phitorque(R, z, phi=phi, t=t, use_physical=False)
        elif dR == 2 and dphi == 0:
            return self.R2deriv(R, z, phi=phi, t=t, use_physical=False)
        elif dR == 0 and dphi == 2:
            return self.phi2deriv(R, z, phi=phi, t=t, use_physical=False)
        elif dR == 1 and dphi == 1:
            return self.Rphideriv(R, z, phi=phi, t=t, use_physical=False)
        elif dR != 0 or dphi != 0:
            raise NotImplementedError(
                "Higher-order derivatives not implemented for this potential"
            )

    @potential_physical_input
    @physical_conversion("force", pop=True)
    @backend_input("R", "z", "phi", "t")
    def Rforce(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the cylindrical radial force F_R.

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            F_R (R,z,phi,t).

        Notes
        -----
        - 2010-04-16 - Written - Bovy (NYU)

        """
        return self._Rforce_nodecorator(R, z, phi=phi, t=t)

    @potential_physical_input
    @physical_conversion("force", pop=True)
    @backend_input("R", "z", "phi", "t")
    def zforce(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the vertical force F_z.

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            F_z (R,z,phi,t).

        Notes
        -----
        - 2010-04-16 - Written - Bovy (NYU)

        """
        return self._zforce_nodecorator(R, z, phi=phi, t=t)

    @potential_physical_input
    @physical_conversion("energy", pop=True)
    @backend_input("R", "z", "phi", "t")
    def phitorque(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the azimuthal torque.

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            tau_phi(R, z, phi, t).

        Notes
        -----
        - 2010-07-10 - Written - Bovy (NYU)
        """
        return self._phitorque_nodecorator(R, z, phi=phi, t=t)

    @potential_physical_input
    @physical_conversion("forcederivative", pop=True)
    @backend_input("R", "z", "phi", "t")
    def R2deriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the second radial derivative.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Galactocentric azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            d2phi/dR2.

        Notes
        -----
        - 2011-10-09 - Written - Bovy (IAS)

        """
        try:
            out = self._R2deriv(R, z, phi=phi, t=t)
            return scalar_like(out, self._amp) * out
        except AttributeError:  # pragma: no cover
            raise PotentialError(
                "'_R2deriv' function not implemented for this potential"
            )

    @potential_physical_input
    @physical_conversion("forcederivative", pop=True)
    @backend_input("R", "z", "phi", "t")
    def z2deriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the second vertical derivative.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Galactocentric azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            d2phi/dz2.

        Notes
        -----
        - 2012-07-25 - Written - Bovy (IAS@MPIA)

        """
        try:
            out = self._z2deriv(R, z, phi=phi, t=t)
            return scalar_like(out, self._amp) * out
        except AttributeError:  # pragma: no cover
            raise PotentialError(
                "'_z2deriv' function not implemented for this potential"
            )

    @potential_physical_input
    @physical_conversion("energy", pop=True)
    @backend_input("R", "z", "phi", "t")
    def phi2deriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the second azimuthal derivative.

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            d2Phi/dphi2.

        Notes
        -----
        - 2013-09-24 - Written - Bovy (IAS)
        """
        try:
            out = self._phi2deriv(R, z, phi=phi, t=t)
            return scalar_like(out, self._amp) * out
        except AttributeError:  # pragma: no cover
            if self.isNonAxi:
                raise PotentialError(
                    "'_phi2deriv' function not implemented for this non-axisymmetric potential"
                )
            return 0.0

    @potential_physical_input
    @physical_conversion("forcederivative", pop=True)
    @backend_input("R", "z", "phi", "t")
    def Rzderiv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the mixed R,z derivative.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Galactocentric azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            d2phi/dz/dR.

        Notes
        -----
        - 2013-08-26 - Written - Bovy (IAS)

        """
        try:
            out = self._Rzderiv(R, z, phi=phi, t=t)
            return scalar_like(out, self._amp) * out
        except AttributeError:  # pragma: no cover
            raise PotentialError(
                "'_Rzderiv' function not implemented for this potential"
            )

    @potential_physical_input
    @physical_conversion("force", pop=True)
    @backend_input("R", "z", "phi", "t")
    def Rphideriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the mixed radial, azimuthal derivative.

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            d2Phi/dphidR.

        Notes
        -----
        - 2014-06-30 - Written - Bovy (IAS)
        """
        try:
            out = self._Rphideriv(R, z, phi=phi, t=t)
            return scalar_like(out, self._amp) * out
        except AttributeError:  # pragma: no cover
            if self.isNonAxi:
                raise PotentialError(
                    "'_Rphideriv' function not implemented for this non-axisymmetric potential"
                )
            return 0.0

    @potential_physical_input
    @physical_conversion("force", pop=True)
    @backend_input("R", "z", "phi", "t")
    def phizderiv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the mixed azimuthal, vertical derivative.

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            d2Phi/dphidz.

        Notes
        -----
        - 2021-04-30 - Written - Bovy (UofT)

        """
        try:
            out = self._phizderiv(R, z, phi=phi, t=t)
            return scalar_like(out, self._amp) * out
        except AttributeError:  # pragma: no cover
            if self.isNonAxi:
                raise PotentialError(
                    "'_phizderiv' function not implemented for this non-axisymmetric potential"
                )
            return 0.0

    @potential_physical_input
    @physical_conversion("forcederivative", pop=True)
    @backend_input("R", "z", "phi", "t")
    def r2deriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the second spherical radial derivative.

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            d2phi/dr2.

        Notes
        -----
        - 2018-03-21 - Written - Webb (UofT)

        """
        xp = get_namespace(R, z)
        # asarray so torch.sqrt accepts a Python-float radicand (no-op on numpy)
        r = xp.sqrt(xp.asarray(R**2.0 + z**2.0))
        return (
            self.R2deriv(R, z, phi=phi, t=t, use_physical=False) * R / r
            + self.Rzderiv(R, z, phi=phi, t=t, use_physical=False) * z / r
        ) * R / r + (
            self.Rzderiv(R, z, phi=phi, t=t, use_physical=False) * R / r
            + self.z2deriv(R, z, phi=phi, t=t, use_physical=False) * z / r
        ) * z / r

    @potential_physical_input
    @physical_conversion("density", pop=True)
    @backend_input("R", "z", "phi", "t")
    def dens(self, R, z, phi=0.0, t=0.0, forcepoisson=False):
        """
        Evaluate the density rho(R,z,t).

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).
        forcepoisson : bool, optional
            If True, calculate the density through the Poisson equation, even if an explicit expression for the density exists (default: False).

        Returns
        -------
        float or Quantity
            rho (R,z,phi,t).

        Notes
        -----
        - 2010-08-08 - Written - Bovy (NYU)
        - 2018-03-21 - Modified - Webb (UofT)

        """
        return self._dens_nodecorator(R, z, phi=phi, t=t, forcepoisson=forcepoisson)

    def _quantities_nodecorator(self, R, z, phi=0.0, t=0.0, *, which):
        """Raw values of the quantities named in which ("Phi", "Rforce",
        "phitorque", "zforce", "R2deriv", "Rzderiv", "z2deriv", "phi2deriv",
        "Rphideriv", "phizderiv") at once, for internal use: those the class's
        _quantities returns (amp-free, from one shared evaluation), the others
        from the separate methods. Looked up on the class, as
        _cyl_forces_nodecorator"""
        shared = (
            self._quantities(R, z, phi=phi, t=t, which=which)
            if getattr(type(self), "_quantities", None) is not None
            else {}
        )
        return tuple(
            (
                scalar_like(shared[name], self._amp) * shared[name]
                if name in shared
                else self._quantity_separate(name, R, z, phi, t)
            )
            for name in which
        )

    def _quantity_separate(self, name, R, z, phi, t):
        # the value _evaluatePotentials, _evaluate*forces or evaluate*derivs
        # (use_physical=False) gives
        if name == "Phi":
            return self._call_nodecorator(R, z, phi=phi, t=t)
        if name in ("Rforce", "phitorque", "zforce"):
            return getattr(self, f"_{name}_nodecorator")(R, z, phi=phi, t=t)
        return getattr(self, name)(R, z, phi=phi, t=t, use_physical=False)

    def _dens_nodecorator(self, R, z, phi=0.0, t=0.0, forcepoisson=False):
        """Raw, undecorated density for internal use, like ``_call_nodecorator``
        and the ``_*force_nodecorator`` family. An internal per-step caller (the
        dissipative friction forces) must not re-enter the unit-parsing /
        backend-coercion decorator stack on every force evaluation."""
        try:
            if forcepoisson:
                raise AttributeError  # Hack!
            out = self._dens(R, z, phi=phi, t=t)
            return scalar_like(out, self._amp) * out
        except AttributeError:
            # Use the Poisson equation to get the density
            return (
                (
                    -self.Rforce(R, z, phi=phi, t=t, use_physical=False) / R
                    + self.R2deriv(R, z, phi=phi, t=t, use_physical=False)
                    + self.phi2deriv(R, z, phi=phi, t=t, use_physical=False) / R**2.0
                    + self.z2deriv(R, z, phi=phi, t=t, use_physical=False)
                )
                / 4.0
                / numpy.pi
            )

    @potential_physical_input
    @physical_conversion("surfacedensity", pop=True)
    @backend_input("R", "z", "phi", "t")
    def surfdens(self, R, z, phi=0.0, t=0.0, forcepoisson=False):
        """
        Evaluate the surface density Sigma(R,z,phi,t) = int_{-z}^{+z} dz' rho(R,z',phi,t).

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float, Quantity, or None
            Vertical height; the integral runs over ``[-z, z]``. Pass ``None`` for
            the whole line, ``int_{-inf}^{+inf}``. ``None`` rather than ``inf``
            because the choice must be structural: under a jax/torch trace the
            magnitude of a ``z=inf`` argument is not inspectable, so asking for the
            whole line by value cannot work there (it yields NaN).
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).
        forcepoisson : bool, optional
            If True, calculate the surface density through the Poisson equation, even if an explicit expression for the surface density exists (default: False). Ignored when ``z is None``, which always integrates the density directly.

        Returns
        -------
        float or Quantity
            Sigma(R,z,phi,t).

        Notes
        -----
        - 2018-08-19 - Written - Bovy (UofT)
        - 2021-04-19 - Adjusted for non-z-symmetric densities - Bovy (UofT)

        """
        if z is None:
            # Whole line, Sigma(R) = int_{-inf}^{+inf} rho dz'. This is a
            # STRUCTURAL request -- ``z is None`` is decided on a Python object,
            # never on a value -- which is the point: under a trace the magnitude
            # of a ``z=inf`` argument is unknowable, so asking for the whole line
            # by value cannot work. Integrating the density directly also avoids
            # the +-inf boundary terms the Poisson route below would need.
            xp = get_namespace(R, phi, t)
            if xp is numpy:  # same scipy call the z=inf spelling makes: identical
                return (
                    self._amp
                    * integrate.quad(
                        lambda x: self._dens(R, x, phi=phi, t=t),
                        -numpy.inf,
                        numpy.inf,
                    )[0]
                )
            out = _bquad.symmetric_quad(
                xp,
                lambda x: self._dens(
                    _bquad.node_axis(R), x, phi=_bquad.node_axis(phi), t=t
                ),
                numpy.inf,  # a local constant, so concrete even inside a trace
            )
            return scalar_like(out, self._amp) * out
        try:
            if forcepoisson:
                raise AttributeError  # Hack!
            out = self._surfdens(R, z, phi=phi, t=t)
            return scalar_like(out, self._amp) * out
        except AttributeError:
            return self._surfdens_poisson(R, z, phi=phi, t=t)

    def _surfdens_poisson(self, R, z, phi=0.0, t=0.0):
        """Surface density from the Poisson equation.

        Split out of ``surfdens`` so a composite can delegate it component-wise
        (every term below is additive over the components), the same way
        ``CompositePotential._surfdens`` delegates the direct route.
        """
        xp = get_namespace(R, z, phi, t)

        def poisson_integrand(Rv, pv):
            return lambda x: (
                -self.Rforce(Rv, x, phi=pv, t=t, use_physical=False) / Rv
                + self.R2deriv(Rv, x, phi=pv, t=t, use_physical=False)
                + self.phi2deriv(Rv, x, phi=pv, t=t, use_physical=False) / Rv**2.0
            )

        # numpy.fabs on a backend array emits a NumPy 2 __array_wrap__
        # DeprecationWarning, which the coverage shard turns into an error.
        absz = numpy.fabs(z) if xp is numpy else xp.abs(z)
        if not _vertical_quad_needs_backend(xp, self, absz, R, phi, t):
            # epsabs=0 so the criterion is purely RELATIVE. quad's default
            # epsabs=1.49e-8 is ABSOLUTE, so a vertical integral whose own value is
            # at or below ~1e-8 in internal units passes the absolute test on the
            # first crude estimate and returns success while being ~1e-5 wrong --
            # MWPotential2014[0] at R=1, |z|=5 integrates to 8.2e-9 and came back
            # 9.6e-6 relative off.
            inner = integrate.quad(poisson_integrand(R, phi), -absz, absz, epsabs=0.0)[
                0
            ]
        else:
            # Fixed-order GL over the whole [-z, z] needs an order that grows
            # with the range (n=100 is only 3.7e-4 at |z|=10). Splitting at the
            # mid-plane and clustering nodes toward the split puts them where a
            # decaying integrand has its mass, and does so RELATIVE to the
            # range, so one node count holds at every |z|.
            # [..., None] so R/phi broadcast against the trailing node axis
            # (0-d becomes (1,), which broadcasts either way).
            inner = _bquad.symmetric_quad(
                xp,
                poisson_integrand(_bquad.node_axis(R), _bquad.node_axis(phi)),
                absz,
                interior_point=self._vertical_quad_interior(xp, R, absz, phi, t),
            )
        return (
            (
                -self.zforce(R, absz, phi=phi, t=t, use_physical=False)
                + self.zforce(R, -absz, phi=phi, t=t, use_physical=False)
                + inner
            )
            / 4.0
            / numpy.pi
        )

    def _vertical_quad_split(self, R, phi=0.0, t=0.0):
        """z at which this potential's mid-plane crosses the vertical line at
        (R, phi) -- where the vertical quadratures below should split.

        Zero unless a subclass displaces or tilts its structure relative to
        z = 0; see ``RotateAndTiltWrapperPotential``.
        """
        return 0.0

    def _vertical_quad_interior(self, xp, R, absz, phi, t):
        """``_vertical_quad_split`` clamped into the integration range.

        A split outside ``[-|z|, |z|]`` would invert a panel, and clamping it to
        the boundary is worse than useless: that degenerates one panel to zero
        width and throws away the clustering entirely. Measured on the tilted
        (near edge-on) wrappers, where the crossing runs off to large |z|,
        clamping cost 2-6x accuracy versus just splitting at 0. So fall back to
        0 whenever the mid-plane does not actually cross the interval.
        """
        c = self._vertical_quad_split(R, phi=phi, t=t)
        # Ordinary potentials keep the literal 0.0 they used before this hook
        # existed, so their quadrature is untouched.
        if isinstance(c, float) and c == 0.0:
            return 0.0
        # xp.where, not a Python branch: c is traced. Both arms are finite, so
        # there is no dead-branch NaN to poison reverse-mode AD.
        return xp.where((c > -absz) & (c < absz), c, 0.0)

    def _surfdens(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the surface density for this potential.

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity
            Vertical height.
        phi : float or Quantity, optional
            Azimuth (default: 0.0).
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            The surface density.

        Notes
        -----
        - 2018-08-19 - Written - Bovy (UofT).
        - 2021-04-19 - Adjusted for non-z-symmetric densities by Bovy (UofT).

        """
        # Same dual path as the Poisson branch of surfdens(): numpy keeps scipy
        # (byte-identical), a backend takes the split-at-the-mid-plane,
        # node-clustered GL rule so it traces and stays accurate at large |z|.
        # Scalar-only densities keep scipy either way -- they reject the node
        # array. The split matters far more here than in the Poisson branch:
        # this integrand is the density, which for a displaced disk is sharply
        # peaked off z=0 (6.4e-2 error vs 1.8e-4) -- see _vertical_quad_split.
        xp = get_namespace(R, z, phi, t)
        absz = numpy.fabs(z) if xp is numpy else xp.abs(z)
        if not _vertical_quad_needs_backend(
            xp, self, absz, R, phi, t, methods=("_dens",)
        ):
            # epsabs=0: purely RELATIVE, see the Poisson branch above.
            # MWPotential2014[0] at R=1, |z|=5 integrates to 8.2e-9 and came back
            # 9.6e-6 relative off under quad's default absolute tolerance.
            return integrate.quad(
                lambda x: self._dens(R, x, phi=phi, t=t), -absz, absz, epsabs=0.0
            )[0]
        return _bquad.symmetric_quad(
            xp,
            lambda x: self._dens(
                _bquad.node_axis(R), x, phi=_bquad.node_axis(phi), t=t
            ),
            absz,
            interior_point=self._vertical_quad_interior(xp, R, absz, phi, t),
        )

    @potential_physical_input
    @physical_conversion("mass", pop=True)
    @backend_input("R", "z", "t")
    def mass(self, R, z=None, t=0.0, forceint=False):
        """
        Evaluate the mass enclosed.

        Parameters
        ----------
        R : float or Quantity
            Cylindrical Galactocentric radius.
        z : float or Quantity, optional
            Vertical height up to which to integrate (default: None).
        t : float or Quantity, optional
            Time (default: 0.0).
        forceint : bool, optional
            If True, calculate the mass through integration of the density, even if an explicit expression for the mass exists (default: False).

        Returns
        -------
        float or Quantity
            Mass enclosed within the spherical shell with radius R if z is None else mass in the slab <R and between -z and z; except: potentials inheriting from EllipsoidalPotential, which if z is None return the mass within the ellipsoidal shell with semi-major axis R.

        Notes
        -----
        - 2014-01-29 - Written - Bovy (IAS)
        - 2019-08-15 - Added spherical warning - Bovy (UofT)
        - 2021-03-15 - Changed to integrate to spherical shell for z is None slab otherwise - Bovy (UofT)
        - 2021-03-18 - Switched to using Gauss' theorem - Bovy (UofT)

        """
        from .EllipsoidalPotential import EllipsoidalPotential

        if self.isNonAxi and not isinstance(self, EllipsoidalPotential):
            raise NotImplementedError(
                "mass for non-axisymmetric potentials that are not EllipsoidalPotentials is not currently supported"
            )
        if self.isNonAxi and isinstance(self, EllipsoidalPotential) and not z is None:
            raise NotImplementedError(
                "mass for EllipsoidalPotentials is not currently supported for z != None"
            )
        if not z is None:  # Make sure z is positive, bc we integrate from -z to z
            # asarray so torch.abs accepts a Python-float z; stays differentiable, no-op on numpy
            xp_z = get_namespace(z)
            z = xp_z.abs(xp_z.asarray(z))
        try:
            if forceint:
                raise AttributeError  # Hack!
            out = self._mass(R, z=z, t=t)
            return scalar_like(out, self._amp) * out
        except AttributeError:
            # Use numerical integration to get the mass, using Gauss' theorem.
            # numpy -> backend.quadrature.quad delegates to scipy.integrate.quad
            # (byte-identical); a jax/torch R/z routes to fixed-order Gauss-
            # Legendre, so the mass differentiates w.r.t. R, z, and the potential
            # parameters. xp.cos/sin == numpy.cos/sin on the numpy path.
            from ..backend.quadrature import quad as _bk_quad

            # Scalar-only potentials (force raises on / silently mishandles an
            # array, e.g. AnySphericalPotential) must drive the backend
            # Gauss-Legendre quadrature node-by-node, like scipy.integrate.quad
            # does on the numpy path. `vectorized` is documented as ignored on
            # the numpy (scipy) path, so this is byte-identical there.
            #
            # Ask in the BACKEND's terms: a potential that opts in with
            # `_backend_accepts_arrays` broadcasts here even though its methods
            # carry the numpy-contract scalar-only marker. `_force_accepts_arrays`
            # says False for those, so mass() was driving DoubleExponentialDisk
            # node-by-node for nothing -- 0.62 s vs 0.08 s on eager jax, same
            # value to 12 digits.
            _vec = _accepts_node_array_on_backend(self, "_Rforce", "_zforce", "_rforce")
            xp = get_namespace(R) if z is None else get_namespace(R, z)
            if z is None and xp is not numpy:  # Within spherical shell, backend
                # Split at the midplane, nodes clustered there: a flattened
                # density peaks at theta=pi/2 with width ~b/R, which one GL panel
                # over [0, pi] missed by 8e-6 (MiyamotoNagai, R=50); this is 4e-13.
                # node_axis lets an array R broadcast against the nodes.
                Rn = _bquad.node_axis(R)

                def _integrand_at(theta, RR):
                    return self.rforce(
                        RR * xp.sin(theta),
                        RR * xp.cos(theta),
                        t=t,
                        use_physical=False,
                    ) * xp.sin(theta)

                # closures, not a tensor default argument: dynamo guards a
                # default by identity and recompiled every call under --jit
                if _vec:
                    _f = lambda th: _integrand_at(th, Rn)
                else:  # scalar-only force: node by node
                    _f = lambda th: xp.stack(
                        [_integrand_at(th[..., i], R) for i in range(th.shape[-1])],
                        axis=-1,
                    )
                return (
                    -(R**2.0)
                    * _bquad.transformed_quad(
                        xp,
                        _f,
                        0.0,
                        numpy.pi,
                        n=_bquad._QUAD_N // 2,
                        interior_point=numpy.pi / 2.0,
                        device=device_of(R),
                    )
                    / 2.0
                )
            elif z is None:  # Within spherical shell

                def _integrand(theta):
                    tz = R * xp.cos(theta)
                    tR = R * xp.sin(theta)
                    return self.rforce(tR, tz, t=t, use_physical=False) * xp.sin(theta)

                # numpy R -> 0-d numpy limits -> scipy (byte-identical)
                lo = xp.asarray(0.0)
                hi = xp.asarray(numpy.pi)
                return -(R**2.0) * _bk_quad(_integrand, lo, hi, vectorized=_vec) / 2.0
            else:  # Within disk at <R, -z --> z
                return -R * _bk_quad(
                    lambda x: self.Rforce(R, x, t=t, use_physical=False),
                    -z,
                    z,
                    vectorized=_vec,
                ) / 2.0 - _bk_quad(
                    lambda x: x * self.zforce(x, z, t=t, use_physical=False),
                    0.0,
                    R,
                    vectorized=_vec,
                )

    @physical_conversion("position", pop=True)
    def rhalf(self, t=0.0, INF=numpy.inf):
        """
        Calculate the half-mass radius, the radius of the spherical shell that contains half the total mass.

        Parameters
        ----------
        t : float or Quantity, optional
            Time (default: 0.0).
        INF : float or Quantity, optional
            Radius at which the total mass is calculated (default: numpy.inf).

        Returns
        -------
        float or Quantity
            Half-mass radius.

        Notes
        -----
        - 2021-03-18 - Written - Bovy (UofT)

        """
        return rhalf(self, t=t, INF=INF, use_physical=False)

    @potential_physical_input
    @physical_conversion("time", pop=True)
    @backend_input("R", "t")
    def tdyn(self, R, t=0.0):
        """
        Calculate the dynamical time from tdyn^2 = 3pi/[G<rho>]

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        t : float or Quantity, optional
            Time (default: 0.0).

        Returns
        -------
        float or Quantity
            Dynamical time.

        Notes
        -----
        - 2021-03-18 - Written - Bovy (UofT)

        """
        xp = get_namespace(R)
        return 2.0 * numpy.pi * R * xp.sqrt(R / self.mass(R, use_physical=False))

    @physical_conversion("mass", pop=False)
    def mvir(
        self,
        H=70.0,
        Om=0.3,
        t=0.0,
        overdens=200.0,
        wrtcrit=False,
        forceint=False,
        ro=None,
        vo=None,
        use_physical=False,
    ):  # use_physical necessary bc of pop=False, does nothing inside
        """
        Calculate the virial mass.

        Parameters
        ----------
        H : float, optional
            Hubble constant in km/s/Mpc (default: 70).
        Om : float, optional
            Omega matter (default: 0.3).
        overdens : float, optional
            Overdensity which defines the virial radius (default: 200).
        wrtcrit : bool, optional
            If True, the overdensity is wrt the critical density rather than the mean matter density (default: False).
        ro : float or Quantity, optional
            Distance scale in kpc (default: object-wide, which if not set is 8 kpc).
        vo : float or Quantity, optional
            Velocity scale in km/s (default: object-wide, which if not set is 220 km/s).
        forceint : bool, optional
            If True, calculate the mass through integration of the density, even if an explicit expression for the mass exists.

        Returns
        -------
        float or Quantity
            M(<rvir).

        Notes
        -----
        - 2014-09-12 - Written - Bovy (IAS)

        """
        if ro is None:
            ro = self._ro
        if vo is None:
            vo = self._vo
        # Evaluate the virial radius
        try:
            rvir = self.rvir(
                H=H,
                Om=Om,
                t=t,
                overdens=overdens,
                wrtcrit=wrtcrit,
                use_physical=False,
                ro=ro,
                vo=vo,
            )
        except AttributeError:
            raise AttributeError(
                "This potential does not have a '_scale' defined to base the concentration on or does not support calculating the virial radius"
            )
        return self.mass(rvir, t=t, forceint=forceint, use_physical=False, ro=ro, vo=vo)

    def normalize(self, norm):
        """
        Normalize a potential in such a way that vc(R=1,z=0)=1., or a fraction of this.

        Parameters
        ----------
        norm : float
            Normalize such that Rforce(R=1,z=0) is such that it is 'norm' of the force necessary to make vc(R=1,z=0)=1 (if True, norm=1).

        Returns
        -------
        None

        Notes
        -----
        - 2010-07-10 - Written - Bovy (NYU)

        """
        # a backend parameter: R=1 on its namespace (numpy cannot take it)
        (R,) = coerce_coords(_pot_grad_namespace(self, any_backend=True) or numpy, 1.0)
        # abs() (via __abs__) is backend-agnostic and byte-identical to the old
        # numpy.fabs on the numpy scalar Rforce returns.
        self._amp = self._amp * (norm / abs(self.Rforce(R, 0.0, use_physical=False)))
        params_changed(self)  # a differentiated norm makes _amp one

    def toPlanar(self):
        """
        Convert a 3D potential into a planar potential in the mid-plane.

        Returns
        -------
        planarPotential
        """
        from ..potential import toPlanarPotential

        return toPlanarPotential(self)

    def toVertical(self, R, phi=None, t0=0.0):
        """
        Convert a 3D potential into a linear (vertical) potential at R.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius at which to create the vertical potential.
        phi : float or Quantity, optional
            Galactocentric azimuth at which to create the vertical potential; required for non-axisymmetric potential.
        t0 : float or Quantity, optional
            Time at which to create the vertical potential (default: 0.0)

        Returns
        -------
        linear (vertical) potential : function
            Phi(z,phi,t) = Phi(R,z,phi,t)-Phi(R,0.,phi0,t0) where phi0 and t0 are the phi and t inputs.
        """
        from ..potential import toVerticalPotential

        return toVerticalPotential(self, R, phi=phi, t0=t0)

    def plot(
        self,
        t=0.0,
        rmin=0.0,
        rmax=1.5,
        nrs=21,
        zmin=-0.5,
        zmax=0.5,
        nzs=21,
        effective=False,
        Lz=None,
        phi=None,
        xy=False,
        xrange=None,
        yrange=None,
        justcontours=False,
        levels=None,
        cntrcolors=None,
        ncontours=21,
        savefilename=None,
        **kwargs,
    ):
        """
        Plot the potential.

        Parameters
        ----------
        t : float, optional
            Time to plot potential at. Default is 0.0.
        rmin : float or Quantity, optional
            Minimum R. Default is 0.0.
        rmax : float or Quantity, optional
            Maximum R. Default is 1.5.
        nrs : int, optional
            Grid in R. Default is 21.
        zmin : float or Quantity, optional
            Minimum z. Default is -0.5.
        zmax : float or Quantity, optional
            Maximum z. Default is 0.5.
        nzs : int, optional
            Grid in z. Default is 21.
        phi : float or Quantity, optional
            Azimuth to use for non-axisymmetric potentials. Default is None.
        xy : bool, optional
            If True, plot the potential in X-Y. Default is False.
        effective : bool, optional
            If True, plot the effective potential Phi + Lz^2/2/R^2. Default is False.
        Lz : float or Quantity, optional
            Angular momentum to use for the effective potential when effective=True. Default is None.
        justcontours : bool, optional
            If True, just plot contours. Default is False.
        savefilename : str, optional
            Save to or restore from this savefile (pickle). Default is None.
        xrange : list, optional
            Can be specified independently from rmin, zmin, etc. Default is None.
        yrange : list, optional
            Can be specified independently from rmin, zmin, etc. Default is None.
        levels : list, optional
            Contours to plot. Default is None.
        cntrcolors : str or list, optional
            Colors of the contours (single color or array with length ncontours). Default is None.
        ncontours : int, optional
            Number of contours when levels is None. Default is 21.
        **kwargs : dict, optional
            Any additional keyword arguments are passed to `galpy.util.plot.dens2d`.

        Returns
        -------
        galpy.util.plot.dens2d return value

        Notes
        -----
        - 2010-07-09 - Written - Bovy (NYU)
        - 2014-04-08 - Added effective= - Bovy (IAS)
        - 2024-07-09 - Propagate other plotting keywords - Bovy (UofT)

        """
        return plotPotentials(
            self,
            t=t,
            rmin=rmin,
            rmax=rmax,
            nrs=nrs,
            zmin=zmin,
            zmax=zmax,
            nzs=nzs,
            phi=phi,
            xy=xy,
            effective=effective,
            Lz=Lz,
            xrange=xrange,
            yrange=yrange,
            justcontours=justcontours,
            levels=levels,
            cntrcolors=cntrcolors,
            ncontours=ncontours,
            savefilename=savefilename,
            **kwargs,
        )

    def plotDensity(
        self,
        t=0.0,
        rmin=0.0,
        rmax=1.5,
        nrs=21,
        zmin=-0.5,
        zmax=0.5,
        nzs=21,
        phi=None,
        xy=False,
        ncontours=21,
        savefilename=None,
        aspect=None,
        log=False,
        justcontours=False,
        **kwargs,
    ):
        """
        Plot the density of this potential.

        Parameters
        ----------
        t : float, optional
            Time to plot potential at.
        rmin : float or Quantity, optional
            Minimum R. If `xy` is True, this is `xmin`.
        rmax : float or Quantity, optional
            Maximum R. If `xy` is True, this is `ymax`.
        nrs : int, optional
            Grid in R.
        zmin : float or Quantity, optional
            Minimum z. If `xy` is True, this is `ymin`.
        zmax : float or Quantity, optional
            Maximum z. If `xy` is True, this is `ymax`.
        nzs : int, optional
            Grid in z.
        phi : float, optional
            Azimuth to use for non-axisymmetric potentials.
        xy : bool, optional
            If True, plot the density in X-Y.
        ncontours : int, optional
            Number of contours.
        justcontours : bool, optional
            If True, just plot contours.
        savefilename : str, optional
            Save to or restore from this savefile (pickle).
        log : bool, optional
            If True, plot the log density.

        Returns
        -------
        None

        Notes
        -----
        - 2014-01-05 - Written - Bovy (IAS)

        """
        return plotDensities(
            self,
            rmin=rmin,
            rmax=rmax,
            nrs=nrs,
            zmin=zmin,
            zmax=zmax,
            nzs=nzs,
            phi=phi,
            xy=xy,
            t=t,
            ncontours=ncontours,
            savefilename=savefilename,
            justcontours=justcontours,
            aspect=aspect,
            log=log,
            **kwargs,
        )

    def plotSurfaceDensity(
        self,
        t=0.0,
        z=numpy.inf,
        xmin=0.0,
        xmax=1.5,
        nxs=21,
        ymin=-0.5,
        ymax=0.5,
        nys=21,
        ncontours=21,
        savefilename=None,
        aspect=None,
        log=False,
        justcontours=False,
        **kwargs,
    ):
        """
        Plot the surface density of this potential.

        Parameters
        ----------
        t : float, optional
            Time to plot potential at.
        z : float or Quantity, optional
            Height between which to integrate the density (from -z to z).
        xmin : float or Quantity, optional
            Minimum x.
        xmax : float or Quantity, optional
            Maximum x.
        nxs : int, optional
            Grid in x.
        ymin : float or Quantity, optional
            Minimum y.
        ymax : float or Quantity, optional
            Maximum y.
        nys : int, optional
            Grid in y.
        ncontours : int, optional
            Number of contours.
        justcontours : bool, optional
            If True, just plot contours.
        savefilename : str, optional
            Save to or restore from this savefile (pickle).
        log : bool, optional
            If True, plot the log density.
        **kwargs : dict, optional
            Any additional keyword arguments are passed to `galpy.util.plot.dens2d`.

        Returns
        -------
        None

        Notes
        -----
        - 2020-08-19 - Written - Bovy (UofT)

        """
        return plotSurfaceDensities(
            self,
            xmin=xmin,
            xmax=xmax,
            nxs=nxs,
            ymin=ymin,
            ymax=ymax,
            nys=nys,
            t=t,
            z=z,
            ncontours=ncontours,
            savefilename=savefilename,
            justcontours=justcontours,
            aspect=aspect,
            log=log,
            **kwargs,
        )

    @potential_physical_input
    @physical_conversion("velocity", pop=True)
    @backend_input("R", "phi", "t")
    def vcirc(self, R, phi=None, t=0.0):
        """
        Calculate the circular velocity at R in this potential.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        phi : float, optional
            Azimuth to use for non-axisymmetric potentials.
        t : float or Quantity, optional
            Time.

        Returns
        -------
        float or Quantity
            Circular rotation velocity.

        Notes
        -----
        - 2011-10-09 - Written - Bovy (IAS)
        - 2016-06-15 - Added phi= keyword for non-axisymmetric potential - Bovy (UofT)

        """
        F = self.Rforce(R, 0.0, phi=phi, t=t, use_physical=False)
        # a backend force at a Python-float R (a differentiated parameter) is
        # data too; asarray so torch.sqrt accepts a numpy-scalar radicand
        xp = prefer_backend_namespace(R, F)
        return xp.sqrt(xp.asarray(R * -F))

    @potential_physical_input
    @physical_conversion("frequency", pop=True)
    @backend_input("R", "phi", "t")
    def dvcircdR(self, R, phi=None, t=0.0):
        """
        Calculate the derivative of the circular velocity at R with respect to R in this potential.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        phi : float, optional
            Azimuth to use for non-axisymmetric potentials.
        t : float or Quantity, optional
            Time. Default: 0.0

        Returns
        -------
        float or Quantity
            Derivative of the circular rotation velocity with respect to R.

        Notes
        -----
        - 2013-01-08 - Written - Bovy (IAS)
        - 2016-06-28 - Added phi= keyword for non-axisymmetric potential - Bovy (UofT)

        """
        return (
            0.5
            * (
                -self.Rforce(R, 0.0, phi=phi, t=t, use_physical=False)
                + R * self.R2deriv(R, 0.0, phi=phi, t=t, use_physical=False)
            )
            / self.vcirc(R, phi=phi, t=t, use_physical=False)
        )

    @potential_physical_input
    @physical_conversion("frequency", pop=True)
    @backend_input("R", "t")
    def omegac(self, R, t=0.0):
        """
        Calculate the circular angular speed at R in this potential.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        t : float or Quantity, optional
            Time. Default: 0.0

        Returns
        -------
        float or Quantity
            Circular angular speed.

        Notes
        -----
        - 2011-10-09 - Written - Bovy (IAS)

        """
        xp = get_namespace(R)
        return xp.sqrt(-self.Rforce(R, 0.0, t=t, use_physical=False) / R)

    @potential_physical_input
    @physical_conversion("frequency", pop=True)
    @backend_input("R", "t")
    def epifreq(self, R, t=0.0):
        """
        Calculate the epicycle frequency at R in this potential.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        t : float or Quantity, optional
            Time. Default: 0.0

        Returns
        -------
        float or Quantity
            Epicycle frequency.

        Notes
        -----
        - 2011-10-09 - Written - Bovy (IAS)

        """
        xp = get_namespace(R)
        return xp.sqrt(
            self.R2deriv(R, 0.0, t=t, use_physical=False)
            - 3.0 / R * self.Rforce(R, 0.0, t=t, use_physical=False)
        )

    @potential_physical_input
    @physical_conversion("frequency", pop=True)
    @backend_input("R", "t")
    def verticalfreq(self, R, t=0.0):
        """
        Calculate the vertical frequency at R in this potential.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        t : float or Quantity, optional
            Time. Default: 0.0

        Returns
        -------
        float or Quantity
            Vertical frequency.

        Notes
        -----
        - 2012-07-25 - Written - Bovy (IAS@MPIA)

        """
        xp = get_namespace(R)
        return xp.sqrt(self.z2deriv(R, 0.0, t=t, use_physical=False))

    @physical_conversion("position", pop=True)
    def lindbladR(self, OmegaP, m=2, t=0.0, **kwargs):
        """
        Calculate the radius of a Lindblad resonance.

        Parameters
        ----------
        OmegaP : float or Quantity
            Pattern speed.
        m : int or str, optional
            Order of the resonance (as in m(O-Op)=kappa (negative m for outer)).
            Use m='corotation' for corotation.
            Default: 2.
        t : float or Quantity, optional
            Time. Default: 0.0.
        **kwargs: dict, optional
            Additional parameters passed to scipy.optimize.brentq.

        Returns
        -------
        float or Quantity or None
            Radius of Lindblad resonance. None if there is no resonance.

        Notes
        -----
        - 2011-10-09 - Written - Bovy (IAS)

        """
        OmegaP = conversion.parse_frequency(OmegaP, ro=self._ro, vo=self._vo)
        return lindbladR(self, OmegaP, m=m, t=t, use_physical=False, **kwargs)

    @potential_physical_input
    @physical_conversion("velocity", pop=True)
    @backend_input("R", "t")
    def vesc(self, R, t=0.0):
        """
        Calculate the escape velocity at R for this potential.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        t : float or Quantity, optional
            Time. Default: 0.0.

        Returns
        -------
        float or Quantity
            Escape velocity.

        Notes
        -----
        - 2011-10-09 - Written - Bovy (IAS)

        """
        xp = get_namespace(R)
        return xp.sqrt(
            2.0
            * (
                self(_INF, 0.0, t=t, use_physical=False)
                - self(R, 0.0, t=t, use_physical=False)
            )
        )

    @physical_conversion("position", pop=True)
    def rl(self, lz, t=0.0):
        """
        Calculate the radius of a circular orbit of Lz.

        Parameters
        ----------
        lz : float or Quantity
            Angular momentum.
        t : float or Quantity, optional
            Time. Default: 0.0.

        Returns
        -------
        float or Quantity
            Radius.

        Notes
        -----
        - 2012-07-30 - Written - Bovy (IAS@MPIA)
        - An efficient way to call this function on many objects is provided as the Orbit method rguiding.

        See Also
        --------
        galpy.orbit.Orbit.rguiding
        """
        lz = conversion.parse_angmom(lz, ro=self._ro, vo=self._vo)
        return rl(self, lz, t=t, use_physical=False)

    @physical_conversion("position", pop=True)
    def rE(self, E, t=0.0):
        """
        Calculate the radius of a circular orbit with energy E.

        Parameters
        ----------
        E : float or Quantity
            Energy.
        t : float or Quantity, optional
            Time. Default: 0.0.

        Returns
        -------
        float or Quantity
            Radius.

        Notes
        -----
        - 2022-04-06 - Written - Bovy (UofT)
        - An efficient way to call this function on many objects is provided as the Orbit method rE.

        See Also
        --------
        galpy.orbit.Orbit.rE
        """
        E = conversion.parse_energy(E, ro=self._ro, vo=self._vo)
        return rE(self, E, t=t, use_physical=False)

    @physical_conversion("action", pop=True)
    def LcE(self, E, t=0.0):
        """
        Calculate the angular momentum of a circular orbit with energy E.

        Parameters
        ----------
        E : float or Quantity
            Energy.
        t : float or Quantity, optional
            Time. Default: 0.0.

        Returns
        -------
        float or Quantity
            Lc(E).

        Notes
        -----
        - 2022-04-06 - Written - Bovy (UofT).

        """
        E = conversion.parse_energy(E, ro=self._ro, vo=self._vo)
        return LcE(self, E, t=t, use_physical=False)

    @potential_physical_input
    @physical_conversion("dimensionless", pop=True)
    @backend_input("R", "z", "t")
    def flattening(self, R, z, t=0.0):
        """
        Calculate the potential flattening, defined as sqrt(fabs(z/R F_R/F_z))

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius.
        z : float or Quantity
            Height.
        t : float or Quantity, optional
            Time. Default: 0.0.

        Returns
        -------
        float or Quantity
            Flattening.

        Notes
        -----
        - 2012-09-13 - Written - Bovy (IAS)

        """
        xp = get_namespace(R, z)
        return xp.sqrt(
            xp.abs(
                z
                / R
                * self.Rforce(R, z, t=t, use_physical=False)
                / self.zforce(R, z, t=t, use_physical=False)
            )
        )

    @physical_conversion("velocity", pop=True)
    def vterm(self, l, t=0.0, deg=True):
        """
        Calculate the terminal velocity at l in this potential.

        Parameters
        ----------
        l : float or Quantity
            Galactic longitude [deg/rad; can be Quantity).
        t : float or Quantity, optional
            Time. Default: 0.0.
        deg : bool, optional
            If True (default), l in deg.

        Returns
        -------
        float or Quantity
            Terminal velocity.

        Notes
        -----
        - 2013-05-31 - Written - Bovy (IAS).

        """
        if _APY_LOADED and isinstance(l, units.Quantity):
            l = conversion.parse_angle(l)
            deg = False
        xp = get_namespace(l)
        (l,) = coerce_coords(xp, l)
        if deg:
            sinl = xp.sin(l / 180.0 * numpy.pi)
        else:
            sinl = xp.sin(l)
        return sinl * (
            self.omegac(xp.abs(sinl), t=t, use_physical=False)
            - self.omegac(1.0, t=t, use_physical=False)
        )

    def plotRotcurve(self, *args, **kwargs):
        """
        Plot the rotation curve for this potential (in the z=0 plane for non-spherical potentials).

        Parameters
        ----------
        Rrange : float or Quantity, optional
            Range to plot. Default: [0.01, 2.] * ro.
        grid : int, optional
            Number of points to plot. Default: 1001.
        savefilename : str, optional
            Save to or restore from this savefile (pickle).
        *args, **kwargs :
            Arguments and keyword arguments for galpy.util.plot.plot.

        Returns
        -------
        matplotlib.pyplot.axis
            Plot to output device.

        Notes
        -----
        - 2010-07-10 - Written - Bovy (NYU)
        """
        return plotRotcurve(self, *args, **kwargs)

    def plotEscapecurve(self, *args, **kwargs):
        """
        Plot the escape velocity curve for this potential (in the z=0 plane for non-spherical potentials).

        Parameters
        ----------
        Rrange : float or Quantity, optional
            Range to plot. Default: [0.01, 2.] * ro.
        grid : int, optional
            Number of points to plot. Default: 1001.
        savefilename : str, optional
            Save to or restore from this savefile (pickle).
        *args, **kwargs :
            Arguments and keyword arguments for galpy.util.plot.plot.

        Returns
        -------
        matplotlib.pyplot.axis
            Plot to output device.

        Notes
        -----
        - 2010-08-08 - Written - Bovy (NYU).

        """
        return plotEscapecurve(self.toPlanar(), *args, **kwargs)

    def conc(
        self, H=70.0, Om=0.3, t=0.0, overdens=200.0, wrtcrit=False, ro=None, vo=None
    ):
        """
        Return the concentration.

        Parameters
        ----------
        H : float, optional
            Hubble constant in km/s/Mpc. Default: 70.0.
        Om : float, optional
            Omega matter. Default: 0.3.
        t : float or Quantity, optional
            Time. Default: 0.0.
        overdens : float, optional
            Overdensity which defines the virial radius. Default: 200.0.
        wrtcrit : bool, optional
            If True, the overdensity is wrt the critical density rather than the mean matter density. Default: False.
        ro : float or Quantity, optional
            Distance scale in kpc. Default: object-wide, which if not set is 8 kpc.
        vo : float or Quantity, optional
            Velocity scale in km/s. Default: object-wide, which if not set is 220 km/s.

        Returns
        -------
        float
            Concentration (scale/rvir).

        Notes
        -----
        - 2014-04-03 - Written - Bovy (IAS)

        """
        if ro is None:
            ro = self._ro
        if vo is None:
            vo = self._vo
        try:
            return (
                self.rvir(
                    H=H,
                    Om=Om,
                    t=t,
                    overdens=overdens,
                    wrtcrit=wrtcrit,
                    ro=ro,
                    vo=vo,
                    use_physical=False,
                )
                / self._scale
            )
        except AttributeError:
            raise AttributeError(
                "This potential does not have a '_scale' defined to base the concentration on or does not support calculating the virial radius"
            )

    def nemo_accname(self):
        """
        Return the accname potential name for use of this potential with NEMO.

        Returns
        -------
        str
            Acceleration name.

        Notes
        -----
        - 2014-12-18 - Written - Bovy (IAS)

        """
        try:
            return self._nemo_accname
        except AttributeError:
            raise AttributeError(
                "NEMO acceleration name not supported for %s" % self.__class__.__name__
            )

    def nemo_accpars(self, vo, ro):
        """
        Return the accpars potential parameters for use of this potential with NEMO.

        Parameters
        ----------
        vo : float
            Velocity unit in km/s.
        ro : float
            Length unit in kpc.

        Returns
        -------
        str
            Accpars string.

        Notes
        -----
        - 2014-12-18 - Written - Bovy (IAS)

        """
        try:
            return self._nemo_accpars(vo, ro)
        except AttributeError:
            raise AttributeError(
                "NEMO acceleration parameters not supported for %s"
                % self.__class__.__name__
            )

    @potential_physical_input
    @physical_conversion("position", pop=True)
    @backend_input("R", "z", "phi", "t")
    def rtide(self, R, z, phi=0.0, t=0.0, M=None):
        """
        Calculate the tidal radius for object of mass M assuming a circular orbit

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius
        z : float or Quantity
            height
        phi : float or Quantity, optional
            azimuth (default: 0.0)
        t : float or Quantity, optional
            time (default: 0.0)
        M : float or Quantity
            mass of the object

        Returns
        -------
        float or Quantity
            Tidal radius

        Notes
        -----
        - 2018-03-21 - Written - Webb (UofT)
        - The tidal radius is computed as

           .. math::

               r_t^3 = \\frac{GM_s}{\\Omega^2-\\mathrm{d}^2\\Phi/\\mathrm{d}r^2}

          where :math:`M_s` is the cluster mass, :math:`\\Omega` is the circular frequency, and :math:`\\Phi` is the gravitational potential. For non-spherical potentials, we evaluate :math:`\\Omega^2 = (1/r)(\\mathrm{d}\\Phi/\\mathrm{d}r)` and evaluate the derivatives at the given position of the cluster.
        """

        if M is None:
            # Make sure an object mass is given
            raise PotentialError(
                "Mass parameter M= needs to be set to compute tidal radius"
            )
        xp = get_namespace(R, z)
        r = xp.sqrt(R**2.0 + z**2.0)
        omegac2 = -self.rforce(R, z, phi=phi, t=t, use_physical=False) / r
        d2phidr2 = self.r2deriv(R, z, phi=phi, t=t, use_physical=False)
        return (M / (omegac2 - d2phidr2)) ** (1.0 / 3.0)

    @potential_physical_input
    @physical_conversion("forcederivative", pop=True)
    @backend_input("R", "z", "phi", "t")
    def ttensor(self, R, z, phi=0.0, t=0.0, eigenval=False):
        """
        Calculate the tidal tensor Tij=-d(Psi)(dxidxj)

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius
        z : float or Quantity
            height
        phi : float or Quantity, optional
            azimuth (default: 0.0)
        t : float or Quantity, optional
            time (default: 0.0)
        eigenval : bool, optional
            return eigenvalues if true (default: False)

        Returns
        -------
        Tidal Tensor

        Notes
        -----
        - 2018-03-21 - Written - Webb (UofT)

        """
        if self.isNonAxi:
            raise PotentialError(
                "Tidal tensor calculation is currently only implemented for axisymmetric potentials"
            )
        # Evaluate forces, angles and derivatives
        Rderiv = -self.Rforce(R, z, phi=phi, t=t, use_physical=False)
        phideriv = -self.phitorque(R, z, phi=phi, t=t, use_physical=False)
        R2deriv = self.R2deriv(R, z, phi=phi, t=t, use_physical=False)
        z2deriv = self.z2deriv(R, z, phi=phi, t=t, use_physical=False)
        phi2deriv = self.phi2deriv(R, z, phi=phi, t=t, use_physical=False)
        Rzderiv = self.Rzderiv(R, z, phi=phi, t=t, use_physical=False)
        Rphideriv = self.Rphideriv(R, z, phi=phi, t=t, use_physical=False)
        # Temporarily set zphideriv to zero until zphideriv is added to Class
        zphideriv = 0.0
        xp = get_namespace(R, z, phi)
        # phi defaults to the Python float 0.0; anchor it on the namespace so
        # that xp.cos/xp.sin accept it under torch (which rejects bare floats).
        # On the numpy path this is byte-identical (numpy.cos of a 0-d array).
        phi = xp.asarray(phi)
        cosphi = xp.cos(phi)
        sinphi = xp.sin(phi)
        cos2phi = cosphi**2.0
        sin2phi = sinphi**2.0
        R2 = R**2.0
        R3 = R**3.0
        # Tidal tensor
        txx = (
            R2deriv * cos2phi
            - Rphideriv * 2.0 * cosphi * sinphi / R
            + Rderiv * sin2phi / R
            + phi2deriv * sin2phi / R2
            + phideriv * 2.0 * cosphi * sinphi / R2
        )
        tyx = (
            R2deriv * sinphi * cosphi
            + Rphideriv * (cos2phi - sin2phi) / R
            - Rderiv * sinphi * cosphi / R
            - phi2deriv * sinphi * cosphi / R2
            + phideriv * (sin2phi - cos2phi) / R2
        )
        tzx = Rzderiv * cosphi - zphideriv * sinphi / R
        tyy = (
            R2deriv * sin2phi
            + Rphideriv * 2.0 * cosphi * sinphi / R
            + Rderiv * cos2phi / R
            + phi2deriv * cos2phi / R2
            - phideriv * 2.0 * sinphi * cosphi / R2
        )
        txy = tyx
        tzy = Rzderiv * sinphi + zphideriv * cosphi / R
        txz = tzx
        tyz = tzy
        tzz = z2deriv
        tij = -xp.stack(
            [
                xp.stack([xp.asarray(txx), xp.asarray(txy), xp.asarray(txz)]),
                xp.stack([xp.asarray(tyx), xp.asarray(tyy), xp.asarray(tyz)]),
                xp.stack([xp.asarray(tzx), xp.asarray(tzy), xp.asarray(tzz)]),
            ]
        )
        if eigenval:
            # numpy>=2.5 (and jax/torch) return complex from eigvals even for this
            # symmetric (real-eigenvalue) tidal tensor; take the real part (no-op on
            # the real arrays numpy<2.5 returns, so byte-identical there).
            return xp.real(xp.linalg.eigvals(tij))
        else:
            return tij

    @physical_conversion("position", pop=True)
    def zvc(self, R, E, Lz, phi=0.0, t=0.0):
        """
        Calculate the zero-velocity curve.

        Parameters
        ----------
        R : float or Quantity
            Galactocentric radius
        E : float or Quantity
            Energy
        Lz : float or Quantity
            Angular momentum
        phi : float or Quantity, optional
            azimuth (default: 0.0)
        t : float or Quantity, optional
            time (default: 0.0)

        Returns
        -------
        z : float or Quantity
            z such that Phi(R,z) + Lz/[2R^2] = E

        Notes
        -----
        - 2020-08-20 - Written - Bovy (UofT)

        """
        return zvc(self, R, E, Lz, phi=phi, t=t, use_physical=False)

    @physical_conversion("position", pop=True)
    def zvc_range(self, E, Lz, phi=0.0, t=0.0):
        """
        Calculate the minimum and maximum radius for which the zero-velocity curve exists for this energy and angular momentum (R such that Phi(R,0) + Lz/[2R^2] = E)

        Parameters
        ----------
        E : float or Quantity
            Energy
        Lz : float or Quantity
            Angular momentum
        phi : float or Quantity, optional
            azimuth (default: 0.0)
        t : float or Quantity, optional
            time (default: 0.0)

        Returns
        -------
        Rmin, Rmax : float or Quantity
            Solutions R such that Phi(R,0) + Lz/[2R^2] = E

        Notes
        -----
        - 2020-08-20 - Written - Bovy (UofT)
        """
        return zvc_range(self, E, Lz, phi=phi, t=t, use_physical=False)


class PotentialError(Exception):  # pragma: no cover
    def __init__(self, value):
        self.value = value

    def __str__(self):
        return repr(self.value)


@potential_positional_arg
@potential_physical_input
@physical_conversion("energy", pop=True)
@backend_input("R", "z", "phi", "t")
@potential_list_of_potentials_input
def evaluatePotentials(Pot, R, z, phi=None, t=0.0, dR=0, dphi=0):
    """
    Evaluate a potential or sum of potentials.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…) of potentials (dissipative forces in such a combination are ignored).
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).
    dR : int, optional
        If set to a non-zero integer, return the dR derivative instead (default: 0).
    dphi : int, optional
        If set to a non-zero integer, return the dphi derivative instead (default: 0).

    Returns
    -------
    float or Quantity
        Potential or potential derivative.

    Notes
    -----
    - 2010-04-16 - Written - Bovy (NYU)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    return _evaluatePotentials(Pot, R, z, phi=phi, t=t, dR=dR, dphi=dphi)


def _evaluatePotentials(Pot, R, z, phi=None, t=0.0, dR=0, dphi=0):
    """Raw, undecorated function for internal use"""
    return Pot._call_nodecorator(R, z, phi=phi, t=t, dR=dR, dphi=dphi)


@potential_positional_arg
@potential_physical_input
@physical_conversion("density", pop=True)
@backend_input("R", "z", "phi", "t")
@potential_list_of_potentials_input
def evaluateDensities(Pot, R, z, phi=None, t=0.0, forcepoisson=False):
    """
    Evaluate the density corresponding to a potential or sum of potentials.

    Parameters
    ----------
    Pot : potential or a combined potential formed using addition (pot1+pot2+…)
        Dissipative forces in such a combination are ignored.
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).
    forcepoisson : bool, optional
        If True, calculate the density through the Poisson equation, even if an explicit expression for the density exists.

    Returns
    -------
    float or Quantity
        density

    Notes
    -----
    - 2010-08-08 - Written - Bovy (NYU)
    - 2013-12-28 - Added forcepoisson - Bovy (IAS)

    """
    return _evaluateDensities(Pot, R, z, phi=phi, t=t, forcepoisson=forcepoisson)


def _evaluateDensities(Pot, R, z, phi=None, t=0.0, forcepoisson=False):
    """Raw, undecorated function for internal use"""
    if _isNonAxi(Pot) and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    return Pot._dens_nodecorator(R, z, phi=phi, t=t, forcepoisson=forcepoisson)


@potential_positional_arg
@potential_physical_input
@physical_conversion("surfacedensity", pop=True)
@backend_input("R", "z", "phi", "t")
@potential_list_of_potentials_input
def evaluateSurfaceDensities(Pot, R, z, phi=None, t=0.0, forcepoisson=False):
    """
    Evaluate the surface density for a potential or sum of potentials.

    Parameters
    ----------
    Pot : Potential or CompositePotential
        Potential or CompositePotential (dissipative forces are ignored).
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).
    forcepoisson : bool, optional
        If True, calculate the surface density through the Poisson equation, even if an explicit expression for the surface density exists.

    Returns
    -------
    float or Quantity
        Surface density.

    Notes
    -----
    - 2018-08-20 - Written - Bovy (UofT)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    return Pot.surfdens(
        R, z, phi=phi, t=t, forcepoisson=forcepoisson, use_physical=False
    )


@potential_positional_arg
@potential_physical_input
@physical_conversion("mass", pop=True)
@backend_input("R", "z", "t")
@potential_list_of_potentials_input
def mass(Pot, R, z=None, t=0.0, forceint=False):
    """
    Calculate the mass enclosed either within a spherical shell with radius R or in the slab <R and between -z and z.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…) (dissipative forces in such a combination are ignored).
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity, optional
        Vertical height up to which to integrate. Default is None.
    t : float or Quantity, optional
        Time. Default: 0.0.
    forceint : bool, optional
        If True, calculate the mass through integration of the density, even if an explicit expression for the mass exists. Default is False.

    Returns
    -------
    float or Quantity
        Mass enclosed within the spherical shell with radius R if z is None else mass in the slab <R and between -z and z.

    Notes
    -----
    - 2021-02-07 - Written - Bovy (UofT)
    - 2021-03-15 - Changed to integrate to spherical shell for z is None slab otherwise - Bovy (UofT)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi:
        raise NotImplementedError(
            "mass for non-axisymmetric potentials is not currently supported"
        )
    return Pot.mass(R, z=z, t=t, forceint=forceint, use_physical=False)


@potential_positional_arg
@potential_physical_input
@physical_conversion("force", pop=True)
@backend_input("R", "z", "phi", "t", "v")
@potential_list_of_potentials_input
def evaluateRforces(Pot, R, z, phi=None, t=0.0, v=None):
    """
    Evaluate the radial force F_R(R,z,phi,t) of a potential, force or a combination of potentials/forces.

    Parameters
    ----------
    Pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
        A potential, dissipative force or a combination of such objects.
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).
    v : numpy.ndarray or Quantity, optional
        Current velocity in cylindrical coordinates. Required when including dissipative forces. Default is None.

    Returns
    -------
    F_R : float or Quantity
        Radial force F_R(R,z,phi,t).

    Notes
    -----
    - 2010-04-16 - Written - Bovy (NYU)
    - 2018-03-16 - Added velocity input for dissipative forces - Bovy (UofT)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    dissipative = _isDissipative(Pot)
    if dissipative and v is None:
        raise PotentialError(
            "The (combination of) Potential instances includes dissipative components, but you did not provide the 3D velocity (required for dissipative forces)"
        )
    return _evaluateRforces(Pot, R, z, phi=phi, t=t, v=v)


def _evaluateRforces(Pot, R, z, phi=None, t=0.0, v=None):
    """Raw, undecorated function for internal use"""
    if Pot.isDissipative:
        return Pot._Rforce_nodecorator(R, z, phi=phi, t=t, v=v)
    else:
        return Pot._Rforce_nodecorator(R, z, phi=phi, t=t)


@potential_positional_arg
@potential_physical_input
@physical_conversion("energy", pop=True)
@backend_input("R", "z", "phi", "t", "v")
@potential_list_of_potentials_input
def evaluatephitorques(Pot, R, z, phi=None, t=0.0, v=None):
    """
    Evaluate the azimuthal torque due to a potential, force or a combination of potentials/forces.

    Parameters
    ----------
    Pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
        A potential, dissipative force or a combination of such objects.
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).
    v : numpy.ndarray, optional
        Current velocity in cylindrical coordinates. Required when including dissipative forces. Default is None.

    Returns
    -------
    float or Quantity
        The azimuthal torque.

    Notes
    -----
    - 2010-04-16 - Written - Bovy (NYU)
    - 2018-03-16 - Added velocity input for dissipative forces - Bovy (UofT)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    dissipative = _isDissipative(Pot)
    if dissipative and v is None:
        raise PotentialError(
            "The (combination of) Potential instances includes dissipative, but you did not provide the 3D velocity (required for dissipative forces"
        )
    return _evaluatephitorques(Pot, R, z, phi=phi, t=t, v=v)


def _evaluatephitorques(Pot, R, z, phi=None, t=0.0, v=None):
    """Raw, undecorated function for internal use"""
    if Pot.isDissipative:
        return Pot._phitorque_nodecorator(R, z, phi=phi, t=t, v=v)
    else:
        return Pot._phitorque_nodecorator(R, z, phi=phi, t=t)


@potential_positional_arg
@potential_physical_input
@physical_conversion("force", pop=True)
@backend_input("R", "z", "phi", "t", "v")
@potential_list_of_potentials_input
def evaluatezforces(Pot, R, z, phi=None, t=0.0, v=None):
    """
    Evaluate the vertical force at a given position due to a potential, force or a combination of potentials/forces.

    Parameters
    ----------
    Pot : Potential, DissipativeForce, or a combined force/potential formed using addition (pot1+pot2+force3+…)
        A potential, dissipative force or a combination of such objects.
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).
    v : numpy.ndarray or Quantity, optional
        Current velocity in cylindrical coordinates. Required when including dissipative forces. Default is None.

    Returns
    -------
    float or Quantity
        The vertical force F_z(R,z,phi,t).

    Notes
    -----
    - 2010-04-16 - Written - Bovy (NYU)
    - 2018-03-16 - Added velocity input for dissipative forces - Bovy (UofT)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    dissipative = _isDissipative(Pot)
    if dissipative and v is None:
        raise PotentialError(
            "The (combination of) Potential instances includes dissipative, but you did not provide the 3D velocity (required for dissipative forces"
        )
    return _evaluatezforces(Pot, R, z, phi=phi, t=t, v=v)


def _evaluatezforces(Pot, R, z, phi=None, t=0.0, v=None):
    """Raw, undecorated function for internal use"""
    if Pot.isDissipative:
        return Pot._zforce_nodecorator(R, z, phi=phi, t=t, v=v)
    else:
        return Pot._zforce_nodecorator(R, z, phi=phi, t=t)


# Phi and its derivatives in R and z: to first and to second order
_RZ1 = ("Phi", "Rforce", "zforce")
_RZ2 = _RZ1 + ("R2deriv", "Rzderiv", "z2deriv")


def _evaluate_quantities(Pot, R, z, phi=None, t=0.0, *, which):
    """Raw, undecorated values of the quantities named in which, in its order,
    for internal use: "Phi", "Rforce", "phitorque", "zforce", "R2deriv",
    "Rzderiv", "z2deriv", "phi2deriv", "Rphideriv", "phizderiv", the values of
    _evaluatePotentials, _evaluate*forces and evaluate*derivs
    (use_physical=False), from one shared evaluation where a potential has one"""
    return Pot._quantities_nodecorator(R, z, phi=phi, t=t, which=which)


def _evaluate_cyl_forces(Pot, R, z, phi=None, t=0.0, v=None):
    """Raw, undecorated (Rforce, phitorque, zforce) for internal use (orbit
    integration): the values of _evaluateRforces, _evaluatephitorques and
    _evaluatezforces, from one shared evaluation where a potential has one"""
    if Pot.isDissipative:
        return Pot._cyl_forces_nodecorator(R, z, phi=phi, t=t, v=v)
    else:
        return Pot._cyl_forces_nodecorator(R, z, phi=phi, t=t)


@potential_positional_arg
@potential_physical_input
@physical_conversion("force", pop=True)
@backend_input("R", "z", "phi", "t", "v")
@potential_list_of_potentials_input
def evaluaterforces(Pot, R, z, phi=None, t=0.0, v=None):
    """
    Evaluate the radial force at a given position due to a potential, force or CompositePotential.

    Parameters
    ----------
    Pot : Potential, DissipativeForce or CompositePotential
        A potential, dissipative force or CompositePotential.
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).
    v : numpy.ndarray or Quantity, optional
        Current velocity in cylindrical coordinates. Required when including dissipative forces. Default is None.

    Returns
    -------
    float or Quantity
        The radial force F_r(R,z,phi,t).

    Notes
    -----
    - 2016-06-10 - Written - Bovy (UofT)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    dissipative = _isDissipative(Pot)
    if dissipative and v is None:
        raise PotentialError(
            "The (combination of) Potential instances includes dissipative, but you did not provide the 3D velocity (required for dissipative forces"
        )
    if Pot.isDissipative:
        return Pot.rforce(R, z, phi=phi, t=t, v=v, use_physical=False)
    else:
        return Pot.rforce(R, z, phi=phi, t=t, use_physical=False)


@potential_positional_arg
@potential_physical_input
@physical_conversion("forcederivative", pop=True)
@backend_input("R", "z", "phi", "t")
@potential_list_of_potentials_input
def evaluateR2derivs(Pot, R, z, phi=None, t=0.0):
    """
    Evaluate the second (cylindrical) radial derivative of a potential or sum of potentials.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        A potential or a combined potential formed using addition (pot1+pot2+…) (dissipative forces in such a combination are ignored).
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float or Quantity
        The second (cylindrical) radial derivative d2Phi/d2R of the potential.

    Notes
    -----
    - 2012-07-25 - Written - Bovy (IAS)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    return Pot.R2deriv(R, z, phi=phi, t=t, use_physical=False)


@potential_positional_arg
@potential_physical_input
@physical_conversion("forcederivative", pop=True)
@backend_input("R", "z", "phi", "t")
@potential_list_of_potentials_input
def evaluatez2derivs(Pot, R, z, phi=None, t=0.0):
    """
    Evaluate the second vertical derivative of a potential or sum of potentials.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        A potential or a combined potential formed using addition (pot1+pot2+…) (dissipative forces in such a combination are ignored).
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float or Quantity
        The second vertical derivative d2Phi/d2z of the potential.

    Notes
    -----
    - 2012-07-25 - Written - Bovy (IAS)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    return Pot.z2deriv(R, z, phi=phi, t=t, use_physical=False)


@potential_positional_arg
@potential_physical_input
@physical_conversion("forcederivative", pop=True)
@backend_input("R", "z", "phi", "t")
@potential_list_of_potentials_input
def evaluateRzderivs(Pot, R, z, phi=None, t=0.0):
    """
    Evaluate the second derivative of the sum of potentials with respect to cylindrical Galactocentric distance and height.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        A potential or a combined potential formed using addition (pot1+pot2+…) (dissipative forces in such a combination are ignored).
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float or Quantity
        The second derivative d2Phi/dRdz of the sum of potentials with respect to cylindrical Galactocentric distance and height.

    Notes
    -----
    - 2013-08-28 - Written - Bovy (IAS)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    return Pot.Rzderiv(R, z, phi=phi, t=t, use_physical=False)


@potential_positional_arg
@potential_physical_input
@physical_conversion("energy", pop=True)
@backend_input("R", "z", "phi", "t")
@potential_list_of_potentials_input
def evaluatephi2derivs(Pot, R, z, phi=None, t=0.0):
    """
    Evaluate the second azimuthal derivative of a potential or sum of potentials.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        A potential or a combined potential formed using addition (pot1+pot2+…) (dissipative forces in such a combination are ignored).
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float or Quantity
        The second azimuthal derivative d2Phi/d2phi of the potential.

    Notes
    -----
    - 2018-03-28 - Written - Bovy (UofT)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    return Pot.phi2deriv(R, z, phi=phi, t=t, use_physical=False)


@potential_positional_arg
@potential_physical_input
@physical_conversion("force", pop=True)
@backend_input("R", "z", "phi", "t")
@potential_list_of_potentials_input
def evaluateRphiderivs(Pot, R, z, phi=None, t=0.0):
    """
    Evaluate the second derivative of the sum of potentials with respect to cylindrical Galactocentric distance and azimuth.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        A potential or a combined potential formed using addition (pot1+pot2+…) (dissipative forces in such a combination are ignored).
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float or Quantity
        The second derivative d2Phi/dRdphi of the sum of potentials with respect to cylindrical Galactocentric distance and azimuth.

    Notes
    -----
    - 2014-06-30 - Written - Bovy (IAS)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    return Pot.Rphideriv(R, z, phi=phi, t=t, use_physical=False)


@potential_positional_arg
@potential_physical_input
@physical_conversion("force", pop=True)
@backend_input("R", "z", "phi", "t")
@potential_list_of_potentials_input
def evaluatephizderivs(Pot, R, z, phi=None, t=0.0):
    """
    Evaluate the second derivative of the sum of potentials with respect to cylindrical azimuth and height.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        A potential or a combined potential formed using addition (pot1+pot2+…) (dissipative forces in such a combination are ignored).
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float or Quantity
        The second derivative d2Phi/dphidz of the sum of potentials with respect to cylindrical azimuth and height.

    Notes
    -----
    - 2021-04-30 - Written - Bovy (UofT)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    return Pot.phizderiv(R, z, phi=phi, t=t, use_physical=False)


@potential_positional_arg
@potential_physical_input
@physical_conversion("forcederivative", pop=True)
@backend_input("R", "z", "phi", "t")
@potential_list_of_potentials_input
def evaluater2derivs(Pot, R, z, phi=None, t=0.0):
    """
    Evaluate the second (spherical) radial derivative of a potential or sum of potentials.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        A potential or a combined potential formed using addition (pot1+pot2+…) (dissipative forces in such a combination are ignored).
    R : float or Quantity
        Cylindrical Galactocentric distance.
    z : float or Quantity
        Distance above the plane.
    phi : float or Quantity, optional
        Azimuth (default: None).
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float or Quantity
        The second (spherical) radial derivative d2Phi/d2r  of the potential.

    Notes
    -----
    - 2018-03-28 - Written - Bovy (UofT)

    """
    nonAxi = _isNonAxi(Pot)
    if nonAxi and phi is None:
        raise PotentialError(
            "The (combination of) Potential instances is non-axisymmetric, but you did not provide phi"
        )
    return Pot.r2deriv(R, z, phi=phi, t=t, use_physical=False)


@potential_positional_arg
@potential_list_of_potentials_input
def plotPotentials(
    Pot,
    rmin=0.0,
    rmax=1.5,
    nrs=21,
    zmin=-0.5,
    zmax=0.5,
    nzs=21,
    phi=None,
    xy=False,
    xrange=None,
    yrange=None,
    t=0.0,
    effective=False,
    Lz=None,
    ncontours=21,
    savefilename=None,
    aspect=None,
    justcontours=False,
    levels=None,
    cntrcolors=None,
    **kwargs,
):
    """
    Plot a set of potentials.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential(s) to plot.
    rmin : float, optional
        Minimum R (can be Quantity). Default is 0.0.
    rmax : float, optional
        Maximum R (can be Quantity). Default is 1.5.
    nrs : int, optional
        Grid in R. Default is 21.
    zmin : float, optional
        Minimum z (can be Quantity). Default is -0.5.
    zmax : float, optional
        Maximum z (can be Quantity). Default is 0.5.
    nzs : int, optional
        Grid in z. Default is 21.
    phi : float, optional
        Azimuth to use for non-axisymmetric potentials. Default is None.
    t : float, optional
        Time to use to evaluate potential. Default is 0.0.
    xy : bool, optional
        If True, plot the potential in X-Y. Default is False.
    effective : bool, optional
        If True, plot the effective potential Phi + Lz^2/2/R^2. Default is False.
    Lz : float, optional
        Angular momentum to use for the effective potential when effective=True. Default is None.
    xrange : list, optional
        Minimum and maximum R values to plot. Default is None.
    yrange : list, optional
        Minimum and maximum z values to plot. Default is None.
    justcontours : bool, optional
        If True, just plot contours. Default is False.
    levels : array-like, optional
        Contours to plot. Default is None.
    ncontours : int, optional
        Number of contours when levels is None. Default is 21.
    cntrcolors : str or array-like, optional
        Colors of the contours (single color or array with length ncontours). Default is None.
    savefilename : str, optional
        Save to or restore from this savefile (pickle). Default is None.
    aspect : float, optional
        Aspect ratio of the plot. Default is None.
    **kwargs : dict, optional
            Any additional keyword arguments are passed to `galpy.util.plot.dens2d`.

    Returns
    -------
    galpy.util.plot.dens2d return value

    Notes
    -----
    - 2010-07-09 - Written by Bovy (NYU).
    - 2024-07-09 - Propagate keyword arguments to `galpy.util.plot.dens2d` - Bovy (UofT)
    - 2024-10-08 - Allow plotting in physical coordinates - Bovy (UofT)

    See Also
    --------
    galpy.util.plot.dens2d

    """
    if effective and xy:
        raise RuntimeError("xy and effective cannot be True at the same time")
    physical_kwargs = conversion.extract_physical_kwargs(kwargs)
    use_physical, ro, vo = conversion.physical_output(Pot, physical_kwargs, "density")
    if ro is None:
        ro = get_physical(Pot)["ro"]
    if vo is None:
        vo = get_physical(Pot)["vo"]
    physical_kwargs["quantity"] = False  # make sure to not use quantity output
    rmin = conversion.parse_length(rmin, ro=ro)
    rmax = conversion.parse_length(rmax, ro=ro)
    zmin = conversion.parse_length(zmin, ro=ro)
    zmax = conversion.parse_length(zmax, ro=ro)
    Lz = conversion.parse_angmom(Lz, ro=ro, vo=vo)
    if xrange is None:
        xrange = [rmin, rmax]
    else:
        xrange = [
            conversion.parse_length(xrange[0], ro=ro),
            conversion.parse_length(xrange[1], ro=ro),
        ]
    if yrange is None:
        yrange = [zmin, zmax]
    else:
        yrange = [
            conversion.parse_length(yrange[0], ro=ro),
            conversion.parse_length(yrange[1], ro=ro),
        ]
    if savefilename is not None and os.path.exists(savefilename):
        print("Restoring savefile " + savefilename + " ...")
        savefile = open(savefilename, "rb")
        potRz = load_pickle(savefile)
        Rs = load_pickle(savefile)
        zs = load_pickle(savefile)
        savefile.close()
    else:
        if effective and Lz is None:
            raise RuntimeError("When effective=True, you need to specify Lz=")
        Rs = numpy.linspace(xrange[0], xrange[1], nrs)
        zs = numpy.linspace(yrange[0], yrange[1], nzs)
        potRz = numpy.zeros((nrs, nzs))
        for ii in range(nrs):
            for jj in range(nzs):
                if xy:
                    R, phi, z = coords.rect_to_cyl(Rs[ii], zs[jj], 0.0, xp=numpy)
                else:
                    R, z = Rs[ii], zs[jj]
                potRz[ii, jj] = to_host(
                    evaluatePotentials(
                        Pot, numpy.fabs(R), z, phi=phi, t=t, use_physical=False
                    )
                )
            if effective:
                potRz[ii, :] += 0.5 * Lz**2 / Rs[ii] ** 2.0
        # Don't plot outside of the desired range
        potRz[Rs < rmin, :] = numpy.nan
        potRz[Rs > rmax, :] = numpy.nan
        potRz[:, zs < zmin] = numpy.nan
        potRz[:, zs > zmax] = numpy.nan
        # Infinity is bad for plotting
        potRz[~numpy.isfinite(potRz)] = numpy.nan
        if savefilename is not None:
            print("Writing savefile " + savefilename + " ...")
            savefile = open(savefilename, "wb")
            pickle.dump(potRz, savefile)
            pickle.dump(Rs, savefile)
            pickle.dump(zs, savefile)
            savefile.close()
    if aspect is None:
        aspect = 0.75 * (rmax - rmin) / (zmax - zmin)
    if xy:
        xlabel = r"$x"
        ylabel = r"$y"
    else:
        xlabel = r"$R"
        ylabel = r"$z"
    if use_physical:
        xlabel += r"\,(\mathrm{kpc})$"
        ylabel += r"\,(\mathrm{kpc})$"
        xrange = [xrange[0] * ro, xrange[1] * ro]
        yrange = [yrange[0] * ro, yrange[1] * ro]
    else:
        xlabel += "/R_0$"
        ylabel += "/R_0$"
    if levels is None:
        levels = numpy.linspace(numpy.nanmin(potRz), numpy.nanmax(potRz), ncontours)
    if cntrcolors is None:
        cntrcolors = "k"
    return plot.dens2d(
        potRz.T,
        origin="lower",
        cmap="gist_gray",
        contours=True,
        xlabel=xlabel,
        ylabel=ylabel,
        aspect=aspect,
        xrange=xrange,
        yrange=yrange,
        cntrls="-",
        justcontours=justcontours,
        levels=levels,
        cntrcolors=cntrcolors,
        **kwargs,
    )


@potential_positional_arg
@potential_list_of_potentials_input
def plotDensities(
    Pot,
    rmin=0.0,
    rmax=1.5,
    nrs=21,
    zmin=-0.5,
    zmax=0.5,
    nzs=21,
    phi=None,
    xy=False,
    t=0.0,
    ncontours=21,
    savefilename=None,
    aspect=None,
    log=False,
    justcontours=False,
    **kwargs,
):
    """
    Plot the density of a set of potentials.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential(s) to evaluate.
    rmin : float, optional
        Minimum R (can be Quantity). Default is 0.0.
    rmax : float, optional
        Maximum R (can be Quantity). Default is 1.5.
    nrs : int, optional
        Grid in R. Default is 21.
    zmin : float, optional
        Minimum z (can be Quantity). Default is -0.5.
    zmax : float, optional
        Maximum z (can be Quantity). Default is 0.5.
    nzs : int, optional
        Grid in z. Default is 21.
    phi : float, optional
        Azimuth to use for non-axisymmetric potentials. Default is None.
    t : float, optional
        Time to use to evaluate potential. Default is 0.0.
    xy : bool, optional
        If True, plot the density in X-Y. Default is False.
    ncontours : int, optional
        Number of contours. Default is 21.
    justcontours : bool, optional
        If True, just plot contours. Default is False.
    savefilename : str, optional
        Save to or restore from this savefile (pickle). Default is None.
    log : bool, optional
        If True, plot the log density. Default is False.
    aspect : float, optional
        Aspect ratio of the plot. Default is None.
    **kwargs : dict, optional
        Additional keyword arguments to pass to plot.dens2d.

    Returns
    -------
    galpy.util.plot.dens2d return value

    Notes
    -----
    - 2013-07-05 - Written - Bovy (IAS)
    - 2023-04-24 - Allow plotting in physical coordinates - Bovy (UofT)

    See Also
    --------
    galpy.util.plot.dens2d
    """
    physical_kwargs = conversion.extract_physical_kwargs(kwargs)
    use_physical, ro, vo = conversion.physical_output(Pot, physical_kwargs, "density")
    if ro is None:
        ro = get_physical(Pot)["ro"]
    physical_kwargs["quantity"] = False  # make sure to not use quantity output
    rmin = conversion.parse_length(rmin, ro=ro)
    rmax = conversion.parse_length(rmax, ro=ro)
    zmin = conversion.parse_length(zmin, ro=ro)
    zmax = conversion.parse_length(zmax, ro=ro)
    if not savefilename == None and os.path.exists(savefilename):
        print("Restoring savefile " + savefilename + " ...")
        savefile = open(savefilename, "rb")
        potRz = load_pickle(savefile)
        Rs = load_pickle(savefile)
        zs = load_pickle(savefile)
        savefile.close()
    else:
        Rs = numpy.linspace(rmin, rmax, nrs)
        zs = numpy.linspace(zmin, zmax, nzs)
        potRz = numpy.zeros((nrs, nzs))
        for ii in range(nrs):
            for jj in range(nzs):
                if xy:
                    R, phi, z = coords.rect_to_cyl(Rs[ii], zs[jj], 0.0, xp=numpy)
                else:
                    R, z = Rs[ii], zs[jj]
                potRz[ii, jj] = to_host(
                    evaluateDensities(
                        Pot, numpy.fabs(R), z, phi=phi, t=t, **physical_kwargs
                    )
                )
        if not savefilename == None:
            print("Writing savefile " + savefilename + " ...")
            savefile = open(savefilename, "wb")
            pickle.dump(potRz, savefile)
            pickle.dump(Rs, savefile)
            pickle.dump(zs, savefile)
            savefile.close()
    if aspect is None:
        aspect = 0.75 * (rmax - rmin) / (zmax - zmin)
    if log:
        potRz = numpy.log(potRz)
    if xy:
        xlabel = r"$x"
        ylabel = r"$y"
    else:
        xlabel = r"$R"
        ylabel = r"$z"
    if use_physical:
        xlabel += r"\,(\mathrm{kpc})$"
        ylabel += r"\,(\mathrm{kpc})$"
    else:
        ro = 1.0
        xlabel += "/R_0$"
        ylabel += "/R_0$"
    kwargs["cmap"] = kwargs.get("cmap", "gist_yarg")
    return plot.dens2d(
        potRz.T,
        origin="lower",
        contours=True,
        xlabel=xlabel,
        ylabel=ylabel,
        aspect=aspect,
        xrange=[rmin * ro, rmax * ro],
        yrange=[zmin * ro, zmax * ro],
        cntrls=kwargs.pop("cntrls", "-"),
        justcontours=justcontours,
        levels=numpy.linspace(numpy.nanmin(potRz), numpy.nanmax(potRz), ncontours),
        **kwargs,
    )


@potential_positional_arg
@potential_list_of_potentials_input
def plotSurfaceDensities(
    Pot,
    xmin=-1.5,
    xmax=1.5,
    nxs=21,
    ymin=-1.5,
    ymax=1.5,
    nys=21,
    z=numpy.inf,
    t=0.0,
    ncontours=21,
    savefilename=None,
    aspect=None,
    log=False,
    justcontours=False,
    **kwargs,
):
    """
    Plot the surface density of a set of potentials.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential(s) for which to plot the surface density.
    xmin : float or Quantity
        Minimum x value. Default is -1.5.
    xmax : float or Quantity
        Maximum x value. Default is 1.5.
    nxs : int
        Number of grid points in x.
    ymin : float or Quantity
        Minimum y value. Default is -1.5.
    ymax : float or Quantity
        Maximum y value. Default is 1.5.
    nys : int
        Number of grid points in y.
    z : float or Quantity, optional
        Height between which to integrate the density (from -z to z). Default is numpy.inf.
    t : float, optional
        Time to use to evaluate potential. Default is 0.0.
    ncontours : int, optional
        Number of contours. Default is 21.
    justcontours : bool, optional
        If True, just plot contours. Default is False.
    aspect : float, optional
        Aspect ratio of the plot. Default is None.
    savefilename : str, optional
        Save to or restore from this savefile (pickle). Default is None.
    log : bool, optional
        If True, plot the log density. Default is False.
    **kwargs : dict, optional
        Additional keyword arguments to pass to plot.dens2d.

    Returns
    -------
    matplotlib plot
        Plot to output device.

    Notes
    -----
    - 2020-08-19 - Written - Bovy (UofT)

    """
    physical_kwargs = conversion.extract_physical_kwargs(kwargs)
    use_physical, ro, vo = conversion.physical_output(
        Pot, physical_kwargs, "surfacedensity"
    )
    if ro is None:
        ro = get_physical(Pot)["ro"]
    physical_kwargs["quantity"] = False  # make sure to not use quantity output
    xmin = conversion.parse_length(xmin, ro=ro)
    xmax = conversion.parse_length(xmax, ro=ro)
    ymin = conversion.parse_length(ymin, ro=ro)
    ymax = conversion.parse_length(ymax, ro=ro)
    if not savefilename == None and os.path.exists(savefilename):
        print("Restoring savefile " + savefilename + " ...")
        savefile = open(savefilename, "rb")
        surfxy = load_pickle(savefile)
        xs = load_pickle(savefile)
        ys = load_pickle(savefile)
        savefile.close()
    else:
        xs = numpy.linspace(xmin, xmax, nxs)
        ys = numpy.linspace(ymin, ymax, nys)
        surfxy = numpy.zeros((nxs, nys))
        for ii in range(nxs):
            for jj in range(nys):
                R, phi, _ = coords.rect_to_cyl(xs[ii], ys[jj], 0.0, xp=numpy)
                surfxy[ii, jj] = to_host(
                    evaluateSurfaceDensities(
                        Pot, numpy.fabs(R), z, phi=phi, t=t, **physical_kwargs
                    )
                )
        if not savefilename == None:
            print("Writing savefile " + savefilename + " ...")
            savefile = open(savefilename, "wb")
            pickle.dump(surfxy, savefile)
            pickle.dump(xs, savefile)
            pickle.dump(ys, savefile)
            savefile.close()
    if aspect is None:
        aspect = 1.0
    if log:
        surfxy = numpy.log(surfxy)
    xlabel = r"$x"
    ylabel = r"$y"
    if use_physical:
        xlabel += r"\,(\mathrm{kpc})$"
        ylabel += r"\,(\mathrm{kpc})$"
    else:
        ro = 1.0
        xlabel += "/R_0$"
        ylabel += "/R_0$"
    kwargs["cmap"] = kwargs.get("cmap", "gist_yarg")
    return plot.dens2d(
        surfxy.T,
        origin="lower",
        contours=True,
        xlabel=xlabel,
        ylabel=ylabel,
        aspect=aspect,
        xrange=[xmin * ro, xmax * ro],
        yrange=[ymin * ro, ymax * ro],
        cntrls=kwargs.pop("cntrls", "-"),
        justcontours=justcontours,
        levels=numpy.linspace(numpy.nanmin(surfxy), numpy.nanmax(surfxy), ncontours),
        **kwargs,
    )


@potential_list_of_potentials_input
@potential_positional_arg
@potential_physical_input
@physical_conversion("frequency", pop=True)
@backend_input("R", "t")
@potential_list_of_potentials_input
def epifreq(Pot, R, t=0.0):
    """
    Calculate the epicycle frequency at R in the potential Pot.

    Parameters
    ----------
    Pot : Potential, CompositePotential, or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : float or Quantity
        Galactocentric radius.
    t : float or Quantity, optional
        Time (default: 0).

    Returns
    -------
    float or Quantity
        Epicycle frequency.

    Notes
    -----
    - 2012-07-25 - Written - Bovy (IAS)

    """
    return Pot.epifreq(R, t=t, use_physical=False)


@potential_positional_arg
@potential_physical_input
@physical_conversion("frequency", pop=True)
@backend_input("R", "t")
@potential_list_of_potentials_input
def verticalfreq(Pot, R, t=0.0):
    """
    Calculate the vertical frequency at R in the potential Pot.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : float or Quantity
        Galactocentric radius.
    t : float or Quantity, optional
        Time (default: 0).

    Returns
    -------
    float or Quantity
        Vertical frequency.

    Notes
    -----
    - 2012-07-25 - Written - Bovy (IAS@MPIA)

    """
    return Pot.verticalfreq(R, t=t, use_physical=False)


@potential_positional_arg
@potential_physical_input
@physical_conversion("dimensionless", pop=True)
@backend_input("R", "z", "t")
@potential_list_of_potentials_input
def flattening(Pot, R, z, t=0.0):
    """
    Calculate the potential flattening, defined as sqrt(fabs(z/R F_R/F_z))

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : float or Quantity
        Galactocentric radius.
    z : float or Quantity
        Height.
    t : float or Quantity, optional
        Time (default: 0).

    Returns
    -------
    float or Quantity
        Flattening.

    Notes
    -----
    - 2012-09-13 - Written - Bovy (IAS)

    """
    return Pot.flattening(R, z, t=t, use_physical=False)


@potential_positional_arg
@physical_conversion("velocity", pop=True)
@potential_list_of_potentials_input
def vterm(Pot, l, t=0.0, deg=True):
    """
    Calculate the terminal velocity at l in this potential.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or a combined potential formed using addition (pot1+pot2+…).
    l : float or Quantity
        Galactic longitude [deg/rad; can be Quantity).
    t : float or Quantity, optional
        Time (default: 0).
    deg : bool, optional
        If True (default), l in deg.

    Returns
    -------
    float or Quantity
        Terminal velocity.

    Notes
    -----
    - 2013-05-31 - Written - Bovy (IAS)

    """
    return Pot.vterm(l, t=t, deg=deg, use_physical=False)


@potential_positional_arg
@physical_conversion("position", pop=True)
@potential_list_of_potentials_input
def rl(Pot, lz, t=0.0):
    """
    Calculate the radius of a circular orbit of Lz.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or a combined potential formed using addition (pot1+pot2+…).
    lz : float, numpy.ndarray, or Quantity
        Angular momentum (can be Quantity).
    t : float or Quantity, optional
        Time (default: 0).

    Returns
    -------
    float, numpy.ndarray, or Quantity
        Radius.

    Notes
    -----
    - 2012-07-30 - Written - Bovy (IAS@MPIA)

    - 2026-10-14 - Array lz solved for all elements at once - Bovy (UofT)

    - An efficient way to call this function on many objects is provided as the Orbit method rguiding.

    See Also
    --------
    Orbit.rguiding

    """
    lz = conversion.parse_angmom(lz, **conversion.get_physical(Pot))
    # Follow the data, not just the argument: the root r*vc(r) - |lz| also
    # depends on the POTENTIAL, so a plain-float lz against a backend potential
    # takes the backend solver. Probing vcirc is the only way to see that
    # -- a differentiated potential parameter is invisible from lz alone -- and
    # it is what made Orbit.rguiding raise under d/d(potential parameter).
    _xp = _pot_solve_namespace(Pot, lz)
    if _xp is not None:
        # jax/torch: implicit-diff bracketed root of r*vc(r) - |lz| through the
        # backend solver, so d rl / d lz (and d rl / d theta) flows. The bracket
        # is found from the PRIMAL of |lz| (no gradient needed for it); the solve
        # closes over the live |lz| so the implicit-function gradient is exact.
        from ..backend.optimize import brentq as _bk_brentq

        # lift a plain-float lz into the potential's namespace: the bracket is
        # fed straight to vcirc, and a float radius there makes vcirc resolve
        # NUMPY and then numpy.sqrt the traced force
        if not is_backend_array(lz):
            (lz,) = coerce_coords(_xp, lz)
        alz = _abs_backend(lz)
        f = lambda r: _rlfunc(r, alz, Pot, t)
        # Start the upper bound at 2*|lz| (the numpy _rlFindStart seed); the
        # branch-free schedule grows/shrinks it to bracket the root.
        rstart, rlower = _backend_rootbracket(f, alz, lower_default=1e-5, hi0=2.0 * alz)
        return _bk_brentq(f, rlower, rstart, maxiter=200, elementwise=True)
    if isinstance(lz, numpy.ndarray) and lz.ndim > 0:
        if lz.size < 4:  # a bisection's ~50 vcirc calls cost ~4 scalar solves
            return numpy.array([rl(Pot, x, t=t, use_physical=False) for x in lz])
        return _rl_array(Pot, numpy.fabs(lz), t)
    # Find interval
    rstart = _rlFindStart(numpy.fabs(lz), numpy.fabs(lz), Pot, t=t)  # assumes vo=1.
    try:
        return optimize.brentq(
            _rlfunc_host,
            10.0**-5.0,
            rstart,
            args=(numpy.fabs(lz), Pot, t),
            maxiter=200,
            disp=False,
        )
    except ValueError:  # Probably lz small and starting lz to great
        rlower = _rlFindStart(10.0**-5.0, numpy.fabs(lz), Pot, t=t, lower=True)
        return optimize.brentq(
            _rlfunc_host, rlower, rstart, args=(numpy.fabs(lz), Pot, t)
        )


def _rlfunc_host(rl, lz, pot, t=0.0):
    # scipy's brentq numpy-reads f(x): a forced backend's CUDA value must reach it
    # on the host
    return to_host(_rlfunc(rl, lz, pot, t=t))


def _rlfunc(rl, lz, pot, t=0.0):
    """Function that gives rvc-lz"""
    thisvcirc = vcirc(pot, rl, t=t, use_physical=False)
    return rl * thisvcirc - lz


def _rlFindStart(rl, lz, pot, t=0.0, lower=False):
    """find a starting interval for rl"""
    rtry = 2.0 * rl
    while (2.0 * lower - 1.0) * _rlfunc(rtry, lz, pot, t=t) > 0.0:
        if lower:
            rtry /= 2.0
        else:
            rtry *= 2.0
    return rtry


def _rl_array(pot, lz, t=0.0):
    """rl for an array of |lz|: the scalar bracket, bisected for all elements at once"""

    def _rlfunc_host(r, l, pot, t=0.0):  # numpy values: a forced backend's too
        return r * as_numpy(vcirc(pot, r, t=t, use_physical=False)) - l

    hi = 2.0 * lz
    grow = _rlfunc_host(hi, lz, pot, t=t) < 0.0
    while numpy.any(grow):
        hi[grow] *= 2.0
        grow[grow] = _rlfunc_host(hi[grow], lz[grow], pot, t=t) < 0.0
    lo = numpy.full(lz.shape, 10.0**-5.0)
    shrink = _rlfunc_host(lo, lz, pot, t=t) > 0.0
    while numpy.any(shrink):
        lo[shrink] /= 2.0
        shrink[shrink] = _rlfunc_host(lo[shrink], lz[shrink], pot, t=t) > 0.0
    # to brentq's default rtol (relative, so small radii are as precise as large
    # ones); 1100 halvings span any finite bracket
    for _ in range(1100):
        if not numpy.any(hi - lo > 4.0 * numpy.finfo(float).eps * hi):
            break
        mid = 0.5 * (lo + hi)
        below = _rlfunc_host(mid, lz, pot, t=t) < 0.0
        lo = numpy.where(below, mid, lo)
        hi = numpy.where(below, hi, mid)
    return 0.5 * (lo + hi)


def _pot_grad_namespace(Pot, any_backend=False):
    """The array namespace of a gradient-carrying parameter of ``Pot``, else None.

    A differentiated potential PARAMETER is invisible from a root-finder's own
    argument, so rl/rE ask this before choosing the scipy or the backend solver.
    Answered by inspecting the stored parameters rather than by evaluating the
    potential: an evaluation probe has to pick a radius, and a plain-float
    radius would be the very float-coordinate call this decides about.

    Gated on a gradient (traced or grad-tracking) rather than is_backend_array
    so a merely-forced backend keeps the scipy path, and its numbers, unchanged;
    ``any_backend=True`` matches the parameters' FRAMEWORK instead (picking the
    autodiff engine, where a jax tracer cannot multiply a torch tensor). See
    ``galpy.backend.param_grad_namespace``.
    """
    return param_grad_namespace(Pot, any_backend=any_backend)


def _pot_backend_namespace(Pot):
    """The namespace of a backend-array parameter of ``Pot`` -- differentiated or
    not -- else None: a backend input turns the backend on, under a forced
    jax/torch backend too (forcing runs as much as possible on the backend). A
    forced numpy pin (galpy's own host-side steps) wins. (Whether something is
    DIFFERENTIATED is ``_pot_grad_namespace``'s question.)"""
    from ..backend._input import _grad_param

    if forced_backend() == "numpy":
        return None
    p = _grad_param(Pot)
    return None if p is None else namespace_from_arrays((p,))


def _pot_data_namespace(Pots, *xs):
    """``resolve_namespace(*xs)`` with a backend parameter of any of ``Pots``
    counted as data: at Python-float ``xs`` it needs no use() block (a forced
    backend still wins)."""
    xp = resolve_namespace(*xs)
    if xp is numpy:
        for Pot in Pots:
            gxp = _pot_backend_namespace(Pot)
            if gxp is not None:
                return gxp
    return xp


def _pot_solve_namespace(Pot, *xs):
    """The backend namespace of a root solve over ``Pot``: the backend ``xs``
    (followed), else a backend parameter of ``Pot``, else a forced/context
    jax/torch default; None for numpy."""
    bk = [x for x in xs if is_backend_array(x)]
    if bk:
        return namespace_from_arrays(bk)
    xp = _pot_backend_namespace(Pot)
    if xp is not None:
        return xp
    xp = resolve_namespace()
    return None if xp is numpy else xp


def _abs_backend(x):
    """``|x|`` in the namespace of ``x`` (xp.abs; torch has no fabs)."""
    return get_namespace(x).abs(x)


def _backend_rootbracket(func, anchor, *, lower_default=1e-5, hi0=2.0, nsteps=60):
    r"""Bracket a single root of an INCREASING ``func`` for the backend path.

    Returns ``(hi, lo)`` backend arrays bracketing the sign change of ``func``
    (``func(lo) < 0 < func(hi)``), built BRANCH-FREE so it works under jit/grad
    (no Python comparison on traced values). ``anchor`` is any backend array
    whose device/dtype the bracket is built on; ``hi0`` may be a scalar OR a
    backend array (an ``lz``-/``E``-dependent starting upper bound). Starting
    from ``lo = lower_default`` and ``hi = max(hi0, 10*lower_default)``, a FIXED
    schedule of ``nsteps`` namespace steps doubles ``hi`` while ``func(hi) <= 0``
    and halves ``lo`` while ``func(lo) >= 0`` -- so the bracket grows to contain
    the root regardless of magnitude.

    These endpoints carry no gradient to the root: the backend ``brentq``
    detaches the bisection root and recovers the exact implicit-function
    sensitivity from ``func``'s parameters, so the bracket only needs to contain
    the root. ``func`` must be monotone increasing on the relevant range (true
    for ``r*vc(r) - lz`` and for ``rE``/``zvc`` energy residuals).
    """
    from ..backend.optimize import iterate_bracket

    xp = get_namespace(anchor)
    one = xp.ones_like(xp.asarray(anchor) * 1.0)
    lo = one * lower_default
    hi = xp.maximum(one * hi0, one * (10.0 * lower_default))

    def step(b):
        # Grow hi while func(hi) <= 0 (root still above hi); shrink lo while
        # func(lo) >= 0 (root still below lo).
        return xp.stack(
            [
                xp.where(func(b[0]) < 0.0, b[0] * 2.0, b[0]),
                xp.where(func(b[1]) > 0.0, b[1] * 0.5, b[1]),
            ]
        )

    # eager, it stops once a step changes nothing; traced, a lax.fori_loop
    # instead of nsteps unrolled copies of func in the jaxpr
    b = iterate_bracket(step, xp.stack([hi, lo]), nsteps)
    return b[0], b[1]


@potential_positional_arg
@physical_conversion("position", pop=True)
@potential_list_of_potentials_input
def rE(Pot, E, t=0.0):
    """
    Calculate the radius of a circular orbit with energy E.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or a combined potential formed using addition (pot1+pot2+…).
    E : float or Quantity
        Energy.
    t : float, optional
        Time (default is 0.0).

    Returns
    -------
    radius : float
        Radius.

    Notes
    -----
    - 2022-04-06 - Written - Bovy (UofT)

    - An efficient way to call this function on many objects is provided as the Orbit method rE.

    See Also
    --------
    Orbit.rE

    """
    E = conversion.parse_energy(E, **conversion.get_physical(Pot))
    # Same as rl: vc^2/2 + Phi(rE) - E depends on the potential too, so a
    # plain-float E against a backend potential takes the backend solver.
    _xp = _pot_solve_namespace(Pot, E)
    if _xp is not None:
        # jax/torch: implicit-diff bracketed root of vc(r)^2/2 + Phi(r,0) - E,
        # which increases with r, so d rE / d E (and through theta) flows. The
        # bracket is found branch-free; the solve closes over the live E.
        from ..backend.optimize import brentq as _bk_brentq

        # as in rl: lift a plain-float E so the bracket radii reach the potential
        # in ITS namespace rather than as numpy floats
        if not is_backend_array(E):
            (E,) = coerce_coords(_xp, E)
        f = lambda r: _rEfunc(r, E, Pot, t)
        rstart, rlower = _backend_rootbracket(f, E, lower_default=1e-5, hi0=2.0)
        return _bk_brentq(f, rlower, rstart, maxiter=200, elementwise=True)
    # Find interval
    rstart = _rEFindStart(1.0, E, Pot, t=t)
    try:
        return optimize.brentq(
            on_host(_rEfunc),
            10.0**-5.0,
            rstart,
            args=(E, Pot, t),
            maxiter=200,
            disp=False,
        )
    except ValueError:  # Probably E small and starting rE to great
        rlower = _rEFindStart(10.0**-5.0, E, Pot, t=t, lower=True)
        # a relative tolerance: brentq's default absolute xtol=2e-12 is only
        # ~1e-4 of an rE below 1e-5 (the radii this bracket is for)
        return optimize.brentq(
            on_host(_rEfunc), rlower, rstart, args=(E, Pot, t), xtol=1e-300
        )


def _rEfunc(rE, E, pot, t=0.0):
    """Function that gives vc^2/2+Pot(rc)-E"""
    thisvcirc = vcirc(pot, rE, t=t, use_physical=False)
    # z=0 anchored on rE: a plain 0.0 stays a Python float for numpy rE (so the
    # scipy path is byte-identical) but becomes a backend zero array for a
    # jax/torch rE (torch's xp.sqrt rejects a bare Python float in the planar
    # potential evaluation).
    z0 = 0.0 * rE
    return thisvcirc**2.0 / 2.0 + _evaluatePotentials(pot, rE, z0, t=t) - E


def _rEFindStart(rE, E, pot, t=0.0, lower=False):
    """find a starting interval for rE"""
    rtry = 2.0 * rE
    while (2.0 * lower - 1.0) * _rEfunc(rtry, E, pot, t=t) > 0.0:
        if lower:
            rtry /= 2.0
        else:
            rtry *= 2.0
    return rtry


@potential_positional_arg
@physical_conversion("action", pop=True)
@potential_list_of_potentials_input
def LcE(Pot, E, t=0.0):
    """
    Calculate the angular momentum of a circular orbit with energy E.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or a combined potential formed using addition (pot1+pot2+…).
    E : float or Quantity
        Energy.
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float or Quantity
        Angular momentum of circular orbit with energy E

    Notes
    -----
    - 2022-04-06 - Written - Bovy (UofT)

    """
    thisrE = rE(Pot, E, t=t, use_physical=False)
    return thisrE * vcirc(Pot, thisrE, use_physical=False)


@potential_positional_arg
@physical_conversion("position", pop=True)
@potential_list_of_potentials_input
def lindbladR(Pot, OmegaP, m=2, t=0.0, **kwargs):
    """
    Calculate the radius of a Lindblad resonance.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or a combined potential formed using addition (pot1+pot2+…).
    OmegaP : float or Quantity
        Pattern speed.
    m : int or str, optional
        Order of the resonance (as in m(O-Op)=kappa (negative m for outer)).
        Use m='corotation' for corotation (default: 2).
    t : float or Quantity, optional
        Time (default: 0.0).
    **kwargs
        Additional arguments to be passed to scipy.optimize.brentq.

    Returns
    -------
    float or Quantity or None
        Radius of Lindblad resonance, None if there is no resonance.

    Notes
    -----
    - 2011-10-09 - Written - Bovy (IAS)

    """
    OmegaP = conversion.parse_frequency(OmegaP, **conversion.get_physical(Pot))
    if isinstance(m, str):
        if "corot" in m.lower():
            corotation = True
        else:
            raise OSError(
                "'m' input not recognized, should be an integer or 'corotation'"
            )
    else:
        corotation = False
    _xp = _pot_solve_namespace(Pot, OmegaP)
    if _xp is not None:
        return _lindbladR_backend(_xp, Pot, OmegaP, m, t, corotation, kwargs)
    if corotation:
        try:
            out = optimize.brentq(
                on_host(_corotationR_eq),
                0.0000001,
                1000.0,
                args=(Pot, OmegaP, t),
                **kwargs,
            )
        except ValueError:
            try:
                # Sometimes 0.0000001 is numerically too small to start...
                out = optimize.brentq(
                    on_host(_corotationR_eq),
                    0.01,
                    1000.0,
                    args=(Pot, OmegaP, t),
                    **kwargs,
                )
            except ValueError:
                return None
        except RuntimeError:  # pragma: no cover
            raise
        return out
    else:
        try:
            out = optimize.brentq(
                on_host(_lindbladR_eq),
                0.0000001,
                1000.0,
                args=(Pot, OmegaP, m, t),
                **kwargs,
            )
        except ValueError:
            return None
        except RuntimeError:  # pragma: no cover
            raise
        return out


def _lindbladR_backend(xp, Pot, OmegaP, m, t, corotation, kwargs):
    """lindbladR on the backend: the numpy brackets, an implicit-diff root. A
    bracket without a sign change means no resonance (None), as in numpy; a
    traced residual cannot be tested, so its bracket is taken as given."""
    from ..backend.optimize import brentq as _bk_brentq

    if not is_backend_array(OmegaP):
        (OmegaP,) = coerce_coords(xp, OmegaP)
    if corotation:
        f = lambda R: _corotationR_eq(R, Pot, OmegaP, t)
        lows = (0.0000001, 0.01)  # numpy retries from 0.01
    else:
        f = lambda R: _lindbladR_eq(R, Pot, OmegaP, m, t)
        lows = (0.0000001,)
    hi = 1000.0 + 0.0 * OmegaP
    bkw = {k: kwargs[k] for k in ("xtol", "rtol", "maxiter") if k in kwargs}
    for lo in lows:
        lo = lo + 0.0 * OmegaP
        sign = f(lo) * f(hi)
        if under_trace(sign) or not bool(sign > 0.0):
            return _bk_brentq(f, lo, hi, elementwise=True, **bkw)
    return None


def _corotationR_eq(R, Pot, OmegaP, t=0.0):
    return omegac(Pot, R, t=t, use_physical=False) - OmegaP


def _lindbladR_eq(R, Pot, OmegaP, m, t=0.0):
    return m * (omegac(Pot, R, t=t, use_physical=False) - OmegaP) - epifreq(
        Pot, R, t=t, use_physical=False
    )


@potential_positional_arg
@potential_physical_input
@physical_conversion("frequency", pop=True)
@backend_input("R", "t")
@potential_list_of_potentials_input
def omegac(Pot, R, t=0.0):
    """
    Calculate the circular angular speed velocity at R in potential Pot.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : float or Quantity
        Galactocentric radius.
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float or Quantity
        Circular angular speed.

    Notes
    -----
    - 2011-10-09 - Written - Bovy (IAS)

    """
    from ..potential import evaluateplanarRforces

    # numpy -> xp IS numpy (byte-identical); jax/torch -> differentiable sqrt.
    xp = get_namespace(R)
    try:
        return xp.sqrt(-evaluateplanarRforces(Pot, R, t=t, use_physical=False) / R)
    except PotentialError:
        from ..potential import RZToplanarPotential

        Pot = RZToplanarPotential(Pot)
        return xp.sqrt(-evaluateplanarRforces(Pot, R, t=t, use_physical=False) / R)


@potential_physical_input
@physical_conversion("velocity", pop=True)
@backend_input("R", "phi", "t")
@potential_list_of_potentials_input
def vcirc(Pot, R, phi=None, t=0.0):
    """
    Calculate the circular velocity at R in potential Pot.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : float or Quantity
        Galactocentric radius.
    phi : float or Quantity, optional
        Azimuth to use for non-axisymmetric potentials.
    t : float or Quantity, optional
        Instantaneous time (default: 0.0)
    Returns
    -------
    float or Quantity
        Circular rotation velocity.

    Notes
    -----
    - 2011-10-09 - Written - Bovy (IAS)
    - 2016-06-15 - Added phi= keyword for non-axisymmetric potential - Bovy (UofT)

    """
    from ..potential import PotentialError, evaluateplanarRforces

    try:
        F = evaluateplanarRforces(Pot, R, phi=phi, t=t, use_physical=False)
    except PotentialError:
        from ..potential import toPlanarPotential

        F = evaluateplanarRforces(
            toPlanarPotential(Pot), R, phi=phi, t=t, use_physical=False
        )
    # numpy -> xp IS numpy (byte-identical); jax/torch -> differentiable sqrt. A
    # backend force at a Python-float R (a differentiated parameter) is data too.
    xp = prefer_backend_namespace(R, F)
    (R,) = coerce_coords(xp, R)  # a numpy R array cannot multiply a tensor
    # forced numpy with backend potential parameters: read the force on the host
    rd = to_host if xp is numpy else (lambda v: v)
    return xp.sqrt(-R * rd(F))


@potential_physical_input
@physical_conversion("frequency", pop=True)
@backend_input("R", "phi", "t")
@potential_list_of_potentials_input
def dvcircdR(Pot, R, phi=None, t=0.0):
    """
    Calculate the derivative of the circular velocity wrt R at R in potential Pot.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : float or Quantity
        Galactocentric radius.
    phi : float or Quantity, optional
        Azimuth to use for non-axisymmetric potentials.
    t : float, optional
        Instantaneous time (default: 0)

    Returns
    -------
    float or Quantity
        Derivative of the circular rotation velocity wrt R.

    Notes
    -----
    - 2013-01-08 - Written - Bovy (IAS)
    - 2016-06-28 - Added phi= keyword for non-axisymmetric potential - Bovy (UofT)

    """
    from ..potential import (
        PotentialError,
        evaluateplanarR2derivs,
        evaluateplanarRforces,
    )

    tvc = vcirc(Pot, R, phi=phi, t=t, use_physical=False)
    try:
        return (
            0.5
            * (
                -evaluateplanarRforces(Pot, R, phi=phi, t=t, use_physical=False)
                + R * evaluateplanarR2derivs(Pot, R, phi=phi, t=t, use_physical=False)
            )
            / tvc
        )
    except PotentialError:
        from ..potential import RZToplanarPotential

        Pot = RZToplanarPotential(Pot)
        return (
            0.5
            * (
                -evaluateplanarRforces(Pot, R, phi=phi, t=t, use_physical=False)
                + R * evaluateplanarR2derivs(Pot, R, phi=phi, t=t, use_physical=False)
            )
            / tvc
        )


@potential_physical_input
@physical_conversion("velocity", pop=True)
@backend_input("R", "t")
@potential_list_of_potentials_input
def vesc(Pot, R, t=0.0):
    """
    Calculate the escape velocity at R for potential Pot.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : numpy.ndarray or Quantity
        Galactocentric radius.
    t : float, optional
        Time (default is 0.0).

    Returns
    -------
    numpy.ndarray or Quantity
        Escape velocity.

    Notes
    -----
    - 2011-10-09 - Written - Bovy (IAS)

    """
    from ..potential import PotentialError, evaluateplanarPotentials

    xp = get_namespace(R)
    try:
        return xp.sqrt(
            2.0
            * (
                evaluateplanarPotentials(Pot, _INF, t=t, use_physical=False)
                - evaluateplanarPotentials(Pot, R, t=t, use_physical=False)
            )
        )
    except PotentialError:
        from ..potential import RZToplanarPotential

        Pot = RZToplanarPotential(Pot)
        return xp.sqrt(
            2.0
            * (
                evaluateplanarPotentials(Pot, _INF, t=t, use_physical=False)
                - evaluateplanarPotentials(Pot, R, t=t, use_physical=False)
            )
        )


@potential_list_of_potentials_input
def calcRotcurve(Pot, Rs, phi=None, t=0.0):
    """
    Calculate the rotation curve for this potential (in the z=0 plane for non-spherical potentials).

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    Rs : numpy.ndarray or float
        Radius(i).
    phi : float or Quantity, optional
        Azimuth to use for non-axisymmetric potentials.
    t : float or Quantity, optional
        Instantaneous time (default: 0.0)

    Returns
    -------
    numpy.ndarray
        Array of circular rotation velocities.

    Notes
    -----
    - 2011-04-13 - Written - Bovy (NYU)
    - 2016-06-15 - Added phi= keyword for non-axisymmetric potential - Bovy (UofT)

    """
    try:
        grid = len(Rs)
    except TypeError:
        grid = 1
        Rs = numpy.array([Rs])
    rotcurve = numpy.zeros(grid)
    for ii in range(grid):
        rotcurve[ii] = vcirc(Pot, Rs[ii], phi=phi, t=t, use_physical=False)
    return rotcurve


@potential_list_of_potentials_input
def calcEscapecurve(Pot, Rs, t=0.0):
    """
    Calculate the escape velocity curve for this potential (in the z=0 plane for non-spherical potentials).

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    Rs : numpy.ndarray or Quantity
        Radius(i).
    t : float, optional
        Instantaneous time (default is 0.0).

    Returns
    -------
    numpy.ndarray or Quantity
        Array of v_esc.

    Raises
    ------
    AttributeError
        Escape velocity curve plotting for non-axisymmetric potentials is not currently supported.

    Notes
    -----
    - 2011-04-16 - Written - Bovy (NYU)

    """
    isList = isinstance(Pot, list)
    isNonAxi = (isList and Pot[0].isNonAxi) or (not isList and Pot.isNonAxi)
    if isNonAxi:
        raise AttributeError(
            "Escape velocity curve plotting for non-axisymmetric potentials is not currently supported"
        )
    try:
        grid = len(Rs)
    except TypeError:
        grid = 1
        Rs = numpy.array([Rs])
    esccurve = numpy.zeros(grid)
    for ii in range(grid):
        esccurve[ii] = vesc(Pot, Rs[ii], t=t, use_physical=False)
    return esccurve


@potential_list_of_potentials_input
def plotRotcurve(Pot, *args, **kwargs):
    """
    Plot the rotation curve for this potential (in the z=0 plane for non-spherical potentials).

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    Rrange : numpy.ndarray or Quantity
        Range in R to consider (needs to be in the units that you are plotting).
    grid : int, optional
        Number of grid points in R.
    phi : float or Quantity, optional
        Azimuth to use for non-axisymmetric potentials.
    savefilename : str, optional
        Save to or restore from this savefile (pickle).
    *args
        Arguments passed to `galpy.util.plot.plot`.
    **kwargs
        Keyword arguments passed to `galpy.util.plot.plot`.

    Returns
    -------
    matplotlib.Axes
        Axes on which the plot was drawn.

    Notes
    -----
    - 2010-07-10 - Written - Bovy (NYU)
    - 2016-06-15 - Added phi= keyword for non-axisymmetric potential - Bovy (UofT)

    """
    # Using physical units or not?
    potro = Pot._ro
    roSet = Pot._roSet
    potvo = Pot._vo
    voSet = Pot._voSet
    # Following just to deal with Quantity ro/vo and check whether they are set
    _ro = conversion.parse_length(kwargs.get("ro", None), ro=potro)
    _vo = conversion.parse_velocity(kwargs.get("vo", None), vo=potvo)
    if (
        kwargs.get("use_physical", True)
        and (not _ro is None or roSet)
        and (not _vo is None or voSet)
    ):
        use_physical = True
        potro = kwargs.get("ro", potro)
        potvo = kwargs.get("vo", potvo)
        xlabel = r"$R\,(\mathrm{kpc})$"
        ylabel = r"$v_c(R)\,(\mathrm{km\,s}^{-1})$"
        Rrange = kwargs.pop("Rrange", [0.01 * potro, 5.0 * potro])
    else:
        use_physical = False
        xlabel = r"$R/R_0$"
        ylabel = r"$v_c(R)/v_c(R_0)$"
        Rrange = kwargs.pop("Rrange", [0.01, 5.0])
    # Parse ro
    potro = conversion.parse_length_kpc(potro)
    potvo = conversion.parse_velocity_kms(potvo)
    Rrange[0] = conversion.parse_length_kpc(Rrange[0])
    Rrange[1] = conversion.parse_length_kpc(Rrange[1])
    if use_physical:
        Rrange[0] /= potro
        Rrange[1] /= potro
    grid = kwargs.pop("grid", 1001)
    savefilename = kwargs.pop("savefilename", None)
    phi = kwargs.pop("phi", None)
    if not savefilename is None and os.path.exists(savefilename):
        print("Restoring savefile " + savefilename + " ...")
        savefile = open(savefilename, "rb")
        rotcurve = load_pickle(savefile)
        Rs = load_pickle(savefile)
        savefile.close()
    else:
        Rs = numpy.linspace(Rrange[0], Rrange[1], grid)
        rotcurve = calcRotcurve(Pot, Rs, phi=phi)
        if not savefilename == None:
            print("Writing savefile " + savefilename + " ...")
            savefile = open(savefilename, "wb")
            pickle.dump(rotcurve, savefile)
            pickle.dump(Rs, savefile)
            savefile.close()
    if use_physical:
        Rs *= potro
        rotcurve *= potvo
        Rrange[0] *= potro
        Rrange[1] *= potro
    if not "xlabel" in kwargs:
        kwargs["xlabel"] = xlabel
    if not "ylabel" in kwargs:
        kwargs["ylabel"] = ylabel
    if not "xrange" in kwargs:
        kwargs["xrange"] = Rrange
    if not "yrange" in kwargs:
        kwargs["yrange"] = [0.0, 1.2 * numpy.amax(rotcurve)]
    kwargs.pop("ro", None)
    kwargs.pop("vo", None)
    kwargs.pop("use_physical", None)
    return plot.plot(Rs, rotcurve, *args, **kwargs)


@potential_list_of_potentials_input
def plotEscapecurve(Pot, *args, **kwargs):
    """
    Plot the escape velocity curve for this potential (in the z=0 plane for non-spherical potentials).

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    Rrange : numpy.ndarray or Quantity, optional
        Range in R to consider (can be Quantity).
    grid : int, optional
        Grid in R.
    savefilename : str, optional
        Save to or restore from this savefile (pickle).
    *args, **kwargs : dict
        Arguments and keyword arguments for `galpy.util.plot.plot`.

    Returns
    -------
    matplotlib.AxesSubplot
        Plot to output device.

    Notes
    -----
    - 2010-08-08 - Written by Bovy (NYU).

    """
    # Using physical units or not?
    potro = Pot._ro
    roSet = Pot._roSet
    potvo = Pot._vo
    voSet = Pot._voSet
    # Following just to deal with Quantity ro/vo and check whether they are set
    _ro = conversion.parse_length(kwargs.get("ro", None), ro=potro)
    _vo = conversion.parse_velocity(kwargs.get("vo", None), vo=potvo)
    if (
        kwargs.get("use_physical", True)
        and (not _ro is None or roSet)
        and (not _vo is None or voSet)
    ):
        use_physical = True
        potro = kwargs.get("ro", potro)
        potvo = kwargs.get("vo", potvo)
        xlabel = r"$R\,(\mathrm{kpc})$"
        ylabel = r"$v_e(R)\,(\mathrm{km\,s}^{-1})$"
        Rrange = kwargs.pop("Rrange", [0.01 * potro, 5.0 * potro])
    else:
        use_physical = False
        xlabel = r"$R/R_0$"
        ylabel = r"$v_e(R)/v_c(R_0)$"
        Rrange = kwargs.pop("Rrange", [0.01, 5.0])
    # Parse ro
    potro = conversion.parse_length_kpc(potro)
    potvo = conversion.parse_velocity_kms(potvo)
    Rrange[0] = conversion.parse_length_kpc(Rrange[0])
    Rrange[1] = conversion.parse_length_kpc(Rrange[1])
    if use_physical:
        Rrange[0] /= potro
        Rrange[1] /= potro
    grid = kwargs.pop("grid", 1001)
    savefilename = kwargs.pop("savefilename", None)
    if not savefilename == None and os.path.exists(savefilename):
        print("Restoring savefile " + savefilename + " ...")
        savefile = open(savefilename, "rb")
        esccurve = load_pickle(savefile)
        Rs = load_pickle(savefile)
        savefile.close()
    else:
        Rs = numpy.linspace(Rrange[0], Rrange[1], grid)
        esccurve = calcEscapecurve(Pot, Rs)
        if not savefilename == None:
            print("Writing savefile " + savefilename + " ...")
            savefile = open(savefilename, "wb")
            pickle.dump(esccurve, savefile)
            pickle.dump(Rs, savefile)
            savefile.close()
    if use_physical:
        Rs *= potro
        esccurve *= potvo
        Rrange[0] *= potro
        Rrange[1] *= potro
    if not "xlabel" in kwargs:
        kwargs["xlabel"] = xlabel
    if not "ylabel" in kwargs:
        kwargs["ylabel"] = ylabel
    if not "xrange" in kwargs:
        kwargs["xrange"] = Rrange
    if not "yrange" in kwargs:
        kwargs["yrange"] = [
            0.0,
            1.2 * numpy.amax(esccurve[True ^ numpy.isnan(esccurve)]),
        ]
    kwargs.pop("ro", None)
    kwargs.pop("vo", None)
    kwargs.pop("use_physical", None)
    return plot.plot(Rs, esccurve, *args, **kwargs)


@potential_list_of_potentials_input
def nemo_accname(Pot):
    """
    Return the accname potential name for use of this potential or a combined potential formed using addition (pot1+pot2+…) with NEMO.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)

    Returns
    -------
    str
        Acceleration name in the correct format to give to accname=

    Notes
    -----
    - 2014-12-18 - Written - Bovy (IAS)

    """
    if isinstance(Pot, Potential):
        return Pot.nemo_accname()
    else:  # pragma: no cover
        raise PotentialError(
            "Input to 'nemo_accname' is neither a Potential-instance or a combination of such instances"
        )


@potential_list_of_potentials_input
def nemo_accpars(Pot, vo, ro):
    """
    Return the accpars potential parameters for use of this potential or a combined potential formed using addition (pot1+pot2+…) with NEMO.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
    vo : float
        Velocity unit in km/s.
    ro : float
        Length unit in kpc.

    Returns
    -------
    str
        Accpars string in the correct format to give to accpars.

    Notes
    -----
    - 2014-12-18 - Written - Bovy (IAS)

    """
    if isinstance(Pot, Potential):
        return Pot.nemo_accpars(vo, ro)
    else:  # pragma: no cover
        raise PotentialError(
            "Input to 'nemo_accpars' is neither a Potential-instance or a combination of such instances"
        )


@potential_list_of_potentials_input
def to_amuse(
    Pot, t=0.0, tgalpy=0.0, reverse=False, ro=None, vo=None
):  # pragma: no cover
    """
    Return an AMUSE representation of a galpy Potential or a combined potential formed using addition (pot1+pot2+…)

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential(s) to convert to an AMUSE representation.
    t : float, optional
        Initial time in AMUSE (can be in internal galpy units or AMUSE units), by default 0.0.
    tgalpy : float, optional
        Initial time in galpy (can be in internal galpy units or AMUSE units); because AMUSE initial times have to be positive, this is useful to set if the initial time in galpy is negative, by default 0.0.
    reverse : bool, optional
        Set whether the galpy potential evolves forwards or backwards in time (default: False); because AMUSE can only integrate forward in time, this is useful to integrate backward in time in AMUSE, by default False.
    ro : float, optional
        Length unit in kpc, by default None.
    vo : float, optional
        Velocity unit in km/s, by default None.

    Returns
    -------
    AMUSE representation of Pot.

    Notes
    -----
    - 2019-08-04 - Written - Bovy (UofT)
    - 2019-08-12 - Implemented actual function - Webb (UofT)

    """
    try:
        from . import amuse
    except ImportError:
        raise ImportError(
            "To obtain an AMUSE representation of a galpy potential, you need to have AMUSE installed"
        )
    if ro is None or vo is None:
        physical_dict = get_physical(Pot)
        if ro is None:
            ro = physical_dict.get("ro")
        if vo is None:
            vo = physical_dict.get("vo")
    return amuse.galpy_profile(Pot, t=t, tgalpy=tgalpy, ro=ro, vo=vo)


@potential_list_of_potentials_input
def turn_physical_off(Pot):
    """
    Turn off automatic returning of outputs in physical units.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential(s) to turn off automatic returning of outputs in physical units.

    Returns
    -------
    None

    Notes
    -----
    - 2016-01-30 - Written - Bovy (UofT)

    """
    Pot.turn_physical_off()
    return None


@potential_list_of_potentials_input
def turn_physical_on(Pot, ro=None, vo=None):
    """
    Turn on automatic returning of outputs in physical units.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential(s) to turn on automatic returning of outputs in physical units.
    ro : float or Quantity, optional
        Reference distance (kpc). Default is None.
    vo : float or Quantity, optional
        Reference velocity (km/s). Default is None.

    Returns
    -------
    None

    Notes
    -----
    - 2016-01-30 - Written - Bovy (UofT)

    """
    Pot.turn_physical_on(ro=ro, vo=vo)
    return None


def _flatten_list(L):
    from .CompositePotential import CompositePotential
    from .linearCompositePotential import linearCompositePotential
    from .linearPotential import linearPotential
    from .planarCompositePotential import planarCompositePotential
    from .planarForce import planarForce

    for item in L:
        # Check if item is a CompositePotential - if so, recursively flatten its components
        if isinstance(
            item,
            (CompositePotential, planarCompositePotential, linearCompositePotential),
        ):
            # Iterate over the composite potential to get its components, then flatten those
            for component in item:
                yield from _flatten_list([component])
        # Check if item is a single Force/Potential/planarForce/linearPotential instance (not composite)
        # If so, yield it directly without trying to iterate
        # This prevents infinite recursion now that single potentials are iterable
        elif isinstance(item, (Force, planarForce, linearPotential)):
            yield item
        else:
            # For non-Force items (like lists), try to iterate
            try:
                yield from _flatten_list(item)
            except TypeError:
                yield item


def flatten(Pot):
    """
    Flatten a possibly nested list of Potential instances into a flat list.

    Parameters
    ----------
    Pot : list or Potential instance
        List (possibly nested) of Potential instances.

    Returns
    -------
    list
        Flattened list of Potential instances.

    Notes
    -----
    - 2018-03-14 - Written - Bovy (UofT).

    """
    if isinstance(Pot, Potential):
        return Pot
    elif isinstance(Pot, list):
        return list(_flatten_list(Pot))
    else:
        return Pot


def _check_c(Pot, dxdv=False, dxdv3d=False, dens=False):
    """
    Check whether a potential or a combined potential formed using addition (pot1+pot2+…) has a C implementation.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or a combined potential formed using addition (pot1+pot2+…) to check.
    dxdv : bool, optional
        If True, check whether the potential has a (planar) dxdv implementation in C.
    dxdv3d : bool, optional
        If True, check whether the potential has the full 3D Hessian wired in C, as
        required by the 3D variational equations (integrate_dxdv on a 6D orbit).
        Stricter than dxdv (which only guarantees the planar 2D Hessian).
    dens : bool, optional
        If True, check whether the potential has its density implemented in C.

    Returns
    -------
    bool
        True if a C implementation exists, False otherwise.

    Notes
    -----
    - 2014-02-17 - Written - Bovy (IAS)
    - 2017-07-01 - Generalized to dxdv, added general support for WrapperPotentials, and added support for planarPotentials.
    - 2026-06-04 - Added dxdv3d for the 3D variational equations - Bovy (UofT)

    """
    Pot = flatten(Pot)
    from ..potential import linearPotential, planarForce

    if dxdv3d:
        hasC_attr = "hasC_dxdv3d"
    elif dxdv:
        hasC_attr = "hasC_dxdv"
    elif dens:
        hasC_attr = "hasC_dens"
    else:
        hasC_attr = "hasC"
    from .WrapperPotential import (
        WrapperPotential,
        parentWrapperPotential,
        planarWrapperPotential,
    )

    if isinstance(Pot, list):
        return numpy.all(
            numpy.array(
                [_check_c(p, dxdv=dxdv, dxdv3d=dxdv3d, dens=dens) for p in Pot],
                dtype="bool",
            )
        )
    elif isinstance(
        Pot, (parentWrapperPotential, WrapperPotential, planarWrapperPotential)
    ):
        # A wrapper's C implementation of a given capability is
        # modulation x <that same capability of the wrapped potential>, so the
        # wrapped potential must itself satisfy the SAME check (propagate the
        # flag) -- not merely have a base C implementation. getattr's default
        # handles wrappers that predate the attribute (treat as unsupported ->
        # the corresponding path falls back to the Python integrator).
        # NB: 3D-only wrappers (KuzminLikeWrapperPotential,
        # RotateAndTiltWrapperPotential) subclass WrapperPotential DIRECTLY
        # (not the parentWrapperPotential delegator), so all three wrapper
        # base classes must be checked here for the recursion to apply.
        return bool(
            getattr(Pot, hasC_attr, False)
            * _check_c(Pot._pot, dxdv=dxdv, dxdv3d=dxdv3d, dens=dens)
        )
    elif (
        isinstance(Pot, Force)
        or isinstance(Pot, planarForce)
        or isinstance(Pot, linearPotential)
    ):
        return getattr(Pot, hasC_attr, False)


def _check_backend_compatible(Pot):
    """
    Check whether a potential (or combined/wrapped potential) has backend-aware
    compute methods (jax/torch).

    Potential-facing alias of ``galpy.backend.is_backend_compatible``, the
    general check that answers the same question for any galpy object; see there
    for the recursion (list, composite, wrapper, leaf flag).

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential, list of potentials, or wrapper to check.

    Returns
    -------
    bool
        True iff the target's compute methods are backend-aware.

    Notes
    -----
    - 2026-06-15 - Written - Bovy (UofT)
    - 2026-07-24 - Generalized to all galpy objects in galpy.backend - Bovy (UofT)

    """
    return is_backend_compatible(Pot)


def _dim(Pot):
    """
    Determine the dimensionality of this potential

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)

    Returns
    -------
    int
        Minimum of the dimensionality of all potentials if list; otherwise Pot.dim

    Notes
    -----
    - 2016-04-19 - Written - Bovy (UofT)
    - 2025-12-29 - Just returns Pot.dim now that lists of potentials are being deprecated - Bovy (UofT)

    """
    return Pot.dim


def _isNonAxi(Pot):
    """
    Determine whether this potential is non-axisymmetric

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)

    Returns
    -------
    bool
        True or False depending on whether the potential is non-axisymmetric (note that some potentials might return True, even though for some parameter values they are axisymmetric)

    Notes
    -----
    - 2016-06-16 - Written - Bovy (UofT)

    """
    isList = isinstance(Pot, list)
    if isList:
        isAxis = [not _isNonAxi(p) for p in Pot]
        nonAxi = not numpy.prod(numpy.array(isAxis))
    else:
        try:
            nonAxi = Pot.isNonAxi
        except AttributeError:
            raise PotentialError(
                "'isNonAxi' attribute has not been set for this potential"
            )
    return nonAxi


def kms_to_kpcGyrDecorator(func):
    """Decorator to convert velocities from km/s to kpc/Gyr"""

    @wraps(func)
    def kms_to_kpcGyr_wrapper(*args, **kwargs):
        return func(args[0], velocity_in_kpcGyr(args[1], 1.0), args[2], **kwargs)

    return kms_to_kpcGyr_wrapper


@potential_list_of_potentials_input
@potential_positional_arg
@potential_physical_input
@physical_conversion("position", pop=True)
@backend_input("R", "z", "phi", "t")
def rtide(Pot, R, z, phi=0.0, t=0.0, M=None):
    """
    Calculate the tidal radius for object of mass M assuming a circular orbit as

        .. math::

           r_t^3 = \\frac{GM_s}{\\Omega^2-\\mathrm{d}^2\\Phi/\\mathrm{d}r^2}

        where :math:`M_s` is the cluster mass, :math:`\\Omega` is the circular frequency, and :math:`\\Phi` is the gravitational potential. For non-spherical potentials, we evaluate :math:`\\Omega^2 = (1/r)(\\mathrm{d}\\Phi/\\mathrm{d}r)` and evaluate the derivatives at the given position of the cluster.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : float or Quantity
        Galactocentric radius
    z : float or Quantity
        height
    phi : float or Quantity, optional
        azimuth (default: 0.0)
    t : float or Quantity, optional
        time (default: 0.0)
    M : float or Quantity, optional
        Mass of object (default: None)

    Returns
    -------
    float or Quantity
        Tidal Radius

    Notes
    -----
    - 2018-03-21 - Written - Webb (UofT)

    """
    if M is None:
        # Make sure an object mass is given
        raise PotentialError(
            "Mass parameter M= needs to be set to compute tidal radius"
        )
    xp = get_namespace(R, z)
    # asarray so torch.sqrt accepts a Python-float radicand (no-op on numpy)
    r = xp.sqrt(xp.asarray(R**2.0 + z**2.0))
    omegac2 = -evaluaterforces(Pot, R, z, phi=phi, t=t, use_physical=False) / r
    d2phidr2 = evaluater2derivs(Pot, R, z, phi=phi, t=t, use_physical=False)
    if isinstance(M, numpy.ndarray):  # a numpy mass array follows the forces
        M = like(omegac2, M)
    return (M / (omegac2 - d2phidr2)) ** (1.0 / 3.0)


@potential_list_of_potentials_input
@potential_positional_arg
@potential_physical_input
@physical_conversion("forcederivative", pop=True)
@backend_input("R", "z", "phi", "t")
def ttensor(Pot, R, z, phi=0.0, t=0.0, eigenval=False):
    """
    Calculate the tidal tensor Tij=-d(Psi)(dxidxj)

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : float or Quantity
        Galactocentric radius
    z : float or Quantity
        height
    phi : float or Quantity, optional
        azimuth (default: 0.0)
    t : float or Quantity, optional
        time (default: 0.0)
    eigenval : bool, optional
        return eigenvalues if true (default: False)

    Returns
    -------
    array, shape (3,3) or (3,)
        Tidal tensor or eigenvalues of the tidal tensor

    Notes
    -----
    - 2018-03-21 - Written - Webb (UofT)

    """
    if _isNonAxi(Pot):
        raise PotentialError(
            "Tidal tensor calculation is currently only implemented for axisymmetric potentials"
        )
    # Evaluate forces, angles and derivatives
    Rderiv = -evaluateRforces(Pot, R, z, phi=phi, t=t, use_physical=False)
    phideriv = -evaluatephitorques(Pot, R, z, phi=phi, t=t, use_physical=False)
    R2deriv = evaluateR2derivs(Pot, R, z, phi=phi, t=t, use_physical=False)
    z2deriv = evaluatez2derivs(Pot, R, z, phi=phi, t=t, use_physical=False)
    phi2deriv = evaluatephi2derivs(Pot, R, z, phi=phi, t=t, use_physical=False)
    Rzderiv = evaluateRzderivs(Pot, R, z, phi=phi, t=t, use_physical=False)
    Rphideriv = evaluateRphiderivs(Pot, R, z, phi=phi, t=t, use_physical=False)
    # Temporarily set zphideriv to zero until zphideriv is added to Class
    zphideriv = 0.0
    xp = get_namespace(R, z, phi)
    # phi defaults to the Python float 0.0; anchor it as an array so xp.cos/xp.sin
    # accept it under torch (which rejects bare floats).
    phi = xp.asarray(phi)
    cosphi = xp.cos(phi)
    sinphi = xp.sin(phi)
    cos2phi = cosphi**2.0
    sin2phi = sinphi**2.0
    R2 = R**2.0
    R3 = R**3.0
    # Tidal tensor
    txx = (
        R2deriv * cos2phi
        - Rphideriv * 2.0 * cosphi * sinphi / R
        + Rderiv * sin2phi / R
        + phi2deriv * sin2phi / R2
        + phideriv * 2.0 * cosphi * sinphi / R2
    )
    tyx = (
        R2deriv * sinphi * cosphi
        + Rphideriv * (cos2phi - sin2phi) / R
        - Rderiv * sinphi * cosphi / R
        - phi2deriv * sinphi * cosphi / R2
        + phideriv * (sin2phi - cos2phi) / R2
    )
    tzx = Rzderiv * cosphi - zphideriv * sinphi / R
    tyy = (
        R2deriv * sin2phi
        + Rphideriv * 2.0 * cosphi * sinphi / R
        + Rderiv * cos2phi / R
        + phi2deriv * cos2phi / R2
        - phideriv * 2.0 * sinphi * cosphi / R2
    )
    txy = tyx
    tzy = Rzderiv * sinphi + zphideriv * cosphi / R
    txz = tzx
    tyz = tzy
    tzz = z2deriv
    tij = -xp.stack(
        [
            xp.stack([xp.asarray(txx), xp.asarray(txy), xp.asarray(txz)]),
            xp.stack([xp.asarray(tyx), xp.asarray(tyy), xp.asarray(tyz)]),
            xp.stack([xp.asarray(tzx), xp.asarray(tzy), xp.asarray(tzz)]),
        ]
    )
    if eigenval:
        # numpy>=2.5 (and jax/torch) return complex from eigvals even for this
        # symmetric (real-eigenvalue) tidal tensor; take the real part (no-op on
        # the real arrays numpy<2.5 returns, so byte-identical there).
        return xp.real(xp.linalg.eigvals(tij))
    else:
        return tij


@potential_list_of_potentials_input
@potential_positional_arg
@physical_conversion("position", pop=True)
def zvc(Pot, R, E, Lz, phi=0.0, t=0.0):
    """
    Calculate the zero-velocity curve: z such that Phi(R,z) + Lz/[2R^2] = E (assumes that F_z(R,z) = negative at positive z such that there is a single solution)

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : float or Quantity
        Galactocentric radius.
    E : float or Quantity
        Energy.
    Lz : float or Quantity
        Angular momentum.
    phi : float or Quantity, optional
        Azimuth (default: 0.0).
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float
        z such that Phi(R,z) + Lz/[2R^2] = E.

    Notes
    -----
    - 2020-08-20 - Written - Bovy (UofT)

    """
    R = conversion.parse_length(R, **get_physical(Pot))
    E = conversion.parse_energy(E, **get_physical(Pot))
    Lz = conversion.parse_angmom(Lz, **get_physical(Pot))
    # as for rl: a backend potential takes the backend solver too
    _xp = _pot_solve_namespace(Pot, R, E, Lz)
    if _xp is not None:
        R, E, Lz = coerce_coords(_xp, R, E, Lz)
    Lz2over2R2 = Lz**2.0 / 2.0 / R**2.0
    if _xp is not None:
        # jax/torch: implicit-diff bracketed root of Phi(R,z) + Lz^2/(2R^2) - E,
        # which increases with z, so d zvc / d{R,E,Lz} (and through theta) flows.
        # numpy's z=0 snap and no-solution nan are mirrored branch-free below.
        from ..backend.optimize import brentq as _bk_brentq

        f = lambda z: _evaluatePotentials(Pot, R, z, phi=phi, t=t) + Lz2over2R2 - E
        zhi, _ = _backend_rootbracket(f, R, lower_default=1e-8, hi0=1.0)
        zlo = 0.0 * R  # z starts at 0 (anchored on R for device/dtype)
        # numpy's z=0 snap: at Rmin/Rmax the root is ~sqrt of f(0)'s residual
        f0 = f(zlo)
        unbound = (f(zhi) < 0.0) & (f0 < 1e-8)  # E above Phi at every z
        if not under_trace(unbound) and bool(_xp.any(unbound)):
            raise ValueError(
                "No solution for the zero-velocity curve found for this combination of parameters"
            )
        out = _xp.where(abs(f0) < 1e-8, zlo, _bk_brentq(f, zlo, zhi, elementwise=True))
        # a constant nan (not zlo * nan), so d/d(...) of a solution is not poisoned
        return _xp.where(f0 >= 1e-8, _xp.full_like(zlo, _xp.nan), out)
    # Check z=0 and whether a solution exists
    if (
        numpy.fabs(
            to_host(_evaluatePotentials(Pot, R, 0.0, phi=phi, t=t) + Lz2over2R2 - E)
        )
        < 1e-8
    ):
        return 0.0
    elif _evaluatePotentials(Pot, R, 0.0, phi=phi, t=t) + Lz2over2R2 > E:
        return numpy.nan  # s.t. this does not get plotted
    # Find starting value
    zstart = 1.0
    zmax = 1000.0
    while (
        E - _evaluatePotentials(Pot, R, zstart, phi=phi, t=t) - Lz2over2R2 > 0.0
        and zstart < zmax
    ):
        zstart *= 2.0
    try:
        out = optimize.brentq(
            on_host(
                lambda z: _evaluatePotentials(Pot, R, z, phi=phi, t=t) + Lz2over2R2 - E
            ),
            0.0,
            zstart,
        )
    except ValueError:
        raise ValueError(
            "No solution for the zero-velocity curve found for this combination of parameters"
        )
    return out


@potential_positional_arg
@physical_conversion("position", pop=True)
@potential_list_of_potentials_input
def zvc_range(Pot, E, Lz, phi=0.0, t=0.0):
    """
    Calculate the minimum and maximum radius for which the zero-velocity curve exists for this energy and angular momentum (R such that Phi(R,0) + Lz/[2R^2] = E)

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or a combined potential formed using addition (pot1+pot2+…).
    E : float or Quantity
        Energy.
    Lz : float or Quantity
        Angular momentum.
    phi : float or Quantity, optional
        Azimuth (default: 0.0).
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    numpy.ndarray
        Solutions R such that Phi(R,0) + Lz/[2R^2] = E.

    Notes
    -----
    - 2020-08-20 - Written - Bovy (UofT)
    """
    E = conversion.parse_energy(E, **get_physical(Pot))
    Lz = conversion.parse_angmom(Lz, **get_physical(Pot))
    Lz2over2 = Lz**2.0 / 2.0
    # as for rl (a torch rl() also met the numpy branch's in-place Rstart /= 2)
    _xp = _pot_solve_namespace(Pot, E, Lz)
    if _xp is not None:
        # jax/torch: the two roots of g(R) = Phi(R,0) + Lz^2/(2R^2) - E bracket
        # the guiding radius RLz (g(RLz) < 0 at the effective-potential minimum;
        # g rises to +inf as R->0 via the centrifugal barrier and as R->inf via
        # the potential). Solve each side with an implicit-diff bracketed root
        # so d{Rmin,Rmax} / d{E,Lz} (and through theta) flows, returning a
        # stacked backend array. The numpy-only nan-nan guard (the value-branch
        # on whether any solution exists) is mirrored below with xp.where so the
        # backend path matches numpy when there are no turning points.
        from ..backend.optimize import brentq as _bk_brentq

        RLz = rl(Pot, Lz, t=t, use_physical=False)
        g = lambda R: (
            _evaluatePotentials(Pot, R, 0.0 * R, phi=phi, t=t) + Lz2over2 / R**2.0 - E
        )
        # Left root in (0, RLz]: g(small R) > 0 (barrier), g(RLz) < 0.
        Rmin_lo = 1e-8 + 0.0 * RLz  # tiny lower bound anchored on RLz
        Rmin = _bk_brentq(g, Rmin_lo, RLz, elementwise=True)
        # Right root in [RLz, inf): grow the upper bound until g > 0.
        Rmax_hi, _ = _backend_rootbracket(g, RLz, lower_default=1e-8, hi0=2.0 * RLz)
        Rmax = _bk_brentq(g, RLz, Rmax_hi, elementwise=True)
        xp = get_namespace(RLz)
        # No-solution guard, mirroring the numpy branch: when the effective
        # potential at the guiding radius exceeds E (g(RLz) > 0) there are no
        # turning points, so return [nan, nan]. The roots are computed
        # unconditionally above and stay finite even with no solution, so the
        # selected (has-solution) branch is safe to evaluate eagerly. The
        # no-solution branch MUST be a true constant (xp.full_like, NOT
        # RLz * xp.nan): eager xp.where evaluates both branches and its VJP
        # multiplies the unselected branch's cotangent, so RLz * nan would
        # NaN-poison d{Rmin,Rmax}/dLz in the ordinary has-solution case.
        no_solution = g(RLz) > 0.0
        nan_pair = xp.stack([xp.full_like(RLz, xp.nan), xp.full_like(RLz, xp.nan)])
        return xp.where(no_solution, nan_pair, xp.stack([Rmin, Rmax]))
    # Check whether a solution exists
    RLz = rl(Pot, Lz, t=t, use_physical=False)
    Rstart = RLz
    if _evaluatePotentials(Pot, Rstart, 0.0, phi=phi, t=t) + Lz2over2 / Rstart**2.0 > E:
        return numpy.array([numpy.nan, numpy.nan])
    # Find starting value for Rmin
    Rstartmin = 1e-8
    while (
        _evaluatePotentials(Pot, Rstart, 0, phi=phi, t=t) + Lz2over2 / Rstart**2.0 < E
        and Rstart > Rstartmin
    ):
        Rstart /= 2.0
    Rmin = optimize.brentq(
        on_host(
            lambda R: (
                _evaluatePotentials(Pot, R, 0, phi=phi, t=t) + Lz2over2 / R**2.0 - E
            )
        ),
        Rstart,
        RLz,
    )
    # Find starting value for Rmax
    Rstart = RLz
    Rstartmax = 1000.0
    while (
        _evaluatePotentials(Pot, Rstart, 0, phi=phi, t=t) + Lz2over2 / Rstart**2.0 < E
        and Rstart < Rstartmax
    ):
        Rstart *= 2.0
    Rmax = optimize.brentq(
        on_host(
            lambda R: (
                _evaluatePotentials(Pot, R, 0, phi=phi, t=t) + Lz2over2 / R**2.0 - E
            )
        ),
        RLz,
        Rstart,
    )
    return numpy.array([Rmin, Rmax])


@potential_positional_arg
@physical_conversion("position", pop=True)
@potential_list_of_potentials_input
def rhalf(Pot, t=0.0, INF=numpy.inf):
    """
    Calculate the half-mass radius, the radius of the spherical shell that contains half the total mass.

    Parameters
    ----------
    Pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    t : float or Quantity, optional
        Time (default: 0.0).
    INF : numeric, optional
        Radius at which the total mass is calculated (internal units, just set this to something very large) (default: numpy.inf).

    Returns
    -------
    float
        Half-mass radius.

    Notes
    -----
    - 2021-03-18 - Written - Bovy (UofT)

    """
    _xp = _pot_solve_namespace(Pot)
    if _xp is not None:
        # jax/torch: implicit-diff bracketed root of the increasing M(r)/M - 1/2
        from ..backend.optimize import brentq as _bk_brentq

        tot_mass = mass(Pot, INF, t=t, use_physical=False)
        f = lambda r: mass(Pot, r, t=t, use_physical=False) / tot_mass - 0.5
        rhi, rlo = _backend_rootbracket(f, tot_mass, lower_default=1e-5, hi0=2.0)
        return _bk_brentq(f, rlo, rhi, maxiter=200, elementwise=True)
    tot_mass = mass(Pot, INF, t=t)
    # Find interval
    rhi = _rhalfFindStart(1.0, Pot, tot_mass, t=t)
    rlo = _rhalfFindStart(1.0, Pot, tot_mass, t=t, lower=True)
    return optimize.brentq(
        on_host(_rhalffunc), rlo, rhi, args=(Pot, tot_mass, t), maxiter=200, disp=False
    )


def _rhalffunc(rh, pot, tot_mass, t=0.0):
    return mass(pot, rh, t=t) / tot_mass - 0.5


def _rhalfFindStart(rh, pot, tot_mass, t=0.0, lower=False):
    """find a starting interval for rhalf"""
    rtry = 2.0 * rh
    while (2.0 * lower - 1.0) * _rhalffunc(rtry, pot, tot_mass, t=t) > 0.0:
        if lower:
            rtry /= 2.0
        else:
            rtry *= 2.0
    return rtry


@potential_list_of_potentials_input
@potential_positional_arg
@potential_physical_input
@physical_conversion("time", pop=True)
@backend_input("R", "t")
def tdyn(Pot, R, t=0.0):
    """
    Calculate the dynamical time from tdyn^2 = 3pi/[G<rho>].

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential instance or combination thereof.
    R : float or Quantity
        Galactocentric radius.
    t : float or Quantity, optional
        Time (default: 0.0).

    Returns
    -------
    float
        Dynamical time.

    Notes
    -----
    - 2021-03-18 - Written - Bovy (UofT)

    """
    xp = get_namespace(R)
    return 2.0 * numpy.pi * R * xp.sqrt(R / mass(Pot, R, use_physical=False))

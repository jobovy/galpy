###############################################################################
#   actionAngle: a Python module to calculate  actions, angles, and frequencies
#
#      class: actionAngleAdiabaticApproxInverse
#
#             Calculate (x,v) coordinates for any potential from given actions
#             and angles by adiabatically transforming the potential of an
#             inverse action-angle instance into it; the inverse of
#             actionAngleAdiabaticApprox
#
###############################################################################
import numpy

from ..backend import coerce_coords, like
from ..backend._namespaces import stop_gradient
from ..backend.optimize import iterate_to_fixed_point
from ..potential.Potential import flatten as flatten_potential
from ..util import conversion
from .actionAngleAdiabaticApprox import (
    _aA_from_inverse,
    _auxiliary_potential,
    _deform,
    _in_namespace,
    _integrate_backend,
    _switch,
    actionAngleAdiabaticApprox,
)
from .actionAngleInverse import actionAngleInverse

# The fixed point of the angles of a family of Staeckel potentials (_morph)
# (above _SHIFT_FLOOR a change that falls slowly is still iterated)
_SHIFT_MAXITER, _SHIFT_TOL, _SHIFT_FLOOR = 20, 1e-10, 1e-6


class actionAngleAdiabaticApproxInverse(actionAngleInverse):
    """Inverse action-angle formalism using an adiabatic transformation from an explicitly-integrable potential: the exact inverse of actionAngleAdiabaticApprox for the same transformation"""

    def __init__(self, *args, **kwargs):
        """
        Initialize an actionAngleAdiabaticApproxInverse object.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…)
            Potential to calculate phase-space points for.
        aAI : actionAngleInverse instance
            Inverse action-angle instance of the auxiliary potential that is adiabatically transformed into pot (for example, actionAngleIsochroneInverse, actionAngleSphericalInverse, or actionAngleStaeckelInverse; see the Notes for the latter); it has to return points in internal units.
        aA : actionAngle instance, optional
            Action-angle instance of the same auxiliary potential, for the frequencies and for calibrate_angles=True; set up automatically for the three classes above.
        tintJ : float or Quantity, optional
            Duration of the adiabatic transformation. Default: 100.
        nflow : int, optional
            For an aAI= that has a Staeckel potential for each torus: nflow= of actionAngleAdiabaticApprox (the angles are those of its transformation, canonically conjugate to the actions; the points are then found by iteration, at the cost of a few more orbit integrations). Default: 128.
        ncalibrate : int, optional
            ncalibrate= of actionAngleAdiabaticApprox: with calibrate_angles=True, the offset of each torus is the mean over ncalibrate^2 of its points. Default: 1.
        calibrate_angles : bool, optional
            If True, the angles are those of the usual convention (those of actionAngleAdiabaticApprox with calibrate_angles=True) rather than angles with an offset that is constant on each torus; this makes the transformation three to four times as expensive. Default: False.
        integrate_method : str, optional
            Orbit-integration method. With 'diffrax' (jax) or 'torchode'/'torchdiffeq' (PyTorch), backend-array inputs are integrated in the backend, which is what derivatives with respect to parameters of the potentials and higher-order derivatives require (the C methods give first derivatives with respect to the actions and angles). Default: 'dop853_c'.
        integrate_kwargs : dict, optional
            Options for the in-backend integrator (Orbit.integrate's inbackend_kwargs).
        dt : float, optional
            Orbit.integrate's dt keyword (for fixed-stepsize integration).
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - The point of aAI's torus with the given actions and angles is integrated for tintJ while the auxiliary potential is slowly changed into pot: the time reversal of the transformation of actionAngleAdiabaticApprox, and so its exact inverse (for npoints=0 there) to the precision of the orbit integration, with the same angles. Use actionAngleAdiabaticApproxInverse.from_forward to set up the inverse of an actionAngleAdiabaticApprox instance.
        - An actionAngleStaeckelInverse instance as aAI= sets the auxiliary potential in one of three ways. Set up for an OblateStaeckelWrapperPotential (or another potential of Staeckel form), it is that potential. Set up with delta= for another potential, it is the Staeckel potential that the instance approximates that potential with. For a family of tori of pot whose Staeckel potential follows its tori (setup_interp=True and delta='fit' or u0='torus'), each torus is transformed from the Staeckel potential that the family assigns to it, such that a single family serves all orbits of a galaxy; the C orbit integrators integrate all points in parallel, each from its own potential.
        - 2026-11-23 - Written - Bovy (UofT)

        """
        actionAngleInverse.__init__(self, *args, **kwargs)
        if "pot" not in kwargs:  # pragma: no cover
            raise OSError("Must specify pot= for actionAngleAdiabaticApproxInverse")
        if "aAI" not in kwargs:  # pragma: no cover
            raise OSError("Must specify aAI= for actionAngleAdiabaticApproxInverse")
        self._pot = flatten_potential(kwargs["pot"])
        self._aAI = kwargs["aAI"]
        self._auxiliary_pot = _auxiliary_potential(self._aAI)
        self._tintJ = conversion.parse_time(
            kwargs.get("tintJ", 100.0), ro=self._ro, vo=self._vo
        )
        self._integrate_method = kwargs.get("integrate_method", "dop853_c")
        self._integrate_kwargs = kwargs.get("integrate_kwargs", None)
        self._integrate_dt = kwargs.get("dt", None)
        # Time reversal of actionAngleAdiabaticApprox's transformation: the
        # same switch run from the auxiliary potential to pot, applied to
        # the point with its velocities reversed
        self._adiabatic_pot = (
            None
            if self._auxiliary_pot is None
            else _switch(self._auxiliary_pot, self._pot, self._tintJ)
        )
        # The forward transformation, for the frequencies: with the aA= given
        # or the one that galpy can set up from aAI (None otherwise)
        aA = kwargs["aA"] if "aA" in kwargs else _aA_from_inverse(self._aAI)
        self._aAA = (
            None
            if aA is None
            else actionAngleAdiabaticApprox(
                pot=self._pot,
                aA=aA,
                tintJ=self._tintJ,
                ntintJ=2,
                nflow=kwargs.get("nflow", 128),
                ncalibrate=kwargs.get("ncalibrate", 1),
                integrate_method=self._integrate_method,
                integrate_kwargs=self._integrate_kwargs,
                dt=self._integrate_dt,
            )
        )
        self._calibrate = kwargs.get("calibrate_angles", False)
        if self._calibrate and self._aAA is None:
            raise ValueError(
                "calibrate_angles=True requires aA= at initialization: the "
                "action-angle instance that aAI= inverts, which galpy cannot "
                "set up from this aAI="
            )
        if self._aAA is not None:
            # (its half turns from the tori of this aAI=)
            self._aAA._aAI = self._aAI
        self._check_consistent_units()
        return None

    @property
    def _bk_params(self):
        """The potential whose jax/torch parameters make a transformation a
        backend one: the switch, or pot for a Staeckel family as the
        auxiliary"""
        return self._pot if self._adiabatic_pot is None else self._adiabatic_pot

    @classmethod
    def from_forward(cls, aAA, aAI=None, **kwargs):
        """
        Set up the inverse of an actionAngleAdiabaticApprox instance.

        Parameters
        ----------
        aAA : actionAngleAdiabaticApprox instance
            The forward transformation; the potential, the duration of the transformation, the orbit-integration settings, the aA=, and calibrate_angles= are taken from it.
        aAI : actionAngleInverse instance, optional
            Inverse action-angle instance of the auxiliary potential; only necessary when aAA has none (it has one when it was set up with aAI=, or with an actionAngleIsochrone or actionAngleStaeckel.from_inverse instance as aA=).
        **kwargs
            Other keywords of actionAngleAdiabaticApproxInverse (ro=, vo=; calibrate_angles= to use another convention for the angles than aAA does).

        Returns
        -------
        actionAngleAdiabaticApproxInverse instance
            The exact inverse of aAA when that has npoints=0 (also for calibrate_angles=True in both).

        Notes
        -----
        - 2026-11-24 - Written as a class method (was the aAA= keyword) - Bovy (UofT)
        - 2026-12-16 - calibrate_angles= is that of aAA by default - Bovy (UofT)

        """
        if aAI is None:
            aAI = aAA._aAI
        if aAI is None:
            raise ValueError(
                "aAI= is necessary when the actionAngleAdiabaticApprox "
                "instance does not have the inverse of its aA="
            )
        kwargs.setdefault("calibrate_angles", aAA._calibrate)
        kwargs.setdefault("nflow", aAA._nflow)
        kwargs.setdefault("ncalibrate", aAA._ncalibrate)
        return cls(
            pot=aAA._pot,
            aAI=aAI,
            aA=aAA._aA,
            tintJ=aAA._tintJ,
            integrate_method=aAA._integrate_method,
            integrate_kwargs=aAA._integrate_kwargs,
            dt=aAA._integrate_dt,
            **kwargs,
        )

    @_in_namespace
    def _evaluate(self, jr, jphi, jz, angler, anglephi, anglez, **kwargs):
        """
        Evaluate the phase-space coordinates (x,v) at actions and angles that broadcast against each other.

        Parameters
        ----------
        jr : float or numpy.ndarray
            Radial action.
        jphi : float or numpy.ndarray
            Azimuthal action.
        jz : float or numpy.ndarray
            Vertical action.
        angler : float or numpy.ndarray
            Radial angle.
        anglephi : float or numpy.ndarray
            Azimuthal angle.
        anglez : float or numpy.ndarray
            Vertical angle.

        Returns
        -------
        tuple
            Phase-space coordinates (R,vR,vT,z,vz,phi), each in the broadcast shape of the actions and angles.

        Notes
        -----
        - 2026-11-23 - Written - Bovy (UofT).
        """
        args = numpy.broadcast_arrays(
            *(
                numpy.atleast_1d(numpy.asarray(t, dtype="float"))
                for t in (jr, jphi, jz, angler, anglephi, anglez)
            )
        )
        shape = args[0].shape
        if self._aAA is not None:
            # (the tori of an aAI= with a Staeckel potential for each torus
            # are kept for one evaluation)
            self._aAA._wrappers.clear()
            self._aAA._tori.clear()
        acts = [t.ravel() for t in args[:3]]
        angles = numpy.array([t.ravel() for t in args[3:]])
        if self._calibrate:
            # The offset of each torus, from the round trip of its point in
            # the potential of aAI=; then the points, and again where an
            # angle is half a turn off
            angles = angles + self._aAA._offset_torus(
                acts, self._auxiliary(acts, angles)[0]
            )
            xv = self._morph(acts, angles)
            half = self._aAA._halfturns(
                numpy.array([t.ravel() for t in args[3:]]), acts, *xv
            )
            if numpy.any(half):
                xv = self._morph(acts, angles + numpy.pi * half)
        else:
            xv = self._morph(acts, angles)
        return tuple(x.reshape(shape) for x in xv)

    def _require_aA(self):
        """The frequencies need the forward transformation"""
        if self._aAA is None:
            raise RuntimeError(
                "The frequencies of actionAngleAdiabaticApproxInverse require "
                "aA= at initialization: the action-angle instance that aAI= "
                "inverts, which galpy cannot set up from this aAI="
            )

    def _backend(self, name, xp, *args, **kwargs):
        """The method name (_evaluate, _xvFreqs, or _Freqs) in the backend
        xp, for traced or differentiated inputs: the same computation with
        the orbits integrated differentiably and the arithmetic in xp"""
        if name != "_evaluate":
            self._require_aA()
        if name == "_Freqs":
            return self._backend("_xvFreqs", xp, *args, 1.0, 0.0, 1.0)[6:]
        args = xp.broadcast_arrays(
            *(xp.atleast_1d(a) for a in coerce_coords(xp, *args))
        )
        shape = args[0].shape
        acts = [xp.reshape(a, (-1,)) for a in args[:3]]
        angles = xp.stack([xp.reshape(a, (-1,)) for a in args[3:]])
        flip = like(acts[0], numpy.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0]))

        family = self._auxiliary_pot is None
        if family:
            # (the tori are functions of the actions alone: set up once)
            tori, models, derivs = self._aAA._bk_aux_tori(xp, acts, angles, derivs=True)

        def auxiliary(angles):
            # the points of the tori of aAI= and, for a family, their
            # Staeckel potentials (each torus in its own: _aux_points)
            if family:
                return tori(angles), models
            return (
                xp.stack(
                    [
                        xp.broadcast_to(xp.reshape(x, (-1,)), acts[0].shape)
                        for x in self._aAI(*acts, *angles, use_physical=False)
                    ],
                    axis=-1,
                ),
                None,
            )

        def morph(angles):
            if family:
                # (each torus from its own Staeckel potential, at the angles
                # less the forward transformation's _family_shift; nan for
                # those that the family does not have)
                pts, _ = auxiliary(
                    angles - self._bk_shift(xp, angles, tori, models, derivs)
                )
                return flip * self._aAA._bk_family_end(
                    xp, flip * pts, models, back=True
                )
            pts, _ = auxiliary(angles)
            return (
                flip
                * (
                    _integrate_backend(
                        self,
                        flip * pts,
                        numpy.array([0.0, self._tintJ]),
                        self._adiabatic_pot,
                    )[:, -1]
                )
            )

        if self._calibrate:
            shifted = angles + self._aAA._offset_backend(xp, acts, *auxiliary(angles))
            xv = morph(shifted)
            xv = morph(
                shifted + numpy.pi * self._aAA._halfturns_backend(xp, angles, acts, xv)
            )
        else:
            xv = morph(angles)
        out = tuple(xv[:, ii] for ii in range(6))
        if name == "_xvFreqs":
            out += tuple(self._aAA.actionsFreqs(*out, use_physical=False)[3:])
        return tuple(xp.reshape(o, shape) for o in out)

    def _bk_shift(self, xp, angles, tori, models, derivs):
        """_morph's fixed point of the angles of a family of Staeckel
        potentials on jax/torch: the forward transformation's _family_shift
        [3,M] of the points of the tori (_bk_aux_tori: tori, models, derivs)
        at the angles less it, held (a gauge, as the Staeckel potentials
        are)"""
        aAA, flip = self._aAA, like(angles, numpy.array([1, -1, -1, 1, -1, 1.0]))
        angles, freqs = stop_gradient(angles), []

        def tori_freqs(pts):
            # (for concrete points: those of the tori, which do not change
            # with the angles, found once)
            if not freqs:
                freqs.append(aAA._bk_aux(xp, pts, models)[3:6])
            return freqs[0]

        def step(st):
            pts = tori(tuple(angles - st[:3]))
            flow = aAA._bk_deform_flow(
                xp, flip * pts, models, lambda: tori_freqs(pts), back=True
            )
            new = aAA._bk_family_shift(xp, None, pts, models, flow, derivs)
            left = xp.max(xp.abs(new - st[:3]), axis=0)
            more = (left >= _SHIFT_TOL) & ((left < 0.5 * st[3]) | (left > _SHIFT_FLOOR))
            # (the points that have stopped, with a change of 0, are held)
            return stop_gradient(
                xp.where(
                    st[3:] > 0.0,
                    xp.concat([new, xp.where(more, left, 0.0)[None]], axis=0),
                    st,
                )
            )

        st = xp.concat([0.0 * angles, numpy.inf + 0.0 * angles[:1]], axis=0)
        return iterate_to_fixed_point(
            step, st, _SHIFT_MAXITER, done=lambda st: xp.all(st[3] == 0.0)
        )[:3]

    def _auxiliary(self, acts, angles):
        """The points of the tori of aAI= with these actions and angles
        and, for an aAI= with a Staeckel potential for each torus (for
        which they are the points of each torus in its own Staeckel
        potential), the rows (delta, u0) of those potentials (else None)"""
        if self._auxiliary_pot is None:
            return self._aAA._aux_points(acts, angles)
        return (
            numpy.array(
                [
                    numpy.broadcast_to(numpy.ravel(x), acts[0].shape)
                    for x in self._aAI(*acts, *angles, use_physical=False)
                ]
            ),
            None,
        )

    def _morph(self, acts, angles):
        """The points of the tori of aAI= with these actions and angles,
        transformed to pot"""
        flip = numpy.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0])
        xv, models = self._auxiliary(acts, angles)
        if models is not None:
            # A Staeckel potential for each torus: the angles hold the
            # forward transformation's _family_shift, which depends on the
            # point (weakly: it is the same over a torus in the adiabatic
            # limit): the fixed point of the angles in the Staeckel
            # potential, by iteration. Each pass is one integration, so
            # only the points that have not converged are iterated, and a
            # point also stops when the change of its angles no longer
            # falls (at the precision of the integration)
            aAA, shift = self._aAA, numpy.zeros_like(angles)
            acts = numpy.array(acts)
            todo = numpy.arange(angles.shape[1])
            last = numpy.full(angles.shape[1], numpy.inf)
            out = numpy.empty((angles.shape[1], 6))
            for _ in range(_SHIFT_MAXITER):
                freqs = aAA._aux(*xv, models)[3:6]
                out[todo], flow = aAA._deform_flow(
                    flip * xv.T, models, freqs, back=True
                )
                new = aAA._family_shift(acts[:, todo], xv, models, flow)
                left = numpy.amax(numpy.fabs(new - shift[:, todo]), axis=0)
                shift[:, todo] = new
                more = (left >= _SHIFT_TOL) & (
                    (left < 0.5 * last[todo]) | (left > _SHIFT_FLOOR)
                )
                last[todo] = left
                todo = todo[more]
                if len(todo) == 0:
                    break
                xv, models = self._auxiliary(
                    acts[:, todo], angles[:, todo] - shift[:, todo]
                )
            return tuple((flip * out).T)
        out = flip * _deform(
            self._pot,
            self._auxiliary_pot,
            flip * xv.T,
            models,
            numpy.array([0.0, self._tintJ]),
            self._integrate_method,
            self._integrate_dt,
            back=True,
            wrapper=None if self._aAA is None else self._aAA._wrapper,
        )
        return tuple(out.T)

    @_in_namespace
    def _xvFreqs(self, jr, jphi, jz, angler, anglephi, anglez, **kwargs):
        """
        Evaluate the phase-space coordinates (x,v) and the frequencies at actions and angles that broadcast against each other.

        Parameters
        ----------
        jr : float or numpy.ndarray
            Radial action.
        jphi : float or numpy.ndarray
            Azimuthal action.
        jz : float or numpy.ndarray
            Vertical action.
        angler : float or numpy.ndarray
            Radial angle.
        anglephi : float or numpy.ndarray
            Azimuthal angle.
        anglez : float or numpy.ndarray
            Vertical angle.

        Returns
        -------
        tuple
            Phase-space coordinates (R,vR,vT,z,vz,phi) and the frequencies (OmegaR,Omegaphi,Omegaz), each in the broadcast shape of the actions and angles.

        Notes
        -----
        - The frequencies are those that actionAngleAdiabaticApprox returns for each point and require aA= at initialization.
        - 2026-11-23 - Written - Bovy (UofT).
        """
        self._require_aA()
        xv = self._evaluate(jr, jphi, jz, angler, anglephi, anglez)
        shape = xv[0].shape
        # (tori that aAI= does not have are nan)
        flat = numpy.array([x.ravel() for x in xv])
        ok = numpy.all(numpy.isfinite(flat), axis=0)
        freqs = numpy.full((3, flat.shape[1]), numpy.nan)
        if numpy.any(ok):
            freqs[:, ok] = self._aAA.actionsFreqs(*flat[:, ok], use_physical=False)[3:]
        return (*xv, *(f.reshape(shape) for f in freqs))

    @_in_namespace
    def _Freqs(self, jr, jphi, jz, **kwargs):
        """
        Return the frequencies of tori.

        Parameters
        ----------
        jr : float or numpy.ndarray
            Radial action.
        jphi : float or numpy.ndarray
            Azimuthal action.
        jz : float or numpy.ndarray
            Vertical action.

        Returns
        -------
        tuple
            Frequencies (OmegaR,Omegaphi,Omegaz), each in the broadcast shape of the actions.

        Notes
        -----
        - The frequencies are those that actionAngleAdiabaticApprox returns for one point of each torus (that at the angles (1,0,1)); they converge to the frequencies of the torus as tintJ increases, and for a finite tintJ they vary over the torus by about their error, such that they differ from those of xvFreqs at other angles at that level.
        - 2026-11-23 - Written - Bovy (UofT).
        """
        return self._xvFreqs(jr, jphi, jz, 1.0, 0.0, 1.0)[6:]

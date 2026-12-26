###############################################################################
# actionAngleLift.py: actions, frequencies, and angles in a general
#   axisymmetric potential from a family of the potential's own tori
#   (actionAngleLiftInverse with setup_interp=True): the torus of the family
#   through a phase-space point and the angles of the point on it, by
#   Newton's method on the family's map (J, theta) -> (x, v), started from
#   the actions and angles of the Staeckel approximation
###############################################################################
import warnings

import numpy

from ..backend import (
    as_numpy,
    asarray_on_device,
    concretely_true,
    device_of,
    get_namespace,
    has_concrete_truth_value,
)
from ..backend._namespaces import stop_gradient
from ..backend.optimize import iterate_to_fixed_point
from ..potential.Potential import _check_c
from ..util import galpyWarning
from .actionAngle import actionAngle
from .actionAngleStaeckel import actionAngleStaeckel


class actionAngleLift(actionAngle):
    """Action-angle formalism for a general axisymmetric potential, as the inverse of a family of the potential's own tori (actionAngleLiftInverse)"""

    def __init__(self, aAI=None, maxiter=20, tol=1e-10, ro=None, vo=None):
        """
        Initialize an actionAngleLift object.

        Parameters
        ----------
        aAI : actionAngleLiftInverse
            A family of tori (set up with setup_interp=True), which supplies the potential. Phase-space points that no torus of the family passes through return nan with a warning.
        maxiter : int, optional
            Maximum number of Newton steps.
        tol : float, optional
            A point is on a torus of the family when its distance from the torus is below tol (positions relative to R, velocities relative to the speed).
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2026-12-07 - Written - Bovy (UofT)
        """
        actionAngle.__init__(self, ro=ro, vo=vo)
        if aAI is None or not getattr(aAI, "_interp", False):
            raise OSError(
                "Must specify aAI=, an actionAngleLiftInverse family of tori "
                "(setup_interp=True), for actionAngleLift"
            )
        self._aAI, self._pot = aAI, aAI._pot
        self._maxiter, self._tol = maxiter, tol
        self._aAS = actionAngleStaeckel(
            pot=self._pot, delta=aAI._family["delta"], c=_check_c(self._pot)
        )
        self._check_consistent_units()

    def _evaluate(self, *args, **kwargs):
        """
        Evaluate the actions (jr,lz,jz).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz[,phi]:
                1) floats: phase-space value for single object (phi is optional) (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument

        Returns
        -------
        tuple
            (jr,lz,jz)

        Notes
        -----
        - 2026-12-07 - Written - Bovy (UofT)
        """
        if len(args) == 5:  # the actions do not depend on phi
            args = args + (0.0 * get_namespace(*args).asarray(args[0]),)
        return self._actionsFreqsAngles(*args, **kwargs)[:3]

    def _actionsFreqs(self, *args, **kwargs):
        """
        Evaluate the actions and frequencies (jr,lz,jz,Omegar,Omegaphi,Omegaz).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz[,phi]:
                1) floats: phase-space value for single object (phi is optional) (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument

        Returns
        -------
        tuple
            (jr,lz,jz,Omegar,Omegaphi,Omegaz)

        Notes
        -----
        - 2026-12-07 - Written - Bovy (UofT)
        """
        if len(args) == 5:
            args = args + (0.0 * get_namespace(*args).asarray(args[0]),)
        return self._actionsFreqsAngles(*args, **kwargs)[:6]

    def _actionsFreqsAngles(self, *args, **kwargs):
        """
        Evaluate the actions, frequencies, and angles (jr,lz,jz,Omegar,Omegaphi,Omegaz,angler,anglephi,anglez).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument

        Returns
        -------
        tuple
            (jr,lz,jz,Omegar,Omegaphi,Omegaz,angler,anglephi,anglez)

        Notes
        -----
        - 2026-12-07 - Written - Bovy (UofT)
        """
        if len(args) != 6:
            self._parse_eval_args(*args)
            args = (
                self._eval_R,
                self._eval_vR,
                self._eval_vT,
                self._eval_z,
                self._eval_vz,
                self._eval_phi,
            )
        xp = self._aAI._namespace(get_namespace(*args))
        if xp is not numpy:
            return self._bk_actionsFreqsAngles(xp, *args)
        R, vR, vT, z, vz, phi = numpy.broadcast_arrays(
            *(numpy.atleast_1d(numpy.asarray(t, dtype="float")) for t in args)
        )
        fam = self._aAI._family
        Lz = R * vT
        (jrlo, jrhi), (Lzlo, Lzhi), (jzlo, jzhi) = (
            fam["box"][0] ** 2.0,
            fam["box"][1],
            fam["box"][2] ** 2.0,
        )
        # the start: the actions and angles of the Staeckel approximation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", galpyWarning)
            start = self._aAS.actionsFreqsAngles(
                R, vR, vT, z, vz, phi, use_physical=False
            )
        q = numpy.array(
            [
                numpy.clip(numpy.nan_to_num(start[0]), jrlo, jrhi),
                numpy.clip(numpy.nan_to_num(start[2]), jzlo, jzhi),
                numpy.nan_to_num(start[6]),
                numpy.nan_to_num(start[8]),
            ]
        )
        target = numpy.array([R, z, vR, vz])
        speed = numpy.sqrt(vR**2 + vT**2 + vz**2)
        scale = numpy.array([R, R, speed, speed])
        out = numpy.full((9, len(R)), numpy.nan)
        todo = numpy.flatnonzero((Lz >= Lzlo) & (Lz <= Lzhi))
        for _ in range(self._maxiter + 1):
            if len(todo) == 0:
                break
            x, dx, Om = self._aAI._family_point(q[0, todo], Lz[todo], *q[1:, todo])
            res = (x[:4] - target[:, todo]) / scale[:, todo]
            done = numpy.sqrt((res**2).sum(axis=0)) < self._tol
            ii = todo[done]
            out[:, ii] = (
                q[0, ii],
                Lz[ii],
                q[1, ii],
                *Om[:, done],
                q[2, ii],
                phi[ii] - x[4, done],
                q[3, ii],
            )
            todo, res = todo[~done], res[:, ~done]
            jac = numpy.moveaxis(dx[:, :, ~done] / scale[:, None, todo], 2, 0)
            with numpy.errstate(all="ignore"):
                dq = numpy.linalg.solve(jac, -res.T[:, :, None])[:, :, 0].T
            q[:, todo] += numpy.nan_to_num(dq)
            q[0, todo] = numpy.clip(q[0, todo], jrlo, jrhi)
            q[1, todo] = numpy.clip(q[1, todo], jzlo, jzhi)
        out[6:] %= 2.0 * numpy.pi
        if numpy.any(numpy.isnan(out[0])):
            warnings.warn(
                f"{numpy.sum(numpy.isnan(out[0]))} points are not on a torus of the "
                "family: their actions, frequencies, and angles are nan",
                galpyWarning,
            )
        return tuple(out)

    def _bk_actionsFreqsAngles(self, xp, *xv):
        """_actionsFreqsAngles in jax/torch: the Newton iteration for all
        points at once without derivatives, then one implicit Newton step
        that carries the derivatives in the phase-space point and in the
        family's tables"""
        aAI, fam = self._aAI, self._aAI._family
        (R, vR, vT, z, vz, phi), _, tabs = aAI._bk_inputs(xp, *xv)
        ftab = tabs["family"]
        sftab = {k: stop_gradient(v) for k, v in ftab.items()}
        (jrlo, jrhi), (Lzlo, Lzhi), (jzlo, jzhi) = (
            fam["box"][0] ** 2.0,
            fam["box"][1],
            fam["box"][2] ** 2.0,
        )
        Lz = R * vT
        inbox = (Lz >= Lzlo) & (Lz <= Lzhi)
        # (L_z outside of the box: the tori at its middle, then nan)
        Lz_in = xp.where(inbox, Lz, 0.5 * (Lzlo + Lzhi))
        sxv = [stop_gradient(t) for t in (R, vR, vT, z, vz, phi)]
        # the start: the actions and angles of the Staeckel approximation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", galpyWarning)
            start = self._aAS.actionsFreqsAngles(*sxv, use_physical=False)
        q0 = xp.stack(
            [
                xp.clip(xp.nan_to_num(start[0]), jrlo, jrhi),
                xp.clip(xp.nan_to_num(start[2]), jzlo, jzhi),
                xp.nan_to_num(start[6]),
                xp.nan_to_num(start[8]),
            ]
        )
        target = xp.stack([R, z, vR, vz])
        speed = xp.sqrt(vR**2 + vT**2 + vz**2)
        scale = xp.stack([R, R, speed, speed])
        eye = asarray_on_device(xp, numpy.eye(4), device_of(R))

        def newton(tab, q, Lz, target, scale, frozen):
            # the point and the Newton step at q (none where frozen)
            x, dx, _ = aAI._bk_family_point(xp, tab, q[0], Lz, q[1], q[2], q[3])
            res = (x[:4] - target) / scale
            jac = xp.moveaxis(dx[:4] / scale[:, None], 2, 0)
            frozen = frozen | ~xp.all(xp.isfinite(jac), axis=(1, 2))
            jac = xp.where(frozen[:, None, None], eye, jac)
            dq = xp.linalg.solve(jac, -xp.moveaxis(res, 0, 1)[:, :, None])[:, :, 0]
            return x, dx, res, xp.where(frozen, 0.0, xp.moveaxis(dq, 0, 1))

        sargs = (stop_gradient(Lz_in), stop_gradient(target), stop_gradient(scale))

        def step(S):
            q, done = S[:4], S[4] > 0.5
            _, _, res, dq = newton(sftab, q, *sargs, done)
            done = done | (xp.sqrt(xp.sum(res**2, axis=0)) < self._tol)
            q1 = q + xp.nan_to_num(dq)
            q1 = xp.stack(
                [xp.clip(q1[0], jrlo, jrhi), xp.clip(q1[1], jzlo, jzhi), q1[2], q1[3]]
            )
            q1 = xp.where(done, q, q1)
            return stop_gradient(_state(xp, q1, done))

        S = iterate_to_fixed_point(
            step,
            _state(xp, q0, ~inbox),
            self._maxiter + 1,
            done=lambda S: xp.all(S[4] > 0.5),
        )
        ok = (S[4] > 0.5) & inbox
        q = stop_gradient(S[:4])
        # the implicit step: zero, with the derivatives of the converged point
        x, dx, _, dq = newton(ftab, q, Lz_in, target, scale, ~ok)
        dq = dq - stop_gradient(dq)
        q = q + dq
        W = aAI._family_weights(q[0], Lz_in, q[1], xp)
        Om = aAI._family_tori(W, xp=xp, fam=ftab)[1]
        out = (
            q[0],
            Lz,
            q[1],
            Om[:, 0],
            Om[:, 1],
            Om[:, 2],
            q[2] % (2.0 * numpy.pi),
            (phi - x[4] - xp.sum(dx[4] * dq, axis=0)) % (2.0 * numpy.pi),
            q[3] % (2.0 * numpy.pi),
        )
        nbad = xp.sum(xp.astype(~ok, xp.int64))
        if has_concrete_truth_value(nbad) and concretely_true(nbad > 0):
            warnings.warn(
                f"{int(as_numpy(nbad))} points are not "
                "on a torus of the family: their actions, frequencies, and angles "
                "are nan",
                galpyWarning,
            )
        return tuple(xp.where(ok, o, xp.nan) for o in out)


def _state(xp, q, flag):
    """The state of the iteration: q [4, N] and a flag [N]"""
    return xp.concatenate([q, xp.astype(flag, q.dtype)[None]])

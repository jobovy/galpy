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
            args = args + (0.0 * numpy.asarray(args[0]),)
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
            args = args + (0.0 * numpy.asarray(args[0]),)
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
        R, vR, vT, z, vz, phi = numpy.broadcast_arrays(
            *(numpy.atleast_1d(numpy.asarray(t, dtype="float")) for t in args)
        )
        fam = self._aAI._family
        Lz = R * vT
        (jrlo, jrhi), (Lzlo, Lzhi), (jzlo, jzhi) = (
            numpy.exp(fam["box"][0]),
            fam["box"][1],
            numpy.exp(fam["box"][2]),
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

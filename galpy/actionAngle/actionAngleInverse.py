###############################################################################
# actionAngleInverse.py: top-level class with common routines for inverse
#                        actionAngle methods
###############################################################################
import numpy

from ..util import conversion, plot
from ..util.conversion import (
    actionAngleInverse_physical_input,
    physical_conversion_actionAngleInverse,
)
from .actionAngle import actionAngle


class actionAngleInverse(actionAngle):
    """actionAngleInverse; top-level class with common routines for inverse actionAngle methods"""

    def __init__(self, *args, **kwargs):
        actionAngle.__init__(self, ro=kwargs.get("ro", None), vo=kwargs.get("vo", None))

    @actionAngleInverse_physical_input
    @physical_conversion_actionAngleInverse("__call__", pop=True)
    def __call__(self, *args, **kwargs):
        """
        Evaluate the phase-space coordinates (x,v) at the given actions and angles.

        The actions and the angles broadcast against each other by numpy's rules: scalar actions with arrays of angles evaluate one torus at those angles; arrays of actions with scalar angles evaluate that angle on every torus; arrays of the same shape are paired element by element, each star on its own torus at its own angle; and actions of shape (n,1) with angles of shape (m,) return every angle on every torus as (n,m) arrays.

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
            (R,vR,vT,z,vz,phi), each in the broadcast shape of the actions and angles.

        Notes
        -----
        - 2017-11-14 - Written - Bovy (UofT)
        - 2026-11-08 - Arrays of actions, broadcast against the angles - Bovy (UofT)

        """
        try:
            return self._evaluate(*args, **kwargs)
        except AttributeError:  # pragma: no cover
            raise NotImplementedError(
                "'__call__' method not implemented for this actionAngle module"
            )

    @actionAngleInverse_physical_input
    @physical_conversion_actionAngleInverse("xvFreqs", pop=True)
    def xvFreqs(self, *args, **kwargs):
        """
        Evaluate the phase-space coordinates (x,v) and the frequencies at the given actions and angles.

        The actions and the angles broadcast against each other by numpy's rules: scalar actions with arrays of angles evaluate one torus at those angles; arrays of actions with scalar angles evaluate that angle on every torus; arrays of the same shape are paired element by element, each star on its own torus at its own angle; and actions of shape (n,1) with angles of shape (m,) return every angle on every torus as (n,m) arrays.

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
            A tuple containing the phase-space coordinates (R,vR,vT,z,vz,phi) and the frequencies (OmegaR,Omegaphi,Omegaz), each in the broadcast shape of the actions and angles; the frequencies are floats for a single torus.

        Notes
        -----
        - 2017-11-15 - Written - Bovy (UofT)
        - 2026-11-08 - Arrays of actions, broadcast against the angles - Bovy (UofT)

        """
        try:
            return self._xvFreqs(*args, **kwargs)
        except AttributeError:  # pragma: no cover
            raise NotImplementedError(
                "'xvFreqs' method not implemented for this actionAngle module"
            )

    @actionAngleInverse_physical_input
    @physical_conversion_actionAngleInverse("Freqs", pop=True)
    def Freqs(self, *args, **kwargs):
        """
        Return the frequencies of a torus or of an array of tori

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
            The frequencies (OmegaR, Omegaphi, Omegaz): three floats for a single torus, three arrays in the broadcast shape of the actions otherwise.

        Notes
        -----
        - 2017-11-15 - Written - Bovy (UofT)
        - 2026-11-08 - Arrays of actions - Bovy (UofT)

        """
        try:
            return self._Freqs(*args, **kwargs)
        except AttributeError:  # pragma: no cover
            raise NotImplementedError(
                "'Freqs' method not implemented for this actionAngle module"
            )

    @actionAngleInverse_physical_input
    @physical_conversion_actionAngleInverse("xv", pop=True)
    def SOS(self, jr, jphi, jz, ntheta=201, R=None, **kwargs):
        """
        Calculate the surface of section of a torus: the closed curve along which the torus crosses a surface.

        Parameters
        ----------
        jr : float or Quantity
            Radial action.
        jphi : float or Quantity
            Azimuthal action.
        jz : float or Quantity
            Vertical action.
        ntheta : int, optional
            Number of points along the curve, uniformly spaced in the radial angle (for the surface z=0) or in the vertical angle (for a surface of constant R), from 0 to 2 pi inclusive, so that the curve is closed.
        R : float or Quantity, optional
            If set, the surface is this cylindrical radius, crossed outwards (vR > 0); by default it is the plane z=0, crossed upwards (vz > 0).

        Returns
        -------
        tuple
            (R,vR) along the curve for the surface z=0, (z,vz) for a surface of constant R; nan where the torus does not cross the surface.

        Notes
        -----
        - The curve is that of a single torus (scalar actions). All orbits on the torus cross the surface on this curve, which is what Orbit.SOS samples for one of them.
        - 2026-12-07 - Written - Bovy (UofT)

        """
        if R is not None:
            R = conversion.parse_length(R, ro=self._ro)
        th = numpy.linspace(0.0, 2.0 * numpy.pi, ntheta)

        def crossing(s):
            # the torus at the angles th along the curve and s across it, and
            # the coordinate that vanishes on the surface
            if R is None:
                xv = self._evaluate(jr, jphi, jz, th + 0.0 * s, 0.0 * s, s)
                return xv[3], (xv[0], xv[1])
            xv = self._evaluate(jr, jphi, jz, s, 0.0 * s, th + 0.0 * s)
            return xv[0] - R, (xv[3], xv[4])

        # bracket the crossing in the direction of increasing angle on a
        # coarse grid of the angle across the curve, then bisect
        scan = numpy.linspace(-numpy.pi, numpy.pi, 65)
        th, scan = (x.ravel() for x in numpy.meshgrid(th, scan, indexing="ij"))
        g = crossing(scan)[0].reshape((ntheta, 65))
        th, scan = th[::65], scan[:65]
        up = (g[:, :-1] < 0.0) & (g[:, 1:] >= 0.0)
        lo, hi = scan[up.argmax(axis=1)], scan[up.argmax(axis=1) + 1]
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            below = crossing(mid)[0] < 0.0
            lo, hi = numpy.where(below, mid, lo), numpy.where(below, hi, mid)
        out = crossing(0.5 * (lo + hi))[1]
        return tuple(numpy.where(up.any(axis=1), o, numpy.nan) for o in out)

    def plotSOS(self, jr, jphi, jz, *args, ntheta=201, R=None, **kwargs):
        """
        Calculate and plot the surface of section of a torus.

        Parameters
        ----------
        jr : float or Quantity
            Radial action.
        jphi : float or Quantity
            Azimuthal action.
        jz : float or Quantity
            Vertical action.
        *args : optional
            Additional arguments passed to galpy.util.plot.plot.
        ntheta : int, optional
            Number of points along the curve (see SOS).
        R : float or Quantity, optional
            If set, the surface is this cylindrical radius, crossed outwards (vR > 0); by default it is the plane z=0, crossed upwards (vz > 0).
        **kwargs : optional
            Additional keyword arguments passed to galpy.util.plot.plot (and ro=, vo=, use_physical= as for SOS).

        Returns
        -------
        list of matplotlib.lines.Line2D
            The plotted curve.

        Notes
        -----
        - 2026-12-07 - Written - Bovy (UofT)

        """
        physical = {
            k: kwargs.pop(k) for k in ("ro", "vo", "use_physical") if k in kwargs
        }
        x, y = self.SOS(jr, jphi, jz, ntheta=ntheta, R=R, **physical)
        x, y = (getattr(q, "value", q) for q in (x, y))
        units = (
            (r"\ (\mathrm{kpc})", r"\ (\mathrm{km\,s}^{-1})")
            if physical.get("use_physical", True)
            and (physical.get("ro") is not None or self._roSet)
            and (physical.get("vo") is not None or self._voSet)
            else ("", "")
        )
        d1, d2 = ("R", "v_R") if R is None else ("z", "v_z")
        kwargs.setdefault("xlabel", rf"${d1}{units[0]}$")
        kwargs.setdefault("ylabel", rf"${d2}{units[1]}$")
        return plot.plot(x, y, *args, **kwargs)

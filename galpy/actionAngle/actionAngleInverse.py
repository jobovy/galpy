###############################################################################
# actionAngleInverse.py: top-level class with common routines for inverse
#                        actionAngle methods
###############################################################################
import numpy

from ..util import conversion, plot
from ..util._optional_deps import _APY_LOADED
from ..util.conversion import (
    actionAngleInverse_physical_input,
    physical_conversion_actionAngleInverse,
)

if _APY_LOADED:
    from astropy import units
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

    def _SOS_physical(self, inputs, kwargs):
        """The ro=, vo=, and use_physical= among kwargs for a surface of
        section, and whether its output is in physical units: as set for
        the instance or in kwargs, and always for inputs with units"""
        physical = {
            k: kwargs.pop(k) for k in ("ro", "vo", "use_physical") if k in kwargs
        }
        if any(_APY_LOADED and isinstance(x, units.Quantity) for x in inputs):
            physical.setdefault("ro", self._ro)
            physical.setdefault("vo", self._vo)
        return physical, (
            physical.get("use_physical", True)
            and (physical.get("ro") is not None or self._roSet)
            and (physical.get("vo") is not None or self._voSet)
        )

    def SOS(self, jr, jphi, jz, ntheta=201, R=None, **kwargs):
        """
        Calculate the surface of section of a torus: the closed curve along which the torus crosses a surface.

        Parameters
        ----------
        jr : float, numpy.ndarray, or Quantity
            Radial action.
        jphi : float, numpy.ndarray, or Quantity
            Azimuthal action.
        jz : float, numpy.ndarray, or Quantity
            Vertical action.
        ntheta : int, optional
            Number of points along the curve, uniformly spaced in the radial angle (for the surface z=0) or in the vertical angle (for a surface of constant R), from 0 to 2 pi inclusive, so that the curve is closed.
        R : float or Quantity, optional
            If set, the surface is this cylindrical radius, crossed outwards (vR > 0); by default it is the plane z=0, crossed upwards (vz > 0).
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert.
        use_physical : bool, optional
            Use to override Object-wide default for using a physical scale for output.

        Returns
        -------
        tuple
            (R,vR) along the curve for the surface z=0, (z,vz) for a surface of constant R; nan where the torus does not cross the surface. For arrays of actions (which broadcast against each other), one curve for each torus: arrays of shape (number of tori, ntheta).

        Notes
        -----
        - All orbits on a torus cross the surface on this curve, which is what Orbit.SOS samples for one of them.
        - The output is in physical units when the instance has ro and vo set, when they are given here, and when the actions or R are given as Quantities.
        - 2026-12-07 - Written - Bovy (UofT)

        """
        physical, _ = self._SOS_physical((jr, jphi, jz, R), kwargs)
        return self._SOS(jr, jphi, jz, ntheta=ntheta, R=R, **physical, **kwargs)

    @actionAngleInverse_physical_input
    @physical_conversion_actionAngleInverse("xv", pop=True)
    def _SOS(self, jr, jphi, jz, ntheta=201, R=None, **kwargs):
        if R is not None:
            R = conversion.parse_length(R, ro=self._ro)
        scalar = all(numpy.ndim(t) == 0 for t in (jr, jphi, jz))
        curves = [
            self._SOS_one(*acts, ntheta, R)
            for acts in zip(
                *(
                    t.ravel()
                    for t in numpy.broadcast_arrays(
                        *(numpy.atleast_1d(t) for t in (jr, jphi, jz))
                    )
                )
            )
        ]
        if scalar:
            return curves[0]
        return tuple(numpy.array([c[i] for c in curves]) for i in range(2))

    def _SOS_one(self, jr, jphi, jz, ntheta, R):
        """The surface of section of the torus with the (scalar) actions"""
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
        # coarse grid of the angle across the curve, then bisect. The grid
        # is in the other angle than the ntheta points along the curve: it
        # only has to separate the upward from the downward crossing, which
        # lie about pi apart, so that its size does not depend on ntheta
        nscan = 65
        scan = numpy.linspace(-numpy.pi, numpy.pi, nscan)
        th, scan = (x.ravel() for x in numpy.meshgrid(th, scan, indexing="ij"))
        g = crossing(scan)[0].reshape((ntheta, nscan))
        th, scan = th[::nscan], scan[:nscan]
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
        jr : float, numpy.ndarray, or Quantity
            Radial action.
        jphi : float, numpy.ndarray, or Quantity
            Azimuthal action.
        jz : float, numpy.ndarray, or Quantity
            Vertical action.
        *args : optional
            Additional arguments passed to galpy.util.plot.plot.
        ntheta : int, optional
            Number of points along the curve (see SOS).
        R : float or Quantity, optional
            If set, the surface is this cylindrical radius, crossed outwards (vR > 0); by default it is the plane z=0, crossed upwards (vz > 0).
        ro : float or Quantity, optional
            Physical scale in kpc for distances to use to convert.
        vo : float or Quantity, optional
            Physical scale for velocities in km/s to use to convert.
        use_physical : bool, optional
            Use to override Object-wide default for using a physical scale for output.
        **kwargs : optional
            Additional keyword arguments passed to galpy.util.plot.plot.

        Returns
        -------
        list of matplotlib.lines.Line2D
            The plotted curve(s): one for each torus when the actions are arrays.

        Notes
        -----
        - The axis labels are those of Orbit.plotSOS, in physical units under the conditions given for SOS.
        - 2026-12-07 - Written - Bovy (UofT)

        """
        from ..orbit.Orbits import _labeldict_internal, _labeldict_physical

        physical, is_physical = self._SOS_physical((jr, jphi, jz, R), kwargs)
        x, y = self.SOS(jr, jphi, jz, ntheta=ntheta, R=R, **physical)
        # (one column for each curve)
        x, y = (numpy.asarray(getattr(q, "value", q)).T for q in (x, y))
        labels = _labeldict_physical if is_physical else _labeldict_internal
        d1, d2 = ("R", "vR") if R is None else ("z", "vz")
        kwargs.setdefault("xlabel", labels[d1])
        kwargs.setdefault("ylabel", labels[d2])
        return plot.plot(x, y, *args, **kwargs)

###############################################################################
#   diskdf.py: module that interprets (E,Lz) pairs in terms of a
#              distribution function (following Dehnen 1999)
#
#   This module contains the following classes:
#
#      diskdf - top-level class that represents a distribution function
#      dehnendf - inherits from diskdf, implements Dehnen's 'new' DF
#      shudf - inherits from diskdf, implements Shu's DF
#      DFcorrection - class that represents corrections to the input Sigma(R)
#                     and sigma_R(R) to get closer to the targets
###############################################################################
_EPSREL = 10.0**-14.0
# the mass the moments leave out on either side in vT: negligible, so that the
# moments are smooth in the DF's parameters
_MOMENT_TAIL = 1e-15
_NSIGMA = 5.0
_INTERPDEGREE = 3
_RMIN = 10.0**-10.0
_MAXD_REJECTLOS = 4.0
_PROFILE = False
import copy
import functools
import math
import os
import os.path

import numpy
import scipy

numpylog = numpy.lib.scimath.log  # somehow, this code produces log(negative), which scipy (now numpy.lib.scimath.log) implements as log(|negative|) + i pi while numpy gives NaN and we want the scipy behavior; not sure where the log(negative) comes from though! I think it's for sigma=0 DFs (this test fails with numpy.log) where the DF eval has a log(~zero) that can be slightly negative because of numerical precision issues
from scipy import integrate, interpolate

from ..actionAngle import actionAngleAdiabatic
from ..orbit import Orbit
from ..potential import PowerSphericalPotential
from ..util import conversion, load_pickle, quadpack, save_pickles
from ..util._sampling import (
    batched_inverse_cdf_sample,
    ensure_strictly_increasing,
    linear_inverse_cdf_sample,
    trapezoid_cdf,
    trapezoid_sum,
)
from ..util.conversion import (
    _APY_LOADED,
    _APY_UNITS,
    physical_conversion,
    potential_physical_input,
    surfdens_in_msolpc2,
)
from .df import df
from .surfaceSigmaProfile import expSurfaceSigmaProfile, surfaceSigmaProfile

if _APY_LOADED:
    from astropy import units
# scipy version
from packaging.version import parse as parse_version

_SCIPY_VERSION = parse_version(scipy.__version__)
_SCIPY_VERSION_BREAK = parse_version("0.9")
_CORRECTIONSDIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")
_DEGTORAD = numpy.pi / 180.0


def _mass_crossings(v, m, eps, dv):
    """Where the mass on the rows v (spacing dv) of the normalized row masses m
    reaches eps from below and from above, interpolated linearly between the
    rows (each row's mass spread over the dv before or after it)"""
    below = numpy.cumsum(m, axis=1)
    above = numpy.cumsum(m[:, ::-1], axis=1)[:, ::-1]
    zero = numpy.zeros_like(below[:, :1])
    prev = numpy.concatenate([zero, below[:, :-1]], axis=1)  # below the row
    nxt = numpy.concatenate([above[:, 1:], zero], axis=1)  # above the row
    lo = (below > eps) & (prev <= eps)
    hi = (above > eps) & (nxt <= eps)
    flo = (eps - prev) / numpy.where(lo, below - prev, 1.0)
    fhi = (above - eps) / numpy.where(hi, above - nxt, 1.0)
    return (
        numpy.sum(numpy.where(lo, v - dv + flo * dv, 0.0), axis=1),
        numpy.sum(numpy.where(hi, v + fhi * dv, 0.0), axis=1),
    )


def _loop_array_R(method):
    """scipy's dblquad takes a scalar R: evaluate a numpy array R elementwise"""

    @functools.wraps(method)
    def wrapper(self, R, *args, **kwargs):
        if isinstance(R, numpy.ndarray) and R.ndim > 0:
            return numpy.array(
                [method(self, r, *args, **kwargs) for r in R.flat]
            ).reshape(R.shape)
        return method(self, R, *args, **kwargs)

    return wrapper


class diskdf(df):
    """Class that represents a disk DF"""

    def __init__(
        self,
        dftype="dehnen",
        surfaceSigma=expSurfaceSigmaProfile,
        profileParams=(1.0 / 3.0, 1.0, 0.2),
        correct=False,
        beta=0.0,
        ro=None,
        vo=None,
        **kwargs,
    ):
        """
        Initialize a DF

        Parameters
        ----------
        dftype : str, optional
            'dehnen' or 'corrected-dehnen', 'shu' or 'corrected-shu'
        surfaceSigma : instance or class name of the target surface density and sigma_R profile, optional
            (default: both exponential)
        profileParams : tuple, optional
            parameters of the surface and sigma_R profile: (xD,xS,Sro) where
              * xD - disk surface mass scalelength / Ro
              * xS - disk velocity dispersion scalelength / Ro
              * Sro - disk velocity dispersion at Ro (/vo)
            Directly given to the 'surfaceSigmaProfile class, so could be anything that class takes
        beta : float, optional
            power-law index of the rotation curve
        correct : bool, optional
            correct the DF (i.e., DFcorrection kwargs are also given)
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).
        **kwargs : dict, optional
            DFcorrection kwargs (except for those already specified)

        Notes
        -----
        - 2010-03-10 - Written - Bovy (NYU)
        """
        df.__init__(self, ro=ro, vo=vo)
        self._dftype = dftype
        if isinstance(surfaceSigma, surfaceSigmaProfile):
            self._surfaceSigmaProfile = surfaceSigma
        else:
            if _APY_LOADED and isinstance(profileParams[0], units.Quantity):
                newprofileParams = (
                    conversion.parse_length(profileParams[0], ro=self._ro),
                    conversion.parse_length(profileParams[1], ro=self._ro),
                    conversion.parse_velocity(profileParams[2], vo=self._vo),
                )
                self._roSet = True
                self._voSet = True
                profileParams = newprofileParams
            self._surfaceSigmaProfile = surfaceSigma(profileParams)
        self._beta = beta
        self._gamma = numpy.sqrt(2.0 / (1.0 + self._beta))
        if (
            correct
            or "corrections" in kwargs
            or "rmax" in kwargs
            or "niter" in kwargs
            or "npoints" in kwargs
        ):
            self._correct = True
            # Load corrections
            self._corr = DFcorrection(
                dftype=self.__class__,
                surfaceSigmaProfile=self._surfaceSigmaProfile,
                beta=beta,
                **kwargs,
            )
        else:
            self._correct = False
        self._psp = PowerSphericalPotential(
            normalize=1.0, alpha=2.0 - 2.0 * self._beta
        ).toPlanar()
        # Setup aA objects for frequency and rap,rperi calculation
        self._aA = actionAngleAdiabatic(pot=self._psp, gamma=0.0)
        return None

    @physical_conversion("phasespacedensity2d", pop=True)
    def __call__(self, *args, **kwargs):
        """
        Evaluate the distribution function

        Parameters
        ----------
        *args : tuple
            Either:
                1) Orbit instance or list:
                    a) Orbit instance alone: use initial condition
                    b) Orbit instance + t: call the Orbit instance (for list, each instance is called at t)
                2) E,L - energy (/vo^2; or can be Quantity) and angular momentun (/ro/vo; or can be Quantity)
                3) array vxvv [3/4,nt] [must be in natural units /vo,/ro; use Orbit interface for physical-unit input]
        marginalizeVperp : bool, optional
            marginalize over perpendicular velocity (only supported with 1a) for single orbits above)
        marginalizeVlos : bool, optional
            marginalize over line-of-sight velocity (only supported with 1a) for single orbits above)
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        **kwargs: dict, optional
            scipy.integrate.quad keywords

        Returns
        -------
        float or numpy.ndarray
            value of DF

        Notes
        -----
        - 2010-07-10 - Written - Bovy (NYU)
        """
        if isinstance(args[0], Orbit):
            if len(args[0]) > 1:
                raise RuntimeError(
                    "Only single-object Orbit instances can be passed to DF instances at this point"
                )  # pragma: no cover
            if len(args) == 1:
                if kwargs.pop("marginalizeVperp", False):
                    return self._call_marginalizevperp(args[0], **kwargs)
                elif kwargs.pop("marginalizeVlos", False):
                    return self._call_marginalizevlos(args[0], **kwargs)
                else:
                    return numpy.real(
                        self.eval(
                            *vRvTRToEL(
                                args[0].vR(use_physical=False),
                                args[0].vT(use_physical=False),
                                args[0].R(use_physical=False),
                                self._beta,
                                self._dftype,
                            )
                        )
                    )
            else:
                no = args[0](args[1])
                return numpy.real(
                    self.eval(
                        *vRvTRToEL(
                            no.vR(use_physical=False),
                            no.vT(use_physical=False),
                            no.R(use_physical=False),
                            self._beta,
                            self._dftype,
                        )
                    )
                )
        elif isinstance(args[0], list) and isinstance(args[0][0], Orbit):
            if numpy.any([len(no) > 1 for no in args[0]]):
                raise RuntimeError(
                    "Only single-object Orbit instances can be passed to DF instances at this point"
                )  # pragma: no cover
            # Grab all of the vR, vT, and R
            vR = numpy.array([o.vR(use_physical=False) for o in args[0]])
            vT = numpy.array([o.vT(use_physical=False) for o in args[0]])
            R = numpy.array([o.R(use_physical=False) for o in args[0]])
            return numpy.real(
                self.eval(*vRvTRToEL(vR, vT, R, self._beta, self._dftype))
            )
        elif isinstance(args[0], numpy.ndarray) and not (
            hasattr(args[0], "isscalar") and args[0].isscalar
        ):
            # Grab all of the vR, vT, and R
            vR = args[0][1]
            vT = args[0][2]
            R = args[0][0]
            return numpy.real(
                self.eval(*vRvTRToEL(vR, vT, R, self._beta, self._dftype))
            )
        else:
            return numpy.real(self.eval(*args))

    def _call_marginalizevperp(self, o, **kwargs):
        """Call the DF, marginalizing over perpendicular velocity"""
        # Get l, vlos
        l = o.ll(obs=[1.0, 0.0, 0.0], ro=1.0) * _DEGTORAD
        vlos = o.vlos(ro=1.0, vo=1.0, obs=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        R = o.R(use_physical=False)
        phi = o.phi(use_physical=False)
        # Get local circular velocity, projected onto the los
        vcirc = R**self._beta
        vcirclos = vcirc * numpy.sin(phi + l)
        # Marginalize
        alphalos = phi + l
        if not "nsigma" in kwargs or ("nsigma" in kwargs and kwargs["nsigma"] is None):
            nsigma = _NSIGMA
        else:
            nsigma = kwargs["nsigma"]
        kwargs.pop("nsigma", None)
        sigmaR2 = self.targetSigma2(R, use_physical=False)
        sigmaR1 = numpy.sqrt(sigmaR2)
        # the line through the DF's support: in vT when nearly radial, in vR
        # out to the largest half-width otherwise
        vTlo, vThi, hw = self._support_at(R, nsigma)
        vRmax = numpy.maximum(hw(vTlo), hw(vThi))
        if numpy.fabs(numpy.sin(alphalos)) < numpy.sqrt(1.0 / 2.0):
            cosalphalos = numpy.cos(alphalos)
            tanalphalos = numpy.tan(alphalos)
            return (
                integrate.quad(
                    _marginalizeVperpIntegrandSinAlphaSmall,
                    self._gamma * (vTlo - vcirc) / sigmaR1,
                    self._gamma * (vThi - vcirc) / sigmaR1,
                    args=(
                        self,
                        R,
                        cosalphalos,
                        tanalphalos,
                        vlos - vcirclos,
                        vcirc,
                        sigmaR1 / self._gamma,
                    ),
                    **kwargs,
                )[0]
                / numpy.fabs(cosalphalos)
                * sigmaR1
                / self._gamma
            )
        else:
            sinalphalos = numpy.sin(alphalos)
            cotalphalos = 1.0 / numpy.tan(alphalos)
            return (
                integrate.quad(
                    _marginalizeVperpIntegrandSinAlphaLarge,
                    -vRmax / sigmaR1,
                    vRmax / sigmaR1,
                    args=(
                        self,
                        R,
                        sinalphalos,
                        cotalphalos,
                        vlos - vcirclos,
                        vcirc,
                        sigmaR1,
                    ),
                    **kwargs,
                )[0]
                / numpy.fabs(sinalphalos)
                * sigmaR1
            )

    def _call_marginalizevlos(self, o, **kwargs):
        """Call the DF, marginalizing over line-of-sight velocity"""
        # Get d, l, vperp
        l = o.ll(obs=[1.0, 0.0, 0.0], ro=1.0) * _DEGTORAD
        vperp = o.vll(ro=1.0, vo=1.0, obs=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        R = o.R(use_physical=False)
        phi = o.phi(use_physical=False)
        # Get local circular velocity, projected onto the perpendicular
        # direction
        vcirc = R**self._beta
        vcircperp = vcirc * numpy.cos(phi + l)
        # Marginalize
        alphaperp = numpy.pi / 2.0 + phi + l
        if not "nsigma" in kwargs or ("nsigma" in kwargs and kwargs["nsigma"] is None):
            nsigma = _NSIGMA
        else:
            nsigma = kwargs["nsigma"]
        kwargs.pop("nsigma", None)
        sigmaR2 = self.targetSigma2(R, use_physical=False)
        sigmaR1 = numpy.sqrt(sigmaR2)
        # the line through the DF's support: in vT when nearly radial, in vR
        # out to the largest half-width otherwise
        vTlo, vThi, hw = self._support_at(R, nsigma)
        vRmax = numpy.maximum(hw(vTlo), hw(vThi))
        if numpy.fabs(numpy.sin(alphaperp)) < numpy.sqrt(1.0 / 2.0):
            cosalphaperp = numpy.cos(alphaperp)
            tanalphaperp = numpy.tan(alphaperp)
            # we can reuse the VperpIntegrand, since it is just another angle
            return (
                integrate.quad(
                    _marginalizeVperpIntegrandSinAlphaSmall,
                    self._gamma * (vTlo - vcirc) / sigmaR1,
                    self._gamma * (vThi - vcirc) / sigmaR1,
                    args=(
                        self,
                        R,
                        cosalphaperp,
                        tanalphaperp,
                        vperp - vcircperp,
                        vcirc,
                        sigmaR1 / self._gamma,
                    ),
                    **kwargs,
                )[0]
                / numpy.fabs(cosalphaperp)
                * sigmaR1
                / self._gamma
            )
        else:
            sinalphaperp = numpy.sin(alphaperp)
            cotalphaperp = 1.0 / numpy.tan(alphaperp)
            # we can reuse the VperpIntegrand, since it is just another angle
            return (
                integrate.quad(
                    _marginalizeVperpIntegrandSinAlphaLarge,
                    -vRmax / sigmaR1,
                    vRmax / sigmaR1,
                    args=(
                        self,
                        R,
                        sinalphaperp,
                        cotalphaperp,
                        vperp - vcircperp,
                        vcirc,
                        sigmaR1,
                    ),
                    **kwargs,
                )[0]
                / numpy.fabs(sinalphaperp)
                * sigmaR1
            )

    @potential_physical_input
    @physical_conversion("velocity2", pop=True)
    def targetSigma2(self, R, log=False):
        """
        Evaluate the target Sigma_R^2(R)

        Parameters
        ----------
        R : float or Quantity
            Radius at which to evaluate.
        log : bool, optional
            If True, return the log (default: False).

        Returns
        -------
        float
            Target Sigma_R^2(R).

        Notes
        -----
        - 2010-03-28 - Written - Bovy (NYU)
        """
        return self._surfaceSigmaProfile.sigma2(R, log=log)

    @potential_physical_input
    @physical_conversion("surfacedensity", pop=True)
    def targetSurfacemass(self, R, log=False):
        """
        Evaluate the target surface mass at R.

        Parameters
        ----------
        R : float or Quantity
            Radius at which to evaluate.
        log : bool, optional
            If True, return the log (default: False).

        Returns
        -------
        float or Quantity
            Target surface mass at R.

        Notes
        -----
        - 2010-03-28 - Written - Bovy (NYU)

        """
        return self._surfaceSigmaProfile.surfacemass(R, log=log)

    @physical_conversion("surfacedensitydistance", pop=True)
    def targetSurfacemassLOS(self, d, l, log=False, deg=True):
        """
        Evaluate the target surface mass along the line of sight given Galactic longitude and distance.

        Parameters
        ----------
        d : float or Quantity
            Distance along the line of sight.
        l : float or Quantity
            Galactic longitude in degrees, unless deg=False.
        deg : bool, optional
            If False, l is in radians. Default is True.
        log : bool, optional
            If True, return the logarithm of the surface mass. Default is False.

        Returns
        -------
        float or Quantity
            Surface mass times distance.

        Notes
        -----
        - 2011-03-23 - Written - Bovy (NYU)
        """
        # Calculate R and phi
        if _APY_LOADED and isinstance(l, units.Quantity):
            lrad = conversion.parse_angle(l)
        elif deg:
            lrad = l * _DEGTORAD
        else:
            lrad = l
        d = conversion.parse_length(d, ro=self._ro)
        R, phi = _dlToRphi(d, lrad)
        if log:
            return self._surfaceSigmaProfile.surfacemass(R, log=log) + numpylog(d)
        else:
            return self._surfaceSigmaProfile.surfacemass(R, log=log) * d

    @physical_conversion("surfacedensitydistance", pop=True)
    def surfacemassLOS(
        self, d, l, deg=True, target=True, romberg=False, nsigma=None, relative=None
    ):
        """
        Evaluate the surface mass along the line of sight (LOS) given Galactic longitude and distance.

        Parameters
        ----------
        d : float or Quantity
            Distance along the line of sight.
        l : float or Quantity
            Galactic longitude (in deg, unless deg=False).
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        target : bool, optional
            If True, use target surfacemass (default).
        romberg : bool, optional
            If True, use a romberg integrator (default: False).
        deg : bool, optional
            If False, l is in radians.
        relative : bool, optional
            If True, return d.

        Returns
        -------
        float
            Sigma(d,l) x d

        Notes
        -----
        - 2011-03-24 - Written - Bovy (NYU)
        """
        # Calculate R and phi
        if _APY_LOADED and isinstance(l, units.Quantity):
            lrad = conversion.parse_angle(l)
        elif deg:
            lrad = l * _DEGTORAD
        else:
            lrad = l
        d = conversion.parse_length(d, ro=self._ro)
        R, phi = _dlToRphi(d, lrad)
        if target:
            if relative:
                return d
            else:
                return self.targetSurfacemass(R, use_physical=False) * d
        else:
            return (
                self.surfacemass(
                    R,
                    romberg=romberg,
                    nsigma=nsigma,
                    relative=relative,
                    use_physical=False,
                )
                * d
            )

    # The samplers draw by inverse transformation of tabulated CDFs: the
    # line-of-sight distance from Sigma(R(d)) d, the velocities from the DF on
    # a velocity mesh (the marginal in vT, then vR given vT), and in sample the
    # guiding-centre radius from x Sigma(x) and the orbital phase from the
    # radial angle of the spherical action-angle quadrature (those of galpy
    # 2.0; rejection sampling, adaptive rejection sampling and an orbit
    # integration per sample before)
    _SAMPLE_ND = 1001  # nodes of the line-of-sight distance table
    _SAMPLE_ND_ACTUAL = (
        201  # ... for the actual surface density (a quadrature per node)
    )
    _SAMPLE_NVT = 241  # velocity-mesh nodes in vT
    _SAMPLE_NVR = 121  # ... in vR (61: sigma_R 0.5% high)
    _SAMPLE_VNSIGMA = 5.0  # the mesh's half-width in dispersions
    _SAMPLE_NX = 1001  # nodes of the x Sigma(x) table
    _SAMPLE_XMAX = 40.0  # its extent in scale lengths (x Sigma(x) ~ 40 e^-40)
    _SAMPLE_NPHASE = 48  # radial-angle nodes per half orbit
    _SAMPLE_CHUNK = 2**21  # elements per array of a chunk of meshes or tables
    _SAMPLE_COROTATING = False  # the DF is 0 at L <= 0: the vT mesh starts above 0

    @staticmethod
    def _sample_rows_increasing(rows):
        """Rows strictly increasing along the last axis
        (ensure_strictly_increasing works along the first)"""
        return ensure_strictly_increasing(rows.T).T

    @staticmethod
    def _sample_lerp_rows(table, row, q):
        """``table[row]`` at the fractional index ``q``: the inverse-CDF helpers
        invert on the shared index axis, the per-row grid is interpolated here.
        Returns (value, cell index, fraction)."""
        n = table.shape[-1]
        i0 = numpy.clip(numpy.floor(q), 0, n - 2).astype(numpy.int64)
        frac = q - i0
        return table[row, i0] * (1.0 - frac) + table[row, i0 + 1] * frac, i0, frac

    def _sample_los_distances(self, l, n, maxd, target):
        """n distances along the line of sight l (rad) from the inverse CDF of
        Sigma(R(d)) d tabulated up to maxd"""
        nnodes = self._SAMPLE_ND if target else self._SAMPLE_ND_ACTUAL
        dg = numpy.linspace(0.0, 1.0, nnodes) * maxd
        Rg = numpy.sqrt(1.0 + dg**2.0 - 2.0 * dg * numpy.cos(l))
        if target:
            dens = self._surfaceSigmaProfile.surfacemass(Rg) * dg
        else:
            dens = self.surfacemass(Rg, use_physical=False) * dg
        F = ensure_strictly_increasing(trapezoid_cdf(dens, dg, 0))
        return linear_inverse_cdf_sample(dg, F, numpy.random.uniform(size=n))

    def _velocity_support(self, R, ns, eps=1e-7):
        """The DF's support in velocity at the radii R: (vTlo, vThi, the vR
        half-width of vT rows, the DF on vT rows x vR columns). A coarse pass
        over a box of a few circular velocities finds the support in vT and
        further ones over the support found refine it; every vT row's extent
        in vR is ns dispersions at that row's guiding radius -- the inner,
        hotter populations reach large radii on eccentric orbits (the Shu DF
        at R = 2 has 6 per cent of its mass beyond five local dispersions).
        eps is the mass left out on either side in vT."""
        nvT, nvR = self._SAMPLE_NVT, self._SAMPLE_NVR
        vc = R**self._beta
        unitR = numpy.linspace(-1.0, 1.0, nvR)

        def halfwidth(vTg):
            return self._vR_halfwidth(R[:, None], vTg, ns)

        def density(vTg, vRh, unitR=unitR):  # f: vT rows, vR columns (nR, nvT, nvR)
            VT = vTg[:, :, None] + 0.0 * unitR[None, None, :]
            VR = vRh[:, :, None] * unitR[None, None, :] + 0.0 * VT
            RR = R[:, None, None] + 0.0 * VT
            # far out on the mesh exp overflows and L < 0 has no real
            # (non-flat) Schwarzschild energy: the DF is 0 there
            with numpy.errstate(over="ignore", invalid="ignore"):
                E, L = vRvTRToEL(
                    VR.ravel(), VT.ravel(), RR.ravel(), self._beta, self._dftype
                )
                if numpy.iscomplexobj(E):
                    # schwarzschild's energy is complex at L < 0
                    E = numpy.real(E)
                return numpy.reshape(self._eval_array(E, L), VT.shape)

        # pass 1: the support in vT (the mass below eps on either side) on a
        # box of ns circular velocities around the circular velocity, or
        # dispersions when hotter, at half the resolution; then again on each
        # support found, which zooms in on a DF narrower than the spacing (by
        # about the number of rows per pass: dispersions down to 1e-6 vc)
        W = numpy.maximum(ns * vc, self._vR_halfwidth(R, vc, ns))  # Rg(vc) = R
        vTlo, vThi = vc - W, vc + W
        coarseT = numpy.linspace(0.0, 1.0, nvT // 2 + 1)
        for _ in range(4):
            vTg = vTlo[:, None] + (vThi - vTlo)[:, None] * coarseT[None, :]
            vRh = halfwidth(vTg)
            m = trapezoid_sum(density(vTg, vRh, unitR[::2]), unitR[::2], 2) * vRh
            m = m / numpy.sum(m, axis=1, keepdims=True)
            d = (vThi - vTlo) / (nvT // 2)
            # where the mass below and above reaches eps, interpolated between
            # the rows (continuous in the DF's parameters), one row further out
            vTlo, vThi = _mass_crossings(vTg, m, eps, d[:, None])
            vTlo, vThi = vTlo - d, vThi + d
            if self._SAMPLE_COROTATING:  # Schwarzschild's DF jumps to 0 at L = 0
                vTlo = numpy.where(vTlo > 1e-8, vTlo, 1e-8)
        return vTlo, vThi, halfwidth, density

    def _vR_halfwidth(self, R, vT, ns):
        """The DF's half-width in vR at (R, vT): ns of the (uncorrected)
        dispersions at the guiding radius of vT; not the corrected ones, which
        near R = 0 would feed back into the corrections"""
        Rg = (R * numpy.where(vT > 0.0, vT, 1e-8)) ** (1.0 / (self._beta + 1.0))
        return ns * numpy.sqrt(self._surfaceSigmaProfile.sigma2(Rg))

    def _support_at(self, R, nsigma):
        """The DF's support in velocity at the radius R (_velocity_support):
        (vTlo, vThi, the vR half-width as a function of vT)"""
        vTlo, vThi, _, _ = self._velocity_support(
            numpy.atleast_1d(R), nsigma, eps=_MOMENT_TAIL
        )
        return vTlo[0], vThi[0], lambda vT: self._vR_halfwidth(R, vT, nsigma)

    def _sample_velocity_tables(self, R, nsigma):
        """The velocity meshes at the radii R: (the vT rows, their vR
        half-widths, the CDF of vT, the CDFs of vR given each vT row), on the
        DF's support (_velocity_support)."""
        ns = self._SAMPLE_VNSIGMA if nsigma is None else nsigma
        vTlo, vThi, halfwidth, density = self._velocity_support(R, ns)
        unitT = numpy.linspace(-1.0, 1.0, self._SAMPLE_NVT)
        unitR = numpy.linspace(-1.0, 1.0, self._SAMPLE_NVR)
        # pass 2: the mesh on the support
        vTg = vTlo[:, None] + 0.5 * (vThi - vTlo)[:, None] * (unitT[None, :] + 1.0)
        vRh = halfwidth(vTg)
        f = density(vTg, vRh)
        FvT = self._sample_rows_increasing(
            trapezoid_cdf(trapezoid_sum(f, unitR, 2) * vRh, unitT, 1)
        )
        return vTg, vRh, FvT, trapezoid_cdf(f, unitR, 2)

    def _sample_velocities(self, R, n, nsigma):
        """n (vR, vT) at the radii R ((1,) for every draw or (n,), one each)
        from the inverse CDF of the DF on a velocity mesh: the marginal in vT,
        then vR given vT (the vR CDF interpolated to the drawn vT); the meshes
        and draws in chunks of bounded memory"""
        nvT, nvR = self._SAMPLE_NVT, self._SAMPLE_NVR
        unitR = numpy.linspace(-1.0, 1.0, nvR)
        u = numpy.random.uniform(size=(2, n))
        per_radius = R.shape[0] == n
        if per_radius:  # each draw its own mesh
            chunk = max(1, self._SAMPLE_CHUNK // (nvT * nvR))
        else:  # one mesh
            chunk = max(1, self._SAMPLE_CHUNK // nvR)
            tables = self._sample_velocity_tables(R, nsigma)
        out = []
        for i in range(0, n, chunk):
            k = slice(i, min(i + chunk, n))
            m = k.stop - k.start
            if per_radius:
                tables = self._sample_velocity_tables(R[k], nsigma)
                row = numpy.arange(m)
            else:
                row = numpy.zeros(m, dtype=numpy.int64)
            vTg, vRh, FvT, FvR = tables
            qT = batched_inverse_cdf_sample(numpy.arange(nvT) * 1.0, FvT[row], u[0, k])
            vT, iT, wT = self._sample_lerp_rows(vTg, row, qT)
            # vR given vT: the conditional CDF and the row's extent, both
            # interpolated between the neighbouring vT rows
            FvRj = self._sample_rows_increasing(
                (1.0 - wT)[:, None] * FvR[row, iT] + wT[:, None] * FvR[row, iT + 1]
            )
            vRhj = (1.0 - wT) * vRh[row, iT] + wT * vRh[row, iT + 1]
            qR = batched_inverse_cdf_sample(numpy.arange(nvR) * 1.0, FvRj, u[1, k])
            vRu, _, _ = self._sample_lerp_rows(
                unitR[None, :] + 0.0 * vRhj[:, None], numpy.arange(m), qR
            )
            out.append(numpy.stack([vRu * vRhj, vT], axis=1))
        return numpy.concatenate(out, axis=0)

    @physical_conversion("position", pop=True)
    def sampledSurfacemassLOS(self, l, n=1, maxd=None, target=True):
        """
        Sample a distance along the line of sight

        Parameters
        ----------
        l : float or Quantity
            Galactic longitude (rad).
        n : int, optional
            Number of distances to sample.
        maxd : float or Quantity, optional
            Maximum distance to consider (the distance table's extent).
        target : bool, optional
            If True, sample from the 'target' surface mass density, rather than the actual surface mass density (default=True).

        Returns
        -------
        numpy.ndarray
            The sampled distances.

        Notes
        -----
        - 2011-03-24 - Written - Bovy (NYU)
        - 2026-12-14 - Inverse-CDF sampling - Bovy (UofT)

        """
        l = conversion.parse_angle(l)
        maxd = conversion.parse_length(maxd, ro=self._ro)
        if maxd is None:
            maxd = _MAXD_REJECTLOS
        return self._sample_los_distances(l, n, maxd, target)

    @potential_physical_input
    @physical_conversion("velocity", pop=True)
    def sampleVRVT(self, R, n=1, nsigma=None, target=True):
        """
        Sample a radial and azimuthal velocity at R

        Parameters
        ----------
        R : float or Quantity
            Galactocentric distance.
        n : int, optional
            Number of velocities to sample.
        nsigma : float, optional
            Half-width of the velocity mesh in dispersions (default: 5).
        target : bool, optional
            Not used (the velocity mesh follows the DF itself); kept for backwards compatibility.

        Returns
        -------
        numpy.ndarray
            [vR, vT] samples, shape (n, 2).

        Notes
        -----
        - 2011-03-24 - Written - Bovy (NYU)
        - 2026-12-14 - Inverse-CDF sampling - Bovy (UofT)
        """
        return self._sample_velocities(
            numpy.reshape(numpy.asarray(R, dtype=float), (-1,)), n, nsigma
        )

    def sampleLOS(
        self,
        los,
        n=1,
        deg=True,
        maxd=None,
        nsigma=None,
        targetSurfmass=True,
        targetSigma2=True,
    ):
        """
        Sample along a given LOS

        Parameters
        ----------
        los : float or Quantity
            Line of sight Galactic longitude.
        n : int, optional
            Number of points to sample.
        deg : bool, optional
            If False, los is in radians.
        maxd : float or Quantity, optional
            Maximum distance to consider (the distance table's extent).
        nsigma : float, optional
            Half-width of the velocity mesh in dispersions (default: 5).
        targetSurfmass : bool, optional
            If True, use target surface mass (default=True).
        targetSigma2 : bool, optional
            Not used (the velocity mesh follows the DF itself); kept for backwards compatibility.

        Returns
        -------
        list
            List of Orbits sampled.

        Notes
        -----
        - target=False uses target distribution for derivatives (this is a detail)
        - 2011-03-24 - Written - Bovy (NYU)
        - 2026-12-14 - Inverse-CDF sampling - Bovy (UofT)
        """
        if _APY_LOADED and isinstance(los, units.Quantity):
            l = conversion.parse_angle(los)
        elif deg:
            l = los * _DEGTORAD
        else:
            l = los
        maxd = conversion.parse_length(maxd, ro=self._ro)
        if maxd is None:
            maxd = _MAXD_REJECTLOS
        ds = self._sample_los_distances(l, n, maxd, targetSurfmass)
        R, phi = _dlToRphi(ds, l)
        vv = self._sample_velocities(R, n, nsigma)
        kw = {"ro": self._ro, "vo": self._vo} if self._roSet and self._voSet else {}
        return [
            Orbit(vxvv=row, **kw)
            for row in numpy.stack([R, vv[:, 0], vv[:, 1], phi], axis=1)
        ]

    @potential_physical_input
    @physical_conversion("velocity", pop=True)
    def asymmetricdrift(self, R):
        """
        Estimate the asymmetric drift (vc-mean-vphi) from an approximation to the Jeans equation.

        Parameters
        ----------
        R : float or Quantity
            Radius at which to calculate the asymmetric drift.

        Returns
        -------
        float
            Asymmetric drift at R.

        Notes
        -----
        - 2011-04-02 - Written - Bovy (NYU).
        """
        sigmaR2 = self.targetSigma2(R, use_physical=False)
        return (
            sigmaR2
            / 2.0
            / R**self._beta
            * (
                1.0 / self._gamma**2.0
                - 1.0
                - R * self._surfaceSigmaProfile.surfacemassDerivative(R, log=True)
                - R * self._surfaceSigmaProfile.sigma2Derivative(R, log=True)
            )
        )

    @potential_physical_input
    @physical_conversion("surfacedensity", pop=True)
    @_loop_array_R
    def surfacemass(self, R, romberg=False, nsigma=None, relative=False):
        """
        Calculate the surface-mass at R by marginalizing over velocity

        Parameters
        ----------
        R : float, numpy.ndarray or Quantity
            Radius at which to calculate the surfacemass density.
        romberg : bool, optional
            If True, use a romberg integrator (default: False)
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        relative : bool, optional
            If True, return the relative surface mass at R (default: False)

        Returns
        -------
        float
            Surface mass at R

        Notes
        -----
        - 2011-03-XX - Bovy (NYU)
        """
        if nsigma == None:
            nsigma = _NSIGMA
        logSigmaR = self.targetSurfacemass(R, log=True, use_physical=False)
        sigmaR2 = self.targetSigma2(R, use_physical=False)
        sigmaR1 = numpy.sqrt(sigmaR2)
        logsigmaR2 = numpylog(sigmaR2)
        if relative:
            norm = 1.0
        else:
            norm = numpy.exp(logSigmaR)
        vTlo, vThi, hw = self._support_at(R, nsigma)
        xlo, xhi = self._gamma * vTlo / sigmaR1, self._gamma * vThi / sigmaR1
        if romberg:
            return numpy.real(
                bovy_dblquad(
                    _surfaceIntegrand,
                    xlo,
                    xhi,
                    lambda x: 0.0,
                    lambda x: hw(x * sigmaR1 / self._gamma) / sigmaR1,
                    [R, self, logSigmaR, logsigmaR2, sigmaR1, self._gamma],
                    tol=10.0**-8,
                )
                / numpy.pi
                * norm
            )
        else:
            return (
                integrate.dblquad(
                    _surfaceIntegrand,
                    xlo,
                    xhi,
                    lambda x: 0.0,
                    lambda x: hw(x * sigmaR1 / self._gamma) / sigmaR1,
                    (R, self, logSigmaR, logsigmaR2, sigmaR1, self._gamma),
                    epsrel=_EPSREL,
                )[0]
                / numpy.pi
                * norm
            )

    @potential_physical_input
    @physical_conversion("velocity2surfacedensity", pop=True)
    @_loop_array_R
    def sigma2surfacemass(self, R, romberg=False, nsigma=None, relative=False):
        """
        Calculate the product sigma_R^2 x surface-mass at R by marginalizing over velocity.

        Parameters
        ----------
        R : float, numpy.ndarray or Quantity
            Radius at which to calculate the sigma_R^2 x surfacemass density.
        romberg : bool, optional
            If True, use a romberg integrator (default: False).
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        relative : bool, optional
            If True, return the relative density (default: False).

        Returns
        -------
        float
            Sigma_R^2 x surface-mass at R.

        Notes
        -----
        - 2010-03-XX - Written - Bovy (NYU).

        """
        if nsigma == None:
            nsigma = _NSIGMA
        logSigmaR = self.targetSurfacemass(R, log=True, use_physical=False)
        sigmaR2 = self.targetSigma2(R, use_physical=False)
        sigmaR1 = numpy.sqrt(sigmaR2)
        logsigmaR2 = numpylog(sigmaR2)
        if relative:
            norm = 1.0
        else:
            norm = numpy.exp(logSigmaR + logsigmaR2)
        vTlo, vThi, hw = self._support_at(R, nsigma)
        xlo, xhi = self._gamma * vTlo / sigmaR1, self._gamma * vThi / sigmaR1
        if romberg:
            return numpy.real(
                bovy_dblquad(
                    _sigma2surfaceIntegrand,
                    xlo,
                    xhi,
                    lambda x: 0.0,
                    lambda x: hw(x * sigmaR1 / self._gamma) / sigmaR1,
                    [R, self, logSigmaR, logsigmaR2, sigmaR1, self._gamma],
                    tol=10.0**-8,
                )
                / numpy.pi
                * norm
            )
        else:
            return (
                integrate.dblquad(
                    _sigma2surfaceIntegrand,
                    xlo,
                    xhi,
                    lambda x: 0.0,
                    lambda x: hw(x * sigmaR1 / self._gamma) / sigmaR1,
                    (R, self, logSigmaR, logsigmaR2, sigmaR1, self._gamma),
                    epsrel=_EPSREL,
                )[0]
                / numpy.pi
                * norm
            )

    def vmomentsurfacemass(self, *args, **kwargs):
        """
        Calculate the an arbitrary moment of the velocity distribution at R times the surfacmass

        Parameters
        ----------
        R: float, numpy.ndarray or Quantity
            Galactocentric radius at which to calculate the moment.
        n: int
            vR^n in the moment
        m: int
            vT^m in the moment
        nsigma : int, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        romberg : bool, optional
            If True, use a romberg integrator (default: False)
        deriv : str, optional
            Calculates derivative of the moment wrt R or phi (default: None)

        Returns
        -------
        float or Quantity
            <vR^n vT^m  x surface-mass> at R (no support for units)

        Notes
        -----
        - 2011-03-30 - Written - Bovy (NYU)
        """
        use_physical = kwargs.pop("use_physical", True)
        ro = kwargs.pop("ro", None)
        if ro is None and hasattr(self, "_roSet") and self._roSet:
            ro = self._ro
        ro = conversion.parse_length_kpc(ro)
        vo = kwargs.pop("vo", None)
        if vo is None and hasattr(self, "_voSet") and self._voSet:
            vo = self._vo
        vo = conversion.parse_velocity_kms(vo)
        if use_physical and not vo is None and not ro is None:
            fac = surfdens_in_msolpc2(vo, ro) * vo ** (args[1] + args[2])
            if _APY_UNITS:
                u = (
                    units.Msun
                    / units.pc**2
                    * (units.km / units.s) ** (args[1] + args[2])
                )
            out = self._vmomentsurfacemass(*args, **kwargs)
            if _APY_UNITS:
                return units.Quantity(out * fac, unit=u)
            else:
                return out * fac
        else:
            return self._vmomentsurfacemass(*args, **kwargs)

    @_loop_array_R
    def _vmomentsurfacemass(
        self, R, n, m, romberg=False, nsigma=None, relative=False, phi=0.0, deriv=None
    ):
        """Non-physical version of vmomentsurfacemass, otherwise the same"""
        # odd moments of vR are zero
        if isinstance(n, int) and n % 2 == 1:
            return 0.0
        if nsigma == None:
            nsigma = _NSIGMA
        logSigmaR = self.targetSurfacemass(R, log=True, use_physical=False)
        sigmaR2 = self.targetSigma2(R, use_physical=False)
        sigmaR1 = numpy.sqrt(sigmaR2)
        logsigmaR2 = numpylog(sigmaR2)
        if relative:
            norm = 1.0
        else:
            norm = numpy.exp(logSigmaR + logsigmaR2 * (n + m) / 2.0) / self._gamma**m
        vTlo, vThi, hw = self._support_at(R, nsigma)
        xlo, xhi = self._gamma * vTlo / sigmaR1, self._gamma * vThi / sigmaR1
        if deriv is None:
            if romberg:
                return numpy.real(
                    bovy_dblquad(
                        _vmomentsurfaceIntegrand,
                        xlo,
                        xhi,
                        lambda x: -hw(x * sigmaR1 / self._gamma) / sigmaR1,
                        lambda x: hw(x * sigmaR1 / self._gamma) / sigmaR1,
                        [R, self, logSigmaR, logsigmaR2, sigmaR1, self._gamma, n, m],
                        tol=10.0**-8,
                    )
                    / numpy.pi
                    * norm
                    / 2.0
                )
            else:
                return (
                    integrate.dblquad(
                        _vmomentsurfaceIntegrand,
                        xlo,
                        xhi,
                        lambda x: -hw(x * sigmaR1 / self._gamma) / sigmaR1,
                        lambda x: hw(x * sigmaR1 / self._gamma) / sigmaR1,
                        (R, self, logSigmaR, logsigmaR2, sigmaR1, self._gamma, n, m),
                        epsrel=_EPSREL,
                    )[0]
                    / numpy.pi
                    * norm
                    / 2.0
                )
        else:
            if romberg:
                return numpy.real(
                    bovy_dblquad(
                        _vmomentderivsurfaceIntegrand,
                        xlo,
                        xhi,
                        lambda x: -hw(x * sigmaR1 / self._gamma) / sigmaR1,
                        lambda x: hw(x * sigmaR1 / self._gamma) / sigmaR1,
                        [
                            R,
                            self,
                            logSigmaR,
                            logsigmaR2,
                            sigmaR1,
                            self._gamma,
                            n,
                            m,
                            deriv,
                        ],
                        tol=10.0**-8,
                    )
                    / numpy.pi
                    * norm
                    / 2.0
                )
            else:
                return (
                    integrate.dblquad(
                        _vmomentderivsurfaceIntegrand,
                        xlo,
                        xhi,
                        lambda x: -hw(x * sigmaR1 / self._gamma) / sigmaR1,
                        lambda x: hw(x * sigmaR1 / self._gamma) / sigmaR1,
                        (
                            R,
                            self,
                            logSigmaR,
                            logsigmaR2,
                            sigmaR1,
                            self._gamma,
                            n,
                            m,
                            deriv,
                        ),
                        epsrel=_EPSREL,
                    )[0]
                    / numpy.pi
                    * norm
                    / 2.0
                )

    @potential_physical_input
    @physical_conversion("frequency-kmskpc", pop=True)
    def oortA(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate the Oort function A.

        Parameters
        ----------
        R : float or Quantity
            Radius at which to calculate A.
        phi : float, optional
            Azimuth (default: 0.0).
        nsigma : int, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        romberg : bool, optional
            If True, use a romberg integrator (default: False).

        Returns
        -------
        float or Quantity
            Oort A at R.

        Notes
        -----
        - 2011-04-19 - Written - Bovy (NYU)
        """
        # Could be made more efficient, e.g., surfacemass is calculated multiple times.
        # 2A= meanvphi/R-dmeanvR/R/dphi-dmeanvphi/dR
        meanvphi = self.meanvT(
            R, romberg=romberg, nsigma=nsigma, phi=phi, use_physical=False
        )
        dmeanvRRdphi = 0.0  # We know this, since the DF does not depend on phi
        surfmass = self._vmomentsurfacemass(
            R, 0, 0, phi=phi, romberg=romberg, nsigma=nsigma
        )
        dmeanvphidR = self._vmomentsurfacemass(
            R, 0, 1, deriv="R", phi=phi, romberg=romberg, nsigma=nsigma
        ) / surfmass - self._vmomentsurfacemass(
            R, 0, 1, phi=phi, romberg=romberg, nsigma=nsigma
        ) / surfmass**2.0 * self._vmomentsurfacemass(
            R, 0, 0, deriv="R", phi=phi, romberg=romberg, nsigma=nsigma
        )
        return 0.5 * (meanvphi / R - dmeanvRRdphi / R - dmeanvphidR)

    @potential_physical_input
    @physical_conversion("frequency-kmskpc", pop=True)
    def oortB(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate the Oort function B.

        Parameters
        ----------
        R : float
            Radius at which to calculate B (can be Quantity).
        romberg : bool, optional
            If True, use a romberg integrator (default: False).
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        phi : float, optional
            Azimuth angle (in radians) at which to calculate B.

        Returns
        -------
        float or Quantity
            Oort B at R.

        Notes
        -----
        - 2011-04-19 - Written - Bovy (NYU).
        """
        # Could be made more efficient, e.g., surfacemass is calculated multiple times.
        # 2B= -meanvphi/R+dmeanvR/R/dphi-dmeanvphi/dR
        meanvphi = self.meanvT(
            R, romberg=romberg, nsigma=nsigma, phi=phi, use_physical=False
        )
        dmeanvRRdphi = 0.0  # We know this, since the DF does not depend on phi
        surfmass = self._vmomentsurfacemass(
            R, 0, 0, phi=phi, romberg=romberg, nsigma=nsigma
        )
        dmeanvphidR = self._vmomentsurfacemass(
            R, 0, 1, deriv="R", phi=phi, romberg=romberg, nsigma=nsigma
        ) / surfmass - self._vmomentsurfacemass(
            R, 0, 1, phi=phi, romberg=romberg, nsigma=nsigma
        ) / surfmass**2.0 * self._vmomentsurfacemass(
            R, 0, 0, deriv="R", phi=phi, romberg=romberg, nsigma=nsigma
        )
        return 0.5 * (-meanvphi / R + dmeanvRRdphi / R - dmeanvphidR)

    @potential_physical_input
    @physical_conversion("frequency-kmskpc", pop=True)
    def oortC(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate the Oort function C.

        Parameters
        ----------
        R : float or Quantity
            Radius at which to calculate C (can be Quantity).
        nsigma : int, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        romberg : bool, optional
            If True, use a romberg integrator (default: False).
        phi : float, optional
            Azimuth (default: 0.0).

        Returns
        -------
        float or Quantity
            Oort C at R.

        Notes
        -----
        - 2011-04-19 - Written - Bovy (NYU)
        """
        # - Could be made more efficient, e.g., surfacemass is calculated multiple times.
        # - We know this is zero, but it is calculated anyway (bug or feature?).
        # 2C= -meanvR/R-dmeanvphi/R/dphi+dmeanvR/dR
        meanvr = self.meanvR(
            R, romberg=romberg, nsigma=nsigma, phi=phi, use_physical=False
        )
        dmeanvphiRdphi = 0.0  # We know this, since the DF does not depend on phi
        surfmass = self._vmomentsurfacemass(
            R, 0, 0, phi=phi, romberg=romberg, nsigma=nsigma
        )
        dmeanvRdR = (
            self._vmomentsurfacemass(
                R, 1, 0, deriv="R", phi=phi, romberg=romberg, nsigma=nsigma
            )
            / surfmass
        )  # other terms is zero because f is even in vR
        return 0.5 * (-meanvr / R - dmeanvphiRdphi / R + dmeanvRdR)

    @potential_physical_input
    @physical_conversion("frequency-kmskpc", pop=True)
    def oortK(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate the Oort function K.

        Parameters
        ----------
        R : float
            Radius at which to calculate K (can be Quantity).
        phi : float, optional
            Azimuth angle (in radians) at which to calculate K.
        nsigma : int, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        romberg : bool, optional
            If True, use a romberg integrator (default: False).

        Returns
        -------
        float or Quantity
            Oort K at R.

        Notes
        -----
        - 2011-04-19 - Written - Bovy (NYU)
        """
        # - Could be made more efficient, e.g., surfacemass is calculated multiple times.
        # - We know this is zero, but it is calculated anyway (bug or feature?).
        # 2K= meanvR/R+dmeanvphi/R/dphi+dmeanvR/dR
        meanvr = self.meanvR(
            R, romberg=romberg, nsigma=nsigma, phi=phi, use_physical=False
        )
        dmeanvphiRdphi = 0.0  # We know this, since the DF does not depend on phi
        surfmass = self._vmomentsurfacemass(
            R, 0, 0, phi=phi, romberg=romberg, nsigma=nsigma
        )
        dmeanvRdR = (
            self._vmomentsurfacemass(
                R, 1, 0, deriv="R", phi=phi, romberg=romberg, nsigma=nsigma
            )
            / surfmass
        )  # other terms is zero because f is even in vR
        return 0.5 * (+meanvr / R + dmeanvphiRdphi / R + dmeanvRdR)

    @potential_physical_input
    @physical_conversion("velocity2", pop=True)
    def sigma2(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate sigma_R^2 at R by marginalizing over velocity.

        Parameters
        ----------
        R : float
            Radius at which to calculate sigma_R^2 density.
        romberg : bool, optional
            If True, use a romberg integrator (default: False).
        nsigma : int, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        phi : float, optional
            Azimuth angle at which to calculate sigma_R^2 density.

        Returns
        -------
        float or Quantity
            Sigma_R^2 at R.

        Notes
        -----
        - 2010-03-XX - Written - Bovy (NYU)
        """

        return self.sigma2surfacemass(
            R, romberg, nsigma, use_physical=False
        ) / self.surfacemass(R, romberg, nsigma, use_physical=False)

    @potential_physical_input
    @physical_conversion("velocity2", pop=True)
    def sigmaT2(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate sigma_T^2 at R by marginalizing over velocity

        Parameters
        ----------
        R : float
            Radius at which to calculate sigma_T^2 (can be Quantity)
        romberg : bool, optional
            If True, use a romberg integrator (default: False)
        nsigma : int, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        phi : float, optional
            Azimuth (default: 0.0)

        Returns
        -------
        float or Quantity
            Sigma_T^2 at R

        Notes
        -----
        - 2011-03-30 - Written - Bovy (NYU)

        """
        surfmass = self.surfacemass(
            R, romberg=romberg, nsigma=nsigma, use_physical=False
        )
        return (
            self._vmomentsurfacemass(R, 0, 2, romberg=romberg, nsigma=nsigma)
            - self._vmomentsurfacemass(R, 0, 1, romberg=romberg, nsigma=nsigma) ** 2.0
            / surfmass
        ) / surfmass

    @potential_physical_input
    @physical_conversion("velocity2", pop=True)
    def sigmaR2(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate sigma_R^2 at R by marginalizing over velocity.

        Parameters
        ----------
        R : float
            Radius at which to calculate sigma_R^2.
        romberg : bool, optional
            If True, use a romberg integrator (default: False).
        nsigma : int, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        phi : float, optional
            Azimuth (default: 0.0).

        Returns
        -------
        float or Quantity
            Sigma_R^2 at R.

        Notes
        -----
        - 2011-03-30 - Written - Bovy (NYU).

        """
        return self.sigma2(R, romberg=romberg, nsigma=nsigma, use_physical=False)

    @potential_physical_input
    @physical_conversion("velocity", pop=True)
    def meanvT(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate the mean tangential velocity at a given radius by marginalizing over velocity.

        Parameters
        ----------
        R : float
            Radius at which to calculate the mean tangential velocity.
        romberg : bool, optional
            If True, use a Romberg integrator. Default is False.
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        phi : float, optional
            Azimuth angle at which to calculate the mean tangential velocity.

        Returns
        -------
        float or Quantity
            The mean tangential velocity at the given radius.

        Notes
        -----
        - 2011-03-30 - Written - Bovy (NYU)
        """
        return self._vmomentsurfacemass(
            R, 0, 1, romberg=romberg, nsigma=nsigma
        ) / self.surfacemass(R, romberg=romberg, nsigma=nsigma, use_physical=False)

    @potential_physical_input
    @physical_conversion("velocity", pop=True)
    def meanvR(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate <vR> at R by marginalizing over velocity.

        Parameters
        ----------
        R : float
            Radius at which to calculate <vR>.
        romberg : bool, optional
            If True, use a romberg integrator (default: False).
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        phi : float, optional
            Azimuth angle at which to calculate <vR>.

        Returns
        -------
        float or Quantity
            <vR> at R.

        Notes
        -----
        - 2011-03-30 - Written - Bovy (NYU).
        """

        return self._vmomentsurfacemass(
            R, 1, 0, romberg=romberg, nsigma=nsigma
        ) / self.surfacemass(R, romberg=romberg, nsigma=nsigma, use_physical=False)

    @potential_physical_input
    @_loop_array_R
    def skewvT(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate skew in vT at R by marginalizing over velocity

        Parameters
        ----------
        R : float
            Radius at which to calculate <vR>
        romberg : bool, optional
            If True, use a romberg integrator (default: False)
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        phi : float, optional
            Azimuth (default: 0.0)

        Returns
        -------
        float
            Skew in vT

        Notes
        -----
        - 2011-12-07 - Written - Bovy (NYU)
        """
        surfmass = self.surfacemass(
            R, romberg=romberg, nsigma=nsigma, use_physical=False
        )
        vt = (
            self._vmomentsurfacemass(R, 0, 1, romberg=romberg, nsigma=nsigma) / surfmass
        )
        vt2 = (
            self._vmomentsurfacemass(R, 0, 2, romberg=romberg, nsigma=nsigma) / surfmass
        )
        vt3 = (
            self._vmomentsurfacemass(R, 0, 3, romberg=romberg, nsigma=nsigma) / surfmass
        )
        s2 = vt2 - vt**2.0
        return (vt3 - 3.0 * vt * vt2 + 2.0 * vt**3.0) * s2 ** (-1.5)

    @potential_physical_input
    @_loop_array_R
    def skewvR(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate skew in vR at R by marginalizing over velocity.

        Parameters
        ----------
        R : float or Quantity
            Radius at which to calculate <vR>.
        romberg : bool, optional
            If True, use a romberg integrator (default: False).
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        phi : float, optional
            Azimuth (in radians) at which to calculate the skew in vR.

        Returns
        -------
        float
            Skew in vR.

        Notes
        -----
        - 2011-12-07 - Written - Bovy (NYU).
        """

        surfmass = self.surfacemass(
            R, romberg=romberg, nsigma=nsigma, use_physical=False
        )
        vr = (
            self._vmomentsurfacemass(R, 1, 0, romberg=romberg, nsigma=nsigma) / surfmass
        )
        vr2 = (
            self._vmomentsurfacemass(R, 2, 0, romberg=romberg, nsigma=nsigma) / surfmass
        )
        vr3 = (
            self._vmomentsurfacemass(R, 3, 0, romberg=romberg, nsigma=nsigma) / surfmass
        )
        s2 = vr2 - vr**2.0
        return (vr3 - 3.0 * vr * vr2 + 2.0 * vr**3.0) * s2 ** (-1.5)

    @potential_physical_input
    @_loop_array_R
    def kurtosisvT(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate excess kurtosis in vT at R by marginalizing over velocity

        Parameters
        ----------
        R : float or Quantity
            Radius at which to calculate <vR>
        romberg : bool, optional
            If True, use a romberg integrator (default: False)
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        phi : float, optional
            (default: 0.0)

        Returns
        -------
        float
            kurtosisvT

        Notes
        -----
        - 2011-12-07 - Written - Bovy (NYU)

        """
        surfmass = self.surfacemass(
            R, romberg=romberg, nsigma=nsigma, use_physical=False
        )
        vt = (
            self._vmomentsurfacemass(R, 0, 1, romberg=romberg, nsigma=nsigma) / surfmass
        )
        vt2 = (
            self._vmomentsurfacemass(R, 0, 2, romberg=romberg, nsigma=nsigma) / surfmass
        )
        vt3 = (
            self._vmomentsurfacemass(R, 0, 3, romberg=romberg, nsigma=nsigma) / surfmass
        )
        vt4 = (
            self._vmomentsurfacemass(R, 0, 4, romberg=romberg, nsigma=nsigma) / surfmass
        )
        s2 = vt2 - vt**2.0
        return (vt4 - 4.0 * vt * vt3 + 6.0 * vt**2.0 * vt2 - 3.0 * vt**4.0) * s2 ** (
            -2.0
        ) - 3.0

    @potential_physical_input
    @_loop_array_R
    def kurtosisvR(self, R, romberg=False, nsigma=None, phi=0.0):
        """
        Calculate excess kurtosis in vR at R by marginalizing over velocity

        Parameters
        ----------
        R : float or Quantity
            Radius at which to calculate <vR>
        romberg : bool, optional
            If True, use a romberg integrator (default: False)
        nsigma : float, optional
            Velocity range in dispersions at the guiding radius of each azimuthal velocity (default: 5).
        phi : float or Quantity, optional
            Azimuth (default: 0.0)

        Returns
        -------
        float
            KurtosisvR

        Notes
        -----
        - 2011-12-07 - Written - Bovy (NYU)
        """
        surfmass = self.surfacemass(
            R, romberg=romberg, nsigma=nsigma, use_physical=False
        )
        vr = (
            self._vmomentsurfacemass(R, 1, 0, romberg=romberg, nsigma=nsigma) / surfmass
        )
        vr2 = (
            self._vmomentsurfacemass(R, 2, 0, romberg=romberg, nsigma=nsigma) / surfmass
        )
        vr3 = (
            self._vmomentsurfacemass(R, 3, 0, romberg=romberg, nsigma=nsigma) / surfmass
        )
        vr4 = (
            self._vmomentsurfacemass(R, 4, 0, romberg=romberg, nsigma=nsigma) / surfmass
        )
        s2 = vr2 - vr**2.0
        return (vr4 - 4.0 * vr * vr3 + 6.0 * vr**2.0 * vr2 - 3.0 * vr**4.0) * s2 ** (
            -2.0
        ) - 3.0

    def _ELtowRRapRperi(self, E, L):
        """
        Calculate the radial frequency based on energy and angular momentum and return the pericenter and apocenter radii.

        Parameters
        ----------
        E : float
            Energy.
        L : float
            Angular momentum.

        Returns
        -------
        tuple
            Tuple containing:
            - wR(E.L) : float
                Radial frequency.
            - rap : float
                Apocenter radius.
            - rperi : float
                Pericenter radius.

        Notes
        -----
        - 2010-07-11 - Written - Bovy (NYU)
        """
        if self._beta == 0.0:
            xE = numpy.exp(E - 0.5)
        else:  # non-flat rotation curve
            xE = (2.0 * E / (1.0 + 1.0 / self._beta)) ** (1.0 / 2.0 / self._beta)
        # the orbit (E, L) at its guiding radius xE, which it reaches
        vR = numpy.sqrt(
            numpy.maximum(2.0 * (E - self._psp(xE)) - L**2.0 / xE**2.0, 0.0)
        )
        _, _, rperi, rap = self._aA.EccZmaxRperiRap(xE, vR, L / xE, 0.0, 0.0)
        # the radial frequency of that orbit (with vR = 0 at xE, it was that of
        # an orbit of another energy)
        return (
            self._aA._aAS.actionsFreqs(xE, vR, L / xE, 0.0, 0.0)[3][0],
            rap[0],
            rperi[0],
        )

    def sample(
        self,
        n=1,
        rrange=None,
        returnROrbit=True,
        returnOrbit=False,
        nphi=1.0,
        los=None,
        losdeg=True,
        nsigma=None,
        maxd=None,
        target=True,
    ):
        """
        Sample n*nphi points from this disk DF.

        Parameters
        ----------
        n : int, optional
            Number of desired samples. Default is 1.
        rrange : list, optional
            If you only want samples in this rrange, set this keyword (only works when asking for an (RZ)Orbit).
        returnROrbit : bool, optional
            If True, return a planarROrbit instance: [R,vR,vT] (default).
        returnOrbit : bool, optional
            If True, return a planarOrbit instance (including phi).
        nphi : float, optional
            Number of azimuths to sample for each E,L.
        los : float, optional
            Line of sight sampling along this line of sight.
        losdeg : bool, optional
            If True, los is in degrees (default).
        nsigma : int, optional
            Number of sigma to rejection-sample on.
        maxd : float, optional
            Maximum distance to consider (for the rejection sampling).
        target : bool, optional
            If True, use target surface mass and sigma2 profiles (default).

        Returns
        -------
        list
            n*nphi list of [[E,Lz],...] or list of planar(R)Orbits.
            CAUTION: lists of EL need to be post-processed to account for the
                    \\kappa/\\omega_R discrepancy

        Notes
        -----
        - 2010-07-10 - Started  - Bovy (NYU)

        """
        raise NotImplementedError("'sample' method for this disk df is not implemented")

    def _sample_draws(
        self,
        n,
        rrange,
        returnROrbit,
        returnOrbit,
        nphi,
        los,
        losdeg,
        nsigma,
        maxd,
        targetSurfmass,
        targetSigma2,
        use_physical,
    ):
        """sample's draws: the guiding-centre radius from the inverse CDF of
        x Sigma(x), the angular momentum (dehnendf) or energy (shudf) by its
        analytic inverse transform, the orbital phase from the inverse of the
        radial angle-radius relation of the action-angle quadrature, and each
        orbit replicated by the ratio of the epicycle frequency at its guiding
        radius to its radial frequency"""
        if not los is None:
            return self.sampleLOS(
                los,
                deg=losdeg,
                n=n,
                maxd=maxd,
                nsigma=nsigma,
                targetSurfmass=targetSurfmass,
                targetSigma2=targetSigma2,
            )
        if not rrange is None:
            rrange = [
                conversion.parse_length(rrange[0], ro=self._ro),
                conversion.parse_length(rrange[1], ro=self._ro),
            ]
        EL_only = not returnROrbit and not returnOrbit
        target = int(n * nphi)
        chunks, total, need = [], 0, int(n)
        while total < target:  # draw again when the weighting leaves too few
            chunk = self._sample_chunk(need, nphi, rrange, returnOrbit, EL_only)
            chunks.append(chunk)
            total += int(chunk.shape[0])
            need = max(1, int(n - total / nphi))
        out = numpy.concatenate(chunks, axis=0)[:target]
        if EL_only:
            return [list(el) for el in out]
        kw = (
            {"ro": self._ro, "vo": self._vo}
            if use_physical and self._roSet and self._voSet
            else {}
        )
        return [Orbit(vxvv=row, **kw) for row in out]

    def _sample_chunk(self, n, nphi, rrange, want_phi, EL_only):
        """n draws of (E, Lz), or the weighted [R, vR, vT(, phi)] points of
        their orbits"""
        xg, F = self._sample_x_table()
        u = numpy.random.uniform(size=(4, n))
        x = linear_inverse_cdf_sample(xg, F, u[0])
        E, L = self._sample_EL(x, u[1])
        if EL_only:
            return numpy.stack([E, L], axis=1)
        R, vR, vT, Or = self._sample_phase(E, L, x, u[2])
        # a draw with |L| above the circular orbit's at E is no orbit (the
        # rare far tail of the Lz transform): dropped
        valid = 2.0 * (E - self._psp(x, use_physical=False)) - L**2.0 / x**2.0 >= 0.0
        idx = self._sample_multiplicity(x, R, Or, nphi, u[3], rrange, valid)
        cols = [R[idx], vR[idx], vT[idx]]
        if want_phi:
            cols.append(2.0 * numpy.pi * numpy.random.uniform(size=idx.shape[0]))
        return numpy.stack(cols, axis=1)

    def _sample_x_table(self):
        """(x grid, CDF of x Sigma(x) c_Sigma(x)): the guiding-centre radius of
        a circular orbit's energy (dehnendf) or angular momentum (shudf)"""
        xmax = self._SAMPLE_XMAX * self._surfaceSigmaProfile._params[0]
        xg = numpy.linspace(0.0, 1.0, self._SAMPLE_NX) * xmax
        logp = self._surfaceSigmaProfile.surfacemass(xg, log=True)
        if self._correct:
            logp = logp + self._corr.correct(xg, log=True)[0]
        F = trapezoid_cdf(xg * numpy.exp(logp), xg, 0)
        return xg, ensure_strictly_increasing(F)

    def _sample_phase(self, E, L, x, u):
        """(R, vR, vT, omega_R) of the orbits (E, L) at the uniform phase u of
        their radial oscillation, in the DF's power-law potential: the turning
        points by bracketed root-finding of the radial kinetic energy rad(r) =
        2 [E - Phi(r)] - L^2 / r^2 (then anchored to vanish exactly at both),
        the radial period and the angle-radius table from Gauss-Legendre
        panels (r = rperi + s^2 from the pericentre, r = rap - s^2 from the
        apocentre, the turning points' square roots absorbed), the radius at
        the angle 2 pi u by inverting the table, vR from rad with the angle's
        sign. x is the circular radius of E (dehnendf) or of L (shudf), a point
        on the orbit."""
        K = self._SAMPLE_NPHASE
        beta = self._beta

        def _b(p, r):  # the per-orbit parameters against r's trailing axes
            return numpy.reshape(p, p.shape + (1,) * (r.ndim - 1))

        def rad(r, k=slice(None)):  # k: the orbits of r's rows
            Phi = numpy.log(r) if beta == 0.0 else r ** (2.0 * beta) / (2.0 * beta)
            return 2.0 * (_b(E[k], r) - Phi) - _b(L[k], r) ** 2.0 / r**2.0

        # brackets: halve from x down to the centrifugal barrier, double up to
        # the potential's wall (the draws are bound)
        rlo = _iterate_bracket(
            lambda r: numpy.where(rad(r) > 0.0, r / 2.0, r), x / 2.0, 80
        )
        rhi = _iterate_bracket(
            lambda r: numpy.where(rad(r) > 0.0, r * 2.0, r), 2.0 * x, 80
        )
        rperi = _bisect_root(rad, rlo, x, 1e-14)
        rap = _bisect_root(rad, x, rhi, 1e-14)
        dp, da = rad(rperi), rad(rap)
        span = rap - rperi
        span_s = numpy.where(span > 0.0, span, 1.0)

        def rad_a(r, k=slice(None)):  # anchored: zero at the turning points
            return rad(r, k) - (
                _b(dp[k], r) * (_b(rap[k], r) - r)
                + _b(da[k], r) * (r - _b(rperi[k], r))
            ) / _b(span_s[k], r)

        # the panels meet at the turning points' geometric mean
        Rmean = numpy.where(
            rperi > 0.0,
            numpy.exp(
                (numpy.log(numpy.where(rperi > 0.0, rperi, 1.0)) + numpy.log(rap)) / 2.0
            ),
            rap / 2.0,
        )
        sin_ = _sqrt_pos(Rmean - rperi)
        sout = _sqrt_pos(rap - Rmean)
        T = 2.0 * (
            _sample_panel(lambda s: rperi[:, None] + s**2.0, sin_, rad_a)
            + _sample_panel(lambda s: rap[:, None] - s**2.0, sout, rad_a)
        )
        # a circular draw (no libration): the epicycle frequency
        Or = numpy.where(
            T > 0.0, 2.0 * numpy.pi / numpy.where(T > 0.0, T, 1.0), _kappa(x, beta)
        )
        # the half orbit: outgoing (vR > 0) from the pericentre for u > 1/2,
        # ingoing from the apocentre otherwise, mirrored onto the same table
        out = u > 0.5
        up = numpy.where(out, 2.0 * u - 1.0, 1.0 - 2.0 * u)
        # the angle-radius table in the panels' variable: the inner panel from
        # the pericentre up to Rmean, the outer one from the apocentre down to
        # it, in chunks of orbits of bounded memory
        fin = numpy.arange(K) / K  # 0 .. (K-1)/K
        fout = 1.0 - numpy.arange(K + 1) / K  # 1 .. 0
        qgrid = numpy.arange(2 * K + 1) * 1.0
        chunk = max(1, self._SAMPLE_CHUNK // ((2 * K + 1) * _SAMPLE_GL_X.shape[0]))
        r = []
        for i in range(0, x.shape[0], chunk):
            k = slice(i, min(i + chunk, x.shape[0]))
            lin = sin_[k, None] * fin[None, :]  # (N, K) panel limits
            lout = sout[k, None] * fout[None, :]  # (N, K+1)
            th_in = Or[k, None] * _sample_panel(
                lambda s: rperi[k, None, None] + s**2.0, lin, lambda r: rad_a(r, k)
            )
            th_out = numpy.pi - Or[k, None] * _sample_panel(
                lambda s: rap[k, None, None] - s**2.0, lout, lambda r: rad_a(r, k)
            )
            theta = numpy.concatenate([th_in, th_out], axis=1) / numpy.pi
            rr = numpy.concatenate(
                [rperi[k, None] + lin**2.0, rap[k, None] - lout**2.0], axis=1
            )
            # a circular draw's table is degenerate: keep every row finite and
            # increasing
            theta = numpy.where(
                numpy.isfinite(theta), theta, qgrid[None, :] / (2.0 * K)
            )
            rr = numpy.where(numpy.isfinite(rr), rr, 1.0)
            theta = self._sample_rows_increasing(theta)
            q = batched_inverse_cdf_sample(qgrid, theta, up[k])
            r.append(self._sample_lerp_rows(rr, numpy.arange(q.shape[0]), q)[0])
        r = numpy.concatenate(r)
        vr = numpy.where(out, 1.0, -1.0) * _sqrt_pos(rad_a(r))
        return r, vr, L / r, Or

    def _sample_multiplicity(self, x, R, Or, nphi, u, rrange, valid):
        """The index of every returned point: each orbit replicated
        kappa(x)/omega_R nphi times on average (the integer part, plus one
        with the fractional probability), none outside rrange or invalid.

        The DF's measure is f(E, L) T_R dE dL; the draws of x and L (or E)
        carry x Sigma(x) dx times the DF's exponential, and dE (or dL) along
        the circular orbits is x kappa^2 / 2 (or x kappa^2 / 2 Omega) dx, so
        the weight is T_R kappa^2 / Omega, i.e. kappa(x) / omega_R for a
        power-law rotation curve (kappa / Omega constant)."""
        ratio = _kappa(x, self._beta) / Or * nphi
        mult = numpy.ceil(ratio) - 1.0
        counts = (mult + (u < ratio - mult)).astype(numpy.int64)
        counts = numpy.where(valid, counts, 0)
        if not rrange is None:
            counts = numpy.where((R >= rrange[0]) & (R <= rrange[1]), counts, 0)
        return numpy.repeat(numpy.arange(R.shape[0]), counts)

    def _estimatemeanvR(self, R, phi=0.0, log=False):
        """
        Quickly estimate the mean radial velocity at a given radius R.

        Parameters
        ----------
        R : float
            Radius at which to evaluate (/ro).
        phi : float, optional
            Azimuth angle (not used).
        log : bool, optional
            If True, return the logarithm of the target Sigma_R^2(R).

        Returns
        -------
        float
            The target Sigma_R^2(R).

        Notes
        -----
        - 2010-03-28 - Written - Bovy (NYU)

        """
        return 0.0

    def _estimatemeanvT(self, R, phi=0.0, log=False):
        """
        Quickly estimate the mean tangential velocity at a given radius.

        Parameters
        ----------
        R : float
            Radius at which to evaluate (/ro).
        phi : float, optional
            Azimuth angle (not used).
        log : bool, optional
            If True, return the logarithm of the estimate.

        Returns
        -------
        float
            The estimated mean tangential velocity.

        Notes
        -----
        - 2010-03-28 - Written - Bovy (NYU)

        """
        return R**self._beta - self.asymmetricdrift(R, use_physical=False)

    def _estimateSigmaR2(self, R, phi=0.0, log=False):
        """
        Quickly estimate SigmaR2.

        Parameters
        ----------
        R : float
            Radius at which to evaluate (/ro).
        phi : float, optional
            Azimuth (not used).
        log : bool, optional
            If True, return the log (default: False).

        Returns
        -------
        float
            Target Sigma_R^2(R).

        Notes
        -----
        - 2010-03-28 - Written - Bovy (NYU)
        """
        return self.targetSigma2(R, log=log, use_physical=False)

    def _estimateSigmaT2(self, R, phi=0.0, log=False):
        """
        Quickly estimate SigmaT2.

        Parameters
        ----------
        R : float
            Radius at which to evaluate (/ro).
        phi : float, optional
            Azimuth (not used).
        log : bool, optional
            If True, return the log (default: False).

        Returns
        -------
        float
            Target Sigma_R^2(R).

        Notes
        -----
        - 2010-03-28 - Written - Bovy (NYU)

        """
        if log:
            return self.targetSigma2(R, log=log, use_physical=False) - 2.0 * numpylog(
                self._gamma
            )
        else:
            return self.targetSigma2(R, log=log, use_physical=False) / self._gamma**2.0


class dehnendf(diskdf):
    """Dehnen's 'new' df"""

    def __init__(
        self,
        surfaceSigma=expSurfaceSigmaProfile,
        profileParams=(1.0 / 3.0, 1.0, 0.2),
        correct=False,
        beta=0.0,
        **kwargs,
    ):
        """
        Initialize a Dehnen 'new' DF.

        Parameters
        ----------
        surfaceSigma : instance or class name of the target surface density and sigma_R profile, optional
            Default: both exponential.
        profileParams : tuple, optional
            Parameters of the surface and sigma_R profile: (xD,xS,Sro) where:
                * xD - disk surface mass scalelength (can be Quantity)
                * xS - disk velocity dispersion scalelength (can be Quantity)
                * Sro - disk velocity dispersion at Ro (can be Quantity)
            Directly given to the 'surfaceSigmaProfile class, so could be anything that class takes.
        beta : float, optional
            Power-law index of the rotation curve.
        correct : bool, optional
            If True, correct the DF.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).
        **kwargs: dict, optional
            DFcorrection kwargs (except for those already specified).

        Notes
        -----
        - 2010-03-10 - Written - Bovy (NYU)

        """
        return diskdf.__init__(
            self,
            surfaceSigma=surfaceSigma,
            profileParams=profileParams,
            correct=correct,
            dftype="dehnen",
            beta=beta,
            **kwargs,
        )

    def eval(self, E, L, logSigmaR=0.0, logsigmaR2=0.0):
        """
        Evaluate the distribution function.

        Parameters
        ----------
        E : float or Quantity
            Energy.
        L : float or Quantity
            Angular momentum.
        logSigmaR : float, optional
            Logarithm of the radial velocity dispersion.
        logsigmaR2 : float, optional
            Logarithm of the square of the radial velocity dispersion.

        Returns
        -------
        float
            DF(E,L)

        Notes
        -----
        - 2010-03-10 - Written - Bovy (NYU).
        - 2010-03-28 - Moved to dehnenDF - Bovy (NYU).
        """
        if _PROFILE:  # pragma: no cover
            import time

            start = time.time()
        E = conversion.parse_energy(E, vo=self._vo)
        L = conversion.parse_angmom(L, ro=self._ro, vo=self._vo)
        # Calculate Re,LE, OmegaE
        if self._beta == 0.0:
            xE = numpy.exp(E - 0.5)
            logOLLE = numpylog(L / xE - 1.0)
            bound = True
        else:  # non-flat rotation curve
            # a falling rotation curve has unbound energies (E >= 0, no
            # circular radius): the DF vanishes there
            base = 2.0 * E / (1.0 + 1.0 / self._beta)
            bound = base > 0.0
            xE = numpy.where(bound, base, 1.0)[()] ** (1.0 / 2.0 / self._beta)
            logOLLE = self._beta * numpylog(xE) + numpylog(L / xE - xE**self._beta)
        if _PROFILE:  # pragma: no cover
            one_time = time.time() - start
            start = time.time()
        if self._correct:
            correction = self._corr.correct(xE, log=True)
        else:
            correction = numpy.zeros(2)
        if _PROFILE:  # pragma: no cover
            corr_time = time.time() - start
            start = time.time()
        SRE2 = self.targetSigma2(xE, log=True, use_physical=False) + correction[1]
        if _PROFILE:  # pragma: no cover
            targSigma_time = time.time() - start
            start = time.time()
            out = (
                self._gamma
                * numpy.exp(
                    logsigmaR2
                    - SRE2
                    + self.targetSurfacemass(xE, log=True, use_physical=False)
                    - logSigmaR
                    + numpy.exp(logOLLE - SRE2)
                    + correction[0]
                )
                / 2.0
                / numpy.pi
            )
            out_time = time.time() - start
            tot_time = one_time + corr_time + targSigma_time + out_time
            print(
                one_time / tot_time,
                corr_time / tot_time,
                targSigma_time / tot_time,
                out_time / tot_time,
                tot_time,
            )
            return out
        else:
            return numpy.where(
                bound,
                self._gamma
                * numpy.exp(
                    logsigmaR2
                    - SRE2
                    + self.targetSurfacemass(xE, log=True, use_physical=False)
                    - logSigmaR
                    + numpy.exp(logOLLE - SRE2)
                    + correction[0]
                )
                / 2.0
                / numpy.pi,
                0.0,
            )[()]

    def sample(
        self,
        n=1,
        rrange=None,
        returnROrbit=True,
        returnOrbit=False,
        nphi=1.0,
        los=None,
        losdeg=True,
        nsigma=None,
        targetSurfmass=True,
        targetSigma2=True,
        maxd=None,
        **kwargs,
    ):
        """
        Sample n*nphi points from this DF.

        Parameters
        ----------
        n : int, optional
            Number of desired samples (specifying this rather than calling
            this routine n times is more efficient). Default is 1.
        rrange : list or tuple, optional
            If you only want samples in this rrange, set this keyword
            (only works when asking for an (RZ)Orbit). Default is None.
        returnROrbit : bool, optional
            If True, return a planarROrbit instance: [R,vR,vT] (default).
            Default is True.
        returnOrbit : bool, optional
            If True, return a planarOrbit instance (including phi).
            Default is False.
        nphi : float, optional
            Number of azimuths to sample for each E,L. Default is 1.0.
        los : float or Quantity, optional
            If set, sample along this line of sight (deg) (assumes that the Sun is located at R=1,phi=0).
            Default is None.
        losdeg : bool, optional
            If False, los is in radians (default=True). Default is True.
        nsigma : int, optional
            Number of sigma to rejection-sample on. Default is None.
        targetSurfmass : bool, optional
            If True, use target surface mass profile. Default is True.
        targetSigma2 : bool, optional
            If True, use target sigma2 profile. Default is True.
        maxd : float or Quantity, optional
            Maximum distance to consider (for the rejection sampling). Default is None.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        out : list
            n*nphi list of [[E,Lz],...] or list of planar(R)Orbits.
            CAUTION: lists of EL need to be post-processed to account for the
            \\kappa/\\omega_R discrepancy; EL not returned in physical units.

        Notes
        -----
        - 2010-07-10 - Started  - Bovy (NYU)
        """
        return self._sample_draws(
            n,
            rrange,
            returnROrbit,
            returnOrbit,
            nphi,
            los,
            losdeg,
            nsigma,
            maxd,
            targetSurfmass,
            targetSigma2,
            kwargs.get("use_physical", True),
        )

    def _eval_array(self, E, L, logSigmaR=0.0, logsigmaR2=0.0):
        """eval at arrays of E and L (the samplers' velocity meshes): the
        scimath logarithms' real parts, exp(log(X) - SRE2) = X exp(-SRE2)"""
        if self._beta == 0.0:
            xE = numpy.exp(E - 0.5)
            olfac, bound = L / xE - 1.0, E == E  # Omega_E (L - L_E) numerator
        else:
            # a falling rotation curve has unbound energies (E >= 0, no
            # circular radius): the DF vanishes there
            base = 2.0 * E / (1.0 + 1.0 / self._beta)
            bound = base > 0.0
            xE = numpy.where(bound, base, 1.0) ** (1.0 / 2.0 / self._beta)
            olfac = xE**self._beta * (L / xE - xE**self._beta)
        correction = (
            self._corr.correct(xE, log=True) if self._correct else numpy.zeros(2)
        )
        SRE2 = self._surfaceSigmaProfile.sigma2(xE, log=True) + correction[1]
        value = (
            self._gamma
            * numpy.exp(
                logsigmaR2
                - SRE2
                + self._surfaceSigmaProfile.surfacemass(xE, log=True)
                - logSigmaR
                + olfac * numpy.exp(-SRE2)
                + correction[0]
            )
            / 2.0
            / numpy.pi
        )
        return numpy.where(bound, value, 0.0)

    def _sample_EL(self, xE, u):
        """(E, Lz) at the guiding-centre radii xE: E the circular energy, Lz
        exponential below the circular angular momentum (the DF's L
        dependence), u uniform"""
        if self._beta == 0.0:
            E = numpy.log(xE) + 0.5
        else:
            E = 0.5 * xE ** (2.0 * self._beta) * (1.0 + 1.0 / self._beta)
        LCE = xE ** (self._beta + 1.0)
        OR = xE ** (self._beta - 1.0)
        Lz = self._surfaceSigmaProfile.sigma2(xE) * numpy.log(u) / OR
        if self._correct:
            Lz = Lz * self._corr.correct(xE, log=False)[1]
        return E, Lz + LCE

    def _dlnfdR(self, R, vR, vT):
        # Calculate a bunch of stuff that we need
        if self._beta == 0.0:
            E = vR**2.0 / 2.0 + vT**2.0 / 2.0 + numpylog(R)
            xE = numpy.exp(E - 0.5)
            OE = xE**-1.0
            LCE = xE
            dRedR = xE / R
        else:  # non-flat rotation curve
            E = (
                vR**2.0 / 2.0
                + vT**2.0 / 2.0
                + 1.0 / 2.0 / self._beta * R ** (2.0 * self._beta)
            )
            xE = (2.0 * E / (1.0 + 1.0 / self._beta)) ** (1.0 / 2.0 / self._beta)
            OE = xE ** (self._beta - 1.0)
            LCE = xE ** (self._beta + 1.0)
            dRedR = xE / 2.0 / self._beta / E * R ** (2.0 * self._beta - 1.0)
        return (
            self._dlnfdRe(R, vR, vT, E=E, xE=xE, OE=OE, LCE=LCE) * dRedR
            + self._dlnfdl(R, vR, vT, E=E, xE=xE, OE=OE) * vT
        )

    def _dlnfdvR(self, R, vR, vT):
        # Calculate a bunch of stuff that we need
        if self._beta == 0.0:
            E = vR**2.0 / 2.0 + vT**2.0 / 2.0 + numpylog(R)
            xE = numpy.exp(E - 0.5)
            OE = xE**-1.0
            LCE = xE
            dRedvR = xE * vR
        else:  # non-flat rotation curve
            E = (
                vR**2.0 / 2.0
                + vT**2.0 / 2.0
                + 1.0 / 2.0 / self._beta * R ** (2.0 * self._beta)
            )
            xE = (2.0 * E / (1.0 + 1.0 / self._beta)) ** (1.0 / 2.0 / self._beta)
            OE = xE ** (self._beta - 1.0)
            LCE = xE ** (self._beta + 1.0)
            dRedvR = xE / 2.0 / self._beta / E * vR
        return self._dlnfdRe(R, vR, vT, E=E, xE=xE, OE=OE, LCE=LCE) * dRedvR

    def _dlnfdvT(self, R, vR, vT):
        # Calculate a bunch of stuff that we need
        if self._beta == 0.0:
            E = vR**2.0 / 2.0 + vT**2.0 / 2.0 + numpylog(R)
            xE = numpy.exp(E - 0.5)
            OE = xE**-1.0
            LCE = xE
            dRedvT = xE * vT
        else:  # non-flat rotation curve
            E = (
                vR**2.0 / 2.0
                + vT**2.0 / 2.0
                + 1.0 / 2.0 / self._beta * R ** (2.0 * self._beta)
            )
            xE = (2.0 * E / (1.0 + 1.0 / self._beta)) ** (1.0 / 2.0 / self._beta)
            OE = xE ** (self._beta - 1.0)
            LCE = xE ** (self._beta + 1.0)
            dRedvT = xE / 2.0 / self._beta / E * vT
        return (
            self._dlnfdRe(R, vR, vT, E=E, xE=xE, OE=OE, LCE=LCE) * dRedvT
            + self._dlnfdl(R, vR, vT, E=E, xE=xE, OE=OE) * R
        )

    def _dlnfdRe(self, R, vR, vT, E=None, xE=None, OE=None, LCE=None):
        """d ln f(x,v) / d R_e"""
        # Calculate a bunch of stuff that we need
        if E is None or xE is None or OE is None or LCE is None:
            if self._beta == 0.0:
                E = vR**2.0 / 2.0 + vT**2.0 / 2.0 + numpylog(R)
                xE = numpy.exp(E - 0.5)
                OE = xE**-1.0
                LCE = xE
            else:  # non-flat rotation curve
                E = (
                    vR**2.0 / 2.0
                    + vT**2.0 / 2.0
                    + 1.0 / 2.0 / self._beta * R ** (2.0 * self._beta)
                )
                xE = (2.0 * E / (1.0 + 1.0 / self._beta)) ** (1.0 / 2.0 / self._beta)
                OE = xE ** (self._beta - 1.0)
                LCE = xE ** (self._beta + 1.0)
        L = R * vT
        sigma2xE = self._surfaceSigmaProfile.sigma2(xE, log=False)
        return (
            self._surfaceSigmaProfile.surfacemassDerivative(xE, log=True)
            - (1.0 + OE * (L - LCE) / sigma2xE)
            * self._surfaceSigmaProfile.sigma2Derivative(xE, log=True)
            + (L - LCE) / sigma2xE * (self._beta - 1.0) * xE ** (self._beta - 2.0)
            - OE * (self._beta + 1.0) / sigma2xE * xE**self._beta
        )

    def _dlnfdl(self, R, vR, vT, E=None, xE=None, OE=None):
        # Calculate a bunch of stuff that we need
        if E is None or xE is None or OE is None:
            if self._beta == 0.0:
                E = vR**2.0 / 2.0 + vT**2.0 / 2.0 + numpylog(R)
                xE = numpy.exp(E - 0.5)
                OE = xE**-1.0
            else:  # non-flat rotation curve
                E = (
                    vR**2.0 / 2.0
                    + vT**2.0 / 2.0
                    + 1.0 / 2.0 / self._beta * R ** (2.0 * self._beta)
                )
                xE = (2.0 * E / (1.0 + 1.0 / self._beta)) ** (1.0 / 2.0 / self._beta)
                OE = xE ** (self._beta - 1.0)
        sigma2xE = self._surfaceSigmaProfile.sigma2(xE, log=False)
        return OE / sigma2xE


class shudf(diskdf):
    """Shu's df (1969)"""

    _SAMPLE_COROTATING = True

    def __init__(
        self,
        surfaceSigma=expSurfaceSigmaProfile,
        profileParams=(1.0 / 3.0, 1.0, 0.2),
        correct=False,
        beta=0.0,
        **kwargs,
    ):
        """
        Initialize a Shu DF.

        Parameters
        ----------
        surfaceSigma : instance or class name of the target surface density and sigma_R profile, optional
            Default: both exponential.
        profileParams : tuple, optional
            Parameters of the surface and sigma_R profile: (xD,xS,Sro) where
                * xD - disk surface mass scalelength (can be Quantity)
                * xS - disk velocity dispersion scalelength (can be Quantity)
                * Sro - disk velocity dispersion at Ro (can be Quantity)
            Directly given to the 'surfaceSigmaProfile class, so could be anything that class takes.
        beta : float, optional
            Power-law index of the rotation curve.
        correct : bool, optional
            If True, correct the DF.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).
        **kwargs: dict, optional
            DFcorrection kwargs (except for those already specified).

        Notes
        -----
        - 2010-05-09 - Written - Bovy (NYU)

        """
        return diskdf.__init__(
            self,
            surfaceSigma=surfaceSigma,
            profileParams=profileParams,
            correct=correct,
            dftype="shu",
            beta=beta,
            **kwargs,
        )

    def eval(self, E, L, logSigmaR=0.0, logsigmaR2=0.0):
        """
        Evaluate the distribution function.

        Parameters
        ----------
        E : float
            Energy (/vo^2).
        L : float
            Angular momentum (/ro/vo).
        logSigmaR : float, optional
            Logarithm of the radial velocity dispersion squared.
        logsigmaR2 : float, optional
            Logarithm of the radial velocity dispersion squared.

        Returns
        -------
        float
            DF(E,L).

        Notes
        -----
        - 2010-05-09 - Written - Bovy (NYU)
        """
        E = conversion.parse_energy(E, vo=self._vo)
        L = conversion.parse_angmom(L, ro=self._ro, vo=self._vo)
        # We must remove counter-rotating mass (L <= 0)
        corotating = L > 0.0
        L = numpy.where(corotating, L, 1.0)[()]
        # Calculate RL,LL, OmegaL
        if self._beta == 0.0:
            xL = L
            logECLE = numpylog(-numpylog(xL) - 0.5 + E)
        else:  # non-flat rotation curve
            xL = L ** (1.0 / (self._beta + 1.0))
            logECLE = numpylog(
                -0.5 * (1.0 / self._beta + 1.0) * xL ** (2.0 * self._beta) + E
            )
        if self._correct:
            correction = self._corr.correct(xL, log=True)
        else:
            correction = numpy.zeros(2)
        SRE2 = self.targetSigma2(xL, log=True, use_physical=False) + correction[1]
        return numpy.where(
            corotating,
            self._gamma
            * numpy.exp(
                logsigmaR2
                - SRE2
                + self.targetSurfacemass(xL, log=True, use_physical=False)
                - logSigmaR
                - numpy.exp(logECLE - SRE2)
                + correction[0]
            )
            / 2.0
            / numpy.pi,
            0.0,
        )[()]

    def sample(
        self,
        n=1,
        rrange=None,
        returnROrbit=True,
        returnOrbit=False,
        nphi=1.0,
        los=None,
        losdeg=True,
        nsigma=None,
        maxd=None,
        targetSurfmass=True,
        targetSigma2=True,
        **kwargs,
    ):
        """
        Sample n*nphi points from this DF.

        Parameters
        ----------
        n : int, optional
            Number of desired samples (specifying this rather than calling
            this routine n times is more efficient). Default is 1.
        rrange : list or tuple, optional
            If you only want samples in this rrange, set this keyword
            (only works when asking for an (RZ)Orbit). Default is None.
        returnROrbit : bool, optional
            If True, return a planarROrbit instance: [R,vR,vT] (default).
            Default is True.
        returnOrbit : bool, optional
            If True, return a planarOrbit instance (including phi).
            Default is False.
        nphi : float, optional
            Number of azimuths to sample for each E,L. Default is 1.0.
        los : float or Quantity, optional
            If set, sample along this line of sight (deg) (assumes that the Sun is located at R=1,phi=0).
            Default is None.
        losdeg : bool, optional
            If False, los is in radians (default=True). Default is True.
        nsigma : int, optional
            Number of sigma to rejection-sample on. Default is None.
        targetSurfmass : bool, optional
            If True, use target surface mass profile. Default is True.
        targetSigma2 : bool, optional
            If True, use target sigma2 profile. Default is True.
        maxd : float or Quantity, optional
            Maximum distance to consider (for the rejection sampling). Default is None.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        out : list
            n*nphi list of [[E,Lz],...] or list of planar(R)Orbits.
            CAUTION: lists of EL need to be post-processed to account for the
            \\kappa/\\omega_R discrepancy; EL not returned in physical units.

        Notes
        -----
        - 2010-07-10 - Started  - Bovy (NYU)
        """
        return self._sample_draws(
            n,
            rrange,
            returnROrbit,
            returnOrbit,
            nphi,
            los,
            losdeg,
            nsigma,
            maxd,
            targetSurfmass,
            targetSigma2,
            kwargs.get("use_physical", True),
        )

    def _eval_array(self, E, L, logSigmaR=0.0, logsigmaR2=0.0):
        """eval at arrays of E and L (the samplers' velocity meshes): the
        scimath logarithms' real parts, exp(log(X) - SRE2) = X exp(-SRE2), and
        no mass at L <= 0"""
        Lsafe = numpy.where(L > 0.0, L, 1.0)
        if self._beta == 0.0:
            xL = Lsafe
            eclfac = E - 0.5 - numpy.log(Lsafe)  # E - E_c(L)
        else:
            xL = Lsafe ** (1.0 / (self._beta + 1.0))
            eclfac = E - 0.5 * (1.0 / self._beta + 1.0) * xL ** (2.0 * self._beta)
        correction = (
            self._corr.correct(xL, log=True) if self._correct else numpy.zeros(2)
        )
        SRE2 = self._surfaceSigmaProfile.sigma2(xL, log=True) + correction[1]
        value = (
            self._gamma
            * numpy.exp(
                logsigmaR2
                - SRE2
                + self._surfaceSigmaProfile.surfacemass(xL, log=True)
                - logSigmaR
                - eclfac * numpy.exp(-SRE2)
                + correction[0]
            )
            / 2.0
            / numpy.pi
        )
        return numpy.where(L <= 0.0, 0.0, value)

    def _sample_EL(self, xL, u):
        """(E, Lz) at the guiding-centre radii xL: Lz the circular angular
        momentum, E exponential above the circular energy (the DF's E
        dependence), u uniform"""
        Lz = xL ** (self._beta + 1.0)
        if self._beta == 0.0:
            ECL = numpy.log(xL) + 0.5
        else:
            ECL = 0.5 * (1.0 / self._beta + 1.0) * xL ** (2.0 * self._beta)
        E = -self._surfaceSigmaProfile.sigma2(xL) * numpy.log(u)
        if self._correct:
            E = E * self._corr.correct(xL, log=False)[1]
        return E + ECL, Lz

    def _dlnfdR(self, R, vR, vT):
        # Calculate a bunch of stuff that we need
        E, L = vRvTRToEL(vR, vT, R, self._beta, self._dftype)
        if self._beta == 0.0:
            xL = L
            dRldR = vT
            ECL = numpylog(xL) + 0.5
            dECLEdR = 0.0
        else:  # non-flat rotation curve
            xL = L ** (1.0 / (self._beta + 1.0))
            dRldR = L ** (1.0 / (self._beta + 1.0)) / R / (self._beta + 1.0)
            ECL = 0.5 * (1.0 / self._beta + 1.0) * xL ** (2.0 * self._beta)
            dECLdRl = (1.0 + self._beta) * xL ** (2.0 * self._beta - 1)
            dEdR = R ** (2.0 * self._beta - 1.0)
            dECLEdR = dECLdRl * dRldR - dEdR
        sigma2xL = self._surfaceSigmaProfile.sigma2(xL, log=False)
        return (
            self._surfaceSigmaProfile.surfacemassDerivative(xL, log=True)
            - (1.0 + (ECL - E) / sigma2xL)
            * self._surfaceSigmaProfile.sigma2Derivative(xL, log=True)
        ) * dRldR + dECLEdR / sigma2xL

    def _dlnfdvR(self, R, vR, vT):
        # Calculate a bunch of stuff that we need
        E, L = vRvTRToEL(vR, vT, R, self._beta, self._dftype)
        if self._beta == 0.0:
            xL = L
        else:  # non-flat rotation curve
            xL = L ** (1.0 / (self._beta + 1.0))
        sigma2xL = self._surfaceSigmaProfile.sigma2(xL, log=False)
        return -vR / sigma2xL

    def _dlnfdvT(self, R, vR, vT):
        # Calculate a bunch of stuff that we need
        E, L = vRvTRToEL(vR, vT, R, self._beta, self._dftype)
        if self._beta == 0.0:
            xL = L
            dRldvT = R
            ECL = numpylog(xL) + 0.5
            dECLEdvT = 1.0 / vT - vT
        else:  # non-flat rotation curve
            xL = L ** (1.0 / (self._beta + 1.0))
            dRldvT = L ** (1.0 / (self._beta + 1.0)) / vT / (self._beta + 1.0)
            ECL = 0.5 * (1.0 / self._beta + 1.0) * xL ** (2.0 * self._beta)
            dECLdRl = (1.0 + self._beta) * xL ** (2.0 * self._beta - 1)
            dEdvT = vT
            dECLEdvT = dECLdRl * dRldvT - dEdvT
        sigma2xL = self._surfaceSigmaProfile.sigma2(xL, log=False)
        return (
            self._surfaceSigmaProfile.surfacemassDerivative(xL, log=True)
            - (1.0 + (ECL - E) / sigma2xL)
            * self._surfaceSigmaProfile.sigma2Derivative(xL, log=True)
        ) * dRldvT + dECLEdvT / sigma2xL


class schwarzschilddf(shudf):
    """Schwarzschild's df"""

    def __init__(
        self,
        surfaceSigma=expSurfaceSigmaProfile,
        profileParams=(1.0 / 3.0, 1.0, 0.2),
        correct=False,
        beta=0.0,
        **kwargs,
    ):
        """
        Initialize a Schwarzschild DF.

        Parameters
        ----------
        surfaceSigma : instance or class name of the target surface density and sigma_R profile, optional
            (default: both exponential)
        profileParams : tuple, optional
            Parameters of the surface and sigma_R profile: (xD,xS,Sro) where
                * xD - disk surface mass scalelength (can be Quantity)
                * xS - disk velocity dispersion scalelength (can be Quantity)
                * Sro - disk velocity dispersion at Ro (can be Quantity)
            Directly given to the 'surfaceSigmaProfile class, so could be anything that class takes
        beta : float, optional
            Power-law index of the rotation curve
        correct : bool, optional
            If True, correct the DF
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).
        **kwargs : dict, optional
            DFcorrection kwargs (except for those already specified)

        Notes
        -----
        - 2017-09-17 - Written - Bovy (UofT)

        """
        # Schwarzschild == Shu w/ energy computed in epicycle approx.
        # so all functions are the same as in Shu, only thing different is
        # how E is computed
        return diskdf.__init__(
            self,
            surfaceSigma=surfaceSigma,
            profileParams=profileParams,
            correct=correct,
            dftype="schwarzschild",
            beta=beta,
            **kwargs,
        )


def _surfaceIntegrand(vR, vT, R, df, logSigmaR, logsigmaR2, sigmaR1, gamma):
    """Internal function that is the integrand for the surface mass integration"""
    E, L = _vRpvTpRToEL(vR, vT, R, df._beta, sigmaR1, gamma, df._dftype)
    return df.eval(E, L, logSigmaR, logsigmaR2) * 2.0 * numpy.pi / df._gamma  # correct


def _sigma2surfaceIntegrand(vR, vT, R, df, logSigmaR, logsigmaR2, sigmaR1, gamma):
    """Internal function that is the integrand for the sigma-squared times
    surface mass integration"""
    E, L = _vRpvTpRToEL(vR, vT, R, df._beta, sigmaR1, gamma, df._dftype)
    return (
        vR**2.0 * df.eval(E, L, logSigmaR, logsigmaR2) * 2.0 * numpy.pi / df._gamma
    )  # correct


def _vmomentsurfaceIntegrand(
    vR, vT, R, df, logSigmaR, logsigmaR2, sigmaR1, gamma, n, m
):
    """Internal function that is the integrand for the velocity moment times
    surface mass integration"""
    E, L = _vRpvTpRToEL(vR, vT, R, df._beta, sigmaR1, gamma, df._dftype)
    return (
        vR**n
        * vT**m
        * df.eval(E, L, logSigmaR, logsigmaR2)
        * 2.0
        * numpy.pi
        / df._gamma
    )  # correct


def _vmomentderivsurfaceIntegrand(
    vR, vT, R, df, logSigmaR, logsigmaR2, sigmaR1, gamma, n, m, deriv
):
    """Internal function that is the integrand for the derivative of velocity
    moment times surface mass integration"""
    E, L = _vRpvTpRToEL(vR, vT, R, df._beta, sigmaR1, gamma, df._dftype)
    if deriv.lower() == "r":
        return (
            vR**n
            * vT**m
            * df.eval(E, L, logSigmaR, logsigmaR2)
            * 2.0
            * numpy.pi
            / df._gamma
            * df._dlnfdR(R, vR * sigmaR1, vT * sigmaR1 / gamma)
        )  # correct
    else:
        return 0.0


def _vRpvTpRToEL(vR, vT, R, beta, sigmaR1, gamma, dftype="dehnen"):
    """Internal function that calculates E and L given velocities normalized by the velocity dispersion"""
    vR *= sigmaR1
    vT *= sigmaR1 / gamma
    return vRvTRToEL(vR, vT, R, beta, dftype)


def _oned_intFunc(x, twodfunc, gfun, hfun, tol, args):
    """Internal function for bovy_dblquad"""
    thisargs = copy.deepcopy(args)
    thisargs.insert(0, x)
    return quadpack.romberg(twodfunc, gfun(x), hfun(x), args=thisargs, tol=tol)


def bovy_dblquad(func, a, b, gfun, hfun, args=(), tol=1.48e-08):
    """
    Compute a double integral using Romberg integration for the one-dimensional integrals and a specified tolerance.

    Parameters
    ----------
    func : callable
        Function of two variables to integrate.
    a : float
        Lower limit of integration in the outer integral.
    b : float
        Upper limit of integration in the outer integral.
    gfun : callable
        Function of one variable that returns the lower limit of integration in the inner integral for a given value of the outer variable.
    hfun : callable
        Function of one variable that returns the upper limit of integration in the inner integral for a given value of the outer variable.
    args : tuple, optional
        Extra arguments to pass to the integrand function.
    tol : float, optional
        Desired absolute tolerance.

    Returns
    -------
    float
        The value of the double integral.

    Notes
    -----
    - 2010-03-11 - Written - Bovy (NYU)
    """
    return quadpack.romberg(
        _oned_intFunc, a, b, args=(func, gfun, hfun, tol, args), tol=tol
    )


class DFcorrection:
    """Class that contains the corrections necessary to reach
    exponential profiles"""

    def __init__(self, **kwargs):
        """
        Initialize the corrections: set them, load them, or calculate and save them.

        Parameters
        ----------
        corrections : numpy.ndarray, optional
            If set, these are the corrections and they should be used as such.
        npoints : int, optional
            Number of points from 0 to Rmax.
        rmax : float, optional
            Correct up to this radius (/ro) (default: 5).
        savedir : str, optional
            Save the corrections in this directory.
        surfaceSigmaProfile : object
            Target surfacemass and sigma_R^2 instance.
        beta : float, optional
            Power-law index of the rotation curve (when calculating).
        dftype : class, optional
            Classname of the DF.
        niter : int, optional
            Number of iterations to perform to calculate the corrections.
        interp_k : str, optional
            'k' keyword to give to InterpolatedUnivariateSpline.

        Notes
        -----
        - 2010-03-10 - Written - Bovy (NYU)

        """
        if not "surfaceSigmaProfile" in kwargs:
            raise DFcorrectionError("surfaceSigmaProfile not given")
        else:
            self._surfaceSigmaProfile = kwargs["surfaceSigmaProfile"]
        self._rmax = kwargs.get("rmax", 5.0)
        self._niter = kwargs.get("niter", 20)
        if not "npoints" in kwargs:
            if "corrections" in kwargs:
                self._npoints = kwargs["corrections"].shape[0]
            else:  # pragma: no cover
                self._npoints = 151  # would take too long to cover
        else:
            self._npoints = kwargs["npoints"]
        self._dftype = kwargs.get("dftype", dehnendf)
        self._beta = kwargs.get("beta", 0.0)
        self._rs = numpy.linspace(_RMIN, self._rmax, self._npoints)
        self._interp_k = kwargs.get("interp_k", _INTERPDEGREE)
        if "corrections" in kwargs:
            self._corrections = kwargs["corrections"]
            if not len(self._corrections) == self._npoints:
                raise DFcorrectionError(
                    "Number of corrections has to be equal to the number of points npoints"
                )
        else:
            self._savedir = kwargs.get("savedir", _CORRECTIONSDIR)
            self._savefilename = self._createSavefilename(self._niter)
            if os.path.exists(self._savefilename):
                savefile = open(self._savefilename, "rb")
                self._corrections = numpy.array(load_pickle(savefile))
                savefile.close()
            else:  # Calculate the corrections
                self._corrections = self._calc_corrections()
        # Interpolation; smoothly go to zero
        interpRs = numpy.append(self._rs, 2.0 * self._rmax)
        self._surfaceInterpolate = interpolate.InterpolatedUnivariateSpline(
            interpRs,
            numpylog(numpy.append(self._corrections[:, 0], 1.0)),
            k=self._interp_k,
        )
        self._sigma2Interpolate = interpolate.InterpolatedUnivariateSpline(
            interpRs,
            numpylog(numpy.append(self._corrections[:, 1], 1.0)),
            k=self._interp_k,
        )
        # Interpolation for R < _RMIN
        surfaceInterpolateSmallR = interpolate.UnivariateSpline(
            interpRs[0 : _INTERPDEGREE + 2],
            numpylog(self._corrections[0 : _INTERPDEGREE + 2, 0]),
            k=_INTERPDEGREE,
        )
        self._surfaceDerivSmallR = surfaceInterpolateSmallR.derivatives(interpRs[0])[1]
        sigma2InterpolateSmallR = interpolate.UnivariateSpline(
            interpRs[0 : _INTERPDEGREE + 2],
            numpylog(self._corrections[0 : _INTERPDEGREE + 2, 1]),
            k=_INTERPDEGREE,
        )
        self._sigma2DerivSmallR = sigma2InterpolateSmallR.derivatives(interpRs[0])[1]
        return None

    def _createSavefilename(self, niter):
        # Form surfaceSigmaProfile string
        sspFormat = self._surfaceSigmaProfile.formatStringParams()
        sspString = ""
        for format in sspFormat:
            sspString += format + "_"
        return os.path.join(
            self._savedir,
            "dfcorrection_"
            + self._dftype.__name__
            + "_"
            + self._surfaceSigmaProfile.__class__.__name__
            + "_"
            + sspString % self._surfaceSigmaProfile.outputParams()
            + "%6.4f_%i_%6.4f_%i.sav" % (self._beta, self._npoints, self._rmax, niter),
        )

    def correct(self, R, log=False):
        """
        Calculate the correction in Sigma and sigma2 at R.

        Parameters
        ----------
        R : float
            Galactocentric radius (/ro).
        log : bool, optional
            If True, return the log of the correction.

        Returns
        -------
        tuple
            (Sigma correction, sigma2 correction).

        Notes
        -----
        - 2010-03-10 - Written - Bovy (NYU)
        """
        if isinstance(R, numpy.ndarray):
            out = numpy.empty((2, len(R)))
            # R < _RMIN
            rmin_indx = R < _RMIN
            if numpy.sum(rmin_indx) > 0:
                out[0, rmin_indx] = numpylog(
                    self._corrections[0, 0]
                ) + self._surfaceDerivSmallR * (R[rmin_indx] - _RMIN)
                out[1, rmin_indx] = numpylog(
                    self._corrections[0, 1]
                ) + self._sigma2DerivSmallR * (R[rmin_indx] - _RMIN)
            # R > 2rmax
            rmax_indx = R > (2.0 * self._rmax)
            if numpy.sum(rmax_indx) > 0:
                out[:, rmax_indx] = 0.0
            #'normal' R
            r_indx = (R >= _RMIN) * (R <= (2.0 * self._rmax))
            if numpy.sum(r_indx) > 0:
                out[0, r_indx] = self._surfaceInterpolate(R[r_indx])
                out[1, r_indx] = self._sigma2Interpolate(R[r_indx])
            if log:
                return out
            else:
                return numpy.exp(out)
        if R < _RMIN:
            out = numpy.array(
                [
                    numpylog(self._corrections[0, 0])
                    + self._surfaceDerivSmallR * (R - _RMIN),
                    numpylog(self._corrections[0, 1])
                    + self._sigma2DerivSmallR * (R - _RMIN),
                ]
            )
        elif R > (2.0 * self._rmax):
            out = numpy.array([0.0, 0.0])
        else:
            if _SCIPY_VERSION >= _SCIPY_VERSION_BREAK:
                out = numpy.array(
                    [self._surfaceInterpolate(R), self._sigma2Interpolate(R)]
                )
            else:  # pragma: no cover
                out = numpy.array(
                    [self._surfaceInterpolate(R)[0], self._sigma2Interpolate(R)[0]]
                )
        if log:
            return out
        else:
            return numpy.exp(out)

    def derivLogcorrect(self, R):
        """
        Calculate the derivative of the log of the correction in Sigma and sigma2 at R.

        Parameters
        ----------
        R : float
            Galactocentric radius(/ro)

        Returns
        -------
        numpy.ndarray
            [d log(Sigma correction)/dR, d log(sigma2 correction)/dR]

        Notes
        -----
        - 2010-03-10 - Written - Bovy (NYU)
        """
        if R < _RMIN:
            out = numpy.array([self._surfaceDerivSmallR, self._sigma2DerivSmallR])
        elif R > (2.0 * self._rmax):
            out = numpy.array([0.0, 0.0])
        else:
            if _SCIPY_VERSION >= _SCIPY_VERSION_BREAK:
                out = numpy.array(
                    [
                        self._surfaceInterpolate(R, nu=1),
                        self._sigma2Interpolate(R, nu=1),
                    ]
                )
            else:  # pragma: no cover
                out = numpy.array(
                    [
                        self._surfaceInterpolate(R, nu=1)[0],
                        self._sigma2Interpolate(R, nu=1)[0],
                    ]
                )
        return out

    def _calc_corrections(self):
        """Internal function that calculates the corrections"""
        searchIter = self._niter - 1
        while searchIter > 0:
            trySavefilename = self._createSavefilename(searchIter)
            if os.path.exists(trySavefilename):
                trySavefile = open(trySavefilename, "rb")
                corrections = numpy.array(load_pickle(trySavefile))
                trySavefile.close()
                break
            else:
                searchIter -= 1
        if searchIter == 0:
            corrections = numpy.ones((self._npoints, 2))
        # R = _RMIN stops updating once its update grows: its moments depend on
        # how far a velocity plateau is integrated, and the iteration diverges
        update0, last0 = True, numpy.inf
        # The outermost radii whose update exceeds a factor of two stop and take the
        # correction of the last radius inside them: eccentric orbits from the hot
        # center set their moments, so that iterating their own diverges (shudf)
        nupdate = self._npoints
        while (
            searchIter > 0
            and nupdate > 1
            and numpy.array_equal(corrections[nupdate - 1], corrections[nupdate - 2])
        ):
            nupdate -= 1  # (stopped in the saved iteration)
        for ii in range(searchIter, self._niter):
            if ii == 0:
                currentDF = self._dftype(
                    surfaceSigma=self._surfaceSigmaProfile, beta=self._beta
                )
            else:
                currentDF = self._dftype(
                    surfaceSigma=self._surfaceSigmaProfile,
                    beta=self._beta,
                    corrections=corrections,
                    npoints=self._npoints,
                    rmax=self._rmax,
                    savedir=self._savedir,
                    interp_k=self._interp_k,
                )
            newcorrections = numpy.ones((self._npoints, 2))
            for jj in range(0 if update0 else 1, nupdate):
                thisSurface = currentDF.surfacemass(self._rs[jj], use_physical=False)
                newcorrections[jj, 0] = (
                    currentDF.targetSurfacemass(self._rs[jj], use_physical=False)
                    / thisSurface
                )
                newcorrections[jj, 1] = (
                    currentDF.targetSigma2(self._rs[jj], use_physical=False)
                    * thisSurface
                    / currentDF.sigma2surfacemass(self._rs[jj], use_physical=False)
                )
                # print(jj, newcorrections[jj,:])
            amp = numpy.amax(numpy.fabs(numpy.log(newcorrections)), axis=1)
            if update0:
                update0, last0 = amp[0] <= last0, amp[0]
                if not update0:
                    newcorrections[0] = 1.0
            while nupdate > 1 and not amp[nupdate - 1] <= numpy.log(2.0):
                nupdate -= 1
            corrections *= newcorrections
            corrections[nupdate:] = corrections[nupdate - 1]
        # Save
        picklethis = []
        for arr in list(corrections):
            picklethis.append([float(a) for a in arr])
        save_pickles(
            self._savefilename, picklethis
        )  # We pickle a list for platform-independence)
        return corrections


class DFcorrectionError(Exception):
    def __init__(self, value):
        self.value = value

    def __str__(self):
        return repr(self.value)


def vRvTRToEL(vR, vT, R, beta, dftype="dehnen"):
    """
    Calculate the energy and angular momentum.

    Parameters
    ----------
    vR : float
        Radial velocity.
    vT : float
        Rotational velocity.
    R : float
        Galactocentric radius.
    beta : float
        Parameter that determines the shape of the rotation curve.
    dftype : str, optional
        Type of disk distribution function. Default is "dehnen".

    Returns
    -------
    tuple
        Energy and angular momentum.

    Notes
    -----
    - 2010-03-10 - Written - Bovy (NYU)

    """
    if dftype == "schwarzschild":
        # Compute E in the epicycle approximation
        gamma = numpy.sqrt(2.0 / (1.0 + beta))
        L = R * vT
        if beta == 0.0:
            xL = L
        else:  # non-flat rotation curve
            xL = L ** (1.0 / (beta + 1.0))
        return (
            0.5 * vR**2.0
            + 0.5 * gamma**2.0 * (vT - R**beta) ** 2.0
            + xL ** (2.0 * beta) / 2.0
            + axipotential(xL, beta=beta),
            L,
        )
    else:
        return (axipotential(R, beta) + 0.5 * vR**2.0 + 0.5 * vT**2.0, vT * R)


def axipotential(R, beta=0.0):
    """
    Return the axisymmetric potential at R/Ro.

    Parameters
    ----------
    R : float
        Galactocentric radius.
    beta : float, optional
        Rotation curve power-law.

    Returns
    -------
    float
        Pot(R)/vo**2.

    Notes
    -----
    - 2010-03-01 - Written - Bovy (NYU)

    """
    if beta == 0.0:
        if numpy.any(R == 0.0):
            out = numpy.empty(R.shape)
            out[R == 0.0] = numpylog(_RMIN)
            out[R != 0.0] = numpylog(R[R != 0.0])
            return out
        else:
            return numpylog(R)
    else:  # non-flat rotation curve
        return R ** (2.0 * beta) / 2.0 / beta


def _kappa(R, beta):
    """Internal function to give kappa(r)"""
    return numpy.sqrt(2.0 * (1.0 + beta)) * R ** (beta - 1)


# the 50-point Gauss-Legendre rule on [0, 1] of the samplers' orbit panels
_SAMPLE_GL_X, _SAMPLE_GL_W = numpy.polynomial.legendre.leggauss(50)
_SAMPLE_GL_X = 0.5 * (_SAMPLE_GL_X + 1.0)
_SAMPLE_GL_W = 0.5 * _SAMPLE_GL_W


def _sample_panel(rofs, lim, rad):
    """int_0^lim 2 s / sqrt(rad(r(s))) ds on the [0, 1] Gauss-Legendre panel
    (s = lim * sigma folds the per-orbit limit into the integrand; lim == 0
    gives 0); ``rofs`` maps s to r"""
    s = lim[..., None] * _SAMPLE_GL_X
    rd = rad(rofs(s))
    rd = numpy.where(rd > 0.0, rd, 1.0)
    return numpy.sum(
        _SAMPLE_GL_W * (2.0 * s / numpy.sqrt(rd) * lim[..., None]), axis=-1
    )


def _sqrt_pos(x):  # sqrt(max(x, 0)); NaN stays NaN
    return numpy.sqrt(numpy.where(x <= 0.0, 0.0, x))


def _iterate_bracket(step, x0, n):
    """x = step(x) n times (stopping early at a fixed point, which every later
    step would keep)"""
    for _ in range(n):
        x1 = step(x0)
        if numpy.all(x1 == x0):
            return x1
        x0 = x1
    return x0


def _bisect_root(f, a, b, xtol, maxiter=100):
    """Vectorized bisection root of f on the brackets [a, b] (f(a) and f(b) of
    opposite sign): the halvings that shrink the widest bracket below xtol"""
    width = float(numpy.max(numpy.abs(b - a)))
    nstep = (
        max(1, min(int(math.ceil(math.log2(width / xtol))) + 1, maxiter))
        if width > 0.0
        else maxiter
    )
    lo, hi = a * 1.0, b * 1.0
    slo = numpy.sign(f(lo))
    for _ in range(nstep):
        mid = 0.5 * (lo + hi)
        same = numpy.sign(f(mid)) == slo
        lo, hi = numpy.where(same, mid, lo), numpy.where(same, hi, mid)
    return 0.5 * (lo + hi)


def _dlToRphi(d, l):
    """Convert d and l to R and phi, l is in radians"""
    if isinstance(d, numpy.ndarray) and d.ndim > 0:  # the samplers' arrays
        R2 = 1.0 + d**2.0 - 2.0 * d * numpy.cos(l)
        at0 = R2 == 0.0
        R = numpy.where(at0, 0.0001, numpy.sqrt(numpy.where(at0, 1.0, R2)))
        d = numpy.where(at0, d + 0.0001, d)
        theta = numpy.arcsin(d / R * numpy.sin(l))
        far = (1.0 / numpy.cos(l) < d) & (numpy.cos(l) > 0.0)
        return (R, numpy.where(far, numpy.pi - theta, theta))
    R = numpy.sqrt(1.0 + d**2.0 - 2.0 * d * numpy.cos(l))
    if R == 0.0:
        R += 0.0001
        d += 0.0001
    if 1.0 / numpy.cos(l) < d and numpy.cos(l) > 0.0:
        theta = numpy.pi - numpy.arcsin(d / R * numpy.sin(l))
    else:
        theta = numpy.arcsin(d / R * numpy.sin(l))
    return (R, theta)


def _marginalizeVperpIntegrandSinAlphaLarge(
    vR, df, R, sinalpha, cotalpha, vlos, vcirc, sigma
):
    return df(
        *vRvTRToEL(
            vR * sigma,
            cotalpha * vR * sigma + vlos / sinalpha + vcirc,
            R,
            df._beta,
            df._dftype,
        )
    )


def _marginalizeVperpIntegrandSinAlphaSmall(
    vT, df, R, cosalpha, tanalpha, vlos, vcirc, sigma
):
    return df(
        *vRvTRToEL(
            tanalpha * vT * sigma - vlos / cosalpha,
            vT * sigma + vcirc,
            R,
            df._beta,
            df._dftype,
        )
    )

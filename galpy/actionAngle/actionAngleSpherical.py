###############################################################################
#   actionAngle: a Python module to calculate  actions, angles, and frequencies
#
#      class: actionAngleSpherical
#
#      methods:
#             __call__: returns (jr,lz,jz)
#             actionsFreqs: returns (jr,lz,jz,Or,Op,Oz)
#             actionsFreqsAngles: returns (jr,lz,jz,Or,Op,Oz,ar,ap,az)
#
###############################################################################
import copy
import warnings
from collections import namedtuple

import numpy
from scipy import integrate, optimize

from ..backend import (
    as_numpy,
    branch_where,
    device_of,
    get_namespace,
    is_backend_array,
    promote_scalars,
    to_host,
)
from ..backend._coerce import fill_where
from ..backend._namespaces import (
    eager_memo_applies,
    has_concrete_truth_value,
    like,
    stop_gradient,
    with_derivative_of,
)
from ..backend.quadrature import turning_point_integral
from ..potential import _dim, epifreq, rl, vcirc
from ..potential.planarPotential import (
    _evaluateplanarPotentials,
    _evaluateplanarRforces,
)
from ..potential.Potential import (
    PotentialError,
    _check_potential_list_and_deprecate,
)
from ..util import quadpack
from .actionAngle import _BACKEND_GL_ORDER, UnboundError, actionAngle

_EPS = 10.0**-15.0
# within this fraction of the radial range (or this of the sine of an angle) of a
# turning point, the derivatives are taken in terms of the velocity
_TURNING_POINT_EDGE = 10.0**-3.0
# and this one when only the values are needed
_TURNING_POINT_EDGE_VALUES = 10.0**-8.0
# an orbit is not close to circular, and never reaches the circular-orbit
# machinery, when its radial velocity or its tangential velocity's excess over
# the local circular speed exceeds this fraction of that speed (an epicycle of
# relative half-width w / r_c has |v_r| / v_c <= 2 w / r_c and
# |v_t / v_c(r) - 1| ~ w / r_c)
_NEARCIRC = 0.05
# an orbit is small, and has its radial problem solved relative to the point
# itself, when its energy above the effective potential's minimum (harmonic
# estimate from the point's radial velocity and effective force) is below this
# fraction of the effective potential there: the plain energy difference then
# has few digits left, and the force is smooth across the whole orbit
_SMALL = 10.0**-4.0
# the turning points are solved for to this relative tolerance
_XTOL = 10.0**-14.0
# below this harmonic half-width relative to the circular radius, an orbit is
# an epicycle: its action and frequencies are the epicycle's, accurate to
# (w / r_c)^2, its angles and turning points too, accurate to w / r_c. Above
# it the general path's quadratures, relative to the circular orbit, are more
# accurate for a potential whose force is evaluated to round-off; for one
# whose force loses digits (the Burkert and NFW forces at radii well inside
# their scale) the quadratures' accuracy is that round-off, amplified next to
# the turning points as the libration shrinks
_EPICYCLE = 10.0**-5.0
# the order of the relative problem's Gaussian quadratures is capped, so that
# their nodes stay clear of the round-off zone next to the turning points (a
# force that loses digits keeps successive orders from agreeing, and the
# innermost node of a high order lands in that zone); the integrands, with
# the turning points' square roots substituted away, converge well before
_RELATIVE_MAXITER = 20


def _relative_xtol(lo):
    """An absolute bisection xtol of _XTOL times the smallest bracket end; under
    a trace (no concrete value) a tiny one, i.e. the full bisection schedule"""
    try:
        return _XTOL * float(numpy.min(as_numpy(lo)))
    except Exception:  # traced
        return 10.0**-300.0


class _RelativeEffectivePotential:
    """The effective potential Phi(r) + L^2 / (2 r^2) of the angular momentum
    L relative to its value at a reference radius r_0 (the circular orbit of
    an orbit close to circular, the point itself of a small orbit), free of
    the cancellation between two energies of the order of the potential's
    that limits the general path there: within a window around r_0 the
    potential's difference is a Gauss-Legendre quadrature of the radial
    force from r_0 (a smooth integrand, exact to round-off), and the
    centrifugal term's difference is in closed form; outside the window the
    direct difference is accurate. Stands in for the planar potential in the
    radial equation and in the quadratures of the general path, with the
    energy above Phi_eff(r_0) in place of the energy. Once the turning
    points have been found, the radicand is anchored to vanish exactly at
    them by subtracting the linear interpolant of its residuals there (a
    correction at round-off), so that the quadratures next to a turning
    point see the radicand's leading behaviour rather than a residual whose
    sign is random."""

    _x, _w = numpy.polynomial.legendre.leggauss(6)

    def __init__(self, pot, force, r0, L, window, maxiter=None):
        # pot: the planar potential; force: the radial force at an array of
        # radii in the plane; window: |r - r_0| within which the force is
        # integrated; maxiter: a cap on the order of the problem's Gaussian
        # quadratures, for the near-circular problem, whose integrands
        # converge at low order (a small orbit far from circular needs the
        # full order: its azimuthal integrand is peaked at the pericentre)
        self._pot, self._force, self._r0, self._L2 = pot, force, r0, L**2.0
        self._window, self._maxiter = window, maxiter
        self._Phi0 = _evaluateplanarPotentials(pot, r0)
        self._anchor = None

    def anchor(self, E, rperi, rap):
        """Anchor the radicand 2 [E - Phi_eff] to vanish exactly at the
        turning points found"""
        self._anchor = None
        # the centre is not a turning point: a radial orbit's pericentre
        self._anchor = (
            rperi,
            rap,
            E - self(rperi) if rperi > 0.0 else 0.0,
            E - self(rap),
        )

    def __call__(self, r):
        scalar = numpy.ndim(r) == 0
        r = numpy.atleast_1d(numpy.asarray(r, dtype="float"))
        d = r - self._r0
        dPhi = numpy.empty_like(d)
        near = numpy.fabs(d) < self._window
        if numpy.any(near):
            dn = d[near]
            sn = self._r0 + dn[:, None] * (self._x[None, :] + 1.0) / 2.0
            F = self._force(sn.ravel()).reshape(sn.shape)
            dPhi[near] = -0.5 * dn * (F @ self._w)
        if not numpy.all(near):
            dPhi[~near] = _evaluateplanarPotentials(self._pot, r[~near]) - self._Phi0
        out = dPhi
        if self._L2 > 0.0:
            out = out - self._L2 * d * (r + self._r0) / (2.0 * r**2.0 * self._r0**2.0)
        if self._anchor is not None:
            rperi, rap, dp, da = self._anchor
            out = out + (dp * (rap - r) + da * (r - rperi)) / (rap - rperi)
        return out[0] if scalar else out


# the circular orbit an orbit close to circular is an epicycle around: its
# radius, the epicycle and circular frequencies, the energy above it, the
# harmonic half-width, and the effective potential relative to it
_Epicycle = namedtuple("_Epicycle", ["rc", "kappa", "Omc", "dE", "w", "relpot"])


def _quadrature(pot, func, a, b, args=(), **kwargs):
    """The fixed-tolerance Gaussian quadrature of the general path; for the
    near-circular relative problem with its order capped and the cap's
    warning silenced (the accuracy is then the potential's own round-off)"""
    if isinstance(pot, _RelativeEffectivePotential) and pot._maxiter is not None:
        kwargs = {"maxiter": pot._maxiter, **kwargs}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", quadpack.AccuracyWarning)
            return quadpack.quadrature(func, a, b, args=args, **kwargs)
    return quadpack.quadrature(func, a, b, args=args, **kwargs)


def _is_epicycle(epi, threshold=None):
    threshold = _EPICYCLE if threshold is None else threshold
    return epi is not None and epi.w < threshold * epi.rc


class actionAngleSpherical(actionAngle):
    """Action-angle formalism for spherical potentials"""

    def __init__(self, *args, **kwargs):
        """
        Initialize an actionAngleSpherical object.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…)
            A spherical potential.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).
        _gamma : float, optional
            Replace Lz by Lz+gamma Jz in effective potential when using this class as part of actionAngleAdiabatic (internal use).

        Notes
        -----
        - 2013-12-28 - Written - Bovy (IAS)
        """
        actionAngle.__init__(self, ro=kwargs.get("ro", None), vo=kwargs.get("vo", None))
        if not "pot" in kwargs:  # pragma: no cover
            raise OSError("Must specify pot= for actionAngleSpherical")
        self._pot = _check_potential_list_and_deprecate(kwargs["pot"])
        # Also store a 'planar' (2D) version of the potential, only potential
        # used in this class
        if _dim(self._pot) == 2:
            self._2dpot = self._pot
        else:
            self._2dpot = self._pot.toPlanar()
        # The following for if we ever implement this code in C
        self._c = False
        ext_loaded = False
        if ext_loaded and (("c" in kwargs and kwargs["c"]) or not "c" in kwargs):
            self._c = True  # pragma: no cover
        else:
            self._c = False
        # gamma for when we use this as part of the adiabatic approx.
        self._gamma = kwargs.get("_gamma", 0.0)
        # Check the units
        self._check_consistent_units()
        return None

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
        fixed_quad: bool, optional
            if True, use n=10 fixed_quad integration
        **kwargs: dict, optional
            scipy.integrate.quadrature or .fixed_quad keywords

        Returns
        -------
        tuple
            (jr,lz,jz)

        Notes
        -----
        - 2013-12-28 - Written - Bovy (IAS)
        """
        fixed_quad = kwargs.pop("fixed_quad", False)
        extra_Jz = kwargs.pop("_Jz", None)
        if len(args) == 5:  # R,vR.vT, z, vz
            R, vR, vT, z, vz = args
        elif len(args) == 6:  # R,vR.vT, z, vz, phi
            R, vR, vT, z, vz, phi = args
        else:
            self._parse_eval_args(*args)
            R = self._eval_R
            vR = self._eval_vR
            vT = self._eval_vT
            z = self._eval_z
            vz = self._eval_vz
        if isinstance(R, float):
            R = numpy.array([R])
            vR = numpy.array([to_host(vR)])
            vT = numpy.array([to_host(vT)])
            z = numpy.array([to_host(z)])
            vz = numpy.array([to_host(vz)])
        xp = get_namespace(R, vR, vT, z, vz)
        if self._c:  # pragma: no cover
            pass
        elif xp is not numpy:
            # Backend (jax/torch) path: vectorised + differentiable. Resolved from
            # the active namespace (honours a forced backend), so the existing
            # suite runs the backend for real even with numpy inputs -- promote
            # them here -- rather than falling through to the numpy/scipy core.
            R, vR, vT, z, vz = promote_scalars(xp, R, vR, vT, z, vz)
            r, vr, vt, E, L, Lz, L2 = self._setup_backend(R, vR, vT, z, vz, extra_Jz)
            rperi, rap, rad, epi, unbound = self._problem_backend(r, vr, E, L)
            _, isepi, _, kappa, _, dE, _ = epi
            Jr = xp.where(isepi, dE / kappa, self._calc_jr_backend(rperi, rap, rad))
            return (fill_where(xp, unbound, Jr, numpy.nan), Lz, L - xp.abs(Lz))
        else:
            r = numpy.sqrt(R**2.0 + z**2.0)
            vr = (R * vR + z * vz) / r
            Lz = R * vT
            Lx = -z * vT
            Ly = z * vR - R * vz
            L2 = Lx * Lx + Ly * Ly + Lz * Lz
            E = (
                _evaluateplanarPotentials(self._2dpot, r)
                + vR**2.0 / 2.0
                + vT**2.0 / 2.0
                + vz**2.0 / 2.0
            )
            L = numpy.sqrt(L2)
            vt = L / r
            if self._gamma != 0.0 and not extra_Jz is None:
                L += self._gamma * extra_Jz
                E += L**2.0 / 2.0 / r**2.0 - vt**2.0 / 2.0
            # Actions
            Jphi = Lz
            Jz = L - numpy.fabs(Lz)
            # Jr requires some more work
            Jr = []
            for ii in range(len(r)):
                epi, Eu, potu, w = self._problem(r[ii], vr[ii], E[ii], L[ii])
                if _is_epicycle(epi):
                    Jr.append(epi.dE / epi.kappa)
                    continue
                rperi, rap = self._calc_rperi_rap(
                    r[ii], vr[ii], Eu, L[ii], w=w, pot=potu
                )
                Jr.append(
                    self._calc_jr(rperi, rap, Eu, L[ii], fixed_quad, pot=potu, **kwargs)
                )
            return (numpy.array(Jr), Jphi, Jz)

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
        fixed_quad: bool, optional
            if True, use n=10 fixed_quad integration
        **kwargs: dict, optional
            scipy.integrate.quadrature or .fixed_quad keywords

        Returns
        -------
        tuple
            (jr,lz,jz,Omegar,Omegaphi,Omegaz)

        Notes
        -----
        - 2013-12-28 - Written - Bovy (IAS)
        """
        fixed_quad = kwargs.pop("fixed_quad", False)
        extra_Jz = kwargs.pop("_Jz", None)
        if len(args) == 5:  # R,vR.vT, z, vz
            R, vR, vT, z, vz = args
        elif len(args) == 6:  # R,vR.vT, z, vz, phi
            R, vR, vT, z, vz, phi = args
        else:
            self._parse_eval_args(*args)
            R = self._eval_R
            vR = self._eval_vR
            vT = self._eval_vT
            z = self._eval_z
            vz = self._eval_vz
        if isinstance(R, float):
            R = numpy.array([R])
            vR = numpy.array([to_host(vR)])
            vT = numpy.array([to_host(vT)])
            z = numpy.array([to_host(z)])
            vz = numpy.array([to_host(vz)])
        xp = get_namespace(R, vR, vT, z, vz)
        if self._c:  # pragma: no cover
            pass
        elif xp is not numpy:
            # Backend path (see _evaluate): runs under a forced backend even for
            # numpy inputs (promote first), exercising the backend for real.
            R, vR, vT, z, vz = promote_scalars(xp, R, vR, vT, z, vz)
            return self._actionsFreqs_backend(R, vR, vT, z, vz, extra_Jz)
        else:
            r = numpy.sqrt(R**2.0 + z**2.0)
            vr = (R * vR + z * vz) / r
            Lz = R * vT
            Lx = -z * vT
            Ly = z * vR - R * vz
            L2 = Lx * Lx + Ly * Ly + Lz * Lz
            E = (
                _evaluateplanarPotentials(self._2dpot, r)
                + vR**2.0 / 2.0
                + vT**2.0 / 2.0
                + vz**2.0 / 2.0
            )
            L = numpy.sqrt(L2)
            vt = L / r
            if self._gamma != 0.0 and not extra_Jz is None:
                L += self._gamma * extra_Jz
                E += L**2.0 / 2.0 / r**2.0 - vt**2.0 / 2.0
            # Actions
            Jphi = Lz
            Jz = L - numpy.fabs(Lz)
            # Jr requires some more work
            Jr = []
            Or = []
            Op = []
            for ii in range(len(r)):
                epi, Eu, potu, w = self._problem(r[ii], vr[ii], E[ii], L[ii])
                if _is_epicycle(epi):
                    Jr.append(epi.dE / epi.kappa)
                    Or.append(epi.kappa)
                    Op.append(epi.Omc)
                    continue
                rperi, rap = self._calc_rperi_rap(
                    r[ii], vr[ii], Eu, L[ii], w=w, pot=potu
                )
                Jr.append(
                    self._calc_jr(rperi, rap, Eu, L[ii], fixed_quad, pot=potu, **kwargs)
                )
                # Radial period
                Rmean = (
                    numpy.exp((numpy.log(rperi) + numpy.log(rap)) / 2.0)
                    if rperi > 0.0
                    else rap / 2.0
                )
                Or.append(
                    self._calc_or(
                        Rmean, rperi, rap, Eu, L[ii], fixed_quad, pot=potu, **kwargs
                    )
                )
                Op.append(
                    self._calc_op(
                        Or[-1],
                        Rmean,
                        rperi,
                        rap,
                        Eu,
                        L[ii],
                        fixed_quad,
                        pot=potu,
                        **kwargs,
                    )
                )
            Op = numpy.array(Op)
            Oz = copy.copy(Op)
            Op[vT < 0.0] *= -1.0
            return (numpy.array(Jr), Jphi, Jz, numpy.array(Or), Op, Oz)

    def _actionsFreqsAngles(self, *args, **kwargs):
        """
        Evaluate the actions, frequencies, and angles (jr,lz,jz,Omegar,Omegaphi,Omegaz,ar,aphi,az).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz[,phi]:
                1) floats: phase-space value for single object (phi is optional) (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        fixed_quad: bool, optional
            if True, use n=10 fixed_quad integration
        **kwargs: dict, optional
            scipy.integrate.quadrature or .fixed_quad keywords

        Returns
        -------
        tuple
            (jr,lz,jz,Omegar,Omegaphi,Omegaz,ar,aphi,az)

        Notes
        -----
        - 2013-12-29 - Written - Bovy (IAS)
        """
        fixed_quad = kwargs.pop("fixed_quad", False)
        extra_Jz = kwargs.pop("_Jz", None)
        if len(args) == 5:  # R,vR.vT, z, vz pragma: no cover
            raise OSError("You need to provide phi when calculating angles")
        elif len(args) == 6:  # R,vR.vT, z, vz, phi
            R, vR, vT, z, vz, phi = args
        else:
            self._parse_eval_args(*args)
            R = self._eval_R
            vR = self._eval_vR
            vT = self._eval_vT
            z = self._eval_z
            vz = self._eval_vz
            phi = self._eval_phi
        if isinstance(R, float):
            R = numpy.array([R])
            vR = numpy.array([to_host(vR)])
            vT = numpy.array([to_host(vT)])
            z = numpy.array([to_host(z)])
            vz = numpy.array([to_host(vz)])
            phi = numpy.array([to_host(phi)])
        xp = get_namespace(R, vR, vT, z, vz, phi)
        if self._c:  # pragma: no cover
            pass
        elif xp is not numpy:
            # Backend path (see _evaluate): runs under a forced backend even for
            # numpy inputs (promote first), exercising the backend for real.
            R, vR, vT, z, vz, phi = promote_scalars(xp, R, vR, vT, z, vz, phi)
            return self._actionsFreqsAngles_backend(R, vR, vT, z, vz, phi, extra_Jz)
        else:
            r = numpy.sqrt(R**2.0 + z**2.0)
            vr = (R * vR + z * vz) / r
            vtheta = (z * vR - R * vz) / r
            Lz = R * vT
            Lx = -z * vT
            Ly = z * vR - R * vz
            L2 = Lx * Lx + Ly * Ly + Lz * Lz
            E = (
                _evaluateplanarPotentials(self._2dpot, r)
                + vR**2.0 / 2.0
                + vT**2.0 / 2.0
                + vz**2.0 / 2.0
            )
            L = numpy.sqrt(L2)
            vt = L / r
            if self._gamma != 0.0 and not extra_Jz is None:
                L += self._gamma * extra_Jz
                E += L**2.0 / 2.0 / r**2.0 - vt**2.0 / 2.0
            # Actions
            Jphi = Lz
            Jz = L - numpy.fabs(Lz)
            # Jr requires some more work
            Jr = []
            Or = []
            Op = []
            ar = []
            az = []
            # Calculate the longitude of the ascending node
            asc = self._calc_long_asc(z, R, vtheta, phi, Lz, L)
            for ii in range(len(r)):
                epi, Eu, potu, w = self._problem(r[ii], vr[ii], E[ii], L[ii])
                if _is_epicycle(epi):
                    # an epicycle: r = r_c - w cos(theta_r), v_r = w kappa
                    # sin(theta_r), and the azimuth runs ahead of its angle
                    # by (2 Omega_c / kappa)(w / r_c) sin(theta_r)
                    Jr.append(epi.dE / epi.kappa)
                    Or.append(epi.kappa)
                    Op.append(epi.Omc)
                    ar.append(numpy.arctan2(vr[ii] / epi.kappa, epi.rc - r[ii]))
                    az.append(
                        self._calc_psi(z[ii], r[ii], L[ii], Lz[ii], vtheta[ii], phi[ii])
                        - 2.0 * epi.Omc / epi.kappa * epi.w / epi.rc * numpy.sin(ar[-1])
                    )
                    continue
                rperi, rap = self._calc_rperi_rap(
                    r[ii], vr[ii], Eu, L[ii], w=w, pot=potu
                )
                Jr.append(
                    self._calc_jr(rperi, rap, Eu, L[ii], fixed_quad, pot=potu, **kwargs)
                )
                # Radial period
                Rmean = (
                    numpy.exp((numpy.log(rperi) + numpy.log(rap)) / 2.0)
                    if rperi > 0
                    else rap / 2.0
                )
                Or.append(
                    self._calc_or(
                        Rmean, rperi, rap, Eu, L[ii], fixed_quad, pot=potu, **kwargs
                    )
                )
                Op.append(
                    self._calc_op(
                        Or[-1],
                        Rmean,
                        rperi,
                        rap,
                        Eu,
                        L[ii],
                        fixed_quad,
                        pot=potu,
                        **kwargs,
                    )
                )
                # Angles
                ar.append(
                    self._calc_angler(
                        Or[-1],
                        r[ii],
                        Rmean,
                        rperi,
                        rap,
                        Eu,
                        L[ii],
                        vr[ii],
                        fixed_quad,
                        pot=potu,
                        **kwargs,
                    )
                )
                az.append(
                    self._calc_anglez(
                        Or[-1],
                        Op[-1],
                        ar[-1],
                        z[ii],
                        r[ii],
                        Rmean,
                        rperi,
                        rap,
                        Eu,
                        L[ii],
                        Lz[ii],
                        vr[ii],
                        vtheta[ii],
                        phi[ii],
                        fixed_quad,
                        pot=potu,
                        **kwargs,
                    )
                )
            Op = numpy.array(Op)
            Oz = copy.copy(Op)
            Op[vT < 0.0] *= -1.0
            ap = copy.copy(asc)
            ar = numpy.array(ar)
            az = numpy.array(az)
            ap[vT < 0.0] -= az[vT < 0.0]
            ap[vT >= 0.0] += az[vT >= 0.0]
            ar = ar % (2.0 * numpy.pi)
            ap = ap % (2.0 * numpy.pi)
            az = az % (2.0 * numpy.pi)
            return (numpy.array(Jr), Jphi, Jz, numpy.array(Or), Op, Oz, ar, ap, az)

    def _EccZmaxRperiRap(self, *args, **kwargs):
        """
        Evaluate the eccentricity, maximum height above the plane, peri- and apocenter for a spherical potential.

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
            (e,zmax,rperi,rap)

        Notes
        -----
        - 2017-12-22 - Written - Bovy (UofT)
        """
        extra_Jz = kwargs.pop("_Jz", None)
        if len(args) == 5:  # R,vR.vT, z, vz
            R, vR, vT, z, vz = args
        elif len(args) == 6:  # R,vR.vT, z, vz, phi
            R, vR, vT, z, vz, phi = args
        else:
            self._parse_eval_args(*args)
            R = self._eval_R
            vR = self._eval_vR
            vT = self._eval_vT
            z = self._eval_z
            vz = self._eval_vz
        if isinstance(R, float):
            R = numpy.array([R])
            vR = numpy.array([to_host(vR)])
            vT = numpy.array([to_host(vT)])
            z = numpy.array([to_host(z)])
            vz = numpy.array([to_host(vz)])
        xp = get_namespace(R, vR, vT, z, vz)
        if self._c:  # pragma: no cover
            pass
        elif xp is not numpy:
            # Backend path (see _evaluate): runs under a forced backend even for
            # numpy inputs (promote first), exercising the backend for real.
            R, vR, vT, z, vz = promote_scalars(xp, R, vR, vT, z, vz)
            r, vr, vt, E, L, Lz, L2 = self._setup_backend(R, vR, vT, z, vz, extra_Jz)
            rperi, rap, _, epi, unbound = self._problem_backend(r, vr, E, L)
            _, isepi, rc, _, _, _, w = epi
            # a circular orbit to round-off has its radius as both turning points
            circ = w <= _EPS * rc
            rperi = xp.where(isepi, xp.where(circ, r, rc - w), rperi)
            rap = xp.where(isepi, xp.where(circ, r, rc + w), rap)
            e, zmax, rap = (
                fill_where(xp, unbound, x, numpy.nan)
                for x in (
                    (rap - rperi) / (rap + rperi),
                    rap * xp.sqrt(1.0 - Lz**2.0 / L2),
                    rap,
                )
            )
            return (e, zmax, rperi, rap)
        else:
            r = numpy.sqrt(R**2.0 + z**2.0)
            vr = (R * vR + z * vz) / r
            Lz = R * vT
            Lx = -z * vT
            Ly = z * vR - R * vz
            L2 = Lx * Lx + Ly * Ly + Lz * Lz
            L = numpy.sqrt(L2)
            E = (
                _evaluateplanarPotentials(self._2dpot, r)
                + vR**2.0 / 2.0
                + vT**2.0 / 2.0
                + vz**2.0 / 2.0
            )
            vt = L / r
            if self._gamma != 0.0 and not extra_Jz is None:
                L += self._gamma * extra_Jz
                E += L**2.0 / 2.0 / r**2.0 - vt**2.0 / 2.0
            rperi, rap = [], []
            for ii in range(len(r)):
                epi, Eu, potu, w = self._problem(r[ii], vr[ii], E[ii], L[ii])
                if _is_epicycle(epi):
                    # a circular orbit to round-off has its radius as both
                    # turning points, exactly
                    trperi, trap = (
                        (r[ii], r[ii])
                        if epi.w <= _EPS * epi.rc
                        else (epi.rc - epi.w, epi.rc + epi.w)
                    )
                else:
                    trperi, trap = self._calc_rperi_rap(
                        r[ii], vr[ii], Eu, L[ii], w=w, pot=potu
                    )
                rperi.append(trperi)
                rap.append(trap)
            rperi = numpy.array(rperi)
            rap = numpy.array(rap)
            return (
                (rap - rperi) / (rap + rperi),
                rap * numpy.sqrt(1.0 - Lz**2.0 / L2),
                rperi,
                rap,
            )

    # ------------------------------------------------------------------ backend
    # Vectorised, differentiable (jax/torch) implementations of the per-object
    # setup + rperi/rap root-find + Jr quadrature, shared by _evaluate and
    # _EccZmaxRperiRap. The numpy path is untouched (byte-identical); these run
    # only when the inputs are backend arrays. PR-1 scope: gamma==0 only.

    def _setup_backend(self, R, vR, vT, z, vz, extra_Jz):
        """Backend (jax/torch) version of the shared setup arithmetic.

        Identical to the numpy preamble but namespace-agnostic (xp.* / xp.abs),
        which is byte-identical on numpy. Returns (r, vr, vt, E, L, Lz, L2). The
        adiabatic ``_gamma!=0`` modification (``L += gamma*extra_Jz`` and the
        matching E shift) mirrors the numpy path so actionAngleAdiabatic can
        thread a per-element ``_Jz`` array through the backend.
        """
        xp = get_namespace(R)
        r = xp.sqrt(R**2.0 + z**2.0)
        vr = (R * vR + z * vz) / r
        Lz = R * vT
        Lx = -z * vT
        Ly = z * vR - R * vz
        L2 = Lx * Lx + Ly * Ly + Lz * Lz
        E = (
            _evaluateplanarPotentials(self._2dpot, r)
            + vR**2.0 / 2.0
            + vT**2.0 / 2.0
            + vz**2.0 / 2.0
        )
        L = xp.sqrt(L2)
        vt = L / r
        # a backend gamma (possibly traced) always applies its term
        if not extra_Jz is None and (
            is_backend_array(self._gamma) or self._gamma != 0.0
        ):
            # Out-of-place (not +=): torch autograd cannot differentiate an
            # in-place add of a tensor still needed for the sqrt(L2) backward.
            L = L + self._gamma * extra_Jz
            E = E + L**2.0 / 2.0 / r**2.0 - vt**2.0 / 2.0
        return (r, vr, vt, E, L, Lz, L2)

    def _epicycle_backend(self, r, vr, L):
        """Vectorised _epicycle: (screen, is_epicycle, rc, kappa, Omega_c, dE, w).

        main's screen, circular radius (Newton on the effective force from r,
        which the screen puts within a few per cent of r_c), relative effective
        potential and half-width. Elements that fail the screen get a stand-in L
        (the circular one at r) so every branch stays finite; ``screen`` masks
        them out."""
        xp = get_namespace(r)
        force = self._radial_force()
        vc = vcirc(self._2dpot, r, use_physical=False)
        screen = (
            (L != 0.0)
            & (xp.abs(vr) <= _NEARCIRC * vc)
            & (xp.abs(L / r - vc) <= _NEARCIRC * vc)
        )
        Lc = xp.where(screen, L, r * vc)

        def _feff(x):  # d Phi_eff / dr
            return -force(x) - Lc**2.0 / x**3.0

        def _kappa2(x):  # kappa^2 is the slope of the effective force
            try:
                return epifreq(self._2dpot, x, use_physical=False) ** 2.0
            except PotentialError:  # no second derivative: difference the force
                h = 10.0**-4.0 * x
                return (_feff(x + h) - _feff(x - h)) / (2.0 * h)

        rc = r
        for ii in range(6):  # quadratic from within the screen's few per cent
            rc = rc - _feff(rc) / _kappa2(rc)
            if ii == 3:  # two steps have the first and second derivatives
                rc = stop_gradient(rc)
        kappa = xp.sqrt(_kappa2(rc))
        dE = 0.5 * vr**2.0 + self._rel_phieff_backend(r, rc, 0.1 * rc, Lc, force)
        dE = xp.where(dE > 0.0, dE, xp.zeros_like(dE))
        w2 = (r - rc) ** 2.0 + (vr / kappa) ** 2.0
        w = xp.where(w2 > 0.0, xp.sqrt(xp.where(w2 > 0.0, w2, 1.0)), 0.0)
        epi = screen & (w < _EPICYCLE * rc)
        return (screen, epi, rc, kappa, Lc / rc**2.0, dE, w)

    def _rel_phieff_backend(self, x, r0, window, L, force, Phi0=None):
        """Phi_eff(x) - Phi_eff(r0), as _RelativeEffectivePotential: a GL
        quadrature of the force from r0 within ``window`` of it, the direct
        difference outside, the centrifugal part closed. The per-orbit
        (N,) parameters broadcast against x's trailing (node) axes."""
        xp = get_namespace(x)

        def _b(p):
            return xp.reshape(p, tuple(p.shape) + (1,) * (x.ndim - p.ndim))

        r0b, wb, Lb = _b(r0), _b(window), _b(L)
        if Phi0 is None:
            Phi0 = _evaluateplanarPotentials(self._2dpot, r0)
        d = x - r0b
        near = xp.abs(d) < wb

        def _gl():
            dn = xp.where(near, d, xp.zeros_like(d))
            gx = like(d, _RelativeEffectivePotential._x)
            gw = like(d, _RelativeEffectivePotential._w)
            sn = r0b[..., None] + dn[..., None] * (gx + 1.0) / 2.0
            return -0.5 * dn * xp.sum(force(sn) * gw, axis=-1)

        # only the branch in use when uniform (eccentric batches: no quadrature)
        dPhi = branch_where(
            xp,
            near,
            _gl,
            lambda: _evaluateplanarPotentials(self._2dpot, x) - _b(Phi0),
        )
        return dPhi - Lb**2.0 * d * (x + r0b) / (2.0 * x**2.0 * r0b**2.0)

    def _problem_backend(self, r, vr, E, L):
        """Vectorised _problem + _calc_rperi_rap + the anchor: the radial problem
        of every orbit relative to a reference radius r0 (main's #1527/#1553).

        Near-circular orbits (the epicycle screen) are relative to the circular
        orbit, with the energy above it; every other orbit to the point itself,
        with the energy above Phi_eff(r), exactly v_r^2 / 2, and the force
        integrated across a window of r for a small orbit. Returns (rperi, rap,
        rad, epi) with rad(x) = 2 [E_rel - Phi_eff,rel(x)] anchored to vanish at
        the turning points, and epi = _epicycle_backend's tuple."""
        from ..backend.optimize import brentq as _backend_brentq
        from ..backend.optimize import iterate_to_fixed_point

        xp = get_namespace(r)
        force = self._radial_force()
        epi = self._epicycle_backend(r, vr, L)
        screen, isepi, rc, _, _, dE, w = epi
        # a small orbit: harmonic estimate at the point (main's _small_orbit)
        L2 = L**2.0

        def _feff(x):
            return -force(x) - L2 / x**3.0

        h = 10.0**-4.0 * r
        k2 = (_feff(r + h) - _feff(r - h)) / (2.0 * h)
        k2s = xp.where(k2 > 0.0, k2, xp.ones_like(k2))
        dEs = 0.5 * vr**2.0 + _feff(r) ** 2.0 / (2.0 * k2s)
        Phir = _evaluateplanarPotentials(self._2dpot, r)
        small = (
            ~screen & (k2 > 0.0) & (dEs < _SMALL * xp.abs(Phir + L2 / (2.0 * r**2.0)))
        )
        r0 = xp.where(screen, rc, r)
        window = xp.where(screen, 0.1 * rc, xp.where(small, r, xp.zeros_like(r)))
        Erel = xp.where(screen, dE, 0.5 * vr**2.0)
        width = xp.where(
            screen,
            w,
            xp.where(small, xp.sqrt(2.0 * dEs / k2s), xp.full_like(r, xp.inf)),
        )
        Phi0 = xp.where(screen, _evaluateplanarPotentials(self._2dpot, r0), Phir)

        def f(x):  # the vr=0 equation, relative (== _rapRperiAxiEq)
            return Erel - self._rel_phieff_backend(x, r0, window, L, force, Phi0)

        # at a turning point when the radial kinetic energy is at round-off; it
        # is the pericentre when L / r (the adiabatic gamma's L) exceeds v_c
        scale = xp.where(screen, Erel, 0.5 * L2 / r**2.0 + xp.abs(E))
        at_turn = 0.5 * vr**2.0 <= _EPS * scale
        outward = L / r >= vcirc(self._2dpot, r, use_physical=False)
        at_peri = at_turn & outward
        at_apo = at_turn & ~outward
        # the pericentre is the centre below main's floor, a fraction of r
        floor = 10.0**-12.0 * r
        # (ladders that stop where no point moves, also traced)
        rstart = iterate_to_fixed_point(
            lambda rs: stop_gradient(
                xp.where((f(rs) > 0.0) & (rs > floor), rs / 2.0, rs)
            ),
            stop_gradient(r / 2.0),
            80,
        )
        rend = iterate_to_fixed_point(
            lambda re: stop_gradient(xp.where(f(re) > 0.0, re * 2.0, re)),
            stop_gradient(2.0 * r),
            80,
        )
        plunge = rstart <= floor
        # bracket offsets inside the libration: a fraction of its half-width
        dperi = xp.minimum(10.0**-6.0 * r, 0.1 * width)
        dap = xp.minimum(10.0**-5.0 * r, 0.1 * width)
        rstart_safe = xp.where(plunge, r / 2.0, rstart)
        # main's relative tolerance (_XTOL r): the pericentre of a tiny L can
        # sit far below an absolute xtol
        xtol = _relative_xtol(rstart_safe)
        rperi = _backend_brentq(
            f, rstart_safe, xp.where(at_apo, r - dperi, r), xtol=xtol
        )
        rap = _backend_brentq(f, xp.where(at_peri, r + dap, r), rend, xtol=xtol)
        rperi = xp.where(at_peri, r, xp.where(plunge, xp.zeros_like(r), rperi))
        rap = xp.where(at_apo, r, rap)
        # unbound (no apocentre within 2^80 r): numpy raises, the callers return
        # NaN; 2 r stands in for the apocentre so that what is computed from it
        # stays finite (a NaN there NaN-poisons every reverse-mode gradient,
        # masked or not)
        unbound = f(rend) > 0.0
        rap = xp.where(unbound, 2.0 * r, rap)
        # nor may the turning points of an epicycle, which the callers do not
        # use, coincide
        rperi = xp.where(isepi, 0.5 * r, rperi)
        rap = xp.where(isepi, 2.0 * r, rap)
        # anchor: the radicand vanishes exactly at the turning points
        pos = rperi > 0.0
        dp = xp.where(pos, f(xp.where(pos, rperi, r)), xp.zeros_like(r))
        da = f(rap)
        span = rap - rperi
        span = xp.where(span > 0.0, span, xp.ones_like(span))

        def rad(x):
            def _b(p):
                return xp.reshape(p, tuple(p.shape) + (1,) * (x.ndim - p.ndim))

            anchor = (_b(dp) * (_b(rap) - x) + _b(da) * (x - _b(rperi))) / _b(span)
            rel = self._rel_phieff_backend(x, r0, window, L, force, Phi0)
            return 2.0 * (_b(Erel) - rel - anchor)

        return rperi, rap, rad, epi, unbound

    @staticmethod
    def _rmean_backend(xp, rperi, rap):
        """Geometric mean of the turning points (rap / 2 for a radial orbit)."""
        rperi_safe = xp.where(rperi > 0.0, rperi, xp.ones_like(rperi))
        return xp.where(
            rperi > 0.0,
            xp.exp((xp.log(rperi_safe) + xp.log(rap)) / 2.0),
            rap / 2.0,
        )

    def _calc_jr_backend(self, rperi, rap, rad):
        """Jr = (1/pi) int_rperi^rap sqrt(rad) dr in r = rperi + (rap - rperi)
        sin^2(theta): the turning points' square roots absorbed by the Jacobian;
        fixed-order GL, radicand clipped >= 0 before the sqrt (AD guard)."""
        from ..backend.quadrature import fixed_quad

        xp = get_namespace(rperi)
        span = rap - rperi

        def integrand(theta):
            sin = xp.sin(theta)[None, :]
            cos = xp.cos(theta)[None, :]
            rr = rperi[:, None] + span[:, None] * sin**2.0
            rd = rad(rr)
            rd = xp.where(rd > 0.0, rd, xp.zeros_like(rd))
            return xp.sqrt(rd) * span[:, None] * 2.0 * sin * cos

        Jr = fixed_quad(
            xp,
            integrand,
            0.0,
            numpy.pi / 2.0,
            n=_BACKEND_GL_ORDER,
            device=device_of(rperi),
        )
        return Jr / numpy.pi

    def _panel_backend(self, xp, rofs, lim, rad):
        """int_0^lim 2 s / sqrt(rad(r(s))) ds on a fixed [0, 1] GL panel (s =
        lim * sigma folds the per-orbit limit into the integrand; lim == 0 gives
        0). ``rofs`` maps s to r: r = rperi + s^2 / rap - s^2 for the radial
        period, u = 1 / r = 1 / rperi - s^2 / 1 / rap + s^2 for the azimuthal
        integral (main's inverse-radius form, regular for nearly radial orbits).
        """
        from ..backend.quadrature import fixed_quad

        def integrand(sig):
            s = lim[..., None] * sig[None, :]
            rd = rad(rofs(s))
            rd = xp.where(rd > 0.0, rd, xp.ones_like(rd))
            return 2.0 * s / xp.sqrt(rd) * lim[..., None]

        return fixed_quad(
            xp, integrand, 0.0, 1.0, n=_BACKEND_GL_ORDER, device=device_of(lim)
        )

    def _sqrt_pos(self, xp, x):  # sqrt(max(x, 0)); NaN (unbound) stays NaN
        return xp.sqrt(xp.where(x <= 0.0, xp.zeros_like(x), x))

    def _calc_or_op_backend(self, Rmean, rperi, rap, L, rad):
        """Or from the radial period's two r-panels, Op (magnitude) from the
        azimuthal integral's two inverse-radius panels (none inside a radial
        orbit's pericentre at the centre)."""
        xp = get_namespace(rperi)
        pos = rperi > 0.0
        rp_s = xp.where(pos, rperi, Rmean)
        Tr = 2.0 * (
            self._panel_backend(
                xp,
                lambda s: rperi[:, None] + s**2.0,
                self._sqrt_pos(xp, Rmean - rperi),
                rad,
            )
            + self._panel_backend(
                xp,
                lambda s: rap[:, None] - s**2.0,
                self._sqrt_pos(xp, rap - Rmean),
                rad,
            )
        )
        Or = 2.0 * numpy.pi / Tr
        I = self._panel_backend(
            xp,
            lambda s: 1.0 / (1.0 / rp_s[:, None] - s**2.0),
            xp.where(pos, self._sqrt_pos(xp, 1.0 / rp_s - 1.0 / Rmean), 0.0 * Rmean),
            rad,
        ) + self._panel_backend(
            xp,
            lambda s: 1.0 / (1.0 / rap[:, None] + s**2.0),
            self._sqrt_pos(xp, 1.0 / Rmean - 1.0 / rap),
            rad,
        )
        Op = 2.0 * L * I * Or / 2.0 / numpy.pi
        return (Or, Op)

    def _edge_panels_backend(self, xp, r, rperi, rap, vr, L):
        """Masks of the points next to the peri- and apocentre, and there the time
        and int dt / r^2 from that turning point to r, from the radial velocity:
        the panels' integrand is round-off there and their derivatives are not
        finite at the turning point itself. None when there are no such points"""
        fraction = _TURNING_POINT_EDGE
        if eager_memo_applies(self._2dpot, r, rperi, rap, vr, L):
            fraction = _TURNING_POINT_EDGE_VALUES
        width = fraction * xp.where(rap - rperi < rperi, rap - rperi, rperi)
        near_a = rap - r < fraction * (rap - rperi)
        near_p = (r - rperi < width) & ~near_a
        near = near_p | near_a
        if has_concrete_truth_value(near) and not bool(xp.any(near)):
            return None
        turn = xp.where(near_a, rap, xp.where(near_p, rperi, r))
        sign = xp.where(near_a, -2.0 * xp.ones_like(r), 2.0 * xp.ones_like(r))
        speed = xp.where(vr < 0.0, -vr, vr)
        force = self._radial_force()

        def slope(x):
            return sign[:, None, None] * (force(x) + L[:, None, None] ** 2.0 / x**3.0)

        return (
            near_p,
            near_a,
            *turning_point_integral(
                xp, turn, r, speed, slope, (None, lambda x: 1.0 / x**2.0)
            ),
        )

    def _calc_angles_backend(
        self, Or, Op, z, R, r, Rmean, rperi, rap, L, Lz, vr, vtheta, phi, rad
    ):
        """Vectorised ar, az (un-modded): the radial angle from the r-panel up to
        r, the azimuthal sweep from the inverse-radius panel up to r (nothing
        from a pericentre at the centre, or from the point itself)."""
        xp = get_namespace(r)
        inner = r < Rmean
        pos = rperi > 0.0
        rp_s = xp.where(pos, rperi, r)
        wr_small_raw = Or * self._panel_backend(
            xp,
            lambda s: rperi[:, None] + s**2.0,
            xp.where(inner, self._sqrt_pos(xp, r - rperi), 0.0 * r),
            rad,
        )
        wr_large_raw = Or * self._panel_backend(
            xp,
            lambda s: rap[:, None] - s**2.0,
            xp.where(inner, 0.0 * r, self._sqrt_pos(xp, rap - r)),
            rad,
        )
        edges = self._edge_panels_backend(xp, r, rperi, rap, vr, L)
        if edges is not None:
            near_p, near_a, tr, tz = edges
            wr_small_raw = xp.where(near_p, Or * tr, wr_small_raw)
            wr_large_raw = xp.where(near_a, Or * tr, wr_large_raw)
        ar = self._assemble_angler(xp, r, Rmean, vr, wr_small_raw, wr_large_raw)
        psi = self._calc_psi_backend(z, R, r, L, Lz, vtheta, phi)
        dpsi = Op / Or * 2.0 * numpy.pi  # full I integral
        wz_small = L * self._panel_backend(
            xp,
            lambda s: 1.0 / (1.0 / rp_s[:, None] - s**2.0),
            xp.where(inner & pos, self._sqrt_pos(xp, 1.0 / rp_s - 1.0 / r), 0.0 * r),
            rad,
        )
        if edges is not None:
            wz_small = xp.where(near_p, L * tz, wz_small)
        wz_small = xp.where(vr < 0.0, dpsi - wz_small, wz_small)
        wz_large = L * self._panel_backend(
            xp,
            lambda s: 1.0 / (1.0 / rap[:, None] + s**2.0),
            xp.where(inner, 0.0 * r, self._sqrt_pos(xp, 1.0 / r - 1.0 / rap)),
            rad,
        )
        if edges is not None:
            wz_large = xp.where(near_a, L * tz, wz_large)
        wz_large = xp.where(vr < 0.0, dpsi / 2.0 + wz_large, dpsi / 2.0 - wz_large)
        wz = xp.where(inner, wz_small, wz_large)
        az = -wz + psi + Op / Or * ar
        return ar, az

    def _actionsFreqs_backend(self, R, vR, vT, z, vz, extra_Jz):
        """Vectorised (Jr,Lz,Jz,Or,Op,Oz) for backend (jax/torch) inputs."""
        xp = get_namespace(R)
        r, vr, vt, E, L, Lz, L2 = self._setup_backend(R, vR, vT, z, vz, extra_Jz)
        rperi, rap, rad, epi, unbound = self._problem_backend(r, vr, E, L)
        _, isepi, _, kappa, Omc, dE, _ = epi
        Jr = self._calc_jr_backend(rperi, rap, rad)
        Or, Op = self._calc_or_op_backend(
            self._rmean_backend(xp, rperi, rap), rperi, rap, L, rad
        )
        Jr, Or, Op = (
            fill_where(xp, unbound, xp.where(isepi, e, x), numpy.nan)
            for e, x in ((dE / kappa, Jr), (kappa, Or), (Omc, Op))
        )
        Oz = Op  # copy (magnitude)
        Op = xp.where(vT < 0.0, -Op, Op)
        return (Jr, Lz, L - xp.abs(Lz), Or, Op, Oz)

    def _actionsFreqsAngles_backend(self, R, vR, vT, z, vz, phi, extra_Jz):
        """Vectorised (Jr,Lz,Jz,Or,Op,Oz,ar,ap,az) for backend inputs."""
        xp = get_namespace(R)
        r, vr, vt, E, L, Lz, L2 = self._setup_backend(R, vR, vT, z, vz, extra_Jz)
        vtheta = (z * vR - R * vz) / r
        rperi, rap, rad, epi, unbound = self._problem_backend(r, vr, E, L)
        _, isepi, rc, kappa, Omc, dE, w = epi
        Jr = self._calc_jr_backend(rperi, rap, rad)
        Rmean = self._rmean_backend(xp, rperi, rap)
        Or, Op = self._calc_or_op_backend(Rmean, rperi, rap, L, rad)
        asc = self._calc_long_asc_backend(z, R, vtheta, phi, Lz, L)
        ar, az = self._calc_angles_backend(
            Or, Op, z, R, r, Rmean, rperi, rap, L, Lz, vr, vtheta, phi, rad
        )
        # an epicycle: r = r_c - w cos(ar), v_r = w kappa sin(ar), and the
        # azimuth runs ahead of its angle by (2 Omega_c / kappa)(w / r_c) sin(ar)
        # circular to r_c's round-off (the force's, amplified by Newton): the
        # phase of r_c - r is noise, take ar = 0
        dr = xp.where(w <= 10.0**-12.0 * rc, xp.zeros_like(r), rc - r)
        # (0 exactly on a circular orbit, without arctan2's 0 / 0 derivative there)
        still = (dr == 0.0) & (vr == 0.0)
        ar_e = xp.arctan2(
            xp.where(still, xp.zeros_like(r), vr / kappa),
            xp.where(still, xp.ones_like(r), dr),
        )
        az_e = self._calc_psi_backend(
            z, R, r, L, Lz, vtheta, phi
        ) - 2.0 * Omc / kappa * w / rc * xp.sin(ar_e)
        Jr, Or, Op, ar, az = (
            fill_where(xp, unbound, xp.where(isepi, e, x), numpy.nan)
            for e, x in (
                (dE / kappa, Jr),
                (kappa, Or),
                (Omc, Op),
                (ar_e, ar),
                (az_e, az),
            )
        )
        Oz = Op  # copy (magnitude)
        Op = xp.where(vT < 0.0, -Op, Op)
        ap = xp.where(vT < 0.0, asc - az, asc + az)
        ar = ar % (2.0 * numpy.pi)
        ap = ap % (2.0 * numpy.pi)
        az = az % (2.0 * numpy.pi)
        return (Jr, Lz, L - xp.abs(Lz), Or, Op, Oz, ar, ap, az)

    @staticmethod
    def _assemble_angler(xp, r, Rmean, vr, wr_small_raw, wr_large_raw):
        """Quadrant assembly for the radial angle, namespace-agnostic.

        Given the raw small/large panel values (each Or*integral, or 0), apply
        the vr/r<Rmean quadrant logic. Shared by the numpy scalar driver
        (xp=numpy; numpy.where on scalars is byte-identical to the if/else) and
        the backend array driver.
        """
        wr_small = xp.where(vr < 0.0, 2.0 * numpy.pi - wr_small_raw, wr_small_raw)
        wr_large = xp.where(vr < 0.0, numpy.pi + wr_large_raw, numpy.pi - wr_large_raw)
        return xp.where(r < Rmean, wr_small, wr_large)

    def _calc_psi_backend(self, z, R, r, L, Lz, vtheta, phi):
        """Vectorised _calc_psi: the angle in the orbital plane from the node."""
        xp = get_namespace(r)
        # sin i from the square root, as numpy's: exactly zero in the plane, in
        # either direction of rotation. Non-inclined: numpy's z/r/sin(i) is
        # non-finite -> psi=phi along the rotation; the safe value (inside the
        # square root too) is only the arcsin's, so no NaN reaches the grad.
        s2 = 1.0 - (Lz / L) ** 2.0
        noninc = s2 <= 0.0
        sinpsi = z / r / xp.sqrt(xp.where(noninc, 1.0, s2))
        finite = ~noninc & xp.isfinite(sinpsi)
        sinpsi_c = xp.where(
            sinpsi > 1.0,
            xp.ones_like(sinpsi),
            xp.where(sinpsi < -1.0, -xp.ones_like(sinpsi), sinpsi),
        )
        # (cos psi = -R vtheta / L / sin i)
        psi = self._arcsin_backend(xp, sinpsi_c, finite, vtheta, z * L, -r * R * vtheta)
        psi = xp.where(finite, psi, xp.where(Lz < 0.0, -phi, phi))
        return psi % (2.0 * numpy.pi)

    @staticmethod
    def _arcsin_backend(xp, sine, finite, vtheta, num, den):
        """The angle arcsin(sine), or pi minus it when vtheta > 0, with the
        derivatives of arctan2(num, den), the same angle, near sine = +/-1, where
        those of the arcsin are 0 / 0"""

        def angle(s):
            a = xp.arcsin(s)
            return xp.where(vtheta > 0.0, numpy.pi - a, a)

        top = finite & (xp.abs(sine) > 1.0 - _TURNING_POINT_EDGE)
        tan = xp.atan2(num, xp.where(top, den, xp.ones_like(den)))
        return xp.where(
            top,
            with_derivative_of(angle(stop_gradient(sine)), tan),
            angle(xp.where(top, xp.zeros_like(sine), sine)),
        )

    def _calc_long_asc_backend(self, z, R, vtheta, phi, Lz, L):
        """Vectorised longitude of the ascending node (mirror _calc_long_asc)."""
        xp = get_namespace(R)
        # 1 / tan i from the square root, as numpy's. Non-inclined: numpy's
        # sinu is 0 / 0 -> Omega=0 (u=phi); the safe value (inside the square
        # root too) is only the arcsin's, so no NaN reaches the grad.
        d2 = L**2.0 - Lz**2.0
        noninc = d2 <= 0.0
        sinu = z / R * Lz / xp.sqrt(xp.where(noninc, 1.0, d2))
        finite = ~noninc & xp.isfinite(sinu)
        sinu = xp.where(
            (sinu > 1.0) & (sinu < 1.0 + 10.0**-7.0), xp.ones_like(sinu), sinu
        )
        sinu_c = xp.where(
            sinu > 1.0,
            xp.ones_like(sinu),
            xp.where(sinu < -1.0, -xp.ones_like(sinu), sinu),
        )
        u = self._arcsin_backend(
            xp, sinu_c, finite, vtheta, z * Lz, -R * xp.sqrt(R**2.0 + z**2.0) * vtheta
        )
        u = xp.where(finite, u, phi)  # non-inclined: Omega=0 (u=phi)
        return phi - u

    def _epicycle(self, r, vr, E, L):
        """The circular orbit an orbit close to circular is an epicycle
        around, or None when the orbit is not close to circular. First a
        screen on the forces alone (the radial velocity and the tangential
        velocity's excess over the local circular speed, relative to it), so
        that eccentric orbits, radial orbits, and potentials without second
        derivatives never reach the circular-orbit machinery; then the
        circular radius r_c(L) polished to round-off by Newton on the
        effective force (whose slope there is kappa^2), the epicycle
        frequency kappa (from the force's finite difference when the
        potential has no second derivative), the circular frequency
        L / r_c^2, the effective potential relative to the circular orbit,
        the energy above the circular orbit's dE = v_r^2 / 2 + [Phi_eff(r) -
        Phi_eff(r_c)], and the harmonic half-width w = sqrt([r - r_c]^2 +
        [v_r / kappa]^2), all free of the cancellation between energies"""
        vc = vcirc(self._2dpot, r, use_physical=False)
        if (
            L == 0.0
            or numpy.fabs(vr) > _NEARCIRC * vc
            or numpy.fabs(L / r - vc) > _NEARCIRC * vc
        ):
            return None
        rc = rl(self._2dpot, L, use_physical=False)

        def _feff(x):  # d Phi_eff / dr
            return -_evaluateplanarRforces(self._2dpot, x) - L**2.0 / x**3.0

        def _kappa(x):  # kappa^2 is the slope of the effective force
            try:
                return epifreq(self._2dpot, x, use_physical=False)
            except PotentialError:  # no second derivative: difference the force
                h = 10.0**-4.0 * x
                return numpy.sqrt((_feff(x + h) - _feff(x - h)) / (2.0 * h))

        kappa = _kappa(rc)
        for _ in range(2):
            rc -= _feff(rc) / kappa**2.0
        kappa = _kappa(rc)
        relpot = _RelativeEffectivePotential(
            self._2dpot, self._radial_force(), rc, L, 0.1 * rc, _RELATIVE_MAXITER
        )
        dE = max(0.5 * vr**2.0 + relpot(r), 0.0)
        w = numpy.sqrt((r - rc) ** 2.0 + (vr / kappa) ** 2.0)
        return _Epicycle(rc, kappa, L / rc**2.0, dE, w, relpot)

    def _radial_force(self):
        """The radial force in the plane at an array of radii, through the
        planar potential"""
        pots = self._2dpot if isinstance(self._2dpot, list) else [self._2dpot]

        def _force(x):
            out = 0.0
            for pp in pots:
                out = out + _evaluateplanarRforces(pp, x)
            return out

        return _force

    def _small_orbit(self, r, vr, L):
        """A small orbit, one whose energy above the effective potential's
        minimum (the harmonic estimate v_r^2 / 2 + f^2 / 2 kappa_eff^2 from
        the point's radial velocity, effective force f and its slope
        kappa_eff^2, by finite differences of the force) is a tiny fraction
        of the effective potential there, has its radial problem solved
        relative to the point itself: the energy above Phi_eff(r) is
        v_r^2 / 2 exactly, and the force is smooth across the whole orbit.
        Returns (v_r^2 / 2, the relative effective potential, the harmonic
        half-width) or None when the orbit is not small (or the effective
        potential is not convex at the point, where the estimate fails)"""
        force = self._radial_force()

        def _feff(x):  # d Phi_eff / dr
            return -force(x) - (L**2.0 / x**3.0 if L > 0.0 else 0.0)

        f = _feff(r)
        h = 10.0**-4.0 * r
        k2 = (_feff(r + h) - _feff(r - h)) / (2.0 * h)
        if not k2 > 0.0:
            return None
        dE = 0.5 * vr**2.0 + f**2.0 / (2.0 * k2)
        Phieff = _evaluateplanarPotentials(self._2dpot, r) + L**2.0 / (2.0 * r**2.0)
        if not dE < _SMALL * numpy.fabs(Phieff):
            return None
        return (
            0.5 * vr**2.0,
            _RelativeEffectivePotential(self._2dpot, force, r, L, r),
            numpy.sqrt(2.0 * dE / k2),
        )

    def _problem(self, r, vr, E, L):
        """The radial problem an orbit's general path solves: for an orbit
        close to circular, the energy above the circular orbit's and the
        effective potential relative to it, with the epicycle's half-width
        for the bracket offsets; for a small orbit, the radial kinetic energy
        and the effective potential relative to the point itself; otherwise
        the energy and the potential"""
        epi = self._epicycle(r, vr, E, L)
        if epi is not None:
            return epi, epi.dE, epi.relpot, epi.w
        small = self._small_orbit(r, vr, L)
        if small is not None:
            return None, small[0], small[1], small[2]
        return None, E, self._2dpot, None

    def _calc_psi(self, z, r, L, Lz, vtheta, phi):
        """The angle in the orbital plane from the ascending node"""
        # sin i from the square root, which is exactly zero for an orbit in
        # the plane of either direction of rotation
        sinpsi = z / r / numpy.sqrt(max(1.0 - (Lz / L) ** 2.0, 0.0))
        if numpy.isfinite(sinpsi):
            sinpsi = 1.0 if sinpsi > 1.0 else (-1.0 if sinpsi < -1.0 else sinpsi)
            psi = numpy.arcsin(sinpsi)
            if vtheta > 0.0:
                psi = numpy.pi - psi
        else:
            # a non-inclined orbit: along the direction of rotation
            psi = -phi if Lz < 0.0 else phi
        return psi % (2.0 * numpy.pi)

    def _calc_rperi_rap(self, r, vr, E, L, w=None, pot=None):
        pot = self._2dpot if pot is None else pot
        # at a turning point when the radial kinetic energy is at round-off
        # (a circular orbit never reaches this: it is an epicycle of zero
        # amplitude, handled before the turning points are looked for); a
        # turning point is the pericenter when the effective potential of
        # the angular momentum L that enters the radial equation -- the
        # adiabatic approximation's gamma modifies it -- rises inward there,
        # that is, when L / r exceeds the circular speed
        scale = (
            E  # the energy above the circular orbit's
            if isinstance(pot, _RelativeEffectivePotential)
            else 0.5 * L**2.0 / r**2.0 + numpy.fabs(E)
        )
        at_turning = 0.5 * vr**2.0 <= _EPS * scale
        # the probe for the sign of the radial equation next to a turning
        # point (the adiabatic approximation's gamma can turn it) and the
        # bracket offsets inside the libration scale with the radius, and
        # with the libration's half-width when that is known
        probe = 10.0**-8.0 * r if w is None else min(10.0**-8.0 * r, 0.1 * w)
        if at_turning and L / r >= vcirc(self._2dpot, r, use_physical=False):
            # We are exactly at pericenter
            rperi = r
            if self._gamma != 0.0:
                startsign = _rapRperiAxiEq(r + probe, E, L, pot)
                startsign /= numpy.fabs(startsign)
            else:
                startsign = 1.0
            rend = _rapRperiAxiFindStart(r, E, L, pot, rap=True, startsign=startsign)
            # an offset inside the libration: a fraction of the epicyclic
            # half-width, which the actual width always exceeds
            delta = 10.0**-5.0 * r if w is None else min(10.0**-5.0 * r, 0.1 * w)
            rap = optimize.brentq(
                _rapRperiAxiEq, rperi + delta, rend, args=(E, L, pot), xtol=_XTOL * r
            )
        elif at_turning:
            # We are exactly at apocenter
            rap = r
            if self._gamma != 0.0:
                startsign = _rapRperiAxiEq(r - probe, E, L, pot)
                startsign /= numpy.fabs(startsign)
            else:
                startsign = 1.0
            rstart = _rapRperiAxiFindStart(r, E, L, pot, startsign=startsign)
            if rstart == 0.0:
                rperi = 0.0
            else:
                delta = 10.0**-6.0 * r if w is None else min(10.0**-6.0 * r, 0.1 * w)
                rperi = optimize.brentq(
                    _rapRperiAxiEq,
                    rstart,
                    rap - delta,
                    args=(E, L, pot),
                    xtol=_XTOL * r,
                )
        else:
            if self._gamma != 0.0:
                startsign = _rapRperiAxiEq(r, E, L, pot)
                startsign /= numpy.fabs(startsign)
            else:
                startsign = 1.0
            rstart = _rapRperiAxiFindStart(r, E, L, pot, startsign=startsign)
            if rstart == 0.0:
                rperi = 0.0
            else:
                try:
                    rperi = optimize.brentq(
                        _rapRperiAxiEq,
                        rstart,
                        r,
                        (E, L, pot),
                        maxiter=200,
                        xtol=_XTOL * r,
                    )
                except RuntimeError:  # pragma: no cover
                    raise UnboundError("Orbit seems to be unbound")
            rend = _rapRperiAxiFindStart(r, E, L, pot, rap=True, startsign=startsign)
            rap = optimize.brentq(_rapRperiAxiEq, r, rend, (E, L, pot), xtol=_XTOL * r)
        if isinstance(pot, _RelativeEffectivePotential):
            pot.anchor(E, rperi, rap)
        return (rperi, rap)

    def _calc_jr(self, rperi, rap, E, L, fixed_quad, pot=None, **kwargs):
        pot = self._2dpot if pot is None else pot
        if isinstance(pot, _RelativeEffectivePotential) and not fixed_quad:
            # close to the circular orbit: the square-root behaviour of the
            # integrand at the turning points removed by the substitutions
            # r = r_peri + t^2 and r = r_ap - t^2, so that the vectorized
            # Gaussian quadrature converges quickly, and to a relative
            # tolerance, the action being small
            Rmean = 0.5 * (rperi + rap)
            kwargs = {"tol": 0.0, **kwargs}
            return (
                _quadrature(
                    pot,
                    _JrSphericalIntegrandSmall,
                    0.0,
                    numpy.sqrt(Rmean - rperi),
                    args=(E, L, pot, rperi),
                    **kwargs,
                )[0]
                + _quadrature(
                    pot,
                    _JrSphericalIntegrandLarge,
                    0.0,
                    numpy.sqrt(rap - Rmean),
                    args=(E, L, pot, rap),
                    **kwargs,
                )[0]
            ) / numpy.pi
        if fixed_quad:
            return (
                integrate.fixed_quad(
                    _JrSphericalIntegrand,
                    rperi,
                    rap,
                    args=(E, L, pot),
                    n=10,
                    **kwargs,
                )[0]
                / numpy.pi
            )
        else:
            return (
                numpy.array(
                    integrate.quad(
                        _JrSphericalIntegrand,
                        rperi,
                        rap,
                        args=(E, L, pot),
                        **kwargs,
                    )
                )
            )[0] / numpy.pi

    def _calc_or(self, Rmean, rperi, rap, E, L, fixed_quad, pot=None, **kwargs):
        pot = self._2dpot if pot is None else pot
        Tr = 0.0
        if Rmean > rperi and not fixed_quad:
            Tr += numpy.array(
                _quadrature(
                    pot,
                    _TrSphericalIntegrandSmall,
                    0.0,
                    numpy.sqrt(Rmean - rperi),
                    args=(E, L, pot, rperi),
                    **kwargs,
                )
            )[0]
        elif Rmean > rperi and fixed_quad:
            Tr += integrate.fixed_quad(
                _TrSphericalIntegrandSmall,
                0.0,
                numpy.sqrt(Rmean - rperi),
                args=(E, L, pot, rperi),
                n=10,
                **kwargs,
            )[0]
        if Rmean < rap and not fixed_quad:
            Tr += numpy.array(
                _quadrature(
                    pot,
                    _TrSphericalIntegrandLarge,
                    0.0,
                    numpy.sqrt(rap - Rmean),
                    args=(E, L, pot, rap),
                    **kwargs,
                )
            )[0]
        elif Rmean < rap and fixed_quad:
            Tr += integrate.fixed_quad(
                _TrSphericalIntegrandLarge,
                0.0,
                numpy.sqrt(rap - Rmean),
                args=(E, L, pot, rap),
                n=10,
                **kwargs,
            )[0]
        Tr = 2.0 * Tr
        return 2.0 * numpy.pi / Tr

    def _calc_op(self, Or, Rmean, rperi, rap, E, L, fixed_quad, pot=None, **kwargs):
        pot = self._2dpot if pot is None else pot
        # Azimuthal period, in the inverse radius; an orbit whose pericentre
        # is the centre (a radial one) has no inner segment
        I = 0.0
        if Rmean > rperi > 0.0 and not fixed_quad:
            I += numpy.array(
                _quadrature(
                    pot,
                    _ISphericalIntegrandSmall,
                    0.0,
                    numpy.sqrt(1.0 / rperi - 1.0 / Rmean),
                    args=(E, L, pot, rperi),
                    **kwargs,
                )
            )[0]
        elif Rmean > rperi > 0.0 and fixed_quad:
            I += integrate.fixed_quad(
                _ISphericalIntegrandSmall,
                0.0,
                numpy.sqrt(1.0 / rperi - 1.0 / Rmean),
                args=(E, L, pot, rperi),
                n=10,
                **kwargs,
            )[0]
        if Rmean < rap and not fixed_quad:
            I += numpy.array(
                _quadrature(
                    pot,
                    _ISphericalIntegrandLarge,
                    0.0,
                    numpy.sqrt(1.0 / Rmean - 1.0 / rap),
                    args=(E, L, pot, rap),
                    **kwargs,
                )
            )[0]
        elif Rmean < rap and fixed_quad:
            I += integrate.fixed_quad(
                _ISphericalIntegrandLarge,
                0.0,
                numpy.sqrt(1.0 / Rmean - 1.0 / rap),
                args=(E, L, pot, rap),
                n=10,
                **kwargs,
            )[0]
        I *= 2 * L
        return I * Or / 2.0 / numpy.pi

    def _calc_long_asc(self, z, R, vtheta, phi, Lz, L):
        # 1 / tan i from the square root, which makes an orbit in the plane
        # of either direction of rotation the 0 / 0 that the convention below
        # handles
        sinu = z / R * Lz / numpy.sqrt(numpy.maximum(L**2.0 - Lz**2.0, 0.0))
        pindx = (sinu > 1.0) * (sinu < (1.0 + 10.0**-7.0))
        sinu[pindx] = 1.0
        pindx = (sinu < -1.0) * numpy.isfinite(sinu)
        sinu[pindx] = -1.0
        u = numpy.arcsin(sinu)
        vzindx = vtheta > 0.0
        u[vzindx] = numpy.pi - u[vzindx]
        # For non-inclined orbits, we set Omega=0 by convention
        u[True ^ numpy.isfinite(u)] = phi[True ^ numpy.isfinite(u)]
        return phi - u

    def _calc_angler(
        self, Or, r, Rmean, rperi, rap, E, L, vr, fixed_quad, pot=None, **kwargs
    ):
        pot = self._2dpot if pot is None else pot
        # Integrate only the active panel (small if r<Rmean else large) with
        # scipy; the lim==0 guards stay here. The quadrant assembly is shared
        # with the backend via _assemble_angler (xp.where; on numpy scalars this
        # is byte-identical to the original if/else). The inactive panel slot is
        # discarded by the r<Rmean select inside _assemble_angler.
        if r < Rmean:
            if r > rperi and not fixed_quad:
                wr = (
                    Or
                    * _quadrature(
                        pot,
                        _TrSphericalIntegrandSmall,
                        0.0,
                        numpy.sqrt(r - rperi),
                        args=(E, L, pot, rperi),
                        **kwargs,
                    )[0]
                )
            elif r > rperi and fixed_quad:
                wr = (
                    Or
                    * integrate.fixed_quad(
                        _TrSphericalIntegrandSmall,
                        0.0,
                        numpy.sqrt(r - rperi),
                        args=(E, L, pot, rperi),
                        n=10,
                        **kwargs,
                    )[0]
                )
            else:
                wr = 0.0
            wr_small_raw, wr_large_raw = wr, 0.0
        else:
            if r < rap and not fixed_quad:
                wr = (
                    Or
                    * _quadrature(
                        pot,
                        _TrSphericalIntegrandLarge,
                        0.0,
                        numpy.sqrt(rap - r),
                        args=(E, L, pot, rap),
                        **kwargs,
                    )[0]
                )
            elif r < rap and fixed_quad:
                wr = (
                    Or
                    * integrate.fixed_quad(
                        _TrSphericalIntegrandLarge,
                        0.0,
                        numpy.sqrt(rap - r),
                        args=(E, L, pot, rap),
                        n=10,
                        **kwargs,
                    )[0]
                )
            else:
                wr = 0.0
            wr_small_raw, wr_large_raw = 0.0, wr
        return self._assemble_angler(numpy, r, Rmean, vr, wr_small_raw, wr_large_raw)

    def _calc_anglez(
        self,
        Or,
        Op,
        ar,
        z,
        r,
        Rmean,
        rperi,
        rap,
        E,
        L,
        Lz,
        vr,
        vtheta,
        phi,
        fixed_quad,
        pot=None,
        **kwargs,
    ):
        pot = self._2dpot if pot is None else pot
        psi = self._calc_psi(z, r, L, Lz, vtheta, phi)
        # Calculate dSr/dL
        dpsi = Op / Or * 2.0 * numpy.pi  # this is the full I integral
        if r < Rmean:
            # in the inverse radius; nothing swept from a pericentre at the
            # centre (a radial orbit) or from the point itself
            if rperi == 0.0 or r == rperi:
                wz = 0.0
            elif not fixed_quad:
                wz = (
                    L
                    * _quadrature(
                        pot,
                        _ISphericalIntegrandSmall,
                        0.0,
                        numpy.sqrt(1.0 / rperi - 1.0 / r),
                        args=(E, L, pot, rperi),
                        **kwargs,
                    )[0]
                )
            elif fixed_quad:
                wz = (
                    L
                    * integrate.fixed_quad(
                        _ISphericalIntegrandSmall,
                        0.0,
                        numpy.sqrt(1.0 / rperi - 1.0 / r),
                        args=(E, L, pot, rperi),
                        n=10,
                        **kwargs,
                    )[0]
                )
            if vr < 0.0:
                wz = dpsi - wz
        else:
            if numpy.sqrt(rap - r) == 0.0:
                wz = 0.0
            elif not fixed_quad:
                wz = (
                    L
                    * _quadrature(
                        pot,
                        _ISphericalIntegrandLarge,
                        0.0,
                        numpy.sqrt(1.0 / r - 1.0 / rap),
                        args=(E, L, pot, rap),
                        **kwargs,
                    )[0]
                )
            elif fixed_quad:
                wz = (
                    L
                    * integrate.fixed_quad(
                        _ISphericalIntegrandLarge,
                        0.0,
                        numpy.sqrt(1.0 / r - 1.0 / rap),
                        args=(E, L, pot, rap),
                        n=10,
                        **kwargs,
                    )[0]
                )
            if vr < 0.0:
                wz = dpsi / 2.0 + wz
            else:
                wz = dpsi / 2.0 - wz
        # Add everything
        wz = -wz + psi + Op / Or * ar
        return wz


def _JrSphericalIntegrand(r, E, L, pot):
    """The J_r integrand, sqrt(2 [E - Phi_eff(r)]); with a relative effective
    potential, E is the energy above the circular orbit's"""
    if isinstance(pot, _RelativeEffectivePotential):
        return numpy.sqrt(2.0 * (E - pot(r)))
    return numpy.sqrt(2.0 * (E - _evaluateplanarPotentials(pot, r)) - L**2.0 / r**2.0)


def _JrSphericalIntegrandSmall(t, E, L, pot, rperi):
    """The J_r integrand in r = r_peri + t^2, relative to the circular orbit;
    the radicand is clipped at zero, where round-off next to the turning
    point would otherwise take it negative (harmless here: nothing divides)"""
    r = rperi + t**2.0
    return 2.0 * t * numpy.sqrt(numpy.fmax(2.0 * (E - pot(r)), 0.0))


def _JrSphericalIntegrandLarge(t, E, L, pot, rap):
    """The J_r integrand in r = r_ap - t^2, relative to the circular orbit"""
    r = rap - t**2.0
    return 2.0 * t * numpy.sqrt(numpy.fmax(2.0 * (E - pot(r)), 0.0))


def _TrSphericalIntegrandSmall(t, E, L, pot, rperi):
    r = rperi + t**2.0  # part of the transformation
    return 2.0 * t / _JrSphericalIntegrand(r, E, L, pot)


def _TrSphericalIntegrandLarge(t, E, L, pot, rap):
    r = rap - t**2.0  # part of the transformation
    return 2.0 * t / _JrSphericalIntegrand(r, E, L, pot)


def _ISphericalIntegrandSmall(s, E, L, pot, rperi):
    """The azimuthal integrand dr / (r^2 v_r) = du / v_r in the inverse
    radius u = 1 / r, inner segment, with u = 1 / r_peri - s^2 to remove
    the turning point's square root: regular whatever the orbit, where the
    integrand in r = r_peri + t^2 is peaked at the pericentre of a nearly
    radial orbit, within a fraction (r_peri / r_ap)^(1/4) of its range"""
    r = 1.0 / (1.0 / rperi - s**2.0)
    return 2.0 * s / _JrSphericalIntegrand(r, E, L, pot)


def _ISphericalIntegrandLarge(s, E, L, pot, rap):
    """The azimuthal integrand du / v_r in the inverse radius, outer
    segment, with u = 1 / r_ap + s^2"""
    r = 1.0 / (1.0 / rap + s**2.0)
    return 2.0 * s / _JrSphericalIntegrand(r, E, L, pot)


def _rapRperiAxiEq(R, E, L, pot):
    """The vr=0 equation that needs to be solved to find apo- and pericenter"""
    if isinstance(pot, _RelativeEffectivePotential):
        # E is the energy above the circular orbit's
        return E - pot(R)
    return E - _evaluateplanarPotentials(pot, R) - L**2.0 / 2.0 / R**2.0


def _rapRperiAxiFindStart(R, E, L, pot, rap=False, startsign=1.0):
    """
    Find adequate start or end points to solve for rap and rperi

    Parameters
    ----------
    R : float
        Galactocentric radius
    E : float
        energy
    L : float
        angular momentum
    pot : Potential object or a combined potential formed using addition (pot1+pot2+…)
        Potential
    rap : bool, optional
        if True, find the rap end-point (default is False)
    startsign : float, optional
        set to -1 if the function is not positive (due to gamma in the modified adiabatic approximation) (default is 1.0)

    Returns
    -------
    float
        rstart or rend

    Notes
    -----
    - 2010-12-01 - Written - Bovy (NYU)
    """
    if rap:
        rtry = 2.0 * R
    else:
        rtry = R / 2.0
    # the search for the pericentre gives up, and the pericentre is the
    # centre, below this fraction of the radius (the centrifugal barrier of a
    # nearly radial small orbit can sit far below any fixed radius)
    floor = 10.0**-12.0 * R
    checked_bound = False
    while startsign * _rapRperiAxiEq(rtry, E, L, pot) > 0.0 and rtry > floor:
        if rap:
            if rtry > 100.0 * R and not checked_bound:
                # far beyond the radius: an apocentre exists only if the
                # radial equation turns negative far out, that is, if the
                # orbit is bound. Asked at infinity, where galpy's potentials
                # give their finite or infinite limit; a potential that
                # gives nothing usable there (NaN, or an error) is asked at
                # 1e8 times the radius instead, and one that gives nothing
                # there either leaves the decision to the cap below
                checked_bound = True
                for rfar in (numpy.inf, 10.0**8.0 * R):
                    with numpy.errstate(all="ignore"):
                        try:
                            far = startsign * _rapRperiAxiEq(rfar, E, L, pot)
                        except Exception:
                            far = numpy.nan
                    if numpy.isnan(far):
                        continue
                    if far >= 0.0:
                        raise UnboundError("Orbit seems to be unbound")
                    break
            if rtry > 10.0**12.0 * R:  # pragma: no cover
                raise UnboundError("Orbit seems to be unbound")
            rtry *= 2.0
        else:
            rtry /= 2.0
    if rtry < floor:
        return 0.0
    return rtry

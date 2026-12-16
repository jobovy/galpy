###############################################################################
#   actionAngle: a Python module to calculate  actions, angles, and frequencies
#
#      class: actionAngleVerticalInverse
#
#             Calculate (x,v) coordinates for a one-dimensional potential
#             given actions-angle coordinates
#
###############################################################################
import copy
import warnings
from functools import wraps

import numpy
from matplotlib import cm, gridspec, pyplot
from matplotlib.ticker import NullFormatter
from numpy.polynomial import chebyshev, polynomial
from scipy import integrate, interpolate, ndimage, optimize

from ..backend import (
    as_numpy,
    asarray_on_device,
    at_least_float64,
    backend,
    concretely_true,
    device_of,
    get_namespace,
    match_input_dtype,
    to_host,
    use,
)
from ..backend._namespaces import has_concrete_truth_value, stop_gradient
from ..backend.interpolate import eval_ppoly, spline_to_ppoly
from ..backend.interpolate import map_coordinates as _backend_map_coordinates
from ..backend.optimize import brentq as _backend_brentq
from ..potential import evaluatelinearForces, evaluatelinearPotentials
from ..potential.linearPotential import _evaluatelinearx2derivs
from ..potential.Potential import (
    _check_potential_list_and_deprecate,
    _pot_grad_namespace,
)
from ..util import conversion, galpyWarning
from ..util._hermite import (
    LinearHermite,
    cell_cubic_second,
    quintic_hermite_coeffs,
    quintic_hermite_spline,
)
from .actionAngleInverseUtil import _chunked, _harmonics_xp, _sdot

if conversion._APY_LOADED:
    from astropy import units

from ..util import plot as plot
from .actionAngleHarmonic import actionAngleHarmonic
from .actionAngleHarmonicInverse import actionAngleHarmonicInverse
from .actionAngleInverse import actionAngleInverse
from .actionAngleVertical import actionAngleVertical

# Nodes/weights for composite 10-point Gauss-Legendre quadrature (used per
# interval of the chi mesh in the exact-point-transformation construction;
# the error per panel is O((pi/nchi)^20), i.e., machine precision)
_GLX, _GLW = numpy.polynomial.legendre.leggauss(10)
# Gauss-Newton iterations of the backend anomaly-map fit from D = 0: resolved
# tori converge in <= 4, an under-resolved one (mm_npt too small) in ~11
_MM_GN_ITERS = 14


_LEGACY_BACKEND_MSG = (
    "actionAngleVerticalInverse's legacy construction (momentum_matched=False "
    "or use_pointtransform) is numpy-only and cannot take a potential with "
    "jax/torch parameters; use the default momentum-matched map for that."
)


class _SplineXP:
    """A scipy UnivariateSpline that also evaluates jax/torch inputs, natively
    through its piecewise-polynomial form (numpy inputs call the spline)."""

    def __init__(self, spl):
        self._spl = spl
        self._pp = None

    def __call__(self, x):
        xp = get_namespace(x)
        if xp is numpy:
            return self._spl(x)
        if self._pp is None:
            self._pp = spline_to_ppoly(self._spl)
        return eval_ppoly(xp, *self._pp, xp.asarray(x) * 1.0)


def _plot_on_numpy(method):
    """Plotting is host-side (matplotlib): its diagnostics are computed on numpy,
    with any backend-array argument brought over."""

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        # a family built on a backend plots from its numpy copies
        host, self._mm_host = getattr(self, "_mm_host", False), True
        try:
            with use("numpy", force=True):
                return method(self, *(as_numpy(a) for a in args), **kwargs)
        finally:
            self._mm_host = host

    return wrapper


def _mm_kernel(xp, tau, j, D, dDdj, K, dKdj):
    """Position, momentum, and angle at anomalies tau on the torus of action j,
    from the momentum-matched tables (D, dD/dj, K, dK/dj); see
    actionAngleVerticalInverse._mm_eval_tau for the relations. Shared by the
    numpy path (which reuses the intermediates for the angle's tau-derivative)
    and the jax/torch path.

    numpy computes the momentum as 2 J sin^2(eta) eta' / (xmax sin tau) off the
    turning points and 0 on them (byte-identical to the original). A backend
    uses 2 J sin(eta) eta' r / xmax with r = sin(eta) / sin(tau) in a form that
    is regular everywhere, so that its autodiff derivative is right at and next
    to a turning point (where sin(tau) is 0 or ~1e-16 and the plain ratio's
    derivative cancels catastrophically): with eta = tau + delta,
    r = cos(delta) + cos(tau) sinc(delta) q, where q = delta / sin(tau) =
    sum_m D_m sin(m tau) / sin(tau) is, for even m, the cosine series
    2 sum_{odd l < m} cos(l tau).
    """
    ms = asarray_on_device(xp, 2.0 * numpy.arange(1, D.shape[-1] + 1), device_of(tau))
    smt, cmt = _harmonics_xp(xp, tau, ms, pointwise=True)
    if xp is numpy:
        # the tables broadcast against the anomalies, one row per anomaly
        # for many tori (as in _mm_eval_tau)
        j, K, dKdj = (numpy.broadcast_to(t, tau.shape) for t in (j, K, dKdj))
        dot = _sdot
    else:
        # one torus: a matrix product; many (one row per anomaly): row sums
        def dot(A, B):
            return A @ B if B.ndim == 1 else xp.sum(A * B, axis=-1)

    eta = tau + dot(smt, D)
    deta = 1.0 + dot(cmt, ms * D)
    detadj = dot(smt, dDdj)
    xmax = xp.sqrt(K * j)
    dxmaxdj = (K + j * dKdj) / (2.0 * xmax)
    se, ce = xp.sin(eta), xp.cos(eta)
    st, ct = xp.sin(tau), xp.cos(tau)
    x = -xmax * ct
    nz = st != 0.0
    if xp is numpy:
        p = numpy.zeros_like(tau)
        p[nz] = 2.0 * j[nz] * se[nz] ** 2.0 * deta[nz] / (xmax[nz] * st[nz])
    else:
        delta = dot(smt, D)
        nh = D.shape[-1]
        ls = asarray_on_device(xp, 2.0 * numpy.arange(nh) + 1.0, device_of(tau))
        tail = asarray_on_device(
            xp, 2.0 * numpy.triu(numpy.ones((nh, nh))), device_of(tau)
        )
        tD = tail @ D if D.ndim == 1 else D @ xp.permute_dims(tail, (1, 0))
        q = dot(xp.cos(tau[:, None] * ls[None, :]), tD)
        small = xp.abs(delta) < 0.1
        d2 = delta**2.0
        dsafe = xp.where(small, 1.0, delta)
        sinc = xp.where(
            small,
            1.0 - d2 / 6.0 * (1.0 - d2 / 20.0 * (1.0 - d2 / 42.0 * (1.0 - d2 / 72.0))),
            xp.sin(dsafe) / dsafe,
        )
        p = 2.0 * j * se * deta * (xp.cos(delta) + ct * sinc * q) / xmax
    angle = (
        eta - se * ce + 2.0 * j * se**2.0 * detadj + p * dxmaxdj * ct - 0.5 * numpy.pi
    )
    return x, p, angle, (ms, smt, cmt, deta, detadj, xmax, dxmaxdj, se, ce, st, ct, nz)


class actionAngleVerticalInverse(actionAngleInverse):
    """Inverse action-angle formalism for one dimensional systems.

    .. note::
       The default momentum-matched map is built and evaluated natively under
       jax/torch, differentiable in the action, the angles, and the potential's
       parameters. The legacy modes (``momentum_matched=False`` or a point
       transformation) evaluate natively too (differentiable in the action and
       the angles), but are built on numpy, so they cannot take a potential with
       jax/torch parameters.
    """

    def __init__(
        self,
        pot=None,
        Es=None,
        zmax=None,
        nE=33,
        nta=128,
        setup_interp=False,
        use_pointtransform=False,
        pt_deg=7,
        pt_nxa=301,
        exact_pt_spl_deg=5,
        pt_only=False,
        maxiter=100,
        angle_tol=1e-12,
        bisect=False,
        momentum_matched=True,
        mm_npt=40,
        mm_nta=None,
        **kwargs,
    ):
        """
        Initialize an actionAngleVerticalInverse object

        Parameters
        ----------
        pot : Potential object or a combined potential formed using addition (pot1+pot2+…)
            a linearPotential/verticalPotential or a combined potential formed using addition (pot1+pot2+…)
        Es : numpy.ndarray, optional
            energies of the orbits to map the tori for, will be forcibly sorted (needs to be a dense grid when setting up the object for interpolation with setup_interp=True); default: [0.1, 0.3] when zmax is not given
        zmax : float or Quantity, optional
            alternative to Es: maximum height of the largest torus; the nE tori then run from the orbit at rest at the potential's minimum to the torus that reaches zmax, spaced uniformly in the speed with which they cross the midplane (in sqrt(E - Phi(0))), so that with setup_interp=True every torus that stays below zmax is available; cannot be combined with Es
        nE : int, optional
            number of tori between zero and zmax (only used when zmax is given)
        nta : int
            number of auxiliary angles to sample the torus at when mapping the torus (in the momentum-matched mode this only sets the default of mm_nta)
        setup_interp : bool
            if True, setup interpolation grids that allow any torus within the E range to be accessed through interpolation
        use_pointtransform : bool or str
            if True, use a point transformation to improve the accuracy of the mapping; use "exact" to solve for the point transformation that makes the torus exactly a harmonic-oscillator torus by solving an ordinary differential equation (rather than using a polynomial approximation)
        pt_deg : int
            degree of the point transformation polynomial (not used when use_pointtransform == "exact")
        pt_nxa : int
            number of points to use in the point transformation
        exact_pt_spl_deg : int
            degree of the spline used to represent the exact point transformation (only used when use_pointtransform == "exact")
        pt_only : bool
            if True, evaluate the inverse transformation using the exact point transformation alone, skipping the generating-function mapping, which is the identity for a perfect point transformation (only allowed when use_pointtransform == "exact"); the mapping coefficients are still computed at setup as a diagnostic of the accuracy of the point transformation and a warning is issued if they are not small
        maxiter : int
            maximum number of iterations of root-finding algorithms
        angle_tol : float
            tolerance for angle root-finding (f(x) is within tol of desired value)
        bisect : bool
            if True, use simple bisection for root-finding, otherwise first try Newton-Raphson (mainly useful for testing the bisection fallback)
        momentum_matched : bool
            if True (default), evaluate through the momentum-matched canonical map: the auxiliary torus carries the same action, corresponding points are those that have swept the same cumulative action, and the amplitude is stored as K = xmax^2/J. This is the same construction the spherical and Staeckel inverses use. Set to False to use the older evaluation instead. The canonical map is itself a point transformation, so it is not used when use_pointtransform is set, in which case the older evaluation runs; it works for any number of energies, down to a single torus, and always interpolates between the grid tori; setup_interp=True then only provides E(J) and J(E), from the same Hermite energy interpolant that the frequency derives from.
        mm_npt : int
            number of (even) harmonics of the momentum-matched anomaly map; the reconstruction converges spectrally in this, reaching round-off (~1e-13) at the default for tori within a few scale heights of the midplane (~1e-8 at 20); tori reaching further need more, growing as xmax over the scale height, and a warning is raised when the default does not suffice (only used when momentum_matched is True)
        mm_nta : int, optional
            number of anomaly samples per torus used to fit the momentum-matched anomaly map and to compute the torus's action and frequency; must exceed 4 * mm_npt for the samples to resolve the map's highest harmonic; default is 2 * nta, raised to 8 * mm_npt if that is larger (only used when momentum_matched is True)

        Notes
        -----
        - 2018-04-11 - Started - Bovy (UofT)
        - 2026-08-30 - Added the momentum-matched canonical map - Bovy (UofT)
        """
        # A forced backend, or a potential with jax/torch parameters, builds the
        # momentum-matched family natively (differentiable in those parameters)
        if backend() != "numpy":
            xp_bk = get_namespace()
        else:
            xp_bk = None if pot is None else _pot_grad_namespace(pot, any_backend=True)
        if xp_bk is not None and (not momentum_matched or use_pointtransform):
            # the legacy construction is numpy-only: under a forced backend it
            # runs on numpy (its evaluation is native); it cannot take a
            # potential with jax/torch parameters
            if backend() == "numpy" or _pot_grad_namespace(pot, any_backend=True):
                raise NotImplementedError(_LEGACY_BACKEND_MSG)
            args = {
                k: v
                for k, v in locals().items()
                if k not in ("self", "kwargs", "xp_bk")
            }
            with use("numpy", force=True):
                return self.__init__(**args, **kwargs)
        actionAngleInverse.__init__(self, **kwargs)
        if pot is None:  # pragma: no cover
            raise OSError("Must specify pot= for actionAngleVerticalInverse")
        self._pot = _check_potential_list_and_deprecate(pot)
        self._aAV = actionAngleVertical(pot=self._pot)
        # Compute action, frequency, and xmax for each energy
        self._zmax_grid = None
        if zmax is not None:
            if Es is not None:
                raise ValueError("Specify the tori through Es= or zmax=, not both")
            # the tori between rest and the one that reaches zmax, uniform in
            # the midplane speed sqrt(2 [E - Phi(0)]): several times more
            # accurate between the tori of a disk's potential than uniform
            # heights or energies
            zmax = conversion.parse_length(zmax, ro=self._ro)
            u2 = numpy.linspace(0.0, 1.0, nE) ** 2
            if xp_bk is not None:
                # the energies are computed in the backend construction,
                # differentiable in the potential's parameters
                self._zmax_grid = (zmax, u2)
            else:
                Phi0, Phimax = (
                    evaluatelinearPotentials(self._pot, z, use_physical=False)
                    for z in (0.0, zmax)
                )
                Es = Phi0 + (Phimax - Phi0) * u2
        elif Es is None:
            Es = [0.1, 0.3]
        if self._zmax_grid is None:
            self._Es = numpy.sort(
                as_numpy(
                    conversion._parse_grid_quantity(
                        to_host(Es), conversion.parse_energy, vo=self._vo
                    )
                )
            )
            self._nE = len(self._Es)
        else:  # filled in by the construction when concrete
            self._Es = None
            self._nE = nE
        self._mm_bk = None
        if xp_bk is not None:
            self._nta = nta
            self._maxiter = maxiter
            self._angle_tol = angle_tol
            self._bisect = bisect
            self._momentum_matched = True
            mm_nta = self._mm_setup_checks(nta, pt_only, mm_npt, mm_nta)
            self._init_mm_backend(xp_bk, mm_npt, mm_nta)
            self._mm_setup_interp(setup_interp)
            return None
        # the actions, frequencies and turning points of all tori at once,
        # from the forward transformation; a torus at the potential's minimum
        # (J = 0) takes the harmonic limit's frequency from a torus a
        # round-off above it, which the forward transformation resolves
        Phi0 = evaluatelinearPotentials(self._pot, 0.0, use_physical=False)
        dE0 = self._Es - Phi0
        zero = dE0 < 1e-14
        js = numpy.zeros(self._nE)
        Omegas = numpy.empty(self._nE)
        xmaxs = numpy.zeros(self._nE)
        if numpy.any(~zero):
            vs = numpy.sqrt(2.0 * dE0[~zero])
            js[~zero], Omegas[~zero] = self._aAV.actionsFreqs(numpy.zeros_like(vs), vs)
            xmaxs[~zero] = self._aAV._points(numpy.zeros_like(vs), vs)[3]
        if numpy.any(zero):
            Omegas[zero] = self._aAV.actionsFreqs(
                0.0, numpy.sqrt(2.0e-12 * (1.0 + numpy.fabs(Phi0)))
            )[1][0]
        self._js = js
        self._Omegas = Omegas
        self._xmaxs = xmaxs
        # Set harmonic-oscillator frequencies == frequencies
        self._OmegaHO = copy.copy(Omegas)
        # The following work properly for arrays of omega
        self._hoaa = actionAngleHarmonic(omega=self._OmegaHO)
        self._hoaainv = actionAngleHarmonicInverse(omega=self._OmegaHO)
        self._nta = nta
        self._maxiter = maxiter
        self._angle_tol = angle_tol
        self._bisect = bisect
        # The zero-energy torus is the harmonic oscillator at the midplane,
        # whose frequency is sqrt(Phi''(0)), rather than the first torus's
        # frequency, which is off by O(J_1) and would spoil everything
        # interpolated through the bottom of the grid.
        if numpy.any(self._Es < 1e-10):
            omega0 = numpy.sqrt(_evaluatelinearx2derivs(self._pot, 0.0))
            self._OmegaHO[self._Es < 1e-10] = omega0
            self._Omegas[self._Es < 1e-10] = omega0
        # The momentum-matched canonical map replaces the evaluation rather
        # than adding to it: it needs only each torus's turning point and its
        # action and frequency, which its own sweep of the torus gives
        # spectrally, so none of the auxiliary-angle machinery below (the
        # angle grid, the S_n fits, the point transformation) is built for it.
        # The map is itself a point transformation, so asking for one
        # explicitly selects the older evaluation.
        self._momentum_matched = momentum_matched and not use_pointtransform
        if self._momentum_matched:
            bad = (self._xmaxs < 0.0) | ~numpy.isfinite(self._js)
            if numpy.any(bad):
                raise RuntimeError(
                    "The turning point could not be found for energies: {}".format(
                        ", ".join(f"{E:g}" for E in self._Es[bad])
                    )
                )
            mm_nta = self._mm_setup_checks(nta, pt_only, mm_npt, mm_nta)
            self._setup_momentum_matched_family(mm_npt=mm_npt, mm_nta=mm_nta)
            self._mm_setup_interp(setup_interp)
            return None
        if (
            isinstance(use_pointtransform, str)
            and use_pointtransform.lower() == "exact"
        ):
            self._pt_exact = True
            self._exact_pt_spl_deg = exact_pt_spl_deg
            self._pt_only = pt_only
            self._setup_pointtransform(pt_deg, pt_nxa)
        elif use_pointtransform and pt_deg > 1:
            if pt_only:
                raise ValueError(
                    'pt_only=True is only supported for use_pointtransform="exact"'
                )
            self._pt_exact = False
            self._pt_only = False
            self._exact_pt_spl_deg = None
            self._setup_pointtransform(pt_deg - (1 - pt_deg % 2), pt_nxa)  # make odd
        else:
            if pt_only:
                raise ValueError(
                    'pt_only=True is only supported for use_pointtransform="exact"'
                )
            # Setup identity point transformation
            self._pt_exact = False
            self._pt_only = False
            self._exact_pt_spl_deg = None
            self._pt_deg = 1
            self._pt_nxa = pt_nxa
            self._pt_xmaxs = self._xmaxs
            self._pt_coeffs = numpy.zeros((self._nE, 2))
            self._pt_coeffs[:, 1] = 1.0
            self._pt_deriv_coeffs = numpy.ones((self._nE, 1))
            self._pt_deriv2_coeffs = numpy.zeros((self._nE, 1))
        # Extra keyword arguments to pass to _anglea, _ja, ... for the exact
        # point transformation (which the polynomial evaluation doesn't need);
        # for the exact point transformation, the positional ptcoeffs-style
        # arguments of those functions instead carry the (possibly fractional)
        # row index of each point's torus in the grid
        self._pt_eval_kwargs = (
            dict(
                pt_exact=True,
                pt_filtered=self._pt_filtered,
                pt_nmesh=self._pt_nmesh,
                pt_spl_deg=self._exact_pt_spl_deg,
            )
            if self._pt_exact
            else dict()
        )
        # Now map all tori
        self._thetaa = numpy.linspace(0.0, 2.0 * numpy.pi * (1.0 - 1.0 / nta), nta)
        self._xgrid = self._create_xgrid()
        self._ja = _ja(
            self._xgrid,
            self._Egrid,
            self._pot,
            self._omegagrid,
            self._ptcoeffsgrid,
            self._ptderivcoeffsgrid,
            self._xmaxgrid,
            self._ptxmaxgrid,
            **self._pt_eval_kwargs,
        )
        self._djadj = (
            _djadj(
                self._xgrid,
                self._Egrid,
                self._pot,
                self._omegagrid,
                self._ptcoeffsgrid,
                self._ptderivcoeffsgrid,
                self._ptderiv2coeffsgrid,
                self._xmaxgrid,
                self._ptxmaxgrid,
                **self._pt_eval_kwargs,
            )
            * numpy.atleast_2d(self._Omegas / self._OmegaHO).T
        )  # In case not 1!
        self._djadj[self._js < 1e-10] = 1.0  # J = 0 special case
        # The mean of the auxiliary action over the auxiliary-angle grid is
        # the action of the POINT-TRANSFORMED torus, J^A = (1/2pi) times the
        # loop integral of v^A dx^A (the harmonic action-angle map is
        # canonical, so the mean over a regular grid in theta^A is that
        # integral, to spectral accuracy).  It is the base the Fourier structure below is built
        # on, and it is the torus's actual action only when the
        # transformation conserves the action: the identity and the exact
        # one do, a polynomial one in the v^A = v / pi' gauge used here does
        # not (4e-4 relative at degree 7, growing with energy).  The
        # difference has a closed form, J^A - J = (1/2pi) Int v (pi'^-2 - 1)
        # dx around the torus, computed here by quadrature from the potential and the fitted
        # transformation, so that _js is the actual action in every mode
        # (without a transformation the mean is the more accurate estimate
        # of it) and the internal base is _js + _jaoffset everywhere below.
        self._jaoffset = self._pt_action_offset(use_pointtransform)
        self._js = numpy.nanmean(self._ja, axis=1) - self._jaoffset
        # Store better approximation to Omega
        self._Omegas_orig = copy.copy(self._Omegas)
        self._Omegas /= numpy.nanmean(self._djadj, axis=1)
        # Compute Fourier expansions
        self._nforSn = numpy.arange(self._ja.shape[1] // 2 + 1)
        self._nSn = (
            numpy.real(
                numpy.fft.rfft(
                    self._ja - numpy.atleast_2d(numpy.nanmean(self._ja, axis=1)).T,
                    axis=1,
                )
            )[:, 1:]
            / self._ja.shape[1]
        )
        self._dSndJ = (
            numpy.real(
                numpy.fft.rfft(
                    self._djadj / numpy.atleast_2d(numpy.nanmean(self._djadj, axis=1)).T
                    - 1.0,
                    axis=1,
                )
            )[:, 1:]
            / self._ja.shape[1]
        )
        # Interpolation of small, noisy coeffs doesn't work, so set to zero
        if setup_interp:
            self._nSn[numpy.fabs(self._nSn) < 1e-16] = 0.0
            self._dSndJ[numpy.fabs(self._dSndJ) < 1e-15] = 0.0
        self._dSndJ /= numpy.atleast_2d(self._nforSn)[:, 1:]
        self._nforSn = self._nforSn[1:]
        self._js[self._Es < 1e-10] = 0.0
        self._nSn[self._js < 1e-10] = 0.0
        self._dSndJ[self._js < 1e-10] = 0.0
        # When evaluating using the point transformation only, the computed
        # mapping coefficients serve as a diagnostic of the accuracy of the
        # point transformation: they should all be close to zero
        if self._pt_exact and self._pt_only:
            relnSn = numpy.nanmax(numpy.fabs(self._nSn)) / numpy.nanmax(
                numpy.fabs(self._js) + 1e-15
            )
            maxdSndJ = numpy.nanmax(numpy.fabs(self._dSndJ))
            if relnSn > 1e-8 or maxdSndJ > 1e-8:
                warnings.warn(
                    "Point transformation is not accurate enough for pt_only=True evaluation: the generating-function mapping that pt_only skips is not negligible (max |nSn|/max J = {:.2e}, max |dSndJ| = {:.2e}); increase pt_nxa or use pt_only=False".format(
                        relnSn, maxdSndJ
                    ),
                    galpyWarning,
                )
        # Check the units
        self._check_consistent_units()
        # Setup interpolation if requested
        if setup_interp:
            self._interp = True
            self._setup_interp()
        else:
            self._interp = False
        return None

    def _mm_setup_checks(self, nta, pt_only, mm_npt, mm_nta):
        """The momentum-matched mode's settings and argument checks; returns
        mm_nta (its default filled in)."""
        if pt_only:
            raise ValueError(
                'pt_only=True is only supported for use_pointtransform="exact"'
            )
        self._pt_exact = False
        self._pt_only = False
        self._pt_deg = 1
        self._check_consistent_units()
        if mm_nta is None:
            return max(2 * nta, 8 * mm_npt)
        if mm_nta <= 4 * mm_npt:
            # the map's highest harmonic is 2 mm_npt, which mm_nta uniform
            # samples only resolve below their Nyquist harmonic mm_nta / 2
            raise ValueError(
                "mm_nta must exceed 4 * mm_npt for the anomaly samples to resolve the map's harmonics"
            )
        return mm_nta

    def _mm_setup_interp(self, setup_interp):
        self._interp = bool(setup_interp)
        if self._interp:
            # the family interpolates on its own; these only serve J(E) and
            # E(J) at energies between the grid tori, from the same Hermite
            # energy interpolant whose derivative is the frequency, so that E,
            # J, and Freqs agree exactly
            self._E_ip = self._mm_E_dispatch
            self.J = self._mm_J_of_E_dispatch

    def _pt_action_offset(self, use_pointtransform):
        """
        The offset between the point-transformed action J^A = <j^A> and the
        torus's actual action J, for every torus of the grid, in closed
        form.

        Because (x^A, v^A) -> (j^A, theta^A) is the harmonic action-angle
        map, 2 pi <j^A> is the loop integral of v^A dx^A = v pi'^-2 dx, so

            J^A - J = (1 / 2 pi) Int v(x) [pi'(x^A)^-2 - 1] dx ,

        a quadrature along the torus from the potential and the fitted
        transformation alone.  It vanishes for the identity and for the
        exact point transformation (v / pi' is then exactly the harmonic
        velocity), so it is only computed for a polynomial one.

        Parameters
        ----------
        use_pointtransform : bool or str
            The constructor's use_pointtransform.

        Returns
        -------
        numpy.ndarray
            J^A - J for each torus (zeros without a polynomial point
            transformation).

        Notes
        -----
        - 2026-09-18 - Written - Bovy (UofT)
        """
        offset = numpy.zeros(self._nE)
        if not use_pointtransform or self._pt_exact:
            return offset
        for ii in range(self._nE):
            if self._js[ii] <= 0.0:
                continue
            E, xmax, ptxmax = self._Es[ii], self._xmaxs[ii], self._pt_xmaxs[ii]
            c, dc = self._pt_coeffs[ii], self._pt_deriv_coeffs[ii]

            def integrand(u):
                # u = x^A / ptxmax on [-1, 1]; x = pi(x^A); dx = pi' dx^A
                x = polynomial.polyval(u, c) * xmax
                piprime = polynomial.polyval(u, dc) * xmax / ptxmax
                v = numpy.sqrt(
                    max(
                        2.0
                        * (
                            E
                            - evaluatelinearPotentials(self._pot, x, use_physical=False)
                        ),
                        0.0,
                    )
                )
                return v * (piprime**-2.0 - 1.0) * polynomial.polyval(u, dc) * xmax

            offset[ii] = (
                integrate.quad(
                    integrand, -1.0, 1.0, limit=200, epsabs=1e-13, epsrel=1e-12
                )[0]
                / numpy.pi
            )
        return offset

    def _setup_pointtransform(self, pt_deg, pt_nxa):
        # Setup a point transformation for each torus
        self._pt_deg = pt_deg
        self._pt_nxa = pt_nxa
        self._pt_xmaxs = numpy.sqrt(2.0 * self._js / self._OmegaHO)
        if self._pt_exact:
            return self._setup_pointtransform_exact(pt_nxa)
        xamesh = numpy.linspace(-1.0, 1.0, pt_nxa)
        self._pt_coeffs = numpy.empty((self._nE, pt_deg + 1))
        self._pt_deriv_coeffs = numpy.empty((self._nE, pt_deg))
        self._pt_deriv2_coeffs = numpy.empty((self._nE, pt_deg - 1))
        for ii in range(self._nE):
            if self._js[ii] < 1e-10:  # Just use identity for small J
                self._pt_coeffs[ii] = 0.0
                self._pt_coeffs[ii, 1] = 1.0
                self._pt_deriv_coeffs[ii] = 1.0
                self._pt_deriv2_coeffs[ii] = 0.0
                self._pt_xmaxs[ii] = self._xmaxs[ii] + 1e-10  # avoid /0
                coeffs = self._pt_coeffs[ii]  # to start next fit
                continue
            Ea = self._js[ii] * self._OmegaHO[ii]

            # Function to optimize with least squares: p-p
            def opt_func(coeffs):
                # constraints: symmetric, maps [-1,1] --> [-1,1]
                ccoeffs = numpy.zeros(pt_deg + 1)
                ccoeffs[1] = 1.0
                ccoeffs[3::2] = coeffs
                ccoeffs /= chebyshev.chebval(1, ccoeffs)
                pt = chebyshev.Chebyshev(ccoeffs)
                xmesh = pt(xamesh) * self._xmaxs[ii]
                # Compute v from (E,xmesh)
                v2mesh = 2.0 * (
                    self._Es[ii]
                    - evaluatelinearPotentials(self._pot, xmesh, use_physical=False)
                )
                v2mesh[v2mesh < 0.0] = 0.0
                vmesh = numpy.sqrt(v2mesh)
                # Compute v from va = 2(E-HO) and transform
                va2mesh = 2.0 * (
                    Ea
                    - self._OmegaHO[ii] ** 2.0
                    * (xamesh * self._pt_xmaxs[ii]) ** 2.0
                    / 2.0
                )
                va2mesh[va2mesh < 0.0] = 0.0
                vamesh = numpy.sqrt(va2mesh)
                piprime = pt.deriv()(xamesh) * self._xmaxs[ii] / self._pt_xmaxs[ii]
                vtildemesh = (
                    vamesh - numpy.sqrt(v2mesh) * (1.0 / piprime - piprime)
                ) / piprime
                return vmesh - vtildemesh

            if ii == 0:
                # Start from identity mapping
                start_coeffs = [0.0]
                start_coeffs.extend([0.0 for jj in range((pt_deg + 1) // 2 - 2)])
            else:
                # Start from previous best fit
                start_coeffs = coeffs[3::2] / coeffs[1]
            coeffs = optimize.leastsq(opt_func, start_coeffs)[0]
            # Extract full Chebyshev parameters from constrained optimization
            ccoeffs = numpy.zeros(pt_deg + 1)
            ccoeffs[1] = 1.0
            ccoeffs[3::2] = coeffs
            ccoeffs /= chebyshev.chebval(1, ccoeffs)  # map exact [-1,1] --> [-1,1]
            coeffs = ccoeffs
            # Store point transformation as simple polynomial
            self._pt_coeffs[ii] = chebyshev.cheb2poly(coeffs)
            self._pt_deriv_coeffs[ii] = polynomial.polyder(self._pt_coeffs[ii], m=1)
            self._pt_deriv2_coeffs[ii] = polynomial.polyder(self._pt_coeffs[ii], m=2)
        return None

    def _mm_p2(self, E, xmax, x):
        """2 [E - Phi(x)] along the torus (E, xmax) at the sampled positions x,
        through the forward transformation's radicand, which takes the
        integral of the force over [|x|, xmax] wherever the potential's own
        round-off would spoil the difference of potentials: the smallest tori
        of a vertical potential measured from the midplane are then sampled
        to full precision and their maps converge"""
        t2 = numpy.clip(xmax - numpy.fabs(x), 0.0, None)
        return self._aAV._rad(t2[None, :], numpy.array([xmax]), numpy.array([E]))[0]

    def _mm_sweep(self, E, xmax, mm_nta):
        """
        Sample a torus in its anomaly: positions, signed momenta, action
        flux, action, cumulative action, and frequency.

        On the uniform periodic grid tau_k = 2 pi k / mm_nta, x = -xmax cos
        tau and p = sgn(sin tau) sqrt(2 [E - Phi(x)]), the sign making p the
        signed momentum along the libration (with |p| the flux would be
        antisymmetric about tau = pi and its mean, the action, would
        vanish).  The action is the mean of the flux g = p dx/dtau, the loop
        integral by the trapezoid rule on a periodic grid; the cumulative
        action A(tau) is its spectral antiderivative (exact for the
        band-limited integrand, where a cumulative trapezoid is only second
        order and would floor the map's fit); and the frequency is 2 pi over
        the period, the loop integral of dx/p, whose integrand xmax sin(tau)
        / p is regular at the turning points with the limit
        sqrt(xmax / |Phi'(xmax)|), which is what the samples that fall
        exactly on them are set to.

        Parameters
        ----------
        E, xmax : float
            Energy and turning point of the torus.
        mm_nta : int
            Number of anomaly samples.

        Returns
        -------
        tuple
            (tau, x, p, g, J, A, Omega).

        Notes
        -----
        - 2026-09-18 - Written - Bovy (UofT)
        """
        tau = 2.0 * numpy.pi * numpy.arange(mm_nta) / mm_nta
        x = -xmax * numpy.cos(tau)
        sintau = numpy.sin(tau)
        p = numpy.sign(sintau) * numpy.sqrt(self._mm_p2(E, xmax, x))
        g = p * xmax * sintau
        J = numpy.mean(g)
        k = numpy.fft.fftfreq(mm_nta, d=1.0 / mm_nta)
        gh = numpy.fft.fft(g - J)
        ah = numpy.zeros_like(gh)
        ah[1:] = gh[1:] / (1j * k[1:])
        A = numpy.real(numpy.fft.ifft(ah))
        A = A - A[0] + J * tau
        # the period: dx / p is regular at the turning points; the samples
        # sitting on them (tau = 0 and tau = pi, both on the grid) take the
        # limit, which the floating-point ratio does not reproduce there
        turn = numpy.fabs(sintau) < 1e-8
        r = numpy.empty_like(tau)
        r[~turn] = xmax * sintau[~turn] / p[~turn]
        r[turn] = numpy.sqrt(
            xmax / numpy.fabs(evaluatelinearForces(self._pot, xmax, use_physical=False))
        )
        Om = 1.0 / numpy.mean(r)
        return tau, x, p, g, J, A, Om

    def _momentum_matched_map(self, ii, mm_npt=16, mm_nta=1024, D0=None):
        """
        Momentum-matched anomaly map of torus ii.

        The auxiliary torus is the harmonic oscillator with the SAME action,
        and corresponding points are those that have swept the same action:
        A^A(eta) = A(tau).  Because the two actions agree, eta - tau is
        periodic, and because the momentum is antisymmetric about the turning
        points it is odd under tau -> 2 pi - tau, so the map is a pure sine
        series.  For a potential symmetric about the midplane only the even
        harmonics survive.

        The auxiliary's cumulative action is A^A(eta) = J (eta - sin eta
        cos eta): the harmonic frequency cancels between omega and the
        squared amplitude 2J/omega, so the map does not depend on which
        harmonic auxiliary is used, only on its action.

        The coefficients are obtained by FITTING them to the matching
        condition rather than by inverting A^A pointwise.  That inverse is
        ill-conditioned at both turning points, where dA^A/deta vanishes like
        sin^2, and a pointwise construction converges only as 1/nta; fitting
        leaves the vanishing derivative as a factor rather than a divisor.

        Parameters
        ----------
        ii : int
            Index of the torus.
        mm_npt : int, optional
            Number of (even) harmonics to fit.
        mm_nta : int, optional
            Number of anomaly samples.
        D0 : numpy.ndarray, optional
            Starting coefficients for the fit (e.g., those of the previous
            torus of the grid); zero if not given.

        Returns
        -------
        tuple
            (D, K, J, Omega, perr) with D the sine coefficients of the even
            harmonics, K = xmax^2 / J the storage variable, which stays
            finite in the harmonic limit where xmax itself vanishes, the
            torus's action and frequency from the sweep, and the maximum
            relative error of the momentum that the truncated map
            reconstructs on the sweep.

        Notes
        -----
        - 2026-08-29 - Written - Bovy (UofT)
        """
        E, xmax = self._Es[ii], self._xmaxs[ii]
        tau, x, p, g, J, A, Om = self._mm_sweep(E, xmax, mm_nta)
        ms = 2 * numpy.arange(1, mm_npt + 1)
        S = numpy.sin(tau[:, None] * ms[None, :])
        # the residuals in units of the action, so that the solver's
        # tolerances, which are absolute on the gradient, mean the same for a
        # torus of any size (a tiny torus has residuals of order J and would
        # otherwise be declared converged at the start, with no map fitted)
        scale = J if J > 0.0 else 1.0

        def _resid(D):
            eta = tau + S @ D
            return (J * (eta - numpy.sin(eta) * numpy.cos(eta)) - A) / scale

        def _jac(D):
            # d resid / d D_m = J (1 - cos 2 eta) sin(m tau) = 2 J sin^2(eta) sin(m tau)
            eta = tau + S @ D
            return (2.0 * J / scale * numpy.sin(eta) ** 2.0)[:, None] * S

        sol = optimize.least_squares(
            _resid,
            numpy.zeros(len(ms)) if D0 is None else numpy.array(D0, dtype="float"),
            jac=_jac,
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
        )
        # how well the truncated map reconstructs the momentum on the sweep,
        # which is where a too-short series shows first (the fit's own
        # residual is the cumulative action, one derivative smoother)
        eta = tau + S @ sol.x
        deta = 1.0 + numpy.cos(tau[:, None] * ms[None, :]) @ (ms * sol.x)
        nz = numpy.sin(tau) != 0.0
        pmap = (
            2.0 * J * numpy.sin(eta[nz]) ** 2.0 * deta[nz] / (xmax * numpy.sin(tau[nz]))
        )
        perr = numpy.amax(numpy.fabs(pmap - p[nz])) / numpy.amax(numpy.fabs(p))
        return sol.x, xmax**2.0 / J, J, Om, perr

    def _setup_momentum_matched_family(self, mm_npt=16, mm_nta=1024):
        """
        Build the momentum-matched family: the anomaly map and the storage
        variable K on every torus of the energy grid.

        This is the whole stored content of the canonical map in the new
        scheme.  There is no table of angle-fit coefficients: the auxiliary
        torus carries the target's content through the anomaly map alone,
        and the amplitude enters only through K = xmax^2 / J.

        K is stored rather than xmax because xmax vanishes with the action
        while K does not: in the harmonic limit xmax^2 -> 2 J / omega, so
        K -> 2 / omega, which is finite and O(1).  Storing xmax instead would
        put a square-root cusp at the bottom of the grid and spend the
        interpolant's resolution resolving it.

        Parameters
        ----------
        mm_npt : int, optional
            Number of (even) harmonics of the anomaly map.
        mm_nta : int, optional
            Number of anomaly samples used to fit them.

        Notes
        -----
        - 2026-08-29 - Written - Bovy (UofT)
        """
        D = numpy.zeros((self._nE, mm_npt))
        K = numpy.empty(self._nE)
        perr = numpy.zeros(self._nE)
        for ii in range(self._nE):
            if self._js[ii] <= 0.0:
                # The bottom of the grid IS a harmonic oscillator, so the
                # auxiliary torus is the torus, the anomaly map is the
                # identity (D = 0), and K takes its limit 2 / omega.
                K[ii] = 2.0 / self._Omegas[ii]
                continue
            # warm start from the previous torus: the coefficients vary
            # smoothly along the grid.  The torus's action and frequency
            # come from the same sweep, spectrally, and replace the forward
            # transformation's fixed-order quadratures.
            D[ii], K[ii], self._js[ii], self._Omegas[ii], perr[ii] = (
                self._momentum_matched_map(
                    ii,
                    mm_npt=mm_npt,
                    mm_nta=mm_nta,
                    D0=D[ii - 1] if ii > 0 and self._js[ii - 1] > 0.0 else None,
                )
            )
        self._mm_D = D
        self._mm_K = K
        self._mm_npt = mm_npt
        self._mm_nta = mm_nta
        if numpy.any(perr > 1e-6):
            warnings.warn(
                "The momentum-matched anomaly map is not converged for energies: {} (maximum relative error of the reconstructed momentum {:.1e}); increase mm_npt and, with it, mm_nta".format(
                    ", ".join(f"{E:g}" for E in self._Es[perr > 1e-6]),
                    numpy.amax(perr),
                ),
                galpyWarning,
            )
        # The action derivatives dD_m/dJ and dK/dJ that the angle needs are
        # known on every torus from that torus alone (the variation of the
        # matching condition, _momentum_matched_slopes), so they go INTO
        # the interpolants as Hermite constraints, the way E(J) below takes
        # the frequency: the evaluation still differentiates the same
        # interpolant it reads, which is what keeps the map symplectic
        # whatever the tables contain, but the derivative is now exact at
        # the nodes and one order better between them, and a family can be
        # as small as a single torus.  (Storing the slopes as separate
        # tables instead would be exactly what breaks manifest canonicity.)
        dD = numpy.zeros((self._nE, mm_npt))
        dK = numpy.zeros(self._nE)
        for ii in range(self._nE):
            if self._js[ii] > 0.0:
                dD[ii], dK[ii] = self._momentum_matched_slopes(
                    self._Es[ii],
                    self._xmaxs[ii],
                    self._js[ii],
                    self._Omegas[ii],
                    D[ii],
                    mm_nta=mm_nta,
                )
        # At the bottom of the grid the values are exact (D = 0, K = 2 /
        # omega) and so are their slopes, which are anharmonic quantities
        # that the fit above cannot give (it degenerates as J -> 0): to
        # first order in the quartic term of the potential, with Phi4 its
        # fourth derivative at the minimum, dD_2/dJ = Phi4 / (96 omega^3)
        # and dK/dJ = -5 Phi4 / (24 omega^4), and the D_m with m > 2 start
        # at higher order in J. Phi4 comes from the second derivative,
        # Phi2(x) - Phi2(0) = Phi4 x^2 / 2 + O(x^4), with the next two orders
        # removed by its values at h, 2h, and 4h
        for ii in numpy.where(self._js <= 0.0)[0]:
            pos = self._xmaxs[self._xmaxs > 0.0]
            h = 0.02 * (
                numpy.amin(pos)
                if len(pos)
                else numpy.sqrt(2.0e-2 * (1.0 + numpy.fabs(self._Es[ii])))
                / self._Omegas[ii]
            )
            d2 = numpy.array(
                [
                    2.0
                    * (
                        _evaluatelinearx2derivs(self._pot, k * h)
                        - self._Omegas[ii] ** 2
                    )
                    / (k * h) ** 2
                    for k in (1.0, 2.0, 4.0)
                ]
            )
            Phi4 = (64.0 * d2[0] - 20.0 * d2[1] + d2[2]) / 45.0
            dD[ii, 0] = Phi4 / (96.0 * self._Omegas[ii] ** 3)
            dK[ii] = -5.0 * Phi4 / (24.0 * self._Omegas[ii] ** 4)
        self._mm_dD = dD
        self._mm_dK = dK
        # The second derivatives with respect to the action, again from each
        # torus alone (_momentum_matched_second): with them the interpolants
        # are quintic Hermite polynomials, twice continuously differentiable
        # in the action, so that the map (which holds the first derivative
        # of its tables through the angle) has a continuous Jacobian across
        # the grid tori; they also make each torus's own one-node family
        # quadratic (_quadratic_node)
        self._mm_d2D = numpy.zeros((self._nE, mm_npt))
        self._mm_d2K = numpy.zeros(self._nE)
        self._mm_dOmega = numpy.zeros(self._nE)
        for ii in range(self._nE):
            if self._js[ii] > 0.0:
                (
                    self._mm_d2D[ii],
                    self._mm_d2K[ii],
                    self._mm_dOmega[ii],
                ) = self._momentum_matched_second(
                    self._Es[ii],
                    self._xmaxs[ii],
                    self._js[ii],
                    self._Omegas[ii],
                    D[ii],
                    dD[ii],
                    mm_nta=mm_nta,
                )
        self._mm_build_splines()
        return None

    def _mm_build_splines(self):
        """The family's Hermite interpolants in the action (numpy/scipy), from
        the node values, slopes, and second derivatives _mm_D, _mm_dD, _mm_d2D,
        _mm_K, _mm_dK, _mm_d2K, _Es, _Omegas, _mm_dOmega."""
        D, dD, K, dK = self._mm_D, self._mm_dD, self._mm_K, self._mm_dK
        if self._nE > 1:
            # (the torus at the bottom of the well has no second derivatives:
            # the interpolants take those of their one cell there)
            none = self._js <= 0.0
            self._mm_Dspl = quintic_hermite_spline(
                self._js, D, dD, numpy.where(none[:, None], numpy.nan, self._mm_d2D)
            )
            self._mm_Kspl = quintic_hermite_spline(
                self._js, K, dK, numpy.where(none, numpy.nan, self._mm_d2K)
            )
            # E(J) is interpolated as a Hermite spline, matching the energies
            # at the nodes AND their slopes, because those slopes are already
            # known exactly: dE/dJ is the frequency.  Fitting E alone and
            # differentiating would throw that information away and leave the
            # map's frequency disagreeing with the tabulated one.
            self._mm_E = quintic_hermite_spline(
                self._js,
                self._Es,
                self._Omegas,
                numpy.where(none, numpy.nan, self._mm_dOmega),
            )
        else:
            # a single torus: the family is one node with its slopes
            self._mm_Dspl = LinearHermite(self._js[0], D[0], dD[0])
            self._mm_Kspl = LinearHermite(self._js[0], K[0], dK[0])
            self._mm_E = LinearHermite(self._js[0], self._Es[0], self._Omegas[0])
        self._mm_dDspl = self._mm_Dspl.derivative()
        self._mm_dKspl = self._mm_Kspl.derivative()
        self._mm_dEdj = self._mm_E.derivative()
        return None

    def _init_mm_backend(self, xp, mm_npt, mm_nta):
        """
        The momentum-matched construction natively in xp (jax/torch), as the
        numpy __init__ + _setup_momentum_matched_family do it, so the family --
        and through it the map -- is differentiable in the potential's
        parameters. All tori are processed at once:

        * the turning points by the backend brentq (actionAngleVertical);
        * the sweep of each torus as in _mm_sweep (the momentum through the
          forward transformation's radicand, as _mm_p2), with the momentum
          set to 0 on the anomaly samples AT the turning points (where its
          sqrt would have an infinite derivative);
        * the anomaly map by Gauss-Newton on the matching condition from
          D = 0 (the numpy path uses scipy's least_squares to the same
          solution, to ~3e-15): _MM_GN_ITERS iterations without the gradient,
          then one step with it, which carries the implicit-function
          derivative of the fitted coefficients;
        * the slopes dD/dJ, dK/dJ as in _momentum_matched_slopes, solved
          through the normal equations;
        * the Hermite tables as coefficient arrays (quintic_hermite_coeffs).

        The differentiable tables are kept in self._mm_bk, which every
        evaluation then reads (in xp, whatever the inputs). When the values are
        concrete (not under jax.jit), numpy copies fill the usual attributes and
        scipy splines, for the warnings, the checks, and the plots.

        Notes
        -----
        - 2026-10-04 - Written - Bovy (UofT)
        """
        from ..potential.linearPotential import (
            _evaluatelinearForces,
        )
        from ..potential.linearPotential import _evaluatelinearPotentials as _evalPhi

        Phi0 = _evalPhi(self._pot, xp.zeros(()) + 0.0)
        dev = device_of(Phi0)
        concrete = has_concrete_truth_value(Phi0)
        if self._zmax_grid is not None:
            # tori set up by zmax=: energies differentiable in the potential's
            # parameters, through Phi(0) and Phi(zmax); the bottom torus is
            # the orbit at rest
            zmax, u2 = self._zmax_grid
            Phimax = _evalPhi(self._pot, xp.zeros(()) + zmax)
            Es = Phi0 + (Phimax - Phi0) * asarray_on_device(xp, u2, dev)
            bottom = u2 == 0.0
            if concrete:
                self._Es = numpy.array(as_numpy(stop_gradient(Es)))
        else:
            Es = asarray_on_device(xp, self._Es, dev)
            # the bottom tori (J = 0): a static split, from the values if concrete
            if concrete:
                bottom = self._Es - float(as_numpy(stop_gradient(Phi0))) < 1e-14
            else:
                bottom = self._Es < 1e-10
        nb = int(numpy.sum(bottom))
        if nb and not numpy.all(bottom[:nb]):  # pragma: no cover
            raise RuntimeError("The bottom tori must be the lowest energies")
        Ep = Es[nb:]
        npos = self._nE - nb
        # bottom tori: the harmonic oscillator at the midplane, whose frequency
        # is sqrt(Phi''(0)) exactly (the numpy path approximates it by the
        # torus at E + 1e-5 when Phi(0) != 0)
        omega0 = xp.sqrt(_evaluatelinearx2derivs(self._pot, xp.zeros(()) + 0.0))
        Om_bottom = [omega0] * nb
        if npos:
            # the J > 0 tori: turning points, sweeps, anomaly maps, slopes
            tau_np = 2.0 * numpy.pi * numpy.arange(mm_nta) / mm_nta
            st_np = numpy.sin(tau_np)
            turn_np = numpy.fabs(st_np) < 1e-8
            tau, st, ct = (
                asarray_on_device(xp, a, dev)
                for a in (tau_np, st_np, numpy.cos(tau_np))
            )
            turn = asarray_on_device(xp, turn_np, dev)
            sgn = asarray_on_device(xp, numpy.sign(st_np), dev)
            k_np = numpy.fft.fftfreq(mm_nta, d=1.0 / mm_nta)
            ik = asarray_on_device(xp, 1j * k_np[1:], dev)
            ms_np = 2.0 * numpy.arange(1, mm_npt + 1)
            S = asarray_on_device(xp, numpy.sin(tau_np[:, None] * ms_np[None, :]), dev)

            def _antiderivative(g, mean):
                # spectral antiderivative of the periodic part plus the mean's ramp
                gh = xp.fft.fft(g - mean[:, None], axis=-1)
                ah = gh[:, 1:] / ik
                ah = (getattr(xp, "concat", None) or xp.concatenate)(
                    [xp.zeros_like(gh[:, :1]), ah], axis=-1
                )
                A = xp.real(xp.fft.ifft(ah, axis=-1))
                return A - A[:, :1] + mean[:, None] * tau

            def _phi(x):
                return xp.reshape(_evalPhi(self._pot, xp.reshape(x, (-1,))), x.shape)

            def _force(x):
                return xp.reshape(
                    _evaluatelinearForces(self._pot, xp.reshape(x, (-1,))), x.shape
                )

            xmax = self._aAV._calc_xmax_backend(
                xp.zeros_like(Ep), xp.sqrt(2.0 * (Ep - Phi0)), Ep
            )
            # no turning point (E above Phi at infinity): the bracket ran off without
            # a root; flag the torus (NaN action: the RuntimeError below when
            # concrete, NaN outputs under a trace) rather than map a garbage one
            unbound = xp.abs(Ep - _phi(xmax)) > 1e-10 * (1.0 + xp.abs(Ep))
            xmax = xp.where(unbound, 1.0, xmax)
            X = -xmax[:, None] * ct
            # 2 (E - Phi) through the forward transformation's radicand (as
            # _mm_p2), which takes the integral of the force where the
            # potential's round-off would spoil the difference
            gap = xmax[:, None] - xp.abs(X)
            u = self._aAV._rad(xp.where(gap > 0.0, gap, 0.0 * gap), xmax, Ep)
            live = ~turn & (u > 0.0)
            p = xp.where(live, sgn * xp.sqrt(xp.where(live, u, 1.0)), 0.0)
            g = p * xmax[:, None] * st
            J = xp.where(unbound, xp.nan, xp.mean(g, axis=-1))
            A = _antiderivative(g, J)
            r_turn = xp.sqrt(xmax / xp.abs(_force(xmax)))
            r = xp.where(
                turn,
                r_turn[:, None],
                xmax[:, None] * st / xp.where(turn | (p == 0.0), 1.0, p),
            )
            Om = 1.0 / xp.mean(r, axis=-1)

            def _gn_step(D, J, A):
                eta = tau + D @ S.T
                res = J[:, None] * (eta - xp.sin(eta) * xp.cos(eta)) - A
                w = 2.0 * J[:, None] * xp.sin(eta) ** 2.0
                M = S.T[None, :, :] * (w**2.0)[:, None, :] @ S[None, :, :]
                rhs = (w * res) @ S
                return D - xp.linalg.solve(M, rhs[..., None])[..., 0]

            Jc, Ac = stop_gradient(J), stop_gradient(A)
            D = xp.zeros((npos, mm_npt), dtype=J.dtype, device=dev)
            for _ in range(_MM_GN_ITERS):
                D = _gn_step(D, Jc, Ac)
            D = _gn_step(stop_gradient(D), J, A)
            K = xmax**2.0 / J
            # slopes (as _momentum_matched_slopes)
            dxmaxdJ = Om / (-_force(xmax))
            dxdJ = -dxmaxdJ[:, None] * ct
            pnz = p != 0.0
            dpdJ = xp.where(
                pnz, (Om[:, None] + _force(X) * dxdJ) / xp.where(pnz, p, 1.0), 0.0
            )
            gJ = (dpdJ * xmax[:, None] + p * dxmaxdJ[:, None]) * st
            dAdJ = _antiderivative(gJ, xp.mean(gJ, axis=-1))
            eta = tau + D @ S.T
            rhs = dAdJ - (eta - xp.sin(eta) * xp.cos(eta))
            W = 2.0 * J[:, None] * xp.sin(eta) ** 2.0
            Mlin = W[:, :, None] * S[None, :, :]
            MtM = xp.swapaxes(Mlin, -1, -2) @ Mlin
            dD = xp.linalg.solve(MtM, (xp.swapaxes(Mlin, -1, -2) @ rhs[..., None]))[
                ..., 0
            ]
            dK = 2.0 * xmax * dxmaxdJ / J - xmax**2.0 / J**2.0
            # second derivatives (as _momentum_matched_second): the flux's
            # is linear in dOmega/dJ, whose value makes its mean vanish
            d2Phi = xp.reshape(
                _evaluatelinearx2derivs(self._pot, xp.reshape(X, (-1,))), X.shape
            )
            d2Phim = _evaluatelinearx2derivs(self._pot, xmax)

            def flux2(OmJ):
                xmJJ = (OmJ - d2Phim * dxmaxdJ**2.0) / -_force(xmax)
                pJJ = xp.where(
                    pnz,
                    (
                        OmJ[:, None]
                        - d2Phi * dxdJ**2.0
                        - _force(X) * xmJJ[:, None] * ct
                        - dpdJ**2.0
                    )
                    / xp.where(pnz, p, 1.0),
                    0.0,
                )
                return (
                    pJJ * xmax[:, None]
                    + 2.0 * dpdJ * dxmaxdJ[:, None]
                    + p * xmJJ[:, None]
                ) * st, xmJJ

            g0, g1 = flux2(xp.zeros_like(Om))[0], flux2(xp.ones_like(Om))[0]
            dOm = -xp.mean(g0, axis=-1) / xp.mean(g1 - g0, axis=-1)
            gJJ, xmJJ = flux2(dOm)
            etaJ = dD @ S.T
            rhs = (
                _antiderivative(gJJ, xp.zeros_like(dOm))
                - 2.0 * (W / J[:, None]) * etaJ
                - 2.0 * J[:, None] * xp.sin(2.0 * eta) * etaJ**2.0
            )
            d2D = xp.linalg.solve(MtM, (xp.swapaxes(Mlin, -1, -2) @ rhs[..., None]))[
                ..., 0
            ]
            d2K = (
                2.0 * (dxmaxdJ**2.0 + xmax * xmJJ) / J
                - 4.0 * xmax * dxmaxdJ / J**2.0
                + 2.0 * xmax**2.0 / J**3.0
            )
        else:  # every torus is a bottom torus
            dtype = Phi0.dtype
            J = Om = xmax = K = dK = d2K = dOm = xp.zeros((0,), dtype=dtype, device=dev)
            D = dD = d2D = xp.zeros((0, mm_npt), dtype=dtype, device=dev)
        # assemble the full grid (bottom tori first: the lowest energies)
        cat = getattr(xp, "concat", None) or xp.concatenate
        if nb:
            Ob = xp.stack(Om_bottom)
            zb = xp.zeros((nb,), dtype=J.dtype, device=dev)
            js = cat([zb, J])
            Oms = cat([Ob, Om])
            xmaxs = cat([zb, xmax])
            Ds = cat([xp.zeros((nb, mm_npt), dtype=J.dtype, device=dev), D])
            Ks = cat([2.0 / Ob, K])
            # the bottom slopes: as in _setup_momentum_matched_family (the
            # finite-difference step h is held fixed)
            h = 0.02 * stop_gradient(
                xp.min(xmax)
                if npos
                else xp.sqrt(2.0e-2 * (1.0 + xp.abs(Es[0]))) / Ob[0]
            )
            d2 = [
                2.0 * (_evaluatelinearx2derivs(self._pot, k * h) - Ob**2) / (k * h) ** 2
                for k in (1.0, 2.0, 4.0)
            ]
            Phi4 = (64.0 * d2[0] - 20.0 * d2[1] + d2[2]) / 45.0
            dDb = cat(
                [
                    (Phi4 / (96.0 * Ob**3))[:, None],
                    xp.zeros((nb, mm_npt - 1), dtype=J.dtype, device=dev),
                ],
                axis=1,
            )
            dKb = -5.0 * Phi4 / (24.0 * Ob**4)
            dDs = cat([dDb, dD])
            dKs = cat([dKb, dK])
            # (the second derivatives are not set at J = 0)
            d2Ds = cat([xp.zeros((nb, mm_npt), dtype=J.dtype, device=dev), d2D])
            d2Ks, dOms = cat([zb, d2K]), cat([zb, dOm])
        else:
            js, Oms, xmaxs, Ds, Ks, dDs, dKs = J, Om, xmax, D, K, dD, dK
            d2Ds, d2Ks, dOms = d2D, d2K, dOm
        # the Hermite tables
        if self._nE > 1:
            h = js[1:] - js[:-1]
            # quintic, as _mm_build_splines; the bottom torus takes the second
            # derivatives of its one cell's cubic Hermite polynomial
            first = js[0] <= 0.0

            def table(y, dy, d2y):
                d20 = xp.where(first, cell_cubic_second(js, y, dy, 0, 1), d2y[0])
                d2y = cat([d20[None], d2y[1:]], axis=0)
                return js, quintic_hermite_coeffs(xp, y, dy, d2y, h)

            tabs = {
                "D": table(Ds, dDs, d2Ds),
                "K": table(Ks, dKs, d2Ks),
                "E": table(Es, Oms, dOms),
            }
        else:
            tabs = {
                "D": ("lin", js[0], Ds[0], dDs[0]),
                "K": ("lin", js[0], Ks[0], dKs[0]),
                "E": ("lin", js[0], Es[0], Oms[0]),
            }
        self._mm_bk = {
            "xp": xp,
            "js": js,
            "Om": Oms,
            "xmax": xmaxs,
            "Es": Es,
            "tabs": tabs,
            "nodes": {
                "K": Ks,
                "dK": dKs,
                "d2K": d2Ks,
                "D": Ds,
                "dD": dDs,
                "d2D": d2Ds,
                "Omega": Oms,
                "dOmega": dOms,
            },
        }
        self._mm_npt = mm_npt
        self._mm_nta = mm_nta
        if not concrete:
            return None
        # numpy copies: the checks, the warning, the plots
        tonp = lambda a: numpy.array(as_numpy(stop_gradient(a)))  # noqa: E731
        self._js, self._Omegas, self._xmaxs = tonp(js), tonp(Oms), tonp(xmaxs)
        self._OmegaHO = copy.copy(self._Omegas)
        bad = (self._xmaxs < 0.0) | ~numpy.isfinite(self._js)
        if numpy.any(bad):
            raise RuntimeError(
                "The turning point could not be found for energies: {}".format(
                    ", ".join(f"{E:g}" for E in self._Es[bad])
                )
            )
        self._mm_D, self._mm_K = tonp(Ds), tonp(Ks)
        self._mm_dD, self._mm_dK = tonp(dDs), tonp(dKs)
        self._mm_d2D, self._mm_d2K = tonp(d2Ds), tonp(d2Ks)
        self._mm_dOmega = tonp(dOms)
        self._mm_build_splines()
        # how well the truncated map reconstructs the momentum (as _momentum_matched_map)
        if npos:
            Dn, Jn, xn, pn = tonp(D), tonp(J), tonp(xmax), tonp(p)
            eta = tau_np + Dn @ numpy.sin(tau_np[:, None] * ms_np[None, :]).T
            deta = 1.0 + (ms_np * Dn) @ numpy.cos(tau_np[:, None] * ms_np[None, :]).T
            nz = st_np != 0.0
            pmap = (
                2.0
                * Jn[:, None]
                * numpy.sin(eta[:, nz]) ** 2.0
                * deta[:, nz]
                / (xn[:, None] * st_np[nz])
            )
            perr = numpy.amax(numpy.fabs(pmap - pn[:, nz]), axis=1) / numpy.amax(
                numpy.fabs(pn), axis=1
            )
            perr = numpy.concatenate([numpy.zeros(nb), perr])
            if numpy.any(perr > 1e-6):
                warnings.warn(
                    "The momentum-matched anomaly map is not converged for energies: {} (maximum relative error of the reconstructed momentum {:.1e}); increase mm_npt and, with it, mm_nta".format(
                        ", ".join(f"{E:g}" for E in self._Es[perr > 1e-6]),
                        numpy.amax(perr),
                    ),
                    galpyWarning,
                )
        return None

    def _momentum_matched_slopes(self, E, xmax, J, Om, D, mm_nta=1024):
        """
        The action derivatives of the anomaly map and of the storage
        variable on a single torus, from that torus alone.

        Differentiating the matching condition A^A(eta(tau; J); J) =
        A(tau; J) with respect to J at fixed anomaly gives

            (eta - sin eta cos eta) + 2 J sin^2(eta) sum_m dD_m/dJ sin(m tau)
                = dA/dJ |_tau ,

        where the right-hand side varies through dE/dJ = Omega and through
        the moving turning point, dxmax/dJ = Omega / Phi'(xmax): its
        integrand, the J-derivative of the flux p dx/dtau, is regular at the
        turning points (numerator ~ tau^2 against p ~ tau) and is integrated
        spectrally like the flux itself.  The coefficients dD_m/dJ then
        follow from a LINEAR least-squares fit with the vanishing factor
        2 J sin^2(eta) multiplying the unknowns, as in the map's own fit.

        Parameters
        ----------
        E, xmax, J, Om : float
            Energy, turning point, action, and frequency of the torus.
        D : numpy.ndarray
            The torus's anomaly-map coefficients.
        mm_nta : int, optional
            Number of anomaly samples.

        Returns
        -------
        tuple
            (dD/dJ, dK/dJ) with K = xmax^2 / J.

        Notes
        -----
        - 2026-09-18 - Written - Bovy (UofT)
        """
        ms = 2.0 * numpy.arange(1, len(D) + 1)
        tau = 2.0 * numpy.pi * numpy.arange(mm_nta) / mm_nta
        x = -xmax * numpy.cos(tau)
        p = numpy.sign(numpy.sin(tau)) * numpy.sqrt(self._mm_p2(E, xmax, x))
        dPhi = -evaluatelinearForces(self._pot, x, use_physical=False)
        dxmaxdJ = Om / (-evaluatelinearForces(self._pot, xmax, use_physical=False))
        dxdJ = -dxmaxdJ * numpy.cos(tau)
        dpdJ = numpy.zeros_like(tau)
        nz = p != 0.0
        dpdJ[nz] = (Om - dPhi[nz] * dxdJ[nz]) / p[nz]
        gJ = (dpdJ * xmax + p * dxmaxdJ) * numpy.sin(tau)
        k = numpy.fft.fftfreq(mm_nta, d=1.0 / mm_nta)
        gh = numpy.fft.fft(gJ - numpy.mean(gJ))
        ah = numpy.zeros_like(gh)
        ah[1:] = gh[1:] / (1j * k[1:])
        dAdJ = numpy.real(numpy.fft.ifft(ah))
        dAdJ = dAdJ - dAdJ[0] + numpy.mean(gJ) * tau
        S = numpy.sin(tau[:, None] * ms[None, :])
        eta = tau + S @ D
        rhs = dAdJ - (eta - numpy.sin(eta) * numpy.cos(eta))
        dDdJ = numpy.linalg.lstsq(
            (2.0 * J * numpy.sin(eta) ** 2.0)[:, None] * S, rhs, rcond=None
        )[0]
        dKdJ = 2.0 * xmax * dxmaxdJ / J - xmax**2.0 / J**2.0
        return dDdJ, dKdJ

    def _mm_tables(self, j):
        """
        The anomaly map, the storage variable, and their exact action
        derivatives at action j.

        Both derivatives come from differentiating the stored interpolants;
        nothing is finite-differenced and no derivative is stored separately,
        which is what makes the resulting map symplectic whatever the tables
        happen to contain.  The public methods do not evaluate outside the grid.

        Parameters
        ----------
        j : float or numpy.ndarray
            Action(s).

        Returns
        -------
        tuple
            (D, dD/dj, K, dK/dj); for an array of actions, D and dD/dj have one
            row per action and K and dK/dj one entry.

        Notes
        -----
        - 2026-08-29 - Written - Bovy (UofT)
        - 2026-11-08 - Arrays of actions - Bovy (UofT)
        """
        j = numpy.asarray(j, dtype="float")
        if j.ndim == 0:
            return (
                self._mm_Dspl(j),
                self._mm_dDspl(j),
                float(self._mm_Kspl(j)),
                float(self._mm_dKspl(j)),
            )
        return (
            self._mm_Dspl(j),
            self._mm_dDspl(j),
            self._mm_Kspl(j),
            self._mm_dKspl(j),
        )

    def _mm_xp_of_tau(self, j, tau):
        """
        Position and momentum at anomaly tau on the torus of action j, from
        the stored family alone.

        The auxiliary is the harmonic oscillator of the same action, so
        x^A = -sqrt(2 J / omega) cos eta and p^A = sqrt(2 J omega) sin eta,
        and the flux identity p dx/dtau = p^A (dx^A/deta)(deta/dtau) gives

            p = 2 J sin^2(eta) eta'(tau) / (xmax sin tau) ,

        with xmax = sqrt(K J).  The auxiliary frequency cancels between the
        momentum and the amplitude, which is the same cancellation that
        makes the anomaly map itself independent of which harmonic auxiliary
        is used: only its action matters.

        Both factors vanish at the turning points, where sin tau and
        sin^2 eta go to zero together and the momentum is zero; the ratio is
        taken only where sin tau does not vanish exactly, and the limit is
        supplied directly.

        Parameters
        ----------
        j : float
            Action.
        tau : float or numpy.ndarray
            Anomaly.

        Returns
        -------
        tuple
            (x, p) at the requested anomalies.

        Notes
        -----
        - 2026-08-29 - Written - Bovy (UofT)
        """
        tau = numpy.atleast_1d(numpy.array(tau, dtype="float"))
        if j <= 0.0:
            # the zero-action torus is the point at the bottom
            return numpy.zeros_like(tau), numpy.zeros_like(tau)
        D, _, K, _ = self._mm_tables(j)
        ms = 2.0 * numpy.arange(1, len(D) + 1)
        tau = numpy.atleast_1d(numpy.array(tau, dtype="float"))
        eta = tau + numpy.sin(tau[:, None] * ms[None, :]) @ D
        detadtau = 1.0 + numpy.cos(tau[:, None] * ms[None, :]) @ (ms * D)
        xmax = numpy.sqrt(K * j)
        x = -xmax * numpy.cos(tau)
        sintau = numpy.sin(tau)
        p = numpy.zeros_like(tau)
        nz = sintau != 0.0
        p[nz] = 2.0 * j * numpy.sin(eta[nz]) ** 2.0 * detadtau[nz] / (xmax * sintau[nz])
        return x, p

    def _mm_compensation(self, j, tau):
        """
        The compensation integrand of the momentum-matched map, grouped so
        that it is regular at the turning points.

        The turning points move with the action, so at fixed position

            d tau / d J |_x = (1 / xmax) (d xmax / d J) cos(tau) / sin(tau) ,

        which diverges at both of them.  It is multiplied by
        p^A (dx^A/deta)(deta/dtau) = 2 J sin^2(eta) eta'(tau), which vanishes
        there, and the product is finite: the sin(tau) cancels against the
        momentum and leaves

            p (d xmax / d J) cos(tau) .

        Computing the two factors separately returns nan at an anomaly
        sitting exactly on a turning point, one being infinite and the other
        zero; this grouped form is finite everywhere.  The amplitude
        derivative comes from the stored K,

            d xmax / d J = (K + J dK/dJ) / (2 sqrt(K J)) ,

        so it too differentiates the interpolant that the evaluation reads.

        Parameters
        ----------
        j : float
            Action.
        tau : float or numpy.ndarray
            Anomaly.

        Returns
        -------
        numpy.ndarray
            The compensation integrand at the requested anomalies.

        Notes
        -----
        - 2026-08-29 - Written - Bovy (UofT)
        """
        _, _, K, dKdj = self._mm_tables(j)
        _, p = self._mm_xp_of_tau(j, tau)
        tau = numpy.atleast_1d(numpy.array(tau, dtype="float"))
        dxmaxdj = (K + j * dKdj) / (2.0 * numpy.sqrt(K * j))
        return p * dxmaxdj * numpy.cos(tau)

    def _mm_angle_of_tau(self, j, tau):
        """
        The angle at anomaly tau on the torus of action j.

        The matching condition makes the generating function explicit: the
        cumulative action of the target equals that of its auxiliary, so
        W = J (eta - sin eta cos eta) with eta = eta(tau; J).  The angle is
        its action derivative at fixed position, and the chain rule splits
        into a term at fixed anomaly and the boundary term that the moving
        turning points contribute,

            theta = (eta - sin eta cos eta)
                    + 2 J sin^2(eta) sum_m (dD_m/dJ) sin(m tau)
                    + p (d xmax / d J) cos(tau) ,

        the last being the grouped compensation.  Every ingredient is either
        closed form or a derivative of the stored interpolants, so no
        quadrature and no separately tabulated derivative enters.

        A constant pi/2 is subtracted to put the result in the convention of
        the forward transformation, which measures the angle from the
        midplane while the anomaly is measured from the turning point.  The
        offset is a choice of origin and nothing more: it comes out at
        pi/2 to 4e-13 independently of the torus and of the grid, while the
        anomaly-dependent part of the difference converges away as the grid
        is refined (2.5e-3, 1.3e-5, 1.7e-8, 1.1e-9 for 9, 17, 33 and 65
        energies), which is the family interpolation of dD_m/dJ and not an
        error of this relation.

        Parameters
        ----------
        j : float
            Action.
        tau : float or numpy.ndarray
            Anomaly.

        Returns
        -------
        numpy.ndarray
            The angle at the requested anomalies.

        Notes
        -----
        - 2026-08-29 - Written - Bovy (UofT)
        """
        D, dDdj, _, _ = self._mm_tables(j)
        tau = numpy.atleast_1d(numpy.array(tau, dtype="float"))
        ms = 2.0 * numpy.arange(1, len(D) + 1)
        eta = tau + numpy.sin(tau[:, None] * ms[None, :]) @ D
        detadj = numpy.sin(tau[:, None] * ms[None, :]) @ dDdj
        return (
            eta
            - numpy.sin(eta) * numpy.cos(eta)
            + 2.0 * j * numpy.sin(eta) ** 2.0 * detadj
            + self._mm_compensation(j, tau)
            - 0.5 * numpy.pi
        )

    def _mm_eval_tau(self, j, tau, tables, deriv=False):
        """
        Position, momentum, and angle at anomaly tau on the torus of action
        j, from table values read once, in a single pass, optionally with
        the closed-form derivative of the angle with respect to the anomaly.

        This is the evaluation kernel: it computes exactly what
        _mm_xp_of_tau, _mm_compensation and _mm_angle_of_tau compute, but
        shares the table read and the trigonometry between them, and adds
        the derivative that the Newton inversion of the angle relation needs.

        Parameters
        ----------
        j : float or numpy.ndarray
            Action, one for all anomalies or one per anomaly.
        tau : numpy.ndarray
            Anomalies.
        tables : tuple
            (D, dD/dj, K, dK/dj) as returned by _mm_tables(j), with one row
            per anomaly when j is an array.
        deriv : bool, optional
            If True, also return d(angle)/d(tau).

        Returns
        -------
        tuple
            (x, p, angle) or (x, p, angle, dangle/dtau).

        Notes
        -----
        - 2026-09-17 - Written - Bovy (UofT)
        - 2026-11-08 - One torus per anomaly - Bovy (UofT)
        """
        D, dDdj, K, dKdj = tables
        tau = numpy.atleast_1d(numpy.array(tau, dtype="float"))
        j, K, dKdj = (
            numpy.broadcast_to(numpy.asarray(t, dtype="float"), tau.shape)
            for t in (j, K, dKdj)
        )
        x, p, angle, aux = _mm_kernel(numpy, tau, j, D, dDdj, K, dKdj)
        if not deriv:
            return x, p, angle
        ms, smt, cmt, deta, detadj, xmax, dxmaxdj, se, ce, st, ct, nz = aux
        d2eta = -_sdot(smt, ms**2.0 * D)
        ddetadj = _sdot(cmt, ms * dDdj)
        dp = numpy.zeros_like(tau)
        dp[nz] = (
            2.0
            * j[nz]
            / xmax[nz]
            * (
                (2.0 * se[nz] * ce[nz] * deta[nz] ** 2.0 + se[nz] ** 2.0 * d2eta[nz])
                / st[nz]
                - se[nz] ** 2.0 * deta[nz] * ct[nz] / st[nz] ** 2.0
            )
        )
        # exactly on a turning point the ratio's limit is finite:
        # p ~ (2 J / xmax) eta'^3 cos(tau) (tau - tau_0), so dp/dtau there is
        # its slope
        dp[~nz] = 2.0 * j[~nz] / xmax[~nz] * deta[~nz] ** 3.0 * ct[~nz]
        dangle = (
            2.0 * se**2.0 * deta
            + 2.0 * j * (2.0 * se * ce * deta * detadj + se**2.0 * ddetadj)
            + dxmaxdj * (dp * ct - p * st)
        )
        return x, p, angle, dangle

    def _mm_tau_of_angle(self, j, angle, tables):
        """
        Invert the angle relation: the anomaly at a requested angle.

        The angle advances monotonically with the anomaly, by exactly 2 pi
        over a libration, so the root on [0, 2 pi) is unique and can be
        bracketed.  Safeguarded Newton steps on the closed-form
        d(angle)/d(tau), started from the requested angle itself (the
        relation is the auxiliary's angle plus small corrections), reach
        double precision in a few iterations; a step that would leave the
        bracket, which shrinks around the root as the iteration proceeds, is
        replaced by the bracket's midpoint, so the inversion cannot fail.

        Parameters
        ----------
        j : float or numpy.ndarray
            Action, one for all angles or one per angle.
        angle : float or numpy.ndarray
            Angle.
        tables : tuple
            (D, dD/dj, K, dK/dj) as returned by _mm_tables(j), already
            in hand, with one row per angle when j is an array.

        Returns
        -------
        numpy.ndarray
            The anomaly at the requested angles.

        Notes
        -----
        - 2026-08-29 - Written - Bovy (UofT)
        - 2026-09-17 - Bracketed Newton replaces the 60-step bisection - Bovy (UofT)
        """
        # Solve in the anomaly's own origin: the relation runs from 0 to
        # 2 pi there, so it is monotone and unwrapped, while the requested
        # angle is measured from the midplane.
        angle = numpy.mod(
            numpy.atleast_1d(numpy.array(angle, dtype="float")) + 0.5 * numpy.pi,
            2.0 * numpy.pi,
        )
        lo = numpy.zeros_like(angle)
        hi = numpy.zeros_like(angle) + 2.0 * numpy.pi
        # The relation is the auxiliary's own angle plus small corrections,
        # so the requested angle itself is a starting point within a few
        # percent of the root; the bracket only serves as a safeguard.
        tau = numpy.clip(angle, 1e-6, 2.0 * numpy.pi - 1e-6)
        conv = numpy.zeros(len(angle), dtype="bool")
        for _ in range(40):
            _, _, th, dth = self._mm_eval_tau(j, tau, tables, deriv=True)
            f = th + 0.5 * numpy.pi - angle
            with numpy.errstate(divide="ignore", invalid="ignore"):
                step = f / dth
            # converged: the residual is at round-off, or the step could no
            # longer move the anomaly
            conv |= (numpy.fabs(f) < 8.0 * numpy.finfo(float).eps * (1.0 + angle)) | (
                numpy.fabs(step) <= 4.0 * numpy.finfo(float).eps * (1.0 + tau)
            )
            if numpy.all(conv):
                break
            low = f < 0.0
            lo = numpy.where(low, tau, lo)
            hi = numpy.where(low, hi, tau)
            new = tau - step
            bad = ~numpy.isfinite(new) | (new <= lo) | (new >= hi)
            new = numpy.where(bad, 0.5 * (lo + hi), new)
            tau = numpy.where(conv, tau, new)
        return tau

    def _mm_J_of_E(self, E):
        """
        The action at energy E, as the inverse of the Hermite energy
        interpolant E(J) of the family (the one whose derivative is the
        frequency), so that E(J(E)) = E to round-off.

        Parameters
        ----------
        E : float or numpy.ndarray
            Energy.

        Returns
        -------
        numpy.ndarray
            Action.

        Notes
        -----
        - 2026-09-18 - Written - Bovy (UofT)
        """
        shape = numpy.shape(E)
        E = numpy.atleast_1d(numpy.array(E, dtype="float"))
        # as for the actions (_mm_in_range): no torus beyond the family's
        lo, hi = numpy.amin(self._Es), numpy.amax(self._Es)
        tol = 1e-10 * (1.0 + numpy.fabs(E))
        if numpy.any(E < lo - tol) or numpy.any(E > hi + tol):
            raise ValueError(
                f"Energy outside of the range [{lo}, {hi}] of the tori that this "
                "instance was set up with"
            )
        E = numpy.clip(E, lo, hi)
        out = numpy.empty_like(E)
        for ii, tE in enumerate(E):
            if isinstance(self._mm_E, LinearHermite):
                out[ii] = self._mm_E._j0 + (tE - self._mm_E._y0) / self._mm_E._dy0
                continue
            roots = numpy.real(self._mm_E.solve(tE, extrapolate=True))
            # E(J) is monotonic on the grid; the extrapolated end pieces may
            # turn over and add far-away roots, so take the root nearest
            # the grid
            out[ii] = roots[
                numpy.argmin(
                    numpy.fabs(roots - numpy.clip(roots, self._js[0], self._js[-1]))
                )
            ]
        return out.reshape(shape)

    def _momentum_matched_second(self, E, xmax, J, Om, D, dD, mm_nta=1024):
        """
        The second action derivatives of the anomaly map and of the storage
        variable on a single torus, and the action derivative of its
        frequency, from that torus alone.

        Differentiating the matching condition J F(eta) = A(tau; J), with
        F(eta) = eta - sin eta cos eta, twice with respect to J at fixed
        anomaly gives

            J F'(eta) eta_JJ = A_JJ - 2 F'(eta) eta_J - J F''(eta) eta_J^2 ,

        with F' = 2 sin^2 eta, F'' = 2 sin 2 eta, and eta_J, eta_JJ the sine
        series of dD_m/dJ and d^2D_m/dJ^2. A_JJ is the integral of the second
        J-derivative of the flux g = p xmax sin(tau), which follows from
        p^2 = 2 [E - Phi(x)] at x = -xmax cos(tau):

            p p_JJ = Omega_J - Phi''(x) x_J^2 - Phi'(x) x_JJ - p_J^2 ,
            xmax_JJ = [Omega_J - Phi''(xmax) xmax_J^2] / Phi'(xmax) .

        The flux's mean over the anomaly is the action, so that of its
        second derivative vanishes: this fixes Omega_J = dOmega/dJ, on
        which the second derivative of the flux depends linearly.

        Parameters
        ----------
        E, xmax, J, Om : float
            Energy, turning point, action, and frequency of the torus.
        D, dD : numpy.ndarray
            The torus's anomaly-map coefficients and their action derivatives.
        mm_nta : int, optional
            Number of anomaly samples.

        Returns
        -------
        tuple
            (d^2D/dJ^2, d^2K/dJ^2, dOmega/dJ) with K = xmax^2 / J.

        Notes
        -----
        - 2026-12-07 - Written - Bovy (UofT)
        """
        ms = 2.0 * numpy.arange(1, len(D) + 1)
        tau = 2.0 * numpy.pi * numpy.arange(mm_nta) / mm_nta
        st, ct = numpy.sin(tau), numpy.cos(tau)
        x = -xmax * ct
        p = numpy.sign(st) * numpy.sqrt(self._mm_p2(E, xmax, x))
        dPhi = -evaluatelinearForces(self._pot, x, use_physical=False)
        d2Phi = numpy.array([_evaluatelinearx2derivs(self._pot, xx) for xx in x])
        dPhim = -evaluatelinearForces(self._pot, xmax, use_physical=False)
        d2Phim = _evaluatelinearx2derivs(self._pot, xmax)
        xmJ = Om / dPhim
        xJ = -xmJ * ct
        nz = p != 0.0
        pJ = numpy.zeros_like(tau)
        pJ[nz] = (Om - dPhi[nz] * xJ[nz]) / p[nz]

        def flux2(OmJ):
            # the second J-derivative of the flux for a given dOmega/dJ
            xmJJ = (OmJ - d2Phim * xmJ**2.0) / dPhim
            pJJ = numpy.zeros_like(tau)
            pJJ[nz] = (
                OmJ
                - d2Phi[nz] * xJ[nz] ** 2.0
                + dPhi[nz] * xmJJ * ct[nz]
                - pJ[nz] ** 2.0
            ) / p[nz]
            return (pJJ * xmax + 2.0 * pJ * xmJ + p * xmJJ) * st, xmJJ

        g0, g1 = flux2(0.0)[0], flux2(1.0)[0]
        OmJ = -numpy.mean(g0) / numpy.mean(g1 - g0)
        gJJ, xmJJ = flux2(OmJ)
        k = numpy.fft.fftfreq(mm_nta, d=1.0 / mm_nta)
        gh = numpy.fft.fft(gJJ)
        ah = numpy.zeros_like(gh)
        ah[1:] = gh[1:] / (1j * k[1:])
        AJJ = numpy.real(numpy.fft.ifft(ah))
        AJJ = AJJ - AJJ[0]
        S = numpy.sin(tau[:, None] * ms[None, :])
        eta, etaJ = tau + S @ D, S @ dD
        F1 = 2.0 * numpy.sin(eta) ** 2.0
        rhs = AJJ - 2.0 * F1 * etaJ - 2.0 * J * numpy.sin(2.0 * eta) * etaJ**2.0
        d2D = numpy.linalg.lstsq((J * F1)[:, None] * S, rhs, rcond=None)[0]
        d2K = (
            2.0 * (xmJ**2.0 + xmax * xmJJ) / J
            - 4.0 * xmax * xmJ / J**2.0
            + 2.0 * xmax**2.0 / J**3.0
        )
        return d2D, d2K, OmJ

    def _quadratic_node(self, ii):
        """The ii-th torus's one-node family to second order in the action:
        the values and the first and second action derivatives of the
        storage variable K = xmax^2 / J and of the anomaly-map
        coefficients, and the frequency with its action derivative (the
        second derivative of E(J)); the second derivatives are not set at
        J = 0; on a family set up on a backend, its differentiable values"""
        if self._mm_bk is not None:
            return {k: v[ii] for k, v in self._mm_bk["nodes"].items()}
        return {
            "K": self._mm_K[ii],
            "dK": self._mm_dK[ii],
            "d2K": self._mm_d2K[ii],
            "D": self._mm_D[ii],
            "dD": self._mm_dD[ii],
            "d2D": self._mm_d2D[ii],
            "Omega": self._Omegas[ii],
            "dOmega": self._mm_dOmega[ii],
        }

    def _mm_in_range(self, j):
        """The actions j as an array, after checking that the family holds
        their tori: a family of several tori those between its smallest and
        its largest action (it is not extrapolated), and a single torus only
        itself. Actions within round-off of the range are moved onto it."""
        j = numpy.asarray(j, dtype="float")
        if numpy.any(j < 0.0):
            raise ValueError("The action must be non-negative")
        lo, hi = numpy.amin(self._js), numpy.amax(self._js)
        tol = 1e-10 * (1.0 + numpy.fabs(j))
        if numpy.any(j < lo - tol) or numpy.any(j > hi + tol):
            raise ValueError(
                f"Action outside of the range [{lo}, {hi}] of the tori that this "
                "instance was set up with"
                + (
                    "; a single torus can only be evaluated at its own action"
                    if lo == hi
                    else ""
                )
            )
        return numpy.clip(j, lo, hi)

    def _mm_xp_of_angle(self, j, angle):
        """
        The canonical evaluation: position and momentum at a requested
        action and angle, through the momentum-matched map.

        This is the composition the construction is built to deliver -- the
        angle shift, the auxiliary's inverse, and the inverse cotangent lift
        -- with every ingredient either closed form or a derivative of the
        stored interpolants.  The tables are read once per call.

        Parameters
        ----------
        j : float or numpy.ndarray
            Action(s). The actions and the angles broadcast against each
            other by numpy's rules: a scalar action with an array of angles
            evaluates one torus at those angles; an array of actions with a
            scalar angle evaluates that angle on every torus; arrays of the
            same shape are paired element by element, each star on its own
            torus at its own angle; and actions of shape (n,1) with angles
            of shape (m,) return every angle on every torus as (n,m) arrays.
        angle : float or numpy.ndarray
            Angle(s).

        Returns
        -------
        tuple
            (x, p) at the requested actions and angles, in their broadcast
            shape.

        Notes
        -----
        - 2026-08-29 - Written - Bovy (UofT)
        - 2026-11-08 - Arrays of actions, broadcast against the angles - Bovy (UofT)
        """
        j = self._mm_in_range(j)
        angle = numpy.atleast_1d(numpy.array(angle, dtype="float"))
        shape = numpy.broadcast_shapes(j.shape, angle.shape)
        j = numpy.broadcast_to(j, shape).ravel()
        angle = numpy.broadcast_to(angle, shape).ravel()
        # the zero-action torus is the point at the bottom of the potential
        x, p = numpy.zeros_like(j), numpy.zeros_like(j)
        lib = j > 0.0
        if numpy.any(lib):
            x[lib], p[lib] = _chunked(
                self._mm_xp_points,
                int(lib.sum()),
                j[lib],
                angle[lib],
                nharm=self._mm_npt,
            )
        return x.reshape(shape), p.reshape(shape)

    def _mm_xp_points(self, j, angle):
        """Position and momentum at the (action, angle) pairs j, angle, all
        with j > 0: the tables once per distinct torus, then one row per
        point"""
        ju, inv = numpy.unique(j, return_inverse=True)
        D, dD, K, dK = self._mm_tables(ju)
        tables = (D[inv], dD[inv], K[inv], dK[inv])
        tau = self._mm_tau_of_angle(j, angle, tables=tables)
        x, p, _ = self._mm_eval_tau(j, tau, tables)
        return x, p

    # ------------------------------------------------ backend (jax/torch) path
    # The momentum-matched evaluation natively in jax/torch. The stored tables
    # are scipy PPolys (Hermite splines in the action), evaluated here through
    # eval_ppoly, so the map is differentiable in the action as well as in the
    # angles.
    def _mm_spline_backend(self, xp, name, j, nu):
        """The family's Hermite interpolant ``name`` ("D", "K" or "E") or its
        J-derivative (nu=1) at action j in namespace xp: the backend-built
        tables if the family was constructed on a backend, else the scipy ones."""

        def _lin(j0, y0, dy0):
            # a one-node family's tangent line; for an array of actions, one
            # row of a vector-valued table (D) per action
            dj = j - j0
            if getattr(y0, "ndim", 0) and getattr(dj, "ndim", 0):
                dj = dj[..., None]
            return y0 + dy0 * dj if nu == 0 else dy0 + 0.0 * dj

        if self._mm_bk is not None:
            tab = self._mm_bk["tabs"][name]
            if tab[0] == "lin":
                return _lin(*tab[1:])
            return eval_ppoly(xp, tab[0], tab[1], j, nu=nu)
        spl = {"D": self._mm_Dspl, "K": self._mm_Kspl, "E": self._mm_E}[name]
        if isinstance(spl, LinearHermite):
            dev = device_of(j)
            y0 = asarray_on_device(xp, spl._y0, dev)
            dy0 = asarray_on_device(xp, spl._dy0, dev)
            return _lin(spl._j0, y0, dy0)
        return eval_ppoly(xp, spl.x, spl.c, j, nu=nu)

    def _mm_tables_backend(self, xp, j):
        """(D, dD/dj, K, dK/dj) at action j, as in _mm_tables, in namespace xp."""
        return tuple(
            self._mm_spline_backend(xp, name, j, nu)
            for name in ("D", "K")
            for nu in (0, 1)
        )

    def _mm_namespace(self, xp):
        """A family built on a backend evaluates there whatever the inputs, so
        derivatives in the potential's parameters reach every output."""
        if self._mm_bk is None or xp is not numpy or getattr(self, "_mm_host", False):
            return xp
        return self._mm_bk["xp"]

    def _mm_in_range_backend(self, xp, j):
        """_mm_in_range in namespace xp (it raises for concrete actions only)"""
        if self._mm_bk is not None:
            js = stop_gradient(self._mm_bk["js"])
        else:
            js = asarray_on_device(xp, self._js, device_of(j))
        lo, hi = xp.min(js), xp.max(js)
        tol = 1e-10 * (1.0 + xp.abs(j))
        bad = xp.any((j < 0.0) | (j < lo - tol) | (j > hi + tol))
        if has_concrete_truth_value(bad) and concretely_true(bad):
            self._mm_in_range(as_numpy(j))  # raises, with numpy's message
        return xp.where(j < lo, lo, xp.where(j > hi, hi, j))

    def _mm_dEdj_backend(self, xp, j):
        """The map's frequency dE/dJ (as _mm_dEdj) at action j, in namespace xp."""
        j_in = xp.asarray(j) * 1.0
        j = self._mm_in_range_backend(xp, at_least_float64(j_in))
        return match_input_dtype(self._mm_spline_backend(xp, "E", j, 1), j_in)

    def _mm_xvFreqs_backend(self, xp, j, angle):
        """
        The momentum-matched evaluation (as _mm_xvFreqs) natively in xp:
        position, velocity, and frequency on the torus of action j,
        differentiable in j and in the angles.

        The anomaly at each angle is the root of the angle relation, which is
        monotone on [0, 2 pi], found by the backend brentq: its final Newton
        step carries the implicit-function gradient through the tables to j
        and to the angles. The zero-action torus is the point at the bottom.

        Notes
        -----
        - 2026-10-04 - Written - Bovy (UofT)
        """
        dev = device_of(j, angle)
        j = asarray_on_device(xp, j, dev) * 1.0
        angle = asarray_on_device(xp, angle, dev) * 1.0
        angle_in = angle
        if j.ndim == 0:  # one torus at many angles
            angle = xp.reshape(angle, (-1,))
            shape = angle.shape
        else:  # many tori, broadcast against the angles: one table row each
            j, angle = xp.broadcast_arrays(j, angle)
            shape = j.shape
            j, angle = xp.reshape(j, (-1,)), xp.reshape(angle, (-1,))
        j, angle = at_least_float64(j, angle)
        j = self._mm_in_range_backend(xp, j)
        pos = j > 0.0
        # the j = 0 torus is the point at the bottom; its dead branch reads the
        # tables at a grid action, where they are finite
        jtop = (
            stop_gradient(self._mm_bk["js"][-1])
            if self._mm_bk is not None
            else float(numpy.amax(self._js)) or 1.0
        )
        jsafe = xp.where(pos, j, jtop)
        tables = self._mm_tables_backend(xp, jsafe)
        target = xp.remainder(angle + 0.5 * numpy.pi, 2.0 * numpy.pi)

        def _resid(tau, D, dDdj, K, dKdj, jj, tgt):
            return _mm_kernel(xp, tau, jj, D, dDdj, K, dKdj)[2] + 0.5 * numpy.pi - tgt

        lo = xp.zeros_like(target)
        tau = _backend_brentq(
            _resid,
            lo,
            lo + 2.0 * numpy.pi,
            args=(*tables, jsafe, target),
            bracket_width=2.0 * numpy.pi,
            # the relation is the auxiliary's angle plus small corrections, so
            # the requested angle starts Newton within a few percent (as numpy)
            guess=target,
            newton_steps=8,  # round-off by 7 in isothermal and KG disks
        )
        x, p, _, _ = _mm_kernel(xp, tau, jsafe, *tables)
        x = xp.reshape(xp.where(pos, x, 0.0), shape)
        p = xp.reshape(xp.where(pos, p, 0.0), shape)
        Om = self._mm_spline_backend(xp, "E", j, 1)
        if j.ndim:
            Om = xp.reshape(Om, shape)
        return (
            match_input_dtype(x, angle_in),
            match_input_dtype(p, angle_in),
            match_input_dtype(Om, angle_in),
        )

    def _mm_E_dispatch(self, j):
        """E(J) of the family's Hermite energy interpolant (setup_interp=True)."""
        xp = self._mm_namespace(get_namespace(j))
        if xp is numpy:
            return self._mm_E(j)
        j_in = xp.asarray(j) * 1.0
        j = at_least_float64(j_in)
        return match_input_dtype(self._mm_spline_backend(xp, "E", j, 0), j_in)

    def _mm_J_of_E_dispatch(self, E):
        """J(E), the inverse of E(J) (setup_interp=True); see _mm_J_of_E. On a
        backend the root is bracketed by the grid extended by one interval at
        each end (where E(J) stays monotonic), and is differentiable in E."""
        xp = self._mm_namespace(get_namespace(E))
        if xp is numpy:
            return self._mm_J_of_E(E)
        E_in = xp.asarray(E) * 1.0
        E = at_least_float64(E_in)
        # as for the actions (_mm_in_range_backend): raises for concrete
        # energies beyond the tori, clips under a trace
        if self._mm_bk is not None:
            Es = stop_gradient(self._mm_bk["Es"])
        else:
            Es = asarray_on_device(xp, self._Es, device_of(E))
        lo, hi = xp.min(Es), xp.max(Es)
        tol = 1e-10 * (1.0 + xp.abs(E))
        bad = xp.any((E < lo - tol) | (E > hi + tol))
        if has_concrete_truth_value(bad) and concretely_true(bad):
            self._mm_J_of_E(as_numpy(E))  # raises, with numpy's message
        E = xp.where(E < lo, lo, xp.where(E > hi, hi, E))
        if self._nE == 1:  # E(J) is the node's tangent line
            j0 = self._mm_bk["js"][0] if self._mm_bk is not None else self._js[0]
            E0 = self._mm_spline_backend(xp, "E", j0 + 0.0 * E, 0)
            Om0 = self._mm_spline_backend(xp, "E", j0 + 0.0 * E, 1)
            return match_input_dtype(j0 + (E - E0) / Om0, E_in)
        js = stop_gradient(self._mm_bk["js"]) if self._mm_bk is not None else self._js
        lo = xp.zeros_like(E) + (js[0] - (js[1] - js[0]))
        hi = xp.zeros_like(E) + (js[-1] + (js[-1] - js[-2]))
        out = _backend_brentq(
            lambda jj, tE: self._mm_spline_backend(xp, "E", jj, 0) - tE,
            lo,
            hi,
            args=(E,),
        )
        return match_input_dtype(out, E_in)

    def _J_lookup_backend(self, xp, E):
        """J(E) at a grid energy (as J), in namespace xp: the stored action, with
        the derivative dJ/dE = 1 / Omega of the torus (against the torus's own
        energy, which moves with a potential parameter when set up by zmax=)."""
        E_in = xp.asarray(E) * 1.0
        E = at_least_float64(E_in)
        dev = device_of(E)
        if self._mm_bk is not None:
            # the family's energies, which move with a potential parameter
            # for tori set up from their heights
            Ef = self._mm_bk["Es"]
            Es = asarray_on_device(xp, stop_gradient(Ef), dev)
        else:
            Ef = Es = asarray_on_device(xp, self._Es, dev)
        indx = xp.argmin(xp.abs(E - Es))
        if has_concrete_truth_value(E) and concretely_true(
            xp.abs(E - Es[indx]) > 1e-10
        ):
            raise ValueError(
                "Given energy not found; please specify an energy used in the initialization of the instance"
            )
        if self._mm_bk is not None:
            js, Om = self._mm_bk["js"][indx], self._mm_bk["Om"][indx]
        else:
            js = asarray_on_device(xp, self._js, dev)[indx]
            Om = asarray_on_device(xp, self._Omegas, dev)[indx]
        dE = (E - stop_gradient(E)) - (Ef[indx] - stop_gradient(Ef[indx]))
        return match_input_dtype(js + dE / Om, E_in)

    def _E_backend(self, xp, j):
        """E(j) (as E) in namespace xp: an explicit torus's energy, with the
        derivative dE/dJ = Omega of the torus (and, as the torus moves with a
        potential parameter, against its own action), or the family's E(J)"""
        j_in = xp.asarray(j) * 1.0
        j = at_least_float64(j_in)
        dev = device_of(j)
        if self._mm_bk is not None:
            js = self._mm_bk["js"]
        else:
            js = asarray_on_device(xp, self._js, dev)
        if not self._interp:
            indx = xp.argmin(xp.abs(j - stop_gradient(js)))
            if has_concrete_truth_value(j) and concretely_true(
                xp.abs(j - js[indx]) > 1e-10 * (1.0 + xp.abs(j))
            ):
                raise ValueError(
                    "Given action not found; please specify the action of a torus used in the initialization of the instance"
                )
            if self._mm_bk is not None:
                Om = self._mm_bk["Om"][indx]
            else:
                Om = asarray_on_device(xp, self._Omegas, dev)[indx]
            dj = j - js[indx]
            if self._mm_bk is not None:
                Es = self._mm_bk["Es"]
            else:
                Es = asarray_on_device(xp, self._Es, dev)
            return match_input_dtype(Es[indx] + Om * (dj - stop_gradient(dj)), j_in)
        # a family does not extend beyond its tori, and a single torus has
        # only its own action
        j = self._mm_in_range_backend(xp, j)
        return match_input_dtype(self._E_ip(j), j_in)

    # ------------------------------------- legacy evaluation, jax/torch path
    # The tables are built on numpy; the evaluation runs natively, differentiable
    # in the action and the angles.
    def _interp_rows_backend(self, xp, filtered, E, ncols):
        """Rows of a spline-filtered (torus, coefficient) table at energies E,
        as nSn & co. do with ndimage.map_coordinates (NaN outside the grid;
        scipy's 'constant' mode equals 'mirror' for the in-grid queries)."""
        E = xp.reshape(at_least_float64(xp.asarray(E) * 1.0), (-1,))
        # in the grid up to round-off: E(J) from the PPoly can land an ulp past
        # an edge energy that the FITPACK spline returns exactly
        tol = 1e-12 * (self._Emax - self._Emin)
        inside = (E >= self._Emin - tol) & (E <= self._Emax + tol)
        row = xp.clip(
            (E - self._Emin) / (self._Emax - self._Emin) * (self._nE - 1.0),
            0.0,
            self._nE - 1.0,
        )
        rows = xp.reshape(
            row[:, None] + xp.zeros((1, ncols), dtype=row.dtype, device=device_of(row)),
            (-1,),
        )
        cols = asarray_on_device(
            xp, numpy.tile(numpy.arange(ncols, dtype=float), E.shape[0]), device_of(E)
        )
        vals = xp.reshape(
            _backend_map_coordinates(filtered, xp.stack([rows, cols]), order=3),
            (E.shape[0], ncols),
        )
        return xp.where(inside[:, None], vals, xp.nan)

    def _Freqs_legacy_backend(self, xp, j):
        """The legacy frequency (as _Freqs) in namespace xp."""
        j_in = xp.asarray(j) * 1.0
        j = xp.reshape(at_least_float64(j_in), ())
        if self._interp:
            return match_input_dtype(self.Omega(self._E_ip(j)), j_in)
        js = asarray_on_device(xp, self._js, device_of(j))
        indx = xp.argmin(xp.abs(j - js))
        if has_concrete_truth_value(j) and concretely_true(
            xp.abs(j - js[indx]) > 1e-10
        ):
            raise ValueError(
                "Given action/energy not found, to use interpolation, initialize with setup_interp=True"
            )
        Om = asarray_on_device(xp, self._Omegas, device_of(j))[indx]
        return match_input_dtype(Om + 0.0 * j, j_in)

    def _xvFreqs_legacy_backend(self, xp, j, angle):
        """
        The legacy evaluation (as _xvFreqs) natively in xp: the auxiliary angle
        is the root of the monotone angle relation on [0, 2 pi] (backend brentq,
        whose Newton polish carries the implicit-function gradient), then the
        harmonic inverse and the point transformation.

        Notes
        -----
        - 2026-10-04 - Written - Bovy (UofT)
        """
        dev = device_of(j, angle)
        j = xp.reshape(asarray_on_device(xp, j, dev) * 1.0, ())
        angle = xp.reshape(asarray_on_device(xp, angle, dev) * 1.0, (-1,))
        angle_in = angle
        j, angle = at_least_float64(j, angle)
        if not self._interp:
            js = asarray_on_device(xp, self._js, dev)
            indx = xp.argmin(xp.abs(j - js))
            if has_concrete_truth_value(j) and concretely_true(
                xp.abs(j - js[indx]) > 1e-10
            ):
                raise ValueError(
                    "Given action/energy not found, to use interpolation, initialize with setup_interp=True"
                )

            def tab(a):
                return asarray_on_device(xp, a, dev)[indx]

            tjaoffset, tnSn, tdSndJ = (
                tab(self._jaoffset),
                tab(self._nSn),
                tab(self._dSndJ),
            )
            tOmegaHO, tOmega = tab(self._OmegaHO), tab(self._Omegas)
            txmax, tptxmax = tab(self._xmaxs), tab(self._pt_xmaxs)
            tptcoeffs, tptderivcoeffs = tab(self._pt_coeffs), tab(self._pt_deriv_coeffs)
            trowcoord = (
                xp.astype(indx, j.dtype) if hasattr(xp, "astype") else indx * 1.0
            )
        else:
            tE = xp.reshape(self._E_ip(j), ())
            tjaoffset = self.jaoffset(tE)
            tnSn = self.nSn(tE)[0]
            tdSndJ = self.dSndJ(tE)[0]
            tOmegaHO, tOmega = self.OmegaHO(tE), self.Omega(tE)
            txmax, tptxmax = self.xmax(tE), self.ptxmax(tE)
            tptcoeffs = self.pt_coeffs(tE)[0]
            tptderivcoeffs = self.pt_deriv_coeffs(tE)[0]
            trowcoord = (tE - self._Emin) / (self._Emax - self._Emin) * (self._nE - 1.0)
        n = asarray_on_device(xp, self._nforSn * 1.0, dev)
        if self._pt_exact and self._pt_only:
            anglea = angle
            ja = (j + tjaoffset) + 0.0 * angle
        else:
            target = xp.remainder(angle, 2.0 * numpy.pi)

            def _resid(a, dS, tgt):
                return a + 2.0 * xp.sum(dS * xp.sin(n * a[:, None]), axis=1) - tgt

            lo = xp.zeros_like(target)
            anglea = _backend_brentq(
                _resid,
                lo,
                lo + 2.0 * numpy.pi,
                args=(tdSndJ, target),
                bracket_width=2.0 * numpy.pi,
                guess=target,
                newton_steps=8,
            )
            ja = (j + tjaoffset) + 2.0 * xp.sum(
                tnSn * xp.cos(n * anglea[:, None]), axis=1
            )
        amp = xp.sqrt(2.0 * ja / tOmegaHO)
        xa, va = amp * xp.sin(anglea), amp * tOmegaHO * xp.cos(anglea)
        if self._pt_exact:
            x = txmax * _ptxa_eval_backend(
                xp,
                xa / tptxmax,
                trowcoord,
                self._pt_filtered[0],
                self._pt_nmesh,
                self._exact_pt_spl_deg,
            )
            v = (
                va
                / tptxmax
                * txmax
                * _ptxa_eval_backend(
                    xp,
                    xa / tptxmax,
                    trowcoord,
                    self._pt_filtered[1],
                    self._pt_nmesh,
                    self._exact_pt_spl_deg,
                )
            )
        else:
            x = txmax * _polyval_backend(xp, xa / tptxmax, tptcoeffs)
            v = (
                va
                / tptxmax
                * txmax
                * _polyval_backend(xp, xa / tptxmax, tptderivcoeffs)
            )
        return (
            match_input_dtype(x, angle_in),
            match_input_dtype(v, angle_in),
            match_input_dtype(tOmega + 0.0 * j, angle_in),
        )

    def _setup_pointtransform_exact(self, pt_nxa):
        # Setup the exact point transformation for each torus by direct
        # quadrature of the time-from-midplane profile and monotone spline
        # inversion (the map equates times along the true and auxiliary
        # orbits; its profile integrand is regular everywhere, including at
        # the turning point); the result is stored as the normalized mapping
        # x/xmax(xa/ptxmax) sampled on the fixed mesh self._pt_xamesh and is
        # evaluated using spline interpolation. _pt_deriv_coeffs and
        # _pt_deriv2_coeffs are not used in this case (derivatives come from
        # the spline), but are kept for shape compatibility
        # The mapping is stored sampled on a mesh that extends beyond the
        # [-1,1] range of the normalized coordinate, because the stored
        # arrays are evaluated using ndimage 2D-spline interpolation whose
        # mirror boundary condition would otherwise distort the interpolation
        # near the turning points; the padding pushes that edge artifact,
        # which decays geometrically, well below the ODE tolerance inside
        # [-1,1]
        self._pt_nmesh = 2 * pt_nxa - 1
        self._pt_pad = 4 * self._exact_pt_spl_deg + 16
        dmesh = 2.0 / (self._pt_nmesh - 1.0)
        self._pt_xamesh = numpy.linspace(
            -1.0 - self._pt_pad * dmesh,
            1.0 + self._pt_pad * dmesh,
            self._pt_nmesh + 2 * self._pt_pad,
        )
        # Initialize all tori to the identity mapping (which remains the
        # mapping used for small J); for the exact point transformation, the
        # deriv arrays hold the derivatives of the normalized mapping with
        # respect to the normalized coordinate sampled on the same mesh
        self._pt_coeffs = numpy.tile(self._pt_xamesh, (self._nE, 1))
        self._pt_deriv_coeffs = numpy.ones_like(self._pt_coeffs)
        self._pt_deriv2_coeffs = numpy.zeros_like(self._pt_coeffs)
        xanormmesh = numpy.linspace(0.0, 1.0, pt_nxa)
        # Just use the identity for small J
        zIndx = self._js < 1e-10
        self._pt_xmaxs[zIndx] = self._xmaxs[zIndx] + 1e-10  # avoid /0
        gIndx = True ^ zIndx
        if numpy.any(gIndx):
            # Aux. torus = harmonic-oscillator torus with the same action
            # (because omega = Omega, this is also the same-frequency torus)
            Es = self._Es[gIndx]
            xmaxs = self._xmaxs[gIndx]
            ng = numpy.sum(gIndx)
            # Construct the equal-time map by direct quadrature and monotone
            # inversion instead of integrating its defining ODE: writing the
            # normalized position as y = x/xmax = sin(chi), the time from the
            # midplane is t(chi) = xmax int_0^chi dchi' / sqrt(Q), with
            # Q = v^2/(1-y^2) regular over the whole quarter period
            # (Q -> -F(xmax) xmax at the turning point), and the map is
            # chi(thetaa) = t^{-1}(thetaa/omega). Using time normalized by
            # the quarter period enforces the exact turning-point closure
            # pi(xa_max) = xmax without relying on the accuracy of omega, and
            # the composite Gauss-Legendre quadrature has no tolerance knob:
            # every profile is at machine precision on the chi mesh
            Qmax = -evaluatelinearForces(self._pot, xmaxs, use_physical=False) * xmaxs
            nchimesh = numpy.amax([4 * pt_nxa, 801])
            chimesh = numpy.linspace(0.0, numpy.pi / 2.0, nchimesh)
            midp = 0.5 * (chimesh[:-1] + chimesh[1:])
            half = 0.5 * (chimesh[1:] - chimesh[:-1])
            nodes = (midp[:, None] + half[:, None] * _GLX[None, :]).ravel()
            sinn, cosn2 = numpy.sin(nodes), numpy.cos(nodes) ** 2.0
            v2 = 2.0 * (
                Es[:, None]
                - evaluatelinearPotentials(
                    self._pot,
                    (xmaxs[:, None] * sinn[None, :]).ravel(),
                    use_physical=False,
                ).reshape(ng, len(nodes))
            )
            v2[v2 < 0.0] = 0.0
            Q = numpy.empty_like(v2)
            reg = cosn2 > 1e-6
            Q[:, reg] = v2[:, reg] / cosn2[None, reg]
            Q[:, True ^ reg] = numpy.tile(Qmax[:, None], (1, numpy.sum(True ^ reg)))
            Q[Q < numpy.finfo(float).tiny] = numpy.finfo(float).tiny
            panels = (
                (half[None, :, None] * _GLW[None, None, :])
                * (1.0 / numpy.sqrt(Q)).reshape(ng, len(half), len(_GLX))
            ).sum(axis=-1)
            tmesh = numpy.hstack(
                (numpy.zeros((ng, 1)), numpy.cumsum(panels, axis=1))
            )  # time / xmax on the chi mesh; only ratios to t(pi/2) are used
            xanormmesh = numpy.linspace(0.0, 1.0, pt_nxa)
            ttargets = (
                numpy.arcsin(xanormmesh)[None, :]
                / (numpy.pi / 2.0)
                * tmesh[:, -1][:, None]
            )
            ynorm = numpy.empty((ng, pt_nxa))
            for jj in range(ng):
                ynorm[jj] = numpy.sin(
                    interpolate.InterpolatedUnivariateSpline(
                        tmesh[jj], chimesh, k=self._exact_pt_spl_deg
                    )(ttargets[jj])
                )
            ynorm[:, 0] = 0.0
            ynorm[:, -1] = 1.0
            # Odd reflection onto the full [-1,1] mesh (symmetric potential)
            ynormfull = numpy.hstack((-ynorm[:, :0:-1], ynorm))
            # Represent as a spline and sample the mapping and its
            # derivatives on the extended mesh (polynomial extrapolation of
            # the end pieces beyond [-1,1], see above)
            coremesh = numpy.linspace(-1.0, 1.0, self._pt_nmesh)
            for tynorm, ii in zip(ynormfull, numpy.arange(self._nE)[gIndx]):
                tspl = interpolate.InterpolatedUnivariateSpline(
                    coremesh, tynorm, k=self._exact_pt_spl_deg
                )
                self._pt_coeffs[ii] = tspl(self._pt_xamesh)
                self._pt_deriv_coeffs[ii] = tspl(self._pt_xamesh, nu=1)
                self._pt_deriv2_coeffs[ii] = tspl(self._pt_xamesh, nu=2)
        # Store spline-filtered versions for fast 2D-spline evaluation of the
        # mapping and its derivatives at (torus,xa/ptxmax) points
        self._pt_filtered = tuple(
            ndimage.spline_filter(arr, order=self._exact_pt_spl_deg)
            for arr in (
                self._pt_coeffs,
                self._pt_deriv_coeffs,
                self._pt_deriv2_coeffs,
            )
        )
        return None

    def _create_xgrid(self):
        # Find x grid for regular grid in auxiliary angle (thetaa)
        # in practice only need to map 0 < thetaa < pi/2  to +x with +v bc symm
        # To efficiently start the search, we first compute thetaa for a dense
        # grid in x (at +v)
        xgrid = numpy.linspace(-1.0, 1.0, 2 * self._nta)
        xs = xgrid * numpy.atleast_2d(self._pt_xmaxs).T
        if self._pt_exact:
            # For the exact point transformation, the positional
            # ptcoeffs-style arguments carry the row index of each point's
            # torus in the grid of tori instead of polynomial coefficients
            tptcoeffs = numpy.tile(
                numpy.arange(self._nE, dtype="float"), (xs.shape[1], 1)
            ).T
            tptderivcoeffs = tptcoeffs
        else:
            tptcoeffs = numpy.rollaxis(
                numpy.tile(self._pt_coeffs, (xs.shape[1], 1, 1)), 1
            )
            tptderivcoeffs = numpy.rollaxis(
                numpy.tile(self._pt_deriv_coeffs, (xs.shape[1], 1, 1)), 1
            )
        xta = _anglea(
            xs,
            numpy.tile(self._Es, (xs.shape[1], 1)).T,
            self._pot,
            numpy.tile(self._hoaa._omega, (xs.shape[1], 1)).T,
            tptcoeffs,
            tptderivcoeffs,
            numpy.tile(self._xmaxs, (xs.shape[1], 1)).T,
            numpy.tile(self._pt_xmaxs, (xs.shape[1], 1)).T,
            **self._pt_eval_kwargs,
        )
        xta[numpy.isnan(xta)] = 0.0  # Zero energy orbit -> NaN
        # Now use Newton-Raphson to iterate to a regular grid
        cindx = numpy.nanargmin(
            numpy.fabs(
                (xta - numpy.rollaxis(numpy.atleast_3d(self._thetaa), 1) + numpy.pi)
                % (2.0 * numpy.pi)
                - numpy.pi
            ),
            axis=2,
        )
        xgrid = xgrid[cindx].T * numpy.atleast_2d(self._pt_xmaxs).T
        if self._pt_exact:
            # With the exact point transformation, the auxiliary angle is
            # simply the harmonic-oscillator angle of xa on the auxiliary
            # torus, so the grid follows in closed form; the Newton-Raphson
            # iteration below then merely polishes this to be exactly
            # consistent with the stored spline representation
            xgrid = numpy.atleast_2d(self._pt_xmaxs).T * numpy.sin(self._thetaa)
        Egrid = numpy.tile(self._Es, (self._nta, 1)).T
        omegagrid = numpy.tile(self._hoaa._omega, (self._nta, 1)).T
        xmaxgrid = numpy.tile(self._xmaxs, (self._nta, 1)).T
        ptxmaxgrid = numpy.tile(self._pt_xmaxs, (self._nta, 1)).T
        if self._pt_exact:
            ptcoeffsgrid = numpy.tile(
                numpy.arange(self._nE, dtype="float"), (self._nta, 1)
            ).T
            ptderivcoeffsgrid = ptcoeffsgrid
            ptderiv2coeffsgrid = ptcoeffsgrid
        else:
            ptcoeffsgrid = numpy.rollaxis(
                numpy.tile(self._pt_coeffs, (self._nta, 1, 1)), 1
            )
            ptderivcoeffsgrid = numpy.rollaxis(
                numpy.tile(self._pt_deriv_coeffs, (self._nta, 1, 1)), 1
            )
            ptderiv2coeffsgrid = numpy.rollaxis(
                numpy.tile(self._pt_deriv2_coeffs, (self._nta, 1, 1)), 1
            )
        ta = _anglea(
            xgrid,
            Egrid,
            self._pot,
            omegagrid,
            ptcoeffsgrid,
            ptderivcoeffsgrid,
            xmaxgrid,
            ptxmaxgrid,
            **self._pt_eval_kwargs,
        )
        mta = numpy.tile(self._thetaa, (len(self._Es), 1))
        # Now iterate
        cntr = 0
        unconv = numpy.ones(xgrid.shape, dtype="bool")
        # We'll fill in the -v part using the +v, also remove the endpoints
        unconv[:, self._nta // 4 : 3 * self._nta // 4 + 1] = False
        # Also don't bother with J=0 torus
        unconv[numpy.tile(self._js, (self._nta, 1)).T < 1e-10] = False
        dta = (ta[unconv] - mta[unconv] + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        unconv[unconv] = numpy.fabs(dta) > self._angle_tol
        # Don't allow too big steps
        maxdx = numpy.tile(self._pt_xmaxs / float(self._nta), (self._nta, 1)).T
        while not self._bisect:
            dtadx = _danglea(
                xgrid[unconv],
                Egrid[unconv],
                self._pot,
                omegagrid[unconv],
                ptcoeffsgrid[unconv],
                ptderivcoeffsgrid[unconv],
                ptderiv2coeffsgrid[unconv],
                xmaxgrid[unconv],
                ptxmaxgrid[unconv],
                **self._pt_eval_kwargs,
            )
            dta = (ta[unconv] - mta[unconv] + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
            dx = -dta / dtadx
            dx[numpy.fabs(dx) > maxdx[unconv]] = (numpy.sign(dx) * maxdx[unconv])[
                numpy.fabs(dx) > maxdx[unconv]
            ]
            xgrid[unconv] += dx
            xgrid[unconv * (xgrid > ptxmaxgrid)] = ptxmaxgrid[
                unconv * (xgrid > ptxmaxgrid)
            ]
            xgrid[unconv * (xgrid < -ptxmaxgrid)] = -ptxmaxgrid[
                unconv * (xgrid < -ptxmaxgrid)
            ]
            newta = _anglea(
                xgrid[unconv],
                Egrid[unconv],
                self._pot,
                omegagrid[unconv],
                ptcoeffsgrid[unconv],
                ptderivcoeffsgrid[unconv],
                xmaxgrid[unconv],
                ptxmaxgrid[unconv],
                **self._pt_eval_kwargs,
            )
            ta[unconv] = newta
            unconv[unconv] = numpy.fabs(dta) > self._angle_tol
            cntr += 1
            if numpy.sum(unconv) == 0:
                break
            if cntr > self._maxiter:
                warnings.warn(
                    "Torus mapping with Newton-Raphson did not converge in {} iterations, falling back onto simple bisection (increase maxiter to try harder with Newton-Raphson)".format(
                        self._maxiter
                    ),
                    galpyWarning,
                )
                break
        if self._bisect or cntr > self._maxiter:
            # Reset cntr
            cntr = 0
            # Start from nearest guess from below
            new_xgrid = numpy.linspace(-1.0, 1.0, 2 * self._nta)
            da = (
                xta - numpy.rollaxis(numpy.atleast_3d(self._thetaa), 1) + numpy.pi
            ) % (2.0 * numpy.pi) - numpy.pi
            da[da >= 0.0] = -numpy.nanmax(numpy.fabs(da)) - 0.1
            cindx = numpy.nanargmax(da, axis=2)
            tryx_min = (new_xgrid[cindx].T * numpy.atleast_2d(self._pt_xmaxs).T)[unconv]
            dx = (
                2.0 / (2.0 * self._nta - 1) * ptxmaxgrid
            )  # delta of initial x grid above
            while True:
                dx *= 0.5
                xgrid[unconv] = tryx_min + dx[unconv]
                newta = (
                    _anglea(
                        xgrid[unconv],
                        Egrid[unconv],
                        self._pot,
                        omegagrid[unconv],
                        ptcoeffsgrid[unconv],
                        ptderivcoeffsgrid[unconv],
                        xmaxgrid[unconv],
                        ptxmaxgrid[unconv],
                        **self._pt_eval_kwargs,
                    )
                    + 2.0 * numpy.pi
                ) % (2.0 * numpy.pi)
                ta[unconv] = newta
                dta = (newta - mta[unconv] + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
                tryx_min[newta < mta[unconv]] = xgrid[unconv][newta < mta[unconv]]
                unconv[unconv] = numpy.fabs(dta) > self._angle_tol
                tryx_min = tryx_min[numpy.fabs(dta) > self._angle_tol]
                cntr += 1
                if numpy.sum(unconv) == 0:
                    break
                if cntr > self._maxiter:
                    warnings.warn(
                        "Torus mapping with bisection did not converge in {} iterations".format(
                            self._maxiter
                        )
                        + " for energies:"
                        + "".join(f" {k:g}" for k in sorted(set(Egrid[unconv]))),
                        galpyWarning,
                    )
                    break
        xgrid[:, self._nta // 4 + 1 : self._nta // 2 + 1] = xgrid[:, : self._nta // 4][
            :, ::-1
        ]
        xgrid[:, self._nta // 2 + 1 : 3 * self._nta // 4 + 1] = xgrid[
            :, 3 * self._nta // 4 :
        ][:, ::-1]
        ta[:, self._nta // 4 + 1 : 3 * self._nta // 4] = _anglea(
            xgrid[:, self._nta // 4 + 1 : 3 * self._nta // 4],
            Egrid[:, self._nta // 4 + 1 : 3 * self._nta // 4],
            self._pot,
            omegagrid[:, self._nta // 4 + 1 : 3 * self._nta // 4],
            ptcoeffsgrid[:, self._nta // 4 + 1 : 3 * self._nta // 4],
            ptderivcoeffsgrid[:, self._nta // 4 + 1 : 3 * self._nta // 4],
            xmaxgrid[:, self._nta // 4 + 1 : 3 * self._nta // 4],
            ptxmaxgrid[:, self._nta // 4 + 1 : 3 * self._nta // 4],
            vsign=-1.0,
            **self._pt_eval_kwargs,
        )
        self._dta = (ta - mta + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        self._mta = mta
        # Store these, they are useful (obv. arbitrary to return xgrid
        # and not just store it...)
        self._Egrid = Egrid
        self._omegagrid = omegagrid
        self._ptcoeffsgrid = ptcoeffsgrid
        self._ptderivcoeffsgrid = ptderivcoeffsgrid
        self._ptderiv2coeffsgrid = ptderiv2coeffsgrid
        self._ptxmaxgrid = ptxmaxgrid
        self._xmaxgrid = xmaxgrid
        return xgrid

    @_plot_on_numpy
    def plot_convergence(
        self, E, overplot=False, return_gridspec=False, shift_action=None
    ):
        if self._momentum_matched:
            return self._plot_convergence_mm(
                E, overplot=overplot, return_gridspec=return_gridspec
            )
        if shift_action is None:
            shift_action = self._pt_deg > 1
        # First find the torus for this energy
        indx = numpy.nanargmin(numpy.fabs(E - self._Es))
        if numpy.fabs(E - self._Es[indx]) > 1e-10:
            raise ValueError(
                "Given energy not found; please specify an energy used in the initialization of the instance"
            )
        if not overplot:
            gs = gridspec.GridSpec(2, 3, height_ratios=[4, 1])
        else:
            gs = overplot  # confusingly, we overload the meaning of overplot
        # mapping of thetaa --> x
        pyplot.subplot(gs[0])
        plot.plot(
            self._thetaa,
            self._xgrid[indx],
            color="k",
            ls="--" if overplot else "-",
            ylabel=r"$x(\theta^A)$",
            gcf=True,
            overplot=overplot,
        )
        if not overplot:
            pyplot.gca().xaxis.set_major_formatter(NullFormatter())
        if not overplot:
            pyplot.subplot(gs[3])
            negv = (self._thetaa > numpy.pi / 2.0) * (
                self._thetaa < 3.0 * numpy.pi / 2.0
            )
            thetaa_out = numpy.empty_like(self._thetaa)
            one = numpy.ones(numpy.sum(True ^ negv))
            thetaa_out[True ^ negv] = _anglea(
                self._xgrid[indx][True ^ negv],
                E,
                self._pot,
                self._OmegaHO[indx],
                indx * one if self._pt_exact else self._pt_coeffs[indx],
                indx * one
                if self._pt_exact
                else numpy.tile(
                    self._pt_deriv_coeffs[indx], (numpy.sum(True ^ negv), 1)
                ),
                self._xmaxs[indx] * one,
                self._pt_xmaxs[indx] * one,
                vsign=1.0,
                **self._pt_eval_kwargs,
            )
            one = numpy.ones(numpy.sum(negv))
            thetaa_out[negv] = _anglea(
                self._xgrid[indx][negv],
                E,
                self._pot,
                self._OmegaHO[indx],
                indx * one if self._pt_exact else self._pt_coeffs[indx],
                indx * one
                if self._pt_exact
                else numpy.tile(self._pt_deriv_coeffs[indx], (numpy.sum(negv), 1)),
                self._xmaxs[indx] * one,
                self._pt_xmaxs[indx] * one,
                vsign=-1.0,
                **self._pt_eval_kwargs,
            )
            plot.plot(
                self._thetaa,
                ((thetaa_out - self._thetaa + numpy.pi) % (2.0 * numpy.pi)) - numpy.pi,
                color="k",
                gcf=True,
                xlabel=r"$\theta^A$",
                ylabel=r"$\theta^A[x(\theta^A)]-\theta^A$",
            )
        # Recovery of the nSn from J^A(theta^A) behavior
        pyplot.subplot(gs[1])
        plot.plot(
            self._thetaa,
            self._ja[indx],
            color="k",
            ls="--" if overplot else "-",
            ylabel=r"$J^A(\theta^A),J$",
            gcf=True,
            overplot=overplot,
        )
        pyplot.axhline(
            self._js[indx] + (0.0 if shift_action else self._jaoffset[indx]),
            color="k",
            ls="--",
        )
        if not overplot:
            pyplot.gca().xaxis.set_major_formatter(NullFormatter())
        if not overplot:
            pyplot.subplot(gs[4])
            plot.plot(
                self._thetaa,
                numpy.array(
                    [
                        self._js[indx]
                        + self._jaoffset[indx]
                        + 2.0 * numpy.sum(self._nSn[indx] * numpy.cos(self._nforSn * x))
                        for x in self._thetaa
                    ]
                )
                / self._ja[indx]
                - 1.0,
                color="k",
                xlabel=r"$\theta^A$",
                ylabel=r"$\delta J^A/J^A$",
                gcf=True,
            )
        # Recovery of the dSndJ from dJ^A/dJ(theta^A) behavior
        pyplot.subplot(gs[2])
        plot.plot(
            self._thetaa,
            self._djadj[indx] / numpy.nanmean(self._djadj[indx]),
            color="k",
            ls="--" if overplot else "-",
            ylabel=r"$\mathrm{d}J^A/\mathrm{d}J(\theta^A)$",
            gcf=True,
            overplot=overplot,
        )
        pyplot.axhline(1.0, color="k", ls="--")
        if not overplot:
            pyplot.gca().xaxis.set_major_formatter(NullFormatter())
        if not overplot:
            pyplot.subplot(gs[5])
            plot.plot(
                self._thetaa,
                numpy.array(
                    [
                        1.0
                        + 2.0
                        * numpy.sum(
                            self._nforSn
                            * self._dSndJ[indx]
                            * numpy.cos(self._nforSn * x)
                        )
                        for x in self._thetaa
                    ]
                )
                - self._djadj[indx] / numpy.nanmean(self._djadj[indx]),
                color="k",
                xlabel=r"$\theta^A$",
                ylabel=r"$\delta \mathrm{d}J^A/\mathrm{d}J(\theta^A)$",
                gcf=True,
            )
        pyplot.tight_layout()
        if return_gridspec:
            return gs
        else:
            return None

    def _plot_convergence_mm(self, E, overplot=False, return_gridspec=False):
        # The momentum-matched map on the torus of energy E: the anomaly map,
        # the matching residual, the reconstruction's energy error, and the
        # angle against the forward transformation
        indx = numpy.nanargmin(numpy.fabs(E - self._Es))
        if numpy.fabs(E - self._Es[indx]) > 1e-10:
            raise ValueError(
                "Given energy not found; please specify an energy used in the initialization of the instance"
            )
        J, xmax = self._js[indx], self._xmaxs[indx]
        tau, x, p, g, Jsweep, A, Om = self._mm_sweep(E, xmax, self._mm_nta)
        ms = 2.0 * numpy.arange(1, self._mm_npt + 1)
        eta = tau + numpy.sin(tau[:, None] * ms[None, :]) @ self._mm_D[indx]
        xr, pr = self._mm_xp_of_tau(J, tau)
        Er = 0.5 * pr**2.0 + evaluatelinearPotentials(self._pot, xr, use_physical=False)
        if J > 0.0:
            th = self._mm_angle_of_tau(J, tau)
            # the forward angle is undefined at the turning points
            keep = numpy.fabs(pr) > 1e-6 * numpy.amax(numpy.fabs(pr))
            _, _, thf = self._aAV.actionsFreqsAngles(xr[keep], pr[keep])
            dth = (th[keep] - thf + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        else:
            # the zero-action torus is a point with no angle to compare
            keep = numpy.ones(len(tau), dtype="bool")
            dth = numpy.zeros(len(tau))
        if not overplot:
            gs = gridspec.GridSpec(2, 2, hspace=0.3, wspace=0.3)
        else:
            gs = overplot  # confusingly, we overload the meaning of overplot
        panels = (
            (tau, eta - tau, r"$\eta - \tau$"),
            (
                tau,
                (J * (eta - numpy.sin(eta) * numpy.cos(eta)) - A) / (2.0 * numpy.pi * J)
                if J > 0.0
                else 0.0 * tau,
                r"$[A^A(\eta)-A(\tau)]/2\pi J$",
            ),
            (tau, Er / E - 1.0 if E != 0.0 else Er, r"$E(x,p)/E - 1$"),
            (tau[keep], dth, r"$\theta - \theta_{\mathrm{forward}}$"),
        )
        for ii, (xx, yy, ylabel) in enumerate(panels):
            pyplot.subplot(gs[ii])
            plot.plot(
                xx,
                yy,
                color="k",
                ls="--" if overplot else "-",
                gcf=True,
                overplot=overplot,
                xrange=[0.0, 2.0 * numpy.pi],
                xlabel=r"$\tau$",
                ylabel=ylabel,
            )
        if not overplot:
            pyplot.suptitle(rf"$E = {E:g}$")
        if return_gridspec:
            return gs
        else:
            return None

    @_plot_on_numpy
    def plot_power(self, Es, symm=True, overplot=False, return_gridspec=False, ls="-"):
        Es = numpy.sort(numpy.atleast_1d(Es))
        if self._momentum_matched:
            # the momentum-matched map's harmonics (all even) and their action
            # derivatives play the role of n S_n and dS_n/dJ
            nfor = 2.0 * numpy.arange(1, self._mm_npt + 1)
            tab1, tab2 = self._mm_D, self._mm_dD
            lab1, lab2, xlab = r"$|D_m|$", r"$|\mathrm{d}D_m/\mathrm{d}J|$", r"$m$"
            sl = slice(None)
        else:
            nfor, tab1, tab2 = self._nforSn, self._nSn, self._dSndJ
            lab1, lab2, xlab = r"$|nS_n|$", r"$|\mathrm{d}S_n/\mathrm{d}J|$", r"$n$"
            sl = slice(symm, None, symm + 1)
        minn_for_cmap = 4
        if len(Es) < minn_for_cmap:
            if not overplot:
                gs = gridspec.GridSpec(1, 2)
            else:
                gs = overplot  # confusingly, we overload the meaning of overplot
        else:
            if not overplot:
                outer = gridspec.GridSpec(1, 2, width_ratios=[2.0, 0.05], wspace=0.05)
                gs = gridspec.GridSpecFromSubplotSpec(
                    1, 2, subplot_spec=outer[0], wspace=0.35
                )
            else:
                raise RuntimeError(
                    f"plot_power with >= {minn_for_cmap} energies and overplot=True is not supported"
                )
        for ii, E in enumerate(Es):
            # First find the torus for this energy
            indx = numpy.nanargmin(numpy.fabs(E - self._Es))
            if numpy.fabs(E - self._Es[indx]) > 1e-10:
                raise ValueError(
                    "Given energy not found; please specify an energy used in the initialization of the instance"
                )
            # n S_n
            y = numpy.fabs(tab1[indx, sl])
            if len(Es) > 1 and E == Es[0]:
                y4minmax = numpy.fabs(tab1[:, sl])
                ymin = numpy.amax(
                    [numpy.amin(y4minmax[numpy.isfinite(y4minmax)]), 1e-17]
                )
                ymax = numpy.amax(y4minmax[numpy.isfinite(y4minmax)])
            elif len(Es) == 1:
                ymin = numpy.amax([numpy.amin(y[numpy.isfinite(y)]), 1e-17])
                ymax = numpy.amax(y[numpy.isfinite(y)])
            if len(Es) < minn_for_cmap:
                label = rf"$E = {E:g}$"
                color = f"C{ii}"
            else:
                label = None
                color = cm.plasma((E - Es[0]) / (Es[-1] - Es[0]))
            pyplot.subplot(gs[0])
            plot.plot(
                numpy.fabs(nfor[sl]),
                y,
                yrange=[ymin, ymax],
                ls=ls,
                gcf=True,
                semilogy=True,
                overplot=overplot,
                xrange=[0.0, nfor[-1]],
                label=label,
                color=color,
                xlabel=xlab,
                ylabel=lab1,
            )
            # d S_n / d J
            y = numpy.fabs(tab2[indx, sl])
            if len(Es) > 1 and E == Es[0]:
                y4minmax = numpy.fabs(tab2[:, sl])
                ymin = numpy.amax(
                    [numpy.amin(y4minmax[numpy.isfinite(y4minmax)]), 1e-17]
                )
                ymax = numpy.amax(y4minmax[numpy.isfinite(y4minmax)])
            elif len(Es) == 1:
                ymin = numpy.amax([numpy.amin(y[numpy.isfinite(y)]), 1e-17])
                ymax = numpy.amax(y[numpy.isfinite(y)])
            if len(Es) < minn_for_cmap:
                label = rf"$E = {E:g}$"
                color = f"C{ii}"
            else:
                label = None
                color = cm.plasma((E - Es[0]) / (Es[-1] - Es[0]))
            pyplot.subplot(gs[1])
            plot.plot(
                numpy.fabs(nfor[sl]),
                y,
                yrange=[ymin, ymax],
                ls=ls,
                gcf=True,
                semilogy=True,
                overplot=overplot,
                xrange=[0.0, nfor[-1]],
                label=label,
                color=color,
                xlabel=xlab,
                ylabel=lab2,
            )
            if not overplot == gs:
                overplot = True
        if len(Es) < minn_for_cmap:
            if not overplot == gs:
                pyplot.subplot(gs[0])
                pyplot.legend(fontsize=17.0, frameon=False)
                pyplot.subplot(gs[1])
                pyplot.legend(fontsize=17.0, frameon=False)
                pyplot.tight_layout()
        else:
            pyplot.subplot(outer[1])
            sm = pyplot.cm.ScalarMappable(
                cmap=cm.plasma, norm=pyplot.Normalize(vmin=Es[0], vmax=Es[-1])
            )
            sm._A = []
            cbar = pyplot.colorbar(
                sm, cax=pyplot.gca(), use_gridspec=True, format=r"$%g$"
            )
            cbar.set_label(r"$E$")
            outer.tight_layout(pyplot.gcf())
        if return_gridspec:
            return gs
        else:
            return None

    @_plot_on_numpy
    def plot_orbit(self, E):
        ta = numpy.linspace(0.0, 2.0 * numpy.pi, 1001)
        if not self._interp:
            # First find the torus for this energy
            indx = numpy.nanargmin(numpy.fabs(E - self._Es))
            if numpy.fabs(E - self._Es[indx]) > 1e-10:
                raise ValueError(
                    "Given energy not found; please specify an energy used in the initialization of the instance"
                )
            tJ = self._js[indx]
        else:
            tJ = self.J(E)
        x, v = self(tJ, ta)
        # First plot orbit in x,v
        pyplot.subplot(1, 2, 1)
        plot.plot(
            x,
            v,
            xlabel=r"$x$",
            ylabel=r"$v$",
            gcf=True,
            color="k",
            xrange=[1.1 * numpy.amin(x), 1.1 * numpy.amax(x)],
            yrange=[1.1 * numpy.amin(v), 1.1 * numpy.amax(v)],
        )
        # Then plot energy
        pyplot.subplot(1, 2, 2)
        Eorbit = (
            v**2.0 / 2.0 + evaluatelinearPotentials(self._pot, x, use_physical=False)
        ) / E - 1.0
        ymin, ymax = numpy.amin(Eorbit), numpy.amax(Eorbit)
        plot.plot(
            ta,
            Eorbit,
            xrange=[0.0, 2.0 * numpy.pi],
            yrange=[ymin - (ymax - ymin) * 3.0, ymax + (ymax - ymin) * 3.0],
            gcf=True,
            color="k",
            xlabel=r"$\theta$",
            ylabel=r"$E/E_{\mathrm{true}}-1$",
        )
        pyplot.tight_layout()
        return None

    ################### FUNCTIONS FOR INTERPOLATION BETWEEN TORI###############
    def _E_at(self, j):
        """The energy of the torus with action j from the interpolant E(J), held
        within the family's energies for an action within round-off of the
        family's range (an action one ulp above the top torus is that torus,
        not a torus outside the tables)"""
        tE = float(self._E_ip(j))
        if (
            self._js[0] - 1e-10 * (1.0 + numpy.fabs(j))
            <= j
            <= self._js[-1] + 1e-10 * (1.0 + numpy.fabs(j))
        ):
            tE = min(max(tE, self._Emin), self._Emax)
        return tE

    def _setup_interp(self):
        self._Emin = self._Es[0]
        self._Emax = self._Es[-1]
        self._nnSn = self._nSn.shape[1]  # won't be confusing...
        self._nSnNormalize = numpy.ones(self._nnSn)
        self._nSnFiltered = ndimage.spline_filter(self._nSn, order=3)
        self._dSndJFiltered = ndimage.spline_filter(self._dSndJ, order=3)
        # _SplineXP: numpy inputs call the splines, jax/torch evaluate natively
        spl = interpolate.InterpolatedUnivariateSpline
        self.J = _SplineXP(spl(self._Es, self._js, k=3))
        self._E_ip = _SplineXP(spl(self._js, self._Es, k=3))
        self.jaoffset = _SplineXP(spl(self._Es, self._jaoffset, k=3))
        self.OmegaHO = _SplineXP(spl(self._Es, self._OmegaHO, k=3))
        self.Omega = _SplineXP(spl(self._Es, self._Omegas, k=3))
        self.xmax = _SplineXP(spl(self._Es, self._xmaxs, k=3))
        self.ptxmax = _SplineXP(spl(self._Es, self._pt_xmaxs, k=3))
        self._nptcoeffs = self._pt_coeffs.shape[1]
        self._ptcoeffsFiltered = ndimage.spline_filter(self._pt_coeffs, order=3)
        self._ptderivcoeffsFiltered = ndimage.spline_filter(
            self._pt_deriv_coeffs, order=3
        )
        return None

    def _coords_for_map_coords(self, E):
        coords = numpy.empty((2, self._nnSn * len(E)))
        coords[0] = numpy.tile(
            (E - self._Emin) / (self._Emax - self._Emin) * (self._nE - 1.0),
            (self._nnSn, 1),
        ).T.flatten()
        coords[1] = numpy.tile(self._nforSn - 1, (len(E), 1)).flatten()
        return coords

    def nSn(self, E):
        if self._momentum_matched:
            raise RuntimeError(
                "nSn is part of the older evaluation and is not available for momentum_matched=True"
            )
        if not self._interp:
            raise RuntimeError(
                "To evaluate nSn, interpolation must be activated at instantiation using setup_interp=True"
            )
        xp = get_namespace(E)
        if xp is not numpy:
            return self._interp_rows_backend(xp, self._nSnFiltered, E, self._nnSn)
        evalE = numpy.atleast_1d(E)
        indxc = (evalE >= self._Emin) * (evalE <= self._Emax)
        coords = self._coords_for_map_coords(evalE[indxc])
        out = numpy.empty((len(evalE), self._nnSn))
        out[indxc] = numpy.reshape(
            ndimage.map_coordinates(
                self._nSnFiltered, coords, order=3, prefilter=False
            ),
            (numpy.sum(indxc), self._nnSn),
        )
        out[True ^ indxc] = numpy.nan
        return out

    def dSndJ(self, E):
        if self._momentum_matched:
            raise RuntimeError(
                "dSndJ is part of the older evaluation and is not available for momentum_matched=True"
            )
        if not self._interp:
            raise RuntimeError(
                "To evaluate dnSndJ, interpolation must be activated at instantiation using setup_interp=True"
            )
        xp = get_namespace(E)
        if xp is not numpy:
            return self._interp_rows_backend(xp, self._dSndJFiltered, E, self._nnSn)
        evalE = numpy.atleast_1d(E)
        indxc = (evalE >= self._Emin) * (evalE <= self._Emax)
        coords = self._coords_for_map_coords(evalE[indxc])
        out = numpy.empty((len(evalE), self._nnSn))
        out[indxc] = numpy.reshape(
            ndimage.map_coordinates(
                self._dSndJFiltered, coords, order=3, prefilter=False
            ),
            (numpy.sum(indxc), self._nnSn),
        )
        out[True ^ indxc] = numpy.nan
        return out

    def _coords_for_map_coords_pt(self, E, deriv=False):
        coords = numpy.empty((2, (self._nptcoeffs - deriv) * len(E)))
        coords[0] = numpy.tile(
            (E - self._Emin) / (self._Emax - self._Emin) * (self._nE - 1.0),
            (self._nptcoeffs - deriv, 1),
        ).T.flatten()
        coords[1] = numpy.tile(
            numpy.arange(self._nptcoeffs - deriv), (len(E), 1)
        ).flatten()
        return coords

    def pt_coeffs(self, E):
        if self._momentum_matched:
            raise RuntimeError(
                "pt_coeffs is part of the older evaluation and is not available for momentum_matched=True"
            )
        if not self._interp:
            raise RuntimeError(
                "To evaluate pt_coeffs, interpolation must be activated at instantiation using setup_interp=True"
            )
        xp = get_namespace(E)
        if xp is not numpy:
            return self._interp_rows_backend(
                xp, self._ptcoeffsFiltered, E, self._nptcoeffs
            )
        evalE = numpy.atleast_1d(E)
        indxc = (evalE >= self._Emin) * (evalE <= self._Emax)
        coords = self._coords_for_map_coords_pt(evalE[indxc], deriv=False)
        out = numpy.empty((len(evalE), self._nptcoeffs))
        out[indxc] = numpy.reshape(
            ndimage.map_coordinates(
                self._ptcoeffsFiltered, coords, order=3, prefilter=False
            ),
            (numpy.sum(indxc), self._nptcoeffs),
        )
        out[True ^ indxc] = numpy.nan
        return out

    def pt_deriv_coeffs(self, E):
        if self._momentum_matched:
            raise RuntimeError(
                "pt_deriv_coeffs is part of the older evaluation and is not available for momentum_matched=True"
            )
        if not self._interp:
            raise RuntimeError(
                "To evaluate pt_deriv_coeffs, interpolation must be activated at instantiation using setup_interp=True"
            )
        xp = get_namespace(E)
        if xp is not numpy:
            return self._interp_rows_backend(
                xp, self._ptderivcoeffsFiltered, E, self._nptcoeffs - 1
            )
        evalE = numpy.atleast_1d(E)
        indxc = (evalE >= self._Emin) * (evalE <= self._Emax)
        coords = self._coords_for_map_coords_pt(evalE[indxc], deriv=True)
        out = numpy.empty((len(evalE), self._nptcoeffs - 1))
        out[indxc] = numpy.reshape(
            ndimage.map_coordinates(
                self._ptderivcoeffsFiltered, coords, order=3, prefilter=False
            ),
            (numpy.sum(indxc), self._nptcoeffs - 1),
        )
        out[True ^ indxc] = numpy.nan
        return out

    def _plot_interp_mm(self, E):
        # The interpolated family at E against the torus built on its own (a
        # one-torus family): map coefficients, storage variable, and orbit
        truthaAV = actionAngleVerticalInverse(
            pot=self._pot,
            Es=[E],
            nta=self._nta,
            setup_interp=False,
            mm_npt=self._mm_npt,
            mm_nta=self._mm_nta,
        )
        J = float(self.J(E))
        D, _, K, _ = self._mm_tables(J)
        ms = 2.0 * numpy.arange(1, self._mm_npt + 1)
        pyplot.subplot(1, 3, 1)
        # absolute differences of the coefficients, which are themselves at
        # round-off beyond the first few tens of harmonics, and the relative
        # difference of the storage variable K
        y = numpy.fabs(D - truthaAV._mm_D[0])
        dK = numpy.fabs(K / truthaAV._mm_K[0] - 1.0)
        plot.plot(
            ms,
            y,
            color="k",
            gcf=True,
            semilogy=True,
            xrange=[0.0, ms[-1] + 1.0],
            yrange=[
                numpy.amax([numpy.amin(numpy.append(y, dK)), 1e-17]) / 3.0,
                numpy.amax([numpy.amax(numpy.append(y, dK)), 1e-16]) * 3.0,
            ],
            xlabel=r"$m$",
            ylabel=r"$|\Delta D_m|$ (solid), $|\Delta K/K|$ (dashed)",
        )
        pyplot.axhline(dK, color="k", ls="--")
        ta = numpy.linspace(0.0, 2.0 * numpy.pi, 1001)
        x, v = self(J, ta)
        xt, vt = truthaAV(truthaAV._js[0], ta)
        pyplot.subplot(1, 3, 2)
        plot.plot(
            ta,
            x - xt,
            color="k",
            gcf=True,
            xrange=[0.0, 2.0 * numpy.pi],
            xlabel=r"$\theta$",
            ylabel=r"$x^{\mathrm{interp}} - x^{\mathrm{truth}}$",
        )
        pyplot.subplot(1, 3, 3)
        plot.plot(
            ta,
            v - vt,
            color="k",
            gcf=True,
            xrange=[0.0, 2.0 * numpy.pi],
            xlabel=r"$\theta$",
            ylabel=r"$v^{\mathrm{interp}} - v^{\mathrm{truth}}$",
        )
        pyplot.tight_layout()
        return None

    @_plot_on_numpy
    def plot_interp(self, E, symm=True):
        if self._momentum_matched:
            return self._plot_interp_mm(E)
        truthaAV = actionAngleVerticalInverse(
            pot=self._pot,
            Es=[E],
            nta=self._nta,
            setup_interp=False,
            use_pointtransform="exact" if self._pt_exact else self._pt_deg > 1,
            pt_deg=self._pt_deg,
            pt_nxa=self._pt_nxa,
            exact_pt_spl_deg=(self._exact_pt_spl_deg if self._pt_exact else 5),
        )
        # Check whether S_n is matched
        pyplot.subplot(2, 3, 1)
        y = numpy.fabs(self.nSn(E)[0, symm :: symm + 1])
        ymin = numpy.amax([numpy.amin(y[numpy.isfinite(y)]), 1e-17])
        ymax = numpy.amax(y[numpy.isfinite(y)])
        plot.plot(
            numpy.fabs(self._nforSn[symm :: symm + 1]),
            y,
            yrange=[ymin, ymax],
            gcf=True,
            semilogy=True,
            xrange=[0.0, self._nforSn[-1]],
            label=r"$\mathrm{Interpolation}$",
            xlabel=r"$n$",
            ylabel=r"$|nS_n|$",
        )
        plot.plot(
            self._nforSn[symm :: symm + 1],
            truthaAV._nSn[0, symm :: symm + 1],
            overplot=True,
            label=r"$\mathrm{Direct}$",
        )
        pyplot.legend(fontsize=17.0, frameon=False)
        pyplot.subplot(2, 3, 4)
        y = ((self.nSn(E)[0] - truthaAV._nSn[0]) / truthaAV._nSn[0])[symm :: symm + 1]
        ymin = numpy.amin(y[numpy.isfinite(y)])
        ymax = numpy.amax(y[numpy.isfinite(y)])
        plot.plot(
            self._nforSn[symm :: symm + 1],
            y,
            yrange=[ymin, ymax],
            xrange=[0.0, self._nforSn[-1]],
            gcf=True,
            xlabel=r"$n$",
            ylabel=r"$S_{n,\mathrm{interp}}/S_{n,\mathrm{direct}}-1$",
        )
        # Check whether d S_n / d J is matched
        pyplot.subplot(2, 3, 2)
        y = numpy.fabs(self.dSndJ(E)[0, symm :: symm + 1])
        ymin = numpy.amax([numpy.amin(y[numpy.isfinite(y)]), 1e-18])
        ymax = numpy.amax(y[numpy.isfinite(y)])
        plot.plot(
            numpy.fabs(self._nforSn[symm :: symm + 1]),
            y,
            yrange=[ymin, ymax],
            xrange=[0.0, self._nforSn[-1]],
            gcf=True,
            semilogy=True,
            label=r"$\mathrm{Interpolation}$",
            xlabel=r"$n$",
            ylabel=r"$|\mathrm{d}S_n/\mathrm{d}J|$",
        )
        plot.plot(
            self._nforSn[symm :: symm + 1],
            numpy.fabs(truthaAV._dSndJ[0, symm :: symm + 1]),
            overplot=True,
            label=r"$\mathrm{Direct}$",
        )
        pyplot.legend(fontsize=17.0, frameon=False)
        pyplot.subplot(2, 3, 5)
        y = ((self.dSndJ(E)[0] - truthaAV._dSndJ[0]) / truthaAV._dSndJ[0])[
            symm :: symm + 1
        ]
        ymin = numpy.amin(y[numpy.isfinite(y)])
        ymax = numpy.amax(y[numpy.isfinite(y)])
        plot.plot(
            self._nforSn[symm :: symm + 1],
            y,
            yrange=[ymin, ymax],
            xrange=[0.0, self._nforSn[-1]],
            gcf=True,
            xlabel=r"$n$",
            ylabel=r"$(\mathrm{d}S_n/\mathrm{d}J)_{\mathrm{interp}}/(\mathrm{d}S_n/\mathrm{d}J)_{\mathrm{direct}}-1$",
        )
        # Check energy along the torus
        pyplot.subplot(2, 3, 3)
        ta = numpy.linspace(0.0, 2.0 * numpy.pi, 1001)
        # J(E) is the torus's label, which the public evaluator looks up
        # (with a polynomial point transformation the internal action _js
        # differs from it)
        x, v = truthaAV(truthaAV.J(E), ta)
        Edirect = v**2.0 / 2.0 + evaluatelinearPotentials(
            self._pot, x, use_physical=False
        )
        x, v = self(self.J(E), ta)
        Einterp = v**2.0 / 2.0 + evaluatelinearPotentials(
            self._pot, x, use_physical=False
        )
        ymin, ymax = numpy.amin([Edirect, Einterp]), numpy.amax([Edirect, Einterp])

        plot.plot(
            ta,
            Einterp,
            xrange=[0.0, 2.0 * numpy.pi],
            yrange=[ymin - (ymax - ymin) * 2.0, ymax + (ymax - ymin) * 2.0],
            gcf=True,
            label=r"$\mathrm{Interpolation}$",
            xlabel=r"$\theta$",
            ylabel=r"$E$",
        )
        plot.plot(ta, Edirect, overplot=True, label=r"$\mathrm{Direct}$")
        pyplot.legend(fontsize=17.0, frameon=False)
        pyplot.subplot(2, 3, 6)
        plot.plot(
            ta,
            Einterp / Edirect - 1.0,
            xrange=[0.0, 2.0 * numpy.pi],
            gcf=True,
            label=r"$\mathrm{Interpolation}$",
            xlabel=r"$\theta$",
            ylabel=r"$E_{\mathrm{interp}}/E_{\mathrm{direct}}-1$",
        )
        pyplot.tight_layout()
        return None

    def J(self, E):
        """
        Return the action for the given energy.

        Parameters
        ----------
        E : float
            Energy.

        Returns
        -------
        float
            Action.

        Notes
        -----
        - 2022-11-24 - Written - Bovy (UofT)

        """
        xp = get_namespace(E)
        if self._momentum_matched:
            xp = self._mm_namespace(xp)
        if xp is not numpy:
            return self._J_lookup_backend(xp, E)
        indx = numpy.nanargmin(numpy.fabs(E - self._Es))
        if numpy.fabs(E - self._Es[indx]) > 1e-10:
            raise ValueError(
                "Given energy not found; please specify an energy used in the initialization of the instance"
            )
        return self._js[indx]

    @conversion.physical_conversion("energy", pop=True)
    def E(self, j, **kwargs):
        """
        Return the energy of the torus with action j.

        Parameters
        ----------
        j : float, numpy.ndarray or Quantity
            Action.

        Returns
        -------
        float, numpy.ndarray or Quantity
            Energy of the torus (a float for a scalar action).

        Notes
        -----
        - The inverse of ``J(E)``: for an interpolating instance
          (setup_interp=True), any action within the family, from the
          family's own interpolant E(J), which for the momentum-matched
          construction is the Hermite interpolant that is exact at the nodes
          and has the frequency as its slope; for an instance set up with
          explicit tori, j must be the action of one of them.
        - 2026-11-09 - Written - Bovy (UofT)
        """
        j = conversion.parse_angmom(j, ro=self._ro, vo=self._vo)
        xp = get_namespace(j)
        if self._momentum_matched:
            xp = self._mm_namespace(xp)
        if xp is not numpy:
            return self._E_backend(xp, j)
        if not self._interp:
            indx = numpy.nanargmin(numpy.fabs(j - self._js))
            if numpy.fabs(j - self._js[indx]) > 1e-10 * (1.0 + numpy.fabs(j)):
                raise ValueError(
                    "Given action not found; please specify the action of a torus used in the initialization of the instance"
                )
            return self._Es[indx]
        # a family does not extend beyond its tori, and a single torus has
        # only its own action
        jj = self._mm_in_range(j)
        out = self._E_ip(jj)
        return float(out) if jj.ndim == 0 else numpy.asarray(out)

    def _evaluate(self, j, angle, **kwargs):
        """
        Evaluate the phase-space coordinates (x,v) for a number of angles on a single torus

        Parameters
        ----------
        j : float
            Action
        angle : numpy.ndarray
            Angle
        Returns
        -------
        tuple
            Tuple containing the phase-space coordinates [x,vx]

        Notes
        -----
        - 2018-04-08 - Written - Bovy (UofT)

        """
        return self._xvFreqs(j, angle, **kwargs)[:2]

    def _mm_xvFreqs(self, j, angle):
        """
        The momentum-matched evaluation, in the form the public interface
        wants: position, velocity, and frequency.

        For H = p^2/2 + Phi the momentum is the velocity, and the frequency
        is dE/dJ, taken from the same interpolant the map reads rather than
        from a separate table.

        Parameters
        ----------
        j : float or numpy.ndarray
            Action(s). The actions and the angles broadcast against each
            other by numpy's rules: a scalar action with an array of angles
            evaluates one torus at those angles; an array of actions with a
            scalar angle evaluates that angle on every torus; arrays of the
            same shape are paired element by element, each star on its own
            torus at its own angle; and actions of shape (n,1) with angles
            of shape (m,) return every angle on every torus as (n,m) arrays.
        angle : float or numpy.ndarray
            Angle(s).

        Returns
        -------
        tuple
            (x, v, frequency): the frequency is a float for a single action
            and otherwise has the broadcast shape of the actions and angles.

        Notes
        -----
        - 2026-08-29 - Written - Bovy (UofT)
        - 2026-11-08 - Arrays of actions - Bovy (UofT)
        """
        j = numpy.asarray(j, dtype="float")
        x, p = self._mm_xp_of_angle(j, angle)
        if j.ndim == 0:
            return x, p, float(self._mm_dEdj(j))
        return x, p, numpy.array(numpy.broadcast_to(self._mm_dEdj(j), x.shape))

    def _xvFreqs(self, j, angle, **kwargs):
        """
        Evaluate the phase-space coordinates (x,v) and the frequency at the given actions and angles.

        The actions and the angles broadcast against each other by numpy's rules (arrays of actions in the momentum-matched mode only): a scalar action with an array of angles evaluates one torus at those angles; an array of actions with a scalar angle evaluates that angle on every torus; arrays of the same shape are paired element by element, each star on its own torus at its own angle; and actions of shape (n,1) with angles of shape (m,) return every angle on every torus as (n,m) arrays.

        Parameters
        ----------
        j : float or numpy.ndarray
            Action(s).
        angle : float or numpy.ndarray
            Angle(s).

        Returns
        -------
        tuple
            (x,v,frequency)

        Notes
        -----
        - 2018-04-15 - Written - Bovy (UofT)
        """
        xp = get_namespace(j, angle)
        if self._momentum_matched:
            # the canonical map replaces the evaluation entirely; there is
            # no fallback path through the old correspondence
            xp = self._mm_namespace(xp)
            if xp is not numpy:
                return self._mm_xvFreqs_backend(xp, j, angle)
            return self._mm_xvFreqs(j, angle)
        if xp is not numpy:
            return self._xvFreqs_legacy_backend(xp, j, angle)
        # Find torus
        if not self._interp:
            indx = numpy.nanargmin(numpy.fabs(j - self._js))
            if numpy.fabs(j - self._js[indx]) > 1e-10:
                raise ValueError(
                    "Given action/energy not found, to use interpolation, initialize with setup_interp=True"
                )
            tjaoffset = self._jaoffset[indx]
            tnSn = self._nSn[indx]
            tdSndJ = self._dSndJ[indx]
            tOmegaHO = self._OmegaHO[indx]
            tOmega = self._Omegas[indx]
            txmax = self._xmaxs[indx]
            tptxmax = self._pt_xmaxs[indx]
            tptcoeffs = self._pt_coeffs[indx]
            tptderivcoeffs = self._pt_deriv_coeffs[indx]
        else:
            tE = self._E_at(j)
            tjaoffset = float(self.jaoffset(tE))
            tnSn = self.nSn(tE)[0]
            tdSndJ = self.dSndJ(tE)[0]
            tOmegaHO = self.OmegaHO(tE)
            tOmega = self.Omega(tE)
            txmax = self.xmax(tE)
            tptxmax = self.ptxmax(tE)
            tptcoeffs = self.pt_coeffs(tE)[0]
            tptderivcoeffs = self.pt_deriv_coeffs(tE)[0]
        if self._pt_exact and self._pt_only:
            # For the exact point transformation, the generating-function
            # mapping (J,theta) -> (JA,thetaA) is the identity, so we can
            # skip solving for the auxiliary angles and action
            angle = numpy.atleast_1d(angle)
            anglea = copy.copy(angle)
            ja = (j + tjaoffset) * numpy.ones_like(angle)
        else:
            # First we need to solve for a<nglea
            angle = numpy.atleast_1d(angle)
            anglea = copy.copy(angle)
            # Now iterate Newton's method
            cntr = 0
            unconv = numpy.ones(len(angle), dtype="bool")
            ta = anglea + 2.0 * numpy.sum(
                tdSndJ * numpy.sin(self._nforSn * numpy.atleast_2d(anglea).T), axis=1
            )
            dta = (ta - angle + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
            unconv[unconv] = numpy.fabs(dta) > self._angle_tol
            # Don't allow too big steps
            maxda = 2.0 * numpy.pi / 101
            while not self._bisect:
                danglea = 1.0 + 2.0 * numpy.sum(
                    self._nforSn
                    * tdSndJ
                    * numpy.cos(self._nforSn * numpy.atleast_2d(anglea[unconv]).T),
                    axis=1,
                )
                dta = (ta[unconv] - angle[unconv] + numpy.pi) % (
                    2.0 * numpy.pi
                ) - numpy.pi
                da = -dta / danglea
                da[numpy.fabs(da) > maxda] = (numpy.sign(da) * maxda)[
                    numpy.fabs(da) > maxda
                ]
                anglea[unconv] += da
                unconv[unconv] = numpy.fabs(dta) > self._angle_tol
                newta = anglea[unconv] + 2.0 * numpy.sum(
                    tdSndJ
                    * numpy.sin(self._nforSn * numpy.atleast_2d(anglea[unconv]).T),
                    axis=1,
                )
                ta[unconv] = newta
                cntr += 1
                if numpy.sum(unconv) == 0:
                    break
                if cntr > self._maxiter:  # pragma: no cover
                    warnings.warn(
                        "Angle mapping with Newton-Raphson did not converge in {} iterations, falling back onto simple bisection (increase maxiter to try harder with Newton-Raphson)".format(
                            self._maxiter
                        ),
                        galpyWarning,
                    )
                    break
            # Fallback onto simple bisection in case of non-convergence
            if self._bisect or cntr > self._maxiter:
                # Reset cntr
                cntr = 0
                trya_min = numpy.zeros(numpy.sum(unconv))
                da = 2.0 * numpy.pi
                while True:
                    da *= 0.5
                    anglea[unconv] = trya_min + da
                    newta = (
                        anglea[unconv]
                        + 2.0
                        * numpy.sum(
                            tdSndJ
                            * numpy.sin(
                                self._nforSn * numpy.atleast_2d(anglea[unconv]).T
                            ),
                            axis=1,
                        )
                        + 2.0 * numpy.pi
                    ) % (2.0 * numpy.pi)
                    dta = (newta - angle[unconv] + numpy.pi) % (
                        2.0 * numpy.pi
                    ) - numpy.pi
                    trya_min[newta < angle[unconv]] = anglea[unconv][
                        newta < angle[unconv]
                    ]
                    unconv[unconv] = numpy.fabs(dta) > self._angle_tol
                    trya_min = trya_min[numpy.fabs(dta) > self._angle_tol]
                    cntr += 1
                    if numpy.sum(unconv) == 0:
                        break
                    if cntr > self._maxiter:  # pragma: no cover
                        warnings.warn(
                            "Angle mapping with bisection did not converge in {} iterations".format(
                                self._maxiter
                            )
                            + " for angles:"
                            + "".join(f" {k:g}" for k in sorted(set(angle[unconv]))),
                            galpyWarning,
                        )
                        break
            # Then compute the auxiliary action
            # the point-transformed action J^A = J + offset is the base of
            # the Fourier structure
            ja = (j + tjaoffset) + 2.0 * numpy.sum(
                tnSn * numpy.cos(self._nforSn * numpy.atleast_2d(anglea).T), axis=1
            )
        hoaainv = actionAngleHarmonicInverse(omega=tOmegaHO)
        xa, va = hoaainv(ja, anglea)
        if self._pt_exact:
            # Row coordinate of this torus in the grid of tori; fractional
            # for interpolated tori, in which case the 2D spline evaluation
            # interpolates the point transformation between the grid tori
            trowcoord = (
                float(indx)
                if not self._interp
                else float(
                    (tE - self._Emin) / (self._Emax - self._Emin) * (self._nE - 1.0)
                )
            )
            x = txmax * _ptxa_eval(
                xa / tptxmax,
                trowcoord,
                self._pt_filtered[0],
                self._pt_nmesh,
                self._exact_pt_spl_deg,
            )
            v = (
                va
                / tptxmax
                * txmax
                * _ptxa_eval(
                    xa / tptxmax,
                    trowcoord,
                    self._pt_filtered[1],
                    self._pt_nmesh,
                    self._exact_pt_spl_deg,
                )
            )
        else:
            x = (
                txmax
                * polynomial.polyval((xa / tptxmax).T, tptcoeffs.T, tensor=False).T
            )
            v = (
                va
                / tptxmax
                * txmax
                * polynomial.polyval((xa / tptxmax).T, tptderivcoeffs.T, tensor=False).T
            )
        return (x, v, tOmega)

    def _Freqs(self, j, **kwargs):
        """
        Return the frequency corresponding to a torus

        Parameters
        ----------
        j : float
            Action.

        Returns
        -------
        float
            Frequency corresponding to a torus.

        Notes
        -----
        - 2018-04-08 - Written - Bovy (UofT)

        """
        xp = get_namespace(j)
        if self._momentum_matched:
            xp = self._mm_namespace(xp)
        if xp is not numpy:
            if self._momentum_matched:
                return self._mm_dEdj_backend(xp, j)
            return self._Freqs_legacy_backend(xp, j)
        # Find torus
        if self._momentum_matched:
            # The map's own frequency: dE/dJ of the Hermite energy
            # interpolant, which is exactly the frequency of the (x, v)
            # trajectories the map returns (_xvFreqs), so the two public
            # answers agree exactly.  The frequency table is marginally
            # (~4e-10) closer to the isolated true frequency between its
            # nodes, but an answer inconsistent with the returned orbits
            # is the wrong kind of accurate.
            j = self._mm_in_range(j)
            out = self._mm_dEdj(j)
            return float(out) if j.ndim == 0 else numpy.asarray(out, dtype="float")
        if not self._interp:
            indx = numpy.nanargmin(numpy.fabs(j - self._js))
            if numpy.fabs(j - self._js[indx]) > 1e-10:
                raise ValueError(
                    "Given action/energy not found, to use interpolation, initialize with setup_interp=True"
                )
            tOmega = self._Omegas[indx]
        else:
            tE = self._E_at(j)
            tOmega = self.Omega(tE)
        return tOmega


def _ptxa_eval(xanorm, rowcoord, pt_filtered_arr, pt_nmesh, pt_spl_deg):
    """
    Evaluate the exact point transformation (or one of its derivatives) with
    respect to the normalized coordinate xa/ptxmax, using 2D spline
    interpolation of the (torus,mesh) grid on which it is stored

    Parameters
    ----------
    xanorm : numpy.ndarray
        Normalized position(s) xa/ptxmax at which to evaluate.
    rowcoord : numpy.ndarray or float
        (Possibly fractional, for tori obtained through interpolation) row
        index of the torus of each evaluation point in the grid of tori;
        scalars are broadcast against xanorm.
    pt_filtered_arr : numpy.ndarray
        Spline-filtered (torus,mesh) grid of the normalized mapping x/xmax
        (or of one of its derivatives with respect to the normalized
        coordinate) sampled on the fixed mesh.
    pt_nmesh : int
        Number of mesh points (the size of pt_filtered_arr's second
        dimension).
    pt_spl_deg : int
        Degree of the interpolating spline (must match the order used to
        filter pt_filtered_arr).

    Returns
    -------
    numpy.ndarray
        The normalized mapping (or its derivative) at xanorm.

    Notes
    -----
    - 2026-08-13 - Written - Bovy (UofT)

    """
    xanorm = numpy.atleast_1d(numpy.asarray(xanorm, dtype="float"))
    rowcoord = numpy.broadcast_to(numpy.asarray(rowcoord, dtype="float"), xanorm.shape)
    meshcoord = (xanorm + 1.0) * (pt_nmesh - 1.0) / 2.0 + (
        pt_filtered_arr.shape[1] - pt_nmesh
    ) / 2.0
    return ndimage.map_coordinates(
        pt_filtered_arr,
        [rowcoord.reshape(-1), meshcoord.reshape(-1)],
        order=pt_spl_deg,
        prefilter=False,
        mode="mirror",
    ).reshape(xanorm.shape)


def _ptxa_eval_backend(xp, xanorm, rowcoord, pt_filtered_arr, pt_nmesh, pt_spl_deg):
    """_ptxa_eval in namespace xp (the backend map_coordinates, any order it
    implements: the exact point transformation uses degree 5)."""
    xanorm = xp.reshape(xanorm, (-1,))
    rowcoord = rowcoord + 0.0 * xanorm
    meshcoord = (xanorm + 1.0) * (pt_nmesh - 1.0) / 2.0 + (
        pt_filtered_arr.shape[1] - pt_nmesh
    ) / 2.0
    return _backend_map_coordinates(
        pt_filtered_arr,
        xp.stack([rowcoord, meshcoord]),
        order=pt_spl_deg,
        mode="mirror",
    )


def _polyval_backend(xp, x, c):
    """numpy.polynomial.polynomial.polyval(x, c) (c low -> high) in xp."""
    out = c[-1] + 0.0 * x
    for k in range(c.shape[0] - 2, -1, -1):
        out = out * x + c[k]
    return out


def _anglea(
    xa,
    E,
    pot,
    omega,
    ptcoeffs,
    ptderivcoeffs,
    xmax,
    ptxmax,
    vsign=1.0,
    pt_exact=False,
    pt_filtered=None,
    pt_nmesh=None,
    pt_spl_deg=5,
):
    """
    Compute the auxiliary angle in the harmonic-oscillator for a grid in x and E

    Parameters
    ----------
    xa : numpy.ndarray
        Position.
    E : float
        Energy.
    pot : Potential object
        The potential.
    omega : numpy.ndarray
        Harmonic-oscillator frequencies.
    ptcoeffs : numpy.ndarray
        Coefficients of the polynomial point transformation.
    ptderivcoeffs : numpy.ndarray
        Coefficients of the derivative of the polynomial point transformation.
    xmax : float
        Xmax of the true torus.
    ptxmax : float
        Xmax of the point-transformed torus.
    vsign : float, optional
        Sign of the velocity. Default is 1.0.

    Returns
    -------
    numpy.ndarray
        Auxiliary angles.

    Notes
    -----
    - 2018-04-13 - Written - Bovy (UofT)
    - 2018-11-19 - Added point transformation - Bovy (UofT)

    """
    # Compute v
    if pt_exact:
        x = xmax * _ptxa_eval(
            xa / ptxmax, ptcoeffs, pt_filtered[0], pt_nmesh, pt_spl_deg
        )
    else:
        x = xmax * polynomial.polyval((xa / ptxmax).T, ptcoeffs.T, tensor=False).T
    v2 = 2.0 * (E - evaluatelinearPotentials(pot, x, use_physical=False))
    v2[v2 < 0] = 0.0
    v2[numpy.fabs(xa) == ptxmax] = 0.0  # just in case the pt mapping has small issues
    if pt_exact:
        piprime = (
            xmax
            / ptxmax
            * _ptxa_eval(xa / ptxmax, ptcoeffs, pt_filtered[1], pt_nmesh, pt_spl_deg)
        )
    else:
        piprime = (
            xmax
            / ptxmax
            * polynomial.polyval((xa / ptxmax).T, ptderivcoeffs.T, tensor=False).T
        )
    # J=0 special case:
    zindx = (xmax == 0.0) * (ptxmax == xmax + 1e-10)
    if numpy.any(zindx):
        if pt_exact:
            piprime[zindx] = _ptxa_eval(
                xa[zindx] / ptxmax[zindx],
                numpy.asarray(ptcoeffs)[zindx]
                if numpy.ndim(ptcoeffs) > 0
                else ptcoeffs,
                pt_filtered[1],
                pt_nmesh,
                pt_spl_deg,
            )
        else:
            piprime[zindx] = polynomial.polyval(
                (xa[zindx] / ptxmax[zindx]).T,
                ptderivcoeffs[zindx].T,
                tensor=False,
            ).T
    return numpy.arctan2(omega * xa, vsign * numpy.sqrt(v2) / piprime)


def _danglea(
    xa,
    E,
    pot,
    omega,
    ptcoeffs,
    ptderivcoeffs,
    ptderiv2coeffs,
    xmax,
    ptxmax,
    vsign=1.0,
    pt_exact=False,
    pt_filtered=None,
    pt_nmesh=None,
    pt_spl_deg=5,
):
    """
    Compute the derivative of the auxiliary angle in the harmonic-oscillator for a grid in x and E at constant E

    Parameters
    ----------
    xa : numpy.ndarray
        Position.
    E : float
        Energy.
    pot : Potential object
        The potential.
    omega : numpy.ndarray
        Harmonic-oscillator frequencies.
    ptcoeffs : numpy.ndarray
        Coefficients of the polynomial point transformation.
    ptderivcoeffs : numpy.ndarray
        Coefficients of the derivative of the polynomial point transformation.
    ptderiv2coeffs : numpy.ndarray
        Coefficients of the second derivative of the polynomial point transformation.
    xmax : float
        Xmax of the true torus.
    ptxmax : float
        Xmax of the point-transformed torus.
    vsign : float, optional
        Sign of the velocity. Default is 1.0.

    Returns
    -------
    numpy.ndarray
        d auxiliary angles / d x (2D array)

    Notes
    -----
    - 2018-04-13 - Written - Bovy (UofT)
    - 2018-11-22 - Added point transformation - Bovy (UofT)

    """
    # Compute v
    if pt_exact:
        x = xmax * _ptxa_eval(
            xa / ptxmax, ptcoeffs, pt_filtered[0], pt_nmesh, pt_spl_deg
        )
        piprime = (
            xmax
            / ptxmax
            * _ptxa_eval(xa / ptxmax, ptcoeffs, pt_filtered[1], pt_nmesh, pt_spl_deg)
        )
        piprime2 = (
            xmax
            / ptxmax**2.0
            * _ptxa_eval(xa / ptxmax, ptcoeffs, pt_filtered[2], pt_nmesh, pt_spl_deg)
        )
    else:
        x = xmax * polynomial.polyval((xa / ptxmax).T, ptcoeffs.T, tensor=False).T
        piprime = (
            xmax
            / ptxmax
            * polynomial.polyval((xa / ptxmax).T, ptderivcoeffs.T, tensor=False).T
        )
        piprime2 = (
            xmax
            / ptxmax**2.0
            * polynomial.polyval((xa / ptxmax).T, ptderiv2coeffs.T, tensor=False).T
        )
    v2 = 2.0 * (E - evaluatelinearPotentials(pot, x, use_physical=False))
    v2[v2 < 1e-15] = 1e-15
    anglea = numpy.arctan2(omega * xa * piprime, vsign * numpy.sqrt(v2))
    return (
        vsign
        * omega
        * numpy.cos(anglea) ** 2.0
        * v2**-1.5
        * (
            v2 * (piprime + xa * piprime2)
            - xa * evaluatelinearForces(pot, x, use_physical=False) * piprime**2.0
        )
    )


def _ja(
    xa,
    E,
    pot,
    omega,
    ptcoeffs,
    ptderivcoeffs,
    xmax,
    ptxmax,
    pt_exact=False,
    pt_filtered=None,
    pt_nmesh=None,
    pt_spl_deg=5,
):
    """
    Compute the auxiliary action in the harmonic-oscillator for a grid in x and E

    Parameters
    ----------
    xa : numpy.ndarray
        position
    E : numpy.ndarray
        Energy
    pot : Potential object
        the potential
    omega : numpy.ndarray
        harmonic-oscillator frequencies
    ptcoeffs : numpy.ndarray
        coefficients of the polynomial point transformation
    ptderivcoeffs : numpy.ndarray
        coefficients of the derivative of the polynomial point transformation
    xmax : float
        xmax of the true torus
    ptxmax : float
        xmax of the point-transformed torus

    Returns
    -------
    numpy.ndarray
        auxiliary actions

    Notes
    -----
    - 2018-04-14 - Written - Bovy (UofT)
    - 2018-11-22 - Added point transformation - Bovy (UofT)

    """
    if pt_exact:
        x = xmax * _ptxa_eval(
            xa / ptxmax, ptcoeffs, pt_filtered[0], pt_nmesh, pt_spl_deg
        )
        piprime = (
            xmax
            / ptxmax
            * _ptxa_eval(xa / ptxmax, ptcoeffs, pt_filtered[1], pt_nmesh, pt_spl_deg)
        )
    else:
        x = xmax * polynomial.polyval((xa / ptxmax).T, ptcoeffs.T, tensor=False).T
        piprime = (
            xmax
            / ptxmax
            * polynomial.polyval((xa / ptxmax).T, ptderivcoeffs.T, tensor=False).T
        )
    v2over2 = E - evaluatelinearPotentials(pot, x, use_physical=False)
    v2over2[v2over2 < 0.0] = 0.0
    out = numpy.empty_like(xa)
    gIndx = True ^ ((xmax == 0.0) * (ptxmax == xmax + 1e-10))
    out[gIndx] = (
        v2over2[gIndx] / omega[gIndx] / piprime[gIndx] ** 2.0
        + omega[gIndx] * xa[gIndx] ** 2.0 / 2.0
    )
    # J=0 special case
    out[True ^ gIndx] = 0.0
    return out


def _djadj(
    xa,
    E,
    pot,
    omega,
    ptcoeffs,
    ptderivcoeffs,
    ptderiv2coeffs,
    xmax,
    ptxmax,
    pt_exact=False,
    pt_filtered=None,
    pt_nmesh=None,
    pt_spl_deg=5,
):
    """
    Compute the derivative of the auxiliary action in the harmonic-oscillator wrt the action for a grid in x and E

    Parameters
    ----------
    xa : numpy.ndarray
        position
    E : float
        Energy
    pot : galpy.potential.Potential
        the potential
    omega : numpy.ndarray
        harmonic-oscillator frequencies
    ptcoeffs : numpy.ndarray
        coefficients of the polynomial point transformation
    ptderivcoeffs : numpy.ndarray
        coefficients of the derivative of the polynomial point transformation
    ptderiv2coeffs : numpy.ndarray
        coefficients of the second derivative of the polynomial point transformation
    xmax : float
        xmax of the true torus
    ptxmax : float
        xmax of the point-transformed torus

    Returns
    -------
    numpy.ndarray
        d(auxiliary actions)/d(action)

    Notes
    -----
    - 2018-04-14 - Written - Bovy (UofT)
    - 2018-11-23 - Added point transformation - Bovy (UofT)
    """
    if pt_exact:
        x = xmax * _ptxa_eval(
            xa / ptxmax, ptcoeffs, pt_filtered[0], pt_nmesh, pt_spl_deg
        )
        piprime = (
            xmax
            / ptxmax
            * _ptxa_eval(xa / ptxmax, ptcoeffs, pt_filtered[1], pt_nmesh, pt_spl_deg)
        )
        piprime2 = (
            xmax
            / ptxmax**2.0
            * _ptxa_eval(xa / ptxmax, ptcoeffs, pt_filtered[2], pt_nmesh, pt_spl_deg)
        )
    else:
        x = xmax * polynomial.polyval((xa / ptxmax).T, ptcoeffs.T, tensor=False).T
        piprime = (
            xmax
            / ptxmax
            * polynomial.polyval((xa / ptxmax).T, ptderivcoeffs.T, tensor=False).T
        )
        piprime2 = (
            xmax
            / ptxmax**2.0
            * polynomial.polyval((xa / ptxmax).T, ptderiv2coeffs.T, tensor=False).T
        )
    v2 = 2.0 * (E - evaluatelinearPotentials(pot, x, use_physical=False))
    # J=0 special case:
    zindx = (xmax == 0.0) * (ptxmax == xmax + 1e-10)
    if numpy.any(zindx):
        if pt_exact:
            piprime[zindx] = _ptxa_eval(
                x[zindx] / ptxmax[zindx],
                numpy.asarray(ptcoeffs)[zindx]
                if numpy.ndim(ptcoeffs) > 0
                else ptcoeffs,
                pt_filtered[1],
                pt_nmesh,
                pt_spl_deg,
            )
        else:
            piprime[zindx] = polynomial.polyval(
                (x[zindx] / ptxmax[zindx]).T,
                ptderivcoeffs[zindx].T,
                tensor=False,
            ).T
    gIndx = True ^ ((xmax == 0.0) * (ptxmax == xmax + 1e-10))
    dxAdE = numpy.empty_like(xa)
    dxAdE[gIndx] = (
        xa[gIndx]
        * piprime[gIndx] ** 2.0
        / (
            v2[gIndx] * (1.0 + piprime2[gIndx] / piprime[gIndx] * xa[gIndx])
            - xa[gIndx]
            * evaluatelinearForces(pot, x[gIndx], use_physical=False)
            * piprime[gIndx]
        )
    )
    dxAdE[(xmax == 0.0) * (ptxmax == xmax + 1e-10)] = 1.0
    return (
        1.0
        + (
            evaluatelinearForces(pot, x, use_physical=False) / piprime
            + omega**2.0 * xa
            - piprime**-3.0 * piprime2 * v2
        )
        * dxAdE
    )

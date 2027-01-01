###############################################################################
# test_backend_streamdf.py: multi-backend tests for streamdf's DF-evaluation
# methods (Phase A.1: the closed-form distributions + frequency moments that
# operate on an ASSEMBLED track).
#
# The stream track itself is assembled with numpy (Phase B); these methods
# evaluate the stream DF at given parallel-angle / frequency offsets using the
# precomputed track scalars (self._meandO, self._sortedSigOEig, ...). Migrated to
# the galpy.backend namespace layer: a jax/torch input routes to native
# erf/exp/sqrt (so d(DF)/d(offset) flows and jits), the numpy path keeps
# scipy.special (byte-identical). pOparapar / ptdAngle's numpy in-place masked
# write becomes xp.where (jit/grad-safe; the t=0 dO->inf dead branch is guarded).
#
# Proves per method: (a) backend value parity vs the numpy path (which is
# byte-identical -- the else-branch is the verbatim original), and (b) grad-vs-FD
# h-converges (stringent, not finite-and-nonzero). Backends not installed self-skip.
###############################################################################
import importlib

import numpy
import pytest

pytestmark = pytest.mark.backend_managed

BACKENDS = ["numpy"]
try:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    BACKENDS.append("jax")
except ImportError:  # pragma: no cover
    jax = None
try:
    import torch

    torch.set_default_dtype(torch.float64)
    BACKENDS.append("torch")
except ImportError:  # pragma: no cover
    torch = None

AD_BACKENDS = [b for b in BACKENDS if b != "numpy"]


from galpy.actionAngle import actionAngleIsochrone, actionAngleIsochroneApprox
from galpy.backend import as_numpy, get_namespace, is_backend_array, use
from galpy.backend.jacobian import jacobian
from galpy.df.streamdf import (
    _aA_supports_jacfwd,
    _determine_stream_spread_single,
    _determine_stream_track_single,
    _forward_mode_copy,
    _real_eig,
    _shared_step_aA,
    _sig_mean_sign,
    _vmap_track_chunks,
    calcaAJac,
    lbCoordFunc,
)
from galpy.orbit import Orbit
from galpy.potential import IsochronePotential, LogarithmicHaloPotential
from galpy.util import conversion, coords


@pytest.fixture(scope="module")
def sdf():
    # The canonical Bovy (2014) GD-1-like stream (as in test_streamdf.py). Assembling
    # the track is slow, so build once per module.
    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    aAI = actionAngleIsochroneApprox(pot=lp, b=0.8)
    obs = Orbit(
        [1.56148083, 0.35081535, -1.15481504, 0.88719443, -0.47713334, 0.12019596]
    )
    return streamdf_ctor(lp, aAI, obs)


def streamdf_ctor(lp, aAI, obs):
    from galpy.df import streamdf

    return streamdf(
        0.365 / 220.0,
        progenitor=obs,
        pot=lp,
        aA=aAI,
        leading=True,
        nTrackChunks=11,
        tdisrupt=4.5 / conversion.time_in_Gyr(220.0, 8.0),
    )


def _arr(backend_name, x):
    if backend_name == "jax":
        return jnp.asarray(x, dtype=jnp.float64)
    return torch.tensor(x, dtype=torch.float64)


# scalar-valued (or first-element) DF evaluations at a parallel angle, and a
# stripping-time p(t|a) that is array-valued.
_DANGLE = 0.5
_METHODS = [
    ("density_par", lambda s, d: s._density_par(d), False),
    ("meanOmega1D", lambda s, d: s.meanOmega(d, oned=True, use_physical=False), False),
    ("sigOmega", lambda s, d: s.sigOmega(d, use_physical=False), False),
]


@pytest.mark.parametrize("name,fn,_arrarg", _METHODS, ids=[m[0] for m in _METHODS])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_df_eval_value_parity(sdf, backend_name, name, fn, _arrarg):
    ref = float(fn(sdf, _DANGLE))
    got = float(fn(sdf, _arr(backend_name, _DANGLE)))
    numpy.testing.assert_allclose(
        got, ref, rtol=1e-11, atol=1e-13, err_msg=f"{name} {backend_name}"
    )


@pytest.mark.parametrize("name,fn,_arrarg", _METHODS, ids=[m[0] for m in _METHODS])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_df_eval_grad_vs_fd(sdf, backend_name, name, fn, _arrarg):
    # d(DF)/d(dangle) AD must h-converge to a central FD of the numpy path.
    if backend_name == "jax":
        ad = float(jax.grad(lambda d: fn(sdf, d))(jnp.asarray(_DANGLE)))
    else:
        dt = torch.tensor(_DANGLE, dtype=torch.float64, requires_grad=True)
        fn(sdf, dt).backward()
        ad = float(dt.grad)
    assert numpy.isfinite(ad) and abs(ad) > 0
    best = min(
        abs(ad - (float(fn(sdf, _DANGLE + h)) - float(fn(sdf, _DANGLE - h))) / (2 * h))
        for h in (1e-4, 1e-5, 1e-6)
    )
    assert best < 1e-5 * abs(ad) + 1e-7, (
        f"{name} {backend_name} grad-vs-FD best={best:.2e}"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_pOparapar_where_and_grad(sdf, backend_name):
    # pOparapar's masked Gaussian: backend value parity + d/d(Opar) h-converges.
    Op0, ap0 = float(sdf._meandO) * 1.05, 0.3
    ref = float(numpy.atleast_1d(sdf.pOparapar(Op0, ap0))[0])
    got = float(
        numpy.atleast_1d(
            as_numpy(sdf.pOparapar(_arr(backend_name, Op0), _arr(backend_name, ap0)))
        )[0]
    )
    numpy.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-13)
    if backend_name == "jax":
        ad = float(
            jax.grad(lambda O: sdf.pOparapar(O, jnp.asarray(ap0)).sum())(
                jnp.asarray(Op0)
            )
        )
    else:
        opar_t = torch.tensor(Op0, dtype=torch.float64, requires_grad=True)
        sdf.pOparapar(opar_t, torch.tensor(ap0, dtype=torch.float64)).sum().backward()
        ad = float(opar_t.grad)
    h = 1e-5
    fd = (
        float(sdf.pOparapar(Op0 + h, ap0).sum())
        - float(sdf.pOparapar(Op0 - h, ap0).sum())
    ) / (2 * h)
    assert abs(ad - fd) < 1e-4 * abs(fd) + 1e-6, (
        f"pOparapar grad {backend_name}: {ad} vs {fd}"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_ptdAngle_where_and_grad(sdf, backend_name):
    # ptdAngle's masked p(t|a): backend value parity (incl. the t<=0 / t>=tdisrupt zero
    # region) + d/d(t) h-converges, with the dO=dangle/t dead branch guarded.
    ts = numpy.array([0.5, 1.5, 2.5]) * sdf._tdisrupt / 3.0
    ref = numpy.asarray(sdf.ptdAngle(ts, _DANGLE))
    got = as_numpy(sdf.ptdAngle(_arr(backend_name, ts), _arr(backend_name, _DANGLE)))
    numpy.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-13)
    t0 = float(ts[1])
    if backend_name == "jax":
        ad = float(
            jax.grad(lambda t: sdf.ptdAngle(t, jnp.asarray(_DANGLE)))(jnp.asarray(t0))
        )
    else:
        tt = torch.tensor(t0, dtype=torch.float64, requires_grad=True)
        sdf.ptdAngle(tt, torch.tensor(_DANGLE, dtype=torch.float64)).backward()
        ad = float(tt.grad)
    h = 1e-5
    fd = (
        float(sdf.ptdAngle(t0 + h, _DANGLE)) - float(sdf.ptdAngle(t0 - h, _DANGLE))
    ) / (2 * h)
    assert abs(ad - fd) < 1e-4 * abs(fd) + 1e-6, (
        f"ptdAngle grad {backend_name}: {ad} vs {fd}"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_meanOmega_3d_value_parity_and_grad(sdf, backend_name):
    # meanOmega's default (oned=False) returns the full 3-vector mean frequency
    # (progenitor_Omega + dO1D * dsigomeanProgDirection * sign); meanOmega1D only
    # exercises the oned=True return, so cover the 3-vector backend path here.
    ref = numpy.asarray(sdf.meanOmega(_DANGLE, use_physical=False))
    got = as_numpy(sdf.meanOmega(_arr(backend_name, _DANGLE), use_physical=False))
    assert ref.shape == (3,)
    numpy.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-13)

    # grad of a quadratic loss on the 3-vector AD must h-converge to a central FD
    # of the numpy path (stringent, not finite-and-nonzero).
    def loss(d):
        return (sdf.meanOmega(d, use_physical=False) ** 2.0).sum()

    if backend_name == "jax":
        ad = float(jax.grad(loss)(jnp.asarray(_DANGLE)))
    else:
        dt = torch.tensor(_DANGLE, dtype=torch.float64, requires_grad=True)
        loss(dt).backward()
        ad = float(dt.grad)
    assert numpy.isfinite(ad) and abs(ad) > 0
    best = min(
        abs(ad - (float(loss(_DANGLE + h)) - float(loss(_DANGLE - h))) / (2 * h))
        for h in (1e-4, 1e-5, 1e-6)
    )
    assert best < 1e-5 * abs(ad) + 1e-8, (
        f"meanOmega3D grad {backend_name}: best={best:.2e}"
    )


###############################################################################
# Phase A.2: the stripping-time moments meantdAngle / sigtdAngle.
#
# Both integrate the (Phase-A.1) p(t|dangle) over [Tlow, Thigh]. The numpy path
# keeps scipy's adaptive quad (byte-identical -- the else-branch is verbatim); a
# jax/torch dangle routes to in-backend fixed-order Gauss-Legendre (galpy.backend
# .quadrature.quad) with the upper limit clamped at tdisrupt, where p(t|dangle)
# jumps to 0 -- so the GL interval stays smooth and converges fast. The denom==0
# progenitor/far-field control flow becomes xp.where and num/denom (and the
# sqrt(var) in sigtdAngle) are dead-branch guarded so AD stays finite.
#
# Value parity floors at ~1e-6 in the clamped far field: that residual is scipy's
# OWN adaptive error at the t=tdisrupt jump (the clamped-GL integrand is smooth
# and more accurate), so this is the expected adaptive-vs-GL floor, not a backend
# error. Below dangle~0.43 (Thigh < tdisrupt, no clamp) parity is ~1e-15.
###############################################################################
_TDMOMENTS = [
    ("meantdAngle", lambda s, d: s.meantdAngle(d, use_physical=False)),
    ("sigtdAngle", lambda s, d: s.sigtdAngle(d, use_physical=False)),
]
# 0.3 = unclamped (Thigh < tdisrupt, GL ~machine-precise); 0.8 = clamped far field.
_TDMOMENT_DANGLES = [0.3, 0.8]


@pytest.mark.parametrize("dangle", _TDMOMENT_DANGLES)
@pytest.mark.parametrize("name,fn", _TDMOMENTS, ids=[m[0] for m in _TDMOMENTS])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_tdmoment_value_parity(sdf, backend_name, name, fn, dangle):
    ref = float(fn(sdf, dangle))
    got = float(fn(sdf, _arr(backend_name, dangle)))
    # rtol 1e-5: fixed-GL vs scipy adaptive; the ~1e-6 clamped-field floor is
    # scipy's error at the t=tdisrupt jump, not the backend's.
    numpy.testing.assert_allclose(
        got, ref, rtol=1e-5, atol=1e-8, err_msg=f"{name} {backend_name} dangle={dangle}"
    )


@pytest.mark.parametrize("dangle", _TDMOMENT_DANGLES)
@pytest.mark.parametrize("name,fn", _TDMOMENTS, ids=[m[0] for m in _TDMOMENTS])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_tdmoment_grad_vs_fd(sdf, backend_name, name, fn, dangle):
    # d(moment)/d(dangle) AD must h-converge to a central FD of the SAME backend
    # (GL) path. The forward values feeding the FD are value-parity-validated
    # above, so this is a stringent check of the gradient (FD-of-scipy is noisier
    # than the AD near the jump, so it is not the reference here).
    if backend_name == "jax":
        ad = float(jax.grad(lambda d: fn(sdf, d))(jnp.asarray(dangle)))

        def fdfun(d):
            return float(fn(sdf, jnp.asarray(d)))

    else:
        dt = torch.tensor(dangle, dtype=torch.float64, requires_grad=True)
        fn(sdf, dt).backward()
        ad = float(dt.grad)

        def fdfun(d):
            return float(fn(sdf, torch.tensor(d, dtype=torch.float64)))

    assert numpy.isfinite(ad) and abs(ad) > 0
    best = min(
        abs(ad - (fdfun(dangle + h) - fdfun(dangle - h)) / (2 * h))
        for h in (1e-4, 1e-5, 1e-6)
    )
    assert best < 1e-5 * abs(ad) + 1e-6, (
        f"{name} {backend_name} dangle={dangle} grad-vs-FD best={best:.2e}"
    )


###############################################################################
# Phase A.3: the nested-quad perpendicular-angle moments (pangledAngle,
# meanangledAngle, sigangledAngle) + the _pangledAnglet leaf.
#
# meanangledAngle/sigangledAngle are ratios of 2-D integrals (outer over
# angleperp, inner over t via the batched pangledAngle). numpy keeps scipy's
# adaptive quad (byte-identical); a jax/torch dangle routes to nested in-backend
# GL (fixed_quad), so d(moment)/d(dangle) flows and jits. meanangledAngle is 0 by
# odd symmetry (x*pangledAngle over [aplow,-aplow]) so it gets a reference-match
# to that analytic zero; the meaningful grad target is sigangledAngle (even x^2).
# Value parity is ~1e-13 (the inner [0,tdisrupt] integrand is smooth, no
# straddled jump); grad-vs-FD h-converges to ~1e-13.
###############################################################################
_ANGLED_DANGLES = [0.3, 0.6, 1.0]


@pytest.mark.parametrize("dangle", _ANGLED_DANGLES)
@pytest.mark.parametrize("simple", [False, True], ids=["full", "simple"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_sigangled_value_parity(sdf, backend_name, simple, dangle):
    ref = float(sdf.sigangledAngle(dangle, simple=simple, use_physical=False))
    got = float(
        sdf.sigangledAngle(
            _arr(backend_name, dangle), simple=simple, use_physical=False
        )
    )
    # full nested GL matches scipy ~1e-13; the simple estimate rides on the A.2
    # meantdAngle (clamped-GL floor ~1e-6), so allow a looser rtol there.
    rtol = 1e-5 if simple else 1e-9
    numpy.testing.assert_allclose(
        got, ref, rtol=rtol, atol=1e-10, err_msg=f"sigangled simple={simple} d={dangle}"
    )


@pytest.mark.parametrize("dangle", _ANGLED_DANGLES)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_sigangled_grad_vs_fd(sdf, backend_name, dangle):
    def fn(s, d):
        return s.sigangledAngle(d, use_physical=False)

    if backend_name == "jax":
        ad = float(jax.grad(lambda d: fn(sdf, d))(jnp.asarray(dangle)))

        def fdfun(d):
            return float(fn(sdf, jnp.asarray(d)))

    else:
        dt = torch.tensor(dangle, dtype=torch.float64, requires_grad=True)
        fn(sdf, dt).backward()
        ad = float(dt.grad)

        def fdfun(d):
            return float(fn(sdf, torch.tensor(d, dtype=torch.float64)))

    assert numpy.isfinite(ad) and abs(ad) > 0
    best = min(
        abs(ad - (fdfun(dangle + h) - fdfun(dangle - h)) / (2 * h))
        for h in (1e-4, 1e-5, 1e-6)
    )
    assert best < 1e-5 * abs(ad) + 1e-8, (
        f"sigangled grad {backend_name} d={dangle} best={best:.2e}"
    )


@pytest.mark.parametrize("dangle", _ANGLED_DANGLES)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_meanangled_is_zero(sdf, backend_name, dangle):
    # meanangledAngle == 0 by odd-integrand symmetry (numpy returns exactly 0);
    # the backend must match that analytic zero (not merely be finite).
    got = float(sdf.meanangledAngle(_arr(backend_name, dangle), use_physical=False))
    assert abs(got) < 1e-12, f"meanangled {backend_name} d={dangle} = {got}"


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_pangledAngle_array_parity_and_grad(sdf, backend_name):
    # p(angle_perp|dangle) over an array of angleperp: batched-inner-quad value
    # parity + d(sum)/d(dangle) h-converges.
    ap = numpy.array([0.0, 0.01, -0.01, 0.02])
    ref = numpy.asarray(sdf.pangledAngle(ap, 0.6))
    got = as_numpy(sdf.pangledAngle(_arr(backend_name, ap), _arr(backend_name, 0.6)))
    assert got.shape == ref.shape
    numpy.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)
    if backend_name == "jax":
        ad = float(
            jax.grad(lambda d: sdf.pangledAngle(jnp.asarray(ap), d).sum())(
                jnp.asarray(0.6)
            )
        )
    else:
        dt = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
        sdf.pangledAngle(torch.tensor(ap, dtype=torch.float64), dt).sum().backward()
        ad = float(dt.grad)
    h = 1e-5
    fd = (
        float(sdf.pangledAngle(ap, 0.6 + h).sum())
        - float(sdf.pangledAngle(ap, 0.6 - h).sum())
    ) / (2 * h)
    assert abs(ad - fd) < 1e-4 * abs(fd) + 1e-8, (
        f"pangledAngle grad {backend_name}: {ad} vs {fd}"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_sigangled_assumezeromean_false(sdf, backend_name):
    # assumeZeroMean=False computes the nummean integral explicitly (the odd
    # integrand ~0 by symmetry); covers that backend branch + matches numpy.
    d = 0.6
    ref = float(sdf.sigangledAngle(d, assumeZeroMean=False, use_physical=False))
    got = float(
        sdf.sigangledAngle(
            _arr(backend_name, d), assumeZeroMean=False, use_physical=False
        )
    )
    numpy.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-10)


# --- the offset setup's eigendecomposition carries its exact gradient ---------
# A copy of the numpy sdf whose dO/dJ, frequencies and sigv depend on a backend
# scalar t (t = 0 reproduces sdf); _offset_setup then runs on the backend, so
# d/dt flows through the frequency covariance's eigenvalues AND eigenvectors
# (real_eig), sigangle (log) and the angle-spread quadratures.
def _offset_copy(sdf, xp, t):
    m = _copy.copy(sdf)
    pert = numpy.random.default_rng(5).normal(size=(3, 3))
    pert = 0.5 * (pert + pert.T)  # dO/dJ stays symmetric
    m._dOdJp = xp.asarray(numpy.asarray(sdf._dOdJp)) * (
        1.0 + 0.05 * t * xp.asarray(pert)
    )
    m._progenitor_Omega = xp.asarray(numpy.asarray(sdf._progenitor_Omega)) * (
        1.0 + 0.02 * t
    )
    m._sigv = sdf._sigv * (1.0 + 0.1 * t)
    m._offset_setup(None, sdf._leading, None)
    return m


def _offset_readout(m, dangle):
    xp = get_namespace(m._meandO)
    w = xp.asarray(numpy.array([1.0, -2.0, 3.0]))
    return (
        1e3 * m._meandO
        + 1e6 * xp.sum(m._sortedSigOEig * w)
        + 1e3 * xp.sum(m._dsigomeanProg * w)
        + 1e3 * xp.sum(m._dsigomeanProgDirection * m._sigMeanSign * w)
        + m._sigomatrixLogdet
        + m._lnsigangle
        + m._deltaAngleTrack
        + 1e2 * m.sigangledAngle(dangle, use_physical=False)
        + 1e2 * m.sigangledAngle(dangle, smallest=True, use_physical=False)
        + 1e2 * m.meanangledAngle(dangle, use_physical=False)
    )


@pytest.mark.parametrize("forced", [False, True], ids=["data", "forced"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_offset_setup_grad_vs_fd(sdf, backend_name, forced):
    xp = jnp if backend_name == "jax" else torch
    import contextlib

    def ctx():
        return use(backend_name, force=True) if forced else contextlib.nullcontext()

    def f(t):
        with ctx():
            m = _offset_copy(sdf, xp, t)
            return _offset_readout(m, xp.asarray(0.3) + 0.0 * t)

    # t = 0 reproduces the numpy setup
    with ctx():
        m0 = _offset_copy(sdf, xp, _arr(backend_name, 0.0))
    assert is_backend_array(m0._sigomatrixEig[1]) and is_backend_array(m0._lnsigangle)
    for attr in ("_meandO", "_dsigomeanProg", "_lnsigangle", "_deltaAngleTrack"):
        numpy.testing.assert_allclose(
            as_numpy(getattr(m0, attr)), getattr(sdf, attr), rtol=1e-12, atol=1e-15
        )
    t0 = 0.3
    if backend_name == "jax":
        ad = float(jax.grad(f)(jnp.asarray(t0)))
        numpy.testing.assert_allclose(
            float(jax.jit(jax.grad(f))(jnp.asarray(t0))), ad, rtol=1e-11
        )
    else:
        tt = torch.tensor(t0, requires_grad=True)
        f(tt).backward()
        ad = float(tt.grad)

    def fd(h):
        return (
            float(f(_arr(backend_name, t0 + h))) - float(f(_arr(backend_name, t0 - h)))
        ) / (2.0 * h)

    rich = (4.0 * fd(5e-4) - fd(1e-3)) / 3.0
    assert abs(ad - rich) < 1e-8 * abs(rich), f"AD {ad} vs FD {rich}"


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_meanangledAngle_float_dangle_backend_eigenvalues(sdf, backend_name):
    # a Python-float dangle next to backend eigenvalues (a differentiated offset
    # setup) is coerced onto their backend: the same value as a backend dangle,
    # and numpy's (zero by symmetry) at t = 0
    xp = jnp if backend_name == "jax" else torch
    m = _offset_copy(sdf, xp, _arr(backend_name, 0.0))
    for smallest in (False, True):
        got = m.meanangledAngle(0.3, smallest=smallest, use_physical=False)
        assert is_backend_array(got)
        ref = m.meanangledAngle(
            _arr(backend_name, 0.3), smallest=smallest, use_physical=False
        )
        assert float(as_numpy(got)) == float(as_numpy(ref))
        numpy.testing.assert_allclose(
            as_numpy(got),
            sdf.meanangledAngle(0.3, smallest=smallest, use_physical=False),
            atol=1e-15,
        )


# __call__ on a differentiated offset setup: the stored dispersions, logdet and
# mean offset stay on the backend in _call_backend (float() dropped them)
def _sigv_copy(sdf, sigv, t=None):
    m = _copy.copy(sdf)
    m._sigv = sigv
    if t is not None:  # also move dO/dJ, the offset direction and the logdet
        xp = get_namespace(t)
        pert = numpy.random.default_rng(5).normal(size=(3, 3))
        pert = 0.5 * (pert + pert.T)
        m._dOdJp = xp.asarray(numpy.asarray(sdf._dOdJp)) * (
            1.0 + 0.05 * t * xp.asarray(pert)
        )
        m._logmeandetdOdJp = sdf._logmeandetdOdJp + 0.3 * t
    m._offset_setup(None, sdf._leading, None)
    return m


@pytest.mark.parametrize("param", ["sigv", "dOdJ"])
@pytest.mark.parametrize("forced", [False, True], ids=["data", "forced"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_call_grad_vs_fd_stream_parameters(sdf, backend_name, forced, param):
    import contextlib

    sigv0 = sdf._sigv
    tp = numpy.asarray(sdf._interpolatedObsTrack[[300, 500, 700]])
    tp = tp + 1e-4 * numpy.array([2.0, -1.0, 1.0, 1.5, -2.0, 3.0])

    def ctx():
        return use(backend_name, force=True) if forced else contextlib.nullcontext()

    def f(x):
        with ctx():
            if param == "sigv":
                m = _sigv_copy(sdf, sigv0 * x)
            else:
                m = _sigv_copy(sdf, sigv0 * (1.0 + 0.1 * x), t=x)
            coords = (
                [tp[:, i] for i in range(6)]  # plain numpy under the forced context
                if forced
                else [_arr(backend_name, tp[:, i]) for i in range(6)]
            )
            out = m(*coords, log=True)
            assert is_backend_array(out)
            return out @ (out * 0.0 + _arr(backend_name, [1.0, -0.5, 2.0]))

    x0 = 1.1 if param == "sigv" else 0.3
    # x -> its numpy value reproduces the numpy __call__ of the same setup
    with ctx():
        m0 = _sigv_copy(sdf, sigv0 * 1.1) if param == "sigv" else None
    if m0 is not None:
        mn = _copy.copy(sdf)
        mn._sigv = sigv0 * 1.1
        mn._offset_setup(None, sdf._leading, None)
        want = mn(*[tp[:, i] for i in range(6)], log=True)
        with ctx():
            got = m0(*[_arr(backend_name, tp[:, i]) for i in range(6)], log=True)
        numpy.testing.assert_allclose(as_numpy(got), want, rtol=1e-10)
    if backend_name == "jax":
        ad = float(jax.grad(f)(jnp.asarray(x0)))
        numpy.testing.assert_allclose(
            float(jax.jit(jax.grad(f))(jnp.asarray(x0))), ad, rtol=1e-10
        )
    else:
        xt = torch.tensor(x0, requires_grad=True)
        f(xt).backward()
        ad = float(xt.grad)

    def fd(h):
        return (
            float(f(_arr(backend_name, x0 + h))) - float(f(_arr(backend_name, x0 - h)))
        ) / (2.0 * h)

    rich = (4.0 * fd(5e-4) - fd(1e-3)) / 3.0
    assert abs(rich) > 1e-2 and abs(ad - rich) < 1e-8 * abs(rich), (ad, rich)


# d/dsigv through a FULL construction from a numpy progenitor/potential/aA, sigv
# the only differentiated input: the offset moments, the backend track (its AA
# solves routed in-backend, since the track differentiates the AA Jacobian) and
# the DF moments all carry it. Reference: Richardson FD of the numpy (data) or
# forced-float (forced) construction. 3 chunks, no interpolation: kept small.
def _sigv_full_sdf(sigv, forced, backend_name):
    import contextlib

    from galpy.df import streamdf

    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    aA = actionAngleIsochroneApprox(pot=lp, b=0.8, tintJ=30.0, ntintJ=1000)
    ctx = use(backend_name, force=True) if forced else contextlib.nullcontext()
    with ctx:
        return streamdf(
            sigv,
            progenitor=Orbit(_STREAM_IC),
            pot=lp,
            aA=aA,
            leading=True,
            nTrackChunks=3,
            nTrackIterations=0,
            nospreadsetup=True,
            interpTrack=False,
            useInterp=False,
            tdisrupt=4.5 / conversion.time_in_Gyr(220.0, 8.0),
        )


def _sigv_full_obs(s, forced, backend_name):
    import contextlib

    ctx = use(backend_name, force=True) if forced else contextlib.nullcontext()
    with ctx:
        return [
            s.density_par(0.3),
            s.meanOmega(0.3, oned=True),
            s.sigangledAngle(0.3),
            (s._ObsTrack**2).sum(),
        ]


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
@pytest.mark.parametrize("forced", [False, True], ids=["data", "forced"])
def test_full_construction_sigv_grad_vs_fd(forced):
    s0 = 0.365 / 220.0

    def f(x):
        out = _sigv_full_obs(_sigv_full_sdf(x, forced, "jax"), forced, "jax")
        return jnp.stack([jnp.reshape(jnp.asarray(o), ()) for o in out])

    ad = numpy.asarray(jax.jacfwd(f)(jnp.asarray(s0)))
    # release the eager construction's compiled kernels and buffers (~2 GB)
    import gc

    jax.clear_caches()
    gc.collect()

    def ev(x):
        out = _sigv_full_obs(_sigv_full_sdf(x, forced, "jax"), forced, "jax")
        return numpy.array([float(as_numpy(o)) for o in out])

    def fd(h):
        return (ev(s0 * (1 + h)) - ev(s0 * (1 - h))) / (2.0 * h * s0)

    fd1 = fd(1e-3)
    rich = (4.0 * fd(5e-4) - fd1) / 3.0
    # density_par / meanOmega / sigangledAngle vs Richardson: measured <= 1.3e-8.
    # The track's FD carries the numpy C integrator's adaptive-step noise
    # (~1e-4 between h's, which Richardson amplifies): plain central FD there
    # (measured 3.7e-5 data, 1.2e-5 forced).
    rel = numpy.abs(ad - rich) / numpy.abs(rich)
    rel[3] = abs(ad[3] - fd1[3]) / abs(fd1[3])
    assert numpy.all(rel[:3] < 5e-8) and rel[3] < 2e-4, (ad, rich, fd1, rel)


###############################################################################
# Phase B.1: calcaAJac -- the AA-map Jacobian d(J,Omega,theta)/d(x,v), the
# foundation of the stream-track spine.
#
# numpy: verbatim finite differences (byte-identical; dispatched by is_backend_
# array, the numpy branch is untouched). jax/torch: the EXACT Jacobian by
# autodiff of aA.actionsFreqsAngles (galpy.backend.jacobian -> jax.jacrev /
# torch.autograd.functional.jacobian). jacfwd / vectorize=True are unavailable
# because the C-STM orbit integrator is a custom_vjp (jax) / custom autograd
# Function (torch). AD matches the numpy FD to its truncation floor (~1e-5) and
# is ITSELF differentiable: d(Jacobian)/d(potential q) flows (higher-order AD --
# the point of Phase B, a differentiable track).
#
# The default C-STM integrator carries IC gradients (the Jacobian itself, tested
# fast below); the higher-order d(Jac)/d(q) needs the in-backend ODE integrator
# (diffrax/torchdiffeq), exercised with a reduced tintJ so the second-order solve
# stays affordable. Its FD reference is the EXACT C-STM Jacobian at q +/- h (no
# inner finite differences), so the outer central FD h-converges cleanly.
###############################################################################
_XV = numpy.array([1.0, 0.2, 0.9, 0.1, 0.05, 0.0])


@pytest.fixture(scope="module")
def aA_iso():
    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    return actionAngleIsochroneApprox(pot=lp, b=0.8)


@pytest.mark.parametrize(
    "flags,shape",
    [
        (dict(actionsFreqsAngles=True), (9, 6)),  # used per-chunk by the track
        (dict(dOdJ=True), (3, 3)),  # dOmega/dJ used in streamdf.__init__
        (dict(freqs=True), (6, 6)),  # freqs+angles rows
        (dict(), (6, 6)),  # actions+angles rows
    ],
    ids=["actionsFreqsAngles", "dOdJ", "freqs", "actions"],
)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_calcaAJac_ad_equals_fd(aA_iso, backend_name, flags, shape):
    # Backend AD Jacobian == numpy FD Jacobian to the numpy FD truncation floor.
    fd = calcaAJac(_XV.copy(), aA_iso, **flags)
    ad = as_numpy(calcaAJac(_arr(backend_name, _XV), aA_iso, **flags))
    assert fd.shape == shape and tuple(ad.shape) == shape
    err = numpy.max(numpy.abs(ad - fd))
    assert err < 5e-4, f"{backend_name} {flags}: max|AD-FD|={err:.2e}"


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_calcaAJac_backend_coordfunc_falls_back_to_numpy(aA_iso, backend_name):
    # A user coordFunc (numpy) has no backend implementation: the call lands on
    # numpy and takes the finite-difference path. Assert it MATCHES numpy rather
    # than merely not raising (jax's as_numpy cast is read-only, and the FD path
    # writes in place -- that bug passed a "does not raise" check on torch).
    kw = dict(coordFunc=lambda x: x)
    got = as_numpy(
        calcaAJac(_arr(backend_name, _XV), aA_iso, actionsFreqsAngles=True, **kw)
    )
    ref = calcaAJac(numpy.array(_XV), aA_iso, actionsFreqsAngles=True, **kw)
    numpy.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-15)


def _lb_point():
    """(l, b, D, vlos, pmll, pmbb) of test_streamdf's test_calcaAJacLB point"""
    R, vR, vT, z, vz, phi = (1.56148083, 0.35081535, -1.15481504) + (
        0.88719443,
        -0.47713334,
        0.12019596,
    )
    XYZ = coords.galcencyl_to_XYZ(R * 8.0, phi, z * 8.0, Xsun=8.0, Zsun=0.02)
    l, b, d = coords.XYZ_to_lbd(XYZ[0], XYZ[1], XYZ[2], degree=True)
    vXYZ = coords.galcencyl_to_vxvyvz(
        vR * 220.0, vT * 220.0, vz * 220.0, phi=phi, vsun=[10.0, 240.0, -10.0]
    )
    vlos, pmll, pmbb = coords.vxvyvz_to_vrpmllpmbb(
        vXYZ[0], vXYZ[1], vXYZ[2], l, b, d, degree=True
    )
    return numpy.array([l, b, d, vlos, pmll, pmbb])


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_calcaAJac_backend_lb_vs_central_difference(aA_iso, backend_name):
    # lb=True on the backend: the exact AD Jacobian of the actions/frequencies/
    # angles w.r.t. (l, b, D, vlos, pmll, pmbb). Reference: central differences
    # (numpy's forward difference is 5e-6 off; AD vs central difference 5.3e-8)
    lbargs = (220.0, 8.0, 8.0, 0.02, [10.0, 240.0, -10.0])
    kw = dict(lb=True, vo=220.0, ro=8.0, R0=8.0, Zsun=0.02, vsun=[10.0, 240.0, -10.0])
    xv = _lb_point()
    got = calcaAJac(_arr(backend_name, xv), aA_iso, actionsFreqsAngles=True, **kw)
    assert is_backend_array(got)

    def f(v):
        acfs = aA_iso.actionsFreqsAngles(*lbCoordFunc(v, *lbargs))
        return numpy.array([numpy.atleast_1d(o)[0] for o in acfs])

    scale = numpy.array([180.0 / numpy.pi, 180.0 / numpy.pi, 8.0, 220.0, 1.0, 1.0])
    scale[4:] = 220.0 / 4.74047 / xv[2]
    ref = numpy.zeros((9, 6))
    for ii in range(6):
        e = numpy.zeros(6)
        e[ii] = 1e-5 * scale[ii]
        d = f(xv + e) - f(xv - e)
        d[6:] = (d[6:] + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        ref[:, ii] = d / 2.0 / e[ii]
    err = numpy.amax(numpy.fabs(as_numpy(got) - ref)) / numpy.amax(numpy.fabs(ref))
    assert err < 2e-7, err


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_calcaAJac_backend_accepts_scalar_list(aA_iso, backend_name):
    # A list of per-coordinate backend scalars is stacked into the (6,) vector
    # (covers the non-(6,)-array input branch); result matches the array form.
    xv_list = [_arr(backend_name, float(v)) for v in _XV]
    ad_list = as_numpy(calcaAJac(xv_list, aA_iso, actionsFreqsAngles=True))
    ad_vec = as_numpy(
        calcaAJac(_arr(backend_name, _XV), aA_iso, actionsFreqsAngles=True)
    )
    numpy.testing.assert_allclose(ad_list, ad_vec, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_calcaAJac_higher_order_grad_vs_fd(backend_name):
    # d(sum(W*Jac))/d(potential q) flows (higher-order AD). FD reference = exact
    # C-STM Jacobian at q +/- h (no inner FD), so the central difference is clean.
    tintJ, ntintJ = 8.0, 800
    Wn = numpy.random.default_rng(0).standard_normal((9, 6))

    def cstm_loss(qval):
        lp = LogarithmicHaloPotential(normalize=1.0, q=qval)
        aAq = actionAngleIsochroneApprox(pot=lp, b=0.8, tintJ=tintJ, ntintJ=ntintJ)
        J = as_numpy(calcaAJac(_arr(backend_name, _XV), aAq, actionsFreqsAngles=True))
        return float((Wn * J).sum())

    if backend_name == "jax":
        W = jnp.asarray(Wn)

        def loss(qq):
            lp = LogarithmicHaloPotential(normalize=1.0, q=qq)
            aAq = actionAngleIsochroneApprox(
                pot=lp,
                b=0.8,
                tintJ=tintJ,
                ntintJ=ntintJ,
                integrate_method="diffrax",
                integrate_kwargs={"adjoint": "direct", "max_steps": 20000},
            )
            return jnp.sum(
                W * calcaAJac(jnp.asarray(_XV), aAq, actionsFreqsAngles=True)
            )

        ad = float(jax.grad(loss)(jnp.asarray(0.9)))
    else:
        W = torch.tensor(Wn, dtype=torch.float64)
        q = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
        lp = LogarithmicHaloPotential(normalize=1.0, q=q)
        aAq = actionAngleIsochroneApprox(
            pot=lp, b=0.8, tintJ=tintJ, ntintJ=ntintJ, integrate_method="torchdiffeq"
        )
        L = (
            W
            * calcaAJac(
                torch.tensor(_XV, dtype=torch.float64), aAq, actionsFreqsAngles=True
            )
        ).sum()
        ad = float(torch.autograd.grad(L, q)[0])

    assert numpy.isfinite(ad) and abs(ad) > 0
    best = min(
        abs(ad - (cstm_loss(0.9 + h) - cstm_loss(0.9 - h)) / (2 * h))
        for h in (1e-3, 1e-4, 1e-5)
    )
    # clean C-STM FD floors ~3e-5 at h=1e-4; a wrong grad would miss by O(|ad|).
    assert best < 1e-4 * abs(ad) + 1e-4, (
        f"{backend_name} higher-order grad-vs-FD best={best:.2e}"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_calcaAJac_grad_wrt_ic_through_cstm_is_loud(aA_iso, backend_name):
    # d(Jacobian)/d(IC) is a SECOND derivative of the orbit: the first-order C-STM
    # (the default aA) cannot give it. It used to come back silently wrong on torch
    # (streamdf d/d(progenitor R) 45x off, streamgapdf d/dtimpact 2x off); it must
    # raise, pointing at the in-backend integrator.
    if backend_name == "jax":
        with pytest.raises(ValueError, match="Pure callbacks do not support JVP"):
            jax.grad(lambda x: jnp.sum(calcaAJac(x, aA_iso, actionsFreqsAngles=True)))(
                jnp.asarray(_XV)
            )
    else:
        x = torch.tensor(_XV, dtype=torch.float64, requires_grad=True)
        J = calcaAJac(x, aA_iso, actionsFreqsAngles=True)
        with pytest.raises(RuntimeError, match="integrate_method='torchdiffeq'"):
            torch.autograd.grad(J.sum(), x)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_streamdf_progenitor_grad_with_c_aA_is_loud():
    # the audit's case end to end: a torch streamdf built with the default C aA,
    # differentiated w.r.t. the progenitor's R
    from galpy.df import streamdf

    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    # tintJ=30: with tintJ=5 the track ran off (R < 0 by the third chunk), which
    # amplified last-digit differences into an unbound point (NaN angles) on a GPU
    aA = actionAngleIsochroneApprox(pot=lp, b=0.8, tintJ=30.0, ntintJ=1000)
    pR = torch.tensor(_STREAM_IC[0], dtype=torch.float64, requires_grad=True)
    prog = Orbit(
        torch.stack(
            [pR] + [torch.tensor(c, dtype=torch.float64) for c in _STREAM_IC[1:]]
        )
    )
    with use("torch", force=True):
        sdf = streamdf(
            0.365 / 220.0,
            progenitor=prog,
            pot=lp,
            aA=aA,
            leading=True,
            nTrackChunks=4,
            tdisrupt=_tdisrupt(),
            nTrackIterations=0,
        )
        dens = sdf.density_par(torch.tensor(0.3, dtype=torch.float64))
    with pytest.raises(RuntimeError, match="second derivatives through the C"):
        torch.autograd.grad(dens.reshape(()), pR)


@pytest.mark.skipif(not AD_BACKENDS, reason="needs a float64-capable AD backend")
def test_calcaAJac_numpy_stays_fd(aA_iso):
    # A plain-numpy xv keeps the historical finite-difference Jacobian (byte-identical
    # to numpy-only installs) even when jax/torch is available -- it must NOT silently
    # route to a backend AD path. A backend xv gets the exact AD Jacobian instead; the
    # two agree only at the coarse one-sided-FD-vs-AD floor (some Jacobian entries differ
    # ~1%), which is exactly why the differentiable track is worth having.
    fd = calcaAJac(_XV.copy(), aA_iso, actionsFreqsAngles=True)
    assert type(fd) is numpy.ndarray and tuple(fd.shape) == (9, 6)
    for backend_name in AD_BACKENDS:
        ad = as_numpy(
            calcaAJac(_arr(backend_name, _XV), aA_iso, actionsFreqsAngles=True)
        )
        numpy.testing.assert_allclose(ad, fd, rtol=2e-2, atol=1e-4)


###############################################################################
# Phase B.2: _determine_stream_track_single -- the per-chunk track workhorse.
#
# Dual-path (dispatched by is_backend_array on the per-chunk phase-space point):
# the numpy branch is the verbatim original (byte-identical); a backend orbit
# routes to _determine_stream_track_single_backend -- a PURE function (no numpy
# item-assignment: xp.stack/concat build every array) so it is differentiable and
# map-ready (Phase B.3, jax.vmap). Returns a plain tuple of backend arrays (numpy keeps its
# dtype=object array); the boolean-mask angle wrap becomes xp.where, numpy.mod
# becomes xp.remainder, the actions+angles row select uses static indices.
###############################################################################


class _OrbAtT:
    # Stand-in exposing .vxvv[0] = the backend phase-space at trackt (what B.3's
    # backend-preserving per-chunk orbit-eval will feed the workhorse; today
    # Orbit.__call__ numpy-coerces the interpolated point).
    def __init__(self, xv):
        self.vxvv = xv[None, :]


def _track_args():
    d = numpy.array([1.0, 0.5, -0.3])
    dsig = d / numpy.linalg.norm(d)
    progenitor_angle = numpy.array([2.9, 0.5, 1.1])

    def meanOmega(x):
        return numpy.array([1.3, 0.85, 0.95]) * (1.0 + 0.01 * (x + 1.0))

    return (progenitor_angle, 1.0, dsig, meanOmega, 0.05)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_determine_stream_track_single_value_parity(aA_iso, backend_name):
    # Backend path == numpy path at the identical phase-space point (all 6 outputs).
    # The numpy path uses the finite-difference aA Jacobian and the backend path the
    # exact AD Jacobian, so out[1] (the freq/angle Jacobian) agrees only at the coarse
    # one-sided-FD floor (~5e-5 abs, ~100% rel on near-zero entries). Every other output
    # -- actions/freqs/angles, inverse Jacobian, ObsTrack, ObsTrackAA, detdOdJ -- matches
    # far below the 1e-5 integrator floor.
    args = _track_args()
    out_np = _determine_stream_track_single(
        aA_iso, lambda t: Orbit(_XV.copy()), 0.0, *args
    )
    xv_b = _arr(backend_name, _XV)
    out_b = _determine_stream_track_single(aA_iso, lambda t: _OrbAtT(xv_b), 0.0, *args)
    assert (
        isinstance(out_np, numpy.ndarray) and out_np.dtype == object
    )  # numpy unchanged
    assert isinstance(out_b, tuple) and len(out_b) == 6  # backend: plain tuple
    # Per-output atol at the honest FD-vs-AD floor: actions/freqs/angles (out[0]) and the
    # AA track (out[4]) are Jacobian-independent (~1e-12); the freq/angle Jacobian (out[1])
    # differs ~5e-5, its inverse (out[2]) ~2e-3 (matrix inversion amplifies the FD error),
    # which propagates ~1e-4 into ObsTrack (out[3]); detdOdJ (out[5]) stays ~1e-6. Tight
    # gradient correctness is covered separately by the mock-AA grad-vs-FD test.
    atols = [1e-9, 2e-4, 5e-3, 5e-4, 1e-9, 1e-5]
    for i in range(6):
        a = numpy.asarray(out_np[i], dtype=float)
        b = as_numpy(out_b[i]).astype(float)
        assert a.shape == b.shape
        numpy.testing.assert_allclose(
            b, a, rtol=2e-2, atol=atols[i], err_msg=f"out[{i}]"
        )


# A smooth NONLINEAR mock AA (jacrev/2nd-order AD well-defined everywhere): the
# real AAs cannot supply the 2nd derivative ObsTrack's gradient needs (isochrone
# Approx integrates its auxiliary orbit via the C-STM pure_callback = 1st-order
# only; the analytic isochrone AA's arccos/where angle jacrev NaN-poisons) -- both
# are AA-migration limits UPSTREAM of B.2. The mock isolates B.2's OWN assembly
# gradient (calcaAJac jacrev+inv, det, where-wrap, remainder, matmul, offset).
class _MockAA:
    def actionsFreqsAngles(self, R, vR, vT, z, vz, phi):
        xp = get_namespace(R)

        def r(e):
            return xp.reshape(e, (1,))

        return (
            r(R * R + 0.1 * vR * vR),
            r(R * vT),
            r(z * z + 0.1 * vz * vz + 0.5),
            r(1.0 + 0.2 * R * R + 0.1 * vT + 0.05 * z * vz),
            r(0.8 + 0.1 * R + 0.05 * vR * vR + 0.02 * R * vT),
            r(0.9 + 0.15 * z * z + 0.1 * vz + 0.03 * R),
            r(R + 0.3 * vR + phi + 0.1 * R * z + 0.05 * xp.sin(vT)),
            r(phi + 0.2 * vT + 0.1 * z + 0.05 * vR * vz),
            r(0.5 * z + 0.1 * vz + 0.2 + 0.05 * R + 0.02 * z * R),
        )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_determine_stream_track_single_grad_vs_fd(backend_name):
    # d(sum(W*ObsTrack))/d(R0) through a real in-backend (diffrax/torchdiffeq) orbit
    # + the backend assembly must h-converge to a central FD (stringent).
    ip = IsochronePotential(normalize=1.0, b=1.2)
    ts = numpy.linspace(0.0, 2.0, 41)
    ic = [1.0, 0.15, 0.85, 0.2, 0.18, 0.0]
    tt = 0.6
    args = _track_args()
    Wn = numpy.array([0.3, -0.7, 1.1, 0.5, -0.2, 0.9])
    method = "diffrax" if backend_name == "jax" else "torchdiffeq"

    def obstrack_np(R0):
        o = Orbit(_arr(backend_name, [R0] + ic[1:]))
        o.integrate(_arr(backend_name, ts), ip, method=method)
        xv = _arr(
            backend_name,
            [
                float(as_numpy(o.R(tt))),
                float(as_numpy(o.vR(tt))),
                float(as_numpy(o.vT(tt))),
                float(as_numpy(o.z(tt))),
                float(as_numpy(o.vz(tt))),
                float(as_numpy(o.phi(tt))),
            ],
        )
        out = _determine_stream_track_single(
            _MockAA(), lambda t: _OrbAtT(xv), tt, *args
        )
        return float(numpy.sum(Wn * as_numpy(out[3])))

    if backend_name == "jax":
        W = jnp.asarray(Wn)

        def loss(R0):
            o = Orbit(jnp.array([R0, ic[1], ic[2], ic[3], ic[4], ic[5]]))
            o.integrate(jnp.asarray(ts), ip, method="diffrax")
            xv = jnp.stack([o.R(tt), o.vR(tt), o.vT(tt), o.z(tt), o.vz(tt), o.phi(tt)])
            out = _determine_stream_track_single(
                _MockAA(), lambda t: _OrbAtT(xv), tt, *args
            )
            return jnp.sum(W * out[3])

        ad = float(jax.grad(loss)(jnp.asarray(1.0)))
    else:
        W = torch.tensor(Wn, dtype=torch.float64)
        R0 = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        o = Orbit(
            torch.stack([R0] + [torch.tensor(v, dtype=torch.float64) for v in ic[1:]])
        )
        o.integrate(torch.as_tensor(ts), ip, method="torchdiffeq")
        xv = torch.stack([o.R(tt), o.vR(tt), o.vT(tt), o.z(tt), o.vz(tt), o.phi(tt)])
        out = _determine_stream_track_single(
            _MockAA(), lambda t: _OrbAtT(xv), tt, *args
        )
        (W * out[3]).sum().backward()
        ad = float(R0.grad)

    assert numpy.isfinite(ad) and abs(ad) > 0
    best = min(
        abs(ad - (obstrack_np(1.0 + h) - obstrack_np(1.0 - h)) / (2 * h))
        for h in (1e-4, 1e-5, 1e-6)
    )
    assert best < 1e-4 * abs(ad) + 1e-6, (
        f"{backend_name} ObsTrack grad-vs-FD best={best:.2e}"
    )


###############################################################################
# Phase B.3: _determine_stream_track -- the FULL stream track, backend-native.
#
# The numpy body (dispatched away when the progenitor is a backend orbit / the
# offsets are backend arrays) is BYTE-IDENTICAL -- verified by a git-stash A/B on
# a full numpy streamdf (_ObsTrack/_ObsTrackAA/_alljacsTrack/_allinvjacsTrack/
# _allAcfsTrack/_detdOdJps/_ObsTrackXY/_interpolatedObsTrackXY all bit-unchanged).
#
# The backend path (streamdf._determine_stream_track_backend) mirrors the numpy
# body but is PURE and jax.vmap-batched over the chunk grid -- FORK-FREE (no
# parallel_map), no numpy.empty/item-assignment. The per-chunk action-angle solves
# take SHARED constant steps (_shared_step_aA): with diffrax's adaptive steps the
# batched DirectAdjoint reverse pass is wrong (d/dq ~7% off) while the values are
# right -- test_vmap_track_chunks_needs_shared_steps guards it. The auxiliary
# orbit integrates on the backend
# (diffrax/torchdiffeq) and the per-chunk AA Jacobian is the exact AD calcaAJac,
# so the track is differentiable to the potential parameters (via the auxiliary
# integration + the AA) and the progenitor IC (via _ic_backend); the progenitor's
# own freqs/angles are recomputed from the backend progenitor so the offset
# (track AA - progenitor AA) carries the physical d(offset)/dparam cancellation.
# Full differentiability needs an integrate_method='diffrax'/'torchdiffeq' AA (the
# track uses the AA's 2nd derivative); the frequency-covariance moments
# (_meandO/_sortedSigOEig/_dsigomeanProgDirection) come from the NUMPY sdf and stay
# constant here (a full construction differentiates them, test_offset_setup_*).
#
# These tests build a NUMPY streamdf, then re-run the track on the backend with a
# diffrax AA and check value parity + the differentiable pipeline. Slow (a backend
# track integrates many orbits under AD); jax only (torch: torchdiffeq + a
# list-comp fallback for the chunk loop -- vmap is the jax priority).
###############################################################################
_STREAM_IC = [1.56148083, 0.35081535, -1.15481504, 0.88719443, -0.47713334, 0.12019596]


def _tdisrupt():
    return 4.5 / conversion.time_in_Gyr(220.0, 8.0)


def _build_numpy_sdf(
    qval, nTrackChunks, tintJ, deltaAngleTrack=None, nTrackIterations=0
):
    from galpy.df import streamdf as _streamdf

    lp = LogarithmicHaloPotential(normalize=1.0, q=qval)
    aA = actionAngleIsochroneApprox(pot=lp, b=0.8, tintJ=tintJ)
    obs = Orbit(numpy.array(_STREAM_IC))
    return _streamdf(
        0.365 / 220.0,
        progenitor=obs,
        pot=lp,
        aA=aA,
        leading=True,
        nTrackChunks=nTrackChunks,
        nTrackIterations=nTrackIterations,
        deltaAngleTrack=deltaAngleTrack,
        tdisrupt=_tdisrupt(),
        nospreadsetup=True,
        useInterp=False,
        interpTrack=False,
    )


def _run_backend_track(sdf, integrate_kwargs):
    # Swap in a diffrax AA + a backend progenitor and re-run _determine_stream_track
    # (dispatched to the backend path). Mutates sdf in place.
    aA = actionAngleIsochroneApprox(
        pot=sdf._pot,
        b=0.8,
        tintJ=sdf._aA._tintJ,
        integrate_method="diffrax",
        integrate_kwargs=integrate_kwargs,
    )
    prog_vxvv = numpy.asarray(sdf._progenitor.vxvv[0], dtype=float)
    progb = Orbit(jnp.asarray(prog_vxvv))
    progb.turn_physical_off()
    sdf._aA = aA
    sdf._progenitor = progb
    sdf._determine_stream_track(sdf._nTrackChunks)


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_determine_stream_track_value_parity():
    # The backend track (diffrax AA, exact AD Jacobian, jax.vmap) reproduces the numpy
    # track (C-STM AA, finite-difference Jacobian). The physical track (_ObsTrack/_ObsTrackXY),
    # actions/angles and detdOdJ match far below the 1e-5 integrator floor; only the stored
    # freq/angle Jacobian _alljacsTrack (~5e-5) and its inverse _allinvjacsTrack (~9e-3, matrix
    # inversion amplifies the FD error) agree at the coarser one-sided-FD-vs-AD floor, since
    # numpy keeps FD there while the backend uses exact AD.
    # nTrackIterations=1 also exercises the backend refinement loop (both the numpy
    # reference and the backend re-run refine once, so parity is unaffected).
    sdf = _build_numpy_sdf(0.9, nTrackChunks=4, tintJ=15, nTrackIterations=1)
    names = (
        "_ObsTrack",
        "_ObsTrackAA",
        "_alljacsTrack",
        "_allinvjacsTrack",
        "_allAcfsTrack",
        "_detdOdJps",
        "_ObsTrackXY",
    )
    ref = {a: numpy.array(getattr(sdf, a), dtype=float) for a in names}
    _run_backend_track(sdf, {"max_steps": 1000000})
    assert get_namespace(sdf._ObsTrack) is not numpy  # stored as backend arrays
    # FD-vs-AD floor only for the stored Jacobian and its (inversion-amplified) inverse;
    # every physical/AA quantity stays at the tight integrator floor.
    fd_floor = {"_alljacsTrack": 1e-4, "_allinvjacsTrack": 2e-2}
    for a in names:
        got = as_numpy(getattr(sdf, a)).astype(float)
        err = numpy.max(numpy.abs(got - ref[a]))
        tol = fd_floor.get(a, 1e-5)
        assert err < tol, f"{a}: max|backend-numpy|={err:.2e}"


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_determine_stream_track_map_no_fork(monkeypatch):
    # The backend chunk loop is ONE jax.vmap over the chunks (fork-free):
    # parallel_map must NOT be used, and no sequential lax.map remains.
    sdf = _build_numpy_sdf(0.9, nTrackChunks=4, tintJ=15)
    from galpy.util import multi as _multi

    mod = importlib.import_module("galpy.df.streamdf")
    batched = []
    orig = mod._vmap_track_chunks

    def spy(xp, single, xv0_all, thetas):
        out = orig(xp, single, xv0_all, thetas)
        batched.append((tuple(xv0_all.shape), tuple(out[3].shape)))
        return out

    def no_fork(*a, **k):
        raise AssertionError("backend stream track must not fork (parallel_map)")

    def no_laxmap(*a, **k):
        raise AssertionError("backend stream track must vmap, not lax.map")

    monkeypatch.setattr(mod, "_vmap_track_chunks", spy)
    monkeypatch.setattr(_multi, "parallel_map", no_fork)
    monkeypatch.setattr(jax.lax, "map", no_laxmap)
    _run_backend_track(sdf, {"max_steps": 1000000})
    assert batched == [((4, 6), (4, 6))]


def _track_loss_fn(sdf, prog_vxvv, tintJ, W):
    # Return loss(param) closures: q (potential) and R0 (progenitor IC), each with a
    # `direct` flag selecting the AA adjoint -- 'direct' (twice-diff, for jax.grad)
    # or the default recursive (smooth adaptive forward, for the finite difference).
    def _aA(lp, direct):
        ikw = (
            {"adjoint": "direct", "max_steps": 20000}
            if direct
            else {"max_steps": 200000}
        )
        return actionAngleIsochroneApprox(
            pot=lp, b=0.8, tintJ=tintJ, integrate_method="diffrax", integrate_kwargs=ikw
        )

    def loss_q(qq, direct):
        lp = LogarithmicHaloPotential(normalize=1.0, q=qq)
        sdf._pot = lp
        sdf._aA = _aA(lp, direct)
        progb = Orbit(jnp.stack([jnp.asarray(v) for v in prog_vxvv]))
        progb.turn_physical_off()
        sdf._progenitor = progb
        sdf._determine_stream_track_backend()
        return jnp.sum(W * sdf._ObsTrack)

    def loss_ic(r0, direct):
        lp = sdf._pot
        sdf._aA = _aA(lp, direct)
        progb = Orbit(jnp.stack([r0] + [jnp.asarray(v) for v in prog_vxvv[1:]]))
        progb.turn_physical_off()
        sdf._progenitor = progb
        sdf._determine_stream_track_backend()
        return jnp.sum(W * sdf._ObsTrack)

    return loss_q, loss_ic


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_determine_stream_track_differentiable_potential():
    # d(sum(W*ObsTrack))/d(LogHalo q) flows end-to-end through the backend track
    # (auxiliary diffrax integration + AD calcaAJac + vmap assembly). The analytic
    # AD MUST equal a central FD of the SAME backend track -- here to ~1e-3 (the
    # stringent grad-vs-FD bar; vmap with ADAPTIVE steps instead is ~7% off). The
    # frequency-covariance moments are the numpy sdf's, constant here.
    # tintJ=30, not 8: at tintJ=8 the isochrone-approx actions are not converged,
    # so the TRACK is not a settled function of q and this AD-vs-own-FD check
    # passes only at a sweet-spot step size. Measured central FD in h:
    #     tintJ=8    1.8e-04, 1.4e-04, then DEGRADES to 8.8e-03 at h=1e-5
    #     tintJ=30   1.7e-04, 8.7e-06, 6.9e-06            (settles)
    # and the jax-vs-numpy track at q0 agrees to 4.7% of the track extent at
    # tintJ=8 versus 1.6e-08 at tintJ=30. On py3.14 the tintJ=8 form was observed
    # FAIL -> PASS -> FAIL on identical branch content, i.e. genuinely intermittent.
    # Converging the model is the fix; loosening the 3e-3 bar would only hide it.
    nch, tintJ, delta, q0 = 3, 30, 0.5, 0.9
    Wn = numpy.random.default_rng(1).standard_normal((nch, 6))
    W = jnp.asarray(Wn)
    sdf = _build_numpy_sdf(q0, nTrackChunks=nch, tintJ=tintJ, deltaAngleTrack=delta)
    prog_vxvv = numpy.asarray(sdf._progenitor.vxvv[0], dtype=float)
    loss_q, _ = _track_loss_fn(sdf, prog_vxvv, tintJ, W)

    ad = float(jax.grad(lambda q: loss_q(q, True))(jnp.asarray(q0)))
    assert numpy.isfinite(ad) and abs(ad) > 0
    # single h: at tintJ=30 the FD has SETTLED (8.7e-06 at h=1e-4, a 300x margin
    # under the bar), so the min-over-two-h hedge that the unconverged tintJ=8 form
    # needed is just two extra track evaluations.
    h = 1e-4
    best = abs(
        ad
        - (
            float(loss_q(jnp.asarray(q0 + h), False))
            - float(loss_q(jnp.asarray(q0 - h), False))
        )
        / (2 * h)
    )
    assert best < 3e-3 * abs(ad), f"q AD={ad:.6e} best|AD-ownFD|={best:.2e}"


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_determine_stream_track_differentiable_progenitor():
    # d(sum(W*ObsTrack))/d(progenitor R) flows through the backend track (the IC
    # enters via _ic_backend -> the auxiliary integration + AD calcaAJac + vmap
    # assembly); the analytic AD MUST equal a central FD of the SAME backend track,
    # here to ~1e-3 (same stringent grad-vs-FD bar as the potential gradient).
    nch, tintJ, delta = 3, 30, 0.5
    r0 = _STREAM_IC[0]
    Wn = numpy.random.default_rng(2).standard_normal((nch, 6))
    W = jnp.asarray(Wn)
    sdf = _build_numpy_sdf(0.9, nTrackChunks=nch, tintJ=tintJ, deltaAngleTrack=delta)
    prog_vxvv = numpy.asarray(sdf._progenitor.vxvv[0], dtype=float)
    _, loss_ic = _track_loss_fn(sdf, prog_vxvv, tintJ, W)

    ad = float(jax.grad(lambda r: loss_ic(r, True))(jnp.asarray(r0)))
    assert numpy.isfinite(ad) and abs(ad) > 0
    # single h, as above: converged at tintJ=30, so the second step buys nothing
    # but two more track evaluations.
    h = 1e-4
    best = abs(
        ad
        - (
            float(loss_ic(jnp.asarray(r0 + h), False))
            - float(loss_ic(jnp.asarray(r0 - h), False))
        )
        / (2 * h)
    )
    assert best < 3e-3 * abs(ad), f"R0 AD={ad:.6e} best|AD-ownFD|={best:.2e}"


###############################################################################
# Coverage for the backend-dispatch branches calcaAJac / the jax track do not hit.
###############################################################################
@pytest.mark.skipif(not AD_BACKENDS, reason="needs a jax/torch backend")
def test_jacobian_infers_namespace_when_xp_none():
    # calcaAJac always passes xp= explicitly; the helper also infers the namespace
    # from x when xp is None (jacobian of v -> 2v is 2*I).
    be = AD_BACKENDS[0]
    x = _arr(be, numpy.array([0.3, -0.7, 1.1]))
    jac = as_numpy(jacobian(lambda v: 2.0 * v, x))
    numpy.testing.assert_allclose(jac, 2.0 * numpy.eye(3), atol=1e-12)


def test_jacobian_rejects_numpy_namespace():
    # numpy has no autodiff -> the helper raises rather than silently degrading.
    with pytest.raises(ValueError, match="jax or torch"):
        jacobian(lambda v: v, numpy.zeros(3), xp=numpy)


@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_shared_step_aA_step_count(sdf):
    # The vmapped track's AA solves take constant steps: 100 per shortest
    # progenitor period over tintJ (snapshotted at setup), one per tsJ sample if
    # that period is unknown, or the user's own nsteps. The user's aA is copied,
    # never mutated; torch and non-integrating aAs pass through untouched.
    import math

    Tmin = 2.0 * numpy.pi / numpy.max(numpy.fabs(sdf._progenitor_Omega))
    assert sdf._progenitor_Tmin == Tmin
    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)

    def mk(ikw):
        return actionAngleIsochroneApprox(
            pot=lp, b=0.8, tintJ=30.0, ntintJ=1001, integrate_kwargs=ikw
        )

    aA = mk({"max_steps": 5000})
    shared = _shared_step_aA(aA, jnp, Tmin)
    assert shared is not aA and aA._integrate_kwargs == {"max_steps": 5000}
    # DirectAdjoint by default (the track differentiates these solves twice);
    # a caller's own adjoint wins
    assert shared._integrate_kwargs == {
        "max_steps": 5000,
        "nsteps": math.ceil(100 * 30.0 / Tmin),
        "adjoint": "direct",
    }
    assert _shared_step_aA(mk(None), jnp, None)._integrate_kwargs == {
        "nsteps": 1000,
        "adjoint": "direct",
    }
    assert _shared_step_aA(mk({"nsteps": 77}), jnp, Tmin)._integrate_kwargs == {
        "nsteps": 77,
        "adjoint": "direct",
    }
    assert (
        _shared_step_aA(mk({"adjoint": "recursive"}), jnp, Tmin)._integrate_kwargs[
            "adjoint"
        ]
        == "recursive"
    )
    # a concrete diffrax aA: ForwardMode (calcaAJac takes a jacfwd); traced solve
    # inputs, a traced potential, or no Tmin (a traced setup): DirectAdjoint
    lpj = LogarithmicHaloPotential(normalize=1.0, q=jnp.asarray(0.9))

    def mkd(pot):
        return actionAngleIsochroneApprox(
            pot=pot, b=0.8, tintJ=30.0, ntintJ=1001, integrate_method="diffrax"
        )

    xv = jnp.asarray(_STREAM_IC)

    def adj(a, T, *x):
        return _shared_step_aA(a, jnp, T, *x)._integrate_kwargs["adjoint"]

    assert adj(mkd(lpj), Tmin, xv) == "forward"
    assert _aA_supports_jacfwd(_shared_step_aA(mkd(lpj), jnp, Tmin, xv))
    assert adj(mkd(lpj), None, xv) == "direct"
    traced = []
    jax.jit(lambda x: traced.append(adj(mkd(lpj), Tmin, x)) or x)(xv)
    jax.jit(
        lambda q: (
            traced.append(
                adj(mkd(LogarithmicHaloPotential(normalize=1.0, q=q)), Tmin, xv)
            )
            or q
        )
    )(0.9)
    assert traced == ["direct", "direct"]
    # the progenitor's dO/dJ: a ForwardMode copy only for a concrete diffrax aA
    # without a chosen adjoint
    aF = _forward_mode_copy(mkd(lpj), xv)
    assert aF._integrate_kwargs == {"adjoint": "forward"} and _aA_supports_jacfwd(aF)
    for a in (mk(None), aA, mkd(lpj)):
        assert _forward_mode_copy(a, numpy.asarray(_STREAM_IC)) is a
    aR = mkd(lpj)
    aR._integrate_kwargs = {"adjoint": "recursive"}
    assert _forward_mode_copy(aR, xv) is aR and not _aA_supports_jacfwd(aR)
    aAI = actionAngleIsochrone(b=0.8)
    assert _shared_step_aA(aAI, jnp, Tmin) is aAI
    if "torch" in BACKENDS:
        import torch

        assert _shared_step_aA(aA, get_namespace(torch.zeros(1)), Tmin) is aA


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_vmap_track_chunks_needs_shared_steps():
    # ROOT-CAUSE guard for the vmapped chunk loop. The track's d/d(parameter)
    # differentiates the per-chunk calcaAJac (a jacrev over diffrax solves) through
    # DirectAdjoint. With ADAPTIVE steps the vmapped batch elements take different
    # step sequences and that batched reverse pass is wrong: d/dq below is 4.6e-2
    # off the sequential loop (7% on the full track) while the values agree. The
    # _shared_step_aA the track hands its chunks makes them agree to ~3e-7.
    lp0 = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    X = jnp.asarray(
        numpy.array(_STREAM_IC) + numpy.random.default_rng(3).normal(0.0, 0.03, (3, 6))
    )
    thetas = jnp.asarray([0.0, 0.1, 0.2])
    W = jnp.asarray(numpy.random.default_rng(4).standard_normal((3, 9, 6)))
    # shortest progenitor period, as the streamdf setup snapshots it
    O = actionAngleIsochroneApprox(pot=lp0, b=0.8, tintJ=10.0, ntintJ=400)
    Om = numpy.array(O.actionsFreqsAngles(Orbit(_STREAM_IC))[3:6]).flatten()
    Tmin = 2.0 * numpy.pi / numpy.max(numpy.fabs(Om))

    def loss(q, mapper):
        lp = LogarithmicHaloPotential(normalize=1.0, q=q)
        aA = actionAngleIsochroneApprox(
            pot=lp,
            b=0.8,
            tintJ=10.0,
            ntintJ=400,
            integrate_method="diffrax",
            integrate_kwargs={"adjoint": "direct", "max_steps": 20000},
        )
        aA = _shared_step_aA(aA, jnp, Tmin)

        def single(xv, th):
            return (calcaAJac(xv, aA, actionsFreqsAngles=True),) * 6

        return jnp.sum(W * mapper(jnp, single, X, thetas)[0])

    def sequential(xp, single, xv0_all, th):
        return (jnp.stack([single(xv0_all[i], th[i])[0] for i in range(th.shape[0])]),)

    # jit: ~30% faster than eager here (and exercises the vmap under jit)
    vm = float(jax.jit(jax.grad(lambda q: loss(q, _vmap_track_chunks)))(0.9))
    sq = float(jax.jit(jax.grad(lambda q: loss(q, sequential)))(0.9))
    assert abs(vm - sq) < 1e-5 * abs(sq), f"vmap {vm:.10e} vs sequential {sq:.10e}"


@pytest.mark.skipif("torch" not in BACKENDS, reason="needs torch")
def test_vmap_track_chunks_torch_stack():
    # The non-jax path of _vmap_track_chunks stacks a Python list of per-chunk
    # 6-tuples (jax uses vmap; torch cannot trace torch.func.vmap over the
    # torchdiffeq custom-autograd orbit). Exercised with a trivial `single`.
    import torch

    xp = get_namespace(torch.zeros(1))
    xv0 = torch.arange(6.0).reshape(3, 2)  # 3 chunks
    thetas = torch.tensor([0.1, 0.2, 0.3])

    def single(xv0_i, theta_i):
        return tuple(xv0_i.sum() + theta_i + k for k in range(6))

    out = _vmap_track_chunks(xp, single, xv0, thetas)
    assert isinstance(out, tuple) and len(out) == 6
    for k in range(6):
        assert tuple(out[k].shape) == (3,)
        expected = numpy.array([float(xv0[i].sum() + thetas[i] + k) for i in range(3)])
        numpy.testing.assert_allclose(as_numpy(out[k]), expected, atol=1e-12)


###############################################################################
# Phase C: _determine_stream_spread_single -- the per-chunk covariance assembly.
# numpy path is byte-identical; a backend sigomatrixEig / invjac routes to a
# PURE/functional twin (item-assignment -> xp.where/xp.concat) so the 6x6 stream
# covariance differentiates w.r.t. the frequency covariance, the dispersions and
# the track Jacobian.
###############################################################################
def _spread_inputs():
    rng = numpy.random.default_rng(3)
    A = rng.standard_normal((3, 3))
    sigo = A @ A.T + 3.0 * numpy.eye(3)  # SPD frequency covariance
    eig = _real_eig(sigo)  # (eigvals(3,), eigvecs(3,3))
    invjac = rng.standard_normal((6, 6))
    return eig, invjac


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_determine_stream_spread_single_value_parity(backend_name):
    eig, invjac = _spread_inputs()
    theta = 0.7
    sigOm = lambda t: 0.5 + 0.0 * t
    sigAn = lambda t: 0.3 + 0.0 * t
    f_np, l_np = _determine_stream_spread_single(
        eig, numpy.asarray(theta), sigOm, sigAn, invjac
    )
    eb = (_arr(backend_name, eig[0]), _arr(backend_name, eig[1]))
    f_b, l_b = _determine_stream_spread_single(
        eb, _arr(backend_name, theta), sigOm, sigAn, _arr(backend_name, invjac)
    )
    numpy.testing.assert_allclose(as_numpy(f_b), f_np, rtol=1e-11, atol=1e-13)
    numpy.testing.assert_allclose(as_numpy(l_b), l_np, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_determine_stream_spread_single_grad_vs_fd(backend_name):
    # d(sum full_cov + sum local_cov)/d(invjac[0,0]) AD h-converges to a central FD
    # of the numpy path (the covariance is now differentiable through the assembly).
    eig, invjac = _spread_inputs()
    theta = 0.7
    sigOm = lambda t: 0.5 + 0.0 * t
    sigAn = lambda t: 0.3 + 0.0 * t

    def loss_np(J):
        f, l = _determine_stream_spread_single(eig, theta, sigOm, sigAn, J)
        return float(f.sum() + l.sum())

    if backend_name == "jax":
        eb = (jnp.asarray(eig[0]), jnp.asarray(eig[1]))

        def loss(J):
            f, l = _determine_stream_spread_single(eb, theta, sigOm, sigAn, J)
            return f.sum() + l.sum()

        ad = float(jax.grad(loss)(jnp.asarray(invjac))[0, 0])
    else:
        Jt = torch.tensor(invjac, requires_grad=True)
        eb = (torch.tensor(eig[0]), torch.tensor(eig[1]))
        f, l = _determine_stream_spread_single(eb, theta, sigOm, sigAn, Jt)
        (f.sum() + l.sum()).backward()
        ad = float(Jt.grad[0, 0])
    best = float("inf")
    for h in (1e-4, 1e-5, 1e-6):
        Jp, Jm = invjac.copy(), invjac.copy()
        Jp[0, 0] += h
        Jm[0, 0] -= h
        fd = (loss_np(Jp) - loss_np(Jm)) / (2 * h)
        best = min(best, abs(ad - fd))
    assert numpy.isfinite(ad) and abs(ad) > 0
    assert best < 1e-5 * abs(ad) + 1e-6, (
        f"spread grad-vs-FD {backend_name} best={best:.2e}"
    )


###############################################################################
# Phase C.2: _cart_and_interp_cov -- eigen-slerp interpolation of the 6x6 covs.
# numpy path byte-identical; backend twin: eigh (not eig) + functional sign-align
# + backend-native eigenvalue cubic spline + guarded slerp + reconstruction.
###############################################################################
from galpy.util import coords as _coords


def _mock_spread_sdf(nC, xp_mk):
    # Minimal object exposing the attributes _cart_and_interp_cov reads. Random
    # but reproducible ObsTrack + SPD chunk covariances + monotone theta grids.
    from galpy.df.streamdf import streamdf as _cls

    rng = numpy.random.default_rng(7)
    dtheta = 1.3
    thetas = numpy.linspace(0.0, dtheta, nC)
    interp = numpy.linspace(0.0, dtheta, 6 * nC)
    obs = rng.standard_normal((nC, 6)) * 0.3 + numpy.array(
        [1.1, 0.05, 1.0, 0.1, 0.02, 0.3]
    )
    covs = numpy.empty((nC, 6, 6))
    for ii in range(nC):
        A = rng.standard_normal((6, 6))
        covs[ii] = A @ A.T + 3.0 * numpy.eye(6)  # SPD

    class _M:
        pass

    m = _M()
    m._nTrackChunks = nC
    m._ObsTrack = xp_mk(obs)
    m._thetasTrack = thetas
    m._interpolatedThetasTrack = interp
    m._cart_and_interp_cov = _cls._cart_and_interp_cov.__get__(m)
    m._cart_and_interp_cov_backend = _cls._cart_and_interp_cov_backend.__get__(m)
    return m, covs


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_cart_and_interp_cov_value_parity(backend_name):
    m_np, covs = _mock_spread_sdf(5, numpy.asarray)
    xy_np, interp_np = m_np._cart_and_interp_cov(covs)
    m_b, _ = _mock_spread_sdf(5, lambda a: _arr(backend_name, a))
    xy_b, interp_b = m_b._cart_and_interp_cov(_arr(backend_name, covs))
    # chunk-level Cartesian covariance == numpy to machine precision;
    # interpolated matches to the eigh-vs-eig + spline floor.
    numpy.testing.assert_allclose(as_numpy(xy_b), xy_np, rtol=1e-11, atol=1e-12)
    numpy.testing.assert_allclose(as_numpy(interp_b), interp_np, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_cart_and_interp_cov_grad_vs_fd(backend_name):
    # d(sum allErrCovsXY)/d(chunk_covs[0,0,0]) AD h-converges to a central FD of numpy.
    m_np, covs = _mock_spread_sdf(5, numpy.asarray)

    def loss_np(c):
        return float(m_np._cart_and_interp_cov(c)[0].sum())

    if backend_name == "jax":
        m_b, _ = _mock_spread_sdf(5, jnp.asarray)

        def loss(c):
            return m_b._cart_and_interp_cov(c)[0].sum()

        ad = float(jax.grad(loss)(jnp.asarray(covs))[0, 0, 0])
    else:
        m_b, _ = _mock_spread_sdf(5, lambda a: torch.tensor(a))
        ct = torch.tensor(covs, requires_grad=True)
        m_b._cart_and_interp_cov(ct)[0].sum().backward()
        ad = float(ct.grad[0, 0, 0])
    best = float("inf")
    for h in (1e-4, 1e-5, 1e-6):
        cp, cm = covs.copy(), covs.copy()
        cp[0, 0, 0] += h
        cm[0, 0, 0] -= h
        best = min(best, abs(ad - (loss_np(cp) - loss_np(cm)) / (2 * h)))
    assert numpy.isfinite(ad) and abs(ad) > 0
    assert best < 1e-5 * abs(ad) + 1e-6, (
        f"cart_and_interp grad {backend_name} {best:.2e}"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_cart_and_interp_cov_slerp_degeneracy_finite(backend_name):
    # Near-identical adjacent chunks drive the slerp Omega->0 (numpy NaNs there,
    # unguarded / sin(Omega)); the backend must stay finite in value AND gradient.
    m_b, covs = _mock_spread_sdf(5, lambda a: _arr(backend_name, a))
    covs[1] = covs[0]  # identical adjacent covariance -> parallel eigenvectors
    if backend_name == "jax":
        cb = jnp.asarray(covs)
        out = m_b._cart_and_interp_cov(cb)
        g = jax.grad(lambda c: m_b._cart_and_interp_cov(c)[1].sum())(cb)
        assert bool(jnp.all(jnp.isfinite(out[1]))) and bool(jnp.all(jnp.isfinite(g)))
    else:
        cb = torch.tensor(covs, requires_grad=True)
        out = m_b._cart_and_interp_cov(cb)
        out[1].sum().backward()
        assert bool(torch.all(torch.isfinite(out[1]))) and bool(
            torch.all(torch.isfinite(cb.grad))
        )


@pytest.mark.parametrize("nargs", [3, 6])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_cyl_to_rect_jac_backend(backend_name, nargs):
    rng = numpy.random.default_rng(1)
    args = rng.standard_normal(nargs)
    ref = _coords.cyl_to_rect_jac(*[numpy.asarray(a) for a in args])
    got = as_numpy(_coords.cyl_to_rect_jac(*[_arr(backend_name, a) for a in args]))
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_cart_and_interp_cov_backend_coerce_and_guard(backend_name):
    # The backend twin's defensive branches: the nC<4 guard (cubic spline needs
    # >=4 knots) and the numpy-input coercion that fires when it is reached via a
    # MIXED dispatch (one of chunk_covs/_ObsTrack backend, the other numpy). The
    # coercion must be value-preserving, so each mixed call matches the all-backend
    # reference (same seed -> same data).
    mk = lambda a: _arr(backend_name, a)
    # (a) nC < 4 -> ValueError
    m3, covs3 = _mock_spread_sdf(3, mk)
    with pytest.raises(ValueError, match="nTrackChunks"):
        m3._cart_and_interp_cov_backend(mk(covs3))
    # reference: fully-backend inputs
    m_all, covs = _mock_spread_sdf(5, mk)
    xy_ref = as_numpy(m_all._cart_and_interp_cov_backend(mk(covs))[0])
    # (b) numpy chunk_covs + backend _ObsTrack -> coerce chunk_covs
    xy_b = m_all._cart_and_interp_cov_backend(covs)[0]
    assert is_backend_array(xy_b)
    numpy.testing.assert_allclose(as_numpy(xy_b), xy_ref, rtol=1e-11, atol=1e-12)
    # (c) backend chunk_covs + numpy _ObsTrack/_thetasTrack -> coerce those
    m_nobs, covs2 = _mock_spread_sdf(5, numpy.asarray)
    xy_n = m_nobs._cart_and_interp_cov_backend(mk(covs2))[0]
    assert is_backend_array(xy_n)
    numpy.testing.assert_allclose(as_numpy(xy_n), xy_ref, rtol=1e-11, atol=1e-12)


###############################################################################
# Phase C.4: _determine_stream_spread pipeline dispatches to the backend when the
# track (_allinvjacsTrack) is a backend array -- assembles the per-chunk covs
# functionally + reuses the C.2 eigen-slerp interpolation.
###############################################################################
@pytest.mark.slow
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_determine_stream_spread_backend_pipeline(backend_name):
    import copy

    from galpy.df import streamdf as _cls

    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    aA = actionAngleIsochroneApprox(pot=lp, b=0.8, tintJ=15)
    obs = Orbit(numpy.array(_STREAM_IC))
    sdf = _cls(
        0.365 / 220.0,
        progenitor=obs,
        pot=lp,
        aA=aA,
        leading=True,
        nTrackChunks=5,
        nTrackIterations=0,
        tdisrupt=_tdisrupt(),
    )
    # Same invjacs/ObsTrack on the backend -> isolates the pipeline from the track
    # FD-vs-AD floor; the backend spread must match the numpy spread to ~machine.
    s = copy.copy(sdf)
    s._allinvjacsTrack = _arr(backend_name, numpy.array(sdf._allinvjacsTrack))
    s._ObsTrack = _arr(backend_name, numpy.array(sdf._ObsTrack))
    s._determine_stream_spread()
    for attr in (
        "_allErrCovsXY",
        "_interpolatedAllErrCovsXY",
        "_allErrCovsLocalXY",
        "_interpolatedAllErrCovsLocalXY",
    ):
        numpy.testing.assert_allclose(
            as_numpy(getattr(s, attr)),
            numpy.array(getattr(sdf, attr)),
            rtol=1e-10,
            atol=1e-12,
            err_msg=f"{attr} ({backend_name})",
        )


###############################################################################
# Phase D: backend-native, differentiable inverse-CDF sampling (replaces ARS).
#
# _sample_aAt draws the frequency along the largest eigenvalue by piecewise-linear
# inversion of the closed-form tilted-Gaussian CDF (galpy.backend.sampling.
# linear_inverse_cdf_sample, matching sphericaldf #1181) instead of adaptive
# rejection (util.ars). The SAME
# algorithm runs on numpy/jax/torch, dispatching only the RNG source + namespace
# on the `key`. numpy is INTENTIONALLY not byte-identical to the old ARS (a
# different exact sampler on a shifted RNG stream, user-approved); the sampled
# DISTRIBUTION is preserved (KS-indistinguishable, moments match). The payoff:
# with a backend key the draw is a reproducible backend array, differentiable
# w.r.t. the distribution parameters (mO/sigma^2) and jit/GPU-able (no rejection
# loop, static shapes) -- proven below by grad-vs-FD h-convergence.
###############################################################################
import copy as _copy

from galpy.backend import random as grandom
from galpy.backend.sampling import linear_inverse_cdf_sample


def _xp_of(backend_name):
    return numpy if backend_name == "numpy" else get_namespace(_arr(backend_name, 1.0))


# --- (d) distributional parity vs the OLD ARS (numpy path) --------------------
def test_sample_aAt_distribution_vs_ars(sdf):
    # Draw the along-eigenvector frequency both ways and KS-test them. Fixed seeds
    # -> deterministic; at n=1e5 a same-distribution KS statistic is ~0.006, so a
    # comfortable threshold both proves parity and is non-flaky.
    from scipy import stats

    from galpy.util.ars import ars

    mO, s2 = sdf._meandO, sdf._sortedSigOEig[2]

    def h_ars(x, p):
        return -0.5 * (x - p[0]) ** 2.0 / p[1] + numpy.log(x)

    def hp_ars(x, p):
        return -(x - p[0]) / p[1] + 1.0 / x

    n = 100000
    numpy.random.seed(20)
    old = numpy.array(
        ars(
            [0.0, 0.0],
            [True, False],
            [mO - numpy.sqrt(s2), mO + numpy.sqrt(s2)],
            h_ars,
            hp_ars,
            nsamples=n,
            hxparams=(mO, s2),
            maxn=100,
        )
    )
    u = numpy.random.default_rng(20).uniform(size=n)
    og, cg = sdf._dOmega_inverse_cdf_grid(numpy, mO, s2, u)
    new = linear_inverse_cdf_sample(numpy, og, cg, u)
    ks = stats.ks_2samp(old, new)
    assert ks.statistic < 0.02, f"KS stat {ks.statistic:.4f} (p={ks.pvalue:.3f})"
    assert abs(new.mean() / old.mean() - 1.0) < 0.02, "dO1 mean differs from ARS"
    assert abs(new.std() / old.std() - 1.0) < 0.02, "dO1 std differs from ARS"


# --- (e) the streamdf-level sampler: cross-backend, key, grad, jit -------------
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_sample_aAt_cross_backend_same_u(sdf, backend_name):
    # sdf's own grid builder + the sampler, same u across numpy and the backend.
    mO, s2 = sdf._meandO, sdf._sortedSigOEig[2]
    u = numpy.random.default_rng(11).uniform(size=2000)
    og_n, cg_n = sdf._dOmega_inverse_cdf_grid(numpy, mO, s2, u)
    ref = linear_inverse_cdf_sample(numpy, og_n, cg_n, u)
    xp = _xp_of(backend_name)
    og_b, cg_b = sdf._dOmega_inverse_cdf_grid(
        xp, xp.asarray(mO), xp.asarray(s2), xp.asarray(u)
    )
    got = linear_inverse_cdf_sample(xp, og_b, cg_b, xp.asarray(u))
    numpy.testing.assert_allclose(as_numpy(got), ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_sample_aAt_backend_key_runs(sdf, backend_name):
    # A backend key drives _sample_aAt end-to-end (the returnaAdt path) and yields
    # backend arrays of the right shape with dt in [0, tdisrupt].
    k = grandom.key(5, backend=backend_name)
    Om, angle, dt = sdf._sample_aAt(1000, key=k)
    assert is_backend_array(Om) and Om.shape == (3, 1000)
    assert angle.shape == (3, 1000) and dt.shape == (1000,)
    dtn = as_numpy(dt)
    assert dtn.min() >= 0.0 and dtn.max() <= sdf._tdisrupt


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_sample_aAt_grad_vs_fd(sdf, backend_name):
    # d/d(mO), d/d(s2) of a quadratic loss on _sample_aAt's (Om, angle) at a FIXED
    # backend key (fixed u) h-converges to a central FD (backend eager at +/- h).
    # The linear inverse-CDF is only C0 (the icdf slope jumps at each cdf knot), so
    # the AD grad is exact ALMOST EVERYWHERE but the central FD is knot-straddling
    # limited: use a finer h-sweep (to land the FD inside a single knot interval)
    # and a 1e-3 tolerance -- still a genuine grad-vs-FD check, just not machine
    # precision like the smooth cubic. This is the intended cost of linear #1181.
    mO0, s20 = sdf._meandO, sdf._sortedSigOEig[2]
    xp = _xp_of(backend_name)

    def loss(mO, s2):
        s = _copy.copy(sdf)
        s._meandO = mO
        s._sortedSigOEig = [sdf._sortedSigOEig[0], sdf._sortedSigOEig[1], s2]
        Om, angle, dt = s._sample_aAt(1500, key=grandom.key(9, backend=backend_name))
        return xp.mean(Om**2) + xp.mean(angle**2)

    def fd(mO, s2):
        return float(as_numpy(loss(xp.asarray(mO), xp.asarray(s2))))

    if backend_name == "jax":
        g = jax.grad(loss, argnums=(0, 1))(jnp.asarray(mO0), jnp.asarray(s20))
        ad_mO, ad_s2 = float(g[0]), float(g[1])
    else:
        mO_t = torch.tensor(mO0, dtype=torch.float64, requires_grad=True)
        s2t = torch.tensor(s20, dtype=torch.float64, requires_grad=True)
        loss(mO_t, s2t).backward()
        ad_mO, ad_s2 = float(mO_t.grad), float(s2t.grad)
    assert numpy.isfinite(ad_mO) and numpy.isfinite(ad_s2)
    best_mO = min(
        abs(ad_mO - (fd(mO0 + h, s20) - fd(mO0 - h, s20)) / (2 * h))
        for h in (1e-6, 1e-7, 1e-8)
    )
    best_s2 = min(
        abs(ad_s2 - (fd(mO0, s20 + h) - fd(mO0, s20 - h)) / (2 * h))
        for h in (1e-10, 1e-11, 1e-12)
    )
    assert best_mO < 1e-3 * abs(ad_mO) + 1e-8, f"{backend_name} d/dmO {best_mO:.2e}"
    assert best_s2 < 1e-3 * abs(ad_s2) + 1e-8, f"{backend_name} d/ds2 {best_s2:.2e}"


def test_sample_aAt_jit(sdf):
    # _sample_aAt at a fixed n runs under jax.jit (static shapes, no rejection).
    if jax is None:  # pragma: no cover
        pytest.skip("jax not installed")

    def sample(mO, s2):
        s = _copy.copy(sdf)
        s._meandO = mO
        s._sortedSigOEig = [sdf._sortedSigOEig[0], sdf._sortedSigOEig[1], s2]
        Om, angle, dt = s._sample_aAt(400, key=grandom.key(2, backend="jax"))
        return jnp.mean(Om)

    mO, s2 = jnp.asarray(sdf._meandO), jnp.asarray(sdf._sortedSigOEig[2])
    numpy.testing.assert_allclose(
        float(jax.jit(sample)(mO, s2)), float(sample(mO, s2)), rtol=0, atol=1e-10
    )


def test_sample_t_numpy_byte_identical(sdf):
    # sample_t(key=None) is byte-identical to the historical numpy.random.uniform
    # draw times tdisrupt (the one part of the sampler that stays byte-identical).
    numpy.random.seed(77)
    got = sdf.sample_t(2000, key=None)
    numpy.random.seed(77)
    ref = numpy.random.uniform(size=2000) * sdf._tdisrupt
    numpy.testing.assert_array_equal(got, ref)


###############################################################################
# Phase E: _interpolate_stream_track / _interpolate_stream_track_aA -- the
# stream-track interpolation splines.
#
# numpy path byte-identical (scipy InterpolatedUnivariateSpline(k=3), the
# else-branch is the verbatim original -- verified by a git-stash A/B: the
# interpTrackX/Y/Z/vX/vY/vZ evaluations, _interpolatedObsTrackXY and
# _interpolatedObsTrack are bit-unchanged). Backend twins
# (_interpolate_stream_track_backend / _interpolate_stream_track_aA_backend),
# dispatched when the assembled track _ObsTrack is a backend array, build the six
# coordinate splines in-backend via Spline1D (cubic_spline_coeffs, bc='not-a-knot'
# == scipy IUS(k=3) to ~1e-13) and assemble the fine-grid track functionally, so
# the interpolated track (and the AA track) is backend-native and DIFFERENTIABLE
# w.r.t. the track (_ObsTrack) / the frequency-covariance scalars.
###############################################################################
def _mock_track_sdf(nC, nInterp, mk):
    # Minimal object exposing what _interpolate_stream_track reads: a backend
    # ObsTrack + a monotone theta grid. R (col 0) kept positive so rect<->cyl is
    # well-defined.
    from galpy.df.streamdf import streamdf as _cls

    rng = numpy.random.default_rng(11)
    dtheta = 1.3
    obs = rng.standard_normal((nC, 6)) * 0.15 + numpy.array(
        [1.1, 0.05, 1.0, 0.1, 0.02, 0.3]
    )

    class _M:
        pass

    m = _M()
    m._nTrackChunks = nC
    m._ObsTrack = mk(obs)
    m._thetasTrack = numpy.linspace(0.0, dtheta, nC)
    m._deltaAngleTrack = dtheta
    m.nInterpolatedTrackChunks = nInterp
    m._interpolate_stream_track = _cls._interpolate_stream_track.__get__(m)
    m._interpolate_stream_track_backend = (
        _cls._interpolate_stream_track_backend.__get__(m)
    )
    return m, obs


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_interpolate_stream_track_value_parity(backend_name):
    nC, nI = 8, 301
    m_np, _ = _mock_track_sdf(nC, nI, numpy.asarray)
    m_np._interpolate_stream_track()
    m_b, _ = _mock_track_sdf(nC, nI, lambda a: _arr(backend_name, a))
    m_b._interpolate_stream_track()
    assert is_backend_array(m_b._interpolatedObsTrackXY)
    assert is_backend_array(m_b._interpolatedObsTrack)
    q = numpy.linspace(-0.1, 1.4, 53)  # incl. out-of-range (ext=0 extrapolation)
    qb = _arr(backend_name, q)
    for n in ("X", "Y", "Z", "vX", "vY", "vZ"):
        numpy.testing.assert_allclose(
            as_numpy(getattr(m_b, "_interpTrack" + n)(qb)),
            getattr(m_np, "_interpTrack" + n)(q),
            rtol=1e-11,
            atol=1e-12,
            err_msg=f"interpTrack{n} ({backend_name})",
        )
    numpy.testing.assert_allclose(
        as_numpy(m_b._interpolatedObsTrackXY),
        m_np._interpolatedObsTrackXY,
        rtol=1e-11,
        atol=1e-12,
    )
    numpy.testing.assert_allclose(
        as_numpy(m_b._interpolatedObsTrack),
        m_np._interpolatedObsTrack,
        rtol=1e-11,
        atol=1e-12,
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_interpolate_stream_track_derivative_parity(backend_name):
    # Spline1D.derivative() on the backend spline == scipy IUS.derivative() on the
    # numpy path (used by streamdf.length(phys=True)).
    nC, nI = 8, 51
    m_np, _ = _mock_track_sdf(nC, nI, numpy.asarray)
    m_np._interpolate_stream_track()
    m_b, _ = _mock_track_sdf(nC, nI, lambda a: _arr(backend_name, a))
    m_b._interpolate_stream_track()
    q = numpy.linspace(0.0, 1.3, 37)
    qb = _arr(backend_name, q)
    numpy.testing.assert_allclose(
        as_numpy(m_b._interpTrackX.derivative()(qb)),
        m_np._interpTrackX.derivative()(q),
        rtol=1e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_interpolate_stream_track_grad_vs_fd(backend_name):
    # d(sum interpTrackX(q))/d(_ObsTrack[0,0]) AD h-converges to a central FD of
    # the numpy path (stringent, not finite-and-nonzero).
    nC, nI = 8, 101
    q = numpy.linspace(0.0, 1.3, 41)

    def loss_np(o):
        m, _ = _mock_track_sdf(nC, nI, numpy.asarray)
        m._ObsTrack = o
        m._interpolate_stream_track()
        return float(numpy.sum(m._interpTrackX(q)))

    _, obs = _mock_track_sdf(nC, nI, numpy.asarray)
    if backend_name == "jax":

        def loss(o):
            m, _ = _mock_track_sdf(nC, nI, jnp.asarray)
            m._ObsTrack = o
            m._interpolate_stream_track()
            return jnp.sum(m._interpTrackX(jnp.asarray(q)))

        ad = float(jax.grad(loss)(jnp.asarray(obs))[0, 0])
    else:
        obs_t = torch.tensor(obs, requires_grad=True)
        m, _ = _mock_track_sdf(nC, nI, lambda a: a)
        m._ObsTrack = obs_t
        m._interpolate_stream_track()
        torch.sum(m._interpTrackX(torch.tensor(q))).backward()
        ad = float(obs_t.grad[0, 0])
    best = float("inf")
    for h in (1e-4, 1e-5, 1e-6):
        op, om = obs.copy(), obs.copy()
        op[0, 0] += h
        om[0, 0] -= h
        best = min(best, abs(ad - (loss_np(op) - loss_np(om)) / (2 * h)))
    assert numpy.isfinite(ad) and abs(ad) > 0
    assert best < 1e-5 * abs(ad) + 1e-6, f"track grad {backend_name} {best:.2e}"


def _backendify_track(sdf, mk):
    # A shallow copy of a real (numpy) streamdf with the assembled track and the
    # AA scalars promoted to a backend array, and the cached interpolation
    # dropped, so _interpolate_stream_track[_aA] dispatch to their backend twins.
    s = _copy.copy(sdf)
    for a in (
        "_ObsTrack",
        "_progenitor_Omega",
        "_progenitor_angle",
        "_dsigomeanProgDirection",
        "_meandO",
        "_sortedSigOEig",
    ):
        setattr(s, a, mk(numpy.asarray(getattr(sdf, a))))
    for a in (
        "_interpolatedThetasTrack",
        "_interpolatedObsTrackXY",
        "_interpolatedObsTrack",
        "_interpolatedObsTrackAA",
    ):
        if hasattr(s, a):
            delattr(s, a)
    return s


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_interpolate_stream_track_real_sdf_parity(sdf, backend_name):
    # The real Bovy(2014) track promoted to the backend, rebuilt INSIDE a forced-
    # backend context (mirrors the --backend shard's namespace/coercion). Both the
    # physical track (_interpolatedObsTrackXY/_interpolatedObsTrack) and the AA
    # track (_interpolatedObsTrackAA) match the numpy setup to ~1e-11.
    from galpy import backend as _bk

    ref_XY = numpy.asarray(sdf._interpolatedObsTrackXY)
    ref_Track = numpy.asarray(sdf._interpolatedObsTrack)
    ref_AA = numpy.asarray(sdf._interpolatedObsTrackAA)
    mk = lambda a: _arr(backend_name, a)
    with _bk.use(backend_name, force=True):
        s = _backendify_track(sdf, mk)
        s._interpolate_stream_track()
        s._interpolate_stream_track_aA()
        assert is_backend_array(s._interpolatedObsTrackXY)
        assert is_backend_array(s._interpolatedObsTrack)
        assert is_backend_array(s._interpolatedObsTrackAA)
        got_XY = as_numpy(s._interpolatedObsTrackXY)
        got_Track = as_numpy(s._interpolatedObsTrack)
        got_AA = as_numpy(s._interpolatedObsTrackAA)
    numpy.testing.assert_allclose(got_XY, ref_XY, rtol=1e-11, atol=1e-12)
    numpy.testing.assert_allclose(got_Track, ref_Track, rtol=1e-11, atol=1e-12)
    numpy.testing.assert_allclose(got_AA, ref_AA, rtol=1e-11, atol=1e-12)


def _mock_aa_sdf(mk, meandO, nInterp=121):
    from galpy.df.streamdf import streamdf as _cls

    dsig = numpy.array([0.3, 0.8, 0.5])
    dsig = dsig / numpy.linalg.norm(dsig)

    class _M:
        pass

    m = _M()
    m._ObsTrack = mk(numpy.zeros((5, 6)))  # dispatch + namespace only
    m._interpolatedThetasTrack = numpy.linspace(0.0, 1.4, nInterp)
    m._meandO = meandO
    m._sortedSigOEig = mk(numpy.array([0.0, 0.0, 3.1e-4]))
    m._tdisrupt = 12.0
    m._sigMeanSign = 1.0
    m._progenitor_Omega = mk(numpy.array([0.31, 0.55, -0.42]))
    m._progenitor_angle = mk(numpy.array([1.1, 2.2, 0.7]))
    m._dsigomeanProgDirection = mk(dsig)
    m._interpolate_stream_track_aA_backend = (
        _cls._interpolate_stream_track_aA_backend.__get__(m)
    )
    m.meanOmega = _cls.meanOmega.__get__(m)
    return m


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_interpolate_stream_track_aA_grad_vs_fd(backend_name):
    # d(sum _interpolatedObsTrackAA)/d(_meandO) AD h-converges to a central FD of
    # the numpy build (the AA track is differentiable via meanOmega's dmOs).
    md0 = 0.021

    def loss_np(md):
        m = _mock_aa_sdf(numpy.asarray, float(md))
        m._interpolate_stream_track_aA_backend()
        return float(numpy.sum(m._interpolatedObsTrackAA))

    if backend_name == "jax":

        def loss(md):
            m = _mock_aa_sdf(jnp.asarray, md)
            m._interpolate_stream_track_aA_backend()
            return jnp.sum(m._interpolatedObsTrackAA)

        ad = float(jax.grad(loss)(jnp.asarray(md0)))
    else:
        mdt = torch.tensor(md0, requires_grad=True)
        m = _mock_aa_sdf(lambda a: torch.tensor(a), mdt)
        m._interpolate_stream_track_aA_backend()
        torch.sum(m._interpolatedObsTrackAA).backward()
        ad = float(mdt.grad)
    best = float("inf")
    for h in (1e-5, 1e-6, 1e-7):
        best = min(best, abs(ad - (loss_np(md0 + h) - loss_np(md0 - h)) / (2 * h)))
    assert numpy.isfinite(ad) and abs(ad) > 0
    assert best < 1e-4 * abs(ad) + 1e-6, f"aA grad {backend_name} {best:.2e}"


###############################################################################
# _approxaAInv -- the linear track inverse (frequency-angle -> R,vR,vT,z,vz,phi)
# that sample(returnaAdt=False) applies to every drawn (Omega, angle). The numpy
# body (dispatched away when the query points OR the assembled track are backend
# arrays) is BYTE-IDENTICAL -- verified by a git-stash A/B on a real numpy sdf,
# out-of-band, for both interp=True/False (array_equal, maxdiff 0.0).
#
# The backend twin (_approxaAInv_backend) vectorises the per-point loop. Every
# discrete selection -- the 9**3 wrap (argmin over the cross-product norm), the
# closest interp/non-interp track point, the two Jacobian indices (the numpy
# data-dependent branch becomes clamped indices + xp.where) -- is a stop-gradient
# integer argmin that GATHERs the continuous track/Jacobian rows it points at
# (reparameterised nearest-neighbour). The gradient flows through dOa (the
# offset), the gathered _interpolatedObsTrack/_allinvjacsTrack, and the smoothing
# weight, NOT through the index. Proven below: value parity, grad-vs-FD (the
# query offset AND the gather-gradient) and end-to-end differentiable sampling.
###############################################################################
def _approxaainv_query(sdf, n=16):
    # realistic frequency/angle query points from the numpy sampler (seeded)
    numpy.random.seed(202)
    Om, angle, _ = sdf._sample_aAt(n, key=None)
    return numpy.vstack([Om, angle])  # (6,n): Or,Op,Oz, ar,ap,az


def _np_inv(sdf, Q, interp):
    return numpy.asarray(
        sdf._approxaAInv(Q[0], Q[1], Q[2], Q[3], Q[4], Q[5], interp=interp)
    )


@pytest.mark.parametrize("interp", [True, False], ids=["interp", "noninterp"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_approxaAInv_value_parity(sdf, backend_name, interp):
    # backend _approxaAInv == the numpy path to ~1e-11 at the same query points,
    # with the query points built INSIDE the forced-backend context.
    from galpy import backend as _bk

    Q = _approxaainv_query(sdf)
    ref = _np_inv(sdf, Q, interp)
    with _bk.use(backend_name, force=True):
        Qb = [_arr(backend_name, Q[i]) for i in range(6)]
        out = sdf._approxaAInv(*Qb, interp=interp)
        assert is_backend_array(out)
        got = as_numpy(out)
    numpy.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_approxaAInv_grad_vs_fd_query(sdf, backend_name):
    # d(sum W*out)/d(query offset) AD h-converges to a central FD of the numpy
    # path (the gradient flows through dOa and the smoothing weight; the discrete
    # nearest-neighbour indices are stop-gradient).
    Q = _approxaainv_query(sdf)
    n = Q.shape[1]
    rng = numpy.random.RandomState(7)
    W, Dir = rng.randn(6, n), rng.randn(6, n)
    interp = True

    def loss_np(Qm):
        return float(numpy.sum(W * _np_inv(sdf, Qm, interp)))

    if backend_name == "jax":

        def loss(qf):
            Qm = qf.reshape(6, n)
            out = sdf._approxaAInv(*(Qm[i] for i in range(6)), interp=interp)
            return jnp.sum(jnp.asarray(W) * out)

        g = numpy.asarray(jax.grad(loss)(jnp.asarray(Q.ravel()))).reshape(6, n)
    else:
        qt = torch.tensor(Q, requires_grad=True)
        out = sdf._approxaAInv(*(qt[i] for i in range(6)), interp=interp)
        (torch.as_tensor(W) * out).sum().backward()
        g = qt.grad.cpu().numpy()
    ad = float(numpy.sum(g * Dir))
    best = min(
        abs(ad - (loss_np(Q + h * Dir) - loss_np(Q - h * Dir)) / (2 * h))
        for h in (1e-4, 1e-5, 1e-6)
    )
    assert numpy.isfinite(ad) and abs(ad) > 0
    assert best < 1e-5 * abs(ad) + 1e-6, f"{backend_name} query grad {best:.2e}"


@pytest.mark.parametrize(
    "attr,idx",
    [("_allinvjacsTrack", "jac"), ("_interpolatedObsTrack", "closest")],
)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_approxaAInv_grad_vs_fd_table(sdf, backend_name, attr, idx):
    # the gather-gradient: d(sum W*out)/d(a gathered track/Jacobian entry) AD
    # h-converges to a central FD of the numpy path (grad flows through the
    # nearest-neighbour gather into the continuous table row).
    Q = _approxaainv_query(sdf)
    n = Q.shape[1]
    W = numpy.random.RandomState(3).randn(6, n)
    interp = True
    # an index actually gathered by query point 0
    ci = sdf._find_closest_trackpointaA(*[Q[i][0] for i in range(6)], interp=True)
    ji = sdf._find_closest_trackpointaA(*[Q[i][0] for i in range(6)], interp=False)
    entry = (int(ji), 2, 3) if idx == "jac" else (int(ci), 1)
    base = numpy.asarray(getattr(sdf, attr))

    def loss_np(delta):
        s = _copy.copy(sdf)
        T = base.copy()
        T[entry] += delta
        setattr(s, attr, T)
        return float(numpy.sum(W * _np_inv(s, Q, interp)))

    Qb = [_arr(backend_name, Q[i]) for i in range(6)]
    if backend_name == "jax":

        def loss(Tflat):
            s = _copy.copy(sdf)
            setattr(s, attr, Tflat.reshape(base.shape))
            out = s._approxaAInv_backend(*Qb, interp=interp)
            return jnp.sum(jnp.asarray(W) * out)

        ad = float(
            numpy.asarray(jax.grad(loss)(jnp.asarray(base.ravel()))).reshape(
                base.shape
            )[entry]
        )
    else:
        T = torch.tensor(base, requires_grad=True)
        s = _copy.copy(sdf)
        setattr(s, attr, T)
        out = s._approxaAInv_backend(*Qb, interp=interp)
        (torch.as_tensor(W) * out).sum().backward()
        ad = float(T.grad.cpu().numpy()[entry])
    best = min(
        abs(ad - (loss_np(h) - loss_np(-h)) / (2 * h)) for h in (1e-4, 1e-5, 1e-6)
    )
    assert numpy.isfinite(ad) and abs(ad) > 0
    assert best < 1e-5 * abs(ad) + 1e-6, f"{backend_name} {attr} grad {best:.2e}"


@pytest.mark.parametrize("interp", [True, False], ids=["interp", "noninterp"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_approxaAInv_sample_forced_backend(sdf, backend_name, interp):
    # sample(returnaAdt=False) composes _sample_aAt -> _approxaAInv_backend under a
    # forced backend: a backend array of shape (6,n) that matches the numpy path
    # fed the same (backend-key) draws.
    from galpy import backend as _bk

    n = 150
    k = grandom.key(3, backend=backend_name)
    Om, angle, _ = sdf._sample_aAt(n, key=k)
    ref = numpy.asarray(
        sdf._approxaAInv(
            *(as_numpy(Om[i]) for i in range(3)),
            *(as_numpy(angle[i]) for i in range(3)),
            interp=interp,
        )
    )
    with _bk.use(backend_name, force=True):
        RvR = sdf.sample(n, returnaAdt=False, interp=interp, key=k)
    assert is_backend_array(RvR) and tuple(RvR.shape) == (6, n)
    numpy.testing.assert_allclose(as_numpy(RvR), ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_approxaAInv_sample_grad_vs_fd(sdf, backend_name):
    # end-to-end: d(sum z^2)/d(progenitor angle) through the WHOLE sample path.
    # _progenitor_angle feeds both the angle draw (_sample_aAt) and the wrap
    # disambiguation (_approxaAInv_backend); a fixed backend key gives common
    # random numbers so the central FD is valid.
    from galpy import backend as _bk

    n, comp, interp = 150, 0, True
    base = numpy.asarray(sdf._progenitor_angle)
    key = grandom.key(8, backend=backend_name)
    xp = _xp_of(backend_name)

    def loss(paval, differentiable=False):
        s = _copy.copy(sdf)
        if differentiable and backend_name == "jax":
            s._progenitor_angle = jnp.asarray(base).at[comp].set(paval)
        elif differentiable:
            pa = torch.tensor(base).clone()
            pa[comp] = paval
            s._progenitor_angle = pa
        else:
            pa = base.copy()
            pa[comp] = float(as_numpy(paval))
            s._progenitor_angle = _arr(backend_name, pa)
        with _bk.use(backend_name, force=True):
            return xp.sum(s.sample(n, returnaAdt=False, interp=interp, key=key)[3] ** 2)

    if backend_name == "jax":
        ad = float(jax.grad(lambda p: loss(p, True))(jnp.asarray(base[comp])))
    else:
        pv = torch.tensor(base[comp], requires_grad=True)
        loss(pv, True).backward()
        ad = float(pv.grad)
    best = min(
        abs(ad - float(as_numpy(loss(base[comp] + h) - loss(base[comp] - h))) / (2 * h))
        for h in (1e-4, 1e-5, 1e-6)
    )
    assert numpy.isfinite(ad) and abs(ad) > 0
    assert best < 1e-4 * abs(ad) + 1e-6, f"{backend_name} sample grad {best:.2e}"


###############################################################################
# _approxaA -- the FORWARD linear track map ((R,vR,vT,z,vz,phi) -> (O,a)) that
# streamgapdf's _determine_deltaOmegaTheta_kick applies to every kicked point (a
# Phase-2a prerequisite of the streamgapdf gap-track work). The numpy body
# (dispatched away when the query points OR the assembled track are backend
# arrays) is BYTE-IDENTICAL -- verified by a git-stash A/B on a real numpy sdf,
# out-of-band, for interp=True/False AND the cindx=range identity path
# (array_equal, maxdiff 0.0).
#
# The backend twin (_approxaA_backend) vectorises the per-point loop. Every
# discrete selection -- the closest interp/non-interp track point and the two
# Jacobian indices (numpy's data-dependent branch -> clamped indices + xp.where)
# -- is a stop-gradient integer argmin over the Cartesian (X,Y,Z) distance that
# GATHERs the continuous track/Jacobian rows it points at (reparameterised
# nearest-neighbour). The gradient flows through dxv (the offset), the gathered
# _interpolatedObsTrack/_alljacsTrack/_interpolatedObsTrackAA rows and the
# smoothing weight, NOT the index. Proven below: value parity (incl. the
# cindx identity path), grad-vs-FD for the query offset AND the gather-gradient.
###############################################################################
def _approxaa_query(sdf, n=16):
    # realistic config-space query points: interpolated-track config points
    # perturbed off the track (near-but-not-ON a chunk -> smooth smoothing weight)
    numpy.random.seed(321)
    npts = sdf._interpolatedObsTrack.shape[0]
    sel = numpy.linspace(0, npts - 1, n).astype(int)
    base = numpy.asarray(sdf._interpolatedObsTrack)[sel]
    return (base + 0.01 * numpy.random.randn(n, 6)).T  # (6,n): R,vR,vT,z,vz,phi


def _np_fwd(sdf, Q, interp):
    return numpy.asarray(
        sdf._approxaA(Q[0], Q[1], Q[2], Q[3], Q[4], Q[5], interp=interp)
    )


@pytest.mark.parametrize("interp", [True, False], ids=["interp", "noninterp"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_approxaA_value_parity(sdf, backend_name, interp):
    # backend _approxaA == the numpy path to ~1e-11 at the same query points,
    # with the query points built INSIDE the forced-backend context.
    from galpy import backend as _bk

    Q = _approxaa_query(sdf)
    ref = _np_fwd(sdf, Q, interp)
    with _bk.use(backend_name, force=True):
        Qb = [_arr(backend_name, Q[i]) for i in range(6)]
        out = sdf._approxaA(*Qb, interp=interp)
        assert is_backend_array(out)
        got = as_numpy(out)
    numpy.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_approxaA_grad_at_a_track_point(sdf, backend_name):
    # A query landing EXACTLY on a chunk track point makes the minimum squared
    # distance identically 0. sqrt is finite there, but d(sqrt)/dx = 1/(2 sqrt x)
    # is INFINITE, and the smoothing weight sq/(sq+sq2) then compounds it into
    # 0/0 -- so reverse mode returned nan for a gradient that is perfectly well
    # defined (it is just the limit of the off-track one).
    #
    # This is not a corner case: streamgapdf's kick calls _approxaA with
    # cindx=range(N), i.e. the track points THEMSELVES, so it hit this on every
    # call and every d/d(potential parameter) downstream of the kick came back
    # nan. _approxaa_query above deliberately perturbs OFF the track ("near-but-
    # not-ON a chunk"), which is why the existing gradient tests never saw it.
    from galpy import backend as _bk

    onpt = numpy.asarray(sdf._ObsTrack)[2]  # exactly a chunk track point
    off = onpt + 1e-4  # same query, nudged off the track

    def grad_of(p0):
        with _bk.use(backend_name, force=True):
            if backend_name == "jax":
                return numpy.asarray(
                    jax.grad(
                        lambda p: jnp.sum(
                            jnp.asarray(
                                sdf._approxaA(
                                    p[0], p[1], p[2], p[3], p[4], p[5], interp=True
                                )
                            )
                            ** 2.0
                        )
                    )(jnp.asarray(p0))
                )
            t = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
            out = sdf._approxaA(*(t[i] for i in range(6)), interp=True)
            (out**2.0).sum().backward()
            return as_numpy(t.grad)

    g_on, g_off = grad_of(onpt), grad_of(off)
    assert numpy.all(numpy.isfinite(g_on)), "gradient ON a track point must be finite"
    # and it must be the CONTINUOUS limit of the off-track gradient, not merely
    # finite -- a guard that silently returned zero would pass the check above
    numpy.testing.assert_allclose(g_on, g_off, rtol=2e-3, atol=1e-8)


@pytest.mark.parametrize("interp", [True, False], ids=["interp", "noninterp"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_approxaA_cindx_identity_parity(sdf, backend_name, interp):
    # the cindx path streamgapdf._determine_deltaOmegaTheta_kick uses: query the
    # track points themselves with cindx=range(N) (identity closest-point map).
    from galpy import backend as _bk

    track = sdf._interpolatedObsTrack if interp else sdf._ObsTrack
    Q = numpy.asarray(track).T  # (6,N)
    cindx = range(Q.shape[1])
    ref = numpy.asarray(
        sdf._approxaA(*(Q[i] for i in range(6)), interp=interp, cindx=cindx)
    )
    with _bk.use(backend_name, force=True):
        Qb = [_arr(backend_name, Q[i]) for i in range(6)]
        out = sdf._approxaA(*Qb, interp=interp, cindx=cindx)
        assert is_backend_array(out)
        got = as_numpy(out)
    numpy.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_approxaA_grad_vs_fd_query(sdf, backend_name):
    # d(sum W*out)/d(query point) AD h-converges to a central FD of the numpy path
    # (grad flows through dxv and the smoothing weight; the discrete
    # nearest-neighbour indices are stop-gradient).
    Q = _approxaa_query(sdf)
    n = Q.shape[1]
    rng = numpy.random.RandomState(7)
    W, Dir = rng.randn(6, n), rng.randn(6, n)
    interp = True

    def loss_np(Qm):
        return float(numpy.sum(W * _np_fwd(sdf, Qm, interp)))

    if backend_name == "jax":

        def loss(qf):
            Qm = qf.reshape(6, n)
            out = sdf._approxaA(*(Qm[i] for i in range(6)), interp=interp)
            return jnp.sum(jnp.asarray(W) * out)

        g = numpy.asarray(jax.grad(loss)(jnp.asarray(Q.ravel()))).reshape(6, n)
    else:
        qt = torch.tensor(Q, requires_grad=True)
        out = sdf._approxaA(*(qt[i] for i in range(6)), interp=interp)
        (torch.as_tensor(W) * out).sum().backward()
        g = qt.grad.cpu().numpy()
    ad = float(numpy.sum(g * Dir))
    best = min(
        abs(ad - (loss_np(Q + h * Dir) - loss_np(Q - h * Dir)) / (2 * h))
        for h in (1e-4, 1e-5, 1e-6)
    )
    assert numpy.isfinite(ad) and abs(ad) > 0
    assert best < 1e-5 * abs(ad) + 1e-6, f"{backend_name} query grad {best:.2e}"


@pytest.mark.parametrize(
    "attr,idx",
    [
        ("_alljacsTrack", "jac"),
        ("_interpolatedObsTrack", "closest"),
        ("_interpolatedObsTrackAA", "aa"),
    ],
)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_approxaA_grad_vs_fd_table(sdf, backend_name, attr, idx):
    # the gather-gradient: d(sum W*out)/d(a gathered track/Jacobian entry) AD
    # h-converges to a central FD of the numpy path (grad flows through the
    # Cartesian nearest-neighbour gather into the continuous table row).
    Q = _approxaa_query(sdf)
    n = Q.shape[1]
    W = numpy.random.RandomState(3).randn(6, n)
    interp = True
    # indices actually gathered by query point 0 (Cartesian nearest-neighbour)
    X0 = Q[0][0] * numpy.cos(Q[5][0])
    Y0 = Q[0][0] * numpy.sin(Q[5][0])
    Z0 = Q[3][0]
    ci = sdf._find_closest_trackpoint(
        X0, Y0, Z0, Q[3][0], Q[4][0], Q[5][0], interp=True, xy=True, usev=False
    )
    ji = sdf._find_closest_trackpoint(
        Q[0][0], Q[1][0], Q[2][0], Q[3][0], Q[4][0], Q[5][0], interp=False, xy=False
    )
    entry = (int(ji), 2, 3) if idx == "jac" else (int(ci), 1)
    base = numpy.asarray(getattr(sdf, attr))

    def loss_np(delta):
        s = _copy.copy(sdf)
        T = base.copy()
        T[entry] += delta
        setattr(s, attr, T)
        return float(numpy.sum(W * _np_fwd(s, Q, interp)))

    Qb = [_arr(backend_name, Q[i]) for i in range(6)]
    if backend_name == "jax":

        def loss(Tflat):
            s = _copy.copy(sdf)
            setattr(s, attr, Tflat.reshape(base.shape))
            out = s._approxaA_backend(*Qb, interp=interp)
            return jnp.sum(jnp.asarray(W) * out)

        ad = float(
            numpy.asarray(jax.grad(loss)(jnp.asarray(base.ravel()))).reshape(
                base.shape
            )[entry]
        )
    else:
        T = torch.tensor(base, requires_grad=True)
        s = _copy.copy(sdf)
        setattr(s, attr, T)
        out = s._approxaA_backend(*Qb, interp=interp)
        (torch.as_tensor(W) * out).sum().backward()
        ad = float(T.grad.cpu().numpy()[entry])
    best = min(
        abs(ad - (loss_np(h) - loss_np(-h)) / (2 * h)) for h in (1e-4, 1e-5, 1e-6)
    )
    assert numpy.isfinite(ad) and abs(ad) > 0
    assert best < 1e-5 * abs(ad) + 1e-6, f"{backend_name} {attr} grad {best:.2e}"


# --- callMarg / __call__ marginalized-PDF reduction on a backend --------------
# streamdf.callMarg feeds __call__ phase-space coords from the migrated
# coords.rect_to_cyl transforms; under a FORCED backend those become tensors, so
# __call__'s numpy.sum(...,axis=0) reduction (torch takes dim=, not axis=) raised
# "sum() got an unexpected keyword argument 'axis'" -- the crash behind
# test_streamdf.py::test_bovy14_callMargXZ. The dual-path migration (_call_backend,
# prepData4Call's xp.where wrap, the callMarg _bspecial.logsumexp reduction) runs
# the WHOLE marginalized PDF on the data's namespace and RETURNS a backend array
# (scipy.logsumexp would silently np.asarray it back to numpy). numpy is
# byte-identical (the else-branches are the verbatim original). Forced backend is
# required because callMarg builds its integration coords internally from the
# numpy gaussApprox/meshgrid, so only a forced context makes rect_to_cyl tensorise.
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_callMarg_reduction_backend_parity_and_type(sdf, backend_name):
    from galpy import backend

    meanp, _ = sdf.gaussApprox([None, None, 2.0 / 8.0, None, None, None])
    xy = [float(meanp[0]), None, 2.0 / 8.0, None, None, None]  # p(X|Z) at the peak
    ref = float(sdf.callMarg(xy))  # numpy path
    ref2 = float(sdf.callMarg(xy, ngl=6, nsigma=3.1))
    with backend.use(backend_name, force=True):
        got = sdf.callMarg(xy)
        got2 = sdf.callMarg(xy, ngl=6, nsigma=3.1)
        # the marginalization must stay on the backend, not silently exit to numpy
        assert is_backend_array(got), (
            f"{backend_name}: callMarg must return a backend array, got {type(got)}"
        )
        assert is_backend_array(got2)
    numpy.testing.assert_allclose(
        float(as_numpy(got)),
        ref,
        rtol=1e-10,
        atol=0.0,
        err_msg=f"callMarg {backend_name}",
    )
    numpy.testing.assert_allclose(
        float(as_numpy(got2)),
        ref2,
        rtol=1e-10,
        atol=0.0,
        err_msg=f"callMarg ngl6/nsigma3.1 {backend_name}",
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_call_backend_value_and_grad(sdf, backend_name):
    # __call__ (the migrated reduction kernel) at a well-within-stream track point:
    # value parity + d(logDF)/d(R) h-converges to a central FD of the numpy path.
    # For jax the kernel is additionally jax.jit'd -- it must TRACE the migrated
    # path (no ConcretizationError / no in-place-assignment error).
    tp = numpy.asarray(
        sdf._interpolatedObsTrack[500]
    )  # (R,vR,vT,z,vz,phi) on the track
    R, vR, vT, z, vz, phi = (numpy.array([v]) for v in tp)
    ref = float(sdf(R, vR, vT, z, vz, phi, log=True)[0])
    assert numpy.isfinite(ref)
    rest = [_arr(backend_name, a) for a in (vR, vT, z, vz, phi)]
    if backend_name == "jax":

        def kernel(Rv):
            return sdf(Rv, *rest, log=True)[0]

        got = float(jax.jit(kernel)(_arr(backend_name, R)))
        # grad matches the (1,) input shape -> index the single element
        ad = float(jax.jit(jax.grad(kernel))(_arr(backend_name, R))[0])
    else:
        Rt = torch.tensor(R, dtype=torch.float64, requires_grad=True)
        out = sdf(Rt, *rest, log=True)[0]
        got = float(out.detach())
        out.backward()
        ad = float(Rt.grad[0])
    numpy.testing.assert_allclose(got, ref, rtol=1e-9, atol=0.0)
    h = 1e-6
    fd = (
        float(sdf(R + h, vR, vT, z, vz, phi, log=True)[0])
        - float(sdf(R - h, vR, vT, z, vz, phi, log=True)[0])
    ) / (2 * h)
    assert numpy.isfinite(ad) and abs(ad - fd) < 1e-5 * abs(fd) + 1e-6, (
        f"{backend_name} __call__ grad {ad} vs FD {fd}"
    )


# --- Phase C.3: the progenitor/offset setup itself runs on the backend --------
# `self._progenitor = progenitor()` keeps a backend IC, so calcaAJac takes its
# exact-AD path and the whole offset setup (sigomatrix, its eigendecomposition,
# the Cholesky inverse, the mean-offset direction) stays on the backend instead
# of being laundered through numpy.
_C3_SETUP_ATTRS = (
    "_dOdJp",
    "_dOdJpInv",
    "_sigomatrix",
    "_sigomean",
    "_dsigomeanProg",
    "_dsigomeanProgDirection",
    "_meandO",
    "_sigomatrixinv",
)


def _c3_sdf(ic):
    from galpy.df import streamdf

    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    return streamdf(
        0.365 / 220.0,
        progenitor=Orbit(ic),
        pot=lp,
        aA=actionAngleIsochroneApprox(pot=lp, b=0.8),
        leading=True,
        nTrackChunks=5,
        tdisrupt=4.5 / conversion.time_in_Gyr(220.0, 8.0),
    )


@pytest.fixture(scope="module")
def _c3_pair():
    """(numpy sdf, jax sdf) built from the same IC. Assembling a track is slow."""
    import galpy.backend as gb

    ref = _c3_sdf(numpy.array(_STREAM_IC))
    with gb.use("jax", force=True):
        bk = _c3_sdf(jnp.asarray(_STREAM_IC))
    return ref, bk


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
@pytest.mark.parametrize("attr", _C3_SETUP_ATTRS)
def test_c3_setup_stays_on_backend(_c3_pair, attr):
    _, bk = _c3_pair
    assert is_backend_array(getattr(bk, attr)), f"{attr} was laundered to numpy"


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
def test_c3_eig_and_track_stay_on_backend(_c3_pair):
    _, bk = _c3_pair
    assert is_backend_array(bk._sigomatrixEig[0])
    assert is_backend_array(bk._sigomatrixEig[1])
    assert is_backend_array(bk._allinvjacsTrack)


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
def test_c3_progenitor_acfs_match_numpy_to_roundoff(_c3_pair):
    # these do NOT go through calcaAJac, so they carry no finite-difference
    # error and must agree with numpy essentially exactly
    ref, bk = _c3_pair
    for attr in ("_progenitor_Omega", "_progenitor_angle"):
        numpy.testing.assert_allclose(
            as_numpy(getattr(bk, attr)), getattr(ref, attr), rtol=1e-11, atol=1e-13
        )
    # an eigenvector's sign is arbitrary (GPU and CPU eigh differ) and
    # _sigMeanSign compensates: the signed projection must agree
    numpy.testing.assert_allclose(
        float(as_numpy(bk._progenitor_Omega_along_dOmega)),
        ref._progenitor_Omega_along_dOmega,
        rtol=1e-6,
    )


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
@pytest.mark.parametrize(
    "attr,rtol",
    [
        # numpy finite-differences dO/dJ with dxv=1e-8; the backend is exact AD.
        # An FD step study (1e-5..1e-9) puts the FD error MINIMUM at h=1e-7 and
        # shows numpy's default step sitting past it, so these gaps are numpy's
        # truncation+roundoff, not backend error -- the backend is the accurate
        # one. Bars are ~5x the measured gap, tight enough that a real breakage
        # (orders of magnitude) cannot hide.
        ("_dOdJp", 1e-5),  # measured 1.7e-6
        ("_sigomatrix", 5e-6),  # measured 7.9e-7
        ("_sigomean", 1e-7),  # measured 3.3e-9
        ("_dsigomeanProgDirection", 5e-7),  # measured 7.8e-8
        ("_dOdJpInv", 2e-5),  # measured 4.0e-6 (inverse amplifies)
        ("_sigomatrixinv", 5e-5),  # measured 7.6e-6 (near-singular inverse)
    ],
)
def test_c3_setup_matches_numpy_within_the_fd_gap(_c3_pair, attr, rtol):
    ref, bk = _c3_pair
    got, want = (
        numpy.asarray(as_numpy(getattr(bk, attr))),
        numpy.asarray(getattr(ref, attr)),
    )
    if attr == "_dsigomeanProgDirection":  # an eigenvector: sign is arbitrary
        got = got * float(as_numpy(bk._sigMeanSign))
        want = want * ref._sigMeanSign
    assert got.shape == want.shape
    scale = numpy.max(numpy.abs(want))
    assert numpy.max(numpy.abs(got - want)) < rtol * scale, (
        f"{attr}: rel {numpy.max(numpy.abs(got - want)) / scale:.3e} > {rtol:g}"
    )


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
def test_c3_lb_track_stays_on_backend(_c3_pair):
    # galpy.util.coords is already backend-aware, so the (l,b) track only left
    # the backend because it was assembled with numpy.empty_like + per-column
    # item assignment (which is also not traceable).
    ref, bk = _c3_pair
    for attr in ("_ObsTrackLB", "_interpolatedObsTrackLB"):
        got = getattr(bk, attr)
        assert is_backend_array(got), f"{attr} was laundered to numpy"
        want = getattr(ref, attr)
        got = as_numpy(got)
        assert got.shape == want.shape
        # These inherit the track's FD-vs-AD gap. Compare each column against
        # ITS OWN scale: b and vlos pass through zero, so an elementwise rtol
        # explodes on the small values while the absolute gap stays ~3e-5 (in
        # degrees / km|s). Measured worst column here is ~4e-7 of scale.
        for col in range(want.shape[1]):
            scale = numpy.max(numpy.abs(want[:, col]))
            gap = numpy.max(numpy.abs(got[:, col] - want[:, col]))
            assert gap < 1e-5 * scale, (
                f"{attr} col {col}: {gap:.3e} vs scale {scale:.3e}"
            )


# --- _sig_mean_sign: the tail-direction sign ---------------------------------
# It is a SIGN (structural, no gradient), so it is a plain float whenever the
# value is concrete -- streamgapdf multiplies numpy kick arrays by it IN PLACE,
# which an immutable backend scalar breaks. Under a trace it must stay an
# xp.where so __init__ remains traceable.
@pytest.mark.parametrize(
    "leading,omega_along,want",
    [
        (True, -0.5, -1.0),  # leading, pointing backwards -> flip
        (True, 0.5, 1.0),
        (False, 0.5, -1.0),  # trailing, pointing forwards -> flip
        (False, -0.5, 1.0),
    ],
)
def test_sig_mean_sign_numpy(leading, omega_along, want):
    got = _sig_mean_sign(leading, omega_along)
    assert isinstance(got, float)
    assert got == want


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
@pytest.mark.parametrize(
    "leading,omega_along,want", [(True, -0.5, -1.0), (False, 0.5, -1.0)]
)
def test_sig_mean_sign_concrete_backend_is_a_float(leading, omega_along, want):
    # a CONCRETE backend scalar still yields a plain float
    got = _sig_mean_sign(leading, jnp.asarray(omega_along))
    assert isinstance(got, float)
    assert got == want


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
@pytest.mark.parametrize(
    "leading,omega_along,want",
    [(True, -0.5, -1.0), (True, 0.5, 1.0), (False, 0.5, -1.0)],
)
def test_sig_mean_sign_traced_uses_where(leading, omega_along, want):
    # TRACED: no concrete bool available, so the xp.where branch must run
    import jax

    def f(o):
        return _sig_mean_sign(leading, o) * jnp.ones(())

    out = jax.jit(f)(jnp.asarray(omega_along))
    assert is_backend_array(out)
    assert float(out) == want


@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_traced_angle_grids_keep_their_endpoint_gradient():
    # _trackts and _thetasTrack span an extent that depends on the potential
    # (dt = deltaAngleTrack / Omega_along_dOmega), so with a backend potential
    # the extent is a backend array and the grids must be built as
    # extent * linspace(0, 1) rather than linspace(0, extent): torch's linspace
    # does not carry a gradient through its endpoints, so the direct form
    # silently drops d(grid)/d(theta). The two forms must agree in VALUE, and
    # only the first one differentiates.
    n = 9
    ref = numpy.linspace(0.0, 2.7, n)
    built = jnp.asarray(2.7) * jnp.linspace(0.0, 1.0, n)
    assert numpy.max(numpy.abs(as_numpy(built) - ref)) < 1e-14, (
        "the endpoint-preserving form must not change the grid values"
    )
    if "torch" in BACKENDS:
        e = torch.as_tensor(2.7, dtype=torch.float64).requires_grad_(True)
        tbuilt = e * torch.linspace(0.0, 1.0, n, dtype=torch.float64)
        assert numpy.max(numpy.abs(as_numpy(tbuilt.detach()) - ref)) < 1e-14
        tbuilt.sum().backward()
        assert e.grad is not None and float(e.grad) > 0.0, (
            "torch must carry a gradient through the grid extent"
        )

    def grid_sum(e):
        return jnp.sum(e * jnp.linspace(0.0, 1.0, n))

    g = float(jax.grad(grid_sum)(2.7))
    assert abs(g - float(jnp.sum(jnp.linspace(0.0, 1.0, n)))) < 1e-12, (
        "d(grid)/d(extent) must be sum(linspace(0,1))"
    )


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_backend_streamdf_builds_its_angle_grids_on_the_backend():
    # A backend potential must leave the track/angle grids as backend arrays --
    # they used to be frozen through numpy.linspace(0, float(extent)), which
    # throws outright once the extent is traced.
    from galpy.backend import is_backend_array

    sdf = _build_numpy_sdf(0.9, 3, 8.0)
    aA = actionAngleIsochroneApprox(
        pot=sdf._pot, b=0.8, tintJ=sdf._aA._tintJ, integrate_method="diffrax"
    )
    progb = Orbit(jnp.asarray(numpy.asarray(sdf._progenitor.vxvv[0], dtype=float)))
    progb.turn_physical_off()
    sdf._aA = aA
    sdf._progenitor = progb
    sdf._determine_stream_track(sdf._nTrackChunks)
    assert is_backend_array(sdf._thetasTrack), (
        "the angle grid must stay on the backend so its knots can be traced"
    )
    assert (
        numpy.max(
            numpy.abs(
                as_numpy(sdf._thetasTrack)
                - numpy.linspace(
                    0.0, float(as_numpy(sdf._deltaAngleTrack)), sdf._nTrackChunks
                )
            )
        )
        < 1e-13
    ), "the backend angle grid must match the numpy one"


def test_span_grid_and_ns_sqrt_concrete_are_plain_numpy():
    # The concrete arms must stay numpy: these feed the numpy track path, and a
    # backend array there dies in _determine_stream_track_single.
    from galpy.df.streamdf import _ns_sqrt, _span_grid

    g = _span_grid(2.7, 9)
    assert isinstance(g, numpy.ndarray), "a concrete extent must give a numpy grid"
    assert numpy.array_equal(g, numpy.linspace(0.0, 2.7, 9)), (
        "the concrete grid must be byte-identical to the linspace it replaced"
    )
    r = _ns_sqrt(numpy.float64(4.0))
    assert isinstance(r, numpy.floating) and float(r) == 2.0


@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_span_grid_and_ns_sqrt_carry_a_traced_gradient():
    # Under a trace both helpers must switch to the namespace form -- numpy.sqrt
    # of a tracer raises, and linspace(0, traced) drops the endpoint gradient --
    # while returning the same values.
    from galpy.df.streamdf import _ns_sqrt, _span_grid

    n = 9
    traced = jax.jit(lambda e: _span_grid(e, n))(jnp.asarray(2.7))
    assert (
        numpy.max(numpy.abs(as_numpy(traced) - numpy.linspace(0.0, 2.7, n))) < 1e-15
    ), "the traced grid must reproduce the concrete one"

    def f(e):
        return jnp.sum(_span_grid(e, n)) + _ns_sqrt(e)

    ad = float(jax.grad(f)(2.7))
    h = 1e-6
    fd = (float(f(2.7 + h)) - float(f(2.7 - h))) / (2.0 * h)
    assert abs(ad - fd) / abs(fd) < 1e-8, (
        f"d/d(extent) through the grid+sqrt is wrong (AD {ad}, FD {fd})"
    )


@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_nTrackIterations_refuses_to_be_chosen_under_a_trace():
    # nTrackIterations is a structural integer read off the misalignment. Under a
    # trace there is no concrete value to choose from, and silently picking one
    # would make a traced construction differ from the eager one without saying
    # so -- so it must ask to be passed explicitly instead.
    from galpy.df.streamdf import streamdf as _streamdf

    class _Mock:
        def misalignment(self, quantity=False):
            return self._mis

    m = _Mock()
    seen = {}

    def probe(x):
        m._mis = x
        try:
            _streamdf._determine_nTrackIterations(m, None)
        except ValueError as e:
            seen["msg"] = str(e)
        return x * 1.0

    jax.grad(probe)(0.5)
    assert "nTrackIterations" in seen.get("msg", ""), (
        "a traced misalignment must raise, not silently pick a value"
    )


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_backend_track_handles_dt_negative_trailing():
    # dt<0 is the reversed setup: the numpy body integrates the auxiliary orbit
    # with flipped velocities over |2 dt| and flips the trajectory back. The
    # backend track used to refuse it outright. _trackts is built with the
    # SIGNED dt BEFORE the dispatch, so the flip alone reverses the orbit twice
    # and the track comes out ~80% wrong -- hence the override, and hence a
    # value check rather than "it runs".
    from galpy.actionAngle import actionAngleIsochroneApprox
    from galpy.df import streamdf as _streamdf
    from galpy.orbit import Orbit
    from galpy.potential import LogarithmicHaloPotential

    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    ic = _STREAM_IC

    def build(backend):
        kw = dict(integrate_method="diffrax") if backend else {}
        aA = actionAngleIsochroneApprox(pot=lp, b=0.8, tintJ=20.0, **kw)
        prog = Orbit(jnp.asarray(ic)) if backend else Orbit(numpy.array(ic))
        return _streamdf(
            0.365 / 220.0,
            progenitor=prog,
            pot=lp,
            aA=aA,
            leading=False,  # the dt<0 arm
            nTrackChunks=5,
            nTrackIterations=0,
            tdisrupt=_tdisrupt(),
            nospreadsetup=True,
            useInterp=False,
            interpTrack=False,
        )

    with use("numpy", force=True):
        ref = numpy.asarray(build(False)._ObsTrack, dtype=float)
    with use("jax", force=True):
        got = as_numpy(build(True)._ObsTrack)
    rel = numpy.max(numpy.abs(numpy.asarray(got, dtype=float) - ref)) / numpy.max(
        numpy.abs(ref)
    )
    assert rel < 1e-5, f"trailing backend track vs numpy {rel:.3e}"


def test_determine_stream_spread_backend_pipeline_float32_default(
    torch_default_float32,
):
    # The same parity under torch's default float32: an `arange * 1.0` diagonal
    # was float32 there and the float64 eigenvector matmul raised
    if "torch" not in BACKENDS:
        pytest.skip("torch not installed")
    test_determine_stream_spread_backend_pipeline("torch")


def test_approxaAInv_float32_query_points(sdf, torch_default_float32):
    # float32 query points (torch's default) meet float64 track tables: computed
    # in float64 and returned in float32 -- exactly the float64 points' result
    # (same float32-rounded values), cast. Previously a dtype error
    if "torch" not in BACKENDS:
        pytest.skip("torch not installed")
    from galpy import backend as _bk

    pts = numpy.asarray(sdf._ObsTrackAA)[1:4] * (1.0 + 1e-3)  # (3, 6) near track
    pts32 = pts.astype(numpy.float32)
    with _bk.use("torch", force=True):
        got = sdf._approxaAInv(*(torch.tensor(c) for c in pts32.T))
        ref = sdf._approxaAInv(*(torch.tensor(c, dtype=torch.float64) for c in pts32.T))
    assert got.dtype == torch.float32
    numpy.testing.assert_array_equal(as_numpy(got), as_numpy(ref.to(torch.float32)))


# --- eager torch autograd through the construction helpers -------------------
# An eager torch tensor carrying a graph is not "under a trace", but it cannot go
# through numpy either: numpy refuses it (Can't call numpy() on Tensor that
# requires grad), or -- worse -- a float() silently detaches it. These helpers
# must keep such tensors on torch, as they do tracers (a torch progenitor's
# construction hit every one of them).
@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_span_grid_and_ns_sqrt_keep_eager_torch_grad():
    from galpy.df.streamdf import _ns_sqrt, _span_grid

    ext = torch.tensor(3.0, requires_grad=True)
    grid = _span_grid(ext, 5)
    assert isinstance(grid, torch.Tensor)
    # d grid / d extent = linspace(0, 1): exact, and was silently dropped
    (g,) = torch.autograd.grad(grid.sum(), ext)
    numpy.testing.assert_allclose(float(g), 2.5, rtol=0.0, atol=1e-15)
    x = torch.tensor(2.0, requires_grad=True)
    s = _ns_sqrt(x)
    assert isinstance(s, torch.Tensor)
    (g,) = torch.autograd.grad(s, x)
    numpy.testing.assert_allclose(float(g), 0.5 / numpy.sqrt(2.0), rtol=1e-15)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_ns_coerce_takes_the_namespace_of_any_backend_operand():
    from galpy.df.streamdf import _ns_coerce

    # a numpy first operand next to a torch one must not coerce torch to numpy
    xp, a, b = _ns_coerce(numpy.array(0.5), torch.tensor(2.0, requires_grad=True))
    assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
    assert b.requires_grad
    xp, a, b = _ns_coerce(numpy.array(0.5), numpy.array(2.0))
    assert xp is numpy


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_orbit_on_a_time_grid_that_carries_a_graph():
    # streamdf's track grid depends on the potential; evaluating an orbit
    # integrated on it must keep the times' gradient: t5 = T/2, so
    # dR(t5)/dT = vR(t5) / 2 at a fixed initial condition
    pot = IsochronePotential(normalize=1.0, b=1.0)
    T = torch.tensor(2.0, requires_grad=True)
    ts = T * torch.linspace(0.0, 1.0, 11)
    o = Orbit(torch.tensor([1.0, 0.1, 1.1, 0.0, 0.1, 0.0]))
    o.integrate(ts, pot, method="torchode")
    R5 = o.R(ts[5])
    (g,) = torch.autograd.grad(R5, T)
    vR5 = float(as_numpy(o.vR(ts[5])))
    numpy.testing.assert_allclose(float(g), 0.5 * vR5, rtol=1e-6)


@pytest.mark.skipif(jax is None, reason="jax not installed")
@pytest.mark.parametrize("flip", [False, True])
def test_misalignment_traces(flip):
    # a traced construction needs misalignment() under jax.jit (it then asks for
    # nTrackIterations explicitly); both branches of the pi/2 fold, vs eager
    from types import SimpleNamespace

    from galpy.df.streamdf import streamdf

    d = numpy.array([0.6, -0.48, 0.64])
    d = -d if flip else d  # flip: angle > pi/2, folded by -pi

    def misalign(pO):
        fake = SimpleNamespace(
            _progenitor_Omega=pO, _dsigomeanProgDirection=jnp.asarray(d)
        )
        return streamdf.misalignment(fake, isotropic=False)

    pO = jnp.asarray([0.7, -0.5, 0.6])
    eager = float(misalign(pO))
    traced = float(jax.jit(misalign)(pO))
    assert (eager < 0.0) == flip
    # arccos at x ~ 0.995 amplifies one ulp of x ~10x (d arccos/dx = -1/sqrt(1-x^2)),
    # and jit's fused arithmetic may differ from eager by an ulp: 1.2e-15 seen on CI
    numpy.testing.assert_allclose(traced, eager, rtol=0.0, atol=1e-14)
    pn = numpy.asarray(pO)
    ref = numpy.arccos(pn @ d / numpy.linalg.norm(pn))
    numpy.testing.assert_allclose(eager, ref - numpy.pi if flip else ref, atol=1e-15)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_misalignment_isotropic_grad_vs_fd(sdf, backend_name):
    # isotropic misalignment reads the top eigenVECTOR of dO/dJ (_dOdJpEig, as
    # _progenitor_setup builds it); its rotation must carry the gradient. The
    # numpy (finite-difference) dO/dJ is slightly asymmetric: eigh symmetrises it.
    from types import SimpleNamespace

    from galpy.df.streamdf import streamdf

    xp = jnp if backend_name == "jax" else torch
    D0 = numpy.asarray(sdf._dOdJp)
    pert = numpy.random.default_rng(7).normal(size=(3, 3))
    pert = 0.5 * (pert + pert.T)

    def f(t):
        D = xp.asarray(D0) * (1.0 + 0.1 * t * xp.asarray(pert))
        fake = SimpleNamespace(
            _dOdJpEig=_real_eig(D),
            _progenitor_Omega=xp.asarray(numpy.asarray(sdf._progenitor_Omega)),
        )
        with pytest.warns(Warning):
            return streamdf.misalignment(fake, isotropic=True)

    t0 = 0.4
    if backend_name == "jax":
        ad = float(jax.grad(f)(jnp.asarray(t0)))
    else:
        tt = torch.tensor(t0, requires_grad=True)
        f(tt).backward()
        ad = float(tt.grad)

    def fd(h):
        return (
            float(f(_arr(backend_name, t0 + h))) - float(f(_arr(backend_name, t0 - h)))
        ) / (2.0 * h)

    # (smaller steps have rounding noise of more than the tolerance)
    rich = (4.0 * fd(5e-3) - fd(1e-2)) / 3.0
    assert abs(rich) > 1e-3 and abs(ad - rich) < 1e-8 * abs(rich), (ad, rich)


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_traced_track_jacobians_match_eager():
    # A traced construction has no concrete progenitor period, so the track's
    # shared-step aA takes one step per tsJ sample (~1e4). With diffrax's default
    # RecursiveCheckpointAdjoint, the vmapped chunk Jacobians under jax.jit came out
    # 2e-3 off (values unchanged) at that step count; _shared_step_aA now defaults
    # the track solves to DirectAdjoint. Matches the per-point eager Jacobians.
    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    aA0 = actionAngleIsochroneApprox(
        pot=lp, b=0.8, tintJ=20, integrate_method="diffrax"
    )
    aA = _shared_step_aA(aA0, jnp, None)  # the traced construction's aA
    assert aA._integrate_kwargs["adjoint"] == "direct"
    assert aA._integrate_kwargs["nsteps"] == len(aA0._tsJ) - 1
    ic = numpy.array(_STREAM_IC)
    xv = jnp.asarray(numpy.stack([ic, ic * 1.01]))
    f = jax.vmap(lambda x: calcaAJac(x, aA, actionsFreqsAngles=True)[3:])
    single = numpy.stack(
        [
            numpy.asarray(calcaAJac(xv[k], aA, actionsFreqsAngles=True)[3:])
            for k in range(2)
        ]
    )
    traced = numpy.asarray(jax.jit(f)(xv))
    numpy.testing.assert_allclose(
        traced, single, rtol=0.0, atol=1e-8 * numpy.max(numpy.abs(single))
    )


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_concrete_track_jacobians_forward_mode():
    # A concrete (untraced) construction runs the track's AA solves on diffrax
    # ForwardMode and takes calcaAJac as a jacfwd: no reverse pass through the
    # solves (~3x faster than DirectAdjoint's jacrev). Batched at the traced step
    # count (~1e4 constant steps, where the reverse pass of the default adjoint went
    # wrong under jit), eagerly and under jax.jit it matches a central finite
    # difference of the same map (measured 2.6e-9 at h=1e-5).
    lp = LogarithmicHaloPotential(normalize=1.0, q=jnp.asarray(0.9))
    aA0 = actionAngleIsochroneApprox(
        pot=lp, b=0.8, tintJ=20, integrate_method="diffrax"
    )
    ic = numpy.array(_STREAM_IC)
    xv = jnp.asarray(numpy.stack([ic, ic * 1.01]))
    aA = _shared_step_aA(aA0, jnp, 1.0, xv)
    aA._integrate_kwargs["nsteps"] = len(aA0._tsJ) - 1
    assert aA._integrate_kwargs["adjoint"] == "forward"
    f = jax.vmap(lambda x: calcaAJac(x, aA, actionsFreqsAngles=True)[3:])
    eager = numpy.asarray(f(xv))
    traced = numpy.asarray(jax.jit(f)(xv))

    def omega_theta(x):
        o = aA.actionsFreqsAngles(*[jnp.asarray(x[i]) for i in range(6)])
        return numpy.array([float(numpy.asarray(v).reshape(())) for v in o[3:]])

    h = 1e-5
    fd = numpy.empty_like(eager)
    for k in range(2):
        for i in range(6):
            e = numpy.zeros(6)
            e[i] = h
            d = omega_theta(ic * (1.0 + 0.01 * k) + e) - omega_theta(
                ic * (1.0 + 0.01 * k) - e
            )
            d[3:] = (d[3:] + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
            fd[k, :, i] = d / (2.0 * h)
    scale = numpy.max(numpy.abs(fd))
    for got in (eager, traced):
        numpy.testing.assert_allclose(got, fd, rtol=0.0, atol=1e-8 * scale)


# --- streamTrack() from a traced/grad-carrying track --------------------------
# A differentiated construction leaves _interpolatedThetasTrack as
# _deltaAngleTrack * linspace(0, 1) on the backend (see _span_grid), which
# StreamTrack cannot take as its (numpy) parameter axis; streamTrack() hands it
# over as a concrete normalized axis times the backend extent (tp_scale).
def _scaled_track_sdf(sdf, a, xp):
    """A copy of the numpy ``sdf`` whose interpolated track/grid/cov depend smoothly
    on the backend scalar ``a`` (= 1 reproduces ``sdf``), as a traced build has."""
    import copy as _copy

    m = _copy.copy(sdf)
    m._streamTrack = None
    n = len(sdf._interpolatedThetasTrack)
    lin = numpy.linspace(0.0, 1.0, n)
    m._deltaAngleTrack = a * sdf._deltaAngleTrack
    m._interpolatedThetasTrack = m._deltaAngleTrack * xp.asarray(lin)
    XY = xp.asarray(numpy.asarray(sdf._interpolatedObsTrackXY))
    m._interpolatedObsTrackXY = XY * (1.0 + 0.3 * (a - 1.0) * xp.asarray(lin)[:, None])
    m._interpolatedAllErrCovsLocalXY = (
        xp.asarray(numpy.asarray(sdf._interpolatedAllErrCovsLocalXY)) * a**2
    )
    return m


def _scaled_track_obs(track, a):
    """Smooth scalar of the track: positions/velocities at interior tp, the full
    grid, and one covariance entry."""
    xp = get_namespace(a)
    d = 0.5 * track.tp_grid()[-1]
    tp = xp.stack([0.1 * d, 0.7 * d, 1.3 * d])
    return (
        xp.sum(track.x(tp) * track.vz(tp) + track.z(tp))
        + xp.sum(track.y(track.tp_grid()))
        + 1e4 * track.cov(0.9 * d)[0, 0]
    )


@pytest.mark.skipif(not AD_BACKENDS, reason="needs a jax/torch backend")
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_streamTrack_from_a_traced_track(sdf, backend_name):
    xp = get_namespace(_arr(backend_name, 0.0))
    ref = sdf.streamTrack()
    # a = 1: the backend StreamTrack reproduces the numpy one
    if backend_name == "jax":
        track = _scaled_track_sdf(sdf, jnp.asarray(1.0), jnp).streamTrack()
    else:
        a1 = torch.tensor(1.0, requires_grad=True)
        track = _scaled_track_sdf(sdf, a1, torch).streamTrack()
    assert is_backend_array(track.tp_grid())
    numpy.testing.assert_allclose(
        as_numpy(track.tp_grid()), ref.tp_grid(), rtol=0.0, atol=1e-15
    )
    tp = ref.tp_grid()[[3, 250, 700, -5]]
    for acc in ("x", "y", "z", "vx", "vy", "vz", "ll", "bb", "dist", "pmll"):
        got = as_numpy(getattr(track, acc)(_arr(backend_name, tp)))
        want = getattr(ref, acc)(tp)
        numpy.testing.assert_allclose(
            got, want, rtol=1e-12, atol=1e-12 * numpy.max(numpy.abs(want))
        )
    numpy.testing.assert_allclose(
        as_numpy(track.cov(_arr(backend_name, tp[1]))), ref.cov(tp[1]), rtol=1e-12
    )

    def f(a):
        return _scaled_track_obs(_scaled_track_sdf(sdf, a, xp).streamTrack(), a)

    a0 = 1.02
    if backend_name == "jax":
        ad = float(jax.grad(f)(a0))
        numpy.testing.assert_allclose(
            float(jax.jit(f)(a0)), float(f(jnp.asarray(a0))), rtol=1e-13
        )
    else:
        at = torch.tensor(a0, requires_grad=True)
        f(at).backward()
        ad = float(at.grad)
    h = 1e-5
    fd = (
        float(f(_arr(backend_name, a0 + h))) - float(f(_arr(backend_name, a0 - h)))
    ) / (2.0 * h)
    assert abs(ad - fd) < 1e-8 * abs(fd), f"AD {ad} vs FD {fd}"


@pytest.mark.slow
@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
@pytest.mark.parametrize(
    "xv",
    [  # GD-1 track chunks 5 and 10 (q=0.9): their isochroneApprox orbit samples
        # pass within ~1e-5 rad of a turning point
        [1.9482019352225044, 0.47189276356910437, -0.9189398856638408]
        + [0.34763049735879387, -0.6740049201833861, -0.4162726076077927],
        [2.3242978213675394, 0.35270687705122844, -0.7702456756421648]
        + [-0.273345198437566, -0.6872683590989853, -0.7673663501363959],
    ],
)
def test_track_jacobian_potential_derivative_near_turning_points(xv):
    # d/dq of the track's AA Jacobian (a second derivative of isochroneApprox) vs
    # a central FD. The arccos/arcsin isochrone angles gave 1e3 and 2.9 (relative)
    # here, at any step count; measured 1.0e-7 / 1.3e-7 (the FD floor).
    x = jnp.asarray(xv)

    def jac(q):
        aA = actionAngleIsochroneApprox(
            pot=LogarithmicHaloPotential(normalize=1.0, q=q),
            b=0.8,
            integrate_method="diffrax",
            integrate_kwargs={"nsteps": 160, "adjoint": "direct"},
        )
        return calcaAJac(x, aA, actionsFreqsAngles=True)[3:]

    ad = numpy.asarray(jax.jacfwd(jac)(0.9))
    h = 1e-5
    fd = (
        numpy.asarray(jac(jnp.asarray(0.9 + h)))
        - numpy.asarray(jac(jnp.asarray(0.9 - h)))
    ) / (2.0 * h)
    assert numpy.max(numpy.abs(ad - fd)) < 1e-6 * numpy.max(numpy.abs(fd))


###############################################################################
# A numpy-progenitor streamdf constructed under a FORCED backend runs on that
# backend: the AD calcaAJac, the backend track / interpolation / spread, and the
# DF evaluations then follow the backend moments even at Python-float arguments.
# The reference is the numpy construction, which differs only by numpy's
# finite-difference action-angle Jacobians (floors measured on both backends).
###############################################################################
def _forced_ctor():
    from galpy.df import streamdf as _streamdf

    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    aA = actionAngleIsochroneApprox(pot=lp, b=0.8, tintJ=20.0, ntintJ=1000)
    return _streamdf(
        0.365 / 220.0,
        progenitor=Orbit(numpy.array(_STREAM_IC)),
        pot=lp,
        aA=aA,
        leading=True,
        nTrackChunks=6,
        nTrackIterations=0,
        tdisrupt=_tdisrupt(),
    )


# max|forced - numpy| / max|numpy|; measured 1e-7 (tracks, moments) to 8e-6
# (inverse Jacobians, covariances) on jax and torch alike
_FORCED_FLOORS = {
    "_dOdJp": 1e-6,
    "_sigomatrix": 1e-6,
    "_dsigomeanProgDirection": 6e-7,
    "_meandO": 3e-7,
    "_ObsTrack": 2e-7,
    "_ObsTrackAA": 2e-7,
    "_ObsTrackXY": 5e-7,
    "_alljacsTrack": 3e-6,
    "_allinvjacsTrack": 2e-5,
    "_detdOdJps": 2e-5,
    "_interpolatedObsTrack": 2e-7,
    "_interpolatedObsTrackXY": 5e-7,
    "_interpolatedObsTrackAA": 2e-7,
    "_ObsTrackLB": 2e-7,
    "_interpolatedObsTrackLB": 2e-7,
    "_allErrCovs": 3e-5,
    "_allErrCovsXY": 2e-5,
    "_interpolatedAllErrCovsXY": 3e-5,
    "_interpolatedAllErrCovsLocalXY": 2e-5,
}
# DF evaluations at Python floats, with the FD-vs-AD floor of each against the
# numpy stream (measured 2e-11 .. 3e-7)
_FORCED_EVALS = [
    ("_density_par", lambda s, d: s._density_par(d), 1e-10),
    ("meanOmega", lambda s, d: s.meanOmega(d, oned=True, use_physical=False), 3e-7),
    ("sigOmega", lambda s, d: s.sigOmega(d, use_physical=False), 3e-7),
    ("meantdAngle", lambda s, d: s.meantdAngle(d, use_physical=False), 3e-7),
    ("sigtdAngle", lambda s, d: s.sigtdAngle(d, use_physical=False), 3e-7),
    ("pangledAngle", lambda s, d: s.pangledAngle(0.001, d), 1e-6),
    ("pOparapar", lambda s, d: s.pOparapar(0.0071, d), 1e-5),
    ("density_par_ll", lambda s, d: s.density_par(d, coord="ll"), 1e-6),
    ("density_par_ra", lambda s, d: s.density_par(d, coord="ra"), 1e-6),
    ("density_par_phi", lambda s, d: s.density_par(d, coord="phi"), 1e-6),
]


def _rel(got, want):
    want = numpy.asarray(want, dtype=float)
    return numpy.max(numpy.abs(numpy.asarray(as_numpy(got)) - want)) / numpy.max(
        numpy.abs(want)
    )


@pytest.mark.slow
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_forced_streamdf_runs_on_the_backend(backend_name):
    # one construction per backend (the eager-jax build is compile-bound)
    ref = _forced_ctor()
    with use(backend_name, force=True):
        sdf = _forced_ctor()
    for name, floor in _FORCED_FLOORS.items():
        got = getattr(sdf, name)
        assert is_backend_array(got), f"{name} was built on numpy"
        rel = _rel(got, getattr(ref, name))
        if name == "_dsigomeanProgDirection":
            # an eigenvector's sign is arbitrary (GPU and CPU eigh differ);
            # _sigMeanSign compensates downstream
            rel = min(rel, _rel(-got, getattr(ref, name)))
        assert rel < floor, f"{name}: forced vs numpy {rel:.2e}"
    # no forcing from here: the stream's own backend moments/splines pick the
    # path -- the one a backend argument takes
    for name, fn, floor in _FORCED_EVALS:
        for d in (0.1, 0.3):
            got = fn(sdf, d)
            assert is_backend_array(got), f"{name}({d}) ran on numpy"
            same = fn(sdf, _arr(backend_name, d))
            assert float(as_numpy(got)) == pytest.approx(
                float(as_numpy(same)), rel=1e-13, abs=0.0
            ), name
            assert float(as_numpy(got)) == pytest.approx(
                float(fn(ref, d)), rel=floor, abs=0.0
            ), name
    # the isotropic ratio divides by dO/dJ's small eigenvalue, where numpy's FD
    # is coarsest (measured 1.2e-6 / 1.3e-4)
    for iso, floor in ((False, 4e-6), (True, 4e-4)):
        got = sdf.freqEigvalRatio(isotropic=iso)
        assert is_backend_array(got)
        assert _rel(got, ref.freqEigvalRatio(isotropic=iso)) < floor
    # key=None draws from the global numpy.random: the sample is computed on the
    # backend and comes back as numpy, the numpy stream's points to the FD-vs-AD
    # floor (measured 1.3e-7). The draws are rotated by dO's eigenvectors, whose
    # signs a GPU's eigh may flip (the same distribution, mirrored draws): the
    # sorted basis must agree up to those signs, and a flipped one compares dt only
    basis = as_numpy(sdf._sigomatrixEig[1])[:, as_numpy(sdf._sigomatrixEigsortIndx)]
    want = ref._sigomatrixEig[1][:, ref._sigomatrixEigsortIndx]
    assert _rel(numpy.abs(basis), numpy.abs(want)) < 1e-4
    flipped = _rel(basis, want) > 1e-4
    for kw in (dict(), dict(xy=True), dict(lb=True), dict(returnaAdt=True)):
        numpy.random.seed(4)
        got = sdf.sample(40, returndt=True, **kw)
        numpy.random.seed(4)
        want = ref.sample(40, returndt=True, **kw)
        for g, w in list(zip(got, want))[-1 if flipped else 0 :]:
            assert type(g) is numpy.ndarray
            assert _rel(g, w) < 5e-7, kw
    # the closest track point: a Python int, the numpy stream's
    for ii in (3, 100, 700):
        lb = [float(v) for v in ref._interpolatedObsTrackLB[ii]]
        for usev in (False, True):
            got = sdf.find_closest_trackpointLB(*lb, usev=usev)
            assert type(got) is int
            assert got == ref.find_closest_trackpointLB(*lb, usev=usev)
        # missing coordinates: their track columns are filled on the backend
        for miss in range(6):
            lbm = list(lb)
            lbm[miss] = None
            assert sdf.find_closest_trackpointLB(
                *lbm, usev=True
            ) == ref.find_closest_trackpointLB(*lbm, usev=True)


def test_fd_jacobian_is_the_numpy_forward_difference():
    # a linear map with known Jacobian whose angle rows wrap across 2 pi: the
    # forward difference recovers the Jacobian to its rounding floor, and the
    # wrap makes the angle rows continuous (an unwrapped difference is ~2 pi / h)
    from galpy.df.streamdf import _fd_jacobian

    rng = numpy.random.default_rng(7)
    A = rng.normal(size=(9, 6))
    v0 = numpy.array([1.0, 0.3, -0.7, 0.2, 0.5, 0.1])
    # put the angles a hair below 2 pi, so the +h step wraps them to ~0
    off = 2.0 * numpy.pi - 1e-9 - (A[6:] @ v0)

    for backend_name in AD_BACKENDS:
        xp = jnp if backend_name == "jax" else torch
        Ab, offb = _arr(backend_name, A), _arr(backend_name, off)

        def f(v):
            lin = Ab @ v
            return xp.concat([lin[:6], xp.remainder(lin[6:] + offb, 2.0 * numpy.pi)])

        J = as_numpy(_fd_jacobian(f, _arr(backend_name, v0), xp))
        assert numpy.max(numpy.abs(J - A)) < 1e-6, backend_name


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_forced_calcaAJac_python_integrator_lb():
    # lb=True with a python-integrator aA: numpy's lb-rescaled forward difference
    # on the backend
    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    aA = actionAngleIsochroneApprox(
        pot=lp, b=0.8, tintJ=20.0, ntintJ=1000, integrate_method="odeint"
    )
    kw = dict(lb=True, vo=220.0, ro=8.0, R0=8.0, Zsun=0.02, vsun=[10.0, 240.0, -10.0])
    xv = _lb_point()
    ref = calcaAJac(xv.copy(), aA, actionsFreqsAngles=True, **kw)
    with use("torch", force=True):
        got = calcaAJac(xv.copy(), aA, actionsFreqsAngles=True, **kw)
    assert is_backend_array(got)
    err = numpy.max(numpy.abs(as_numpy(got) - ref)) / numpy.max(numpy.abs(ref))
    # both forward differences are 1.2e-4 from a central difference (the small
    # relative steps in l, b); they differ from each other by 6.1e-5
    assert err < 2e-4, err


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_forced_calcaAJac_python_integrator():
    # an aA on a python orbit integrator cannot be differentiated: under a forced
    # backend calcaAJac takes the numpy forward difference on the backend (the
    # same Jacobian as numpy's, to the FD noise of the two AA evaluations:
    # measured 4e-7 / 1e-6 relative), not the host FD. torch only: the eager-jax
    # odeint aA is slow, and _fd_jacobian is checked on both backends above.
    backend_name = "torch"
    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    aA = actionAngleIsochroneApprox(
        pot=lp, b=0.8, tintJ=20.0, ntintJ=1000, integrate_method="odeint"
    )
    for kw, tol in ((dict(actionsFreqsAngles=True), 2e-6), (dict(dOdJ=True), 4e-6)):
        ref = calcaAJac(_XV.copy(), aA, **kw)
        with use(backend_name, force=True):
            got = calcaAJac(_XV.copy(), aA, **kw)
        assert is_backend_array(got)
        assert numpy.max(numpy.abs(as_numpy(got) - ref)) < tol * numpy.max(
            numpy.abs(ref)
        )

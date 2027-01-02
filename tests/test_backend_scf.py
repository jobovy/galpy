###############################################################################
# test_backend_scf.py: multi-backend tests for SCFPotential (P2.5), migrated
# to the galpy.backend namespace layer (Hernquist-basis expansion via the
# galpy.backend.special Gegenbauer + associated-Legendre router).
#
# For each case (axisymmetric and non-axisymmetric expansions) and each
# migrated compute method this proves:
#   1. numpy / jax / torch produce identical values (rtol=1e-12, atol=1e-14),
#      for scalar AND array inputs (the array path stacks per-point results),
#   2. autodiff (jax.grad / torch.autograd) of _evaluate matches central finite
#      differences (independent cross-check of differentiability),
#   3. the analytic force / Hessian identities hold under AD:
#      AD(_evaluate) == -force and AD(force) == -2nd-derivative, exact to
#      ~1e-9 (cross-validates the hand-coded _dphiTilde/_d2phiTilde chain),
#   4. the jax path is jit-compatible (the per-point md5 / float() caches are
#      numpy-only, so tracing never touches them).
#
# Backends that are not installed self-skip, so this is green on numpy alone.
# The grids stay off the z-axis (R > 0), which test_z_axis covers.
###############################################################################
import math

import numpy
import pytest
from backend_jit_helpers import assert_jit_matches_eager

from galpy.backend import as_numpy, get_namespace, is_backend_array
from galpy.potential import MultipoleExpansionPotential, SCFPotential

# This module manages backends explicitly (parametrizes over them), so it is
# exempt from the global --backend force fixture.
pytestmark = pytest.mark.backend_managed

# Discover available backends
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

    BACKENDS.append("torch")
except ImportError:  # pragma: no cover
    torch = None

AD_BACKENDS = [b for b in BACKENDS if b != "numpy"]

# All compute methods of SCFPotential are migrated (forces and the analytic
# second derivatives both ride on _phiTilde/_dphiTilde/_d2phiTilde).
METHODS = [
    "_evaluate",
    "_Rforce",
    "_zforce",
    "_phitorque",
    "_R2deriv",
    "_z2deriv",
    "_Rzderiv",
    "_phi2deriv",
    "_Rphideriv",
    "_phizderiv",
    "_dens",
]


def _make_cases():
    rng = numpy.random.default_rng(42)
    cases = []
    # Hernquist limit: monopole-only (N=1, L=1); exercises the _d2C N==1 guard.
    cases.append(("hernquist", SCFPotential(amp=1.3, Acos=numpy.array([[[1.0]]]))))
    # axisymmetric, multi-(n,l): radial + costheta structure, M == 1.
    Acos_axi = numpy.zeros((5, 4, 1))
    Acos_axi[:, :, 0] = rng.normal(size=(5, 4)) * 0.1
    Acos_axi[0, 0, 0] = 1.0
    cases.append(("axi", SCFPotential(amp=2.6, Acos=Acos_axi, a=1.3)))
    # non-axisymmetric: full (n,l,m) structure incl. Asin, exercises the
    # phi-derivative (phitorque / phi-2nd-derivative) paths.
    Acos_na = numpy.tril(rng.normal(size=(3, 3, 3)) * 0.1)
    Asin_na = numpy.tril(rng.normal(size=(3, 3, 3)) * 0.1)
    Acos_na[0, 0, 0] = 1.0
    cases.append(("nonaxi", SCFPotential(amp=1.9, Acos=Acos_na, Asin=Asin_na, a=0.8)))
    return cases


CASES = _make_cases()
CASE_IDS = [name for name, _ in CASES]

# Evaluation grid: off-centre, off-axis, both signs of z, inside and outside
# the expansion scale radius.
_RS = numpy.array([0.3, 1.0, 2.7])
_ZS = numpy.array([-0.4, 0.2, 1.1])
_PHIS = numpy.array([0.3, 1.1, 2.2])
# Smooth scalar point for the AD checks.
_R0, _Z0, _PHI0 = 1.3, 0.4, 0.7


def _asarray(backend_name, x):
    if backend_name == "numpy":
        return numpy.asarray(x, dtype=float)
    if backend_name == "jax":
        return jnp.asarray(x, dtype=jnp.float64)
    if backend_name == "torch":
        return torch.tensor(x, dtype=torch.float64)


@pytest.mark.parametrize("name,pot", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_value_parity_array(backend_name, name, pot):
    R = _asarray(backend_name, _RS)
    z = _asarray(backend_name, _ZS)
    phi = _asarray(backend_name, _PHIS)
    for mname in METHODS:
        method = getattr(pot, mname)
        ref = numpy.asarray(method(_RS, _ZS, _PHIS))
        got = as_numpy(method(R, z, phi))
        numpy.testing.assert_allclose(
            got,
            ref,
            rtol=1e-12,
            atol=1e-14,
            err_msg=f"SCF[{name}].{mname} array parity ({backend_name})",
        )


@pytest.mark.parametrize("name,pot", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_value_parity_scalar(backend_name, name, pot):
    for mname in METHODS:
        method = getattr(pot, mname)
        for R0, z0, phi0 in zip(_RS, _ZS, _PHIS):
            ref = numpy.asarray(method(R0, z0, phi0))
            got = as_numpy(
                method(
                    _asarray(backend_name, R0),
                    _asarray(backend_name, z0),
                    _asarray(backend_name, phi0),
                )
            )
            numpy.testing.assert_allclose(
                got,
                ref,
                rtol=1e-12,
                atol=1e-14,
                err_msg=f"SCF[{name}].{mname} scalar parity ({backend_name})",
            )


@pytest.mark.parametrize("name,pot", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_public_value_parity(backend_name, name, pot):
    # Through the unit decorators and _amp (public Rforce), values must be
    # identical across backends.
    R = _asarray(backend_name, _RS)
    z = _asarray(backend_name, _ZS)
    phi = _asarray(backend_name, _PHIS)
    ref = numpy.asarray(pot.Rforce(_RS, _ZS, phi=_PHIS))
    got = as_numpy(pot.Rforce(R, z, phi=phi))
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("name,pot", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("var", ["R", "z", "phi"])
def test_grad_evaluate_vs_finite_difference(backend_name, name, pot, var):
    # Independent (finite-difference) cross-check that the migrated _evaluate
    # is differentiable end-to-end in every coordinate.
    eps = 1e-6
    argnum = {"R": 0, "z": 1, "phi": 2}[var]
    x0 = (_R0, _Z0, _PHI0)[argnum]

    def phi_np(x):
        args = [_R0, _Z0, _PHI0]
        args[argnum] = x
        return float(pot._evaluate(*[numpy.asarray(a) for a in args]))

    fd = (phi_np(x0 + eps) - phi_np(x0 - eps)) / (2 * eps)
    ad = _grad_wrt(backend_name, lambda R, z, p: pot._evaluate(R, z, p), argnum=argnum)
    numpy.testing.assert_allclose(
        ad, fd, rtol=1e-5, atol=1e-10, err_msg=f"SCF[{name}] d_evaluate/d{var}"
    )


def _grad_wrt(backend_name, fn, argnum=0):
    # AD of scalar-valued fn(R, z, phi) at the smooth point, wrt args[argnum].
    args = (_R0, _Z0, _PHI0)
    if backend_name == "jax":
        jargs = [jnp.asarray(a) for a in args]

        def f(x):
            full = list(jargs)
            full[argnum] = x
            return fn(*full)

        return float(jax.grad(f)(jargs[argnum]))
    targs = [torch.tensor(a, dtype=torch.float64) for a in args]
    leaf = torch.tensor(args[argnum], dtype=torch.float64, requires_grad=True)
    targs[argnum] = leaf
    out = fn(*targs)
    out.backward()
    return float(leaf.grad)


###############################################################################
# Analytic-identity autodiff checks; galpy's sign conventions give
#   AD(_evaluate wrt R) == -_Rforce      AD(_evaluate wrt z) == -_zforce
#   AD(_evaluate wrt phi) == -_phitorque
#   AD(_Rforce wrt R) == -_R2deriv       AD(_Rforce wrt z) == -_Rzderiv
#   AD(_zforce wrt z) == -_z2deriv       AD(_phitorque wrt phi) == -_phi2deriv
#   AD(_phitorque wrt R) == -_Rphideriv  AD(_phitorque wrt z) == -_phizderiv
# Exact to ~1e-9, which cross-validates the hand-coded radial-derivative chain
# (_dphiTilde against _phiTilde, _d2phiTilde against _dphiTilde) and the
# spherical-to-cylindrical chain rule, not just the AD plumbing.
###############################################################################
_R, _Z, _PHI = 0, 1, 2
_ID_PAIRS = [
    ("_evaluate", _R, "_Rforce"),
    ("_evaluate", _Z, "_zforce"),
    ("_evaluate", _PHI, "_phitorque"),
    ("_Rforce", _R, "_R2deriv"),
    ("_Rforce", _Z, "_Rzderiv"),
    ("_zforce", _Z, "_z2deriv"),
    ("_phitorque", _PHI, "_phi2deriv"),
    ("_phitorque", _R, "_Rphideriv"),
    ("_phitorque", _Z, "_phizderiv"),
]


@pytest.mark.parametrize("name,pot", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_force_hessian_identities(backend_name, name, pot):
    for lower, argnum, higher in _ID_PAIRS:
        ad = _grad_wrt(
            backend_name,
            lambda R, z, p, _l=lower: getattr(pot, _l)(R, z, p),
            argnum=argnum,
        )
        ref = -float(getattr(pot, higher)(_R0, _Z0, _PHI0))
        numpy.testing.assert_allclose(
            ad,
            ref,
            rtol=1e-9,
            atol=1e-12,
            err_msg=f"SCF[{name}]: AD({lower}/{argnum}) == -{higher} ({backend_name})",
        )


###############################################################################
# jit-compatibility: the per-point Python caches (md5 force hash, float()-keyed
# 2nd-derivative cache) are numpy-only, so the jax path must trace cleanly
# under jit for forces AND second derivatives.
###############################################################################
@pytest.mark.parametrize("name,pot", CASES, ids=CASE_IDS)
def test_jax_jit(name, pot):
    if jax is None:  # pragma: no cover
        pytest.skip("jax not available")
    R = jnp.asarray(_R0)
    z = jnp.asarray(_Z0)
    phi = jnp.asarray(_PHI0)
    for mname in ["_evaluate", "_Rforce", "_zforce", "_phitorque", "_R2deriv"]:
        method = getattr(pot, mname)
        assert_jit_matches_eager(
            method,
            R,
            z,
            phi,
            rtol=1e-12,
            atol=1e-14,
            ref=float(method(_R0, _Z0, _PHI0)),
            err_msg=f"SCF[{name}].{mname} jit",
        )
    # gradient under jit as well
    g = float(jax.jit(jax.grad(lambda R: pot._evaluate(R, z, phi)))(R))
    numpy.testing.assert_allclose(g, -float(pot._Rforce(_R0, _Z0, _PHI0)), rtol=1e-9)


###############################################################################
# r = 0 / r = inf guards: the backend branches handle the expansion centre and
# infinity branchlessly (xp.where with guarded dead branches); values must
# match numpy and reverse-mode gradients of smooth quantities through those
# guards must not be NaN-poisoned at ordinary points (checked above); here we
# check the special points evaluate finitely and identically.
###############################################################################
@pytest.mark.parametrize("name,pot", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_centre_and_infinity_parity(backend_name, name, pot):
    # potential at the centre is finite (the -CC/a limit of _phiTilde)
    ref0 = float(pot._evaluate(0.0, 0.0, 0.3))
    got0 = float(
        as_numpy(
            pot._evaluate(
                _asarray(backend_name, 0.0),
                _asarray(backend_name, 0.0),
                _asarray(backend_name, 0.3),
            )
        )
    )
    assert numpy.isfinite(got0)
    numpy.testing.assert_allclose(got0, ref0, rtol=1e-12, atol=1e-14)
    # potential at infinity -> 0, through the xi = 1 guard of _RToxi
    gotinf = float(
        as_numpy(
            pot._evaluate(
                _asarray(backend_name, numpy.inf),
                _asarray(backend_name, 0.0),
                _asarray(backend_name, 0.3),
            )
        )
    )
    numpy.testing.assert_allclose(gotinf, 0.0, atol=1e-14)
    # second derivatives at the centre are defined to be 0 (numpy convention)
    refc = float(pot._R2deriv(0.0, 0.0, 0.3))
    gotc = float(
        as_numpy(
            pot._R2deriv(
                _asarray(backend_name, 0.0),
                _asarray(backend_name, 0.0),
                _asarray(backend_name, 0.3),
            )
        )
    )
    numpy.testing.assert_allclose(gotc, refc, atol=1e-14)


###############################################################################
# Time-dependent SCF: the (Nt, N, L, M) expansion coefficients are cubic-spline
# interpolated in time. The numpy path evaluates the scipy CubicSpline (and a
# float-keyed cache); the backend (jax/torch) path evaluates the SAME piecewise
# cubic through the active namespace (SCFPotential._coeffs_at_time /
# _interp_ppoly_vec), so a time-dependent SCF
#   1. evaluates identically across backends at scalar AND array times, and
#   2. is DIFFERENTIABLE w.r.t. the evaluation time t (the coefficient
#      time-interpolation flows autodiff) -- the headline new capability --
#      cross-checked against a central finite difference of the numpy path.
###############################################################################
_TDEP_A = 1.7
# a smooth, non-polynomial time dependence: d/dt is non-trivial and the cubic
# spline genuinely interpolates between the (finely spaced) grid nodes.
_TDEP_TGRID = numpy.linspace(0.0, 5.0, 26)
_tdep_scale = lambda t: 1.0 + 0.05 * t + 0.02 * t**2 + 0.1 * numpy.sin(0.7 * t)


def _make_tdep_cases():
    rng = numpy.random.default_rng(7)
    cases = []
    # spherical/axisymmetric time-dependent SCF (monopole-dominated, M == 1)
    Acos_sph = numpy.zeros((5, 1, 1))
    Acos_sph[:, 0, 0] = rng.normal(size=5) * 0.1
    Acos_sph[0, 0, 0] = 1.0
    arr = numpy.array([Acos_sph * _tdep_scale(t) for t in _TDEP_TGRID])
    cases.append(
        ("tdep_axi", SCFPotential(amp=1.4, Acos=arr, a=_TDEP_A, tgrid=_TDEP_TGRID))
    )
    # non-axisymmetric time-dependent SCF (full n,l,m incl. Asin)
    Ac = numpy.tril(rng.normal(size=(3, 3, 3)) * 0.1)
    As = numpy.tril(rng.normal(size=(3, 3, 3)) * 0.1)
    Ac[0, 0, 0] = 1.0
    Aca = numpy.array([Ac * _tdep_scale(t) for t in _TDEP_TGRID])
    Asa = numpy.array([As * _tdep_scale(t) for t in _TDEP_TGRID])
    cases.append(
        (
            "tdep_nonaxi",
            SCFPotential(amp=1.1, Acos=Aca, Asin=Asa, a=_TDEP_A, tgrid=_TDEP_TGRID),
        )
    )
    return cases


TDEP_CASES = _make_tdep_cases()
TDEP_IDS = [name for name, _ in TDEP_CASES]
# evaluation times: off the grid nodes (interpolation genuinely exercised),
# spanning the grid, plus one beyond the last node (finite extrapolation).
_TDEP_TS = [0.37, 1.83, 3.14, 4.61, 5.4]
_TDEP_METHODS = ["_evaluate", "_dens", "_Rforce", "_zforce", "_phitorque", "_R2deriv"]


@pytest.mark.parametrize("name,pot", TDEP_CASES, ids=TDEP_IDS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_tdep_value_parity_scalar_t(backend_name, name, pot):
    # A time-dependent SCF evaluated at a backend scalar time must match the numpy
    # (scipy-CubicSpline) evaluation at that time to ~1 ulp, for every method.
    for mname in _TDEP_METHODS:
        method = getattr(pot, mname)
        for t in _TDEP_TS:
            ref = numpy.asarray(method(_R0, _Z0, _PHI0, t=t))
            got = as_numpy(
                method(
                    _asarray(backend_name, _R0),
                    _asarray(backend_name, _Z0),
                    _asarray(backend_name, _PHI0),
                    t=_asarray(backend_name, t),
                )
            )
            numpy.testing.assert_allclose(
                got,
                ref,
                rtol=1e-11,
                atol=1e-13,
                err_msg=f"tdep SCF[{name}].{mname} scalar-t parity "
                f"({backend_name}, t={t})",
            )


@pytest.mark.parametrize("name,pot", TDEP_CASES, ids=TDEP_IDS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_tdep_value_parity_array_t(backend_name, name, pot):
    # A single point at an ARRAY of times: each entry picks up its own
    # time-interpolated coefficients (the batched per-point-coefficient path).
    t_arr = numpy.asarray(_TDEP_TS)
    ref = numpy.asarray(pot._evaluate(_R0, _Z0, _PHI0, t=t_arr))
    got = as_numpy(
        pot._evaluate(
            _asarray(backend_name, _R0),
            _asarray(backend_name, _Z0),
            _asarray(backend_name, _PHI0),
            t=_asarray(backend_name, t_arr),
        )
    )
    numpy.testing.assert_allclose(
        got,
        ref,
        rtol=1e-11,
        atol=1e-13,
        err_msg=f"tdep SCF[{name}] array-t parity ({backend_name})",
    )
    assert got.shape == t_arr.shape
    assert not numpy.allclose(got, got[0])  # genuinely time-dependent


@pytest.mark.parametrize("name,pot", TDEP_CASES, ids=TDEP_IDS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_tdep_grad_in_t_vs_finite_difference(backend_name, name, pot):
    # HEADLINE: differentiability of a time-dependent SCF w.r.t. the evaluation
    # time t, flowing through the cubic-spline coefficient interpolation. AD of
    # _evaluate wrt t matches a central finite difference of the numpy _evaluate.
    eps = 1e-6
    for t0 in [0.37, 1.83, 3.14]:  # mid-segment points (away from the grid nodes)
        fd = (
            float(pot._evaluate(_R0, _Z0, _PHI0, t=t0 + eps))
            - float(pot._evaluate(_R0, _Z0, _PHI0, t=t0 - eps))
        ) / (2 * eps)
        ad = _grad_in_t(backend_name, pot, t0)
        assert abs(fd) > 1e-6  # the time dependence is non-trivial at this point
        numpy.testing.assert_allclose(
            ad,
            fd,
            rtol=1e-5,
            atol=1e-8,
            err_msg=f"tdep SCF[{name}] d_evaluate/dt ({backend_name}, t0={t0})",
        )


def _grad_in_t(backend_name, pot, t0):
    # AD of pot._evaluate(_R0, _Z0, _PHI0, t) wrt the scalar time t.
    R = _asarray(backend_name, _R0)
    z = _asarray(backend_name, _Z0)
    phi = _asarray(backend_name, _PHI0)
    if backend_name == "jax":
        return float(jax.grad(lambda t: pot._evaluate(R, z, phi, t=t))(jnp.asarray(t0)))
    leaf = torch.tensor(t0, dtype=torch.float64, requires_grad=True)
    out = pot._evaluate(R, z, phi, t=leaf)
    out.backward()
    return float(leaf.grad)


@pytest.mark.parametrize("name,pot", TDEP_CASES, ids=TDEP_IDS)
def test_tdep_jax_jit_in_t(name, pot):
    # The time-interpolation path is jit-compatible (searchsorted / clip / Horner,
    # no float()/md5 caches on the backend), including its gradient in t.
    if jax is None:  # pragma: no cover
        pytest.skip("jax not available")
    R, z, phi = jnp.asarray(_R0), jnp.asarray(_Z0), jnp.asarray(_PHI0)
    f = lambda t: pot._evaluate(R, z, phi, t=t)
    t0 = 2.4
    assert_jit_matches_eager(
        f,
        jnp.asarray(t0),
        rtol=1e-11,
        atol=1e-13,
        ref=float(pot._evaluate(_R0, _Z0, _PHI0, t=t0)),
        err_msg=f"SCF[{name}] tdep jit in t",
    )
    g_jit = float(jax.jit(jax.grad(f))(jnp.asarray(t0)))
    eps = 1e-6
    fd = (
        float(pot._evaluate(_R0, _Z0, _PHI0, t=t0 + eps))
        - float(pot._evaluate(_R0, _Z0, _PHI0, t=t0 - eps))
    ) / (2 * eps)
    numpy.testing.assert_allclose(g_jit, fd, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize(
    "name,pot,ts",
    [(n, p, [0.0]) for n, p in CASES] + [(n, p, _TDEP_TS) for n, p in TDEP_CASES],
    ids=CASE_IDS + TDEP_IDS,
)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_mass_backend_parity(backend_name, name, pot, ts):
    # SCF enclosed mass M(<R) = R^2 * sum(Acos[l=0,m=0] * dphiTilde) evaluated on a
    # backend must match numpy. Exercises the _mass backend branch and its
    # _coeffs_at_time coefficient source for BOTH static (fixed) and
    # time-dependent (spline-interpolated-at-t) potentials.
    for t in ts:
        ref = numpy.asarray(pot._mass(_R0, t=t))
        got = as_numpy(
            pot._mass(_asarray(backend_name, _R0), t=_asarray(backend_name, t))
        )
        numpy.testing.assert_allclose(
            got,
            ref,
            rtol=1e-11,
            atol=1e-13,
            err_msg=f"SCF[{name}]._mass backend parity ({backend_name}, t={t})",
        )


@pytest.mark.parametrize("name,pot", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("backend_name", [b for b in BACKENDS if b != "numpy"])
def test_mass_backend_array_of_radii(backend_name, name, pot):
    # an array of radii (AdiabaticContractionWrapperPotential builds its mass
    # profiles from one) gives each radius's backend mass
    rs = [0.3, 0.9, 2.1]
    got = as_numpy(pot._mass(_asarray(backend_name, rs)))
    ref = [float(as_numpy(pot._mass(_asarray(backend_name, r)))) for r in rs]
    numpy.testing.assert_allclose(got, ref, rtol=1e-14, atol=0.0)


###############################################################################
# Forced-backend coercion regression tests (burndown wave: expansion family).
# Under a forced backend (use(..., force=True)) the expwhole* DiskSCF catalogue
# potentials used to crash: _RToxi hit xp.isinf on a python/numpy scalar, and
# the from_density coefficient quadrature multiplied numpy basis arrays by a
# backend-array density (a user density closing over a backend-amp potential
# returns backend arrays even in the numpy-force setup). These assert the fixes.
###############################################################################


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_RToxi_parity(backend_name):
    # _RToxi on a backend array (incl. the r = inf -> xi = 1 limit, handled by
    # the xp.where(isinf) branch) matches the numpy transform.
    from galpy.potential.SCFPotential import _RToxi

    rr = numpy.array([0.05, 0.5, 1.3, 5.0, numpy.inf])
    numpy.testing.assert_allclose(
        as_numpy(_RToxi(_asarray(backend_name, rr), a=numpy.pi)),
        _RToxi(rr, a=numpy.pi),
        rtol=1e-13,
        atol=1e-14,
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_RToxi_data_dispatch(backend_name):
    # Leaf data-guard: under a forced backend a numpy/scalar r stays numpy (so
    # the numpy coefficient setup / numpy parents keep working), while a genuine
    # backend array routes to the backend path.
    from galpy import backend as _b
    from galpy.backend import is_backend_array
    from galpy.potential.SCFPotential import _RToxi

    with _b.use(backend_name, force=True):
        assert not is_backend_array(_RToxi(1.4, a=1.3))
        assert not is_backend_array(_RToxi(numpy.linspace(0.1, 5.0, 5), a=1.3))
        assert is_backend_array(_RToxi(_asarray(backend_name, 2.0), a=1.3))


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("symmetry", ["spherical", "axisymmetric"])
def test_from_density_backend_amp_closure(backend_name, symmetry):
    # from_density's coefficient quadrature runs on numpy, but a user density
    # closing over a backend-amp potential returns backend arrays even there; the
    # setup must cast them to numpy (and the .to() units probe must treat a
    # backend array as non-physical) so the coefficients match the numpy build.
    from galpy import backend as _b
    from galpy.potential import HernquistPotential

    def build():
        hp = HernquistPotential(amp=2.0, a=1.3)
        return SCFPotential.from_density(
            lambda R, z: hp.dens(R, z), 6, 2, a=1.3, symmetry=symmetry
        )

    ref = numpy.asarray(build()._Acos)
    with _b.use(backend_name, force=True):
        got = as_numpy(build()._Acos)
    numpy.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-13)


###############################################################################
# scf_compute_coeffs_spherical: the coefficient quadrature follows the ambient
# namespace, so the expansion is differentiable w.r.t. the DENSITY's parameters
# (the thing you need to fit a density model through its SCF potential). The
# whole function used to be pinned to numpy, which silently severed that
# gradient -- silently, because the values were still correct.
###############################################################################


def _plummer_dens(b, xp=numpy):
    # Finite at r = 0, so the density-arity autodetect resolves to one argument
    # (a density that raises at r=0 falls through to the 3-argument branch and
    # is then called with zeroed scale/mass, which silently returns all-zero
    # coefficients -- a trap worth avoiding in tests).
    def dens(r):
        return 3.0 / (4.0 * numpy.pi) * b**3 * (b**2 + r**2) ** -2.5

    return dens


def _scalar_grad(backend_name, fn, x0):
    """d fn / dx at x0 for a scalar backend parameter."""
    if backend_name == "jax":
        return float(jax.grad(fn)(jnp.asarray(x0)))
    leaf = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    out = fn(leaf)
    out.backward()
    return float(leaf.grad)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_coeffs_spherical_backend_parity(backend_name):
    # A backend density yields BACKEND coefficients (under the old numpy pin the
    # values were right but the array was numpy, so gradients were already gone)
    # and they agree with the numpy result.
    from galpy import backend as _b
    from galpy.backend import is_backend_array
    from galpy.potential.SCFPotential import scf_compute_coeffs_spherical

    ref, _ = scf_compute_coeffs_spherical(_plummer_dens(1.3), 6, a=1.0)
    with _b.use(backend_name, force=True):
        got, _ = scf_compute_coeffs_spherical(
            _plummer_dens(_asarray(backend_name, 1.3)), 6, a=1.0
        )
        assert is_backend_array(got), (
            "coefficients came back numpy, so the density gradient is severed"
        )
    numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_coeffs_spherical_grad_wrt_density_parameter(backend_name):
    # d A_000 / d b against central finite differences on the SAME code path.
    from galpy import backend as _b
    from galpy.potential.SCFPotential import scf_compute_coeffs_spherical

    def A0(b):
        A, _ = scf_compute_coeffs_spherical(_plummer_dens(b), 4, a=1.0)
        return A[0, 0, 0]

    b0, h = 1.3, 1e-6
    with _b.use(backend_name, force=True):
        fd = float(as_numpy(A0(b0 + h)) - as_numpy(A0(b0 - h))) / (2 * h)
        grad = _scalar_grad(backend_name, A0, b0)
    assert numpy.fabs(grad - fd) / numpy.fabs(fd) < 1e-6, (
        f"d A000/db = {grad!r} disagrees with finite differences {fd!r}"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_coeffs_axi_grad_wrt_density_parameter(backend_name):
    # Same check as the spherical case for the AXISYMMETRIC quadrature, which
    # has its own integrand (and its own time-dependent twin).
    from galpy import backend as _b
    from galpy.potential.SCFPotential import scf_compute_coeffs_axi

    def dens_of(b):
        def dens(R, z):
            r2 = R**2 + z**2
            return 3.0 / (4.0 * numpy.pi) * b**3 * (b**2 + r2) ** -2.5

        return dens

    def A0(b):
        A, _ = scf_compute_coeffs_axi(dens_of(b), 3, 2, a=1.0)
        return A[0, 0, 0]

    b0, h = 1.3, 1e-6
    with _b.use(backend_name, force=True):
        fd = float(as_numpy(A0(b0 + h)) - as_numpy(A0(b0 - h))) / (2 * h)
        grad = _scalar_grad(backend_name, A0, b0)
    assert numpy.fabs(grad - fd) / numpy.fabs(fd) < 1e-5, (
        f"axi d A000/db = {grad!r} disagrees with finite differences {fd!r}"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_coeffs_general_grad_wrt_density_parameter(backend_name):
    # The general (non-axisymmetric) quadrature. The cos(2 phi) term averages
    # out of the m=0 monopole, so A000 -- and its derivative -- must match the
    # spherical and axi routines; that agreement is a cross-routine check.
    from galpy import backend as _b
    from galpy.potential.SCFPotential import scf_compute_coeffs

    def dens_of(b):
        def dens(R, z, phi):
            r2 = R**2 + z**2
            return (
                3.0
                / (4.0 * numpy.pi)
                * b**3
                * (b**2 + r2) ** -2.5
                * (1.0 + 0.1 * get_namespace(phi).cos(2 * phi))
            )

        return dens

    def A0(b):
        A, _ = scf_compute_coeffs(dens_of(b), 2, 2, a=1.0)
        return A[0, 0, 0]

    b0, h = 1.3, 1e-6
    with _b.use(backend_name, force=True):
        fd = float(as_numpy(A0(b0 + h)) - as_numpy(A0(b0 - h))) / (2 * h)
        grad = _scalar_grad(backend_name, A0, b0)
    assert numpy.fabs(grad - fd) / numpy.fabs(fd) < 1e-5, (
        f"general d A000/db = {grad!r} disagrees with finite differences {fd!r}"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_xiToR_backend_branch_and_coeff_dens_cast(backend_name):
    # Two leaf helpers whose BACKEND branch the numpy coverage run never enters:
    # _xiToR's backend arm and _coeff_dens_numpy's cast. Exercise them directly
    # with real backend arrays -- both are one-liners, so a value check pins
    # them exactly rather than merely touching the line.
    from galpy import backend as _b
    from galpy.potential.SCFPotential import _coeff_dens_numpy, _RToxi, _xiToR

    a = 1.7
    with _b.use(backend_name, force=True):
        xp = _b.get_namespace(numpy.zeros(1))
        # asarray on a PYTHON LIST gives float32 under array_api_compat.torch
        # even though conftest sets torch's default dtype to float64, so pin the
        # dtype explicitly -- otherwise the rtol=1e-15 check below measures f32
        # epsilon rather than the closed form.
        xi = xp.asarray(numpy.array([-0.5, 0.0, 0.25], dtype=numpy.float64))
        got = _xiToR(xi, a=a)
    assert is_backend_array(got), "_xiToR must stay in the backend namespace"
    # exact closed form: r = a (1+xi)/(1-xi)
    want = numpy.array([a * (1 + x) / (1 - x) for x in (-0.5, 0.0, 0.25)])
    numpy.testing.assert_allclose(as_numpy(got), want, rtol=1e-15, atol=0.0)
    # round-trip through the sibling helper, which data-guards the same way
    numpy.testing.assert_allclose(
        as_numpy(_RToxi(got, a=a)), as_numpy(xi), rtol=1e-14, atol=1e-15
    )
    # _coeff_dens_numpy: casts a backend value, passes numpy through untouched
    with _b.use(backend_name, force=True):
        cast = _coeff_dens_numpy(xp.asarray(numpy.float64(3.25)))
    assert not is_backend_array(cast), "_coeff_dens_numpy must return numpy"
    assert float(cast) == 3.25
    plain = numpy.array([1.5, 2.5])
    assert _coeff_dens_numpy(plain) is plain, "numpy input must pass through unchanged"


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_axi_batched_matches_sequential(backend_name):
    # The batched quadrature path is taken only when the density accepts ARRAY
    # arguments. Drive BOTH paths with mathematically identical densities -- one
    # vectorizable, one that rejects arrays so _dens_accepts_arrays returns False
    # and the sequential loop runs -- and require the coefficients to agree.
    # This is the parity check for the new branch: same math, two code paths.
    import importlib

    from galpy import backend as _b

    S = importlib.import_module("galpy.potential.SCFPotential")

    def dens_vec(R, z):  # accepts arrays -> batched path
        xp = get_namespace(R, z)
        return xp.exp(-xp.sqrt(R**2 + z**2))

    def dens_scalar(R, z):  # rejects arrays -> sequential path
        if numpy.ndim(R) != 0:
            raise TypeError("scalar-only density")
        return dens_vec(R, z)

    # guard the premise: the two really do take different paths
    assert S._dens_accepts_arrays(dens_vec, 2, {})
    assert not S._dens_accepts_arrays(dens_scalar, 2, {})

    # Count which integrand actually ran. A value comparison CANNOT distinguish
    # "both paths correct" from "only one path ran" -- this test previously
    # passed while the batched branch was dead code, so the call count is the
    # real assertion and the value agreement is secondary.
    calls = {"scalar": 0, "batched": 0}
    _orig_quad = S._gaussianQuadrature

    def counting_quad(integrand, bounds, Ksample=[20], roundoff=0):
        _b_fn = getattr(integrand, "batched", None)

        def wrapped(*a):
            calls["scalar"] += 1
            return integrand(*a)

        if _b_fn is not None:

            def wrapped_batched(*a):
                calls["batched"] += 1
                return _b_fn(*a)

            wrapped.batched = wrapped_batched
        return _orig_quad(wrapped, bounds, Ksample=Ksample, roundoff=roundoff)

    with _b.use(backend_name, force=True):
        S._gaussianQuadrature = counting_quad
        try:
            batched = as_numpy(S.scf_compute_coeffs_axi(dens_vec, 4, 3, a=1.0)[0])
            n_batched = calls["batched"]
            calls["scalar"] = calls["batched"] = 0
            seq = as_numpy(S.scf_compute_coeffs_axi(dens_scalar, 4, 3, a=1.0)[0])
            n_seq_scalar, n_seq_batched = calls["scalar"], calls["batched"]
        finally:
            S._gaussianQuadrature = _orig_quad
    assert n_batched > 0, "vectorizable density must take the BATCHED path"
    assert n_seq_batched == 0, "scalar-only density must NOT take the batched path"
    assert n_seq_scalar > 1, "scalar-only density must step the sequential loop"
    # the quadrature nodes and weights are identical; only the reduction differs,
    # so this is tight on purpose -- a loose bar would not detect a wrong axis.
    # Different reduction ORDER -> ~1 ulp, not bit-identical (bit-identical here
    # would mean the two paths were secretly the same one). Some coefficients
    # vanish by symmetry, so a per-element rtol is meaningless on them: scale the
    # bar to the ARRAY's magnitude. 1e-15*scale ~= 10x the observed 1-ulp
    # spread: tight enough to catch a wrong axis, loose enough for platform drift.
    ref = S.scf_compute_coeffs_axi(dens_vec, 4, 3, a=1.0)[0]
    scale = numpy.max(numpy.abs(ref))
    numpy.testing.assert_allclose(batched, seq, rtol=0, atol=1e-15 * scale)
    numpy.testing.assert_allclose(batched, ref, rtol=0, atol=1e-15 * scale)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_general_batched_matches_sequential(backend_name):
    # Same parity check as the axi twin above, for the GENERAL (non-axi) routine:
    # its 3-D node grid is where the sequential loop hurt most. Reduced quadrature
    # orders keep the sequential arm affordable while still walking many nodes.
    import importlib

    from galpy import backend as _b

    S = importlib.import_module("galpy.potential.SCFPotential")
    orders = dict(radial_order=6, costheta_order=5, phi_order=5)

    def dens_vec(R, z, phi):  # accepts arrays -> batched path
        xp = get_namespace(R, z, phi)
        r = xp.sqrt(R**2 + z**2)
        return xp.exp(-r) * (1.0 + 0.2 * xp.cos(phi) + 0.1 * xp.sin(2 * phi))

    def dens_scalar(R, z, phi):  # rejects arrays -> sequential path
        if numpy.ndim(R) != 0:
            raise TypeError("scalar-only density")
        return dens_vec(R, z, phi)

    # guard the premise: the two really do take different paths
    assert S._dens_accepts_arrays(dens_vec, 3, {})
    assert not S._dens_accepts_arrays(dens_scalar, 3, {})

    # Call counts are the real assertion: a value comparison alone cannot tell
    # "both paths correct" from "the batched branch never ran".
    calls = {"scalar": 0, "batched": 0}
    _orig_quad = S._gaussianQuadrature

    def counting_quad(integrand, bounds, Ksample=[20], roundoff=0):
        _b_fn = getattr(integrand, "batched", None)

        def wrapped(*a):
            calls["scalar"] += 1
            return integrand(*a)

        if _b_fn is not None:

            def wrapped_batched(*a):
                calls["batched"] += 1
                return _b_fn(*a)

            wrapped.batched = wrapped_batched
        return _orig_quad(wrapped, bounds, Ksample=Ksample, roundoff=roundoff)

    with _b.use(backend_name, force=True):
        S._gaussianQuadrature = counting_quad
        try:
            bat = S.scf_compute_coeffs(dens_vec, 4, 3, a=1.0, **orders)
            bat_c, bat_s = as_numpy(bat[0]), as_numpy(bat[1])
            n_batched = calls["batched"]
            calls["scalar"] = calls["batched"] = 0
            seq = S.scf_compute_coeffs(dens_scalar, 4, 3, a=1.0, **orders)
            seq_c, seq_s = as_numpy(seq[0]), as_numpy(seq[1])
            n_seq_scalar, n_seq_batched = calls["scalar"], calls["batched"]
        finally:
            S._gaussianQuadrature = _orig_quad
    assert n_batched > 0, "vectorizable density must take the BATCHED path"
    assert n_seq_batched == 0, "scalar-only density must NOT take the batched path"
    assert n_seq_scalar > 1, "scalar-only density must step the sequential loop"
    # Nodes and weights are identical; only the reduction order differs, so the
    # bar is ~1 ulp of the quadrature's own magnitude. Acos and Asin come out of
    # the SAME sum, so they share one scale: Asin is the small array here (0.55
    # against Acos' 45) and most of it vanishes by symmetry, so scaling it to
    # itself would judge pure cancellation noise against an unfairly tiny bar
    # while the absolute error -- ~1e-15 across both -- is what actually differs.
    ref_c, ref_s = S.scf_compute_coeffs(dens_vec, 4, 3, a=1.0, **orders)
    scale = max(numpy.max(numpy.abs(ref_c)), numpy.max(numpy.abs(ref_s)))
    for b, s, r in ((bat_c, seq_c, ref_c), (bat_s, seq_s, ref_s)):
        numpy.testing.assert_allclose(b, s, rtol=0, atol=1e-15 * scale)
        numpy.testing.assert_allclose(b, r, rtol=0, atol=1e-15 * scale)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_tdep_batched_reduce_matches_sequential(backend_name):
    # The time-dependent coefficient builds are SEPARABLE -- a time factor times a
    # time-independent basis -- so they contract the weighted node sum themselves
    # (`batched_reduce`) rather than materializing a (K,) + shape array, which
    # carries Nt in front and would be K times the working set
    # `_TIMEDEP_BATCH_BYTES` sizes. Drive both paths with mathematically identical
    # densities: one that broadcasts positions against t, one that accepts only a
    # scalar position, so `f.batched` is never attached and the per-node loop runs.
    import importlib

    from galpy import backend as _b

    S = importlib.import_module("galpy.potential.SCFPotential")
    tgrid = numpy.linspace(0.0, 4.0, 5)

    def profile(R, z, t):
        xp = get_namespace(R, z)
        return xp.exp(-xp.sqrt(R**2 + z**2)) * (1.0 + 0.02 * t)

    def gen_bc(R, z, phi, t=0.0):
        return profile(R, z, t) * (1.0 + 0.2 * get_namespace(phi).cos(phi))

    def gen_nobc(R, z, phi, t=0.0):
        if numpy.ndim(R) > 1:  # rejects the (nodes, 1) probe -> sequential
            raise TypeError("scalar position only")
        return gen_bc(R, z, phi, t)

    def axi_bc(R, z, t=0.0):
        return profile(R, z, t)

    def axi_nobc(R, z, t=0.0):
        if numpy.ndim(R) > 1:
            raise TypeError("scalar position only")
        return axi_bc(R, z, t)

    cases = (
        (
            "general",
            S._scf_compute_coeffs_timedep,
            gen_bc,
            gen_nobc,
            dict(radial_order=6, costheta_order=5, phi_order=5),
        ),
        (
            "axi",
            S._scf_compute_coeffs_axi_timedep,
            axi_bc,
            axi_nobc,
            dict(radial_order=6, costheta_order=5),
        ),
    )
    for tag, fn, dens_bc, dens_nobc, orders in cases:
        calls = {"scalar": 0, "reduce": 0}
        _orig_quad = S._gaussianQuadrature

        def counting_quad(integrand, bounds, Ksample=[20], roundoff=0):
            _r_fn = getattr(integrand, "batched_reduce", None)

            def wrapped(*a):
                calls["scalar"] += 1
                return integrand(*a)

            if _r_fn is not None:

                def wrapped_reduce(*a, **kw):
                    calls["reduce"] += 1
                    return _r_fn(*a, **kw)

                wrapped.batched_reduce = wrapped_reduce
            return _orig_quad(wrapped, bounds, Ksample=Ksample, roundoff=roundoff)

        with _b.use(backend_name, force=True):
            S._gaussianQuadrature = counting_quad
            try:
                bat = fn(dens_bc, 6, 3, tgrid, a=1.0, **orders)
                n_reduce = calls["reduce"]
                calls["scalar"] = calls["reduce"] = 0
                seq = fn(dens_nobc, 6, 3, tgrid, a=1.0, **orders)
                n_seq_scalar, n_seq_reduce = calls["scalar"], calls["reduce"]
            finally:
                S._gaussianQuadrature = _orig_quad
        ref = fn(dens_bc, 6, 3, tgrid, a=1.0, **orders)  # numpy reference
        # Call counts first: a value comparison cannot tell "both paths correct"
        # from "the reduce branch never ran".
        assert n_reduce > 0, f"{tag}: broadcasting density must take batched_reduce"
        assert n_seq_reduce == 0, f"{tag}: scalar-position density must not"
        assert n_seq_scalar > 1, f"{tag}: scalar-position density must step the loop"
        scale = max(numpy.max(numpy.abs(as_numpy(a))) for a in ref if a is not None)
        for b, s, r in zip(bat, seq, ref):
            if r is None:  # axi returns Asin=None
                assert b is None and s is None
                continue
            b, s, r = as_numpy(b), as_numpy(s), numpy.asarray(r, dtype=float)
            numpy.testing.assert_allclose(b, s, rtol=0, atol=1e-15 * scale)
            numpy.testing.assert_allclose(b, r, rtol=0, atol=1e-15 * scale)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_tdep_batched_reduce_degenerate_sizes(backend_name):
    # The contraction carries a leading time axis and a (N, L) basis, so the
    # sizes that can silently squeeze an axis away are the 1s. Nt=1 also makes
    # the node-chunk accumulator run with a single time step, and radial_order=1
    # makes it run with a single NODE.
    import importlib

    from galpy import backend as _b

    S = importlib.import_module("galpy.potential.SCFPotential")

    def dens(R, z, phi, t=0.0):
        xp = get_namespace(R, z, phi)
        r = xp.sqrt(R**2 + z**2)
        return xp.exp(-r) * (1.0 + 0.2 * xp.cos(phi)) * (1.0 + 0.02 * t)

    def dens_axi(R, z, t=0.0):
        xp = get_namespace(R, z)
        return xp.exp(-xp.sqrt(R**2 + z**2)) * (1.0 + 0.02 * t)

    for N, L, Nt, ro in ((1, 1, 1, 4), (2, 1, 3, 4), (1, 3, 2, 4), (3, 2, 1, 1)):
        tgrid = numpy.linspace(0.0, 4.0, Nt)
        gen = dict(radial_order=ro, costheta_order=3, phi_order=3)
        axi = dict(radial_order=ro, costheta_order=3)
        for fn, d, orders in (
            (S._scf_compute_coeffs_timedep, dens, gen),
            (S._scf_compute_coeffs_axi_timedep, dens_axi, axi),
        ):
            ref = fn(d, N, L, tgrid, a=1.0, **orders)  # numpy
            with _b.use(backend_name, force=True):
                got = fn(d, N, L, tgrid, a=1.0, **orders)
            scale = max(numpy.max(numpy.abs(as_numpy(a))) for a in ref if a is not None)
            for g, r in zip(got, ref):
                if r is None:
                    assert g is None
                    continue
                g, r = as_numpy(g), numpy.asarray(r, dtype=float)
                assert g.shape == r.shape, (
                    f"N={N} L={L} Nt={Nt}: {g.shape} != {r.shape}"
                )
                numpy.testing.assert_allclose(g, r, rtol=0, atol=1e-14 * scale)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_batched_reduce_wrong_rank_raises(backend_name):
    # The guard exists because a wrong-RANK separable integrand does not raise on
    # its own: an `ft` of (K,) turns `ft * weights[:, None]` into a (K, K) outer
    # product, and the coefficient normalisation downstream broadcasts against
    # that happily -- so the build would return silently wrong-shaped
    # coefficients. Drive `_gaussianQuadrature` with a deliberately wrong-ranked
    # `batched_reduce` and require the loud failure. A synthetic integrand, not a
    # real potential: the point is the contract, not any particular density.
    import importlib

    from galpy import backend as _b
    from galpy.backend import get_namespace

    S = importlib.import_module("galpy.potential.SCFPotential")

    with _b.use(backend_name, force=True):
        xp = get_namespace(numpy.zeros(1))

        def integrand(xi):  # scalar twin: fixes the expected shape at (3, 2)
            return xp.zeros((3, 2))

        def bad_reduce(xi, weights):  # returns (2, 3) -- right size, wrong shape
            return xp.zeros((2, 3))

        integrand.batched_reduce = bad_reduce
        with pytest.raises(ValueError, match="batched_reduce returned"):
            S._gaussianQuadrature(integrand, [[-1.0, 1.0]], Ksample=[4])

        # and the correctly-shaped one goes through
        def good_reduce(xi, weights):
            return xp.zeros((3, 2))

        integrand.batched_reduce = good_reduce
        out = S._gaussianQuadrature(integrand, [[-1.0, 1.0]], Ksample=[4])
        assert tuple(out.shape) == (3, 2)


###############################################################################
# SCFPotential.from_density end to end: the potential built from a density is
# differentiable w.r.t. the density's parameters, statically (a traced jax build
# skips the value-based coefficient checks) and time-dependently (the coefficient
# time splines are fit in the backend: scipy CubicSpline's not-a-knot spline).
###############################################################################


def _fd_dens(b, symmetry, tdep, xp=numpy):
    def f(t):  # t-dependence; scalar-t only for "scalar" (per-timestep fallback)
        if tdep == "scalar":
            if numpy.ndim(t) != 0:
                raise TypeError("scalar t only")
            return 1.0 + 0.2 * math.exp(-0.4 * float(t))
        return 1.0 + 0.2 * get_namespace(t).exp(-0.4 * t)

    def rho(r2):
        return 3.0 / (4.0 * numpy.pi) * b**3 * (b**2 + r2) ** -2.5

    if tdep == "none":
        if symmetry == "spherical":
            return lambda r: rho(r**2)
        if symmetry == "axisymmetry":
            return lambda R, z: rho(R**2 + (z / 0.9) ** 2)
        return lambda R, z, phi: (
            rho(R**2 + z**2) * (1.0 + 0.1 * get_namespace(phi).cos(2 * phi))
        )
    if symmetry == "spherical":
        return lambda r, t=0.0: rho(r**2) * f(t)
    if symmetry == "axisymmetry":
        return lambda R, z, t=0.0: rho(R**2 + (z / 0.9) ** 2) * f(t)
    return lambda R, z, phi, t=0.0: (
        rho(R**2 + z**2) * (1.0 + 0.1 * get_namespace(phi).cos(2 * phi)) * f(t)
    )


_FD_TGRIDS = {
    "static": (None, "none"),
    "const": (numpy.array([0.0, 1.0]), "none"),  # a two-point time spline
    "tdep": (numpy.linspace(0.0, 1.0, 4), "vec"),
    "scalar": (numpy.linspace(0.0, 1.0, 4), "scalar"),
}


def _fd_scf(b, symmetry, case):
    tgrid, tdep = _FD_TGRIDS[case]
    return SCFPotential.from_density(
        _fd_dens(b, symmetry, tdep),
        4,
        None if symmetry == "spherical" else 3,
        a=1.0,
        symmetry=symmetry,
        tgrid=tgrid,
    )


def _fd_eval(p, case):
    kw = {} if case == "static" else {"t": 0.3}
    return p.Rforce(1.1, 0.3, phi=0.2, **kw) + 0.5 * p(1.1, 0.3, phi=0.2, **kw)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("symmetry", ["spherical", "axisymmetry", None])
@pytest.mark.parametrize("case", ["static", "const", "tdep", "scalar"])
def test_from_density_grad_wrt_density_parameter(backend_name, symmetry, case):
    # d(force + potential)/db through from_density -> SCFPotential -> evaluation
    # vs a 5-point difference of the same backend path: O(h^4), so the bar is
    # far from the FD floor (a central difference at h=1e-5 is ~1e-9 off)
    from galpy import backend as _b

    if case == "scalar" and symmetry != "spherical":
        pytest.skip("per-timestep fallback: one symmetry suffices")

    def F(b):
        return _fd_eval(_fd_scf(b, symmetry, case), case)

    b0, h = 1.3, 1e-3
    with _b.use(backend_name, force=True):
        grad = _scalar_grad(backend_name, F, b0)
        Fs = [float(as_numpy(F(b0 + k * h))) for k in (-2, -1, 1, 2)]
    fd = (Fs[0] - 8.0 * Fs[1] + 8.0 * Fs[2] - Fs[3]) / (12.0 * h)
    assert numpy.fabs(grad - fd) < 1e-9 * numpy.fabs(fd), (grad, fd)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("case", ["const", "tdep"])
def test_from_density_timedep_backend_matches_numpy(backend_name, case):
    # The backend-fit time splines reproduce scipy's CubicSpline: the backend
    # potential equals the numpy one (and its scipy interpolators, used by the
    # numpy/C paths, are built from the concrete coefficients)
    from galpy import backend as _b
    from galpy.backend import is_backend_array

    ref = _fd_scf(1.3, None, case)
    with _b.use(backend_name, force=True):
        p = _fd_scf(_asarray(backend_name, 1.3), None, case)
        assert is_backend_array(p._Acos_c)
        got = as_numpy(_fd_eval(p, case))
    numpy.testing.assert_allclose(got, _fd_eval(ref, case), rtol=1e-13)
    ref_t = ref._Acos_interp(0.3)
    numpy.testing.assert_allclose(
        p._Acos_interp(0.3),
        ref_t,
        rtol=1e-11,
        atol=1e-13 * numpy.max(numpy.fabs(ref_t)),
    )
    # ... which the C integrator reads: the same orbit from either build
    from galpy.orbit import Orbit

    ts = numpy.linspace(0.0, 1.0, 11)
    orbs = [Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.3]) for _ in range(2)]
    for o, pp in zip(orbs, (p, ref)):
        o.integrate(ts, pp, method="dop853_c")
    numpy.testing.assert_allclose(
        as_numpy(orbs[0].getOrbit()), orbs[1].getOrbit(), rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_timedep_callable_backend_coeffs(backend_name):
    # Acos given as a callable f(t) returning backend arrays: stacked in the
    # backend (not cast to numpy), equal to the numpy build, and d/d(scale)
    # flows through the time splines (exactly linear in the scale: d/ds = value)
    from galpy import backend as _b

    base = numpy.zeros((3, 2, 2))
    base[:, 0, 0] = [1.0, 0.3, -0.1]
    base[:, 1, 0] = [0.2, -0.05, 0.01]
    tgrid = numpy.linspace(0.0, 2.0, 5)

    def pot(s, xp_like):
        f = lambda t: s * (1.0 + 0.1 * t) * xp_like(base)  # noqa: E731
        return SCFPotential(Acos=f, a=1.2, tgrid=tgrid)

    ref = pot(1.0, lambda x: x)
    with _b.use(backend_name, force=True):
        p = pot(_asarray(backend_name, 1.0), lambda x: _asarray(backend_name, x))
        got = as_numpy(p.Rforce(1.1, 0.2, t=0.7))
        grad = _scalar_grad(
            backend_name,
            lambda s: pot(s, lambda x: _asarray(backend_name, x)).Rforce(
                1.1, 0.2, t=0.7
            ),
            1.0,
        )
    numpy.testing.assert_allclose(got, ref.Rforce(1.1, 0.2, t=0.7), rtol=1e-13)
    numpy.testing.assert_allclose(grad, ref.Rforce(1.1, 0.2, t=0.7), rtol=1e-13)


###############################################################################
# The user-density contract: under a FORCED backend the coefficient quadrature
# hands the density that backend's arrays (as the KuijkenDubinski expansions
# do), on every entry point; without one it hands numpy, as before.
###############################################################################
def _recording_dens(kind, calls):
    # the same Plummer-like profile in every arity; records what it is called with
    def dens(*args, t=None):
        calls.append(args + (() if t is None else (t,)))
        xp = get_namespace(*args)
        R = args[0]
        z = args[1] if len(args) > 1 else 0.0
        out = xp.exp(-xp.sqrt(R**2 + (z / 0.9) ** 2 + 0.3))
        if len(args) > 2:
            out = out * (1.0 + 0.1 * xp.cos(2 * args[2]))
        if t is not None:
            out = out * (1.0 + 0.05 * t)
        return out

    # explicit signatures: the arity autodetect probes the argument count
    if kind == "spherical":
        return lambda R: dens(R)
    if kind == "axi":
        return lambda R, z: dens(R, z)
    if kind == "axi_scalar":  # rejects arrays -> the sequential quadrature

        def f(R, z):
            if numpy.ndim(R) != 0:
                raise TypeError("scalar-only density")
            return dens(R, z)

        return f
    if kind == "general":
        return lambda R, z, phi: dens(R, z, phi)
    if kind == "tdep_axi":
        return lambda R, z, t=0.0: dens(R, z, t=t)
    if kind == "tdep_scalar_t":  # rejects array t -> the per-timestep fallback

        def g(R, z, t=0.0):
            if numpy.ndim(t) != 0:
                raise TypeError("scalar t only")
            return dens(R, z, t=t)

        return g
    raise ValueError(kind)  # pragma: no cover


def _build_scf_coeffs(kind, dens):
    orders = dict(radial_order=8, costheta_order=6)
    if kind == "spherical":
        p = SCFPotential.from_density(dens, 4, symmetry="spherical", radial_order=8)
    elif kind in ("axi", "axi_scalar"):
        p = SCFPotential.from_density(dens, 4, 3, symmetry="axisymmetry", **orders)
    elif kind == "general":
        p = SCFPotential.from_density(dens, 3, 3, phi_order=5, **orders)
    else:
        p = SCFPotential.from_density(
            dens, 3, 2, symmetry="axisymmetry", tgrid=numpy.linspace(0, 1, 3), **orders
        )
        return p._Acos_all
    return p._Acos


_DENS_KINDS = [
    "spherical",
    "axi",
    "axi_scalar",
    "general",
    "tdep_axi",
    "tdep_scalar_t",
]


@pytest.mark.parametrize("kind", _DENS_KINDS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_density_receives_forced_backend_arrays(backend_name, kind):
    from galpy import backend as _b

    ref_calls, calls = [], []
    ref = _build_scf_coeffs(kind, _recording_dens(kind, ref_calls))
    # no forced backend: numpy throughout (the probes call with Python ints)
    assert not any(is_backend_array(a) for c in ref_calls for a in c)
    with _b.use(backend_name, force=True):
        xp = get_namespace(numpy.zeros(1))
        got = _build_scf_coeffs(kind, _recording_dens(kind, calls))
    assert is_backend_array(got)
    # the quadrature calls -- every call after the numpy-pinned arity probes --
    # pass the forced backend's float64 arrays, positions and times alike
    quad = [c for c in calls if any(is_backend_array(a) for a in c)]
    assert len(quad) > 0
    for c in quad:
        for a in c:
            assert is_backend_array(a) and get_namespace(a) is xp, (kind, type(a))
            assert str(a.dtype).endswith("float64"), (kind, a.dtype)
    # the batched quadratures pass node ARRAYS, the sequential ones 0-d arrays
    sequential = kind in ("spherical", "axi_scalar")
    assert (max(numpy.ndim(c[0]) for c in quad) == 0) == sequential, kind
    # and the coefficients are the numpy ones: same nodes, same weights
    scale = numpy.max(numpy.abs(ref))
    numpy.testing.assert_allclose(as_numpy(got), ref, rtol=0, atol=1e-14 * scale)


def _ops_dens(kind, h):
    # the parameter enters through backend ops ON THE NODES (xp.exp(-r/h)); with
    # numpy nodes a torch density had to lift them itself
    def rho(R, z):
        xp = get_namespace(R, z)
        return xp.exp(-xp.sqrt(R**2 + z**2 + 0.2) / h)

    if kind == "spherical":
        return lambda R: rho(R, 0.0 * R)
    if kind == "axi":
        return lambda R, z: rho(R, z / 0.8)
    return lambda R, z, phi: rho(R, z) * (1.0 + 0.2 * get_namespace(phi).cos(2 * phi))


def _ops_coeffs(kind, h):
    from galpy.potential.SCFPotential import (
        scf_compute_coeffs,
        scf_compute_coeffs_axi,
        scf_compute_coeffs_spherical,
    )

    if kind == "spherical":
        return scf_compute_coeffs_spherical(_ops_dens(kind, h), 4, a=1.0)[0]
    if kind == "axi":
        return scf_compute_coeffs_axi(_ops_dens(kind, h), 3, 3, a=1.0)[0]
    out = scf_compute_coeffs(
        _ops_dens(kind, h), 2, 3, a=1.0, radial_order=10, costheta_order=6, phi_order=6
    )
    return out[0]


@pytest.mark.parametrize("kind", ["spherical", "axi", "general"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_coeffs_grad_through_backend_node_ops(backend_name, kind):
    # d A / dh for a density whose parameter meets the NODES inside backend ops,
    # against a 4th-order central difference of the same forced-backend build
    from galpy import backend as _b

    h0, dh = 0.9, 1e-3
    # the l=2 (and m=2) coefficient carries the flattening / cos(2 phi): a
    # different h-dependence from the monopole
    idx = {"spherical": (1, 0, 0), "axi": (1, 2, 0), "general": (1, 2, 2)}[kind]

    def A(h):
        return _ops_coeffs(kind, h)[idx]

    with _b.use(backend_name, force=True):
        grad = _scalar_grad(backend_name, A, h0)
        Fs = [float(as_numpy(A(h0 + k * dh))) for k in (-2, -1, 1, 2)]
    fd = (Fs[0] - 8.0 * Fs[1] + 8.0 * Fs[2] - Fs[3]) / (12.0 * dh)
    # O(dh^4) truncation ~1e-12 relative; roundoff ~1e-16/dh
    assert numpy.fabs(grad - fd) < 1e-9 * numpy.fabs(fd), (grad, fd)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_general_batched_numpy_returning_density(backend_name):
    # A density may hand back NUMPY for the backend nodes it receives (e.g. it
    # evaluates on the host); the batched general quadrature lifts it onto the
    # backend and gives the same coefficients as the numpy build
    from galpy import backend as _b
    from galpy.potential.SCFPotential import scf_compute_coeffs

    orders = dict(radial_order=6, costheta_order=5, phi_order=5)

    def dens_host(R, z, phi):
        R, z, phi = as_numpy(R), as_numpy(z), as_numpy(phi)
        return numpy.exp(-numpy.sqrt(R**2 + z**2)) * (1.0 + 0.2 * numpy.cos(phi))

    ref_c, ref_s = scf_compute_coeffs(dens_host, 4, 3, a=1.0, **orders)
    with _b.use(backend_name, force=True):
        got_c, got_s = scf_compute_coeffs(dens_host, 4, 3, a=1.0, **orders)
    assert is_backend_array(got_c) and is_backend_array(got_s)
    scale = max(numpy.max(numpy.abs(ref_c)), numpy.max(numpy.abs(ref_s)))
    # batched vs sequential reduction order: ~1 ulp of the array's magnitude
    numpy.testing.assert_allclose(as_numpy(got_c), ref_c, rtol=0, atol=1e-15 * scale)
    numpy.testing.assert_allclose(as_numpy(got_s), ref_s, rtol=0, atol=1e-15 * scale)


# --- d/d(basis scale a, density parameter) of the coefficient quadratures ------
# The (n, l) prefactor a**3 * (1+xi)**l * ... put a backend `a` against numpy
# arrays (Tensor * ndarray is numpy's: .numpy() on a grad tensor), and the
# scalar integrands multiplied a numpy basis by a backend density -- so outside
# a forced backend d/da and d/d(density parameter) raised on torch, and under a
# forced jax.jit the batched quadrature handed traced nodes to numpy. Modes:
# data (backend coordinates) and forced (Python floats under use(force=True)).
_SCF_COEFF_P0 = {"a": 1.2, "q": 0.8}


def _scf_coeff_force(kind, P, mode, backend):
    import contextlib

    from galpy import backend as _b
    from galpy.potential.SCFPotential import (
        scf_compute_coeffs,
        scf_compute_coeffs_axi,
    )

    R, z, phi = 0.8, 0.1, 0.3
    if mode == "data":
        R, z, phi = (_scalar_like(backend, c) for c in (R, z, phi))
    with _b.use(backend, force=True) if mode == "forced" else contextlib.nullcontext():
        if kind == "axi":
            Acos, Asin = scf_compute_coeffs_axi(
                lambda R, z: 1.0 / (R**2 + (z / P["q"]) ** 2 + 0.3) ** 2, 4, 2, a=P["a"]
            )
        else:
            Acos, Asin = scf_compute_coeffs(
                lambda R, z, phi: (
                    (1.0 + 0.2 * get_namespace(phi).cos(2.0 * phi))
                    / (R**2 + (z / P["q"]) ** 2 + 0.3) ** 2
                ),
                3,
                3,
                a=P["a"],
                radial_order=12,
                costheta_order=8,
                phi_order=8,
            )
        pot = SCFPotential(amp=1.0, a=P["a"], Acos=Acos, Asin=Asin)
        return pot.Rforce(R, z, phi=phi, use_physical=False)


def _scalar_like(backend, x):
    if backend == "numpy":
        return x
    if backend == "jax":
        return jnp.asarray(x)
    return torch.tensor(x, dtype=torch.float64)


@pytest.mark.parametrize("mode", ["data", "forced"])
@pytest.mark.parametrize("param", ["a", "q"])
@pytest.mark.parametrize("kind", ["axi", "general"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_scf_coeffs_grad_wrt_scale_and_density_param(backend_name, kind, param, mode):
    def at(x, bk, md):
        return _scf_coeff_force(kind, {**_SCF_COEFF_P0, param: x}, md, bk)

    x0 = _SCF_COEFF_P0[param]
    h = 1e-3 * x0
    d = lambda h: (
        (at(x0 + h, "numpy", "data") - at(x0 - h, "numpy", "data"))
        / (  # noqa: E731
            2.0 * h
        )
    )
    fd = (4.0 * d(h / 2.0) - d(h)) / 3.0
    if backend_name == "jax":
        f = lambda x: at(x, "jax", mode)  # noqa: E731
        ads = [float(jax.grad(f)(jnp.asarray(x0))), float(jax.jit(jax.grad(f))(x0))]
    else:
        ads = [_scalar_grad("torch", lambda x: at(x, "torch", mode), x0)]
    for ad in ads:
        # measured <= 6e-12 relative
        assert numpy.fabs(ad - fd) < 1e-9 * numpy.fabs(fd), (ad, fd)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("timedep", [False, True])
@pytest.mark.parametrize("which", ["Acos", "Asin"])
def test_one_differentiated_coefficient_array_with_a_numpy_other(
    backend_name, timedep, which
):
    # A traced (jax.jit) or differentiated (torch) Acos or Asin next to a numpy
    # other one: the numpy one joins its backend, so the potential builds and
    # matches numpy, with a derivative that agrees with finite differences
    from galpy.potential import evaluateRforces

    A = numpy.zeros((2, 3, 3))
    A[0, 0, 0] = 0.02
    A[0, 2, 2] = 0.004
    A[0, 2, 1] = 0.001
    tgrid = numpy.linspace(0.0, 1.0, 5)
    if timedep:
        A = numpy.repeat(A[None], len(tgrid), axis=0) * (
            1.0 + 0.1 * tgrid[:, None, None, None]
        )

    def force(s, xp):
        coeffs = {"Acos": A, "Asin": 0.5 * A}
        coeffs[which] = xp.asarray(coeffs[which]) * (1.0 + s)
        kw = {"tgrid": tgrid} if timedep else {}
        pot = SCFPotential(a=0.3, **coeffs, **kw)
        return evaluateRforces(pot, 1.5, 0.1, phi=0.3, t=0.4)

    want = float(force(0.01, numpy))
    fd = (float(force(0.01 + 1e-6, numpy)) - float(force(0.01 - 1e-6, numpy))) / 2e-6
    if backend_name == "jax":
        got = float(jax.jit(lambda s: force(s, jnp))(0.01))
        g = float(jax.grad(lambda s: force(s, jnp))(0.01))
    else:
        s = torch.tensor(0.01, dtype=torch.float64, requires_grad=True)
        out = force(s, torch)
        out.backward()
        got, g = float(out.detach()), float(s.grad)
    assert numpy.fabs(got - want) < 1e-14, (
        f"An SCF with a backend {which} and a numpy other does not match numpy on {backend_name}"
    )
    assert numpy.fabs(g - fd) < 1e-7 * numpy.fabs(fd), (
        f"The derivative of an SCF with respect to a backend {which} does not agree with finite differences on {backend_name}"
    )


###############################################################################
# All three cylindrical forces at once (Potential._evaluate_cyl_forces, which
# the in-backend orbit integration calls): one spherical-force evaluation gives
# exactly the separate Rforce, phitorque and zforce, for array and scalar
# points, static and time-dependent, at a scalar time (the coefficients
# interpolated once for all points) and at per-point times. Array points at a
# scalar time also match numpy point by point.
###############################################################################
@pytest.mark.parametrize("name,pot", CASES + TDEP_CASES, ids=CASE_IDS + TDEP_IDS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_cyl_forces_match_separate(backend_name, name, pot):
    import importlib

    potmod = importlib.import_module("galpy.potential.Potential")
    separate = (
        potmod._evaluateRforces,
        potmod._evaluatephitorques,
        potmod._evaluatezforces,
    )
    tarr = numpy.array([0.37, 1.83, 3.14])
    for R, z, phi, t in (
        (_RS, _ZS, _PHIS, 1.83),
        (_RS, _ZS, _PHIS, tarr),
        (_R0, _Z0, _PHI0, 1.83),
    ):
        R, z, phi, t = (_asarray(backend_name, v) for v in (R, z, phi, t))
        got = potmod._evaluate_cyl_forces(pot, R, z, phi=phi, t=t)
        for g, f in zip(got, separate):
            numpy.testing.assert_array_equal(
                as_numpy(g), as_numpy(f(pot, R, z, phi=phi, t=t))
            )
        if not pot.isNonAxi:  # phi may be left out
            got = potmod._evaluate_cyl_forces(pot, R, z, t=t)
            for g, f in zip(got, separate):
                numpy.testing.assert_array_equal(
                    as_numpy(g), as_numpy(f(pot, R, z, t=t))
                )
    # array points at one scalar time against numpy, point by point
    got = potmod._evaluate_cyl_forces(
        pot,
        _asarray(backend_name, _RS),
        _asarray(backend_name, _ZS),
        phi=_asarray(backend_name, _PHIS),
        t=_asarray(backend_name, 1.83),
    )
    for g, f in zip(got, separate):
        ref = [f(pot, R, z, phi=phi, t=1.83) for R, z, phi in zip(_RS, _ZS, _PHIS)]
        numpy.testing.assert_allclose(as_numpy(g), ref, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("sin", ["none", "zeros", "nonzero"])
def test_tdep_backend_packed_tables(backend_name, sin):
    # A backend time-dependent SCF stores (and differentiates) only the m <= l
    # coefficients' time splines, and no sine table when it is zero: in reverse
    # mode every evaluation's cotangent has the size of the stored tables. The
    # forces are numpy's.
    from galpy.potential import evaluatephitorques, evaluateRforces, evaluatezforces

    rng = numpy.random.default_rng(3)
    N, L = 4, 3
    A = numpy.tril(rng.normal(size=(len(_TDEP_TGRID), N, L, L)) * 0.1)
    A[:, 0, 0, 0] = 1.0
    if sin == "none":
        A = A[..., :1]
    S = {"none": None, "zeros": numpy.zeros_like(A), "nonzero": 0.5 * A}[sin]
    M = A.shape[-1]
    p = SCFPotential(Acos=_asarray(backend_name, A), Asin=S, a=1.2, tgrid=_TDEP_TGRID)
    nkeep = N * sum(min(l + 1, M) for l in range(L))
    assert tuple(p._Acos_c.shape) == (4, len(_TDEP_TGRID) - 1, nkeep)
    assert (p._Asin_c is None) == (sin != "nonzero")
    ref = SCFPotential(Acos=A, Asin=S, a=1.2, tgrid=_TDEP_TGRID)
    for f in (evaluateRforces, evaluatezforces, evaluatephitorques):
        got = f(
            p,
            _asarray(backend_name, _RS),
            _asarray(backend_name, _ZS),
            phi=_asarray(backend_name, _PHIS),
            t=_asarray(backend_name, 1.83),
        )
        want = [f(ref, R, z, phi=phi, t=1.83) for R, z, phi in zip(_RS, _ZS, _PHIS)]
        numpy.testing.assert_allclose(as_numpy(got), want, rtol=1e-11, atol=1e-13)


# The forces and second derivatives on and close to the z axis, where the
# derivatives of the Legendre functions with respect to cos(theta) diverge
@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_z_axis(backend):
    Acos = numpy.tril(numpy.ones((2, 4, 4))) * 0.1
    Acos[0, 0, 0] = 1.0
    pots = [
        SCFPotential(Acos=Acos, Asin=0.5 * numpy.tril(Acos, -1)),
        MultipoleExpansionPotential.from_density(
            lambda R, z, phi=0.0: (
                numpy.exp(-numpy.sqrt(R**2 + z**2 / 0.5))
                * (1 + 0.2 * R * numpy.cos(phi))
            ),
            L=4,
            rgrid=numpy.geomspace(1e-2, 20.0, 101),
        ),
    ]
    R = numpy.array([0.0, 1e-9, 1e-4, 0.0, 0.3])
    z = numpy.array([0.5, 0.5, 0.5, -0.5, 0.2])
    phi = numpy.full(5, 0.3)
    asarray = jnp.asarray if backend == "jax" else torch.as_tensor
    Rb, zb, phib = asarray(R), asarray(z), asarray(phi)
    for pot in pots:
        for name in METHODS[1:-1]:
            func = getattr(pot, name[1:])
            expected = func(R, z, phi=phi)
            assert numpy.all(numpy.isfinite(expected))
            got = [func(Rb, zb, phi=phib), func(Rb[0], zb[0], phi=phib[0])]
            if backend == "jax":
                got.append(jax.jit(lambda R, z, phi: func(R, z, phi=phi))(Rb, zb, phib))
            for g in got:
                numpy.testing.assert_allclose(
                    as_numpy(g),
                    expected if g.ndim else expected[0],
                    atol=1e-9,
                    err_msg=name,
                )
        # and the derivatives of the forces
        for name, arg, deriv in (
            ("Rforce", 0, pot.R2deriv),
            ("zforce", 1, pot.z2deriv),
            ("phitorque", 2, pot.phi2deriv),
        ):
            force = lambda *x: -getattr(pot, name)(x[0], x[1], phi=x[2]).sum()
            if backend == "jax":
                got = jax.grad(force, argnums=arg)(Rb, zb, phib)
            else:
                args = [x.clone().requires_grad_() for x in (Rb, zb, phib)]
                (got,) = torch.autograd.grad(force(*args), args[arg])
            numpy.testing.assert_allclose(
                as_numpy(got), deriv(R, z, phi=phi), atol=1e-9, err_msg=name
            )

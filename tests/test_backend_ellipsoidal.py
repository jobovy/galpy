###############################################################################
# test_backend_ellipsoidal.py: per-family backend tests for the ellipsoidal /
# triaxial potentials (EllipsoidalPotential base + subclasses).
#
# Proves, for the migrated compute methods of each potential:
#   1. numpy / jax / torch produce identical values (rtol=1e-12, atol=1e-14),
#   2. autodiff (jax.grad / torch.autograd) on a migrated scalar potential
#      (_evaluate or, where _evaluate is deferred, _Rforce) matches central
#      finite differences (rtol=1e-5),
#   3. the per-instance numpy quadrature cache is never touched by the traced
#      (jax/torch) path (so autodiff is pure and reentrant).
#
# Scope notes (see the module docstrings / the PR's deferred list):
#   * The Gauss-Legendre quadrature path (glorder set, the default) is migrated;
#     the scipy.integrate fallback (glorder=None) is deferred (Pspecial PR).
#   * TwoPowerTriaxialPotential._psi routes through the backend hyp2f1 (scipy on
#     numpy, pure-backend fallback on jax/torch), so its _evaluate is migrated
#     too; the fallback puts it ~1e-13 (not machine precision) from scipy.
#   * The rotated (zvec/pa) compute path -- _rotate_to_aligned /
#     _rotate_force_back applied to forces, density, and the potential -- is
#     backend-agnostic and is exercised here with explicit rotated instances.
#   * _mass is migrated for the CLOSED-FORM subclasses (PerfectEllipsoid,
#     TriaxialHernquist, TriaxialJaffe, TriaxialNFW); it remains Pspecial-blocked
#     for TwoPowerTriaxial (scipy.special.hyp2f1), TriaxialGaussian
#     (scipy.special.erf), and the generic EllipsoidalPotential / PowerTriaxial
#     base (scipy.integrate.quad), so those are not parametrized below.
#
# Backends that are not installed self-skip, so this is green on numpy alone.
###############################################################################
import warnings

import numpy
import pytest

from galpy.backend import as_numpy
from galpy.potential import (
    PerfectEllipsoidPotential,
    PowerTriaxialPotential,
    TriaxialGaussianPotential,
    TriaxialHernquistPotential,
    TriaxialJaffePotential,
    TriaxialNFWPotential,
    TwoPowerTriaxialPotential,
)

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

# Compute methods migrated for every potential in this family (forces, 2nd
# derivatives, density). All use only the pure-arithmetic _mdens/_mdens_deriv.
COMMON_METHODS = [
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
# _evaluate is migrated for every subclass in this family (every _psi is either
# namespace-clean or routes through the backend special router).
EVAL = ["_evaluate"]

# (name, instance, methods); aligned (default) instances exercise the migrated
# Gauss-Legendre quadrature path.
_CASES = [
    ("Perfect", PerfectEllipsoidPotential(amp=1.3, a=1.5, b=0.9, c=0.7), EVAL),
    ("Gauss", TriaxialGaussianPotential(amp=1.3, sigma=1.5, b=0.9, c=0.7), EVAL),
    ("Power", PowerTriaxialPotential(amp=1.3, alpha=1.2, b=0.9, c=0.7), EVAL),
    ("Hernquist", TriaxialHernquistPotential(amp=1.3, a=1.5, b=0.9, c=0.7), EVAL),
    ("Jaffe", TriaxialJaffePotential(amp=1.3, a=1.5, b=0.9, c=0.7), EVAL),
    ("NFW", TriaxialNFWPotential(amp=1.3, a=1.5, b=0.9, c=0.7), EVAL),
    (
        "TwoPower",
        TwoPowerTriaxialPotential(amp=1.3, a=1.5, alpha=1.5, beta=3.5, b=0.9, c=0.7),
        EVAL,
    ),
    # alpha=2 takes _psi's other (twominusalpha == 0) hyp2f1 branch.
    (
        "TwoPower-alpha2",
        TwoPowerTriaxialPotential(amp=1.3, a=1.5, alpha=2.0, beta=4.0, b=0.9, c=0.7),
        EVAL,
    ),
]

# Rotated (zvec + pa) instances. The rotated compute path (_rotate_to_aligned /
# _rotate_force_back) is backend-agnostic; a prior review flagged it had no
# coverage. Only the forces, density, and (where migrated) potential are defined
# for rotated frames -- the 2nd derivatives raise NotImplementedError -- so the
# rotated cases use a reduced method list.
_ROT_KW = dict(zvec=[0.0, 1.0, 1.0], pa=0.3)
_ROT_METHODS = ["_Rforce", "_zforce", "_phitorque", "_dens"]
_ROT_CASES = [
    (
        "Perfect-rot",
        PerfectEllipsoidPotential(amp=1.3, a=1.5, b=0.9, c=0.7, **_ROT_KW),
        EVAL,
    ),
    (
        "Gauss-rot",
        TriaxialGaussianPotential(amp=1.3, sigma=1.5, b=0.9, c=0.7, **_ROT_KW),
        EVAL,
    ),
    (
        "Power-rot",
        PowerTriaxialPotential(amp=1.3, alpha=1.2, b=0.9, c=0.7, **_ROT_KW),
        EVAL,
    ),
    (
        "Hernquist-rot",
        TriaxialHernquistPotential(amp=1.3, a=1.5, b=0.9, c=0.7, **_ROT_KW),
        EVAL,
    ),
    (
        "Jaffe-rot",
        TriaxialJaffePotential(amp=1.3, a=1.5, b=0.9, c=0.7, **_ROT_KW),
        EVAL,
    ),
    (
        "NFW-rot",
        TriaxialNFWPotential(amp=1.3, a=1.5, b=0.9, c=0.7, **_ROT_KW),
        EVAL,
    ),
    (
        "TwoPower-rot",
        TwoPowerTriaxialPotential(
            amp=1.3, a=1.5, alpha=1.5, beta=3.5, b=0.9, c=0.7, **_ROT_KW
        ),
        EVAL,
    ),
]

# Potentials whose closed-form _mass is migrated to the backend namespace
# (PerfectEllipsoid: atan; TriaxialNFW: log; Hernquist/Jaffe: pure arithmetic).
# The others keep a scipy.special / scipy.integrate _mass (Pspecial-blocked).
_MASS_POTS = [
    pytest.param(PerfectEllipsoidPotential(amp=1.3, a=1.5, b=0.9, c=0.7), id="Perfect"),
    pytest.param(
        TriaxialHernquistPotential(amp=1.3, a=1.5, b=0.9, c=0.7), id="Hernquist"
    ),
    pytest.param(TriaxialJaffePotential(amp=1.3, a=1.5, b=0.9, c=0.7), id="Jaffe"),
    pytest.param(TriaxialNFWPotential(amp=1.3, a=1.5, b=0.9, c=0.7), id="NFW"),
]

# Flatten to (case_id, pot, method) for value-parity parametrization.
_VALUE_PARAMS = []
for _name, _pot, _eval in _CASES:
    for _m in _eval + COMMON_METHODS:
        _VALUE_PARAMS.append(pytest.param(_pot, _m, id=f"{_name}-{_m}"))
# Rotated value-parity params (forces / dens / migrated potential only).
for _name, _pot, _eval in _ROT_CASES:
    for _m in _eval + _ROT_METHODS:
        _VALUE_PARAMS.append(pytest.param(_pot, _m, id=f"{_name}-{_m}"))

# Rotated potentials whose _evaluate is migrated (rotated autodiff check).
_ROT_EVAL_POTS = [
    pytest.param(pot, id=name) for (name, pot, ev) in _ROT_CASES if ev == EVAL
]

_RS = [0.5, 1.0, 2.0]
_ZS = [0.1, 0.2, 0.3]
_PHIS = [0.3, 0.6, 0.9]


def _asarray(backend_name, x, requires_grad=False):
    if backend_name == "numpy":
        return numpy.asarray(x, dtype=float)
    if backend_name == "jax":
        return jnp.asarray(x, dtype=jnp.float64)
    if backend_name == "torch":
        return torch.tensor(x, dtype=torch.float64, requires_grad=requires_grad)


@pytest.mark.parametrize("pot,method", _VALUE_PARAMS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_value_parity(backend_name, pot, method):
    # Reference is always numpy.
    ref = numpy.asarray(
        getattr(pot, method)(
            numpy.asarray(_RS), numpy.asarray(_ZS), numpy.asarray(_PHIS)
        )
    )
    got = as_numpy(
        getattr(pot, method)(
            _asarray(backend_name, _RS),
            _asarray(backend_name, _ZS),
            _asarray(backend_name, _PHIS),
        )
    )
    # TwoPower's _evaluate goes through the hyp2f1 router -- scipy on numpy, the
    # pure-backend fallback on jax/torch -- which agrees to ~1e-13, not to
    # machine precision like the elementary-function _psi of the others.
    rtol = (
        1e-11
        if method == "_evaluate" and isinstance(pot, TwoPowerTriaxialPotential)
        else 1e-12
    )
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-14)


# --- exact analytic-identity gradient checks ----------------------------------
# galpy sign conventions: Rforce=-dPhi/dR, zforce=-dPhi/dz, phitorque=-dPhi/dphi;
# R2deriv=d2Phi/dR2, etc. Under autodiff this gives, for each (lower, var, higher)
# triple below, AD(lower wrt var) == -higher EXACTLY (not just to FD precision):
#
#   AD(_evaluate   wrt R)   == -_Rforce       AD(_Rforce wrt R)   == -_R2deriv
#   AD(_evaluate   wrt z)   == -_zforce       AD(_Rforce wrt z)   == -_Rzderiv
#   AD(_evaluate   wrt phi) == -_phitorque    AD(_Rforce wrt phi) == -_Rphideriv
#   AD(_zforce     wrt z)   == -_z2deriv      AD(_zforce wrt phi) == -_phizderiv
#   AD(_phitorque  wrt phi) == -_phi2deriv
#
# This cross-validates the hand-coded analytic forces and the (phi-dependent)
# triaxial Hessian against autodiff, far more stringently than finite differences
# (these identities replace the now-subsumed FD _evaluate / _Rforce checks).
# Variable name -> positional index into (R, z, phi).
_VAR_IDX = {"R": 0, "z": 1, "phi": 2}

# (lower_method, var, higher_method): AD(lower wrt var) == -higher.
_IDENTITY_PAIRS = [
    ("_evaluate", "R", "_Rforce"),
    ("_evaluate", "z", "_zforce"),
    ("_evaluate", "phi", "_phitorque"),
    ("_Rforce", "R", "_R2deriv"),
    ("_Rforce", "z", "_Rzderiv"),
    ("_Rforce", "phi", "_Rphideriv"),
    ("_zforce", "z", "_z2deriv"),
    ("_zforce", "phi", "_phizderiv"),
    ("_phitorque", "phi", "_phi2deriv"),
]

# Off-axis, off-plane, non-zero-phi smooth point so every derivative (including
# the phi-direction ones, which vanish on axis) is exercised and nonzero.
_R0, _Z0, _PHI0 = 1.3, 0.4, 0.5


def _ad_grad(backend_name, method, var, point):
    """AD gradient of ``method`` (a scalar-returning bound potential method) with
    respect to one of (R, z, phi) at ``point=(R0, z0, phi0)``, as a python float.

    Mirrors the canonical jax.grad / torch.autograd pattern: a fresh leaf tensor
    per backward, scalar output."""
    idx = _VAR_IDX[var]
    if backend_name == "jax":

        def f(v):
            args = [jnp.asarray(point[0]), jnp.asarray(point[1]), jnp.asarray(point[2])]
            args[idx] = v
            return method(*args)

        return float(jax.grad(f)(jnp.asarray(point[idx])))
    # torch: a fresh leaf tensor that requires grad for the chosen variable.
    args = [
        torch.tensor(point[0], dtype=torch.float64),
        torch.tensor(point[1], dtype=torch.float64),
        torch.tensor(point[2], dtype=torch.float64),
    ]
    leaf = torch.tensor(point[idx], dtype=torch.float64, requires_grad=True)
    args[idx] = leaf
    method(*args).backward()
    return float(leaf.grad)


def _method_migrated(name, eval_migrated):
    """Whether ``<name>`` is namespace-migrated (callable on a traced backend).

    Forces, 2nd derivatives, and density depend only on the pure-arithmetic
    _mdens/_mdens_deriv and are migrated for every potential here; _evaluate is
    migrated wherever the potential's _psi is (all of them, currently)."""
    if name == "_evaluate":
        return eval_migrated
    return name in COMMON_METHODS


# Build (pot, lower, var, higher) params for every identity pair whose BOTH
# methods are migrated for that (aligned) potential.
_IDENTITY_PARAMS = []
for _name, _pot, _eval in _CASES:
    _eval_migrated = _eval == EVAL
    for _lower, _var, _higher in _IDENTITY_PAIRS:
        if _method_migrated(_lower, _eval_migrated) and _method_migrated(
            _higher, _eval_migrated
        ):
            _IDENTITY_PARAMS.append(
                pytest.param(
                    _pot, _lower, _var, _higher, id=f"{_name}-{_lower}-d{_var}"
                )
            )


@pytest.mark.parametrize("pot,lower,var,higher", _IDENTITY_PARAMS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_force_and_hessian_identities(backend_name, pot, lower, var, higher):
    # AD(lower wrt var) == -higher, exactly (rtol=1e-9). Both methods share the
    # same Gauss-Legendre quadrature nodes, so autodiff of the lower method
    # reproduces the analytic higher method to round-off, not just FD precision.
    point = (_R0, _Z0, _PHI0)
    ad = _ad_grad(backend_name, getattr(pot, lower), var, point)
    ref = -float(
        getattr(pot, higher)(
            numpy.asarray(_R0), numpy.asarray(_Z0), numpy.asarray(_PHI0)
        )
    )
    numpy.testing.assert_allclose(ad, ref, rtol=1e-9)


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
@pytest.mark.parametrize(
    "pot",
    [
        pytest.param(
            TwoPowerTriaxialPotential(
                amp=1.3, a=1.5, alpha=1.5, beta=3.5, b=0.9, c=0.7
            ),
            id="TwoPower",
        ),
        pytest.param(
            TwoPowerTriaxialPotential(
                amp=1.3, a=1.5, alpha=2.0, beta=4.0, b=0.9, c=0.7
            ),
            id="TwoPower-alpha2",
        ),
    ],
)
def test_twopower_public_call_jit_traceable(pot):
    # The public potential evaluation traces under jax.jit now that _psi uses
    # the backend hyp2f1 router: scipy.special.hyp2f1 called numpy.asarray() on
    # the traced m -> TracerArrayConversionError. Both _psi branches are probed
    # (alpha=2 is the twominusalpha == 0 one), and jit must match eager.
    jitted = jax.jit(lambda R, z, phi: pot(R, z, phi))
    for R0, z0, phi0 in [(1.3, 0.4, 0.5), (0.4, -0.7, 0.0), (3.0, 0.0, 1.2)]:
        got = float(jitted(jnp.asarray(R0), jnp.asarray(z0), jnp.asarray(phi0)))
        ref = float(pot(jnp.asarray(R0), jnp.asarray(z0), jnp.asarray(phi0)))
        numpy.testing.assert_allclose(
            got, ref, rtol=1e-13, err_msg=f"jit TwoPower at ({R0},{z0},{phi0})"
        )


@pytest.mark.parametrize("pot", _MASS_POTS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_mass_value_parity(backend_name, pot):
    # The closed-form _mass (via the public mass()) is migrated for these
    # subclasses; numpy / jax / torch must agree.
    Rs = numpy.asarray([0.5, 1.0, 2.0])
    ref = numpy.asarray(pot.mass(Rs))
    got = as_numpy(pot.mass(_asarray(backend_name, [0.5, 1.0, 2.0])))
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("pot", _MASS_POTS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_mass_grad_vs_finite_difference(backend_name, pot):
    # The migrated closed-form _mass is differentiable; check d mass / dR.
    R0, eps = 1.7, 1e-6

    def m_np(R):
        return float(pot._mass(numpy.asarray(R)))

    fd = (m_np(R0 + eps) - m_np(R0 - eps)) / (2 * eps)
    if backend_name == "jax":
        ad = float(jax.grad(lambda R: pot._mass(R))(jnp.asarray(R0)))
    else:
        R = torch.tensor(R0, dtype=torch.float64, requires_grad=True)
        y = pot._mass(R)
        y.backward()
        ad = float(R.grad)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-5)


@pytest.mark.parametrize("pot", _ROT_EVAL_POTS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_grad_evaluate_rotated_vs_finite_difference(backend_name, pot):
    # Autodiff through the rotated (zvec/pa) potential path vs central FD.
    R0, z0, phi0 = 1.3, 0.4, 0.5
    eps = 1e-6

    def phi_np(R):
        return float(
            pot._evaluate(numpy.asarray(R), numpy.asarray(z0), numpy.asarray(phi0))
        )

    fd = (phi_np(R0 + eps) - phi_np(R0 - eps)) / (2 * eps)
    if backend_name == "jax":
        ad = float(
            jax.grad(lambda R: pot._evaluate(R, jnp.asarray(z0), jnp.asarray(phi0)))(
                jnp.asarray(R0)
            )
        )
    else:
        R = torch.tensor(R0, dtype=torch.float64, requires_grad=True)
        y = pot._evaluate(
            R,
            torch.tensor(z0, dtype=torch.float64),
            torch.tensor(phi0, dtype=torch.float64),
        )
        y.backward()
        ad = float(R.grad)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-5)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_traced_path_does_not_touch_cache(backend_name):
    # The refactored quadrature cache (_force_hash / _cached_F*) must be written
    # ONLY by the numpy path; the traced path must leave self-state untouched so
    # autodiff is pure and reentrant.
    pot = PerfectEllipsoidPotential(amp=1.3, a=1.5, b=0.9, c=0.7)
    assert pot._force_hash is None
    R = _asarray(backend_name, _RS)
    z = _asarray(backend_name, _ZS)
    phi = _asarray(backend_name, _PHIS)
    pot._Rforce(R, z, phi)
    pot._R2deriv(R, z, phi)
    assert pot._force_hash is None
    assert pot._2ndderiv_hash is None


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_numpy_cache_unaffected_by_traced_call(backend_name):
    # A numpy evaluation fills the cache; a subsequent traced call at the same
    # point must not corrupt it, and a later numpy call must reuse the (correct)
    # cached force.
    pot = PerfectEllipsoidPotential(amp=1.3, a=1.5, b=0.9, c=0.7)
    Rn, zn, phin = numpy.asarray(_RS), numpy.asarray(_ZS), numpy.asarray(_PHIS)
    ref_z = numpy.asarray(pot._zforce(Rn, zn, phin))  # fills cache via zforce
    h = pot._force_hash
    # Traced call at the same point.
    pot._Rforce(
        _asarray(backend_name, _RS),
        _asarray(backend_name, _ZS),
        _asarray(backend_name, _PHIS),
    )
    assert pot._force_hash == h  # numpy cache untouched by traced call
    got_z = numpy.asarray(pot._zforce(Rn, zn, phin))  # reuse cache
    numpy.testing.assert_allclose(got_z, ref_z, rtol=1e-14, atol=0.0)


# --- phi anchoring regressions -------------------------------------------------
# The compute methods reset ``phi = 0.0`` (a python float) for axisymmetric
# instances and accept a python-float ``phi``/``t`` from callers; both used to be
# fed straight to ``xp.cos``/``xp.sin``, which torch rejects (TypeError: "cos():
# argument 'input' ... must be Tensor, not float") -- so AXISYMMETRIC instances
# (the default axis ratios of e.g. PerfectEllipsoid / TriaxialNFW) failed under
# torch even with all-tensor (R, z, phi, t) inputs, and every instance failed for
# backend R, z with the (perfectly normal) python-float phi/t. ``_anchor_phi``
# now anchors scalar phi on the input namespace/dtype; these tests pin both
# call patterns for the originally-reported potentials plus a triaxial control.
_ANCHOR_METHODS = EVAL + COMMON_METHODS
_AXI_POTS = [
    pytest.param(PerfectEllipsoidPotential(amp=1.3, a=1.5), id="Perfect-axi"),
    pytest.param(TriaxialNFWPotential(amp=1.3, a=1.5), id="NFW-axi"),
    pytest.param(TriaxialHernquistPotential(amp=1.3, a=1.5), id="Hernquist-axi"),
]
_TRIAX_POTS = [
    pytest.param(PerfectEllipsoidPotential(amp=1.3, a=1.5, b=0.9, c=0.7), id="Perfect"),
    pytest.param(TriaxialNFWPotential(amp=1.3, a=1.5, b=0.9, c=0.7), id="NFW"),
    pytest.param(
        TriaxialHernquistPotential(amp=1.3, a=1.5, b=0.9, c=0.7), id="Hernquist"
    ),
]


@pytest.mark.parametrize("method", _ANCHOR_METHODS)
@pytest.mark.parametrize("pot", _AXI_POTS)
@pytest.mark.parametrize("ndim", [0, 1], ids=["0d", "1d"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_axisymmetric_all_backend_inputs(backend_name, pot, ndim, method):
    # Axisymmetric instance + ALL-backend (R, z, phi, t) inputs: the internal
    # ``phi = 0.0`` reset must not crash torch (regression) and values must
    # match numpy.
    assert not pot.isNonAxi  # the reset branch is what is under test
    R, z, phi, t = (1.1, 0.2, 0.7, 0.3) if ndim == 0 else (_RS, _ZS, _PHIS, _ZS)
    ref = numpy.asarray(
        getattr(pot, method)(
            numpy.asarray(R), numpy.asarray(z), phi=numpy.asarray(phi), t=t
        )
    )
    got = as_numpy(
        getattr(pot, method)(
            _asarray(backend_name, R),
            _asarray(backend_name, z),
            phi=_asarray(backend_name, phi),
            t=_asarray(backend_name, t),
        )
    )
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("method", _ANCHOR_METHODS)
@pytest.mark.parametrize("pot", _TRIAX_POTS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_mixed_backend_Rz_float_phi_t(backend_name, pot, method):
    # Backend R, z with python-float phi and t (the standard galpy calling
    # pattern, e.g. a scalar azimuth for an array of (R, z)): scalar phi must be
    # anchored on the input namespace/dtype, with values matching numpy.
    phi0, t0 = 0.7, 0.3
    ref = numpy.asarray(
        getattr(pot, method)(numpy.asarray(_RS), numpy.asarray(_ZS), phi=phi0, t=t0)
    )
    got = as_numpy(
        getattr(pot, method)(
            _asarray(backend_name, _RS), _asarray(backend_name, _ZS), phi=phi0, t=t0
        )
    )
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


# normalize() does ``numpy.fabs(self.Rforce(1., 0.))`` and ``Rforce`` here returns
# a torch tensor; ``numpy.fabs(<torch tensor>)`` raises numpy 2.0's __array_wrap__
# DeprecationWarning (-W error in CI). That wart is pre-existing and orthogonal to
# the float64-amp anchoring under test, so it is ignored here (not masked globally).
@pytest.mark.filterwarnings(
    "ignore:__array_wrap__ must accept context:DeprecationWarning"
)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_construct_normalize_amp_is_float64(backend_name):
    # During __init__, normalize() issues Rforce(1., 0.) with plain python
    # scalars BEFORE _backend_compatible is set, so the input boundary does not
    # coerce them; under a forced backend the resolved namespace is the backend's
    # and _anchor_phi sees a dtype-less scalar R. It must anchor the scalar phi to
    # galpy's interior float64 -- not e.g. torch's float32 default -- so the
    # computed _amp (and hence every later float64-coordinate evaluation) stays
    # float64. Regression for the 6 oblate/prolate/triaxial Hernquist & Jaffe
    # amp_mult_divide torch failures (the amplitude silently dropped to float32).
    import galpy.backend

    prev = None
    if backend_name == "torch":
        # Reproduce the CI torch job, which (unlike jax's x64) sets no float64
        # default -- so a bare asarray of the scalar phi would land on float32.
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
    try:
        with galpy.backend.use(backend_name, force=True):
            pot = TriaxialHernquistPotential(
                amp=1.3, a=1.5, b=0.9, c=0.7, normalize=1.0
            )
    finally:
        if prev is not None:
            torch.set_default_dtype(prev)
    assert "float64" in str(getattr(pot._amp, "dtype", "")), (
        f"{backend_name}: normalize() produced a non-float64 _amp "
        f"({getattr(pot._amp, 'dtype', None)})"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_anchor_phi_dtypeless_scalar_R_anchors_float64(backend_name):
    # _anchor_phi's dtype-less-R branch: a scalar phi with a plain-python-scalar R
    # (no .dtype) is anchored to the backend's float64 -- galpy's interior
    # precision -- not the backend default (torch's float32). Tested directly on
    # the helper so the branch stays covered regardless of when __init__ sets
    # _backend_compatible: the construction-time normalize() path that used to
    # reach it now coerces R to a typed array first, so it no longer exercises
    # the dtype-less branch. Also pins the numpy short-circuit (returned untouched).
    import galpy.backend
    from galpy.potential.EllipsoidalPotential import _anchor_phi

    prev = None
    if backend_name == "torch":
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)  # worst case: backend default float32
    try:
        with galpy.backend.use(backend_name, force=True):
            xp = galpy.backend.get_namespace()
            out = _anchor_phi(0.0, 1.0, xp)  # R=1. is dtype-less -> anchor to float64
    finally:
        if prev is not None:
            torch.set_default_dtype(prev)
    assert "float64" in str(out.dtype), (
        f"{backend_name}: dtype-less R should anchor phi to float64, got {out.dtype}"
    )
    assert _anchor_phi(0.5, 1.0, numpy) == 0.5  # numpy short-circuit, untouched


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_anchor_phi_numpy_R_anchors_float64(backend_name):
    # Regression: under a forced backend R can arrive as a numpy array/scalar (an
    # un-coerced coordinate in the dxdv/variational path). R.dtype is then a numpy
    # dtype that torch.asarray / jax reject -- _anchor_phi must trust R.dtype only
    # for backend-array R and otherwise anchor phi to xp.float64. Fixes the
    # test_orbit dxdv_3d_c[Triaxial*/PerfectEllipsoid*] TypeError "asarray():
    # argument 'dtype' must be torch.dtype, not numpy.dtypes.Float64DType".
    import galpy.backend
    from galpy.potential.EllipsoidalPotential import _anchor_phi

    with galpy.backend.use(backend_name, force=True):
        xp = galpy.backend.get_namespace()
        for R in (numpy.array([1.0, 2.0]), numpy.float64(1.0)):
            out = _anchor_phi(0.5, R, xp)  # must NOT raise on the numpy dtype
            assert galpy.backend.is_backend_array(out)
            assert "float64" in str(out.dtype)
            assert as_numpy(out) == 0.5


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_anchor_phi_preserves_backend_float32_R(backend_name):
    # A backend float32 R still anchors phi to float32 (input-dtype anchoring);
    # only numpy / dtype-less R falls back to float64. Guards against a naive
    # "just force float64" fix that would silently promote genuine float32 inputs.
    import galpy.backend
    from galpy.potential.EllipsoidalPotential import _anchor_phi

    with galpy.backend.use(backend_name, force=True):
        xp = galpy.backend.get_namespace()
        R32 = xp.asarray([1.0, 2.0], dtype=xp.float32)
        out = _anchor_phi(0.5, R32, xp)
    assert "float32" in str(out.dtype), (
        f"{backend_name}: backend float32 R should anchor phi to float32, got {out.dtype}"
    )


def test_evaluate_xyz_namespace_fallback():
    # _evaluate_xyz infers the backend from its (x,y,z) arguments when called
    # without an explicit ``xp`` (the public _evaluate always passes one, so this
    # exercises the defensive get_namespace fallback). It must match _evaluate.
    pot = PerfectEllipsoidPotential(amp=1.3, a=1.5, b=0.9, c=0.7)
    R, z, phi = 0.7, 0.3, 0.0  # aligned, axisymmetric instance: x=R, y=0, z=z
    x = numpy.asarray(R)
    y = numpy.asarray(0.0)
    zz = numpy.asarray(z)
    got = numpy.asarray(pot._evaluate_xyz(x, y, zz))  # no xp -> get_namespace
    ref = numpy.asarray(
        pot._evaluate(numpy.asarray(R), numpy.asarray(z), numpy.asarray(phi))
    )
    numpy.testing.assert_allclose(got, ref, rtol=1e-14, atol=0.0)


# PowerTriaxial alpha (gap audit R-SHAPE): the alpha == 3 amplitude convention
# is selected, not branched on, under a trace
from backend_param_grad import MODES, assert_param_grad  # noqa: E402


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["Phi", "Rforce", "dens"])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_powertriaxial_alpha_gradient(backend_name, mode, method):
    assert_param_grad(
        backend_name,
        mode,
        lambda **kw: PowerTriaxialPotential(amp=1.3, r1=1.5, b=0.9, c=0.8, **kw),
        {"alpha": 1.4},
        "alpha",
        method,
        [0.9, 0.2, 0.4],
        rtol=1e-8,
    )


def test_powertriaxial_traced_alpha_three_keeps_its_amplitude():
    if jax is None:  # pragma: no cover
        pytest.skip("jax not installed")
    npot = PowerTriaxialPotential(amp=1.3, r1=1.5, alpha=3.0, b=0.9, c=0.8)
    got = jax.jit(
        lambda al: PowerTriaxialPotential(amp=1.3, r1=1.5, alpha=al, b=0.9, c=0.8)._amp
    )(jnp.asarray(3.0))
    assert float(got) == npot._amp


# Axis ratios and orientation (gap audit R-ROT): b, c, pa and zvec enter the
# GL node factors and the rotation on the backend, so their gradients exist in
# data and forced mode, under jit/vmap and on torch. b = 1 and pa = 0 with a
# differentiated parameter keep the triaxial/rotated path (the aligned or
# axisymmetric shortcut has no b or pa to differentiate).

_TRIAX_COORDS = [0.9, 0.2, 0.4]


def _tnfw(**kw):
    return TriaxialNFWPotential(amp=1.3, a=2.0, **kw)


def _tnfw_zvec(zx, **kw):
    return TriaxialNFWPotential(amp=1.3, a=2.0, b=0.9, c=0.8, zvec=[zx, 0.1, 1.0], **kw)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "build,params,name,method",
    [
        (_tnfw, {"b": 0.9, "c": 0.8}, "b", "Phi"),
        (_tnfw, {"b": 0.9, "c": 0.8}, "c", "Rforce"),
        (_tnfw, {"b": 1.0, "c": 0.8}, "b", "phitorque"),
        (_tnfw, {"b": 0.9, "c": 0.8, "pa": 0.3}, "pa", "Phi"),
        (_tnfw, {"b": 0.9, "c": 0.8, "pa": 0.0}, "pa", "zforce"),
        (_tnfw_zvec, {"zx": 0.2, "pa": 0.3}, "zx", "Phi"),
        (_tnfw_zvec, {"zx": 0.2}, "zx", "Rforce"),
        (
            lambda **kw: PerfectEllipsoidPotential(amp=1.3, a=2.0, **kw),
            {"b": 0.9, "c": 0.8},
            "c",
            "Phi",
        ),
        (
            lambda **kw: TriaxialGaussianPotential(amp=1.3, sigma=2.0, **kw),
            {"b": 0.9, "c": 0.8},
            "b",
            "zforce",
        ),
        (
            lambda **kw: PowerTriaxialPotential(amp=1.3, alpha=1.4, **kw),
            {"b": 0.9, "c": 0.8},
            "c",
            "Phi",
        ),
    ],
    ids=[
        "TNFW-db-Phi",
        "TNFW-dc-Rforce",
        "TNFW-b1-db-phitorque",
        "TNFW-dpa-Phi",
        "TNFW-pa0-dpa-zforce",
        "TNFW-dzvec-Phi",
        "TNFW-dzvec-Rforce",
        "PerfectEllipsoid-dc-Phi",
        "TriaxialGaussian-db-zforce",
        "PowerTriaxial-dc-Phi",
    ],
)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_triaxial_shape_and_orientation_gradient(
    backend_name, mode, build, params, name, method
):
    assert_param_grad(
        backend_name, mode, build, params, name, method, _TRIAX_COORDS, rtol=1e-8
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_triaxial_backend_rotation_matches_numpy(backend_name):
    xp = jnp if backend_name == "jax" else torch
    kw = {"b": 0.9, "c": 0.8, "zvec": [0.2, 0.1, 1.0]}
    npot = TriaxialNFWPotential(amp=1.3, a=2.0, pa=0.3, **kw)
    bpot = TriaxialNFWPotential(
        amp=1.3, a=2.0, pa=xp.asarray(0.3, dtype=xp.float64), **kw
    )
    numpy.testing.assert_allclose(as_numpy(bpot._rot), npot._rot, rtol=0, atol=1e-15)
    for m in ("__call__", "Rforce", "zforce", "phitorque", "dens"):
        R, z, phi = (xp.asarray(v, dtype=xp.float64) for v in (0.9, 0.2, 0.4))
        numpy.testing.assert_allclose(
            as_numpy(getattr(bpot, m)(R, z, phi)),
            getattr(npot, m)(0.9, 0.2, 0.4),
            rtol=1e-13,
            err_msg=m,
        )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_perfectellipsoid_oblate_delta_gradient(backend_name):
    # the oblate (b = 1) perfect ellipsoid's Staeckel delta = a sqrt(1 - c^2),
    # differentiable in c (eagerly: under jit c < 1 is unknown, so no delta)
    c0, a0 = 0.6, 2.0
    ref = -a0 * c0 / numpy.sqrt(1.0 - c0**2)
    if backend_name == "jax":
        f = lambda c: PerfectEllipsoidPotential(a=a0, b=1.0, c=c)._delta  # noqa: E731
        got = [float(jax.grad(f)(jnp.asarray(c0)))]
    else:
        c = torch.tensor(c0, dtype=torch.float64, requires_grad=True)
        (g,) = torch.autograd.grad(
            PerfectEllipsoidPotential(a=a0, b=1.0, c=c)._delta, c
        )
        got = [float(g)]
    numpy.testing.assert_allclose(got, ref, rtol=1e-14)


# Quadrature nodes adapted to the central slope and the flattening


@pytest.mark.skipif(jax is None, reason="jax not installed")
@pytest.mark.parametrize("method", ["Rforce", "z2deriv"])
def test_quadrature_nodes_traced_parameters(method):
    # the nodes for b, c, and alpha that are not known are those on numpy: a
    # steep and flattened potential, a shallow one, and one at the overflow limit
    params = numpy.array([[0.8, 0.05, 2.5], [1.3, 1.2, 0.7], [0.9, 0.7, 2.95]])
    x = tuple(jnp.asarray(c) for c in _TRIAX_COORDS)

    def f(q, x=x):
        pot = PowerTriaxialPotential(alpha=q[2], b=q[0], c=q[1])
        return getattr(pot, method)(x[0], x[1], phi=x[2])

    ref = [f(q, x=tuple(_TRIAX_COORDS)) for q in params]
    numpy.testing.assert_allclose(jax.vmap(f)(jnp.asarray(params)), ref, rtol=1e-12)
    numpy.testing.assert_allclose(
        jax.jit(f)(jnp.asarray(params[0])), ref[0], rtol=1e-12
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("method", ["Rforce", "z2deriv"])
def test_gaussian_quadrature_nodes_traced_parameters(backend_name, method):
    # the same for a Gaussian, whose nodes only depend on b and c for axis
    # ratios below 0.2; and the derivative with respect to c, far outside it
    if backend_name == "jax":
        asarr, vmap, grad = jnp.asarray, jax.vmap, jax.grad
    else:
        asarr = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
        vmap, grad = torch.func.vmap, torch.func.grad
    params = numpy.array([[0.8, 0.05], [0.9, 0.6], [1.0, 1.0], [0.1, 1.4]])

    def f(b, c, R, z):
        pot = TriaxialGaussianPotential(sigma=0.1, b=b, c=c)
        return getattr(pot, method)(R, z, phi=0.4)

    for R, z in [(0.05, 0.02), (1.5, 0.4)]:
        ref = [f(b, c, R, z) for b, c in params]
        got = vmap(lambda q: f(q[0], q[1], asarr(R), asarr(z)))(asarr(params))
        numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-9)
        h = 1e-4
        fd = [
            (f(b, c * (1.0 + h), R, z) - f(b, c * (1.0 - h), R, z)) / (2.0 * c * h)
            for b, c in params
        ]
        got = vmap(
            grad(lambda c, b: f(b, c, asarr(R), asarr(z))),
        )(asarr(params[:, 1]), asarr(params[:, 0]))
        numpy.testing.assert_allclose(as_numpy(got), fd, rtol=1e-5)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("kwargs", [{}, {"zvec": [0.3, -0.5, 0.8], "pa": 0.3}])
def test_gaussian_far(backend_name, kwargs):
    # Far outside a Gaussian, where the integrals only cover the range in which
    # the density contributes, together with positions inside: values, and the
    # derivatives with respect to the position, sigma, b, and c
    if backend_name == "jax":
        asarr, jit, jac = jnp.asarray, jax.jit, jax.jacfwd
    else:
        asarr = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
        jit = lambda f: torch.compile(f, backend="eager")  # noqa: E731

        def jac(func):
            def jacobian(v):
                with warnings.catch_warnings():
                    # torch-internal, under -W error: the first jvp loads its
                    # decompositions with torch.jit.script, which warns on
                    # Python 3.14
                    warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
                    return torch.func.jacfwd(func)(v)

            return jacobian

    # with the power of 1/r of each for a point mass, for the scale
    names = {"__call__": 1, "Rforce": 2, "zforce": 2, "phitorque": 1}
    if not kwargs:
        names |= {"R2deriv": 3, "z2deriv": 3, "Rzderiv": 3}
        names |= {"phi2deriv": 1, "Rphideriv": 2, "phizderiv": 2}
    r = numpy.array([0.5, 8.0, 9.5, 30.0, 3e3, 1e6])
    R, z, phi = r * numpy.cos(0.6), r * numpy.sin(0.6), 0.4 + 0.0 * r
    params = numpy.array([1.0, 0.8, 0.3])

    def f(name, p, R, z, phi):
        pot = TriaxialGaussianPotential(sigma=p[0], b=p[1], c=p[2], **kwargs)
        return getattr(pot, name)(R, z, phi=phi)

    bR, bz, bphi, bparams = map(asarr, (R, z, phi, params))
    for name, power in names.items():
        ref = f(name, params, R, z, phi)
        scale = numpy.maximum(r, 1.0) ** -power
        for wrap in (lambda f: f, jit):
            got = wrap(lambda R, z, phi: f(name, params, R, z, phi))(bR, bz, bphi)
            assert numpy.all(numpy.fabs(as_numpy(got) - ref) < 1e-11 * scale), name
        # scalar positions
        got = f(name, params, bR[4], bz[4], bphi[4])
        assert numpy.fabs(as_numpy(got) - ref[4]) < 1e-11 * scale[4], name
    # forces as derivatives of the potential
    dR = as_numpy(jac(lambda s: f("__call__", params, bR + s, bz, bphi))(asarr(0.0)))
    numpy.testing.assert_allclose(-dR, f("Rforce", params, R, z, phi), rtol=1e-9)
    # parameters, against finite differences
    h = 1e-4
    for name in ("__call__", "Rforce", "zforce"):
        got = as_numpy(jac(lambda p: f(name, p, bR, bz, bphi))(bparams))
        fd = numpy.stack(
            [
                (f(name, params + d, R, z, phi) - f(name, params - d, R, z, phi))
                / (2.0 * h)
                for d in h * numpy.eye(3)
            ],
            axis=-1,
        )
        value = numpy.fabs(f(name, params, R, z, phi))[:, None]
        assert numpy.all(numpy.fabs(got - fd) < 1e-6 * value), name


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize(
    "pot",
    [
        TriaxialNFWPotential(a=2.0, b=0.8, c=0.6),
        TriaxialJaffePotential(a=2.0, b=0.8, c=0.6),
        PowerTriaxialPotential(alpha=2.5, b=0.8, c=0.6),
        TriaxialGaussianPotential(sigma=2.0, b=0.8, c=0.05),
    ],
)
def test_float32_accurate_and_no_overflow(backend_name, pot):
    # float32 has nodes less close to the center: the potential and forces have
    # float32 accuracy, and the derivatives of second derivatives are finite
    R, z, phi = 0.01, 0.002, 0.3
    asf32 = (
        (lambda v: jnp.asarray(v, dtype=jnp.float32))
        if backend_name == "jax"
        else (lambda v: torch.tensor(v, dtype=torch.float32))
    )
    grad = jax.grad if backend_name == "jax" else torch.func.grad
    for name in ["__call__", "Rforce", "zforce"]:
        out = getattr(pot, name)(asf32(R), asf32(z), phi=asf32(phi))
        assert "float32" in str(out.dtype)
        numpy.testing.assert_allclose(
            as_numpy(out), getattr(pot, name)(R, z, phi=phi), rtol=1e-6
        )
    for name in ["Rforce", "R2deriv", "z2deriv"]:
        deriv = grad(lambda q: getattr(pot, name)(q, asf32(z), phi=asf32(phi)))(
            asf32(R)
        )
        assert numpy.isfinite(as_numpy(deriv))


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_twopower_alpha2_small_radii(backend_name):
    # the potential for alpha = 2 where hyp2f1 overflows, and its derivatives
    # with respect to radius (the force) and beta
    asarr = (
        jnp.asarray
        if backend_name == "jax"
        else (lambda v: torch.tensor(v, dtype=torch.float64))
    )
    grad = jax.grad if backend_name == "jax" else torch.func.grad

    def phi(R, beta):
        return TwoPowerTriaxialPotential(a=1.5, alpha=2.0, beta=beta)(R, asarr(0.0))

    ref = TriaxialJaffePotential(a=1.5)
    for R in [1e-9, 1e-3]:
        numpy.testing.assert_allclose(
            as_numpy(phi(asarr(R), 4.0)), ref(R, 0.0), rtol=1e-11
        )
        numpy.testing.assert_allclose(
            as_numpy(grad(phi)(asarr(R), 4.0)), -ref.Rforce(R, 0.0), rtol=1e-9
        )
        deriv = as_numpy(grad(lambda b: phi(asarr(R), b))(asarr(4.0)))
        fd = (phi(R, 4.0 + 1e-4) - phi(R, 4.0 - 1e-4)) / 2e-4
        numpy.testing.assert_allclose(deriv, as_numpy(fd), rtol=1e-6)

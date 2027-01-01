###############################################################################
# test_backend_disk.py: backend-agnostic tests for the analytic disk / simple
# potential family (P2.2).
#
# For each migrated potential and each migrated compute method, this proves:
#   1. numpy / jax / torch produce identical values (rtol=1e-12, atol=1e-14),
#   2. autodiff (jax.grad / torch.autograd) of _evaluate (or _force, for the
#      one-dimensional linearPotentials) matches central finite differences.
#
# Backends that are not installed self-skip, so this is green on numpy alone.
###############################################################################
import numpy
import pytest
from backend_jit_helpers import assert_jit_matches_eager

from galpy.backend import as_numpy
from galpy.potential import (
    DoubleExponentialDiskPotential,
    FlattenedPowerPotential,
    IsothermalDiskPotential,
    KGPotential,
    KuzminDiskPotential,
    MiyamotoNagaiPotential,
    PotentialError,
    RazorThinExponentialDiskPotential,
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

# DoubleExponentialDisk integrates over the wavenumber, on jax and torch with the
# same nodes as numpy
_DEXP = DoubleExponentialDiskPotential(amp=1.3, hr=0.4, hz=0.1)

# --- 3D potentials: (R,z) signature ------------------------------------------
# Each entry: (instance, [migrated methods]).
_POTS_3D = [
    (
        MiyamotoNagaiPotential(amp=1.3, a=0.8, b=0.3),
        [
            "_evaluate",
            "_Rforce",
            "_zforce",
            "_dens",
            "_R2deriv",
            "_z2deriv",
            "_Rzderiv",
        ],
    ),
    # a == 0 exercises the special-case branch in MiyamotoNagaiPotential.
    (
        MiyamotoNagaiPotential(amp=0.9, a=0.0, b=0.6),
        [
            "_evaluate",
            "_Rforce",
            "_zforce",
            "_dens",
            "_R2deriv",
            "_z2deriv",
            "_Rzderiv",
        ],
    ),
    (
        KuzminDiskPotential(amp=1.2, a=0.7),
        [
            "_evaluate",
            "_Rforce",
            "_zforce",
            "_R2deriv",
            "_z2deriv",
            "_Rzderiv",
            "_surfdens",
        ],
    ),
    (
        FlattenedPowerPotential(amp=1.1, alpha=0.5, q=0.9),
        ["_evaluate", "_Rforce", "_zforce", "_R2deriv", "_z2deriv", "_dens"],
    ),
    # alpha == 0 exercises the LogarithmicHalo-like branch (uses xp.log).
    (
        FlattenedPowerPotential(amp=1.1, alpha=0.0, q=0.85),
        ["_evaluate", "_Rforce", "_zforce", "_R2deriv", "_z2deriv", "_dens"],
    ),
    # _surfdens is array-capable; _evaluate / _Rforce / _zforce / _R2deriv are
    # scalar-only (the z==0 / R<10 branches) and get a dedicated scalar block
    # below. All now route the Bessel functions through the backend special
    # router (i0/i1/k0/k1) with an I_2 recurrence in _R2deriv.
    (RazorThinExponentialDiskPotential(amp=1.0, hr=0.4), ["_surfdens"]),
    (_DEXP, ["_evaluate", "_dens", "_surfdens"]),
]
_POT3D_IDS = [f"{type(p).__name__}-{i}" for i, (p, _) in enumerate(_POTS_3D)]

_RS = [0.5, 1.0, 2.0]
_ZS = [0.1, 0.2, 0.3]

# --- 1D linearPotentials: (x) signature --------------------------------------
_POTS_1D = [
    IsothermalDiskPotential(amp=1.0, sigma=0.2),
    KGPotential(amp=1.0, K=1.15, F=0.03, D=1.8),
]
_POT1D_IDS = [type(p).__name__ for p in _POTS_1D]
_XS = [0.3, 0.7, 1.4]


def _asarray(backend_name, x, requires_grad=False):
    if backend_name == "numpy":
        return numpy.asarray(x, dtype=float)
    if backend_name == "jax":
        return jnp.asarray(x, dtype=jnp.float64)
    if backend_name == "torch":
        return torch.tensor(x, dtype=torch.float64, requires_grad=requires_grad)


# --- value parity ------------------------------------------------------------
def _iter_3d_cases():
    for (pot, methods), pid in zip(_POTS_3D, _POT3D_IDS):
        for method in methods:
            yield pytest.param(pot, method, id=f"{pid}-{method}")


@pytest.mark.parametrize("pot,method", list(_iter_3d_cases()))
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_value_parity_3d(backend_name, pot, method):
    ref = numpy.asarray(getattr(pot, method)(numpy.asarray(_RS), numpy.asarray(_ZS)))
    got = as_numpy(
        getattr(pot, method)(_asarray(backend_name, _RS), _asarray(backend_name, _ZS))
    )
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("pot", _POTS_1D, ids=_POT1D_IDS)
@pytest.mark.parametrize("method", ["_evaluate", "_force"])
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_value_parity_1d(backend_name, pot, method):
    ref = numpy.asarray(getattr(pot, method)(numpy.asarray(_XS)))
    got = as_numpy(getattr(pot, method)(_asarray(backend_name, _XS)))
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


# --- autodiff vs finite difference -------------------------------------------
# Only potentials whose _evaluate is migrated (not RazorThin, whose _evaluate
# still uses scipy.special).
_GRAD_POTS_3D = [(p, ms) for (p, ms) in _POTS_3D if "_evaluate" in ms]
_GRAD3D_IDS = [f"{type(p).__name__}-{i}" for i, (p, _) in enumerate(_GRAD_POTS_3D)]


@pytest.mark.parametrize("pot", [p for p, _ in _GRAD_POTS_3D], ids=_GRAD3D_IDS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_grad_evaluate_vs_finite_difference_3d(backend_name, pot):
    # Independent FD cross-check of the migrated _evaluate gradient. The exact
    # analytic identity AD(_evaluate)==-_Rforce is asserted (far more tightly) in
    # test_force_hessian_identities_3d; this FD test additionally catches a latent
    # bug shared by BOTH the gradient and the hand-coded _Rforce (which the
    # analytic identity alone could not detect).
    R0, z0 = 1.3, 0.4
    eps = 1e-6

    def phi_np(R):
        return float(pot._evaluate(numpy.asarray(R), numpy.asarray(z0)))

    fd = (phi_np(R0 + eps) - phi_np(R0 - eps)) / (2 * eps)
    if backend_name == "jax":
        ad = float(
            jax.grad(lambda R: pot._evaluate(R, jnp.asarray(z0)))(jnp.asarray(R0))
        )
    else:
        R = torch.tensor(R0, dtype=torch.float64, requires_grad=True)
        y = pot._evaluate(R, torch.tensor(z0, dtype=torch.float64))
        y.backward()
        ad = float(R.grad)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-5)


@pytest.mark.parametrize("pot", _POTS_1D, ids=_POT1D_IDS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_grad_evaluate_vs_finite_difference_1d(backend_name, pot):
    x0 = 0.9
    eps = 1e-6

    def phi_np(x):
        return float(pot._evaluate(numpy.asarray(x)))

    fd = (phi_np(x0 + eps) - phi_np(x0 - eps)) / (2 * eps)
    if backend_name == "jax":
        ad = float(jax.grad(lambda x: pot._evaluate(x))(jnp.asarray(x0)))
    else:
        x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
        pot._evaluate(x).backward()
        ad = float(x.grad)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-5)


# --- _mass parity + grad (R-only signature) ----------------------------------
# _mass(R, z=None) is migrated to xp for these potentials.
_MASS_POTS = [
    KuzminDiskPotential(amp=1.2, a=0.7),
    RazorThinExponentialDiskPotential(amp=1.0, hr=0.4),
]
_MASS_IDS = [type(p).__name__ for p in _MASS_POTS]
_MASS_RS = [0.3, 1.0, 2.5]


@pytest.mark.parametrize("pot", _MASS_POTS, ids=_MASS_IDS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_mass_value_parity(backend_name, pot):
    ref = numpy.asarray(pot._mass(numpy.asarray(_MASS_RS)))
    got = as_numpy(pot._mass(_asarray(backend_name, _MASS_RS)))
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("pot", _MASS_POTS, ids=_MASS_IDS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_mass_grad_vs_finite_difference(backend_name, pot):
    R0 = 1.3
    eps = 1e-6
    fd = (
        float(pot._mass(numpy.asarray(R0 + eps)))
        - float(pot._mass(numpy.asarray(R0 - eps)))
    ) / (2 * eps)
    if backend_name == "jax":
        ad = float(jax.grad(lambda R: pot._mass(R))(jnp.asarray(R0)))
    else:
        R = torch.tensor(R0, dtype=torch.float64, requires_grad=True)
        pot._mass(R).backward()
        ad = float(R.grad)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-5)


# --- singular-point parity for rewritten branches ----------------------------
# KuzminDisk's |z| kink (z == 0): _zforce / _Rzderiv / _z2deriv use xp.sign /
# xp.abs and must agree across backends exactly at z == 0.
@pytest.mark.parametrize("method", ["_zforce", "_Rzderiv", "_z2deriv"])
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_kuzmin_zkink_at_zero(backend_name, method):
    pot = KuzminDiskPotential(amp=1.2, a=0.7)
    R = [0.5, 1.0, 2.0]
    z = [0.0, 0.0, 0.0]
    ref = numpy.asarray(getattr(pot, method)(numpy.asarray(R), numpy.asarray(z)))
    got = as_numpy(
        getattr(pot, method)(_asarray(backend_name, R), _asarray(backend_name, z))
    )
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


# MiyamotoNagai a == 0 (and the a == 0, b == 0, z == 0 triple-singular point):
# the a == 0 config branch must be finite and identical across backends, even
# at the b == 0, z == 0 point that 0/0-poisons the general formula.
@pytest.mark.parametrize(
    "method", ["_zforce", "_dens", "_z2deriv", "_Rzderiv", "_Rforce", "_evaluate"]
)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_miyamoto_a0_branch_parity(backend_name, method):
    pot = MiyamotoNagaiPotential(amp=0.9, a=0.0, b=0.6)
    R = [0.5, 1.0, 2.0]
    z = [0.0, 0.1, 0.3]
    ref = numpy.asarray(getattr(pot, method)(numpy.asarray(R), numpy.asarray(z)))
    got = as_numpy(
        getattr(pot, method)(_asarray(backend_name, R), _asarray(backend_name, z))
    )
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("method", ["_zforce", "_Rzderiv"])
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_miyamoto_a0_b0_z0_finite(backend_name, method):
    # a == 0, b == 0, z == 0: the simplified branch avoids the general formula's
    # 0/0 (asqrtbz / sqrtbz) and must be finite and identical across backends.
    pot = MiyamotoNagaiPotential(amp=0.9, a=0.0, b=0.0)
    R = [0.5, 1.0, 2.0]
    z = [0.0, 0.0, 0.0]
    ref = numpy.asarray(getattr(pot, method)(numpy.asarray(R), numpy.asarray(z)))
    got = as_numpy(
        getattr(pot, method)(_asarray(backend_name, R), _asarray(backend_name, z))
    )
    assert numpy.all(numpy.isfinite(ref))
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


###############################################################################
# Analytic-identity autodiff checks. galpy's sign conventions are
#   Rforce = -dPhi/dR,  zforce = -dPhi/dz;  R2deriv = d^2Phi/dR^2, etc.
# so under autodiff (exact to ~1e-9, unlike finite differences ~1e-5):
#   AD(_evaluate wrt R) == -_Rforce      AD(_evaluate wrt z) == -_zforce
#   AD(_Rforce  wrt R) == -_R2deriv      AD(_Rforce  wrt z) == -_Rzderiv
#   AD(_zforce  wrt z) == -_z2deriv
# This cross-validates the hand-coded forces / 2nd-derivatives, not just the AD
# plumbing. These disk potentials are axisymmetric, so phi-direction pairs are
# absent from their method lists. A pair is checked only when BOTH of its
# methods are migrated for that potential: FlattenedPowerPotential's _Rzderiv is
# the base-class numerical derivative (not migrated / not listed), so its
# (_Rforce wrt z) pair is correctly skipped rather than checked.
###############################################################################
_R, _Z = 0, 1
_ID_PAIRS_2D = [
    ("_evaluate", _R, "_Rforce", "R"),
    ("_evaluate", _Z, "_zforce", "z"),
    ("_Rforce", _R, "_R2deriv", "R"),
    ("_Rforce", _Z, "_Rzderiv", "z"),
    ("_zforce", _Z, "_z2deriv", "z"),
]


def _grad_wrt(backend_name, fn, *args, argnum=0):
    # AD of scalar-valued fn(*args) wrt args[argnum]. Mirrors the pilot:
    # jax.grad for jax; a fresh leaf tensor + scalar backward() for torch.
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
    out.backward()  # backward() needs a scalar output; all args here are scalars
    return float(leaf.grad)


# Iterate over every 3D potential with its migrated-method list; gate each pair
# on both methods being present. KuzminDisk has a |z| kink at z == 0, so the
# smooth identity point keeps z0 != 0 (as the existing tests do).
_ID_POTS_3D = [(p, ms) for (p, ms) in _POTS_3D]
_ID3D_IDS = [f"{type(p).__name__}-{i}" for i, (p, _) in enumerate(_ID_POTS_3D)]


@pytest.mark.parametrize("pot,methods", _ID_POTS_3D, ids=_ID3D_IDS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_force_hessian_identities_3d(backend_name, pot, methods):
    # For EVERY identity pair where both methods are migrated for this potential,
    # AD(lower wrt var) == -higher, exact to rtol=1e-9. Skip when no pair is
    # complete (e.g. DoubleExponentialDisk lists only its array-capable methods
    # here; its scalar-only force/Hessian identities are checked in
    # test_doubleexp_force_hessian_identities below).
    if not any(
        lower in methods and higher in methods for lower, _, higher, _ in _ID_PAIRS_2D
    ):
        pytest.skip("no complete identity pair among the migrated methods")
    R0, z0 = 1.3, 0.4
    n_checked = 0
    for lower, argnum, higher, vn in _ID_PAIRS_2D:
        if lower not in methods or higher not in methods:
            continue
        ad = _grad_wrt(
            backend_name,
            lambda R, z, _l=lower: getattr(pot, _l)(R, z),
            R0,
            z0,
            argnum=argnum,
        )
        ref = -float(getattr(pot, higher)(R0, z0))
        numpy.testing.assert_allclose(
            ad,
            ref,
            rtol=1e-9,
            err_msg=f"{type(pot).__name__}: AD({lower}/{vn})==-{higher}",
        )
        n_checked += 1
    assert n_checked > 0, f"no identity pairs exercised for {type(pot).__name__}"


# --- 1D linearPotential force identity ----------------------------------------
# AD(_evaluate wrt x) == -_force for the 1D IsothermalDisk / KG potentials.
@pytest.mark.parametrize("pot", _POTS_1D, ids=_POT1D_IDS)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_force_identity_1d(backend_name, pot):
    x0 = 0.9
    ad = _grad_wrt(backend_name, lambda x: pot._evaluate(x), x0)
    ref = -float(pot._force(x0))
    numpy.testing.assert_allclose(ad, ref, rtol=1e-9)


###############################################################################
# DoubleExponentialDiskPotential: dedicated tests for the scalar-only
# (check_potential_inputs_not_arrays) Ogata-quadrature methods. These need
# explicit positional phi/t (the decorator's wrapper takes them positionally)
# and 0-d backend arrays, so they don't fit the array-grid CASES tables above.
###############################################################################
_DEXP_SCALAR_METHODS = ["_Rforce", "_zforce", "_R2deriv", "_z2deriv", "_Rzderiv"]
# Points include z < 0 and z == 0 (the odd-in-z +-1.0 sign factor of
# _zforce/_Rzderiv) on top of generic ones.
_DEXP_POINTS = [(0.5, 0.1), (1.0, 0.2), (2.0, -0.3), (1.3, 0.0), (0.7, 0.4)]


@pytest.mark.parametrize("method", _DEXP_SCALAR_METHODS)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_doubleexp_scalar_value_parity(backend_name, method):
    for R0, z0 in _DEXP_POINTS:
        ref = numpy.asarray(getattr(_DEXP, method)(R0, z0, 0.0, 0.0))
        got = as_numpy(
            getattr(_DEXP, method)(
                _asarray(backend_name, R0), _asarray(backend_name, z0), 0.0, 0.0
            )
        )
        numpy.testing.assert_allclose(
            got,
            ref,
            rtol=1e-12,
            atol=1e-14,
            err_msg=f"DoubleExponentialDisk.{method} at (R,z)=({R0},{z0}) "
            f"({backend_name})",
        )


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_doubleexp_evaluate_zero_point(backend_name):
    # The potential at the center, also as an entry of an array evaluation
    ref = float(_DEXP._evaluate(0.0, 0.0))
    got = float(
        as_numpy(
            _DEXP._evaluate(_asarray(backend_name, 0.0), _asarray(backend_name, 0.0))
        )
    )
    numpy.testing.assert_allclose(got, ref, rtol=1e-15)
    gotarr = as_numpy(
        _DEXP._evaluate(
            _asarray(backend_name, [0.0, 1.0]), _asarray(backend_name, [0.0, 0.2])
        )
    )
    refarr = numpy.asarray(
        _DEXP._evaluate(numpy.asarray([0.0, 1.0]), numpy.asarray([0.0, 0.2]))
    )
    numpy.testing.assert_allclose(gotarr, refarr, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_doubleexp_force_hessian_identities(backend_name):
    # Same identity battery as test_force_hessian_identities_3d, with the
    # explicit positional phi/t; ALL pairs hold to machine precision. A
    # negative-z point exercises the +-1.0 odd-in-z factor under autodiff.
    for R0, z0 in [(1.3, 0.4), (1.3, -0.4)]:
        n_checked = 0
        for lower, argnum, higher, vn in _ID_PAIRS_2D:
            ad = _grad_wrt(
                backend_name,
                lambda R, z, _l=lower: getattr(_DEXP, _l)(R, z, 0.0, 0.0),
                R0,
                z0,
                argnum=argnum,
            )
            ref = -float(getattr(_DEXP, higher)(R0, z0, 0.0, 0.0))
            numpy.testing.assert_allclose(
                ad,
                ref,
                rtol=1e-9,
                err_msg=f"DoubleExponentialDisk: AD({lower}/{vn})==-{higher} "
                f"at (R,z)=({R0},{z0})",
            )
            n_checked += 1
        assert n_checked == len(_ID_PAIRS_2D)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_doubleexp_grad_z_vs_finite_difference(backend_name):
    # FD cross-check of d(_evaluate)/dz (the R-gradient is FD-checked by
    # test_grad_evaluate_vs_finite_difference_3d); catches a latent bug shared
    # by both the AD gradient and the hand-coded _zforce.
    R0, z0 = 1.3, 0.4
    eps = 1e-6
    fd = (
        float(_DEXP._evaluate(numpy.asarray(R0), numpy.asarray(z0 + eps)))
        - float(_DEXP._evaluate(numpy.asarray(R0), numpy.asarray(z0 - eps)))
    ) / (2 * eps)
    ad = _grad_wrt(backend_name, lambda R, z: _DEXP._evaluate(R, z), R0, z0, argnum=1)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-5)


###############################################################################
# DoubleExponentialDiskPotential with a differentiated hr / hz / amp: the
# constructor's analytic Phi(0,0) runs on the parameter's namespace, and at
# float coordinates the parameter's namespace is the data. vs a converged
# central difference on the numpy path.
###############################################################################
_DEXP_PARAMS = {"hr": 0.4, "hz": 0.1, "amp": 1.3}
_DEXP_PUBLIC = [
    "__call__",
    "Rforce",
    "zforce",
    "dens",
    "surfdens",
    "R2deriv",
    "z2deriv",
    "Rzderiv",
]
_DEXP_PGRAD_MODES = (["grad", "jit_grad", "vmap"] if "jax" in BACKENDS else []) + (
    ["torch", "torch_coords"] if "torch" in BACKENDS else []
)


def _dexp_param_eval(par, v, method, R, z, normalize=False):
    kw = dict(_DEXP_PARAMS, normalize=normalize)
    kw[par] = v
    pot = DoubleExponentialDiskPotential(**kw)
    return getattr(pot, method)(R, z, use_physical=False)


@pytest.fixture(scope="module")
def dexp_param_fd():
    """Converged central difference of a DoubleExponentialDisk method w.r.t. hr / hz / amp."""
    cache = {}
    _EPS = (4e-3, 2e-3, 1e-3)

    def fd(par, method, R, z, normalize=False):
        key = (par, method, R, z, normalize)
        if key not in cache:
            v0 = _DEXP_PARAMS[par]
            f = lambda v: float(_dexp_param_eval(par, v, method, R, z, normalize))
            cd = [(f(v0 + e * v0) - f(v0 - e * v0)) / (2 * e * v0) for e in _EPS]
            # Richardson at two step pairs; converged (measured <= 2.3e-10)
            d = [(4.0 * cd[i + 1] - cd[i]) / 3.0 for i in (0, 1)]
            assert abs(d[0] - d[1]) < 5e-10 * abs(d[1])
            cache[key] = d[1]
        return cache[key]

    return fd


def _dexp_param_grad(mode, par, method, R, z, normalize=False):
    v0 = _DEXP_PARAMS[par]
    F = lambda v, R, z: _dexp_param_eval(par, v, method, R, z, normalize)
    if mode == "grad":
        return float(jax.grad(lambda v: F(v, R, z))(v0))
    if mode == "jit_grad":
        g = jax.jit(jax.grad(lambda v: F(v, jnp.asarray(R), jnp.asarray(z))))
        return float(g(v0))
    if mode == "vmap":
        g = jax.vmap(jax.grad(lambda v: F(v, R, z)))(jnp.asarray([v0, v0]))
        assert float(g[0]) == float(g[1])
        return float(g[0])
    v = torch.tensor(v0, dtype=torch.float64, requires_grad=True)
    if mode == "torch_coords":
        R, z = (
            torch.tensor(R, dtype=torch.float64),
            torch.tensor(z, dtype=torch.float64),
        )
    (g,) = torch.autograd.grad(F(v, R, z), v)
    return float(g)


@pytest.mark.parametrize("method", _DEXP_PUBLIC)
@pytest.mark.parametrize("par", list(_DEXP_PARAMS))
@pytest.mark.parametrize("mode", _DEXP_PGRAD_MODES)
def test_doubleexp_param_grad_vs_finite_difference(mode, par, method, dexp_param_fd):
    # z < 0 exercises the odd-in-z sign factor; measured <= 8e-11, except
    # d Rzderiv / d hz: an ill-conditioned Ogata sum where jax eager / jit /
    # torch themselves differ by 3.2e-9 (round-off; measured 1.8e-9 vs FD)
    rtol = 1e-8 if (par, method) == ("hz", "Rzderiv") else 1e-9
    for R, z in [(1.1, 0.1), (0.6, -0.25)]:
        numpy.testing.assert_allclose(
            _dexp_param_grad(mode, par, method, R, z),
            dexp_param_fd(par, method, R, z),
            rtol=rtol,
        )


@pytest.mark.parametrize("par", ["hr", "hz"])
@pytest.mark.parametrize("mode", _DEXP_PGRAD_MODES)
def test_doubleexp_param_grad_potential_at_origin(mode, par, dexp_param_fd):
    numpy.testing.assert_allclose(
        _dexp_param_grad(mode, par, "__call__", 0.0, 0.0),
        dexp_param_fd(par, "__call__", 0.0, 0.0),
        rtol=1e-9,
    )


@pytest.mark.parametrize("par", ["hr", "hz"])
@pytest.mark.parametrize("mode", _DEXP_PGRAD_MODES)
def test_doubleexp_param_grad_normalize(mode, par, dexp_param_fd):
    # normalize= makes amp a function of hr / hz through Rforce(1, 0)
    numpy.testing.assert_allclose(
        _dexp_param_grad(mode, par, "Rforce", 1.3, 0.1, normalize=0.8),
        dexp_param_fd(par, "Rforce", 1.3, 0.1, normalize=0.8),
        rtol=1e-9,
    )


###############################################################################
# RazorThinExponentialDiskPotential: dedicated tests for the scalar
# Bessel-quadrature methods. The in-plane closed form vs. the two-panel
# quadrature (was `if xp.abs(z) < 1e-6`) and the empty second panel at R >= 10
# (was `if R < 10.`) are now xp.where / xp.maximum selections, so these methods
# trace. The tests exercise the jax/torch paths of the backend special router
# (i0/i1/k0/k1) and, in _R2deriv at z==0, the I_2 = I_0 - (2/y) I_1 recurrence
# (_iv2) that replaces scipy.special.iv on the traced backends.
###############################################################################
_RAZOR = RazorThinExponentialDiskPotential(amp=1.0, hr=0.4)
# Points cover: z==0 (the closed-form Bessel branch), z!=0 with R<10 (the
# two-segment quadrature) and R>=10 (the single-segment quadrature branch).
_RAZOR_ZERO_POINTS = [(0.5, 0.0), (1.3, 0.0), (2.0, 0.0)]
_RAZOR_ZNZ_POINTS = [(0.5, 0.2), (1.3, -0.3), (12.0, 0.3)]


@pytest.mark.parametrize("method", ["_evaluate", "_Rforce", "_zforce"])
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_razorthin_scalar_value_parity(backend_name, method):
    # numpy / jax / torch agree on the scalar Bessel-quadrature methods, at both
    # the z==0 closed-form branch and the z!=0 (R<10 and R>=10) quadrature
    # branches.
    for R0, z0 in _RAZOR_ZERO_POINTS + _RAZOR_ZNZ_POINTS:
        ref = numpy.asarray(getattr(_RAZOR, method)(R0, z0, 0.0, 0.0))
        got = as_numpy(
            getattr(_RAZOR, method)(
                _asarray(backend_name, R0), _asarray(backend_name, z0), 0.0, 0.0
            )
        )
        numpy.testing.assert_allclose(
            got,
            ref,
            rtol=1e-11,
            atol=1e-14,
            err_msg=f"RazorThin.{method} at (R,z)=({R0},{z0}) ({backend_name})",
        )


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_razorthin_R2deriv_iv2_recurrence(backend_name):
    # _R2deriv (only defined at z==0) uses bspecial.kn(2,.) and the _iv2 I_2
    # recurrence; the traced backends must match scipy's iv to ~1e-12.
    for R0 in [0.5, 1.0, 1.3, 2.0]:
        ref = float(_RAZOR._R2deriv(numpy.asarray(R0), numpy.asarray(0.0)))
        got = float(
            as_numpy(
                _RAZOR._R2deriv(_asarray(backend_name, R0), _asarray(backend_name, 0.0))
            )
        )
        numpy.testing.assert_allclose(
            got,
            ref,
            rtol=1e-10,
            atol=1e-13,
            err_msg=f"RazorThin._R2deriv at R={R0} ({backend_name})",
        )


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
@pytest.mark.parametrize("method", ["__call__", "Rforce", "zforce"])
def test_razorthin_public_methods_jit_traceable(method):
    # The public potential / Rforce / zforce entry points trace under jax.jit:
    # they used to hit `if xp.abs(z) < 1e-6` (and `if R < 10.`) on a traced
    # value -> TracerBoolConversionError. jit must reproduce the eager value at
    # every point: both sides of the |z| < 1e-6 cut and R >= 10, where the
    # [R, 10] quadrature panel collapses to zero width.
    def call(R, z):
        return _RAZOR(R, z) if method == "__call__" else getattr(_RAZOR, method)(R, z)

    for R0, z0 in _RAZOR_ZERO_POINTS + _RAZOR_ZNZ_POINTS + [(1.3, 1e-9), (12.0, 0.0)]:
        # ref= keeps the plain-float eager call as the reference, so this still
        # crosses float input against traced-array input; the helper adds the
        # jaxpr check that the trace really consumes R and z. zforce is exactly
        # 0 at z=0 but still depends on its arguments -- the check is structural,
        # not numerical, so those points pass it too.
        assert_jit_matches_eager(
            call,
            jnp.asarray(R0),
            jnp.asarray(z0),
            ref=float(call(R0, z0)),
            rtol=1e-11,
            atol=1e-14,
            err_msg=f"jit RazorThin.{method} at (R,z)=({R0},{z0})",
        )


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
def test_razorthin_R2deriv_domain_decidable_vs_traced():
    # R2deriv is only defined in the plane; off-plane it raises. That is a DOMAIN
    # check, not a vectorisation guard, so it is resolved by "decide when the
    # domain is decidable, NaN only when it is not":
    #   * concrete input  -> raise, exactly as before (eager contract preserved)
    #   * traced input    -> NaN off-plane, so the method traces at all
    # Both branches are exercised here because only the traced one reaches
    # `xp.where`, and only the concrete one reaches the raise.
    R0 = 1.3
    # concrete: still raises, on plain numpy AND on a concrete jax array
    with pytest.raises((AttributeError, PotentialError)):
        _RAZOR.R2deriv(R0, 0.5)
    with pytest.raises((AttributeError, PotentialError)):
        _RAZOR._R2deriv(jnp.asarray(R0), jnp.asarray(0.5))
    # traced: in-plane matches eager, off-plane is NaN
    jitted = jax.jit(lambda R, z: _RAZOR._R2deriv(R, z))
    inplane = float(jitted(jnp.asarray(R0), jnp.asarray(0.0)))
    numpy.testing.assert_allclose(
        inplane, float(_RAZOR._R2deriv(R0, 0.0)), rtol=1e-11, atol=1e-14
    )
    assert numpy.isnan(float(jitted(jnp.asarray(R0), jnp.asarray(0.5))))
    # and elementwise on a mixed array: in-plane entries keep their value
    mixed = as_numpy(
        jax.jit(lambda R, z: _RAZOR._R2deriv(R, z))(
            jnp.asarray([R0, R0]), jnp.asarray([0.0, 0.5])
        )
    )
    numpy.testing.assert_allclose(mixed[0], inplane, rtol=1e-11, atol=1e-14)
    assert numpy.isnan(mixed[1])


def test_has_concrete_truth_value_is_false_only_under_a_trace():
    # The helper behind the domain check above. A concrete 0-d value has a truth
    # value; a tracer does not. Pinning both directions keeps the domain check
    # from silently degrading to "always NaN" (which would hide bad input) or
    # "always raise" (which would stop it tracing).
    from galpy.backend import has_concrete_truth_value

    assert has_concrete_truth_value(numpy.asarray(True))
    assert has_concrete_truth_value(False)
    if "jax" in BACKENDS:
        assert has_concrete_truth_value(jnp.asarray(True))
        seen = []
        jax.jit(lambda x: seen.append(has_concrete_truth_value(x < 1.0)) or x)(
            jnp.asarray(0.5)
        )
        assert seen == [False], "a tracer must report no concrete truth value"


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_razorthin_evaluate_grad_identity(backend_name):
    # AD(_evaluate wrt R) == -_Rforce at z==0 (closed-form Bessel branch); guards
    # the backend Bessel router under reverse-mode autodiff.
    for R0 in [0.5, 1.0, 1.3]:
        ad = _grad_wrt(
            backend_name, lambda R, z: _RAZOR._evaluate(R, z, 0.0, 0.0), R0, 0.0
        )
        ref = -float(_RAZOR._Rforce(R0, 0.0, 0.0, 0.0))
        numpy.testing.assert_allclose(
            ad,
            ref,
            rtol=1e-7,
            err_msg=f"RazorThin AD(_evaluate)==-_Rforce at R={R0} ({backend_name})",
        )


@pytest.mark.parametrize("method", ["_evaluate", "_Rforce", "_zforce"])
def test_razorthin_vectorised_equals_elementwise(method):
    # RazorThin's quadrature broadcasts its Gauss-Legendre nodes against the
    # coordinates, so the reduction MUST name the node axis: xp.sum(...) without
    # axis=-1 also collapses the DATA axis and returns one value for every
    # point. That is silent -- and galpy's Phi call IS vectorised (Orbit.E(ts)
    # evaluates all times at once), so it corrupts energies rather than raising.
    # Regression for the #1201 energy-conservation failure.
    pot = RazorThinExponentialDiskPotential(amp=1.0, hr=0.4)
    f = getattr(pot, method)
    # spans both branch boundaries: |z|<1e-6 (in-plane closed form) and the
    # R=10 quadrature-panel split.
    pts = [
        (0.8, 0.1),
        (1.0, 0.3),
        (1.5, -0.2),
        (2.0, 0.05),
        (5.0, 1.0),
        (9.99, 0.2),
        (10.5, 0.7),
        (149.0, 0.4),
        (1.0, 0.0),
    ]
    elementwise = numpy.array([float(f(R, z)) for R, z in pts])
    # the (N,1) shape galpy itself passes when evaluating along an orbit
    R2 = numpy.array([[p[0]] for p in pts])
    z2 = numpy.array([[p[1]] for p in pts])
    vec2 = numpy.asarray(f(R2, z2))
    assert vec2.shape == (len(pts), 1), (
        f"{method}: vectorised call collapsed the data axis -> {vec2.shape}"
    )
    numpy.testing.assert_array_equal(
        numpy.ravel(vec2),
        elementwise,
        err_msg=f"{method}: (N,1) result differs from per-point evaluation",
    )
    # and plain 1-D
    vec1 = numpy.asarray(
        f(numpy.array([p[0] for p in pts]), numpy.array([p[1] for p in pts]))
    )
    assert vec1.shape == (len(pts),), f"{method}: 1-D shape {vec1.shape}"
    numpy.testing.assert_array_equal(vec1, elementwise, err_msg=f"{method}: 1-D")


# FlattenedPower alpha (gap audit R-SHAPE): a backend alpha keeps the power-law
# forms, so d/dalpha exists under jit and AT alpha = 0 too (the forces there
# depend on alpha; numpy's logarithmic special case has no alpha to
# differentiate), and Phi selects the logarithm at alpha = 0 exactly.
from backend_param_grad import MODES, assert_param_grad  # noqa: E402


def _flattenedpower(**kw):
    return FlattenedPowerPotential(amp=1.3, q=0.9, core=0.1, **kw)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "alpha,method",
    [(0.5, "Phi"), (0.5, "zforce"), (0.0, "Rforce"), (0.0, "R2deriv"), (0.0, "dens")],
)
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_flattenedpower_alpha_gradient(backend_name, mode, alpha, method):
    assert_param_grad(
        backend_name,
        mode,
        _flattenedpower,
        {"alpha": alpha},
        "alpha",
        method,
        [0.9, 0.2],
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_flattenedpower_traced_alpha_zero_is_the_logarithm(backend_name):
    R, z = numpy.array([0.3, 0.9, 4.0]), numpy.array([0.1, -0.2, 2.0])
    npot = _flattenedpower(alpha=0.0)
    methods = ["__call__", "Rforce", "zforce", "R2deriv", "z2deriv", "Rzderiv", "dens"]

    def evaluate(alpha, R, z):
        pot = _flattenedpower(alpha=alpha)
        return [getattr(pot, m)(R, z) for m in methods]

    if backend_name == "jax":
        outs = jax.jit(evaluate)(jnp.asarray(0.0), jnp.asarray(R), jnp.asarray(z))
    else:
        a = torch.tensor(0.0, requires_grad=True)
        outs = evaluate(a, torch.tensor(R), torch.tensor(z))
    for m, got in zip(methods, outs):
        numpy.testing.assert_allclose(
            as_numpy(got), getattr(npot, m)(R, z), rtol=1e-14, err_msg=m
        )


_DEXP_METHODS = ["_evaluate", "_Rforce", "_zforce", "_R2deriv", "_z2deriv", "_Rzderiv"]


@pytest.mark.parametrize("hr,hz", [(1.0 / 3.0, 1.0 / 16.0), (0.5, 0.5), (0.1, 2.0)])
@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_doubleexp_parity_any_position(backend_name, hr, hz):
    # At the center, on the axis, in the plane, far away, and in between
    dp = DoubleExponentialDiskPotential(amp=1.3, hr=hr, hz=hz)
    R = numpy.array([0.0, 0.0, 0.0, 1e-12, 1e-3, 0.02, 1.0, 1.0, 5.0, 40.0, 1e3])
    z = numpy.array([0.0, 0.1, -3.0, 0.0, 1e-3, -0.4, 0.0, 30.0, -0.01, 0.5, 1e3])
    for method in _DEXP_METHODS:
        func, ref = getattr(dp, method), getattr(dp, method)(R, z)
        args = _asarray(backend_name, R), _asarray(backend_name, z)
        got = [func(*args)]
        if backend_name == "jax":  # with the number of nodes for any R
            got.append(jax.jit(func)(*args))
        for g in got:
            numpy.testing.assert_allclose(
                as_numpy(g), ref, rtol=2e-11, atol=1e-14, err_msg=method
            )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_doubleexp_derivatives_center_plane_axis(backend_name):
    # Automatic derivatives where |z|, the sign of z, or R/|R| have none
    dp = _DEXP
    pairs = [
        ("_evaluate", 0, "_Rforce"),
        ("_evaluate", 1, "_zforce"),
        ("_Rforce", 0, "_R2deriv"),
        ("_zforce", 1, "_z2deriv"),
        ("_Rforce", 1, "_Rzderiv"),
        ("_zforce", 0, "_Rzderiv"),
    ]
    for R0, z0 in [(0.7, 0.0), (0.0, 0.2), (0.0, 0.0), (0.0, -0.1)]:
        for lower, argnum, higher in pairs:
            if R0 == 0.0 and argnum == 0 and lower == "_Rforce":
                continue  # one-sided: Rforce is that at |R|
            ad = _grad_wrt(
                backend_name,
                lambda R, z, _l=lower: getattr(dp, _l)(R, z, 0.0, 0.0),
                R0,
                z0,
                argnum=argnum,
            )
            numpy.testing.assert_allclose(
                float(ad),
                -float(getattr(dp, higher)(R0, z0, 0.0, 0.0)),
                rtol=1e-10,
                atol=1e-11,
                err_msg=f"d{lower}/d{argnum} at {R0}, {z0}",
            )

###############################################################################
# test_backend_potential_Rz_derivs.py: Potential._evaluate_Rz_derivs, the raw
# (Phi, Rforce, zforce) and, for order 2, the second derivatives at once, which
# the Staeckel action-angle code asks for. A potential may compute them from
# one shared evaluation, as PowerSphericalPotentialwCutoff does on a backend
# (its two incomplete gamma functions once, instead of in each method).
#   - numpy: exactly (bitwise) the separate functions, for potentials with and
#     without a shared evaluation, a composite and a wrapper;
#   - jax/torch: the separate functions to rounding, with the same NaN and
#     infinite values at r = 0 and r = inf, and the same derivatives with
#     respect to the coordinates and the potential's parameters.
###############################################################################
import numpy
import pytest

import galpy.potential as P
from galpy import backend
from galpy.backend import as_numpy
from galpy.potential.Potential import (
    _evaluate_Rz_derivs,
    _evaluatePotentials,
    _evaluateRforces,
    _evaluatezforces,
    evaluateR2derivs,
    evaluateRzderivs,
    evaluatez2derivs,
)

pytestmark = pytest.mark.backend_managed

BACKENDS = []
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

_rng = numpy.random.default_rng(3)
_NIN = 40
# interior points, then r = 0 (in the plane and on the axis), the axis, the
# plane and r = inf in R and in z
_R = numpy.concatenate([_rng.uniform(0.01, 5.0, _NIN), [0.0, 0.0, 1.0, numpy.inf, 2.0]])
_Z = numpy.concatenate([_rng.uniform(-3.0, 3.0, _NIN), [0.0, 1.0, 0.0, 0.0, numpy.inf]])


def _pots():
    psp = P.PowerSphericalPotentialwCutoff(alpha=1.8, rc=1.9 / 8.0, normalize=0.05)
    return {
        "PowerSphCut": psp,
        "MWPotential2014": P.MWPotential2014,
        "NFW": P.NFWPotential(normalize=1.0, a=4.0),
        "DehnenSmoothWrapper": P.DehnenSmoothWrapperPotential(
            pot=psp, tform=-1.0, tsteady=0.5
        ),
    }


def _separate(pot, R, z, order=2):
    out = [
        _evaluatePotentials(pot, R, z),
        _evaluateRforces(pot, R, z),
        _evaluatezforces(pot, R, z),
    ]
    if order == 2:
        out += [
            f(pot, R, z, use_physical=False)
            for f in (evaluateR2derivs, evaluateRzderivs, evaluatez2derivs)
        ]
    return out


def _asarray(backend_name, v):
    if backend_name == "jax":
        return jnp.asarray(v)
    return torch.as_tensor(v, dtype=torch.float64)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("name", list(_pots()))
def test_numpy_matches_separate_bitwise(name, order):
    pot = _pots()[name]
    with numpy.errstate(all="ignore"):
        for R, z in ((_R, _Z), (1.3, 0.2)):
            got = _evaluate_Rz_derivs(pot, R, z, order=order)
            want = _separate(pot, R, z, order)
            assert len(got) == len(want) == 3 * order
            for g, w in zip(got, want):
                numpy.testing.assert_array_equal(g, w)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("name", list(_pots()))
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_backend_matches_separate(backend_name, name, order):
    pot = _pots()[name]
    with backend.use(backend_name, force=True):
        R, z = (_asarray(backend_name, v) for v in (_R, _Z))
        got = _evaluate_Rz_derivs(pot, R, z, order=order)
        want = _separate(pot, R, z, order)
        if backend_name == "jax":
            jitted = jax.jit(lambda R, z: _evaluate_Rz_derivs(pot, R, z, order=order))
            got_jit = jitted(R, z)
    assert len(got) == len(want) == 3 * order
    for k, (g, w) in enumerate(zip(got, want)):
        g, w = as_numpy(g), as_numpy(w)
        numpy.testing.assert_array_equal(numpy.isnan(g), numpy.isnan(w))
        inf = numpy.isinf(w)
        numpy.testing.assert_array_equal(g[inf], w[inf])
        fin = numpy.isfinite(w)
        numpy.testing.assert_allclose(g[fin], w[fin], rtol=1e-14, atol=0.0)
        if backend_name == "jax":
            # (compiled: to rounding of the array's scale, as sums that
            # cancel move by ~1e-15 under XLA's fusion)
            numpy.testing.assert_allclose(
                as_numpy(got_jit[k])[fin],
                g[fin],
                rtol=0.0,
                atol=1e-14 * numpy.max(numpy.abs(g[fin])),
            )


def _psp(amp, alpha, rc):
    return P.PowerSphericalPotentialwCutoff(amp=amp, alpha=alpha, rc=rc)


def _grads(backend_name, f, R, z, params):
    """d sum(f(R, z, *params)) / d(R, z, *params)"""
    if backend_name == "jax":
        g = jax.grad(lambda *a: jnp.sum(f(*a)), argnums=tuple(range(2 + len(params))))(
            jnp.asarray(R), jnp.asarray(z), *params
        )
    else:
        args = [
            torch.tensor(v, dtype=torch.float64, requires_grad=True)
            for v in (R, z, *params)
        ]
        torch.sum(f(*args)).backward()
        g = [a.grad for a in args]
    return [as_numpy(t) for t in g]


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_backend_derivatives_match_separate(backend_name):
    # d/dR, d/dz and d/d(amp, alpha, rc) of each quantity at interior points,
    # and d/d(amp, alpha, rc) of Phi at r = 0 and r = inf (its limits there)
    params = (2.0, 1.8, 0.3)
    with backend.use(backend_name, force=True):
        for k in range(6):
            got, want = (
                _grads(
                    backend_name,
                    lambda R, z, *p: f(_psp(*p), R, z)[k],
                    _R[:_NIN],
                    _Z[:_NIN],
                    params,
                )
                for f in (_evaluate_Rz_derivs, _separate)
            )
            for g, w in zip(got, want):
                numpy.testing.assert_allclose(g, w, rtol=1e-12, atol=0.0)
        for R, z in ((0.0, 0.0), (numpy.inf, 0.0), (2.0, numpy.inf)):
            got, want = (
                _grads(
                    backend_name,
                    lambda R, z, *p: f(_psp(*p), R, z)[0],
                    numpy.array([R]),
                    numpy.array([z]),
                    params,
                )[2:]
                for f in (_evaluate_Rz_derivs, _separate)
            )
            assert numpy.all(numpy.isfinite(want))
            numpy.testing.assert_allclose(got, want, rtol=1e-12, atol=0.0)

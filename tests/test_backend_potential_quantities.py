###############################################################################
# test_backend_potential_quantities.py: Potential._evaluate_quantities, the raw values
# of the quantities it is asked for by name (Phi, the forces and the second
# derivatives) at once. A potential may compute some of them from one shared
# evaluation, as PowerSphericalPotentialwCutoff does on a backend (its two
# incomplete gamma functions once, instead of in each method).
#   - numpy: exactly (bitwise) the separate functions, for potentials with and
#     without a shared evaluation, non-axisymmetric ones, composites and
#     wrappers;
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
    _RZ1,
    _RZ2,
    _evaluate_quantities,
    _evaluatephitorques,
    _evaluatePotentials,
    _evaluateRforces,
    _evaluatezforces,
    evaluatephi2derivs,
    evaluatephizderivs,
    evaluateR2derivs,
    evaluateRphiderivs,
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

_SEPARATE = {
    "Phi": _evaluatePotentials,
    "Rforce": _evaluateRforces,
    "phitorque": _evaluatephitorques,
    "zforce": _evaluatezforces,
    "R2deriv": evaluateR2derivs,
    "Rzderiv": evaluateRzderivs,
    "z2deriv": evaluatez2derivs,
    "phi2deriv": evaluatephi2derivs,
    "Rphideriv": evaluateRphiderivs,
    "phizderiv": evaluatephizderivs,
}
_WHICH = {
    "all": tuple(_SEPARATE),
    "RZ1": _RZ1,
    "RZ2": _RZ2,
    "noPhi": ("Rforce", "R2deriv", "zforce"),
    "Phi": ("Phi",),
    "phi": ("phitorque", "Rphideriv", "phi2deriv", "phizderiv"),
    "mixed": ("z2deriv", "Phi", "phitorque", "Rforce"),
}

_rng = numpy.random.default_rng(3)
_NIN = 40
# interior points, then r = 0 (in the plane and on the axis), the axis, the
# plane and r = inf in R and in z
_R = numpy.concatenate([_rng.uniform(0.01, 5.0, _NIN), [0.0, 0.0, 1.0, numpy.inf, 2.0]])
_Z = numpy.concatenate([_rng.uniform(-3.0, 3.0, _NIN), [0.0, 1.0, 0.0, 0.0, numpy.inf]])
_PHI = _rng.uniform(0.0, 2.0 * numpy.pi, len(_R))


def _pots():
    psp = P.PowerSphericalPotentialwCutoff(alpha=1.8, rc=1.9 / 8.0, normalize=0.05)
    bar = P.DehnenBarPotential(omegab=1.85, rb=0.8, Af=0.01, tform=-5.0)
    return {
        "PowerSphCut": psp,
        "MWPotential2014": P.MWPotential2014,
        "NFW": P.NFWPotential(normalize=1.0, a=4.0),
        "DehnenSmoothWrapper": P.DehnenSmoothWrapperPotential(
            pot=psp, tform=-1.0, tsteady=0.5
        ),
        "DehnenBar": bar,
        "MWPotential2014+bar": P.MWPotential2014 + bar,
        # (tilted: non-axisymmetric, with the bulge's shared evaluation inside)
        "RotateAndTilt": P.RotateAndTiltWrapperPotential(
            pot=P.MWPotential2014, zvec=[0.3, 0.2, 1.0], galaxy_pa=0.4
        ),
    }


def _separate(pot, R, z, which, phi=None):
    return [
        _SEPARATE[n](pot, R, z, phi=phi)
        if n in ("Phi", "Rforce", "phitorque", "zforce")
        else _SEPARATE[n](pot, R, z, phi=phi, use_physical=False)
        for n in which
    ]


def _phi(pot, phi):
    # (axisymmetric potentials: no phi, as the Staeckel callers)
    return phi if pot.isNonAxi else None


def _asarray(backend_name, v):
    if backend_name == "jax":
        return jnp.asarray(v)
    return torch.as_tensor(v, dtype=torch.float64)


@pytest.mark.parametrize("which", list(_WHICH))
@pytest.mark.parametrize("name", list(_pots()))
def test_numpy_matches_separate_bitwise(name, which):
    pot, which = _pots()[name], _WHICH[which]
    # (RotateAndTiltWrapperPotential's raw methods take scalars on numpy)
    points = ((_R, _Z, _PHI),) if name != "RotateAndTilt" else ()
    with numpy.errstate(all="ignore"):
        for R, z, phi in points + ((1.3, 0.2, 0.7),):
            phi = _phi(pot, phi)
            got = _evaluate_quantities(pot, R, z, phi=phi, which=which)
            want = _separate(pot, R, z, which, phi=phi)
            assert len(got) == len(want) == len(which)
            for g, w in zip(got, want):
                numpy.testing.assert_array_equal(g, w)


@pytest.mark.parametrize("which", list(_WHICH))
@pytest.mark.parametrize("name", list(_pots()))
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_backend_matches_separate(backend_name, name, which):
    pot, wname, which = _pots()[name], which, _WHICH[which]
    # (compiled: where the bulge's shared evaluation runs, for each of its
    # sets and in the composites for all ten; the other potentials take the
    # separate methods)
    check_jit = backend_name == "jax" and (
        name == "PowerSphCut" or (wname == "all" and name.startswith("MWPotential"))
    )
    with backend.use(backend_name, force=True):
        R, z, phi = (_asarray(backend_name, v) for v in (_R, _Z, _PHI))
        phi = _phi(pot, phi)
        got = _evaluate_quantities(pot, R, z, phi=phi, which=which)
        want = _separate(pot, R, z, which, phi=phi)
        if check_jit:
            got_jit = jax.jit(
                lambda R, z, phi: _evaluate_quantities(pot, R, z, phi=phi, which=which)
            )(R, z, phi)
    assert len(got) == len(want) == len(which)
    for k, (g, w) in enumerate(zip(got, want)):
        g, w = numpy.asarray(as_numpy(g)), numpy.asarray(as_numpy(w))
        numpy.testing.assert_array_equal(numpy.isnan(g), numpy.isnan(w))
        inf = numpy.isinf(w)
        numpy.testing.assert_array_equal(g[inf], w[inf])
        fin = numpy.isfinite(w)
        numpy.testing.assert_allclose(g[fin], w[fin], rtol=1e-14, atol=0.0)
        if check_jit:
            # (to rounding of the array's scale, as sums that cancel move by
            # ~1e-15 under XLA's fusion)
            numpy.testing.assert_allclose(
                as_numpy(got_jit[k])[fin],
                g[fin],
                rtol=0.0,
                atol=1e-14 * numpy.max(numpy.abs(g[fin]), initial=0.0),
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

    def combined(pot, R, z, which):
        return _evaluate_quantities(pot, R, z, which=which)

    with backend.use(backend_name, force=True):
        for k in range(len(_RZ2)):
            got, want = (
                _grads(
                    backend_name,
                    lambda R, z, *p: f(_psp(*p), R, z, _RZ2)[k],
                    _R[:_NIN],
                    _Z[:_NIN],
                    params,
                )
                for f in (combined, _separate)
            )
            for g, w in zip(got, want):
                numpy.testing.assert_allclose(g, w, rtol=1e-12, atol=0.0)
        for R, z in ((0.0, 0.0), (numpy.inf, 0.0), (2.0, numpy.inf)):
            got, want = (
                _grads(
                    backend_name,
                    lambda R, z, *p: f(_psp(*p), R, z, ("Phi",))[0],
                    numpy.array([R]),
                    numpy.array([z]),
                    params,
                )[2:]
                for f in (combined, _separate)
            )
            assert numpy.all(numpy.isfinite(want))
            numpy.testing.assert_allclose(got, want, rtol=1e-12, atol=0.0)

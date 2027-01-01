###############################################################################
# test_backend_actionAngleStaeckelRules.py: actionAngleStaeckel with a focal
# length or a reference curve that follows a rule (delta='fit', a callable,
# u0=) under jax/torch -- derivatives with respect to the phase-space point and
# to the potential's parameters, points without a torus, and jax.jit.
###############################################################################
import functools
import warnings

import numpy
import pytest

from galpy.backend import as_numpy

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

    torch.set_default_dtype(torch.float64)
    BACKENDS.append("torch")
except ImportError:  # pragma: no cover
    torch = None

_FIT = {"Rmin": 0.85, "Rmax": 1.15, "Rinf": 2.5, "delta_deg": (1, 1, 1)}
_RULES = {
    "fit": {"delta": "fit", **_FIT},
    "callable": {"delta": lambda E, Lz, f: 0.45 + 0.03 * Lz + 0.02 * f},
    "torus": {"delta": 0.45, "u0": "torus"},
    "nearaxis": {"delta": 0.45, "u0": "torus"},
}
_X = numpy.array([[1.0, 0.1, 1.05, 0.05, 0.1], [0.95, -0.05, 1.0, 0.08, -0.1]]).T
# (the second point is on no torus of the rule)
_XNEAR = numpy.array([[1.0, 0.1, 1.0, 0.1, 0.1], [0.5, 0.4, 0.01, 0.5, 0.2]]).T


def _pot(amp=1.0):
    from galpy.potential import LogarithmicHaloPotential

    return LogarithmicHaloPotential(amp=amp, q=0.8)


@functools.lru_cache(maxsize=None)
def _instance(rule):
    from galpy.actionAngle import actionAngleStaeckel

    return actionAngleStaeckel(pot=_pot(), order=20, **_RULES[rule])


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def _fd(f, h):
    return (-f(2 * h) + 8 * f(h) - 8 * f(-h) + f(-2 * h)) / (12 * h)


def _jac(backend, f, x):
    if backend == "jax":
        return numpy.asarray(
            _quiet(jax.jacfwd(lambda y: jnp.stack(f(y))), jnp.asarray(x))
        )
    y = torch.tensor(x, requires_grad=True)
    return as_numpy(
        _quiet(
            torch.autograd.functional.jacobian, lambda y: torch.stack(tuple(f(y))), y
        )
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("rule", list(_RULES))
def test_derivatives_wrt_phase_space(backend, rule):
    # of the actions and the frequencies, also for a point that no torus of
    # the rule passes through, which is transformed without the rule for u0
    x, aA = _XNEAR if rule == "nearaxis" else _X, _instance(rule)

    def f(x):
        return aA.actionsFreqs(*x, c=False)

    fd = numpy.array(
        [
            _fd(lambda h: numpy.array(_quiet(f, x + h * e[:, None])), 2e-4)
            for e in numpy.eye(5)
        ]
    )
    jac = _jac(backend, f, x)
    for j in range(x.shape[1]):
        got = jac[:, j, :, j].T
        assert numpy.amax(numpy.fabs(got - fd[:, :, j])) < 1e-5
        assert numpy.all(jac[:, j, :, 1 - j] == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("rule", ["nearaxis", "fit"])
def test_warning_and_values_nearaxis(backend, rule):
    from galpy.util import galpyWarning

    aA = _instance(rule)
    near = _XNEAR
    if rule == "fit":
        near = numpy.array([_X[:, 0], [0.305, 0.345, -0.089, -0.44, -0.221]]).T
    ref = _quiet(aA, *near, c=False)
    x = jnp.asarray(near) if backend == "jax" else torch.tensor(near)
    # (values alone are from C unless c=False)
    for c in (True, False):
        with pytest.warns(galpyWarning, match="1 of the 2 points are not on a torus"):
            out = aA(*x, c=c)
        for o, r in zip(out, ref):
            assert type(o).__module__.split(".")[0] in ("jaxlib", "torch")
            assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-8


@pytest.mark.parametrize("backend", BACKENDS)
def test_rule_of_a_family(backend):
    # the rule of an inverse with delta='fit', values alone
    from galpy.actionAngle import actionAngleStaeckel, actionAngleStaeckelInverse

    grid = {"nE": 4, "nLz": 4, "nI3": 4, "progressbar": False}
    aAI = _quiet(
        actionAngleStaeckelInverse,
        pot=_pot(),
        delta="fit",
        setup_interp=True,
        **grid,
        **_FIT,
    )
    aA = actionAngleStaeckel(pot=_pot(), delta=aAI.delta)
    x = jnp.asarray(_X) if backend == "jax" else torch.tensor(_X)
    for o, r in zip(aA(*x), aA(*_X)):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-12


@pytest.mark.parametrize("backend", BACKENDS)
def test_derivatives_wrt_potential(backend):
    # at a rule that is held fixed
    from galpy.actionAngle import actionAngleStaeckel

    def f(amp):
        aA = actionAngleStaeckel(pot=_pot(amp), order=20, c=False, **_RULES["torus"])
        return aA(*_X)

    fd = _fd(lambda h: numpy.array(f(1.0 + h)), 1e-3)
    assert numpy.amax(numpy.fabs(_jac(backend, f, 1.0) - fd)) < 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_setup_fit(backend):
    # the rule fitted in the backend, for a potential with a backend
    # parameter, is that of numpy; that parameter's derivative passes through
    from galpy.actionAngle import actionAngleStaeckel

    ref = numpy.array(_instance("fit")(*_X))

    def f(amp):
        return actionAngleStaeckel(pot=_pot(amp), order=20, **_RULES["fit"])(*_X)

    amp = jnp.asarray(1.0) if backend == "jax" else torch.tensor(1.0)
    out = f(amp)
    assert max(numpy.amax(numpy.fabs(as_numpy(o) - r)) for o, r in zip(out, ref)) < 1e-8
    # (within the change of the fit itself, which carries no derivative)
    fd = _fd(lambda h: numpy.array(f(1.0 + h)), 1e-2)
    assert numpy.amax(numpy.fabs(_jac(backend, f, 1.0) - fd)) < 1e-3


@pytest.mark.parametrize("backend", BACKENDS)
def test_setup_fit_error(backend):
    from galpy.actionAngle import actionAngleStaeckel

    amp = jnp.asarray(1.0) if backend == "jax" else torch.tensor(1.0)
    with pytest.raises(ValueError, match="Rinf is too small"):
        actionAngleStaeckel(
            pot=_pot(amp), delta="fit", **{**_FIT, "Rmax": 2.0, "Rinf": 2.05}
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_from_forward(backend):
    # the inverse of a transformation with a rule and a backend parameter
    from galpy.actionAngle import actionAngleStaeckel, actionAngleStaeckelInverse

    amp = jnp.asarray(1.0) if backend == "jax" else torch.tensor(1.0)
    aA = actionAngleStaeckel(pot=_pot(amp), order=30, c=False, **_RULES["torus"])
    aAI = actionAngleStaeckelInverse.from_forward(
        aA, jrs=[0.05], Lzs=[1.0], jzs=[0.02], progressbar=False
    )
    J = aA(*aAI(0.05, 1.0, 0.02, 1.0, 2.0, 3.0)[:5])
    assert numpy.allclose(
        [float(as_numpy(j[0])) for j in J], [0.05, 1.0, 0.02], atol=1e-6
    )


@pytest.mark.skipif(jax is None, reason="jax not installed")
@pytest.mark.parametrize("rule", ["callable", "nearaxis"])
def test_jit(rule):
    # under a trace, points with and without a torus; also their derivatives
    x, aA = _XNEAR if rule == "nearaxis" else _X, _instance(rule)

    def f(x):
        return jnp.stack(aA(*x, c=False))

    assert (
        numpy.amax(numpy.fabs(jax.jit(f)(x) - numpy.array(_quiet(aA, *x, c=False))))
        < 1e-9
    )
    jac = jax.jit(jax.jacfwd(f))(jnp.asarray(x))
    assert numpy.amax(numpy.fabs(jac - _jac("jax", f, x))) < 1e-9


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jit_float_u0():
    # (one reference curve: every point has a model)
    from galpy.actionAngle import actionAngleStaeckel

    aA = actionAngleStaeckel(pot=_pot(), delta=0.45, u0=1.2)
    out = jax.jit(lambda x: jnp.stack(aA(*x, c=False)))(_X)
    assert numpy.amax(numpy.fabs(out - numpy.array(aA(*_X, c=False)))) < 1e-9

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
from galpy.util import galpyWarning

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


###############################################################################
# Interpolation (setup_interp=True)
###############################################################################
_INTERP = {
    "none": {"delta": 0.45},
    "torus": {"delta": 0.45, "u0": "torus"},
    "fit": {"delta": "fit"},
}
_X6 = numpy.array(
    [
        [1.0, 0.1, 1.05, 0.05, 0.1, 0.3],
        [0.95, -0.05, -1.0, 0.08, -0.1, 2.0],
        [1.1, 0.2, 0.9, -0.1, 0.05, 5.0],
        [1.0, 0.1, 1.0, 0.0, 0.0, 1.0],
    ]
).T
# points outside of the tables: in the angular momentum and in the energy
_XOUT = numpy.array([[1.0, 0.1, 0.3, 0.1, 0.1, 0.0], [1.0, 1.0, 1.0, 0.1, 0.1, 0.0]]).T


@functools.lru_cache(maxsize=None)
def _interp(rule, **kwargs):
    from galpy.actionAngle import actionAngleStaeckel

    setup = {"Rmin": 0.7, "Rmax": 1.4, "Rinf": 2.5, **_INTERP[rule], **kwargs}
    return actionAngleStaeckel(pot=_pot(), setup_interp=True, order=20, **setup)


def _all(aA, x):
    """All outputs of a transformation, with the angles as their sine"""
    out = aA.actionsFreqsAngles(*(x[i] for i in range(6)))
    out = tuple(out) + tuple(aA.EccZmaxRperiRap(*(x[i] for i in range(5))))
    sin = numpy.sin if isinstance(x, numpy.ndarray) else None
    if sin is None:
        sin = jnp.sin if jax is not None and isinstance(x, jax.Array) else torch.sin
    return [sin(o) if 6 <= i < 9 else o for i, o in enumerate(out)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("rule", list(_INTERP))
def test_interp_derivatives(backend, rule):
    # the native evaluation of the tables: values as with numpy and derivatives as
    # its finite differences, in reverse and forward mode
    aA = _interp(rule)
    weights = numpy.linspace(0.3, 1.2, 13)

    def total(x):
        return sum(w * o for w, o in zip(weights, _all(aA, x)))

    fd = numpy.array(
        [
            _fd(lambda h: total(_X6 + h * (numpy.arange(6) == i)[:, None]), 1e-4)
            for i in range(6)
        ]
    )
    # (the vertical angle and the height have no derivative in the plane)
    fd[3:5, 3] = 0.0
    if backend == "jax":
        x = jnp.asarray(_X6)
        value, vjp = jax.vjp(total, x)
        grad = vjp(jnp.ones(4))[0]
        _, forward = jax.jvp(total, (x,), (jnp.ones_like(x),))
    else:
        x = torch.tensor(_X6, requires_grad=True)
        value = total(x)
        grad = torch.autograd.grad(value.sum(), x)[0]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*torch.jit.script")
            _, forward = torch.func.jvp(
                total, (x.detach(),), (torch.ones_like(x.detach()),)
            )
        value = value.detach()
    grad, value, forward = (as_numpy(a) for a in (grad, value, forward))
    assert numpy.allclose(value, total(_X6), rtol=0.0, atol=1e-7)
    # (numpy's height of an orbit in the plane is the root of a rounding error)
    tol = numpy.array([1e-6, 1e-6, 1e-6, 3e-4])
    assert numpy.all(numpy.fabs(grad - fd) < tol * (1.0 + numpy.fabs(fd)))
    diff = numpy.fabs(forward - numpy.sum(grad, axis=0))
    assert numpy.all(diff < numpy.array([1e-7, 1e-7, 1e-7, 1e-6]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_interp_outside(backend):
    # points outside of the tables are transformed without interpolation, also with
    # derivatives, and the others are interpolated
    aA = _interp("none")
    x = numpy.concatenate((_X6[:, :3], _XOUT), axis=1)

    def jacobian(aA, x):
        def f(x):
            return aA.actionsFreqsAngles(*(x[i] for i in range(6)))

        if backend == "jax":  # (C only has reverse-mode derivatives)
            return numpy.asarray(jax.jacrev(lambda x: jnp.stack(f(x)))(jnp.asarray(x)))
        return _jac(backend, f, x)

    jac = jacobian(aA, x)
    out = [jac[:, j, :, j] for j in range(5)]
    for aA2, sel in ((aA, slice(0, 3)), (aA._exact, slice(3, 5))):
        jac = jacobian(aA2, x[:, sel])
        for j, o in enumerate(out[sel]):
            assert numpy.allclose(o, jac[:, j, :, j], rtol=1e-8, atol=1e-8)
    # values alone, in single precision, and for one point
    lift = jnp.asarray if backend == "jax" else torch.tensor
    out = aA.actionsFreqsAngles(*(lift(a.astype("float32")) for a in x))
    assert all(o.dtype == lift(x[0].astype("float32")).dtype for o in out)
    ref = numpy.array(aA.actionsFreqsAngles(*x))
    assert numpy.allclose([as_numpy(o) for o in out], ref, rtol=1e-4, atol=1e-4)
    out = aA(*(lift(a) for a in x[:5, 0]))
    assert numpy.allclose([as_numpy(o)[0] for o in out], ref[:3, 0], rtol=1e-10)
    out = aA(*(lift(a) for a in x[:5, 2:4]), c=False)
    assert all(o.shape == (2,) for o in out)
    assert numpy.allclose([as_numpy(o) for o in out], ref[:3, 2:4], atol=1e-7)
    # unbound orbits
    unbound = [lift(a) for a in (1.0, 0.1, 60.0, 0.1, 0.1)]
    for aA2 in (aA, aA._exact):
        out = numpy.array([as_numpy(o)[0] for o in aA2.EccZmaxRperiRap(*unbound)])
        assert not numpy.any(numpy.isfinite(out[:2])) or numpy.all(out < 1e3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_interp_potential_derivative(backend):
    # tables carry no derivatives with respect to the potential: no interpolation
    from galpy.actionAngle import actionAngleStaeckel

    def jr(amp, setup_interp=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore" if not setup_interp else "default")
            aA = actionAngleStaeckel(
                pot=_pot(amp), delta=0.45, setup_interp=setup_interp
            )
        return aA(*(amp * 0.0 + float(a) for a in _X[:, 0]))[0][0]

    if backend == "jax":
        with pytest.warns(galpyWarning, match="without interpolation"):
            grad = jax.grad(jr)(1.0)
        ref = jax.grad(lambda amp: jr(amp, False))(1.0)
    else:
        amp = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        with pytest.warns(galpyWarning, match="without interpolation"):
            grad = torch.autograd.grad(jr(amp), amp)[0]
        ref = torch.autograd.grad(jr(amp, False), amp)[0]
    assert float(grad) != 0.0 and float(grad) == float(ref)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_interp_jit():
    import pickle

    aA = _interp("none")
    x = numpy.concatenate((_X6[:, :3], _XOUT), axis=1)

    def f(x):
        return jnp.stack(aA.actionsFreqsAngles(*(x[i] for i in range(6))))

    for q in (x, _X6[:, :3]):
        ref = numpy.array(aA.actionsFreqsAngles(*q))
        assert numpy.allclose(jax.jit(f)(jnp.asarray(q)), ref, rtol=0.0, atol=1e-7)
    out = jax.vmap(lambda x: f(x[:, None])[:, 0], in_axes=1, out_axes=1)(jnp.asarray(q))
    assert numpy.allclose(out, ref, rtol=0.0, atol=1e-7)
    # (an instance pickles also after it was used on a backend)
    again = pickle.loads(pickle.dumps(aA))
    assert numpy.array_equal(again.actionsFreqsAngles(*q), ref)


@pytest.mark.skipif(torch is None, reason="torch not installed")
@pytest.mark.filterwarnings("ignore:.*torch.jit.script:DeprecationWarning")
@pytest.mark.parametrize("rule", ["torus", "fit"])
def test_torch_forward_mode(rule):
    # without interpolation, with the derivatives of each torus's model as well
    aA = _interp(rule)._exact
    x = torch.tensor(_X6[:, :2], requires_grad=True)

    def f(x):
        return sum(aA.actionsFreqsAngles(*x, c=False)[:6])

    grad = torch.autograd.grad(f(x).sum(), x)[0].sum(0)
    x = x.detach()
    assert torch.allclose(
        torch.func.jvp(f, (x,), (torch.ones_like(x),))[1], grad, rtol=0.0, atol=1e-7
    )

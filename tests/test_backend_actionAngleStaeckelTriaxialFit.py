###############################################################################
# test_backend_actionAngleStaeckelTriaxialFit.py: actionAngleStaeckelTriaxial
# with fitted focal lengths (delta1='fit', delta2='fit') under jax/torch --
# values, derivatives with respect to the phase-space points and to the
# potential's parameters, also for points that are not on a torus of the fit,
# jax.jit, and from_forward
###############################################################################
import functools
import warnings

import numpy
import pytest

from galpy.actionAngle import (
    actionAngleStaeckelTriaxial,
    actionAngleStaeckelTriaxialInverse,
)
from galpy.backend import as_numpy
from galpy.potential import LogarithmicHaloPotential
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

_FIT = {"Rmin": 0.8, "Rmax": 1.2, "nR": 3, "nshape": 4}
# a short-axis tube, a box, and a point with an orbit that is smaller than the tori
_X = numpy.array(
    [
        [1.0, 0.1, 0.9, 0.1, 0.1, 1.0],
        [0.9, 0.3, 0.05, 0.1, 0.2, 0.3],
        [0.2, 0.1, 0.1, 0.05, 0.1, 0.5],
    ]
).T


def _setup(amp=1.0):
    pot = LogarithmicHaloPotential(amp=amp, q=0.7, b=0.9, core=0.1)
    return actionAngleStaeckelTriaxial(pot=pot, delta1="fit", delta2="fit", **_FIT)


@functools.lru_cache(maxsize=None)
def _instance():
    return _setup()


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


@functools.lru_cache(maxsize=None)
def _reference():
    """The values and their derivatives by finite differences [9,point,6]"""
    f = lambda x: numpy.array(_instance().actionsFreqsAngles(*x))
    jac = []
    for unit in numpy.eye(6)[:, :, None]:
        d = lambda h, unit=unit: _quiet(f, _X + h * unit) - _quiet(f, _X - h * unit)
        jac.append((8.0 * d(1e-4) - d(2e-4)) / 1.2e-3)
    return _quiet(f, _X), numpy.array(jac).transpose((1, 2, 0))


def _check(val, jac):
    ref, jref = _reference()
    n = len(val)
    assert numpy.all(numpy.fabs(as_numpy(val) - ref[:n]) < 1e-9)
    assert numpy.all(numpy.fabs(as_numpy(jac) - jref[:n]) < 5e-5)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_derivatives_torch():
    x = torch.tensor(_X, requires_grad=True)
    with pytest.warns(galpyWarning, match="1 of the 3 points are not on a torus with"):
        out = torch.stack(_instance().actionsFreqsAngles(*x))
    jac = [torch.autograd.grad(o.sum(), x, retain_graph=True)[0].T for o in out]
    _check(out.detach(), torch.stack(jac))


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_derivatives_jit():
    # under a trace, where it is not known which points are not on a torus
    # (only the actions, for the time to compile the families of all classes)
    f = lambda x: jnp.stack(_instance()(*x))
    push = lambda t: jax.jvp(f, (jnp.asarray(_X),), (t * jnp.ones((6, 3)),))
    val, jac = jax.jit(jax.vmap(push, out_axes=(None, 2)))(jnp.eye(6)[:, :, None])
    _check(val, jac)


@pytest.mark.parametrize("backend", BACKENDS)
def test_values(backend):
    # of the other methods, also if all points are on a torus
    x = jnp.asarray(_X) if backend == "jax" else torch.tensor(_X)
    for c in (True, False):
        ref = _quiet(_instance().EccZmaxRperiRap, *_X, c=c)
        out = _quiet(_instance().EccZmaxRperiRap, *x, c=c)
        for o, r in zip(out, ref):
            assert numpy.all(numpy.fabs(as_numpy(o) - r) < 1e-9)
    ref = _instance()(*_X[:, :2])
    for o, r in zip(_instance()(*x[:, :2]), ref):
        assert numpy.all(numpy.fabs(as_numpy(o) - r) < 1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_parameter_derivatives(backend):
    # at the fitted focal lengths, which are held fixed, for a potential with a
    # parameter on the backend; the change of the fit is second order
    x = _X[:, :2]
    fd = (_reference_actions(1.01) - _reference_actions(0.99)) / 0.02
    if backend == "jax":
        # (the fit needs the values of the parameters)
        with pytest.raises(NotImplementedError, match="not supported under jax"):
            jax.jacfwd(lambda a: _setup(a)(*x)[0])(1.0)
        out = _setup(jnp.asarray(1.0))(*x)
    else:
        amp = torch.tensor(1.0, requires_grad=True)
        aA = _setup(amp)
        out = aA(*x)
        jac = [
            [torch.autograd.grad(o, amp, retain_graph=True)[0] for o in p] for p in out
        ]
        assert numpy.all(numpy.fabs(numpy.array(jac, dtype=float) - fd) < 1e-4)
        # and through the inverse
        aAI = actionAngleStaeckelTriaxialInverse.from_forward(aA, "short-axis tube")
        R = aAI(0.03, 0.93, 0.009, 1.0, 2.0, 3.0)[0]
        ref = [
            actionAngleStaeckelTriaxialInverse.from_forward(
                _setup(a), "short-axis tube"
            )(0.03, 0.93, 0.009, 1.0, 2.0, 3.0)[0]
            for a in (0.99, 1.0, 1.01)
        ]
        assert numpy.fabs(as_numpy(R.detach()) - ref[1]) < 1e-9
        grad = as_numpy(torch.autograd.grad(R.sum(), amp)[0])
        assert numpy.fabs(grad - (ref[2] - ref[0]) / 0.02) < 1e-3
    for o, r in zip(out, _reference_actions(1.0)):
        assert numpy.all(numpy.fabs(as_numpy(o) - r) < 1e-9)


@functools.lru_cache(maxsize=None)
def _reference_actions(amp):
    return numpy.array((_instance() if amp == 1.0 else _setup(amp))(*_X[:, :2]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_class_without_fit(backend, monkeypatch):
    # a warning for the class of the point, for which the fit fails
    aA = _setup()

    def fail(orbit_class):
        raise RuntimeError("no fit")

    monkeypatch.setattr(aA._fit._family, "_setup", fail)
    x = jnp.asarray(_X[:, :1]) if backend == "jax" else torch.tensor(_X[:, :1])
    with pytest.warns(galpyWarning) as record:
        out = aA(*x)
    failed = [str(r.message) for r in record if "The fit for" in str(r.message)]
    assert len(failed) == 1 and "short-axis tube class failed" in failed[0]
    for o, r in zip(out, _quiet(aA._evaluate, *_X[:, :1], _constant=True)):
        assert numpy.all(numpy.fabs(as_numpy(o) - r) < 1e-9)

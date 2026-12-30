###############################################################################
# test_backend_actionAngleStaeckelTriaxialInverse.py: the tori of
# actionAngleStaeckelTriaxialInverse on jax/torch -- values against the numpy path for
# each orbit class, for backend actions, for backend angles only, and without
# orbit_class; derivatives in the actions, the angles, the focal lengths, and a
# parameter of the potential against finite differences of the numpy path, in reverse
# and forward mode; jit, vmap, float32, errors, tori close to the boundary of a class or
# with a very small action, and pickling
###############################################################################
import functools
import pickle
import warnings

import numpy
import pytest

from galpy.actionAngle import (
    actionAngleStaeckelTriaxial,
    actionAngleStaeckelTriaxialInverse,
)
from galpy.backend import as_numpy
from galpy.potential import (
    LogarithmicHaloPotential,
    PerfectEllipsoidPotential,
    RotateAndTiltWrapperPotential,
)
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

# Actions (jr,jphi,jz) of a torus of each class in _pot()
_TORI = {
    "box": (0.4, 0.1, 0.15),
    "short-axis tube": (0.06, -0.8, 0.1),
    "inner long-axis tube": (0.486, 0.0094, 0.385),
    "outer long-axis tube": (0.05, 0.1, -0.9),
}
# (delta1, delta2, q)
_PARAMS = numpy.array([0.23, 0.3, 0.75])
_ANGLES = numpy.random.RandomState(4).uniform(-4.0, 7.0, size=(3, 6))


def _pot(q=0.75):
    return LogarithmicHaloPotential(amp=1.0, b=0.9, q=q, core=0.2)


def _arr(backend, x, **kw):
    return jnp.asarray(x, **kw) if backend == "jax" else torch.tensor(x, **kw)


def _inverse(js, params=_PARAMS, **kw):
    return actionAngleStaeckelTriaxialInverse(
        pot=_pot(params[2]),
        delta1=params[0],
        delta2=params[1],
        jrs=js[0],
        jphis=js[1],
        jzs=js[2],
        **kw,
    )


@functools.lru_cache(maxsize=None)
def _reference(orbit_class):
    js = _TORI[orbit_class]
    aAI = _inverse(js, orbit_class=orbit_class)
    return aAI, _array(aAI.xvFreqs(*js, *_ANGLES))


def _array(out):
    # (the frequencies of a single torus are numbers)
    return numpy.array(numpy.broadcast_arrays(*(as_numpy(o) for o in out)))


def _close(out, ref, tol):
    diff = _array(out) - ref
    diff[5] = (diff[5] + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
    return numpy.all(numpy.fabs(diff) < tol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit_class", list(_TORI))
def test_values_match_numpy(backend, orbit_class):
    aAI, ref = _reference(orbit_class)
    js, angles = _arr(backend, _TORI[orbit_class]), _arr(backend, _ANGLES)
    # tori that are set up with numpy
    out = aAI.xvFreqs(*js, *angles)
    assert all(type(o) is type(js) for o in out)
    assert _close(out, ref, 1e-10)
    assert _close((*out[:6], *aAI.Freqs(*js)), ref, 1e-10)
    # and on the backend
    aAI = _inverse(js, orbit_class=orbit_class)
    assert _close(aAI.xvFreqs(*js, *angles), ref, 1e-8)
    assert numpy.ndim(as_numpy(aAI.Freqs(*js)[0])) == 0
    # also for numpy arguments
    assert _close(aAI.xvFreqs(*_TORI[orbit_class], *_ANGLES), ref, 1e-8)


@pytest.mark.parametrize("backend", BACKENDS)
def test_find_class(backend):
    js = _arr(backend, numpy.array(list(_TORI.values())).T)
    aAI = _inverse(js)
    out = aAI.xvFreqs(*(j[:, None] for j in js), *_arr(backend, _ANGLES))
    for ii, orbit_class in enumerate(_TORI):
        ref = _reference(orbit_class)[1]
        assert _close([o[ii] for o in out], ref, 1e-8), (
            f"The torus found without the class is not that of the {orbit_class}"
        )
    # a pickled instance is the same
    new = pickle.loads(pickle.dumps(aAI))
    for a, b in zip(aAI.Freqs(*js), new.Freqs(*js)):
        assert numpy.all(as_numpy(a) == as_numpy(b))


# Weights of the outputs in the function that is differentiated
_WEIGHTS = numpy.random.RandomState(5).normal(size=(9, 1))
_X0 = lambda orbit_class: numpy.array([*_TORI[orbit_class], *_ANGLES[:, 0], *_PARAMS])


def _total(x, orbit_class, weights):
    aAI = _inverse(x[:3], params=x[6:], orbit_class=orbit_class)
    out = aAI.xvFreqs(*x[:3], *(x[ii][None] for ii in range(3, 6)))
    return sum((w * o).sum() for w, o in zip(weights, out))


@functools.lru_cache(maxsize=None)
def _finite_differences(orbit_class):
    x0 = _X0(orbit_class)
    out = []
    for ii in range(len(x0)):
        d = lambda h, s=numpy.eye(len(x0))[ii]: (
            (
                _total(x0 + h * s, orbit_class, _WEIGHTS)
                - _total(x0 - h * s, orbit_class, _WEIGHTS)
            )
            / (2.0 * h)
        )
        out.append((4.0 * d(1e-4) - d(2e-4)) / 3.0)
    return numpy.array(out)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit_class", list(_TORI))
def test_derivatives(backend, orbit_class):
    # with respect to the actions, the angles, the focal lengths, and the flattening
    x0, ref = _arr(backend, _X0(orbit_class)), _finite_differences(orbit_class)
    weights = _arr(backend, _WEIGHTS)
    total = lambda x: _total(x, orbit_class, weights)
    if backend == "jax":
        jac = jax.jacfwd if orbit_class == "box" else jax.grad
        out = jax.jit(jac(total))(x0)
    else:
        x0.requires_grad_(True)
        out = torch.autograd.grad(total(x0), x0)[0]
    assert numpy.all(numpy.fabs(as_numpy(out) - ref) < 1e-6 * (1.0 + numpy.fabs(ref)))


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jax_eager_derivative():
    # of tori set up with numpy, with respect to the actions
    aAI, _ = _reference("short-axis tube")
    x0 = _X0("short-axis tube")
    f = lambda js: sum(
        (w * o).sum() for w, o in zip(_WEIGHTS, aAI.xvFreqs(*js, *x0[3:6]))
    )
    out = as_numpy(jax.grad(f)(jnp.asarray(x0[:3])))
    ref = _finite_differences("short-axis tube")[:3]
    assert numpy.all(numpy.fabs(out - ref) < 1e-6 * (1.0 + numpy.fabs(ref)))


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_forward_mode_vmap():
    js, angles = torch.tensor(_TORI["box"]), torch.tensor(_ANGLES.T)
    setup = lambda js: torch.stack(_inverse(js, orbit_class="box").Freqs(*js))
    aAI = _inverse(js, orbit_class="box")
    one = lambda angles: torch.stack([o[0] for o in aAI(*js, *angles)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
        for f, x in ((setup, js), (one, angles[0])):
            rev = as_numpy(torch.autograd.functional.jacobian(f, x))
            assert numpy.amax(numpy.fabs(rev)) > 0.1
            assert numpy.all(numpy.fabs(as_numpy(torch.func.jacfwd(f)(x)) - rev) < 1e-9)
    ref = _reference("box")[1]
    assert numpy.all(
        numpy.fabs(as_numpy(torch.func.vmap(one)(angles)).T - ref[:6]) < 1e-9
    )
    # also of the set-up of the tori
    out = as_numpy(torch.func.vmap(setup)(torch.stack([js, 1.01 * js])))
    assert numpy.all(numpy.fabs(out[0] - ref[6:, 0]) < 1e-9)
    assert numpy.all(numpy.fabs(out[1] - as_numpy(setup(1.01 * js))) < 1e-9)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jax_jit_vmap():
    # without the class, and NaN for actions without a torus
    js = numpy.array([*_TORI.values(), [-0.1, 0.8, 0.1]])
    freqs = lambda js: jnp.stack(_inverse(js).Freqs(*js))
    out = as_numpy(jax.jit(jax.vmap(freqs))(jnp.asarray(js)))
    for ii, orbit_class in enumerate(_TORI):
        ref = _reference(orbit_class)[1][6:, 0]
        assert numpy.all(numpy.fabs(out[ii] - ref) < 1e-8)
    assert numpy.all(numpy.isnan(out[4]))
    none = lambda js: _inverse(js, orbit_class="inner long-axis tube").Freqs(*js)[0]
    assert numpy.isnan(jax.jit(none)(jnp.asarray([0.07, 0.5, 0.13])))
    # NaN for actions that are not those of a set-up torus
    aAI, ref = _reference("box")
    one = jax.jit(lambda js, angles: jnp.stack(aAI(*js, *angles)))
    angles = jnp.asarray(_ANGLES)
    j = jnp.asarray(_TORI["box"])
    assert _close(one(j, angles), ref[:6], 1e-9)
    assert numpy.all(numpy.isnan(as_numpy(one(1.1 * j, angles))))


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jax_copies_of_rows():
    # Many points read different copies of the constants of a torus: neither the values
    # nor the derivatives in either mode depend on this
    from galpy.actionAngle.actionAngleStaeckelTriaxialInverse_backend import _rows_for

    rng = numpy.random.RandomState(2)
    a, b = rng.normal(size=(2, 3)), rng.normal(size=(2, 3, 3))
    which = rng.randint(2, size=200)
    wa, wb = rng.normal(size=(200, 3)), rng.normal(size=(200, 3, 3))

    def total(a, b):
        ra, rb = _rows_for(jnp, [a, b], jnp.asarray(which))
        return jnp.sum(ra * wa) + jnp.sum(rb * wb), (ra, rb)

    (_, rows), grad = jax.value_and_grad(total, argnums=(0, 1), has_aux=True)(
        jnp.asarray(a), jnp.asarray(b)
    )
    forward = jax.jacfwd(lambda *x: total(*x)[0], argnums=(0, 1))(a, b)
    for val, w, row, rev, fwd in zip((a, b), (wa, wb), rows, grad, forward):
        assert numpy.all(as_numpy(row) == val[which])
        exact = numpy.array([w[which == i].sum(axis=0) for i in range(2)])
        assert numpy.all(numpy.fabs(as_numpy(rev) - exact) < 1e-12)
        assert numpy.all(numpy.fabs(as_numpy(fwd) - exact) < 1e-12)
    return None


@pytest.mark.parametrize("backend", BACKENDS)
def test_float32_in_float32_out(backend):
    # computed in float64
    f32 = lambda x: _arr(
        backend, x, dtype=jnp.float32 if backend == "jax" else torch.float32
    )
    js, angles = f32(_TORI["box"]), f32(_ANGLES)
    aAI, ref = _reference("box")
    for inverse in (aAI, _inverse(js, orbit_class="box")):
        out = (*inverse(*js, *angles), *inverse.Freqs(*js))
        assert all(str(o.dtype).endswith("float32") for o in out)
        assert _close(out, ref, 1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_errors(backend):
    js = _arr(backend, _TORI["box"])
    with pytest.raises(ValueError, match="actions have to be positive"):
        _inverse(-js, orbit_class="box")
    with pytest.raises(ValueError, match="actions have to be positive"):
        _inverse(-js)
    with pytest.raises(RuntimeError, match="No inner long-axis tube found"):
        _inverse(js, orbit_class="inner long-axis tube", maxiter=2)
    aAI = _inverse(js, orbit_class="box")
    with pytest.raises(ValueError, match="is not one of the set-up tori"):
        aAI.Freqs(*(1.1 * js))
    aAI._maxiter = 1
    with pytest.warns(galpyWarning, match="phases did not converge"):
        out = aAI(*js, *_arr(backend, _ANGLES))
    assert numpy.any(numpy.isnan(as_numpy(out[0])))


@pytest.mark.parametrize("backend", BACKENDS)
def test_extreme(backend):
    # a torus that needs many terms, with one that does not, one with a very small
    # radial action, and one with a series that does not converge
    pot = PerfectEllipsoidPotential(amp=1.0, a=1.0, b=0.8, c=0.6)
    kw = {"pot": pot, "delta1": 0.6, "delta2": numpy.sqrt(0.28)}
    names = ("jrs", "jphis", "jzs")
    for orbit_class, js in (
        ("box", ([0.042, 0.841], [0.03, 0.347], [0.041, 0.041])),
        ("short-axis tube", ([1.44830909e-09], [3.71862860e-01], [3.29773338e-01])),
    ):
        kw["orbit_class"] = orbit_class
        ref = actionAngleStaeckelTriaxialInverse(**kw, **dict(zip(names, js)))
        js = _arr(backend, js)
        aAI = actionAngleStaeckelTriaxialInverse(**kw, **dict(zip(names, js)))
        args = [as_numpy(j)[:, None] for j in js]
        out = aAI(*(j[:, None] for j in js), *_arr(backend, _ANGLES))
        assert _close(out, numpy.array(ref(*args, *_ANGLES)), 1e-6)
    j = _arr(backend, [0.12761524983362738, 0.24761046029592712, 0.015329447946677673])
    kw["orbit_class"] = "box"
    with pytest.warns(galpyWarning, match="did not converge"):
        actionAngleStaeckelTriaxialInverse(**kw, **dict(zip(names, j)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_rotation(backend):
    # tori of a potential with axes that are not (x,y,z)
    c, s = numpy.cos(0.4), numpy.sin(0.4)
    rotation = numpy.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    js = _TORI["short-axis tube"]
    aAI = actionAngleStaeckelTriaxialInverse(
        pot=RotateAndTiltWrapperPotential(pot=_pot(), orientation=rotation),
        rotation=rotation,
        delta1=_PARAMS[0],
        delta2=_PARAMS[1],
        orbit_class="short-axis tube",
        jrs=js[0],
        jphis=js[1],
        jzs=js[2],
    )
    ref = _array(aAI.xvFreqs(*js, *_ANGLES))
    out = aAI.xvFreqs(*_arr(backend, js), *_arr(backend, _ANGLES))
    assert _close(out, ref, 1e-10)


def test_lists():
    js = _TORI["box"]
    aAI = _inverse(js, orbit_class="box")
    ref = _array(aAI.xvFreqs(*js, *_ANGLES))
    assert numpy.all(_array(aAI.xvFreqs(*js, *_ANGLES.tolist())) == ref)
    Om = aAI.Freqs(*([j] for j in js))
    assert numpy.all(numpy.fabs(_array(Om)[:, 0] - ref[6:, 0]) < 1e-12)


@functools.lru_cache(maxsize=None)
def _family():
    return actionAngleStaeckelTriaxialInverse(
        pot=_pot(),
        delta1=_PARAMS[0],
        delta2=_PARAMS[1],
        orbit_class="short-axis tube",
        setup_interp=True,
        nR=5,
        nshape=5,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_family(backend):
    # evaluated with numpy: values only
    js, aAI = (0.06, -0.8, 0.1), _family()
    aA = actionAngleStaeckelTriaxial.from_inverse(aAI)
    ref = _array(aAI.xvFreqs(*js, *_ANGLES))
    x = _arr(backend, [*js, *_ANGLES[:, 0]])
    out = aAI.xvFreqs(*x)
    assert all(type(o) is type(x) for o in out)
    assert _close([o[None] if o.ndim == 0 else o for o in out], ref[:, :1], 1e-12)
    jfa = as_numpy(aA.actionsFreqsAngles(*_arr(backend, ref[:6]))[0])
    assert numpy.all(numpy.fabs(jfa - js[0]) < 1e-9)
    message = "do not support derivatives"
    param = lambda q: actionAngleStaeckelTriaxialInverse(
        pot=_pot(q), delta1=0.23, delta2=0.3, orbit_class="box", setup_interp=True
    )
    if backend == "jax":
        for f, a in (
            (lambda j: aAI(j, *js[1:], *_ANGLES[:, 0])[0][0], js[0]),
            (lambda q: param(q)._family.Dx, 0.75),
        ):
            with pytest.raises(NotImplementedError, match=message):
                jax.jacfwd(f)(a)
    else:
        with pytest.raises(NotImplementedError, match=message):
            aAI(*x.requires_grad_(True))
        with pytest.raises(NotImplementedError, match=message):
            param(torch.tensor(0.75, requires_grad=True))

###############################################################################
# test_backend_actionAngleStaeckelTriaxialInverse.py: the tori of
# actionAngleStaeckelTriaxialInverse on jax/torch -- values against the numpy path for
# each orbit class, for backend actions, for backend angles only, and without
# orbit_class; derivatives in the actions, the angles, the focal lengths, and a
# parameter of the potential against finite differences of the numpy path, in reverse
# and forward mode; jit, vmap, float32, errors, tori close to the boundary of a class or
# with a very small action, and pickling
###############################################################################
import copy
import functools
import importlib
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
    MiyamotoNagaiPotential,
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


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit_class", list(_TORI))
def test_canonical(backend, orbit_class):
    # The tori, each with its own Staeckel potential, make up a canonical transformation
    # also in a potential that is not of Staeckel form, and from_inverse is its inverse
    def transform(w):
        aAI = _inverse(w[3:], orbit_class=orbit_class)
        R, vR, vT, z, vz, phi = aAI(*w[3:], *(w[k : k + 1] for k in range(3)))
        x = [a.reshape(-1)[0] for a in (R, phi, z, vR, R * vT, vz)]
        R, phi, z, vR, Lz, vz = x
        aA = actionAngleStaeckelTriaxial.from_inverse(aAI)
        out = aA.actionsFreqsAngles(
            *(a.reshape(1) for a in (R, vR, Lz / R, z, vz, phi)), order=200
        )
        # (the coordinates, and the angles and actions of these)
        return x, [a[0] for a in (*out[6:], *out[:3])]

    w = _arr(backend, numpy.array([0.7, 1.1, 2.0, *_TORI[orbit_class]]))
    if backend == "jax":
        jac, back = (
            numpy.array(a)
            for a in jax.jit(
                jax.jacrev(lambda w: tuple(jnp.stack(a) for a in transform(w)))
            )(w)
        )
    else:
        w = w.requires_grad_(True)
        jac, back = (
            numpy.array(
                [torch.autograd.grad(a, w, retain_graph=True)[0].numpy() for a in out]
            )
            for out in transform(w)
        )
    omega = numpy.kron([[0.0, 1.0], [-1.0, 0.0]], numpy.eye(3))
    assert numpy.all(numpy.fabs(jac.T @ omega @ jac - omega) < 1e-7), (
        f"The tori of the {orbit_class} class are not a canonical transformation"
    )
    assert numpy.all(numpy.fabs(back - numpy.eye(6)) < 1e-6), (
        f"from_inverse is not the inverse for the {orbit_class} class"
    )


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


# Actions of tori of each class in the range of the families, in groups by class
_FAMILYTORI = numpy.array(
    [
        [0.2, 0.19, 0.05, 0.052, 0.604, 0.59, 0.05, 0.048],
        [0.15, 0.155, -0.9, -0.85, 0.0051, 0.0052, 0.1, 0.105],
        [0.25, 0.24, 0.1, 0.104, -0.567, -0.56, 0.9, 0.93],
    ]
)
_FAMILYANGLES = numpy.random.RandomState(5).uniform(-4.0, 7.0, size=(3, 8))


@functools.lru_cache(maxsize=None)
def _family(fit=False):
    """The families of all classes, or one with fitted focal lengths, the actions and
    angles of some points, and their (R,...,phi,Omegar,...)"""
    kw = {"delta1": 0.33, "delta2": 0.46}
    if fit:
        kw = {"delta1": "fit", "delta2": "fit", "orbit_class": "short-axis tube"}
    aAI = actionAngleStaeckelTriaxialInverse(
        pot=_pot(), setup_interp=True, nR=4, nshape=5, **kw
    )
    which = slice(2, 4) if fit else slice(None)
    js, angles = _FAMILYTORI[:, which], _FAMILYANGLES[:, which]
    return aAI, js, angles, _array(aAI.xvFreqs(*js, *angles))


def _wrap_angles(a):
    return (a + numpy.pi) % (2.0 * numpy.pi) - numpy.pi


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("fit", [False, True])
def test_family(backend, fit):
    aAI, js, angles, ref = _family(fit)
    aA = actionAngleStaeckelTriaxial.from_inverse(aAI)
    j, a = _arr(backend, js), _arr(backend, angles)
    out = aAI.xvFreqs(*j, *a)
    assert all(type(o) is type(j) for o in out)
    assert _close(out, ref, 1e-10)
    assert numpy.all(numpy.fabs(_array(aAI.Freqs(*j)) - ref[6:]) < 1e-11)
    # one torus, with numbers for its frequencies
    out = aAI.xvFreqs(*j[:, 0], *a)
    assert all(o.ndim == 0 for o in out[6:])
    assert _close(out, _array(aAI.xvFreqs(*js[:, 0], *angles)), 1e-10)
    # back
    out = aA.actionsFreqsAngles(*_arr(backend, ref[:6]))
    assert all(type(o) is type(j) for o in out)
    out = _array(out)
    assert numpy.all(numpy.fabs(out[:3] - js) < 1e-9)
    assert numpy.all(numpy.fabs(out[3:6] - ref[6:]) < 1e-9)
    assert numpy.all(numpy.fabs(_wrap_angles(out[6:] - angles)) < 1e-9)
    # float32 in, float32 out, with the accuracy of the input
    j, a = (_arr(backend, x.astype("float32")) for x in (js, angles))
    out = aAI.xvFreqs(*j, *a)
    assert all(o.dtype == j.dtype for o in out)
    assert _close(out, ref, 1e-4)


def _weighted_derivative(backend, f, x, change, weights):
    """The values of f(x) and the derivative along change of their weighted sum, in
    reverse mode, under jit for jax"""
    if backend == "jax":

        def total(x):
            out = jnp.stack(f(*x))
            return jnp.sum(out * weights), out

        grad, val = jax.jit(jax.grad(total, has_aux=True))(jnp.asarray(x))
    else:
        x = _arr("torch", x, requires_grad=True)
        val = torch.stack(f(*x))
        torch.sum(val * _arr("torch", weights)).backward()
        grad = x.grad
    return as_numpy(val), numpy.sum(as_numpy(grad) * change)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("fit", [False, True])
@pytest.mark.parametrize("inverse", [True, False])
def test_family_derivatives(backend, fit, inverse):
    aAI, js, angles, ref = _family(fit)
    rng = numpy.random.RandomState(6)
    if inverse:
        f, x, val, wrapped = aAI.xvFreqs, numpy.vstack((js, angles)), ref, slice(5, 6)
        change, eps = rng.normal(size=x.shape), 2e-3
        change[:3] *= 0.1 * js
    else:
        f = actionAngleStaeckelTriaxial.from_inverse(aAI).actionsFreqsAngles
        x, val, wrapped = ref[:6], numpy.vstack((js, ref[6:], angles)), slice(6, 9)
        change, eps = 1e-3 * rng.normal(size=x.shape), 0.1

    def wrap(diff):
        diff[wrapped] = _wrap_angles(diff[wrapped])
        return diff

    weights = rng.normal(size=val.shape)
    out, deriv = _weighted_derivative(backend, f, x, change, weights)
    assert numpy.all(numpy.fabs(wrap(out - val)) < 1e-9)
    d = lambda h: wrap(_array(f(*(x + h * change))) - _array(f(*(x - h * change))))
    num = numpy.sum((8.0 * d(eps) - d(2.0 * eps)) * weights) / 12.0 / eps
    assert numpy.fabs(deriv - num) < 1e-5 * (1.0 if inverse else 1e-2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_family_search(backend):
    # orbits in the plane z=0, which are at the edge of the range of the labels, and two
    # whose torus is only found from those of the grid
    aA = actionAngleStaeckelTriaxial.from_inverse(_family()[0])
    rng = numpy.random.RandomState(9)
    x = numpy.zeros((6, 12))
    x[0], x[1] = rng.uniform(0.7, 1.2, size=12), rng.normal(0.0, 0.2, size=12)
    x[2], x[5] = rng.uniform(0.5, 1.0, size=12), rng.uniform(0.0, 6.0, size=12)
    x[2, ::2] *= -1.0
    grid = [
        [0.8440536730314602, -0.17175001280017008, 0.005204104562514855],
        [1.2159977374463444, -0.008498168640643925, 0.09159181933786531],
    ]
    rest = [
        [-0.9151596300399113, -0.42262831894087666, 4.503326828274535],
        [0.5550821321101942, 0.6107338688609378, 1.9944878400431898],
    ]
    x = numpy.hstack((x, numpy.hstack((grid, rest)).T))
    f = aA.actionsFreqsAngles
    val, weights = _array(f(*x)), rng.normal(size=(9, 14))

    def wrap(diff):
        diff[6:] = _wrap_angles(diff[6:])
        return diff

    # for those in the plane, half of the changes are also, and half out of it, where the
    # vertical angle is not differentiable; the other two are close to another class
    change = rng.normal(size=x.shape)
    change[3:5, :6], weights[6:, 6:12] = 0.0, 0.0
    change[:, 12:] *= 0.1
    out, deriv = _weighted_derivative(backend, f, x, change, weights)
    assert numpy.all(numpy.fabs(wrap(out - val)) < 1e-9)
    d = lambda h: wrap(_array(f(*(x + h * change))) - _array(f(*(x - h * change))))
    num = numpy.sum((8.0 * d(1e-4) - d(2e-4)) * weights) / 12.0 / 1e-4
    assert numpy.fabs(deriv - num) < 1e-5


@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_family_compiled_once(monkeypatch):
    # eager jax only compiles the evaluation of a family for the first of calls with
    # arguments of the same shapes
    from galpy.actionAngle import actionAngleStaeckelTriaxialFamily_backend as backend

    traced = []
    for name in ("labels", "evaluate", "invert"):

        def record(self, *args, name=name, method=getattr(backend.Family, name)):
            traced.append(name)
            return method(self, *args)

        monkeypatch.setattr(backend.Family, name, record)
    aAI = copy.copy(_family()[0])
    aA = actionAngleStaeckelTriaxial.from_inverse(aAI)
    js, angles = _FAMILYTORI[:, 2:4], _FAMILYANGLES[:, 2:4]
    for change in (0.0, 1e-3):
        xv = aAI(*jnp.asarray(js), *jnp.asarray(angles + change))
        out = _array(aA.actionsFreqsAngles(*xv))
        assert numpy.all(numpy.fabs(out[:3] - js) < 1e-9)
        assert numpy.all(numpy.fabs(_wrap_angles(out[6:] - angles - change)) < 1e-9)
        if change == 0.0:
            assert set(traced) == {"labels", "evaluate", "invert"}
            traced.clear()
    assert len(traced) == 0
    # but again for another number of iterations
    aAI._maxiter = aAI._maxiter + 1
    aAI(*jnp.asarray(js), *jnp.asarray(angles))
    assert "evaluate" in traced


@pytest.mark.parametrize("backend", BACKENDS)
def test_family_missing(backend):
    aAI, js, angles, ref = _family()
    j, a = _arr(backend, js), _arr(backend, angles)
    # outside of the range of the families, and signs that no class has
    for bad, match in (
        ((5.0, 0.1, 0.1), "no torus with actions"),
        ((-0.1, 0.3, 0.1), "actions have to be positive"),
    ):
        with pytest.raises(ValueError, match=match):
            aAI(*_arr(backend, bad), *a)
    # NaN for the points that are not on a torus of a family: at rest at the center, far
    # away, and unbound in the approximation
    aA = actionAngleStaeckelTriaxial.from_inverse(aAI)
    x = numpy.column_stack(
        (ref[:6, 1], numpy.zeros(6), [50.0, 0.0, 0.2, 0.0, 0.0, 0.1])
    )
    x = _arr(backend, x)
    with pytest.warns(galpyWarning, match="2 of the 3 points are not on a torus"):
        out = _array(aA(*x))
    assert numpy.all(numpy.isnan(out) == numpy.array([False, True, True]))
    assert numpy.all(numpy.fabs(out[:, 0] - js[:, 1]) < 1e-9)
    if backend == "jax":
        # (only NaN under jit)
        with warnings.catch_warnings():
            warnings.simplefilter("error", galpyWarning)
            traced = jax.jit(lambda x: jnp.stack(aA(*x)))(x)
            both = jnp.column_stack((j[:, 1], jnp.array([5.0, 0.1, 0.1])))
            xv = jax.jit(lambda j: jnp.stack(aAI(*j, *a[:, 1:3])))(both)
        assert numpy.allclose(as_numpy(traced), out, atol=1e-10, equal_nan=True)
        assert numpy.all(numpy.isnan(as_numpy(xv)) == numpy.array([False, True]))
        assert numpy.all(numpy.fabs(as_numpy(xv)[:5, 0] - ref[:5, 1]) < 1e-10)
    # too few iterations for the phases
    aAI = actionAngleStaeckelTriaxialInverse(
        pot=_pot(),
        delta1=0.33,
        delta2=0.46,
        orbit_class="short-axis tube",
        setup_interp=True,
        nR=3,
        nshape=3,
        maxiter=1,
    )
    with pytest.warns(galpyWarning, match="did not converge"):
        out = _array(aAI(*j[:, 2], *a))
    assert numpy.any(numpy.isnan(out))


def _family_module():
    return importlib.import_module(actionAngleStaeckelTriaxialInverse.__module__)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "orbit_class", ["box", "short-axis tube", "inner long-axis tube"]
)
def test_family_parameters(backend, orbit_class, monkeypatch):
    # derivatives with respect to the parameters of the potential and the focal lengths,
    # for the same scale of the grid in height as for these parameters
    k = {"box": 0, "short-axis tube": 2, "inner long-axis tube": 4}[orbit_class]
    js, angles = _FAMILYTORI[:, k : k + 2], _FAMILYANGLES[:, k : k + 2]
    setup = lambda q, delta1, delta2: actionAngleStaeckelTriaxialInverse(
        pot=_pot(q),
        delta1=delta1,
        delta2=delta2,
        orbit_class=orbit_class,
        setup_interp=True,
        nR=3,
        nshape=4,
    )
    x, change = numpy.array([0.75, 0.33, 0.46]), numpy.array([0.3, 0.2, -0.2])
    aAI = setup(*x)
    height, xv = aAI._family._height, _array(aAI.xvFreqs(*js, *angles))
    family = _family_module()._Family
    monkeypatch.setattr(family, "_height_scale", staticmethod(lambda *args: height))

    def f(*x):
        aAI = setup(*x)
        aA = actionAngleStaeckelTriaxial.from_inverse(aAI)
        return [*aAI.xvFreqs(*js, *angles), *aA.actionsFreqsAngles(*xv[:6])]

    def wrap(diff):
        for angle in (slice(5, 6), slice(15, 18)):
            diff[angle] = _wrap_angles(diff[angle])
        return diff

    val = _array(f(*x))
    weights = numpy.random.RandomState(8).normal(size=val.shape)
    out, deriv = _weighted_derivative(backend, f, x, change, weights)
    assert numpy.all(numpy.fabs(wrap(out - val)) < 1e-9)
    d = lambda h: wrap(_array(f(*(x + h * change))) - _array(f(*(x - h * change))))
    num = numpy.sum((8.0 * d(1e-3) - d(2e-3)) * weights) / 0.012
    assert numpy.fabs(deriv - num) < 1e-6


def _forward_and_reverse(f, x):
    """The derivatives of f at a tensor x with torch.func.jacfwd, and the difference of
    their sum with random weights with that from backpropagation"""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
        forward = torch.func.jacfwd(f)(x)
    forward = as_numpy(forward)
    weights = numpy.random.RandomState(8).normal(size=forward.shape)
    x = x.clone().requires_grad_(True)
    torch.sum(torch.as_tensor(weights) * f(x)).backward()
    return forward, float(x.grad) - numpy.sum(weights * forward)


@pytest.mark.skipif("torch" not in BACKENDS, reason="needs torch")
def test_family_parameters_fit(monkeypatch):
    # for fitted focal lengths, derivatives are those for the fit that was done
    def setup(q):
        return actionAngleStaeckelTriaxialInverse(
            pot=_pot(q),
            delta1="fit",
            delta2="fit",
            orbit_class="short-axis tube",
            setup_interp=True,
            nR=3,
            nshape=4,
        )

    js, angles = _FAMILYTORI[:, 2:4], _FAMILYANGLES[:, 2:4]
    f = lambda q: torch.cat(
        [torch.as_tensor(o) for o in setup(q).xvFreqs(*js, *angles)]
    )
    forward, diff = _forward_and_reverse(f, torch.tensor(0.75, dtype=torch.float64))
    assert numpy.fabs(diff) < 1e-10
    rule = setup(0.75)._family._foci_rule

    def fixed_fit(family, pot):
        out = copy.copy(rule)
        out._family, out.blend = family, lambda frac: None
        return out

    monkeypatch.setattr(_family_module(), "_FociFit", fixed_fit)
    d = lambda h: as_numpy(f(0.75 + h)) - as_numpy(f(0.75 - h))
    assert numpy.all(numpy.fabs(d(1e-3) / 2e-3 - forward) < 1e-3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_family_parameters_all_classes(backend):
    js, angles = _FAMILYTORI[:, ::2], _FAMILYANGLES[:, ::2]

    def f(q):
        aAI = actionAngleStaeckelTriaxialInverse(
            pot=_pot(q), delta1=0.33, delta2=0.46, setup_interp=True, nR=3, nshape=4
        )
        return aAI.xvFreqs(*js, *angles)

    ref = _array(f(0.75))
    if backend == "jax":
        # under a trace, the class of each torus is found without the outlines
        out = as_numpy(jax.jit(lambda q: jnp.stack(f(q)))(0.75))
        assert numpy.all(numpy.fabs(out - ref) < 1e-4)
    else:
        x = torch.tensor(0.75, dtype=torch.float64)
        forward, diff = _forward_and_reverse(lambda q: torch.stack(f(q)), x)
        assert numpy.fabs(diff) < 1e-9
        assert numpy.all(numpy.amax(numpy.fabs(forward), axis=0) > 1e-3)


@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_family_parameters_thin_disk():
    # frequencies under a trace are those of NumPy, also in a thin disk
    def frequencies(q):
        pot = MiyamotoNagaiPotential(amp=0.6, a=0.4, b=0.03)
        pot += LogarithmicHaloPotential(amp=0.6, b=0.9, q=q, core=0.2)
        aAI = actionAngleStaeckelTriaxialInverse(
            pot=pot,
            delta1=0.33,
            delta2=0.46,
            orbit_class="short-axis tube",
            setup_interp=True,
            nR=4,
            nshape=5,
        )
        return aAI.xvFreqs(*js, *angles)[6:]

    js = numpy.array([[0.01, 0.05, 0.1], [0.9, 0.8, 0.7], [0.002, 0.005, 0.02]])
    angles = numpy.ones((3, 3))
    ref = _array(frequencies(0.85))
    out = as_numpy(jax.jit(lambda q: jnp.stack(frequencies(q)))(0.85))
    assert numpy.all(numpy.fabs(out / ref - 1.0) < 1e-9)


@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
@pytest.mark.parametrize(
    "orbit_class,js",
    [
        (
            "box",
            [[1.9963, 1.7454, 1.8469], [0.07, 0.114, 0.109], [0.302, 0.165, 0.081]],
        ),
        (
            "inner long-axis tube",
            [[2.0057, 1.983, 1.6985], [0.01, 0.004, 0.014], [0.389, 0.42, 0.331]],
        ),
    ],
)
def test_family_parameters_small_core(orbit_class, js, monkeypatch):
    # the numbers of points are also enough for tori that are large compared to the core
    # and the focal lengths
    module = _family_module()

    def frequencies():
        def f(q):
            aAI = actionAngleStaeckelTriaxialInverse(
                pot=LogarithmicHaloPotential(amp=1.0, b=0.9, q=q, core=0.03),
                delta1=0.1,
                delta2=0.14,
                orbit_class=orbit_class,
                setup_interp=True,
                Rmin=0.4,
                Rmax=3.0,
                nR=4,
                nshape=5,
            )
            return jnp.stack(aAI.xvFreqs(*jnp.array(js), *jnp.ones((3, 3)))[6:])

        return as_numpy(jax.jit(f)(0.75))

    out = frequencies()
    monkeypatch.setitem(module._NPHASES, orbit_class, (192, 48, 160))
    monkeypatch.setattr(module, "_CROWDING", (-0.6, 0.0, 0.5))
    assert numpy.all(numpy.fabs(out / frequencies() - 1.0) < 3e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_family_parameters_missing(backend):
    # no tori of a class for focal lengths that are too large
    kw = {"setup_interp": True, "Rmin": 1.0, "Rmax": 1.5, "nR": 3, "nshape": 3}
    setup = lambda q, **kwargs: actionAngleStaeckelTriaxialInverse(
        pot=_pot(q), delta1=1.5, delta2=1.5, **kw, **kwargs
    )
    if backend == "jax":
        # NaN under a trace
        js = jnp.array([0.05, -0.9, 0.1])
        f = lambda q: jnp.stack(setup(q, orbit_class="short-axis tube").Freqs(*js))
        assert numpy.all(numpy.isnan(as_numpy(jax.jit(f)(0.75))))
    else:
        with pytest.raises(RuntimeError, match="There is no short-axis tube"):
            setup(torch.tensor(0.75, requires_grad=True), orbit_class="short-axis tube")


@pytest.mark.parametrize("backend", BACKENDS)
def test_family_parameters_notimplemented(backend):
    def setup(q, **kwargs):
        kw = {"delta1": 0.33, "delta2": 0.46, "orbit_class": "box", **kwargs}
        return actionAngleStaeckelTriaxialInverse(
            pot=_pot(q), setup_interp=True, nR=3, nshape=3, **kw
        )

    if backend == "jax":
        derivative = lambda f: jax.jacfwd(f)(0.75)
    else:
        derivative = lambda f: f(torch.tensor(0.75, requires_grad=True))
    # the range of sizes
    with pytest.raises(NotImplementedError, match="with respect to Rmin and Rmax"):
        derivative(lambda x: setup(0.75, Rmin=0.2 * x)._family.Dx)
    if backend == "jax":
        with pytest.raises(NotImplementedError, match="delta1='fit' and delta2='fit'"):
            derivative(lambda q: setup(q, delta1="fit", delta2="fit")._family.Dx)

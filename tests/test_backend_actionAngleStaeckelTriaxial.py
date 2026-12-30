###############################################################################
# test_backend_actionAngleStaeckelTriaxial.py: actionAngleStaeckelTriaxial on
# jax/torch -- values against the numpy path for each orbit class and for
# points on turning points and symmetry planes, eager and traced; reverse-mode
# derivatives in the phase-space point, the focal lengths, and a parameter of
# the potential against finite differences of the numpy path, and at the
# turning points against those of nearby points; the increase of the order,
# unbound orbits, vmap, float32, and the estimate of the focal lengths; orbits
# with small amplitudes, and potentials with other axes or their own focal lengths;
# from_inverse
###############################################################################
import functools
import sys
import warnings

import numpy
import pytest

from galpy.actionAngle import (
    UnboundError,
    actionAngleStaeckelTriaxial,
    actionAngleStaeckelTriaxialInverse,
    estimateDeltaStaeckelTriaxial,
    estimateRotationStaeckelTriaxial,
)
from galpy.actionAngle.actionAngleStaeckelTriaxial_c import potential_in_c
from galpy.backend import as_numpy, use
from galpy.orbit import Orbit
from galpy.potential import (
    FerrersPotential,
    KuzminKutuzovStaeckelPotential,
    LogarithmicHaloPotential,
    MiyamotoNagaiPotential,
    PerfectEllipsoidPotential,
    RotateAndTiltWrapperPotential,
    TriaxialNFWPotential,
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

# (R,vR,vT,z,vz,phi)
_ORBITS = numpy.array(
    [
        [0.7, 0.2, 0.15, 0.2, 0.15, 0.5],  # box
        [1.2, 0.05, 0.62, 0.1, 0.15, 0.1],  # short-axis tube
        [0.45, 0.1, 0.35, 0.05, 0.7, 1.5],  # inner long-axis tube
        [1.1, 0.1, -0.12, 0.05, 0.62, 1.5],  # outer long-axis tube
        [1.2, 0.0, 0.62, 0.0, 0.15, 0.0],  # at a turning point, on two planes
        [0.7, 0.0, 0.0, 0.2, 0.0, 0.5],  # at rest
    ]
)
_NREGULAR = 4
_CLASSES = ["box", "short-axis tube", "inner long-axis tube", "outer long-axis tube"]
# (delta1, delta2, amp)
_PARAMS = numpy.array([0.55, 0.5, 1.1])


def _arr(backend, x, **kw):
    return jnp.asarray(x, **kw) if backend == "jax" else torch.tensor(x, **kw)


def _aA(p=_PARAMS, **kw):
    kw = {"c": False, "order": 50, **kw}
    pot = PerfectEllipsoidPotential(amp=p[2], a=1.0, b=0.8, c=0.6)
    return actionAngleStaeckelTriaxial(pot=pot, delta1=p[0], delta2=p[1], **kw)


def _all(x, p=_PARAMS, **kw):
    """Actions, frequencies, angles, and (e,zmax,rperi,rap) of orbits x"""
    aA, args = _aA(p, **kw), tuple(x[:, ii] for ii in range(6))
    return tuple(aA.actionsFreqsAngles(*args)) + tuple(aA.EccZmaxRperiRap(*args))


def _wrap(diff):
    """Differences, those of the angles between -pi and pi"""
    diff = numpy.array([as_numpy(d) for d in diff])
    diff[6:9] = (diff[6:9] + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
    return diff


@functools.lru_cache(maxsize=None)
def _expected():
    return numpy.array(_all(_ORBITS))


@pytest.mark.parametrize("backend", BACKENDS)
def test_values_match_numpy(backend):
    out = _all(_arr(backend, _ORBITS))
    assert all(type(o) is type(_arr(backend, 1.0)) for o in out)
    diff = numpy.fabs(_wrap([as_numpy(o) - e for o, e in zip(out, _expected())]))
    # (the numpy angle has the error of an arcsine at a turning point)
    assert numpy.all(diff[:, :_NREGULAR] < 1e-9)
    assert numpy.all(diff < 1e-6)
    # with C, for points without derivatives
    aA = _aA(c=True)
    x = _arr(backend, _ORBITS.T)
    out = tuple(aA.actionsFreqs(*x)) + tuple(aA.EccZmaxRperiRap(*x))
    assert all(type(o) is type(_arr(backend, 1.0)) for o in out)
    for o, e in zip(out, numpy.delete(_expected(), [6, 7, 8], axis=0)):
        assert numpy.all(numpy.fabs(as_numpy(o) - e) < 1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("c", [True, False])
def test_orbit_class(backend, c):
    out = _aA(c=c).orbit_class(*_arr(backend, _ORBITS[:_NREGULAR].T))
    assert list(out) == _CLASSES
    # numpy points with a potential that has a parameter with a derivative
    if backend == "torch":
        p = [0.55, 0.5, torch.tensor(1.1, requires_grad=True)]
        assert list(_aA(p, c=c).orbit_class(*_ORBITS[:_NREGULAR].T)) == _CLASSES


@pytest.mark.parametrize("backend", BACKENDS)
def test_derivatives(backend):
    # of a random combination of all outputs, different for each orbit
    w = numpy.random.default_rng(3).normal(size=(13, len(_ORBITS)))

    def total(x, p):
        return sum((o * _arr(backend, ww)).sum() for o, ww in zip(_all(x, p), w))

    if backend == "jax":
        grad = jax.jit(jax.grad(total, argnums=(0, 1)))
    else:

        def grad(x, p):
            x, p = (_arr("torch", a, requires_grad=True) for a in (x, p))
            return torch.autograd.grad(total(x, p), (x, p))

    gx, gp = (as_numpy(g) for g in grad(_ORBITS, _PARAMS))
    assert numpy.all(numpy.isfinite(gx)) and numpy.all(numpy.isfinite(gp))

    def fd(f, h=2e-4):  # fourth order, for each orbit
        d = lambda h: numpy.sum(w * _wrap(f(h) - f(-h)), axis=0) / (2.0 * h)
        return (4.0 * d(h / 2.0) - d(h)) / 3.0

    for ii in range(6):
        step = numpy.eye(6)[ii]
        num = fd(lambda h, s=step: numpy.array(_all(_ORBITS + h * s)))[:_NREGULAR]
        ana = gx[:_NREGULAR, ii]
        assert numpy.all(numpy.fabs(ana - num) < 1e-5 * (1.0 + numpy.fabs(num)))
    # at the turning points, where finite differences are not accurate, the
    # derivatives continue those on either side
    dx = 1e-5 * numpy.random.default_rng(1).normal(size=_ORBITS.shape)
    plus, minus = (grad(_ORBITS + sgn * dx, _PARAMS) for sgn in (1.0, -1.0))
    for mid, p, m in zip((gx, gp), plus, minus):
        mean = (as_numpy(p) + as_numpy(m)) / 2.0
        assert numpy.all(numpy.fabs(mid - mean) < 1e-4 * (1.0 + numpy.fabs(mid)))


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_forward_mode():
    # also with the C code, which has no derivatives and thus cannot be used
    from torch.autograd import forward_ad

    aA, x = _aA(c=True), torch.tensor(_ORBITS[:_NREGULAR])
    one = lambda x: torch.stack([o.reshape(()) for o in aA(*x)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
        rev = as_numpy(torch.func.vmap(torch.func.jacrev(one))(x))
        out = [torch.func.vmap(torch.func.jacfwd(one))(x)]
        out += [torch.stack([torch.func.jacfwd(one)(xx) for xx in x])]
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(x, torch.ones_like(x))
            dual = [forward_ad.unpack_dual(o).tangent for o in aA(*dual.T)]
    assert numpy.amax(numpy.fabs(rev)) > 0.1
    for o in out:
        assert numpy.all(numpy.fabs(as_numpy(o) - rev) < 1e-9)
    dual = numpy.array([as_numpy(o) for o in dual]).T
    assert numpy.all(numpy.fabs(dual - numpy.sum(rev, axis=2)) < 1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_parameter_derivatives(backend):
    # of the actions and (e,zmax,rperi,rap), in the parameters
    def total(p):
        x = _arr(backend, _ORBITS)
        aA, args = _aA(p), tuple(x[:, ii] for ii in range(6))
        return sum(o.sum() for o in aA(*args) + aA.EccZmaxRperiRap(*args))

    if backend == "jax":
        out = as_numpy(jax.jit(jax.jacfwd(total))(_PARAMS))
    else:
        p = _arr("torch", _PARAMS, requires_grad=True)
        out = as_numpy(torch.autograd.grad(total(p), p)[0])

    # with the default of using C, which cannot be used here
    one = lambda p: _aA(p, c=True)(*_ORBITS[1])[0][0]
    ref = _aA(p=_PARAMS)(*_ORBITS[1])[0][0]
    if backend == "jax":
        val = jax.value_and_grad(one)(jnp.asarray(_PARAMS))[0]
    else:
        val = one(_arr("torch", _PARAMS, requires_grad=True))
    assert numpy.fabs(as_numpy(val) - ref) < 1e-9

    def value(p):
        aA = _aA(p)
        return numpy.sum(aA(*_ORBITS.T)) + numpy.sum(aA.EccZmaxRperiRap(*_ORBITS.T))

    for ii in range(3):
        d = lambda h, s=numpy.eye(3)[ii]: (
            (value(_PARAMS + h * s) - value(_PARAMS - h * s)) / (2.0 * h)
        )
        num = (4.0 * d(1e-4) - d(2e-4)) / 3.0
        assert numpy.fabs(out[ii] - num) < 1e-8 * (1.0 + numpy.fabs(num))


@pytest.mark.parametrize("backend", BACKENDS)
def test_order_increases(backend):
    # from an order that is too low, for the orbits that need it
    x = _ORBITS[:_NREGULAR]
    out = _all(_arr(backend, x), order=6)
    diff = _wrap([as_numpy(o) - e for o, e in zip(out, _expected()[:, :_NREGULAR])])
    assert numpy.all(numpy.fabs(diff) < 1e-6)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jax_jit_vmap_unbound():
    unbound = numpy.array([0.8, 0.2, 9.0, 0.2, 0.15, 0.5])
    x = numpy.concatenate([_ORBITS[:_NREGULAR], unbound[None]])
    aA = _aA(order=6)
    with pytest.raises(UnboundError):
        aA(*jnp.asarray(x).T)
    one = lambda x: jnp.stack([o[0] for o in aA(*x)])
    for f in (
        jax.jit(lambda x: jnp.stack(aA(*x.T), axis=1)),
        jax.jit(jax.vmap(one)),
    ):
        out = numpy.asarray(f(x))
        assert numpy.all(numpy.isnan(out[-1]))
        assert numpy.all(numpy.fabs(out[:-1].T - _expected()[:3, :_NREGULAR]) < 1e-8)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_vmap_compile_unbound():
    aA, x = _aA(), torch.tensor(_ORBITS[:_NREGULAR])
    with pytest.raises(UnboundError):
        aA(*torch.tensor([0.8, 0.2, 9.0, 0.2, 0.15, 0.5]))
    one = lambda x: torch.stack([o.reshape(()) for o in aA(*x)])
    out = as_numpy(torch.func.vmap(one)(x))
    assert numpy.all(numpy.fabs(out.T - _expected()[:3, :_NREGULAR]) < 1e-9)
    # torch.compile, with derivatives
    f = lambda x: torch.stack(tuple(aA(*x.T)) + tuple(aA.EccZmaxRperiRap(*x.T)))
    x.requires_grad_(True)
    grads = []
    for g in (torch.compile(f, backend="eager"), f):
        out = g(x)
        assert numpy.all(
            numpy.fabs(as_numpy(out) - _expected()[[0, 1, 2, 9, 10, 11, 12], :4]) < 1e-9
        )
        grads.append(as_numpy(torch.autograd.grad(out.sum(), x)[0]))
    assert numpy.all(numpy.fabs(grads[0] - grads[1]) < 1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_float32_in_float32_out(backend):
    # computed in float64, returned in the dtype of float32 inputs
    f32 = jnp.float32 if backend == "jax" else torch.float32
    out = _aA().actionsFreqs(*_arr(backend, _ORBITS[:_NREGULAR].T, dtype=f32))
    for o, e in zip(out, _expected()):
        assert o.dtype == f32
        assert numpy.all(numpy.fabs(as_numpy(o) - e[:_NREGULAR]) < 1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimateDelta(backend):
    # the potential is a Staeckel potential with these focal lengths, whose
    # derivatives in the axis ratios follow from delta^2 = differences of axes^2
    R, z, phi = [0.5, 0.9, 0.3], [0.2, 0.1, 0.6], [0.4, 0.9, 1.2]

    def total(q, arr=lambda a: _arr(backend, a)):
        pot = PerfectEllipsoidPotential(amp=1.1, a=1.0, b=q[0], c=q[1])
        out = estimateDeltaStaeckelTriaxial(pot, arr(R), arr(z), phi=arr(phi))
        return out[0] + 2.0 * out[1]

    q = numpy.array([0.8, 0.6])
    if backend == "jax":
        val, g = jax.value_and_grad(total)(jnp.asarray(q))
    else:
        tq = torch.tensor(q, requires_grad=True)
        val = total(tq)
        (g,) = torch.autograd.grad(val, tq)
    # delta1^2 = a^2-b^2, delta2^2 = b^2-c^2
    d1, d2 = numpy.sqrt(1.0 - 0.8**2), numpy.sqrt(0.8**2 - 0.6**2)
    assert numpy.fabs(as_numpy(val) - d1 - 2.0 * d2) < 1e-6
    assert numpy.fabs(as_numpy(g)[0] - (-0.8 / d1 + 2.0 * 0.8 / d2)) < 1e-5
    assert numpy.fabs(as_numpy(g)[1] + 2.0 * 0.6 / d2) < 1e-5
    # numpy positions with a potential that has jax/torch parameters
    out = total(_arr(backend, q), arr=numpy.array)
    assert type(out) is type(val)
    assert numpy.fabs(as_numpy(out) - as_numpy(val)) < 1e-12


@pytest.mark.parametrize("backend", BACKENDS)
# torch-internal, under -W error: the first jvp uses torch.jit.script
@pytest.mark.filterwarnings("ignore:.*torch.jit.script.*")
def test_notfinite_and_inconsistent(backend):
    # Points that are not finite only affect their own output and derivatives,
    # also when the values are not known (jax)
    good = numpy.column_stack((_ORBITS[:4], numpy.full(4, 0.55)))
    x = good.copy()
    x[1, 0] = x[3, 6] = numpy.nan  # a position and a focal length

    def actions(x):
        return _aA()(*(x[:, ii] for ii in range(6)), delta1=x[:, 6])

    expected = numpy.array(actions(x))
    assert numpy.all(numpy.isnan(expected) == [False, True, False, True])
    # value and derivative along one direction
    if backend == "jax":
        ones = jnp.ones((4, 7))
        jvp = jax.jit(lambda x: jax.jvp(actions, (x,), (ones,)))
        runs = [jvp(jnp.asarray(y)) for y in (x, good)]
    else:
        ones = torch.ones((4, 7))
        runs = [torch.func.jvp(actions, (torch.tensor(y),), (ones,)) for y in (x, good)]
    (out, deriv), (_, ref) = (
        [numpy.array([as_numpy(o) for o in part]) for part in run] for run in runs
    )
    numpy.testing.assert_allclose(out, expected, rtol=1e-9, atol=1e-9)
    numpy.testing.assert_allclose(deriv[:, ::2], ref[:, ::2], rtol=1e-9, atol=1e-12)
    # classes
    y = numpy.array([1.45, -0.03, 0.32, -0.07, 0.55, -2.82])
    pot = PerfectEllipsoidPotential(normalize=1.0, a=1.0, b=0.8, c=0.6)
    aA = actionAngleStaeckelTriaxial(pot=pot, delta1=0.4, delta2=0.45, c=False)
    points = _arr(backend, numpy.stack([y, x[1, :6], _ORBITS[0]]).T)
    assert list(aA.orbit_class(*points)) == ["inconsistent", "none", "box"]


def _gradient(backend, func, x):
    """The gradient of a scalar function of an array"""
    if backend == "jax":
        return numpy.asarray(jax.grad(func)(jnp.asarray(x)))
    x = torch.tensor(x, requires_grad=True)
    return torch.autograd.grad(func(x), x)[0].numpy()


def _numerical(func, x, h=1e-4):
    """The same from finite differences of the numpy path"""
    out = []
    for step in h * numpy.eye(len(x)):
        diff = [float(func(x + c * step)) for c in (1.0, -1.0, 2.0, -2.0)]
        out.append((8.0 * (diff[0] - diff[1]) - diff[2] + diff[3]) / 12.0 / h)
    return numpy.array(out)


@pytest.mark.parametrize("backend", BACKENDS)
def test_small_amplitudes(backend):
    # Oscillations that are treated as harmonic: near the center of a cored halo
    # and very close to a circular orbit in the plane of a thin disk
    halo = LogarithmicHaloPotential(normalize=1.0, b=0.9, q=0.8, core=0.2)
    disk = halo + MiyamotoNagaiPotential(normalize=0.5, a=0.3, b=0.001)
    x = numpy.array(
        [
            [1e-3, 2e-3, 1e-3, 1e-3, 1e-3, 0.4],
            [1e-6, 0.0, 1e-6, 1e-6, 1e-6, 0.4],
            [0.9, 1e-5, 1.1, 1e-6, 1e-5, 0.3],
            [0.9, 0.1, 1.1, 1e-4, 1e-3, 0.3],
        ]
    )
    for pot in (halo, disk):
        aA = actionAngleStaeckelTriaxial(pot=pot, delta1=0.3, delta2=0.4, c=False)
        ref = numpy.array(aA.actionsFreqsAngles(*x.T))
        fn = lambda x: aA.actionsFreqsAngles(*(x[:, ii] for ii in range(6)))
        runs = [fn] if backend == "torch" else [fn, jax.jit(fn)]
        for run in runs:
            out = numpy.array([as_numpy(o) for o in run(_arr(backend, x))])
            numpy.testing.assert_allclose(out[:3], ref[:3], rtol=1e-8, atol=1e-15)
            numpy.testing.assert_allclose(out[3:6], ref[3:6], rtol=1e-6)
            assert numpy.all(numpy.fabs(numpy.sin((out[6:] - ref[6:]) / 2.0)) < 1e-6)
        grad = _gradient(backend, lambda x: sum(sum(o) for o in fn(x)[:6]), x)
        assert numpy.all(numpy.isfinite(grad))


@pytest.mark.parametrize("backend", BACKENDS)
def test_rotation(backend):
    # A potential with other axes: values, and derivatives with respect to the
    # phase-space point and the potential's amplitude
    y0 = numpy.append(_ORBITS[1], 1.1)

    def aA(amp):
        pot = RotateAndTiltWrapperPotential(
            pot=PerfectEllipsoidPotential(amp=amp, a=1.0, b=0.8, c=0.6),
            galaxy_pa=0.4,
            inclination=0.3,
        )
        return actionAngleStaeckelTriaxial(pot=pot, rotation=rotation, c=False)

    pot = RotateAndTiltWrapperPotential(
        pot=PerfectEllipsoidPotential(a=1.0, b=0.8, c=0.6),
        galaxy_pa=0.4,
        inclination=0.3,
    )
    rotation = estimateRotationStaeckelTriaxial(pot)
    x = _ORBITS[:_NREGULAR].T
    ref = numpy.array(aA(1.0).actionsFreqsAngles(*x))
    out = aA(1.0).actionsFreqsAngles(*_arr(backend, x))
    numpy.testing.assert_allclose(
        numpy.array([as_numpy(o) for o in out]), ref, rtol=1e-6, atol=1e-6
    )
    func = lambda y: sum(o[0] for o in aA(y[6])(*(y[ii : ii + 1] for ii in range(6))))
    numpy.testing.assert_allclose(
        _gradient(backend, func, y0), _numerical(func, y0), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_own_focal_lengths(backend):
    # Those that the potential supplies follow from its parameters, also in a
    # combined potential and in the frame of a rotated potential
    x = tuple(_ORBITS[1])

    def total(p, pa=None, twice=False):
        pot = PerfectEllipsoidPotential(amp=1.0, a=p[0], b=p[1], c=p[2], pa=pa)
        if twice:
            pot = pot + PerfectEllipsoidPotential(amp=0.1, a=p[0], b=p[1], c=p[2])
        kw = {} if pa is None else {"rotation": rotation}
        aA = actionAngleStaeckelTriaxial(pot=pot, c=False, **kw)
        return sum(o[0] for o in aA(*x))

    p0 = numpy.array([1.0, 0.8, 0.6])
    c, s = numpy.cos(0.3), numpy.sin(0.3)
    rotation = numpy.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    for kw in ({}, {"twice": True}, {"pa": 0.3}):
        func = functools.partial(total, **kw)
        numpy.testing.assert_allclose(
            _gradient(backend, func, p0), _numerical(func, p0), rtol=1e-5
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimateRotation(backend):
    # The axes do not depend on whether the potential's parameters are backend
    # arrays, and are used for the focal lengths
    R, z, phi = numpy.array([[0.8, 0.9, 1.1], [0.2, 0.1, 0.3], [0.3, 1.0, 2.0]])

    def pot(amp):
        return RotateAndTiltWrapperPotential(
            pot=PerfectEllipsoidPotential(amp=amp, a=1.0, b=0.8, c=0.6),
            galaxy_pa=0.4,
            inclination=0.3,
        )

    ref = estimateRotationStaeckelTriaxial(pot(1.0))
    out = estimateRotationStaeckelTriaxial(pot(_arr(backend, 1.0)))
    numpy.testing.assert_allclose(as_numpy(out), ref, atol=1e-10)
    for rotation in ("auto", out):
        deltas = estimateDeltaStaeckelTriaxial(
            pot(1.0), *_arr(backend, [R, z]), phi=_arr(backend, phi), rotation=rotation
        )
        numpy.testing.assert_allclose(as_numpy(deltas), [0.6, numpy.sqrt(0.28)])


@pytest.mark.parametrize("backend", BACKENDS)
def test_arrays_of_positions(backend):
    # Potentials that take scalars on numpy take arrays on the backend, also
    # inside a wrapper
    ferrers = FerrersPotential(normalize=1.0, a=1.0, b=0.8, c=0.6)
    wrapped = RotateAndTiltWrapperPotential(pot=ferrers, galaxy_pa=0.3)
    R, z, phi = numpy.array([[0.8, 1.9], [0.2, 0.1], [0.3, 1.0]])
    for pot in (ferrers, wrapped):
        ref = [pot(*p[:2], phi=p[2]) for p in zip(R, z, phi)]
        out = pot(_arr(backend, R), _arr(backend, z), phi=_arr(backend, phi))
        numpy.testing.assert_allclose(as_numpy(out), ref, rtol=1e-6)
        with pytest.raises(TypeError, match="do not accept array"):
            pot(R, z, phi=phi)
    # of any number of dimensions
    shaped = tuple(_arr(backend, a.reshape((2, 1))) for a in (R, z, phi))
    for name in ("__call__", "Rforce", "zforce", "phitorque", "R2deriv", "phi2deriv"):
        func = getattr(
            RotateAndTiltWrapperPotential(
                pot=TriaxialNFWPotential(normalize=1.0, b=0.8, c=0.6),
                galaxy_pa=0.3,
                inclination=0.2,
            ),
            name,
        )
        ref = [[func(*p[:2], phi=p[2])] for p in zip(R, z, phi)]
        out = as_numpy(func(*shaped[:2], phi=shaped[2]))
        numpy.testing.assert_allclose(out, ref, rtol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_plane_of_thin_disk(backend):
    # An orbit in the plane, where the squared momentum has a double zero
    pot = KuzminKutuzovStaeckelPotential(normalize=1.0, ac=100.0, Delta=0.45)
    aA = actionAngleStaeckelTriaxial(pot=pot, c=False)
    x = _arr(backend, [[1.0, 0.0, 1.0, 0.0, 0.0, 0.5], [1.0, 0.0, 1.0, 0.0, 1e-6, 0.5]])
    out = as_numpy(aA.actionsFreqs(*x.T)[5])
    numpy.testing.assert_allclose(out, pot.verticalfreq(1.0), rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_orbit_changed_arguments(backend):
    # Orbit sets up a new actionAngle instance when an argument changes
    pot = PerfectEllipsoidPotential(amp=1.0, a=1.0, b=0.8, c=0.6)
    o = Orbit(list(_ORBITS[1]))
    jr = lambda **kw: float(o.jr(pot=pot, type="staeckelTriaxial", c=False, **kw))
    own, other = jr(), jr(delta1=0.4)
    assert abs(own - other) > 1e-6
    delta1 = _arr(backend, 0.4)
    for kw, expected in (
        ({"delta1": delta1}, other),
        ({"delta1": delta1}, other),
        ({"delta1": _arr(backend, 0.4)}, other),
        ({"delta1": _arr(backend, 0.6)}, own),
        ({}, own),
    ):
        assert abs(jr(**kw) - expected) < 1e-10


@pytest.mark.parametrize("backend", BACKENDS)
def test_c_for_backend_parameters(backend):
    # C is used when parameters are jax/torch arrays that are not differentiated
    param = _arr(backend, 0.8)
    pot = PerfectEllipsoidPotential(a=1.0, b=param, c=0.6)
    assert potential_in_c(pot)
    ref = PerfectEllipsoidPotential(a=1.0, b=0.8, c=0.6)
    out = [
        numpy.array([as_numpy(j) for j in aA(*_ORBITS.T)])
        for aA in (
            actionAngleStaeckelTriaxial(pot=p, delta1=0.6, delta2=0.28**0.5, c=True)
            for p in (pot, ref)
        )
    ]
    assert numpy.all(numpy.fabs(out[0] - out[1]) < 1e-13)
    ts = numpy.linspace(0.0, 1.0, 3)
    for vxvv in (_ORBITS[1], _ORBITS[1][[0, 1, 2, 5]]):
        out = []
        for p in (pot, ref):
            o = Orbit(vxvv)
            o.integrate(ts, p, method="dop853_c")
            out.append(as_numpy(o.x(ts)))
        assert numpy.all(numpy.fabs(out[0] - out[1]) < 1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
def test_chunks(backend, monkeypatch):
    # large numbers of points are evaluated in chunks
    module = sys.modules["galpy.actionAngle.actionAngleStaeckelTriaxial"]
    points = _arr(backend, numpy.tile(_ORBITS, (2, 1)).T)
    aA = _aA()

    def run():
        if backend == "jax":
            out = jax.jit(lambda x: jnp.stack(aA(*x)))(points)
            grad = jax.jit(jax.grad(lambda x: jnp.stack(aA(*x)).sum()))(points)
            return [numpy.array(out), numpy.array(grad)]
        x = points.clone().requires_grad_()
        out = torch.stack(aA(*x))
        (grad,) = torch.autograd.grad(out.sum(), x)
        ranges = torch.stack(aA.EccZmaxRperiRap(*x))
        assert list(aA.orbit_class(*x)) == list(aA.orbit_class(*as_numpy(points)))
        return [as_numpy(out), as_numpy(grad), as_numpy(ranges)]

    ref = run()
    monkeypatch.setitem(module._CHUNK, backend, 3)
    for out, expected in zip(run(), ref):
        assert numpy.all(numpy.fabs(out - expected) < 1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_numpy_after_backend(backend):
    # an instance that was first evaluated on a backend gives numpy for numpy points
    aA = _aA()
    aA(*_arr(backend, _ORBITS.T))
    if backend == "torch":
        aA(*_arr(backend, _ORBITS.T, requires_grad=True))
    for method in (aA, aA.actionsFreqsAngles, aA.EccZmaxRperiRap):
        assert all(isinstance(o, numpy.ndarray) for o in method(*_ORBITS.T))


# actionAngleStaeckelTriaxial.from_inverse: each point has the Staeckel potential of
# its torus. In a potential that is not of Staeckel form, points on tori of each class
_TORI = numpy.array(
    [[0.4, 0.1, 0.15], [0.06, -0.8, 0.1], [0.486, 0.0094, 0.385], [0.05, 0.1, -0.9]]
)
# (delta1, delta2, core)
_FROMPARAMS = numpy.array([0.23, 0.3, 0.2])


@functools.lru_cache(maxsize=None)
def _inverse(orbit_class=None):
    js = _TORI if orbit_class is None else _TORI[[_CLASSES.index(orbit_class)]]
    return actionAngleStaeckelTriaxialInverse(
        pot=LogarithmicHaloPotential(normalize=1.0, b=0.9, q=0.75, core=0.2),
        delta1=0.23,
        delta2=0.3,
        orbit_class=orbit_class,
        **dict(zip(("jrs", "jphis", "jzs"), js.T)),
    )


@functools.lru_cache(maxsize=None)
def _torus_points():
    """A point on each of the tori and all outputs there"""
    angles = numpy.random.RandomState(1).uniform(0.0, 2.0 * numpy.pi, size=(3, 4))
    xv = numpy.array(_inverse()(*_TORI.T, *angles))
    aA = actionAngleStaeckelTriaxial.from_inverse(_inverse())
    return xv, numpy.array(aA.actionsFreqsAngles(*xv) + aA.EccZmaxRperiRap(*xv))


@pytest.mark.parametrize("backend", BACKENDS)
def test_from_inverse(backend):
    xv, expected = _torus_points()
    aA = actionAngleStaeckelTriaxial.from_inverse(_inverse())
    x = _arr(backend, xv)
    out = tuple(aA.actionsFreqsAngles(*x)) + tuple(aA.EccZmaxRperiRap(*x))
    assert all(type(o) is type(x) for o in out)
    diff = _wrap([as_numpy(o) - e for o, e in zip(out, expected)])
    assert numpy.all(numpy.fabs(diff) < 1e-9)
    assert list(aA.orbit_class(*x)) == _CLASSES


@pytest.mark.parametrize("backend", BACKENDS)
def test_from_inverse_other_class(backend):
    # for the inverse of a single class: points on tori of all classes (which are
    # found in a second attempt) and at rest at the center, where there is no torus
    xv, expected = _torus_points()
    xv = numpy.column_stack((xv, numpy.zeros(6)))
    aA = actionAngleStaeckelTriaxial.from_inverse(_inverse("outer long-axis tube"))
    with pytest.warns(galpyWarning) as record:
        out = numpy.array([as_numpy(o) for o in aA(*_arr(backend, xv))])
    messages = " ".join(str(w.message) for w in record)
    assert "No torus of the inverse was found through 1 of the 5 points" in messages
    assert "The tori found through 3 of the 5 points" in messages
    assert numpy.all(numpy.isnan(out[:, 4]))
    assert numpy.all(numpy.fabs(out[:, :4] - expected[:3]) < 1e-9)


@functools.lru_cache(maxsize=None)
def _from_inverse_jacobian():
    """The derivatives [output,coordinate,point] of all outputs, from differences"""
    xv = _torus_points()[0]
    aA = actionAngleStaeckelTriaxial.from_inverse(_inverse())
    f = lambda x: numpy.array(aA.actionsFreqsAngles(*x) + aA.EccZmaxRperiRap(*x))
    jac = []
    for unit in numpy.eye(6)[:, :, None]:
        d = lambda h, unit=unit: _wrap(f(xv + h * unit) - f(xv - h * unit))
        jac.append((8.0 * d(1e-4) - d(2e-4)) / 1.2e-3)
    return numpy.array(jac).transpose((1, 0, 2))


@pytest.mark.parametrize("backend", BACKENDS)
def test_from_inverse_derivatives(backend):
    xv, expected = _torus_points()
    ref = _from_inverse_jacobian()
    aA = actionAngleStaeckelTriaxial.from_inverse(_inverse())
    if backend == "jax":
        # (forward mode over all points, for the time to compile it)
        f = lambda x: jnp.stack(aA.actionsFreqsAngles(*x))
        push = lambda t: jax.jvp(f, (jnp.asarray(xv),), (t * jnp.ones((6, 4)),))
        val, jac = jax.jit(jax.vmap(push, out_axes=(None, 1)))(jnp.eye(6)[:, :, None])
        assert numpy.all(numpy.fabs(_wrap(as_numpy(val) - expected[:9])) < 1e-9)
        dev = numpy.fabs(as_numpy(jac) - ref[:9])
    else:
        x = _arr("torch", xv, requires_grad=True)
        out = tuple(aA.actionsFreqsAngles(*x)) + tuple(aA.EccZmaxRperiRap(*x))
        jac = [torch.autograd.grad(o.sum(), x, retain_graph=True)[0] for o in out]
        dev = numpy.fabs(as_numpy(torch.stack(jac)) - ref)
        # also in forward mode
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
            _, dual = torch.func.jvp(
                lambda x: torch.stack(aA(*x)), (x.detach(),), (torch.ones(6, 4),)
            )
        both = numpy.sum(as_numpy(torch.stack(jac[:3])), axis=1)
        assert numpy.all(numpy.fabs(as_numpy(dual) - both) < 1e-9)
    size = 1.0 + numpy.max(numpy.fabs(ref), axis=(0, 1))
    assert numpy.all(dev < 1e-5 * size)


def _from_parameters(p, j):
    """The actions at a point, for an inverse with parameters p"""
    aAI = actionAngleStaeckelTriaxialInverse(
        pot=LogarithmicHaloPotential(amp=1.0, b=0.9, q=0.75, core=p[2]),
        delta1=p[0],
        delta2=p[1],
        orbit_class="short-axis tube",
        jrs=j[0],
        jphis=j[1],
        jzs=j[2],
    )
    return actionAngleStaeckelTriaxial.from_inverse(aAI)


@pytest.mark.parametrize("backend", BACKENDS)
def test_from_inverse_parameter_derivatives(backend):
    # in the focal lengths and a parameter of the potential, for numpy points
    j, x = _TORI[1], _torus_points()[0][:, 1]
    if backend == "jax":
        jac = jax.jit(jax.jacfwd(lambda p: jnp.stack(_from_parameters(p, j)(*x))))
        jac = as_numpy(jac(jnp.asarray(_FROMPARAMS)))
    else:
        p = _arr("torch", _FROMPARAMS, requires_grad=True)
        jac = [
            torch.autograd.grad(o.sum(), p, retain_graph=True)[0]
            for o in _from_parameters(p, j)(*x)
        ]
        jac = as_numpy(torch.stack(jac))
    f = lambda p: numpy.ravel(_from_parameters(p, j)(*x))
    for ii, unit in enumerate(numpy.eye(3)):
        d = lambda h, unit=unit: f(_FROMPARAMS + h * unit) - f(_FROMPARAMS - h * unit)
        num = (8.0 * d(1e-4) - d(2e-4)) / 1.2e-3
        assert numpy.all(numpy.fabs(numpy.reshape(jac, (3, 3))[:, ii] - num) < 1e-6)


@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_setup_under_jit_with_traced_focal_lengths():
    # the check of the potential's symmetry is of concrete values
    pot = PerfectEllipsoidPotential(normalize=1.0, a=0.6, b=0.9, c=0.7)

    def jr(delta1, delta2):
        aA = actionAngleStaeckelTriaxial(pot=pot, delta1=delta1, delta2=delta2, c=False)
        return aA(1.0, 0.1, 1.1, 0.1, 0.1, 0.4)[0]

    ref = as_numpy(jr(0.3, 0.4))
    with use("jax", force=True):
        got = as_numpy(jax.jit(jr)(0.3, 0.4))
    numpy.testing.assert_allclose(got, ref, rtol=1e-9)

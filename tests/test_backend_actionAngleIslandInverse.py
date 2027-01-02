###############################################################################
# test_backend_actionAngleIslandInverse.py: the tori of a resonant island
# (actionAngleIslandInverse) under jax/torch -- values against the numpy path,
# derivatives in the potential's parameters, in the orbit's initial point, and
# in the evaluation's inputs, and jit of the evaluation.
###############################################################################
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

# an orbit trapped by the 1:1 resonance of the radial and vertical motions
_XV = [0.28538503, -0.19420021, -0.2512967, 0.13776989, -0.0363907, 0.3]


def _arr(backend, x, grad=False):
    if backend == "jax":
        return jnp.asarray(x)
    return torch.tensor(x, requires_grad=grad)


def _pot(amp=None):
    # MWPotential2014 with the disk's amplitude as a parameter
    from galpy.potential import MiyamotoNagaiPotential, MWPotential2014

    if amp is None:
        amp = MWPotential2014[1]._amp
    return (
        MWPotential2014[0]
        + MiyamotoNagaiPotential(amp=amp, a=3.0 / 8.0, b=0.28 / 8.0)
        + MWPotential2014[2]
    )


def _inverse(pot=None, xv=None, **kw):
    from galpy.actionAngle import actionAngleIslandInverse
    from galpy.orbit import Orbit

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return actionAngleIslandInverse(
            pot=_pot() if pot is None else pot,
            orbit=Orbit(_XV if xv is None else xv),
            **{"nmodes": (12, 128), "nloops": 150, "tol": 1e-6, **kw},
        )


_FAM = dict(amplitudes=(0.7, 1.15), nnodes=4)
_NUMPY = {}


def _numpy_inverse(family=False):
    if family not in _NUMPY:
        _NUMPY[family] = _inverse(**(_FAM if family else {}))
    return _NUMPY[family]


def _fd(f, x0, h):
    return (-f(x0 + 2 * h) + 8 * f(x0 + h) - 8 * f(x0 - h) + f(x0 - 2 * h)) / (12 * h)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("family", [False, True])
def test_values_match_numpy(backend, family):
    # A set-up from an orbit in jax/torch, and the numpy set-up evaluated at
    # jax/torch inputs, against numpy
    aAn = _numpy_inverse(family)
    aAb = _inverse(xv=_arr(backend, _XV), **(_FAM if family else {}))
    assert numpy.amax(numpy.fabs(as_numpy(aAb.actions) - aAn.actions)) < 1e-14
    assert numpy.amax(numpy.fabs(as_numpy(aAb.angles) - aAn.angles)) < 1e-13
    J = aAn.actions
    jl = J[0] * (numpy.array([0.5, 0.81, 1.3]) if family else numpy.ones(3))
    th = numpy.linspace(0.0, 6.0, 3)
    for args in [(J[0], J[1], J[2], th, 0.2, th), (jl, J[1], J[2], th, 0.2, th)]:
        ref = aAn.xvFreqs(*args)
        for aA in (aAn, aAb):
            out = aA.xvFreqs(_arr(backend, args[0]), *args[1:])
            for o, r in zip(out, ref):
                assert type(o).__module__.split(".")[0] in ("jaxlib", "torch")
                assert o.shape == numpy.shape(r)
                assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-12
    for o, r in zip(aAb.Freqs(jl, *J[1:]), aAn.Freqs(jl, *J[1:])):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-12
    eb = aAb.invariance_error(*aAb.actions)
    assert numpy.amax(numpy.fabs(as_numpy(eb) - aAn.invariance_error(*J))) < 1e-14
    with pytest.raises(ValueError, match="evaluates the tori of its orbit"):
        aAb(_arr(backend, 2.0 * J[0]), *J[1:], 0.0, 0.0, 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_derivatives_wrt_potential_and_orbit(backend):
    # The torus moves with the potential and with the orbit's initial point
    # as the orbit does: the derivatives of the point that the torus reaches
    # from the orbit's initial point, more than three loops later, against
    # finite differences of the integrated orbit
    from galpy.orbit import Orbit

    p0, tend = float(_pot()[1]._amp), 7.0
    # (without the default cut, which leaves out a mode close to a resonance)
    kw = dict(nmodes=(32, 256), nloops=400, cut=1e-5)

    def orbit(p, xv):
        o = Orbit(list(xv))
        ts = numpy.linspace(0.0, tend, 11)
        o.integrate(ts, _pot(p), method="dop853_c", rtol=1e-13, atol=1e-13)
        return numpy.array(
            [f(ts[-1]) for f in (o.R, o.vR, o.vT, o.z, o.vz, lambda t: o.phi(t))]
        )

    xv0 = numpy.array(_XV)
    fd = numpy.transpose(
        [_fd(lambda p: orbit(p, xv0), p0, 1e-4 * p0)]
        + [_fd(lambda x: orbit(p0, xv0 + x * e), 0.0, 1e-4) for e in numpy.eye(6)]
    )

    def point(p, xv):
        aA = _inverse(_pot(p), xv, **kw)
        Om = aA.Freqs(*aA.actions)
        return aA(*aA.actions, *(aA.angles[k] + Om[k] * tend for k in range(3)))

    if backend == "jax":
        g = jax.jacfwd(lambda *a: jnp.stack(point(*a)), argnums=(0, 1))(
            jnp.asarray(p0), jnp.asarray(xv0)
        )
        g = numpy.concatenate([numpy.asarray(g[0])[:, None], numpy.asarray(g[1])], 1)
    else:
        args = [_arr(backend, a, grad=True) for a in (p0, xv0)]
        g = [torch.autograd.grad(o, args, retain_graph=True) for o in point(*args)]
        g = numpy.array([[float(a), *as_numpy(b)] for a, b in g])
    # (derivatives of up to 30)
    assert numpy.amax(numpy.fabs(fd)) > 10.0
    assert numpy.amax(numpy.fabs(g - fd)) < 5e-5


@pytest.mark.parametrize("backend", BACKENDS)
def test_derivatives_wrt_inputs(backend):
    # Of a family's tori in the libration action, for each of several tori,
    # and in the angles
    aA = _numpy_inverse(True)
    J, a0 = aA.actions, numpy.array([0.6, 0.9, 1.1])

    def f(x):
        # (x = the libration actions and the angles of three points)
        return aA.xvFreqs(J[0] * x[:3], J[1], J[2], x[3:6], 0.2, x[6:])

    x0 = numpy.concatenate([a0, [0.3, 1.0, 2.0], [1.9, 3.0, 4.0]])
    fd = numpy.array(
        [_fd(lambda x: numpy.stack(f(x0 + x * e)), 0.0, 1e-3) for e in numpy.eye(9)]
    )
    if backend == "jax":
        g = jax.jacfwd(lambda x: jnp.stack(f(x)))(jnp.asarray(x0))
    else:
        g = torch.func.jacfwd(lambda x: torch.stack(f(x)))(torch.tensor(x0))
    g = numpy.moveaxis(as_numpy(g), -1, 0)
    assert numpy.amax(numpy.fabs(g - fd)) < 1e-8
    # actions that only select the torus have no derivative
    aA1 = _numpy_inverse()

    def f1(x):
        return aA1(x[0], x[1], x[2], 0.3, 0.2, 1.9)[0]

    if backend == "jax":
        g = jax.grad(f1)(jnp.asarray(aA1.actions))
    else:
        x = torch.tensor(aA1.actions, requires_grad=True)
        out = f1(x)
        g = (
            torch.autograd.grad(out, x, allow_unused=True)[0]
            if out.requires_grad
            else 0.0 * x
        )
    assert numpy.all(as_numpy(g) == 0.0)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jit():
    # The evaluation traces, for one torus and for one per point, in chunks
    # as well; the set-up, which integrates the orbit, does not
    aA = _numpy_inverse(True)
    J, th = aA.actions, numpy.linspace(0.0, 6.0, 7)
    jl = J[0] * numpy.linspace(0.5, 1.3, 7)
    for j in (J[0], jl):
        ref = numpy.stack(aA.xvFreqs(j, J[1], J[2], th, 0.2, th)[:6])
        out = jax.jit(lambda j, t: jnp.stack(aA(j, J[1], J[2], t, 0.2, t)))(j, th)
        assert numpy.amax(numpy.fabs(numpy.asarray(out) - ref)) < 1e-12
    Om = jax.jit(lambda j: jnp.stack(aA.Freqs(j, J[1], J[2])))(jl)
    ref = numpy.stack(aA.Freqs(jl, J[1], J[2]))
    assert numpy.amax(numpy.fabs(numpy.asarray(Om) - ref)) < 1e-12
    with pytest.raises(ValueError, match="cannot be done under jax.jit"):
        jax.jit(lambda xv: _inverse(xv=xv).actions)(jnp.asarray(_XV))
    with pytest.raises(ValueError, match="cannot be done under jax.jit"):
        jax.jit(lambda amp: _inverse(_pot(amp)).actions)(0.7)

###############################################################################
# test_backend_truncatedtwopower.py: multi-backend tests for TruncatedNFWPotential,
# TruncatedHernquistPotential and TruncatedTwoPowerSphericalPotential at other
# outer slopes (the Baltz, Marshall & Oguri 2009 truncation), static and with a
# time-dependent truncation radius.
#
# numpy / jax / torch value parity in every regime (the small-r Taylor series,
# the closed form or the quadrature, the outer integral's asymptotic series);
# derivatives with respect to a, rc, the tabulated rc(t) values and the outer
# slope against finite differences, jit-clean (jitted == eager, finite on both
# sides of every switch); and the gradient of an orbit through a
# MovingObjectPotential driven by a time-dependent kernel with respect to its
# rc table and its outer slope.
#
# Backends that are not installed self-skip, so this is green on numpy alone.
###############################################################################
import numpy
import pytest

from galpy.backend import as_numpy
from galpy.potential import (
    TruncatedHernquistPotential,
    TruncatedNFWPotential,
    TruncatedTwoPowerSphericalPotential,
)

# This module manages backends explicitly (parametrizes over them), so it is
# exempt from the global --backend force fixture.
pytestmark = pytest.mark.backend_managed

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

    torch.set_default_dtype(torch.float64)
    BACKENDS.append("torch")
except ImportError:  # pragma: no cover
    torch = None

AD_BACKENDS = [b for b in BACKENDS if b != "numpy"]


def _beta(beta, interpolate=False):
    # an outer slope without a closed form, as a class like the other two
    class cls(TruncatedTwoPowerSphericalPotential):
        def __init__(self, **kw):
            TruncatedTwoPowerSphericalPotential.__init__(
                self, beta=beta, interpolate=interpolate, **kw
            )

    cls.__name__ = (
        f"TruncatedTwoPowerSphericalPotential(beta={beta}, interpolate={interpolate})"
    )
    return cls


CLASSES = [TruncatedNFWPotential, TruncatedHernquistPotential, _beta(2.7)]
_TABLES = _beta(2.7, interpolate=True)
_TOL = {CLASSES[0]: 1e-13, CLASSES[1]: 1e-13, CLASSES[2]: 1e-13, _TABLES: 1e-13}

# a = 0.6, rc = 1.7: the series below r = 0.06 and the outer series beyond
# r = 17, so these points cover all three regimes
_PTS = [(1e-6, 1e-6), (0.03, 0.02), (0.7, 0.3), (3.0, -1.0), (80.0, 20.0)]
_TGRID = numpy.linspace(0.0, 4.0, 9)
_RCS = 2.0 + numpy.sin(_TGRID)
_METHODS = ["__call__", "Rforce", "zforce", "R2deriv", "z2deriv", "Rzderiv", "dens"]


def _asarray(backend_name, x):
    if backend_name == "numpy":
        return numpy.asarray(x, dtype=float)
    if backend_name == "jax":
        return jnp.asarray(x, dtype=jnp.float64)
    return torch.tensor(x, dtype=torch.float64)


def _kwargs(tdep, backend_name="numpy"):
    if tdep:
        return dict(rc=_asarray(backend_name, _RCS), n=1, tgrid=_TGRID)
    return dict(rc=1.7, n=2)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("tdep", [False, True])
@pytest.mark.parametrize("cls", CLASSES + [_TABLES])
def test_value_parity(backend_name, tdep, cls):
    # backend inputs, and backend parameters, give the numpy values
    pn = cls(amp=1.2, a=0.6, **_kwargs(tdep))
    pb = cls(amp=1.2, a=_asarray(backend_name, 0.6), **_kwargs(tdep, backend_name))
    for R, z in _PTS:
        for m in _METHODS:
            want = getattr(pn, m)(R, z, t=1.3)
            for p in (pn, pb):
                got = as_numpy(
                    getattr(p, m)(
                        _asarray(backend_name, R), _asarray(backend_name, z), t=1.3
                    )
                )
                assert numpy.fabs(got / want - 1.0) < _TOL[cls], (
                    f"{cls.__name__} {m} at (R,z)=({R},{z}) on {backend_name}"
                )
        r = numpy.sqrt(R * R + z * z)
        got = as_numpy(pb.mass(_asarray(backend_name, r), t=1.3))
        assert numpy.fabs(got / pn.mass(r, t=1.3) - 1.0) < _TOL[cls]
    return None


def _grad(backend_name, f, *args):
    """Gradient of the scalar f with respect to each of args"""
    if backend_name == "jax":
        return [
            as_numpy(g)
            for g in jax.grad(f, argnums=tuple(range(len(args))))(
                *[jnp.asarray(a) for a in args]
            )
        ]
    targs = [torch.tensor(a, requires_grad=True) for a in args]
    f(*targs).backward()
    return [as_numpy(a.grad) for a in targs]


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("cls", CLASSES + [_TABLES])
@pytest.mark.parametrize("n", [1, 2])
def test_param_grad_vs_fd(backend_name, cls, n):
    # d/da and d/drc of the potential and the radial force, in every regime,
    # against central differences
    h = 1e-6
    for R, z in _PTS:
        for m in ("__call__", "Rforce", "R2deriv"):
            f = lambda a, rc: getattr(cls(amp=1.2, a=a, rc=rc, n=n), m)(R, z)
            ga, grt = _grad(backend_name, f, 0.6, 1.7)
            fd_a = (f(0.6 + h, 1.7) - f(0.6 - h, 1.7)) / (2 * h)
            fd_rt = (f(0.6, 1.7 + h) - f(0.6, 1.7 - h)) / (2 * h)
            scale = max(numpy.fabs(fd_a), numpy.fabs(fd_rt))
            assert numpy.fabs(ga - fd_a) < 1e-7 * scale, (
                f"{cls.__name__} n={n} d{m}/da at R={R}: AD {ga} FD {fd_a}"
            )
            assert numpy.fabs(grt - fd_rt) < 1e-7 * scale, (
                f"{cls.__name__} n={n} d{m}/drc at R={R}: AD {grt} FD {fd_rt}"
            )
    return None


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("cls", CLASSES + [_beta(1.5)])
def test_total_mass_grad_vs_fd(backend_name, cls):
    # the total mass (r = inf) and its derivatives with respect to a and rc
    # (r = inf does not reach a, where 0 * inf would make them NaN)
    h = 1e-6
    for n in (1, 2):
        f = lambda a, rc: cls(amp=1.2, a=a, rc=rc, n=n).mass(numpy.inf)
        g = _grad(backend_name, f, 0.6, 1.7)
        fd = [
            (f(0.6 + h, 1.7) - f(0.6 - h, 1.7)) / (2 * h),
            (f(0.6, 1.7 + h) - f(0.6, 1.7 - h)) / (2 * h),
        ]
        assert numpy.all(numpy.fabs(numpy.array(g) - fd) < 1e-7 * f(0.6, 1.7)), (
            f"{cls.__name__} n={n}: d M_tot / d(a, rc) {g} vs FD {fd}"
        )
    return None


@pytest.mark.skipif(jax is None, reason="jax not installed")
@pytest.mark.parametrize("cls", CLASSES + [_TABLES])
def test_jit_grad_matches_eager(cls):
    # jitted gradients match the eager ones and are finite on both sides of the
    # small-r and large-r switches (each branch is evaluated at a safe point
    # where it is not used, so neither can NaN-poison the other's gradient)
    from galpy.potential.TruncatedTwoPowerSphericalPotential import (
        _LARGE_X,
        _SMALL_X,
    )

    a, rc = 0.6, 1.7
    xs = [_SMALL_X * a * (1 - 1e-9), _SMALL_X * a * (1 + 1e-9)]
    xs += [_LARGE_X * rc * (1 - 1e-9), _LARGE_X * rc * (1 + 1e-9), 1e-9, 1e6]
    for r in xs:
        f = lambda a, rc: (
            cls(amp=1.2, a=a, rc=rc, n=2).Rforce(r, 0.0)
            + cls(amp=1.2, a=a, rc=rc, n=2)(r, 0.0)
        )
        eager = jax.grad(f, argnums=(0, 1))(jnp.float64(a), jnp.float64(rc))
        jitted = jax.jit(jax.grad(f, argnums=(0, 1)))(jnp.float64(a), jnp.float64(rc))
        for e, j in zip(eager, jitted):
            assert numpy.isfinite(float(e))
            # XLA reorders the arithmetic under jit: tens of ulps (the tables'
            # derivatives sum ~3000 quadrature terms: 5e-13 measured)
            tol = 1e-12 if cls is _TABLES else 1e-13
            assert numpy.fabs(float(j) - float(e)) <= tol * numpy.fabs(float(e))
    return None


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("cls", CLASSES + [_TABLES])
def test_timedep_table_grad_vs_fd(backend_name, cls):
    # the derivative with respect to the tabulated rc values (through the
    # backend's not-a-knot spline solve) against central differences
    h = 1e-6
    for t in (0.0, 1.3, 3.9, 6.0):
        f = lambda rv: cls(amp=1.2, a=0.6, rc=rv, n=1, tgrid=_TGRID).Rforce(
            0.7, 0.3, t=t
        )
        (g,) = _grad(backend_name, f, _RCS)
        fd = numpy.array(
            [
                (f(_RCS + h * e) - f(_RCS - h * e)) / (2 * h)
                for e in numpy.eye(len(_RCS))
            ]
        )
        assert numpy.amax(numpy.fabs(g - fd)) < 1e-7 * numpy.amax(numpy.fabs(fd)), (
            f"{cls.__name__}: d Rforce / d rc-table at t={t} on {backend_name}"
        )
        if t > _TGRID[-1]:  # held at the last value: only it matters (the
            # last interval's polynomial reproduces it to round-off)
            assert numpy.amax(numpy.fabs(g[:-1])) < 1e-14 * numpy.fabs(g[-1])
    return None


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_timedep_table_shape_error(backend_name):
    # a backend rc table needs one value per tgrid time, like a numpy one
    with pytest.raises(ValueError, match="one value per tgrid time"):
        TruncatedNFWPotential(rc=_asarray(backend_name, [1.0, 2.0]), tgrid=_TGRID)
    return None


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_movingobject_timedep_orbit_grad():
    # jax.grad of an orbit's final position through a MovingObjectPotential whose
    # kernel has a time-dependent rc, with respect to the rc table and to a,
    # against central differences of C orbits
    from galpy import potential
    from galpy.orbit import Orbit

    host = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9)
    sat = Orbit([1.5, 0.0, 0.9, 0.2, 0.1, 0.0])
    sat.integrate(numpy.linspace(-0.5, 1.5, 401), host, method="dop853_c")
    tg = numpy.linspace(0.0, 1.0, 4)
    rcs = 0.6 - 0.1 * tg
    ts = numpy.linspace(0.0, 1.0, 11)
    ic = numpy.array([1.2, 0.1, 1.0, 0.1, 0.0, 0.3])

    def final_x(rv, a=0.1, method="diffrax"):
        kern = TruncatedHernquistPotential(amp=0.05, a=a, rc=rv, n=1, tgrid=tg)
        o = Orbit(jnp.asarray(ic) if method == "diffrax" else ic)
        o.integrate(
            ts,
            host + potential.MovingObjectPotential(sat, pot=kern),
            method=method,
            rtol=1e-10,
            atol=1e-10,
        )
        return o.x(ts[-1])

    g_rt, g_a = jax.grad(final_x, argnums=(0, 1))(jnp.asarray(rcs), jnp.float64(0.1))
    h = 1e-5
    fd_rt = numpy.array(
        [
            (
                final_x(rcs + h * e, method="dop853_c")
                - final_x(rcs - h * e, method="dop853_c")
            )
            / (2 * h)
            for e in numpy.eye(len(rcs))
        ]
    )
    fd_a = (
        final_x(rcs, a=0.1 + h, method="dop853_c")
        - final_x(rcs, a=0.1 - h, method="dop853_c")
    ) / (2 * h)
    scale = max(numpy.amax(numpy.fabs(fd_rt)), numpy.fabs(fd_a))
    assert numpy.amax(numpy.fabs(as_numpy(g_rt) - fd_rt)) < 1e-5 * scale
    assert numpy.fabs(float(g_a) - fd_a) < 1e-5 * scale
    return None


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("tdep", [False, True])
@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("interpolate", [False, True])
def test_beta_grad_vs_fd(backend_name, tdep, n, interpolate):
    # a backend outer slope: the quadratures, the series (whose coefficients
    # then depend on it) and the tables built from them are differentiable with
    # respect to it, in every regime; d/dbeta against central differences, and
    # the values at the closed-form slopes against the closed forms
    h = 1e-5
    kw = _kwargs(tdep) | dict(n=n, interpolate=interpolate)
    for R, z in _PTS:
        for m in ("__call__", "Rforce", "R2deriv", "dens"):
            f = lambda beta: getattr(
                TruncatedTwoPowerSphericalPotential(amp=1.2, a=0.6, beta=beta, **kw), m
            )(R, z, t=1.3)
            (g,) = _grad(backend_name, f, 2.7)
            fd = (f(2.7 + h) - f(2.7 - h)) / (2 * h)
            assert numpy.fabs(g - fd) < 1e-7 * numpy.fabs(f(2.7)), (
                f"n={n} d{m}/dbeta at R={R} on {backend_name}: AD {g} FD {fd}"
            )
        for cls, beta in (
            (TruncatedNFWPotential, 3.0),
            (TruncatedHernquistPotential, 4.0),
        ):
            p = TruncatedTwoPowerSphericalPotential(
                amp=1.2, a=0.6, beta=_asarray(backend_name, beta), **kw
            )
            got = as_numpy(p(R, z, t=1.3))
            want = cls(amp=1.2, a=0.6, **_kwargs(tdep) | dict(n=n))(R, z, t=1.3)
            assert numpy.fabs(got / want - 1.0) < 1e-10
        r = numpy.sqrt(R * R + z * z)
        f = lambda beta: TruncatedTwoPowerSphericalPotential(
            amp=1.2, a=0.6, beta=beta, **kw
        ).mass(r, t=1.3)
        (g,) = _grad(backend_name, f, 2.7)
        fd = (f(2.7 + h) - f(2.7 - h)) / (2 * h)
        assert numpy.fabs(g - fd) < 1e-7 * numpy.fabs(f(2.7))
    return None


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_beta_jit_grad():
    # jitted value and gradient with respect to every parameter, beta included,
    # match the eager ones
    def f(beta, a, rc, amp):
        p = TruncatedTwoPowerSphericalPotential(amp=amp, a=a, beta=beta, rc=rc, n=2)
        r = jnp.asarray([1e-3, 0.03, 0.7, 3.0, 80.0, jnp.inf])
        return jnp.sum(p.Rforce(r[:-1], 0.1) + p(r[:-1], 0.1)) + jnp.sum(p.mass(r))

    args = tuple(jnp.float64(v) for v in (2.7, 0.6, 1.7, 1.2))
    for F in (f, jax.grad(f, argnums=(0, 1, 2, 3))):
        eager = jax.tree_util.tree_leaves(F(*args))
        jitted = jax.tree_util.tree_leaves(jax.jit(F)(*args))
        for e, j in zip(eager, jitted):
            assert numpy.isfinite(float(e))
            assert numpy.fabs(float(j) - float(e)) <= 1e-12 * numpy.fabs(float(e))
    return None


def test_beta_errors_and_c():
    # beta <= 1 has no finite mass; interpolate=True with a traced beta builds
    # its tables in the trace
    for beta in (1.0, 0.5):
        with pytest.raises(ValueError, match="beta= must be > 1"):
            TruncatedTwoPowerSphericalPotential(beta=beta)
    assert TruncatedTwoPowerSphericalPotential(beta=2.7).hasC
    if jax is not None:
        assert TruncatedTwoPowerSphericalPotential(beta=jnp.float64(2.7)).hasC
        want = TruncatedTwoPowerSphericalPotential(beta=2.7).Rforce(1.1, 0.2)
        got = jax.jit(
            lambda beta: TruncatedTwoPowerSphericalPotential(
                beta=beta, interpolate=True
            ).Rforce(1.1, 0.2)
        )(jnp.float64(2.7))
        assert numpy.fabs(float(got) / want - 1.0) < 1e-13
    return None


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_movingobject_beta_orbit_grad():
    # jax.grad of an orbit's final position through a MovingObjectPotential
    # whose kernel has a time-dependent rc, with respect to the kernel's outer
    # slope, against central differences of C orbits
    from galpy import potential
    from galpy.orbit import Orbit

    host = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9)
    sat = Orbit([1.5, 0.0, 0.9, 0.2, 0.1, 0.0])
    sat.integrate(numpy.linspace(-0.5, 1.5, 401), host, method="dop853_c")
    tg = numpy.linspace(0.0, 1.0, 4)
    ts = numpy.linspace(0.0, 1.0, 11)
    ic = numpy.array([1.2, 0.1, 1.0, 0.1, 0.0, 0.3])

    def final_x(beta, method="diffrax"):
        kern = TruncatedTwoPowerSphericalPotential(
            amp=0.05, a=0.1, beta=beta, rc=0.6 - 0.1 * tg, n=1, tgrid=tg
        )
        o = Orbit(jnp.asarray(ic) if method == "diffrax" else ic)
        o.integrate(
            ts,
            host + potential.MovingObjectPotential(sat, pot=kern),
            method=method,
            rtol=1e-10,
            atol=1e-10,
        )
        return o.x(ts[-1])

    g = jax.grad(final_x)(jnp.float64(2.7))
    h = 1e-4
    fd = (final_x(2.7 + h, method="dop853_c") - final_x(2.7 - h, method="dop853_c")) / (
        2 * h
    )
    assert numpy.fabs(float(g) - fd) < 1e-5 * numpy.fabs(fd)
    return None


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_tables_on_backend_inputs_cached_and_pickled(backend_name):
    # numpy tables evaluated on backend inputs go to the backend once per
    # device and dtype (float32 stays float32); the copies are not pickled
    import pickle

    p = TruncatedTwoPowerSphericalPotential(
        amp=1.2, a=0.6, beta=2.7, interpolate=True, **_kwargs(True)
    )
    R, z = numpy.array([0.03, 0.7, 3.0, 80.0]), numpy.array([0.02, 0.3, -1.0, 20.0])
    want = p.Rforce(R, z, t=1.3)
    got = p.Rforce(_asarray(backend_name, R), _asarray(backend_name, z), t=1.3)
    assert numpy.all(numpy.fabs(as_numpy(got) / want - 1.0) < 1e-14)
    assert len(p._tab_dev_cache) == 1
    f32 = (jnp if backend_name == "jax" else torch).float32
    x32 = (jnp.asarray if backend_name == "jax" else torch.tensor)(R, dtype=f32)
    got32 = p.Rforce(x32, x32 * 0.0 + 0.1, t=1.3)
    assert got32.dtype == f32 and len(p._tab_dev_cache) == 2
    q = pickle.loads(pickle.dumps(p))
    assert not hasattr(q, "_tab_dev_cache")
    assert numpy.all(q.Rforce(R, z, t=1.3) == want)
    return None


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
@pytest.mark.parametrize("tdep", [False, True])
def test_tables_from_undifferentiated_backend_parameters_are_numpys(backend_name, tdep):
    # backend parameters that are not differentiated give numpy's tables, also
    # in C's arguments (whose log rc(t) spline is then the backend's own)
    kw = dict(amp=1.2, beta=2.7, interpolate=True)
    pn = TruncatedTwoPowerSphericalPotential(a=0.6, **kw, **_kwargs(tdep))
    pb = TruncatedTwoPowerSphericalPotential(
        a=_asarray(backend_name, 0.6),
        **kw | dict(beta=_asarray(backend_name, 2.7)),
        **_kwargs(tdep, backend_name),
    )
    assert isinstance(pb._lnF, numpy.ndarray)
    assert numpy.array_equal(pb._lnF, pn._lnF)
    assert numpy.array_equal(pb._lnH, pn._lnH)
    ntab = len(pn._tab_grid) + pn._lnF.size + pn._lnH.size
    cn, cb = (numpy.array(p._c_args()[-ntab:], dtype=float) for p in (pn, pb))
    assert numpy.array_equal(cb, cn)
    return None


@pytest.mark.skipif(jax is None, reason="jax not installed")
@pytest.mark.parametrize("tdep", [False, True])
def test_tables_built_under_jit(tdep):
    # tables built under jit, whose sizes cannot follow from the traced
    # parameters, match the quadrature; jit of the evaluation alone matches
    # numpy's tables
    r = numpy.array([1e-4, 0.03, 0.7, 3.0, 80.0, 2e3])

    def f(a, rc, beta, interpolate=True):
        kw = _kwargs(tdep) | dict(rc=rc)
        p = TruncatedTwoPowerSphericalPotential(
            amp=1.2, a=a, beta=beta, interpolate=interpolate, **kw
        )
        return p.Rforce(r, 0.1, t=1.3) + p(r, 0.1, t=1.3)

    rc = _RCS if tdep else 1.7
    got = jax.jit(f)(jnp.float64(0.6), jnp.asarray(rc), jnp.float64(2.7))
    want = f(0.6, rc, 2.7, interpolate=False)
    assert numpy.all(numpy.fabs(as_numpy(got) / want - 1.0) < 1e-13)
    p = _TABLES(amp=1.2, a=0.6, **_kwargs(tdep))
    got = jax.jit(lambda r: p.Rforce(r, 0.1, t=1.3))(jnp.asarray(r))
    assert numpy.all(numpy.fabs(as_numpy(got) / p.Rforce(r, 0.1, t=1.3) - 1.0) < 1e-14)
    return None

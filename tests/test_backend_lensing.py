###############################################################################
# Backend tests for galpy.lensing: values, derivatives, and compilation with
# jax and torch
###############################################################################
import functools
import warnings

import numpy
import pytest
from backend_jit_helpers import assert_jit_matches_eager

from galpy import lensing
from galpy.backend import as_numpy
from galpy.potential import (
    DoubleExponentialDiskPotential,
    HernquistPotential,
    JaffePotential,
    MiyamotoNagaiPotential,
    NFWPotential,
    PerfectEllipsoidPotential,
    PlummerPotential,
    PowerSphericalPotential,
    PowerTriaxialPotential,
    RotateAndTiltWrapperPotential,
    TriaxialGaussianPotential,
    TriaxialHernquistPotential,
    TriaxialJaffePotential,
    TriaxialNFWPotential,
    TwoPowerTriaxialPotential,
)
from galpy.util import galpyWarning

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

pytestmark = [
    pytest.mark.backend_managed,
    pytest.mark.skipif(not BACKENDS, reason="no array backend installed"),
]

_FUNCS = (
    lensing.surface_density,
    lensing.deflection,
    lensing.hessian,
    lensing.lensing_potential,
)
_X = numpy.array([[0.4, -1.1, 0.2], [0.03, 2.0, -0.5]])
_Y = numpy.array([[0.7, 0.3, -0.2], [0.01, -0.4, 1.0]])


def _arr(name, x):
    if name == "jax":
        return jnp.asarray(x, dtype=jnp.float64)
    return torch.as_tensor(x, dtype=torch.float64)


def _np(out):
    if isinstance(out, tuple):
        return numpy.stack([as_numpy(o) for o in out])
    return as_numpy(out)


def _jacobians(name, f, x):
    # forward and reverse mode
    if name == "jax":
        return jax.jacfwd(f)(x), jax.jacrev(f)(x)
    with warnings.catch_warnings():
        # torch-internal, under -W error: the first jvp loads its
        # decompositions with torch.jit.script, which warns on Python 3.14
        warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
        return torch.func.jacfwd(f)(x), torch.func.jacrev(f)(x)


@pytest.mark.parametrize(
    "pot",
    [
        NFWPotential(amp=1.3, a=2.0),
        TriaxialNFWPotential(amp=1.0, a=1.5, b=0.8, c=0.6),
        RotateAndTiltWrapperPotential(
            pot=MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.3),
            inclination=1.1,
            galaxy_pa=0.4,
        ),
    ],
    ids=["NFW", "TriaxialNFW", "tilted disk"],
)
@pytest.mark.parametrize("name", BACKENDS)
def test_values(name, pot):
    for func in _FUNCS:
        ref = _np(func(pot, _X, _Y))
        got = _np(func(pot, _arr(name, _X), _arr(name, _Y)))
        assert got.shape == ref.shape
        numpy.testing.assert_allclose(
            got, ref, rtol=1e-12, atol=1e-13 * numpy.amax(numpy.fabs(ref))
        )


@pytest.mark.parametrize("name", BACKENDS)
def test_scalar_only_potential_loop(name):
    # potentials whose methods only take scalars are evaluated point by point
    class ScalarOnly(PlummerPotential):
        def _dens(self, R, z, phi=0.0, t=0.0):
            if getattr(R, "ndim", 0) > 0:
                raise TypeError("Methods in ScalarOnly do not accept array inputs")
            return PlummerPotential._dens(self, R, z, phi=phi, t=t)

    pot, plain = ScalarOnly(amp=2.0, b=0.6), PlummerPotential(amp=2.0, b=0.6)
    x, y = _arr(name, _X[0, :2]), _arr(name, _Y[0, :2])
    got = as_numpy(lensing.surface_density(pot, x, y, n=60))
    ref = as_numpy(lensing.surface_density(plain, x, y, n=60))
    numpy.testing.assert_allclose(got, ref, rtol=1e-13)


@pytest.mark.parametrize("name", BACKENDS)
def test_double_exponential_disk(name):
    # accepts arrays with jax and torch, only scalars with numpy
    pot = DoubleExponentialDiskPotential(amp=1.0, hr=0.5, hz=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", galpyWarning)
        ref = _np(lensing.deflection(pot, 0.4, 0.7, n=20))
        got = _np(lensing.deflection(pot, _arr(name, 0.4), _arr(name, 0.7), n=20))
    numpy.testing.assert_allclose(got, ref, rtol=1e-11)


@pytest.mark.parametrize("point", [(0.4, 0.7), (0.0, 0.0)])
@pytest.mark.parametrize("name", BACKENDS)
def test_derivative_of_deflection_is_hessian(name, point):
    # also at the center, where the position is moved to R = rmin
    pot, kw = PlummerPotential(amp=2.0, b=0.6), {"rmin": 1e-4}
    xp = jnp if name == "jax" else torch
    hxx, hxy, hyy = lensing.hessian(pot, *point, **kw)
    want = numpy.array([[hxx, hxy], [hxy, hyy]])
    for jac in _jacobians(
        name,
        lambda q: xp.stack(lensing.deflection(pot, q[0], q[1], **kw)),
        _arr(name, point),
    ):
        numpy.testing.assert_allclose(as_numpy(jac), want, atol=1e-11 * hxx)


@pytest.mark.parametrize("point", [(0.4, 0.7), (1.0, 0.0), (0.0, 0.0)])
@pytest.mark.parametrize("name", BACKENDS)
def test_derivative_of_lensing_potential_is_deflection(name, point):
    # also at the reference position and at the center (R = rmin), where the
    # path quadrature is good to 2e-9
    pot, kw = PlummerPotential(amp=2.0, b=0.6), {"rmin": 1e-4}
    want = numpy.array(lensing.deflection(pot, *point, **kw))
    for jac in _jacobians(
        name,
        lambda q: lensing.lensing_potential(pot, q[0], q[1], **kw),
        _arr(name, point),
    ):
        numpy.testing.assert_allclose(as_numpy(jac), want, rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("name", BACKENDS)
def test_lensing_potential_parameter_and_reference_gradient(name):
    # Plummer: 2 M ln[(b^2+R^2)/(b^2+Rref^2)], at Python-float positions
    def psi(p):
        return lensing.lensing_potential(
            PlummerPotential(amp=2.0, b=p[0]), 0.4, 0.7, ref=(p[1], p[2])
        )

    b, xr, yr = 0.6, -0.5, 0.8
    num, den = b**2.0 + 0.65, b**2.0 + xr**2.0 + yr**2.0
    want = 8.0 * numpy.array([b / num - b / den, -xr / den, -yr / den])
    for jac in _jacobians(name, psi, _arr(name, (b, xr, yr))):
        numpy.testing.assert_allclose(as_numpy(jac), want, atol=1e-10)


@pytest.mark.parametrize("name", BACKENDS)
def test_parameter_gradient(name):
    # at Python-float positions: the backend is that of the parameter
    def sigma(a):
        return lensing.surface_density(NFWPotential(amp=1.3, a=a), 0.4, 0.7)

    h = 1e-3
    fd = (
        -sigma(2.0 + 2 * h)
        + 8.0 * sigma(2.0 + h)
        - 8.0 * sigma(2.0 - h)
        + sigma(2.0 - 2 * h)
    ) / (12.0 * h)
    for grad in _jacobians(name, sigma, _arr(name, 2.0)):
        numpy.testing.assert_allclose(float(grad), fd, rtol=1e-9)


@pytest.mark.parametrize("func", _FUNCS)
@pytest.mark.parametrize("name", BACKENDS)
def test_jit(name, func):
    pot, x, y = NFWPotential(amp=1.3, a=2.0), _arr(name, _X), _arr(name, _Y)
    xp = jnp if name == "jax" else torch

    def f(x, y):
        out = func(pot, x, y)
        return xp.stack(out) if isinstance(out, tuple) else out

    if name == "jax":
        assert_jit_matches_eager(f, x, y)
    else:
        # backend="eager": traced as for a compiled run, without a C compiler
        got = torch.compile(f, backend="eager")(x, y)
        numpy.testing.assert_allclose(as_numpy(got), as_numpy(f(x, y)), rtol=1e-12)


@pytest.mark.parametrize("name", BACKENDS)
def test_convergence_warning(name):
    # for values, also with a gradient; not under a trace, which has none
    pot = PlummerPotential(amp=2.0, b=1e-3)
    x, y = _arr(name, 3e3), _arr(name, 0.0)
    with pytest.warns(galpyWarning, match="not converged at 1 of 1 positions"):
        lensing.surface_density(pot, x, y, n=8)
    with pytest.warns(galpyWarning, match="not converged"):
        if name == "jax":
            jax.grad(lambda q: lensing.surface_density(pot, q, y, n=8))(x)
        else:
            lensing.surface_density(pot, x.clone().requires_grad_(), y, n=8)


# galpy.lensing.ellipsoidal: a potential for each way to project the density,
# with parameters p: scale (or slope), b, c, pa
_ELL_FUNCS = (
    lensing.ellipsoidal.surface_density,
    lensing.ellipsoidal.deflection,
    lensing.ellipsoidal.hessian,
)
_ZVEC = [0.3, -0.5, 0.8]
_ELL_POTS = {
    "NFW": lambda p: TriaxialNFWPotential(a=p[0], b=p[1], c=p[2], zvec=_ZVEC, pa=p[3]),
    "Hernquist": lambda p: TriaxialHernquistPotential(
        a=p[0], b=p[1], c=p[2], zvec=_ZVEC, pa=p[3]
    ),
    "Jaffe": lambda p: TriaxialJaffePotential(
        a=p[0], b=p[1], c=p[2], zvec=_ZVEC, pa=p[3]
    ),
    "perfect ellipsoid": lambda p: PerfectEllipsoidPotential(
        a=p[0], b=p[1], c=p[2], zvec=_ZVEC, pa=p[3]
    ),
    "Gaussian": lambda p: TriaxialGaussianPotential(
        sigma=p[0], b=p[1], c=p[2], zvec=_ZVEC, pa=p[3]
    ),
    "power law": lambda p: PowerTriaxialPotential(
        alpha=p[0], b=p[1], c=p[2], zvec=_ZVEC, pa=p[3]
    ),
    "two-power": lambda p: TwoPowerTriaxialPotential(
        a=p[0], alpha=1.5, beta=3.5, b=p[1], c=p[2], zvec=_ZVEC, pa=p[3]
    ),
}
# the second projects to a round surface density
_ELL_PARAMS = ((1.4, 0.8, 0.5, 0.7), (1.5, 1.0, 1.0, 0.7))
# inside, near, and far outside the scale radius, and the center
_ELL_X = numpy.array([[0.4, -1.1, 0.0], [0.03, 60.0, -0.5]])
_ELL_Y = numpy.array([[0.7, 1.0, 0.0], [0.01, -0.4, 1.0]])


def _stacked(name, out):
    xp = jnp if name == "jax" else torch
    return xp.stack(out) if isinstance(out, tuple) else out


@pytest.mark.parametrize("kind", _ELL_POTS)
@pytest.mark.parametrize("name", BACKENDS)
def test_ellipsoidal_values(name, kind):
    # eager and compiled
    x, y = _arr(name, _ELL_X), _arr(name, _ELL_Y)
    for params in _ELL_PARAMS:
        pot = _ELL_POTS[kind](params)
        for func in _ELL_FUNCS:
            ref = numpy.reshape(_np(func(pot, _ELL_X, _ELL_Y)), (-1,) + _ELL_X.shape)

            def f(x, y, pot=pot, func=func):
                return _stacked(name, func(pot, x, y))

            compiled = (
                jax.jit(f) if name == "jax" else torch.compile(f, backend="eager")
            )
            for g in (f, compiled):
                got = numpy.reshape(as_numpy(g(x, y)), ref.shape)
                assert numpy.all(
                    numpy.fabs(got - ref) <= 1e-12 * numpy.amax(numpy.fabs(ref), axis=0)
                )


@pytest.mark.parametrize("kind", _ELL_POTS)
@pytest.mark.parametrize("name", BACKENDS)
def test_ellipsoidal_derivatives(name, kind):
    # with respect to all parameters and the position, against finite
    # differences of the numpy version
    for params in _ELL_PARAMS:
        q0 = numpy.array(params + (0.4, 0.7))
        for func in _ELL_FUNCS:

            def f(q, func=func):
                return _stacked(name, func(_ELL_POTS[kind](q), q[4], q[5]))

            def fnp(q, func=func):
                return _np(func(_ELL_POTS[kind](q), q[4], q[5]))

            h = 1e-3 * numpy.eye(6)
            fd = numpy.stack(
                [
                    (
                        8.0 * (fnp(q0 + d) - fnp(q0 - d))
                        - (fnp(q0 + 2 * d) - fnp(q0 - 2 * d))
                    )
                    / 12e-3
                    for d in h
                ],
                axis=-1,
            )
            for jac in _jacobians(name, f, _arr(name, q0)):
                assert numpy.all(
                    numpy.fabs(as_numpy(jac) - fd) < 1e-8 * numpy.amax(numpy.fabs(fd))
                )


@pytest.mark.parametrize("name", BACKENDS)
def test_ellipsoidal_traced_shape(name):
    # a power law with a traced shape uses a fixed number of terms; an
    # aligned shape with a backend axis ratio
    def f(q):
        return _stacked(
            name,
            lensing.ellipsoidal.deflection(
                PowerTriaxialPotential(alpha=q[0], b=q[1], c=q[2]), 0.4, 0.7
            ),
        )

    q = (2.2, 0.2, 0.4)
    ref = _np(
        lensing.ellipsoidal.deflection(
            PowerTriaxialPotential(alpha=q[0], b=q[1], c=q[2]), 0.4, 0.7
        )
    )
    q = _arr(name, q)
    traced = jax.jit(f)(q) if name == "jax" else torch.func.vmap(f)(q[None])[0]
    for got in (f(q), traced):
        numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-12)


@pytest.mark.parametrize("name", BACKENDS)
def test_ellipsoidal_convergence_warning(name):
    pot = PerfectEllipsoidPotential(amp=1.0, a=1.0, b=0.8, c=0.6)
    x, y = _arr(name, [0.1, 10.0]), _arr(name, 3.0)
    with pytest.warns(galpyWarning, match=r"\(nu\) is not converged at 2 of 2"):
        lensing.ellipsoidal.deflection(pot, x, y, nu=6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        lensing.ellipsoidal.hessian(pot, x, y)


@pytest.mark.parametrize(
    "cls", (NFWPotential, HernquistPotential, JaffePotential, PowerSphericalPotential)
)
@pytest.mark.parametrize("name", BACKENDS)
def test_spherical_closed_forms(name, cls):
    # These use the closed forms of the ellipsoidal classes: values, derivatives
    # with respect to the position and the parameters, and compilation
    par = "alpha" if cls is PowerSphericalPotential else "a"

    def f(q, xp=numpy, **kwargs):
        pot = cls(amp=q[0], **{par: q[1]})
        funcs = (lensing.surface_density, lensing.deflection, lensing.hessian)
        out = []
        for func in funcs:
            val = func(pot, q[2], q[3], **kwargs)
            out.extend(val if isinstance(val, tuple) else (val,))
        return xp.stack(out)

    q0 = numpy.array([1.3, 1.7, 0.4, -0.7])
    ref = f(q0)
    # (the line-of-sight rule converges slowly for a power law)
    numpy.testing.assert_allclose(f(q0, method="los"), ref, rtol=1e-7)
    xp = jnp if name == "jax" else torch
    numpy.testing.assert_allclose(_np(f(_arr(name, q0), xp)), ref, rtol=1e-13)
    if name == "jax":
        assert_jit_matches_eager(lambda q: f(q, xp), _arr(name, q0), rtol=1e-12)
    h = 1e-3
    fd = numpy.stack(
        [
            (8.0 * (f(q0 + d) - f(q0 - d)) - f(q0 + 2.0 * d) + f(q0 - 2.0 * d))
            / (12.0 * h)
            for d in h * numpy.eye(4)
        ],
        axis=-1,
    )
    for jac in _jacobians(name, lambda q: f(q, xp), _arr(name, q0)):
        numpy.testing.assert_allclose(
            _np(jac), fd, rtol=1e-7, atol=1e-8 * numpy.amax(numpy.fabs(fd))
        )


@pytest.mark.parametrize("name", BACKENDS)
def test_spherical_power_law_slope_range(name):
    # The closed form holds for 1 < alpha < 3; for other values the line of
    # sight is used, except when alpha is traced: then the result is NaN
    def f(alpha):
        return lensing.deflection(
            PowerSphericalPotential(amp=1.0, alpha=alpha), 0.4, 0.7
        )[0]

    numpy.testing.assert_allclose(_np(f(_arr(name, 3.2))), f(3.2), rtol=1e-10)
    if name == "jax":
        compiled = jax.jit(f)
        assert numpy.isnan(_np(compiled(_arr(name, 3.2))))
        numpy.testing.assert_allclose(
            _np(compiled(_arr(name, 1.8))), f(1.8), rtol=1e-12
        )


@pytest.mark.parametrize("alpha", (1.6, 2.0, 2.7))
@pytest.mark.parametrize("name", BACKENDS)
def test_circular_power_law(name, alpha):
    # Values, single precision, and the derivatives with respect to the
    # position and the slope of the form for a circular projection
    pot = PowerSphericalPotential(amp=1.3, alpha=alpha)
    x, y = numpy.array([0.4, -30.0, 1e-3]), numpy.array([0.7, 2.0, 0.0])
    for func in (lensing.deflection, lensing.hessian):
        ref = numpy.array(func(pot, x, y))
        out = func(pot, _arr(name, x), _arr(name, y))
        numpy.testing.assert_allclose([_np(o) for o in out], ref, rtol=1e-13)
        convert = jnp.asarray if name == "jax" else torch.as_tensor
        single = [convert(v.astype("float32")) for v in (x, y)]
        size = numpy.sqrt((ref**2.0).sum(axis=0))
        for o, r in zip(func(pot, *single), ref):
            assert _np(o).dtype == numpy.float32
            assert numpy.all(numpy.abs(_np(o) - r) < 1e-6 * size)

    def f(p, i):
        return lensing.deflection(
            PowerSphericalPotential(amp=1.3, alpha=p[2]), p[0], p[1]
        )[i]

    h, eps = lensing.hessian(pot, 0.4, 0.7), 1e-5
    for i in range(2):
        up, down = (f((0.4, 0.7, alpha + d), i) for d in (eps, -eps))
        expected = [h[i], h[i + 1], (up - down) / (2.0 * eps)]
        for jac in _jacobians(name, lambda p: f(p, i), _arr(name, [0.4, 0.7, alpha])):
            numpy.testing.assert_allclose(_np(jac), expected, rtol=1e-8)


@pytest.mark.parametrize("q", (0.7, 0.99))
@pytest.mark.parametrize("name", BACKENDS)
def test_elliptical_few_positions_near_foci(name, q):
    # The form for positions near a focus is evaluated for the chunks of
    # positions that have one there: many positions, of which none, a few, or
    # many are near a focus, in any order and shape; also under jit and vmap
    rng = numpy.random.default_rng(6)
    x, y = rng.uniform(1.0, 5.0, (2, 10, 30))
    focus = 1.5 * numpy.sqrt(1.0 - q**2.0)
    if name == "jax":
        jit, vmap, grad = jax.jit, jax.vmap, jax.grad
    else:
        jit = lambda f: torch.compile(f, backend="eager")  # noqa: E731
        vmap, grad = torch.func.vmap, torch.func.grad
    for cls in (
        TriaxialNFWPotential,
        TriaxialHernquistPotential,
        TriaxialJaffePotential,
    ):
        pot = cls(amp=1.3, a=1.5, b=q, c=q)
        # (compiled once)
        wrapped = [
            (func, [w(functools.partial(func, pot)) for w in (lambda f: f, jit, vmap)])
            for func in (lensing.deflection, lensing.hessian)
        ]
        for number in (0, 3, 200):
            near = rng.permutation(300)[:number]
            x.flat[near] = focus + rng.uniform(-0.05, 0.05, number)
            y.flat[near] = rng.uniform(-0.05, 0.05, number)
            bx, by = _arr(name, x), _arr(name, y)
            for func, evaluations in wrapped:
                ref = numpy.array(func(pot, x, y))
                for evaluate in evaluations:
                    out = evaluate(bx, by)
                    out = numpy.stack([_np(o) for o in out])
                    diff = numpy.abs(out - ref) / numpy.abs(ref).max(axis=0)
                    assert numpy.all(diff < 1e-12)
        # the derivative of the deflection, through the chunks
        jac = grad(lambda x: lensing.deflection(pot, x, by)[0].sum())(bx)
        numpy.testing.assert_allclose(
            _np(jac), lensing.hessian(pot, x, y)[0], rtol=1e-9, atol=1e-9
        )


@pytest.mark.parametrize("name", BACKENDS)
def test_second_line_of_sight_rule(name):
    # Far inside of the scales of the potential, the first line-of-sight rule
    # is not converged and the second one is used, for each component and
    # position: values, derivatives, and compilation
    x = numpy.array([1e-12, 1e-9, 0.4, 3.0])
    y = numpy.array([2e-12, 0.0, 0.7, -1.0])

    def f(q, x, y, xp=numpy):
        pot = PlummerPotential(amp=1.0, b=q) + MiyamotoNagaiPotential(a=1.0, b=0.1)
        return xp.stack(lensing.deflection(pot, x, y, method="los"))

    xp = jnp if name == "jax" else torch
    ref, h = f(0.8, x, y), 1e-3
    fd = (
        8.0 * (f(0.8 + h, x, y) - f(0.8 - h, x, y))
        - f(0.8 + 2.0 * h, x, y)
        + f(0.8 - 2.0 * h, x, y)
    ) / (12.0 * h)
    q, bx, by = (_arr(name, v) for v in (0.8, x, y))
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        numpy.testing.assert_allclose(_np(f(q, bx, by, xp)), ref, rtol=1e-12)
    for jac in _jacobians(name, lambda q: f(q, bx, by, xp), q):
        numpy.testing.assert_allclose(_np(jac), fd, rtol=1e-8)
    # Traced: the choice is made in the compiled function
    if name == "jax":
        g = lambda q, x, y: f(q, x, y, xp)
        assert_jit_matches_eager(g, q, bx, by, rtol=1e-12)
        jac = jax.jit(jax.jacrev(g))(q, bx, by)
        numpy.testing.assert_allclose(_np(jac), fd, rtol=1e-8)
        batched = jax.vmap(lambda x, y: f(q, x, y, xp))(bx, by)
    else:
        batched = torch.func.vmap(lambda x, y: f(q, x, y, xp))(bx, by)
    numpy.testing.assert_allclose(_np(batched).T, ref, rtol=1e-12)
    # Single precision
    f32 = jnp.float32 if name == "jax" else torch.float32
    q, bx, by = (xp.asarray(v, dtype=f32) for v in (0.8, x, y))
    out = f(q, bx, by, xp)
    assert out.dtype == f32
    numpy.testing.assert_allclose(_np(out), ref, rtol=1e-5)


@pytest.mark.parametrize("name", BACKENDS)
def test_lensing_potential_edge_on_thin_disk(name):
    # The path of the lensing potential is bisected where the deflection
    # changes within the thickness of the disk: values, derivatives, and
    # compilation, against NumPy and finite differences of it
    x, y = numpy.array([-0.8, 0.3, 0.9]), numpy.array([0.5, -1.1, 0.02])

    def f(q, x, y):
        pot = RotateAndTiltWrapperPotential(
            pot=MiyamotoNagaiPotential(a=0.4, b=q),
            inclination=numpy.pi / 2.0,
            galaxy_pa=0.0,
        )
        return lensing.lensing_potential(pot, x, y, n=100)

    ref, h = f(0.04, x, y), 1e-4
    fd = (
        8.0 * (f(0.04 + h, x, y) - f(0.04 - h, x, y))
        - f(0.04 + 2.0 * h, x, y)
        + f(0.04 - 2.0 * h, x, y)
    ) / (12.0 * h)
    q, bx, by = (_arr(name, v) for v in (0.04, x, y))
    numpy.testing.assert_allclose(_np(f(q, bx, by)), ref, rtol=1e-12)
    for jac in _jacobians(name, lambda q: f(q, bx, by), q):
        numpy.testing.assert_allclose(_np(jac), fd, rtol=1e-7)
    # Traced: the panels are chosen in the compiled function
    if name == "jax":
        assert_jit_matches_eager(f, q, bx, by, rtol=1e-12)
        jac = jax.jit(jax.jacrev(f))(q, bx, by)
        numpy.testing.assert_allclose(_np(jac), fd, rtol=1e-7)
        batched = jax.jit(jax.vmap(f, (None, 0, 0)))(q, bx, by)
        numpy.testing.assert_allclose(_np(batched), ref, rtol=1e-12)
    else:
        batched = torch.func.vmap(f, (None, 0, 0))(q, bx[:1], by[:1])
        numpy.testing.assert_allclose(_np(batched), ref[:1], rtol=1e-12)
    # Single precision
    f32 = jnp.float32 if name == "jax" else torch.float32
    out = f(
        *(
            _arr(name, v).astype(f32) if name == "jax" else _arr(name, v).to(f32)
            for v in (0.04, x, y)
        )
    )
    assert out.dtype == f32
    numpy.testing.assert_allclose(_np(out), ref, rtol=1e-5)


@pytest.mark.parametrize("cls", (TriaxialNFWPotential, TriaxialHernquistPotential))
@pytest.mark.parametrize("name", BACKENDS)
def test_nfw_and_hernquist_closed_forms(name, cls):
    # Circular projection: closed forms, through the scale radius and over many
    # decades; otherwise a one-dimensional integral for the lensing potential.
    # The derivatives of the potential are the deflection, and those with
    # respect to the shape at a circular one are not lost
    r = numpy.array([1e-7, 1e-3, 0.3, 1.3, 1.3 * (1.0 + 1e-9), 1.6, 40.0, 1e6])
    x, y = r * numpy.cos(0.7), r * numpy.sin(0.7)
    bx, by = _arr(name, x), _arr(name, y)
    # (eager jax compiles each operation on its own)
    jit = jax.jit if name == "jax" else lambda f: f
    pots = (cls(amp=2.0, a=1.3, b=1.0, c=0.6), cls(amp=2.0, a=1.3, b=0.7, c=0.6))
    for pot in pots:
        for func in (lensing.deflection, lensing.hessian, lensing.lensing_potential):
            numpy.testing.assert_allclose(
                _np(jit(functools.partial(func, pot))(bx, by)),
                _np(func(pot, x, y)),
                rtol=1e-11,
            )

        def f(q, y=by):
            # (nu for the potential of the elliptical NFW lens, whose
            # derivative at R = 1e6 is good to 4e-8 with the default 64)
            return lensing.lensing_potential(pot, q, y, nu=128).sum()

        ax, _ = lensing.deflection(pot, x, y)
        for grad in _jacobians(name, jit(f), bx):
            numpy.testing.assert_allclose(_np(grad), ax, rtol=1e-9)
    f32 = jnp.float32 if name == "jax" else torch.float32
    xp = jnp if name == "jax" else torch
    s = slice(1, 6)
    psi = lensing.lensing_potential(
        pots[0], xp.asarray(x[s], dtype=f32), xp.asarray(y[s], dtype=f32)
    )
    assert psi.dtype == f32
    numpy.testing.assert_allclose(
        _np(psi), lensing.lensing_potential(pots[0], x[s], y[s]), rtol=1e-4
    )

    def g(p):
        pot = cls(amp=p[0], a=p[1], b=p[2], c=0.6)
        return lensing.lensing_potential(pot, bx[2:6], by[2:6])

    p, h = numpy.array([2.0, 1.3, 1.0]), 1e-3
    x, y = x[2:6], y[2:6]

    def ref(p):
        # (Hernquist and NFW with b != 1 also at p[2] = 1 +/- h)
        return lensing.lensing_potential(cls(amp=p[0], a=p[1], b=p[2], c=0.6), x, y)

    fd = numpy.stack(
        [
            (8.0 * (ref(p + d) - ref(p - d)) - ref(p + 2.0 * d) + ref(p - 2.0 * d))
            / (12.0 * h)
            for d in h * numpy.eye(3)
        ],
        axis=-1,
    )
    for jac in _jacobians(name, jit(g), _arr(name, p)):
        numpy.testing.assert_allclose(_np(jac), fd, rtol=1e-7, atol=1e-10)
    if name == "jax":
        assert_jit_matches_eager(g, _arr(name, p), rtol=1e-12)


def _halo_and_disk(p):
    # an ellipsoidal component and one that is integrated along the line of sight
    return TriaxialNFWPotential(
        amp=p[0], a=1.5, b=p[1], c=0.6, zvec=_ZVEC, pa=0.7
    ) + MiyamotoNagaiPotential(amp=0.7, a=p[2], b=0.3)


@pytest.mark.parametrize("func", _FUNCS)
@pytest.mark.parametrize("name", BACKENDS)
def test_sum_of_ellipsoidal_and_other(name, func):
    # both ways to compute the parts of a sum, eager and compiled, and its
    # parameter derivatives at Python-float positions
    params = (1.3, 0.8, 0.5)
    pot = _halo_and_disk(params)
    ref = _np(func(pot, _X, _Y))

    def f(x, y):
        return _stacked(name, func(pot, x, y))

    compiled = jax.jit(f) if name == "jax" else torch.compile(f, backend="eager")
    for g in (f, compiled):
        got = as_numpy(g(_arr(name, _X), _arr(name, _Y)))
        numpy.testing.assert_allclose(
            got, ref, rtol=1e-12, atol=1e-13 * numpy.amax(numpy.fabs(ref))
        )

    def fnp(p):
        return _np(func(_halo_and_disk(p), 0.4, 0.7))

    h = 1e-3 * numpy.eye(3)
    fd = numpy.stack(
        [
            (
                8.0 * (fnp(params + d) - fnp(params - d))
                - (fnp(params + 2 * d) - fnp(params - 2 * d))
            )
            / 12e-3
            for d in h
        ],
        axis=-1,
    )
    for jac in _jacobians(
        name,
        lambda p: _stacked(name, func(_halo_and_disk(p), 0.4, 0.7)),
        _arr(name, params),
    ):
        numpy.testing.assert_allclose(
            as_numpy(jac), fd, rtol=0.0, atol=1e-8 * numpy.amax(numpy.fabs(fd))
        )


@pytest.mark.parametrize(
    "func",
    (
        lensing.convergence,
        lensing.reduced_deflection,
        lensing.shear,
        lensing.magnification,
    ),
)
@pytest.mark.parametrize("name", BACKENDS)
def test_distances(name, func):
    # values and derivatives with respect to position (an array) and the
    # distances, also at NumPy positions and under a trace
    pot = TriaxialNFWPotential(amp=5.0, a=1.5, b=0.8, c=0.6)
    q0 = numpy.array([0.4, 1.0, 1.8, 1.3])
    unit = 1e5  # of the distances: close to critical

    def f(q):
        x = q[0] * _arr(name, [1.0, -0.5])
        return _stacked(name, func(pot, x, 0.7, *(unit * q[1:])))

    def fnp(q):
        return _np(func(pot, q[0] * numpy.array([1.0, -0.5]), 0.7, *(unit * q[1:])))

    ref = fnp(q0)
    numpy.testing.assert_allclose(as_numpy(f(_arr(name, q0))), ref, rtol=1e-12)
    at_numpy = func(
        pot, q0[0] * numpy.array([1.0, -0.5]), 0.7, *(unit * _arr(name, q0[1:]))
    )
    numpy.testing.assert_allclose(_np(at_numpy), ref, rtol=1e-12)
    traced = (
        jax.jit(f)(_arr(name, q0))
        if name == "jax"
        else torch.func.vmap(f)(_arr(name, q0)[None])[0]
    )
    numpy.testing.assert_allclose(as_numpy(traced), ref, rtol=1e-12)
    h = 1e-3 * numpy.eye(4)
    fd = numpy.stack(
        [
            (8.0 * (fnp(q0 + d) - fnp(q0 - d)) - (fnp(q0 + 2 * d) - fnp(q0 - 2 * d)))
            / 12e-3
            for d in h
        ],
        axis=-1,
    )
    for jac in _jacobians(name, f, _arr(name, q0)):
        numpy.testing.assert_allclose(
            as_numpy(jac), fd, rtol=0.0, atol=1e-8 * numpy.amax(numpy.fabs(fd))
        )


@pytest.mark.parametrize("name", BACKENDS)
def test_distances_must_be_positive(name):
    pot = NFWPotential(amp=1.3, a=2.0)
    with pytest.raises(ValueError, match="must be positive"):
        lensing.critical_surface_density(pot, _arr(name, -1.0), 2.0, 1.0)


@pytest.mark.parametrize("name", BACKENDS)
def test_physical_output(name):
    # Same conversion as for NumPy input, also of a gradient and when compiled
    ro, vo = 8.0, 220.0
    pot = MiyamotoNagaiPotential(a=0.5, b=0.3) + TriaxialNFWPotential(b=0.8, c=0.6)
    dist = (1.0, 2.0, 1.5)
    x, y = _arr(name, _X), _arr(name, _Y)
    cases = [(func, (x, y), (_X, _Y)) for func in _FUNCS]
    cases += [
        (lensing.reduced_deflection, (x, y, *dist), (_X, _Y, *dist)),
        (lensing.convergence, (x, y, *dist), (_X, _Y, *dist)),
        (lensing.critical_surface_density, tuple(_arr(name, d) for d in dist), dist),
    ]
    for func, args, nargs in cases:
        for kwargs in (
            {"ro": ro, "vo": vo},
            {"ro": ro, "vo": vo, "use_physical": False},
        ):
            out, expected = func(pot, *args, **kwargs), func(pot, *nargs, **kwargs)
            if not isinstance(out, tuple):
                out, expected = (out,), (expected,)
            for o, e in zip(out, expected):
                assert not isinstance(o, numpy.ndarray)
                numpy.testing.assert_allclose(as_numpy(o), e, rtol=1e-11, atol=1e-13)
    if name == "jax":
        assert_jit_matches_eager(
            lambda x: lensing.reduced_deflection(pot, x, y, *dist, ro=ro, vo=vo)[0], x
        )


def _lens(q, pot=None):
    # parameters: Dd, Ds, Dds, shear (2), external convergence, amplitude
    return lensing.Lens(
        TriaxialNFWPotential(amp=q[6], a=1.5, b=0.8, c=0.6) if pot is None else pot,
        1e5 * q[0],
        1e5 * q[1],
        1e5 * q[2],
        shear=(q[3], q[4]),
        kappa_ext=q[5],
        zd=0.5,
    )


_LENS_Q = numpy.array([1.0, 1.8, 1.3, 0.05, -0.03, 0.02, 5.0])
_LENS_X = numpy.array([0.4e-5, -0.7e-5, 1.1e-5])
_LENS_Y = numpy.array([0.7e-5, 0.2e-5, -0.6e-5])


@pytest.mark.parametrize(
    "method",
    [
        "convergence",
        "deflection",
        "source_position",
        "hessian",
        "shear",
        "magnification",
        "lensing_potential",
        "fermat_potential",
        "arrival_time",
        "time_delays",
    ],
)
@pytest.mark.parametrize("name", BACKENDS)
def test_lens(name, method):
    # Values, derivatives with respect to position, distances, external shear
    # and convergence, and the potential, and the compiled function
    source = (
        {"xs": 0.1e-5, "ys": numpy.array([0.2e-5, 0.2e-5, 0.2e-5])}
        if method in ("fermat_potential", "arrival_time", "time_delays")
        else {}
    )

    def f(p):
        x = p[7] * _arr(name, _LENS_X)
        out = getattr(_lens(p), method)(x, _LENS_Y, **source)
        return _stacked(name, out)

    def fnp(p):
        return _np(getattr(_lens(p), method)(p[7] * _LENS_X, _LENS_Y, **source))

    p0 = numpy.append(_LENS_Q, 1.0)
    ref = fnp(p0)
    scale = numpy.amax(numpy.fabs(ref))
    numpy.testing.assert_allclose(
        as_numpy(f(_arr(name, p0))), ref, rtol=1e-11, atol=1e-13 * scale
    )
    # NumPy lens with backend positions, and the reverse
    for lens, x in (
        (_lens(_LENS_Q), _arr(name, _LENS_X)),
        (_lens(_arr(name, _LENS_Q)), _LENS_X),
    ):
        out = getattr(lens, method)(x, _LENS_Y, **source)
        assert not isinstance(out[0] if isinstance(out, tuple) else out, numpy.ndarray)
        numpy.testing.assert_allclose(_np(out), ref, rtol=1e-11, atol=1e-13 * scale)
    if name == "jax":
        assert_jit_matches_eager(f, _arr(name, p0), rtol=1e-10, atol=1e-12 * scale)
    h = 1e-3 * numpy.eye(8)
    fd = numpy.stack(
        [
            (8.0 * (fnp(p0 + d) - fnp(p0 - d)) - (fnp(p0 + 2 * d) - fnp(p0 - 2 * d)))
            / 12e-3
            for d in h
        ],
        axis=-1,
    )
    for jac in _jacobians(name, f, _arr(name, p0)):
        numpy.testing.assert_allclose(
            as_numpy(jac), fd, rtol=0.0, atol=1e-7 * numpy.amax(numpy.fabs(fd))
        )


@pytest.mark.parametrize("name", BACKENDS)
def test_lens_ray_source_and_critical_surface_density(name):
    # The source position of each ray when none is given, and Sigma_cr
    lens, blens = _lens(_LENS_Q), _lens(_arr(name, _LENS_Q))
    numpy.testing.assert_allclose(
        as_numpy(blens.fermat_potential(_arr(name, _LENS_X), _LENS_Y)),
        lens.fermat_potential(_LENS_X, _LENS_Y),
        rtol=1e-11,
    )
    numpy.testing.assert_allclose(
        as_numpy(blens.critical_surface_density()),
        lens.critical_surface_density(),
        rtol=1e-14,
    )


@pytest.mark.parametrize("name", BACKENDS)
def test_lens_image_positions(name):
    # Values and derivatives with respect to the source and
    # the lens, and what cannot be done
    q0 = numpy.concatenate((_LENS_Q[:6], [50.0, 0.1e-5, 0.2e-5]))

    def images(q):
        return _lens(q[:7]).image_positions(q[7], q[8], 5e-5, ngrid=24, niter=12)

    ref = images(q0)
    assert len(ref[0]) == 3
    out = images(_arr(name, q0))
    assert all(not isinstance(o, numpy.ndarray) for o in out)
    numpy.testing.assert_allclose(_np(out), numpy.array(ref), rtol=1e-9, atol=1e-15)

    # scale the source position to have parameters of order unity
    unit = numpy.concatenate((numpy.ones(6), [50.0, 1e-5, 1e-5]))

    def f(p):
        return _stacked(name, tuple(1e5 * o for o in images(p * _arr(name, unit))))

    def fnp(p):
        return 1e5 * numpy.array(images(p * unit))

    p0 = q0 / unit
    h = 1e-3 * numpy.eye(9)
    fd = numpy.stack(
        [
            (8.0 * (fnp(p0 + d) - fnp(p0 - d)) - (fnp(p0 + 2 * d) - fnp(p0 - 2 * d)))
            / 12e-3
            for d in h
        ],
        axis=-1,
    )
    # (reverse mode only: eager jax compiles for every new number of points)
    jacrev = jax.jacrev if name == "jax" else torch.func.jacrev
    numpy.testing.assert_allclose(
        as_numpy(jacrev(f)(_arr(name, p0))),
        fd,
        rtol=0.0,
        atol=1e-6 * numpy.amax(numpy.fabs(fd)),
    )

    # no images: empty
    empty = _lens(_arr(name, q0[:7])).image_positions(1e-3, 0.0, 1e-5)
    assert all(as_numpy(o).shape == (0,) for o in empty)
    with pytest.raises(TypeError, match="cannot be computed under jax.jit"):
        if name == "jax":
            jax.jit(f)(_arr(name, p0))
        else:
            torch.func.vmap(f)(_arr(name, p0)[None])


@pytest.mark.parametrize("name", BACKENDS)
def test_lens_critical_curves_and_caustics(name):
    q = numpy.append(_LENS_Q[:6], 50.0)
    lens, blens = _lens(q), _lens(_arr(name, q))
    for method in ("critical_curves", "caustics"):
        ref, out = (getattr(tlens, method)(5e-5, ngrid=24) for tlens in (lens, blens))
        assert len(ref) == len(out) > 0
        for curve, bcurve in zip(ref, out):
            assert all(not isinstance(o, numpy.ndarray) for o in bcurve)
            numpy.testing.assert_allclose(
                _np(bcurve), numpy.array(curve), rtol=0.0, atol=1e-13
            )


def _gaussians(q):
    # Sum of three Gaussian components of different size, orientation, and
    # sign, with parameters q
    return (
        TriaxialGaussianPotential(amp=q[0], sigma=q[1], b=q[2], c=0.5)
        + TriaxialGaussianPotential(
            amp=2.0, sigma=0.05, b=0.6, c=q[3], zvec=[0.3, -0.5, 0.8], pa=0.7
        )
        + TriaxialGaussianPotential(amp=-0.3, sigma=2.0, b=0.9, c=0.8)
    )


@pytest.mark.parametrize("func", (lensing.deflection, lensing.hessian))
@pytest.mark.parametrize("name", BACKENDS)
def test_gaussian_components(name, func):
    # Positions near and far (series) from each of the components
    x, y = numpy.array([0.02, 0.4, -3.0, 40.0]), numpy.array([0.01, 0.7, 5.0, 10.0])
    q0 = numpy.array([1.3, 0.7, 0.8, 0.4, 1.0])

    def f(q):
        return _stacked(name, func(_gaussians(q), q[4] * _arr(name, x), y))

    def fnp(q):
        return _np(func(_gaussians(q), q[4] * x, y))

    ref = fnp(q0)
    scale = numpy.amax(numpy.fabs(ref), axis=0)
    got = as_numpy(f(_arr(name, q0)))
    assert numpy.all(numpy.fabs(got - ref) < 1e-12 * scale)
    if name == "jax":
        got = as_numpy(jax.jit(f)(_arr(name, q0)))
        assert numpy.all(numpy.fabs(got - ref) < 1e-12 * scale)
    h = 1e-3 * numpy.eye(5)
    fd = numpy.stack(
        [
            (8.0 * (fnp(q0 + d) - fnp(q0 - d)) - (fnp(q0 + 2 * d) - fnp(q0 - 2 * d)))
            / 12e-3
            for d in h
        ],
        axis=-1,
    )
    for jac in _jacobians(name, f, _arr(name, q0)):
        diff = numpy.fabs(as_numpy(jac) - fd)
        assert numpy.all(diff < 1e-7 * scale[None, :, None] + 1e-13)
    empty = func(_gaussians(q0), _arr(name, numpy.zeros(0)), _arr(name, numpy.zeros(0)))
    assert all(as_numpy(o).shape == (0,) for o in empty)


@pytest.mark.parametrize("name", BACKENDS)
def test_center(name):
    # Only the exact center is replaced, with a warning when there are values
    pot = NFWPotential(amp=1.3, a=2.0) + TriaxialNFWPotential(b=0.8, c=0.6)
    x, y = numpy.array([0.0, 1e-9]), numpy.zeros(2)
    for func in _FUNCS[:3]:
        with pytest.warns(galpyWarning, match="1 position.s. exactly at the center"):
            out = func(pot, _arr(name, x), _arr(name, y))
        with pytest.warns(galpyWarning, match="1 position.s. exactly at the center"):
            ref = func(pot, x, y)
        numpy.testing.assert_allclose(_np(out), _np(ref), rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize(
    "cls",
    (
        TriaxialNFWPotential,
        TriaxialHernquistPotential,
        TriaxialJaffePotential,
        PowerTriaxialPotential,
    ),
)
@pytest.mark.parametrize("name", BACKENDS)
def test_elliptical_closed_forms(name, cls):
    # Positions far from and next to a focus, at the focus itself, and on the
    # scale ellipse next to one; the derivative of the deflection is the
    # Hessian, and the derivatives with respect to the parameters are those of
    # finite differences
    def lens(amp, a, b, c):
        if cls is PowerTriaxialPotential:
            return cls(amp=amp * a, alpha=2.0, b=b, c=c)
        return cls(amp=amp, a=a, b=b, c=c)

    def g(p, pos, func):
        return _stacked(name, func(lens(*(p[i] for i in range(4))), pos[0], pos[1]))

    def gnp(p, pos, func):
        return _np(func(lens(*p), *pos))

    def close(got, want, tol):
        # relative to the largest component at each position
        got, scale = as_numpy(got), numpy.amax(numpy.fabs(want), axis=0)
        return numpy.all(numpy.fabs(got - want) < tol * scale)

    # (eager jax compiles each operation on its own)
    jit = jax.jit if name == "jax" else lambda f: f
    jacs = (
        (jax.jacfwd, jax.jacrev)
        if name == "jax"
        else (torch.func.jacfwd, torch.func.jacrev)
    )
    funcs = (lensing.deflection, lensing.hessian)
    values = [jit(functools.partial(g, func=func)) for func in funcs]
    grads = [
        [jit(jac(functools.partial(g, func=func))) for jac in jacs] for func in funcs
    ]
    for q in (0.3, 0.99):
        e = numpy.sqrt(1.0 - q**2.0)
        pos = numpy.array(
            [
                [1e-3, 0.4, 30.0, e, e + 0.03, -e, 1.0],
                [2e-3, -0.7, 4.0, 0.0, 0.02, 0.05, 0.0],
            ]
        )
        pot, bpos = lens(1.3, 1.0, q, q), _arr(name, pos)
        for func in _FUNCS[1:]:
            got = jit(lambda p: _stacked(name, func(pot, p[0], p[1])))(bpos)
            assert close(got, _np(func(pot, *pos)), 1e-12)
        hess = _np(lensing.hessian(pot, *pos))
        for jac in jacs:
            got = jit(
                jac(lambda p: _stacked(name, lensing.deflection(pot, p[0], p[1])))
            )
            got = numpy.einsum("aibi->abi", as_numpy(got(bpos)))
            assert close(numpy.stack((got[0, 0], got[0, 1], got[1, 1])), hess, 1e-10)
        # (amp, a, b, c) as arrays: for q = 0.99 through the integral
        p0 = numpy.array([1.3, 1.0, q, q])
        bp0 = _arr(name, p0)
        for func, value, grad in zip(funcs, values, grads):
            assert close(value(bp0, bpos), gnp(p0, pos, func), 1e-12)
            fd = numpy.stack(
                [
                    (
                        8.0 * (gnp(p0 + d, pos, func) - gnp(p0 - d, pos, func))
                        - (gnp(p0 + 2 * d, pos, func) - gnp(p0 - 2 * d, pos, func))
                    )
                    / 12e-3
                    for d in 1e-3 * numpy.eye(4)
                ],
                axis=-1,
            )
            scale = numpy.amax(numpy.fabs(fd), axis=(0, 2))[None, :, None]
            for jac in grad:
                diff = numpy.fabs(as_numpy(jac(bp0, bpos)) - fd)
                assert numpy.all(diff < 1e-6 * scale)


@pytest.mark.parametrize("name", BACKENDS)
def test_elliptical_jaffe_second_derivatives(name):
    # The deflection carries its derivatives in closed form: the second ones,
    # forward over reverse and reverse over reverse, are the first ones of the
    # Hessian; also on the scale ellipse and at a focus
    pot = TriaxialJaffePotential(amp=1.3, a=1.5, b=0.6, c=0.6)
    if name == "jax":
        fwd, rev = jax.jacfwd, jax.jacrev
    else:
        fwd, rev = torch.func.jacfwd, torch.func.jacrev

    def alpha(p):
        return _stacked(name, lensing.deflection(pot, p[0], p[1]))

    def hess(p):
        return _stacked(name, lensing.hessian(pot, p[0], p[1]))

    for pos in ((0.4, -0.7), (1.5, 0.0), (1.2, 0.01), (20.0, 3.0)):
        p = _arr(name, numpy.array(pos))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
            want = as_numpy(fwd(hess)(p))
            for second in (fwd(rev(alpha)), rev(rev(alpha))):
                got = as_numpy(second(p))
                got = numpy.stack((got[0, 0], got[0, 1], got[1, 1]))
                numpy.testing.assert_allclose(
                    got, want, rtol=1e-9, atol=1e-9 * numpy.fabs(want).max()
                )


@pytest.mark.parametrize("q", (0.6, 0.99))
@pytest.mark.parametrize("name", BACKENDS)
def test_elliptical_jaffe_potential_parameters(name, q):
    # The lensing potential for a shape given as arrays, which for a nearly
    # round lens is built from integrals instead of the closed form: values,
    # and derivatives with respect to a, b, c, x, and y
    def psi(p):
        pot = TriaxialJaffePotential(amp=1.3, a=p[0], b=p[1], c=p[2])
        return lensing.lensing_potential(pot, p[3], p[4])

    p0 = numpy.array([1.5, q, 0.7, 0.4, -0.7])
    bp = _arr(name, p0)
    numpy.testing.assert_allclose(as_numpy(psi(bp)), psi(p0), rtol=1e-11)
    fd = [
        (8.0 * (psi(p0 + d) - psi(p0 - d)) - psi(p0 + 2 * d) + psi(p0 - 2 * d)) / 12e-3
        for d in 1e-3 * numpy.eye(5)
    ]
    for jac in _jacobians(name, psi, bp):
        numpy.testing.assert_allclose(as_numpy(jac), fd, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("name", BACKENDS)
def test_lensing_potential_reference_at_center(name):
    # Also with the reference position as arrays, compiled, and the derivatives
    # with respect to the position
    pot = TriaxialNFWPotential(a=1.5, b=0.7, c=0.6) + MiyamotoNagaiPotential(b=0.1)
    p0 = numpy.array([0.4, -0.7])

    def psi(p, ref):
        return lensing.lensing_potential(pot, p[0], p[1], ref=(ref[0], ref[1]))

    want = psi(p0, (1e-8, 0.0))
    p, ref = _arr(name, p0), _arr(name, numpy.zeros(2))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*at the center.*")
        numpy.testing.assert_allclose(as_numpy(psi(p, ref)), want, rtol=1e-11)
        if name == "jax":
            numpy.testing.assert_allclose(jax.jit(psi)(p, ref), want, rtol=1e-11)
        for jac in _jacobians(name, lambda p: psi(p, ref), p):
            numpy.testing.assert_allclose(
                as_numpy(jac), _np(lensing.deflection(pot, *p0)), rtol=1e-10
            )


@pytest.mark.parametrize("default", ("float32", "float64"))
@pytest.mark.parametrize("func", (lensing.deflection, lensing.hessian))
@pytest.mark.parametrize("name", BACKENDS)
def test_single_precision_closed_forms(name, func, default, request):
    # Single-precision positions give single-precision results, whatever
    # torch's default precision is
    if name == "torch":
        request.getfixturevalue("torch_default_float32")  # restores the default
        torch.set_default_dtype(getattr(torch, default))
    elif default == "float32":
        pytest.skip("JAX has no default precision to set")
    x, y = numpy.array([0.3, 0.95, -4.0]), numpy.array([0.2, 0.03, 1.0])
    f32 = jnp.float32 if name == "jax" else torch.float32
    xp = jnp if name == "jax" else torch
    kwargs = {"amp": 1.3, "b": 0.3, "c": 0.3}
    for pot in (
        TriaxialNFWPotential(a=1.0, **kwargs),
        TriaxialHernquistPotential(a=1.0, **kwargs),
        TriaxialJaffePotential(a=1.0, **kwargs),
        PowerTriaxialPotential(alpha=2.0, **kwargs),
        TriaxialGaussianPotential(sigma=1.0, **kwargs),
    ):
        ref = _np(func(pot, x, y))
        out = func(pot, xp.asarray(x, dtype=f32), xp.asarray(y, dtype=f32))
        assert all(o.dtype == f32 for o in out)
        scale = numpy.amax(numpy.fabs(ref), axis=0)
        assert numpy.all(numpy.fabs(_np(out) - ref) < 1e-4 * scale)


@pytest.mark.parametrize("q", (0.6, 0.99, 0.999999))
@pytest.mark.parametrize("name", BACKENDS)
def test_elliptical_nfw_potential_parameters(name, q):
    # The lensing potential for a shape given as arrays (from an integral for
    # a nearly round lens): values, and derivatives with respect to a, b, c,
    # x, and y
    def psi(p):
        pot = TriaxialNFWPotential(amp=1.3, a=p[0], b=p[1], c=p[2])
        return lensing.lensing_potential(pot, p[3], p[4])

    p0 = numpy.array([1.5, q, 0.7, 0.4, -0.7])
    bp = _arr(name, p0)
    numpy.testing.assert_allclose(as_numpy(psi(bp)), psi(p0), rtol=1e-11)
    fd = [
        (8.0 * (psi(p0 + d) - psi(p0 - d)) - psi(p0 + 2 * d) + psi(p0 - 2 * d)) / 12e-3
        for d in 1e-3 * numpy.eye(5)
    ]
    for jac in _jacobians(name, psi, bp):
        numpy.testing.assert_allclose(as_numpy(jac), fd, rtol=1e-7, atol=1e-7)


# q, x, y, and the derivatives of ln(psi) with respect to x, y, and q for
# TriaxialNFWPotential(a=1, b=q, c=q), from 50-digit arithmetic: near the
# center, at and next to a focus, on the scale ellipse, and far out
_NFW_POTENTIAL_DERIVATIVES = numpy.array(
    [
        (0.8, 1e-06, 2e-06, 322227.55959549604, 801958.5067282133, 0.9714911136919284),
        (0.8, 0.05, 0.02, 28.772392810223256, 14.139984930730927, 1.8205923925000835),
        (0.5, 0.3, 0.1, 4.145517744953253, 2.494122171805942, 3.2089426918356247),
        (0.8, 0.6, 0.0, 2.314379779234718, 0.0, 2.0365658042267496),
        (
            0.8,
            0.600000001,
            1e-09,
            2.314379774766179,
            4.61458189362436e-09,
            2.036565804289603,
        ),
        (0.8, 0.0, 0.8, 0.0, 1.6082991784098677, 1.4564468550925758),
        (0.8, 1.0, 0.0, 1.2687429588413786, 0.0, 2.0579950131576146),
        (0.95, 0.8, 0.57, 1.0449459986479996, 0.7733992899348711, 1.5208544567216427),
        (
            0.95,
            3.0,
            -20.0,
            0.004452970547764995,
            -0.030235296620701384,
            1.730954623898036,
        ),
    ]
)


@pytest.mark.parametrize("name", BACKENDS)
def test_elliptical_nfw_potential_derivatives(name):
    # Also where the terms of the closed form cancel or its root is zero
    from galpy.lensing import ellipsoidal

    def psi(p):
        pot = TriaxialNFWPotential(amp=1.0, a=1.0, b=p[2], c=p[2])
        return ellipsoidal._fast_potential(pot, p[0], p[1])

    for q, x, y, *want in _NFW_POTENTIAL_DERIVATIVES:
        p = _arr(name, numpy.array([x, y, q]))
        want = float(psi(p)) * numpy.array(want)
        for jac in _jacobians(name, psi, p):
            numpy.testing.assert_allclose(
                as_numpy(jac), want, rtol=1e-11, atol=1e-13 * numpy.fabs(want).max()
            )


@pytest.mark.parametrize("name", BACKENDS)
def test_projected_shape_flat_inclined(name):
    # The determinant of the projected shape of a flat, inclined ellipsoid and
    # sqrt(det C / det P) for axis ratios given as arrays: exact values (as in
    # test_lensing.py) and derivatives with respect to b and c
    from galpy.lensing.ellipsoidal import _projected_shape

    def lens(p):
        return TriaxialNFWPotential(
            amp=1.0, a=2.0, b=p[0], c=p[1], zvec=[0.3, -0.5, 0.81], pa=0.7
        )

    def shape(p):
        return _projected_shape(lens(p))

    p0, detP0, prefac0 = (
        numpy.array([0.6, 0.001]),
        0.23712110682209800722,
        0.001232157269514111526,
    )
    bp = _arr(name, p0)
    _, detP, _, prefac = shape(bp)
    numpy.testing.assert_allclose(as_numpy(detP), detP0, rtol=5e-15)
    numpy.testing.assert_allclose(as_numpy(prefac), prefac0, rtol=5e-15)
    # d ln(prefac) = (c^2 r1^2 db/b + b^2 r2^2 dc/c) / det P, r = rot[:, 2]
    b, c = p0
    _, r1, r2 = lens(p0)._rot[:, 2]
    exact = prefac0 * numpy.array([c**2 * r1**2 / b, b**2 * r2**2 / c]) / detP0
    for jac in _jacobians(name, lambda p: shape(p)[3], bp):
        numpy.testing.assert_allclose(as_numpy(jac), exact, rtol=1e-8)


@pytest.mark.parametrize("q", (0.01, 0.7, 1.0 - 1e-9))
@pytest.mark.parametrize("name", BACKENDS)
def test_isothermal_deflection_derivatives(name, q):
    # The Jacobian of the isothermal deflection, computed in real arithmetic
    # for a shape given as floats, is the Hessian; also on the axes
    pot = PowerTriaxialPotential(alpha=2.0, b=q, c=q)
    xp = jnp if name == "jax" else torch

    def deflection(p):
        return xp.stack(lensing.deflection(pot, p[0], p[1]))

    for x, y in ((0.3, 0.4), (1.0, 0.0), (0.0, 1.0), (1e-9, 0.5)):
        fxx, fxy, fyy = lensing.hessian(pot, x, y)
        want = numpy.array([[fxx, fxy], [fxy, fyy]], dtype="float64")
        for jac in _jacobians(name, deflection, _arr(name, numpy.array([x, y]))):
            numpy.testing.assert_allclose(
                as_numpy(jac), want, rtol=0.0, atol=1e-13 * numpy.fabs(want).max()
            )

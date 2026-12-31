###############################################################################
# test_backend_cylspline.py: CylSplinePotential on jax and torch: values and
# derivatives with respect to the coordinates (also where they are difficult: on
# the axis, in the plane, and outside of the grid) and to the parameters of the
# potential or density that the splines represent. tests/test_cylspline.py runs
# under a forced backend as well and tests the accuracy of the splines.
###############################################################################
import warnings

import numpy
import pytest

from galpy.backend import as_numpy
from galpy.potential import (
    CylSplinePotential,
    MiyamotoNagaiPotential,
    PerfectEllipsoidPotential,
    SoftenedNeedleBarPotential,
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

both = pytest.mark.parametrize("bk", BACKENDS)

# Inside of the grid, in the plane, on the axis, and outside of the grid
POINTS = numpy.array(
    [
        [1.0, 0.1, 0.3],
        [1.0, 0.0, 0.3],
        [0.0, 0.2, 0.3],
        [0.7, -0.3, 2.0],
        [20.0, 3.0, 1.0],
        [0.0, 30.0, 0.4],
    ]
)
SMALL = {"nR": 24, "nz": 24, "Rmax": 10.0, "zmax": 10.0}


def _arr(bk, x):
    if bk == "jax":
        return jnp.asarray(x, dtype=jnp.float64)
    return torch.as_tensor(x, dtype=torch.float64)


def _jac(bk, f, mode="rev"):
    if bk == "jax":
        return {"rev": jax.jacrev, "fwd": jax.jacfwd}[mode](f)
    transform = {"rev": torch.func.jacrev, "fwd": torch.func.jacfwd}[mode](f)

    def call(x):
        with warnings.catch_warnings():
            # torch imports its forward mode with a deprecated function
            warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
            return transform(x)

    return call


@pytest.fixture(scope="module")
def bar():
    return CylSplinePotential.from_potential(
        SoftenedNeedleBarPotential(a=0.5, b=0.4, c=0.3)
        + MiyamotoNagaiPotential(a=0.5, b=0.1),
        M=5,
        zsym=False,
        nR=24,
        nz=47,
        Rmax=10.0,
        zmax=10.0,
    )


@both
def test_values(bar, bk):
    R, z, phi = POINTS.T
    args = [_arr(bk, x) for x in (R, z, phi)]
    for name in (
        "__call__",
        "Rforce",
        "zforce",
        "phitorque",
        "R2deriv",
        "z2deriv",
        "phi2deriv",
        "Rzderiv",
        "Rphideriv",
        "phizderiv",
        "dens",
    ):
        f = getattr(bar, name)
        ref = f(R, z, phi=phi)
        out = f(args[0], args[1], phi=args[2])
        assert type(out) is type(args[0])
        assert numpy.allclose(as_numpy(out), ref, rtol=1e-11, atol=1e-12), name
        if bk == "jax":
            out = jax.jit(lambda R, z, phi: f(R, z, phi=phi))(*args)
            assert numpy.allclose(as_numpy(out), ref, rtol=1e-11, atol=1e-12), name
    return None


@both
def test_all_forces_at_once(bar, bk):
    R, z, phi = (_arr(bk, x) for x in POINTS.T)
    forces = bar._cyl_forces(R, z, phi)
    for f, name in zip(forces, ("Rforce", "phitorque", "zforce")):
        ref = getattr(bar, name)(*POINTS.T[:2], phi=POINTS.T[2])
        assert numpy.allclose(as_numpy(f) * bar._amp, ref, rtol=1e-11, atol=1e-12)
    return None


@both
@pytest.mark.parametrize("mode", ["rev", "fwd"])
def test_coordinate_derivatives(bar, bk, mode):
    # Of the potential and of its gradient, at every kind of point
    f = lambda x: bar(x[0], x[1], phi=x[2])
    grad = _jac(bk, f)
    hess = _jac(bk, grad, mode)
    for R, z, phi in POINTS:
        x = _arr(bk, numpy.array([R, z, phi]))
        d = lambda name: getattr(bar, name)(R, z, phi=phi)
        forces = [d("Rforce"), d("zforce"), d("phitorque")]
        assert numpy.allclose(as_numpy(grad(x)), -numpy.array(forces), atol=1e-11)
        RR, zz, pp = d("R2deriv"), d("z2deriv"), d("phi2deriv")
        Rz, Rp, zp = d("Rzderiv"), d("Rphideriv"), d("phizderiv")
        ref = numpy.array([[RR, Rz, Rp], [Rz, zz, zp], [Rp, zp, pp]])
        assert numpy.allclose(as_numpy(hess(x)), ref, atol=1e-10)
    return None


@both
def test_vmap_of_grad(bar, bk):
    grad = _jac(bk, lambda x: bar(x[0], x[1], phi=x[2]))
    vmap = jax.vmap if bk == "jax" else torch.func.vmap
    out = as_numpy(vmap(grad)(_arr(bk, POINTS)))
    R, z, phi = POINTS.T
    assert numpy.allclose(out[:, 0], -bar.Rforce(R, z, phi=phi), atol=1e-11)
    assert numpy.allclose(out[:, 1], -bar.zforce(R, z, phi=phi), atol=1e-11)
    return None


def _oblate(bk, q, z0=0.0, eps=0.0):
    """A flattened density with, optionally, an offset in z and a bar"""
    xp = jnp if bk == "jax" else torch

    def dens(R, z, phi):
        # (also called with floats, to find out which arguments it takes)
        R, z, phi = (_arr(bk, x) if isinstance(x, float) else x for x in (R, z, phi))
        m = xp.sqrt(R**2 + ((z - z0) / q) ** 2 + 0.01)
        return xp.exp(-3.0 * m) * (1.0 + eps * R**2 / (1.0 + R**2) * xp.cos(2.0 * phi))

    return dens


def _models(bk):
    from_dens, from_pot = (
        CylSplinePotential.from_density,
        CylSplinePotential.from_potential,
    )
    return {
        "density": lambda q: from_dens(_oblate(bk, q), M=1, **SMALL),
        "density-bar": lambda q: from_dens(_oblate(bk, q, eps=0.3), M=3, **SMALL),
        "density-phisym": lambda q: from_dens(
            _oblate(bk, q, eps=0.3), M=3, phisym=True, **SMALL
        ),
        "density-offset": lambda q: from_dens(
            _oblate(bk, q, z0=0.1), M=1, zsym=False, **SMALL
        ),
        "potential": lambda q: from_pot(
            PerfectEllipsoidPotential(a=1.0, b=0.8, c=q), M=3, **SMALL
        ),
        "potential-phisym": lambda q: from_pot(
            PerfectEllipsoidPotential(a=1.0, b=0.8, c=q), M=3, phisym=True, **SMALL
        ),
        "potential-normalize": lambda q: from_pot(
            MiyamotoNagaiPotential(a=q, b=0.1), normalize=1.0, **SMALL
        ),
    }


@both
@pytest.mark.parametrize(
    "model",
    [
        "density",
        "density-bar",
        "density-phisym",
        "density-offset",
        "potential",
        "potential-phisym",
        "potential-normalize",
    ],
)
def test_parameter_derivatives(bk, model):
    xp = jnp if bk == "jax" else torch
    make = _models(bk)[model]

    def f(q):
        cs = make(q)
        points = [_arr(bk, numpy.array(x)) for x in ((1.0, 0.1), (0.3, 0.0))]
        return xp.stack(
            [cs(*x, phi=0.2) for x in points]
            + [cs.Rforce(*x, phi=0.2) for x in points]
            + [cs.dens(*points[0], phi=0.2)]
        )

    h = 1e-4
    ref = as_numpy(f(_arr(bk, 0.7 + h)) - f(_arr(bk, 0.7 - h))) / 2.0 / h
    q = _arr(bk, 0.7)
    if bk == "jax":
        outs = [jax.jit(jax.jacfwd(f))(q), jax.jit(jax.jacrev(f))(q)]
        if model == "density-bar":  # (slow)
            outs.append(jax.jacrev(f)(q))
    else:
        outs = [_jac(bk, f, "fwd")(q), _jac(bk, f, "rev")(q)]
        q = q.clone().requires_grad_(True)
        out = f(q)
        outs.append(
            torch.stack([torch.autograd.grad(x, q, retain_graph=True)[0] for x in out])
        )
    for out in outs:
        assert numpy.allclose(as_numpy(out), ref, rtol=2e-4)
        assert numpy.allclose(as_numpy(out), as_numpy(outs[0]), rtol=1e-8)
    return None


@both
def test_phisym_error(bk):
    # A density without the symmetry that depends on a backend parameter
    dens = _oblate(bk, _arr(bk, 0.7), eps=0.3)
    with pytest.raises(ValueError, match="phisym=True requires"):
        CylSplinePotential.from_density(
            lambda R, z, phi: dens(R, z, phi + 0.3), M=3, phisym=True, **SMALL
        )
    return None


@both
def test_derivative_of_a_zero_harmonic(bk):
    # The derivative with respect to the amplitude of a bar without a bar
    def f(eps):
        cs = CylSplinePotential.from_density(_oblate(bk, 0.7, eps=eps), M=3, **SMALL)
        return cs(1.0, 0.1, phi=0.2)

    bar = CylSplinePotential.from_density(_oblate(bk, 0.7, eps=1.0), M=3, **SMALL)
    ref = float(bar(1.0, 0.1, phi=0.2)) - float(f(_arr(bk, 0.0)))
    assert abs(ref) > 1e-4
    assert abs(float(_jac(bk, f)(_arr(bk, 0.0))) / ref - 1.0) < 1e-8
    return None


@both
def test_derivative_outside_of_the_grid(bk):
    # There, the derivative is close to that of the potential itself
    x, kwargs = (30.0, 1.0), {"nR": 30, "nz": 30, "Rmax": 20.0, "zmax": 20.0}
    f = lambda q: CylSplinePotential.from_potential(
        PerfectEllipsoidPotential(a=1.0, b=0.8, c=q), M=5, **kwargs
    )(*x, phi=0.2)
    true = lambda q: PerfectEllipsoidPotential(a=1.0, b=0.8, c=q)(*x, phi=0.2)
    ref = (true(0.7 + 1e-3) - true(0.7 - 1e-3)) / 2e-3
    assert abs(float(_jac(bk, f)(_arr(bk, 0.7))) / ref - 1.0) < 0.05
    return None


@both
def test_density_that_does_not_take_arrays(bk):
    def dens(R, z, phi):
        if getattr(R, "ndim", 0) > 0:
            raise TypeError("only takes numbers")
        return mass * R + z * phi

    mass, xp = _arr(bk, 2.0), jnp if bk == "jax" else torch
    R, z = numpy.array([1.0, 2.0, 3.0]), numpy.array([0.0, 1.0, 2.0])
    for phi in (0.1, _arr(bk, 0.1)):
        out = CylSplinePotential._evaluate_func(dens, R, z, phi, xp)
        assert type(out) is type(mass)
        assert numpy.allclose(as_numpy(out), 2.0 * R + 0.1 * z)
    return None


@both
def test_parameters_without_derivatives(bk):
    # The potential is computed in numpy, but returns arrays of the backend
    q = _arr(bk, 0.7)
    for name in ("density-bar", "potential"):
        cs, ref = (_models(bk)[name](x) for x in (q, 0.7))
        assert isinstance(cs._coeffs[0], numpy.ndarray)
        out = cs(1.0, 0.1, phi=0.2)
        assert type(out) is type(q)
        assert abs(float(out) - float(ref(1.0, 0.1, phi=0.2))) < 1e-12
    return None


@both
def test_backend_tables(bk):
    # Harmonics given as backend arrays without derivatives are kept as numpy
    cs = CylSplinePotential.from_potential(MiyamotoNagaiPotential(a=0.5, b=0.1))
    R, z = CylSplinePotential.grid()
    Phi = MiyamotoNagaiPotential(a=0.5, b=0.1)(R[:, None], z + 0.0)[None]
    other = CylSplinePotential(Phi_cos=_arr(bk, Phi))
    assert isinstance(other._coeffs[0], numpy.ndarray)
    out = other(1.0, 0.1)
    assert type(out) is type(_arr(bk, 1.0))
    assert abs(float(out) - cs(1.0, 0.1)) < 1e-10
    # while those with derivatives give the derivative with respect to them
    grad = as_numpy(
        _jac(bk, lambda s: CylSplinePotential(Phi_cos=s * _arr(bk, Phi))(1.0, 0.1))(
            _arr(bk, 1.0)
        )
    )
    assert abs(float(grad) - cs(1.0, 0.1)) < 1e-10
    return None


@both
def test_single_precision(bar, bk):
    dtype = jnp.float32 if bk == "jax" else torch.float32
    arr = (
        (lambda x: jnp.asarray(x, dtype=dtype))
        if bk == "jax"
        else (lambda x: torch.tensor(x, dtype=dtype))
    )
    for name in ("__call__", "Rforce", "dens"):
        out = getattr(bar, name)(arr(1.0), arr(0.1), phi=arr(0.3))
        assert out.dtype == dtype
        assert abs(float(out) / getattr(bar, name)(1.0, 0.1, phi=0.3) - 1.0) < 1e-6
    return None


@both
def test_milky_way_bar_models(bk):
    # Models with a bar can be differentiated with respect to their parameters, also
    # while the bar grows; their potentials are set up with numpy
    from galpy.potential import evaluateRforces
    from galpy.potential.mwpotentials import bar as models

    def banikbovy19(x):
        mass, omega, pa, age = x
        pot = models.define_banikbovy19_model(1e10 * mass, omega, pa, age=age)
        return evaluateRforces(pot, 0.3, 0.02, phi=0.4, t=-52.0, use_physical=False)

    def sormani22(x):
        pot = models.define_sormani22_model(*x)
        return evaluateRforces(pot, 0.3, 0.02, phi=0.4, t=0.7, use_physical=False)

    def khalil25(x):
        pot = models.define_khalil25_model(x[0], x[1], omega_spiral=(x[2], x[3]))
        return evaluateRforces(pot, 1.1, 0.02, phi=0.4, t=0.7, use_physical=False)

    for f, x in (
        (banikbovy19, [1.0, 39.0, 27.0, 2.0]),
        (sormani22, [39.0, 28.0]),
        (khalil25, [37.0, 28.0, 13.0, 16.4]),
    ):
        x = numpy.array(x)
        ref = [float(f(x + h) - f(x - h)) / 2e-5 for h in numpy.diag(1e-5 * x)] / x
        assert numpy.all(numpy.fabs(ref) > 1e-5)
        for mode in ("rev", "fwd"):
            out = as_numpy(_jac(bk, f, mode)(_arr(bk, x)))
            assert numpy.allclose(out, ref, rtol=1e-5)
    assert type(models.BanikBovy19[1]._amp) is float
    return None

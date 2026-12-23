###############################################################################
# Backend tests for galpy.lensing: values, derivatives, and compilation with
# jax and torch
###############################################################################
import warnings

import numpy
import pytest
from backend_jit_helpers import assert_jit_matches_eager

from galpy import lensing
from galpy.backend import as_numpy
from galpy.potential import (
    DoubleExponentialDiskPotential,
    MiyamotoNagaiPotential,
    NFWPotential,
    PlummerPotential,
    RotateAndTiltWrapperPotential,
    TriaxialNFWPotential,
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

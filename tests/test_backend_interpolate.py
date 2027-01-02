###############################################################################
# test_backend_interpolate.py: galpy.backend.interpolate -- backend-agnostic
# interpolation. Asserts (1) numpy path byte-identical to scipy; (2) jax/torch
# value parity vs scipy to ~1e-9; (3) autodiff in the eval point AND -- the key
# new capability -- in the table y-VALUES (so gradients flow to the parameters
# that build a table, e.g. a dynamical-friction sigma_r(r)).
###############################################################################
import warnings

import numpy
import pytest
import scipy.interpolate as si
import scipy.ndimage as sndi
from backend_jit_helpers import assert_jit_matches_eager

from galpy.backend import as_numpy, is_backend_array
from galpy.backend.interpolate import (
    MapCoordinates,
    Spline1D,
    Spline2D,
    cubic_bspline_kernel,
    cubic_spline_coeffs,
    eval_cubic,
    eval_ppoly,
    eval_rect_ppoly,
    interp_linear,
    linear_spline_coeffs,
    make_smoothing_spline,
    map_coordinates,
    native_rect_cubic_coeffs,
    ppoly_antiderivative,
    ppoly_derivative,
    rect_bivariate_to_ppoly,
    smoothing_spline,
    spline_filter,
)
from galpy.util import galpyWarning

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
    import array_api_compat.torch as txp

    BACKENDS.append("torch")
except ImportError:  # pragma: no cover
    torch = None

AD_BACKENDS = [b for b in BACKENDS if b != "numpy"]


def _xp(backend):
    return {
        "numpy": numpy,
        "jax": jnp if jax else None,
        "torch": txp if torch else None,
    }[backend]


def _is_backend(backend, x):
    from galpy.backend import is_backend_array

    return is_backend_array(x) if backend != "numpy" else not is_backend_array(x)


def _asarray(backend, x, requires_grad=False):
    if backend == "numpy":
        return numpy.asarray(x, dtype=float)
    if backend == "jax":
        return jnp.asarray(x, dtype=jnp.float64)
    return torch.tensor(x, dtype=torch.float64, requires_grad=requires_grad)


_XG = numpy.linspace(0.3, 6.0, 25)
_YG = numpy.sin(_XG) + 0.2 * _XG
_RQ = numpy.array([0.3, 1.1, 2.7, 4.5, 6.0])  # in-range incl. endpoints


@pytest.mark.parametrize("backend", BACKENDS)
def test_spline1d_frozen_parity(backend):
    # mode 1 (frozen scipy spline, the interpRZ-like usage): build ONCE from
    # numpy, then evaluate under each backend -> numpy byte-identical, jax/torch
    # match the frozen scipy spline to ~1e-9.
    s = Spline1D(_XG, _YG, k=3)  # numpy y -> mode 1
    ref = si.InterpolatedUnivariateSpline(_XG, _YG, k=3)(_RQ)
    got = as_numpy(s(_asarray(backend, _RQ)))
    rtol = 0.0 if backend == "numpy" else 1e-9  # numpy byte-identical
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline1d_mode2_self_consistent(backend):
    # mode 2 (in-backend cubic, the differentiable usage): the SAME instance must
    # give the same values whether queried with numpy or a backend array, and
    # match scipy CubicSpline(natural).
    y_b = _asarray(backend, _YG)
    s = Spline1D(_XG, y_b, k=3, bc="natural")  # backend y -> mode 2
    ref = si.CubicSpline(_XG, _YG, bc_type="natural")(_RQ)
    got = as_numpy(s(_asarray(backend, _RQ)))
    numpy.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)
    # numpy query of the same mode-2 instance agrees with the backend query
    numpy.testing.assert_allclose(as_numpy(s(_RQ)), got, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_and_linear_parity(backend):
    xp = _xp(backend)
    x, y, r = _asarray(backend, _XG), _asarray(backend, _YG), _asarray(backend, _RQ)
    c = cubic_spline_coeffs(xp, x, y, bc="natural")
    cub = as_numpy(eval_cubic(xp, x, c, r))
    refc = si.CubicSpline(_XG, _YG, bc_type="natural")(_RQ)
    numpy.testing.assert_allclose(cub, refc, rtol=1e-9, atol=1e-12)
    lin = as_numpy(interp_linear(xp, x, y, r))
    numpy.testing.assert_allclose(
        lin, numpy.interp(_RQ, _XG, _YG), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_spline2d_value_parity(backend):
    xg = numpy.linspace(0.0, 3.0, 12)
    yg = numpy.linspace(-1.0, 2.0, 10)
    zz = numpy.outer(numpy.sin(xg), numpy.cos(yg)) + 0.1 * xg[:, None]
    spl = si.RectBivariateSpline(xg, yg, zz)
    X = numpy.array([0.2, 1.5, 2.8])
    Y = numpy.array([-0.5, 0.7, 1.9])
    ref = spl.ev(X, Y)
    s = Spline2D(
        x=_asarray(backend, xg), y=_asarray(backend, yg), z=_asarray(backend, zz)
    )
    got = as_numpy(s(_asarray(backend, X), _asarray(backend, Y)))
    rtol = 0.0 if backend == "numpy" else 1e-9
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_grad_in_eval_point(backend):
    r0 = 2.7
    ref = si.CubicSpline(_XG, _YG, bc_type="natural").derivative()(r0)
    xp = _xp(backend)
    if backend == "jax":
        ad = float(
            jax.grad(lambda r: Spline1D(jnp.asarray(_XG), jnp.asarray(_YG), k=3)(r))(
                jnp.asarray(r0)
            )
        )
    else:
        rt = torch.tensor(r0, requires_grad=True)
        Spline1D(txp.asarray(_XG), txp.asarray(_YG), k=3)(rt).backward()
        ad = float(rt.grad)
    numpy.testing.assert_allclose(ad, ref, rtol=1e-6)


@pytest.mark.parametrize("bc", ["natural", "not-a-knot"])
@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_grad_in_table_values(backend, bc):
    # THE key capability: d(spline value)/d(y) -- lets gradients flow to the
    # parameters that built a table (e.g. dynamical-friction sigma_r(r)).
    # Parametrised over the boundary condition, and the scipy reference is built
    # with the SAME one: the property under test is that AD matches a finite
    # difference OF THE SAME SPLINE, not which bc the constructor defaults to.
    r0 = 2.7
    fd = numpy.empty_like(_YG)
    for i in range(len(_XG)):
        yp = _YG.copy()
        yp[i] += 1e-6
        ym = _YG.copy()
        ym[i] -= 1e-6
        fd[i] = (
            si.CubicSpline(_XG, yp, bc_type=bc)(r0)
            - si.CubicSpline(_XG, ym, bc_type=bc)(r0)
        ) / 2e-6
    if backend == "jax":
        g = numpy.asarray(
            jax.grad(
                lambda y: Spline1D(jnp.asarray(_XG), y, k=3, bc=bc)(jnp.asarray(r0))
            )(jnp.asarray(_YG))
        )
    else:
        yt = torch.tensor(_YG, requires_grad=True)
        Spline1D(txp.asarray(_XG), yt, k=3, bc=bc)(txp.asarray(r0)).backward()
        g = yt.grad.cpu().numpy()
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-8)


# out-of-range query points (below x[0], above x[-1], and one in-range)
_ROUT = numpy.array([-1.0, 0.1, 2.7, 7.0, 10.0])


@pytest.mark.parametrize("ext", ["clip", "const", 3])
@pytest.mark.parametrize("backend", BACKENDS)
def test_eval_ppoly_clamp_modes(backend, ext):
    # 'clip'/'const'/3 all clamp the eval point -> edge VALUE outside the range,
    # which is byte-identical (numpy) / ~1e-9 (jax/torch) to scipy ext=3.
    from galpy.backend.interpolate import eval_ppoly, spline_to_ppoly

    spl0 = si.InterpolatedUnivariateSpline(_XG, _YG, k=3, ext=0)
    x, c = spline_to_ppoly(spl0)
    ref = si.InterpolatedUnivariateSpline(_XG, _YG, k=3, ext=3)(_ROUT)
    xp = _xp(backend)
    got = as_numpy(
        eval_ppoly(
            xp,
            _asarray(backend, x),
            _asarray(backend, c),
            _asarray(backend, _ROUT),
            extrapolate=ext,
        )
    )
    rtol = 0.0 if backend == "numpy" else 1e-9
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_eval_ppoly_extrapolate_true(backend):
    # extrapolate=True (default) extends the edge polynomial (scipy ext=0).
    from galpy.backend.interpolate import eval_ppoly, spline_to_ppoly

    spl0 = si.InterpolatedUnivariateSpline(_XG, _YG, k=3, ext=0)
    x, c = spline_to_ppoly(spl0)
    ref = spl0(_ROUT)
    xp = _xp(backend)
    got = as_numpy(
        eval_ppoly(
            xp, _asarray(backend, x), _asarray(backend, c), _asarray(backend, _ROUT)
        )
    )
    rtol = 0.0 if backend == "numpy" else 1e-9
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12)


def test_eval_ppoly_bad_extrapolate():
    from galpy.backend.interpolate import eval_ppoly, spline_to_ppoly

    spl0 = si.InterpolatedUnivariateSpline(_XG, _YG, k=3)
    x, c = spline_to_ppoly(spl0)
    with pytest.raises(ValueError):
        eval_ppoly(numpy, x, c, _RQ, extrapolate="nope")


@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_not_a_knot(backend):
    # bc='not-a-knot' matches scipy CubicSpline's DEFAULT (byte-identical numpy).
    xp = _xp(backend)
    x, y, r = _asarray(backend, _XG), _asarray(backend, _YG), _asarray(backend, _RQ)
    c = cubic_spline_coeffs(xp, x, y, bc="not-a-knot")
    got = as_numpy(eval_cubic(xp, x, c, r))
    ref = si.CubicSpline(_XG, _YG)(_RQ)  # default bc_type = 'not-a-knot'
    rtol = 1e-12 if backend == "numpy" else 1e-9
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("bc", ["natural", "not-a-knot"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_two_points_is_a_line(backend, bc):
    # n = 2: the straight line scipy CubicSpline builds for either bc, also for
    # several splines on the same grid (a 2-D y)
    xp = _xp(backend)
    x2, y2 = _XG[[0, -1]], numpy.stack([_YG[[0, -1]], 2.0 * _YG[[0, -1]] + 1.0], 1)
    for y in (y2[:, 0], y2):
        c = cubic_spline_coeffs(xp, _asarray(backend, x2), _asarray(backend, y), bc=bc)
        ref = si.CubicSpline(x2, y, bc_type=bc)
        numpy.testing.assert_allclose(
            as_numpy(c).reshape(ref.c.shape), ref.c, rtol=1e-15, atol=1e-15
        )


def test_cubic_spline_coeffs_errors():
    with pytest.raises(ValueError):
        cubic_spline_coeffs(numpy, _XG[:1], _YG[:1])  # n < 2
    with pytest.raises(ValueError):
        cubic_spline_coeffs(numpy, _XG, _YG, bc="bogus")


@pytest.mark.parametrize("ext", ["clip", "const", 3])
@pytest.mark.parametrize("backend", BACKENDS)
def test_interp_linear_clamp_modes(backend, ext):
    # 'clip'/'const'/3 clamp the eval point -> edge value beyond the ends.
    xp = _xp(backend)
    x, y, r = _asarray(backend, _XG), _asarray(backend, _YG), _asarray(backend, _ROUT)
    got = as_numpy(interp_linear(xp, x, y, r, extrapolate=ext))
    rclamp = numpy.clip(_ROUT, _XG[0], _XG[-1])
    ref = numpy.interp(rclamp, _XG, _YG)
    rtol = 1e-12 if backend == "numpy" else 1e-12
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12)


def test_interp_linear_bad_extrapolate():
    with pytest.raises(ValueError):
        interp_linear(numpy, _XG, _YG, _RQ, extrapolate="nope")


# --- interp_bilinear: degree-1 tensor-product interp (the spherical-DF pvr) ----
# scipy RectBivariateSpline(kx=1, ky=1, s=0) IS exact bilinear interpolation, and
# CONSTANT-extrapolates beyond the grid (edge value) -> matched by clip.
_BX = numpy.linspace(-3.0, 3.0, 20)  # log10(r/a)-like abscissa
_BY = numpy.linspace(0.0, 1.0, 15)  # uniform-CDF-like abscissa
numpy.random.seed(4)
_BZ_RAND = numpy.random.uniform(0.0, 1.0, (_BX.size, _BY.size))
# a monotone-in-CDF, smooth-in-r "realistic" v/vesc-like grid
_BZ_REAL = (
    (numpy.tanh(_BX)[:, None] * 0.0 + 1.0)
    * numpy.sqrt(_BY)[None, :]
    * (1.0 - 0.3 / (1.0 + numpy.exp(-_BX))[:, None])
)


@pytest.mark.parametrize("Z", [_BZ_RAND, _BZ_REAL])
@pytest.mark.parametrize("backend", BACKENDS)
def test_interp_bilinear_parity(backend, Z):
    # native bilinear must reproduce RectBivariateSpline(kx=1, ky=1).ev to ~1e-13
    # (in-range and clamped out-of-range), on a random and a realistic grid.
    from galpy.backend.interpolate import interp_bilinear

    spl = si.RectBivariateSpline(_BX, _BY, Z, kx=1, ky=1)
    rng = numpy.random.default_rng(1)
    X = rng.uniform(-4.0, 4.0, 60)  # includes out-of-range in X
    Y = rng.uniform(0.0, 1.0, 60)  # in-range in Y (the CDF axis)
    ref = spl.ev(X, Y)
    xp = _xp(backend)
    got = as_numpy(
        interp_bilinear(
            xp,
            _asarray(backend, _BX),
            _asarray(backend, _BY),
            _asarray(backend, Z),
            _asarray(backend, X),
            _asarray(backend, Y),
            extrapolate="clip",
        )
    )
    numpy.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_interp_bilinear_grad_vs_fd(backend):
    # d(value)/d(X), d/d(Y), and d/d(Z-values): random directional AD must
    # h-converge to a central FD of the numpy bilinear (matches scipy).
    from galpy.backend.interpolate import interp_bilinear

    rng = numpy.random.default_rng(2)
    X0 = rng.uniform(-2.5, 2.5, 12)
    Y0 = rng.uniform(0.05, 0.95, 12)
    Z0 = _BZ_RAND

    def val_np(x, y, z):
        return interp_bilinear(numpy, _BX, _BY, z, x, y, extrapolate="clip")

    def loss_np(x, y, z):
        return numpy.sum(val_np(x, y, z))

    dX = rng.standard_normal(X0.shape)
    dX /= numpy.linalg.norm(dX)
    dY = rng.standard_normal(Y0.shape)
    dY /= numpy.linalg.norm(dY)
    dZ = rng.standard_normal(Z0.shape)
    dZ /= numpy.linalg.norm(dZ)
    if backend == "jax":

        def loss(x, y, z):
            return jnp.sum(interp_bilinear(jnp, _BX, _BY, z, x, y, extrapolate="clip"))

        gx, gy, gz = jax.grad(loss, argnums=(0, 1, 2))(
            jnp.asarray(X0), jnp.asarray(Y0), jnp.asarray(Z0)
        )
        gx, gy, gz = numpy.asarray(gx), numpy.asarray(gy), numpy.asarray(gz)
    else:
        xt = torch.tensor(X0, requires_grad=True)
        yt = torch.tensor(Y0, requires_grad=True)
        zt = torch.tensor(Z0, requires_grad=True)
        interp_bilinear(
            _xp("torch"), _BX, _BY, zt, xt, yt, extrapolate="clip"
        ).sum().backward()
        gx, gy, gz = xt.grad.cpu().numpy(), yt.grad.cpu().numpy(), zt.grad.cpu().numpy()
    adX, adY, adZ = (
        float(numpy.dot(gx, dX)),
        float(numpy.dot(gy, dY)),
        float(numpy.sum(gz * dZ)),
    )
    for ad, fn in (
        (adX, lambda h: loss_np(X0 + h * dX, Y0, Z0)),
        (adY, lambda h: loss_np(X0, Y0 + h * dY, Z0)),
        (adZ, lambda h: loss_np(X0, Y0, Z0 + h * dZ)),
    ):
        best = min(abs(ad - (fn(h) - fn(-h)) / (2 * h)) for h in (1e-4, 1e-5, 1e-6))
        assert best < 1e-5 * abs(ad) + 1e-8, f"{backend} bilinear grad best={best:.2e}"


@pytest.mark.parametrize("backend", ["jax"] if "jax" in BACKENDS else [])
def test_interp_bilinear_jit_equals_eager(backend):
    # jit(interp_bilinear) == eager (pure namespace ops, jit-safe).
    from galpy.backend.interpolate import interp_bilinear

    X = jnp.asarray(numpy.linspace(-3.5, 3.5, 30))
    Y = jnp.asarray(numpy.linspace(0.0, 1.0, 30))
    bx, by, bz = jnp.asarray(_BX), jnp.asarray(_BY), jnp.asarray(_BZ_RAND)

    def f(x, y):
        return interp_bilinear(jnp, bx, by, bz, x, y, extrapolate="clip")

    assert_jit_matches_eager(f, X, Y, rtol=0.0, atol=1e-14)


def test_interp_bilinear_bad_extrapolate():
    from galpy.backend.interpolate import interp_bilinear

    with pytest.raises(ValueError):
        interp_bilinear(numpy, _BX, _BY, _BZ_RAND, _BX[:3], _BY[:3], extrapolate="nope")


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline1d_mode2_linear(backend):
    # mode 2 with k=1: in-backend piecewise-linear; numpy AND backend queries of
    # the same instance both agree with numpy.interp.
    y_b = _asarray(backend, _YG)
    s = Spline1D(_XG, y_b, k=1)  # backend y, k=1 -> mode-2 linear (no scipy spline)
    ref = numpy.interp(_RQ, _XG, _YG)
    got = as_numpy(s(_asarray(backend, _RQ)))
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
    # numpy query of the same mode-2 k=1 instance (interp_linear numpy branch)
    numpy.testing.assert_allclose(as_numpy(s(_RQ)), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline1d_mode2_bad_k(backend):
    y_b = _asarray(backend, _YG)
    with pytest.raises(ValueError):
        Spline1D(_XG, y_b, k=2)  # mode-2 supports only k=1 or k=3


@pytest.mark.parametrize("backend", BACKENDS)
def test_spline1d_ext3_const(backend):
    # ext=3 maps to the 'const' clamp: numpy byte-identical to scipy ext=3, and
    # jax/torch return the edge value beyond the ends.
    s = Spline1D(_XG, _YG, k=3, ext=3)
    ref = si.InterpolatedUnivariateSpline(_XG, _YG, k=3, ext=3)(_ROUT)
    got = as_numpy(s(_asarray(backend, _ROUT)))
    rtol = 0.0 if backend == "numpy" else 1e-9
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12)


def _grid_spline():
    xg = numpy.linspace(0.0, 3.0, 12)
    yg = numpy.linspace(-1.0, 2.0, 10)
    zz = numpy.outer(numpy.sin(xg), numpy.cos(yg)) + 0.1 * xg[:, None]
    return xg, yg, zz


@pytest.mark.parametrize("ext", ["clip", "const", 3])
@pytest.mark.parametrize("backend", BACKENDS)
def test_eval_rect_ppoly_clamp_modes(backend, ext):
    # 2D 'clip'/'const'/3 clamp (X,Y) to the grid -> edge value == scipy .ev at the
    # clamped point.
    from galpy.backend.interpolate import eval_rect_ppoly, rect_bivariate_to_ppoly

    xg, yg, zz = _grid_spline()
    spl = si.RectBivariateSpline(xg, yg, zz)
    xbr, ybr, c = rect_bivariate_to_ppoly(spl)
    X = numpy.array([-1.0, 1.5, 5.0])
    Y = numpy.array([-3.0, 0.7, 4.0])
    ref = spl.ev(numpy.clip(X, xg[0], xg[-1]), numpy.clip(Y, yg[0], yg[-1]))
    xp = _xp(backend)
    got = as_numpy(
        eval_rect_ppoly(
            xp,
            _asarray(backend, xbr),
            _asarray(backend, ybr),
            _asarray(backend, c),
            _asarray(backend, X),
            _asarray(backend, Y),
            extrapolate=ext,
        )
    )
    rtol = 0.0 if backend == "numpy" else 1e-9
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12)


def test_eval_rect_ppoly_bad_extrapolate():
    from galpy.backend.interpolate import eval_rect_ppoly, rect_bivariate_to_ppoly

    xg, yg, zz = _grid_spline()
    spl = si.RectBivariateSpline(xg, yg, zz)
    xbr, ybr, c = rect_bivariate_to_ppoly(spl)
    with pytest.raises(ValueError):
        eval_rect_ppoly(
            numpy,
            xbr,
            ybr,
            c,
            numpy.array([1.0]),
            numpy.array([0.0]),
            extrapolate="nope",
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_spline2d_from_prefitted_spl(backend):
    # Spline2D(spl=...) reuses a pre-fitted RectBivariateSpline instead of
    # re-fitting; numpy path byte-identical to .ev.
    xg, yg, zz = _grid_spline()
    spl = si.RectBivariateSpline(xg, yg, zz)
    X = numpy.array([0.2, 1.5, 2.8])
    Y = numpy.array([-0.5, 0.7, 1.9])
    ref = spl.ev(X, Y)
    s = Spline2D(spl=spl)
    got = as_numpy(s(_asarray(backend, X), _asarray(backend, Y)))
    rtol = 0.0 if backend == "numpy" else 1e-9
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_spline2d_ext3_const(backend):
    # Spline2D ext=3 clamps (X,Y) to the grid (edge value beyond it).
    xg, yg, zz = _grid_spline()
    spl = si.RectBivariateSpline(xg, yg, zz)
    s = Spline2D(x=xg, y=yg, z=zz, ext=3)
    X = numpy.array([-1.0, 1.5, 5.0])
    Y = numpy.array([-3.0, 0.7, 4.0])
    ref = spl.ev(numpy.clip(X, xg[0], xg[-1]), numpy.clip(Y, yg[0], yg[-1]))
    got = as_numpy(s(_asarray(backend, X), _asarray(backend, Y)))
    rtol = 0.0 if backend == "numpy" else 1e-9
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline2d_mixed_backend_args(backend):
    # X a plain scalar (NOT a backend array), Y a backend array -> the backend
    # path selects Y as the namespace reference (the `else Y` ref-pick branch)
    # and still matches scipy .ev.
    xg, yg, zz = _grid_spline()
    spl = si.RectBivariateSpline(xg, yg, zz)
    s = Spline2D(x=xg, y=yg, z=zz)
    ref = spl.ev([1.5], [0.7])
    got = as_numpy(s(1.5, _asarray(backend, [0.7])))
    numpy.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)


###############################################################################
# Action-angle-grid prerequisite primitives: the EXACT consumer contract for
# migrating actionAngleStaeckelGrid + actionAngleAdiabaticGrid. These assert the
# backend eval matches scipy to MACHINE precision (~1e-12, in practice ~1e-14)
# on RANDOM NON-UNIFORM 1D grids and REGULAR 2D grids, plus the ndimage cubic
# map_coordinates, plus grad-vs-FD of an interpolated value w.r.t. a query
# coordinate -- the three primitives the grids need.
###############################################################################
# Random NON-UNIFORM 1D grid (the InterpolatedUnivariateSpline contract; the
# grids build splines on non-uniform Lzs / RL abscissae).
_rng = numpy.random.RandomState(20240607)
_X1D = numpy.sort(_rng.uniform(0.05, 9.5, 24))
_X1D[0], _X1D[-1] = 0.05, 9.5  # pin the ends for clean in-range queries
_Y1D = numpy.sin(1.3 * _X1D) + 0.2 * _X1D - 0.05 * _X1D**2
_Q1D = numpy.array([0.05, 0.9, 2.4, 4.7, 6.6, 9.5])  # in-range incl. endpoints


@pytest.mark.parametrize("backend", BACKENDS)
def test_iuspline_value_and_deriv_vs_scipy(backend):
    # 1D cubic InterpolatedUnivariateSpline: VALUE and 1st DERIVATIVE (nu=1) on a
    # random non-uniform grid. numpy byte-identical; jax/torch ~1e-12 vs scipy.
    ref = si.InterpolatedUnivariateSpline(_X1D, _Y1D, k=3)
    s = Spline1D(_X1D, _Y1D, k=3)
    q = _asarray(backend, _Q1D)
    rtol = 0.0 if backend == "numpy" else 1e-12
    val = as_numpy(s(q))
    numpy.testing.assert_allclose(val, ref(_Q1D), rtol=rtol, atol=1e-13)
    dval = as_numpy(s(q, nu=1))
    numpy.testing.assert_allclose(dval, ref(_Q1D, nu=1), rtol=rtol, atol=1e-13)


def test_iuspline_numpy_byte_identical():
    # numpy path is a LITERAL scipy passthrough: value AND derivative are
    # bit-identical to the bare scipy spline.
    ref = si.InterpolatedUnivariateSpline(_X1D, _Y1D, k=3)
    s = Spline1D(_X1D, _Y1D, k=3)
    numpy.testing.assert_array_equal(s(_Q1D), ref(_Q1D))
    numpy.testing.assert_array_equal(s(_Q1D, nu=1), ref(_Q1D, nu=1))


# Regular 2D grid (the RectBivariateSpline contract: logu0 / jz / jr tables are
# built on regular linspace grids).
def _rect2d():
    xg = numpy.linspace(0.05, 9.5, 18)
    yg = numpy.linspace(0.0, 1.0, 15)
    Z = numpy.log(
        1.0
        + numpy.outer(numpy.cos(0.7 * xg), numpy.sin(1.1 * yg)) ** 2
        + 0.3 * xg[:, None]
    )
    return xg, yg, Z


_QX2D = numpy.array([0.2, 1.5, 4.3, 7.8, 9.4])
_QY2D = numpy.array([0.02, 0.31, 0.55, 0.77, 0.98])


@pytest.mark.parametrize("backend", BACKENDS)
def test_rectbivariate_pointeval_vs_scipy(backend):
    # 2D cubic RectBivariateSpline point-eval (grid=False / .ev) on a regular
    # grid. numpy byte-identical; jax/torch ~1e-12 vs scipy.ev.
    xg, yg, Z = _rect2d()
    spl = si.RectBivariateSpline(xg, yg, Z, kx=3, ky=3, s=0.0)
    s = Spline2D(x=xg, y=yg, z=Z)
    got = as_numpy(s(_asarray(backend, _QX2D), _asarray(backend, _QY2D), grid=False))
    rtol = 0.0 if backend == "numpy" else 1e-12
    numpy.testing.assert_allclose(got, spl.ev(_QX2D, _QY2D), rtol=rtol, atol=1e-13)


def test_rectbivariate_numpy_byte_identical():
    # numpy grid=False path is a literal scipy passthrough (bit-identical to .ev).
    xg, yg, Z = _rect2d()
    spl = si.RectBivariateSpline(xg, yg, Z, kx=3, ky=3, s=0.0)
    s = Spline2D(x=xg, y=yg, z=Z)
    numpy.testing.assert_array_equal(
        s(_QX2D, _QY2D, grid=False), spl(_QX2D, _QY2D, grid=False)
    )


# 3D coefficient grid for the ndimage cubic map_coordinates (the StaeckelGrid
# jr/jz/ecc/zmax/rperi/rap evaluator works on (nLz, nE, npsi) grids).
_MC_SHAPE = (7, 8, 6)
_MGRID = _rng.uniform(0.1, 2.0, _MC_SHAPE)
_MCOORDS = numpy.vstack([_rng.uniform(0.0, _MC_SHAPE[d] - 1.0, 25) for d in range(3)])


@pytest.mark.parametrize("backend", BACKENDS)
def test_map_coordinates_vs_scipy(backend):
    # ndimage cubic map_coordinates: setup-time scipy spline_filter prefilter,
    # then backend interpolation off the coefficients. numpy byte-identical;
    # jax/torch ~1e-12 vs scipy.ndimage.map_coordinates.
    #
    # The reference MUST use the same boundary mode as spline_filter (mirror).
    # These refs previously pinned mode="nearest" to match what the evaluator
    # happened to do, so both sides shared one wrong rule and agreed by
    # construction -- see test_map_coordinates_reproduces_every_node_* below.
    filt = spline_filter(_MGRID, order=3)
    ref = sndi.map_coordinates(filt, _MCOORDS, order=3, prefilter=False, mode="mirror")
    got = as_numpy(map_coordinates(filt, _asarray(backend, _MCOORDS)))
    rtol = 0.0 if backend == "numpy" else 1e-12
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-13)


def test_map_coordinates_numpy_byte_identical():
    # numpy path is a literal scipy.ndimage.map_coordinates passthrough.
    filt = spline_filter(_MGRID, order=3)
    ref = sndi.map_coordinates(filt, _MCOORDS, order=3, prefilter=False, mode="mirror")
    numpy.testing.assert_array_equal(map_coordinates(filt, _MCOORDS), ref)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mapcoordinates_class_matches_function(backend):
    # The MapCoordinates convenience class prefilters at setup and reproduces the
    # bare scipy result (filtered grid is byte-identical to scipy.spline_filter).
    mc = MapCoordinates(_MGRID, order=3)
    numpy.testing.assert_array_equal(mc.filtered, spline_filter(_MGRID, order=3))
    ref = sndi.map_coordinates(
        mc.filtered, _MCOORDS, order=3, prefilter=False, mode="mirror"
    )
    got = as_numpy(mc(_asarray(backend, _MCOORDS)))
    rtol = 0.0 if backend == "numpy" else 1e-12
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-13)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_grad_map_coordinates_vs_fd(backend):
    # grad of an interpolated map_coordinates value w.r.t. the query coordinate,
    # vs central finite differences (jax + torch).
    mc = MapCoordinates(_MGRID, order=3)
    c0 = numpy.array([2.3, 3.1, 1.7])

    def _val(c):
        return float(as_numpy(mc(c.reshape(3, 1)))[0])

    fd = numpy.empty(3)
    for d in range(3):
        cp, cm = c0.copy(), c0.copy()
        cp[d] += 1e-6
        cm[d] -= 1e-6
        fd[d] = (_val(numpy.asarray(cp)) - _val(numpy.asarray(cm))) / 2e-6
    if backend == "jax":
        g = numpy.asarray(jax.grad(lambda c: mc(c.reshape(3, 1))[0])(jnp.asarray(c0)))
    else:
        ct = torch.tensor(c0, requires_grad=True)
        mc(ct.reshape(3, 1))[0].backward()
        g = ct.grad.cpu().numpy()
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_grad_iuspline_deriv_vs_fd(backend):
    # grad of an interpolated 1D spline VALUE w.r.t. the query point matches the
    # analytic nu=1 derivative (which we also test == scipy), tying autodiff and
    # the explicit derivative together (jax + torch).
    r0 = 4.7
    ana = si.InterpolatedUnivariateSpline(_X1D, _Y1D, k=3)(r0, nu=1)
    s = Spline1D(_X1D, _Y1D, k=3)
    if backend == "jax":
        ad = float(jax.grad(lambda r: s(r))(jnp.asarray(r0)))
    else:
        rt = torch.tensor(r0, requires_grad=True)
        s(rt).backward()
        ad = float(rt.grad)
    numpy.testing.assert_allclose(ad, ana, rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rectbivariate_grid_true_vs_scipy(backend):
    # grid=True evaluates on the outer (tensor) product of X and Y, matching
    # scipy's RectBivariateSpline.__call__(grid=True). numpy byte-identical;
    # jax/torch ~1e-12.
    xg, yg, Z = _rect2d()
    spl = si.RectBivariateSpline(xg, yg, Z, kx=3, ky=3, s=0.0)
    s = Spline2D(x=xg, y=yg, z=Z)
    ref = spl(_QX2D, _QY2D, grid=True)
    got = as_numpy(s(_asarray(backend, _QX2D), _asarray(backend, _QY2D), grid=True))
    rtol = 0.0 if backend == "numpy" else 1e-12
    numpy.testing.assert_allclose(got, ref, rtol=rtol, atol=1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
def test_interp_linear_nu_branches(backend):
    # interp_linear VALUE (nu=0) == numpy.interp; nu=1 == the per-interval secant
    # slope; nu=2 (past the linear degree) == 0. Exercises all three branches on
    # every backend (the function is backend-agnostic, numpy included).
    xp = _xp(backend)
    x, y, q = _asarray(backend, _X1D), _asarray(backend, _Y1D), _asarray(backend, _Q1D)
    val = as_numpy(interp_linear(xp, x, y, q))
    numpy.testing.assert_allclose(val, numpy.interp(_Q1D, _X1D, _Y1D), atol=1e-12)
    dval = as_numpy(interp_linear(xp, x, y, q, nu=1))
    idx = numpy.clip(numpy.searchsorted(_X1D, _Q1D, side="right") - 1, 0, len(_X1D) - 2)
    slope = (_Y1D[idx + 1] - _Y1D[idx]) / (_X1D[idx + 1] - _X1D[idx])
    numpy.testing.assert_allclose(dval, slope, atol=1e-12)
    numpy.testing.assert_allclose(
        as_numpy(interp_linear(xp, x, y, q, nu=2)), 0.0, atol=1e-12
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_spline_coeffs_is_interp_linear(backend):
    # linear_spline_coeffs is interp_linear's interpolant as a power-basis table:
    # eval_ppoly of it gives interp_linear's values -- at the knots, between them
    # and extrapolated -- for a 1-D y and column by column for an (n, m) y (m
    # lines on one grid, one evaluation). Bit for bit, except that XLA turns
    # jax's division by the broadcast spacings into a product with their
    # reciprocal (the last bit of a slope).
    rs = numpy.random.RandomState(3)
    x = numpy.sort(rs.rand(7)) * 4.0 - 1.0
    Y = rs.randn(7, 5)
    rq = numpy.concatenate([x, [x[0] - 0.3, 0.17, 1.9, x[-1] + 0.4]])
    xp = _xp(backend)
    r = _asarray(backend, rq)
    c = linear_spline_coeffs(xp, x, _asarray(backend, Y))
    assert c.shape == (2, 6, 5) and _is_backend(backend, c)
    got = as_numpy(eval_ppoly(xp, x, c, r))
    tol = dict(rtol=1e-15, atol=1e-15) if backend == "jax" else dict(rtol=0, atol=0)
    for j in range(5):
        want = as_numpy(interp_linear(xp, x, _asarray(backend, Y[:, j]), r))
        numpy.testing.assert_allclose(got[:, j], want, **tol)
    c1 = linear_spline_coeffs(xp, x, _asarray(backend, Y[:, 2]))
    assert c1.shape == (2, 6)
    numpy.testing.assert_allclose(as_numpy(eval_ppoly(xp, x, c1, r)), got[:, 2], **tol)


@pytest.mark.skipif(not jax, reason="jax not installed")
def test_linear_spline_coeffs_gradients_are_interp_linears():
    # d/d(y), d/d(knots) (a backend x) and d/d(query) through the table equal
    # interp_linear's, so the batched lines differentiate like the per-column ones
    rs = numpy.random.RandomState(4)
    x0 = jnp.asarray(numpy.sort(rs.rand(6)) * 3.0)
    y0 = jnp.asarray(rs.randn(6))
    r0 = jnp.asarray([0.2, 1.1, 2.5, 2.9])

    def table(x, y, r):
        return jnp.sum(eval_ppoly(jnp, x, linear_spline_coeffs(jnp, x, y), r) ** 2)

    def direct(x, y, r):
        return jnp.sum(interp_linear(jnp, x, y, r) ** 2)

    for argnum in range(3):
        numpy.testing.assert_allclose(
            jax.grad(table, argnums=argnum)(x0, y0, r0),
            jax.grad(direct, argnums=argnum)(x0, y0, r0),
            rtol=1e-14,
            atol=1e-14,
        )


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_interp_linear_numpy_query_on_backend(backend):
    # A numpy grid and query with a backend table: the query is moved onto the
    # backend (torch's searchsorted takes no ndarray) and the result stays there
    xp = _xp(backend)
    y = _asarray(backend, _YG)
    out = interp_linear(xp, _XG, y, _RQ)
    assert is_backend_array(out)
    numpy.testing.assert_allclose(
        as_numpy(out), numpy.interp(_RQ, _XG, _YG), rtol=1e-14, atol=0.0
    )


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline1d_mode2_k1_deriv(backend):
    # mode-2 k=1 (backend y) Spline1D: nu=1 returns the per-interval secant slope
    # via the interp_linear path on the backend array.
    s = Spline1D(_X1D, _asarray(backend, _Y1D), k=1)
    dval = as_numpy(s(_asarray(backend, _Q1D), nu=1))
    idx = numpy.clip(numpy.searchsorted(_X1D, _Q1D, side="right") - 1, 0, len(_X1D) - 2)
    slope = (_Y1D[idx + 1] - _Y1D[idx]) / (_X1D[idx + 1] - _X1D[idx])
    numpy.testing.assert_allclose(dval, slope, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_spline1d_derivative_method(backend):
    # Spline1D.derivative()(r) == self(r, nu=1), mirroring scipy IUS.derivative().
    # mode-1 (numpy y) delegates to the fitted scipy spline's own .derivative()
    # (byte-identical to scipy); mode-2 (backend y) returns a callable evaluating
    # the analytic derivative of the same power-basis cubic.
    ref = si.InterpolatedUnivariateSpline(_XG, _YG, k=3).derivative()(_RQ)
    # mode 1: numpy-fitted spline, evaluated under each backend
    s1 = Spline1D(_XG, _YG, k=3)
    got1 = as_numpy(s1.derivative()(_asarray(backend, _RQ)))
    numpy.testing.assert_allclose(got1, ref, rtol=1e-9, atol=1e-12)
    if backend == "numpy":
        # mode-1 numpy path is scipy's own derivative spline (byte-identical)
        numpy.testing.assert_array_equal(s1.derivative()(_RQ), ref)
        return
    # mode 2: in-backend cubic (natural bc) -> match scipy CubicSpline derivative
    ref2 = si.CubicSpline(_XG, _YG, bc_type="natural").derivative()(_RQ)
    s2 = Spline1D(_XG, _asarray(backend, _YG), k=3, bc="natural")
    got2 = as_numpy(s2.derivative()(_asarray(backend, _RQ)))
    numpy.testing.assert_allclose(got2, ref2, rtol=1e-9, atol=1e-12)
    # derivative() agrees with the nu=1 call on the same instance
    numpy.testing.assert_allclose(
        got2, as_numpy(s2(_asarray(backend, _RQ), nu=1)), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_eval_ppoly_nu_past_degree_zero(backend):
    # The backend eval_ppoly returns zeros for a derivative order past the
    # polynomial degree (nu>k): a degree-3 polynomial's 4th derivative is 0. (The
    # frozen scipy spline itself REJECTS nu>k, so this is a backend-only guard
    # the grids never trigger -- they use only nu in {0, 1}.)
    from galpy.backend.interpolate import eval_ppoly, spline_to_ppoly

    spl0 = si.InterpolatedUnivariateSpline(_X1D, _Y1D, k=3, ext=0)
    x, c = spline_to_ppoly(spl0)
    xp = _xp(backend)
    got = as_numpy(
        eval_ppoly(
            xp,
            _asarray(backend, x),
            _asarray(backend, c),
            _asarray(backend, _Q1D),
            nu=4,
        )
    )
    numpy.testing.assert_allclose(got, 0.0, atol=1e-13)


###############################################################################
# make_smoothing_spline / smoothing_spline: backend-aware differentiable
# counterparts of scipy.interpolate.make_smoothing_spline (GCV) and
# UnivariateSpline(k=3). numpy y -> scipy passthrough (byte-identical); backend
# y -> a frozen linear operator y->fit differentiable in y. Asserts (a) value
# parity vs scipy on clean data incl. extrapolation; (b) grad-of-fit == the
# frozen-operator column sum; (c) the near-interpolation galpyWarning.
###############################################################################
_smrng = numpy.random.RandomState(7)
_SMX = numpy.unique(numpy.sort(_smrng.uniform(-4.0, 4.0, 30)))
_SMY = numpy.sin(_SMX) + 0.05 * _smrng.randn(len(_SMX))
_SMSIG = numpy.full(len(_SMX), 0.05)
_SMW = 1.0 / _SMSIG**2  # make_smoothing_spline weight = 1/variance
_SMG = numpy.linspace(-4.6, 4.6, 41)  # query grid, extends past the data


def test_make_smoothing_spline_numpy_passthrough():
    # numpy y is a LITERAL scipy passthrough (bit-identical to make_smoothing_spline).
    ref = si.make_smoothing_spline(_SMX, _SMY, w=_SMW)(_SMG)
    numpy.testing.assert_array_equal(
        make_smoothing_spline(_SMX, _SMY, w=_SMW)(_SMG), ref
    )


def test_smoothing_spline_numpy_passthrough():
    # numpy y is a LITERAL UnivariateSpline(k=3) passthrough.
    ref = si.UnivariateSpline(_SMX, _SMY, w=1.0 / _SMSIG, s=5.0, k=3)(_SMG)
    numpy.testing.assert_array_equal(
        smoothing_spline(_SMX, _SMY, w=1.0 / _SMSIG, s=5.0)(_SMG), ref
    )


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_make_smoothing_spline_parity(backend):
    # backend y reconstructs make_smoothing_spline's GCV fit at the query grid
    # (including extrapolation beyond the data) to ~1e-9.
    ref = si.make_smoothing_spline(_SMX, _SMY, w=_SMW)(_SMG)
    spl = make_smoothing_spline(_SMX, _asarray(backend, _SMY), w=_SMW)
    got = as_numpy(spl(_SMG))
    numpy.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)


def _gcv_cases():
    rng = numpy.random.RandomState(11)
    xs = numpy.sort(rng.uniform(0.0, 10.0, 101))
    ys = numpy.exp(-xs / 3.0) + 0.02 * rng.randn(101)
    return {
        "weighted": (_SMX, _SMY, _SMW),
        "unit_weights": (_SMX, _SMY, numpy.ones(len(_SMX))),
        "n5_min": (
            numpy.array([0.0, 0.3, 1.0, 1.7, 2.5]),
            numpy.array([1.0, 0.2, -0.4, 0.3, 0.9]),
            numpy.ones(5),
        ),
        "n101_varw": (xs, ys, rng.uniform(0.5, 2.0, 101) / 0.02**2),
        "linear": (_SMX, 2.0 * _SMX + 1.0, numpy.ones(len(_SMX))),
        "tiny_scale": (_SMX, 1e-5 * _SMY, _SMW * 1e10),
    }


@pytest.mark.parametrize("case", list(_gcv_cases()))
def test_gcv_operator_matches_public_make_smoothing_spline(case, monkeypatch):
    # galpy's port of scipy's GCV picks scipy's lambda: refitting with PUBLIC
    # make_smoothing_spline(lam=galpy's lambda) reproduces the lam=None fit,
    # and the frozen operator S @ y equals scipy's coefficients.
    import galpy.backend.interpolate as BI

    x, y, w = _gcv_cases()[case]
    lams = []
    orig = BI._gcv_optimal_lambda

    def _spy(*args):
        lams.append(orig(*args))
        return lams[-1]

    monkeypatch.setattr(BI, "_gcv_optimal_lambda", _spy)
    t, S = BI._gcv_operator(x, y, w)
    assert len(lams) == 1
    ref = si.make_smoothing_spline(x, y, w=w)
    numpy.testing.assert_array_equal(t, ref.t)
    numpy.testing.assert_allclose(
        si.make_smoothing_spline(x, y, w=w, lam=lams[0]).c, ref.c, rtol=1e-12, atol=0
    )
    numpy.testing.assert_allclose(
        S @ y, ref.c, rtol=0, atol=1e-12 * numpy.max(numpy.abs(ref.c))
    )


@pytest.mark.parametrize("case", list(_gcv_cases()))
def test_gcv_optimal_lambda_matches_scipy_private(case):
    # Test-only cross-check: galpy's port returns exactly the lambda of scipy's
    # private GCV (skipped if scipy ever drops or renames it).
    import galpy.backend.interpolate as BI

    _bspl = pytest.importorskip("scipy.interpolate._bsplines")
    ref_fn = getattr(_bspl, "_compute_optimal_gcv_parameter", None)
    if ref_fn is None:
        pytest.skip("scipy no longer has _compute_optimal_gcv_parameter")
    x, y, w = _gcv_cases()[case]
    args = {}
    orig = BI._gcv_optimal_lambda

    def _spy(X, wE, yv, ww):
        args.update(X=X, wE=wE, y=yv, w=ww)
        return orig(X, wE, yv, ww)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BI, "_gcv_optimal_lambda", _spy)
        BI._gcv_operator(x, y, w)
    got = orig(args["X"], args["wE"], args["y"], args["w"])
    ref = float(numpy.ravel(ref_fn(args["X"], args["wE"], args["y"], args["w"]))[0])
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=0)


def test_gcv_optimal_lambda_minimizer_failure_raises(monkeypatch):
    # an unsuccessful bounded minimisation is reported, as in scipy.
    import scipy.optimize

    import galpy.backend.interpolate as BI

    monkeypatch.setattr(
        scipy.optimize,
        "minimize_scalar",
        lambda *a, **k: scipy.optimize.OptimizeResult(
            x=1.0, success=False, message="forced failure"
        ),
    )
    with pytest.raises(ValueError, match="forced failure"):
        BI._gcv_operator(_SMX, _SMY, _SMW)


def test_gcv_optimal_lambda_ill_posed_raises():
    # a non-positive-definite X^T W X + lam X^T E (negative weights) is
    # reported as ill-posed, as in scipy.
    import galpy.backend.interpolate as BI

    with pytest.raises(ValueError, match="ill-posed"):
        BI._gcv_operator(_SMX, _SMY, -numpy.ones(len(_SMX)))


def test_galpy_imports_no_private_scipy():
    # galpy never imports private scipy names (scipy.*._* modules or _-names):
    # they change without notice (gh#1657's scipy-1.15 shape break was one).
    import ast
    import os

    import galpy

    root = os.path.dirname(galpy.__file__)
    bad = []
    for dirpath, _, files in os.walk(root):
        for fname in files:
            if not fname.endswith(".py"):
                continue
            path = os.path.join(dirpath, fname)
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    mods = [(a.name, None) for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [(node.module, a.name) for a in node.names]
                else:
                    continue
                for mod, name in mods:
                    parts = mod.split(".")
                    if parts[0] != "scipy":
                        continue
                    if any(p.startswith("_") for p in parts[1:]) or (
                        name is not None and name.startswith("_")
                    ):
                        bad.append(f"{os.path.relpath(path, root)}:{node.lineno}")
    assert not bad, bad


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_smoothing_spline_parity(backend):
    # backend y reconstructs UnivariateSpline(w, s) at the query grid to ~1e-9.
    ref = si.UnivariateSpline(_SMX, _SMY, w=1.0 / _SMSIG, s=5.0, k=3)(_SMG)
    spl = smoothing_spline(_SMX, _asarray(backend, _SMY), w=1.0 / _SMSIG, s=5.0)
    got = as_numpy(spl(_SMG))
    numpy.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
@pytest.mark.parametrize("kind", ["gcv", "fitpack"])
def test_smoothing_spline_grad(backend, kind):
    # AD (jax.grad / torch autograd) differentiates the frozen smoothing operator
    # -- d(sum fit)/d(y) equals the column sum of that operator (the operator is
    # validated against scipy by the parity tests, so this pins the AD path).
    if kind == "gcv":
        maker = lambda y: make_smoothing_spline(_SMX, y, w=_SMW)  # noqa: E731
    else:
        maker = lambda y: smoothing_spline(_SMX, y, w=1.0 / _SMSIG, s=5.0)  # noqa: E731
    op = maker(_asarray(backend, _SMY))  # a _DiffSmoothingSpline
    expected = op._build(_SMG)(_SMY).sum(axis=0)
    if backend == "jax":
        g = numpy.asarray(
            jax.grad(lambda y: jnp.sum(maker(y)(_SMG)))(jnp.asarray(_SMY))
        )
    else:
        yt = torch.tensor(_SMY, requires_grad=True)
        torch.sum(maker(yt)(_SMG)).backward()
        g = yt.grad.cpu().numpy()
    numpy.testing.assert_allclose(g, expected, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_smoothing_spline_near_interp_warns(backend, monkeypatch):
    # When FITPACK's fit corresponds to no single penalized-p form (the
    # near-interpolation regime), the backend reconstruction cannot reproduce it
    # and WARNS. Forced deterministically by perturbing FITPACK's coefficients
    # away from any penalized solution (same trick as test_backend_streamTrack).
    import galpy.backend.interpolate as BI

    real_us = BI._scipy_interpolate.UnivariateSpline

    class _PerturbedSpline(real_us):
        def get_coeffs(self):
            c = numpy.array(real_us.get_coeffs(self), dtype=float)
            if c.size > 2:
                c[c.size // 2] += 0.5 * numpy.max(numpy.abs(c)) + 1e-3
            return c

    monkeypatch.setattr(BI._scipy_interpolate, "UnivariateSpline", _PerturbedSpline)
    spl = smoothing_spline(_SMX, _asarray(backend, _SMY), w=1.0 / _SMSIG, s=1.0)
    with pytest.warns(galpyWarning, match="near-interpolation"):
        spl(_SMG)


@pytest.mark.parametrize("backend", AD_BACKENDS)
@pytest.mark.parametrize("nval", [1, 3])
def test_make_smoothing_spline_linear_fallback(backend, nval):
    # fewer than 5 finite points -> linear-interp / constant fallback on the
    # backend path (shared by make_smoothing_spline and smoothing_spline).
    x = numpy.linspace(-2.0, 2.0, nval)
    y = numpy.array([0.1, -0.2, 0.05])[:nval] if nval > 1 else numpy.array([0.42])
    grid = numpy.linspace(-3.0, 3.0, 15)
    got = as_numpy(
        make_smoothing_spline(x, _asarray(backend, y), w=numpy.ones(nval))(grid)
    )
    if nval == 1:
        ref = numpy.full_like(grid, y[0])  # constant fit
    else:
        ref = si.interp1d(
            x, y, kind="linear", fill_value="extrapolate", assume_sorted=True
        )(grid)
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_smoothing_spline_default_weight(backend):
    # w=None -> unit weights (matches scipy's default) for both public makers.
    refm = si.make_smoothing_spline(_SMX, _SMY)(_SMG)
    gotm = as_numpy(make_smoothing_spline(_SMX, _asarray(backend, _SMY))(_SMG))
    numpy.testing.assert_allclose(gotm, refm, rtol=1e-9, atol=1e-12)
    refu = si.UnivariateSpline(_SMX, _SMY, s=5.0, k=3)(_SMG)
    gotu = as_numpy(smoothing_spline(_SMX, _asarray(backend, _SMY), s=5.0)(_SMG))
    numpy.testing.assert_allclose(gotu, refu, rtol=1e-9, atol=1e-12)


###############################################################################
# NATIVE FITS (backend-native, GPU-resident, differentiable) -- the dual-path
# spline_filter (backend grid -> native recursive prefilter) and the tensor-product
# not-a-knot cubic fit native_rect_cubic_coeffs (backend z -> RectBivariateSpline
# s=0 match). These back the actionAngleStaeckelGrid/AdiabaticGrid setup on the
# backend so the frozen tables stay backend arrays and the build differentiates
# through to the query. All run under the numpy-default shard (jax+torch
# installed) so numpy.op(<tensor>) deprecation traps surface.
###############################################################################
_NF_RNG = numpy.random.default_rng(20240722)
_NF_G1D = _NF_RNG.standard_normal(21)
_NF_G2D = _NF_RNG.standard_normal((15, 18))
_NF_G3D = _NF_RNG.standard_normal((7, 8, 6))
# a realistic (strictly-positive, log-transformed) StaeckelGrid-like table
_NF_GRID_REAL = numpy.log(_NF_RNG.uniform(0.05, 3.0, (9, 11, 7)))
_MC3 = numpy.vstack(
    [_NF_RNG.uniform(0.0, _NF_GRID_REAL.shape[d] - 1.0, 25) for d in range(3)]
)


def test_spline_filter_numpy_byte_identical():
    # numpy grid -> literal scipy.ndimage.spline_filter passthrough.
    for g in (_NF_G1D, _NF_G2D, _NF_G3D):
        numpy.testing.assert_array_equal(
            spline_filter(g), sndi.spline_filter(g, order=3)
        )


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline_filter_native_vs_scipy(backend):
    # a backend grid takes the NATIVE recursive prefilter and matches scipy to ~1e-13,
    # while staying a backend array (GPU-resident, no numpy island).
    for g in (_NF_G1D, _NF_G2D, _NF_G3D, _NF_GRID_REAL):
        ref = sndi.spline_filter(g, order=3)
        out = spline_filter(_asarray(backend, g))
        assert _is_backend(backend, out)
        numpy.testing.assert_allclose(as_numpy(out), ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_mapcoordinates_native_filtered_vs_scipy(backend):
    # MapCoordinates built from a BACKEND grid prefilters natively (backend-array
    # coefficients) yet reproduces the full scipy pipeline at ~1e-12.
    mc = MapCoordinates(_asarray(backend, _NF_GRID_REAL), order=3)
    assert _is_backend(backend, mc.filtered)
    ref = sndi.map_coordinates(
        sndi.spline_filter(_NF_GRID_REAL, order=3),
        _MC3,
        order=3,
        prefilter=False,
        mode="mirror",
    )
    got = as_numpy(mc(_asarray(backend, _MC3)))
    numpy.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline_filter_grad_vs_fd(backend):
    # d(0.5||spline_filter(g)||^2)/dg through the native prefilter, directional
    # (random unit direction), central-FD-converged. This is the differentiability
    # the grid-table build needs (scipy's prefilter severs it).
    g0 = _NF_GRID_REAL
    V = _NF_RNG.standard_normal(g0.shape)
    V /= numpy.linalg.norm(V)

    def loss(xp, arr):
        return 0.5 * xp.sum(spline_filter(arr) ** 2)

    if backend == "jax":
        gb = jnp.asarray(g0)
        grad = jax.grad(lambda a: loss(jnp, a))(gb)
        dd = float(jnp.sum(grad * jnp.asarray(V)))

        def _l(a):
            return float(loss(jnp, jnp.asarray(a)))

        # jit-safe: jax.jit == eager
        numpy.testing.assert_allclose(
            float(jax.jit(lambda a: loss(jnp, a))(gb)), _l(g0), rtol=1e-12, atol=1e-12
        )
    else:
        gt = torch.tensor(g0, requires_grad=True)
        loss(txp, gt).backward()
        dd = float(torch.sum(gt.grad * torch.as_tensor(V)))

        def _l(a):
            return float(loss(txp, torch.as_tensor(a)))

    fd = (_l(g0 + 1e-4 * V) - _l(g0 - 1e-4 * V)) / 2e-4
    numpy.testing.assert_allclose(dd, fd, rtol=1e-6, atol=1e-9)


# --- native tensor-product not-a-knot cubic fit (RectBivariateSpline s=0) ---
_NF_X = numpy.linspace(0.0, 3.0, 16)
_NF_Y = numpy.linspace(-1.0, 2.0, 19)
_NFXX, _NFYY = numpy.meshgrid(_NF_X, _NF_Y, indexing="ij")
_NF_Z_SMOOTH = numpy.sin(1.3 * _NFXX) * numpy.cos(0.7 * _NFYY) + 0.2 * _NFXX * _NFYY
_NF_Z_RAND = _NF_RNG.standard_normal((16, 19))
_NF_XQ = _NF_RNG.uniform(0.05, 2.95, 400)
_NF_YQ = _NF_RNG.uniform(-0.95, 1.95, 400)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("z", [_NF_Z_SMOOTH, _NF_Z_RAND])
def test_native_rect_cubic_coeffs_vs_scipy(backend, z):
    # native tensor-product not-a-knot cubic == RectBivariateSpline(s=0).ev to
    # ~2e-13 on smooth + random data; the coeffs stay a backend array.
    xp = _xp(backend)
    spl = si.RectBivariateSpline(_NF_X, _NF_Y, z, kx=3, ky=3, s=0.0)
    ref = spl.ev(_NF_XQ, _NF_YQ)
    xbr, ybr, c = native_rect_cubic_coeffs(xp, _NF_X, _NF_Y, _asarray(backend, z))
    assert _is_backend(backend, c)
    got = as_numpy(
        eval_rect_ppoly(
            xp, xbr, ybr, c, _asarray(backend, _NF_XQ), _asarray(backend, _NF_YQ)
        )
    )
    numpy.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline2d_mode2_native_vs_scipy(backend):
    # Spline2D with a BACKEND z builds the native fit (mode 2) and matches scipy's
    # RectBivariateSpline.ev; the block stays a backend array.
    spl = si.RectBivariateSpline(_NF_X, _NF_Y, _NF_Z_SMOOTH, kx=3, ky=3, s=0.0)
    ref = spl.ev(_NF_XQ, _NF_YQ)
    s2 = Spline2D(_NF_X, _NF_Y, _asarray(backend, _NF_Z_SMOOTH))
    assert s2._spl is None and _is_backend(backend, s2._c)
    got = as_numpy(s2(_asarray(backend, _NF_XQ), _asarray(backend, _NF_YQ)))
    numpy.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_native_rect_cubic_grad_vs_fd(backend):
    # d(0.5||fit(z).ev(Xq,Yq)||^2)/dz through the native 2D fit, directional,
    # central-FD-converged + jit-safe (jax) -- the y-value differentiability the
    # frozen scipy fit cannot provide.
    z0 = _NF_Z_RAND
    V = _NF_RNG.standard_normal(z0.shape)
    V /= numpy.linalg.norm(V)

    def loss(xp, cast, zz):
        xbr, ybr, c = native_rect_cubic_coeffs(xp, _NF_X, _NF_Y, zz)
        return 0.5 * xp.sum(
            eval_rect_ppoly(xp, xbr, ybr, c, cast(_NF_XQ), cast(_NF_YQ)) ** 2
        )

    if backend == "jax":
        zb = jnp.asarray(z0)
        grad = jax.grad(lambda zz: loss(jnp, jnp.asarray, zz))(zb)
        dd = float(jnp.sum(grad * jnp.asarray(V)))
        numpy.testing.assert_allclose(
            float(jax.jit(lambda zz: loss(jnp, jnp.asarray, zz))(zb)),
            float(loss(jnp, jnp.asarray, zb)),
            rtol=1e-12,
            atol=1e-12,
        )

        def _l(a):
            return float(loss(jnp, jnp.asarray, jnp.asarray(a)))
    else:
        zt = torch.tensor(z0, requires_grad=True)
        loss(txp, torch.as_tensor, zt).backward()
        dd = float(torch.sum(zt.grad * torch.as_tensor(V)))

        def _l(a):
            return float(loss(txp, torch.as_tensor, torch.as_tensor(a)))

    fd = (_l(z0 + 1e-4 * V) - _l(z0 - 1e-4 * V)) / 2e-4
    numpy.testing.assert_allclose(dd, fd, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline_filter_native_degenerate_axis(backend):
    # A length<=1 axis takes the _spline_filter1d_native early-return (nothing to
    # prefilter along it); the native prefilter still matches scipy (which leaves
    # such an axis unchanged). Covers the L<=1 short-circuit.
    for g in (numpy.array([3.7]), numpy.arange(6.0).reshape(1, 6)):
        ref = sndi.spline_filter(g, order=3)
        out = spline_filter(_asarray(backend, g))
        assert _is_backend(backend, out)
        numpy.testing.assert_allclose(as_numpy(out), ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline2d_mode2_bad_k(backend):
    # A backend z selects mode 2 (native fit); mode 2 only implements bicubic, so a
    # non-cubic degree raises. Covers the kx/ky!=3 guard.
    with pytest.raises(ValueError):
        Spline2D(_NF_X, _NF_Y, _asarray(backend, _NF_Z_SMOOTH), kx=2)
    with pytest.raises(ValueError):
        Spline2D(_NF_X, _NF_Y, _asarray(backend, _NF_Z_SMOOTH), ky=2)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline2d_mode2_numpy_query(backend):
    # A mode-2 (backend-native) Spline2D queried with NUMPY points materialises the
    # native coeffs off the backend and evaluates through numpy -- both point-eval
    # (grid=False) and outer-product (grid=True) -- matching scipy .ev / __call__.
    spl = si.RectBivariateSpline(_NF_X, _NF_Y, _NF_Z_SMOOTH, kx=3, ky=3, s=0.0)
    from galpy.backend import is_backend_array

    s2 = Spline2D(_NF_X, _NF_Y, _asarray(backend, _NF_Z_SMOOTH))
    assert s2._spl is None  # mode 2 (no scipy spline stored)
    # grid=False: numpy points paired elementwise (like .ev), returns a numpy array
    got = s2(_NF_XQ, _NF_YQ)
    assert not is_backend_array(got)
    numpy.testing.assert_allclose(got, spl.ev(_NF_XQ, _NF_YQ), rtol=1e-11, atol=1e-12)
    # grid=True: outer product of numpy X,Y (like scipy __call__)
    Xg = numpy.array([0.4, 1.1, 2.6])
    Yg = numpy.array([-0.5, 0.3, 1.2, 1.8])
    got_g = s2(Xg, Yg, grid=True)
    numpy.testing.assert_allclose(got_g, spl(Xg, Yg, grid=True), rtol=1e-11, atol=1e-12)


def test_eval_ppoly_survives_vmap_of_grad_torch():
    # eval_ppoly reads its coefficients at a COMPUTED index (from searchsorted).
    # Plain `a[idx]` is fine under torch's vmap alone and under grad alone, but
    # raises inside the composition vmap(grad(...)) -- which is exactly what
    # galpy/backend/autodiff.py builds for the fE chain. Hence the take()-based
    # _take0. Guard the composition itself, not either layer.
    torch = pytest.importorskip("torch")
    import array_api_compat.torch as xp

    from galpy.backend.interpolate import cubic_spline_coeffs, eval_ppoly

    x = torch.linspace(0.5, 4.0, 24, dtype=torch.float64)
    y = torch.sin(x) + 0.3 * x**2
    c = cubic_spline_coeffs(xp, x, y)

    def f(r):
        return eval_ppoly(xp, x, c, r.reshape(())).reshape(())

    rs = torch.tensor([0.8, 1.7, 2.9, 3.6], dtype=torch.float64)
    got = torch.vmap(torch.func.grad(f))(rs)
    # Compare against the analytic derivative of the same spline (nu=1), which
    # eval_ppoly computes on a separate code path -- so this is a real value
    # check, not just "it did not raise".
    ref = eval_ppoly(xp, x, c, rs, nu=1)
    numpy.testing.assert_allclose(as_numpy(got), as_numpy(ref), rtol=1e-11, atol=1e-13)


def test_eval_ppoly_survives_plain_vmap_torch():
    # The sibling above guards vmap(grad(...)); this guards plain vmap, which is
    # a DIFFERENT path through torch's batching rules and the one that actually
    # broke. array-api-compat implements torch's `unstack` as
    # `tuple(moveaxis(x, axis, 0))`, and aten::moveaxis.int has no batching rule:
    # under bare vmap that raises "Batching rule not implemented", while all four
    # of vmap(grad), vmap(grad(grad)), vmap(jacrev) and vmap over 1-D slices sail
    # through it. So eval_ppoly unstacks with `unstack` only on jax and indexes
    # on torch -- where dispatch is ~3.8 us and there is nothing to win anyway.
    torch = pytest.importorskip("torch")
    import array_api_compat.torch as xp

    from galpy.backend.interpolate import cubic_spline_coeffs, eval_ppoly

    x = torch.linspace(0.5, 4.0, 24, dtype=torch.float64)
    y = torch.sin(x) + 0.3 * x**2
    c = cubic_spline_coeffs(xp, x, y)
    rs = torch.tensor([0.8, 1.7, 2.9, 3.6], dtype=torch.float64)

    got = torch.vmap(lambda r: eval_ppoly(xp, x, c, r.reshape(())).reshape(()))(rs)
    # a real value check: the same spline evaluated directly on the whole array
    ref = eval_ppoly(xp, x, c, rs)
    numpy.testing.assert_array_equal(as_numpy(got), as_numpy(ref))


@pytest.mark.parametrize("nu", [0, 1, 2, 3, 5])
def test_eval_ppoly_derivative_orders_match_scipy_numpy(nu):
    # Covers eval_ppoly's three coefficient-read paths on NUMPY: the nu==0
    # Horner loop, the nu>k identically-zero shortcut (k==3 here, so nu==5
    # exercises it), and the analytic falling-factorial branch for 0<nu<=k.
    # scipy's PPoly.derivative is the independent reference -- these are value
    # checks, not "did not raise".
    from galpy.backend.interpolate import eval_ppoly

    x = numpy.linspace(0.5, 4.0, 24)
    y = numpy.sin(x) + 0.3 * x**2
    spl = si.CubicSpline(x, y, bc_type="natural")
    pp = si.PPoly(spl.c, spl.x)
    c = cubic_spline_coeffs(numpy, x, y)
    r = numpy.array([0.7, 1.3, 2.2, 3.1, 3.9])
    got = eval_ppoly(numpy, x, c, r, nu=nu)
    ref = numpy.zeros_like(r) if nu > 3 else pp.derivative(nu)(r) if nu else pp(r)
    numpy.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)


# --- boundary-node reproduction (the check that was missing) -----------------
# Every probe above draws query points from the interior extent, where no cubic
# tap reaches outside the array and so EVERY boundary mode agrees. That is why a
# mismatched evaluator mode survived: with mode='nearest' on mode='mirror'
# prefiltered coefficients, boundary-node error reached 6.8 in a log-valued
# actionAngle grid (~875x in the value) while the interior stayed exact.
#
# filter+evaluate must return the input at EVERY node, edges included. One
# assertion pins the filter/evaluator mode pairing; interior-only probes cannot.
_BN_SHAPE = (6, 7, 5)
_BN_GRID = _rng.uniform(0.1, 2.0, _BN_SHAPE)
_BN_NODES = numpy.indices(_BN_SHAPE).reshape(3, -1).astype(float)


def _bn_on_boundary(shape):
    onb = numpy.zeros(shape, dtype=bool)
    for d in range(len(shape)):
        sl = [slice(None)] * len(shape)
        sl[d] = 0
        onb[tuple(sl)] = True
        sl[d] = shape[d] - 1
        onb[tuple(sl)] = True
    return onb.ravel()


@pytest.mark.parametrize("backend", BACKENDS)
def test_map_coordinates_reproduces_every_node_including_boundaries(backend):
    filt = spline_filter(_BN_GRID, order=3)
    got = as_numpy(map_coordinates(filt, _asarray(backend, _BN_NODES)))
    err = numpy.abs(got - _BN_GRID.ravel())
    onb = _bn_on_boundary(_BN_SHAPE)
    # Reported separately: a boundary-only regression must not hide behind a
    # healthy interior, and that asymmetry IS the signature of a mode mismatch.
    assert err[~onb].max() < 1e-12, (
        f"interior nodes not reproduced: max|err| = {err[~onb].max():.3e}"
    )
    assert err[onb].max() < 1e-12, (
        f"BOUNDARY nodes not reproduced: max|err| = {err[onb].max():.3e} "
        f"(interior fine at {err[~onb].max():.3e}) -- the evaluator's boundary "
        "mode does not match spline_filter's mode='mirror'"
    )


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_map_coordinates_nearest_still_available(backend):
    # 'nearest' remains selectable and still matches scipy; only the DEFAULT moved.
    filt = spline_filter(_BN_GRID, order=3)
    ref = sndi.map_coordinates(
        filt, _BN_NODES, order=3, prefilter=False, mode="nearest"
    )
    got = as_numpy(map_coordinates(filt, _asarray(backend, _BN_NODES), mode="nearest"))
    numpy.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_map_coordinates_quintic_and_narrow_grids_vs_scipy(backend_name):
    # order 5 (the exact point transformation of actionAngleVerticalInverse) and
    # grids so narrow that a stencil tap reflects more than once ('mirror' has
    # period 2(n-1)), against scipy; plus the order-5 coordinate gradient vs FD
    rng = numpy.random.default_rng(11)
    for shape in ((9, 7), (9, 2), (9, 1), (2, 7), (3, 3), (40,), (2,)):
        grid = rng.normal(size=shape)
        coords = numpy.stack(
            [rng.uniform(0, n - 1, 60) if n > 1 else numpy.zeros(60) for n in shape]
        )
        for order in (3, 5):
            filt = sndi.spline_filter(grid, order=order)
            ref = sndi.map_coordinates(
                filt, coords, order=order, prefilter=False, mode="mirror"
            )
            got = as_numpy(
                map_coordinates(filt, _asarray(backend_name, coords), order=order)
            )
            numpy.testing.assert_allclose(got, ref, rtol=0.0, atol=5e-14)
    filt = sndi.spline_filter(rng.normal(size=(9, 7)), order=5)
    c0 = numpy.array([[3.3], [2.6]])

    def val(c):
        return sndi.map_coordinates(filt, c, order=5, prefilter=False, mode="mirror")[0]

    h = 1e-4
    fd = [
        (
            -val(c0 + 2 * h * e)
            + 8 * val(c0 + h * e)
            - 8 * val(c0 - h * e)
            + val(c0 - 2 * h * e)
        )
        / (12 * h)
        for e in (numpy.array([[1.0], [0.0]]), numpy.array([[0.0], [1.0]]))
    ]
    if backend_name == "jax":
        import jax

        g = numpy.asarray(
            jax.grad(lambda c: map_coordinates(filt, c, order=5)[0])(
                _asarray("jax", c0)
            )
        ).ravel()
    else:
        import torch

        ct = torch.tensor(c0, requires_grad=True)
        (g,) = torch.autograd.grad(map_coordinates(filt, ct, order=5)[0], ct)
        g = as_numpy(g).ravel()
    numpy.testing.assert_allclose(g, fd, rtol=0.0, atol=1e-9)
    with pytest.raises(NotImplementedError, match="order=3.*5"):
        map_coordinates(filt, _asarray(backend_name, c0), order=4)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_map_coordinates_rejects_unimplemented_mode(backend):
    # The mode guard is reachable only with backend-array coords (numpy coords
    # are a scipy passthrough that accepts every scipy mode), and this PR widened
    # it from 'nearest' to 'mirror'|'nearest' -- so cover it rather than pragma it.
    filt = spline_filter(_BN_GRID, order=3)
    with pytest.raises(NotImplementedError, match="mirror.*nearest"):
        map_coordinates(filt, _asarray(backend, _BN_NODES), mode="reflect")


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_map_coordinates_backend_grid_with_numpy_query_points(backend_name):
    # Dispatch was keyed on the QUERY COORDINATES alone, so a backend
    # prefiltered grid queried at fixed numpy points went to scipy, which then
    # called numpy.asarray on it and raised -- "Can't call numpy() on Tensor
    # that requires grad" (torch), TracerArrayConversionError (jax.jit).
    #
    # That combination is not exotic: it is how you differentiate an
    # interpolant w.r.t. the DATA it was built from, with the sample points
    # held fixed. The grid carries derivatives just as much as the coords do.
    grid = numpy.sin(numpy.linspace(0.0, 3.0, 12))
    pts = numpy.array([[2.3, 5.7, 9.1]])
    ref = map_coordinates(
        spline_filter(grid), pts, order=3, mode="nearest", prefilter=False
    )

    if backend_name == "jax":
        import jax

        def total(g):
            return map_coordinates(
                spline_filter(g), pts, order=3, mode="nearest", prefilter=False
            ).sum()

        got = jax.jit(total)(jnp.asarray(grid))
        assert numpy.isfinite(float(got))
        numpy.testing.assert_allclose(float(got), float(ref.sum()), rtol=1e-12)
        return

    g = torch.tensor(grid, dtype=torch.float64, requires_grad=True)
    out = map_coordinates(
        spline_filter(g), pts, order=3, mode="nearest", prefilter=False
    )
    # Value parity with the numpy/scipy answer first...
    numpy.testing.assert_allclose(as_numpy(out.detach()), ref, rtol=1e-12, atol=1e-14)
    # ...then the gradient this whole path exists for, against central
    # differences at every grid node rather than "finite and nonzero".
    out.sum().backward()
    ad = as_numpy(g.grad)

    def total_np(gv):
        return float(
            map_coordinates(
                spline_filter(gv), pts, order=3, mode="nearest", prefilter=False
            ).sum()
        )

    h = 1e-6
    fd = numpy.empty_like(grid)
    for i in range(grid.size):
        up, dn = grid.copy(), grid.copy()
        up[i] += h
        dn[i] -= h
        fd[i] = (total_np(up) - total_np(dn)) / (2 * h)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------- from_ppoly
def test_spline1d_from_ppoly_rejects_nonincreasing_breakpoints():
    # from_ppoly trusts pp.x as eval_ppoly's breakpoint array, and eval_ppoly
    # locates an interval by searchsorted -- which on a non-monotonic x silently
    # picks the wrong polynomial piece rather than failing. Reject it up front.
    x = numpy.linspace(0.0, 1.0, 5)
    pp = si.CubicSpline(x, numpy.sin(x))
    # scipy itself accepts DECREASING breakpoints; eval_ppoly does not.
    decreasing = si.PPoly(pp.c[:, ::-1].copy(), x[::-1].copy())
    with pytest.raises(ValueError, match="strictly increasing"):
        Spline1D.from_ppoly(decreasing)
    # a repeated breakpoint is a zero-width interval, equally unusable
    tied = si.CubicSpline(x, numpy.sin(x))
    tied.x = numpy.array([0.0, 0.25, 0.25, 0.75, 1.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        Spline1D.from_ppoly(tied)


@pytest.mark.parametrize("backend", BACKENDS)
def test_spline1d_from_ppoly_evaluates_the_given_polynomial(backend):
    # The point of from_ppoly is that NOTHING is refitted: the wrapper must
    # reproduce the caller's own spline, not an InterpolatedUnivariateSpline
    # through the same points. CubicSpline(bc_type="natural") differs from the
    # (x, y) constructor's fit, so assert against pp itself -- and check the two
    # fits really do differ, or this test would pass either way.
    x = numpy.linspace(0.2, 3.4, 9)
    y = numpy.sin(2.0 * x) + 0.3 * x**2
    pp = si.CubicSpline(x, y, bc_type="natural")
    refit = Spline1D(x, y)
    xq = numpy.array([0.31, 1.27, 2.02, 3.29])
    assert numpy.max(numpy.fabs(pp(xq) - refit(xq))) > 1e-6, (
        "the two fits agree here, so this test could not tell them apart"
    )

    s = Spline1D.from_ppoly(pp)
    got = s(_asarray(backend, xq))
    assert _is_backend(backend, got)
    if backend == "numpy":
        # numpy forwards to pp itself, so this is byte-identical
        numpy.testing.assert_array_equal(got, pp(xq))
    else:
        numpy.testing.assert_allclose(as_numpy(got), pp(xq), rtol=1e-14, atol=0.0)
    # first derivative too, on the same polynomial
    d = s(_asarray(backend, xq), nu=1)
    numpy.testing.assert_allclose(as_numpy(d), pp(xq, 1), rtol=1e-13, atol=1e-14)


# ------------------------------------------- the frozen table's device cache
@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline1d_device_cache_survives_pickling(backend):
    # Spline1D caches the namespace/device copy of its frozen (x, c) table so
    # every evaluation does not re-upload it. The cache holds BACKEND arrays, so
    # it must not travel with the object: potentials get pickled (and sent to
    # worker processes), and a jax/torch array in __dict__ would either fail to
    # pickle or arrive bound to the wrong runtime.
    import pickle

    x = numpy.linspace(0.3, 4.1, 25)
    s = Spline1D(x, numpy.cos(x) * x)
    xq = numpy.array([0.44, 2.17, 3.98])
    want = s(xq)
    got = s(_asarray(backend, xq))  # populates the cache
    numpy.testing.assert_allclose(as_numpy(got), want, rtol=1e-13, atol=0.0)
    assert s.__dict__.get("_ppoly_dev_cache"), "the device copy was not cached"
    assert "_ppoly_dev_cache" not in s.__getstate__()

    back = pickle.loads(pickle.dumps(s))
    numpy.testing.assert_array_equal(back(xq), want)  # numpy path byte-identical
    numpy.testing.assert_allclose(
        as_numpy(back(_asarray(backend, xq))), want, rtol=1e-13, atol=0.0
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_eval_ppoly_batched_gather_matches_per_row(backend):
    # eval_ppoly pulls every coefficient row in ONE gather and unpacks with
    # unstack; both are pure data movement, so the Horner recurrence must see
    # exactly the numbers the per-row form gave it -- assert BIT equality
    # against the formulation written out here, not a tolerance.
    rs = numpy.random.RandomState(7)
    x = numpy.sort(rs.rand(40)) * 6.0
    c = rs.randn(4, 39)

    def per_row(r, nu):
        idx = numpy.clip(numpy.searchsorted(x, r, side="right") - 1, 0, c.shape[1] - 1)
        dr = r - x[idx]
        if nu == 0:
            out = c[0][idx]
            for j in range(1, 4):
                out = out * dr + c[j][idx]
            return out
        out = None
        for j in range(4 - nu):
            fall = 1.0
            for m in range(nu):
                fall *= (3 - j) - m
            term = c[j][idx] * fall
            out = term if out is None else out * dr + term
        return out

    rq = numpy.array([0.02, 1.31, 3.77, 5.98])
    xp = _xp(backend)
    for nu in (0, 1, 2):
        got = as_numpy(
            eval_ppoly(
                xp,
                _asarray(backend, x),
                _asarray(backend, c),
                _asarray(backend, rq),
                nu=nu,
            )
        )
        numpy.testing.assert_array_equal(
            got, per_row(rq, nu), err_msg=f"{backend} nu={nu} is not the per-row value"
        )


@pytest.mark.skipif(not jax, reason="jax not installed")
def test_spline1d_device_cache_is_not_populated_under_a_trace():
    # Inside a jax trace even a numpy CONSTANT is lifted into the jaxpr, so the
    # converted table comes back as a tracer rather than an array. Caching that
    # would hand one trace's tracers to the next call, and the failure surfaces
    # far from here -- it first showed up as jacfwd over a dynamical-friction
    # force, a module away, with `x = JitTracer(float64[499])` inside eval_ppoly.
    x = numpy.linspace(0.3, 4.1, 25)
    s = Spline1D(x, numpy.cos(x) * x)
    want = s(numpy.array([1.7, 2.9]))

    jax.jit(lambda r: s(r))(jnp.asarray([1.7, 2.9]))
    assert not s.__dict__.get("_ppoly_dev_cache"), (
        "a conversion made inside a trace was cached; it holds tracers"
    )
    # an ordinary eager call afterwards is still correct (and may cache freely)
    numpy.testing.assert_allclose(
        as_numpy(s(jnp.asarray([1.7, 2.9]))), want, rtol=1e-13, atol=0.0
    )
    # and a SECOND, different trace must not inherit anything from the first
    d = jax.jacfwd(lambda r: s(r).sum())(jnp.asarray([1.7, 2.9]))
    fd = (s(numpy.array([1.7 + 1e-6, 2.9])) - s(numpy.array([1.7 - 1e-6, 2.9])))[
        0
    ] / 2e-6
    numpy.testing.assert_allclose(float(as_numpy(d)[0]), fd, rtol=1e-6)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_spline2d_device_cache_survives_pickling(backend):
    # The 2D block is the larger constant (342 kB for a 60x50 grid), so the same
    # cache -- and the same two rules -- apply: not pickled, and never populated
    # from inside a trace, where the conversion is a tracer.
    import pickle

    x = numpy.linspace(0.1, 3.0, 22)
    y = numpy.linspace(-1.0, 1.0, 18)
    Z = numpy.cos(2.0 * x[:, None]) * numpy.exp(-(y[None, :] ** 2))
    s = Spline2D(x, y, Z)
    Xq = numpy.array([0.4, 1.7, 2.6])
    Yq = numpy.array([-0.8, 0.1, 0.77])
    want = s(Xq, Yq, grid=False)
    got = s(_asarray(backend, Xq), _asarray(backend, Yq), grid=False)
    numpy.testing.assert_allclose(as_numpy(got), want, rtol=1e-12, atol=0.0)
    assert s.__dict__.get("_rect_dev_cache"), "the device copy was not cached"
    assert "_rect_dev_cache" not in s.__getstate__()

    back = pickle.loads(pickle.dumps(s))
    numpy.testing.assert_array_equal(back(Xq, Yq, grid=False), want)
    numpy.testing.assert_allclose(
        as_numpy(back(_asarray(backend, Xq), _asarray(backend, Yq), grid=False)),
        want,
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_eval_rect_ppoly_flat_gather_matches_nested(backend):
    # eval_rect_ppoly pulls all (kx+1)*(ky+1) cell coefficients in ONE gather off
    # the flattened interval axes. `c[px, py, ix, iy]` PAIRS ix with iy rather
    # than forming their outer product, so the flat index must be ix*ny + iy --
    # get that wrong and array queries silently read the wrong cell while scalar
    # ones still pass. Asserted bit-for-bit against the nested form, with array
    # queries included for exactly that reason.
    rs = numpy.random.RandomState(11)
    x = numpy.linspace(0.1, 3.0, 14)
    y = numpy.linspace(-1.0, 1.0, 11)
    Z = numpy.cos(2.0 * x[:, None]) * numpy.exp(-(y[None, :] ** 2)) + 0.1 * rs.randn(
        14, 11
    )
    xb, yb, c = rect_bivariate_to_ppoly(si.RectBivariateSpline(x, y, Z))

    def nested(X, Y):
        ix = numpy.clip(numpy.searchsorted(xb, X, side="right") - 1, 0, c.shape[2] - 1)
        iy = numpy.clip(numpy.searchsorted(yb, Y, side="right") - 1, 0, c.shape[3] - 1)
        dx, dy = X - xb[ix], Y - yb[iy]
        out = None
        for px in range(c.shape[0]):
            cyacc = None
            for py in range(c.shape[1]):
                coef = c[px, py, ix, iy]
                cyacc = coef if cyacc is None else cyacc * dy + coef
            out = cyacc if out is None else out * dx + cyacc
        return out

    xp = _xp(backend)
    for X, Y in (
        (
            numpy.array([0.4, 1.7, 2.6, 0.1, 3.0]),
            numpy.array([-0.8, 0.1, 0.77, -1.0, 1.0]),
        ),
        # the diagonal-vs-outer-product distinction: same indices, swapped pairing
        (numpy.array([0.4, 2.6]), numpy.array([0.77, -0.8])),
    ):
        got = as_numpy(
            eval_rect_ppoly(
                xp,
                _asarray(backend, xb),
                _asarray(backend, yb),
                _asarray(backend, c),
                _asarray(backend, X),
                _asarray(backend, Y),
            )
        )
        numpy.testing.assert_array_equal(
            got, nested(X, Y), err_msg=f"{backend}: not the nested-gather value"
        )


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_traced_knots_match_concrete_and_carry_a_gradient():
    # The tridiagonal system is normally assembled by numpy item assignment from
    # the knots, which assumes they are a constant. streamdf integrates its track
    # orbit on theta-DEPENDENT times, so the knots become traced and the matrix
    # has to be built on the backend from one-hot rows instead. That branch must
    # reproduce the numpy assembly exactly, for both boundary conditions.
    x = numpy.array([0.0, 0.3, 0.7, 1.4, 2.0, 3.1, 4.0, 5.2, 6.0])
    y = numpy.sin(x) + 0.1 * x**2
    xb, yb = jnp.asarray(x), jnp.asarray(y)
    for bc in ("natural", "not-a-knot"):
        concrete = cubic_spline_coeffs(jnp, xb, yb, bc=bc)
        traced = jax.jit(lambda xx, yy: cubic_spline_coeffs(jnp, xx, yy, bc=bc))(xb, yb)
        assert numpy.max(numpy.abs(as_numpy(traced) - as_numpy(concrete))) < 1e-15, (
            f"traced knot assembly must reproduce the numpy one ({bc})"
        )
    # and the knot positions are now a live gradient input, not just the values
    w = jnp.asarray(numpy.cos(3.0 * numpy.arange(4 * (len(x) - 1))).reshape(4, -1))

    def f(xx):
        return jnp.sum(cubic_spline_coeffs(jnp, xx, yb, bc="not-a-knot") * w)

    ad = as_numpy(jax.grad(f)(xb))
    h = 1e-6
    fd = numpy.empty_like(x)
    for i in range(len(x)):
        xp_, xm_ = x.copy(), x.copy()
        xp_[i] += h
        xm_[i] -= h
        fd[i] = (float(f(jnp.asarray(xp_))) - float(f(jnp.asarray(xm_)))) / (2 * h)
    assert numpy.max(numpy.abs(ad - fd)) / numpy.max(numpy.abs(fd)) < 1e-8, (
        "d(coeffs)/d(knots) must match a central finite difference"
    )


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_spline1d_keeps_traced_knots():
    # Spline1D froze the knots with numpy.asarray, which throws on a tracer.
    x = numpy.array([0.0, 0.5, 1.1, 1.9, 2.4, 3.3, 4.1])
    y = numpy.cos(x)
    r = numpy.array([0.2, 1.3, 2.9, 3.9])

    def ev(xx):
        return jnp.sum(
            Spline1D(xx, jnp.asarray(y), k=3, ext=0, bc="not-a-knot")(jnp.asarray(r))
        )

    val = jax.jit(ev)(jnp.asarray(x))
    ref = ev(jnp.asarray(x))
    assert abs(float(val) - float(ref)) < 1e-12, (
        "traced knots must not change the value"
    )
    g = as_numpy(jax.grad(ev)(jnp.asarray(x)))
    assert numpy.all(numpy.isfinite(g))
    h = 1e-6
    fd = numpy.array(
        [
            (
                float(ev(jnp.asarray(numpy.where(numpy.arange(len(x)) == i, x + h, x))))
                - float(
                    ev(jnp.asarray(numpy.where(numpy.arange(len(x)) == i, x - h, x)))
                )
            )
            / (2 * h)
            for i in range(len(x))
        ]
    )
    assert numpy.max(numpy.abs(g - fd)) / max(numpy.max(numpy.abs(fd)), 1e-12) < 1e-7


# --- ppoly_derivative / ppoly_antiderivative -------------------------------
# These give a piecewise polynomial's derivative/antiderivative as COEFFICIENTS
# (rather than via eval_ppoly's nu=), which is what lets a caller hand the
# derived table out as a standalone spline -- interpSphericalPotential keeps one
# per quantity. Both are pure namespace arithmetic, so unlike a scipy
# .derivative()/.antiderivative() they stay differentiable in the y-values.
_PP_X = numpy.geomspace(0.01, 20.0, 101)
_PP_Y = -1.0 / _PP_X**2.0 * (1.0 - numpy.exp(-_PP_X))
_PP_Q = numpy.geomspace(0.011, 19.0, 397)


def _pp_scipy():
    return si.InterpolatedUnivariateSpline(_PP_X, _PP_Y, k=3, ext=0)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_ppoly_derivative_matches_scipy(backend_name):
    xp = _xp(backend_name)

    def cast(v):
        return _asarray(backend_name, v)

    c = cubic_spline_coeffs(xp, _PP_X, cast(_PP_Y), bc="not-a-knot")
    got = as_numpy(eval_ppoly(xp, _PP_X, ppoly_derivative(xp, c), cast(_PP_Q)))
    numpy.testing.assert_allclose(got, _pp_scipy().derivative()(_PP_Q), rtol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_ppoly_antiderivative_matches_scipy(backend_name):
    xp = _xp(backend_name)

    def cast(v):
        return _asarray(backend_name, v)

    c = cubic_spline_coeffs(xp, _PP_X, cast(_PP_Y), bc="not-a-knot")
    ac = ppoly_antiderivative(xp, _PP_X, c)
    # both sides pinned to zero at x[0]: the antiderivative is only defined up
    # to a constant, and scipy's own choice is an implementation detail.
    got = as_numpy(eval_ppoly(xp, _PP_X, ac, cast(_PP_Q)))
    got = got - float(as_numpy(eval_ppoly(xp, _PP_X, ac, cast(_PP_X[:1])))[0])
    aspl = _pp_scipy().antiderivative()
    numpy.testing.assert_allclose(got, aspl(_PP_Q) - aspl(_PP_X[0]), rtol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_ppoly_calculus_roundtrip(backend_name):
    # d/dx of the antiderivative recovers the original coefficients exactly.
    xp = _xp(backend_name)

    def cast(v):
        return _asarray(backend_name, v)

    c = cubic_spline_coeffs(xp, _PP_X, cast(_PP_Y), bc="not-a-knot")
    back = ppoly_derivative(xp, ppoly_antiderivative(xp, _PP_X, c))
    numpy.testing.assert_allclose(as_numpy(back), as_numpy(c), rtol=1e-13)


@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_ppoly_calculus_differentiable_in_y():
    # the capability scipy's PPoly.antiderivative() cannot provide: the integral
    # of a spline stays differentiable w.r.t. the table VALUES it was built from.
    q = jnp.asarray(numpy.array([0.05, 0.9, 7.0]))

    def f(scale):
        c = cubic_spline_coeffs(jnp, _PP_X, scale * jnp.asarray(_PP_Y), bc="not-a-knot")
        return jnp.sum(eval_ppoly(jnp, _PP_X, ppoly_antiderivative(jnp, _PP_X, c), q))

    # the construction is linear in y, so d/dscale at any point is f(1.0) itself
    numpy.testing.assert_allclose(float(jax.grad(f)(1.0)), float(f(1.0)), rtol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_ppoly_derivative_past_the_degree_is_zero(backend_name):
    # Differentiating a cubic four times exhausts the degree: the fourth pass
    # sees k == 0 and returns zeros rather than an empty coefficient array.
    xp = _xp(backend_name)

    def cast(v):
        return _asarray(backend_name, v)

    c = cubic_spline_coeffs(xp, _PP_X, cast(_PP_Y), bc="not-a-knot")
    d = ppoly_derivative(xp, c, nu=4)
    got = as_numpy(d)
    assert got.shape[0] == 1
    numpy.testing.assert_allclose(got, numpy.zeros_like(got), atol=0.0)
    # and it evaluates to zero everywhere
    numpy.testing.assert_allclose(
        as_numpy(eval_ppoly(xp, _PP_X, d, cast(_PP_Q))), 0.0, atol=0.0
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_spline1d_antiderivative(backend_name):
    # mode 1 (numpy y): numpy queries are scipy's own antiderivative, byte for
    # byte; a backend query evaluates the same polynomial.
    ref = si.InterpolatedUnivariateSpline(_PP_X, _PP_Y, k=3, ext=0).antiderivative()
    s1 = Spline1D(_PP_X, _PP_Y, k=3, ext=0).antiderivative()
    assert s1(_PP_Q).tobytes() == ref(_PP_Q).tobytes()
    xp = _xp(backend_name)

    def cast(v):
        return _asarray(backend_name, v)

    numpy.testing.assert_allclose(as_numpy(s1(cast(_PP_Q))), ref(_PP_Q), rtol=1e-12)
    # mode 2 (backend y): built in-backend, so it is differentiable in y; the
    # additive constant is scipy's, so both sides are pinned at x[0].
    s2 = Spline1D(_PP_X, cast(_PP_Y), k=3, ext=0, bc="not-a-knot").antiderivative()
    got = as_numpy(s2(cast(_PP_Q))) - float(as_numpy(s2(cast(_PP_X[:1])))[0])
    numpy.testing.assert_allclose(got, ref(_PP_Q) - ref(_PP_X[0]), rtol=1e-12)


@pytest.mark.skipif("jax" not in BACKENDS, reason="needs jax")
def test_spline1d_antiderivative_differentiable_in_y():
    q = jnp.asarray(numpy.array([0.05, 0.9, 7.0]))

    def f(scale):
        sp = Spline1D(
            _PP_X, scale * jnp.asarray(_PP_Y), k=3, ext=0, bc="not-a-knot"
        ).antiderivative()
        return jnp.sum(sp(q))

    # linear in y, so d/d(scale) is the value itself
    numpy.testing.assert_allclose(float(jax.grad(f)(1.0)), float(f(1.0)), rtol=1e-12)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_spline1d_antiderivative_from_ppoly(backend_name):
    # from_ppoly wraps an already-fitted scipy PPoly (the C-parity route), and a
    # PPoly's .antiderivative() is itself a PPoly -- so it carries .x/.c directly
    # and needs no spline_to_ppoly conversion, unlike the IUS route above.
    cs = si.CubicSpline(_PP_X, _PP_Y, bc_type="natural")
    sp = Spline1D.from_ppoly(cs).antiderivative()
    ref = cs.antiderivative()
    # numpy queries go straight to the wrapped PPoly: byte for byte
    assert sp(_PP_Q).tobytes() == ref(_PP_Q).tobytes()
    # and the backend evaluates the same polynomial
    xp = _xp(backend_name)
    got = as_numpy(sp(_asarray(backend_name, _PP_Q)))
    numpy.testing.assert_allclose(got, ref(_PP_Q), rtol=1e-12)


# ---------------------------------------------------------------------------
# Vector-valued y, and the boundary condition mode 2 defaults to
# ---------------------------------------------------------------------------
_XV = numpy.linspace(0.0, 3.0, 40)
_YV = numpy.stack(
    [numpy.sin(_XV), numpy.cos(2.0 * _XV), 0.3 * _XV**2.0], axis=-1
)  # (40, 3)
_QV = numpy.array([0.13, 1.1, 2.77])


@pytest.mark.parametrize("nu", [0, 1])
def test_vector_valued_matches_per_column_scipy(nu):
    # A vector-valued y is one spline per column over shared knots, which is
    # exactly what callers were writing by hand -- so it must reproduce that
    # bit for bit, not merely closely.
    ref = numpy.stack(
        [
            si.InterpolatedUnivariateSpline(_XV, _YV[:, j], k=3)(_QV, nu=nu)
            for j in range(_YV.shape[1])
        ],
        axis=-1,
    )
    got = Spline1D(_XV, _YV, k=3)(_QV, nu=nu)
    assert got.shape == ref.shape
    assert numpy.array_equal(got, ref)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_vector_valued_column_independence(backend):
    # column j of a vector-valued spline == the same column passed alone.
    # To round-off, not bit for bit: the vector path solves all columns in ONE
    # multi-RHS solve while the single column is its own solve, so the two
    # associate the same arithmetic differently (~1 ulp). The numpy path IS bit
    # for bit -- see test_vector_valued_matches_per_column_scipy.
    xp = jnp if backend == "jax" else txp
    sp_v = Spline1D(_XV, xp.asarray(_YV), k=3)
    got = as_numpy(sp_v(xp.asarray(_QV)))
    for j in range(_YV.shape[1]):
        alone = as_numpy(Spline1D(_XV, xp.asarray(_YV[:, j]), k=3)(xp.asarray(_QV)))
        numpy.testing.assert_allclose(got[..., j], alone, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_default_bc_matches_the_numpy_path(backend):
    # mode 1 is scipy (not-a-knot), so mode 2 must default to not-a-knot too:
    # a 'natural' default silently made the BACKEND path ~2e-4 worse than the
    # numpy path it exists to match, at every call site that took the default.
    xp = jnp if backend == "jax" else txp
    m1 = Spline1D(_XV, _YV, k=3)(_QV)
    m2 = as_numpy(Spline1D(_XV, xp.asarray(_YV), k=3)(xp.asarray(_QV)))
    numpy.testing.assert_allclose(m2, m1, rtol=1e-13, atol=1e-13)
    # and an explicit natural is still honoured (and is the WORSE one here)
    nat = as_numpy(Spline1D(_XV, xp.asarray(_YV), k=3, bc="natural")(xp.asarray(_QV)))
    assert numpy.max(numpy.abs(nat - m1)) > 1e-6


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_default_bc_falls_back_below_four_knots(backend):
    # not-a-knot needs a knot either side of the first/last interior knot; at
    # n=3 its two end rows collapse onto the same knots, so the default falls
    # back to natural rather than solving a singular system
    xp = jnp if backend == "jax" else txp
    x3 = numpy.array([0.0, 1.0, 2.5])
    y3 = numpy.array([0.0, 1.0, 0.25])
    q3 = numpy.array([0.4, 1.7])
    got = as_numpy(Spline1D(x3, xp.asarray(y3), k=3)(xp.asarray(q3)))
    exp = as_numpy(Spline1D(x3, xp.asarray(y3), k=3, bc="natural")(xp.asarray(q3)))
    assert numpy.all(numpy.isfinite(got))
    numpy.testing.assert_allclose(got, exp, rtol=0, atol=0)


# The in-backend spline solves its interior second derivatives by parallel
# cyclic reduction (no (n, n) matrix). Not-a-knot needs the end rows folded
# in first: on a UNIFORM grid the naive first pivot h1 - h0^2/h1 is exactly 0.
# Spline VALUES are compared (the well-conditioned quantity). n=3 not-a-knot
# is scipy's single parabola; n=4 is where both folded end rows share the
# interior.
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bc", ["natural", "not-a-knot"])
@pytest.mark.parametrize(
    "n,grid",
    [
        (3, "uniform"),
        (3, "log"),
        (4, "uniform"),
        (5, "log"),
        (64, "uniform"),
        (1001, "log"),
    ],
)
def test_cubic_spline_values_match_scipy_cubicspline(backend, bc, n, grid):
    x = (
        numpy.linspace(0.1, 3.0, n)
        if grid == "uniform"
        else numpy.geomspace(0.1, 3.0, n)
    )
    Y = numpy.stack([numpy.sin(2.0 * x), numpy.cos(x) ** 2], axis=1)
    r = numpy.linspace(0.1, 3.0, 97)
    xp = _xp(backend)
    c = cubic_spline_coeffs(xp, x, _asarray(backend, Y), bc=bc)
    got = as_numpy(eval_cubic(xp, x, c, _asarray(backend, r)))
    ref = si.CubicSpline(x, Y, bc_type=bc)(r)
    numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "numpy"])
def test_cubic_spline_coeffs_grad_wrt_y_vs_fd(backend):
    x = numpy.linspace(0.0, 3.0, 40)
    y0 = numpy.sin(2.0 * x)
    r = numpy.array([0.37, 1.51, 2.93])
    w = numpy.random.default_rng(1).standard_normal(40)

    def f(xp, y):
        c = cubic_spline_coeffs(xp, x, y, bc="not-a-knot")
        return xp.sum(
            eval_cubic(xp, x, c, _asarray(backend, r) if xp is not numpy else r)
        )

    if backend == "jax":
        ad = float(
            jax.jvp(
                lambda t: f(jnp, jnp.asarray(y0) + t * jnp.asarray(w)), (0.0,), (1.0,)
            )[1]
        )
    else:
        t = torch.tensor(0.0, requires_grad=True)
        ad = float(
            torch.autograd.grad(f(torch, torch.tensor(y0) + t * torch.tensor(w)), t)[0]
        )
    # the spline is LINEAR in y, so the central difference is exact up to roundoff
    fd = (f(numpy, y0 + 1e-3 * w) - f(numpy, y0 - 1e-3 * w)) / 2e-3
    numpy.testing.assert_allclose(ad, fd, rtol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_hermite_coeffs(backend):
    # cubic_hermite_coeffs == scipy CubicHermiteSpline(axis=0), scalar- and
    # vector-valued (compare the polynomial: the leading coefficient carries
    # 1/h^2 rounding)
    from galpy.util._hermite import cubic_hermite_coeffs

    xp = _xp(backend)
    r = numpy.geomspace(1e-2, 20.0, 41)
    h = numpy.diff(r)
    x = numpy.linspace(0.011, 19.9, 777)
    for y, d in (
        (numpy.sin(r), numpy.cos(r)),
        (
            numpy.stack([numpy.sin(r), numpy.exp(-r)], axis=1),
            numpy.stack([numpy.cos(r), -numpy.exp(-r)], axis=1),
        ),
    ):
        c = as_numpy(
            cubic_hermite_coeffs(xp, *(_asarray(backend, a) for a in (y, d, h)))
        )
        ref = si.CubicHermiteSpline(r, y, d, axis=0)
        assert c.shape == ref.c.shape
        numpy.testing.assert_allclose(si.PPoly(c, r)(x), ref(x), rtol=0, atol=1e-14)
        numpy.testing.assert_allclose(
            si.PPoly(c, r)(x, 1), ref(x, 1), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_quintic_hermite_and_cubic_ppoly_helpers(backend):
    # quintic_hermite_coeffs == PPoly.from_bernstein_basis(BPoly.from_derivatives)
    # (values; the dr^5 coefficient carries 1/h^5 rounding, so compare the
    # polynomial, not its coefficients); the cubic-PPoly cumulative integral and
    # knot derivative equal scipy CubicSpline's
    from galpy.backend.interpolate import (
        cubic_ppoly_cumulative_integral,
        cubic_ppoly_knot_derivative,
    )
    from galpy.util._hermite import quintic_hermite_coeffs

    xp = _xp(backend)
    r = numpy.geomspace(1e-2, 20.0, 61)
    h = numpy.diff(r)
    v, d, a = numpy.sin(r), numpy.cos(r), -numpy.sin(r)
    q = as_numpy(
        quintic_hermite_coeffs(xp, *(_asarray(backend, x) for x in (v, d, a, h)))
    )
    ref = si.PPoly.from_bernstein_basis(
        si.BPoly.from_derivatives(r, numpy.column_stack([v, d, a]))
    )
    x = numpy.linspace(0.011, 19.9, 777)
    numpy.testing.assert_allclose(si.PPoly(q, r)(x), ref(x), rtol=0, atol=1e-14)
    numpy.testing.assert_allclose(si.PPoly(q, r)(x, 1), ref(x, 1), rtol=0, atol=1e-12)
    cs = si.CubicSpline(r, numpy.exp(-r))
    c, hb = _asarray(backend, cs.c), _asarray(backend, h)
    numpy.testing.assert_allclose(
        as_numpy(cubic_ppoly_cumulative_integral(xp, c, hb)),
        [cs.integrate(r[0], t) for t in r],
        rtol=1e-15,
        atol=1e-17,
    )
    numpy.testing.assert_allclose(
        as_numpy(cubic_ppoly_cumulative_integral(xp, c, hb, to_end=True)),
        [cs.integrate(t, r[-1]) for t in r],
        rtol=1e-14,
        atol=1e-17,
    )
    numpy.testing.assert_allclose(
        as_numpy(cubic_ppoly_knot_derivative(xp, c, hb)),
        cs(r, 1),
        rtol=1e-15,
        atol=1e-16,
    )


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "numpy"])
def test_spline_knot_slopes(backend):
    # the Hermite families' estimated partials, scipy CubicSpline's knot
    # slopes: one product with the slope matrix for knots that are values,
    # the solve for knots that are traced or carry a derivative
    from galpy.backend import device_of
    from galpy.util._hermite import _knot_slope_matrix, _spline_knot_slopes

    xp = _xp(backend)
    rng = numpy.random.default_rng(3)
    x = numpy.sort(rng.uniform(0.0, 3.0, 9))
    t = rng.normal(size=(4, 9, 3))
    w = rng.normal(size=t.shape)
    ref = si.CubicSpline(x, t, axis=1)(x, 1)
    tb, dev = _asarray(backend, t), device_of(_asarray(backend, t))
    for xx in (x, _asarray(backend, x)):
        assert _knot_slope_matrix(xp, xx, dev) is not None
        numpy.testing.assert_allclose(
            as_numpy(_spline_knot_slopes(xp, xx, tb, 1)), ref, rtol=1e-13, atol=1e-13
        )

    def S(xx, matrix):
        assert (_knot_slope_matrix(xp, xx, dev) is not None) == matrix
        return xp.sum(_spline_knot_slopes(xp, xx, tb, 1) * _asarray(backend, w))

    # the derivative in the knots, against finite differences of scipy's
    fd = numpy.array(
        [
            numpy.sum(
                (
                    si.CubicSpline(x + 1e-6 * e, t, axis=1)(x + 1e-6 * e, 1)
                    - si.CubicSpline(x - 1e-6 * e, t, axis=1)(x - 1e-6 * e, 1)
                )
                * w
            )
            / 2e-6
            for e in numpy.eye(len(x))
        ]
    )
    if backend == "jax":
        out = jax.jit(lambda xx: _spline_knot_slopes(xp, xx, tb, 1))(jnp.asarray(x))
        numpy.testing.assert_allclose(as_numpy(out), ref, rtol=1e-13, atol=1e-13)
        g = jax.grad(lambda xx: S(xx, False))(jnp.asarray(x))
    else:
        xg = _asarray(backend, x, requires_grad=True)
        S(xg, False).backward()
        g = xg.grad
        # (torch.func's wrapped knots: the solve too)
        v = rng.normal(size=len(x))
        with warnings.catch_warnings():
            # torch-internal, under -W error: the first jvp loads its
            # decompositions with torch.jit.script, which warns on Python 3.14
            warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
            _, gj = torch.func.jvp(
                lambda xx: S(xx, False), (torch.tensor(x),), (torch.tensor(v),)
            )
        numpy.testing.assert_allclose(float(gj), fd @ v, rtol=1e-6)
    numpy.testing.assert_allclose(as_numpy(g), fd, rtol=1e-6, atol=1e-8)


# --- interp1d_clamped: scipy interp1d with constant fill, backend-agnostic ----
@pytest.mark.parametrize("backend", BACKENDS)
def test_interp1d_clamped(backend):
    from galpy.backend.interpolate import interp1d_clamped

    rq = numpy.array([0.1, 0.3, 1.1, 2.7, 6.0, 7.5])  # both fills
    ref = si.interp1d(_XG, _YG, bounds_error=False, fill_value=(_YG[0], _YG[-1]))(rq)
    got = interp1d_clamped(_asarray(backend, _XG), _asarray(backend, _YG))(
        _asarray(backend, rq)
    )
    assert _is_backend(backend, got)
    if backend == "numpy":
        assert got.tobytes() == ref.tobytes()
    numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-14)
    if backend == "jax":  # d/d(knot y): the lerp weight, 0 in the fills
        g = jax.grad(
            lambda y: interp1d_clamped(jnp.asarray(_XG), y)(jnp.asarray(rq)).sum()
        )(jnp.asarray(_YG))
        numpy.testing.assert_allclose(numpy.asarray(g)[[0, -1]], 2.0, rtol=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_bspline_kernel(backend):
    # beta3 against its closed form, its integer translates summing to one, and
    # its first and second derivatives against central differences
    xp = _xp(backend)

    def k(u, nu=0):
        return as_numpy(cubic_bspline_kernel(xp, _asarray(backend, u), nu=nu))

    u = numpy.linspace(-2.5, 2.5, 1000)  # no point within 1e-3 of a knot
    a = numpy.abs(u)
    ref = numpy.where(
        a < 1, 2 / 3 - a**2 + a**3 / 2, numpy.where(a < 2, (2 - a) ** 3 / 6, 0.0)
    )
    numpy.testing.assert_allclose(k(u), ref, rtol=0.0, atol=1e-15)
    v = numpy.linspace(0.0, 1.0, 11)
    numpy.testing.assert_allclose(
        sum(k(v - j) for j in range(-2, 4)), 1.0, rtol=0.0, atol=1e-14
    )
    h = 1e-5
    for nu in (1, 2):
        fd = (k(u + h, nu - 1) - k(u - h, nu - 1)) / (2.0 * h)
        numpy.testing.assert_allclose(k(u, nu), fd, rtol=0.0, atol=1e-9)
    with pytest.raises(ValueError, match="nu must be"):
        cubic_bspline_kernel(xp, _asarray(backend, u), nu=3)

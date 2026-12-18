###############################################################################
# test_backend_optimize.py: galpy.backend.optimize -- a backend-agnostic 1-D
# bracketed root finder. Asserts:
#   * numpy input is BYTE-IDENTICAL to scipy.optimize.brentq,
#   * jax/torch input returns a backend array at the right root,
#   * dx*/dtheta matches the implicit-function-theorem value and a finite
#     difference (jax AND torch), with an adversarial check of the gradient
#     sign and scale (a wrong sign or a missing 1/f'(x*) factor would be caught),
#   * eager jax/torch return a backend array (not detached numpy).
###############################################################################
import numpy
import pytest
from scipy import optimize as sopt

from galpy.backend.optimize import brentq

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


def _to_np(x):
    # torch roots carry a grad_fn (the Newton step always builds a graph), so
    # detach before going to numpy; jax/numpy pass through asarray.
    if torch is not None and torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return numpy.asarray(x)


# --- numpy path is byte-identical to scipy ----------------------------------
def test_numpy_equals_scipy_simple():
    # cos(x) - 0.3 on [0, pi/2]: root arccos(0.3). brentq must equal scipy's
    # brentq exactly (it IS scipy on the numpy path).
    f = lambda x: numpy.cos(x) - 0.3
    got = brentq(f, 0.0, numpy.pi / 2.0)
    ref = sopt.brentq(f, 0.0, numpy.pi / 2.0)
    assert got == ref  # byte-identical
    numpy.testing.assert_allclose(got, numpy.arccos(0.3), rtol=1e-12)


def test_numpy_equals_scipy_with_args_and_xtol():
    # cos(x) - theta with theta passed via args, and a custom xtol/rtol: still
    # exactly scipy's value (same kwargs forwarded).
    f = lambda x, theta: numpy.cos(x) - theta
    for theta in (0.1, 0.5, 0.9):
        got = brentq(f, 0.0, numpy.pi / 2.0, args=(theta,), xtol=1e-10, rtol=1e-12)
        ref = sopt.brentq(f, 0.0, numpy.pi / 2.0, args=(theta,), xtol=1e-10, rtol=1e-12)
        assert got == ref


def test_numpy_returns_python_float():
    out = brentq(lambda x: x - 1.5, 0.0, 3.0)
    assert isinstance(out, float)
    assert out == 1.5


def _dfdx_at(backend, f, x):
    """d f/dx at a point, via whichever AD the backend provides."""
    if backend == "torch":
        import torch

        xr = torch.tensor(float(x), requires_grad=True)
        (g,) = torch.autograd.grad(f(xr), xr)
        return float(g)
    import jax

    return float(jax.grad(lambda t: f(t))(float(x)))


# --- backend path: value at the root ----------------------------------------
@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_backend_root_value(backend):
    xp = _xp(backend)
    # root of cos(x) - 0.3 on [0, pi/2] is arccos(0.3)
    theta = xp.asarray(0.3)
    a = xp.asarray(0.0)
    b = xp.asarray(numpy.pi / 2.0)
    root = brentq(lambda x, t: xp.cos(x) - t, a, b, args=(theta,))
    # Tight on purpose: the Newton polish puts this at machine precision, so a
    # loose rtol here would not notice a backend falling back to the raw
    # bisection root (~1e-14) -- which is precisely what torch used to do.
    numpy.testing.assert_allclose(
        float(_to_np(root)), float(numpy.arccos(0.3)), rtol=1e-15
    )


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_backend_root_follows_the_data(backend):
    # backend arrays take their own backend's solver, also under another
    # forced backend
    from galpy import backend as gb

    xp = _xp(backend)
    for other in [b for b in BACKENDS if b != backend]:
        with gb.use(other, force=True):
            root = brentq(
                lambda x, t: xp.cos(x) - t,
                xp.asarray(0.0),
                xp.asarray(numpy.pi / 2.0),
                args=(xp.asarray(0.3),),
            )
        numpy.testing.assert_allclose(
            float(_to_np(root)), float(numpy.arccos(0.3)), rtol=1e-15
        )


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_backend_root_is_polished_not_bracket_limited(backend):
    # The FORWARD value must be Newton-polished, not the bisection midpoint.
    # Bisection stops at the final bracket half-width (~1e-14 here); callers
    # that then form sqrt(f(root)) amplify that residual -- actionAngleVertical's
    # Omega divides by sqrt(2(E-Phi(xmax))) and turned a 4e-14 residual into a
    # 6e-10 frequency error. torch used to skip the polish whenever nothing
    # required grad, i.e. on exactly the plain forward path the suite runs.
    xp = _xp(backend)
    a, b = xp.asarray(0.0), xp.asarray(numpy.pi / 2.0)
    root = float(_to_np(brentq(lambda x: xp.cos(x) - 0.3, a, b)))
    eps = numpy.finfo(float).eps
    exact = float(numpy.arccos(0.3))
    assert abs(root - exact) < 4.0 * eps * abs(exact), (
        f"{backend} root off by {abs(root - exact):.3e}, "
        f"more than a few ulp -- polish missing?"
    )
    # and the residual itself is at machine level, not bracket level
    assert abs(numpy.cos(root) - 0.3) < 4.0 * eps


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_backend_returns_backend_array(backend):
    # eager jax/torch must return a BACKEND array, not detached numpy. A bare-
    # numpy compute path would silently return numpy here -- the discriminating
    # check.
    xp = _xp(backend)
    a = xp.asarray(0.0)
    b = xp.asarray(2.0)
    root = brentq(lambda x: xp.cos(x) - 0.3, a, b)
    assert backend in type(root).__module__


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_backend_bracket_endpoint_is_array(backend):
    # Only a bracket endpoint (not args) is a backend array -> still routes to
    # the backend path (data-first dispatch on a/b).
    xp = _xp(backend)
    a = xp.asarray(0.0)
    root = brentq(lambda x: xp.cos(x) - 0.3, a, numpy.pi / 2.0)
    assert backend in type(root).__module__
    numpy.testing.assert_allclose(
        float(_to_np(root)), float(numpy.arccos(0.3)), rtol=1e-9
    )


# --- the discriminating tests: gradient via implicit function theorem -------
# For f(x; theta) = cos(x) - theta, the root is x*(theta) = arccos(theta), and
#   dx*/dtheta = -1 / sin(arccos(theta)) = -1 / sqrt(1 - theta^2).
# Implicit theorem: dx*/dtheta = -(df/dtheta)/(df/dx) = -(-1)/(-sin x*) =
#   -1/sin(x*). A wrong sign or a missing 1/f'(x*) factor changes both the sign
#   and the (theta-dependent) magnitude, so this is adversarial.
def _exact_dxstar_dtheta(theta):
    return -1.0 / numpy.sqrt(1.0 - theta**2)


@pytest.mark.parametrize("backend", AD_BACKENDS)
@pytest.mark.parametrize("theta0", [0.2, 0.5, 0.8])
def test_grad_dxstar_dtheta_vs_exact_and_fd(backend, theta0):
    xp = _xp(backend)
    a = xp.asarray(0.0)
    b = xp.asarray(numpy.pi / 2.0)

    def root_of(theta):
        return brentq(lambda x, t: xp.cos(x) - t, a, b, args=(theta,))

    if backend == "jax":
        g = float(jax.grad(lambda t: root_of(t))(jnp.asarray(theta0)))
    else:
        tt = torch.tensor(theta0, requires_grad=True)
        root_of(tt).backward()
        g = float(tt.grad)
    exact = _exact_dxstar_dtheta(theta0)
    # finite difference on the (detached) root value
    eps = 1e-6

    def root_val(t):
        return float(_to_np(root_of(xp.asarray(t))))

    fd = (root_val(theta0 + eps) - root_val(theta0 - eps)) / (2 * eps)
    numpy.testing.assert_allclose(g, exact, rtol=1e-5)
    numpy.testing.assert_allclose(g, fd, rtol=1e-4)
    # adversarial: sign must be negative and magnitude > 1 (since |sin x*| < 1),
    # so a sign flip or a dropped 1/f' factor is rejected.
    assert g < 0.0
    assert abs(g) > 1.0


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_grad_scale_with_slope(backend):
    # Adversarial scale check on a DIFFERENT f where the slope f'(x*) is not +-1,
    # so a missing 1/f'(x*) would mis-scale the gradient.
    # f(x; theta) = x^2 - theta on [0, 5], root x* = sqrt(theta),
    #   dx*/dtheta = 1/(2 sqrt(theta));  df/dx = 2x = 2 sqrt(theta).
    xp = _xp(backend)
    a = xp.asarray(0.0)
    b = xp.asarray(5.0)
    theta0 = 2.0

    def root_of(theta):
        return brentq(lambda x, t: x * x - t, a, b, args=(theta,))

    if backend == "jax":
        g = float(jax.grad(lambda t: root_of(t))(jnp.asarray(theta0)))
    else:
        tt = torch.tensor(theta0, requires_grad=True)
        root_of(tt).backward()
        g = float(tt.grad)
    exact = 1.0 / (2.0 * numpy.sqrt(theta0))
    numpy.testing.assert_allclose(g, exact, rtol=1e-5)
    assert g > 0.0  # increasing theta raises the root


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_grad_wrt_bracket_endpoint_is_zero(backend):
    # The root does not depend on the bracket endpoints (any valid bracket gives
    # the same root), so dx*/da == 0 -- a sanity check that the Newton-step
    # reparameterisation does not leak a spurious bracket gradient.
    xp = _xp(backend)
    b = xp.asarray(numpy.pi / 2.0)
    if backend == "jax":
        g = float(
            jax.grad(lambda a: brentq(lambda x: jnp.cos(x) - 0.3, a, b))(
                jnp.asarray(0.0)
            )
        )
    else:
        at = torch.tensor(0.0, requires_grad=True)
        brentq(lambda x: txp.cos(x) - 0.3, at, b).backward()
        g = 0.0 if at.grad is None else float(at.grad)
    numpy.testing.assert_allclose(g, 0.0, atol=1e-8)


# --- vectorised over an array bracket ---------------------------------------
@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_vectorized_array_theta(backend):
    # cos(x) - theta for a vector of thetas in one call: vectorised bisection.
    xp = _xp(backend)
    thetas = xp.asarray([0.2, 0.5, 0.8])
    a = xp.asarray([0.0, 0.0, 0.0])
    b = xp.asarray([numpy.pi / 2.0] * 3)
    roots = brentq(lambda x, t: xp.cos(x) - t, a, b, args=(thetas,))
    numpy.testing.assert_allclose(
        _to_np(roots), numpy.arccos([0.2, 0.5, 0.8]), rtol=1e-9
    )


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
def test_jax_jit_rolls_bisection():
    # Under a trace (jax.jit/grad) the bisection halving loop is rolled into
    # lax.fori_loop instead of unrolling ~n copies of f into the jaxpr: same root,
    # but a small jaxpr with a loop primitive (the eager path keeps the Python
    # loop -- see test_backend_optimize's eager tests). Covers the traced branch
    # of galpy.backend._jax.optimize._bisect_root.
    f = lambda x: x * x - 2.0  # root sqrt(2) on [0, 5]
    a, b = jnp.asarray(0.0), jnp.asarray(5.0)
    # eager value (Python-loop branch)
    r_eager = float(brentq(f, a, b))
    numpy.testing.assert_allclose(r_eager, numpy.sqrt(2.0), rtol=1e-9)
    # jit value (fori_loop branch): a correct root
    r_jit = float(jax.jit(lambda a, b: brentq(f, a, b))(a, b))
    numpy.testing.assert_allclose(r_jit, numpy.sqrt(2.0), rtol=1e-9)
    # the jaxpr is ROLLED: a loop primitive + far fewer eqns than an unrolled
    # ~100-step bisection (which would be 700+ lines).
    txt = str(jax.make_jaxpr(lambda a, b: brentq(f, a, b))(a, b))
    assert ("while" in txt) or ("scan" in txt)
    assert txt.count("\n") < 300

    # jit gradient still exact: d sqrt(c)/dc = 1/(2 sqrt(c)) via implicit theorem
    def root_of_c(c):
        return brentq(lambda x: x * x - c, a, b)

    g = float(jax.jit(jax.grad(root_of_c))(jnp.asarray(2.0)))
    numpy.testing.assert_allclose(g, 1.0 / (2.0 * numpy.sqrt(2.0)), rtol=1e-6)


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
def test_bracket_width_sets_the_traced_halving_count():
    # A traced bracket has no width, so the halving count falls back to maxiter
    # (100); a caller's static bracket_width restores the eager count (43 for
    # [0, 2 pi] at xtol=2e-12) -- same root, 2.3x fewer f evaluations.
    from galpy.backend.optimize import n_bisect_steps

    eager = n_bisect_steps(0.0, 2.0 * numpy.pi, 2e-12, 100)
    counts = []

    def probe(a, b):
        counts.append(n_bisect_steps(a, b, 2e-12, 100))
        counts.append(n_bisect_steps(a, b, 2e-12, 100, width=2.0 * numpy.pi))
        return a

    jax.jit(probe)(jnp.asarray(0.0), jnp.asarray(2.0 * numpy.pi))
    assert eager == 43
    assert counts == [100, eager]
    # and brentq passes it through: the jitted root equals the eager one
    f = lambda x: numpy.pi - x - 0.3 * jnp.sin(x)  # Kepler-like, root in (0, 2 pi)
    a, b = jnp.asarray(0.0), jnp.asarray(2.0 * numpy.pi)
    r_eager = float(brentq(f, a, b))
    r_jit = float(
        jax.jit(lambda a, b: brentq(f, a, b, bracket_width=2.0 * numpy.pi))(a, b)
    )
    numpy.testing.assert_allclose(r_jit, r_eager, rtol=0.0, atol=4e-16)
    numpy.testing.assert_allclose(r_eager, numpy.pi, rtol=1e-14)


@pytest.mark.parametrize("stacked", [True, False])
@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_bisect_root_rows_each_as_alone(backend, stacked):
    # With rows, each row of the brackets is a bisection of its own, with its
    # own number of halvings (here three different ones): each row's root
    # bit for bit that of bisect_root on that row alone
    from galpy.backend.optimize import bisect_root, n_bisect_steps

    xp = _xp(backend)
    c = numpy.linspace(0.5, 3.0, 7)
    f = lambda x: x**3.0 - xp.asarray(c)  # (also at points stacked in front)
    a = numpy.array([0.5, 0.0, 0.7])[:, None] + 0.0 * c
    b = numpy.array([2.0, 4.0, 1.5])[:, None] + 0.0 * c
    assert len({n_bisect_steps(a[i], b[i], 1e-12, 100) for i in range(3)}) == 3
    kw = dict(xtol=1e-12, maxiter=100, stacked=stacked)
    both = bisect_root(f, xp.asarray(a), xp.asarray(b), xp, rows=True, **kw)
    for i in range(3):
        alone = bisect_root(f, xp.asarray(a[i]), xp.asarray(b[i]), xp, **kw)
        assert numpy.array_equal(_to_np(both[i]), _to_np(alone))
    numpy.testing.assert_allclose(_to_np(both), numpy.cbrt(c) + 0.0 * a, rtol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_vectorized_grad_jacobian(backend):
    # Per-element gradient of the vector root w.r.t. the vector theta: a diagonal
    # Jacobian with entries -1/sqrt(1-theta^2).
    xp = _xp(backend)
    a = xp.asarray([0.0, 0.0, 0.0])
    b = xp.asarray([numpy.pi / 2.0] * 3)
    theta0 = numpy.array([0.2, 0.5, 0.8])

    def roots(theta):
        return brentq(lambda x, t: xp.cos(x) - t, a, b, args=(theta,))

    if backend == "jax":
        J = numpy.asarray(jax.jacobian(roots)(jnp.asarray(theta0)))
        diag = numpy.diag(J)
    else:
        tt = torch.tensor(theta0, requires_grad=True)
        out = roots(tt)
        diag = numpy.empty(3)
        for i in range(3):
            gi = torch.autograd.grad(out[i], tt, retain_graph=True)[0]
            diag[i] = float(gi[i])
    numpy.testing.assert_allclose(
        diag, [_exact_dxstar_dtheta(t) for t in theta0], rtol=1e-5
    )


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_backend_root_survives_nan_derivative(backend):
    # f can be perfectly finite AT the root and still hand back a NaN df/dx:
    # xp.where evaluates both sides eagerly, so an unguarded dead branch
    # (sqrt of a negative) poisons the gradient while the value is fine.
    # The Newton polish divides by that derivative, so before nonzero_slope
    # learned to treat non-finite like zero, TORCH returned nan here -- and it
    # reached dehnendf's sampler as a nan mean sampled radius, three CI failures
    # deep from here. jax already survived this (its jvp forward mode selects
    # the live tangent, where torch's reverse mode does 0 * nan); it is
    # parametrized over both so the two backends stay pinned to one answer.
    xp = _xp(backend)
    ones = xp.ones_like(xp.asarray(1.0))

    def f(x):
        # root of x - 0.5 is 0.5, which lies in the x < 1 branch; the OTHER
        # branch is sqrt(negative) there -> value nan, derivative nan.
        return xp.where(x < 1.0, x - 0.5, xp.sqrt(x - ones))

    a, b = xp.asarray(0.0), xp.asarray(0.9)

    # the premise: df/dx really is NaN at the root, else this test proves nothing
    dfdx = _dfdx_at(backend, f, 0.5)
    assert numpy.isnan(dfdx), f"{backend}: premise broken, df/dx = {dfdx}"

    root = float(_to_np(brentq(f, a, b)))
    assert not numpy.isnan(root), f"{backend} returned nan instead of a root"
    assert abs(root - 0.5) < 8.0 * numpy.finfo(float).eps, (
        f"{backend} root {root!r} is not 0.5"
    )


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_backend_root_survives_nan_function_value(backend):
    # The one that actually bit: f(x0) itself non-finite. Bisection only ever
    # consumes SIGNS of f, so it still hands back a usable bracket root -- but
    # the Newton step then subtracts nan/d and destroys it. dehnendf's sampler
    # hits this via sqrt(2(E-Phi) - L^2/x^2) going imaginary for some draws,
    # which surfaced as a nan MEAN sampled radius in three test_diskdf tests.
    #
    # Guarding only the SLOPE (nonzero_slope) does not help here and I measured
    # that: the step has to be guarded.
    xp = _xp(backend)

    def f(x):
        # sign is correct everywhere on [0, 0.9] so bisection converges to 0.5,
        # but the value is nan in a thin band straddling the root.
        val = x - 0.5
        return xp.where(xp.abs(val) < 1e-12, xp.asarray(float("nan")), val)

    a, b = xp.asarray(0.0), xp.asarray(0.9)
    root = float(_to_np(brentq(f, a, b)))
    assert not numpy.isnan(root), f"{backend} returned nan instead of a root"
    assert abs(root - 0.5) < 1e-9, f"{backend} root {root!r} is not 0.5"


@pytest.mark.parametrize("backend", AD_BACKENDS)
@pytest.mark.parametrize("jit", [False, True])
def test_guess_newton_root_and_gradient(backend, jit):
    # guess= replaces the bisection by safeguarded Newton from the guess: the
    # same root (to round-off) -- also for a guess that is already exact and one
    # whose first step leaves the bracket -- and the same implicit gradient
    if jit and backend != "jax":
        pytest.skip("jax.jit only")
    xp = _xp(backend)
    cs = numpy.array([0.3, 2.0, 7.9])  # roots sqrt(c) on [0, 3]
    guesses = numpy.array([2.5, numpy.sqrt(2.0), 0.05])  # far, exact, bad side

    def root(c, guess):
        lo = xp.zeros_like(guess)
        return brentq(lambda x, cc: x * x - cc, lo, lo + 3.0, args=(c,), guess=guess)

    r = root(xp.asarray(cs), xp.asarray(guesses))
    if jit:
        r = jax.jit(root)(xp.asarray(cs), xp.asarray(guesses))
    numpy.testing.assert_allclose(_to_np(r), numpy.sqrt(cs), rtol=1e-14)
    # d sqrt(c)/dc = 1/(2 sqrt(c)), via the implicit-function polish
    c0 = 2.0
    g = _dfdx_at(
        backend,
        lambda c: root(c + 0.0 * xp.asarray(guesses), xp.asarray(guesses))[0],
        c0,
    )
    numpy.testing.assert_allclose(g, 1.0 / (2.0 * numpy.sqrt(c0)), rtol=1e-12)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_guess_newton_root_follows_the_input_device():
    # guess= on inputs that are not on torch's default device (CUDA parameters
    # with a CPU default device; here a "meta" default device):
    # torch.as_tensor copied the guess to the default device -> mixed-device clamp
    cs = torch.tensor([0.3, 2.0, 7.9])
    guesses = torch.tensor([2.5, numpy.sqrt(2.0), 0.05])
    lo = torch.zeros_like(guesses)
    with torch.device("meta"):
        r = brentq(lambda x, cc: x * x - cc, lo, lo + 3.0, args=(cs,), guess=guesses)
    assert r.device == guesses.device
    numpy.testing.assert_allclose(_to_np(r), numpy.sqrt(_to_np(cs)), rtol=1e-14)


# --- fixed_point: scipy's del2 iteration, implicit-function gradient ----------
from galpy.backend.optimize import fixed_point  # noqa: E402

# x = a cos(x), elementwise: dx*/da = cos(x*) / (1 + a sin(x*))
_FP_A = numpy.array([0.3, 0.9, 1.4])


def _fp(xp, a, **kw):
    return fixed_point(lambda x, a: a * xp.cos(x), 0.0 * a + 0.5, args=(a,), **kw)


def test_fixed_point_numpy_is_scipy():
    f = lambda x, a: a * numpy.cos(x)
    got = fixed_point(f, 0.0 * _FP_A + 0.5, args=(_FP_A,))
    ref = sopt.fixed_point(f, 0.0 * _FP_A + 0.5, args=(_FP_A,))
    assert got.tobytes() == ref.tobytes()


def test_fixed_point_implicit_step_numpy_gives_the_point_back():
    # with numpy p and arguments there is no derivative to carry: p itself
    from galpy.backend.optimize import fixed_point_implicit_step

    p = numpy.array([0.5, 0.7])
    assert fixed_point_implicit_step(lambda x, a: a * numpy.cos(x), p, (_FP_A,)) is p


@pytest.mark.parametrize("mode", ["eager", "jit", "vmap", "torch"])
def test_fixed_point_value_and_gradient(mode):
    if (torch if mode == "torch" else jax) is None:
        pytest.skip("backend not installed")
    ref = sopt.fixed_point(
        lambda x, a: a * numpy.cos(x), 0.0 * _FP_A + 0.5, args=(_FP_A,)
    )
    dref = numpy.cos(ref) / (1.0 + _FP_A * numpy.sin(ref))
    if mode == "torch":
        a = torch.tensor(_FP_A, requires_grad=True)
        x = _fp(txp, a)
        (g,) = torch.autograd.grad(x.sum(), a)
        # nothing needs grad -> the bare iterate, no graph
        assert not _fp(txp, torch.tensor(_FP_A)).requires_grad
    else:
        F = lambda a: _fp(jnp, a)
        if mode == "jit":  # the while_loop iteration
            F = jax.jit(F)
        x = F(jnp.asarray(_FP_A))
        if mode == "vmap":
            g = jax.vmap(jax.grad(lambda a: F(a[None])[0]))(jnp.asarray(_FP_A))
        else:
            g = jax.grad(lambda a: F(a).sum())(jnp.asarray(_FP_A))
    # the same del2 iteration as scipy: the same value to round-off
    numpy.testing.assert_allclose(_to_np(x), ref, rtol=1e-15)
    numpy.testing.assert_allclose(_to_np(g), dref, rtol=1e-12)


@pytest.mark.parametrize("backend", AD_BACKENDS)
def test_fixed_point_backend_raises_without_convergence(backend):
    with pytest.raises(RuntimeError, match="Failed to converge"):
        _fp(_xp(backend), _xp(backend).asarray(_FP_A), maxiter=1)


@pytest.mark.parametrize("backend", AD_BACKENDS)
@pytest.mark.parametrize("shape", [(), (1,)])
def test_elementwise_concrete_root_is_machine_level(backend, shape):
    # elementwise=True, a concrete single root: 512-sections (one f call each)
    # and a secant finish -- a few-ulp root in ~6 calls instead of ~43 halvings
    xp = _xp(backend)
    a = xp.reshape(xp.asarray(0.0), shape)
    b = xp.reshape(xp.asarray(numpy.pi / 2.0), shape)
    calls = []

    def f(x):
        calls.append(x.shape)
        return xp.cos(x) - 0.3

    root = brentq(f, a, b, elementwise=True)
    assert tuple(root.shape) == shape
    root = float(_to_np(root).reshape(()))
    eps = numpy.finfo(float).eps
    exact = float(numpy.arccos(0.3))
    assert abs(root - exact) < 4.0 * eps * abs(exact)
    assert abs(numpy.cos(root) - 0.3) < 4.0 * eps
    assert len(calls) <= 6, calls
    assert tuple(calls[0]) == (513,) + shape


@pytest.mark.parametrize("backend", AD_BACKENDS)
@pytest.mark.parametrize("theta0", [0.2, 0.8])
def test_elementwise_root_gradient_vs_exact(backend, theta0):
    # a differentiated parameter: the section root is then Newton-polished
    # through the backend's autodiff for the implicit-function gradient
    xp = _xp(backend)
    a, b = xp.asarray(0.0), xp.asarray(numpy.pi / 2.0)

    def root_of(theta):
        return brentq(lambda x: xp.cos(x) - theta, a, b, elementwise=True)

    if backend == "jax":
        g = float(jax.grad(root_of)(jnp.asarray(theta0)))
    else:
        tt = torch.tensor(theta0, requires_grad=True)
        root_of(tt).backward()
        g = float(tt.grad)
    numpy.testing.assert_allclose(g, _exact_dxstar_dtheta(theta0), rtol=1e-12)


def test_elementwise_root_under_jit_bisects():
    # a traced bracket keeps the rolled bisection: same root as eager
    a, b = jnp.asarray(0.0), jnp.asarray(numpy.pi / 2.0)
    f = lambda x, t: jnp.cos(x) - t
    eager = brentq(f, a, b, args=(jnp.asarray(0.3),), elementwise=True)
    jitted = jax.jit(lambda t, a, b: brentq(f, a, b, args=(t,), elementwise=True))(
        jnp.asarray(0.3), a, b
    )
    numpy.testing.assert_allclose(float(jitted), float(eager), rtol=4e-16)


def test_numpy_array_bracket_vectorises():
    # numpy ARRAY brackets (the disk-DF samplers' vectorised radial problems)
    # take the shared bisection: scipy's brentq is scalar-only
    c = numpy.array([2.0, 3.0, 5.0, 0.5])
    got = brentq(
        lambda x, c: x**2 - c, numpy.zeros(4), numpy.full(4, 3.0), args=(c,), xtol=1e-12
    )
    assert isinstance(got, numpy.ndarray) and got.shape == (4,)
    ref = numpy.array(
        [sopt.brentq(lambda x: x**2 - ci, 0.0, 3.0, xtol=1e-12) for ci in c]
    )
    assert numpy.all(numpy.abs(got - ref) < 2e-12), got - ref
    assert numpy.all(numpy.abs(got - numpy.sqrt(c)) < 2e-12)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_guess_root_under_functorch():
    # inside torch.func transforms, which forbid autograd.grad, the safeguarded
    # Newton iteration from a guess takes df/dx by torch.func.vjp: the roots
    # sqrt(c) under vmap, and their derivative 1 / (2 sqrt(c)) under grad
    def root(c):
        return brentq(
            lambda x, c: x * x - c,
            0.0 * c + 0.1,
            0.0 * c + 4.0,
            args=(c,),
            guess=0.0 * c + 1.0,
            newton_steps=24,
        )

    c = torch.tensor([2.0, 3.0, 5.0])
    numpy.testing.assert_allclose(
        _to_np(torch.func.vmap(root)(c)), numpy.sqrt([2.0, 3.0, 5.0]), rtol=1e-12
    )
    numpy.testing.assert_allclose(
        _to_np(torch.func.vmap(torch.func.grad(root))(c)),
        0.5 / numpy.sqrt([2.0, 3.0, 5.0]),
        rtol=1e-10,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_iterate_to_fixed_point_done_first(backend):
    # with done_first, done(x0) is tested before the first step: no step runs
    # when it holds (eagerly and under jax.jit), and otherwise the iteration
    # runs until done as without it
    from galpy.backend.optimize import iterate_to_fixed_point

    xp = _xp(backend)
    steps = []

    def step(x):
        steps.append(1)
        return x + 1.0

    def done(x):
        return x >= 3.0

    for x0, want, nsteps in ((5.0, 5.0, 0), (0.0, 3.0, 3)):
        steps.clear()
        got = iterate_to_fixed_point(
            step, xp.asarray(x0), 10, done=done, done_first=True
        )
        assert float(_to_np(got)) == want
        if backend != "jax":  # (eager: each step counted)
            assert len(steps) == nsteps
    if backend == "jax":
        f = jax.jit(
            lambda x: iterate_to_fixed_point(step, x, 10, done=done, done_first=True)
        )
        assert float(f(jnp.asarray(5.0))) == 5.0
        assert float(f(jnp.asarray(0.0))) == 3.0

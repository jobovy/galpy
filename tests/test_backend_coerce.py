###############################################################################
# test_backend_coerce.py: backend data-coercion helpers (galpy.backend._coerce).
#
# Focus: promote_scalars must coerce all-numpy / all-python operands onto the
# active backend when there is NO backend array to anchor on but the resolved
# namespace is non-numpy (a forced default, or an array-API call). torch's
# functions reject numpy.float64 / python floats, so a pass-through there breaks
# every promote_scalars caller (the coords transforms, OblateStaeckel wrapper)
# under a forced torch backend. The numpy path stays an object-identical
# pass-through (byte-identical).
###############################################################################
import numpy
import pytest

from galpy import backend
from galpy.backend import (
    as_backend_constant,
    as_numpy,
    is_backend_array,
    promote_scalars,
)
from galpy.backend._namespaces import default_device

# This module manages backends explicitly, so it is exempt from the global force.
pytestmark = pytest.mark.backend_managed

_NS = {"numpy": numpy}
try:
    import jax

    jax.config.update("jax_enable_x64", True)

    _NS["jax"] = jax
except ImportError:  # pragma: no cover
    pass
try:
    import torch

    _NS["torch"] = torch
except ImportError:  # pragma: no cover
    pass

AD_BACKENDS = [b for b in _NS if b != "numpy"]


def test_promote_scalars_numpy_is_object_identical_passthrough():
    # numpy backend: strict object-identical pass-through (byte-identical path).
    a = numpy.array([1.0, 2.0])
    out = promote_scalars(numpy, a, 1.0, 2, None)
    assert out == (a, 1.0, 2, None)
    assert out[0] is a  # no copy


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_promote_scalars_coerces_all_numpy_under_forced_backend(backend_name):
    # The regression: no backend array among the inputs, but xp resolves to the
    # forced non-numpy backend. Each numpy.float64 / python scalar must become a
    # backend float64 array (so torch's xp.cos/sqrt/... accept them); previously
    # this branch passed through and torch crashed downstream.
    with backend.use(backend_name, force=True) as xp:
        out = promote_scalars(xp, numpy.float64(1.5), 2.0, 3)
    for v in out:
        assert is_backend_array(v), f"{backend_name}: {v!r} not coerced to backend"
        assert "float64" in str(v.dtype)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_promote_scalars_anchored_path_still_works(backend_name):
    # When a backend array IS present, the scalars anchor on its dtype/device
    # (the pre-existing mixed-input path) -- unchanged by this fix.
    with backend.use(backend_name, force=True) as xp:
        ref = xp.asarray([1.0, 2.0])
        a, b = promote_scalars(xp, ref, 3.0)
    assert a is ref
    # the scalar anchors on the reference array's dtype (not galpy's float64)
    assert is_backend_array(b) and str(b.dtype) == str(ref.dtype)


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_promote_scalars_negative_stride_numpy_view(backend_name):
    # A reversed numpy view (negative stride) is coerced like any other array:
    # torch.asarray rejects it directly, so it is made contiguous first
    a = numpy.linspace(0.1, 1.0, 5)
    with backend.use(backend_name, force=True) as xp:
        (out,) = promote_scalars(xp, a[::-1])
    assert is_backend_array(out)
    assert numpy.array_equal(as_numpy(out), a[::-1])


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_coords_transform_all_numpy_under_forced_backend(backend_name):
    # Integration: a coords transform fed plain python/numpy scalars under a
    # forced backend (the exact failure of the migrated RotateAndTilt / Offset /
    # OblateStaeckel wrappers) now returns backend arrays matching numpy.
    from galpy.util import coords

    ref_cr = coords.cyl_to_rect(1.1, 0.4, 0.2)
    ref_rc = coords.rect_to_cyl(0.7, 0.3, 0.2)
    with backend.use(backend_name, force=True):
        got_cr = coords.cyl_to_rect(1.1, 0.4, 0.2)
        got_rc = coords.rect_to_cyl(0.7, 0.3, 0.2)
    for got, ref in ((got_cr, ref_cr), (got_rc, ref_rc)):
        for g, r in zip(got, ref):
            assert is_backend_array(g)
            numpy.testing.assert_allclose(float(g), float(r), rtol=1e-12, atol=1e-14)


# --- as_backend_constant: do not name the default device (galpy #1300) --------
# Asking asarray for an explicit device COMMITS the placement instead of letting
# the backend choose, measured in default_device's docstring at 397.6 us vs
# 134.6 us on jax CPU. coerce_coords already skips the keyword when the anchor
# IS the default device; as_backend_constant did not, so every stored constant
# (144 call sites: streamdf, streamgapdf, sphericaldf, NonInertialFrameForce,
# RotateAndTilt, ...) paid it on every evaluation.


def test_as_backend_constant_numpy_is_object_identical_passthrough():
    # numpy backend: the stored constant is returned untouched (byte-identical).
    value = numpy.array([[1.0, 2.0], [3.0, 4.0]])
    out = as_backend_constant(numpy, value, numpy.array(1.0))
    assert out is value


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_as_backend_constant_does_not_name_the_default_device(backend_name):
    # The fix: for a ref sitting on the backend's DEFAULT device, asarray must be
    # called without a device= keyword. Asserted by spying on the namespace's
    # asarray, so the test fails if the guard is removed.
    value = numpy.array([[1.0, 2.0], [3.0, 4.0]])
    seen = []
    with backend.use(backend_name, force=True) as xp:
        ref = xp.asarray(1.0)
        assert getattr(ref, "device", None) == default_device(xp), (
            f"{backend_name}: ref is not on the default device, test is vacuous"
        )
        real = xp.asarray

        def spy(*args, **kwargs):
            seen.append(kwargs.get("device", "ABSENT"))
            return real(*args, **kwargs)

        try:
            xp.asarray = spy
            as_backend_constant(xp, value, ref)
        finally:
            xp.asarray = real
    assert seen, f"{backend_name}: as_backend_constant did not call asarray"
    assert all(d in ("ABSENT", None) for d in seen), (
        f"{backend_name}: default device was named explicitly: {seen}"
    )


@pytest.mark.parametrize("backend_name", AD_BACKENDS)
def test_as_backend_constant_preserves_values_dtype_and_device(backend_name):
    # Skipping the device keyword must not move the array or perturb a bit: the
    # constant is compared EXACTLY (no tolerance) against the stored numpy value.
    value = numpy.array([[1.0, -2.5], [3.25, 4.0e-17]])
    with backend.use(backend_name, force=True) as xp:
        ref = xp.asarray(numpy.float64(1.0))
        out = as_backend_constant(xp, value, ref)
        assert is_backend_array(out)
        assert out.dtype == ref.dtype
        assert getattr(out, "device", None) == getattr(ref, "device", None)
        assert numpy.array_equal(as_numpy(out), value)


@pytest.mark.parametrize("backend_name", ["numpy", "jax", "torch"])
def test_lazy_cond_takes_one_arm(backend_name):
    # concrete predicate: only the taken arm runs (eager, and the numpy path);
    # a jax trace takes lax.cond; a torch vmap (no truth value) selects
    from galpy.backend import lazy_cond
    from galpy.backend._resolver import get_namespace

    if backend_name != "numpy":
        pytest.importorskip(backend_name)
    ran = []

    def arm(name, val):
        def f():
            ran.append(name)
            return val

        return f

    with backend.use(backend_name, force=True):
        xp = get_namespace()
        x = xp.asarray([1.0, 2.0])
        assert lazy_cond(xp, xp.any(x > 1.5), arm("t", x), arm("f", -x)) is x
        assert ran == ["t"]
        assert lazy_cond(xp, xp.any(x > 5.0), arm("t", x), arm("f", x)) is x
        assert ran == ["t", "f"]
    if backend_name == "jax":
        import jax
        import jax.numpy as jnp

        f = jax.jit(
            lambda y: lazy_cond(jnp, jnp.any(y > 1.5), lambda: 2.0 * y, lambda: -y)
        )
        numpy.testing.assert_array_equal(
            numpy.asarray(f(jnp.asarray([1.0, 2.0]))), [2.0, 4.0]
        )
        numpy.testing.assert_array_equal(
            numpy.asarray(f(jnp.asarray([1.0, 1.0]))), [-1.0, -1.0]
        )
    elif backend_name == "torch":
        import torch

        from galpy.backend._resolver import get_namespace as _gn

        y = torch.tensor([[1.0, 2.0], [1.0, 1.0]], dtype=torch.float64)
        txp = _gn(y)
        out = torch.func.vmap(
            lambda r: lazy_cond(txp, txp.any(r > 1.5), lambda: 2.0 * r, lambda: -r)
        )(y)
        numpy.testing.assert_array_equal(as_numpy(out), [[2.0, 4.0], [-1.0, -1.0]])


@pytest.mark.parametrize("backend_name", ["jax", "torch"])
def test_lazy_cond_tuple_arms_under_vmap(backend_name):
    # Arms may return tuples of arrays, and under vmap a batched predicate
    # selects elementwise, also when an arm places a host constant on the
    # data's device: inside a lax.cond branch that placement made jax's
    # batching of the cond fail (SingleDeviceSharding has no .spec)
    from galpy.backend import asarray_on_device, device_of, lazy_cond

    pytest.importorskip(backend_name)
    c = numpy.array([3.0, 5.0])
    want = ([[2.0, 4.0], [-1.0, -1.0]], [[3.0, 5.0], [0.0, 0.0]])
    if backend_name == "jax":
        import jax
        import jax.numpy as jnp

        dev = device_of(jnp.asarray(1.0))

        def f(y):
            return lazy_cond(
                jnp,
                jnp.any(y > 1.5),
                lambda: (2.0 * y, asarray_on_device(jnp, c, dev) * y[1] / 2.0),
                lambda: (-y, 0.0 * y),
            )

        ys = jnp.asarray([[1.0, 2.0], [1.0, 1.0]])
        for g in (jax.vmap(f), jax.jit(jax.vmap(f)), jax.vmap(jax.jit(f))):
            for got, ref in zip(g(ys), want):
                numpy.testing.assert_array_equal(numpy.asarray(got), ref)
        for got, ref in zip(jax.jit(f)(ys[0]), want):
            numpy.testing.assert_array_equal(numpy.asarray(got), ref[0])
    else:
        import torch

        from galpy.backend._resolver import get_namespace as _gn

        y = torch.tensor([[1.0, 2.0], [1.0, 1.0]], dtype=torch.float64)
        txp = _gn(y)
        out = torch.func.vmap(
            lambda r: lazy_cond(
                txp,
                txp.any(r > 1.5),
                lambda: (2.0 * r, asarray_on_device(txp, c, device_of(r)) * r[1] / 2.0),
                lambda: (-r, 0.0 * r),
            )
        )(y)
        for got, ref in zip(out, want):
            numpy.testing.assert_array_equal(as_numpy(got), ref)


@pytest.mark.parametrize("backend_name", ["numpy", "jax", "torch"])
def test_cotangent_cut(backend_name):
    # an identity with the same values and derivatives (forward, reverse and
    # batched); under jax its reverse pass keeps a scatter, the kernel
    # boundary that splits a value's cotangent sum; other namespaces and
    # integer arrays pass through
    from galpy.backend import cotangent_cut
    from galpy.backend._resolver import get_namespace

    if backend_name != "numpy":
        pytest.importorskip(backend_name)
    with backend.use(backend_name, force=True):
        xp = get_namespace()
        x = xp.asarray([0.1, 0.5, 1.0])
        k = xp.asarray([1, 2])
        assert cotangent_cut(xp, k) is k
        if backend_name != "jax":
            assert cotangent_cut(xp, x) is x
            return
    import jax
    import jax.numpy as jnp

    def f(y):
        z = cotangent_cut(jnp, y)
        return jnp.sum(jnp.sin(z) * z**2)

    def g(y):
        return jnp.sum(jnp.sin(y) * y**2)

    y = jnp.asarray([0.1, 0.5, 1.0])
    numpy.testing.assert_array_equal(
        numpy.asarray(jax.jit(jax.grad(f))(y)), numpy.asarray(jax.grad(g)(y))
    )
    t = jnp.asarray([1.0, -2.0, 0.5])
    numpy.testing.assert_allclose(
        numpy.asarray(jax.jvp(f, (y,), (t,))[1]),
        numpy.asarray(jax.jvp(g, (y,), (t,))[1]),
        rtol=1e-15,
    )
    ys = jnp.stack([y, 2.0 * y])
    numpy.testing.assert_allclose(
        numpy.asarray(jax.jit(jax.vmap(jax.grad(f)))(ys)),
        numpy.asarray(jax.vmap(jax.grad(g))(ys)),
        rtol=1e-15,
    )
    # (XLA would remove the gather of a single element)
    for yy in (y, y[:1]):
        hlo = jax.jit(jax.grad(f)).lower(yy).compile().as_text()
        assert "scatter(" in hlo


@pytest.mark.parametrize("backend_name", ["jax", "torch"])
def test_map_row_chunks(backend_name):
    # A row-wise function evaluated in equal chunks of at most step rows has
    # the values and derivatives of the function in one piece: eagerly (a
    # loop over the chunks) and under jax.jit (a lax.map over chunks padded
    # with copies of the first row), here for 11 rows in chunks of 4, 4, 3
    from galpy.backend import map_row_chunks
    from galpy.backend._resolver import get_namespace

    pytest.importorskip(backend_name)
    rng = numpy.random.default_rng(3)
    x, y, W = rng.normal(size=(11, 3)), rng.normal(size=11), rng.normal(size=(3, 2))
    with backend.use(backend_name, force=True):
        xp = get_namespace()
    Wb, calls = xp.asarray(W), []

    def f(x, y):
        calls.append(x.shape[0])
        return x @ Wb + y[:, None] ** 2, xp.sum(x, axis=1) * y

    def total(x, y, step):
        return sum(xp.sum(o * (1.0 + o)) for o in map_row_chunks(xp, f, (x, y), step))

    want = (x @ W + y[:, None] ** 2, x.sum(axis=1) * y)
    for step, sizes in ((4, [4, 4, 3]), (11, [11])):
        calls.clear()
        got = map_row_chunks(xp, f, (xp.asarray(x), xp.asarray(y)), step)
        assert calls == sizes
        for g, w in zip(got, want):
            numpy.testing.assert_allclose(as_numpy(g), w, rtol=1e-15, atol=1e-15)
    if backend_name == "jax":
        import jax

        grads = [
            jax.jit(jax.grad(total, argnums=(0, 1)), static_argnums=2)(
                xp.asarray(x), xp.asarray(y), step
            )
            for step in (4, 11)
        ]
        calls.clear()
        got = jax.jit(lambda x, y: map_row_chunks(xp, f, (x, y), 4))(
            xp.asarray(x), xp.asarray(y)
        )
        assert calls == [4]  # one trace of a chunk
        for g, w in zip(got, want):
            numpy.testing.assert_allclose(as_numpy(g), w, rtol=1e-15, atol=1e-15)
    else:
        import torch

        grads = []
        for step in (4, 11):
            xt, yt = (torch.tensor(v, requires_grad=True) for v in (x, y))
            total(xt, yt, step).backward()
            grads.append((xt.grad, yt.grad))
    for g4, g11 in zip(*grads):
        numpy.testing.assert_allclose(as_numpy(g4), as_numpy(g11), rtol=1e-14)


@pytest.mark.parametrize("backend_name", ["jax", "torch"])
def test_device_type(backend_name, monkeypatch):
    # numpy arrays and Python scalars have no device type; a torch tensor has
    # its device's type, a jax array its device's platform, and a jax tracer
    # that of jax's default backend
    from galpy.backend import device_type

    pytest.importorskip(backend_name)
    assert device_type(numpy.ones(3)) is None and device_type(1.0) is None
    if backend_name == "torch":
        import torch

        x = torch.ones(3)
        assert device_type(x) == x.device.type
        return None
    import jax
    import jax.numpy as jnp

    x = jnp.ones(3)
    assert device_type(x) == x.device.platform
    for kind in (jax.default_backend(), "gpu"):
        monkeypatch.setattr(jax, "default_backend", lambda kind=kind: kind)
        seen = []
        jax.jit(lambda y: seen.append(device_type(y)) or y)(x)
        assert seen == [kind]
    return None


@pytest.mark.parametrize("backend_name", ["jax", "torch"])
def test_searchsorted(backend_name, monkeypatch):
    # xp.searchsorted's indices, on either side, in a short table (on jax
    # compared with every entry at once) and a long one (on jax off the CPU,
    # here a trace staged for a GPU, through the unrolled binary search)
    from galpy.backend._namespaces import namespace_for_name, searchsorted

    if backend_name not in _NS:
        pytest.skip(f"{backend_name} not installed")
    xp = namespace_for_name(backend_name)
    short = numpy.array([0.0, 0.5, 0.5, 1.0, 2.0, 3.5])
    vals = numpy.array([-1.0, 0.0, 0.25, 0.5, 1.0, 1.7, 3.5, 4.0])
    for knots in (
        short,
        numpy.sort(numpy.concatenate([short, numpy.linspace(0.0, 3.5, 95)])),
    ):
        a, v = xp.asarray(knots), xp.asarray(vals)
        for side in ("left", "right"):
            want = numpy.searchsorted(knots, vals, side=side)
            assert numpy.array_equal(as_numpy(searchsorted(xp, a, v, side=side)), want)
            if backend_name == "jax":
                import jax

                for staged in ("cpu", "gpu"):
                    monkeypatch.setattr(jax, "default_backend", lambda s=staged: s)
                    got = jax.jit(
                        lambda y, side=side: searchsorted(xp, a, y, side=side)
                    )(v)
                    monkeypatch.undo()
                    assert numpy.array_equal(as_numpy(got), want)
    return None


# --- tracing never reads a jax tracer's .device -------------------------------
# A jax tracer has no device, and asking for one raises an AttributeError whose
# message, the trace's provenance, jax builds by walking the trace: ~0.4 s per
# call deep in a large trace (the backend construction of an inverse
# action-angle family spent 461 of its 467 s of tracing in these messages).
# There is no device to anchor on under a trace, so the helpers skip tracers.
@pytest.mark.skipif("jax" not in _NS, reason="jax not installed")
def test_tracing_never_reads_a_tracer_device(monkeypatch):
    import jax.numpy as jnp
    from jax._src import core as jax_core

    from galpy.backend import asarray_on_device
    from galpy.potential import (
        LogarithmicHaloPotential,
        NonInertialFrameForce,
        evaluateRforces,
        rl,
    )

    def read(self):
        raise RuntimeError("read the device of a jax tracer")

    lp = LogarithmicHaloPotential(normalize=1.0)
    nif = NonInertialFrameForce(Omega=0.3)
    dev = jax.devices()[0]
    monkeypatch.setattr(jax_core.Tracer, "device", property(read))
    for f in (
        lambda x: promote_scalars(jnp, x, 3.0)[1],
        lambda x: asarray_on_device(jnp, x * 1.0, dev),
        lambda x: evaluateRforces(lp + nif, x, 0.1, phi=0.3, v=[0.1, 1.0, 0.2]),
        lambda x: rl(lp, x, use_physical=False),
    ):
        jax.make_jaxpr(f)(jnp.asarray(1.1))


@pytest.mark.skipif("jax" not in _NS, reason="jax not installed")
def test_tracing_never_asks_a_staged_tracer_for_a_truth_value(monkeypatch):
    # likewise for a truth value: under jax.jit or jax.vmap a tracer has
    # none, and the error that says so walks the trace (a Staeckel family as
    # the adiabatic auxiliary spent 821 of its 1080 s of tracing in them);
    # an eager derivative's tracer keeps its concrete one
    import jax.numpy as jnp
    from jax._src import core as jax_core

    from galpy.backend._namespaces import has_concrete_truth_value

    asked = []

    def read(self):
        asked.append(type(self).__name__)
        raise RuntimeError("asked a staged jax tracer for its truth value")

    seen = []
    monkeypatch.setattr(jax_core.Tracer, "__bool__", read)
    jax.jit(lambda x: seen.append(has_concrete_truth_value(x > 0.0)) or x)(1.0)
    jax.vmap(lambda x: seen.append(has_concrete_truth_value(x > 0.0)) or x)(jnp.ones(2))
    monkeypatch.undo()
    jax.grad(lambda x: seen.append(has_concrete_truth_value(x > 0.0)) or x)(1.0)
    assert seen == [False, False, True] and asked == []


@pytest.mark.skipif("jax" not in _NS, reason="jax not installed")
def test_rl_bracket_search_is_one_loop_under_a_trace():
    # rl's bracket search is a lax loop under a jax trace: its residual is in
    # the traced program once, not once per step of its fixed schedule (2972
    # equations for a logarithmic halo, against 98), with the eager root
    import jax.numpy as jnp

    from galpy.potential import LogarithmicHaloPotential, rl

    lp = LogarithmicHaloPotential(normalize=1.0)
    f = lambda lz: rl(lp, lz, use_physical=False)  # noqa: E731
    assert len(jax.make_jaxpr(f)(jnp.asarray(1.0)).jaxpr.eqns) < 200
    numpy.testing.assert_allclose(
        float(jax.jit(f)(jnp.asarray(1.3))), rl(lp, 1.3), rtol=1e-12, atol=0.0
    )


def test_recomputed_torch():
    # backward evaluates the function again, with the default dtype of the forward
    # evaluation, instead of storing its intermediates; torch.func does not
    torch = pytest.importorskip("torch")
    from galpy.backend._torch.chunks import recomputed

    dtypes = []

    def f(x):
        dtypes.append(torch.get_default_dtype())
        return torch.sin(x) * torch.exp(x)

    x = torch.linspace(0.1, 1.0, 4, dtype=torch.float64)
    expected = (torch.cos(x) + torch.sin(x)) * torch.exp(x)
    with torch.no_grad():
        assert recomputed(f) is f
    previous, other = torch.get_default_dtype(), torch.float16
    y = x.clone().requires_grad_(True)
    try:
        torch.set_default_dtype(other)
        out = recomputed(f)(y)
    finally:
        torch.set_default_dtype(previous)
    assert dtypes == [other]
    out.sum().backward()
    assert dtypes == [other, other] and torch.get_default_dtype() == previous
    assert torch.allclose(y.grad, expected, rtol=1e-13)
    grad = torch.func.grad(lambda x: recomputed(f)(x).sum())(x)
    assert len(dtypes) == 3 and torch.allclose(grad, expected, rtol=1e-13)

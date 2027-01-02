###############################################################################
#   galpy.backend._namespaces: helpers mapping backend names to array
#   namespaces and small namespace-agnostic utilities.
###############################################################################
import functools
import sys
import types
import warnings
from functools import singledispatchmethod, wraps

import numpy

from ..util._optional_deps import (
    _ARRAY_API_COMPAT_LOADED,
    _JAX_LOADED,
    _TORCH_LOADED,
)

# galpy coerces with the torch namespace's asarray (array-api-compat) at ~330
# sites, often on a grad-tracking tensor that is already on the backend. torch
# >= 2.12 warns there that requires_grad now follows the input -- the behaviour
# galpy relies on (keep the graph). Silence exactly that message from exactly
# that wrapper.
warnings.filterwarnings(
    "ignore",
    message=r"torch\.asarray: unspecified requires_grad",
    category=UserWarning,
    module=r"array_api_compat\.torch",
)

# Canonical backend names accepted throughout galpy.backend
_NUMPY_NAMES = frozenset(("numpy", "np"))
_JAX_NAMES = frozenset(("jax", "jnp", "jax.numpy"))
_TORCH_NAMES = frozenset(("torch", "pytorch"))


_PY_SCALARS = (bool, int, float, complex)
_HOST = (bool, int, float, complex, numpy.ndarray, numpy.generic)


def _is_python_scalar(x):
    """True for plain Python scalars (and None), which carry no backend info."""
    return x is None or isinstance(x, _PY_SCALARS)


def has_concrete_truth_value(x):
    """True if a Python ``bool`` can be read from the 0-d/scalar ``x`` right now.

    False exactly when ``x`` is a traced value (jax/torch): under a trace a
    comparison is a tracer with no truth value, so `if` on it raises. That lets a
    routine keep its eager error path -- raise on an out-of-domain input, where
    the check is a real check -- and degrade to an elementwise select while
    tracing, instead of simply failing to trace.

    ``x`` must already be reduced to a scalar/0-d (e.g. via ``xp.all``): a
    multi-element numpy array has no truth value either, and would be reported
    here as non-concrete.
    """
    if jax_transformations(x) & {"jit", "vmap"}:
        # (a staged or batched jax tracer has none, and asking for it raises
        # an error whose message jax builds by walking the trace: ~0.15 s a
        # call deep in a large trace)
        return False
    try:
        bool(x)
    except Exception:
        return False
    return True


def concretely_true(cond):
    """True iff ``cond`` has a concrete truth value AND that value is True.

    The guard for a Python-level ``if`` on something that may be TRACED. Under a
    jax trace ``if cond`` raises ``TracerBoolConversionError``, so a *validation*
    check (raise on a bad parameter) has to skip itself rather than take down the
    trace, and a *special-case* branch (a closed form that degenerates at one
    exponent, say) has to fall through to the generic case. Both read as
    ``if concretely_true(...)``. On numpy, and on untraced jax/torch values, this
    is exactly ``bool(cond)``, so those paths are unchanged. Under
    ``torch.compile`` dynamo answers ``bool()`` from the example value and
    guards on it, so the branch is specialised rather than skipped -- which is
    what dynamo does with any Python-level branch and needs no special casing.
    """
    return has_concrete_truth_value(cond) and bool(cond)


def is_backend_array(x):
    """True if ``x`` is a non-numpy backend array (a jax or torch array/tensor).

    Plain Python scalars, ``None``, numpy arrays/scalars, astropy Quantities, and
    anything the backend layer does not recognise return ``False`` -- so the
    numpy/Quantity code paths stay byte-identical and only genuine backend arrays
    (including traced ones, so autodiff w.r.t. parameters works) take any
    pass-through branch keyed on this. Detection is by direct ``isinstance``
    against the public ``jax.Array`` / ``torch.Tensor`` base classes, gated on the
    optional-dependency flags so a numpy-only install never imports jax/torch.

    torch is tested first, and the jax test is skipped entirely while dynamo is
    tracing: ``jax.Array`` is an ABC, so ``isinstance`` against it runs
    ``ABCMeta.__instancecheck__``, which torch 2.14 refuses to trace (a custom
    type check may read external mutable state) and which therefore breaks any
    ``fullgraph=True`` compile in an install that merely *has* jax. Nothing under
    a torch trace can be a jax array, so the branch is dead there anyway.
    """
    if x is None or isinstance(x, _HOST):
        return False
    if _TORCH_LOADED:
        import torch

        if isinstance(x, torch.Tensor):
            return True
    if _JAX_LOADED:
        from ._tracectx import is_compiling

        if not is_compiling():
            import jax

            if isinstance(x, jax.Array):
                return True
    return False


def under_jax_trace(*xs):
    """True iff jax is imported AND one of ``xs`` is a jax tracer (jit/grad/vmap).

    The predicate that gates the eager-loop-vs-``lax.fori_loop`` choice wherever
    galpy rolls a fixed-schedule loop (bracket expansion, bisection, ...): the
    eager Python loop stays byte-identical and ~9x faster outside a trace, while
    under a jax trace the same body is rolled into a ``fori_loop`` so its ``n``
    embedded copies of the physics closure do not unroll into the user's jaxpr.

    Cheap on numpy/torch and on plain (untraced) jax arrays: if ``jax`` is not
    even imported we short-circuit to ``False`` (via ``sys.modules``, so the
    numpy/torch eager paths never import jax). This is deliberately gated on
    ``sys.modules`` rather than the ``_JAX_LOADED`` install flag so a jax-
    installed-but-unused run (pure numpy/torch) keeps the eager hot path from
    importing jax at all.
    """
    import sys

    if "jax" not in sys.modules:
        return False
    import jax

    return any(isinstance(x, jax.core.Tracer) for x in xs)


def jax_transformations(*xs):
    """The jax transformations that one of ``xs`` is traced by: a set of
    ``'forward'`` (a JVPTracer: jax.jvp, jacfwd), ``'reverse'`` (a
    LinearizeTracer: jax.grad, vjp, jacrev), ``'jit'`` (a DynamicJaxprTracer),
    and ``'vmap'`` (a BatchTracer); empty for a concrete array. Walks each
    tracer's chain (``.primal`` / ``.val``) by class name -- private API, so it
    can only ever MISS a transformation (a derivative of a jax.jit-ed function
    is not seen inside it), never invent one. Without
    ``jax_use_direct_linearize`` (older jax), reverse mode also runs on
    JVPTracers, which then count as both derivatives."""
    if not under_jax_trace(*xs):
        return set()
    import jax

    direct = getattr(jax.config, "jax_use_direct_linearize", False)
    kinds = {
        "LinearizeTracer": ("reverse",),
        "JVPTracer": ("forward",) if direct else ("forward", "reverse"),
        "DynamicJaxprTracer": ("jit",),
        "BatchTracer": ("vmap",),
    }
    found = set()
    for x in xs:
        while isinstance(x, jax.core.Tracer):
            found.update(kinds.get(type(x).__name__, ()))
            x = getattr(x, "primal", getattr(x, "val", None))
    return found


def under_trace(*xs):
    """True iff one of ``xs`` is being TRACED rather than concretely evaluated.

    The backend-agnostic generalisation of ``under_jax_trace``, for the "do I
    have a concrete value?" probes that pick an out-of-backend (scipy/numpy)
    computation when they do. A jax tracer answers by raising from ``float(x)``;
    a torch tensor under ``torch.compile`` does NOT -- dynamo turns ``float(x)``
    into a symbolic scalar, so the probe wrongly takes the concrete branch and
    drags the scipy/numpy code into the graph (where it dies on a data-dependent
    output shape). ``torch.compiler.is_compiling()`` is dynamo's own answer.
    False on numpy, and on plain (untraced) jax/torch arrays.
    """
    import sys

    if under_jax_trace(*xs):
        return True
    if "torch" not in sys.modules:
        return False
    import torch

    from ._tracectx import is_compiling

    return is_compiling() and any(isinstance(x, torch.Tensor) for x in xs)


def set_at(xp, arr, mask, values):
    """``arr`` with ``arr[mask]`` replaced by ``values``, out of place.

    The backend-agnostic scatter: jax arrays are immutable and need
    ``.at[].set()``, torch tensors are mutable but assigning into one that
    carries a graph raises, so both go out of place.

    EAGER only. A boolean mask has no concrete size under a trace, which is
    exactly why the traced path has to answer differently rather than call
    this.
    """
    if name_of_namespace(xp) == "jax":
        return arr.at[mask].set(values)
    out = arr.clone() if hasattr(arr, "clone") else arr.copy()
    if is_backend_array(values) and values.dtype != out.dtype:
        values = values.to(out.dtype)  # numpy casts to the destination (torch)
    out[mask] = values
    return out


def bucket_size(n, minimum=16):
    """Smallest ``4**k >= n``, at least ``minimum`` (a power of 4); 0 stays 0.

    Pads a varying array length to one of ~log4(n) sizes: eager jax compiles
    every op per new shape, so a length that changes call to call (or round to
    round) otherwise recompiles everything each time."""
    if n <= 0:
        return 0
    return max(minimum, 1 << 2 * ((n - 1).bit_length() + 1 >> 1))


def pad_edge(xp, m, *xs):
    """The 1D arrays ``xs`` padded to length ``m`` with copies of their last
    element (``numpy.pad(a, (0, m - len(a)), mode="edge")``, also for backend
    arrays): with ``bucket_size``, lengths that vary call to call share the
    shapes that eager jax compiles every op for."""
    out = []
    for a in xs:
        k = m - a.shape[0]
        if k == 0:
            out.append(a)
        elif is_backend_array(a):
            out.append(xp.concat([a, xp.broadcast_to(a[-1:], (k,))]))
        else:
            out.append(numpy.pad(numpy.asarray(a), (0, k), mode="edge"))
    return tuple(out)


def cummax(xp, x):
    """Running maximum of the 1D ``x`` (``numpy.maximum.accumulate``), traceable."""
    name = name_of_namespace(xp)
    if name == "jax":
        import jax

        return jax.lax.cummax(x)
    if name == "torch":
        return xp.cummax(x, 0).values
    return numpy.maximum.accumulate(x)


def requires_backend_grad(*xs):
    """True iff one of ``xs`` is a torch tensor carrying an autograd graph or a
    forward-mode tangent.

    Companion to ``under_trace``, deliberately separate from it: ``under_trace``
    means "no concrete value", this means "carries a graph". Call sites that
    escape to scipy/numpy need BOTH -- a tracer cannot be evaluated there at
    all, and a grad-tracking tensor silently DETACHES, which is worse because
    the value stays right while the gradient goes wrong.

    torch-only by construction, and no jax counterpart is needed: jax has no
    ``requires_grad`` flag because differentiability there IS tracing, so
    ``jax.grad`` hands you a tracer that ``under_trace`` already catches. Eager
    torch autograd is the one differentiating mode with no trace behind it.

    Plain ``getattr`` first, so this costs next to nothing and needs no torch
    import: numpy and jax arrays simply do not carry the attribute.
    """
    return any(getattr(x, "requires_grad", False) for x in xs) or (
        _in_torch_transform() and any(_has_torch_tangent(x) for x in xs)
    )


class compilable_singledispatchmethod(singledispatchmethod):
    """``functools.singledispatchmethod`` that ``torch.compile`` can call into.

    torch 2.14 mis-resumes singledispatch's dispatch after a graph break in the
    dispatched method and recurses forever (every compiled ``Orbit.integrate``:
    its body always graph-breaks). The dispatch frame runs eagerly instead
    (``torch.compiler.disable(recursive=False)``, torch imported only if it is
    already imported); the dispatched method is still compiled, as its own frame.
    """

    def __init__(self, func):
        super().__init__(func)
        dispatch = self.dispatcher.dispatch

        def _call(obj, *args, **kwargs):
            if not args:
                raise TypeError(
                    f"{func.__name__} requires at least 1 positional argument"
                )
            return dispatch(args[0].__class__).__get__(obj, type(obj))(*args, **kwargs)

        disabled = []

        @wraps(func)
        def method(obj, *args, **kwargs):
            import sys

            if "torch" not in sys.modules:
                return _call(obj, *args, **kwargs)
            if not disabled:
                import torch

                disabled.append(torch.compiler.disable(_call, recursive=False))
            return disabled[0](obj, *args, **kwargs)

        method.register = self.register
        self._method = method

    def __get__(self, obj, cls=None):
        return self._method if obj is None else self._method.__get__(obj, cls)


def untraceable_setup(method):
    """Mark a lazy SETUP/table builder -- or a backend computation that
    ``torch.compile`` cannot trace and gains nothing from compiling (the
    Staeckel inverse's evaluation, whose numpy-built tables and graph breaks
    inside its root finders' autograd leave dynamo tensors it cannot resume
    with) -- so a tracer never traces it.

    The table-backed potentials build their constant backend tables lazily and
    memoize them on the instance, so numpy-only users never pay for the build.
    That build is pure numpy/scipy (FITPACK splines, PPoly basis changes,
    ``scipy.special.comb``, ...) and is not traceable: when the very FIRST call
    happens to be inside a ``torch.compile`` region, dynamo tries to trace the
    scipy code and dies (``scipy.special.comb`` -> "'numpy.float64' object does
    not support item assignment"). It is also pointless to trace -- the result
    is a dict of constants, identical on every call.

    ``torch.compiler.disable`` tells dynamo to run the builder eagerly (as an
    opaque call) and feed its constants back into the graph. torch is imported
    only if it is ALREADY imported, so numpy-only runs never touch it, and the
    disabled view is built once and reused. jax needs nothing here: a lazy build
    under ``jax.jit`` sees concrete (untraced) values because the tables depend
    on nothing traced.
    """
    disabled = []

    @wraps(method)
    def wrapper(*args, **kwargs):
        import sys

        if "torch" not in sys.modules:
            return method(*args, **kwargs)
        if not disabled:
            import torch

            disabled.append(torch.compiler.disable(method))
        return disabled[0](*args, **kwargs)

    return wrapper


_EAGER_MEMOS = None


def _value_key(a):
    v = numpy.asarray(as_numpy(a))
    return (type(a).__module__, str(v.dtype), str(device_of(a)), v.shape, v.tobytes())


# stored types that are neither a parameter array nor a container to recurse into
_NOT_A_PARAMETER = frozenset(
    (type(None), bool, int, float, str, numpy.ndarray, numpy.float64, numpy.bool_)
)


def _captured(fn):
    """What a function closes over or defaults to (a bound method: its object;
    a partial: its function and arguments), else None: a parameter of a
    potential can be hidden in a function it was given (a center= function of
    time closing over a fit's parameters)"""
    if isinstance(fn, types.FunctionType):
        out = []
        for c in fn.__closure__ or ():
            try:
                out.append(c.cell_contents)
            except ValueError:  # pragma: no cover - a not yet assigned cell
                pass
        out.extend(fn.__defaults__ or ())
        out.extend((fn.__kwdefaults__ or {}).values())
        return out
    if isinstance(fn, types.MethodType):
        return [fn.__func__, fn.__self__]
    if isinstance(fn, functools.partial):
        return [fn.func, *fn.args, *fn.keywords.values()]
    return None


def param_grad_array(obj, any_backend=False, _depth=0, _seen=None):
    """A gradient-carrying parameter array of ``obj``, else None.

    Scans the attributes of ``obj`` (a galpy object, or a list/tuple/dict of
    them), recursing into the galpy objects it holds -- a wrapper's potential, a
    df's potential, an actionAngle's -- as ``_jit._object_key`` does, and into
    what the functions it holds capture (a ``center=`` function of time closing
    over a fit's parameters). A parameter "carries a gradient" when it is
    traced (jax tracer, torch under compile), a grad-tracking torch tensor, or one
    with a forward-mode tangent: a merely-forced backend array does not count, so plain numpy objects keep
    their path. ``any_backend=True`` counts any backend array, for callers that
    must match the parameters' FRAMEWORK rather than detect a gradient -- but
    not inside caches (dicts, galpy.backend objects), where only a gradient
    counts. Each object and function is scanned once (a function that closes
    over the object holding it is common). Structural, never a force probe:
    evaluating a force perturbs potentials that cache their last evaluation
    (it changed streamgapdf's sampled values).
    """
    if _seen is None:
        _seen = set()
    if isinstance(obj, (list, tuple)):
        vals = obj
    elif isinstance(obj, dict):
        vals = obj.values()
    else:
        # a cache (by name: _backend_force_cache, ...) is not a parameter: an
        # evaluation's backend arrays must not turn the object into a backend one
        vals = [
            v
            for k, v in getattr(obj, "__dict__", {}).items()
            # (_eval_R, ...: the points an actionAngle instance last evaluated)
            if not (any_backend and "cache" in k) and not k.startswith("_eval_")
        ]
    for v in vals:
        tv = type(v)
        if tv in _NOT_A_PARAMETER:  # cheap skips
            continue
        if isinstance(v, (list, tuple, dict)) or (
            tv.__module__.startswith("galpy.") and hasattr(v, "__dict__")
        ):
            # dicts and galpy.backend objects (splines, ...) hold caches: a
            # forced backend's copy of a table is not a parameter there
            sub_any = any_backend and not (
                isinstance(v, dict) or tv.__module__.startswith("galpy.backend")
            )
            # a df -> its composite -> list -> potential -> wrapped
            if _depth < 5 and (id(v), sub_any) not in _seen:
                _seen.add((id(v), sub_any))
                sub = param_grad_array(v, sub_any, _depth + 1, _seen)
                if sub is not None:
                    return sub
            continue
        if not hasattr(v, "dtype"):  # not an array (splines, callables, ...)
            # ... but what a function captures can be a parameter
            captured = _captured(v)
            if captured and _depth < 5 and (id(v), any_backend) not in _seen:
                _seen.add((id(v), any_backend))
                sub = param_grad_array(captured, any_backend, _depth + 1, _seen)
                if sub is not None:
                    return sub
            continue
        if (
            (any_backend and is_backend_array(v))
            or under_trace(v)
            or requires_backend_grad(v)
            or _has_torch_tangent(v)
        ):
            return v
    return None


def param_grad_namespace(obj, any_backend=False):
    """The namespace of :func:`param_grad_array` (the parameter's own, not a
    forced one), else None."""
    arr = param_grad_array(obj, any_backend=any_backend)
    return None if arr is None else namespace_from_arrays((arr,))


def _leaves(out):
    if isinstance(out, (tuple, list)):
        return [leaf for o in out for leaf in _leaves(o)]
    return [out]


def eager_memo_applies(owner, *args):
    """Whether :func:`eager_value_memo` would reuse results for these arguments:
    eager, concrete, nothing differentiated (an argument or a parameter of
    ``owner``) -- a cached graph-free result would silently drop the gradient --
    and outside torch.func transforms (a tensor batched by vmap has no values)."""
    import sys

    from ._tracectx import is_compiling

    if "torch" in sys.modules:
        from ._torch.optimize import _in_functorch

        if _in_functorch():
            return False
    return not (
        is_compiling()
        or under_trace(*args)
        or requires_backend_grad(*args)
        or param_grad_array(owner) is not None
        or _in_torch_transform()
    )


def _in_torch_transform():
    """Whether inside a torch.func transform or forward-mode differentiation, where
    a tensor can hold a tangent or a batch without showing it"""
    import sys

    if "torch" not in sys.modules:
        return False
    from torch.autograd import forward_ad

    from ._torch.optimize import _in_functorch

    return _in_functorch() or forward_ad._current_level >= 0


def _has_torch_tangent(x):
    """Whether x is a torch tensor with a forward-mode tangent, or wrapped by a
    torch.func transform"""
    if not _in_torch_transform():
        return False
    import torch
    from torch.autograd import forward_ad

    return isinstance(x, torch.Tensor) and (
        torch._C._functorch.is_functorch_wrapped_tensor(x)
        or (
            forward_ad._current_level >= 0
            and forward_ad.unpack_dual(x).tangent is not None
        )
    )


def eager_value_memo(owner, slot, args, compute):
    """``compute()``, reused while the backend arrays ``args`` keep their VALUES.

    The eager-backend twin of the per-instance numpy md5 caches (several public
    methods evaluated at one point sharing one quadrature), keyed on the
    coordinate values and on ``owner``'s parameters (as a jit static key is, so
    a re-normalized potential recomputes). Never under a trace (no values; no
    state), and a result carrying a graph or a tracer is not kept (reusing it
    could re-run a freed backward or leak the tracer; a differentiated
    parameter skips the memo up front). Held off-instance
    (weakly), so it is neither pickled nor part of a jit static key.
    """
    global _EAGER_MEMOS
    from ._jit import _object_key

    if not eager_memo_applies(owner, *args):
        return compute()

    if _EAGER_MEMOS is None:
        import weakref

        _EAGER_MEMOS = weakref.WeakKeyDictionary()
    key = (_object_key(owner), tuple(_value_key(a) for a in args))
    memos = _EAGER_MEMOS.setdefault(owner, {})
    hit = memos.get(slot)
    if hit is not None and hit[0] == key:
        return hit[1]
    out = compute()
    leaves = _leaves(out)
    if not (requires_backend_grad(*leaves) or under_trace(*leaves)):
        memos[slot] = (key, out)
    return out


def host_copy(obj, _depth=0):
    """A copy of a galpy object (a potential, a list of them, a wrapper) with
    every backend-array attribute replaced by its concrete host value: the
    object then computes on numpy (and in C), for host-side work that needs no
    derivative, e.g. an optimizer's iterations. Sub-objects are copied too."""
    import copy

    if is_backend_array(obj):
        return as_numpy(stop_gradient(obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(host_copy(o, _depth) for o in obj)
    if not (type(obj).__module__.startswith("galpy.") and hasattr(obj, "__dict__")):
        return obj
    out = copy.copy(obj)
    for name, attr in list(vars(obj).items()):
        if _depth < 8 and (
            is_backend_array(attr)
            or isinstance(attr, (list, tuple))
            or (
                type(attr).__module__.startswith("galpy.") and hasattr(attr, "__dict__")
            )
        ):
            setattr(out, name, host_copy(attr, _depth + 1))
    return out


def with_derivative_of(value, x):
    """``value``, but with the derivatives of ``x``, an equal quantity whose
    derivatives are regular where those of ``value`` are not"""
    return stop_gradient(value) + (x - stop_gradient(x))


def stop_gradient(x):
    """Backend stop-gradient: identity (numpy), ``jax.lax.stop_gradient`` / ``.detach``.

    torch first, and no jax ``isinstance`` under a dynamo trace -- see
    ``is_backend_array`` for why that ordering is load-bearing.
    """
    import sys

    if "torch" in sys.modules:
        import torch

        if isinstance(x, torch.Tensor):
            return x.detach()
    if "jax" in sys.modules:
        from ._tracectx import is_compiling

        if not is_compiling():
            import jax

            if isinstance(x, jax.Array):
                return jax.lax.stop_gradient(x)
    return x


def as_numpy_constant(x):
    """``as_numpy`` for a value used ONLY as a numerical constant.

    For a calibration, bracket or integration limit whose gradient is
    deliberately not carried. Under eager ``jax.grad`` the primal is concrete
    but ``as_numpy`` refuses a tracer -- a guard worth keeping everywhere else,
    since it catches silently dropped gradients -- so detach first. Still
    raises under ``jit``, where no value exists. A concrete jax array has no
    gradient to stop, and inside a ``jit`` (e.g. a DF built there from plain
    parameters) ``stop_gradient`` would stage it into a tracer.
    """
    if hasattr(x, "detach") or under_jax_trace(x):
        x = stop_gradient(x)
    return as_numpy(x)


def as_numpy(x):
    """Pull a backend array back to numpy (a consumption/sampling boundary)."""
    if not is_backend_array(x):
        return x
    if hasattr(x, "detach"):  # torch (possibly CUDA)
        import torch

        F = torch._C._functorch
        if not F.is_functorch_wrapped_tensor(x):
            return x.detach().cpu().numpy()
        # (a torch.func grad/jvp wrapper holds no storage: the values it wraps,
        # read with functorch's dispatch off, which would wrap them again; a
        # vmap-batched tensor stays, holding many values, and raises)
        while F.is_functorch_wrapped_tensor(x) and not F.is_batchedtensor(x):
            x = F.get_unwrapped(x)
        with torch._C._DisableFuncTorch():
            return x.detach().cpu().numpy()
    return numpy.asarray(x)


def to_host(x):
    """A torch tensor moved to the CPU, for an implicit numpy conversion: numpy
    cannot read a CUDA tensor. Unlike ``as_numpy`` this keeps autograd, so numpy
    still refuses a tensor that requires grad, exactly as on the CPU. A (nested)
    list/tuple is mapped element-wise, for ``numpy.array([...])`` packing."""
    if _TORCH_LOADED:
        import torch

        if isinstance(x, torch.Tensor):
            return x.cpu()
        if type(x) in (list, tuple):
            return type(x)(to_host(e) for e in x)
    return x


def on_host(f):
    """``f`` with its result passed through ``to_host``: for a callable handed
    to scipy/numpy, which reads what it returns."""
    return lambda *args, **kwargs: to_host(f(*args, **kwargs))


def exit_cast(value, *inputs):
    """Cast a public physical/consumption output back to numpy unless a caller
    input is a backend array (autodiff keeps backend arrays). Under a forced
    backend a scalar/numpy call still computes on the backend, but astropy
    can't hold a backend-array Quantity, so consumption outputs stay numpy."""
    if any(is_backend_array(a) for a in inputs):
        return value
    return as_numpy(value)


def resolve_namespace(*args):
    """Namespace from the backend-array args, else the context/forced default
    (list/None/scalar inputs stay resolver-safe). A follow-the-data variant of
    ``get_namespace`` for leaves consumed by both numpy and backend callers."""
    from ._resolver import get_namespace

    return get_namespace(*(a for a in args if is_backend_array(a)))


def prefer_backend_namespace(*args):
    """Namespace of the backend args, falling back to probing ALL of them.

    For entry points whose inputs may legitimately MIX backend arrays with
    numpy/python ones -- e.g. backend coordinates with a numpy ``Xsun``.
    Probing the mix raises "Multiple namespaces"; the numpy values are weak and
    get coerced across, so the backend ones decide.

    Distinct from :func:`resolve_namespace`, which falls back to the
    context/forced namespace: that is right for a leaf shared by numpy and
    backend callers, but wrong here, because it would reroute an all-numpy call
    onto a forced backend rather than following the arguments it was given.
    """
    from ._resolver import get_namespace

    on_backend = [a for a in args if is_backend_array(a)]
    return get_namespace(*(on_backend or args))


def _is_floating_dtype(dtype):
    """True for real floating-point dtypes of any backend.

    numpy and jax expose numpy dtypes (checked via ``numpy.issubdtype``);
    torch dtypes expose an ``is_floating_point`` attribute (which for torch is
    False for complex dtypes, matching ``numpy.floating``).
    """
    # no getattr on a numpy dtype: torch >= 2.14's dynamo raises on its missing
    # attribute instead of returning the default
    is_fp = (
        None
        if isinstance(dtype, numpy.dtype)
        else getattr(dtype, "is_floating_point", None)
    )
    if is_fp is not None:  # torch.dtype
        return bool(is_fp)
    try:
        return numpy.issubdtype(dtype, numpy.floating)
    except TypeError:  # pragma: no cover - defensive: not a dtype-like
        return False


def match_input_dtype(out, *coords):
    """Cast ``out`` to the common (result) dtype of the coordinate inputs.

    Potentials whose interiors deliberately work in float64 (expansion-
    coefficient tables, Ogata quadrature nodes/weights, spline coefficients --
    SCF, DoubleExponentialDisk, interpSpherical, MultipoleExpansion) call this
    at compute-method exit so that float32 coordinates give a float32 result
    computed at float64 quality (the tables are *not* anchored to the input
    dtype). The function is a strict no-op -- returning the ``out`` object
    itself -- when no coordinate carries a floating dtype (plain Python
    scalars), when ``out`` has no real floating dtype, or when the dtypes
    already match; in particular the float64 numpy path returns its result
    object unchanged (bit-identical). Mixed floating input dtypes resolve via
    the namespace's ``result_type``. When a cast is needed it uses the
    namespace's ``astype`` (differentiable under jax/torch, so autodiff flows
    through it).
    """
    out_dtype = getattr(out, "dtype", None)
    if (out_dtype is None and not isinstance(out, float)) or (
        out_dtype is not None and not _is_floating_dtype(out_dtype)
    ):
        return out
    dtypes = [
        dtype
        for dtype in (getattr(coord, "dtype", None) for coord in coords)
        if dtype is not None and _is_floating_dtype(dtype)
    ]
    if not dtypes:
        return out
    if out_dtype is None:
        # Plain Python float output (float64 by construction; e.g. the scalar
        # _dens path of MultipoleExpansion): cast only when the coordinates
        # all carry a NARROWER floating dtype, so that float64 and plain-
        # scalar inputs keep the plain-float return type bit-identically
        target = dtypes[0] if all(d == dtypes[0] for d in dtypes) else None
        if target is not None and target != numpy.float64:
            return numpy.asarray(out, dtype=target)[()]
        return out
    xp = namespace_from_arrays((out,))
    # Normalise every coord dtype to ``out``'s namespace: an unmigrated potential
    # (or the Python integrator) can hand mixed numpy+backend coords, so ``dtypes``
    # carries a numpy dtype object alongside a torch dtype -- torch's ``result_type``
    # (and ``astype``) reject a numpy dtype. ``_backend_dtype`` is a strict
    # pass-through when ``xp is numpy`` (numpy path byte-identical) and maps a numpy
    # dtype to the backend's same-named dtype otherwise.
    dtypes = [_backend_dtype(xp, dtype) for dtype in dtypes]
    if all(dtype == dtypes[0] for dtype in dtypes):
        target = dtypes[0]
    else:
        target = xp.result_type(*dtypes)
    if target == out_dtype:
        return out
    if isinstance(out, (numpy.ndarray, numpy.generic)):
        # plain numpy: ndarray.astype works on every supported numpy version
        return out.astype(target)
    return xp.astype(out, target)


def device_of(*coords):
    """Return the device of the first backend (jax/torch) array in ``coords``.

    The table-backed potentials anchor their stored numpy constant tables
    (expansion coefficients, quadrature nodes/weights, spline coefficients) on
    the device of the coordinate inputs through this helper: a plain
    ``xp.asarray(table)`` materializes on the CPU, and torch raises a
    mixed-device error when CUDA coordinates meet a CPU table. Plain Python
    scalars, numpy arrays, and traced values (jax tracers expose no concrete
    ``device``) yield None, which makes ``asarray_on_device`` omit the
    ``device`` keyword entirely -- so the numpy path keeps issuing the exact
    same ``asarray`` call as before (byte-identical, and safe on numpy
    versions without an ``asarray`` device keyword), and device placement
    under jit tracing is left to the tracer.
    """
    for coord in coords:
        if is_backend_array(coord):
            # a jax tracer (jit, grad, vmap) has no device, and asking raises
            # an AttributeError whose message, the trace's provenance, costs
            # ~20 ms per call in a deep trace
            if under_jax_trace(coord):
                continue
            device = getattr(coord, "device", None)
            if device is not None:
                return device
    return None


def device_type(x):
    """The type of the device of the backend array ``x``: "cpu", "cuda" or
    "mps" (torch), "gpu" or "tpu" (jax), ...; a jax tracer carries no device,
    so jax's default backend, where a staged call runs, stands in for it;
    None for numpy arrays and Python scalars"""
    if _TORCH_LOADED:
        import torch

        if isinstance(x, torch.Tensor):
            return x.device.type
    if under_jax_trace(x):
        import jax

        return jax.default_backend()
    device = device_of(x)
    return None if device is None else device.platform


_COMPARE_ALL_MAX = 64


def searchsorted(xp, a, v, side="left"):
    """``xp.searchsorted(a, v, side=side)``; on jax, a table of at most
    _COMPARE_ALL_MAX entries is compared with every point at once
    (``method="compare_all"``: no loop, which a compiled program pays for in
    kernels), a longer one off the CPU with the binary search unrolled
    (``method="scan_unrolled"``): jax's default scan is a loop, of which a
    GPU pays every step (26x slower for 1000 points in a table of 4000; the
    unrolled search is 8x slower on the CPU)"""
    if name_of_namespace(xp) == "jax":
        if a.shape[0] <= _COMPARE_ALL_MAX:
            return xp.searchsorted(a, v, side=side, method="compare_all")
        if device_type(v) != "cpu":
            return xp.searchsorted(a, v, side=side, method="scan_unrolled")
    return xp.searchsorted(a, v, side=side)


def sign(xp, x):
    """``xp.sign(x)``; on torch, with NaN kept by ``torch.where`` rather than
    array-api-compat's boolean-mask assignment, which ``torch.func.vmap``
    cannot batch"""
    if name_of_namespace(xp) == "torch":
        import torch

        if torch.is_tensor(x) and x.is_floating_point():
            return torch.where(torch.isnan(x), x, torch.sign(x))
    return xp.sign(x)


class _ModuleRef(str):
    """A pickled array namespace (module), by its import name"""


class _JaxDeviceRef(tuple):
    """A pickled jax device, by its (platform, id)"""


def _to_picklable(v):
    import types

    if isinstance(v, types.ModuleType):
        return _ModuleRef(v.__name__)
    if "jax" in sys.modules:
        import jax

        if isinstance(v, jax.Device):
            return _JaxDeviceRef((v.platform, v.id))
    return v


def _from_picklable(v):
    if isinstance(v, _ModuleRef):
        import importlib

        return importlib.import_module(str(v))
    if isinstance(v, _JaxDeviceRef):
        import jax

        return next(d for d in jax.devices(v[0]) if d.id == v[1])
    return v


def picklable_state(obj, drop=()):
    """obj.__dict__ for pickling (an object's __getstate__): without the
    attributes named in drop (rebuildable caches), and with array namespaces
    (modules), which pickle cannot store, and jax devices by reference, also
    one level into dict values (restore_state restores them)"""
    return {
        k: (
            {kk: _to_picklable(vv) for kk, vv in v.items()}
            if isinstance(v, dict)
            else _to_picklable(v)
        )
        for k, v in obj.__dict__.items()
        if k not in drop
    }


def restore_state(obj, state, empty=()):
    """obj.__dict__ from picklable_state's state (an object's __setstate__),
    with the attributes named in empty set to empty dicts"""
    obj.__dict__.update(
        {
            k: (
                {kk: _from_picklable(vv) for kk, vv in v.items()}
                if isinstance(v, dict)
                else _from_picklable(v)
            )
            for k, v in state.items()
        }
    )
    obj.__dict__.update({k: {} for k in empty})
    return None


_DEFAULT_DEVICE = {}


def default_device(xp):
    """Device ``xp`` places a new array on when none is requested.

    Asking an explicit device of ``asarray`` is not free -- it commits the array
    rather than letting the backend place it, measured at 397.6 us/call against
    134.6 us/call for ``device=None`` on jax CPU. The coordinate boundary is
    crossed in a tight loop during an orbit integration, so paying that on every
    coercion turned a 1.7 s dxdv test into a 300 s timeout (galpy #1300). Callers
    compare against this to skip the device keyword when it cannot change
    placement anyway. Cached because asking costs an allocation.
    """
    key = getattr(xp, "__name__", None) or repr(xp)
    if key not in _DEFAULT_DEVICE:
        try:
            if "jax" in key:
                import jax

                # Also when the first call is under a trace, where the array
                # would be a tracer, without a device, and None be cached
                with jax.ensure_compile_time_eval():
                    _DEFAULT_DEVICE[key] = xp.asarray(0.0).device
            else:
                _DEFAULT_DEVICE[key] = getattr(xp.asarray(0.0), "device", None)
        except Exception:  # pragma: no cover - namespace without asarray/device
            _DEFAULT_DEVICE[key] = None
    return _DEFAULT_DEVICE[key]


def _backend_dtype(xp, dtype):
    """Map a numpy dtype to the active backend's dtype.

    Some callers hand ``asarray_on_device`` a *numpy* dtype taken off a
    coordinate (``dtype=getattr(R, "dtype", None)``); ``torch.asarray`` rejects
    a numpy dtype (``torch.asarray(x, dtype=numpy.float64)`` raises), so it is
    translated to ``xp``'s own same-named dtype (``torch.float64``). The numpy
    path is a strict pass-through (``xp is numpy`` -> dtype unchanged), as is
    ``None``; jax accepts numpy dtypes natively, so only a numpy dtype handed to
    a backend that does not expose it as-is gets translated (``getattr`` falls
    back to the original dtype when the backend has no same-named attribute).

    A backend dtype (``torch.float64``) is recognised structurally rather than
    by letting ``numpy`` raise on it: ``torch.compile`` turns that ``TypeError``
    into an ``InternalTorchDynamoError`` instead of letting the ``except`` below
    catch it, which would make every traced call through here fail.
    """
    if dtype is None or xp is numpy:
        return dtype
    if not isinstance(dtype, (numpy.dtype, str, type)):
        return dtype  # a backend dtype already: nothing to map
    try:
        name = numpy.dtype(dtype).name
    except TypeError:  # not a dtype numpy understands: leave it
        return dtype
    return getattr(xp, name, dtype)


def effective_device(xp, device):
    """``device``, or None when it is the backend's DEFAULT device.

    Naming the default device COMMITS the placement instead of letting the
    backend choose, which costs ~3x (see default_device). Every caller that
    hands a device to ``asarray`` wants this, so the policy lives here once:
    when it was open-coded per call site, ``as_backend_constant`` was simply
    missed and paid the cost on all 144 of its call sites (galpy #1300 was the
    same bug in ``coerce_coords``).
    """
    if device is not None and device == default_device(xp):
        return None
    return device


def promote_common_dtype(xp, *arrays, device=None):
    """``arrays`` on ``device``, all cast to their common ``result_type`` dtype.

    galpy holds float64 constants -- rotation matrices, expansion-coefficient
    tables, quadrature nodes -- and combines them with user coordinates. numpy
    promotes that mismatch silently, but torch REFUSES to matmul float64
    against float32, so at torch's DEFAULT dtype the combination raises
    "expected m1 and m2 to have the same dtype" and an all-float64 test suite
    never sees it. Promoting via ``result_type`` reproduces numpy's own rule,
    so float32 input still returns the float64 result the numpy path gives
    rather than quietly losing precision; contrast ``match_input_dtype``,
    which is the EXIT cast for interiors that deliberately work in float64.
    The cast goes through the namespace's ``astype``, so autodiff flows.
    """
    arrays = tuple(asarray_on_device(xp, a, device) for a in arrays)
    dt = xp.result_type(*arrays)
    return tuple(xp.astype(a, dt) for a in arrays)


def like(ref, *arrays):
    """Bring numpy constants onto ``ref``'s namespace and device.

    Mixed arithmetic between a numpy ARRAY and a backend array is owned by
    numpy whichever side it appears on, and numpy resolves it by calling
    ``.numpy()`` on the operand -- which raises outright for a grad-tracking
    torch Tensor, and severs the graph where it does not. Coefficient
    quadratures build their (n, l, m) prefactors with ``numpy.arange``, so they
    hit this on every backend multiply; passing those prefactors through here
    first keeps the expression's operand ORDER and GROUPING untouched, which
    matters because floating-point multiplication is commutative but not
    associative.

    A no-op returning the inputs unchanged when ``ref`` is a numpy array, so
    the numpy path stays byte-identical. Returns a single value for a single
    argument, else a tuple.
    """
    if not is_backend_array(ref):
        return arrays[0] if len(arrays) == 1 else arrays
    # ref's OWN namespace: get_namespace would let a forced numpy context win
    xp = namespace_from_arrays((ref,))
    dev = device_of(ref)
    out = tuple(asarray_on_device(xp, a, dev) for a in arrays)
    return out[0] if len(out) == 1 else out


def co_like(*arrays):
    """``like`` toward whichever argument is a backend array: the numpy ones
    join its namespace and device (a numpy LEFT operand would otherwise own the
    product). A no-op returning the inputs unchanged when all are numpy."""
    for a in arrays:
        if is_backend_array(a):
            return like(a, *arrays)
    return arrays


class float64_default:
    """Scope in which torch's DEFAULT dtype is float64 (galpy's interior
    precision), restored on exit; nesting-safe, a no-op if torch is not imported,
    already float64, or under torch.compile (set_default_dtype would break the
    graph). galpy creates arrays without an explicit dtype in many places
    (asarray(0.0), zeros(n), linspace, bool * 1.0); at the USER default float32
    those would silently compute in float32. Tensors the user made keep their
    own dtype. Global state: not isolated between concurrent torch threads."""

    __slots__ = ("_prev",)

    def __enter__(self):
        self._prev = None
        torch = sys.modules.get("torch")
        if torch is None:
            return self
        prev = torch.get_default_dtype()
        if prev is not torch.float64:
            from ._tracectx import is_compiling

            if not is_compiling():
                torch.set_default_dtype(torch.float64)
                self._prev = prev
        return self

    def __exit__(self, *exc):
        if self._prev is not None:
            sys.modules["torch"].set_default_dtype(self._prev)
        return False


_TORCH_TYPES = ()
_PLAIN_TYPES = frozenset(
    (float, int, bool, str, type(None), list, tuple, dict, numpy.ndarray, numpy.float64)
)


def _torch_types(torch):
    global _TORCH_TYPES
    from .random import _TorchKey

    _TORCH_TYPES = (torch.Tensor, _TorchKey)
    return _TORCH_TYPES


def float64_default_if_torch_args(fn):
    """Wrap a public galpy method so a call with torch in play -- a tensor or a
    torch sampling key (galpy.backend.random) argument, an Orbit holding a
    tensor IC (``self._ic_backend``), or an object whose class defines a true
    ``_torch_params_in_play(self)`` -- runs in a ``float64_default`` scope.
    On every public call, so kept to a few hundred ns: no generators, no
    exception-raising getattr, kwargs only scanned when present."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        # not a closure over sys.modules: under torch.compile on py3.14 that made
        # dynamo trip typing's _UnionGenericAlias DeprecationWarning
        torch = sys.modules.get("torch")
        if torch is None:
            return fn(*args, **kwargs)
        T = _TORCH_TYPES or _torch_types(torch)
        hit = False
        for a in args:  # common plain types skip torch's slow __instancecheck__
            if type(a) not in _PLAIN_TYPES and isinstance(a, T):
                hit = True
                break
        if not hit and kwargs:
            for a in kwargs.values():
                if type(a) not in _PLAIN_TYPES and isinstance(a, T):
                    hit = True
                    break
        if not hit and args:
            d = getattr(args[0], "__dict__", None)
            ic = None if d is None else d.get("_ic_backend")
            hit = ic is not None and isinstance(ic, T)
            if not hit and d is not None:
                # opt-in: an object whose torch PARAMETERS put torch in play
                probe = getattr(type(args[0]), "_torch_params_in_play", None)
                hit = probe is not None and probe(args[0])
        if not hit:
            return fn(*args, **kwargs)
        with float64_default():
            return fn(*args, **kwargs)

    # callers reach PAST galpy's unit-conversion wrappers via __wrapped__
    # (diskdf._ssp, ...): keep pointing where the wrapped function pointed
    if hasattr(fn, "__wrapped__"):
        wrapper.__wrapped__ = fn.__wrapped__
    return wrapper


def at_least_float64(*arrays):
    """Promote real-floating backend arrays below float64 (torch's DEFAULT dtype
    is float32) to float64, as numpy promotes them against galpy's float64
    tables and integrates in float64. numpy arrays, scalars, integer and
    float64 arrays pass through unchanged (as does jax without x64, where
    float64 is not available). One value in, one out; else a tuple."""
    out = []
    for a in arrays:
        if is_backend_array(a):
            xp = namespace_from_arrays([a])
            if xp.isdtype(a.dtype, "real floating"):
                dt = xp.result_type(a.dtype, xp.float64)
                if dt != a.dtype:
                    a = xp.astype(a, dt)
        out.append(a)
    return out[0] if len(out) == 1 else tuple(out)


def _jax_default_device(xp):
    """jax's default device when xp is jax.numpy, else None"""
    if "jax" not in getattr(xp, "__name__", ""):
        return None
    import jax

    return jax.config.jax_default_device or jax.devices()[0]


def asarray_on_device(xp, a, device, dtype=None):
    """``xp.asarray(a, dtype=dtype)`` placed on ``device`` when one is given.

    ``device`` is the result of ``device_of`` on the coordinate inputs; when
    it is None (numpy arrays, plain scalars, traced values) the keyword is
    omitted so the call reduces to today's plain ``xp.asarray`` (and
    ``dtype=None`` is the default pass-through on every backend). A numpy
    ``dtype`` argument is translated to the backend's own dtype first so
    ``torch.asarray(x, dtype=numpy.float64)`` (which raises) works.
    """
    dtype = _backend_dtype(xp, dtype)
    if isinstance(a, numpy.ndarray) and any(s < 0 for s in a.strides):
        # torch rejects a numpy view with a negative stride (e.g. x[::-1])
        a = numpy.ascontiguousarray(a)
    # Fast path: an array that already has the requested dtype and device needs
    # nothing done to it, and xp.asarray would still cost an eager dispatch (this
    # helper is on every coordinate-coercion path, so those add up: ~120 calls per
    # NonInertialFrameForce force evaluation alone).
    if (
        is_backend_array(a)
        and (dtype is None or getattr(a, "dtype", None) == dtype)
        and (device is None or device_of(a) == device)
    ):
        return a
    if device is None or (
        not is_backend_array(a) and _jax_default_device(xp) == device
    ):
        # a host constant bound for jax's default device needs no placement,
        # which under a trace would be a device_put: when vmap batches a
        # lax.cond around one (vmap of a jitted function), jax's batching rule
        # fails on its SingleDeviceSharding (no .spec)
        return xp.asarray(a, dtype=dtype)
    try:
        return xp.asarray(a, dtype=dtype, device=device)
    except (TypeError, ValueError, AttributeError):
        # The namespace rejects this device value/kwarg (array-api jax exposes
        # .device as the string 'cpu', and jnp.asarray(device='cpu') raises
        # ValueError; a namespace without a device= kwarg raises TypeError; a
        # jax vmap tracer exposes .device as a SingleDeviceSharding, which
        # jnp.asarray(device=...) rejects with AttributeError under tracing):
        # fall back to a device-less asarray. A genuine dtype error re-raises
        # from the fallback (same dtype, no device), so it is not masked.
        return xp.asarray(a, dtype=dtype)


def namespace_for_name(name):
    """Map a backend name ('numpy'|'jax'|'torch') to its array namespace module.

    numpy resolves to the *plain* numpy module (so the numpy code path is
    byte-identical to today); jax/torch resolve to their array-API namespaces.
    """
    if not isinstance(name, str):
        # Already a namespace module; pass through.
        return name
    lname = name.lower()
    if lname in _NUMPY_NAMES:
        return numpy
    if lname in _JAX_NAMES:
        if not _JAX_LOADED:  # pragma: no cover - defensive: needs jax absent
            raise ImportError("galpy backend 'jax' requested but jax is not installed")
        import jax.numpy as jnp

        return jnp
    if lname in _TORCH_NAMES:
        if not _TORCH_LOADED:  # pragma: no cover - defensive: needs torch absent
            raise ImportError(
                "galpy backend 'torch' requested but torch is not installed"
            )
        import array_api_compat.torch as txp

        return txp
    raise ValueError(f"unknown galpy backend '{name}'")


def name_of_namespace(xp):
    """Map a resolved array namespace module to its canonical backend name.

    The inverse of ``namespace_for_name``: the plain ``numpy`` module -> "numpy",
    the ``jax.numpy`` namespace -> "jax", the array-api-compat torch namespace ->
    "torch"; an unrecognized namespace defaults to "numpy" (defensive).
    """
    if xp is numpy:
        return "numpy"
    name = getattr(xp, "__name__", "")
    if "jax" in name:
        return "jax"
    if "torch" in name:
        return "torch"
    return "numpy"


def inbackend_ode_method(xp):
    """The in-backend ODE ``method`` for namespace ``xp``: ``'diffrax'`` (jax), or
    for torch ``'torchode'`` when installed (inductor can compile it), else
    ``'torchdiffeq'``."""
    if name_of_namespace(xp) == "jax":
        return "diffrax"
    import importlib.util

    return "torchode" if importlib.util.find_spec("torchode") else "torchdiffeq"


def namespace_from_arrays(arrays):
    """Infer the array namespace from the (non-scalar) array arguments.

    Returns the plain numpy module when every array-like argument is a numpy
    array (byte-identical numpy path), the appropriate jax/torch namespace when
    a tracked array is present, or None when there is nothing array-like to
    dispatch on (so the caller can fall through to the context/global default).
    """
    host = None  # the numpy path, without building lists
    for a in arrays:
        if a is None or isinstance(a, _PY_SCALARS):
            continue
        if not isinstance(a, (numpy.ndarray, numpy.generic)):
            break
        host = numpy
    else:
        return host
    arrs = [a for a in arrays if not _is_python_scalar(a)]
    if not _ARRAY_API_COMPAT_LOADED:  # pragma: no cover - backend extra installs it
        raise ImportError(
            "galpy's non-numpy backends require array-api-compat "
            "(pip install array-api-compat, or galpy[jax]/galpy[torch])"
        )
    if _TORCH_LOADED:
        import torch

        # all-torch fast path: same namespace as array_namespace's, which
        # torch.compile cannot trace (it hashes modules into a set)
        if all(isinstance(a, torch.Tensor) for a in arrs):
            import array_api_compat.torch as txp

            return txp
    import array_api_compat

    # Non-numpy arrays only reach here (numpy is handled by the fast path above),
    # so this returns the jax / array-api-compat-torch namespace.
    return array_api_compat.array_namespace(*arrs)


def restrict_to_single_thread():
    """Cap the array backends at one compute thread, for a forked child.

    ``galpy.util.multi.parallel_map`` forks (spawn cannot pickle the mapped
    closures, #457). torch's intra-op thread pool does not survive ``fork``: the
    child inherits pool state it cannot use and deadlocks on its first parallel
    region, hanging the parent in ``proc.join()`` forever. Calling this first
    thing in the child stops the pool from being re-entered -- and one thread per
    child is the right split anyway, since one process per core already
    saturates the machine.

    No-op when torch is not loaded. jax has no equivalent knob (it warns at
    every ``os.fork`` that a deadlock is likely, and the only cure available
    there is not forking at all), so jax is deliberately not handled here.
    """
    import sys

    torch = sys.modules.get("torch")
    if torch is not None:
        torch.set_num_threads(1)


def fork_deadlocks_backend():
    """Whether ``os.fork`` risks deadlocking the array backend in play.

    Companion to `restrict_to_single_thread`, which cures the torch case by
    capping the forked child to one thread. jax has no equivalent knob: it warns
    at every ``os.fork`` that a deadlock is likely, and the only cure is not to
    fork. Callers that fork (`galpy.util.multi.parallel_map`) must run serially
    when this is True.

    Keyed on the active backend rather than on whether jax is merely imported,
    so a numpy run that happens to have jax loaded still forks. A numpy-default
    run that feeds jax arrays to the mapped function is not covered -- deciding
    that would mean inspecting the sequence.

    Also True once the parent has initialized CUDA in torch: a forked child
    cannot re-initialize it, so its first CUDA op raises. CPU torch is
    unaffected (the thread cap above suffices).
    """
    from ._resolver import backend

    if backend() == "jax":
        return True
    torch = sys.modules.get("torch")
    return torch is not None and torch.cuda.is_initialized()

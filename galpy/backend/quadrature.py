###############################################################################
#   galpy.backend.quadrature: backend-agnostic fixed-order Gauss-Legendre
#   quadrature.
#
#   PUBLIC DEFINITE-INTEGRAL API (the drop-in for scipy.integrate.quad at
#   galpy's mass / surface-density sites):
#
#     * ``quad(func, a, b, args=(), n=...)`` follows the data. numpy / Python
#       scalar limits+args delegate to ``scipy.integrate.quad`` and return its
#       VALUE (its ``[0]``), so the numpy path is BYTE-IDENTICAL to today; a
#       jax/torch limit or arg routes to fixed-order Gauss-Legendre, returning a
#       backend array differentiable w.r.t. ``func``'s parameters AND the limits.
#     * ``gauss_legendre(func, a, b, args=(), n=...)`` is the fixed-node backend
#       integrator behind it (scipy-style ``func(x, *args)`` integrand), wrapping
#       the lower-level ``fixed_quad`` below.
#
#   The nodes and weights are numpy float64 constants computed once (cached,
#   keyed by order) -- precision is the point, so the tables stay float64 and
#   the result is exit-cast back to the input dtype with ``match_input_dtype``.
#   Per call the tables are materialised into the active backend namespace with
#   ``asarray_on_device``, anchored on the device of the limits (or an explicit
#   ``device=`` hint), so CUDA inputs do not meet a CPU table. The integrand's
#   own device cannot be probed (a CUDA-closure integrand rejects a CPU sample
#   node before returning), so when the limits are plain Python scalars but the
#   integrand closes over CUDA tensors, the caller passes ``device=`` (e.g. the
#   device of its coordinates). Every arithmetic step from there on is plain
#   namespace ops, so the result differentiates under jax and torch w.r.t. the
#   integration limits AND through the integrand (its parameters). There is no
#   internal jit -- galpy is jit-COMPATIBLE, not jit-ing; users wrap their own
#   galpy-using code.
#
#   Fixed-order Gauss-Legendre is a differentiable APPROXIMATION, not adaptive:
#   pick ``n`` large enough for the target accuracy on your integrand.
#
#   The semi-infinite and split-interval helpers reproduce the substitutions
#   already used elsewhere in galpy (EllipsoidalPotential's t=1/s^2-1 tail,
#   hyp2f1's boundary-layer X=xi^k map). As in
#   ``special/_fallback/bessel_k.py::_k01``, every ``xp.where`` here is
#   dead-branch guarded: both branches evaluate eagerly under jax/torch, so the
#   unused side's argument is clamped into its valid domain to keep it finite
#   and stop a NaN/inf from poisoning reverse-mode gradients.
###############################################################################
import numpy

from ._namespaces import (
    asarray_on_device,
    device_of,
    has_concrete_truth_value,
    is_backend_array,
    match_input_dtype,
    under_trace,
)

# Default number of Gauss-Legendre nodes for the public backend ``quad``. High
# enough that smooth galpy integrands (mass/surface-density profiles) reproduce
# scipy.integrate.quad to the suite's tolerances; raise ``n`` for stiffer ones.
_QUAD_N = 100

# Sample points u = b * 10**-k for the residual-log slope in finite_part_quad.
# The window is measured, not guessed: above k ~ 3 the O(u) part of the residual
# biases the slope, below k ~ 5 the c/u^2 cancellation noise does. k = 2..4 and
# k = 4..6 both degrade to ~1e-8 where this window holds ~1e-10.
_LOG_K = numpy.array([3.0, 3.5, 4.0, 4.5, 5.0])
_LOG_U = 10.0**-_LOG_K
# A least-squares slope against -ln(u) collapses to fixed weights: the spacing
# in -ln(u) is (k - kbar) * ln 10 regardless of b, so only the k's enter. The
# weights sum to zero, so any constant part of the residual cancels exactly and
# only the log survives.
_LOG_W = (_LOG_K - _LOG_K.mean()) / (
    numpy.log(10.0) * ((_LOG_K - _LOG_K.mean()) ** 2).sum()
)

# Cache of (nodes, weights) on [0, 1] keyed by order, as numpy float64 constants.
_GL01_CACHE = {}


def quad(func, a, b, args=(), n=_QUAD_N, device=None, vectorized=True):
    r"""``int_a^b func(x, *args) dx`` -- a backend-agnostic definite integral.

    The drop-in galpy uses where it would call ``scipy.integrate.quad(...)[0]``
    for a mass / surface-density type integral. Dispatch follows the data (the
    limits and any array in ``args``):

      * numpy / Python-scalar limits and args -> delegate to
        ``scipy.integrate.quad`` and return its **value** (its ``[0]``), so the
        numpy path is BYTE-IDENTICAL to today (galpy already returns
        ``scipy.integrate.quad(...)[0]`` at these sites). The full adaptive
        machinery (error estimate, ``points``, etc.) is unchanged.
      * a jax / torch limit or arg -> fixed-order Gauss-Legendre quadrature
        (:func:`gauss_legendre`), returning a backend array that is
        differentiable w.r.t. the parameters ``func`` closes over / in ``args``
        AND w.r.t. the limits ``a, b`` (Leibniz, through the affine remap and
        the ``b - a`` prefactor). There is NO internal jit -- galpy is
        jit-COMPATIBLE; users wrap their own galpy-using code.

    Parameters
    ----------
    func : callable
        ``func(x, *args) -> scalar/array``. On the backend path it is called
        ONCE with the whole array of quadrature nodes (so it must broadcast over
        ``x``, i.e. be written in elementwise namespace ops -- the same form a
        scipy integrand already takes) and must be written in the array
        namespace so it differentiates.
    a, b : scalar or backend array
        Finite integration limits. Their type (and any array in ``args``)
        selects the backend: numpy/Python scalars route to scipy
        (byte-identical); a jax/torch limit/arg routes to in-backend GL and
        gradients flow to the limits and to ``func``'s parameters.
    args : tuple, optional
        Extra arguments forwarded to ``func`` as ``func(x, *args)`` (scipy's
        ``quad`` convention).
    n : int, optional
        Number of Gauss-Legendre nodes on the backend path (default 100).
        Fixed-order GL is an approximation, not adaptive: raise ``n`` for
        tighter accuracy. Ignored on the numpy (scipy) path.
    device : optional
        Device for the node/weight tables on the backend path (see
        :func:`gauss_legendre`); pass when the limits are Python scalars but
        ``func`` closes over CUDA tensors.
    vectorized : bool, optional
        Whether ``func`` broadcasts over the whole node array at once (default
        True). Pass False for a scalar-only integrand (one that rejects an array
        argument, or silently returns a wrong value for one) so the backend GL
        path calls it node-by-node and stacks the results -- the same
        node-by-node contract ``scipy.integrate.quad`` uses on the numpy path.
        Ignored on the numpy (scipy) path, which is always node-by-node.

    Returns
    -------
    float or backend array
        The integral value. numpy -> a Python float (``scipy.integrate.quad``'s
        value, byte-identical). jax/torch -> a backend array differentiable in
        the limits and ``func``'s parameters.
    """
    # Follow the data: a backend array anywhere in the limits/args picks the
    # in-backend differentiable path; otherwise stay byte-identical via scipy.
    if not (
        is_backend_array(a) or is_backend_array(b) or any(map(is_backend_array, args))
    ):
        from scipy import integrate as _sint

        return _sint.quad(func, a, b, args=args)[0]
    return gauss_legendre(
        func, a, b, args=args, n=n, device=device, vectorized=vectorized
    )


def gauss_legendre(
    func, a, b, args=(), n=_QUAD_N, device=None, xp=None, vectorized=True
):
    r"""``int_a^b func(x, *args) dx`` by fixed-order Gauss-Legendre quadrature.

    The fixed-node (non-adaptive) backend integrator behind :func:`quad`.
    Resolves the array namespace from ``a, b`` and ``args`` (or an explicit
    ``xp=``) and evaluates ``func`` once on the full ``n``-point node array via
    :func:`fixed_quad`, so the result is a backend array differentiable w.r.t.
    the limits ``a, b`` AND through ``func`` / ``args`` (its parameters). On
    plain numpy inputs this runs the same float64 GL rule in numpy (it does
    NOT call scipy) -- use :func:`quad` for the byte-identical scipy delegation.

    Parameters
    ----------
    func : callable
        ``func(x, *args) -> array`` broadcasting over the node array ``x``.
    a, b : scalar or backend array
        Finite integration limits (carry autodiff on the backend path).
    args : tuple, optional
        Extra arguments forwarded as ``func(x, *args)``.
    n : int, optional
        Number of Gauss-Legendre nodes (default 100).
    device : optional
        Device for the node/weight tables (see :func:`fixed_quad`).
    xp : module or str, optional
        Explicit namespace override forwarded to ``get_namespace``; normally the
        namespace is inferred from ``a, b, *args``.
    vectorized : bool, optional
        Whether ``func`` broadcasts over the whole node array at once (default
        True). Pass False for a scalar-only integrand so it is called
        node-by-node (see :func:`fixed_quad`).

    Returns
    -------
    array
        The integral, exit-cast to the limits' floating dtype.
    """
    from ._resolver import get_namespace

    ns = get_namespace(a, b, *args, xp=xp)
    integrand = (lambda x: func(x, *args)) if args else func
    return fixed_quad(ns, integrand, a, b, n=n, device=device, vectorized=vectorized)


def gauss_legendre_01(n):
    """Return (nodes, weights) for n-point Gauss-Legendre quadrature on [0, 1].

    numpy float64 constants (cached). The caller converts them into the backend
    namespace with ``xp.asarray`` so they pick up the backend's array type while
    the integrand stays differentiable.
    """
    cached = _GL01_CACHE.get(n)
    if cached is None:
        x, w = numpy.polynomial.legendre.leggauss(n)
        nodes = 0.5 * (x + 1.0)  # map [-1, 1] -> [0, 1]
        weights = 0.5 * w
        cached = (nodes, weights)
        _GL01_CACHE[n] = cached
    return cached


def gauss_legendre_nodes(n, a=0.0, b=1.0):
    """Return (nodes, weights) for n-point Gauss-Legendre quadrature on [a, b].

    numpy float64 constants. The canonical [0, 1] nodes/weights are cached
    (keyed by order, via ``gauss_legendre_01``) and affinely remapped to
    [a, b]: ``nodes = a + (b - a) * x01`` and ``weights = (b - a) * w01``, so
    ``sum(weights * f(nodes))`` approximates ``int_a^b f``. ``a`` and ``b`` are
    plain Python scalars (the quadrature panel boundaries); for limits that are
    backend arrays / differentiable, pass [0, 1] here and fold the (b - a)
    Jacobian in the namespace (this is what ``fixed_quad`` does so the result
    differentiates w.r.t. the limits).
    """
    x01, w01 = gauss_legendre_01(n)
    span = float(b) - float(a)
    nodes = float(a) + span * x01
    weights = span * w01
    return nodes, weights


def node_axis(v):
    """Add a trailing axis so a fixed coordinate broadcasts against quadrature nodes.

    Every rule in this module calls its integrand with a node array carrying a
    trailing node axis, so any quantity the integrand closes over needs one too
    once the caller passes arrays rather than scalars. Applying this is a no-op
    for a scalar or 0-d input -- those already broadcast -- which is what lets a
    call site adopt it without perturbing its scalar results at all.

    Leaves non-arrays alone: a coordinate may arrive as ``None`` (an integrand
    that does not need it) or as a plain float.
    """
    return v[..., None] if getattr(v, "ndim", 0) else v


def _gl01_on(xp, n, dev):
    """[0, 1] GL nodes/weights as backend arrays on device ``dev`` (float64)."""
    x01, w01 = gauss_legendre_01(n)
    return asarray_on_device(xp, x01, dev), asarray_on_device(xp, w01, dev)


def fixed_quad(xp, integrand, a, b, *, n=50, device=None, vectorized=True):
    r"""``int_a^b integrand(s) ds`` by fixed-order Gauss-Legendre quadrature.

    Backend-agnostic and differentiable in both the limits ``a, b`` and through
    ``integrand`` (its parameters). By default ``integrand`` is called ONCE with
    the full array of quadrature nodes (it must be vectorised over a trailing
    node axis, i.e. broadcast over the last dimension) and the result is reduced
    as ``(b - a) * sum(w01 * integrand(nodes))`` where ``w01`` are the [0, 1]
    weights and ``nodes = a + (b - a) * x01``.

    Parameters
    ----------
    xp : module
        Array namespace (numpy / jax.numpy / array_api_compat.torch).
    integrand : callable
        ``integrand(nodes) -> array`` broadcasting over the trailing node axis
        (or, with ``vectorized=False``, ``integrand(node) -> scalar`` called
        per node).
    a, b : scalar or backend array
        Finite integration limits. May be backend arrays (autodiff flows to
        them through the affine remap and the (b - a) prefactor).
    n : int, optional
        Number of Gauss-Legendre nodes (default 50). Fixed-order GL is an
        approximation, not adaptive: raise ``n`` for tighter accuracy.
    device : optional
        Device for the node/weight tables. Defaults to the limits' device;
        pass this when the limits are Python scalars but ``integrand`` closes
        over CUDA tensors (so the nodes land on the integrand's device).
    vectorized : bool, optional
        Whether ``integrand`` broadcasts over the node array at once (default
        True). Pass False for a scalar-only integrand -- one that raises on an
        array argument (e.g. a potential force decorated with
        ``check_potential_inputs_not_arrays``) or silently returns a wrong value
        for one -- so each node is passed individually and the per-node scalars
        are stacked before reduction. This reproduces the node-by-node contract
        ``scipy.integrate.quad`` uses on the numpy path; it is slower (no
        vectorisation) but still differentiable through ``integrand`` and the
        limits.

    Returns
    -------
    array
        The integral, exit-cast to the limits' floating dtype.
    """
    dev = device if device is not None else device_of(a, b)
    x01, w01 = _gl01_on(xp, n, dev)
    a = asarray_on_device(xp, a, dev) * 1.0
    b = asarray_on_device(xp, b, dev) * 1.0
    span = b - a
    # Broadcast the affine remap over the node axis; a, b carry the autodiff.
    nodes = a[..., None] + span[..., None] * x01
    if vectorized:
        vals = integrand(nodes)
    else:
        # Scalar-only integrand: call it once per node and stack, mirroring
        # scipy.integrate.quad's node-by-node calling on the numpy path. The
        # node array is 1-D here (scalar a, b at galpy's mass/quad sites).
        vals = xp.stack(
            [integrand(nodes[..., i]) for i in range(nodes.shape[-1])], axis=-1
        )
    result = span * xp.sum(w01 * vals, axis=-1)
    return match_input_dtype(result, a, b)


def turning_point_integral(xp, x0, x, speed, slope, weights=(None,), n=6):
    r"""``int w(x) |dx| / |v(x)|`` between a turning point and a point near it.

    Written in terms of the velocity at the point, such that the derivatives are
    regular up to and at the turning point, where those of the square root of the
    distance to the turning point are not.

    Parameters
    ----------
    xp : module
        Array namespace.
    x0, x, speed : backend array
        The turning point, the point, and |v| at the point, shape (N,); at v = 0,
        its derivative is that of v or -v, for the side that the caller is on.
    slope : callable
        ``|d v^2 / d x|`` at an array of positions with trailing node axes.
    weights : tuple of callables, optional
        The weights ``w(x)``; None for 1.
    n : int, optional
        Number of Gauss-Legendre nodes.

    Returns
    -------
    list of arrays
        The integral with each of the weights.

    Notes
    -----
    With G(x) the mean of the slope between x0 and x, v^2(x) = |x - x0| G(x), and
    x = x0 + (x_p - x0) s^2 gives 2 |v_p| / sqrt(G[x_p]) int_0^1 ds w / sqrt(G).
    """
    s, w = _gl01_on(xp, n, device_of(x))
    d = (x - x0)[..., None]
    # G at the nodes s^2 and at the point; 1 where it is not positive, which is
    # not near a turning point
    sq = xp.concat([s**2.0, xp.ones_like(s[:1])])
    at = x0[..., None, None] + (d * sq)[..., None] * s
    G = xp.sum(w * slope(at), axis=-1)
    G = 1.0 / xp.sqrt(xp.where(G > 0.0, G, xp.ones_like(G)))
    front, G = 2.0 * speed * G[..., -1], w * G[..., :-1]
    xs = x0[..., None] + d * s**2.0
    return [
        front * xp.sum(G if weight is None else G * weight(xs), axis=-1)
        for weight in weights
    ]


def fixed_quad_semiinfinite(
    xp, integrand, a, *, n=50, kind="recip", scale=None, device=None
):
    r"""``int_a^inf integrand(s) ds`` by fixed-order Gauss-Legendre quadrature.

    The semi-infinite range is mapped to a finite one before applying
    fixed-order GL, with the substitution's Jacobian folded into the integrand.
    Backend-agnostic and differentiable in the lower limit ``a`` and through
    ``integrand``.

    Parameters
    ----------
    xp : module
        Array namespace.
    integrand : callable
        ``integrand(s) -> array`` broadcasting over the trailing node axis;
        ``s`` lies in ``[a, inf)``.
    a : scalar or backend array
        Finite lower limit.
    n : int, optional
        Number of Gauss-Legendre nodes (default 50).
    kind : {'recip', 'tan'}, optional
        Substitution mapping ``[a, inf) -> (0, 1]`` (the GL panel):

        - ``'recip'`` (default): ``s = a + 1/u**2 - 1`` for ``u in (0, 1]``,
          i.e. ``s + 1 - a = 1/u**2``, ``ds = -2/u**3 du``. This is exactly the
          ``t = 1/s**2 - 1`` substitution used in
          ``galpy/potential/EllipsoidalPotential.py`` (there ``a = 0``):
          ``u = 0`` is ``s = inf`` and ``u = 1`` is ``s = a``. Best for tails
          that decay polynomially or faster.
        - ``'tan'``: ``s = a + tan(pi/2 * u)`` for ``u in [0, 1)``,
          ``ds = pi/2 * sec^2(pi/2 * u) du``. Good for slowly decaying /
          oscillatory tails (e.g. ``1/(1+s**2)``).
    scale : scalar or backend array, optional
        Transition scale ``L`` of the map, i.e. the width in ``s`` over which
        the nodes crowd near the lower limit (``s = a - L + L/u**2`` for
        ``'recip'``, ``s = a + L*tan(pi/2*u)`` for ``'tan'``). Defaults to
        ``L = 1``. Pass the scale on which the integrand actually varies
        whenever that is far from unity -- see Notes. Broadcasts against ``a``.

    Returns
    -------
    array
        The integral, exit-cast to ``a``'s floating dtype.

    Notes
    -----
    The endpoints of each map are degenerate (``u -> 0`` is ``s -> inf``;
    ``u -> 1`` is the ``tan`` singularity). Gauss-Legendre nodes are strictly
    interior so those points are never evaluated, but the dead-branch guarding
    convention is still honoured: ``u`` is clamped strictly inside ``(0, 1)``
    before the map so no node can produce inf/NaN that would poison AD.

    ``scale`` matters more than ``n``. Node spacing in ``s`` just above the
    lower limit is ``O(L/n**2)``, so with the default ``L = 1`` an integrand
    whose structure sits on a scale ``eps << 1`` is unresolved no matter how
    many nodes are thrown at it -- accuracy collapses as ``eps -> 0`` rather
    than converging. Passing ``scale`` makes the map scale-invariant with the
    problem. Measured on ``df.jeans.sigmar`` (structure on scale ``a = r``):
    at ``r = 1e-3`` the default map errs by ``1.1e-02`` and ``scale=r`` by
    ``1.2e-06`` at the same ``n = 50``; at ``n = 100`` the latter reaches
    ``8.8e-12``, the accuracy of the scipy reference.
    """
    dev = device if device is not None else device_of(a)
    x01, w01 = _gl01_on(xp, n, dev)
    a = asarray_on_device(xp, a, dev) * 1.0
    a_b = a[..., None]
    L = 1.0 if scale is None else asarray_on_device(xp, scale, dev)[..., None] * 1.0
    if kind == "recip":
        # s + (L - a) = L/u**2  =>  s = a - L + L/u**2 ; ds = -2 L u**-3 du.
        # u=1 -> s=a, u->0 -> s->inf. Clamp u off 0 so 1/u**2 stays finite.
        u = xp.maximum(x01, xp.ones_like(x01) * 1e-300)
        inv_u2 = 1.0 / (u * u)
        s = a_b - L + L * inv_u2
        jac = 2.0 * L * inv_u2 / u  # |ds/du| = 2 L / u**3
    elif kind == "tan":
        # s = a + L tan(pi/2 * u) ; ds = L (pi/2) sec^2(pi/2 * u) du.
        # u=0 -> s=a, u->1 -> s->inf. Clamp u off 1 so tan stays finite.
        half_pi = numpy.pi / 2.0
        u = xp.minimum(x01, xp.ones_like(x01) * (1.0 - 1e-15))
        theta = half_pi * u
        tan_t = xp.tan(theta)
        s = a_b + L * tan_t
        jac = half_pi * L * (1.0 + tan_t * tan_t)  # sec^2 = 1 + tan^2
    else:  # pragma: no cover - guarded API misuse
        raise ValueError(
            f"fixed_quad_semiinfinite: unknown kind {kind!r} (use 'recip' or 'tan')"
        )
    vals = integrand(s) * jac
    result = xp.sum(w01 * vals, axis=-1)
    return match_input_dtype(result, a)


def _boundary_layer_remap(xp, x01, w01, k):
    r"""Apply the ``X = xi**k`` boundary-layer map to [0, 1] nodes/weights.

    Reproduces the regularising substitution from
    ``special/_fallback/hyp2f1.py``: with ``X = xi**k`` and
    ``dX = k * xi**(k-1) dxi``, a node density that clusters toward ``X = 0``
    resolves an endpoint near-singularity there for plain fixed-order GL. The
    Jacobian ``dX`` is folded into the returned weights, so callers integrate
    ``f(X)`` directly. ``k = 1`` is the identity.
    """
    if k == 1.0:
        return x01, w01
    X = x01**k
    dX = k * x01 ** (k - 1.0)
    return X, w01 * dX


def transformed_quad(xp, integrand, a, b, *, n=50, interior_point=None, device=None):
    r"""Finite GL on ``[a, b]``, optionally split at a near-singular interior point.

    For a smooth integrand this is ``fixed_quad``. When ``integrand`` has a
    near-singularity (a kink, an endpoint-type singularity, a sqrt-limit) at an
    interior abscissa -- the disk ``a = R`` pattern, or a distribution-function
    ``sqrt`` limit -- pass ``interior_point=c`` (with ``a < c < b``). The range
    is then split into ``[a, c]`` and ``[c, b]`` and an n-point GL panel is
    applied to each, so the singular point sits on a panel boundary (Gauss
    nodes are strictly interior and never land on it). Each panel additionally
    uses the ``X = xi**k`` boundary-layer node clustering from
    ``special/_fallback/hyp2f1.py`` toward its boundary at ``c``, concentrating
    nodes near the near-singularity.

    Backend-agnostic and differentiable in ``a, b`` (and ``interior_point`` if
    passed as a backend array) and through ``integrand``.

    Parameters
    ----------
    xp : module
        Array namespace.
    integrand : callable
        ``integrand(s) -> array`` broadcasting over the trailing node axis.
    a, b : scalar or backend array
        Finite integration limits.
    n : int, optional
        Number of Gauss-Legendre nodes PER panel (default 50).
    interior_point : scalar or backend array or None, optional
        If given, an interior abscissa ``a < c < b`` at which to split; the
        integrand may be near-singular there. If None, a single n-point GL
        panel is used over ``[a, b]`` (== ``fixed_quad``).
    device : optional
        Device for the node/weight tables (see ``fixed_quad``); pass when the
        limits are scalars but ``integrand`` closes over CUDA tensors.

    Returns
    -------
    array
        The integral, exit-cast to the limits' floating dtype.
    """
    if interior_point is None:
        return fixed_quad(xp, integrand, a, b, n=n, device=device)
    dev = device if device is not None else device_of(a, b, interior_point)
    x01, w01 = _gl01_on(xp, n, dev)
    a = asarray_on_device(xp, a, dev) * 1.0
    b = asarray_on_device(xp, b, dev) * 1.0
    c = asarray_on_device(xp, interior_point, dev) * 1.0
    # Cluster nodes toward the (interior) near-singular endpoint of each panel.
    # Left panel [a, c]: xi=0 maps to c (its right end) via 1 - X.
    # Right panel [c, b]: xi=0 maps to c (its left end) via X.
    k = 3.0
    X, wX = _boundary_layer_remap(xp, x01, w01, k)
    a_b, b_b, c_b = a[..., None], b[..., None], c[..., None]
    # Left panel [a, c] with X clustered at c: s = c - (c - a) * (1 - X)? Keep it
    # simple and robust -- map X in [0,1] from c (X=0) to a (X=1):
    span_l = c_b - a_b
    s_l = c_b - span_l * X
    vals_l = integrand(s_l)
    int_l = (c - a) * xp.sum(wX * vals_l, axis=-1)
    # Right panel [c, b] with X clustered at c: X=0 -> c, X=1 -> b.
    span_r = b_b - c_b
    s_r = c_b + span_r * X
    vals_r = integrand(s_r)
    int_r = (b - c) * xp.sum(wX * vals_r, axis=-1)
    result = int_l + int_r
    return match_input_dtype(result, a, b, c)


def _whole_line_quad(xp, integrand, *, n, device):
    """``int_{-inf}^{inf} f(s) ds`` as two semi-infinite halves.

    The halves are integrated separately rather than doubling one of them,
    because the integrand need not be even in ``s``.
    """
    zero = asarray_on_device(xp, 0.0, device)
    return fixed_quad_semiinfinite(
        xp, integrand, zero, n=n, device=device
    ) + fixed_quad_semiinfinite(xp, lambda u: integrand(-u), zero, n=n, device=device)


def symmetric_quad(xp, integrand, b, *, n=_QUAD_N, interior_point=0.0, device=None):
    r"""``int_{-|b|}^{|b|} integrand(s) ds``, for finite **or infinite** ``b``.

    A finite ``b`` is handed to `transformed_quad`, which splits at
    ``interior_point`` and clusters nodes there. An infinite ``b`` cannot go
    through any finite-range rule: the affine map sends the nodes to +-inf and
    the weighted sum is nan. It is split into two semi-infinite halves instead,
    each mapped by `fixed_quad_semiinfinite`.

    The two halves are integrated separately rather than doubling one of them,
    because the integrand need not be even in ``s`` -- an offset or tilted
    wrapper potential is not.

    Only a *concretely* infinite ``b`` takes the split path; a traced ``b`` of
    unknown magnitude keeps the finite rule, since the choice cannot be made
    inside a trace. A concrete array that mixes finite and infinite limits gets
    both rules and an elementwise select -- the split path ignores ``b``, so
    applying it to the whole array would return a single scalar for an input
    that asked for several values.

    Parameters
    ----------
    xp : module
        Array namespace.
    integrand : callable
        Called with the quadrature nodes.
    b : float or array
        Limit; the interval is ``[-|b|, |b|]``. May be ``inf``, and an array may
        mix finite and infinite entries. Pass the RAW limit, not one already
        mapped through the namespace: the finite/infinite choice is made from it
        and a namespace op would have made it a tracer.
    n : int, optional
        Gauss-Legendre order (default ``_QUAD_N``, as for `quad`). 50 is not
        enough for the vertical surface-density integrals: measured against
        mpmath, it degrades to 1.4e-08 at |z|=20 and 2.6e-05 at (R=0.01,
        |z|=50), where ``_QUAD_N`` stays at machine precision.
    interior_point : float, optional
        Split point for the finite branch (default 0.0).
    device : optional
        Device to anchor the nodes on.
    """
    # Decide on the RAW limit, before it touches the namespace. Inside a trace
    # ``xp.abs(numpy.inf)`` is already a tracer -- jax traces the op rather than
    # folding it -- so asking about the converted limit always answers "unknown"
    # and the infinite branch would be unreachable. A Python/numpy ``b`` is still
    # concrete here and answers directly.
    mixed = None
    if under_trace(b):
        # A tracer's finiteness is unknowable, so the finite branch it is.
        concretely_infinite = False
    elif is_backend_array(b):
        # Eager backend array: ask the BACKEND, not numpy. numpy.asarray on a
        # grad-tracking torch tensor RAISES rather than answering, so an
        # ordinary finite limit that happens to require grad used to be
        # rejected outright. isfinite returns a plain bool array with no grad
        # of its own, so this stays a pure question about the value -- and an
        # eager backend inf still reaches the semi-infinite branch, which
        # blanket-treating backend arrays as finite would have broken.
        finite = xp.isfinite(b)
        concretely_infinite = not bool(xp.all(finite))
        mixed = finite if concretely_infinite and bool(xp.any(finite)) else None
    else:
        finite = numpy.isfinite(numpy.asarray(b))
        concretely_infinite = not bool(numpy.all(finite))
        mixed = finite if concretely_infinite and bool(numpy.any(finite)) else None
    if mixed is not None:
        # Some limits finite, some infinite. Neither branch alone is right, and
        # the infinite one is not even the right SHAPE -- it ignores ``b``, so
        # taking it for the whole array silently returns one scalar where the
        # caller asked for several values. Evaluate both and select. The finite
        # rule is fed a dummy limit at the infinite entries: ``abs(inf)`` would
        # make its nodes inf, and inf-nodes poison the gradient of the entries
        # that DO take the finite branch (see the xp.where dead-branch rule).
        # ``b``/``mixed`` may still be numpy here (the raw-limit branch below),
        # and torch.where will not mix a numpy mask with a tensor. Coerce only
        # when needed: xp.asarray on a grad-tracking tensor warns.
        if not is_backend_array(b) and xp is not numpy:
            b = xp.asarray(b)
            mixed = xp.asarray(mixed)
        safe_b = xp.where(mixed, b, xp.ones_like(b))
        whole_line = _whole_line_quad(xp, integrand, n=n, device=device)
        finite_part = transformed_quad(
            xp,
            integrand,
            -xp.abs(safe_b),
            xp.abs(safe_b),
            n=n,
            interior_point=interior_point,
            device=device,
        )
        return xp.where(mixed, finite_part, whole_line)
    if concretely_infinite:
        return _whole_line_quad(xp, integrand, n=n, device=device)
    absb = numpy.fabs(b) if xp is numpy else xp.abs(b)
    return transformed_quad(
        xp, integrand, -absb, absb, n=n, interior_point=interior_point, device=device
    )


def finite_part_quad(xp, integrand, b, *, c, peak_width, n=_QUAD_N, device=None):
    r"""``int_0^b [f(u) + f(-u)] du`` for ``f`` singular as ``c/u^2`` at ``u = 0``.

    The symmetrised integrand is what makes this well posed: an odd ``B/u`` term
    cancels exactly between ``f(u)`` and ``f(-u)``, so only the even ``c/u^2``
    part needs handling and ``c`` never involves a derivative of ``f``.

    ``peak_width`` is the scale over which ``f`` varies near the origin (for a
    razor-thin disk, ``|z|``), and it selects between two regimes:

    * ``peak_width == 0`` -- the integral exists only as a Hadamard finite part:
      the halves add rather than cancel, so the singular model is subtracted and
      its finite part ``-2c/b`` added back.
    * ``peak_width > 0`` -- there is a peak of width ``~peak_width`` instead, and
      ``u = peak_width * sinh(t)`` gives log-spaced coverage from ``peak_width``
      out to ``b`` with no endpoint crowding.

    Both branches are evaluated (a traced ``peak_width`` cannot be branched on),
    so the sinh branch is computed at a guarded width -- ``asinh(b/0)`` would be
    ``inf`` and would poison the gradient of the branch that is actually taken.

    NOTE ON NODE PLACEMENT. ``f(u) + f(-u) - 2c/u^2`` is a difference of two
    ``~1/u^2`` quantities, so it loses roughly two digits per decade of ``u`` and
    is pure noise below ``u ~ 1e-7 b``. Fixed-order Gauss-Legendre is used
    precisely because its smallest node sits at ``~b/n^2``, just above that
    floor. Do NOT substitute a rule that clusters harder at the endpoint:
    tanh-sinh reaches ``u ~ 1e-20 b`` and DIVERGES here (measured: 1e6 relative
    error at n=200, 1e21 at n=400, nan at n=800). The limit is floating-point
    cancellation, not the quadrature order.

    Parameters
    ----------
    xp : module
        Array namespace.
    integrand : callable
        ``f(u)``, called with the quadrature nodes (vectorised over a trailing
        node axis). It is called at both ``+u`` and ``-u``.
    b : array
        Upper limit; the interval is ``[0, b]``.
    c : array
        Coefficient of the ``1/u^2`` singularity in ``f(u) + f(-u)``, i.e. the
        symmetrised integrand behaves as ``2c/u^2`` near the origin.
    peak_width : array
        Width of the near-origin structure; ``0`` selects the finite part.
    n : int, optional
        Gauss-Legendre order.
    device : optional
        Device to anchor the nodes on.

    Notes
    -----
    - 2026-08-13 - Written - Bovy (UofT)
    """
    dev = device if device is not None else device_of(b)
    zero = asarray_on_device(xp, 0.0, dev)

    c_n = node_axis(c)

    def sym(u):
        return integrand(u) + integrand(-u)

    def residual(u):
        return sym(u) - 2.0 * c_n / (u * u)

    # Removing the c/u^2 model kills the pole but generally leaves a LOG:
    # residual(u) = -lam ln(u) + A + O(u). That is what caps plain GL at 1/n^2
    # here (measured on AnyAxisym R2deriv: 6.65e-4, 1.67e-4, 4.18e-5, 1.05e-5 at
    # n = 100, 200, 400, 800 -- algebraic, where GL on a smooth integrand is
    # exponential). So remove it the same way: subtract lam*ln(u/b), whose exact
    # integral over [0, b] is -lam*b, and add that back. The remainder is
    # bounded at the origin and GL is fast again -- 2e-4 -> 6e-11 at the SAME
    # n=100, i.e. the gain is smoothness, not nodes.
    #
    # lam is measured, never derived: it is not a closed form (it runs over
    # 44.8 to 2e-4 across R for one potential, and both ellipe and ellipkm1
    # feed it), and it has to hold for an arbitrary caller. This is plain
    # arithmetic on integrand samples, so it stays traceable and
    # differentiable. Costs 10 extra integrand evaluations against 2n.
    def finite_part():
        lam = xp.sum(
            asarray_on_device(xp, _LOG_W, dev)
            * residual(node_axis(b) * asarray_on_device(xp, _LOG_U, dev)),
            axis=-1,
        )
        return (
            fixed_quad(
                xp,
                lambda u: residual(u) + node_axis(lam) * xp.log(u / node_axis(b)),
                zero,
                b,
                n=n,
                device=device,
            )
            + lam * b
            - 2.0 * c / b
        )

    wide = peak_width > 0.0

    def peaked():
        w = xp.where(wide, peak_width, xp.ones_like(peak_width))
        w_n = node_axis(w)
        return fixed_quad(
            xp,
            lambda t: sym(w_n * xp.sinh(t)) * w_n * xp.cosh(t),
            zero,
            xp.asinh(b / w),
            n=n,
            device=device,
        )

    # a concrete peak_width that selects one branch everywhere computes only that
    # one (each costs its own integrand evaluations); otherwise both, selected
    all_wide, any_wide = xp.all(wide), xp.any(wide)
    if has_concrete_truth_value(all_wide):
        if bool(all_wide):
            return peaked()
        if not bool(any_wide):
            return finite_part()
    return xp.where(wide, peaked(), finite_part())


def nested_quad(xp, integrand, bounds, *, n=50, device=None):
    r"""Tensor-product fixed-order GL over a hyper-rectangle.

    The backend-agnostic, vectorised generalisation of
    ``galpy/potential/SCFPotential.py::_gaussianQuadrature``: integrate
    ``integrand`` over the d-dimensional box defined by ``bounds`` using a
    full tensor product of n-point Gauss-Legendre rules.

    ``integrand`` is called ONCE with d node arrays, one per dimension, each
    already broadcast onto its own axis of a d-dimensional node grid of shape
    ``(n, n, ..., n)`` (so ``integrand`` is fully vectorised over the product
    grid, NOT looped). Its return is contracted against the tensor-product
    weights.

    Backend-agnostic and differentiable in the ``bounds`` (if backend arrays)
    and through ``integrand``.

    Parameters
    ----------
    xp : module
        Array namespace.
    integrand : callable
        ``integrand(s_0, s_1, ..., s_{d-1}) -> array``; each ``s_i`` is an array
        broadcast onto axis ``i`` of the (n, n, ..., n) grid. The return is
        reduced over those d node axes (which must be its TRAILING d axes).
    bounds : sequence of (a_i, b_i)
        Per-dimension finite limits, ``[[a_0, b_0], ..., [a_{d-1}, b_{d-1}]]``.
        Each ``a_i, b_i`` may be a scalar or a backend array.
    n : int or sequence of int, optional
        Number of GL nodes per dimension (a scalar is used for all; default 50).
    device : optional
        Device for the node/weight tables (see ``fixed_quad``); pass when the
        bounds are scalars but ``integrand`` closes over CUDA tensors.

    Returns
    -------
    array
        The integral over the box, exit-cast to the bounds' floating dtype.
    """
    d = len(bounds)
    if isinstance(n, int):
        ns = [n] * d
    else:
        ns = list(n)
    flat_lims = [lim for ab in bounds for lim in ab]
    dev = device if device is not None else device_of(*flat_lims)
    node_arrays = []
    weight_arrays = []
    spans = []
    cast_coords = []
    for i in range(d):
        x01, w01 = _gl01_on(xp, ns[i], dev)
        a = asarray_on_device(xp, bounds[i][0], dev) * 1.0
        b = asarray_on_device(xp, bounds[i][1], dev) * 1.0
        span = b - a
        # Place this dimension's nodes on its own (trailing) grid axis i; the
        # other d-1 node axes are length-1 here and broadcast.
        ax_shape = [1] * d
        ax_shape[i] = ns[i]
        nodes_i = a + span * xp.reshape(x01, tuple(ax_shape))
        node_arrays.append(nodes_i)
        weight_arrays.append(span * xp.reshape(w01, tuple(ax_shape)))
        spans.append(span)
        cast_coords.append(a)
        cast_coords.append(b)
    vals = integrand(*node_arrays)
    # Tensor-product weight grid (product over dims), broadcast against vals.
    wgrid = weight_arrays[0]
    for wa in weight_arrays[1:]:
        wgrid = wgrid * wa
    # Sum over the trailing d node axes.
    axes = tuple(range(-d, 0))
    result = xp.sum(wgrid * vals, axis=axes)
    return match_input_dtype(result, *cast_coords)


def simpson(xp, y, x, axis=-2):
    """Composite Simpson's rule over a UNIFORM grid, backend-agnostic and
    differentiable -- a drop-in for scipy.integrate.simpson on a uniform grid.

    Integrates ``y`` over ``axis`` using ``x`` (the uniform sample grid;
    ``x.shape[0]`` must be odd, i.e. an even number of intervals) with the
    standard [1, 4, 2, ..., 4, 1] weights. Differentiable w.r.t. ``y`` and (via
    the step ``h``) ``x``; the integer weights are static.

    Parameters
    ----------
    xp : module
        The array namespace (numpy / jax.numpy / array-api-compat torch).
    y : array
        Values to integrate; the integration axis has an odd number of samples.
    x : array
        The uniform sample grid.
    axis : int, optional
        The integration axis. Default -2.
    """
    n = y.shape[axis]
    h = x[1] - x[0]
    weights = numpy.ones(n)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    shape = [1] * y.ndim
    shape[axis] = n
    weights = xp.asarray(weights, dtype=y.dtype).reshape(tuple(shape)) * (h / 3.0)
    return xp.sum(weights * y, axis=axis)

###############################################################################
#   galpy.backend.linalg: backend-agnostic linear-algebra primitives.
#
#   numpy stays byte-identical to the plain numpy.linalg computation; jax/torch
#   evaluate the same operation natively so the result is autodifferentiable.
###############################################################################
import numpy

from ._namespaces import (
    asarray_on_device,
    device_of,
    is_backend_array,
    name_of_namespace,
)
from ._resolver import get_namespace

__all__ = [
    "cholesky_invert",
    "degenerate_safe_gap_inverse",
    "generalized_eig",
    "psd_project",
    "real_eig",
    "solve_tridiagonal",
]


def cholesky_invert(a, tiny, logdet=False):
    """Inverse (and log-determinant) of a symmetric positive-definite ``a``.

    The backend twin of ``galpy.util.fast_cholesky_invert``, regularised the same
    way (``a + sum(diag(a)) * tiny * I``), so callers must pass the SAME ``tiny``
    they would give the scipy routine -- galpy's default is 1e-9 but streamdf
    asks for 1e-15.

    numpy ``a`` -> defers to the scipy routine, byte-identical. A backend ``a``
    -> ``cholesky``/triangular inverse on its own namespace, so the result (and
    the logdet) is differentiable in ``a``. Unlike ``eigh``, the Cholesky JVP is
    well defined for any SPD input, so no frozen-structure trick is needed here.
    """
    if not is_backend_array(a):
        from ..util import fast_cholesky_invert

        return fast_cholesky_invert(a, tiny=tiny, logdet=logdet)
    xp = get_namespace(a)
    n = a.shape[0]
    reg = xp.sum(xp.linalg.diagonal(a)) * tiny
    chol = xp.linalg.cholesky(a + reg * xp.eye(n, dtype=a.dtype))
    cholinv = xp.linalg.inv(chol)
    ainv = xp.matmul(xp.matrix_transpose(cholinv), cholinv)
    if logdet:
        return ainv, 2.0 * xp.sum(xp.log(xp.linalg.diagonal(chol)))
    return ainv


def real_eig(a):
    """Real eigenvalues/eigenvectors of a symmetric ``a``, as ``(w, v)``.

    numpy ``a`` -> ``numpy.linalg.eig`` with the real part taken, byte-identical
    to the inline expression it replaces (numpy>=2.5 returns a complex result
    even for real eigenvalues).

    A backend ``a`` -> ``eigh`` with a degeneracy-safe derivative (per-backend
    custom rule, every order): the exact ``dw = diag(V^T dA V)``,
    ``dV = V (F o V^T dA V)``, ``F_ij = 1/(w_j - w_i)``, except ``F_ij = 0`` for
    pairs closer than sqrt(eps) of the spectrum scale. Native ``eigh``'s
    eigenvector derivative diverges as 1/gap (inf/NaN at a repeated eigenvalue);
    here a rotation WITHIN a numerically degenerate subspace (whose eigenvectors
    are arbitrary anyway) carries no gradient, every resolved pair its true one.

    NOTE the eigenvalue ORDER differs from ``eig``'s (``eigh`` is ascending);
    ``w`` and ``v`` stay paired, and every galpy caller sorts/argmaxes for
    itself rather than relying on the order.
    """
    if not is_backend_array(a):
        w, v = numpy.linalg.eig(a)
        return numpy.real(w), numpy.real(v)
    if name_of_namespace(get_namespace(a)) == "jax":
        from ._jax.linalg import safe_eigh
    else:
        from ._torch.linalg import safe_eigh
    return safe_eigh(a)


def generalized_eig(a, b):
    """Eigenvalues ``lam`` and eigenvectors ``X`` of ``a X = b X diag(lam)``
    for symmetric ``a`` and ``b``, with ``X^-1 b^-1``, as ``(lam, X, Y)``.

    numpy -> scipy's ``eigh(a, b)`` (``X^T b X = 1``: ``Y = X^T``) when ``b``
    is positive definite, else scipy's ``eig(a, b)`` with ``Y = (b X)^-1``.
    A backend ``a``/``b`` -> the same natively and differentiably: ``eigh``
    of ``L^-1 a L^-T`` with ``b = L L^T``, else the general ``eig`` of
    ``b^-1 a``; complex either way, so that a trace can branch between them.
    """
    if not (is_backend_array(a) or is_backend_array(b)):
        from scipy import linalg

        try:
            lam, X = linalg.eigh(a, b)
            return lam, X, X.T
        except linalg.LinAlgError:
            lam, X = linalg.eig(a, b)
            return lam, X, numpy.linalg.inv(b @ X)
    from ._coerce import lazy_cond

    xp = get_namespace(a, b)
    if name_of_namespace(xp) == "jax":
        from ._jax.linalg import cholesky_flag, general_eig
    else:
        from ._torch.linalg import cholesky_flag, general_eig
    L, definite = cholesky_flag(b)

    def symmetric():
        lam, Y = xp.linalg.eigh(xp.linalg.solve(L, xp.linalg.solve(L, a).T))
        X = xp.linalg.solve(L.T, Y)
        return tuple(xp.astype(t, xp.complex128) for t in (lam, X, X.T))

    def general():
        lam, X = general_eig(xp.linalg.solve(b, a))
        # (torch multiplies a complex matrix by one of its own dtype only)
        return lam, X, xp.linalg.inv(xp.astype(b, X.dtype) @ X)

    return lazy_cond(xp, definite, symmetric, general)


def degenerate_safe_gap_inverse(lam):
    """``F_ij = 1/(w_j - w_i)`` for eigenvalues ``lam`` (``(..., n)``), and 0 for
    pairs closer than sqrt(eps) of the spectrum scale (the safe eigh derivative's
    coefficients; see :func:`real_eig`)."""
    xp = get_namespace(lam)
    gap = lam[..., None, :] - lam[..., :, None]
    tol = float(xp.finfo(lam.dtype).eps) ** 0.5 * xp.max(
        xp.abs(lam), axis=-1, keepdims=True
    )
    resolved = xp.abs(gap) > tol[..., None]
    return xp.where(
        resolved, 1.0 / xp.where(resolved, gap, xp.ones_like(gap)), xp.zeros_like(gap)
    )


def psd_project(a):
    """Nearest positive-semidefinite projection of a batch of symmetric matrices.

    For each ``(D, D)`` slice along the leading axis of ``a`` (shape
    ``(..., D, D)``), clamp the (symmetric) eigenvalues at zero and rebuild:
    ``V diag(max(w, 0)) V^T``. This is the standard nearest-PSD projection in
    Frobenius norm; galpy uses it to sanitise a smoothed covariance series whose
    small noise eigenvalues can dip slightly negative.

    numpy ``a`` -> the plain per-slice ``numpy.linalg.eigh`` computation
    (byte-identical to the inline loop it replaces). A backend ``a`` (jax/torch)
    -> a BATCHED, differentiable projection: the eigendecomposition is taken of
    a stop-gradient copy of ``a``, and the result carries the EXACT first
    derivative through the Daleckii-Krein divided
    differences (see below) WITHOUT the singular ``eigh`` JVP -- naive
    ``eigh(a)`` in the gradient path yields NaN gradients at repeated
    eigenvalues (routine once several noise eigenvalues are clamped to the same
    zero).
    """
    if not is_backend_array(a):
        out = numpy.array(a, dtype=float)
        flat = out.reshape((-1,) + out.shape[-2:])
        for k in range(flat.shape[0]):
            evals, evecs = numpy.linalg.eigh(flat[k])
            evals = numpy.clip(evals, 0.0, None)
            flat[k] = (evecs * evals) @ evecs.T
        return out
    xp = get_namespace(a)
    name = name_of_namespace(xp)
    lam, evecs = xp.linalg.eigh(_stop_gradient(a, name))
    lam, evecs = _stop_gradient(lam, name), _stop_gradient(evecs, name)
    evecsT = xp.swapaxes(evecs, -1, -2)
    projected = (evecs * xp.clip(lam, 0.0, None)[..., None, :]) @ evecsT
    # Exact first derivative with the eigenvectors FROZEN (no eigh JVP, which
    # blows up like 1/gap at the near-degenerate noise eigenvalues this
    # sanitises): Daleckii-Krein, dP = V (F o V^T dA V) V^T with divided
    # differences F_ij = (f(l_i) - f(l_j)) / (l_i - l_j) of f = max(l, 0) --
    # exactly 1 (both > 0), 0 (both <= 0), or l+/(l+ - l-) in (0, 1): bounded,
    # so repeated eigenvalues are harmless. Grafted: the value is `projected`.
    pos = lam > 0.0
    pi, pj = pos[..., :, None], pos[..., None, :]
    li, lj = lam[..., :, None], lam[..., None, :]
    mixed = pi != pj
    den = xp.where(mixed, li - lj, xp.ones_like(li - lj))
    F = xp.where(
        pi & pj,
        xp.ones_like(den),
        xp.where(mixed, xp.where(pi, li, lj) / xp.where(pi, den, -den), 0.0 * den),
    )
    donor = evecs @ (F * (evecsT @ a @ evecs)) @ evecsT
    projected = projected + (donor - _stop_gradient(donor, name))
    # Where NOTHING is clipped the projection IS the identity: return `a` itself
    anyneg = xp.any(lam < 0.0, axis=-1)
    return xp.where(anyneg[..., None, None], projected, a)


def _stop_gradient(a, name):
    # only called from the backend branch of psd_project (name is jax or torch)
    if name == "jax":
        import jax

        return jax.lax.stop_gradient(a)
    return a.detach()  # torch


def _shift(xp, v, s, fill):
    """Row i of the result is ``v[i - s]`` (``fill`` where out of range)."""
    pad = v[: abs(s)] * 0.0 + fill
    return xp.concat([pad, v[:-s]]) if s > 0 else xp.concat([v[-s:], pad])


def solve_tridiagonal(xp, a, b, c, d):
    """Solve a tridiagonal system by parallel cyclic reduction.

    Row ``i`` reads ``a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = d[i]`` (``a[0]``
    and ``c[-1]`` are ignored); ``d`` may carry trailing right-hand-side
    columns. Each of the ~log2(n) steps eliminates every row's neighbours at
    distance ``s`` with whole-array arithmetic, so the solve is ``O(n log n)``
    work in ~log2(n) vectorized passes -- no ``(n, n)`` matrix and no
    sequential loop over rows -- and differentiable in all four inputs. No
    pivoting: meant for DIAGONALLY DOMINANT systems (cubic-spline second
    derivatives), where it is stable.
    """
    n = b.shape[0]
    tail = tuple(d.shape[1:])

    def col(v):  # broadcast a per-row coefficient against d's trailing columns
        return v.reshape((n,) + (1,) * len(tail))

    idx = numpy.arange(n)
    dev = device_of(b)

    def mask(m):  # a 0/1 row mask on b's namespace, device and dtype
        return asarray_on_device(xp, m, dev) * (b[:1] * 0.0 + 1.0)

    one = b * 0.0 + 1.0
    torch_ns = name_of_namespace(xp) == "torch"
    a = a * mask(idx > 0)
    c = c * mask(idx < n - 1)
    s = 1
    while s < n:
        # neighbours at distance s by GATHER with a validity mask (outside:
        # the identity row 0, 1, 0 | 0). Every pass then has the same shapes,
        # so eager jax compiles its primitives once rather than per stride
        # (slicing at a new offset each pass was ~6 s of XLA compiles).
        if torch_ns:
            # torch: shift by padding + slicing instead. The gather's backward is
            # an accumulating index_put (clamped edge rows repeat), which inductor
            # miscompiled inside a larger graph (spray sampling's gradient 4e-6
            # off; every earlier compile stage exact). Same values; torch has no
            # per-shape compile cost to avoid.
            am, cm, dm = (
                _shift(xp, a, s, 0.0),
                _shift(xp, c, s, 0.0),
                _shift(xp, d, s, 0.0),
            )
            ap, cp, dp = (
                _shift(xp, a, -s, 0.0),
                _shift(xp, c, -s, 0.0),
                _shift(xp, d, -s, 0.0),
            )
            bm, bp = _shift(xp, b, s, 1.0), _shift(xp, b, -s, 1.0)
        else:
            im, ip = numpy.clip(idx - s, 0, n - 1), numpy.clip(idx + s, 0, n - 1)
            vm, vp = mask(idx - s >= 0), mask(idx + s < n)
            am, cm, dm = a[im] * vm, c[im] * vm, d[im] * col(vm)
            ap, cp, dp = a[ip] * vp, c[ip] * vp, d[ip] * col(vp)
            bm = b[im] * vm + one * (1.0 - vm)
            bp = b[ip] * vp + one * (1.0 - vp)
        alpha, gamma = -a / bm, -c / bp
        a, c = alpha * am, gamma * cp
        b = b + alpha * cm + gamma * ap
        d = d + col(alpha) * dm + col(gamma) * dp
        s *= 2
    return d / col(b)

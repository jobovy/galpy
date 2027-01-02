###############################################################################
#   Backend-agnostic associated Legendre functions P_l^m(x) for all degrees
#   l < L and orders 0 <= m < M, with the Condon-Shortley phase (matching
#   scipy.special.assoc_legendre_p_all(..., branch_cut=2)). Replaces
#   galpy.util.special.compute_legendre on the SCF / MultipoleExpansion path so
#   those potentials run and differentiate under every backend.
#
#   P is built by the standard forward (Bonnet) recurrences:
#     P_m^m   = (-1)^m (2m-1)!! (1-x^2)^{m/2}
#     P_{m+1}^m = x (2m+1) P_m^m
#     (l-m) P_l^m = x (2l-1) P_{l-1}^m - (l+m-1) P_{l-2}^m
#   and the theta-derivatives from
#     2 dP_l^m / dtheta = P_l^{m+1} - (l + m) (l - m + 1) P_l^{m-1}
#   which, unlike the x-derivatives, are regular at the poles for all m.
#
#   Everything is pure arithmetic built with lists + xp.stack (no in-place
#   mutation), so it differentiates cleanly under jax and torch.
#
#   Under a jax trace the Bonnet l-recurrence is rolled into a single
#   ``lax.scan`` over l (see ``_bonnet_scan_jax``): the eager Python double loop
#   would bake all O(L*M) recurrence steps into the user's jaxpr, whereas the
#   scan traces the recurrence body once. Eager numpy/torch/jax keep the Python
#   loop unchanged (byte-identical); the scan carries the same values at the same
#   iteration count, so the traced result matches the unrolled loop to the XLA
#   fma-fusion floor (the same ~1e-11 that jitting the unrolled loop itself shows
#   vs the eager per-op result -- the scan adds no error beyond that).
###############################################################################
import numpy

from ..._namespaces import like, under_jax_trace


def assoc_legendre_theta(xp, L, M, theta, deriv=1):
    """P_l^m(cos theta) and its derivatives with respect to theta up to deriv, each
    of shape ``theta.shape + (L, M)``; all, also by automatic differentiation, are
    regular at the poles."""
    theta = xp.asarray(theta) * 1.0
    out = [assoc_legendre(xp, L, M + deriv, xp.cos(theta), sintheta=xp.sin(theta))]
    l = numpy.arange(L)[:, None]
    for _ in range(deriv):
        P = out[-1]
        m = numpy.arange(1, P.shape[-1] - 1)[None]
        dP = 0.5 * (P[..., 2:] - like(P, (l + m) * (l - m + 1.0)) * P[..., :-2])
        out.append(xp.concat([P[..., 1:2], dP], axis=-1))
    return tuple(P[..., :M] for P in out)


def assoc_legendre(xp, L, M, x, sintheta=None):
    """P_l^m(x), shape ``x.shape + (L, M)`` (Condon-Shortley phase).

    L, M are static ints; x is a backend array (or scalar) with |x| <= 1, and
    sintheta is (1-x^2)^{1/2} if that is known.
    """
    x = xp.asarray(x) * 1.0
    one = xp.ones_like(x)
    zero = xp.zeros_like(x)
    # (1-x^2)^{1/2}; clip keeps it real at |x|=1 (interior x is unaffected).
    somx2 = (
        xp.sqrt(xp.where(x * x < 1.0, 1.0 - x * x, zero))
        if sintheta is None
        else sintheta
    )

    def _stack(grid):
        return xp.stack([xp.stack(row, axis=-1) for row in grid], axis=-2)

    if under_jax_trace(x):
        return _bonnet_scan_jax(L, M, x, somx2, one, zero)

    # Eager (numpy/torch/jax): the original unrolled Python double loops.
    P = [[zero for _ in range(M)] for _ in range(L)]
    pmm = one  # running P_m^m diagonal
    for m in range(M):
        if m > 0:
            pmm = pmm * (-(2 * m - 1)) * somx2
        if m < L:
            P[m][m] = pmm
        if m + 1 < L:
            P[m + 1][m] = x * (2 * m + 1) * pmm
        for l in range(m + 2, L):
            P[l][m] = (x * (2 * l - 1) * P[l - 1][m] - (l + m - 1) * P[l - 2][m]) / (
                l - m
            )
    return _stack(P)


def _bonnet_scan_jax(L, M, x, somx2, one, zero):
    """Traced-only P_l^m via a single ``lax.scan`` over l (carry the two previous
    full m-rows). Returns ``Parr`` of shape ``x.shape + (L, M)`` (same as the
    eager list + ``xp.stack``).

    Each scanned row reproduces, element-for-element, the eager arithmetic:
    interior/sub-diagonal m come from the Bonnet three-term recurrence (the
    sub-diagonal falls out of it since ``P[l-2][l-1] == 0``), the diagonal m==l is
    injected from the running P_m^m, and the m>l upper triangle is zeroed. The
    m==l denominator (l-m == 0) is guarded to 1 so the discarded Bonnet branch
    stays finite (AD-safe); the ``where`` then selects the diagonal value there.
    """
    import jax
    import jax.numpy as jnp

    # Running diagonal P_m^m for all m, via the eager m-recurrence (M small).
    pmm = one
    diag = [one]
    for m in range(1, M):
        pmm = pmm * (-(2 * m - 1)) * somx2
        diag.append(pmm)
    pmm_vec = jnp.stack(diag, axis=-1)  # x.shape + (M,)
    mvec = jnp.arange(M)  # (M,)
    xM = x[..., None]  # x.shape + (1,)
    zeros_row = jnp.broadcast_to(zero[..., None], x.shape + (M,))

    def body(carry, ll):
        Pm1, Pm2 = carry  # P[l-1][:], P[l-2][:] rows
        den = jnp.where(mvec == ll, 1.0, ll - mvec)  # guard 0/0 at the diagonal
        bonnet = (xM * (2 * ll - 1) * Pm1 - (ll + mvec - 1) * Pm2) / den
        row = jnp.where(mvec == ll, pmm_vec, bonnet)  # inject P_m^m diagonal
        row = jnp.where(mvec > ll, zeros_row, row)  # exact 0 upper triangle
        return (row, Pm1), row

    _, Prows = jax.lax.scan(body, (zeros_row, zeros_row), jnp.arange(L))
    # Prows: (L,) + x.shape + (M,) -> x.shape + (L, M) (matches eager _stack).
    return jnp.moveaxis(Prows, 0, -2)

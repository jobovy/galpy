###############################################################################
#   galpy.backend.special._router: dispatch each special function to the
#   backend's native implementation, falling back to a pure-backend version.
###############################################################################
import importlib

import numpy
import scipy.special as _scipy_special

from ...util._optional_deps import _JAX_GE_0121, _TORCH_GE_215
from .._namespaces import (
    is_backend_array,
    match_input_dtype,
    name_of_namespace,
    namespace_from_arrays,
)
from .._resolver import get_namespace

# Per-backend functions whose NATIVE implementation is simply absent, so the
# router must use the pure-backend fallback. A capability test
# (test_fallback_table_matches_installed_backends) asserts this matches reality
# (hasattr on the backend's special module), so entries are removed as backends
# add the native version. (numpy always has the full scipy.special.)
_NATIVE_MISSING = {
    # jax.scipy.special has i0/i1 and sici; kn and iv only from jax 0.12.1.
    "jax": frozenset(
        ("ellipk", "ellipkm1", "ellipe", "k0", "k1")
        + (() if _JAX_GE_0121 else ("kn", "iv"))
    ),
    # torch.special lacks all of these. (Its modified_bessel_k0/k1 have no
    # autograd backward before torch 2.15, so k0/k1 use the fallback there; from
    # 2.15 they are native, see _NATIVE_ALIASES.) torch has no kn, no
    # general-order iv and no sici (sine/cosine integral).
    "torch": frozenset(
        (
            "gamma",
            "ellipk",
            "ellipkm1",
            "ellipe",
            "hyp2f1",
            "hyp1f1",
            "kn",
            "iv",
            "sici",
            "exp1",
        )
        + (() if _TORCH_GE_215 else ("k0", "k1"))
    ),
}

# Native functions that the backend's special module names differently.
_NATIVE_ALIASES = {
    "torch": (
        {"k0": "modified_bessel_k0", "k1": "modified_bessel_k1"}
        if _TORCH_GE_215
        else {}
    ),
}

# Functions whose native implementation EXISTS but is too inaccurate on galpy's
# argument domain to use -- we force the fallback anyway. Currently jax's
# hyp2f1/hyp1f1: both are catastrophically wrong for z < -1 (return +-inf with
# NaN gradients), which is exactly galpy's regime (z = -r/a, -(R/rc)**2, ...).
# A tripwire test documents the breakage so these move to native if jax fixes it.
_NATIVE_UNRELIABLE = {
    # jax.scipy.special.gammainc/gammaincc are accurate but iterate per element
    # in a while_loop: ~100x slower on CPU than the vectorized fallback (2.1 s vs
    # 0.014 s for 1e6 points at a = 0.1), which is as accurate as scipy. Its kn
    # and iv (jax >= 0.12.1) are 7x and 100x slower under jit than the
    # recurrences, which agree with them to 3e-14 at galpy's order 2.
    "jax": frozenset(
        ("hyp2f1", "hyp1f1", "gammainc", "gammaincc")
        + (("kn", "iv") if _JAX_GE_0121 else ())
    ),
    # torch.special.gammainc/gammaincc exist but are unusable on two counts:
    # no derivative w.r.t. the ORDER ("the derivative for 'igamma: input' is
    # not implemented"), and a discrete algorithm switch at a ~ 20 costing ~6
    # digits above it (5e-10 vs 1e-16). The backend-op fallback fixes both.
    "torch": frozenset(("gammainc", "gammaincc")),
}

# The router routes a function to its fallback iff it is in EITHER set.
_NEEDS_FALLBACK = {
    name: _NATIVE_MISSING.get(name, frozenset())
    | _NATIVE_UNRELIABLE.get(name, frozenset())
    for name in ("jax", "torch")
}


def _backend_special(xp):
    """Return (backend_name, native_special_module) for a resolved namespace xp.

    numpy -> scipy.special, jax.numpy -> jax.scipy.special,
    array_api_compat.torch -> torch.special.
    """
    name = name_of_namespace(xp)  # unknown namespace -> "numpy" (defensive)
    if name == "jax":
        import jax.scipy.special as _sp

        return "jax", _sp
    if name == "torch":
        import torch.special as _sp

        return "torch", _sp
    return "numpy", _scipy_special


def _dispatch(fnname, args, fallback, ns_args=None):
    """Route ``fnname(*args)`` to native or fallback by the arrays' namespace.

    ``fallback`` is a function or ``"module.name"`` in ``._fallback``, imported
    only when used (numpy, the per-call hot path, never needs it).

    ns_args (default: all of args) selects which arguments determine the
    backend; pass only the array arguments when some of ``args`` are plain
    scalars (e.g. the (a, b, c) parameters of hyp2f1) so they don't confuse
    the resolver.
    """
    xp = get_namespace(*(args if ns_args is None else ns_args))
    if xp is numpy:  # scipy.special is complete
        return getattr(_scipy_special, fnname)(*args)
    name, sp = _backend_special(xp)
    native = _NATIVE_ALIASES.get(name, {}).get(fnname, fnname)
    if fnname not in _NEEDS_FALLBACK.get(name, frozenset()) and hasattr(sp, native):
        if name == "torch":
            # torch.special.* require every argument to be a Tensor (they don't
            # broadcast Python scalars like scipy/jax do), so promote any non-
            # Tensor parameter (e.g. the order `a` of gammainc(a, x)) to a Tensor
            # on the same device/dtype. Test torch.is_tensor (not hasattr ndim):
            # numpy scalars/0-d arrays have ndim but torch.special still rejects
            # them, so a numpy.float64 potential parameter must be promoted too.
            import torch

            ref = next((a for a in args if torch.is_tensor(a)), None)
            if ref is not None:
                args = tuple(
                    a
                    if torch.is_tensor(a)
                    else xp.asarray(
                        numpy.asarray(a), dtype=ref.dtype, device=ref.device
                    )
                    for a in args
                )
        return getattr(sp, native)(*args)
    # The fallbacks' constant tables (Gauss-Legendre / trapezoid quadrature
    # nodes and weights) are deliberately float64 -- precision is the point --
    # which under torch/jax promotes float32 inputs to float64. Cast the
    # result back to the input dtype at exit (float32 in -> float32 out at
    # float64 quality; a strict no-op for float64 inputs, and the numpy
    # backend never reaches the fallbacks since scipy.special is complete).
    if isinstance(fallback, str):  # "module.name" in ._fallback, imported here
        mod, fn = fallback.rsplit(".", 1)
        fallback = getattr(
            importlib.import_module(f"._fallback.{mod}", __package__), fn
        )
    return match_input_dtype(
        fallback(xp, *args), *(args if ns_args is None else ns_args)
    )


def _no_fallback(fnname):
    def _fb(xp, *args):  # pragma: no cover - reached only if a backend regresses
        raise NotImplementedError(
            f"galpy.backend.special.{fnname} has no fallback and the active "
            f"backend lacks a native implementation"
        )

    return _fb


# --- Tier 1: native on every backend except where noted -----------------------
def gammaln(x):
    return _dispatch("gammaln", (x,), _no_fallback("gammaln"))


def gamma(x):
    return _dispatch("gamma", (x,), "gamma.gamma_fallback")


def gammainc(a, x):
    # Regularized lower incomplete gamma P(a, x).
    return _dispatch("gammainc", (a, x), "gammainc.gammainc_fallback")


def gammaincc(a, x):
    # Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x).
    return _dispatch("gammaincc", (a, x), "gammainc.gammaincc_fallback")


def erf(x):
    return _dispatch("erf", (x,), _no_fallback("erf"))


def erfc(x):
    return _dispatch("erfc", (x,), _no_fallback("erfc"))


def i0(x):
    return _dispatch("i0", (x,), _no_fallback("i0"))


def i1(x):
    return _dispatch("i1", (x,), _no_fallback("i1"))


# --- Tier 2: pure-backend fallbacks (jax/torch); high force-unblock impact ----
def hyp2f1(a, b, c, z):
    # Gauss 2F1; only the array arg z carries the backend namespace.
    return _dispatch("hyp2f1", (a, b, c, z), "hyp2f1.hyp2f1_fallback", ns_args=(z,))


def hyp1f1(a, b, z):
    # Confluent 1F1 (Kummer); only z carries the backend namespace.
    return _dispatch("hyp1f1", (a, b, z), "hyp1f1.hyp1f1_fallback", ns_args=(z,))


def ellipk(m):
    # Complete elliptic integral K(m) (scipy parameter-m convention).
    return _dispatch("ellipk", (m,), "elliptic.ellipk_fallback")


def ellipkm1(m1):
    # K(1-m1) from the complement, for callers that know 1-m exactly.
    return _dispatch("ellipkm1", (m1,), "elliptic.ellipkm1_fallback")


def ellipe(m):
    # Complete elliptic integral E(m) (scipy parameter-m convention).
    return _dispatch("ellipe", (m,), "elliptic.ellipe_fallback")


def wofz_upper(z):
    # Faddeeva function w(z) for complex z with Im z >= 0. Not jax's own (from
    # jax 0.11, only of the whole plane).
    xp = get_namespace(z)
    if xp is numpy:
        return _scipy_special.wofz(z)
    from ._fallback.faddeeva import wofz_upper as fallback

    return fallback(xp, z)


def dawsn_strip(z):
    # Dawson's function of complex z with |Im z| <~ 0.5 (see the fallback).
    xp = get_namespace(z)
    if xp is numpy:
        return _scipy_special.dawsn(z)
    from ._fallback.faddeeva import dawsn_strip as fallback

    return fallback(xp, z)


# --- Tier 3: modified Bessel functions of the second kind (disk force paths) --
def k0(x):
    return _dispatch("k0", (x,), "bessel_k.k0_fallback")


def k1(x):
    return _dispatch("k1", (x,), "bessel_k.k1_fallback")


def k0k1(x):
    """(K0(x), K1(x)) together: the fallback computes both in one pass, so a
    caller needing both pays once. numpy: scipy's k0 and k1 (byte-identical)."""
    xp = get_namespace(x)
    name, sp = _backend_special(xp)
    if name == "numpy":
        return sp.k0(x), sp.k1(x)
    if "k0" not in _NEEDS_FALLBACK[name]:  # torch >= 2.15: native k0, k1
        return k0(x), k1(x)
    from ._fallback.bessel_k import _k01

    K0, K1 = _k01(xp, x)
    return match_input_dtype(K0, x), match_input_dtype(K1, x)


def kn(n, x):
    # Integer-order modified Bessel K_n; only the array arg x carries the namespace.
    return _dispatch("kn", (n, x), "bessel_k.kn_fallback", ns_args=(x,))


def iv(n, x):
    # Integer-order modified Bessel I_n; only the array arg x carries the namespace.
    # The fallback recurs from native i0/i1 (jax's own iv is much slower).
    return _dispatch("iv", (n, x), "bessel_i.iv_fallback", ns_args=(x,))


def sici(x):
    """Sine and cosine integrals, returning ``(Si(x), Ci(x))`` like
    scipy.special.sici, for real x > 0. numpy uses scipy and jax its native sici;
    torch has neither, so a fallback computes both. The 2-tuple return is handled
    here directly (rather than via :func:`_dispatch`, which is single-array)."""
    xp = get_namespace(x)
    name, sp = _backend_special(xp)
    if "sici" in _NEEDS_FALLBACK.get(name, frozenset()) or not hasattr(sp, "sici"):
        from ._fallback.sici import sici_fallback

        si, ci = sici_fallback(xp, x)
    else:
        si, ci = sp.sici(x)
    return match_input_dtype(si, x), match_input_dtype(ci, x)


def exp1(x):
    """Exponential integral E_1(x) for real x > 0.

    numpy uses scipy.special.exp1 (byte-identical). jax has a native exp1, but it
    routes through the non-differentiable ``expn``; ``E_1(x) = -Ei(-x)`` via the
    differentiable ``expi`` is used instead. torch has neither exp1 nor expi, so a
    pure-backend fallback (listed in _NATIVE_MISSING['torch']) is used. Handled
    outside :func:`_dispatch` because jax's native override is not ``sp.exp1``.
    """
    xp = get_namespace(x)
    if xp is numpy:
        sp = _scipy_special
    else:
        name, sp = _backend_special(xp)
        if name == "jax":
            # E_1(x) = -Ei(-x); differentiable (unlike jax's exp1). expi(-inf) is
            # NaN in jax, so guard the E_1(inf) = 0 limit (potential-at-infinity).
            return xp.where(xp.isinf(x), xp.zeros_like(x), -sp.expi(-x))
        if "exp1" in _NEEDS_FALLBACK.get(name, frozenset()) or not hasattr(sp, "exp1"):
            from ._fallback.exp1 import exp1_fallback

            return match_input_dtype(exp1_fallback(xp, x), x)
    return sp.exp1(x)


# --- Tier 4: associated Legendre P_l^m (SCF / MultipoleExpansion) -------------
def _scipy_assoc_legendre(L, M, x, deriv):
    """numpy path: scipy.special.assoc_legendre_p_all reshaped to (...,L,M),
    byte-identical to scipy (the convention used by util.special.compute_legendre)."""
    import scipy.special as sp

    arr = numpy.asarray(
        sp.assoc_legendre_p_all(
            L - 1, M - 1, numpy.asarray(x, dtype=float), branch_cut=2, diff_n=deriv
        )
    )  # (deriv+1, L, 2M-1, *x.shape)  -- m=0..M-1 are the first M columns
    out = numpy.moveaxis(arr[:, :, :M], (1, 2), (-2, -1))  # (deriv+1, *x.shape, L, M)
    return out[0] if deriv == 0 else tuple(out[i] for i in range(deriv + 1))


def assoc_legendre(L, M, x, deriv=0):
    """P_l^m(x) for 0<=l<L, 0<=m<M (Condon-Shortley phase), shape x.shape+(L,M).

    deriv: 0 -> P; 1 -> (P, dP/dx); 2 -> (P, dP/dx, d2P/dx2). numpy routes to
    scipy (byte-identical); jax/torch use the pure-backend Bonnet recurrence.
    """
    name, _ = _backend_special(get_namespace(x))
    if name == "numpy":
        return _scipy_assoc_legendre(L, M, x, deriv)
    from ._fallback.assoc_legendre import assoc_legendre as _fb

    return _fb(get_namespace(x), L, M, x, deriv)


def gegenbauer(N, alpha, x):
    """Gegenbauer polynomials C_n^alpha(x) for 0<=n<N, shape x.shape+(N,).

    N static int, alpha scalar, x a backend array. Uses the three-term
    recurrence on every backend (galpy's SCF radial basis never used a scipy
    Gegenbauer, so there is no native to prefer)."""
    from ._fallback.gegenbauer import gegenbauer as _fb

    return _fb(get_namespace(x), N, alpha, x)


def xlogy(x, y):
    # x * log(y), with the scipy/native convention 0 * log(0) = 0.
    return _dispatch("xlogy", (x, y), "xlogy.xlogy_fallback")


def logsumexp(a, axis=None):
    """Overflow-safe log(sum(exp(a), axis)) (disk-expansion sech^2 profiles).

    Native on every backend, so no fallback: scipy.special.logsumexp for numpy
    (byte-identical), jax.scipy.special.logsumexp for jax, and torch.logsumexp
    for torch. Handled outside ``_dispatch`` because the ``axis`` argument is a
    plain int that must not be promoted to a tensor (and torch's ``dim`` is
    required, so ``axis=None`` reduces over all axes explicitly).
    """
    # a backend array keeps its own namespace (a forced-numpy context, e.g. a
    # density probe, would otherwise hand it to scipy)
    xp = namespace_from_arrays((a,)) if is_backend_array(a) else get_namespace(a)
    name, sp = _backend_special(xp)
    if name == "torch":
        import torch

        return torch.logsumexp(a, dim=tuple(range(a.ndim)) if axis is None else axis)
    return sp.logsumexp(a, axis=axis)


# Silence "imported but unused" for numpy (kept for potential defensive use).
_ = numpy

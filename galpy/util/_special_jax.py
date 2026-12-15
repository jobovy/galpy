###############################################################################
#   _special_jax.py: jax versions of galpy.util.special's incomplete beta
#   B_z(p, q) pieces (p > 0, q > -1), with static series coefficients, so that
#   they are differentiable (constantbetadf's derivatives of
#   TwoPowerSphericalPotential's radial force)
###############################################################################
import functools
import math

import jax.numpy as jnp
import numpy
from scipy import special

from .special import (
    _IBETA_QSMALL,
    _incomplete_beta_k_at,
    incomplete_beta_at_split,
    incomplete_beta_split,
    pow_or_inf,
)

# p and q are fixed (TwoPowerSphericalPotential: at construction), so every
# series has static coefficients, summed as sum_n sign_n exp(log|c_n| + n log v)
# (no overflow of the Pochhammer ratios at large beta) up to a static length set
# by the largest argument it sees.
_SERIES_TOL = 1e-17
_SERIES_NMAX = 20000


@functools.lru_cache(maxsize=256)
def incomplete_beta_series_coeffs(kind, p, q, vmax):
    """(sign, log|c_n|, n) of sum_n c_n v^n, truncated where its tail at
    v = vmax is below _SERIES_TOL of the sum: kind 'lo' is 2F1(1, p+q; p+1;
    v), 'hi' 2F1(1, p+q; q+1; v), 'k' the incomplete_beta_k_series sum (without its
    (1-v)^p)."""
    b, c = p + q, (p + 1.0 if kind == "lo" else q + 1.0)
    sgn, loga, ns = [], [], []
    sg, la, D, tot = 1.0, 0.0, 0.0, 0.0
    lv = math.log(vmax)
    for n in range(_SERIES_NMAX):
        if kind == "k":
            if n > 0:  # (p)_n/n! D_n, D_n as in incomplete_beta_k_series
                la += math.log((p + n - 1.0) / n)
                D = D * (1.0 + q / (p + n - 1.0)) / (1.0 + q / n) + (1.0 - p) / (
                    (p + n - 1.0) * (n + q)
                )
                e = D
                cn_sgn, cn_la = (
                    (math.copysign(1.0, e), la + math.log(abs(e))) if e else (0.0, 0.0)
                )
            else:
                cn_sgn, cn_la = 0.0, 0.0
        else:
            if n > 0:  # (b)_n/(c)_n; c = q + 1 < 0 for beta < 2
                if b + n - 1.0 == 0.0:
                    break  # the series terminates
                sg *= math.copysign(1.0, (b + n - 1.0) * (c + n - 1.0))
                la += math.log(abs((b + n - 1.0) / (c + n - 1.0)))
            cn_sgn, cn_la = sg, la
        if cn_sgn:
            sgn.append(cn_sgn)
            loga.append(cn_la)
            ns.append(float(n))
            term = math.exp(cn_la + n * lv)
            tot += cn_sgn * term
            if n > 5 and ns[-2] == n - 1.0:
                rat = max(term / math.exp(loga[-2] + (n - 1) * lv), vmax)
                if rat < 1.0 and term * rat / (1.0 - rat) < _SERIES_TOL * abs(tot):
                    break
    return numpy.array(sgn), numpy.array(loga), numpy.array(ns)


@functools.lru_cache(maxsize=256)
def _lo_series_euler_ratios(b, c, vmax):
    """Term ratios t_n / (t_(n-1) v) of 2F1(c-1, c-b; c; v), all positive for
    b < 0 < c - 1, up to where its tail at v = vmax is below _SERIES_TOL of the
    sum (tracked in logs: the sum grows like (1-v)^(b+1-c))"""
    rats = []
    la, ltot = 0.0, 0.0
    lv = math.log(vmax)
    for n in range(1, _SERIES_NMAX):
        r = (c - 2.0 + n) * (c - b - 1.0 + n) / ((c - 1.0 + n) * n)
        rats.append(r)
        la += math.log(r)
        lt = la + n * lv
        ltot = numpy.logaddexp(ltot, lt)
        rat = r * vmax
        if (
            n > 5
            and rat < 1.0
            and lt + math.log(rat / (1.0 - rat)) < ltot + math.log(_SERIES_TOL)
        ):
            break
    return numpy.array(rats)


def incomplete_beta_series(coeffs, v):
    sgn, loga, ns = (jnp.asarray(c, dtype=v.dtype) for c in coeffs)
    return jnp.sum(sgn * jnp.exp(loga + ns * jnp.log(v)[..., None]), axis=-1)


def incomplete_beta_lo_series(p, q, vmax, v):
    """2F1(1, p+q; p+1; v) for 0 <= v <= vmax < 1. For p + q < 0 its terms
    alternate and cancel (TwoPower's beta << 0), so there Euler's
    (1-v)^(-q) 2F1(p, 1-q; p+1; v), whose terms are positive, as a running
    product of the term ratios (C's recurrence); half the prefactor starts the
    product and half multiplies the sum, so neither overflows."""
    if p + q >= 0.0:
        return incomplete_beta_series(
            incomplete_beta_series_coeffs("lo", p, q, vmax), v
        )
    rats = jnp.asarray(_lo_series_euler_ratios(p + q, p + 1.0, vmax), dtype=v.dtype)
    half = jnp.exp(-0.5 * q * jnp.log1p(-v))
    factors = jnp.concatenate(
        [half[..., None], rats * v[..., None] * jnp.ones_like(half)[..., None]],
        axis=-1,
    )
    return jnp.sum(jnp.cumprod(factors, axis=-1), axis=-1) * half


def incomplete_beta_hi(p, q, s1, z1, c):
    """incomplete_beta_hi for s1 > 1 - c (z1 = 1 - s1)"""
    return incomplete_beta_at_split(p, q, c) + _incomplete_beta_reflected(
        p, q, s1, z1, 1.0 - c
    )


def _incomplete_beta_reflected(p, q, s1, z1, s2):
    """_incomplete_beta_reflected (z1 = 1 - s1): through K near q = 0,
    integrated by parts to q + 1 near a negative integer q"""
    if abs(q) < _IBETA_QSMALL:
        return _incomplete_beta_reflected_smallq(p, q, s1, z1, s2, 0.0)
    n = round(q)
    if n <= -1 and abs(q - n) < _IBETA_QSMALL:
        B2 = float(pow_or_inf(s2, q) * (1.0 - s2) ** p / q)
        return (
            B2
            - s1**q * z1**p / q
            + (p + q) / q * _incomplete_beta_reflected(p, q + 1.0, s1, z1, s2)
        )
    B2 = float(
        pow_or_inf(s2, q)
        * (1.0 - s2) ** p
        / q
        * special.hyp2f1(1.0, p + q, q + 1.0, s2)
    )
    return B2 - s1**q * z1**p / q * incomplete_beta_series(
        incomplete_beta_series_coeffs("hi", p, q, s2), s1
    )


def _incomplete_beta_reflected_smallq(p, q, s1, z1, s2, base):
    """_incomplete_beta_reflected_smallq (z1 = 1 - s1)"""
    K2 = _incomplete_beta_k_at(p, q, s2)
    K1 = z1**p * incomplete_beta_series(
        incomplete_beta_series_coeffs("k", p, q, s2), s1
    )
    lg = jnp.log(s2 / s1)
    if q == 0.0:
        first = lg
    else:
        # (s2^q - s1^q)/q; the expm1 form only where it cannot overflow
        qlg = q * lg
        ok = jnp.abs(qlg) < 1.0
        first = jnp.where(
            ok,
            s1**q * jnp.expm1(jnp.where(ok, qlg, 0.0 * qlg)) / q,
            (s2**q - s1**q) / q,
        )
    return base + first * (1.0 + q * K2) + s1**q * (K2 - K1)


def tp_radial_mass(alpha, beta, w, s):
    """TwoPowerSphericalPotential's M/x^3 (amp = 1; see its _tp_radial) at
    w = x/(1+x), s = 1/(1+x)"""
    p, q = 3.0 - alpha, beta - 3.0
    c = incomplete_beta_split(p, q)
    lo = w <= c
    one = jnp.ones_like(w * 1.0)
    # below the split
    wl = jnp.where(lo, w, 0.5 * c * one)
    sl = jnp.where(lo, s, (1.0 - 0.5 * c) * one)
    below = wl**-alpha * sl**beta / p * incomplete_beta_lo_series(p, q, c, wl)
    # above it
    sh = jnp.where(lo, 0.5 * (1.0 - c) * one, s)
    wh = jnp.where(lo, (1.0 - 0.5 * (1.0 - c)) * one, w)  # 1 - sh, exactly
    above = incomplete_beta_hi(p, q, sh, wh, c) * (sh / wh) ** 3
    return jnp.where(lo, below, above)

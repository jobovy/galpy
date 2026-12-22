###############################################################################
#   galpy.util._sampling: inverse-CDF sampling of tabulated distributions
###############################################################################
import numpy


def ensure_strictly_increasing(cdf_grid, floor=1e-12):
    """Project ``cdf_grid`` onto a strictly increasing grid (steps >= ``floor``).

    A closed-form CDF sampled to the far tails saturates to float ``1.0`` (and
    can dip a rounding-ulp below 0 at the bottom), leaving zero steps that make
    the inversion knots non-strictly increasing. This floors every step to
    ``floor`` and reintegrates by cumulative sum, so the result is strictly
    increasing with the same first value; only the saturated tail steps, which
    carry negligible probability, change.
    """
    diff = cdf_grid[1:] - cdf_grid[:-1]
    steps = numpy.maximum(diff, diff * 0.0 + floor)
    return numpy.concatenate([cdf_grid[:1], cdf_grid[:1] + numpy.cumsum(steps, axis=0)])


def linear_inverse_cdf_sample(omega_grid, cdf_grid, u):
    """Sample by piecewise-linear inversion of a tabulated CDF.

    ``omega_grid`` is the sample axis (strictly increasing), ``cdf_grid =
    F(omega_grid)`` (strictly increasing in [0, 1]; see
    ``ensure_strictly_increasing``), and ``u`` uniform draws; returns
    ``F^{-1}(u)``, with ``u`` outside ``[cdf_grid[0], cdf_grid[-1]]`` clamped to
    that range.
    """
    x = cdf_grid * 1.0
    y = omega_grid * 1.0
    r = numpy.clip(u, x[0], x[-1])
    idx = numpy.clip(numpy.searchsorted(x, r, side="right") - 1, 0, x.shape[0] - 2)
    x0 = x[idx]
    x1 = x[idx + 1]
    y0 = y[idx]
    y1 = y[idx + 1]
    slope = (y1 - y0) / (x1 - x0)
    return y0 + (r - x0) * slope


def batched_inverse_cdf_sample(omega_grid, cdf_rows, u):
    """Per-draw piecewise-linear inversion on a shared sample axis.

    Like ``linear_inverse_cdf_sample``, but each draw ``u[i]`` has its own CDF
    ``cdf_rows[i]`` (strictly increasing in [0, 1]) over the one strictly
    increasing ``omega_grid``; returns ``F_i^{-1}(u_i)``, clamped to
    ``[omega_grid[0], omega_grid[-1]]``.
    """
    n = omega_grid.shape[0]
    idx = numpy.clip(numpy.sum(cdf_rows < u[:, None], axis=1) - 1, 0, n - 2)
    ar = numpy.arange(u.shape[0])
    f0 = cdf_rows[ar, idx]
    f1 = cdf_rows[ar, idx + 1]
    span = f1 - f0
    ok = span > 0.0
    frac = numpy.where(ok, (u - f0) / numpy.where(ok, span, 1.0), 0.0)
    return omega_grid[idx] + frac * (omega_grid[idx + 1] - omega_grid[idx])


def _trapezoid_segments(p, grid, axis):
    # the trapezoid segments 0.5 (p_k + p_k+1) dx of a uniform grid along axis
    lo = [slice(None)] * p.ndim
    lo[axis] = slice(0, -1)
    hi = [slice(None)] * p.ndim
    hi[axis] = slice(1, None)
    return 0.5 * (p[tuple(lo)] + p[tuple(hi)]) * (grid[1] - grid[0])


def trapezoid_sum(p, grid, axis):
    """Trapezoid integral of ``p`` along ``axis`` over the uniform ``grid``"""
    return numpy.sum(_trapezoid_segments(p, grid, axis), axis=axis)


def trapezoid_cdf(p, grid, axis):
    """Normalized cumulative-trapezoid CDF of the density ``p`` along ``axis``
    of the uniform ``grid``: 0 at the start and 1 at the end; a slice without
    any probability (``p == 0`` throughout) gets a uniform CDF."""
    c = numpy.cumsum(_trapezoid_segments(p, grid, axis), axis=axis)
    zsh = list(p.shape)
    zsh[axis] = 1
    c = numpy.concatenate([numpy.zeros(zsh, dtype=c.dtype), c], axis=axis)
    tot = numpy.take(c, [c.shape[axis] - 1], axis=axis)
    ramp = numpy.reshape(
        numpy.linspace(0.0, 1.0, c.shape[axis]),
        tuple(-1 if k == axis else 1 for k in range(p.ndim)),
    )
    good = tot > 0.0
    return numpy.where(good, c / numpy.where(good, tot, 1.0), ramp)

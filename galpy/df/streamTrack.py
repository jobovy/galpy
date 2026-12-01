import math
import warnings

import numpy
from matplotlib import pyplot
from scipy import interpolate
from scipy.spatial import cKDTree

from ..backend import (
    as_numpy,
    asarray_on_device,
    co_like,
    device_of,
    get_namespace,
    is_backend_array,
    name_of_namespace,
    to_host,
)
from ..backend._namespaces import (
    namespace_from_arrays,
    requires_backend_grad,
    stop_gradient,
    under_trace,
)
from ..backend.interpolate import (
    Spline1D,
    _apply_frozen_smoother,
    _fitpack_operator,
    _gcv_operator,
    _linear_operator_at,
    _smoothing_design,
    cubic_bspline_kernel,
    cubic_spline_coeffs,
    eval_cubic,
    interp_linear,
)
from ..backend.linalg import psd_project
from ..orbit import Orbit
from ..util import config, conversion, coords, galpyWarning
from ..util._optional_deps import _APY_LOADED, _APY_UNITS
from ..util.conversion import physical_conversion

if _APY_LOADED:
    from astropy import units


def _bin_by_tp(tp_assign, values, tp_nodes):
    """Bin per-particle ``values`` (N, D) by ``tp_assign`` onto ``tp_nodes``
    (M,). Bins are centered on each node. Returns ``(means (M, D), covs
    (M, D, D), counts (M,))``. Empty / size-1 bins get NaN mean and zero
    cov.
    """
    M = len(tp_nodes)
    dt_node = tp_nodes[1] - tp_nodes[0]
    edges = numpy.concatenate(
        (
            [tp_nodes[0] - 0.5 * dt_node],
            0.5 * (tp_nodes[:-1] + tp_nodes[1:]),
            [tp_nodes[-1] + 0.5 * dt_node],
        )
    )
    # The bin ASSIGNMENT (which node each particle falls in) is a non-differentiable
    # structural index -> numpy. The binned mean/cov VALUES follow ``values``.
    idx = numpy.clip(numpy.searchsorted(edges, as_numpy(tp_assign)) - 1, 0, M - 1)
    D = values.shape[1]
    counts = numpy.array([int((idx == m).sum()) for m in range(M)])
    if is_backend_array(values):
        # Backend-agnostic segment mean/cov, gathered by the numpy idx one-hot.
        # ddof=1 (numpy.cov); k<2 bins -> NaN mean / zero cov, as in the loop.
        xp = get_namespace(values)
        dev = device_of(values)  # anchor the numpy index/one-hot on values' device
        onehot = numpy.zeros((len(idx), M))
        onehot[numpy.arange(len(idx)), idx] = 1.0
        onehot_b = asarray_on_device(xp, onehot, dev)
        counts_b = asarray_on_device(xp, counts.astype(float), dev)
        sums = xp.einsum("nm,nd->md", onehot_b, values)  # (M, D)
        raw_means = sums / xp.where(counts_b > 0, counts_b, 1.0)[:, None]
        centered = values - raw_means[asarray_on_device(xp, idx, dev)]  # (N, D)
        outer = centered[:, :, None] * centered[:, None, :]  # (N, D, D)
        cov_sums = xp.einsum("nm,nij->mij", onehot_b, outer)  # (M, D, D)
        raw_covs = cov_sums / xp.where(counts_b > 1, counts_b - 1.0, 1.0)[:, None, None]
        valid = counts_b > 1
        means = xp.where(valid[:, None], raw_means, float("nan"))
        covs = xp.where(valid[:, None, None], raw_covs, 0.0)
    else:
        means = numpy.full((M, D), numpy.nan)
        covs = numpy.zeros((M, D, D))
        for m in range(M):
            sel = idx == m
            if counts[m] < 2:
                continue
            group = values[sel]
            means[m] = group.mean(axis=0)
            covs[m] = numpy.cov(group, rowvar=False)
    return means, covs, counts


def _prep_valid(x_full, y_full, sigma_full):
    """Masked+ordered valid points and safe weights, matching _smooth_series."""
    mask = numpy.isfinite(y_full) & numpy.isfinite(x_full)
    idx = numpy.where(mask)[0]
    idx = idx[numpy.argsort(x_full[idx])]
    sig_safe = numpy.where(
        numpy.isfinite(sigma_full) & (sigma_full > 0), sigma_full, numpy.nan
    )
    with numpy.errstate(invalid="ignore"):
        sig_med = (
            numpy.nanmedian(sig_safe)
            if numpy.any(numpy.isfinite(sig_safe))
            else numpy.nan
        )
    if not numpy.isfinite(sig_med) or sig_med == 0:
        sig_med = 1.0
    sv = numpy.maximum(
        numpy.where(numpy.isfinite(sig_safe), sig_safe, sig_med)[idx], 1e-12
    )
    return idx, x_full[idx], y_full[idx], sv


def _smoother_operator(xv, yv, sv, s_user, smoothing_factor):
    """streamTrack POLICY: (t, S) for the spline paths (>=5 valid points),
    matching the numpy _smooth_series fit. Applies the O(1) y-rescaling before
    GCV (``make_smoothing_spline`` collapses to interpolation at galpy's small
    internal-unit scale) and the effective-s/smoothing_factor refit choice, then
    delegates the actual reconstruction to the backend ``_gcv_operator`` /
    ``_fitpack_operator``. ``S @ yv`` are the (unscaled) fitted B-spline coeffs
    (the operator is scale-agnostic; the rescaling only sets the frozen GCV
    ``lambda`` / ``s`` hyperparameters)."""
    if s_user is None:
        yscale = float(numpy.nanstd(yv))  # O(1) rescale for GCV (see numpy path)
        if not numpy.isfinite(yscale) or yscale == 0:
            yscale = 1.0
        w = 1.0 / ((sv / yscale) ** 2)
        t, S = _gcv_operator(xv, yv / yscale, w)
        if smoothing_factor == 1.0:
            return t, S
        # refit at s = s_gcv * smoothing_factor (s_gcv = achieved GCV SSR)
        fit_xv = interpolate.BSpline.design_matrix(xv, t, 3).toarray() @ (S @ yv)
        s_gcv = float(numpy.sum(((yv - fit_xv) / sv) ** 2))
        return _fitpack_operator(xv, yv, 1.0 / sv, s_gcv * float(smoothing_factor))
    s_val = float(s_user) * float(smoothing_factor)
    return _fitpack_operator(xv, yv, 1.0 / sv, s_val)


class _DiffSpline:
    """Callable differentiable spline: ``__call__(q) = frozen_operator(y) @ y``,
    reproducing the numpy _smooth_series fit but differentiable w.r.t. y. The
    streamTrack POLICY (masking/safe-sigma via :func:`_prep_valid`, the GCV
    y-rescaling and smoothing_factor choice via :func:`_smoother_operator`) is
    computed inside ``build`` on the concrete y, so the whole thing stays
    jit-traceable; the generic reconstruction lives in
    :mod:`galpy.backend.interpolate`."""

    def __init__(self, y, x_full, sigma_full, s_user, smoothing_factor, name):
        self._y = y
        self._x = numpy.asarray(x_full, dtype=float)
        self._sigma = numpy.asarray(sigma_full, dtype=float)
        self._s_user = s_user
        self._sf = float(smoothing_factor)
        self._name = name

    def _build(self, q):
        x_full, sigma_full = self._x, self._sigma
        s_user, sf = self._s_user, self._sf

        def build(y_full):
            y_full = numpy.asarray(y_full, dtype=float)
            Gq = numpy.zeros((len(q), y_full.shape[0]))
            idx, xv, yv, sv = _prep_valid(x_full, y_full, sigma_full)
            nval = len(xv)
            if nval < 5:
                if nval < 2:
                    if nval == 1:
                        Gq[:, idx[0]] = 1.0  # constant fit = yv[0]
                    return Gq  # nval==0 -> fit 0 everywhere
                Gq[:, idx] = _linear_operator_at(xv, q)
                return Gq
            t, S = _smoother_operator(xv, yv, sv, s_user, sf)
            Gq[:, idx] = _smoothing_design(q, t) @ S
            return Gq

        return build

    def __call__(self, q):
        q = numpy.atleast_1d(numpy.asarray(q, dtype=float))
        return _apply_frozen_smoother(self._build(q), self._y, q, self._name)


def _smooth_series_backend(x, y, sigma, s_user, smoothing_factor):
    """Differentiable backend counterpart of _smooth_series. The fit matches
    scipy; the smoothing structure (lambda / knots / p / weights) is frozen from
    the concrete y (a stop-gradient hyperparameter), so the gradient is
    d(fit)/d(y) at fixed smoothing. ``effective_s`` is reused byte-for-byte from
    the numpy _smooth_series path (trace-safe under jit)."""
    x_np = numpy.asarray(x, dtype=float)
    sigma_np = as_numpy(sigma).astype(float)
    name = name_of_namespace(get_namespace(y))
    spl = _DiffSpline(y, x_np, sigma_np, s_user, smoothing_factor, name)
    if name == "jax":
        import jax

        Tracer = getattr(jax, "Tracer", None) or jax.core.Tracer
        if isinstance(y, Tracer):
            fdtype = jax.dtypes.canonicalize_dtype(numpy.float64)
            eff_s = jax.pure_callback(
                lambda yc: numpy.asarray(
                    _smooth_series(
                        x_np, numpy.asarray(yc), sigma_np, s_user, smoothing_factor
                    )[1],
                    dtype=fdtype,
                ),
                jax.ShapeDtypeStruct((), fdtype),
                jax.lax.stop_gradient(y),
            )
            return spl, eff_s
    eff_s = _smooth_series(x_np, as_numpy(y), sigma_np, s_user, smoothing_factor)[1]
    return spl, eff_s


def _smooth_series(x, y, sigma, s_user=None, smoothing_factor=1.0):
    """Fit a smoothing spline y(x) with weights derived from sigma.

    Default (``s_user=None``): use ``make_smoothing_spline`` with GCV
    auto-tuning (requires scipy >= 1.10). When ``s_user`` is a float, use
    ``UnivariateSpline`` with that explicit ``s`` value.

    ``smoothing_factor`` (default 1.0) multiplies the effective ``s``
    after GCV / user choice — values > 1 produce smoother fits,
    values < 1 rougher. Useful when GCV undersmooths in finite samples
    (a common failure mode of ``make_smoothing_spline`` on noisy binned
    means with mis-estimated per-bin sigmas).

    Returns ``(spline, effective_s)`` where ``effective_s`` is the
    weighted residual sum the returned spline actually achieves —
    the ``s`` that a ``UnivariateSpline`` would need to reproduce
    the same fit. Passing this back as ``s_user`` (with
    ``smoothing_factor=1.0``) reproduces the fit without re-running
    GCV.

    Falls back to linear interpolation (effective_s=0) for fewer than 5
    valid bins.

    For a backend-array ``y`` (jax/torch) the same fit is expressed as a frozen
    linear operator ``y -> fit`` (:func:`_smooth_series_backend`), differentiable
    in ``y`` with the smoothing structure held fixed; the numpy path below is
    byte-identical.
    """
    if is_backend_array(y):
        return _smooth_series_backend(x, y, sigma, s_user, smoothing_factor)
    mask = numpy.isfinite(y) & numpy.isfinite(x)
    n_valid = int(mask.sum())
    order = numpy.argsort(x[mask])
    xv = x[mask][order]
    yv = y[mask][order]
    if n_valid < 5:
        if n_valid < 2:
            ref = float(yv[0]) if n_valid == 1 else 0.0
            xv = numpy.array([-1.0, 0.0])
            yv = numpy.array([ref, ref])
        return (
            interpolate.interp1d(
                xv,
                yv,
                kind="linear",
                fill_value="extrapolate",
                assume_sorted=True,
            ),
            0.0,
        )
    sig_safe = numpy.where(
        numpy.isfinite(sigma) & (sigma > 0),
        sigma,
        numpy.nan,
    )
    with numpy.errstate(invalid="ignore"):
        sig_med = (
            numpy.nanmedian(sig_safe)
            if numpy.any(numpy.isfinite(sig_safe))
            else numpy.nan
        )
    if not numpy.isfinite(sig_med) or sig_med == 0:
        sig_med = 1.0
    sv = numpy.where(numpy.isfinite(sig_safe), sig_safe, sig_med)[mask][order]
    sv = numpy.maximum(sv, 1e-12)
    if s_user is None:
        # Normalize y to O(1) before GCV. ``make_smoothing_spline``'s GCV
        # silently collapses to lambda=0 (interpolation) when ``y`` is at
        # very small absolute scale (~1e-4 or smaller), even with the
        # signal-to-noise ratio held fixed. Galpy's covariance series in
        # internal units sit at 1e-5 to 1e-6 and were hitting this regime.
        yscale = float(numpy.nanstd(yv))
        if not numpy.isfinite(yscale) or yscale == 0:
            yscale = 1.0
        spl_n = interpolate.make_smoothing_spline(
            xv, yv / yscale, w=1.0 / ((sv / yscale) ** 2)
        )
        spl = interpolate.BSpline(spl_n.t, spl_n.c * yscale, spl_n.k)
        resid = yv - spl(xv)
        s_gcv = float(numpy.sum((resid / sv) ** 2))
        if smoothing_factor == 1.0:
            return spl, s_gcv
        # Re-fit at s = s_gcv * smoothing_factor; recompute the achieved
        # SSR from the new spline so the returned ``effective_s`` round-
        # trips through ``s_user`` with smoothing_factor=1 unchanged.
        s_target = s_gcv * float(smoothing_factor)
        spl = interpolate.UnivariateSpline(xv, yv, w=1.0 / sv, s=s_target, k=3)
        resid = yv - spl(xv)
        eff_s = float(numpy.sum((resid / sv) ** 2))
        return spl, eff_s
    s_val = float(s_user) * float(smoothing_factor)
    return interpolate.UnivariateSpline(xv, yv, w=1.0 / sv, s=s_val, k=3), s_val


def _warn_tp_gap(tp_assign):
    """Warn when the particles' ``tp`` leave a large gap.

    A histogram gap in ``tp_assign`` is a hallmark of closest-point
    assignments that landed on a far-away revisit of the progenitor orbit
    (e.g., particles projected past an apocentric kink in a perturbed
    potential). Histogram into ~30 bins between min(|tp|) and max(|tp|); look
    for a contiguous run of empty bins whose total span exceeds 25% of the
    populated range. If found, warn.
    """
    abs_tp = numpy.abs(tp_assign)
    if abs_tp.size >= 30 and abs_tp.max() > 0:
        nb = 30
        edges = numpy.linspace(abs_tp.min(), abs_tp.max(), nb + 1)
        counts, _ = numpy.histogram(abs_tp, bins=edges)
        # Find the longest run of zero-count bins
        zero = counts == 0
        max_run = 0
        run = 0
        for z in zero:
            if z:
                run += 1
                if run > max_run:
                    max_run = run
            else:
                run = 0
        gap_span = max_run * (edges[1] - edges[0])
        populated_span = abs_tp.max() - abs_tp.min()
        n_far = int((abs_tp > abs_tp.max() - gap_span).sum())
        # Require BOTH a substantial gap AND substantial mass past it.
        # 0.35% would be normal stragglers; 1% indicates a structural issue.
        if (
            populated_span > 0
            and gap_span / populated_span > 0.25
            and n_far / abs_tp.size > 0.01
        ):
            warnings.warn(
                f"streamTrack: tp_assign histogram has a "
                f"{gap_span / populated_span:.0%} gap with "
                f"{n_far / abs_tp.size:.1%} of particles past it; the track "
                "is likely to kink. Try a larger velocity_weight or niter.",
                galpyWarning,
            )


def _closest_point_on_curve(points, curve, curve_t, velocity_weight=1.0):
    """For each point in ``points`` (N, D), find the index of the closest
    entry in ``curve`` (M, D) and return the corresponding time
    ``curve_t[idx]``, with ``scipy.spatial.cKDTree``. Works for any
    dimensionality D.

    ``velocity_weight`` (default 1.0): when D == 6, scale the velocity
    components (last 3 columns) by this factor before computing distances.
    See :func:`_fit_track_from_particles` for usage and ``'auto'`` mode.
    """
    # The closest-node assignment is a non-differentiable structural index
    # (cKDTree needs numpy); the returned times route the differentiable binning.
    points = as_numpy(points)
    curve = as_numpy(curve)
    curve_t = as_numpy(curve_t)
    if velocity_weight != 1.0 and curve.shape[1] == 6:
        sc = numpy.array(
            [1.0, 1.0, 1.0, velocity_weight, velocity_weight, velocity_weight]
        )
        curve = curve * sc
        points = points * sc
    _, idx = cKDTree(curve).query(points, k=1)
    return curve_t[idx]


def _fit_one_pass_backend(
    particles_cart,
    tp_assign,
    tp_nodes,
    tp_grid,
    prog_at_fn,
    order,
    s_user_mean,
    s_user_cov,
    smoothing_factor=1.0,
):
    """Backend (jax/torch) counterpart of :func:`_fit_one_pass`.

    Mirrors the numpy body but keeps the track/covariance as backend arrays,
    differentiable in the particle values: the offsets, binned mean/cov, the
    per-coordinate smoothing splines and the PSD-projected covariance all flow
    from the backend ``particles_cart``. The structural inputs (``tp_assign``,
    the bin ``counts``, the progenitor curve) stay numpy and enter as frozen
    constants. Tiny-negative variances the numpy path lets go NaN (then masks)
    are clamped at zero here (a no-op on every real >=2-count bin) so reverse-
    mode AD is not NaN-poisoned.
    """
    xp = get_namespace(particles_cart)
    dev = device_of(particles_cart)

    prog_at_particles = prog_at_fn(tp_assign)  # backend curve stays differentiable
    if not is_backend_array(prog_at_particles):
        prog_at_particles = asarray_on_device(xp, prog_at_particles, dev)
    offsets = particles_cart - prog_at_particles

    means, covs, counts = _bin_by_tp(tp_assign, offsets, tp_nodes)
    counts_b = asarray_on_device(xp, counts.astype(float), dev)
    per_coord_sigma = xp.sqrt(xp.clip(xp.einsum("mii->mi", covs), 0.0, None))
    sigma_of_mean = per_coord_sigma / xp.sqrt(xp.clip(counts_b[:, None], 1.0, None))
    sigma_of_mean = xp.where(counts_b[:, None] > 1.0, sigma_of_mean, float("nan"))

    eff_s_mean = []
    offset_splines = []
    for i in range(6):
        spl, es = _smooth_series(
            tp_nodes,
            means[:, i],
            sigma_of_mean[:, i],
            s_user=s_user_mean[i],
            smoothing_factor=smoothing_factor,
        )
        offset_splines.append(spl)
        eff_s_mean.append(es)
    offset_fine = xp.stack([spl(tp_grid) for spl in offset_splines], axis=-1)

    prog_on_grid = prog_at_fn(tp_grid)  # backend curve stays differentiable
    if not is_backend_array(prog_on_grid):
        prog_on_grid = asarray_on_device(xp, prog_on_grid, dev)
    track_fine = prog_on_grid + offset_fine

    eff_s_cov = []
    cov_xyz = None
    if order >= 2:
        entries = {}
        cov_idx = 0
        for a in range(6):
            for b in range(a, 6):
                vals = covs[:, a, b]
                diag_a = per_coord_sigma[:, a] ** 2
                diag_b = per_coord_sigma[:, b] ** 2
                sigma_c = xp.sqrt(
                    xp.clip(
                        (diag_a * diag_b + vals**2) / xp.clip(counts_b, 2.0, None),
                        0.0,
                        None,
                    )
                )
                sigma_c = xp.where(counts_b > 1.0, sigma_c, float("nan"))
                spl, es = _smooth_series(
                    tp_nodes,
                    vals,
                    sigma_c,
                    s_user=s_user_cov[cov_idx],
                    smoothing_factor=smoothing_factor,
                )
                eff_s_cov.append(es)
                cov_idx += 1
                entries[(a, b)] = spl(tp_grid)
        # Symmetric (ninterp, 6, 6) built functionally (no in-place assignment).
        rows = [
            xp.stack([entries[(min(a, b), max(a, b))] for b in range(6)], axis=-1)
            for a in range(6)
        ]
        cov_fine = xp.stack(rows, axis=-2)
        cov_fine = xp.nan_to_num(cov_fine, nan=0.0, posinf=0.0, neginf=0.0)
        cov_xyz = psd_project(cov_fine)

    return (
        track_fine[:, 0:3],
        track_fine[:, 3:6],
        cov_xyz,
        eff_s_mean + eff_s_cov,
    )


def _fit_one_pass(
    particles_cart,
    tp_assign,
    tp_nodes,
    tp_grid,
    prog_at_fn,
    order,
    s_user_mean,
    s_user_cov,
    smoothing_factor=1.0,
):
    """One pass of the offset-from-progenitor smoothing fit.

    Bins particle offsets by ``tp_assign`` onto ``tp_nodes``, fits a
    smoothing spline through each binned coordinate (and through each
    upper-triangle covariance entry when ``order >= 2``), and reconstructs
    the dense track on ``tp_grid`` by adding the smoothed offsets back to
    the progenitor curve.

    ``smoothing_factor`` (default 1.0) scales the effective ``s`` of every
    spline (mean and covariance) by the same factor; values > 1 force a
    smoother fit when GCV undersmooths.

    Returns ``(track_xyz, track_vxvyvz, cov_xyz_or_None, smoothing_s)``.
    """
    if is_backend_array(particles_cart):
        return _fit_one_pass_backend(
            particles_cart,
            tp_assign,
            tp_nodes,
            tp_grid,
            prog_at_fn,
            order,
            s_user_mean,
            s_user_cov,
            smoothing_factor=smoothing_factor,
        )
    prog_at_particles = prog_at_fn(tp_assign)
    offsets = particles_cart - prog_at_particles

    means, covs, counts = _bin_by_tp(tp_assign, offsets, tp_nodes)
    with numpy.errstate(invalid="ignore"):
        per_coord_sigma = numpy.sqrt(numpy.diagonal(covs, axis1=1, axis2=2))
        sigma_of_mean = per_coord_sigma / numpy.sqrt(numpy.maximum(counts[:, None], 1))
        sigma_of_mean = numpy.where(counts[:, None] > 1, sigma_of_mean, numpy.nan)

    eff_s_mean = []
    offset_splines = []
    for i in range(6):
        spl, es = _smooth_series(
            tp_nodes,
            means[:, i],
            sigma_of_mean[:, i],
            s_user=s_user_mean[i],
            smoothing_factor=smoothing_factor,
        )
        offset_splines.append(spl)
        eff_s_mean.append(es)
    offset_fine = numpy.column_stack([spl(tp_grid) for spl in offset_splines])

    ninterp = len(tp_grid)
    prog_on_grid = prog_at_fn(tp_grid)
    track_fine = prog_on_grid + offset_fine

    eff_s_cov = []
    cov_xyz = None
    if order >= 2:
        cov_fine = numpy.zeros((ninterp, 6, 6))
        cov_idx = 0
        for a in range(6):
            for b in range(a, 6):
                vals = covs[:, a, b]
                diag_a = per_coord_sigma[:, a] ** 2
                diag_b = per_coord_sigma[:, b] ** 2
                with numpy.errstate(invalid="ignore"):
                    sigma_c = numpy.sqrt(
                        (diag_a * diag_b + vals**2) / numpy.maximum(counts, 2)
                    )
                sigma_c = numpy.where(counts > 1, sigma_c, numpy.nan)
                spl, es = _smooth_series(
                    tp_nodes,
                    vals,
                    sigma_c,
                    s_user=s_user_cov[cov_idx],
                    smoothing_factor=smoothing_factor,
                )
                eff_s_cov.append(es)
                cov_idx += 1
                val_fine = spl(tp_grid)
                cov_fine[:, a, b] = val_fine
                cov_fine[:, b, a] = val_fine
        cov_fine = numpy.nan_to_num(cov_fine, nan=0.0, posinf=0.0, neginf=0.0)
        for k in range(ninterp):
            evals, evecs = numpy.linalg.eigh(cov_fine[k])
            evals = numpy.clip(evals, 0.0, None)
            cov_fine[k] = (evecs * evals) @ evecs.T
        cov_xyz = cov_fine

    return track_fine[:, 0:3], track_fine[:, 3:6], cov_xyz, eff_s_mean + eff_s_cov


# ln(lambda') grid of the coarse REML search of the P-spline penalty; lambda' is
# the penalty weight relative to tr(B'WB)/tr(D'D), so the grid is scale-free. At
# 1e4 the fit is already a straight line; larger penalties only cost conditioning.
_PSPLINE_LOG_LAMBDA = numpy.linspace(-8.0, 4.0, 37) * numpy.log(10.0)
_PSPLINE_PROJECT_STEPS = 5
_PSPLINE_REML_STEPS = 8
# the tp=0 end's taper of the particles' weights, as a fraction of the arc span
_PSPLINE_NEAR_TAPER = 1e-3
_PSPLINE_WEIGHT_FLOOR = 1e-6
# the smooth quantiles' kernel width (relative to the rms) and Newton steps
_PSPLINE_QUANTILE_BANDWIDTH = 0.05
_PSPLINE_QUANTILE_STEPS = 20
# smooth walls on the REML criterion at the ends of the penalty grid, instead of
# hard limits (whose clamping kinks the track): height in d REML / d ln lambda,
# width in ln lambda
_PSPLINE_WALL = (10.0, 0.25)
_PSPLINE_SEARCH_BLOCK = 2**23  # (particle, curve sample) pairs per traced search block


def _sorted_quantile(xp, v, q):
    """``numpy.percentile(v, 100 * q)`` (linear) of a 1D ``v`` at a concrete ``q``:
    a static index into ``xp.sort(v)``, so it traces and differentiates."""
    pos = q * (v.shape[0] - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, v.shape[0] - 1)
    vs = xp.sort(v)
    return vs[lo] * (1.0 - (pos - lo)) + vs[hi] * (pos - lo)


def _smooth_quantile(xp, v, q):
    """The ``q``-quantile of a 1D ``v`` from its kernel-smoothed empirical CDF: the
    root ``u`` of ``mean(sigmoid((u - v) / h)) = q``, with ``h`` 5% of the rms of
    ``v``. Smooth in ``v``, unlike an order statistic, whose slope jumps whenever
    two values swap at its rank. Newton steps (each at most ``h``) from
    :func:`_sorted_quantile`."""
    h = _PSPLINE_QUANTILE_BANDWIDTH * xp.sqrt(xp.mean(v * v))
    h = xp.where(h > 0.0, h, 1.0)
    u = stop_gradient(_sorted_quantile(xp, v, q))
    for _ in range(_PSPLINE_QUANTILE_STEPS):
        # 1 / (1 + exp((v - u) / h)), whose exp overflows (NaN gradient) far out
        s = 0.5 - 0.5 * xp.tanh(0.5 * (v - u) / h)
        fp = xp.mean(s * (1.0 - s)) / h
        step = (xp.mean(s) - q) / xp.where(fp > 0.0, fp, 1.0)
        u = u - xp.clip(step, -h, h)
    return u


def _closest_sample(xp, pts, metric, c_nodes):
    """Index of the closest of the curve samples ``c_nodes`` (M, D) to each of
    ``pts`` (N, D), with per-coordinate weights ``metric``: a k-d tree on concrete
    values, else a dense search over blocks of particles (bounded memory under a
    trace). Structural: nothing differentiates through it."""
    m, p, c = stop_gradient(metric), stop_gradient(pts), stop_gradient(c_nodes)
    if not under_trace(m, p, c):
        sq = numpy.sqrt(as_numpy(m))
        idx = cKDTree(as_numpy(c) * sq).query(as_numpy(p) * sq, k=1)[1]
        return asarray_on_device(xp, idx, device_of(c) if xp is not numpy else None)
    # |p - c|^2 without the per-particle |p|^2, which does not change the argmin
    cm, cc = c * m, xp.sum(m * c * c, axis=-1)
    nb = max(1, _PSPLINE_SEARCH_BLOCK // c.shape[0])
    idx = [
        xp.argmin(cc[None, :] - 2.0 * xp.einsum("ni,mi->nm", p[i : i + nb], cm), axis=1)
        for i in range(0, p.shape[0], nb)
    ]
    concat = getattr(xp, "concat", None) or xp.concatenate
    return idx[0] if len(idx) == 1 else concat(idx)


def _project_onto_curve(xp, pts, metric, curve, t_nodes, c_nodes, t_lo, t_hi, dt):
    """Closest point ``t_i = argmin_t |p_i - c(t)|`` (per-coordinate weights
    ``metric``) on the smooth curve ``curve(t, nu)``, sampled as ``c_nodes`` at
    ``t_nodes``: start at the closest sample (structural), then Newton steps on
    the curve, each capped at the sample spacing ``dt``, with ``t`` clamped to
    ``[t_lo, t_hi]``. The minimizer does not depend on which sample the search
    starts from, so ``t_i`` is smooth in the particle and the curve, and the
    unrolled steps differentiate to the implicit-function derivative."""
    t = xp.take(t_nodes, _closest_sample(xp, pts, metric, c_nodes), axis=0)
    for _ in range(_PSPLINE_PROJECT_STEPS):
        r = curve(t, 0) - pts
        c1 = curve(t, 1)
        g1 = xp.sum(metric * r * c1, axis=-1)
        g2 = xp.sum(metric * (c1 * c1 + r * curve(t, 2)), axis=-1)
        step = xp.where(g2 > 0.0, g1 / xp.where(g2 > 0.0, g2, 1.0), xp.sign(g1) * dt)
        t = xp.clip(t - xp.clip(step, -dt, dt), t_lo, t_hi)
    return t


def _pspline_fit(xp, B, w, y, P, lam_rel, smoothing_factor):
    """Weighted cubic P-spline fit of the offsets ``y`` (N, 6) on the basis ``B``
    (N, K) with the second-difference penalty ``P`` (K, K), one penalty per
    coordinate.

    ``lam_rel`` (6,) fixes the penalties relative to ``tr(B'WB)/tr(P)``; ``None``
    maximizes each coordinate's restricted likelihood (REML; GCV undersmooths
    where the particles are sparse): a coarse grid, then Newton steps on the
    closed-form ``d REML / d log lambda`` (and its derivative), both on
    stop-gradient data, then one more step on the live data, which leaves the
    converged value in place and carries the implicit derivative of the chosen
    penalty. Returns ``(coefficients (6, K), lam_rel used (6,))``.
    """
    K = B.shape[1]
    concat = getattr(xp, "concat", None) or xp.concatenate
    eye = asarray_on_device(xp, numpy.eye(K), device_of(B))

    def data(B, w, y):
        Bw = B * w[:, None]
        BtWB = xp.matmul(Bw.T, B)
        # a 1e-12 ridge keeps the system invertible when the particles do not
        # fix the penalty's null space (e.g., all at one tp)
        BtWB = BtWB + (1e-12 * xp.sum(BtWB * eye) / K) * eye
        scale = xp.sum(BtWB * eye) / xp.sum(P * eye)
        return B, w, y.T, BtWB, xp.matmul(y.T, Bw), scale

    def solve(d, lam, extra):
        # A = B'WB + lam P for each lam (..., 6), and A^-1 [extra | B'Wy]
        A = d[3] + lam[..., None, None] * P
        shp = tuple(A.shape[:-2])
        rhs = concat(
            [xp.broadcast_to(c, shp + (K, K)) for c in extra]
            + [xp.broadcast_to(d[4][..., None], shp + (K, 1))],
            axis=-1,
        )
        return A, xp.linalg.solve(A, rhs)

    def dreml(d, ell):
        # F = d REML / d log lam and dF/d log lam, in closed form from
        # A^-1 [P | B'Wy] = [R | s], with u = R s and D = RSS + lam s.Ps:
        # F = (n-2)/2 lam s.Ps / D - (K-2)/2 + lam tr(R) / 2,
        # F' = (n-2)/2 [(lam s.Ps - 2 lam^2 u.Ps) / D - (lam s.Ps / D)^2]
        #      + (lam tr(R) - lam^2 tr(RR)) / 2
        lam = xp.exp(ell) * d[5]
        _, X = solve(d, lam, [P])
        R, s = X[..., :K], X[..., -1]
        resid = d[2] - xp.matmul(s, d[0].T)
        Ps = xp.einsum("kl,...l->...k", P, s)
        sPs = xp.sum(s * Ps, axis=-1)
        uPs = xp.sum(xp.einsum("...kl,...l->...k", R, s) * Ps, axis=-1)
        D = xp.clip(xp.sum(d[1] * resid * resid, axis=-1) + lam * sPs, 1e-300, None)
        trR = xp.sum(R * eye, axis=(-2, -1))
        trRR = xp.einsum("...kl,...lk->...", R, R)
        nm2 = xp.sum(d[1]) - 2.0
        r1 = lam * sPs / D
        f = 0.5 * nm2 * r1 - 0.5 * (K - 2) + 0.5 * lam * trR
        fp = 0.5 * nm2 * (r1 - 2.0 * lam * lam * uPs / D - r1 * r1) + 0.5 * (
            lam * trR - lam * lam * trRR
        )
        # the walls' slopes (see wall below)
        sh = 1.0 / (1.0 + xp.exp((hi_g - ell) / wall_w))
        sl = 1.0 / (1.0 + xp.exp((ell - lo_g) / wall_w))
        f = f + wall_k * (sh - sl)
        fp = fp + wall_k / wall_w * (sh * (1.0 - sh) + sl * (1.0 - sl))
        return f, fp

    lo_g, hi_g = float(_PSPLINE_LOG_LAMBDA[0]), float(_PSPLINE_LOG_LAMBDA[-1])
    wall_k, wall_w = _PSPLINE_WALL

    def wall(ell):
        # REML's smooth walls beyond the grid's ends: softplus ramps
        return (
            wall_k
            * wall_w
            * (
                xp.log1p(xp.exp((ell - hi_g) / wall_w))
                + xp.log1p(xp.exp((lo_g - ell) / wall_w))
            )
        )

    live = data(B, w, y)
    if lam_rel is None:
        sg = data(stop_gradient(B), stop_gradient(w), stop_gradient(y))
        grid = asarray_on_device(xp, _PSPLINE_LOG_LAMBDA, device_of(B))
        # floats: dynamo under a CUDA default device mis-traces numpy's -
        dl = float(_PSPLINE_LOG_LAMBDA[1]) - float(_PSPLINE_LOG_LAMBDA[0])
        # coarse grid: the bracketing node of each coordinate, with the residuals
        # as quadratic forms in the coefficients (no N-sized work)
        lam_g = xp.broadcast_to(xp.exp(grid)[:, None] * sg[5], (grid.shape[0], 6))
        A_g, X_g = solve(sg, lam_g, [])
        # D = RSS + lam s.Ps = y'Wy - s.B'Wy at the solution of A s = B'Wy
        D_g = xp.sum(sg[1] * sg[2] * sg[2], axis=-1) - xp.sum(
            X_g[..., -1] * sg[4], axis=-1
        )
        reml = (
            0.5 * (xp.sum(sg[1]) - 2.0) * xp.log(xp.clip(D_g, 1e-300, None))
            - 0.5 * (K - 2) * xp.log(lam_g)
            + 0.5 * xp.linalg.slogdet(A_g)[1]
            + wall(grid)[:, None]
        )
        ell0 = xp.take(grid, xp.argmin(reml, axis=0), axis=0)  # (6,)
        lo, hi = ell0 - dl, ell0 + dl
        ell = ell0
        for _ in range(_PSPLINE_REML_STEPS):
            f, fp = dreml(sg, ell)
            step = xp.where(fp > 0.0, f / xp.where(fp > 0.0, fp, 1.0), xp.sign(f) * dl)
            ell = xp.clip(ell - xp.clip(step, -0.5 * dl, 0.5 * dl), lo, hi)
        # one more step on the live data: the value stays at the converged root, and
        # the derivative is the implicit one, d ell = -(dF/d data) / F'
        _, fp = dreml(sg, ell)
        interior = (ell > lo) & (ell < hi) & (fp > 0.0)
        ell = xp.where(
            interior, ell - dreml(live, ell)[0] / xp.where(interior, fp, 1.0), ell
        )
        lam_rel = xp.exp(ell)
    lam_rel = lam_rel * float(smoothing_factor)
    return solve(live, lam_rel * live[5], [])[1][..., -1], lam_rel


def _fit_track_pspline(
    xv_particles,
    prog_cart,
    track_t_grid,
    arm_sign,
    ninterp,
    ntp,
    smoothing,
    smoothing_factor,
    niter,
    order,
    velocity_weight,
    tp_max=None,
):
    """The ``method='pspline'`` reconstruction: smooth in its inputs, the same
    eagerly (numpy, jax, torch) and traced (``jax.jit``, ``torch.compile``).

    Every particle is projected onto the progenitor's orbit continuously
    (:func:`_project_onto_curve`), its offset from that point is fit with a
    weighted cubic P-spline in ``tp`` (:func:`_pspline_fit`, REML penalty per
    coordinate), and the covariance is the basis-weighted residual scatter
    (PSD by construction). The binned method's discrete steps have smooth
    counterparts: ``velocity_weight='auto'`` weights the inner half of the
    probe projection with a smooth step at the median ``|tp|``, particles
    projected onto the far end of the searched arc are tapered out over
    ``1-2e-3`` of its span (and those clamped at ``tp=0`` over ``1e-3`` of it),
    and the fit range is trimmed to the 99th
    percentile of ``|tp|``. Only the starting sample of each projection and
    the coarse REML node are structural. Shapes are static: the default
    ``ntp`` is computed from all ``N`` particles.

    The fit range is data-dependent, so the track is returned on the
    normalized grid ``[0, 1]`` (leading) or ``[-1, 0]`` (trailing) together
    with ``tp_unit``: ``tp = grid * tp_unit``.
    """
    ref = xv_particles if is_backend_array(xv_particles) else prog_cart
    xp = get_namespace(ref)
    dev = device_of(ref) if xp is not numpy else None
    track_t_grid = numpy.asarray(track_t_grid, dtype=float)
    prog_cart = asarray_on_device(xp, prog_cart, dev)
    xv_particles = asarray_on_device(xp, xv_particles, dev)
    n_part = xv_particles.shape[1]
    R_p, vR_p, vT_p, z_p, vz_p, phi_p = (xv_particles[k] for k in range(6))
    x_p, y_p, z_pc = coords.cyl_to_rect(R_p, phi_p, z_p)
    vx_p, vy_p, vz_pc = coords.cyl_to_rect_vec(vR_p, vT_p, vz_p, phi_p)
    pts = xp.stack([x_p, y_p, z_pc, vx_p, vy_p, vz_pc], axis=-1)  # (N, 6)

    # the arm of the progenitor's orbit, and the smooth curve through the orbit
    arm = numpy.flatnonzero((track_t_grid * arm_sign) >= 0)
    t_all = asarray_on_device(xp, track_t_grid, dev)
    t_arm_lo, t_arm_hi = float(track_t_grid[arm[0]]), float(track_t_grid[arm[-1]])
    dt_curve = float(numpy.max(numpy.diff(track_t_grid)))
    if xp is numpy:
        # the six coordinates as one spline: one evaluation per call
        prog_spline = interpolate.make_interp_spline(track_t_grid, prog_cart, k=3)
    else:
        prog_spline = Spline1D(track_t_grid, prog_cart, k=3)

    def prog_at(t, nu=0):
        return prog_spline(t, nu=nu)

    def project(metric, curve, c_nd):
        # the closest point on the whole orbit: a particle closest to the other
        # arm is at tp=0 of this one, where it is tapered out, also when this
        # arm's arc passes it again further on (a wrapped particle)
        t = _project_onto_curve(
            xp,
            pts,
            metric,
            curve,
            t_all,
            c_nd,
            float(track_t_grid[0]),
            float(track_t_grid[-1]),
            dt_curve,
        )
        return arm_sign * xp.clip(arm_sign * t, 0.0, None)

    ones3 = asarray_on_device(xp, numpy.ones(3), dev)
    if isinstance(velocity_weight, str):
        if velocity_weight != "auto":
            raise ValueError(
                f"velocity_weight= must be a float or 'auto', got {velocity_weight!r}"
            )
        vw = 1.0
        if n_part >= 20:
            # sigma_pos / sigma_vel of the inner half of a weight-1 probe projection
            # (a smooth step at the median |tp|), clipped to [0.1, 10]
            metric1 = asarray_on_device(xp, numpy.ones(6), dev)
            tpr = project(metric1, prog_at, prog_cart)
            off = pts - prog_at(tpr)
            a = xp.abs(tpr)
            med = _smooth_quantile(xp, a, 0.5)
            u = 0.5 * (1.0 + xp.tanh((med - a) / (0.2 * med + 1e-300)))
            sp2 = xp.sum(u * xp.sum(off[:, :3] ** 2, axis=-1))
            sv2 = xp.sum(u * xp.sum(off[:, 3:] ** 2, axis=-1))
            ratio = xp.sqrt(sp2 / xp.where(sv2 > 0.0, sv2, 1.0))
            vw = xp.where(sv2 > 0.0, xp.clip(ratio, 0.1, 10.0), 1.0)
    else:
        vw = float(velocity_weight)
    concat = getattr(xp, "concat", None) or xp.concatenate
    metric = concat([ones3, ones3 * (vw * vw)])

    span = float(track_t_grid[-1] - track_t_grid[0])
    far = t_arm_hi if arm_sign > 0 else t_arm_lo

    def weights(t):
        # taper out particles projected onto either end of the searched arc: the
        # far end (the binned method drops those within 1e-3 of its span) and
        # tp=0, where the particles whose closest point is on the other arm are
        # clamped; the floor keeps the fit defined when every one is tapered out
        x_far = xp.clip(xp.abs(t - far) / (1e-3 * span) - 1.0, 0.0, 1.0)
        x_near = xp.clip(xp.abs(t) / (_PSPLINE_NEAR_TAPER * span), 0.0, 1.0)
        taper = 1.0
        for x in (x_far, x_near):
            taper = taper * (x * x * x * (10.0 - 15.0 * x + 6.0 * x * x))
        return taper, _PSPLINE_WEIGHT_FLOOR + (1.0 - _PSPLINE_WEIGHT_FLOOR) * taper

    t = project(metric, prog_at, prog_cart)
    taper, wts = weights(t)
    if not under_trace(t):
        _warn_tp_gap(as_numpy(stop_gradient(t))[as_numpy(stop_gradient(taper)) > 0.0])

    if ntp is None:
        max_ntp = max(201, int(abs(t_arm_hi - t_arm_lo) / 0.1))
        ntp = int(max(21, min(max_ntp, round(math.sqrt(n_part)))))
    ntp = int(ntp)
    K = ntp + 2  # cubic B-splines centred on nodes -1 .. ntp: a partition of unity
    centers = asarray_on_device(xp, numpy.arange(-1.0, ntp + 1.0), dev)
    D2 = numpy.diff(numpy.eye(K), n=2, axis=0)
    P = asarray_on_device(xp, D2.T @ D2, dev)
    g_lo = 0.0 if arm_sign > 0 else -1.0
    g_grid = numpy.linspace(g_lo, g_lo + 1.0, ninterp)
    pos_grid = asarray_on_device(xp, (g_grid - g_lo) * (ntp - 1), dev)
    Bg = cubic_bspline_kernel(xp, pos_grid[:, None] - centers[None, :])  # (ninterp, K)

    if smoothing is None:
        lam_user = None
    else:
        lam_user = xp.reshape(
            asarray_on_device(
                xp,
                smoothing
                if is_backend_array(smoothing)
                else numpy.asarray(smoothing, dtype=float),
                dev,
            ),
            (-1,),
        )
        if lam_user.shape[0] == 1:
            lam_user = lam_user * asarray_on_device(xp, numpy.ones(6), dev)
        elif lam_user.shape[0] != 6:
            raise ValueError(
                "smoothing= for method='pspline' is a float or the 6 relative "
                "penalty weights in a pspline track's smoothing_s, got "
                f"{lam_user.shape[0]} values"
            )

    for it in range(niter + 1):
        if it > 0:
            # reassign to the closest point on the current track, continued past
            # its fitted range by the orbit (where its offset spline has decayed
            # to zero), so particles beyond its end are not clamped onto it
            t = project(metric, curve, curve(t_all))
            wts = weights(t)[1]
        if tp_max is None:
            # trim to the 99th percentile of |tp| (tapered particles count at 0)
            tp_unit = _smooth_quantile(xp, arm_sign * t * wts, 0.99)
            tp_unit = xp.where(tp_unit > 1e-12, tp_unit, abs(far))
        else:
            tp_unit = tp_max
        pos = (t / tp_unit - g_lo) * (ntp - 1)
        B = cubic_bspline_kernel(xp, pos[:, None] - centers[None, :])  # (N, K)
        coef, lam_used = _pspline_fit(
            xp, B, wts, pts - prog_at(t), P, lam_user, smoothing_factor
        )
        tp_out = asarray_on_device(xp, g_grid, dev) * tp_unit
        track = prog_at(tp_out) + xp.matmul(Bg, coef.T)
        if it < niter:
            scale_k = (ntp - 1) / tp_unit

            def curve(tq, nu=0, coef=coef, tp_unit=tp_unit, scale_k=scale_k):
                pq = (tq / tp_unit - g_lo) * (ntp - 1)
                Bq = cubic_bspline_kernel(xp, pq[:, None] - centers[None, :], nu=nu)
                return prog_at(tq, nu) + xp.matmul(Bq, coef.T) * scale_k**nu

    cov = None
    if order >= 2:
        # basis-weighted residual scatter at the nodes, then the basis-weighted
        # mean at tp: non-negative weights, so PSD by construction
        resid = pts - prog_at(t) - xp.matmul(B, coef.T)
        Bw = B * wts[:, None]
        outer = xp.reshape(resid[:, :, None] * resid[:, None, :], (-1, 36))
        cov_node = (
            xp.reshape(xp.matmul(Bw.T, outer), (-1, 6, 6))
            / xp.clip(xp.sum(Bw, axis=0), 1.0, None)[:, None, None]
        )
        cov = xp.einsum("gk,kij->gij", Bg, cov_node)
    particles = None if under_trace(xv_particles) else as_numpy(xv_particles).copy()
    return {
        "tp_grid": g_grid,
        "tp_unit": tp_unit,
        "track_xyz": track[:, :3],
        "track_vxvyvz": track[:, 3:],
        "cov_xyz": cov,
        "smoothing_s": lam_used,
        "particles": particles,
    }


def _fit_track_from_particles(
    xv_particles,
    track_prog_cart,
    track_t_grid,
    arm_sign=1,
    ntp=None,
    ninterp=1001,
    smoothing=None,
    smoothing_factor=1.0,
    niter=0,
    order=2,
    velocity_weight="auto",
    prog_orbit=None,
    method="pspline",
    tp_max=None,
):
    """Run the full closest-point projection + offset smoothing fit.

    Returns the precomputed-track state needed by :class:`StreamTrack`:
    a dict with keys ``tp_grid``, ``track_xyz``, ``track_vxvyvz``,
    ``cov_xyz`` (None for ``order=1``), ``smoothing_s``, and ``particles``
    (the raw ``xv`` array). ``smoothing_factor`` (>0) scales every
    spline's effective ``s`` after GCV / explicit-s choice.

    ``velocity_weight`` (float or ``'auto'``, default ``'auto'``): scale
    velocity components in the 6D distance during closest-point search.
    Values > 1 make velocity matches more important than position
    matches — useful when the progenitor orbit revisits regions of
    phase space (e.g., near apocenter under strong perturbations). When
    ``'auto'`` (the default), runs a probe pass with weight 1, computes
    σ_pos and σ_vel from the inner half of particles (where the
    assignment is unambiguous), and uses ``σ_pos / σ_vel`` (clipped to
    ``[0.1, 10]``) as the weight for the actual fit. The auto value
    typically lands at ~2–3 for both clean and perturbed streams. Pass
    ``1.0`` for the legacy unweighted natural-units metric.

    ``method`` (``'pspline'``, default, or ``'binned'``): ``'pspline'`` is
    :func:`_fit_track_pspline`, smooth in its inputs and the same eagerly and
    traced; a traced fit always uses it. Its dict also has ``tp_unit``.

    ``tp_max`` (float, optional): the track's extent ``|tp|`` along the arm,
    instead of the 99th percentile of the particles' ``|tp|``.
    """
    track_t_grid = numpy.asarray(track_t_grid, dtype=float)
    # A backend progenitor curve stays a differentiable backend array (track =
    # prog + offset flows d(track)/d(progenitor)); a numpy view drives the
    # structural closest-point / velocity-weight probe.
    if is_backend_array(track_prog_cart):
        prog_cart = track_prog_cart
    else:
        prog_cart = numpy.asarray(track_prog_cart, dtype=float)
    arm_sign = int(numpy.sign(arm_sign)) or 1
    ninterp = int(ninterp)
    order = int(order)

    if method not in ("binned", "pspline"):
        raise ValueError(f"method= must be 'binned' or 'pspline', got {method!r}")
    if tp_max is not None and not (
        under_trace(tp_max) or requires_backend_grad(tp_max)
    ):
        tp_max = float(as_numpy(tp_max))
        arm_end = float(track_t_grid[-1] if arm_sign > 0 else -track_t_grid[0])
        if not 0.0 < tp_max <= arm_end:
            raise ValueError(
                f"tp_max= must be in (0, {arm_end:g}], the reference orbit's "
                f"extent along the arm, got {tp_max:g}"
            )
    # The binned reconstruction (cKDTree, make_smoothing_spline, boolean masks,
    # percentiles) needs concrete values, so a traced fit (jax.jit, jax.grad,
    # torch.compile) is always the pspline one. EITHER input may carry the trace:
    # a potential-parameter gradient traces the curve, a progenitor-mass gradient
    # only the particles.
    if method == "pspline" or under_trace(prog_cart, xv_particles):
        return _fit_track_pspline(
            xv_particles,
            prog_cart,
            track_t_grid,
            arm_sign,
            ninterp,
            ntp,
            smoothing,
            smoothing_factor,
            niter,
            order,
            velocity_weight,
            tp_max,
        )
    prog_cart_np = as_numpy(prog_cart)

    if is_backend_array(prog_cart):
        # Backend progenitor curve: differentiable cubic interpolation so the
        # fitted track carries d(track)/d(progenitor). not-a-knot BC matches
        # InterpolatedUnivariateSpline (natural diverges ~1e-6 at the ends).
        # A backend prog_cart is an explicit differentiability request, so it
        # takes precedence over the prog_orbit numpy-interpolation reuse.
        xpp = get_namespace(prog_cart)
        devp = device_of(prog_cart)
        prog_spline = Spline1D(track_t_grid, prog_cart, k=3)

        def _prog_at(tp):
            return prog_spline(asarray_on_device(xpp, numpy.atleast_1d(tp), devp))
    elif prog_orbit is not None:
        # Reuse the Orbit's internal interpolation directly — the orbit
        # has already been integrated densely on track_t_grid.
        def _prog_at(tp):
            tp = numpy.atleast_1d(tp)
            return numpy.column_stack(
                to_host(
                    [
                        prog_orbit.x(tp),
                        prog_orbit.y(tp),
                        prog_orbit.z(tp, _stored=True),
                        prog_orbit.vx(tp),
                        prog_orbit.vy(tp),
                        prog_orbit.vz(tp, _stored=True),
                    ]
                )
            )
    else:
        prog_spline = Spline1D(track_t_grid, prog_cart_np, k=3)

        def _prog_at(tp):
            return prog_spline(numpy.atleast_1d(tp))

    # Raw xv snapshot the user can pass back via ``particles=`` to refit
    # at different smoothing without re-sampling the spray DF.
    if not is_backend_array(xv_particles):
        xv_particles = numpy.asarray(xv_particles, dtype=float)
    particles = as_numpy(xv_particles).copy()
    if is_backend_array(xv_particles):
        # Backend (6, N) input: build particles_cart natively so it stays a
        # differentiable backend array (galcencyl_to_galcenrect re-stacks via
        # numpy.column_stack -> numpy; cyl_to_rect(_vec) are backend-agnostic).
        xp = get_namespace(xv_particles)
        R_p, vR_p, vT_p, z_p, vz_p, phi_p = xv_particles
        x_p, y_p, z_pc = coords.cyl_to_rect(R_p, phi_p, z_p)
        vx_p, vy_p, vz_pc = coords.cyl_to_rect_vec(vR_p, vT_p, vz_p, phi_p)
        particles_cart = xp.stack([x_p, y_p, z_pc, vx_p, vy_p, vz_pc], axis=-1)
    else:
        particles_cart = coords.galcencyl_to_galcenrect(*xv_particles)
    # A backend progenitor curve with numpy particles still fits differentiably:
    # promote particles onto the progenitor's backend so d(track)/d(progenitor)
    # flows (numpy particles + numpy prog stays pure numpy -> byte-identical).
    if is_backend_array(prog_cart) and not is_backend_array(particles_cart):
        xpp = get_namespace(prog_cart)
        particles_cart = asarray_on_device(xpp, particles_cart, device_of(prog_cart))
    # Structural steps (closest-point, velocity-weight probe, filters) run on a
    # numpy view; the differentiable track flows from the backend particles_cart.
    pc_np = as_numpy(particles_cart)

    # Normalize smoothing argument into per-spline s values.
    # Length 6 = mean only; length 27 = mean (6) + covariance (21).
    if smoothing is None:
        s_user_mean = [None] * 6
        s_user_cov = [None] * 21
    elif hasattr(smoothing, "__len__") and not isinstance(smoothing, str):
        s_arr = list(smoothing)
        s_user_mean = [None if v is None else float(v) for v in s_arr[:6]]
        s_user_cov = [
            None if v is None else float(v)
            for v in (s_arr[6:27] if len(s_arr) > 6 else [None] * 21)
        ]
    else:
        s_user_mean = [float(smoothing)] * 6
        s_user_cov = [None] * 21

    # Initial assignment: 6D closest point on the whole progenitor orbit; a
    # particle closest to the other arm is at tp=0 of this one, also when this
    # arm's arc passes it again further on (a wrapped particle)
    def on_arm(tp):
        return arm_sign * numpy.clip(arm_sign * tp, 0.0, None)

    # Resolve velocity_weight='auto' from a probe pass. Use the inner-half
    # of particles (smaller |tp_assign|) where the assignment is unambiguous,
    # and set weight = σ_pos / σ_vel (clipped to [0.1, 10]). This makes the
    # 6D metric scale-invariant w.r.t. arbitrary ro/vo choices.
    if isinstance(velocity_weight, str):
        if velocity_weight != "auto":
            raise ValueError(
                f"velocity_weight= must be a float or 'auto', got {velocity_weight!r}"
            )
        probe_tp = on_arm(_closest_point_on_curve(pc_np, prog_cart_np, track_t_grid))
        abs_probe = numpy.abs(probe_tp)
        # With size >= 20 the inner-half (median split) always has at least
        # 10 entries, so we don't need a separate inner_n < 10 fallback.
        if abs_probe.size >= 20 and abs_probe.max() > 0:
            inner = abs_probe <= numpy.median(abs_probe)
            # Closest grid index for each inner particle's tp
            idx_inner = numpy.argmin(
                numpy.abs(track_t_grid[None, :] - probe_tp[inner, None]), axis=1
            )
            prog_at_inner = prog_cart_np[idx_inner]
            dpos = pc_np[inner, :3] - prog_at_inner[:, :3]
            dvel = pc_np[inner, 3:] - prog_at_inner[:, 3:]
            sigma_pos = numpy.sqrt(numpy.mean(numpy.sum(dpos**2, axis=1)))
            sigma_vel = numpy.sqrt(numpy.mean(numpy.sum(dvel**2, axis=1)))
            if sigma_vel > 0:
                # Clip to [0.1, 10] — the upper bound caps pathological
                # high ratios; the lower bound just guards against an
                # ill-conditioned σ_vel estimate. Streams where σ_pos/σ_vel
                # is genuinely below 1 (positions tighter than velocities
                # in natural units) get the value as-is.
                velocity_weight = float(numpy.clip(sigma_pos / sigma_vel, 0.1, 10.0))
            else:
                velocity_weight = 1.0
        else:
            velocity_weight = 1.0

    tp_assign = on_arm(
        _closest_point_on_curve(
            pc_np, prog_cart_np, track_t_grid, velocity_weight=velocity_weight
        )
    )

    # Drop particles whose closest point hit the far boundary of the searched
    # progenitor arc — those are mismatches that would bias the track tips.
    if arm_sign > 0:
        far_edge = track_t_grid[-1]
    else:
        far_edge = track_t_grid[0]
    arc_span = abs(track_t_grid[-1] - track_t_grid[0])
    interior = numpy.abs(tp_assign - far_edge) > 1e-3 * arc_span
    tp_assign = tp_assign[interior]
    particles_cart = particles_cart[interior]  # backend gather (numpy bool mask)
    pc_np = pc_np[interior]

    _warn_tp_gap(tp_assign)

    # Trim the public tp grid to the percentile range where the binned data
    # supports a fit (outliers at extreme |tp| produce sparse boundary bins).
    trim_percentile = 99.0

    def _trim_grid(tp_assign_arr):
        if tp_max is not None:
            return (0.0, tp_max) if arm_sign > 0 else (-tp_max, 0.0)
        if arm_sign > 0:
            tp_lo_ = 0.0
            tp_hi_ = float(numpy.percentile(tp_assign_arr, trim_percentile))
        else:
            tp_hi_ = 0.0
            tp_lo_ = float(numpy.percentile(tp_assign_arr, 100.0 - trim_percentile))
        if tp_hi_ - tp_lo_ < 1e-12:
            tp_lo_ = float(track_t_grid[0])
            tp_hi_ = float(track_t_grid[-1])
        return tp_lo_, tp_hi_

    tp_lo, tp_hi = _trim_grid(tp_assign)
    tp_grid = numpy.linspace(tp_lo, tp_hi, ninterp)

    # Binning nodes. Default: ~sqrt(N), clipped to [21, max_ntp].
    # The ceiling scales with the arc span so longer streams can afford
    # finer binning — one knot every ~0.1 internal time units (≈3.6 Myr
    # at the galpy reference scale), with a floor of 201.
    n_part = pc_np.shape[0]
    if ntp is None:
        max_ntp = max(201, int(abs(tp_hi - tp_lo) / 0.1))
        ntp = int(max(21, min(max_ntp, round(numpy.sqrt(n_part)))))
    ntp_int = int(ntp)
    tp_nodes = numpy.linspace(tp_lo, tp_hi, ntp_int)

    track_xyz = None
    track_vxvyvz = None
    cov_xyz = None
    smoothing_s = None
    for it in range(niter + 1):
        track_xyz, track_vxvyvz, cov_xyz, smoothing_s = _fit_one_pass(
            particles_cart,
            tp_assign,
            tp_nodes,
            tp_grid,
            _prog_at,
            order,
            s_user_mean,
            s_user_cov,
            smoothing_factor=smoothing_factor,
        )
        if it < niter:
            track_cart = numpy.column_stack(
                [as_numpy(track_xyz), as_numpy(track_vxvyvz)]
            )
            tp_assign = _closest_point_on_curve(
                pc_np,
                track_cart,
                tp_grid,
                velocity_weight=velocity_weight,
            )
            # Re-trim tp_grid / tp_nodes from the new assignment. This lets
            # iteration usefully shrink the public range when outliers
            # collapse onto the bulk; without this, the smoothed track
            # extrapolates past the new particle support and can produce
            # phantom kinks worse than the unfit baseline.
            tp_lo, tp_hi = _trim_grid(tp_assign)
            tp_grid = numpy.linspace(tp_lo, tp_hi, ninterp)
            tp_nodes = numpy.linspace(tp_lo, tp_hi, ntp_int)

    return {
        "tp_grid": tp_grid,
        "track_xyz": track_xyz,
        "track_vxvyvz": track_vxvyvz,
        "cov_xyz": cov_xyz,
        "smoothing_s": smoothing_s,
        "particles": particles,
    }


class StreamTrack:
    """Smooth phase-space track for a single arm of a stream.

    A StreamTrack holds a smooth mean curve (and optional covariance) in
    galactocentric Cartesian phase space, parameterized by an affine curve
    parameter ``tp``. The class is a pure precomputed-track container —
    accessors evaluate the stored splines and ``cov(basis=...)`` transforms
    the stored covariance into other bases via analytical Jacobians. The
    fitting pipeline (closest-point + offset smoothing) is provided by the
    :meth:`from_particles` classmethod.

    The semantics of ``tp`` are set at construction via ``parameter_kind``:

    * ``"time"`` (default): astropy ``Quantity`` inputs to accessors are
      parsed via ``conversion.parse_time``. Used by the streamspraydf
      pipeline, where ``tp=0`` is the progenitor today, ``tp>0`` is future
      (leading arm), ``tp<0`` is past (trailing arm).
    * ``"angle"``: parsed via ``conversion.parse_angle``. The natural
      choice for streamdf-style tracks indexed by an angle along the
      stream.
    * ``None``: pass-through; useful for any other custom curve parameter.

    Accessors and :meth:`cov` return ``NaN`` for ``tp`` values outside the
    track's valid range (rather than silent cubic-spline extrapolation).
    For an array ``tp``, only the offending entries are NaN.

    Attributes
    ----------
    particles : ndarray of shape (6, N), or absent
        Present-day phase space ``(R, vR, vT, z, vz, phi)`` of the
        particles the track was fit to, in the layout that
        :meth:`from_particles` accepts and ``streamspraydf.streamTrack``
        returns from its ``particles=`` knob. Available only on tracks
        built via :meth:`from_particles` (the
        :meth:`streamspraydf.streamTrack
        <galpy.df.streamspraydf.streamTrack>` path); absent on tracks
        constructed directly from precomputed splines via
        :meth:`__init__`. Useful for re-fitting at different smoothing /
        iteration settings without re-sampling the spray DF.
    """

    def __init__(
        self,
        tp_grid,
        track_xyz,
        track_vxvyvz,
        cov_xyz=None,
        custom_sky_transform=None,
        parameter_kind="time",
        ro=None,
        vo=None,
        zo=None,
        solarmotion=None,
        tp_scale=None,
    ):
        """Build a StreamTrack from a precomputed smooth track.

        Parameters
        ----------
        tp_grid : array, shape (N,)
            Affine curve parameter samples. Must be strictly monotonic.
        track_xyz : array, shape (N, 3)
            Galactocentric Cartesian positions ``(x, y, z)`` on ``tp_grid``,
            in galpy internal length units.
        track_vxvyvz : array, shape (N, 3)
            Galactocentric Cartesian velocities ``(vx, vy, vz)`` on
            ``tp_grid``, in galpy internal velocity units.
        cov_xyz : array, shape (N, 6, 6), optional
            Galactocentric Cartesian covariance ``(x, y, z, vx, vy, vz)``
            on ``tp_grid`` (internal units). Required for :meth:`cov` and
            for the ``spread`` band in :meth:`plot`. ``None`` (default) ⇒
            no covariance support.
        custom_sky_transform : array, shape (3, 3), optional
            Rotation from equatorial to a custom ``(phi1, phi2)`` sky
            frame. Enables the ``phi1``/``phi2``/``pmphi1``/``pmphi2``
            accessors and ``cov(basis="customsky")``.
        parameter_kind : {"time", "angle", None}, optional
            How astropy ``Quantity`` inputs to accessors are interpreted
            (see class docstring). Default ``"time"``.
        ro : float or Quantity, optional
            Distance scale (kpc). When omitted, falls back to the
            ``normalization.ro`` config value and physical-units output is
            off by default (``_roSet=False``); when set explicitly,
            physical-units output is on by default. Mirrors ``Orbit``.
        vo : float or Quantity, optional
            Circular velocity scale (km/s). Same semantics as ``ro``.
        zo : float or Quantity, optional
            Sun's height above the midplane (kpc). Default 0.0208, as ``Orbit``.
        solarmotion : str, numpy.ndarray or Quantity, optional
            ``'hogg'``, ``'dehnen'``, ``'schoenrich'``, or ``[-U, V, W]``
            in km/s. Default ``'schoenrich'``, as ``Orbit``.
        """
        # The parameter axis (tp_grid) is structural geometry and always stays
        # numpy; the track/cov values are stored natively so a backend (jax/torch)
        # track flows through the accessors differentiably. The numpy branch is
        # byte-identical to the pre-backend body.
        self._backend = is_backend_array(track_xyz)
        # tp_scale (jit): tp_grid is a CONCRETE NORMALIZED axis (e.g. [0,1]) and the
        # physical parameter is tp = tp_grid * tp_scale, with tp_scale a (traced)
        # scalar. This keeps the cubic-spline geometry concrete under jax.jit (the
        # spline matrix is assembled in numpy) while the physical extent stays
        # data-dependent + differentiable. tp_scale=None -> tp_grid IS physical
        # (eager, byte-identical).
        self._tp_scale = tp_scale
        self._tp_grid = numpy.asarray(tp_grid, dtype=float).copy()
        if self._backend:
            self._name = name_of_namespace(get_namespace(track_xyz))
            self._track_xyz = track_xyz
            self._track_vxvyvz = track_vxvyvz
            self._cov_xyz = cov_xyz
        else:
            # a numpy track: read any (forced-backend) inputs on the host
            self._track_xyz = numpy.asarray(to_host(track_xyz), dtype=float).copy()
            self._track_vxvyvz = numpy.asarray(
                to_host(track_vxvyvz), dtype=float
            ).copy()
            self._cov_xyz = (
                None
                if cov_xyz is None
                else numpy.asarray(to_host(cov_xyz), dtype=float).copy()
            )
        self._ninterp = len(self._tp_grid)
        self.custom_sky_transform = custom_sky_transform
        if parameter_kind not in ("time", "angle", None):
            raise ValueError(
                f"parameter_kind must be 'time', 'angle', or None; "
                f"got {parameter_kind!r}"
            )
        self._parameter_kind = parameter_kind
        # Mirror Orbit's pattern (Orbits.py:600-611): roSet/voSet are
        # derived from whether ``ro``/``vo`` were explicitly passed; an
        # unset scale falls back to the config default with the matching
        # ``_*Set`` flag turned off.
        if ro is None:
            self._ro = config.__config__.getfloat("normalization", "ro")
            self._roSet = False
        else:
            self._ro = conversion.parse_length_kpc(ro)
            self._roSet = True
        if vo is None:
            self._vo = config.__config__.getfloat("normalization", "vo")
            self._voSet = False
        else:
            self._vo = conversion.parse_velocity_kms(vo)
            self._voSet = True
        # Orbit's defaults
        self._zo = conversion.parse_length_kpc(0.0208 if zo is None else zo)
        self._solarmotion = Orbit._parse_solarmotion(solarmotion)

        # Cubic-spline interpolators on the 6D track (mean only — cov() is
        # interpolated linearly entry-by-entry for cheap PSD enforcement). The
        # backend path builds in-backend cubic coefficient tables (differentiable
        # in the track values); the numpy path keeps the scipy splines verbatim.
        if self._backend:
            xp = get_namespace(track_xyz)
            track6 = xp.stack(
                [
                    track_xyz[:, 0],
                    track_xyz[:, 1],
                    track_xyz[:, 2],
                    track_vxvyvz[:, 0],
                    track_vxvyvz[:, 1],
                    track_vxvyvz[:, 2],
                ],
                axis=-1,
            )  # (N, 6)
            # One VECTOR-VALUED spline over the shared tp grid rather than six
            # per-column ones, so the numpy and backend paths are the same
            # object and the same call below. Spline1D defaults to not-a-knot,
            # which is what numpy's InterpolatedUnivariateSpline uses (natural
            # diverges by ~1e-6 in the end intervals).
            self._cart_spline = Spline1D(self._tp_grid, track6, k=3)
        else:
            track_fine = numpy.column_stack([self._track_xyz, self._track_vxvyvz])
            self._cart_spline = Spline1D(self._tp_grid, track_fine, k=3)

    # -----------------------------------------------------------------
    # Particle-fit constructor (the streamspraydf pipeline)
    # -----------------------------------------------------------------
    @classmethod
    def from_particles(
        cls,
        xv_particles,
        track_prog_cart,
        track_t_grid,
        arm_sign=1,
        ntp=None,
        ninterp=1001,
        smoothing=None,
        smoothing_factor=1.0,
        niter=0,
        order=2,
        velocity_weight="auto",
        prog_orbit=None,
        custom_sky_transform=None,
        ro=None,
        vo=None,
        zo=None,
        solarmotion=None,
        tp_scale=None,
        method="pspline",
        tp_max=None,
    ):
        """Build a StreamTrack by fitting a smooth curve to stream particles.

        Projects each particle onto the closest point of a finely-sampled
        progenitor orbit, fits the offsets from those points as smooth
        functions of the progenitor time ``tp`` (and, for ``order=2``, the
        scatter about them), and reconstructs the dense track by adding the
        smoothed offsets back to the progenitor orbit. The ``tp`` parameter
        is interpreted as a galpy time, suitable for spraydf models.

        After the fit, ``inst.particles`` holds the raw ``xv`` array the
        fit saw and ``inst.smoothing_s`` holds the smoothing it used (see
        ``method``), which can be passed back as ``smoothing`` in a
        subsequent call to reproduce the same smoothness without re-running
        the selection.

        Parameters
        ----------
        xv_particles : array, shape (6, N)
            Present-day phase space ``(R, vR, vT, z, vz, phi)`` of stream
            particles in galpy internal units.
        track_prog_cart : array, shape (M, 6)
            Finely-sampled progenitor phase space ``(x, y, z, vx, vy, vz)``
            at the times in ``track_t_grid``. Must cover both sides of
            ``tp=0``.
        track_t_grid : array, shape (M,)
            The dense time grid on which ``track_prog_cart`` is evaluated.
        arm_sign : int, optional
            ``+1`` for leading arm (``tp >= 0``), ``-1`` for trailing
            (``tp <= 0``).
        ntp : int, optional
            Number of spline nodes (``'pspline'``) or bins (``'binned'``).
            Default ``sqrt(N)`` with a floor of 21 and a ceiling that scales
            with the arc span (at least 201; larger for long streams).
        ninterp : int, optional
            Resolution of the fine ``tp`` grid. Default 1001.
        smoothing : None, float, or array-like, optional
            ``None`` (default) chooses the smoothing from the data, by
            restricted maximum likelihood (``'pspline'``) or generalized
            cross-validation (``'binned'``). Otherwise, for ``'pspline'``: a
            float or 6 per-coordinate penalty weights relative to the data
            term; for ``'binned'``: a float ``s`` for the 6 mean splines, or
            6 (mean) or 27 (mean + covariance) per-spline ``s`` values.
            A previous track's ``smoothing_s`` reproduces its smoothness.
        smoothing_factor : float, optional
            Multiplier applied to the smoothing after automatic (or explicit)
            selection: the penalty weights for ``'pspline'``, every spline's
            effective ``s`` for ``'binned'``. Values > 1 force a smoother
            fit, values < 1 a rougher one. Default 1.0.
            For an interactive smoothing sweep, save ``track.particles``
            from the first call and pass it back as ``particles=`` to
            subsequent ``streamspraydf.streamTrack`` calls — only the
            cheap re-fit step runs, the orbit-integration sample is
            reused.
        niter : int, optional
            Iterations beyond the initial fit. Each iteration reassigns
            particles to the closest point on the current track.
        order : int, optional
            ``1`` = mean only, ``2`` = mean + covariance.
        velocity_weight : float or ``'auto'``, optional
            Multiplicative weight applied to velocity components when
            computing 6D distances in the closest-point projection.
            Default ``'auto'`` learns the weight from the inner-half
            particle dispersion (``σ_pos / σ_vel``, clipped to
            ``[0.1, 10]``); see ``streamspraydf.streamTrack`` for
            motivation. Pass ``1.0`` for the legacy unweighted metric.
        custom_sky_transform : array, shape (3, 3), optional
            Rotation from equatorial to a custom sky frame. Forwarded to
            the base ``__init__``.
        ro : float or Quantity, optional
            Distance scale (kpc). Default ``None``: the configuration's, with
            physical output off, as ``Orbit``. ``streamspraydf.streamTrack``
            passes the progenitor's ``ro``, ``vo``, ``zo`` and ``solarmotion``.
        vo : float or Quantity, optional
            Velocity scale (km/s). Default ``None``, as for ``ro``.
        zo : float or Quantity, optional
            Sun's height above the midplane (kpc). Default 0.0208, as ``Orbit``.
        solarmotion : str, numpy.ndarray or Quantity, optional
            ``'hogg'``, ``'dehnen'``, ``'schoenrich'``, or ``[-U, V, W]``
            in km/s. Default ``'schoenrich'``, as ``Orbit``.
        method : {'pspline', 'binned'}, optional
            ``'pspline'`` (default) projects each particle continuously onto
            the progenitor orbit and fits its offsets with a weighted cubic
            P-spline in ``tp`` (a REML penalty per coordinate), so the track
            is a smooth function of the particles and the progenitor, and is
            the same eagerly and under ``jax.jit`` / ``torch.compile``.
            ``'binned'`` assigns each particle to the closest sample of the
            progenitor orbit, bins the offsets in ``tp`` and smooths the bin
            means; it is not smooth in its inputs, so a traced fit always
            uses ``'pspline'``.
        tp_max : float or Quantity, optional
            The track's extent along the arm: ``0 <= tp <= tp_max`` (leading)
            or ``-tp_max <= tp <= 0`` (trailing), at most the arm of
            ``track_t_grid``. Default ``None``: the 99th percentile of the
            particles' ``|tp|``, which moves with the particles; a fixed
            ``tp_max`` keeps the track's extent fixed as a model's parameters
            change, and can reach a stream's farthest data (where few
            particles do, the fit there follows its smoothing).
        """
        if tp_max is not None:
            tp_max = conversion.parse_time(
                tp_max,
                ro=config.__config__.getfloat("normalization", "ro")
                if ro is None
                else conversion.parse_length_kpc(ro),
                vo=config.__config__.getfloat("normalization", "vo")
                if vo is None
                else conversion.parse_velocity_kms(vo),
            )
            if tp_scale is not None:
                # (on a normalized track_t_grid)
                tp_max = tp_max / tp_scale
        fit = _fit_track_from_particles(
            xv_particles,
            track_prog_cart,
            track_t_grid,
            arm_sign=arm_sign,
            ntp=ntp,
            ninterp=ninterp,
            smoothing=smoothing,
            smoothing_factor=smoothing_factor,
            niter=niter,
            order=order,
            velocity_weight=velocity_weight,
            prog_orbit=prog_orbit,
            method=method,
            tp_max=tp_max,
        )
        tp_grid = fit["tp_grid"]
        if fit.get("tp_unit") is not None:
            # pspline: a normalized grid and its data-dependent unit, which stays a
            # scale only when traced or differentiated (else the axis is numpy)
            unit = fit["tp_unit"] if tp_scale is None else fit["tp_unit"] * tp_scale
            if under_trace(unit) or requires_backend_grad(unit):
                tp_scale = unit
            else:
                tp_grid, tp_scale = tp_grid * float(as_numpy(unit)), None
        inst = cls(
            tp_grid=tp_grid,
            track_xyz=fit["track_xyz"],
            track_vxvyvz=fit["track_vxvyvz"],
            cov_xyz=fit["cov_xyz"],
            custom_sky_transform=custom_sky_transform,
            parameter_kind="time",
            ro=ro,
            vo=vo,
            zo=zo,
            solarmotion=solarmotion,
            tp_scale=tp_scale,
        )
        # Fitter outputs callers may want: the raw (xv, dt) sample the fit
        # saw, and the effective per-spline ``s`` values for reuse.
        inst.particles = fit["particles"]
        inst.smoothing_s = fit["smoothing_s"]
        return inst

    # -----------------------------------------------------------------
    # Public evaluation
    # -----------------------------------------------------------------
    def tp_grid(self):
        """Return the fine tp grid on which the track is stored."""
        if self._tp_scale is None:
            return self._tp_grid.copy()
        grid = self._tp_grid
        if is_backend_array(self._tp_scale):  # torch: ndarray * Tensor raises
            grid = asarray_on_device(
                get_namespace(self._tp_scale), grid, device_of(self._tp_scale)
            )
        return grid * self._tp_scale  # normalized axis -> physical

    def _tp_query_axis(self, tp, xp, dev):
        """``(tp_b, in_range, tp_physical)`` for an accessor's backend query axis.

        A backend ``tp`` stays ON the backend: ``numpy.asarray`` drops a tracer,
        so the accessors could not be differentiated w.r.t. the query point. The
        range mask is a plain comparison, so it needs no numpy round-trip either.
        """
        if is_backend_array(tp):
            tp_b = xp.reshape(tp, (-1,))
        else:
            tp_b = asarray_on_device(
                xp, numpy.atleast_1d(numpy.asarray(tp, dtype=float)), dev
            )
        tp_phys = tp_b  # pre-normalization, for the cov Jacobian
        if self._tp_scale is not None:
            tp_b = tp_b / self._tp_scale  # physical -> normalized (traced)
        in_range = (tp_b >= self._tp_grid[0]) & (tp_b <= self._tp_grid[-1])
        return tp_b, in_range, tp_phys

    def _in_range(self, tp_arr):
        """Boolean mask over ``tp_arr`` for entries inside the track's
        valid ``tp`` range. Out-of-range tps get NaN accessor / cov
        outputs rather than silent cubic-spline extrapolation."""
        return (tp_arr >= self._tp_grid[0]) & (tp_arr <= self._tp_grid[-1])

    def _eval_cart(self, tp):
        # (6, len); out-of-range tps are NaN, not silent cubic extrapolation
        if self._backend:
            xp = get_namespace(self._track_xyz)
            dev = device_of(self._track_xyz)
            tp_b, in_range, _ = self._tp_query_axis(tp, xp, dev)
            vals = self._cart_spline(tp_b)  # (len, 6)
            return xp.where(in_range[None, :], xp.matrix_transpose(vals), float("nan"))
        tp_arr = numpy.atleast_1d(tp)
        in_range = self._in_range(tp_arr)
        return numpy.where(in_range[None, :], self._cart_spline(tp_arr).T, numpy.nan)

    def _maybe_scalar(self, tp, arr):
        if numpy.isscalar(tp) or (hasattr(tp, "ndim") and tp.ndim == 0):
            return arr[0]
        return arr

    def _parse_tp(self, tp):
        if self._parameter_kind == "time":
            return conversion.parse_time(tp, ro=self._ro, vo=self._vo)
        if self._parameter_kind == "angle":
            return conversion.parse_angle(tp)
        # Pass-through for callers that use a custom non-physical parameter.
        return tp

    def _cart_eval(self, idx, tp):
        # Out-of-range tps return NaN (not silent cubic-spline extrapolation).
        # Array tps get NaNs only at the offending entries.
        if self._backend:
            xp = get_namespace(self._track_xyz)
            dev = device_of(self._track_xyz)
            tp_b, in_range, _ = self._tp_query_axis(tp, xp, dev)
            val = xp.where(in_range, self._cart_spline(tp_b)[..., idx], float("nan"))
            return self._maybe_scalar(tp, val)
        tp_arr = numpy.atleast_1d(tp)
        in_range = self._in_range(tp_arr)
        val = numpy.where(in_range, self._cart_spline(tp_arr)[..., idx], numpy.nan)
        return self._maybe_scalar(tp, val)

    @physical_conversion("position", pop=True)
    def x(self, tp, **kwargs):
        """Galactocentric Cartesian x along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Galactocentric Cartesian x in kpc when physical-units output
            is on, in galpy internal units otherwise.
        """
        tp = self._parse_tp(tp)
        return self._cart_eval(0, tp)

    @physical_conversion("position", pop=True)
    def y(self, tp, **kwargs):
        """Galactocentric Cartesian y along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Galactocentric Cartesian y in kpc when physical-units output
            is on, in galpy internal units otherwise.
        """
        tp = self._parse_tp(tp)
        return self._cart_eval(1, tp)

    @physical_conversion("position", pop=True)
    def z(self, tp, **kwargs):
        """Galactocentric Cartesian z along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Galactocentric Cartesian z in kpc when physical-units output
            is on, in galpy internal units otherwise.
        """
        tp = self._parse_tp(tp)
        return self._cart_eval(2, tp)

    @physical_conversion("velocity", pop=True)
    def vx(self, tp, **kwargs):
        """Galactocentric Cartesian vx along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Galactocentric Cartesian vx in km/s when physical-units output
            is on, in galpy internal units otherwise.
        """
        tp = self._parse_tp(tp)
        return self._cart_eval(3, tp)

    @physical_conversion("velocity", pop=True)
    def vy(self, tp, **kwargs):
        """Galactocentric Cartesian vy along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Galactocentric Cartesian vy in km/s when physical-units output
            is on, in galpy internal units otherwise.
        """
        tp = self._parse_tp(tp)
        return self._cart_eval(4, tp)

    @physical_conversion("velocity", pop=True)
    def vz(self, tp, **kwargs):
        """Galactocentric Cartesian vz along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Galactocentric Cartesian vz in km/s when physical-units output
            is on, in galpy internal units otherwise.
        """
        tp = self._parse_tp(tp)
        return self._cart_eval(5, tp)

    def _cyl_at(self, tp):
        """Return (R, vR, vT, z, vz, phi) along the track (internal units)."""
        # no numpy.atleast_1d here: _eval_cart normalises the query axis itself,
        # and converting first would drop a traced tp
        xyz = self._eval_cart(tp)  # (6, len)
        x, y, zc, vxc, vyc, vzc = xyz
        R, phi, zcyl = coords.rect_to_cyl(x, y, zc)
        vR, vT, vz = coords.rect_to_cyl_vec(vxc, vyc, vzc, R, phi, zcyl, cyl=True)
        return R, vR, vT, zcyl, vz, phi

    @physical_conversion("position", pop=True)
    def R(self, tp, **kwargs):
        """Galactocentric cylindrical radius R along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Galactocentric cylindrical radius in kpc when physical-units
            output is on, in galpy internal units otherwise.
        """
        tp = self._parse_tp(tp)
        R, _, _, _, _, _ = self._cyl_at(tp)
        return self._maybe_scalar(tp, R)

    @physical_conversion("velocity", pop=True)
    def vR(self, tp, **kwargs):
        """Galactocentric cylindrical radial velocity vR along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Cylindrical radial velocity in km/s when physical-units output
            is on, in galpy internal units otherwise.
        """
        tp = self._parse_tp(tp)
        _, vR, _, _, _, _ = self._cyl_at(tp)
        return self._maybe_scalar(tp, vR)

    @physical_conversion("velocity", pop=True)
    def vT(self, tp, **kwargs):
        """Galactocentric cylindrical tangential velocity vT along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Cylindrical tangential velocity in km/s when physical-units
            output is on, in galpy internal units otherwise.
        """
        tp = self._parse_tp(tp)
        _, _, vT, _, _, _ = self._cyl_at(tp)
        return self._maybe_scalar(tp, vT)

    @physical_conversion("angle", pop=True)
    def phi(self, tp, **kwargs):
        """Galactocentric cylindrical azimuth phi along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Cylindrical azimuth in radians (galpy convention; ``phi``
            stays in radians whether physical-units output is on or off).
        """
        tp = self._parse_tp(tp)
        _, _, _, _, _, phi = self._cyl_at(tp)
        return self._maybe_scalar(tp, phi)

    def __call__(self, tp):
        """Return ``(R, vR, vT, z, vz, phi)`` stacked along the track at ``tp``.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.

        Returns
        -------
        numpy.ndarray
            Shape ``(6,)`` for scalar ``tp``, ``(6, len(tp))`` for array
            ``tp``. Always in galpy internal units (no per-call physical
            override on ``__call__``)."""
        tp = self._parse_tp(tp)
        cols = self._cyl_at(tp)
        bk = tuple(c for c in cols if is_backend_array(c))
        if bk:  # stacked on the backend
            out = namespace_from_arrays(bk).stack(co_like(*cols), axis=0)
        else:
            out = numpy.array(cols)
        if numpy.isscalar(tp) or (hasattr(tp, "ndim") and tp.ndim == 0):
            return out[:, 0]
        return out

    # -----------------------------------------------------------------
    # Heliocentric coordinate accessors
    # -----------------------------------------------------------------
    def _helio_xv(self, tp):
        """Compute heliocentric XYZ, vxvyvz at tp using ro/vo/zo/solarmotion."""
        xyzvxyz = self._eval_cart(tp)  # (6, len); _eval_cart normalises the axis
        zo_kpc = self._zo
        xyz_helio = coords.galcenrect_to_XYZ(
            xyzvxyz[0] * self._ro,
            xyzvxyz[1] * self._ro,
            xyzvxyz[2] * self._ro,
            Xsun=self._ro,
            Zsun=zo_kpc,
        )
        vxyz_helio = coords.galcenrect_to_vxvyvz(
            xyzvxyz[3] * self._vo,
            xyzvxyz[4] * self._vo,
            xyzvxyz[5] * self._vo,
            vsun=self._get_vsun_kms(),
            Xsun=self._ro,
            Zsun=zo_kpc,
        )
        return (
            xyz_helio[..., 0],
            xyz_helio[..., 1],
            xyz_helio[..., 2],
            vxyz_helio[..., 0],
            vxyz_helio[..., 1],
            vxyz_helio[..., 2],
        )

    def _get_vsun_kms(self):
        sm = numpy.asarray(self._solarmotion, dtype=float)
        return [sm[0], self._vo + sm[1], sm[2]]

    def _vrpmllpmbb(self, tp):
        X, Y, Z, vX, vY, vZ = self._helio_xv(tp)
        lbd = coords.XYZ_to_lbd(X, Y, Z, degree=True)
        vrpmllpmbb = coords.vxvyvz_to_vrpmllpmbb(
            vX, vY, vZ, lbd[:, 0], lbd[:, 1], lbd[:, 2], degree=True
        )
        return lbd, vrpmllpmbb

    @physical_conversion("angle_deg", pop=True)
    def ra(self, tp, **kwargs):
        """Equatorial right ascension along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Right ascension in degrees.
        """
        tp = self._parse_tp(tp)
        ra_dec = self._radec_internal(tp)
        return self._maybe_scalar(tp, ra_dec[:, 0])

    @physical_conversion("angle_deg", pop=True)
    def dec(self, tp, **kwargs):
        """Equatorial declination along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Declination in degrees.
        """
        tp = self._parse_tp(tp)
        ra_dec = self._radec_internal(tp)
        return self._maybe_scalar(tp, ra_dec[:, 1])

    @physical_conversion("angle_deg", pop=True)
    def ll(self, tp, **kwargs):
        """Galactic longitude along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Galactic longitude ``l`` in degrees.
        """
        tp = self._parse_tp(tp)
        X, Y, Z, _, _, _ = self._helio_xv(tp)
        lbd = coords.XYZ_to_lbd(X, Y, Z, degree=True)
        return self._maybe_scalar(tp, lbd[:, 0])

    @physical_conversion("angle_deg", pop=True)
    def bb(self, tp, **kwargs):
        """Galactic latitude along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Galactic latitude ``b`` in degrees.
        """
        tp = self._parse_tp(tp)
        X, Y, Z, _, _, _ = self._helio_xv(tp)
        lbd = coords.XYZ_to_lbd(X, Y, Z, degree=True)
        return self._maybe_scalar(tp, lbd[:, 1])

    @physical_conversion("position_kpc", pop=True)
    def dist(self, tp, **kwargs):
        """Heliocentric distance along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Heliocentric distance in kpc.
        """
        tp = self._parse_tp(tp)
        X, Y, Z, _, _, _ = self._helio_xv(tp)
        lbd = coords.XYZ_to_lbd(X, Y, Z, degree=True)
        return self._maybe_scalar(tp, lbd[:, 2])

    @physical_conversion("proper-motion_masyr", pop=True)
    def pmra(self, tp, **kwargs):
        """Proper motion in right ascension along the track, multiplied by
        ``cos(dec)``.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            ``pmra * cos(dec)`` in mas/yr.
        """
        tp = self._parse_tp(tp)
        pmrapmdec = self._pmrapmdec_internal(tp)
        return self._maybe_scalar(tp, pmrapmdec[:, 0])

    @physical_conversion("proper-motion_masyr", pop=True)
    def pmdec(self, tp, **kwargs):
        """Proper motion in declination along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            ``pmdec`` in mas/yr.
        """
        tp = self._parse_tp(tp)
        pmrapmdec = self._pmrapmdec_internal(tp)
        return self._maybe_scalar(tp, pmrapmdec[:, 1])

    @physical_conversion("proper-motion_masyr", pop=True)
    def pmll(self, tp, **kwargs):
        """Proper motion in Galactic longitude along the track, multiplied
        by ``cos(b)``.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            ``pmll * cos(b)`` in mas/yr.
        """
        tp = self._parse_tp(tp)
        _, vrpmllpmbb = self._vrpmllpmbb(tp)
        return self._maybe_scalar(tp, vrpmllpmbb[:, 1])

    @physical_conversion("proper-motion_masyr", pop=True)
    def pmbb(self, tp, **kwargs):
        """Proper motion in Galactic latitude along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            ``pmbb`` in mas/yr.
        """
        tp = self._parse_tp(tp)
        _, vrpmllpmbb = self._vrpmllpmbb(tp)
        return self._maybe_scalar(tp, vrpmllpmbb[:, 2])

    @physical_conversion("velocity_kms", pop=True)
    def vlos(self, tp, **kwargs):
        """Heliocentric line-of-sight (radial) velocity along the track.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Line-of-sight velocity in km/s.
        """
        tp = self._parse_tp(tp)
        _, vrpmllpmbb = self._vrpmllpmbb(tp)
        return self._maybe_scalar(tp, vrpmllpmbb[:, 0])

    # -----------------------------------------------------------------
    # Custom sky frame (requires ``custom_sky_transform`` to be set)
    # -----------------------------------------------------------------
    @property
    def custom_sky_transform(self):
        """3x3 rotation matrix from (ra, dec) to the custom sky frame, or
        None. Settable post-construction: assigning a new matrix updates
        the frame used by the ``phi1``/``phi2``/``pmphi1``/``pmphi2``
        accessors and by ``plot``/``cov`` in the ``customsky`` basis."""
        return self._custom_sky_transform

    @custom_sky_transform.setter
    def custom_sky_transform(self, T):
        if T is None or is_backend_array(T):  # a backend T stays on it
            self._custom_sky_transform = T
        else:
            self._custom_sky_transform = numpy.asarray(T, dtype=float)

    def _require_custom(self):
        if self._custom_sky_transform is None:
            raise RuntimeError(
                "custom_sky_transform was not set at track construction; "
                "the phi1/phi2/pmphi1/pmphi2 accessors require a rotation "
                "matrix (3x3) from (ra, dec) to the custom sky frame. "
                "See galpy.util.coords.align_to_orbit for a helper that "
                "builds one from a progenitor Orbit. You can also assign "
                "to the ``custom_sky_transform`` attribute on an existing "
                "track to set or replace the matrix after construction."
            )

    def _radec_internal(self, tp):
        """ra, dec along the track in degrees (no unit attached)."""
        X, Y, Z, _, _, _ = self._helio_xv(tp)
        lbd = coords.XYZ_to_lbd(X, Y, Z, degree=True)
        return coords.lb_to_radec(lbd[:, 0], lbd[:, 1], degree=True)

    def _pmrapmdec_internal(self, tp):
        """pmra, pmdec along the track in mas/yr (no unit attached)."""
        lbd, vrpmllpmbb = self._vrpmllpmbb(tp)
        return coords.pmllpmbb_to_pmrapmdec(
            vrpmllpmbb[:, 1],
            vrpmllpmbb[:, 2],
            lbd[:, 0],
            lbd[:, 1],
            degree=True,
        )

    @physical_conversion("angle_deg", pop=True)
    def phi1(self, tp, **kwargs):
        """Custom-frame longitude ``phi1`` along the track.

        Requires ``custom_sky_transform`` to have been set at construction.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Custom-frame ``phi1`` in degrees.
        """
        self._require_custom()
        tp = self._parse_tp(tp)
        ra_dec = self._radec_internal(tp)
        p12 = coords.radec_to_custom(
            ra_dec[:, 0], ra_dec[:, 1], T=self._custom_sky_transform, degree=True
        )
        return self._maybe_scalar(tp, p12[:, 0])

    @physical_conversion("angle_deg", pop=True)
    def phi2(self, tp, **kwargs):
        """Custom-frame latitude ``phi2`` along the track.

        Requires ``custom_sky_transform`` to have been set at construction.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            Custom-frame ``phi2`` in degrees.
        """
        self._require_custom()
        tp = self._parse_tp(tp)
        ra_dec = self._radec_internal(tp)
        p12 = coords.radec_to_custom(
            ra_dec[:, 0], ra_dec[:, 1], T=self._custom_sky_transform, degree=True
        )
        return self._maybe_scalar(tp, p12[:, 1])

    @physical_conversion("proper-motion_masyr", pop=True)
    def pmphi1(self, tp, **kwargs):
        """Proper motion in custom-frame ``phi1`` along the track,
        multiplied by ``cos(phi2)``.

        Requires ``custom_sky_transform`` to have been set at construction.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            ``pmphi1 * cos(phi2)`` in mas/yr.
        """
        self._require_custom()
        tp = self._parse_tp(tp)
        ra_dec = self._radec_internal(tp)
        pmrapmdec = self._pmrapmdec_internal(tp)
        pm12 = coords.pmrapmdec_to_custom(
            pmrapmdec[:, 0],
            pmrapmdec[:, 1],
            ra_dec[:, 0],
            ra_dec[:, 1],
            T=self._custom_sky_transform,
            degree=True,
        )
        return self._maybe_scalar(tp, pm12[:, 0])

    @physical_conversion("proper-motion_masyr", pop=True)
    def pmphi2(self, tp, **kwargs):
        """Proper motion in custom-frame ``phi2`` along the track.

        Requires ``custom_sky_transform`` to have been set at construction.

        Parameters
        ----------
        tp : float, array, or Quantity
            Curve parameter(s); Quantity inputs are parsed per
            ``parameter_kind``. Out-of-range entries return ``NaN``.
        ro : float or Quantity, optional
            Distance scale (kpc); overrides the stored value.
        vo : float or Quantity, optional
            Velocity scale (km/s); overrides the stored value.
        use_physical : bool, optional
            Override the object-wide physical-units default.
        quantity : bool, optional
            Return an astropy ``Quantity`` if True.

        Returns
        -------
        float, numpy.ndarray, or Quantity
            ``pmphi2`` in mas/yr.
        """
        self._require_custom()
        tp = self._parse_tp(tp)
        ra_dec = self._radec_internal(tp)
        pmrapmdec = self._pmrapmdec_internal(tp)
        pm12 = coords.pmrapmdec_to_custom(
            pmrapmdec[:, 0],
            pmrapmdec[:, 1],
            ra_dec[:, 0],
            ra_dec[:, 1],
            T=self._custom_sky_transform,
            degree=True,
        )
        return self._maybe_scalar(tp, pm12[:, 1])

    # -----------------------------------------------------------------
    # Covariance
    # -----------------------------------------------------------------
    _BASIS_COORDS = {
        "galcenrect": ("x", "y", "z", "vx", "vy", "vz"),
        "galcencyl": ("R", "vR", "vT", "z", "vz", "phi"),
        "sky": ("ra", "dec", "dist", "pmra", "pmdec", "vlos"),
        "galsky": ("ll", "bb", "dist", "pmll", "pmbb", "vlos"),
        "customsky": ("phi1", "phi2", "dist", "pmphi1", "pmphi2", "vlos"),
    }

    def cov(
        self, tp, basis="galcenrect", ro=None, vo=None, use_physical=None, quantity=None
    ):
        """Return the 6x6 covariance matrix of the particle distribution at tp.

        Parameters
        ----------
        tp : float or array
            Progenitor time coordinate(s).
        basis : str, optional
            Output basis for the covariance matrix. One of:
            - ``"galcenrect"`` (default): ``(x, y, z, vx, vy, vz)`` in
              galactocentric Cartesian. Stored natively by the fit.
            - ``"galcencyl"``: ``(R, vR, vT, z, vz, phi)`` galactocentric
              cylindrical.
            - ``"galsky"``: ``(ll, bb, dist, pmll, pmbb, vlos)`` heliocentric
              Galactic sky + distance + kinematics.
            - ``"sky"``: ``(ra, dec, dist, pmra, pmdec, vlos)`` heliocentric
              equatorial sky + distance + kinematics.
            - ``"customsky"``: ``(phi1, phi2, dist, pmphi1, pmphi2, vlos)``
              sky rotated by ``custom_sky_transform``. Requires
              ``custom_sky_transform`` to have been set.
        ro : float or Quantity, optional
            Distance scale for physical-units output (overrides the stored
            value). Mirrors the per-call override on the mean accessors.
        vo : float or Quantity, optional
            Velocity scale for physical-units output (overrides the stored
            value).
        use_physical : bool, optional
            Override the object-wide default (``_roSet`` and ``_voSet``)
            for whether to scale the covariance to physical units. When
            ``False``, the covariance is returned in galpy internal units
            for galactocentric bases; sky bases retain the prior behavior
            of running the Jacobian with the stored ``ro``/``vo`` defaults
            (output remains unitless in the internal sense, useful only
            as a relative shape).
        quantity : bool, optional
            Not supported: a covariance 6x6 has heterogeneous units across
            entries (e.g. kpc² for position-position, kpc·km/s for
            position-velocity, deg² for sky-sky) and can't be wrapped as
            a single astropy ``Quantity``. Passing ``True`` raises
            ``NotImplementedError``.

        Non-galcenrect bases are computed by analytical Jacobian of the
        coord chain evaluated at the track mean (``C' = J · C · Jᵀ``) — no
        finite differences. Pure rotations (e.g. the tangent rotations
        between sky frames) are inverted via transpose; ``lbd↔XYZ`` is a
        non-rotation transform so its 6x6 block is inverted by
        ``numpy.linalg.inv``.

        Units match the mean-track accessors (kpc, km/s, deg, mas/yr)
        when physical output is on; galpy internal units otherwise."""
        if self._cov_xyz is None:
            raise RuntimeError(
                "Covariance was not computed (order < 2). Rebuild with order=2."
            )
        if basis not in self._BASIS_COORDS:
            raise ValueError(
                f"Unknown basis {basis!r}; expected one of {list(self._BASIS_COORDS)}"
            )
        if basis == "customsky":
            self._require_custom()

        if quantity:
            raise NotImplementedError(
                "cov() does not support quantity=True: the 6x6 has "
                "heterogeneous units across rows/columns and can't be "
                "wrapped as a single astropy Quantity."
            )

        # Resolve unit settings (mirrors the @physical_conversion semantics
        # used by the mean accessors, but applied by hand because the
        # decorator scales by a single factor and our entries scale by
        # outer(scale, scale)).
        if use_physical is None:
            use_phys = self._roSet and self._voSet
        else:
            use_phys = bool(use_physical)
        if use_phys:
            ro_use = self._ro if ro is None else conversion.parse_length_kpc(ro)
            vo_use = self._vo if vo is None else conversion.parse_velocity_kms(vo)

        tp = self._parse_tp(tp)
        if self._backend:
            # Backend track: build the (len, 6, 6) covariance functionally with xp
            # ops (differentiable in the stored cov values), entrywise linear
            # interp mirroring the numpy numpy.interp path. Sky-frame bases (which
            # go through the per-point analytical Jacobian on numpy means) are a
            # numpy-only follow-up; only galcenrect is supported here.
            xp = get_namespace(self._cov_xyz)
            dev = device_of(self._cov_xyz)
            tp_b, in_range, tp_for_jac = self._tp_query_axis(tp, xp, dev)
            rows = []
            for a in range(6):
                cols = [
                    xp.where(
                        in_range,
                        interp_linear(xp, self._tp_grid, self._cov_xyz[:, a, b], tp_b),
                        float("nan"),
                    )
                    for b in range(6)
                ]
                rows.append(xp.stack(cols, axis=-1))  # (len, 6)
            out = xp.stack(rows, axis=-2)  # (len, 6, 6)
            if use_phys:
                scale = asarray_on_device(
                    xp,
                    numpy.array([ro_use, ro_use, ro_use, vo_use, vo_use, vo_use]),
                    dev,
                )
                out = out * (scale[:, None] * scale[None, :])  # NaN · scale = NaN
        else:
            tp_arr = numpy.atleast_1d(tp)
            tp_for_jac = tp_arr
            in_range = self._in_range(tp_arr)
            out = numpy.empty((len(tp_arr), 6, 6))
            for a in range(6):
                for b in range(6):
                    vals = numpy.interp(tp_arr, self._tp_grid, self._cov_xyz[:, a, b])
                    out[:, a, b] = numpy.where(in_range, vals, numpy.nan)
            if use_phys:
                scale = numpy.array([ro_use, ro_use, ro_use, vo_use, vo_use, vo_use])
                out = out * numpy.outer(scale, scale)  # NaN · scale = NaN

        if basis != "galcenrect":
            # When use_phys=True we thread the resolved ro/vo through the
            # Jacobian so an override is consistent with the outer-scale.
            # When use_phys=False, we let _analytical_jacobian fall back to
            # its stored-default behavior (self._ro / self._vo) — matching
            # the prior pre-override semantics so callers that relied on
            # cov(basis=...) with _roSet=False keep working.
            jac_ro = ro_use if use_phys else None
            jac_vo = vo_use if use_phys else None
            jac_use_phys = True if use_phys else None
            # ONE batched (len, 6, 6) Jacobian, applied as a single matmul.
            # Every link of the chain broadcasts over the leading tp axis now
            # that galsky_to_sky_jac/sky_to_customsky_jac do (they were the
            # scalar-only pair that used to force a comprehension here -- 834
            # scalar chains per plot(spread=), which is most of the cost of that
            # call under a backend). Out-of-range tp carry NaN in both out and J,
            # and NaN survives the matmul.
            xpJ = get_namespace(out) if self._backend else numpy
            if self._backend:
                # ONE batched (len, 6, 6) Jacobian. Every link of the chain
                # broadcasts over the leading tp axis now that
                # galsky_to_sky_jac/sky_to_customsky_jac do -- they were the
                # scalar-only pair that forced the comprehension below, at 834
                # scalar chains per plot(spread=), which is most of what that
                # call costs under a backend.
                J = self._analytical_jacobian(
                    tp_for_jac, basis, ro=jac_ro, vo=jac_vo, use_physical=jac_use_phys
                )
            else:
                # numpy keeps the per-tp assembly: vectorizing the chain changes
                # the last bits (up to 32 ulps, ~5e-15 relative, from vectorized
                # trig/spline accumulation), and the numpy path stays
                # byte-identical. It also has nothing to gain -- a numpy scalar
                # op is ~0.5 us against jax's ~17 us.
                J = numpy.stack(
                    [
                        self._analytical_jacobian(
                            tp_k, basis, ro=jac_ro, vo=jac_vo, use_physical=jac_use_phys
                        )
                        for tp_k in tp_for_jac
                    ]
                )
            out = J @ out @ xpJ.swapaxes(J, -1, -2)

        if numpy.isscalar(tp) or (hasattr(tp, "ndim") and tp.ndim == 0):
            return out[0]
        return out

    # -----------------------------------------------------------------
    # Analytical-Jacobian evaluator (used by cov(basis=..) and
    # plot(spread=) on non-galcenrect axes).
    # -----------------------------------------------------------------
    def _cart_mean_at(self, tp, ro=None, vo=None, use_physical=None):
        """Mean (x, y, z, vx, vy, vz) at ``tp`` in the track's physical
        state (kpc, km/s when physical is on, else internal), shape (6,).
        The optional ``ro``/``vo``/``use_physical`` kwargs are forwarded to
        the mean accessors so callers can request a specific unit choice."""
        kw = {"quantity": False}
        if use_physical is not None:
            kw["use_physical"] = use_physical
        if ro is not None:
            kw["ro"] = ro
        if vo is not None:
            kw["vo"] = vo
        comps = [
            self.x(tp, **kw),
            self.y(tp, **kw),
            self.z(tp, **kw),
            self.vx(tp, **kw),
            self.vy(tp, **kw),
            self.vz(tp, **kw),
        ]
        # No float(): casting here would sever the trace and the gradient.
        xp = get_namespace(*comps) if self._backend else numpy
        return xp.stack([xp.asarray(c) for c in comps])

    @staticmethod
    def _components(v):
        """Split a coords.* return into components, scalar OR batched.

        Those helpers hand back a tuple (or a (k,) array) for a single point and
        a (N, k) array for a batch of them, and this Jacobian chain runs both
        ways: one point at a time on numpy, all track points at once under a
        backend.
        """
        if isinstance(v, tuple):
            return v
        return tuple(v[..., k] for k in range(numpy.shape(v)[-1]))

    def _analytical_jacobian(self, tp, basis, ro=None, vo=None, use_physical=None):
        """6x6 analytical Jacobian d(basis)/d(galcenrect) at the track mean.

        Chain (each link is a self-contained Jacobian helper in
        :mod:`galpy.util.coords`):

        * ``galcenrect_to_galcencyl_jac`` — closed-form cylindrical change of
          variable.
        * ``galcenrect_to_XYZ_jac`` — galactocentric → heliocentric (block-
          diagonal rotation, parameterised by Xsun/Zsun).
        * ``XYZ_to_lbd_jac`` — heliocentric Cartesian → Galactic spherical
          (analytical inverse of :func:`coords.lbd_to_XYZ_jac`, no LAPACK).
        * ``galsky_to_sky_jac`` — local tangent rotation at the sky point
          mapping (l, b, pmll, pmbb) ↔ (ra, dec, pmra, pmdec).
        * ``sky_to_customsky_jac`` — same rotation form parameterised by
          ``custom_sky_transform``.

        ``ro``/``vo``/``use_physical`` are forwarded to ``_cart_mean_at``
        so the Jacobian is consistent with the unit choice the caller
        used to scale the input covariance.
        """
        mean = self._cart_mean_at(tp, ro=ro, vo=vo, use_physical=use_physical)
        x, y, z, vx, vy, vz = mean

        if basis == "galcencyl":
            return coords.galcenrect_to_galcencyl_jac(x, y, z, vx, vy, vz)

        # Sky bases — chain through heliocentric Galactic Cartesian. Per-call
        # ``ro`` (already resolved to a float by cov()) when supplied, else
        # the stored solar radius.
        if ro is None:
            ro = float(self._ro) if self._ro is not None else 1.0
        else:
            ro = float(ro)
        zo = float(self._zo)
        # (1) galcenrect → heliocentric XYZ.
        J1 = coords.galcenrect_to_XYZ_jac(x, y, z, vx, vy, vz, Xsun=ro, Zsun=zo)
        # Evaluate the mean in heliocentric Cartesian for downstream chains.
        XYZ_mean = coords.galcenrect_to_XYZ(x, y, z, Xsun=ro, Zsun=zo)
        vxyz_mean = coords.galcenrect_to_vxvyvz(vx, vy, vz, Xsun=ro, Zsun=zo)
        # NOT float(): these are the traced state, and casting severs both the
        # trace and the gradient. ro/zo above stay floats -- they are config.
        X, Y, Z = self._components(XYZ_mean)
        vX, vY, vZ = self._components(vxyz_mean)
        # (2) helio_XYZ → galsky. Note: lbd_to_XYZ_jac uses the order
        # (l, b, d, vlos, pmll, pmbb); XYZ_to_lbd_jac inherits that order,
        # so we permute its output to match our galsky basis ordering
        # (l, b, d, pmll, pmbb, vlos).
        J_xyz_to_lbd = coords.XYZ_to_lbd_jac(X, Y, Z, vX, vY, vZ, degree=False)
        xp = get_namespace(J_xyz_to_lbd, J1)
        perm = numpy.array([0, 1, 2, 4, 5, 3])
        P = asarray_on_device(xp, numpy.eye(6)[perm], device_of(J_xyz_to_lbd))
        J_galsky = P @ J_xyz_to_lbd @ J1  # l, b in radians
        if basis == "galsky":
            return coords._scale_angle_rows(xp, J_galsky)

        # (3) galsky → sky. Need (l, b, pmll, pmbb) for the position-vs-PM
        # cross block; recover them from the heliocentric Cartesian state.
        lbd_mean = coords.XYZ_to_lbd(X, Y, Z, degree=False)
        l, b = self._components(lbd_mean)[:2]
        vrpm = coords.vxvyvz_to_vrpmllpmbb(vX, vY, vZ, X, Y, Z, XYZ=True, degree=False)
        pmll, pmbb = self._components(vrpm)[1:3]
        J_galsky_to_sky = coords.galsky_to_sky_jac(l, b, pmll, pmbb, degree=False)
        J_sky = J_galsky_to_sky @ J_galsky  # ra, dec in radians
        if basis == "sky":
            return coords._scale_angle_rows(xp, J_sky)

        # (4) sky → customsky. Need (ra, dec, pmra, pmdec) at the mean for
        # the PM-vs-position cross block.
        radec = coords.lb_to_radec(l, b, degree=False)
        ra, dec_val = self._components(radec)[:2]
        pmrd = coords.pmllpmbb_to_pmrapmdec(pmll, pmbb, l, b, degree=False)
        pmra, pmdec = self._components(pmrd)[:2]
        J_sky_to_cs = coords.sky_to_customsky_jac(
            ra, dec_val, pmra, pmdec, T=self._custom_sky_transform, degree=False
        )
        J_cs = J_sky_to_cs @ J_sky  # phi1, phi2 in radians
        return coords._scale_angle_rows(xp, J_cs)

    # -----------------------------------------------------------------
    # Unit toggles
    # -----------------------------------------------------------------
    def turn_physical_on(self, ro=None, vo=None):
        """Turn on physical-units output.

        Parameters
        ----------
        ro : float or Quantity, optional
            Distance scale (kpc); if given, sets it on the track.
        vo : float or Quantity, optional
            Velocity scale (km/s); if given, sets it on the track.
        """
        if ro is not None:
            self._ro = conversion.parse_length_kpc(ro)
        if vo is not None:
            self._vo = conversion.parse_velocity_kms(vo)
        self._roSet = True
        self._voSet = True

    def turn_physical_off(self):
        """Turn off physical-units output."""
        self._roSet = False
        self._voSet = False

    # -----------------------------------------------------------------
    # Plotting
    # -----------------------------------------------------------------
    # Coord → (basis, index-within-basis) dispatch for plot(spread=),
    # derived from _BASIS_COORDS so the two stay in sync. For names that
    # appear in multiple bases (z/vz in galcenrect+galcencyl; dist/vlos in
    # sky/galsky/customsky), the first-listed basis wins — iterating in
    # reverse and letting dict-comprehension overwrites finalize the
    # mapping yields first-occurrence-wins semantics.
    _COORD_BASIS = {
        name: (basis, i)
        for basis, names in reversed(list(_BASIS_COORDS.items()))
        for i, name in enumerate(names)
    }

    def plot(self, d1="x", d2="y", spread=0, **kwargs):
        """Plot the smooth track in the (d1, d2) plane.

        Parameters
        ----------
        d1, d2 : str
            Coordinate names. Any of: x, y, z, vx, vy, vz, R, vR, vT, phi,
            ra, dec, dist, ll, bb, pmra, pmdec, pmll, pmbb, vlos, plus
            phi1, phi2, pmphi1, pmphi2 if ``custom_sky_transform`` is set.
        spread : float, optional
            If > 0, draw a ±spread·sigma band around the track along
            ``d2`` using the projected covariance. Works for any ``d2``
            that has a basis in :attr:`_COORD_BASIS`. Silently skipped
            for axes outside the dispatch (e.g. ``ll``, ``bb``).
        ro : float or Quantity, optional
            Distance scale to use for the conversion (overrides
            ``self._ro``).
        vo : float or Quantity, optional
            Velocity scale to use for the conversion (overrides
            ``self._vo``).
        use_physical : bool, optional
            Override the object-wide default (set by ``_roSet``/``_voSet``)
            for using physical units in the plot.
        **kwargs
            Passed to matplotlib.pyplot.plot.

        Notes
        -----
        Uses the same physical-unit logic as ``Orbit.plot``: physical
        output is on iff ``_roSet`` and ``_voSet`` are True (or the user
        passes ``use_physical=True``/explicit ``ro=`` / ``vo=``); axis
        labels are picked accordingly.
        """
        # Forward unit knobs through to the accessors and to cov(); both
        # share the same default-resolution semantics (None → fall back to
        # _roSet/_voSet and stored ro/vo) so we don't re-derive that here.
        use_physical = kwargs.pop("use_physical", None)
        ro = kwargs.pop("ro", None)
        vo = kwargs.pop("vo", None)
        access_kw = {"quantity": False}
        if use_physical is not None:
            access_kw["use_physical"] = use_physical
        if ro is not None:
            access_kw["ro"] = ro
        if vo is not None:
            access_kw["vo"] = vo

        tp_lo, tp_hi = self._tp_grid[0], self._tp_grid[-1]
        if self._tp_scale is not None:
            tp_lo, tp_hi = as_numpy(self.tp_grid())[[0, -1]]
        tp = numpy.linspace(tp_lo, tp_hi, self._ninterp)
        # as_numpy: a track carrying a torch graph plots too (detached)
        v1 = numpy.asarray(as_numpy(getattr(self, d1)(tp, **access_kw)))
        v2 = numpy.asarray(as_numpy(getattr(self, d2)(tp, **access_kw)))
        line = pyplot.plot(v1, v2, **kwargs)
        if spread > 0 and self._cov_xyz is not None and d2 in self._COORD_BASIS:
            basis, idx = self._COORD_BASIS[d2]
            cov = as_numpy(  # plot spread band feeds matplotlib -> numpy
                self.cov(
                    tp,
                    basis=basis,
                    ro=ro,
                    vo=vo,
                    use_physical=use_physical,
                )
            )
            s2 = numpy.sqrt(numpy.maximum(cov[:, idx, idx], 0.0))
            color = line[0].get_color() if line else None
            pyplot.fill_between(
                v1,
                v2 - spread * s2,
                v2 + spread * s2,
                alpha=0.2,
                color=color,
            )
        return line


class StreamTrackPair:
    """Container holding leading and trailing :class:`StreamTrack` instances.

    The individual arms are accessible as ``.leading`` and ``.trailing``.
    """

    def __init__(self, leading, trailing):
        self.leading = leading
        self.trailing = trailing

    @property
    def particles(self):
        """Concatenated ``xv`` array from both arms in the leading-first
        order that ``streamspraydf.streamTrack(tail='both', particles=...)``
        expects, so a pair built with ``tail='both'`` can be re-fit at
        different smoothing / iteration settings without re-sampling::

            pair = spdf.streamTrack(n=3000, tail='both')
            pair_smoother = spdf.streamTrack(particles=pair.particles,
                                             tail='both',
                                             smoothing_factor=2.0)

        Available only when the underlying arms were built via
        :meth:`StreamTrack.from_particles` (the ``streamspraydf.streamTrack``
        path); raises ``AttributeError`` otherwise.
        """
        return numpy.hstack([self.leading.particles, self.trailing.particles])

    @property
    def custom_sky_transform(self):
        """3x3 rotation matrix shared by both arms (returns the leading
        arm's). Settable: assigning broadcasts the new matrix to both
        :class:`StreamTrack` instances."""
        return self.leading.custom_sky_transform

    @custom_sky_transform.setter
    def custom_sky_transform(self, T):
        self.leading.custom_sky_transform = T
        self.trailing.custom_sky_transform = T

    def turn_physical_on(self, ro=None, vo=None):
        self.leading.turn_physical_on(ro=ro, vo=vo)
        self.trailing.turn_physical_on(ro=ro, vo=vo)

    def turn_physical_off(self):
        self.leading.turn_physical_off()
        self.trailing.turn_physical_off()

    def plot(self, d1="x", d2="y", spread=0, **kwargs):
        """Plot both arms on the same axes (mirroring ``StreamTrack.plot``).

        Accepts ``ro``/``vo``/``use_physical`` for per-call unit overrides
        like ``Orbit.plot``."""
        return [
            self.leading.plot(d1=d1, d2=d2, spread=spread, **kwargs),
            self.trailing.plot(d1=d1, d2=d2, spread=spread, **kwargs),
        ]

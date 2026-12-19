###############################################################################
# _hermite.py: Hermite interpolants of families of tori with exact slopes at
#   the nodes, shared by the inverse action-angle transformations: a single
#   node with its slope (the one-torus family), the slope at the harmonic
#   or circular edge of a family from the next nodes, and tensor-product
#   Hermite interpolants on rectangular grids in two and three dimensions,
#   quintic in every variable
###############################################################################
import numpy
from scipy.interpolate import CubicSpline

from ..backend import asarray_on_device, device_of, is_backend_array, map_row_chunks
from ..backend._namespaces import (
    as_numpy,
    namespace_from_arrays,
    picklable_state,
    requires_backend_grad,
    restore_state,
    searchsorted,
    stop_gradient,
    under_jax_trace,
    under_trace,
)
from ..backend.interpolate import cubic_spline_coeffs

# the backend reads of many points gather each point's node blocks; they run
# in chunks of at most this many gathered values (about 270 MB in float64), a
# loop (jax.lax.map under a trace) only beyond it
_BK_ROWS = 1 << 25


def cubic_hermite_coeffs(xp, y, d, h):
    """Power-basis coefficients (4, n-1, ...), highest power first, of the cubic
    Hermite interpolant of the values ``y`` and slopes ``d`` (leading axis: the
    n knots, any trailing axes carried) at knots with interval widths ``h`` --
    scipy's ``CubicHermiteSpline(x, y, d, axis=0).c``. Linear in (y, d), so
    differentiable through them and through the knots; ``xp``: the array
    namespace."""
    h = xp.reshape(h, (-1,) + (1,) * (y.ndim - 1))
    y0, y1, d0, d1 = y[:-1], y[1:], d[:-1], d[1:]
    slope = (y1 - y0) / h
    return xp.stack(
        [(d0 + d1 - 2.0 * slope) / h**2, (3.0 * slope - 2.0 * d0 - d1) / h, d0, y0]
    )


def quintic_hermite_coeffs(xp, v, d, a, h):
    """Power-basis coefficients (6, n-1, ...), highest power first, of the C2
    quintic Hermite interpolant of the value ``v``, first ``d`` and second ``a``
    derivative (leading axis: the n knots, any trailing axes carried) at knots
    with interval widths ``h`` -- the piecewise polynomial of scipy's
    ``BPoly.from_derivatives`` from those three constraints, in its
    ``PPoly.from_bernstein_basis`` layout -- from the unit-interval quintic
    through (f, f', f'') at both ends (the most accurate of the forms
    tried). Linear in (v, d, a), so differentiable through them; ``xp``: the
    array namespace."""
    h = xp.reshape(h, (-1,) + (1,) * (v.ndim - 1))
    S = xp.stack([v[:-1], h * d[:-1], h**2 * a[:-1], v[1:], h * d[1:], h**2 * a[1:]])
    Mq = (
        HermiteFamily2D._Mq
        if xp is numpy
        else asarray_on_device(xp, HermiteFamily2D._Mq, device_of(v))
    )
    c = xp.reshape(Mq @ xp.reshape(S, (6, -1)), S.shape)
    return xp.stack([c[k] / h**k for k in range(5, -1, -1)])


def slope_at_zero(js, ys, dys, xp=numpy):
    """Slope at J = 0 of the polynomial with value 0 there and the given
    values and slopes at the two actions js; ys may be 2D with the action
    along the first axis. With xp a jax/torch namespace, ys and dys are its
    arrays and the slope is differentiable in them (and in js)."""
    if xp is numpy:
        ys = numpy.atleast_1d(ys)
        dys = numpy.atleast_1d(dys)
    # quartic c1 J + c2 J^2 + c3 J^3 + c4 J^4 through (y, y') at two actions
    if xp is numpy:
        A = numpy.array(
            [
                [js[0], js[0] ** 2.0, js[0] ** 3.0, js[0] ** 4.0],
                [1.0, 2.0 * js[0], 3.0 * js[0] ** 2.0, 4.0 * js[0] ** 3.0],
                [js[1], js[1] ** 2.0, js[1] ** 3.0, js[1] ** 4.0],
                [1.0, 2.0 * js[1], 3.0 * js[1] ** 2.0, 4.0 * js[1] ** 3.0],
            ]
        )
        b = numpy.array([ys[0], dys[0], ys[1], dys[1]])
        return numpy.linalg.solve(A, b.reshape(4, -1))[0].reshape(numpy.shape(ys[0]))
    js = [
        j if is_backend_array(j) else asarray_on_device(xp, j, device_of(ys))
        for j in (js[0], js[1])
    ]
    one, zero = js[0] ** 0.0, js[0] * 0.0
    A = xp.stack(
        [
            xp.stack([j, j**2.0, j**3.0, j**4.0])
            if row % 2 == 0
            else xp.stack([one + zero * j, 2.0 * j, 3.0 * j**2.0, 4.0 * j**3.0])
            for j in js
            for row in (0, 1)
        ]
    )
    b = xp.stack([ys[0], dys[0], ys[1], dys[1]])
    return xp.reshape(xp.linalg.solve(A, xp.reshape(b, (4, -1)))[0], tuple(ys[0].shape))


def cell_cubic_second(x, y, dy, ii, jj):
    """The second derivative at node ii of the cubic Hermite polynomial
    through the values y and slopes dy at the nodes ii and jj of x (leading
    axis: the nodes); any array namespace"""
    h = x[jj] - x[ii]
    return 6.0 * (y[jj] - y[ii]) / h**2.0 - (4.0 * dy[ii] + 2.0 * dy[jj]) / h


def quintic_hermite_spline(x, y, dy, d2y):
    """The piecewise-quintic Hermite interpolant along the first axis
    through the values y, the slopes dy, and the second derivatives d2y at
    the nodes x (a scipy PPoly): twice continuously differentiable, where a
    cubic Hermite interpolant of the values and slopes is once.  Nodes
    without a second derivative (d2y not finite there; only the first and
    last nodes may be) get that of the cubic Hermite polynomial of their
    one cell, which leaves that cell's interpolant as accurate as a cubic
    Hermite's"""
    from scipy.interpolate import BPoly, PPoly

    y, dy, d2y = (numpy.array(a, dtype="float") for a in (y, dy, d2y))
    for ii, jj in ((0, 1), (-1, -2)):
        if not numpy.all(numpy.isfinite(d2y[ii])):
            d2y[ii] = cell_cubic_second(x, y, dy, ii, jj)
    return PPoly.from_bernstein_basis(
        BPoly.from_derivatives(x, numpy.stack([y, dy, d2y], axis=1))
    )


class LinearHermite:
    """A single node with its slope, as the value and derivative of a
    linear function of the action: the one-torus family."""

    def __init__(self, j0, y0, dy0):
        self._j0, self._y0, self._dy0 = j0, numpy.array(y0), numpy.array(dy0)

    def __call__(self, j):
        j = numpy.asarray(j, dtype="float")
        if j.ndim == 0:
            return self._y0 + self._dy0 * (j - self._j0)
        # an array of actions: one row per action
        return self._y0 + numpy.multiply.outer(j - self._j0, self._dy0)

    def derivative(self):
        return LinearHermite(self._j0, self._dy0, 0.0 * self._dy0)


class HermiteFamily2D:
    """A tensor-product Hermite interpolant on a rectangular grid, quintic
    in both variables, of one table or of a stack of tables on the same
    grid.  The values and the first partials are prescribed at every node
    and reproduced exactly there; the second derivatives in each variable,
    and the mixed partials the tensor product needs, are estimated by
    differentiating cubic splines of the prescribed first partials (and of
    the estimates in turn, one variable at a time), which makes the
    interpolant twice continuously differentiable, so that its first
    partials are continuous across the grid lines together with their own
    derivatives.  Called like a RectBivariateSpline for one value: ip(x,
    y)[0, 0], which is a number for one table and a vector for a stack of
    tables; the derivatives, and many points at once, with ip.points(x, y,
    dx=, dy=), ip.points_dx and ip.points_grad, one row per point."""

    # the coefficient matrices of the unit-interval Hermite polynomials:
    # quintic through (f, f', f'') at both ends, cubic through (f, f')
    _Mq = numpy.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
            [-10.0, -6.0, -1.5, 10.0, -4.0, 0.5],
            [15.0, 8.0, 1.5, -15.0, 7.0, -1.0],
            [-6.0, -3.0, -0.5, 6.0, -3.0, 0.5],
        ]
    )
    _Mc = numpy.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [-3.0, 3.0, -2.0, -1.0],
            [2.0, -2.0, 1.0, 1.0],
        ]
    )

    def __getstate__(self):
        # the namespace by name (pickle cannot store a module), without the
        # device copies of the node data (rebuilt on demand)
        return picklable_state(self, drop=("_c_on",))

    def __setstate__(self, state):
        restore_state(self, state, empty=("_c_on",))

    def __init__(self, x, y, f, fx, fy, nkeep=None):
        # f, fx, fy: (nx, ny) for one table or (nx, ny, k) for a stack of k
        # tables on the same grid, interpolated together; nkeep: None, or
        # (nx, ny) integers, the number of leading tables of the stack that
        # each node keeps: every quantity of a node's tables beyond that
        # number, the prescribed ones and the splines' estimates alike, is
        # set to zero at the node, so that all coefficients of those tables
        # vanish exactly in a cell whose four nodes drop them, with the
        # interpolant as smooth across the cells as without
        self._xp, self._c_on = numpy, {}
        xp = _ns(x, y, f, fx, fy)
        if xp is not numpy:
            return self._init_xp(xp, x, y, f, fx, fy, nkeep=nkeep)
        self._x, self._y = numpy.asarray(x), numpy.asarray(y)
        f, fx, fy = (numpy.asarray(t, dtype="float") for t in (f, fx, fy))
        self._scalar = f.ndim == 2
        if self._scalar:
            f, fx, fy = f[..., None], fx[..., None], fy[..., None]
        k = f.shape[2]
        keep = nkeep is None or numpy.arange(k) < numpy.asarray(nkeep)[..., None]
        f, fx, fy = (numpy.where(keep, t, 0.0) for t in (f, fx, fy))

        def d(tab, axis, nodes):
            return numpy.where(keep, CubicSpline(nodes, tab, axis=axis)(nodes, 1), 0.0)

        fxy, fyy = d(fx, 1, self._y), d(fy, 1, self._y)
        fxx, fxxy, fxyy = d(fx, 0, self._x), d(fxy, 0, self._x), d(fxy, 1, self._y)
        fxxyy = d(fxxy, 1, self._y)
        # the nine quantities of a node, (f, f_x, f_xx) by (as is, d/dy,
        # d^2/dy^2), times the powers of the cells' widths that the
        # unit-interval quintics take: a cell's rows are (f, hx f_x, hx^2
        # f_xx) at x_i then at x_{i+1}, its columns likewise along y
        Q = numpy.stack(
            [
                numpy.stack(t, axis=2)
                for t in ((f, fy, fyy), (fx, fxy, fxyy), (fxx, fxxy, fxxyy))
            ],
            axis=2,
        )
        hx = numpy.diff(self._x)[:, None, None, None] ** numpy.arange(3)[:, None]
        hy = numpy.diff(self._y)[:, None, None] ** numpy.arange(3)
        nx, ny = len(self._x) - 1, len(self._y) - 1
        F = numpy.empty((nx, ny, 6, 6, k))
        for p in (0, 1):
            for q in (0, 1):
                F[:, :, 3 * p : 3 * p + 3, 3 * q : 3 * q + 3] = (
                    Q[p : nx + p, q : ny + q] * (hx * hy)[..., None]
                )
        self._c = numpy.einsum(
            "ab,ijbcK,dc->ijadK", self._Mq, F, self._Mq, optimize=True
        )

    def _init_xp(self, xp, x, y, f, fx, fy, nkeep=None):
        """The construction in jax/torch, all cells at once, differentiable
        in the tables and in the grid (whose L nodes, say, may depend on a
        potential's parameters); the second partials come from not-a-knot
        cubic splines, scipy CubicSpline's default"""
        dev = device_of(x, y, f, fx, fy)
        # (from the knots as given: numpy ones stay values under a trace)
        Dx, Dy = (_knot_slope_matrix(xp, t, dev) for t in (x, y))
        x, y, f, fx, fy = (
            t if is_backend_array(t) else asarray_on_device(xp, t, dev) * 1.0
            for t in (x, y, f, fx, fy)
        )
        self._xp, self._x, self._y = xp, x, y
        self._scalar = f.ndim == 2
        if self._scalar:
            f, fx, fy = f[..., None], fx[..., None], fy[..., None]
        nx, ny, k = f.shape
        if nkeep is None:

            def _kept(t):
                return t

        else:  # as in __init__, a node's tables beyond nkeep are zero
            nkeep = (
                nkeep
                if is_backend_array(nkeep)
                else asarray_on_device(xp, numpy.asarray(nkeep), dev)
            )
            keep = asarray_on_device(xp, numpy.arange(k), dev) < nkeep[..., None]

            def _kept(t):
                return xp.where(keep, t, 0.0 * t)

            f, fx, fy = (_kept(t) for t in (f, fx, fy))

        def d(tab, axis):
            nodes, D = (x, Dx) if axis == 0 else (y, Dy)
            return _kept(_spline_knot_slopes(xp, nodes, tab, axis, D))

        # as in __init__: the nine quantities of a node, (f, f_x, f_xx) by (as
        # is, d/dy, d^2/dy^2), times the powers of the cells' widths
        fxy, fyy = d(fx, 1), d(fy, 1)
        fxx, fxxy, fxyy = d(fx, 0), d(fxy, 0), d(fxy, 1)
        fxxyy = d(fxxy, 1)
        Q = xp.stack(
            [
                xp.stack(t, axis=2)
                for t in ((f, fy, fyy), (fx, fxy, fxyy), (fxx, fxxy, fxxyy))
            ],
            axis=2,
        )  # (nx, ny, 3, 3, k)
        pw = asarray_on_device(xp, numpy.arange(3.0), dev)
        hx = (x[1:] - x[:-1])[:, None, None, None] ** pw[:, None]
        hy = (y[1:] - y[:-1])[:, None, None] ** pw
        W = (hx * hy)[..., None]
        cat = getattr(xp, "concat", None) or xp.concatenate
        F = cat(
            [
                cat([Q[p : nx - 1 + p, q : ny - 1 + q] * W for q in (0, 1)], axis=3)
                for p in (0, 1)
            ],
            axis=2,
        )  # (nx-1, ny-1, 6, 6, k)
        Mq = asarray_on_device(xp, self._Mq, dev)
        self._c = xp.einsum("ab,ijbcK,dc->ijadK", Mq, F, Mq)
        return None

    def _coeffs(self, xp, dev):
        """The coefficients (and the grid) in namespace xp on device dev: a
        numpy-built family's are copied there once"""
        if self._xp is not numpy:
            return self._x, self._y, self._c
        key = (getattr(xp, "__name__", ""), str(dev))
        if key in self._c_on:
            return self._c_on[key]
        out = tuple(
            asarray_on_device(xp, numpy.ascontiguousarray(t), dev)
            for t in (self._x, self._y, self._c)
        )
        if not under_jax_trace(*out):  # a trace's constants must not outlive it
            self._c_on[key] = out
        return out

    def ev(self, x, y, dx=0, dy=0):
        """The interpolant (dx = 0) or its first partial in x (dx = 1), and
        likewise in y, at the points (x, y) in jax/torch, differentiable in
        x and y and in the family's tables: arrays of any (common) shape
        give that shape for one table and the shape plus (k,) for a stack.
        Outside the grid the edge cells' polynomials extrapolate."""
        xp = _ns(x, y)
        dev = device_of(x, y) if xp is not numpy else device_of(self._c)
        xp = xp if xp is not numpy else self._xp
        xg, yg, c = self._coeffs(xp, dev)
        x, y = (
            t if is_backend_array(t) else asarray_on_device(xp, t, dev) * 1.0
            for t in (x, y)
        )
        shape = xp.broadcast_arrays(x, y)[0].shape
        i, j, sv, tv, hx, hy = self._bk_cells(xp, xg, yg, x, y)
        ps = _power_basis(xp, sv, 6, dx, hx)
        pt = _power_basis(xp, tv, 6, dy, hy)
        (v,) = self._bk_read(xp, c, i, j, (ps,), (pt,), shape)
        return v[..., 0] if self._scalar else v

    def ev3(self, x, y, ntab=None):
        """The interpolant and its first partials in x and y at (x, y), as
        three ev calls would give them, in one pass (one cell lookup and one
        coefficient gather); of the first ntab tables of a stack only when
        ntab is given"""
        xp = _ns(x, y)
        dev = device_of(x, y) if xp is not numpy else device_of(self._c)
        xp = xp if xp is not numpy else self._xp
        xg, yg, c = self._coeffs(xp, dev)
        if ntab is not None:
            c = c[..., :ntab]
        x, y = (
            t if is_backend_array(t) else asarray_on_device(xp, t, dev) * 1.0
            for t in (x, y)
        )
        shape = xp.broadcast_arrays(x, y)[0].shape
        i, j, sv, tv, hx, hy = self._bk_cells(xp, xg, yg, x, y)
        ps, pt = _power_basis(xp, sv, 6, 0, hx), _power_basis(xp, tv, 6, 0, hy)
        dps, dpt = _power_basis(xp, sv, 6, 1, hx), _power_basis(xp, tv, 6, 1, hy)
        out = self._bk_read(xp, c, i, j, (ps, dps, ps), (pt, pt, dpt), shape)
        return tuple(v[..., 0] for v in out) if self._scalar else out

    @staticmethod
    def _bk_cells(xp, xg, yg, x, y):
        """The cell of each point, flattened, its normalized coordinates in
        it and the cell widths, in jax/torch"""
        x, y = (xp.reshape(t, (-1,)) for t in xp.broadcast_arrays(x, y))
        i, j = (
            xp.clip(
                searchsorted(xp, stop_gradient(g), _dense(t), side="right") - 1,
                0,
                g.shape[0] - 2,
            )
            for g, t in ((xg, x), (yg, y))
        )
        hx, hy = xg[i + 1] - xg[i], yg[j + 1] - yg[j]
        return i, j, (x - xg[i]) / hx, (y - yg[j]) / hy, hx, hy

    @staticmethod
    def _bk_read(xp, c, i, j, pss, pts, shape):
        """_eval_cells in jax/torch, in chunks through map_row_chunks; the
        outputs reshaped to shape + (k,)"""
        k = c.shape[-1]

        def read(i, j, *p):
            cij = xp.reshape(c[i, j], (-1, 6, 6 * k))
            return tuple(
                (pt[:, None, :] @ xp.reshape(ps[:, None, :] @ cij, (-1, 6, k)))[:, 0]
                for ps, pt in zip(p[: len(pss)], p[len(pss) :])
            )

        out = map_row_chunks(xp, read, (i, j, *pss, *pts), max(1, _BK_ROWS // (36 * k)))
        return tuple(xp.reshape(o, tuple(shape) + (k,)) for o in out)

    def __call__(self, x, y):
        """The interpolant's value at one point, cheaply (the derivatives
        and many points at once are points, points_dx and points_grad; on a
        backend, ev and ev3)"""
        if self._xp is not numpy or _ns(x, y) is not numpy:
            v = self.ev(x, y)
            xp = _ns(v)
            return xp.reshape(v, (1, 1)) if self._scalar else v[None, None, :]
        i = min(
            max(numpy.searchsorted(self._x, x, side="right") - 1, 0), len(self._x) - 2
        )
        j = min(
            max(numpy.searchsorted(self._y, y, side="right") - 1, 0), len(self._y) - 2
        )
        sv = (x - self._x[i]) / (self._x[i + 1] - self._x[i])
        tv = (y - self._y[j]) / (self._y[j + 1] - self._y[j])
        v = numpy.einsum(
            "a,abk,b->k", sv ** numpy.arange(6), self._c[i, j], tv ** numpy.arange(6)
        )
        return v.reshape(1, 1) if self._scalar else v[None, None, :]

    def _cells(self, x, y):
        """The cell of each point and its normalized coordinates in it"""
        x = numpy.atleast_1d(numpy.asarray(x, dtype="float"))
        y = numpy.atleast_1d(numpy.asarray(y, dtype="float"))
        i = numpy.minimum(
            numpy.maximum(numpy.searchsorted(self._x, x, side="right") - 1, 0),
            len(self._x) - 2,
        )
        j = numpy.minimum(
            numpy.maximum(numpy.searchsorted(self._y, y, side="right") - 1, 0),
            len(self._y) - 2,
        )
        hx, hy = self._x[i + 1] - self._x[i], self._y[j + 1] - self._y[j]
        return i, j, (x - self._x[i]) / hx, (y - self._y[j]) / hy, hx, hy

    @staticmethod
    def _powers(s, h, deriv, n):
        """The row of unit-interval monomials s^a, a < n, or of their
        derivatives with respect to the unnormalized variable"""
        P = numpy.empty((len(s), n))
        P[:, 0] = 1.0
        for a in range(1, n):
            P[:, a] = P[:, a - 1] * s
        if not deriv:
            return P
        D = numpy.zeros_like(P)
        D[:, 1:] = numpy.arange(1, n) * P[:, :-1]
        return D / h[:, None]

    def _eval_cells(self, i, j, pss, pts, ntab=None):
        """sum_ab ps_a c_{ij,abk} pt_b for every point, one pair (ps, pt) per
        requested quantity: the coefficient blocks of the points' cells (of
        the first ntab tables of the stack, all by default) are gathered
        once, in chunks that keep them to a few megabytes, and contracted
        with the powers in x and then with those in y"""
        coeffs = self._c if ntab is None else self._c[..., :ntab]
        n, k = len(i), coeffs.shape[-1]
        outs = numpy.empty((len(pss), n, k))
        step = max(1, 500_000 // (36 * k))
        for lo in range(0, n, step):
            sl = slice(lo, lo + step)
            c = coeffs[i[sl], j[sl]].reshape(-1, 6, 6 * k)
            for out, ps, pt in zip(outs, pss, pts):
                out[sl] = (pt[sl, None, :] @ (ps[sl, None, :] @ c).reshape(-1, 6, k))[
                    :, 0
                ]
        return [o[:, 0] if self._scalar else o for o in outs]

    def points(self, x, y, dx=0, dy=0):
        """The interpolant (or its first partial, dx=1 or dy=1) at the points
        (x_i, y_i), vectorized over the points: a vector for one table or an
        (n, k) array for a stack of k tables"""
        i, j, sv, tv, hx, hy = self._cells(x, y)
        ps = self._powers(sv, hx, dx != 0, 6)
        pt = self._powers(tv, hy, dy != 0, 6)
        return self._eval_cells(i, j, (ps,), (pt,))[0]

    def points_dx(self, x, y):
        """The interpolant and its first partial in x at the points (x_i, y_i),
        from one read of the coefficients"""
        i, j, sv, tv, hx, hy = self._cells(x, y)
        pt = self._powers(tv, hy, False, 6)
        return self._eval_cells(
            i,
            j,
            (self._powers(sv, hx, False, 6), self._powers(sv, hx, True, 6)),
            (pt, pt),
        )

    def points_grad(self, x, y, ntab=None):
        """The interpolant and both of its first partials at the points
        (x_i, y_i), from one read of the coefficients; of the first ntab
        tables of a stack only when ntab is given"""
        i, j, sv, tv, hx, hy = self._cells(x, y)
        ps, psx = self._powers(sv, hx, False, 6), self._powers(sv, hx, True, 6)
        pt, pty = self._powers(tv, hy, False, 6), self._powers(tv, hy, True, 6)
        return self._eval_cells(i, j, (ps, psx, ps), (pt, pt, pty), ntab=ntab)


class HermiteFamily3D:
    """A tensor-product quintic Hermite interpolant on a rectangular grid in
    three variables, of one table or of a stack of tables on the same grid,
    twice continuously differentiable in all three.  The values and the
    three first partials are prescribed at every node and reproduced
    exactly there; the second and mixed partials that the tensor product
    needs are estimated by differentiating cubic splines of the prescribed
    first partials, as HermiteFamily2D does in its first variable, except
    those of second order along the third variable, which come from the
    quintics through the values and first partials of three neighbouring
    nodes along it.  Called like ip(x, y, z, dx=, dy=, dz=)[0, 0], which is
    the vector of the stack's values."""

    _Mq = HermiteFamily2D._Mq

    def __getstate__(self):
        # the namespace by name (pickle cannot store a module), without the
        # device copies of the node data (rebuilt on demand)
        return picklable_state(self, drop=("_c_on",))

    def __setstate__(self, state):
        restore_state(self, state, empty=("_c_on",))

    def __init__(self, x, y, z, f, fx, fy, fz, nkeep=None):
        # f, fx, fy, fz: (nx, ny, nz, k) for a stack of k tables on the same
        # grid, interpolated together; nkeep: None, or (nx, ny, nz) integers,
        # the number of leading tables of the stack that each node keeps, as
        # for HermiteFamily2D: every quantity of a node's tables beyond that
        # number is set to zero at the node, so that the tables beyond the
        # largest number of a cell's eight nodes vanish exactly in the cell
        self._xp, self._c_on = numpy, {}
        xp = _ns(x, y, z, f, fx, fy, fz)
        if xp is not numpy:
            return self._init_xp(xp, x, y, z, f, fx, fy, fz, nkeep=nkeep)
        grids = tuple(numpy.asarray(t, dtype="float") for t in (x, y, z))
        self._x, self._y, self._z = grids
        f, fx, fy, fz = (numpy.asarray(t, dtype="float") for t in (f, fx, fy, fz))
        keep = nkeep is None or (
            numpy.arange(f.shape[-1]) < numpy.asarray(nkeep)[..., None]
        )

        def kept(t):
            return numpy.where(keep, t, 0.0)

        q = {
            o: kept(t)
            for o, t in zip(
                ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)), (f, fx, fy, fz)
            )
        }
        # stored node by node as (nx, ny, nz, 27, k) so that a node's
        # quantities are one block
        self._nodes = numpy.stack(
            self._partials(
                grids,
                q,
                lambda g, t, a: CubicSpline(g, t, axis=a)(g, 1),
                self._second,
                kept,
            ),
            axis=3,
        )

    @staticmethod
    def _partials(grids, q, spline, second, kept):
        """The 27 partials of a node of orders (a, b, c) <= 2 along (x, y,
        z), at a + 3 b + 9 c, from the four prescribed ones in q (keyed by
        their orders); spline(nodes, tab, axis): the derivative at the nodes
        of the cubic spline through them, second: as _second, kept: zeroes
        a node's tables beyond those it keeps"""

        def part(o):
            # the partial of orders o along (x, y, z): the derivative, by a
            # cubic spline through the nodes, of the partial of one order
            # less along the first variable of second order, or else along
            # the last variable of first order; of second order along z and
            # not along x or y, from the partials of orders zero and one
            # along z (_second)
            if o not in q:
                s = o.index(2) if 2 in o else max(a for a in range(3) if o[a])
                lo = o[:s] + (o[s] - 1,) + o[s + 1 :]
                if s == 2 and o[2] == 2:
                    val = second(grids[s], part(o[:s] + (0,) + o[s + 1 :]), part(lo), s)
                else:
                    val = spline(grids[s], part(lo), s)
                q[o] = kept(val)
            return q[o]

        return [part((a, b, c)) for c in range(3) for b in range(3) for a in range(3)]

    def _init_xp(self, xp, x, y, z, f, fx, fy, fz, nkeep=None):
        """The construction in jax/torch, differentiable in the tables and
        in the grid; the estimated partials as in __init__, from not-a-knot
        cubic splines (scipy CubicSpline's default) and _second's quintics"""
        dev = device_of(x, y, z, f, fx, fy, fz)
        # (from the knots as given: numpy ones stay values under a trace)
        Ds = tuple(_knot_slope_matrix(xp, t, dev) for t in (x, y, z))
        x, y, z, f, fx, fy, fz = (
            t if is_backend_array(t) else asarray_on_device(xp, t, dev) * 1.0
            for t in (x, y, z, f, fx, fy, fz)
        )
        self._xp, self._x, self._y, self._z = xp, x, y, z
        if nkeep is None:

            def _kept(t):
                return t

        else:  # as in __init__, a node's tables beyond nkeep are zero
            nkeep = (
                nkeep
                if is_backend_array(nkeep)
                else asarray_on_device(xp, numpy.asarray(nkeep), dev)
            )
            keep = (
                asarray_on_device(xp, numpy.arange(f.shape[-1]), dev) < nkeep[..., None]
            )

            def _kept(t):
                return xp.where(keep, t, 0.0 * t)

        q = {
            o: _kept(t)
            for o, t in zip(
                ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)), (f, fx, fy, fz)
            )
        }
        self._nodes = xp.stack(
            self._partials(
                (x, y, z),
                q,
                lambda g, t, a: _spline_knot_slopes(xp, g, t, a, Ds[a]),
                lambda g, t, dt, a: _quintic_second_xp(xp, g, t, dt, a),
                _kept,
            ),
            axis=3,
        )
        return None

    def _nodes_on(self, xp, dev):
        """The grid and the node data in namespace xp on device dev: a
        numpy-built family's are copied there once"""
        if self._xp is not numpy:
            return self._x, self._y, self._z, self._nodes
        key = (getattr(xp, "__name__", ""), str(dev))
        if key in self._c_on:
            return self._c_on[key]
        out = tuple(
            asarray_on_device(xp, numpy.ascontiguousarray(t), dev)
            for t in (self._x, self._y, self._z, self._nodes)
        )
        if not under_jax_trace(*out):  # a trace's constants must not outlive it
            self._c_on[key] = out
        return out

    def ev4(self, x, y, z):
        """The interpolant and its three first partials at the point (x, y, z)
        (0-d), in jax/torch, differentiable in the point and in the family's
        tables: four vectors of the stack's values"""
        xp = _ns(x, y, z)
        dev = device_of(x, y, z) if xp is not numpy else device_of(self._nodes)
        xp = xp if xp is not numpy else self._xp
        x, y, z = (
            xp.reshape(
                t if is_backend_array(t) else asarray_on_device(xp, t, dev) * 1.0,
                (1,),
            )
            for t in (x, y, z)
        )
        return tuple(o[0] for o in self.ev4_rows(x, y, z))

    def ev4_rows(self, x, y, z, ntab=None):
        """ev4 at many points at once (x, y, z: 1-D arrays of one length), in
        jax/torch: four (npoints, k) arrays, of the first ntab tables of the
        stack only when ntab is given (the eight nodes' blocks gathered, then
        contracted with the products of the Hermite weights along z, y and x,
        of the value and of each derivative, at once; under a jax trace,
        along z first)"""
        xp = _ns(x, y, z)
        dev = device_of(x, y, z) if xp is not numpy else device_of(self._nodes)
        xp = xp if xp is not numpy else self._xp
        xg, yg, zg, nodes = self._nodes_on(xp, dev)
        x, y, z = (
            t if is_backend_array(t) else asarray_on_device(xp, t, dev) * 1.0
            for t in (x, y, z)
        )

        Mq = asarray_on_device(xp, self._Mq, dev)

        def cells(g, t):
            # batch_all's cells: (npoints, 2, node, order) weights
            i = xp.clip(
                searchsorted(xp, stop_gradient(g), _dense(t), side="right") - 1,
                0,
                g.shape[0] - 2,
            )
            h = g[i + 1] - g[i]
            s = (t - g[i]) / h
            w = xp.stack([_power_basis(xp, s, 6, k, h) @ Mq for k in (0, 1)], axis=1)
            hp = xp.stack([1.0 + 0.0 * h, h, h * h], axis=1)
            return i, xp.reshape(w, (-1, 2, 2, 3)) * hp[:, None, None, :]

        (i, A), (j, B), (l, C) = (cells(g, t) for g, t in ((xg, x), (yg, y), (zg, z)))
        o = asarray_on_device(xp, numpy.arange(2), dev)
        nodes = nodes if ntab is None else nodes[..., :ntab]
        k = nodes.shape[-1]
        traced = under_jax_trace(x, y, z, nodes)

        def read(i, j, l, A, B, C):
            n = i.shape[0]
            G = nodes[
                i[:, None, None, None] + o,
                j[:, None, None, None] + o[:, None],
                l[:, None, None, None] + o[:, None, None],
            ]  # (n, zn, yn, xn, 27 = (zo, yo, xo), k)
            if traced:
                # XLA sums along z as it gathers, and never stores the blocks
                G = xp.reshape(G, (n, 2, 2, 2, 3, 9, k))
                G, Gz = (
                    xp.reshape(
                        xp.sum(C[:, d, :, None, None, :, None, None] * G, axis=(1, 4)),
                        (n, 36, k),
                    )
                    for d in (0, 1)
                )
                By = xp.stack([B[:, 0], B[:, 0], B[:, 1]], axis=1)
                Ax = xp.stack([A[:, 0], A[:, 1], A[:, 0]], axis=1)
                W = By[:, :, :, None, :, None] * Ax[:, :, None, :, None, :]
                W = xp.reshape(W, (n, 3, 36))
                G = W @ G
                return G[:, 0], G[:, 1], G[:, 2], (W[:, :1] @ Gz)[:, 0]
            # the weights of the 216 quantities, in the gathered order, of
            # the value and the x, y and z derivatives: one product with the
            # gathered blocks as they are (no transposed copy of them)
            Cz = xp.stack([C[:, 0], C[:, 0], C[:, 0], C[:, 1]], axis=1)
            By = xp.stack([B[:, 0], B[:, 0], B[:, 1], B[:, 0]], axis=1)
            Ax = xp.stack([A[:, 0], A[:, 1], A[:, 0], A[:, 0]], axis=1)
            W = (
                Cz[:, :, :, None, None, :, None, None]
                * By[:, :, None, :, None, None, :, None]
                * Ax[:, :, None, None, :, None, None, :]
            )
            G = xp.reshape(W, (n, 4, 216)) @ xp.reshape(G, (n, 216, k))
            return G[:, 0], G[:, 1], G[:, 2], G[:, 3]

        # in chunks of at most _BK_ROWS gathered values, which reverse mode
        # gathers again
        return map_row_chunks(
            xp,
            read,
            (i, j, l, A, B, C),
            max(1, _BK_ROWS // (216 * k)),
            recompute=True,
        )

    @staticmethod
    def _second(nodes, f, d, axis):
        """The second derivative along axis at the nodes of a table given
        there with its derivative: that of the quintic through the values
        and derivatives at the node and its two neighbours (the next two at
        an edge)"""
        n, k = len(nodes), numpy.arange(6)
        W = numpy.zeros((2, n, n))
        for i in range(n):
            j = min(max(i - 1, 0), n - 3)
            h = nodes[j + 2] - nodes[j]
            t = (nodes[j : j + 3, None] - nodes[i]) / h
            A = numpy.vstack([t**k, k * t ** numpy.maximum(k - 1, 0)])
            c2 = numpy.linalg.inv(A)[2]
            W[:, i, j : j + 3] = 2.0 * c2[:3] / h**2, 2.0 * c2[3:] / h
        out = sum(
            numpy.tensordot(w, numpy.moveaxis(tab, axis, 0), 1)
            for w, tab in zip(W, (f, d))
        )
        return numpy.moveaxis(out, 0, axis)

    @staticmethod
    def _cell(nodes, val):
        i = numpy.clip(
            numpy.searchsorted(nodes, val, side="right") - 1, 0, len(nodes) - 2
        )
        h = nodes[i + 1] - nodes[i]
        return i, h, (val - nodes[i]) / h

    def cells(self, x, y, z):
        """The indices, along the three variables, of the cell of each of
        the points (x_i, y_i, z_i)"""
        return tuple(
            self._cell(nodes, numpy.ravel(vals))[0]
            for nodes, vals in zip((self._x, self._y, self._z), (x, y, z))
        )

    def batch_all(self, x, y, z, ntab=None):
        """The interpolant and its three first partials at many points at
        once, as four (npoints, k) arrays (of the first ntab tables of the
        stack only when ntab is given): the 27 quantities of each of a
        point's eight nodes are gathered as blocks and contracted with the
        Hermite weights one variable after the other, each contraction
        serving every output that shares it, in chunks that keep the
        gathered blocks to a few megabytes; or, where the points share few
        enough of the grid's cells, gathered once for each cell and
        contracted with the products of the weights of all of its points"""
        x, y, z = (numpy.asarray(q, dtype="float").ravel() for q in (x, y, z))
        blocks = self._nodes[..., :ntab]

        def cells(nodes, vals):
            # the cell of every point and the Hermite weights of its nodes'
            # (f, f', f'') as (npoints, 2, 6), the lower node's first: for
            # the interpolant and for its derivative, with the powers of the
            # cell's width that the node's derivatives carry
            i, h, s = self._cell(nodes, vals)
            P = HermiteFamily2D._powers
            w = numpy.stack([P(s, h, False, 6), P(s, h, True, 6)], axis=1) @ self._Mq
            return i, w * numpy.tile(numpy.stack([h**0, h, h * h], axis=1), 2)[
                :, None, :
            ]

        (i, A), (j, B), (l, C) = (
            cells(nodes, vals)
            for nodes, vals in zip((self._x, self._y, self._z), (x, y, z))
        )
        k, o = blocks.shape[-1], numpy.arange(2)
        out = numpy.empty((4, len(x), k))
        if k > 8:  # (finding the cells costs more than reading a few tables)
            cell = numpy.ravel_multi_index((i, j, l), blocks.shape[:3])
            order = numpy.argsort(cell, kind="stable")
            first = numpy.flatnonzero(numpy.diff(cell[order], prepend=-1))
            if len(x) * k > 150 * len(first):
                for pts in numpy.split(order, first[1:]):
                    c = pts[0]
                    # (z, y, x), each as (node, order)
                    G = blocks[i[c] : i[c] + 2, j[c] : j[c] + 2, l[c] : l[c] + 2]
                    G = G.reshape(2, 2, 2, 3, 3, 3, k).transpose(2, 3, 1, 4, 0, 5, 6)
                    G = G.reshape(216, k)
                    for lo in range(0, len(pts), 1000):
                        q = pts[lo : lo + 1000]
                        # the weights of the value and the x, y, z derivatives
                        W = B[q][:, [0, 0, 1, 0], :, None] * A[q][:, [0, 1, 0, 0], None]
                        W = C[q][:, [0, 0, 0, 1], :, None, None] * W[:, :, None]
                        W = W.reshape(4 * len(q), 216) @ G
                        out[:, q] = W.reshape(len(q), 4, k).transpose(1, 0, 2)
                return tuple(out)
        blocks = blocks.reshape(*blocks.shape[:3], 3, 9, k)
        step = max(1, 500_000 // (216 * k))
        for lo in range(0, len(x), step):
            sl = slice(lo, lo + step)
            n = len(i[sl])
            # the blocks of the eight nodes, with z's node and order
            # outermost: (n, z node, z order, y node, x node, 9, k)
            G = blocks[
                i[sl, None, None, None, None] + o,
                j[sl, None, None, None, None] + o[:, None],
                l[sl, None, None, None, None] + o[:, None, None, None],
                numpy.arange(3)[:, None, None],
            ]
            # z, then y, then x: each product carries the interpolant and
            # the derivative in its variable
            G = C[sl] @ G.reshape(n, 6, 36 * k)
            G = G.reshape(n, 2, 2, 2, 3, 3, k).transpose(0, 1, 2, 4, 3, 5, 6)
            G = B[sl].reshape(n, 1, 2, 6) @ G.reshape(n, 2, 6, 6 * k)
            G = A[sl].reshape(n, 1, 1, 2, 6) @ G.reshape(n, 2, 2, 6, k)
            out[:, sl] = G[:, 0, 0, 0], G[:, 0, 0, 1], G[:, 0, 1, 0], G[:, 1, 0, 0]
        return tuple(out)

    def __call__(self, x, y, z, dx=0, dy=0, dz=0):
        if self._xp is not numpy or _ns(x, y, z) is not numpy:
            out = self.ev4(x, y, z)
            v = out[1] if dx else (out[2] if dy else (out[3] if dz else out[0]))
            return v[None, None, :]
        # the Hermite weights of the cell's (f, h f', h^2 f'') at its lower
        # node and then at its upper one, along each variable
        w, cell, a = [], [], numpy.arange(6)
        for nodes, val, d in zip((self._x, self._y, self._z), (x, y, z), (dx, dy, dz)):
            i, h, s = self._cell(nodes, val)
            p = a * s ** numpy.maximum(a - 1, 0) / h if d else s**a
            w.append(p @ self._Mq * numpy.tile(h ** a[:3], 2))
            cell.append(slice(i, i + 2))
        # the cell's quantities as (x node, x order, y node, y order, z
        # node, z order)
        F = self._nodes[tuple(cell)].reshape(2, 2, 2, 3, 3, 3, -1)
        F = F.transpose(0, 5, 1, 4, 2, 3, 6).reshape(6, 6, 6, -1)
        return numpy.einsum("a,b,c,abcK->K", *w, F)[None, None, :]


def _dense(t):
    """t without a derivative and in contiguous memory: a broadcast view
    makes torch's searchsorted copy it, with a warning"""
    return stop_gradient(t) * 1.0


def _ns(*args):
    """The namespace of the backend arrays among args, else numpy"""
    bk = tuple(a for a in args if is_backend_array(a))
    return namespace_from_arrays(bk) if bk else numpy


def _knot_slope_matrix(xp, x, dev):
    """The matrix D of the knot slopes of the not-a-knot cubic splines on the
    knots x (D @ t for tables t along their first axis), from scipy, on
    device dev, when x is a value (numpy, or a backend array neither traced
    nor carrying a derivative), else None"""
    if is_backend_array(x):
        if under_trace(x) or requires_backend_grad(x):
            return None
        if hasattr(x, "detach"):
            import torch

            if torch._C._functorch.is_functorch_wrapped_tensor(x):
                return None
        x = as_numpy(x)
    xn = numpy.asarray(x, dtype="float")
    return asarray_on_device(xp, CubicSpline(xn, numpy.eye(xn.shape[0]))(xn, 1), dev)


def _spline_knot_slopes(xp, x, t, axis, D=None):
    """The first derivative at the knots x of the not-a-knot cubic spline of
    the table t along the given axis (scipy's CubicSpline(x, t,
    axis=axis)(x, 1)), in jax/torch: every other axis is a separate spline;
    D: their _knot_slope_matrix, if the caller has it"""
    tt = xp.moveaxis(t, axis, 0)
    shp = tuple(tt.shape)
    if D is None:
        D = _knot_slope_matrix(xp, x, device_of(x))
    if D is not None:
        # (knots that are values: one product, instead of a solve whose many
        # programs eager jax compiles for every new shape and jit stages)
        d = xp.astype(D, tt.dtype) @ xp.reshape(tt, (shp[0], -1))
        return xp.moveaxis(xp.reshape(d, shp), 0, axis)
    c = cubic_spline_coeffs(xp, x, xp.reshape(tt, (shp[0], -1)), bc="not-a-knot")
    h = xp.reshape(x[1:] - x[:-1], (-1, 1))
    last = 3.0 * c[0][-1:] * h[-1:] ** 2 + 2.0 * c[1][-1:] * h[-1:] + c[2][-1:]
    d = xp.reshape((getattr(xp, "concat", None) or xp.concatenate)([c[2], last]), shp)
    return xp.moveaxis(d, 0, axis)


def _quintic_second_xp(xp, nodes, f, d, axis):
    """HermiteFamily3D._second in jax/torch, differentiable in the nodes
    too"""
    n = nodes.shape[0]
    idx = numpy.clip(numpy.arange(n) - 1, 0, n - 3)[:, None] + numpy.arange(3)
    idx = asarray_on_device(xp, idx.ravel(), device_of(nodes))
    nb = xp.reshape(xp.take(nodes, idx, axis=0), (n, 3))
    h = nb[:, 2] - nb[:, 0]
    t = (nb - nodes[:, None]) / h[:, None]
    cat = getattr(xp, "concat", None) or xp.concatenate
    A = cat([_power_basis(xp, t, 6, k, 1.0) for k in (0, 1)], axis=1)
    c2 = 2.0 * xp.linalg.inv(A)[:, 2]
    out = 0.0
    for w, tab in ((c2[:, :3] / h[:, None] ** 2, f), (c2[:, 3:] / h[:, None], d)):
        tt = xp.moveaxis(tab, axis, 0)
        G = xp.reshape(xp.take(tt, idx, axis=0), (n, 3, -1))
        out = out + xp.sum(w[:, :, None] * G, axis=1)
    return xp.moveaxis(xp.reshape(out, tuple(tt.shape)), 0, axis)


def _power_basis(xp, s, n, deriv, h):
    """(1, s, ..., s^(n-1)) along a new last axis, or its derivative in the
    unscaled variable (deriv = 1: (0, 1, 2 s, ...) / h), by products (a power
    with a zero exponent has a NaN derivative at s = 0)"""
    pw = [xp.ones_like(s)]
    for _ in range(n - 1):
        pw.append(pw[-1] * s)
    if deriv == 0:
        return xp.stack(pw, axis=-1)
    return xp.stack([0.0 * s] + [m * pw[m - 1] / h for m in range(1, n)], axis=-1)

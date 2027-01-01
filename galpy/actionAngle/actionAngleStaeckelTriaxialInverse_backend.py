# jax/torch implementation of the tori with given actions of
# actionAngleStaeckelTriaxialInverse (see _Torus there for the method and for the numpy
# path). All tori are rows of one batch, of any orbit class, and so are the points at
# which they are evaluated, so that each step is a single evaluation of the potential,
# which is traced and compiled once. The solutions are found without derivatives, and a
# last step of Newton's method gives these
import copy
import importlib

import numpy

from ..backend import (
    bucket_size,
    coerce_coords,
    concretely_true,
    device_of,
    get_namespace,
)
from ..backend._coerce import lazy_cond, map_row_chunks
from ..backend._namespaces import (
    as_numpy_constant,
    at_least_float64,
    eager_memo_applies,
    has_concrete_truth_value,
    is_backend_array,
    like,
    match_input_dtype,
    name_of_namespace,
    param_grad_array,
    stop_gradient,
    under_trace,
)
from ..backend.optimize import iterate_to_fixed_point
from .actionAngleStaeckelTriaxial import (
    _FLAMBDA,
    _FMU,
    _FNU,
    _HREF,
    _NARROW,
    _reference,
)

_HALFPI = numpy.pi / 2.0
# number of samples of a period under a trace, where it cannot depend on the torus
_NTRACE = 512
# number of rows of samples in one evaluation
_CHUNK = 2**22
# size of the last terms of a series that is resolved for _NTRACE samples, for jax
_JAXTAIL = 1e-10
# largest number of copies of the constants of a torus, see _rows_for
_NCOPIES = 1024


def _inverse3(xp, m):
    """The inverses of 3x3 matrices, from their cofactors: not finite for a singular one,
    for which torch raises an error otherwise"""
    a = [[m[..., i, j] for j in range(3)] for i in range(3)]
    cof = [
        [
            a[(i + 1) % 3][(j + 1) % 3] * a[(i + 2) % 3][(j + 2) % 3]
            - a[(i + 1) % 3][(j + 2) % 3] * a[(i + 2) % 3][(j + 1) % 3]
            for j in range(3)
        ]
        for i in range(3)
    ]
    det = sum(a[0][j] * cof[0][j] for j in range(3))
    return xp.stack(
        [xp.stack([cof[j][i] / det for j in range(3)], axis=-1) for i in range(3)],
        axis=-2,
    )


def nearby_models(xp, model):
    """_nearby_models of actionAngleStaeckelTriaxial for n models, as one with 12 n rows,
    and the weights [12,n] of these"""
    ref = [xp.reshape(a, (1, -1)) for a in (model._u0, model._p0, model._q0)]
    y0 = [f(a) ** 2.0 for f, a in zip((xp.sinh, xp.sin, xp.sin), ref)]
    size = [y0[0], *(xp.minimum(y, 1.0 - y) for y in y0[1:])]
    shifts = numpy.array([-2.0, -1.0, 1.0, 2.0])[:, None]
    weights = numpy.array([1.0, -8.0, 8.0, -1.0])[:, None] / 12.0 / _HREF
    weights = like(y0[0], weights)
    scales = (model._delta1, model._delta1, model._delta2)
    weights = [weights / stop_gradient(h) / d**2.0 for h, d in zip(size, scales)]
    # (the steps are fixed for derivatives)
    at = [
        xp.concat(
            [
                y + like(y, _HREF * shifts * (i == m)) * stop_gradient(h)
                for m in range(3)
            ]
        )
        for i, (y, h) in enumerate(zip(y0, size))
    ]
    near = copy.copy(model)
    column = lambda a: xp.reshape(a, (-1, 1))
    near._set_reference(
        column(xp.arcsinh(xp.sqrt(at[0]))),
        *(column(xp.arcsin(xp.sqrt(y))) for y in at[1:]),
    )
    return near, xp.concat(weights)


def reference_partials(xp, limits, turns, foci, slope, partials):
    """_reference_partials of actionAngleStaeckelTriaxial [n,3,3], where limits are the
    lower and upper limits [n,3] of (lambda,mu,nu) and turns whether these are turning
    points; slope and partials are functions of tau [n,3,m], to [n,3,m] and [n,3,3,m]"""
    (lo, hi), (turn_lo, turn_hi), (Dx, Dy) = limits, turns, foci
    n = len(lo)
    zero = 0.0 * lo[:, 0]
    focus = xp.stack([zero + Dx, zero + Dy, zero], axis=1)
    frac = like(lo, numpy.array([_FLAMBDA, _FMU, 0.0]))
    width, total = hi - lo, lo + hi - 2.0 * focus
    # (any range for a coordinate without one)
    fine = total > 0.0
    total = xp.where(fine, total, 1.0)
    x = xp.where(fine, width / total, 0.0)
    radial = like(lo, numpy.array([True, True, False]))
    narrow = turn_lo & turn_hi & (x < _NARROW) & radial
    weight = lambda sign: 0.5 + (frac - 0.5) * (2.0 * sign * x - x**2.0)
    low = xp.where(turn_lo & ~narrow & radial, weight(-1.0), 0.0)
    high = xp.where(radial, weight(1.0), _FNU)
    high = xp.where(turn_hi & ~narrow, high, 0.0)
    # the turning points, or the center of the range where there are none, and, for a
    # narrow range, two points around its center
    mid, h = total / 2.0 + focus, 1e-3 * total
    at = [xp.where(low != 0.0, lo, mid), xp.where(high != 0.0, hi, mid)]
    some = not concretely_true(~xp.any(narrow))
    tau = xp.stack(at + ([mid - h, mid + h] if some else []), axis=-1)
    basis = lambda t: xp.stack([(t - Dx) * (t - Dy), t - Dy, 0.0 * t + 1.0], axis=2)
    dG, dF, b = slope(tau), partials(tau), basis(tau)
    # tau changes by -(b.dI - dF.dref)/dG and the reference value by weight times that
    terms = [(low, lambda a: a[..., 0]), (high, lambda a: a[..., 1])]
    if some:
        diff = lambda a: a[..., 3] - a[..., 2]
        terms.append((xp.where(narrow, 1.0, 0.0), diff))
    C, A = 0.0, 0.0
    for w, part in terms:
        used = (w != 0.0) & (part(dG) != 0.0)
        rate = xp.where(used, w / xp.where(used, part(dG), 1.0), 0.0)[:, :, None]
        C, A = C - rate * part(b), A + rate * part(dF)
    out = _inverse3(xp, like(lo, numpy.eye(3)) - A) @ C
    # (no derivatives for points without a torus)
    exists = xp.all(xp.isfinite(xp.reshape(out, (n, 9))), axis=1)
    return xp.where(exists[:, None, None], out, 0.0)


def _finite(xp, a, axis=-1):
    return xp.all(xp.isfinite(a), axis=axis)


def _sign(xp, a):
    """The sign of a non-zero a (torch's sign of the array API has no vmap)"""
    one = 0.0 * a + 1.0
    return xp.where(a < 0.0, -one, one)


def _pick(xp, mask, a, b):
    """The rows of a where mask, otherwise those of b"""
    return xp.where(xp.reshape(mask, (-1,) + (1,) * (a.ndim - 1)), a, b)


def _concrete(xp, *args):
    """Whether all args have values (also when they are differentiated)"""
    return all(
        has_concrete_truth_value(xp.all(stop_gradient(a) == stop_gradient(a)))
        for a in args
        if is_backend_array(a)
    )


def _staged(xp, f, *args, values=False):
    """f(*args), under eager jax as one step of a loop that is compiled as a whole:
    otherwise, every operation is compiled for every new shape; for values, f is without
    derivatives, also those with respect to the parameters of the potential"""
    if name_of_namespace(xp) != "jax":
        return f(*args)
    import jax

    if values:
        args = [stop_gradient(a) for a in args]
        g, held = jax.closure_convert(lambda *a: tuple(f(*a)), *args)
        held = [stop_gradient(a) for a in held]
        f = lambda *a: g(*a, *held)
    if not _concrete(xp, *args):
        return f(*args)
    out = jax.lax.map(lambda a: f(*a), tuple(a[None] for a in args))
    return jax.tree_util.tree_map(lambda a: a[0], out)


def _gather(xp, a, index):
    """The elements index [n,...] of each row of a [n,m]"""
    n, m = a.shape
    rows = like(index, m * numpy.arange(n))
    flat = xp.reshape(rows[:, None] + xp.reshape(index, (n, -1)), (-1,))
    return xp.reshape(xp.take(xp.reshape(a, (-1,)), flat, axis=0), (n, -1))


def _take(xp, data, at):
    """The rows at of all arrays in data, a tuple or dictionary of these"""
    if isinstance(data, dict):
        return {key: _take(xp, a, at) for key, a in data.items()}
    elif isinstance(data, (tuple, list)):
        return tuple(_take(xp, a, at) for a in data)
    return xp.take(data, at, axis=0)


def _rows_for(xp, arrays, which):
    """The rows which [n] of arrays that have few rows. For jax, points read different
    copies of a row: the reverse of a take adds up what the points give to a row, which
    takes a GPU seconds when a million points add to the same address"""
    m, n = arrays[0].shape[0], which.shape[0]
    copies = min(_NCOPIES, n // (16 * m)) if name_of_namespace(xp) == "jax" else 1
    if copies > 1:
        which = which + m * like(which, numpy.arange(n) % copies)
        arrays = [
            xp.reshape(xp.broadcast_to(a[None], (copies, *a.shape)), (-1, *a.shape[1:]))
            for a in arrays
        ]
    return [xp.take(a, which, axis=0) for a in arrays]


def _iterate(xp, step, state, data, n, done):
    """state = step(state, data) at most n times, where state is a tuple of arrays with
    one row for each problem and data has other arrays with these rows; the rows for
    which done(state) holds are no longer changed, and without a trace not computed"""
    state = tuple(xp.asarray(a, dtype=state[0].dtype) for a in state)
    jax = name_of_namespace(xp) == "jax"
    if not jax and has_concrete_truth_value(xp.all(done(state))):
        return _iterate_rows(xp, step, state, data, n, done)
    shapes = [tuple(a.shape[1:]) for a in state]
    widths = [int(numpy.prod(shape)) for shape in shapes]
    ends = numpy.cumsum(widths).tolist()

    def pack(state):
        columns = [xp.reshape(a, (-1, w)) for a, w in zip(state, widths)]
        return stop_gradient(xp.concat(columns, axis=1))

    def unpack(packed):
        return tuple(
            xp.reshape(packed[:, end - w : end], (-1, *shape))
            for end, w, shape in zip(ends, widths, shapes)
        )

    def packed_step(packed):
        state = unpack(packed)
        return xp.where(done(state)[:, None], packed, pack(step(state, data)))

    finished = lambda packed: xp.all(done(unpack(packed)))
    if jax:
        # (also without a trace: see _staged)
        from ..backend._jax.optimize import iterate_to_fixed_point as loop
    else:
        loop = iterate_to_fixed_point
    return unpack(loop(packed_step, pack(state), n, finished))


def _iterate_rows(xp, step, state, data, n, done):
    """_iterate without a trace, computing only the rows that are not done"""
    ref, total = state[0], state[0].shape[0]
    todo = numpy.flatnonzero(~as_numpy_constant(done(state)))
    for _ in range(n):
        if len(todo) == 0:
            break
        if len(todo) == total:
            state = step(state, data)
        else:
            at, position = like(ref, todo), numpy.arange(total)
            position[todo] = total + numpy.arange(len(todo))
            now = step(_take(xp, state, at), _take(xp, data, at))
            state = _take(
                xp,
                [xp.concat([a, b]) for a, b in zip(state, now)],
                like(ref, position),
            )
        state = tuple(stop_gradient(a) for a in state)
        todo = numpy.flatnonzero(~as_numpy_constant(done(state)))
    return state


class Classes:
    """The motions of the orbit classes, as arrays that are chosen by row"""

    def __init__(self, motions):
        self.names = list(motions)
        is_a = lambda *kinds: numpy.array(
            [[m in kinds for m in motions[name]] for name in motions]
        )
        self.tables = {
            "rotation": is_a("rotation"),
            "radial": is_a("radial"),
            "mirror": is_a("mirror"),
            "plane": is_a("plane"),
            "long": numpy.array(["long-axis" in name for name in motions]),
            # the three turning points, among (lo,hi) of u, p, and q
            "ends": numpy.array(
                [
                    [
                        2 * k + side
                        for k, m in enumerate(motions[name])
                        for side in (0, 1)
                        if m == "radial" or (m, side) in (("plane", 1), ("mirror", 0))
                    ]
                    for name in motions
                ]
            ),
        }

    def rows(self, xp, which):
        """The motions of the rows with classes which"""
        return {
            key: xp.take(like(which, table), which, axis=0)
            for key, table in self.tables.items()
        }


class _Pickled:
    """Pickles the namespace xp, a module, as its name"""

    def __getstate__(self):
        return {**self.__dict__, "xp": self.xp.__name__}

    def __setstate__(self, state):
        self.__dict__.update(state, xp=importlib.import_module(state["xp"]))


class Tori(_Pickled):
    """Tori of the Staeckel models of a potential"""

    def __init__(self, model, foci, motions, tau, constants):
        self.xp, self.model = None, model
        self.Dx, self.Dy, self.d1 = foci
        self.classes, self._tau = Classes(motions), tau
        self.nmin, self.nmax, self.nstart, self.nclass = constants
        # number of samples when this cannot be chosen from their values
        self.ntrace = _NTRACE

    def _const(self, ref, a):
        """A numpy array with the type of ref"""
        return self.xp.asarray(
            like(ref, numpy.asarray(a, dtype=float)), dtype=ref.dtype
        )

    def _limits(self, labels, rows):
        """_Torus._turning_points: the lower and upper limits [M,3] of (u,p,q)"""
        xp = self.xp
        size, l0, l1 = (labels[:, i] for i in range(3))
        x0, x1 = 1.0 / (1.0 + xp.exp(-l0)), 1.0 / (1.0 + xp.exp(-l1))
        ratio = 1.0 / (1.0 + xp.exp(l0)) / (1.0 + xp.sqrt(x0)) ** 2.0
        angle = lambda s2: xp.arcsin(xp.sqrt(s2))
        su, zero = xp.exp(size), 0.0 * size
        radial, plane, mirror = rows["radial"], rows["plane"], rows["mirror"]
        a1, half = angle(x1), zero + _HALFPI
        lo = (
            xp.where(radial[:, 0], xp.arcsinh(su * xp.sqrt(ratio)), zero),
            xp.where(
                radial[:, 1],
                angle(ratio * x1),
                xp.where(mirror[:, 1], _HALFPI - a1, zero),
            ),
            zero,
        )
        hi = (
            xp.arcsinh(su),
            xp.where(plane[:, 1], angle(x0), xp.where(radial[:, 1], a1, half)),
            xp.where(plane[:, 2], a1, half),
        )
        return xp.stack(lo, axis=-1), xp.stack(hi, axis=-1)

    def _weights(self, taus):
        """The weights w_k of the squared momenta"""
        return 1.0 / taus[0], -1.0 / taus[1], 1.0 / (self.Dx - taus[2])

    def _at(self, model, y):
        """The coefficients [M,3,3,n] of (E,I2,I3) in p_k^2/2 and w_k F_k at the
        coordinates y [M,3,n]"""
        xp = self.xp
        taus = [self._tau(k, y[:, k], self.d1, self.Dy) for k in range(3)]
        w = self._weights([t for t, _, _ in taus])
        F = model._F(range(3), [t for t, _, _ in taus], deriv=False)
        basis = xp.stack(
            [
                xp.stack([wk * tx * ty, wk * ty, wk], axis=1)
                for wk, (_, tx, ty) in zip(w, taus)
            ],
            axis=1,
        )
        return basis, xp.stack([wk * f for wk, (f, _) in zip(w, F)], axis=1)

    def _set(self, labels, rows):
        """The models, the integrals, and the centers and amplitudes of the tori with
        these labels"""
        xp = self.xp
        lo, hi = self._limits(labels, rows)
        model = copy.copy(self.model)
        ref = _reference(
            *(xp.stack([lo[:, k], hi[:, k]]) for k in range(3)), rows["long"]
        )
        model._set_reference(*(r[:, None] for r in ref))
        zero = 0.0 * lo
        radial, plane, mirror = rows["radial"], rows["plane"], rows["mirror"]
        center = xp.where(radial, 0.5 * (lo + hi), zero)
        ampl = xp.where(
            radial,
            0.5 * (hi - lo),
            xp.where(plane, hi, xp.where(mirror, _HALFPI - lo, zero + 1.0)),
        )
        basis, wF = self._at(model, xp.stack([lo, hi], axis=-1))
        # the momentum is zero at the three turning points
        index = rows["ends"] + 6 * like(labels, numpy.arange(len(labels)))[:, None]
        basis = xp.reshape(xp.permute_dims(basis, (0, 1, 3, 2)), (-1, 3))
        matrix = xp.reshape(
            xp.take(basis, xp.reshape(index, (-1,)), axis=0), (-1, 3, 3)
        )
        rhs = xp.reshape(
            xp.take(xp.reshape(wF, (-1,)), xp.reshape(index, (-1,)), axis=0), (-1, 3, 1)
        )
        # (from the inverse, and once more for the rest, for the precision)
        inverse = _inverse3(xp, matrix)
        integrals = inverse @ rhs
        integrals = integrals + inverse @ (rhs - matrix @ integrals)
        return model, integrals[..., 0], center, ampl

    def _coord(self, psi, rows, center, ampl):
        """The coordinates at the phases psi [M,3,n]"""
        xp = self.xp
        y = xp.where(
            rows["rotation"][:, :, None],
            psi,
            center[:, :, None] + ampl[:, :, None] * xp.sin(psi),
        )
        return xp.where(rows["mirror"][:, :, None], _HALFPI - y, y)

    def _integrals(self, labels, rows, sign, n, series=True):
        """The tori with these labels from n samples of a period: the actions, their
        derivatives with respect to the integrals, whether the torus exists, the relative
        round-off, and, for series, the size of the last terms of the Fourier series, the
        center and amplitude of the oscillations, and the series"""
        xp = self.xp
        model, integrals, center, ampl = self._set(labels, rows)
        # half of a period, because all are functions of sin(psi)
        half = 2.0 * numpy.pi * (numpy.arange(-n // 4, n // 4) + 0.5) / n
        psi = self._const(labels, half)[None, None, :]
        y = self._coord(psi, rows, center, ampl)
        basis, wF = self._at(model, y)
        terms = integrals[:, None, :, None] * basis
        p2 = 2.0 * (xp.sum(terms, axis=2) - wF)
        eps = 64.0 * xp.finfo(labels.dtype).eps
        rounding = eps * xp.amax(xp.abs(stop_gradient(terms)), axis=(2, 3))
        # The squared momentum is lost in the round-off next to the turning points of a
        # very small oscillation: use the smooth P of the closest node where it is not
        nodes = like(labels, numpy.arange(n // 2))
        value = stop_gradient(p2)
        clear = value > 16.0 * rounding[:, :, None]
        last = n // 2 - 1
        lo = xp.amin(xp.where(clear, nodes, 0 * nodes + last), axis=2)[:, :, None]
        hi = xp.amax(xp.where(clear, nodes, 0 * nodes), axis=2)[:, :, None]
        inside = (nodes >= lo) & (nodes <= hi)
        exists = xp.all(
            xp.any(clear, axis=2)
            & xp.all(
                xp.where(inside, value > 0.0, value > -rounding[:, :, None]), axis=2
            ),
            axis=1,
        )
        cos = xp.where(rows["rotation"][:, :, None], 0.0 * psi + 1.0, xp.cos(psi))
        P = xp.sqrt(xp.where(p2 > 0.0, p2, 0.0 * p2 + 1.0)) / cos
        closest = xp.where(nodes < lo, lo, xp.where(nodes > hi, hi, nodes))
        first = like(labels, numpy.arange(3 * n // 2, step=n // 2))[None, :, None]
        P = xp.reshape(P, (P.shape[0], -1))
        P = xp.reshape(_gather(xp, P, closest + first), tuple(p2.shape))
        scale = ampl[:, :, None, None] / P[:, :, None, :]
        g = scale * basis
        J = sign * ampl * xp.mean(P * cos**2.0, axis=2)
        dJdI = sign[:, :, None] * xp.mean(g, axis=3)
        noise = xp.amax(rounding, axis=1)[:, None] / xp.amax(stop_gradient(p2), axis=2)
        out = {"J": J, "dJdI": dJdI, "exists": exists, "noise": noise}
        if not series:
            return out
        # the derivatives along the tori, each with its own Staeckel potential
        along = basis - self._change(labels, rows, model, integrals, y)
        along = scale * along
        out["dJdI"] = sign[:, :, None] * xp.mean(along, axis=3)
        # the whole period, from the symmetry about psi = pi/2
        j = numpy.arange(n)
        j = numpy.where(
            j < n // 4, j, numpy.where(j < 3 * n // 4, n // 2 - 1 - j, j - n)
        )
        full = xp.take(
            xp.concat([g, P[:, :, None, :], along], axis=2),
            like(labels, j + n // 4),
            axis=3,
        )
        shift = numpy.exp(-1j * numpy.arange(n // 2 + 1) * numpy.pi / n) / n
        co = xp.fft.rfft(full, axis=3)
        co = co * xp.asarray(like(labels, shift), dtype=co.dtype)
        size = xp.amax((xp.abs(co) / xp.abs(co[..., :1]))[:, :, :4], axis=2)
        out["tail"] = stop_gradient(xp.amax(size[..., -(n // 8) :], axis=2))
        return {**out, "series": co[..., :-1], "center": center, "ampl": ampl}

    def _change(self, labels, rows, model, integrals, y):
        """What the change of the Staeckel potential from torus to torus subtracts
        [M,3,3,n] from the coefficients of _at at the coordinates y [M,3,n], as
        _Torus._add_reference_partials"""
        xp, m = self.xp, len(labels)
        near, weights = nearby_models(xp, model)

        def partials(tau):
            many = [xp.tile(tau[:, k], (12, 1)) for k in range(3)]
            F = xp.stack([f for f, _ in near._F(range(3), many, deriv=False)], axis=1)
            out = xp.reshape(F * xp.reshape(weights, (-1, 1, 1)), (3, 4, m, 3, -1))
            return xp.permute_dims(xp.sum(out, axis=1), (1, 2, 0, 3))

        def slope(tau):
            dF = model._F(range(3), [tau[:, k] for k in range(3)])
            dF = xp.stack([f for _, f in dF], axis=1)
            E, I2 = (integrals[:, k, None, None] for k in (0, 1))
            return E * (2.0 * tau - self.Dx - self.Dy) + I2 - dF

        tau_of = lambda y: [
            self._tau(k, y[:, k], self.d1, self.Dy)[0] for k in range(3)
        ]
        dref = reference_partials(
            xp,
            [xp.stack(tau_of(a), axis=1) for a in self._limits(labels, rows)],
            (rows["radial"] | rows["mirror"], rows["radial"] | rows["plane"]),
            (self.Dx, self.Dy),
            slope,
            partials,
        )
        tau = tau_of(y)
        w = xp.stack(self._weights(tau), axis=1)[:, :, None]
        return w * (
            xp.permute_dims(dref, (0, 2, 1))[:, None] @ partials(xp.stack(tau, axis=1))
        )

    # Without a trace, the number of samples is doubled until the series are resolved
    def _measure(self, labels, which, sign, nmax=None):
        """The actions of the tori with these labels, their round-off, and the numbers
        of samples that they need, at most nmax; the actions are not finite if there is no
        torus"""
        xp = self.xp
        if not has_concrete_truth_value(xp.all(xp.isfinite(labels))):
            out = self._integrals(
                labels, self.classes.rows(xp, which), sign, self.ntrace, series=False
            )
            J = xp.where(out["exists"][:, None], out["J"], numpy.inf)
            return stop_gradient(J), stop_gradient(out["noise"]), None
        labels, sign = stop_gradient(labels), stop_gradient(sign)
        todo, n, nmax = numpy.arange(len(labels)), self.nmin, nmax or self.nmax
        jax = name_of_namespace(xp) == "jax"
        # (also few different numbers of samples)
        n, factor = (max(n, _NTRACE), 8) if jax else (n, 2)
        nsample = numpy.full(len(labels), n)
        order, parts, last = [], [], numpy.full((len(labels), 3), numpy.inf)
        while len(todo) > 0:
            # (padded to a few sizes: eager jax compiles for every new one)
            size = bucket_size(len(todo)) if jax else 0
            index = numpy.append(
                todo, numpy.repeat(todo[-1:], max(size - len(todo), 0))
            )
            at = like(labels, index)
            now = [xp.take(a, at, axis=0) for a in (labels, which, sign)]
            step = max(1, _CHUNK // (6 * n))
            J, noise, exists, tail = map_row_chunks(
                xp,
                lambda *a, n=n: _staged(
                    xp, lambda *a: self._row_integrals(*a, n), *a, values=True
                ),
                now,
                step,
            )
            J = xp.where(exists[:, None], J, numpy.inf)
            keep = slice(None, len(todo))
            exists, tail = (as_numpy_constant(a)[keep] for a in (exists, tail))
            # (the round-off is larger for more samples)
            good = (tail < self._tol(labels, _JAXTAIL if jax else 1e-13)) | (
                (tail < self._tol(labels, 1e-5)) & (tail > 0.5 * last[todo])
            )
            done = ~exists | numpy.all(good, axis=1) | (n >= nmax)
            last[todo], nsample[todo] = tail, n
            order.append(todo)
            parts.append([a[keep] for a in (J, noise)])
            todo, n = todo[~done], min(factor * n, nmax)
        # the last result for each torus
        position = numpy.empty(len(labels), dtype=int)
        position[numpy.concatenate(order)] = numpy.arange(sum(map(len, order)))
        at = like(labels, position)
        J, noise = (xp.take(xp.concat(list(p)), at, axis=0) for p in zip(*parts))
        return J, noise, nsample

    def _row_integrals(self, labels, which, sign, n):
        out = self._integrals(labels, self.classes.rows(self.xp, which), sign, n)
        return tuple(out[key] for key in ("J", "noise", "exists", "tail"))

    def _starts(self, js, which):
        """Starting points [n,M,3] for the labels of the tori with actions js [M,3], the
        closest first, the differences in the logarithms of their actions, and the
        distance of the first (see _Torus.start)"""
        xp = self.xp
        size = xp.sum(xp.abs(js), axis=1)
        frac = xp.abs(js) / size[:, None]
        names, zero = self.classes.names, 0.0 * size
        shapes = {
            "box": (frac[:, 1], frac[:, 2]),
            "short-axis tube": (frac[:, 0], frac[:, 2]),
            "inner long-axis tube": (frac[:, 1], zero + 0.5),
            "outer long-axis tube": (frac[:, 0], frac[:, 1]),
        }
        shape = xp.stack([xp.stack(shapes[name], axis=-1) for name in names], axis=1)
        m = len(js)
        rows = like(js, numpy.arange(m))
        shape = xp.take(xp.reshape(shape, (-1, 2)), len(names) * rows + which, axis=0)
        shape = xp.log(shape / (1.0 - shape))
        d1 = stop_gradient(self.d1)
        # (as many as for the smallest delta1 under a trace)
        far = 4.0 if under_trace(d1) else -0.5 * numpy.log(float(d1))
        x = numpy.arange(-6.0, 7.0 + numpy.ceil(max(0.0, far)))
        n = len(x)
        labels = xp.concat(
            [
                xp.reshape(
                    self._const(js, numpy.repeat(x, m)) + 0.0 * xp.tile(size, (n,)),
                    (-1, 1),
                ),
                xp.tile(shape, (n, 1)),
            ],
            axis=1,
        )
        # (their order does not need the accuracy of more samples)
        J, _, _ = self._measure(
            labels, xp.tile(which, (n,)), xp.tile(_sign(xp, js), (n, 1)), nmax=_NTRACE
        )
        res = xp.log(xp.abs(J)) - xp.tile(xp.log(xp.abs(js)), (n, 1))
        noise = xp.tile(self._noise(js), (n, 1))
        misfit = xp.sum(xp.where(xp.abs(res) > noise, res, 0.0 * res) ** 2.0, axis=1)
        misfit = xp.where(xp.isfinite(misfit), misfit, numpy.inf)
        misfit = xp.reshape(misfit, (n, m))
        order = xp.argsort(misfit, axis=0)[: self.nstart]
        flat = xp.reshape(order * m + rows[None, :], (-1,))
        return (
            xp.reshape(xp.take(labels, flat, axis=0), (-1, m, 3)),
            xp.amin(misfit, axis=0),
        )

    def _noise(self, js):
        """The round-off in the logarithm of an action: that in the largest"""
        size = self.xp.sum(self.xp.abs(js), axis=1)
        return self._tol(js, 1e-13) * size[:, None] / self.xp.abs(js)

    def _tol(self, ref, tol):
        """A tolerance for float64, or for numbers with a lower precision one that is the
        same power of the round-off"""
        eps = float(self.xp.finfo(ref.dtype).eps)
        return tol ** min(1.0, numpy.log(eps) / numpy.log(numpy.finfo(float).eps))

    def _newton(self, js, which, starts, maxiter):
        """Newton's method for the labels of the tori with actions js [M,3], from each of
        the starts [n,M,3] until one converges (see _Torus._newton); returns the labels
        and whether it converged"""
        xp = self.xp
        n, m, _ = starts.shape
        target, noise = xp.log(xp.abs(js)), self._noise(js)
        sign, eps = _sign(xp, js), self._tol(js, 1e-4)
        steps = self._const(js, numpy.vstack((numpy.zeros(3), eps * numpy.eye(3))))
        # (one more, which is not used)
        starts = xp.concat([starts, starts[-1:]])
        smallest = self._tol(js, 1e-9)

        def misfit(inverse, res, noise):
            clean = xp.where(xp.abs(res) > noise, res, 0.0 * res)
            dist = xp.sum((inverse @ clean[:, :, None])[..., 0] ** 2.0, axis=1)
            return xp.where(_finite(xp, res), dist, numpy.inf)

        # The state of each torus: labels and the residual there, the matrix of the
        # step, the step and the fraction of it, the number of iterations and that of the
        # start (n when all failed), and whether it is at a new start and has converged
        def step(state, data):
            labels, res, inverse, delta, frac, niter, start, new, _ = state
            which, sign, target, noise, starts = data
            m, zero = labels.shape[0], 0.0 * labels
            one = zero[:, 0] + 1.0
            new = new > 0.5
            here = _pick(xp, new, labels, labels + frac[:, None] * delta)
            # the torus there and those for the next step
            at = xp.reshape(here[None, :, :] + steps[:, None, :], (-1, 3))
            J, torus_noise, _ = self._measure(
                at, xp.tile(which, (4,)), xp.tile(sign, (4, 1))
            )
            log = xp.log(xp.abs(xp.reshape(J, (4, m, 3)))) - target
            now, good = log[0], _finite(xp, log[0])
            safe = _pick(xp, good, now, zero)
            better = good & (
                new | (misfit(inverse, now, noise) < misfit(inverse, res, noise))
            )
            converged = good & xp.all(xp.abs(now) < 10.0 * noise, axis=1)
            # no progress because of the round-off, which is large for a small torus close
            # to the center and for a small delta1?
            rough = xp.where(torus_noise[:m] > smallest, torus_noise[:m], smallest)
            at_floor = ~better & ~new & xp.all(xp.abs(res) < rough, axis=1)
            # (no step in a direction in which there is no torus)
            jac = (log[1:] - safe[None]) / eps
            jac = xp.permute_dims(xp.where(xp.isfinite(jac), jac, 0.0), (1, 2, 0))
            jac = _pick(xp, good, jac, 0.0 * jac)
            next_inverse = xp.linalg.pinv(jac)
            next_delta = -(next_inverse @ safe[:, :, None])[..., 0]
            largest = xp.amax(xp.abs(next_delta), axis=1) / 2.0
            largest = xp.where(largest > 1.0, largest, 1.0)
            frac = xp.where(better, 1.0 / largest, frac / 2.0)
            niter = niter + xp.where(better, one, 0.0 * one)
            found = converged | at_floor
            failed = ~found & (
                (new & ~good) | (~better & (frac < 1e-6)) | (niter > maxiter)
            )
            start = start + xp.where(failed, one, 0.0 * one)
            k = like(labels, numpy.arange(n + 1))[None, :] == start[:, None]
            after = xp.sum(xp.where(k[:, :, None], starts, 0.0 * starts), axis=1)
            labels = _pick(xp, better | converged, here, labels)
            return (
                _pick(xp, failed, after, labels),
                _pick(xp, better, now, res),
                _pick(xp, better, next_inverse, inverse),
                _pick(xp, better, next_delta, delta),
                frac,
                xp.where(failed, 0.0 * niter, niter),
                start,
                failed,
                found,
            )

        zero, one = 0.0 * js, 0.0 * js[:, 0] + 1.0
        data = (which, sign, target, noise, xp.permute_dims(starts, (1, 0, 2)))
        state = (
            starts[0],
            zero + numpy.inf,
            zero[:, :, None] * zero[:, None, :],
            *(zero, one, 0.0 * one, 0.0 * one, one, 0.0 * one),
        )
        out = _iterate(
            xp,
            step,
            state,
            data,
            25 * n * maxiter,
            lambda state: (state[8] > 0.5) | (state[6] > n - 0.5),
        )
        return out[0], out[8] > 0.5

    def solve(self, js, which, maxiter):
        """The labels and the classes of the tori with actions js [M,3], whether they were
        found, and the numbers of samples that they need, or None if these are not known;
        which is the class of all tori, or None to find those"""
        xp, js = self.xp, stop_gradient(js)
        if name_of_namespace(xp) != "jax" or not _concrete(
            xp, js, self.d1, param_grad_array(self.model)
        ):
            return *_staged(
                xp, lambda js: self._solve(js, which, maxiter), js, values=True
            ), None
        # Eager jax: with a fixed number of samples (see _staged), again with more for
        # tori that need these (the error of the actions is about the square of the tail)
        out, todo = None, numpy.arange(len(js))
        nsample = numpy.full(len(js), _NTRACE)
        for n in (_NTRACE, 8 * _NTRACE, self.nmax):
            size = min(bucket_size(len(todo)), len(js))
            index = numpy.append(todo, numpy.repeat(todo[-1:], size - len(todo)))
            tori = copy.copy(self)
            tori.ntrace = n

            def stage(js, tori=tori, n=n):
                labels, now, found = tori._solve(js, which, maxiter)
                tail = tori._row_integrals(labels, now, _sign(xp, js), n)[3]
                return labels, now, found, xp.amax(tail, axis=1)

            new = _staged(xp, stage, xp.take(js, like(js, index), axis=0), values=True)
            if out is None:
                out = new
            else:
                better = as_numpy_constant(new[2])[: len(todo)]
                position = numpy.arange(len(js))
                position[todo[better]] = len(js) + numpy.flatnonzero(better)
                nsample[todo[better]] = n
                both = [xp.concat([a, b]) for a, b in zip(out, new)]
                out = _take(xp, both, like(js, position))
            found, tail = map(as_numpy_constant, out[2:])
            todo = numpy.flatnonzero(~found | (tail > self._tol(js, 1e-7)))
            if len(todo) == 0:
                break
        if numpy.any(found & (tail > self._tol(js, _JAXTAIL))):
            _, _, nsample = self._measure(*out[:2], _sign(xp, js))
        return *out[:3], nsample

    def _solve(self, js, which, maxiter):
        xp, m = self.xp, len(js)
        # (as in actionAngleStaeckelTriaxialInverse._setup_torus: first with few
        # iterations if there are several classes)
        classes = range(len(self.classes.names)) if which is None else (which,)
        n = len(classes)
        which = like(js, numpy.repeat(numpy.array(classes), m))
        every = xp.tile(js, (n, 1))
        rotation = self.classes.rows(xp, which)["rotation"]
        possible = xp.all((every > 0.0) | (rotation & (every != 0.0)), axis=1)
        starts, distance = self._starts(every, which)
        distance = xp.where(possible, distance, numpy.inf)
        passes = [(self.nstart, maxiter)]
        if n > 1:
            passes.insert(0, (1, min(self.nclass, maxiter)))
        if has_concrete_truth_value(xp.all(possible)):
            labels, found = self._search(every, which, starts, distance, passes, m)
        else:
            labels, found = starts[0], ~possible & possible
            for nstart, niter in passes:
                new, new_found = lazy_cond(
                    xp,
                    ~xp.all(xp.any(xp.reshape(found, (n, m)), axis=0)),
                    lambda nstart=nstart, niter=niter: self._newton(
                        every, which, starts[:nstart], niter
                    ),
                    lambda: (labels * 1.0, found & found),
                )
                new_found = new_found & possible
                labels, found = _pick(xp, new_found, new, labels), found | new_found
        # the closest of those that were found
        large = 1.0 / xp.finfo(js.dtype).eps ** 2.0
        distance = xp.where(distance < large, distance, large)
        distance = xp.reshape(xp.where(found, distance, numpy.inf), (n, m))
        at = xp.argmin(distance, axis=0) * m + like(js, numpy.arange(m))
        return tuple(xp.take(a, at, axis=0) for a in (labels, which, found))

    def _search(self, js, which, starts, distance, passes, m):
        """The labels of tori with actions js, the same m for several classes, for the
        first class for which there is one in the order of distance, without a trace"""
        xp = self.xp
        distance = as_numpy_constant(distance).reshape((-1, m))
        order = numpy.argsort(distance, axis=0, kind="stable") * m + numpy.arange(m)
        labels, found = starts[0], numpy.zeros(len(js), dtype=bool)
        for nstart, niter in passes:
            for indx in order:
                done = numpy.any(found.reshape((-1, m)), axis=0)
                todo = indx[~done & numpy.isfinite(distance.ravel()[indx])]
                if len(todo) == 0:
                    continue
                at = like(js, todo)
                new, new_found = self._newton(
                    xp.take(js, at, axis=0),
                    xp.take(which, at, axis=0),
                    xp.take(starts[:nstart], at, axis=1),
                    niter,
                )
                found[todo] = as_numpy_constant(new_found)
                position = numpy.arange(len(js))
                position[todo] = len(js) + numpy.arange(len(todo))
                labels = xp.take(xp.concat([labels, new]), like(js, position), axis=0)
        return labels, like(js, found)

    def build(self, labels, js, which, derivatives, nsample=None):
        """Tables for the evaluation of the tori with these labels and classes, which have
        actions js [M,3], on which the labels depend for derivatives, for nsample samples
        [M] if these are known"""
        xp = self.xp
        labels, sign = stop_gradient(labels), _sign(xp, stop_gradient(js))
        if nsample is None:
            _, _, nsample = self._measure(labels, which, sign)
        m = len(js)
        nsample = numpy.full(m, _NTRACE) if nsample is None else nsample
        order, parts = [], []
        for n in numpy.unique(nsample).tolist():
            indx = numpy.flatnonzero(nsample == n)
            order.append(indx)
            at = like(js, indx)
            args = [labels, js, which, sign]
            if len(indx) < m:
                args = [xp.take(a, at, axis=0) for a in args]
            parts.append(
                _staged(xp, lambda *a, n=n: self._tables(*a, n, derivatives), *args)
            )
        order = numpy.concatenate(order)
        nodes = _grid(nsample[order])
        out = {
            key: xp.concat([part[key] for part in parts])
            if len(parts) > 1
            else parts[0][key]
            for key in parts[0]
        }
        inverse = numpy.argsort(order)
        table = out.pop("table")
        if len(parts) > 1:
            at = like(js, inverse)
            out = {key: xp.take(a, at, axis=0) for key, a in out.items()}
        # the first row of each torus in the table and its number of nodes
        first = numpy.concatenate(([0], numpy.cumsum(3 * nodes)[:-1]))[inverse]
        out["first"], out["nodes"] = like(js, first), like(js, nodes[inverse])
        return Tables(xp, self, out, table, which, nsample)

    def _tables(self, labels, js, which, sign, n, derivatives):
        xp, rows = self.xp, self.classes.rows(self.xp, which)
        if derivatives:
            # one step of Newton's method for the labels, with their derivatives; the
            # matrix from differences of fourth order
            log = lambda at, times=1: xp.log(
                xp.abs(
                    self._integrals(
                        at,
                        {
                            k: xp.tile(v, (times,) + (1,) * (v.ndim - 1))
                            for k, v in rows.items()
                        },
                        xp.tile(sign, (times, 1)),
                        n,
                        series=False,
                    )["J"]
                )
            )
            eps, unit = 1e-3, numpy.eye(3)
            shifts = numpy.concatenate([f * eps * unit for f in (1.0, -1.0, 2.0, -2.0)])
            at = labels[None] + self._const(js, shifts)[:, None, :]
            J = xp.reshape(
                stop_gradient(log(xp.reshape(at, (-1, 3)), 12)), (4, 3, -1, 3)
            )
            jac = (8.0 * (J[0] - J[1]) - (J[2] - J[3])) / 12.0 / eps
            inverse = stop_gradient(_inverse3(xp, xp.permute_dims(jac, (1, 2, 0))))
            step = (inverse @ (xp.log(xp.abs(js)) - log(labels))[:, :, None])[..., 0]
            labels = labels + (step - stop_gradient(step))
        out = self._integrals(labels, rows, sign, n)
        co, k = out["series"], numpy.arange(n // 2)
        # The integral without its secular part and its first two derivatives, and P and
        # its derivatives, at the nodes
        const = lambda a: xp.asarray(like(labels, a), dtype=co.dtype)
        # (the first function is the third integral in the fixed Staeckel potential)
        co = xp.take(co, like(js, numpy.array([2, 4, 5, 6, 3])), axis=2)
        g = co[:, :, :4] * const(1.0 * (k > 0))
        P = co[:, :, 4:]
        grid = int(_grid(n))
        series = xp.concat(
            [
                *(
                    g * const(f)
                    for f in (1.0 / (1j * numpy.maximum(k, 1)), 1.0 + 0j * k, 1j * k)
                ),
                *(P * const(f) for f in (1.0 + 0j * k, 1j * k, -(k**2.0) + 0j)),
            ],
            axis=2,
        )
        table = xp.fft.irfft(series * grid, n=grid, axis=3)
        mean = xp.real(co[:, :, :4, 0])
        # the integral at the phase at which the contributions to the angles vanish
        start = xp.where(
            rows["radial"][:, :, None],
            table[:, :, :4, 3 * grid // 4],
            table[:, :, :4, 0],
        )
        return {
            "table": xp.reshape(xp.permute_dims(table, (0, 1, 3, 2)), (-1, 15)),
            "mean": mean,
            "start": start,
            "dIdJ": _inverse3(xp, out["dJdI"]),
            "sign": sign,
            "tail": xp.amax(out["tail"], axis=1),
            "center": out["center"],
            "ampl": out["ampl"],
        }


def _grid(n):
    """The number of nodes of the tables of a series of n samples: more than enough at
    n = _NTRACE, which many tori do not need"""
    return numpy.where(numpy.asarray(n) == _NTRACE, 4, 8) * n


class Tables(_Pickled):
    """The evaluation of tori at any angles"""

    def __init__(self, xp, tori, torus, table, which, nsample):
        self.xp, self.tori, self.table, self.which = xp, tori, table, which
        self.nsample = nsample
        self.torus = {**torus, **tori.classes.rows(xp, which)}
        self.Omega = torus["dIdJ"][:, 0]

    def on(self, xp, tori, ref):
        """These tables, of numpy arrays, on the backend of ref"""
        out = copy.copy(self)
        out.xp, out.tori = xp, tori
        out.table, out.which, out.Omega = like(ref, self.table, self.which, self.Omega)
        out.torus = {key: like(ref, a) for key, a in self.torus.items()}
        return out

    def _lookup(self, table, r, psi):
        """The four integrals without their secular parts and P at the phases psi [n,3],
        and the derivatives of the integrals: [n,3,5] and [n,3,4]. The first is the third
        in the fixed Staeckel potential of the torus, the others those along the tori"""
        xp = self.xp
        x = psi / (2.0 * numpy.pi)
        x = (x - xp.floor(x)) * r["nodes"][:, None]
        i = stop_gradient(xp.astype(xp.floor(x), r["nodes"].dtype))
        i = xp.where(i < r["nodes"][:, None], i, 0 * i)
        s = (x - i)[:, :, None]
        h = (2.0 * numpy.pi / r["nodes"])[:, None, None]
        base = r["first"][:, None] + r["nodes"][:, None] * self._k(i)
        after = xp.where(i + 1 < r["nodes"][:, None], i + 1, 0 * i)
        at = lambda i: xp.reshape(
            xp.take(table, xp.reshape(base + i, (-1,)), axis=0), (-1, 3, 15)
        )
        v0, v1 = at(i), at(after)
        # (value, first, and second derivative) of the four functions
        cols = lambda v: [
            xp.concat([v[..., 4 * d : 4 * d + 4], v[..., 12 + d : 13 + d]], axis=-1)
            for d in range(3)
        ]
        (f0, d0, a0), (f1, d1, a1) = cols(v0), cols(v1)
        d0, d1, a0, a1 = d0 * h, d1 * h, a0 * h**2.0, a1 * h**2.0
        c3 = 10.0 * (f1 - f0) - 6.0 * d0 - 4.0 * d1 - 1.5 * a0 + 0.5 * a1
        c4 = -15.0 * (f1 - f0) + 8.0 * d0 + 7.0 * d1 + 1.5 * a0 - a1
        c5 = 6.0 * (f1 - f0) - 3.0 * (d0 + d1) - 0.5 * (a0 - a1)
        value = f0 + s * (d0 + s * (0.5 * a0 + s * (c3 + s * (c4 + s * c5))))
        slope = d0 + s * (a0 + s * (3.0 * c3 + s * (4.0 * c4 + s * 5.0 * c5)))
        return value, (slope / h)[..., :4]

    def _k(self, i):
        return like(i, numpy.arange(3))[None, :]

    def _integral(self, table, r, psi):
        """_Torus._integral for the three coordinates [n,3,4], its derivatives, and P"""
        value, slope = self._lookup(table, r, psi)
        turned = (psi - r["zero"])[:, :, None]
        return (
            r["mean"] * turned + (value[..., :4] - r["start"]),
            r["mean"] + slope,
            value[..., 4],
        )

    def _phase(self, table, r, x, psi):
        """_Torus._phase from the starting phases psi [n,3]"""
        xp = self.xp
        turn = numpy.pi * xp.floor(x / numpy.pi)
        tol = self.tori._tol(x, 1e-9)

        def step(state, data):
            psi, lo, hi, _ = state
            r, x = data
            mean = r["mean"][..., 0]
            value, slope, _ = self._integral(table, r, psi)
            diff = value[..., 0] / mean - x
            lo, hi = xp.where(diff < 0.0, psi, lo), xp.where(diff < 0.0, hi, psi)
            new = psi - diff / (slope[..., 0] / mean)
            # (a converged point is at an edge of its bracket)
            new = xp.where((new >= lo) & (new <= hi), new, 0.5 * (lo + hi))
            change = xp.abs(new - psi) / (1.0 + xp.abs(psi))
            return new, lo, hi, xp.amax(change, axis=1)

        lo = r["zero"] + turn
        hi = lo + numpy.pi
        psi = xp.where((psi >= lo) & (psi <= hi), psi, 0.5 * (lo + hi))
        state = (psi, lo, hi, 0.0 * x[:, 0] + numpy.inf)
        return _iterate(xp, step, state, (r, x), 60, lambda state: state[3] < tol)[0]

    def _angles(self, table, r, psi, theta):
        """The differences with the angles theta at the phases psi, and their derivatives
        [n,3,3] with respect to the x_k of _Torus.__call__"""
        xp = self.xp
        value, slope, _ = self._integral(table, r, psi)
        total = xp.sum(r["sign"][:, :, None] * value[..., 1:], axis=1)
        ratio = r["sign"] * r["mean"][..., 0] / slope[..., 0]
        matrix = (slope[..., 1:] * ratio[:, :, None]) @ r["dIdJ"]
        return (
            (total[:, None, :] @ r["dIdJ"])[:, 0] - theta,
            xp.permute_dims(matrix, (0, 2, 1)),
        )

    def __call__(self, which, theta, maxiter):
        """The coordinates y and momenta p [n,3] at the angles theta [n,3] of the tori
        which [n], and whether the solution for the phases converged"""
        xp = self.xp
        theta = theta - 2.0 * numpy.pi * stop_gradient(
            xp.floor((theta + numpy.pi) / (2.0 * numpy.pi))
        )
        r = dict(zip(self.torus, _rows_for(xp, [*self.torus.values()], which)))
        r["zero"] = xp.where(r["radial"], -_HALFPI + 0.0 * theta, 0.0 * theta)
        held = {key: stop_gradient(a) for key, a in r.items()}
        table, target = stop_gradient(self.table), stop_gradient(theta)
        largest = lambda a: xp.amax(xp.abs(a), axis=1)
        tight, loose, floor = (self.tori._tol(theta, t) for t in (1e-12, 1e-9, 1e-10))

        # The state of each point: x and the phases, the difference with the angles, the
        # step, the fraction of it, the numbers of steps and of times that this was
        # halved, whether it is new, and whether it is done and has converged
        def step(state, data):
            held, target = data
            x, psi, res, delta, frac, niter, nhalf, new, _, _ = state
            at = x - frac[:, None] * delta
            here = self._phase(table, held, at, psi)
            now, matrix = self._angles(table, held, here, target)
            last, size = largest(res), largest(now)
            worse = (new < 0.5) & (size > last) & (last > floor) & (nhalf < 19.5)
            found = ~worse & ((size < tight) | ((size < loose) & (size > 0.5 * last)))
            stop = found | (~worse & (niter > maxiter - 0.5))
            inverse = _inverse3(xp, matrix)
            move = (inverse @ now[:, :, None])[..., 0]
            most = largest(move)
            return (
                _pick(xp, worse, x, at),
                _pick(xp, worse, psi, here),
                _pick(xp, worse, res, now),
                _pick(xp, worse, delta, move),
                xp.where(worse, frac / 2.0, 1.5 / xp.where(most > 1.5, most, 1.5)),
                xp.where(worse, niter, niter + 1.0),
                xp.where(worse, nhalf + 1.0, 0.0 * nhalf),
                0.0 * new,
                stop,
                found,
            )

        zero, one = 0.0 * target, 0.0 * target[:, 0] + 1.0
        x = held["sign"] * target
        state = (
            *(x, held["zero"] + x, zero + numpy.inf, zero, one),
            *(0.0 * one, 0.0 * one, one, 0.0 * one, 0.0 * one),
        )
        out = _iterate(
            xp, step, state, (held, target), 25 * maxiter, lambda state: state[8] > 0.5
        )
        psi, found = out[1], out[9] > 0.5
        # one step of Newton's method, for the derivatives
        res, matrix = self._angles(self.table, r, psi, theta)
        inverse = stop_gradient(_inverse3(xp, matrix))
        _, slope, _ = self._integral(table, held, psi)
        ratio = held["mean"][..., 0] / slope[..., 0]
        move = -(inverse @ res[:, :, None])[..., 0] * ratio
        psi = psi + (move - stop_gradient(move))
        P = self._lookup(self.table, r, psi)[0][..., 4]
        p = r["sign"] * P * xp.where(r["rotation"], 0.0 * psi + 1.0, xp.cos(psi))
        p = xp.where(r["mirror"], -p, p)
        y = self.tori._coord(psi[:, :, None], r, r["center"], r["ampl"])[..., 0]
        return y, p, found


class TorusSet(_Pickled):
    """The set-up tori with actions js [M,3]"""

    def __init__(self, xp, solver, js, params):
        self.xp, self.solver, self.js, self.params = xp, solver, js, params
        if xp is numpy:  # (with the names of the array API, also for numpy 1)
            import array_api_compat.numpy as xp
        solver.xp = xp

    def possible(self, which):
        """Whether the signs of the actions are those of tori (True under a trace)"""
        xp, table = self.xp, self.solver.classes.tables["rotation"]
        table = table if which is None else table[which : which + 1]
        fine = [
            xp.all((self.js > 0.0) | (like(self.js, rot) & (self.js != 0.0)), axis=1)
            for rot in table
        ]
        return not concretely_true(~xp.all(xp.any(xp.stack(fine), axis=0)))

    def solve(self, which, maxiter):
        """Find the tori; returns the actions of the first that does not exist"""
        xp = self.xp
        labels, self.which, found, nsample = self.solver.solve(self.js, which, maxiter)
        if has_concrete_truth_value(xp.all(found)):
            missing = as_numpy_constant(self.js)[~as_numpy_constant(found)]
            if len(missing) > 0:
                return missing[0]
        self.labels = xp.where(found[:, None], labels, numpy.nan)
        self.tables = self._build(self.js, self.labels, self.which, nsample)
        return None

    def from_labels(self, labels, classes):
        """Set up tori that were found before"""
        names = self.solver.classes.names
        self.labels = labels
        self.which = numpy.array([names.index(name) for name in classes])
        self.tables = self._build(self.js, self.labels, self.which)

    def _build(self, js, labels, which, nsample=None):
        args = (js, *self.params)
        derivatives = not eager_memo_applies(None, *args)
        return self.solver.build(labels, js, which, derivatives, nsample)

    def known_classes(self):
        """The orbit classes of the tori (none under a trace)"""
        if not _concrete(self.xp, self.which):
            return []
        return [self.solver.classes.names[c] for c in as_numpy_constant(self.which)]

    def unresolved(self, largest):
        """The tori with Fourier series that did not converge (none under a trace)"""
        tail = self.tables.torus["tail"]
        if not _concrete(self.xp, tail):
            return []
        largest = self.solver._tol(tail, largest)
        return numpy.flatnonzero(as_numpy_constant(tail) > largest)

    def _on(self, args):
        """This set for arguments on jax/torch, for tori that were set up with numpy"""
        if self.xp is not numpy:
            return self
        xp, ref = get_namespace(*args), next(filter(is_backend_array, args), None)
        ref = coerce_coords(xp, args[0]) if ref is None else ref
        out = copy.copy(self)
        out.xp, out.solver = xp, copy.copy(self.solver)
        out.solver.xp = xp
        out.js, out.labels, out.which = like(ref, self.js, self.labels, self.which)
        out.tables = self.tables.on(xp, out.solver, ref)
        return out

    def _find(self, js):
        """The tables of the tori with actions js, and which of these are those with each
        of the actions"""
        xp = self.xp
        # (that of single-precision actions is larger)
        tol = max(1e-10, 4.0 * max(float(xp.finfo(j.dtype).eps) for j in js))
        js = xp.broadcast_arrays(*at_least_float64(*js))
        at = xp.stack([xp.reshape(j, (-1,)) for j in js], axis=1)

        def closest(at):
            dev = xp.amax(xp.abs(self.js[None] - at[:, None]), axis=2)
            size = 1.0 + xp.amax(xp.abs(at), axis=1)
            return xp.argmin(dev, axis=1), xp.amin(dev, axis=1) <= tol * size

        step = max(1, _CHUNK // len(self.js))
        which, found = map_row_chunks(xp, closest, (stop_gradient(at),), step)
        if concretely_true(~xp.all(found)):
            j = as_numpy_constant(at)[~as_numpy_constant(found)][0]
            raise ValueError(
                f"(jr,jphi,jz) = ({j[0]},{j[1]},{j[2]}) is not one of the set-up tori"
            )
        tables = self.tables
        if not eager_memo_applies(None, at):
            # tori that depend on these actions, for the derivatives
            labels = xp.take(self.labels, which, axis=0)
            labels = xp.where(found[:, None], labels, numpy.nan)
            nsample = self.tables.nsample
            if has_concrete_truth_value(xp.all(found)):
                nsample = nsample[as_numpy_constant(which)]
            else:
                nsample = numpy.full(len(at), numpy.amax(nsample))
            tables = self._build(
                at, labels, xp.take(self.which, which, axis=0), nsample
            )
            which = like(at, numpy.arange(len(at)))
        return tables, xp.reshape(which, tuple(js[0].shape))

    def __call__(self, js, angles, maxiter):
        """The namespace, the coordinates and momenta [n,3], whether the solution for the
        phases converged, the frequencies [n,3], and the shape of the input"""
        self = self._on((*js, *angles))
        xp = self.xp
        args = coerce_coords(xp, *js, *angles, device=device_of(self.js))
        tables, which = self._find(args[:3])
        which, *theta = xp.broadcast_arrays(which, *at_least_float64(*args[3:]))
        shape = tuple(which.shape)
        which = xp.reshape(which, (-1,))
        theta = xp.stack([xp.reshape(a, (-1,)) for a in theta], axis=1)
        y, p, found = tables(which, theta, maxiter)
        return xp, y, p, found, _rows_for(xp, [tables.Omega], which)[0], shape

    def Freqs(self, js):
        """The frequencies"""
        self = self._on(js)
        xp = self.xp
        tables, which = self._find(coerce_coords(xp, *js, device=device_of(self.js)))
        (Omega,) = _rows_for(xp, [tables.Omega], xp.reshape(which, (-1,)))
        Omega = [xp.reshape(Omega[:, k], tuple(which.shape)) for k in range(3)]
        ins = [j for j in js if is_backend_array(j)]
        return tuple(match_input_dtype(a, *ins) for a in Omega)

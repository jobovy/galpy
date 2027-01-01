# jax/torch implementation of actionAngleStaeckelTriaxial.from_inverse: each point has
# its own Staeckel potential, that of the torus of the inverse through it, which is found
# by iteration (see _iterate_reference in actionAngleStaeckelTriaxial for the method and
# for the numpy path). As in actionAngleStaeckelTriaxial_backend, the three coordinates of
# N points are 3N rows of one batch. The iteration has no derivatives; a last step of
# Newton's method gives these
import copy

import numpy

from ..backend import get_namespace
from ..backend._coerce import cotangent_cut
from ..backend._namespaces import (
    eager_memo_applies,
    like,
    stop_gradient,
)
from . import actionAngleStaeckelTriaxial_backend as _bk
from .actionAngleStaeckelTriaxialInverse_backend import (
    _inverse3,
    _iterate,
    _pick,
    nearby_models,
    reference_partials,
)

_HALFPI = numpy.pi / 2.0
# what the set-up of a point consists of, with the number of columns
_COLUMNS = {"Dx": 1, "Dy": 1, "d1": 1, "coords": 3, "momenta": 3, "kinetic": 5}
_COLUMNS["vLv"] = 1
# relative steps in the reference point for the matrix of its derivatives
_EPS = 1e-3


def _pack(xp, s):
    """The set-up s of N points as an array [N,m]"""
    columns = []
    for key, n in _COLUMNS.items():
        columns.extend([s[key]] if n == 1 else [s[key][ii] for ii in range(n)])
    return xp.stack(columns, axis=1)


def _unpack(points):
    out, ii = {}, 0
    for key, n in _COLUMNS.items():
        out[key] = (
            points[:, ii] if n == 1 else tuple(points[:, ii + k] for k in range(n))
        )
        ii += n
    return out


def _rows_of_F(xp, model, zero):
    """What _F uses of the N Staeckel potentials model, where zero is 0 for each"""
    tile = lambda a: xp.concat([a, a, a])
    column = lambda a: zero + (xp.reshape(a, (-1,)) if numpy.ndim(a) else a)
    # each coordinate varies along a line on which the other two have their reference
    # values, see TriaxialStaeckelWrapperPotential._line
    lam0, mu0, nu0 = map(column, model._ref)
    others = xp.concat([mu0, lam0, lam0]), xp.concat([nu0, nu0, mu0])
    F0 = column(model._F0)
    ends = [[column(c) for c in corr] for corr in model._corr]
    rows = {
        "other0": others[0],
        "other1": others[1],
        "fac": xp.concat([zero, F0 / (lam0 - nu0), F0 / (lam0 - mu0)]),
        # the corrections of F at the ends (those for u are not used for p) and for p
        **{f"end{ii}": xp.concat([a, a, b]) for ii, (a, b) in enumerate(zip(*ends))},
        **{
            f"mid{ii}": tile(column(a))
            for ii, a in enumerate((*model._curv_mu, model._corr_mu, *model._line_mu))
        },
    }
    for ii, slope in enumerate(model._slopes_of_squares(others)):
        rows[f"slope{ii}"] = slope
    return rows


def make_rows(xp, s, model):
    """The rows for all coordinates of the points s with the Staeckel potentials model,
    as those of actionAngleStaeckelTriaxial_backend"""
    Dx, Dy, d1 = (s[key] for key in ("Dx", "Dy", "d1"))
    (u, p, q), (pu, pp, pq) = s["coords"], s["momenta"]
    zero = 0.0 * Dx
    lam, mu = Dx + d1 * xp.sinh(u) ** 2.0, Dy + d1 * xp.sin(p) ** 2.0
    nu = Dy * xp.sin(q) ** 2.0
    tile = lambda a: xp.concat([a, a, a])
    rows = {
        "base": xp.concat([Dx, Dy, zero]),
        "scale": xp.concat([d1, d1, Dy]),
        "Dx": tile(Dx),
        "Dy": tile(Dy),
        "x0": xp.concat([u, p, q]),
        **_rows_of_F(xp, model, zero),
    }
    rows["is_u"] = _bk.by_coordinate(rows["x0"], [True, False, False])
    rows["is_p"] = _bk.by_coordinate(rows["x0"], [False, True, False])
    # the potential and F at the point and at nu = 0
    pair = lambda a, b: xp.stack([a, b], axis=1)
    Phi = model._potential_tau(pair(lam, lam), pair(mu, mu), pair(nu, zero))
    Phi, Phi_zero = Phi[:, 0], Phi[:, 1]
    tau0 = xp.concat([lam, mu, nu])
    n = len(lam)
    at = _F(xp, model, pair(tau0, xp.concat([lam, mu, zero])), rows)
    F, Fzero = at[:, 0], tile(at[2 * n :, 1])
    Flam, Fmu, Fnu = F[:n], F[n : 2 * n], F[2 * n :]
    # G(tau), see actionAngleStaeckelTriaxial._separate_model: m is the coordinate whose
    # reference is that of the point, and that of the third, n, is nu=0 or mu
    v2 = 2.0 * s["kinetic"][0]
    E = v2 / 2.0 + Phi
    m, third = xp.concat([mu, lam, lam]), xp.concat([nu, nu, mu])
    ref = xp.concat([zero, zero, mu])
    Fref = xp.concat([Fzero[: 2 * n], Fmu])
    far = xp.maximum(m - ref, 1e-7 * tile(Dx))
    lin0, lin1 = xp.concat([Fmu, Flam, Flam]) / far, -Fref / far
    Phi0 = xp.concat([Phi_zero, Phi_zero, Phi])
    rows.update(
        E=tile(E),
        a=tile(E) * (tau0 + m)
        - (tau0 - ref) * Phi0
        - (tile(s["vLv"]) - third * tile(v2)) / 2.0,
        F0=xp.concat([Flam, Fmu, Fnu]) - lin0 * (tau0 - ref) - lin1 * (tau0 - m),
        tau0=tau0,
        m=m,
        ref=ref,
        G0=xp.concat([pu**2.0 * lam, -(pp**2.0) * mu, pq**2.0 * (Dx - nu)]) / 2.0,
        lin0=lin0,
        lin1=lin1,
    )
    # (used by every integral: see cotangent_cut)
    return {
        key: val if key in ("is_u", "is_p") else cotangent_cut(xp, val)
        for key, val in rows.items()
    }


def _F(xp, model, tau, r, deriv=False):
    """The function F of the coordinate of each row at tau [3N,...], for rows r, or its
    derivative"""
    r = {key: _bk._wide(val, tau) for key, val in r.items()}
    line = model._on_line(
        tau,
        (r["other0"], r["other1"]),
        [r[f"slope{ii}"] for ii in range(3)],
        r["fac"],
        deriv,
    )
    # (tau in the range of mu also where that is not used, for the derivatives)
    mid = model._correct_mu(
        xp.where(r["is_p"], tau, r["Dy"]), *line, *(r[f"mid{ii}"] for ii in range(5))
    )[int(deriv)]
    end = model._correct_end(tau, *line, *(r[f"end{ii}"] for ii in range(5)))
    end = end[int(deriv)]
    return xp.where(r["is_p"], mid, end)


def momentum2(model, x, rows, round_error=None):
    """The squared momentum of u, p, or q, and, for a round_error, its rounding error;
    as actionAngleStaeckelTriaxial._G_model"""
    xp = get_namespace(x)
    tau = _bk._tau(xp, x, rows)
    r = {key: _bk._wide(val, x) for key, val in rows.items()}
    diff = r["scale"] * _bk._hsin(xp, x - r["x0"], rows)
    diff = diff * _bk._hsin(xp, x + r["x0"], rows)
    F = _F(xp, model, tau, rows)
    F = F - r["lin0"] * (tau - r["ref"]) - r["lin1"] * (tau - r["m"])
    G = diff * (r["E"] * (tau + r["tau0"]) - r["a"]) - (F - r["F0"]) + r["G0"]
    weight = 2.0 / xp.where(r["is_u"], tau, xp.where(r["is_p"], -tau, r["Dx"] - tau))
    if round_error is None:
        return weight * G
    terms = [r["E"] * t**2.0 for t in (tau, r["tau0"])]
    terms += [r["a"] * t for t in (tau, r["tau0"])] + [F, r["F0"], r["G0"]]
    return weight * G, round_error * xp.abs(weight) * sum(map(xp.abs, terms))


def F_partials(model, tau, rows):
    """The derivatives [3N,3,n] of F at tau [3N,n] with respect to the reference values,
    for rows with those of nearby models, see add_reference_partials"""
    xp, n = get_namespace(tau), tau.shape[1]
    m = rows["near_weight"].shape[1]
    flat = lambda a: xp.reshape(a, (-1,))
    # each of the nearby models as a row of its own
    many = {key[5:]: flat(a) for key, a in rows.items() if key[:5] == "near_"}
    for key in ("is_p", "Dy"):
        many[key] = flat(xp.broadcast_to(rows[key][:, None], (len(tau), m)))
    at = xp.reshape(xp.broadcast_to(tau[:, None], (len(tau), m, n)), (-1, n))
    out = _F(xp, model, at, many) * many["weight"][:, None]
    return xp.sum(xp.reshape(out, (len(tau), 3, -1, n)), axis=2)


def add_reference_partials(xp, model, rows, limits):
    """Add the nearby models and the derivatives of the reference values with respect to
    the integrals to the rows, such that the integrals over the orbit include the change
    of the Staeckel potential from torus to torus"""
    n = len(rows["x0"]) // 3
    near, weights = nearby_models(xp, model)
    table = lambda a: xp.permute_dims(xp.reshape(a, (3, -1, n)), (0, 2, 1))
    # (rows are in the order of the coordinates, [3,n], and not that of reference_partials)
    swap = lambda a: xp.permute_dims(a, (1, 0, *range(2, a.ndim)))
    by_point = lambda a: swap(xp.reshape(a, (3, n, *a.shape[1:])))
    by_row = lambda a: xp.reshape(swap(a), (3 * n, *a.shape[2:]))
    new = _rows_of_F(xp, near, 0.0 * xp.reshape(weights, (-1,)))
    new["weight"] = xp.tile(xp.reshape(weights, (-1,)), (3,))
    new = {f"near_{key}": xp.reshape(table(a), (3 * n, -1)) for key, a in new.items()}
    rows = {**rows, **new}
    wide = {key: a[:, None] for key, a in rows.items()}

    def slope(tau):
        G = 2.0 * wide["E"] * tau - wide["a"] + wide["lin0"] + wide["lin1"]
        return G - _F(xp, model, tau, rows, deriv=True)

    lo, hi, at_min, at_max = limits
    dref = reference_partials(
        xp,
        [by_point(_bk._tau(xp, x, rows)) for x in (lo, hi)],
        [by_point(~at) for at in (at_min, at_max)],
        (rows["Dx"][0], rows["Dy"][0]),
        lambda tau: by_point(slope(by_row(tau))),
        lambda tau: by_point(F_partials(model, by_row(tau), rows)),
    )
    rows["dref"] = xp.tile(xp.reshape(dref, (n, 9)), (3, 1))
    return rows


def _with_reference(model, ref):
    """The Staeckel potentials with reference points ref [N,3]"""
    model = copy.copy(model)
    model._set_reference(*(ref[:, k : k + 1] for k in range(3)))
    return model


class Models:
    """The Staeckel potentials of the tori through points

    model is one with the focal lengths and any reference point, scan has the parameters
    of limits, reference is actionAngleStaeckelTriaxial's _reference, and constants are the
    maximum number of iterations and the changes at which these stop and are converged"""

    def __init__(self, xp, model, scan, reference, constants):
        self.xp, self.model, self._scan = xp, model, scan
        self._reference, self._constants = reference, constants

    def limits(self, model, rows):
        """The ranges of the coordinates in the potentials model"""
        return _bk.limits(
            self.xp,
            lambda x, rows, **kw: momentum2(model, x, rows, **kw),
            rows,
            *self._scan,
            strict=False,
        )

    def _new(self, limits, is_long):
        """The reference points [N,3] that follow from the ranges of the coordinates,
        without a range in u or p any, and whether that is so"""
        xp, (lo, hi, *_) = self.xp, limits
        ends = xp.reshape(xp.stack([lo, hi]), (2, 3, -1))
        none = ~(
            (ends[1, 0] > ends[0, 0])
            & (ends[1, 1] > ends[0, 1])
            & (ends[0, 1] < _HALFPI)
        )
        regular = like(ends, numpy.array([[0.3, 0.3, 0.3], [0.7, 0.7, 0.7]]))
        ends = xp.where(none[None, None, :], regular[:, :, None], ends)
        new = xp.stack(
            self._reference(*(ends[:, k] for k in range(3)), is_long), axis=1
        )
        none = none | ~((new[:, 0] > 0.0) & self._between_foci(new))
        return xp.where(none[:, None], 0.5, new), none

    def _between_foci(self, ref):
        """Whether mu0 is between the foci, also with rounding"""
        Dx, Dy, _ = self.model._foci
        mu0 = Dy + (Dx - Dy) * self.xp.sin(ref[:, 1]) ** 2.0
        return (mu0 > Dy) & (mu0 < Dx)

    def _next(self, ref, points, own, is_long):
        """The reference points that follow from the tori in the potentials with those
        ref; is_long is whether to treat these as long-axis tubes, but for own, whether
        they are is used. Also returns whether there are none and the ranges"""
        model = _with_reference(self.model, ref)
        limits = self.limits(model, make_rows(self.xp, _unpack(points), model))
        found = limits[3][2 * len(ref) :]
        return *self._new(limits, self.xp.where(own, found, is_long)), limits

    def solve(self, s, start, long_axis):
        """The reference points of the points s and their last change, infinite for a torus
        that does not exist, where start has the ranges in the approximation at each point;
        long_axis is whether the inverse has long-axis tubes, None if it has several
        classes"""
        xp = self.xp
        nmax, tol, _ = self._constants
        points = stop_gradient(_pack(xp, s))
        start = [stop_gradient(a) for a in start]
        n = len(points)
        zero = 0.0 * points[:, 0]
        found = start[3][2 * n :]
        given = (
            found
            if long_axis is None
            else (found | True if long_axis else found & False)
        )
        first, none = self._new(start, given)
        # the start of the second attempt, see below
        second, _ = self._new(start, found)

        # The state of each point: reference point, its last change and that before it, the
        # step, the number of iterations, whether to use the class of each iteration, and
        # whether it is finished
        def step(state, data):
            ref, change, last, step, niter, own, _ = state
            points, given, second = data
            own = own > 0.5
            new, none, limits = self._next(ref, points, own, given)
            found = limits[3][2 * len(ref) :]
            diff = new - ref
            change = xp.amax(xp.abs(diff), axis=1)
            # The step follows from how much the last one changed the difference (secant
            # method), see actionAngleStaeckelTriaxial._iterate_reference
            dd = last - diff
            size = xp.sum(dd**2.0, axis=1)
            secant = step * xp.sum(last * dd, axis=1) / xp.where(size > 0.0, size, 1.0)
            good = (secant > 0.02) & (secant < 5.0) & (size > 0.0)
            larger = xp.where(step < 2.5, 2.0 * step, 5.0)
            other = xp.where(xp.sum(last * diff, axis=1) > 0.0, larger, 0.3)
            step = xp.where(niter > 3.5, xp.where(good, secant, other), step)
            # (q0 is larger than pi/4 for long-axis tubes, for which it is fixed)
            fixed = xp.maximum(new[:, 2], ref[:, 2]) > 1.0
            after = ref + step[:, None] * diff
            # (inside the ranges of u, p, and q, for a step larger than one)
            u, p, q = (after[:, k] for k in range(3))
            u = xp.maximum(u, ref[:, 0] / 2.0)
            p = xp.maximum(p, ref[:, 1] / 2.0)
            p = xp.minimum(p, (ref[:, 1] + _HALFPI) / 2.0)
            q = xp.maximum(q, ref[:, 2] / 2.0)
            q = xp.where(q < numpy.pi / 4.0, q, numpy.pi / 4.0)
            q = xp.where(fixed, new[:, 2], q)
            after = xp.stack([u, p, q], axis=1)
            none = none | ~self._between_foci(after)
            after = xp.where(none[:, None], 0.5, after)
            done = (change <= tol) | none
            # not a torus, or one that is not of a class with this q0
            niter = niter + 1.0
            lost = none | (done & ~own & (found != given))
            done = done | (niter > nmax - 0.5)
            lost = lost | (done & ~xp.isfinite(change))
            change = xp.where(lost, numpy.inf, change)
            # once more from the start, with the class of each iteration
            again = done & lost & ~own
            blank = 0.0 * niter
            return (
                _pick(xp, again, second, after),
                change,
                _pick(xp, again, 0.0 * diff, diff),
                xp.where(again, blank + 1.0, step),
                xp.where(again, blank + 1.0, niter),
                xp.where(own | again, blank + 1.0, blank),
                xp.where(done & ~again, blank + 1.0, blank),
            )

        blank = zero + 1.0
        state = (
            first,
            zero + numpy.inf,
            0.0 * first,
            *(blank, blank),
            blank if long_axis is None else zero,
            xp.where(none, blank, zero),
        )
        out = _iterate(
            xp,
            step,
            state,
            (points, given, second),
            2 * nmax,
            lambda state: state[6] > 0.5,
        )
        self._own, self._given = out[5] > 0.5, given
        return out[0], out[1]

    def finish(self, s, ref, lost, params):
        """The potentials with the solution ref, the rows of the points s, and the ranges
        of the coordinates, with their derivatives with respect to s and params"""
        xp = self.xp
        points = _pack(xp, s)
        # (points without a torus have no derivatives)
        points = xp.where(lost[:, None], stop_gradient(points), points)
        new, _, limits = self._next(ref, points, self._own, self._given)
        if not eager_memo_applies(None, points, *params):
            # One step of Newton's method, x + (1-dnew/dx)^-1 (new-x), without its value.
            # The ranges also change with the reference point
            dnew, dends = self._differences(ref, stop_gradient(points))
            step = (
                _inverse3(xp, like(ref, numpy.eye(3)) - dnew) @ (new - ref)[:, :, None]
            )
            step = step - stop_gradient(step)
            ref = ref + step[..., 0]
            dends = xp.permute_dims((dends @ step)[..., 0], (1, 0))
            lo, hi = xp.reshape(dends, (2, -1))
            limits = (limits[0] + lo, limits[1] + hi, *limits[2:])
        model = _with_reference(self.model, ref)
        return model, make_rows(xp, _unpack(points), model), limits

    def _differences(self, ref, points):
        """The derivatives [N,3,3] and [N,6,3] of the reference points and of the ranges
        that _next returns with respect to ref, from differences of fourth order (in one
        evaluation, and also under transformations)"""
        xp, n = self.xp, len(ref)
        # (q0 can be next to pi/2, for long-axis tubes)
        room = [xp.minimum(ref[:, k], _HALFPI - ref[:, k]) for k in (1, 2)]
        size = xp.stack([ref[:, 0], *room], axis=1)
        size = xp.maximum(size, 1e-6 + 0.0 * size)
        shifts = [f * numpy.eye(3) for f in (1.0, -1.0, 2.0, -2.0)]
        shifts = like(ref, _EPS * numpy.concatenate(shifts))
        at = ref[None] + shifts[:, None, :] * size[None]
        many = lambda a: xp.tile(a, (12,) + (1,) * (a.ndim - 1))
        new, _, limits = self._next(
            xp.reshape(at, (-1, 3)), *map(many, (points, self._own, self._given))
        )
        ends = xp.reshape(xp.stack(limits[:2]), (6, -1))
        out = xp.concat([new, xp.permute_dims(ends, (1, 0))], axis=1)
        out = xp.reshape(stop_gradient(out), (4, 3, n, 9))
        out = (8.0 * (out[0] - out[1]) - (out[2] - out[3])) / 12.0 / _EPS
        out = xp.permute_dims(out, (1, 2, 0)) / size[:, None, :]
        return out[:, :3], out[:, 3:]

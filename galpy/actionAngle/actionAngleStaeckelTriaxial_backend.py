# jax/torch implementation of the integrals of actionAngleStaeckelTriaxial (see there
# for the method and for the numpy path). The three coordinates (u,p,q) of N points are
# 3N rows of one batch, so that each step is a single evaluation of the potential and is
# traced and compiled once; what differs between the coordinates is chosen by row
import functools

import numpy

from ..backend import bucket_size, concretely_true, get_namespace, name_of_namespace
from ..backend._coerce import cotangent_cut, lazy_cond, map_row_chunks, positive_sqrt
from ..backend._namespaces import (
    as_numpy_constant,
    has_concrete_truth_value,
    like,
    stop_gradient,
)
from ..backend.optimize import bisect_root, brentq, iterate_to_fixed_point
from .actionAngle import UnboundError

# number of bisections for a turning point
_NBISECT = 52
# outward steps in u taken with one evaluation, the largest number of quadrature nodes
# of one evaluation above the given order, and the number of parts into which the points
# are divided under a trace, of which only those with unconverged ones are evaluated
_BLOCK = 25
_MAXNODES = 2**20
_NPARTS = 16
# sin^2 or cos^2 of a coordinate below which a point is next to a symmetry plane
_NEXT = 1e-6


def _held(rows):
    """rows without derivatives"""
    return {key: stop_gradient(val) for key, val in rows.items()}


def _wide(arr, x):
    """arr, with a trailing axis if x has one"""
    return arr if x.ndim == 1 else arr[:, None]


def floor(xp, a, lowest):
    """a, but at least the number lowest"""
    return xp.where(a > lowest, a, lowest)


def split_roots(xp, a, b, product):
    """The square roots of a >= 0 and b >= 0 with the smaller one computed from
    the product of the roots, which has a derivative where it is zero"""
    larger = a >= b
    big = xp.sqrt(xp.where(larger, a, b))
    small = product / big
    return xp.where(larger, big, small), xp.where(larger, small, big)


def by_coordinate(ref, values):
    """An array for the rows with one of three numbers for each coordinate"""
    return like(ref, numpy.repeat(numpy.asarray(values), len(ref) // 3))


def make_rows(xp, s, Phi0, Kmu):
    """The rows for all coordinates of the points s, where the potential is Phi0 and
    v^T (L-mu) v / 2 is Kmu"""
    Dx, Dy, d1 = (s[key] for key in ("Dx", "Dy", "d1"))
    (u, p, q), (pu, pp, pq) = s["coords"], s["momenta"]
    T, Knu, Gx, Gy, Gz = (s["kinetic"][ii] for ii in range(5))
    lam, mu = Dx + d1 * xp.sinh(u) ** 2.0, Dy + d1 * xp.sin(p) ** 2.0
    nu = Dy * xp.sin(q) ** 2.0
    tile = lambda a: xp.concat([a, a, a])
    # The kinetic part of G(tau) is interpolated between the point and a symmetry plane,
    # as in actionAngleStaeckelTriaxial._separate, except from points next to that plane:
    # there, the change from the point is as accurate, and does not divide by the square
    # that is zero in the plane
    low = xp.concat([xp.sinh(u), xp.sin(p), xp.sin(q)]) ** 2.0
    high = xp.concat([0.0 * u, xp.cos(p), xp.cos(q)]) ** 2.0
    at_low, at_high = (stop_gradient(a) < _NEXT for a in (low, high))
    low, high = xp.where(at_low, 1.0, low), xp.where(at_high, 1.0, high)
    scale = xp.concat([d1, d1, Dy])
    rows = {
        # tau = base + scale (sinh^2 or sin^2)
        "base": xp.concat([Dx, Dy, 0.0 * Dx]),
        "scale": scale,
        "Dx": tile(Dx),
        "Dy": tile(Dy),
        "d1": tile(d1),
        # the point: the coordinate itself and all three
        "x0": xp.concat([u, p, q]),
        "u": tile(u),
        "p": tile(p),
        "q": tile(q),
        # the constants of G(tau)
        "T": tile(T),
        "K": xp.concat([Knu, Knu, Kmu]),
        "below": -xp.concat([Gx, Gy, Gz]) / scale / low,
        "above": xp.concat([Knu, Gx, Gy]) / scale / high,
        "low": low,
        "high": high,
        "G0": xp.concat([pu**2.0 * lam, -(pp**2.0) * mu, pq**2.0 * (Dx - nu)]) / 2.0,
        "Phi0": tile(Phi0),
    }
    # (used by every integral: see cotangent_cut)
    rows = {key: cotangent_cut(xp, val) for key, val in rows.items()}
    rows["at_low"], rows["at_high"] = at_low, at_high
    rows["is_u"] = by_coordinate(rows["x0"], [True, False, False])
    rows["is_p"] = by_coordinate(rows["x0"], [False, True, False])
    return rows


def _hsin(xp, x, rows):
    """sinh(u), sin(p), or sin(q)"""
    is_u = _wide(rows["is_u"], x)
    return xp.where(is_u, xp.sinh(xp.where(is_u, x, 0.0)), xp.sin(x))


def _tau(xp, x, rows):
    """lambda(u), mu(p), or nu(q)"""
    return _wide(rows["base"], x) + _wide(rows["scale"], x) * _hsin(xp, x, rows) ** 2.0


def momentum2(potential, position, x, rows, round_error=None):
    """The squared momentum of u, p, or q, and, for a round_error, its rounding error;
    as actionAngleStaeckelTriaxial._G"""
    xp = get_namespace(x)
    r = {key: _wide(val, x) for key, val in rows.items()}
    is_u, is_p, Dx, d1 = r["is_u"], r["is_p"], r["Dx"], r["d1"]
    diff = r["scale"] * _hsin(xp, x - r["x0"], rows) * _hsin(xp, x + r["x0"], rows)
    u, p = xp.where(is_u, x, r["u"]), xp.where(is_p, x, r["p"])
    q = xp.where(is_u | is_p, r["q"], x)
    su, cu, sp, cp = xp.sinh(u), xp.cosh(u), xp.sin(p), xp.cos(p)
    sq, cq = xp.sin(q), xp.cos(q)
    # lambda-mu, lambda-nu, and mu-nu, and t minus the first and second of the others
    nuy = r["Dy"] * cq**2.0
    lm = d1 * (su**2.0 + cp**2.0)
    ln = d1 * cu**2.0 + nuy
    mn = d1 * sp**2.0 + nuy
    dm = xp.where(is_u, lm, xp.where(is_p, -lm, -ln))
    dn = xp.where(is_u, ln, xp.where(is_p, mn, -mn))
    lam, mu = Dx + d1 * su**2.0, r["Dy"] + d1 * sp**2.0
    nu = r["Dy"] * sq**2.0
    Phi = potential(*position(Dx, d1, lam, mu, nu, su, cu, sp, cp, sq, cq))
    # the kinetic part, see make_rows
    up = diff >= 0.0
    low = xp.where(is_u, su, xp.where(is_p, sp, sq)) ** 2.0
    high = xp.where(is_p, cp, cq) ** 2.0
    near = xp.where(up, r["at_high"], r["at_low"])
    dt = xp.where(near, dm, r["scale"] * xp.where(up, -high, low))
    K = xp.where(near, r["K"], xp.where(up, r["above"], r["below"]))
    G0 = xp.where(up, high / r["high"], low / r["low"])
    G0 = r["G0"] * xp.where(near, 1.0, G0)
    kinetic = (diff * r["T"] * dt, diff * K, G0)
    G = sum(kinetic) - dm * dn * (Phi - r["Phi0"])
    weight = 2.0 / xp.where(is_u, lam, xp.where(is_p, -mu, Dx - nu))
    if round_error is None:
        return weight * G
    terms = (*kinetic, dm * dn * Phi, dm * dn * r["Phi0"])
    return weight * G, round_error * xp.abs(weight) * sum(map(xp.abs, terms))


def _first(xp, mask, pts):
    """Whether any of the mask along the last axis holds and the first point
    at which it does (the first point if none does)"""
    first = xp.argmax(xp.where(mask, 1, 0), axis=-1)
    ii = like(pts, numpy.arange(pts.shape[-1]))
    return xp.any(mask, axis=-1), xp.sum(
        xp.where(ii == first[:, None], pts, 0.0), axis=-1
    )


def limits(xp, p2, rows, scan_step, nscan, nout, strict=True):
    """The range of each coordinate in the octant, whether it reaches the symmetry
    planes, and whether the points are bound; p2(x,rows) is the squared momentum.
    Each scan is one evaluation. For strict, unbound points raise an error"""
    held_rows = _held(rows)
    x0 = held_rows["x0"]
    n = len(x0) // 3
    # outward in u to the first step that is outside
    u_rows = {key: val[:n] for key, val in held_rows.items()}
    steps = like(x0, scan_step * numpy.arange(_BLOCK))

    def step(state):  # (the outermost point so far, whether outside)
        pts = state[0][:, None] + steps
        any_out, first = _first(xp, ~(p2(pts, u_rows) >= 0.0), pts)
        far = xp.where(any_out, first, state[0] + scan_step * _BLOCK)
        more = state[1] == 0.0
        return stop_gradient(
            xp.stack(
                [
                    xp.where(more, far, state[0]),
                    xp.where(more, xp.where(any_out, 1.0, 0.0), 1.0),
                ]
            )
        )

    far, outside = iterate_to_fixed_point(
        step,
        xp.stack([x0[:n] + scan_step, 0.0 * x0[:n]]),
        nout // _BLOCK,
        done=lambda state: xp.all(state[1] > 0.0),
    )
    bound = outside > 0.0
    if strict and concretely_true(~xp.all(bound)):
        raise UnboundError("Orbit seems to be unbound")
    # both ends at once: from the point to 0, and to pi/2 or the last step in u
    twice = lambda r: {key: xp.concat([val, val]) for key, val in r.items()}
    near = xp.concat([xp.maximum(x0[:n], far - scan_step), x0[n:]])
    end = xp.concat([far, 0.0 * x0[n:] + numpy.pi / 2.0])
    x, plane = _turning_point(
        xp,
        functools.partial(p2, rows=twice(rows)),
        functools.partial(p2, rows=twice(held_rows)),
        xp.concat([x0, near]),
        xp.concat([0.0 * x0, end]),
        scan_step,
        nscan,
    )
    x = cotangent_cut(xp, x)
    n = 3 * n
    return x[:n], x[n:], plane[:n], plane[n:] & ~rows["is_u"], bound


def _turning_point(xp, func, held, x0, end, scan_step, nscan):
    """The first zero of func (>= 0 at x0) between x0 and end, with the derivative of the
    implicit function that it is: (zero, False), or (end, True) where there is none; held
    is func without derivatives"""
    num = xp.clip(xp.ceil(xp.abs(end - x0) / scan_step - 1e-9), 1.0, 1.0 * nscan)
    ii = like(x0, 1.0 * numpy.arange(1, nscan + 1))
    step = (end - x0) / num
    pts = xp.where(ii < num[:, None], x0[:, None] + step[:, None] * ii, end[:, None])
    found, first = _first(xp, (held(pts) < 0.0) & (ii <= num[:, None]), pts)
    inside = stop_gradient(xp.where(found, first - step, x0))
    outside = stop_gradient(xp.where(found, first, end))

    def bracketed(x):  # (rounding may make held negative at the inner end)
        val = held(x) if x.ndim == 1 else held(x.T).T
        return xp.where(x == inside, 1.0, val)

    zero = bisect_root(
        bracketed, inside, outside, xp, xtol=1e-16, maxiter=_NBISECT, stacked=True
    )
    # its derivative (the bracket is ordered: the guess is clipped to it), without the
    # change of the value, which is wrong where the slope is only rounding
    zero = stop_gradient(zero)
    lo, hi = xp.minimum(inside, outside), xp.maximum(inside, outside)
    implicit = brentq(
        # (without a zero, the slope of func can be zero as well)
        lambda x: xp.where(found, func(x), x - inside),
        lo,
        hi,
        guess=zero,
        newton_steps=0,
    )
    zero = zero + (implicit - stop_gradient(implicit))
    return xp.where(found, zero, end), ~found


def harmonic(xp, p2, check, center, ampl, pc, error, noise, tols):
    """Whether the oscillations check can be treated as harmonic, and their frequencies
    (1 if not), as actionAngleStaeckelTriaxial's _harmonic"""
    small_ampl, hcurv, lowest = tols[:3]

    def evaluate():
        steps = floor(xp, stop_gradient(ampl) / 2.0, hcurv)
        curv, anharmonic = _curvature(xp, p2, center, error, steps, *tols[3:])
        held, a, hpc = map(stop_gradient, (curv, ampl, pc))
        positive = hpc > 0.0
        change = xp.abs(held / 2.0 * a**2.0 / xp.where(positive, hpc, 1.0) + 1.0)
        relative = anharmonic * a**2.0
        change = xp.where((a < small_ampl) & (relative < change), relative, change)
        change = xp.maximum(change, 2.0 * a**2.0)
        small = check & (~(change > floor(xp, noise**0.6, lowest)) | ~positive)
        # without a valid curvature (rounding), from p^2 at the center
        omega2 = xp.where(
            held < 0.0, -curv / 2.0, pc / xp.where(a > 0.0, ampl, 1.0) ** 2.0
        )
        omega = xp.sqrt(xp.where(small & (omega2 > 0.0), omega2, 1.0))
        return xp.stack([xp.where(small, 1.0, 0.0 * a), omega])

    out = lazy_cond(
        xp,
        xp.any(check),
        evaluate,
        lambda: xp.stack([0.0 * ampl, 0.0 * ampl + 1.0]),
    )
    return stop_gradient(out[0]) > 0.0, out[1]


def _curvature(xp, p2, center, error, h, ncurv, tol, tolbest):
    """actionAngleStaeckelTriaxial's _curvature, with all steps evaluated at once"""
    steps = h[:, None] * like(h, 0.25 ** numpy.arange(ncurv + 1))
    offsets = xp.concat(
        [0.0 * h[:, None]] + [c * steps for c in (1.0, -1.0, 2.0, -2.0)], axis=1
    )
    f = p2(center[:, None] + offsets)
    f0, f = f[:, :1], xp.reshape(f[:, 1:], (len(h), 4, -1))
    derivs = (16.0 * (f[:, 0] + f[:, 1]) - 30.0 * f0 - f[:, 2] - f[:, 3]) / (
        12.0 * steps**2.0
    )
    held, error = stop_gradient(derivs), stop_gradient(error)
    best, width, pick, todo = 0.0 * h + numpy.inf, h, 0.0 * h, h > 0.0
    for ii in range(ncurv):
        last, new, hi = held[:, ii], held[:, ii + 1], steps[:, ii]
        size = xp.maximum(xp.abs(new), xp.abs(last))
        change = xp.abs(new - last) / xp.where(size > 0.0, size, 1.0)
        rounded = change * size <= 16.0 * error / hi**2.0
        better = change < best
        done = rounded | (change < tol) | (~better & (best < tolbest))
        use = todo & better
        pick = xp.where(use, xp.where(rounded, 1.0 * ii, ii + 1.0), pick)
        best, width = xp.where(use, change, best), xp.where(use, hi, width)
        todo = todo & ~done
    ii = like(h, 1.0 * numpy.arange(ncurv + 1))
    curv = xp.sum(xp.where(ii == pick[:, None], derivs, 0.0), axis=1)
    return curv, xp.sqrt(best) / width**2.0


def phase(xp, p2, y, mom, motion):
    """The phase psi of y = center + ampl sin(psi) with momentum mom, for a libration:
    that of arcsin, whose derivative follows from those of sin(psi) and cos(psi), so that
    it exists at the turning points"""
    center, ampl, small, omega = (
        motion[key] for key in ("center", "ampl", "small", "omega")
    )
    sin = (y - center) / xp.where(ampl > 0.0, ampl, 1.0)
    held = xp.clip(stop_gradient(sin), -1.0, 1.0)
    psi = xp.arcsin(held)
    psi = xp.where(stop_gradient(mom) >= 0.0, psi, numpy.pi - psi)
    # cos(psi) = mom / (p/|cos(psi)|), with the latter as in quadrature
    maxsin = xp.sqrt(1.0 - motion["mincos"] ** 2.0)
    near = xp.where(xp.abs(held) < maxsin, sin, xp.where(held < 0.0, -maxsin, maxsin))
    slope = positive_sqrt(xp, p2(center + ampl * near) / (1.0 - near**2.0))
    cos = mom / xp.where(slope > 0.0, slope, 1.0)
    psi = (
        psi
        + xp.cos(psi) * (sin - stop_gradient(sin))
        - xp.sin(psi) * (cos - stop_gradient(cos))
    )
    at_center = (y == center) & (mom == 0.0)
    harmonic_psi = xp.arctan2(omega * (y - center), xp.where(at_center, 1.0, mom))
    return xp.where(small, harmonic_psi, psi)


def quadrature(
    p2, legendre, psi1, psi2, action, order, motion, rows, tail_tol, minmom, partials
):
    """The integrals of the momentum (action) or of its derivatives with respect to E
    and the two other integrals between two phases with a given order, and whether they
    are converged; partials, unless None, are those of the function F in the squared
    momentum with respect to the reference values of each point's Staeckel potential"""
    xp = get_namespace(psi1)
    glx, glw, tail1, tail2 = like(psi1, *legendre(order))
    wide = lambda arr: arr[:, None]
    rot, center, ampl = (wide(motion[key]) for key in ("rot", "center", "ampl"))
    half = wide(psi2 - psi1) / 2.0
    psi = wide(psi1) + half * (1.0 + glx)
    sin, cos = xp.sin(psi), xp.abs(xp.cos(psi))
    if not action:
        # dy/p is smooth and even around the turning points, but 0/0 there:
        # evaluate it slightly away from them
        mincos = wide(motion["mincos"])
        close = cos < mincos
        cos = xp.where(close, mincos, cos)
        maxsin = xp.sqrt(1.0 - mincos**2.0)
        sin = xp.where(close, xp.where(sin < 0.0, -maxsin, maxsin), sin)
    y = xp.where(rot, psi, center + ampl * sin)
    cos, dy = xp.where(rot, 1.0, cos), xp.where(rot, 1.0, ampl)
    x = xp.where(wide(motion["mirror"]), numpy.pi / 2.0 - y, y)
    mom2 = p2(x, rows)
    if action:
        integrand = xp.stack([positive_sqrt(xp, mom2) * cos * dy])
    else:
        tau, Dx, Dy = _tau(xp, x, rows), wide(rows["Dx"]), wide(rows["Dy"])
        # p/cos(psi)
        mom2 = mom2 / cos**2.0
        largest = floor(
            xp, xp.max(mom2, axis=1, keepdims=True), numpy.finfo(float).tiny
        )
        dt = xp.where(
            wide(motion["small"]),
            1.0 / wide(motion["omega"]),
            dy / xp.sqrt(xp.maximum(mom2, minmom**2.0 * largest)),
        ) / xp.where(
            wide(rows["is_u"]), tau, xp.where(wide(rows["is_p"]), -tau, Dx - tau)
        )
        integrand = xp.stack([(tau - Dx) * (tau - Dy), tau - Dy, xp.ones_like(tau)])
        if partials is not None:
            # the Staeckel potential changes with the integrals
            dref = xp.permute_dims(xp.reshape(rows["dref"], (-1, 3, 3)), (0, 2, 1))
            change = dref @ partials(tau, rows)
            integrand = integrand - xp.permute_dims(change, (1, 0, 2))
        integrand = dt * integrand
    out = xp.sum(glw * integrand, axis=-1)
    tail = xp.abs(xp.sum(tail1 * integrand, axis=-1)) + xp.abs(
        xp.sum(tail2 * integrand, axis=-1)
    )
    return half * out.T, xp.all(tail <= tail_tol * xp.abs(out), axis=0)


def integrals(xp, quad, psi1, psi2, action, orders, motion, rows):
    """The integrals of quad = quadrature between two phases, with the order increased
    for the points that are not converged; psi1 and psi2 can have more than one integral
    for each row"""
    names, mnames = tuple(rows), tuple(motion)
    # (the nearby models are evaluated at the nodes as well)
    largest = _MAXNODES // (13 if "dref" in rows else 1)
    args = (*rows.values(), *motion.values())
    args = tuple(xp.concat([a] * (len(psi1) // len(a))) for a in args)
    args = (psi1, psi2, *args)
    jax = name_of_namespace(xp) == "jax"

    def f(order, *args):
        psi1, psi2, *rest = (cotangent_cut(xp, a) for a in args)
        return quad(
            psi1,
            psi2,
            action,
            order,
            dict(zip(mnames, rest[len(names) :])),
            dict(zip(names, rest)),
        )

    def known(order, converged):
        """Only for the points that are not converged"""
        todo = numpy.flatnonzero(~as_numpy_constant(converged))
        # (eager jax compiles every operation for every new shape)
        m = len(todo)
        if jax:
            m = len(converged)
            m = m if m * order <= largest else bucket_size(len(todo))
        back = numpy.zeros(len(converged), dtype=int)
        back[todo] = numpy.arange(len(todo))
        todo = numpy.pad(todo, (0, m - len(todo)), mode="edge")
        todo, back = like(psi1, todo, back)
        new = map_row_chunks(
            xp,
            functools.partial(f, order),
            tuple(xp.take(a, todo, axis=0) for a in args),
            max(1, largest // order),
        )
        return tuple(xp.take(a, back, axis=0) for a in new)

    def traced(order, converged):
        """For parts of the points, sorted such that few contain unconverged ones"""
        perm = xp.argsort(xp.where(converged, 1, 0))
        back = xp.argsort(perm)

        def part(converged, *args):
            def none():
                zero = 0.0 * args[0]
                return zero[:, None] * xp.ones((1, 1 if action else 3)), converged

            return lazy_cond(xp, xp.all(converged), none, lambda: f(order, *args))

        new = map_row_chunks(
            xp,
            part,
            tuple(xp.take(a, perm, axis=0) for a in (converged, *args)),
            min(max(1, largest // order), max(32, -(-len(psi1) // _NPARTS))),
            recompute=True,
        )
        return tuple(xp.take(a, back, axis=0) for a in new)

    def refine(ii, out, converged):
        if ii == len(orders):
            return out

        def more():
            is_known = has_concrete_truth_value(xp.all(converged))
            new = (known if is_known else traced)(orders[ii], converged)
            return refine(
                ii + 1, xp.where(converged[:, None], out, new[0]), converged | new[1]
            )

        return lazy_cond(xp, xp.all(converged), lambda: out * 1.0, more)

    return refine(1, *f(orders[0], *args))


def output(xp, s, out):
    """The output: nan for points that are not finite and for unbound orbits, which can
    only raise an error where their values are known"""
    good = s["bound"] & ~s["bad"]
    return tuple(
        xp.astype(
            o if concretely_true(xp.all(good)) else xp.where(good, o, numpy.nan),
            s["dtype"],
        )
        for o in out
    )

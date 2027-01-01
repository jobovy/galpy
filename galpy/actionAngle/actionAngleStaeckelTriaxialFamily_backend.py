# jax/torch part of the families of tori of actionAngleStaeckelTriaxialInverse: the
# solutions for the tori and the phases. The methods of _Family that evaluate tori are
# shared with numpy. The solutions are found without derivatives, for all points at once,
# and a last step of Newton's method gives these
import copy
import weakref

import numpy

from ..backend import bucket_size, concretely_true, get_namespace
from ..backend._coerce import lazy_cond, map_row_chunks
from ..backend._namespaces import (
    as_numpy_constant,
    at_least_float64,
    device_of,
    eager_memo_applies,
    has_concrete_truth_value,
    is_backend_array,
    like,
    name_of_namespace,
    stop_gradient,
    under_trace,
)
from ..backend.optimize import iterate_to_fixed_point
from .actionAngleStaeckelTriaxial_backend import split_roots
from .actionAngleStaeckelTriaxialInverse_backend import (
    _concrete,
    _inverse3,
    _iterate,
    _pick,
    _sign,
)

_HALFPI = numpy.pi / 2.0
# number of steps of the arithmetic-geometric mean
_NAGM = 8
# largest numbers of points for which the phases, of tori that are evaluated, and of tori of
# the grid that are compared at once, for the memory
_CHUNK, _NTORI, _NCLOSEST = 2**13, 2**11, 2**15
# number of points that are evaluated at once for the mean energies of the tori
_NENERGYPOINTS = 2**20


def series(family, k, t, sizes):
    """_Family._series, with a number of terms between the two sizes that is sufficient
    for all tori, the largest under a trace"""
    xp = get_namespace(t["x"])
    m, (N, nmax) = t["x"].shape[1], sizes
    known = has_concrete_truth_value(xp.all(stop_gradient(t["x"]) < numpy.inf))
    N = N if known else nmax
    while True:
        points = (numpy.arange(N) + 0.5) / N
        phase = xp.broadcast_to(like(t["x"], points), (m, N))
        # (the discrete cosine transform)
        matrix = 2.0 / N * numpy.cos(numpy.pi * points[:, None] * numpy.arange(N))
        matrix[:, 0] /= 2.0
        out = family._momentum(k, t, phase, deriv=True) @ like(t["x"], matrix)
        if N >= nmax:
            break
        size = numpy.fabs(as_numpy_constant(out))
        largest = numpy.max(size, axis=2)
        tail = numpy.max(size[:, :, -N // 4 :], axis=2)
        if not numpy.any(tail > 1e-11 * largest):
            break
        N *= 2
    # a period of the phase is two (radial) or four times the range of tau
    motion = family._motions[k]
    signs = numpy.ones(N) * (1.0 if motion == "radial" else 2.0) / numpy.pi
    if motion == "mirror":
        signs[1::2] *= -1.0
    out = out * like(out, signs)
    return out[0], out[1:]


def chebyshev(z, n):
    """_chebyshev of the inverse, from T_{m+j} = 2 T_m T_j - T_{m-j} for all 0 < j <= m at
    once: many times fewer operations to compile than one order at a time"""
    xp = get_namespace(z)
    f = xp.stack([xp.ones_like(z), z])
    df = xp.stack([xp.zeros_like(z), xp.ones_like(z)])
    while len(f) < n:
        lower, dlower = (xp.flip(a[:-1], axis=0) for a in (f, df))
        new = 2.0 * f[-1:] * f[1:] - lower
        dnew = 2.0 * (df[-1:] * f[1:] + f[-1:] * df[1:]) - dlower
        f, df = xp.concat([f, new]), xp.concat([df, dnew])
    return f[:n], df[:n]


def jacobi(phase, m1):
    """_jacobi of the inverse, where the complete integral cancels: it is pi/2 divided by
    the arithmetic-geometric mean"""
    xp = get_namespace(phase)
    far = phase > 0.5
    root = xp.sqrt(m1)
    a, g = xp.ones_like(m1), root
    ratios = []
    # (always the number of steps for m1 = 1e-16)
    for _ in range(_NAGM):
        c, a, g = 0.5 * (a - g), 0.5 * (a + g), xp.sqrt(a * g)
        ratios.append(c / a)
    phase = 2.0**_NAGM * _HALFPI * xp.where(far, 1.0 - phase, phase)
    for ratio in ratios[::-1]:
        phase = 0.5 * (phase + xp.arcsin(ratio * xp.sin(phase)))
    s, c = xp.sin(phase), xp.cos(phase)
    d = xp.sqrt(c**2.0 + m1 * s**2.0)
    return (
        xp.where(far, c / d, s),
        xp.where(far, root * s / d, c),
        xp.where(far, root / d, d),
    )


def foci_shift(shift, t, phi):
    """_Family._foci_shift, from one evaluation of the function shift of (phi,t)"""
    from .actionAngleStaeckelTriaxialInverse import _take_tori

    xp, n, eps = get_namespace(phi), phi.shape[1], 1e-4
    # (fourth order)
    steps = numpy.array([-2.0, -1.0, 1.0, 2.0])
    weights = numpy.array([1.0, -8.0, 8.0, -1.0]) / 12.0 / eps
    at = eps * numpy.hstack([numpy.zeros((3, 1)), numpy.kron(numpy.eye(3), steps)])
    many = xp.reshape(phi[:, None, :] + like(phi, at)[:, :, None], (3, -1))
    tori = _take_tori(t, like(phi, numpy.tile(numpy.arange(n), at.shape[1])))
    out = xp.reshape(shift(many, tori), (3, -1, n))
    deriv = xp.reshape(out[:, 1:], (3, 3, 4, n)) * like(phi, weights)[:, None]
    return out[:, 0], xp.sum(deriv, axis=2)


def ellipsoidal(x, v, d1, Dy):
    """_ellipsoidal of the inverse"""
    from .actionAngleStaeckelTriaxialInverse import _tangents

    xp, Dx = get_namespace(x), d1 + Dy
    rows = [[x[i] * x[j] for j in range(3)] for i in range(3)]
    rows[0][0], rows[1][1] = rows[0][0] + Dx, rows[1][1] + Dy
    ev = xp.linalg.eigvalsh(xp.stack([xp.stack(r, axis=-1) for r in rows], axis=-2))
    nu, mu, lam = ev[:, 0], ev[:, 1], ev[:, 2]
    rtx, rmux = split_roots(xp, lam - Dx, Dx - mu, x[0] * xp.sqrt(d1 * Dx / (Dx - nu)))
    rmuy, rnuy = split_roots(xp, mu - Dy, Dy - nu, x[1] * xp.sqrt(d1 * Dy / (lam - Dy)))
    y = xp.stack(
        [
            xp.arcsinh(rtx / xp.sqrt(d1)),
            xp.arctan2(rmuy, rmux),
            xp.arctan2(x[2] * xp.sqrt(Dx * Dy / (lam * mu)), rnuy),
        ]
    )
    return y, xp.einsum("ip,kip->kp", v, _tangents(y, d1, Dy))


def solve_precise(matrix, rhs):
    """The solutions [n,i] for matrices [n,i,j] and rhs [n,j], with one refinement"""
    xp = get_namespace(matrix)
    inverse = _inverse3(xp, matrix)
    out = _multiply(xp, inverse, rhs)
    return out + _multiply(xp, inverse, rhs - _multiply(xp, matrix, out))


def height_scale(aA, r2, foci, a):
    """_Family._height_scale, without derivatives"""
    xp, one = get_namespace(a), 0.0 * a + 1.0
    Dx, Dy, d1 = (stop_gradient(d) * one for d in foci)
    pot = aA._potential_ellipsoidal(
        xp.arcsinh(xp.sqrt(r2 / d1)),
        numpy.pi / 4.0 * one,
        xp.arcsin(xp.sqrt(a)),
        {"Dx": Dx, "Dy": Dy, "d1": d1},
    )
    slope = stop_gradient(pot[1:] - pot[:1]) / a[1:]
    below = slope < slope[0] / 2.0
    # (the first below is the smallest)
    first = xp.amin(xp.where(below, a[1:], 4.0 * one[1:]))
    return xp.clip(first / 4.0, 1e-3, None)


def _grid(family, n, ref):
    """_Family._grid, and the matrix with the coefficients of the polynomials for values
    at its tori, which does not depend on the scale of the last label"""
    shell = copy.copy(family)
    shell._height = None if family._height is None else 1.0
    grid = shell._grid(n)
    matrix = numpy.linalg.pinv(shell._basis(grid, n)[0], rcond=1e-14)
    matrix, x = like(ref, matrix, grid)
    if family._height is None:
        return x, matrix
    # from the scale 1
    xp = get_namespace(ref)
    height = family._height
    if not is_backend_array(height):
        height = like(ref, numpy.asarray(height))
    last = height * xp.expm1(xp.log1p(x[2]) / numpy.log(2.0) * xp.log1p(1.0 / height))
    return xp.stack([x[0], x[1], last]), matrix


def set_up(family, aA, ref):
    """A _Family with the tables of family computed on jax/torch, with derivatives with
    respect to the focal lengths and the parameters of the potential of aA (for fitted
    focal lengths, for the fixed fit), or, without those of family, all of its set-up"""
    from .actionAngleStaeckelTriaxialInverse import _foci, _Torus

    xp, ref = get_namespace(ref), at_least_float64(ref)
    out = copy.copy(family)
    out._last = (None, None)
    foci = [at_least_float64(d) if is_backend_array(d) else float(d) for d in _foci(aA)]
    out.Dx, out.Dy, out.d1 = foci
    out._torus = _Torus(aA, family._torus._class, numpy.ones(3))
    if family._foci_rule is not None:
        rule = out._foci_rule = copy.copy(family._foci_rule)
        rule._family, rule._coeffs = out, like(ref, rule._coeffs)
    x, matrix = _grid(family, family._n, ref)
    tables, missing = out._model_tables(out._variables(x)[0])
    out._exists = ~xp.any(missing)
    out._coeffs = matrix @ _pick(xp, ~missing, tables, 0.0)
    z, matrix = _grid(family, family._nenergy, ref)
    out._energy = matrix @ _energy_differences(out, aA._pot, z)
    if getattr(family, "_nodes", None) is None:
        t = out._tori(stop_gradient(x))
        out._nodes = tuple(stop_gradient(a) for a in (x, t["J"], t["dxdJ"]))
    return out


def _energy_differences(family, pot, x):
    """_Family._energy_differences"""
    from .actionAngleStaeckelTriaxialInverse import _NPHASES

    tori, n = (
        family._tori(x, integrals=True),
        numpy.array(_NPHASES[family._torus._class]),
    )
    size = [m if v == "radial" else m // 2 for m, v in zip(n, family._motions)]
    mean = lambda which: _mean_energy(family, pot, tori, which, n, size)
    points = _NENERGYPOINTS
    if name_of_namespace(get_namespace(x)) == "torch":
        from ..backend._torch.chunks import recomputed

        # (storing all intermediates for backward takes tens of GB)
        mean, points = recomputed(mean), points // 2
    step = max(1, points // int(numpy.prod(size)))
    which = like(x, numpy.arange(x.shape[1]))
    return _chunks(get_namespace(x), mean, (which,), step) - tori["E"]


def _mean_energy(family, pot, tori, which, n, size):
    """The mean of the Hamiltonian over the angles of the tori which, see
    _Family._torus_energy"""
    from ..potential.Potential import _evaluatePotentials
    from .actionAngleStaeckelTriaxialInverse import (
        _CROWDING,
        _foci_shift,
        _phase_space,
        _take_tori,
    )

    xp, m, longest = get_namespace(tori["x"]), len(which), max(size)
    phi = 2.0 * numpy.pi * (numpy.arange(longest) + 0.5) / n[:, None]
    order = numpy.array([[1.0 if v == "radial" else 2.0] for v in family._motions])
    crowding = numpy.array(_CROWDING)[:, None]
    # d(phase) / dt at the points of the grid of the three phases
    dphi = 1.0 - crowding * numpy.cos(order * phi)
    dphi = [dphi[k][index.ravel()] for k, index in enumerate(numpy.indices(size))]
    phi -= crowding * numpy.sin(order * phi) / order
    phi = xp.tile(like(tori["x"], phi), (1, m))
    row = xp.reshape(xp.broadcast_to(which[:, None], (m, longest)), (-1,))
    fixed = dict(tori, chain=None)
    matrix = family._angles(fixed, phi, row)[1]
    y, p = family._coordinates(_take_tori(fixed, row), phi)

    # from the points of phase k to those of the grid of the three phases (as a gather,
    # because XLA compiles a broadcast again for everything that uses it)
    points = longest * numpy.arange(m)[:, None] + numpy.indices(size).reshape(
        (3, 1, -1)
    )
    points = [like(phi, index.ravel()) for index in points]
    # (y, p, and the derivatives of the angles with respect to phase k)
    y, p, *matrix = zip(
        *(
            xp.take(xp.stack([y[k], p[k], *matrix[:, k]]), points[k], axis=1)
            for k in range(3)
        )
    )
    matrix = [[row[k] for row in matrix] for k in range(3)]
    torus = xp.reshape(
        xp.broadcast_to(which[:, None], (m, int(numpy.prod(size)))), (-1,)
    )
    foci = xp.take(tori["variables"][3:], torus, axis=1)
    if tori["chain"] is not None:
        shift = _foci_shift(y, p, foci, xp.take(tori["chain"][3:], torus, axis=2))
        shift = xp.fft.fftn(xp.reshape(shift, (3, m, *size)), axes=(2, 3, 4))
        dxdJ = xp.take(tori["dxdJ"], torus, axis=0)
        for k, motion in enumerate(family._motions):
            order = numpy.fft.fftfreq(size[k], 1.0 / size[k])
            order[numpy.fabs(order) == size[k] / 2] = 0.0
            order *= 1.0 if motion == "radial" else 2.0
            order = order.reshape([-1 if i == k else 1 for i in range(3)])
            deriv = xp.real(
                xp.fft.ifftn(1j * like(y[0], order) * shift, axes=(2, 3, 4))
            )
            deriv = xp.reshape(deriv, (3, m, -1)) / like(y[0], dphi[k])
            change = xp.einsum("plj,lp->jp", dxdJ, xp.reshape(deriv, (3, -1)))
            matrix[k] = [a + change[j] for j, a in enumerate(matrix[k])]
    R, vR, vT, z, vz, phi = _phase_space(y, p, *foci)
    H = (vR**2.0 + vT**2.0 + vz**2.0) / 2.0 + _evaluatePotentials(pot, R, z, phi=phi)
    a, b, c = matrix
    weight = sum(a[i] * (b[i - 2] * c[i - 1] - b[i - 1] * c[i - 2]) for i in range(3))
    weight, H = (xp.reshape(v, (m, -1)) for v in (weight, H))
    weight = weight * like(weight, dphi[0] * dphi[1] * dphi[2])
    return xp.sum(weight * H, axis=1) / xp.sum(weight, axis=1)


def _multiply(xp, matrix, vector):
    """The products [n,i] of matrices [n,i,j] and vectors [n,j]"""
    return xp.sum(matrix * vector[:, None, :], axis=2)


def _solve(xp, matrix, rhs):
    """The solutions [n,j] for matrices [n,i,j] and rhs [n,i]"""
    return _multiply(xp, _inverse3(xp, matrix), rhs)


def _chunks(xp, f, args, step):
    """f(*args), for at most step rows at a time"""
    n, step = args[0].shape[0], max(step, 1)
    return map_row_chunks(
        xp, lambda *a: (f(*a),), tuple(args), step, recompute=n > step
    )[0]


def _flag(xp, mask, ref):
    """1 where mask [n] and otherwise 0, with the type of ref [n]"""
    one = 0.0 * ref + 1.0
    return xp.where(mask, one, 0.0 * one)


def _amax(xp, a):
    return xp.amax(xp.abs(a), axis=1)


class Family:
    """A _Family with its tables on jax/torch"""

    def __init__(self, family, ref):
        self.xp = get_namespace(ref)
        self.family = out = copy.copy(family)
        # (already there with derivatives with respect to the parameters)
        self._params = is_backend_array(family._coeffs)
        if not self._params:
            out._coeffs, out._energy = like(ref, family._coeffs, family._energy)
        if family._foci_rule is not None:
            rule = out._foci_rule = copy.copy(family._foci_rule)
            rule._family = out
            if not is_backend_array(rule._coeffs):
                rule._coeffs = like(ref, rule._coeffs)
        out._last = (None, None)
        x, J, inverse = family._nodes
        self._nodes = (x.T, J.T, inverse)
        if not is_backend_array(x):
            self._nodes = like(ref, *self._nodes)
        lo, hi = (edge[:, 0] for edge in family._edges())
        self._lo, self._hi = like(ref, lo, hi)
        # without derivatives with respect to the parameters
        self._fixed = copy.copy(out)
        for name in ("_coeffs", "d1", "Dx", "Dy", "_height"):
            value = getattr(out, name)
            if is_backend_array(value):
                setattr(self._fixed, name, stop_gradient(value))

    # the tori with given actions

    def labels(self, active, js, later=None):
        """The labels x of the tori with (positive) actions js [n,3], dx/dJ, and 1 or 0 for
        whether these exist, in one array [n,13]; only for the active rows. From the first
        start for rows for which later is 0, from the others if it is 1"""
        xp, family = self.xp, self._fixed
        nstart, maxiter = 8, 25
        nodes, J, inverse = self._nodes
        target = _pick(xp, active, stop_gradient(js), J[0][None])
        width = self._hi - self._lo

        # the tori of the grid from which the first step is smallest
        def closest(js):
            step = xp.einsum("nij,pnj->pni", inverse, js[:, None] - J) / width
            dist = xp.sum(step**2.0, axis=2)
            return xp.argsort(dist, axis=1)[:, :nstart]

        order = _chunks(xp, closest, (target,), _NCLOSEST // len(nodes))
        nstart = order.shape[1]
        starts = xp.reshape(
            xp.take(nodes, xp.reshape(order, (-1,)), axis=0), (-1, nstart, 3)
        )

        # The state of each torus: labels, number of the start, number of iterations, and
        # whether it is finished and found
        def step(state, data):
            x, start, niter, *_ = state
            js, starts, ends = data
            t = family._tori(x.T)
            diff, size = t["J"].T - js, xp.sum(js, axis=1)
            change = _multiply(xp, t["dxdJ"], diff)
            change = xp.where(xp.isfinite(change), change, 0.0 * x)
            change = xp.clip(change, -0.25 * width, 0.25 * width)
            new = self._inside(x, x - change)
            dev = _amax(xp, diff)
            solved = dev < 1e-13 * size
            still = _amax(xp, (new - x) / width) < 1e-15
            new = _pick(xp, solved, x, new)
            over = solved | still | (niter > maxiter - 1.5)
            found = over & (dev < 1e-10 * size)
            again = over & ~found
            last = start > ends - 1.5
            following = self._start(starts, start + 1.0)
            one = 0.0 * start + 1.0
            return (
                _pick(xp, again & ~last, following, new),
                xp.where(again & ~last, start + 1.0, start),
                xp.where(over, 0.0 * niter, niter + 1.0),
                xp.where(found | (again & last), one, 0.0 * one),
                xp.where(found, one, 0.0 * one),
                t["dxdJ"],
            )

        zero = 0.0 * target[:, 0]
        done = _flag(xp, ~active, zero)
        matrix = 0.0 * target[:, :, None] * target[:, None, :]
        start, x, ends = zero, starts[:, 0], zero + nstart
        if later is not None:
            start, x = later, self._start(starts, later)
            ends = xp.where(later > 0.5, ends, zero + 1.0)
        x, _, _, _, found, dxdJ = _iterate(
            xp,
            step,
            (x, start, zero, done, zero, matrix),
            (target, starts, ends),
            nstart * maxiter,
            lambda state: state[3] > 0.5,
        )
        return xp.concat([x, xp.reshape(dxdJ, (-1, 9)), found[:, None]], axis=1)

    def _start(self, starts, start):
        """The labels starts [n,m,3] with the numbers start [n]"""
        xp, m = self.xp, starts.shape[1]
        is_this = start[:, None] == like(start, numpy.arange(float(m)))
        return xp.sum(xp.where(is_this[:, :, None], starts, 0.0 * starts), axis=1)

    def _inside(self, x, new):
        """_Family._inside"""
        xp, lo, hi = self.xp, self._lo, self._hi
        new = xp.clip(new, lo, hi)
        limited = xp.maximum(new, lo + 0.05 * (x - lo))
        limited = xp.minimum(limited, hi - 0.05 * (hi - x))
        return xp.stack([new[:, 0], limited[:, 1], limited[:, 2]], axis=1)

    def tori(self, js, labels, exists, integrals=True):
        """The tori with actions js [n,3], from the output of labels, with any other torus
        for those that do not exist, for finite derivatives"""
        xp, labels = self.xp, stop_gradient(labels)
        nodes, _, inverse = self._nodes
        any_torus = xp.concat([nodes[0], xp.reshape(inverse[0], (-1,))])
        labels = _pick(xp, exists, labels[:, :12], any_torus[None])
        change = js - stop_gradient(js)
        if self._params:
            J = self.family._tori(labels[:, :3].T)["J"].T
            change = change - (J - stop_gradient(J))
        x = labels[:, :3] + _multiply(
            xp, xp.reshape(labels[:, 3:12], (-1, 3, 3)), change
        )
        return self.family._tori(x.T, integrals=integrals)

    # the phases

    def phases(self, active, t, which, theta, maxiter, starts):
        """The phases [n,3] at which the angles of the tori t[which] are theta [n,3], and
        whether these were found, see _Family._evaluate; only for the active rows"""
        from .actionAngleStaeckelTriaxialInverse import _NTRY

        xp, family = self.xp, self._fixed
        t = {
            key: (
                [tuple(map(stop_gradient, a)) for a in v]
                if key == "motion"
                else [(focus, stop_gradient(a)) for focus, a in v]
                if key == "points"
                else [stop_gradient(a) for a in v]
                if key in ("table", "dtable", "series")
                else v
                if v is None or key == "foci"
                else stop_gradient(v)
            )
            for key, v in t.items()
        }
        wrap = lambda x: (x + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        # (every start with few iterations first)
        few, nfew = min(_NTRY, maxiter), len(starts)
        if few < maxiter:
            starts = numpy.vstack((starts, starts))
        starts, nstart = like(theta, starts), len(starts)
        theta = stop_gradient(theta)

        # The state of each point: phases, the step from these that is tried, the size of the
        # difference, numbers of steps, of halvings of this one, and of the start, and
        # whether it is finished and found
        def step(state, data):
            phi, change, size, niter, nhalf, start, *_ = state
            theta, which = data
            trial = phi - change
            angles, matrix = family._angles(t, trial.T, which)
            res = wrap(angles.T - theta)
            dev = _amax(xp, res)
            better = dev < size
            new = _solve(xp, xp.permute_dims(matrix, (2, 0, 1)), res)
            new = xp.where(xp.isfinite(new), new, 0.0 * new)
            new = new / xp.maximum(0.0 * dev + 1.0, _amax(xp, new))[:, None]
            size = xp.where(better, dev, size)
            stalled = ~better & ((size <= 1e-10) | (nhalf > 18.5))
            niter = xp.where(better, niter + 1.0, niter)
            found = (size < 1e-11) | (stalled & (size < 1e-8))
            most = xp.where(
                start < nfew - 0.5, 0.0 * start + few, 0.0 * start + maxiter
            )
            over = found | stalled | (niter > most + 0.5)
            again = over & ~found & (start < nstart - 1.5)
            start = xp.where(again, start + 1.0, start)
            following = theta + self._start(
                xp.broadcast_to(starts[None], (len(theta), nstart, 3)), start
            )
            one = 0.0 * size + 1.0
            return (
                _pick(xp, again, following, _pick(xp, better, trial, phi)),
                _pick(xp, again, 0.0 * new, _pick(xp, better, new, change / 2.0)),
                xp.where(again, numpy.inf, size),
                xp.where(again, 0.0 * one, niter),
                xp.where(again | better, 0.0 * one, nhalf + 1.0),
                start,
                xp.where(over & ~again, one, 0.0 * one),
                xp.where(found, one, 0.0 * one),
            )

        zero = 0.0 * theta[:, 0]
        out = _iterate(
            xp,
            step,
            (
                theta,
                0.0 * theta,
                zero + numpy.inf,
                *(zero, zero, zero, _flag(xp, ~active, zero), zero),
            ),
            (theta, which),
            nfew * 4 * (few + maxiter),
            lambda state: state[6] > 0.5,
        )
        return out[0], out[7] > 0.5

    def allowed(self, js):
        """_Family.allowed, for actions js [n,3]"""
        rotates = like(js, numpy.array([m == "rotation" for m in self.family._motions]))
        fine = self.xp.all((js > 0.0) | ((js < 0.0) & rotates), axis=1)
        # (under a trace of the parameters, all classes have a family)
        return fine if self.family._exists is True else fine & self.family._exists

    def frequencies(self, exists, js, x):
        """The frequencies [m,3] of the tori with (positive) actions js [m,3] and labels
        x, if they exist"""
        t = self.tori(js, x, exists, integrals=False)
        return self.family._frequencies(t).T

    def evaluate(self, js, x, exists, signs, which, theta, maxiter, starts):
        """(R,vR,vT,z,vz,phi,Omegar,Omegaphi,Omegaz) and 1 or 0 for whether the phases
        were found [n,10], at angles theta [n,3] of the tori which [n] of those with the
        (positive) actions js [m,3], labels x, and signs of the actions"""
        from .actionAngleStaeckelTriaxialInverse import _phase_space, _take_tori

        xp = self.xp
        t = self.tori(js, x, exists)
        Omega = self.family._frequencies(t).T * signs

        def evaluate(which, theta):
            sign = xp.take(signs, which, axis=0)
            theta = sign * theta
            active = xp.take(exists, which, axis=0)
            phi, found = self.phases(active, t, which, theta, maxiter, starts)
            angles, matrix = self.family._angles(t, phi.T, which)
            res = (angles.T - theta + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
            matrix = stop_gradient(xp.permute_dims(matrix, (2, 0, 1)))
            phi = phi - _solve(xp, matrix, res)
            sub = _take_tori(t, which)
            y, p = self.family._coordinates(sub, phi.T)
            R, vR, vT, z, vz, phi = _phase_space(y, p, *sub["variables"][3:])
            # the other sense of rotation (see _Family._evaluate)
            xv = [R, vR, vT * sign[:, 1], z * sign[:, 2], vz * sign[:, 2]]
            xv.append(phi * sign[:, 1])
            out = xp.concat(
                [xp.stack(xv, axis=1), xp.take(Omega, which, axis=0)], axis=1
            )
            found = _flag(xp, found, stop_gradient(out[:, 0]))
            return xp.concat([out, found[:, None]], axis=1)

        return _chunks(xp, evaluate, (which, theta), _CHUNK)

    # the torus through a point

    def _descend(self, active, point, starts):
        """The labels [n,3] of the tori through the points [n,6], with Newton's method from
        the first of starts [n,m,3] that works, and whether there are any, see
        _Family._newton_torus; only for the active rows"""
        xp, family, maxiter = self.xp, self._fixed, 50
        nstart = starts.shape[1]
        lo, hi = self._lo, self._hi
        width = hi - lo
        starts = xp.clip(starts, lo + 1e-3 * width, hi - 1e-3 * width)

        # The state of each point: labels, the step from these that is tried, the misfit and
        # the sizes of its terms, numbers of steps, of reductions of this one, and of the
        # start, and whether it is finished and found
        def step(state, data):
            x, change, res, size, niter, nless, start, *_ = state
            point, starts = data
            first = niter < 0.5
            trial = _pick(xp, first, x, self._inside(x, x - change))
            diff, deriv = family._misfit(trial.T, self._split(point))
            diff, deriv = diff.T, xp.permute_dims(deriv, (2, 0, 1))
            size = _pick(xp, first, xp.sum(xp.abs(deriv), axis=2), size)
            now = _amax(xp, diff / size)
            better = now < res
            new = _solve(xp, deriv, diff)
            new = xp.where(xp.isfinite(new), new, 0.0 * new)
            new = xp.clip(new, -0.25 * width, 0.25 * width)
            res = xp.where(better, now, res)
            stalled = ~better & ((res <= 1e-12) | (nless > 8.5))
            niter = xp.where(better, niter + 1.0, niter)
            over = (res < 1e-14) | stalled | (niter > maxiter + 0.5)
            found = over & (res < 1e-10)
            again = over & ~found & (start < nstart - 1.5)
            start = xp.where(again, start + 1.0, start)
            one = 0.0 * res + 1.0
            return (
                _pick(
                    xp,
                    again,
                    self._start(starts, start),
                    _pick(xp, better, trial, x),
                ),
                _pick(xp, better, new, change / 3.0),
                xp.where(again, numpy.inf, res),
                size,
                xp.where(again, 0.0 * one, niter),
                xp.where(again | better, 0.0 * one, nless + 1.0),
                start,
                xp.where(over & ~again, one, 0.0 * one),
                xp.where(found, one, 0.0 * one),
            )

        x = starts[:, 0]
        zero = 0.0 * point[:, 0]
        out = _iterate(
            xp,
            step,
            (
                x,
                0.0 * x,
                zero + numpy.inf,
                0.0 * x + 1.0,
                *(zero, zero, zero, _flag(xp, ~active, zero), zero),
            ),
            (point, starts),
            nstart * 4 * maxiter,
            lambda state: state[7] > 0.5,
        )
        return out[0], out[8] > 0.5

    def _split(self, point):
        """The points [n,6] as what _Family._misfit takes"""
        return self.xp.stack([point[:, :3].T, point[:, 3:].T])

    def start(self, y, p):
        """The points [n,6] with coordinates y and momenta p [3,n] for the search"""
        from .actionAngleStaeckelTriaxialInverse import _position, _velocity

        xp, family = self.xp, self.family
        if family._foci_rule is not None:
            foci = [family.d1 + 0.0 * y[0], family.Dy + 0.0 * y[0]]
            y, p = _position(y, *foci), _velocity(y, p, *foci)
        return xp.concat([xp.stack(tuple(y)), xp.stack(tuple(p))]).T

    def _closest(self, point):
        """The labels [n,32,3] of the tori of the grid that are closest to the points"""
        xp, nodes = self.xp, self._nodes[0]
        m = nodes.shape[0]

        def closest(point):
            n = point.shape[0]
            points = xp.reshape(xp.broadcast_to(point[:, None], (n, m, 6)), (-1, 6))
            diff, deriv = self._fixed._misfit(
                xp.tile(nodes.T, (1, n)), self._split(points)
            )
            size = xp.sum(xp.abs(deriv), axis=1)
            misfit = xp.reshape(xp.sum((diff / size) ** 2.0, axis=0), (n, m))
            order = xp.argsort(misfit, axis=1)[:, :32]
            return xp.reshape(
                xp.take(nodes, xp.reshape(order, (-1,)), axis=0), (n, -1, 3)
            )

        return _chunks(xp, closest, (point,), _NCLOSEST // m)

    def _from_nodes(self, active, point):
        """The output of torus for the first start on the grid that works, without a trace:
        a number of starts at a time"""
        from .actionAngleStaeckelTriaxialInverse import _NSTART

        xp, starts = self.xp, self._closest(point)
        n, out = point.shape[0], None
        todo = numpy.arange(n)
        for group in numpy.split(numpy.arange(starts.shape[1]), (1, _NSTART)):
            m = len(group)
            if len(todo) == 0:
                break
            # one row for each point and start
            row, at = like(point, numpy.repeat(todo, m), numpy.tile(group, len(todo)))
            x, ok = self._descend(
                xp.take(active, row, axis=0),
                xp.take(point, row, axis=0),
                xp.take(
                    xp.reshape(starts, (-1, 3)), row * starts.shape[1] + at, axis=0
                )[:, None],
            )
            works = as_numpy_constant(ok).reshape((-1, m))
            first = numpy.argmax(works, axis=1) + m * numpy.arange(len(todo))
            new = xp.concat([x, _flag(xp, ok, x[:, 0])[:, None]], axis=1)
            new = xp.take(new, like(point, first), axis=0)
            if out is None:
                out = new
            else:
                position = numpy.arange(n)
                position[todo] = n + numpy.arange(len(todo))
                out = xp.take(xp.concat([out, new]), like(point, position), axis=0)
            todo = todo[~numpy.any(works, axis=1)]
        return out

    def torus(self, active, point, limits, grid=None):
        """The labels of the tori through the points [n,6], and 1 or 0 for whether there are
        any [n,4], see _Family._find_torus; only for the active rows, starting from the
        limits, and, if there is no torus, from the grid (not if grid is False), or from
        the grid instead if grid [n] holds"""
        xp = self.xp
        point = stop_gradient(point)
        x, found = self._descend(
            active if grid is None or grid is False else active & ~grid,
            point,
            self._fixed._limits_labels(limits).T[:, None, :],
        )

        if grid is False:
            return xp.concat([x, _flag(xp, found, x[:, 0])[:, None]], axis=1)

        # from the tori of the grid that are closest
        def again(active, point):
            new, ok = self._descend(active, point, self._closest(point))
            return xp.concat([new, _flag(xp, ok, new[:, 0])[:, None]], axis=1)

        out = xp.concat([x, _flag(xp, found, x[:, 0])[:, None]], axis=1)
        left = active & ~found if grid is None else active & grid
        if has_concrete_truth_value(xp.all(left)):
            todo = numpy.flatnonzero(as_numpy_constant(left))
            if len(todo) == 0:
                return out
            at, position = like(point, todo), numpy.arange(len(x))
            position[todo] = len(x) + numpy.arange(len(todo))
            search = again if name_of_namespace(xp) == "jax" else self._from_nodes
            new = search(xp.take(active, at, axis=0), xp.take(point, at, axis=0))
            return xp.take(xp.concat([out, new]), like(point, position), axis=0)
        new = lazy_cond(xp, xp.any(left), lambda: again(left, point), lambda: out)
        return _pick(xp, left, new, out)

    def invert(self, found, y, p, signs, x, nout):
        """_Family.invert, for coordinates y and momenta p [3,n] and the labels x [n,3] of
        the tori that were found; returns [n,nout]"""
        xp, family = self.xp, self.family
        point = self.start(y, p)
        x = _pick(xp, found, stop_gradient(x), self._nodes[0][0][None])
        diff, deriv = family._misfit(x.T, self._split(point))
        deriv = stop_gradient(xp.permute_dims(deriv, (2, 0, 1)))
        change = _solve(xp, deriv, diff.T)
        x = x - _pick(xp, found, change, 0.0 * x)
        # (within the range of the labels, whose edges are the planar orbits)
        now = stop_gradient(x)
        x = (x + (xp.clip(now, self._lo, self._hi) - now)).T
        t = family._tori(x, integrals=nout > 3)
        y, p = family._point(self._split(point), t["variables"][3:])
        # the sense of rotation of the coordinates for the positive actions
        motions, one = family._motions, 0.0 * x[0] + 1.0
        signs, sign = list(signs), [one, one, one]
        if "rotation" in motions:
            k = motions.index("rotation")
            pair = signs[1] * signs[0 if k == 1 else 2] * stop_gradient(p[k])
            sign[k] = xp.where(pair < 0.0, -one, one)
            signs[k] = signs[k] * sign[k]
        sign = xp.stack(sign)
        out = [t["J"] * sign]
        if nout > 3:
            out.append(family._frequencies(t) * sign)
        if nout > 6:
            phi = self._phases_at(t, y, p, signs)
            out.append((family._angles(t, phi)[0] * sign) % (2.0 * numpy.pi))
        return xp.concat(out).T

    def _phases_at(self, t, y, p, signs):
        """_Family._phases_at, with derivatives that follow from those of both the
        coordinates and the momenta, and are finite at the turning points"""
        xp, family = self.xp, self.family
        phi = stop_gradient(family._phases_at(t, y, p, signs))
        # not reflected
        ys, ps = [], []
        for k, motion in enumerate(family._motions):
            yk, pk = y[k], p[k]
            if motion == "plane":
                yk, pk = signs[k] * yk, signs[k] * pk
            elif motion == "mirror":
                yk, pk = _HALFPI - signs[0] * (_HALFPI - yk), signs[0] * pk
            elif motion == "rotation":
                around, first = signs[k], signs[k - 1]
                yk = around * xp.where(first < 0.0, numpy.pi - yk, yk)
                pk = around * first * pk
            ys.append(yk)
            ps.append(pk)
        from .actionAngleStaeckelTriaxialInverse import _take_tori

        eps = 1e-3
        n = phi.shape[1]
        at = like(phi, eps * numpy.array([0.0, -2.0, -1.0, 1.0, 2.0]))
        repeat = like(phi, numpy.tile(numpy.arange(n), 5))
        many = xp.reshape(phi[:, None, :] + at[:, None], (3, -1))
        yt, pt = family._coordinates(_take_tori(t, repeat), many)
        around = lambda a: (a + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        out = []
        for k, motion in enumerate(family._motions):
            step, size = 0.0, 0.0
            for now, here, angle in (
                (yt[k], ys[k], motion == "rotation"),
                (pt[k], ps[k], False),
            ):
                # (rotations increase by 2 pi in a period)
                diff = xp.reshape(now, (5, n)) - here
                diff = around(diff) if angle else diff
                d = stop_gradient(diff - diff[0])
                deriv = (d[1] - 8.0 * d[2] + 8.0 * d[3] - d[4]) / 12.0 / eps
                step, size = step + deriv * diff[0], size + deriv**2.0
            out.append(phi[k] - step / size)
        return xp.stack(out)


def _padded(index):
    """index with its last element repeated, to one of a few lengths: eager jax compiles
    for every new one"""
    n = len(index)
    return numpy.append(index, numpy.repeat(index[-1:], bucket_size(n) - n))


# the Families of instances, with what jax compiled for them
_FAMILIES = weakref.WeakKeyDictionary()


def families(owner, numpy_families, ref, *constants):
    """Families(numpy_families, ref, *constants), under eager jax kept for the instance
    owner: jax compiles again for new ones, and does not free what it compiled"""
    if hasattr(numpy_families, "backend"):
        return _on_demand(owner, numpy_families, ref)
    if (
        name_of_namespace(get_namespace(ref)) != "jax"
        or any(
            is_backend_array(f._coeffs)
            for f in getattr(numpy_families, "_families", [numpy_families])
        )
        or not eager_memo_applies(None, ref)
    ):
        return Families(numpy_families, ref, *constants)
    key = (str(device_of(ref)), *(c[0] for c in constants))
    kept = _FAMILIES.get(owner)
    if kept is None or kept[0] is not numpy_families or kept[1] != key:
        kept = (numpy_families, key, Families(numpy_families, ref, *constants))
        if not under_trace(*kept[2]._families[0]._nodes):
            _FAMILIES[owner] = kept
    return kept[2]


def _on_demand(owner, numpy_families, ref):
    """FamiliesOnDemand, kept as in families()"""
    if (
        name_of_namespace(get_namespace(ref)) != "jax"
        or numpy_families._set_up is not None
        or not eager_memo_applies(None, ref)
    ):
        return FamiliesOnDemand(numpy_families, ref)
    kept, key = _FAMILIES.get(owner), str(device_of(ref))
    if (
        kept is None
        or kept[1] != key
        or any(under_trace(*f._nodes) for _, f in kept[2]._members())
    ):
        kept = (numpy_families, key, FamiliesOnDemand(numpy_families, ref))
        _FAMILIES[owner] = kept
    return kept[2]


class Families:
    """The families of all orbit classes (_Families), or that of one, on jax/torch"""

    def __init__(self, families, ref, constants=(0, None, 0.0)):
        self.xp = get_namespace(ref)
        self._maxiter, self._starts, self._outtol = constants
        self._all = getattr(families, "_families", [families])
        self._families = [Family(f, ref) for f in self._all]
        self._steps = {}

    def _members(self):
        return enumerate(self._families)

    def _staged(self, key, f, *args):
        """f(*args), under eager jax as one step of a loop that is compiled as a whole, for
        the first f with this key: only once for arguments of the same shapes"""
        if name_of_namespace(self.xp) != "jax" or not _concrete(self.xp, *args):
            return f(*args)
        import jax

        if key not in self._steps:
            self._steps[key] = lambda carry, a: (carry, f(*a))
        out = jax.lax.scan(self._steps[key], None, tuple(a[None] for a in args))
        return out[1][0]

    def _part(self, key, this, function, *args, shared=(), step=_NTORI):
        """function(active, *args, *shared) [n,k] for the rows of args for which this holds,
        and NaN for the others: for only those rows without a trace, for which all are then
        active. key is that of the function, which cannot use other arrays (see _staged)"""
        xp, nargs = self.xp, len(args) + 1

        def evaluate(*a):
            rows, rest = a[:nargs], a[nargs:]
            return _chunks(
                xp, lambda *r: function(*r, *rest), rows, step or len(rows[0])
            )

        if not has_concrete_truth_value(xp.all(this)):
            return _pick(xp, this, evaluate(this, *args, *shared), numpy.nan)
        index = numpy.flatnonzero(as_numpy_constant(this))
        if len(index) == 0:
            return None
        n = len(index)
        if name_of_namespace(xp) == "jax":
            # (padded to a few sizes: eager jax compiles for every new one)
            index = _padded(index)
        at = like(args[0], index)
        args = [xp.take(a, at, axis=0) for a in (this, *args)]
        new = self._staged(key, evaluate, *args, *shared)
        position = numpy.full(len(this), len(new))
        position[index[:n]] = numpy.arange(n)
        new = xp.concat([new, 0.0 * new[:1] + numpy.nan])
        return xp.take(new, like(args[0], position), axis=0)

    def _combine(self, parts):
        """The sum of the parts, of which at most one is not NaN for each row"""
        xp, out = self.xp, None
        for part in parts:
            if part is not None:
                out = part if out is None else xp.where(xp.isnan(out), part, out)
        return out

    def _distances(self, js, size):
        """_Family.distance to the outlines of all families [n,families], for the actions
        and their absolute values"""
        xp, out = self.xp, []
        logs = xp.log(size)
        point, total = logs[:, :2] - logs[:, 2:], xp.log(xp.sum(size, axis=1))
        for numpy_family, family in zip(self._all, self._families):
            dist = 0.0 * total
            if numpy_family._outline is not None:
                outline = like(size, numpy_family._outline)
                first, second = map(float, numpy_family._outsize[:2])
                last = len(outline) - 1.0
                x = xp.clip((total - first) / (second - first), 0.0, last)
                low = xp.clip(xp.floor(x), None, last - 1.0)

                def distance(point, x, low, outline=outline):
                    row = xp.astype(low, xp.int64)
                    frac = (x - low)[:, None, None]
                    start = (1.0 - frac) * xp.take(outline, row, axis=0)
                    start = start + frac * xp.take(outline, row + 1, axis=0)
                    start = start - point[:, None]
                    side = xp.concat([start[:, 1:], start[:, :1]], axis=1) - start
                    length = xp.clip(xp.sum(side**2.0, axis=2), 1e-300, None)
                    at = xp.clip(-xp.sum(start * side, axis=2) / length, 0.0, 1.0)
                    dist = xp.sum((start + at[:, :, None] * side) ** 2.0, axis=2)
                    # (inside: see _Family.distance)
                    cross = (start[..., 1] > 0.0) != (
                        start[..., 1] + side[..., 1] > 0.0
                    )
                    right = start[..., 0] * side[..., 1] > start[..., 1] * side[..., 0]
                    crosses = cross & (right == (side[..., 1] > 0.0))
                    one = 0.0 * dist + 1.0
                    odd = xp.sum(xp.where(crosses, one, 0.0 * one), axis=1) % 2.0
                    return (2.0 * odd - 1.0) * xp.sqrt(xp.amin(dist, axis=1))

                dist = _chunks(
                    xp, distance, (point, x, low), _NCLOSEST // outline.shape[1]
                )
            out.append(xp.where(family.allowed(js), dist, -numpy.inf))
        return xp.stack(out, axis=1)

    def tori(self, js):
        """The labels [m,12] in each family of the tori with actions js [m,3] and whether
        it is the family of each torus (see _Families._which)"""
        xp, js = self.xp, stop_gradient(js)
        size = xp.abs(js)
        if len(self._families) == 1:
            masks = [self._families[0].allowed(js)]
        else:
            dist = self._distances(js, size)
            order = xp.argsort(-dist, axis=1)
            best = -xp.sort(-dist, axis=1)
            clear = (best[:, 0] > self._outtol) & (best[:, 1] <= -self._outtol)
            masks = [
                xp.where(clear, order[:, 0] == k, dist[:, k] > -self._outtol)
                for k in range(len(self._families))
            ]
        labels = [xp.tile(0.0 * size[:, :1], (1, 13)) for _ in masks]

        def search(labels, todo, *later):
            out = []
            for k, (family, mask, x) in enumerate(zip(self._families, masks, labels)):
                this = mask & todo
                new = self._part(("labels", k), this, family.labels, size, *later)
                out.append(x if new is None else _pick(xp, this, new, x))
            return out

        if len(masks) > 1 and all(f._outline is None for f in self._all):
            # Every torus is looked for in all families: from other starts only if no
            # family has it from the first, because that is slow if there is no torus
            def step(state):
                labels = [state[:, 13 * k : 13 * (k + 1)] for k in range(len(masks))]
                labels = search(labels, ~found(state), state[:, -1])
                return xp.concat([*labels, state[:, -1:] + 1.0], axis=1)

            found = lambda state: xp.any(state[:, 12:-1:13] > 0.5, axis=1)
            done = lambda state: xp.all(found(state))
            state = xp.concat([*labels, 0.0 * size[:, :1]], axis=1)
            state = iterate_to_fixed_point(step, state, 2, done)
            labels = [state[:, 13 * k : 13 * (k + 1)] for k in range(len(masks))]
        else:
            labels = search(labels, masks[0] | True)
        has = [x[:, 12] > 0.5 for x in labels]
        if len(has) > 1:
            # the closest of the families that have the torus
            dist = xp.where(xp.stack(has, axis=1), dist, -numpy.inf)
            first = xp.argmax(dist, axis=1)
            has = [h & (first == k) for k, h in enumerate(has)]
        return labels, has

    def missing(self, js, has):
        """The first of the actions js without a torus, if there is one (None under a
        trace), and whether its signs are those of a torus"""
        xp = self.xp
        exists = xp.any(xp.stack(has), axis=0)
        if not concretely_true(~xp.all(exists)):
            return None, True
        ii = int(numpy.argmin(as_numpy_constant(exists)))
        fine = xp.any(xp.stack([f.allowed(js[ii : ii + 1]) for f in self._families]))
        return as_numpy_constant(js[ii]), bool(fine)

    def __call__(self, js, which, theta, tori):
        """Family.evaluate for the points of all families, with actions js [m,3], theta
        [n,3], and which [n] a numpy array; NaN without a torus"""
        xp, parts = self.xp, []
        size, signs = xp.abs(js), stop_gradient(_sign(xp, js))
        # (each point on its own torus?)
        single = numpy.array_equal(which, numpy.arange(len(js)))
        points = like(js, which)
        for k, (family, x, exists) in enumerate(zip(self._families, *tori)):
            this, data = xp.take(exists, points, axis=0), (size, x, exists, signs)
            evaluate = lambda *a, family=family: family.evaluate(
                *a, self._maxiter, self._starts
            )
            if single:

                def each(_, theta, *data, evaluate=evaluate):
                    return evaluate(*data, like(js, numpy.arange(len(theta))), theta)

                parts.append(self._part(("each", k), this, each, theta, *data))
                continue
            row = points
            if len(self._families) > 1 and has_concrete_truth_value(xp.all(exists)):
                # (only the tori of this family)
                rows = numpy.flatnonzero(as_numpy_constant(exists))
                if len(rows) == 0:
                    continue
                position = numpy.zeros(len(exists), dtype=int)
                position[rows] = numpy.arange(len(rows))
                rows = _padded(rows) if name_of_namespace(xp) == "jax" else rows
                data = [xp.take(a, like(js, rows), axis=0) for a in data]
                row = xp.take(like(js, position), points, axis=0)

            def some(_, row, theta, *data, evaluate=evaluate):
                return evaluate(*data, row, theta)

            part = self._part(
                ("some", k), this, some, row, theta, shared=tuple(data), step=None
            )
            parts.append(part)
        return self._combine(parts)

    def Freqs(self, js, tori):
        """The frequencies [m,3] of the tori with actions js [m,3]"""
        xp = self.xp
        parts = [
            self._part(("frequencies", k), exists, family.frequencies, xp.abs(js), x)
            for k, (family, x, exists) in enumerate(zip(self._families, *tori))
        ]
        return self._combine(parts) * stop_gradient(_sign(xp, js))

    def _search(self, points):
        """The labels [n,3] of the torus through each of the points (see invert), and the
        number of its family, or -1 if there is none, first for the families of the class
        with the limits, and then for the others. The search from the grid is slow if there
        is no torus, so it is only done for points that no family has from the limits"""
        xp, several = self.xp, len(self._families) > 1
        radial, around_x = points[:, 9] > 0.0, points[:, 14] >= _HALFPI
        finite = xp.all(xp.isfinite(points), axis=1)
        exists = [f.family._exists for f in self._families]
        none = 0.0 * points[:, 0]
        none = xp.where(finite, none, 0.0) - 1.0

        def step(state):
            x, number, later = state[:, :3], state[:, 3], state[:, 4]
            for k, family in enumerate(self._families):
                motions = self._all[k]._motions
                likely = (radial == (motions[0] == "radial")) & (
                    around_x == (motions[2] == "rotation")
                )

                def search(active, points, grid=None, family=family):
                    c = points.T
                    limits = [(c[9 + 2 * i], c[10 + 2 * i]) for i in range(3)]
                    start = family.start(c[:3], c[3:6])
                    return family.torus(active, start, limits, grid)

                todo = finite & (number < 0.0)
                if several:
                    todo = todo & (likely == (later % 2.0 < 0.5))
                todo = todo if exists[k] is True else todo & exists[k]
                grid = (later > 1.5,) if several else ()
                new = self._part(("search", k), todo, search, points, *grid)
                if new is not None:
                    found = new[:, 3] > 0.5
                    x = _pick(xp, found, new[:, :3], x)
                    number = xp.where(found, 0.0 * number + k, number)
            return xp.concat([x, number[:, None], later[:, None] + 1.0], axis=1)

        zero = none[:, None] + 1.0
        state = xp.concat([zero, zero, zero, none[:, None], zero], axis=1)
        done = lambda state: xp.all((state[:, 3] >= 0.0) | ~finite)
        if not several:
            state = step(state)
        elif has_concrete_truth_value(done(state)):
            for _ in range(4):
                state = state if bool(done(state)) else step(state)
        else:
            state = iterate_to_fixed_point(step, state, 4, done)
        return state[:, :3], state[:, 3]

    def invert(self, y, p, signs, limits, nout):
        """_Families.invert, for coordinates y, momenta p, and signs [3,n]; returns
        [n,nout]"""
        xp = self.xp
        points = xp.concat([y, p, signs]).T
        flat = xp.stack([a for lims in limits for a in lims], axis=1)
        x, number = self._search(stop_gradient(xp.concat([points, flat], axis=1)))
        parts = []
        for k, family in self._members():

            def evaluate(active, points, x, family=family):
                c = points.T
                return family.invert(active, c[:3], c[3:6], c[6:9], x, nout)

            parts.append(
                self._part(("invert", k, nout), number == k, evaluate, points, x)
            )
        out = self._combine(parts)
        return (
            xp.tile(0.0 * points[:, :1] + numpy.nan, (1, nout)) if out is None else out
        )


class FamiliesOnDemand(Families):
    """_FamiliesOnDemand on jax/torch: under a trace, the families of all classes are set
    up, because which are necessary is not known"""

    def __init__(self, families, ref):
        from .actionAngleStaeckelTriaxialInverse import _MOTIONS

        self.xp, self._on_demand, self._ref = get_namespace(ref), families, ref
        self._classes, self._motions = list(_MOTIONS), list(_MOTIONS.values())
        self._kept, self._steps = {}, {}

    def _members(self):
        return [
            (k, f) for k, f in self._kept.items() if not isinstance(f, RuntimeError)
        ]

    def _family(self, k):
        """The family of class k, or the error if the potential does not have it"""
        if k in self._kept:
            return self._kept[k]
        family = self._on_demand.backend(self._classes[k])
        if not isinstance(family, RuntimeError):
            family = Family(family, self._ref)
        self._kept[k] = family
        return family

    def _search(self, points):
        """As Families._search, but only from the limits, and for the families of the
        other classes only for orbits with sizes close to the range of the families
        (-2 for the others)"""
        from .actionAngleStaeckelTriaxialInverse import _SIZEMARGIN, _likely

        xp = self.xp
        finite = xp.all(xp.isfinite(points), axis=1)
        columns = [points[:, k] for k in range(9, 15)]
        limits = list(zip(columns[::2], columns[1::2]))
        x, number = 0.0 * points[:, :3], xp.where(finite, 0.0 * points[:, 0], 0.0) - 1.0
        for first in (True, False):
            for k, motions in enumerate(self._motions):
                likely = _likely(motions, limits)
                todo = finite & (number == -1.0) & (likely if first else ~likely)
                if concretely_true(~xp.any(todo)):
                    continue
                family = self._family(k)
                if isinstance(family, RuntimeError):
                    if first and has_concrete_truth_value(xp.any(todo)):
                        self._on_demand.warn_failed(self._classes[k], family)
                    continue

                def search(active, points, family=family):
                    c = points.T
                    limits = [(c[9 + 2 * i], c[10 + 2 * i]) for i in range(3)]
                    size = family._fixed._limits_labels(limits)[0]
                    lo, hi = (v[0] for v in (family._lo, family._hi))
                    inside = (size > lo - _SIZEMARGIN) & (size < hi + _SIZEMARGIN)
                    out = family.torus(
                        active, family.start(c[:3], c[3:6]), limits, False
                    )
                    one = 0.0 * out[:, :1] + 1.0
                    return xp.concat(
                        [out[:, :4], xp.where(inside[:, None], one, 0.0 * one)], axis=1
                    )

                new = self._part(("search", k), todo, search, points)
                found = new[:, 3] > 0.5
                x = _pick(xp, found, new[:, :3], x)
                number = xp.where(found, 0.0 * number + k, number)
                if first:
                    number = xp.where(
                        todo & ~found & (new[:, 4] < 0.5), 0.0 * number - 2.0, number
                    )
        return x, number

###############################################################################
#   Evaluation of the tables of actionAngleStaeckel (setup_interp=True) for
#   jax/torch points, with derivatives with respect to the points
###############################################################################
import numpy
from scipy import interpolate

from ..backend import asarray_on_device, device_of
from ..backend._coerce import map_row_chunks, positive_sqrt
from ..backend._namespaces import like, searchsorted, stop_gradient
from ..backend.interpolate import Spline2D, eval_ppoly, interp_linear
from ..backend.optimize import (
    fixed_point_implicit_step,
    iterate_to_fixed_point,
)
from ..potential.Potential import _evaluatePotentials
from ..util import coords
from .actionAngleStaeckelTables import _DEGREE, _MAXITER, _TOL_TORUS

# number of points for which the tables are evaluated together
_ROWS = 20000


def _ppoly(spline):
    """The breakpoints and coefficients of a scipy BSpline"""
    pp = interpolate.PPoly.from_spline(spline)
    keep = numpy.diff(pp.x) > 0.0
    return numpy.append(pp.x[:-1][keep], pp.x[-1]), pp.c[:, keep]


def _bsplines(xp, t, x):
    """The index of the first of the B-splines on the knots t that are not zero at x
    (those of the edge intervals outside of the knots), and these (n, degree + 1)"""
    n = t.shape[0] - _DEGREE - 1
    lo = xp.clip(searchsorted(xp, t, x, side="right") - 1, _DEGREE, n - 1)
    left = [x - xp.take(t, lo + 1 - j, axis=0) for j in range(1, _DEGREE + 1)]
    right = [xp.take(t, lo + j, axis=0) - x for j in range(1, _DEGREE + 1)]
    b = [xp.ones_like(x)]
    for j in range(1, _DEGREE + 1):
        saved, new = 0.0, []
        for i in range(j):
            tmp = b[i] / (right[i] + left[j - 1 - i])
            new.append(saved + right[i] * tmp)
            saved = left[j - 1 - i] * tmp
        b = [*new, saved]
    return lo - _DEGREE, xp.stack(b, axis=1)


def _eval_splines(xp, tab, x, first=None):
    """The (first) tensor-product splines of tab = (knots, coefs) at the points x
    (n, 3), as _eval_splines of actionAngleStaeckelTables"""
    knots, coefs = tab
    dev, shape = device_of(x), coefs.shape
    knots = [asarray_on_device(xp, t, dev) for t in knots]
    coefs = asarray_on_device(
        xp, coefs[..., :first].reshape(shape[0] * shape[1] * shape[2], -1), dev
    )
    steps = numpy.arange(_DEGREE + 1)
    offsets = asarray_on_device(
        xp,
        ((steps[:, None, None] * shape[1] + steps[:, None]) * shape[2] + steps).ravel(),
        dev,
    )

    def evaluate(x):
        (i, a), (j, b), (k, c) = (
            _bsplines(xp, t, x[:, axis]) for axis, t in enumerate(knots)
        )
        w = a[:, :, None, None] * b[:, None, :, None] * c[:, None, None, :]
        first = (i * shape[1] + j) * shape[2] + k
        rows = xp.take(coefs, xp.reshape(first[:, None] + offsets, (-1,)), axis=0)
        w = xp.reshape(w, (-1, 1, offsets.shape[0]))
        return (w @ xp.reshape(rows, (-1, offsets.shape[0], rows.shape[1])))[:, 0]

    return map_row_chunks(xp, evaluate, (x,), _ROWS)


class _Tables:
    """The functions of _StaeckelTables on a backend"""

    def __init__(self, tables, pot, xp):
        self._tab, self._pot, self._xp = tables, pot, xp
        self._rules = tables._rules is not None
        if getattr(tables, "_ppolys", None) is None:
            tables._ppolys = {
                name: _ppoly(getattr(tables, name))
                for name in ("_plane", "_lnRc", "_lnR0", "_lnR1")
            }
            tables._width2d = (
                None if self._rules else Spline2D(spl=tables._width, kx=5, ky=5)
            )

    def _at(self, name, x, nu=0):
        return eval_ppoly(self._xp, *self._tab._ppolys[name], x, nu=nu)

    def _plane(self, lnR, nu=0):
        return self._at("_plane", lnR, nu)

    def _phi(self, R, z):
        return _evaluatePotentials(self._pot, R, z)

    def x_of(self, E, lnR0, lnR1):
        xp = self._xp
        E = xp.clip(E, self._plane(lnR0), self._plane(lnR1 + 0.1))
        lnRE = interp_linear(xp, *self._tab._inverse_plane, stop_gradient(E))
        for _ in range(3):
            lnRE = stop_gradient(lnRE)
            lnRE = lnRE - (self._plane(lnRE) - E) / stop_gradient(self._plane(lnRE, 1))
        x = (lnRE - lnR0) / (lnR1 - lnR0)
        return xp.where(x > 1e-14, x, 1e-14)

    def spline_coords(self, x, f, lnL):
        xp = self._xp
        psi = xp.atan2(positive_sqrt(xp, f), positive_sqrt(xp, 1.0 - f))
        return xp.stack([xp.sqrt(x), psi, lnL], axis=1)

    def point(self, q, d, u0=None):
        """As _point of _StaeckelTables"""
        xp = self._xp
        R, vR, vT, z, vz = q
        u, v = coords.Rz_to_uv(R, z, delta=d)
        sh, ch, sn, cs = xp.sinh(u), xp.cosh(u), xp.sin(v), xp.cos(v)
        pu = d * (vR * ch * sn + vz * sh * cs)
        pv = d * (vR * sh * cs - vz * ch * sn)
        edge = ch**2 * self._plane(xp.log(d * sh))
        if u0 is None:
            Phi = self._phi(R, z)
            V = (sh**2 + sn**2) * Phi - edge
        else:
            sh0 = xp.sinh(u0) ** 2
            V = (sh0 + sn**2) * self._phi(
                d * xp.sqrt(sh0) * sn, d * xp.sqrt(1.0 + sh0) * cs
            ) - (1.0 + sh0) * self._plane(xp.log(d * xp.sinh(u0)))
            Phi = (edge + V) / (sh**2 + sn**2)
        E = Phi + 0.5 * (vR**2 + vT**2 + vz**2)
        above = E * cs**2 + V + 0.5 * (pv**2 + (R * vT * cs / sn) ** 2) / d**2
        return (u, v, pu, pv), E, above

    def good_point(self, q):
        """A point that is on a torus of the tables, like the points q"""
        tab = self._tab
        lnL = 0.5 * (tab._lnL[0] + tab._lnL[1])
        R = float(numpy.exp(tab._lnRc(lnL)))
        v = float(numpy.exp(lnL)) / R
        return [a + 0.0 * q[0] for a in (R, 0.02 * v, v, 0.02 * R, 0.02 * v)]

    def label_step(self, y, *args):
        """The labels (x, f) of the points in the models of the tori with the labels
        y, whose fixed points are the tori of the points"""
        xp, (lnL, lnR0, lnR1, *q) = self._xp, args
        model = _eval_splines(
            xp, self._tab._tab_model, self.spline_coords(y[0], y[1], lnL), 3
        )
        d, u0, width = (model[:, i] for i in range(3))
        _, E, above = self.point(q, d, u0)
        x = self.x_of(E, lnR0, lnR1)
        return xp.stack([x, xp.clip(above / (x * width), 0.0, 1.0)])

    def labels(self, q, lnL, lnR0, lnR1):
        """The labels (x, f) of the tori of the points q for models that follow the
        tori, and whether they were found: by Broyden's method, as _torus_of of
        _StaeckelTables"""
        xp = self._xp
        args = [stop_gradient(a) for a in (lnL, lnR0, lnR1, *q)]
        q = args[3:]
        E = self._phi(q[0], q[3]) + 0.5 * (q[1] ** 2 + q[2] ** 2 + q[4] ** 2)
        x = stop_gradient(self.x_of(E, *args[1:3]))
        y = xp.stack([x, 0.5 + 0.0 * x])
        one, zero = xp.ones_like(x), xp.zeros_like(x)

        def evaluate(y):
            return stop_gradient(self.label_step(y, *args))

        def found(state):
            new, res = state[2:4], state[2:4] - state[:2]
            # (the third integral of an orbit that is close to circular is noisy)
            return (xp.abs(res[0]) < _TOL_TORUS * new[0]) & (
                xp.abs(res[1]) * xp.clip(1e3 * new[0], None, 1.0) < _TOL_TORUS
            )

        def step(state):
            y, new, H = state[:2], state[2:4], (state[4:6], state[6:])
            res = new - y
            dy = [h[0] * res[0] + h[1] * res[1] for h in H]
            ynew = xp.stack(
                [
                    xp.minimum(xp.maximum(y[0] + dy[0], 0.1 * y[0]), 1.5 * one),
                    xp.clip(y[1] + dy[1], 0.0, 1.0),
                ]
            )
            dy, newnew = ynew - y, evaluate(ynew)
            dres = res - (newnew - ynew)
            diff = [d - h[0] * dres[0] - h[1] * dres[1] for d, h in zip(dy, H)]
            dyH = [dy[0] * a + dy[1] * b for a, b in zip(*H)]
            den = dyH[0] * dres[0] + dyH[1] * dres[1]
            ok = xp.abs(den) > 1e-300
            den = xp.where(ok, den, 1.0)
            update = [xp.where(ok, d * a / den, 0.0) for d in diff for a in dyH]
            H = state[4:] + xp.stack(update)
            return xp.where(
                found(state)[None], state, xp.concat([ynew, newnew, H], axis=0)
            )

        def done(state):
            # (points far outside of the tables can have no model at all)
            return xp.all(found(state) | ~xp.isfinite(state[2] + state[3]))

        # (H is minus the inverse of the derivatives of the residuals)
        state = xp.concat([y, evaluate(y), xp.stack([one, zero, zero, one])], axis=0)
        state = iterate_to_fixed_point(step, state, _MAXITER, done=done)
        return state[2:4], found(state) & (state[2] <= 1.0)

    def torus_of(self, q):
        """As _torus_of of _StaeckelTables, with the points outside of the tables
        replaced by one inside: the points, ln|L_z|, x, f, the coordinates and
        momenta, the focal lengths, and whether the points are inside"""
        xp, tab = self._xp, self._tab
        good = self.good_point(q)
        L = xp.abs(stop_gradient(q[0] * q[2]))
        inside = (L >= numpy.exp(tab._lnL[0])) & (L <= numpy.exp(tab._lnL[1]))
        for a in q:
            inside = inside & xp.isfinite(stop_gradient(a))

        def replace(inside):
            points = [xp.where(inside, a, g) for a, g in zip(q, good)]
            lnL = xp.log(xp.abs(points[0] * points[2]))
            return points, lnL, self._at("_lnR0", lnL), self._at("_lnR1", lnL)

        points, lnL, lnR0, lnR1 = replace(inside)
        if self._rules:
            y, found = self.labels(points, lnL, lnR0, lnR1)
            inside = inside & found
            points, lnL, lnR0, lnR1 = replace(inside)
            ygood = self.labels(
                [g[:1] for g in good],
                *(a[:1] for a in replace(xp.zeros_like(inside))[1:]),
            )[0]
            y = fixed_point_implicit_step(
                self.label_step,
                xp.where(inside, y, ygood),
                (lnL, lnR0, lnR1, *points),
                vector=True,
            )
            x, f = y[0], y[1]
            model = _eval_splines(xp, tab._tab_model, self.spline_coords(x, f, lnL), 2)
            d = model[:, 0]
            coord = self.point(points, d, model[:, 1])[0]
            return points, lnL, x, f, coord, d, inside
        E = stop_gradient(self.point(points, tab._delta)[1])
        inside = (
            inside
            & (E >= self._plane(stop_gradient(lnR0)))
            & (E <= self._plane(stop_gradient(lnR1)))
        )
        points, lnL, lnR0, lnR1 = replace(inside)
        coord, E, above = self.point(points, tab._delta)
        x = self.x_of(E, lnR0, lnR1)
        f = xp.clip(above / (x * self._tab._width2d(xp.sqrt(x), lnL)), 0.0, 1.0)
        return points, lnL, x, f, coord, tab._delta + 0.0 * x, inside


def _libration(xp, series, n, y, w, p, c, step):
    """As _libration of actionAngleStaeckelTables"""
    series = xp.reshape(series, (y.shape[0], n, -1))
    m = step * like(y, numpy.arange(1.0, series.shape[2]))
    p = p / c
    # (without a libration in this coordinate, the phase is not defined: its derivative
    # is zero)
    none = stop_gradient(xp.abs(y) + xp.abs(p) < 1e-14)
    y, p = (xp.where(none, stop_gradient(a), a) for a in (y, p))
    y = xp.where((y == 0.0) & (p == 0.0), 1.0, y)
    w = xp.where(w > 1e-100, w, 1e-100)

    def kappa_inverse(chi, a):
        mchi = chi[:, None] * m
        return (
            a[:, 0] + xp.sum(a[:, 1:] * xp.cos(mchi), axis=1),
            -xp.sum(a[:, 1:] * m * xp.sin(mchi), axis=1),
        )

    last = series[:, -1]
    y0, p0, w0, last0 = (stop_gradient(a) for a in (y, p, w, last))
    cosx = xp.clip(y0 / w0, -1.0, 1.0)
    s = xp.sqrt(1.0 - cosx**2)
    chi = xp.atan2(xp.where(p0 * c < 0.0, -s, s), cosx)
    for _ in range(3):
        chi = xp.atan2(p0 * kappa_inverse(chi, last0)[0], y0)
    # Newton's method, which also gives the derivatives
    k, dk = kappa_inverse(chi, last)
    slope = 1.0 - stop_gradient(y * p * dk / (y**2 + (p * k) ** 2))
    chi = xp.remainder(chi - (chi - xp.atan2(p * k, y)) / slope, 2.0 * numpy.pi)
    sines = xp.sin(chi[:, None] * m) / m
    integral = series[:, :, 0] * chi[:, None] + xp.sum(
        series[:, :, 1:] * sines[:, None], axis=2
    )
    return integral.T, series[:, :, 0].T


def evaluate(tables, pot, xp, q, phi, angles):
    """(J_R, L_z, J_z, Omega_R, Omega_phi, Omega_z, theta_R, theta_phi, theta_z) (only the
    actions without angles), (u_min, u_max, v_min, delta), and whether the points q are
    inside of the tables; points outside are replaced by points inside, which are returned
    as well: the output of _StaeckelTables"""
    self = _Tables(tables, pot, xp)
    points, lnL, x, f, (u, v, pu, pv), d, inside = self.torus_of(q)
    L, nu0, n = points[0] * points[2], tables._nu0, x.shape[0]
    at = self.spline_coords(x, f, lnL)
    tu = _eval_splines(xp, tables._tab_u, at, None if angles else 3)
    tv = _eval_splines(xp, tables._tab_v, at, None if angles else 2 * nu0)
    uc, wu2 = tu[:, 1], tu[:, 2] ** 2 * x * (1.0 - f)
    wu = positive_sqrt(xp, wu2)
    some = wu > 0.0
    pos = xp.where(some, xp.clip((u - uc) / xp.where(some, wu, 1.0), -1.0, 1.0), 0.0)
    cheb = [xp.ones_like(pos), pos]
    while len(cheb) < nu0:
        cheb.append(2.0 * pos * cheb[-1] - cheb[-2])
    cheb = xp.stack(cheb[:nu0], axis=1)[:, None]
    ends = (cheb @ xp.reshape(tv[:, : 2 * nu0], (n, nu0, 2)))[:, 0]
    wv2 = ends[:, 1] ** 2 * x * f
    wv = positive_sqrt(xp, wv2)
    actions = (tu[:, 0] * wu2, L, ends[:, 0] * wv2)
    turning = (uc - wu, uc + wu, 0.5 * numpy.pi - wv, d)
    if not angles:
        return actions, turning, inside, points
    series = (cheb @ xp.reshape(tv[:, 2 * nu0 :], (n, nu0, -1)))[:, 0]
    nseries = 5 if self._rules else 3
    dSu, dJu = _libration(xp, tu[:, 3:], nseries, uc - u, wu, pu, -(d**2), 1)
    dSv, dJv = _libration(xp, series, nseries, 0.5 * numpy.pi - v, wv, pv, d**2, 2)
    dS = dSu + dSv
    sign = xp.where(L < 0.0, -1.0, 1.0)
    dE = (1.0, 0.0)
    if self._rules:
        lnR0, lnR1 = self._at("_lnR0", lnL), self._at("_lnR1", lnL)
        dphi = self._plane(lnR0 + x * (lnR1 - lnR0), 1)
        slope = (1.0 - x) * self._at("_lnR0", lnL, 1) + x * self._at("_lnR1", lnL, 1)
        dE = (dphi * (lnR1 - lnR0), dphi * slope / (sign * L))
        # S at fixed (R, z) also changes because u and v depend on delta
        sh, sn = xp.sinh(u), xp.sin(v)
        dSdd = (sn * xp.cos(v) * pv - sh * xp.cosh(u) * pu) / ((sh**2 + sn**2) * d)
        dd = _eval_splines(xp, tables._tab_model, at)[:, 3:]
        dd = xp.stack([dd[:, 0], dd[:, 1], dd[:, 2] / x])
        dS = dS[:3] + dd * (dS[3] + dSdd)
        dJu, dJv = (dJ[:3] + dd * dJ[3] for dJ in (dJu, dJv))
    det = dJu[0] * dJv[2] - dJu[2] * dJv[0]
    dR = (dJv[2] / det, -dJv[0] / det)
    dz = (-dJu[2] / det, dJu[0] / det)
    dL = [-dJu[1] * r - dJv[1] * s for r, s in zip(dR, dz)]
    return (
        (
            *actions,
            dE[0] * dR[0],
            sign * (dE[0] * dL[0] + dE[1]),
            dE[0] * dz[0],
            *(
                xp.remainder(angle, 2.0 * numpy.pi)
                for angle in (
                    dS[0] * dR[0] + dS[2] * dR[1],
                    phi + sign * (dS[0] * dL[0] + dS[1] + dS[2] * dL[1]),
                    dS[0] * dz[0] + dS[2] * dz[1] + 0.5 * numpy.pi,
                )
            ),
        ),
        turning,
        inside,
        points,
    )

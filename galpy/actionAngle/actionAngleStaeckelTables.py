###############################################################################
#   Interpolation of actionAngleStaeckel (setup_interp=True): tables of the
#   actions, the turning points, and the integrals for the frequencies and angles
###############################################################################
import ctypes

import numpy
from numpy.ctypeslib import ndpointer
from numpy.polynomial.polynomial import polyval
from scipy import interpolate

from ..potential.interpRZPotential import eval_potential_c
from ..potential.Potential import _evaluatePotentials
from ..util import _load_extension_libs, coords
from .actionAngleStaeckel import _u0callable

_lib, _ext_loaded = _load_extension_libs.load_libgalpy()

# numbers of nodes in s, psi, and ln(L) and in the point's u, and degree of the splines
_NGRID, _NU0, _DEGREE = (25, 25, 17), 3, 3
# distance of the nodes from the circular, planar, and shell orbits, where the
# integrands are 0/0
_EDGE = 0.02
# number of phases at which half a libration is sampled, and the size of the harmonics
# that are left out relative to the mean
_NCHI, _TOL = 64, 1e-3
# numbers of |L_z| and energies at which the limits of the other integrals are tabulated
_NEDGE = (400, 80, 50)
# the range and number of ln(R) at which the potential in the plane is tabulated
_LNR = (-12.0, 12.0, 6000)
# step of the finite differences of p_u^2 and p_v^2 in the labels of the tori, for models
# that follow the tori, and the tolerance and largest number of steps in the search for
# the torus of a point
_STEP, _TOL_TORUS, _MAXITER = 1e-4, 1e-9, 20
# number of points that are evaluated together
_CHUNK = 50000


def _solve(f, lo, hi):
    """The root of f, with f(lo) < 0 < f(hi), for arrays of brackets: by bisection and
    then by the secant method, within the bracket"""
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        neg = f(mid) < 0.0
        lo, hi = numpy.where(neg, mid, lo), numpy.where(neg, hi, mid)
    flo, fhi = f(lo), f(hi)
    for _ in range(8):
        with numpy.errstate(all="ignore"):
            mid = lo - flo * (hi - lo) / (fhi - flo)
        # (a bracket that is closed, or one end of which is the root)
        mid = numpy.where((mid >= lo) & (mid <= hi), mid, 0.5 * (lo + hi))
        fmid = f(mid)
        neg = fmid < 0.0
        # (Illinois: the function at an end that stays is halved)
        lo, hi, flo, fhi = (
            numpy.where(neg, mid, lo),
            numpy.where(neg, hi, mid),
            numpy.where(neg, fmid, 0.5 * flo),
            numpy.where(neg, 0.5 * fhi, fmid),
        )
    return mid


class _StaeckelTables:
    """Interpolation of actionAngleStaeckel.

    The momenta p_u and p_v are functions of one coordinate each and of (E, L_z, I_3) in
    the Staeckel model of a torus, which is given by the focal length delta and the
    reference curve u0 along which V(v) is evaluated. The actions and the turning points
    of the librations in u and v are tabulated as a function of

    - s: x = s^2 is the fraction of the way in the logarithm of the apocenter of the orbit
      without angular momentum between the energies of the circular orbit and the
      largest energy of the grid (that of a planar orbit with apocenter Rinf),
    - psi: f = sin^2(psi) is the fraction of the way in I_3 between the planar orbit and
      the shell orbit, such that the amplitudes of the librations in u and v are close to
      proportional to s cos(psi) and s sin(psi), and all tables are smooth,
    - ln|L_z|.

    The derivatives of the actions and the angles follow from the integrals of the
    derivatives of p_u and p_v with respect to three labels of the tori along the
    librations. In terms of a phase chi, with u = u_c - w_u cos(chi) and v = pi/2 - w_v
    cos(chi), these are a term linear in chi plus a Fourier series in chi, the
    coefficients of which are tabulated as well.

    Without rules, delta is constant and u0 is the u of the point itself: the tables for v
    are set up for a few values of u0 between the turning points of u, and the labels are
    (E, L_z, I_3). With rules (_StaeckelRules), delta and u0 are those of the torus, which
    are tabulated as well and from which the torus of a point is found by iteration; the
    labels are (x, L_z, f), with the derivatives with respect to f divided by x. The
    derivatives with respect to delta are kept separate, because delta can depend on f
    also for orbits that are close to circular, for which f loses its meaning.

    The potential has to accept arrays (_staeckel_pot) or, with c, to be implemented in
    C."""

    def __init__(self, pot, delta, Rmin, Rmax, Rinf, c=True, rules=None):
        self._pot, self._delta, self._c, self._rules = pot, delta, c, rules
        self._setup_plane()
        self._setup_edges(Rmin, Rmax, Rinf)
        s, psi, lnL = self._nodes = (
            numpy.linspace(_EDGE, 1.0, _NGRID[0]),
            numpy.linspace(_EDGE, 0.5 * numpy.pi - _EDGE, _NGRID[1]),
            numpy.linspace(*self._lnL, _NGRID[2]),
        )
        s, psi, lnL = (a[..., None] for a in numpy.meshgrid(s, psi, lnL, indexing="ij"))
        if rules is None:
            self._nu0 = _NU0
            self._setup_tables(s, psi, lnL)
        else:
            self._nu0 = 1
            self._setup_rule_tables(s, psi, lnL)

    def _phi(self, R, z):
        if not self._c:
            return _evaluatePotentials(self._pot, R, z)
        R, z = numpy.broadcast_arrays(R, z)
        return eval_potential_c(self._pot, R.ravel(), z.ravel())[0].reshape(R.shape)

    def _setup_plane(self):
        """The potential in the plane as a function of ln(R) and the inverse"""
        lnR = numpy.linspace(*_LNR)
        with numpy.errstate(all="ignore"):
            phi = self._phi(numpy.exp(lnR), numpy.zeros_like(lnR))
        ok = numpy.isfinite(phi)
        lnR, phi = lnR[ok], phi[ok]
        self._plane = interpolate.make_interp_spline(lnR, phi, 5)
        self._dplane = self._plane.derivative()
        self._inverse_plane = (phi, lnR)
        self._lnRrange = (lnR[0], lnR[-1])
        return None

    def _setup_edges(self, Rmin, Rmax, Rinf):
        """The range of s"""
        if not 0.0 < Rmin < Rmax < Rinf:
            raise ValueError("setup_interp=True requires Rmin < Rmax < Rinf")

        def solve(f):
            return _solve(f, *(numpy.full(_NEDGE[0], l) for l in self._lnRrange))

        self._lnL = tuple(
            numpy.log(R) + 0.5 * numpy.log(self._dplane(numpy.log(R)))
            for R in (Rmin, Rmax)
        )
        lnL = numpy.linspace(*self._lnL, _NEDGE[0])
        L2 = numpy.exp(2.0 * lnL)
        lnRc = solve(lambda l: numpy.exp(2.0 * l) * self._dplane(l) - L2)
        Ec = self._plane(lnRc) + 0.5 * L2 * numpy.exp(-2.0 * lnRc)
        Emax = self._plane(numpy.log(Rinf)) + 0.5 * L2 / Rinf**2
        self._lnRc, self._lnR0, self._lnR1 = (
            interpolate.make_interp_spline(lnL, y, 5)
            for y in (
                lnRc,
                solve(lambda l: self._plane(l) - Ec),
                solve(lambda l: self._plane(l) - Emax),
            )
        )
        # the derivatives of the logarithms of the apocenters
        self._dlnR0, self._dlnR1 = self._lnR0.derivative(), self._lnR1.derivative()
        return None

    def _lnRE(self, x, lnL):
        """The logarithm of the apocenter of the orbit without angular momentum"""
        return self._lnR0(lnL) + x * (self._lnR1(lnL) - self._lnR0(lnL))

    def _W(self, lnR, E, L2, d2):
        """(p_u / delta)^2 / 2 for I_3 = 0 where the coordinate curve of u crosses the
        plane at R, which is the largest I_3 for which that u can be reached; d2 is the
        focal length squared"""
        x2 = numpy.exp(2.0 * lnR) / d2
        return E * x2 - (1.0 + x2) * self._plane(lnR) - 0.5 * L2 / d2 / x2

    def _shell(self, x, lnL, d2):
        """The range of I_3 (shell minus planar orbit) and ln(R) of the shell orbit"""
        L2, lnRE = numpy.exp(2.0 * lnL), self._lnRE(x, lnL)
        E = self._plane(lnRE)

        def minus_slope(lnR):
            R2 = numpy.exp(2.0 * lnR)
            return (
                -2.0 * R2 / d2 * (E - self._plane(lnR))
                + (1.0 + R2 / d2) * self._dplane(lnR)
                - L2 / R2
            )

        lnR = _solve(minus_slope, self._lnRc(lnL), lnRE)
        return self._W(lnR, E, L2, d2) + E - 0.5 * L2 / d2, lnR

    def _turning_u(self, E, L2, I3, d, lnRs, lnRE):
        """The turning points of u on either side of the shell orbit"""
        return [
            numpy.arcsinh(numpy.exp(l) / d)
            for l in (
                _solve(
                    lambda l: self._W(l, E, L2, d**2) - I3,
                    numpy.full(E.shape, self._lnRrange[0]),
                    lnRs,
                ),
                _solve(lambda l: I3 - self._W(l, E, L2, d**2), lnRs, lnRE),
            )
        ]

    def _half_pu2(self, u, E, L2, I3, d):
        return d**2 * (self._W(numpy.log(d * numpy.sinh(u)), E, L2, d**2) - I3)

    def _half_pv2(self, v, E, L2, I3, d, u0):
        """p_v^2 / 2 for the Staeckel approximation at u0, with V(pi/2) = 0"""
        sh2, sn = numpy.sinh(u0) ** 2, numpy.sin(v)
        V = (sh2 + sn**2) * self._phi(
            d * numpy.sqrt(sh2) * sn, d * numpy.sqrt(1.0 + sh2) * numpy.cos(v)
        ) - (1.0 + sh2) * self._plane(numpy.log(d * numpy.sinh(u0)))
        return d**2 * (E * sn**2 + I3 - V) - 0.5 * L2 / sn**2

    def _table_u(self, ends, half_p2, amp, integrands):
        """The entries of the table for u: the action over the squared half-width, the
        middle, and the half-width of the libration (over amp, which it is close to
        proportional to), and the series of the integrands(u)"""
        chi = (numpy.arange(_NCHI) + 0.5) * numpy.pi / _NCHI
        uc, wu = 0.5 * (ends[1] + ends[0]), 0.5 * (ends[1] - ends[0])
        u = uc - wu * numpy.cos(chi)
        J, series = self._series(chi, 1, half_p2(u), wu, integrands(u))
        return [J, uc, wu / amp, *series]

    def _table_v(self, half_p2, amp, integrands):
        """The same for v, which is symmetric around the plane"""
        chi = (numpy.arange(_NCHI // 2) + 0.5) * numpy.pi / _NCHI
        hi = numpy.full(amp.shape, 0.5 * numpy.pi)
        wv = hi - _solve(half_p2, numpy.full(amp.shape, 1e-6), hi)
        v = hi - wv * numpy.cos(chi)
        J, series = self._series(chi, 2, half_p2(v), wv, integrands(v))
        return [J, wv / amp, *series]

    @staticmethod
    def _series(chi, step, half_p2, w, integrands):
        """The action over the squared half-width w, and the coefficients of cos(m step
        chi) in the series of the integrands / kappa, where p = kappa w sin(chi)"""
        if not numpy.all(half_p2 > 0.0):
            raise ValueError(
                "setup_interp=True is not possible for this potential and range of "
                "radii, because some orbits have more than one pericenter or "
                "apocenter"
            )
        kappa = numpy.sqrt(2.0 * half_p2) / (w * numpy.sin(chi))
        J = numpy.mean(kappa * numpy.sin(chi) ** 2, axis=-1, keepdims=True)
        m = numpy.arange(_NCHI // 2 // step)
        cosm = numpy.cos(step * numpy.outer(chi, m)) * 2.0 / len(chi)
        cosm[:, 0] *= 0.5
        return J, [(g / kappa) @ cosm for g in integrands]

    def _splines_of(self, tables, nhead):
        """The spline coefficients of tables, entries that each start with nhead numbers,
        followed by series; the harmonics that are small for all tori are left out"""
        size = numpy.zeros(tables[0][-1].shape[-1])
        for t in tables:
            for f, ref in zip(t[nhead:], tables[0][nhead:]):
                ref = numpy.linalg.norm(ref, axis=-1, keepdims=True)
                size = numpy.maximum(
                    size, numpy.amax(numpy.fabs(f) / ref, axis=(0, 1, 2))
                )
        n = numpy.flatnonzero(size > _TOL)[-1] + 1
        # (what the actions and the turning points need comes first)
        return self._fit_splines(
            [a for t in tables for a in t[:nhead]]
            + [f[..., :n] for t in tables for f in t[nhead:]]
        )

    def _fit_splines(self, columns):
        """The knots and coefficients of the splines through columns at the nodes"""
        coefs, knots = numpy.concatenate(columns, axis=-1), []
        for axis, x in enumerate(self._nodes):
            spline = interpolate.make_interp_spline(
                x, numpy.moveaxis(coefs, axis, 0), _DEGREE
            )
            knots.append(spline.t)
            coefs = numpy.moveaxis(spline.c, 0, axis)
        return tuple(knots), numpy.ascontiguousarray(coefs)

    def _setup_tables(self, s, psi, lnL):
        """The tables for a constant focal length, without rules"""
        d, d2 = self._delta, self._delta**2
        L, lnRE = numpy.exp(lnL), self._lnRE(s**2, lnL)
        E = self._plane(lnRE)
        width, lnRs = self._shell(s**2, lnL, d2)
        I3 = -E + 0.5 * L**2 / d2 + numpy.sin(psi) ** 2 * width
        ends = self._turning_u(E, L**2, I3, d, lnRs, lnRE)

        def integrands(sq, sign):
            # (the derivatives of p^2 / 2 with respect to E, L_z, and I_3)
            return d2 * sq, -L / sq, numpy.full(sq.shape, sign * d2)

        table_u = self._table_u(
            ends,
            lambda u: self._half_pu2(u, E, L**2, I3, d),
            s * numpy.cos(psi),
            lambda u: integrands(numpy.sinh(u) ** 2, -1.0),
        )
        # v, for a few u0 between the turning points of u
        x = numpy.cos((numpy.arange(_NU0) + 0.5) * numpy.pi / _NU0)
        tables = [
            self._table_v(
                lambda v: self._half_pv2(v, E, L**2, I3, d, u0),
                s * numpy.sin(psi),
                lambda v: integrands(numpy.sin(v) ** 2, 1.0),
            )
            for u0 in (0.5 * (ends[1] + ends[0] + xx * (ends[1] - ends[0])) for xx in x)
        ]
        # as coefficients of Chebyshev polynomials in the position of u0
        cheb = numpy.cos(numpy.outer(numpy.arange(_NU0), numpy.arccos(x))) * 2.0 / _NU0
        cheb[0] *= 0.5
        tables = [
            [sum(c * t[i] for c, t in zip(row, tables)) for i in range(5)]
            for row in cheb
        ]
        self._tab_u = self._splines_of([table_u], 3)
        self._tab_v = self._splines_of(tables, 2)
        # the range of the third integral, on a finer grid
        s = numpy.linspace(1e-3, 1.0, _NEDGE[1])
        lnL = numpy.linspace(*self._lnL, _NEDGE[2])
        width = self._shell(*numpy.meshgrid(s**2, lnL, indexing="ij"), d2)[0]
        self._width = interpolate.RectBivariateSpline(
            s, lnL, width / s[:, None] ** 2, kx=5, ky=5, s=0
        )
        return None

    def _rule_delta(self, x, f, lnL):
        """The focal lengths of tori and their derivatives with respect to (x, ln(L_z),
        f), from the rule"""
        rules = self._rules
        if rules._delta_rule is None:
            return numpy.full(x.shape, rules._delta), [numpy.zeros(x.shape)] * 3
        fam = rules._rule_family
        # (a fitted rule is constant outside of its range, which is that of the grid)
        L = numpy.exp(numpy.clip(lnL, self._lnL[0] + 1e-9, self._lnL[1] - 1e-9))
        lnRE = self._lnRE(numpy.clip(x, 1e-9, 1.0 - 1e-9), lnL)
        Ls, which = numpy.unique(L, return_inverse=True)
        delta, (dE, dL, df) = fam._delta_of(
            self._plane(lnRE).ravel(),
            L.ravel(),
            f.ravel(),
            fam._delta_edges(Ls)[which.ravel()],
            deriv=True,
        )
        if not numpy.all(delta > 0.0):
            raise ValueError("the callable delta= has to return positive focal lengths")
        delta, dE, dL, df = (a.reshape(x.shape) for a in (delta, dE, dL, df))
        Ex, EL = self._dE(x, lnL)
        return delta, [dE * Ex, L * dL + dE * EL, df]

    def _dE(self, x, lnL):
        """The derivatives of the energy with respect to x and ln(L_z)"""
        dphi = self._dplane(self._lnRE(x, lnL))
        return (
            dphi * (self._lnR1(lnL) - self._lnR0(lnL)),
            dphi * ((1.0 - x) * self._dlnR0(lnL) + x * self._dlnR1(lnL)),
        )

    def _rule_model(self, x, f, lnL, d):
        """E, L_z^2, I_3, and the focal length and reference curve of tori with focal
        length d, and their turning points in u and range of the third integral"""
        rule, d2 = self._rules._u0_rule, d**2
        L2, lnRE = numpy.exp(2.0 * lnL), self._lnRE(x, lnL)
        E = self._plane(lnRE)
        width, lnRs = self._shell(x, lnL, d2)
        planar = -E + 0.5 * L2 / d2
        I3 = planar + f * width
        ends = self._turning_u(E, L2, I3, d, lnRs, lnRE)
        if rule is None:
            u0 = numpy.full(E.shape, self._rules._staeckelwrap._u0)
        elif callable(rule):
            args = (a.ravel() for a in (E, numpy.sqrt(L2), I3))
            u0 = _u0callable(rule, self._rules._u0_nargs, *args).reshape(E.shape)
        elif rule == "shell":
            u0 = numpy.arcsinh(numpy.exp(lnRs) / d)
        else:
            u = ends
            if rule == "planar":
                u = self._turning_u(E, L2, planar, d, lnRs, lnRE)
            sm, sp = numpy.sinh(u[0]), numpy.sinh(u[1])
            u0 = numpy.arcsinh(2.0 * sm * sp / (sm + sp))
        return (E, L2, I3, d, u0), ends, width

    def _setup_rule_tables(self, s, psi, lnL):
        """The tables for models that follow the tori: also those of the models"""
        x, f = s**2, numpy.sin(psi) ** 2
        d, dd = self._rule_delta(x, f, lnL)
        torus, ends, width = self._rule_model(x, f, lnL, d)
        # the derivatives of p_u^2 / 2 and p_v^2 / 2 with respect to (x, L_z, f) at fixed
        # delta and with respect to delta are finite differences between neighboring tori
        # at fixed u and v
        steps = []
        for step, scale in zip(_STEP * numpy.eye(4), (1.0, numpy.exp(lnL), x, 1.0)):
            pair = [
                self._rule_model(
                    x + sign * step[0],
                    f + sign * step[2],
                    lnL + sign * step[1],
                    d + sign * step[3],
                )[0]
                for sign in (1.0, -1.0)
            ]
            steps.append((*pair, 2.0 * _STEP * scale))

        def integrands(half_p2, sign):
            def g(q):
                return [
                    (half_p2(q, up) - half_p2(q, down)) / step
                    for up, down, step in steps
                ] + [numpy.full(q.shape, sign) * d**2]

            return g

        def half_pu2(u, torus):
            return self._half_pu2(u, *torus[:4])

        def half_pv2(v, torus):
            return self._half_pv2(v, *torus)

        self._tab_u = self._splines_of(
            [
                self._table_u(
                    ends,
                    lambda u: half_pu2(u, torus),
                    s * numpy.cos(psi),
                    integrands(half_pu2, -1.0),
                )
            ],
            3,
        )
        self._tab_v = self._splines_of(
            [
                self._table_v(
                    lambda v: half_pv2(v, torus),
                    s * numpy.sin(psi),
                    integrands(half_pv2, 1.0),
                )
            ],
            2,
        )
        self._tab_model = self._fit_splines(
            [d, torus[4], width / x, dd[0], dd[1] / numpy.exp(lnL), dd[2]]
        )
        return None

    def __call__(self, R, vR, vT, z, vz, phi, angles=True, c=True):
        """The array (J_R, L_z, J_z, Omega_R, Omega_phi, Omega_z, theta_R, theta_phi,
        theta_z, u_min, u_max, v_min, delta) of points, nan for those outside of the
        grid; angles: whether to compute the frequencies and angles (nan otherwise); c:
        whether to use C"""
        return numpy.concatenate(
            [
                self._evaluate(
                    *(a[i : i + _CHUNK] for a in (R, vR, vT, z, vz, phi)), angles, c
                )
                for i in range(0, max(len(R), 1), _CHUNK)
            ],
            axis=1,
        )

    def _x_of(self, E, lnR0, lnR1):
        """x for the energies E (held at a bit above the largest energy of the grid)"""
        E = numpy.clip(E, self._plane(lnR0), self._plane(lnR1 + 0.1))
        # E = plane(lnRE), by Newton's method from a table
        lnRE = numpy.interp(E, *self._inverse_plane)
        for _ in range(2):
            lnRE = lnRE - (self._plane(lnRE) - E) / self._dplane(lnRE)
        return numpy.maximum((lnRE - lnR0) / (lnR1 - lnR0), 1e-14)

    def _point(self, q, d, u0=None):
        """u, v, p_u, p_v, and the energy and third integral (above that of the planar
        orbit) of the points q in the Staeckel model with focal length d and reference
        curve u0 (without u0: with that through the point itself)"""
        R, vR, vT, z, vz = q
        u, v = coords.Rz_to_uv(R, z, delta=d)
        sh, ch, sn, cs = numpy.sinh(u), numpy.cosh(u), numpy.sin(v), numpy.cos(v)
        pu = d * (vR * ch * sn + vz * sh * cs)
        pv = d * (vR * sh * cs - vz * ch * sn)
        edge = ch**2 * self._plane(numpy.log(d * sh))
        if u0 is None:
            Phi = self._phi(R, z)
            V = (sh**2 + sn**2) * Phi - edge
        else:
            sh0 = numpy.sinh(u0) ** 2
            V = (sh0 + sn**2) * self._phi(
                d * numpy.sqrt(sh0) * sn, d * numpy.sqrt(1.0 + sh0) * cs
            ) - (1.0 + sh0) * self._plane(numpy.log(d * numpy.sinh(u0)))
            Phi = (edge + V) / (sh**2 + sn**2)
        E = Phi + 0.5 * (vR**2 + vT**2 + vz**2)
        # (I_3 + E - L_z^2 / 2 / delta^2)
        above = E * cs**2 + V + 0.5 * (pv**2 + (R * vT * cs / sn) ** 2) / d**2
        return (u, v, pu, pv), E, above

    def _torus_of(self, q, lnL, c):
        """The labels x and f of the tori of the points q, the coordinates and momenta (u,
        v, p_u, p_v), and the focal lengths; x is nan for points outside of the grid"""
        lnR0, lnR1 = self._lnR0(lnL), self._lnR1(lnL)
        if self._rules is None:
            coord, E, above = self._point(q, self._delta)
            x = self._x_of(E, lnR0, lnR1)
            f = above / (x * self._width(numpy.sqrt(x), lnL, grid=False))
            x = numpy.where((x <= 1.0) & (E >= self._plane(lnR0)), x, numpy.nan)
            return x, numpy.clip(f, 0.0, 1.0), coord, numpy.full(len(x), self._delta)

        # the fixed point of the labels (x, f) -> the model -> the labels, by Broyden's
        # method, which starts with a plain iteration
        def step(sel, y):
            d, u0, width = _eval_splines(
                *self._tab_model, _spline_coords(*y, lnL[sel]), 3, c
            ).T
            coord, E, above = self._point([a[sel] for a in q], d, u0)
            x = self._x_of(E, lnR0[sel], lnR1[sel])
            f = numpy.clip(above / (x * width), 0.0, 1.0)
            return numpy.array([x, f]), numpy.array([*coord, d])

        n = len(lnL)
        R, vR, vT, z, vz = q
        E = self._phi(R, z) + 0.5 * (vR**2 + vT**2 + vz**2)
        y = numpy.array([self._x_of(E, lnR0, lnR1), numpy.full(n, 0.5)])
        torus, coord = numpy.full((2, n), numpy.nan), numpy.empty((5, n))
        left = numpy.arange(n)
        new, cnew = step(left, y)
        res = new - y
        # (minus the inverse of the derivatives of the residuals)
        H = numpy.tile(numpy.eye(2)[..., None], n)
        for _ in range(_MAXITER):
            # (the third integral of an orbit that is close to circular is noisy)
            done = (numpy.fabs(res[0]) < _TOL_TORUS * new[0]) & (
                numpy.fabs(res[1]) * numpy.minimum(1.0, 1e3 * new[0]) < _TOL_TORUS
            )
            torus[:, left[done]], coord[:, left[done]] = new[:, done], cnew[:, done]
            todo = ~done
            left, y, res, H = left[todo], y[:, todo], res[:, todo], H[..., todo]
            if len(left) == 0:
                break
            dy = numpy.einsum("ijn,jn->in", H, res)
            ynew = y + dy
            ynew = numpy.array(
                [numpy.clip(ynew[0], 0.1 * y[0], 1.5), numpy.clip(ynew[1], 0.0, 1.0)]
            )
            dy = ynew - y
            new, cnew = step(left, ynew)
            # Broyden's update of H, from the change -dres of the residuals
            dres = res - (new - ynew)
            Hdres = numpy.einsum("ijn,jn->in", H, dres)
            dyH = numpy.einsum("in,ijn->jn", dy, H)
            den = numpy.sum(dy * Hdres, axis=0)
            ok = numpy.fabs(den) > 1e-300
            H = H + ok * (dy - Hdres)[:, None] * dyH[None] / numpy.where(ok, den, 1.0)
            y, res = ynew, new - ynew
        x, f = torus
        return numpy.where(x <= 1.0, x, numpy.nan), f, coord[:4], coord[4]

    def _evaluate(self, R, vR, vT, z, vz, phi, angles, c):
        out = numpy.full((13, len(R)), numpy.nan)
        with numpy.errstate(all="ignore"):
            lnL = numpy.log(numpy.fabs(R * vT))
        idx = numpy.flatnonzero((lnL >= self._lnL[0]) & (lnL <= self._lnL[1]))
        if len(idx) == 0:
            return out
        q = [a[idx] for a in (R, vR, vT, z, vz)]
        x, f, coord, d = self._torus_of(q, lnL[idx], c)
        ok = numpy.isfinite(x)
        if not numpy.any(ok):
            return out
        idx, x, f, d = idx[ok], x[ok], f[ok], d[ok]
        (u, v, pu, pv), lnL, L = coord, lnL[idx], (R * vT)[idx]
        u, v, pu, pv = (a[ok] for a in (u, v, pu, pv))
        # the tables
        nu0, points = self._nu0, _spline_coords(x, f, lnL)
        tu, tv = (
            _eval_splines(*tab, points, None if angles else n, c)
            for tab, n in ((self._tab_u, 3), (self._tab_v, 2 * nu0))
        )
        uc, wu = tu[:, 1], tu[:, 2] * numpy.sqrt(x * (1.0 - f))
        with numpy.errstate(all="ignore"):
            pos = numpy.where(wu > 0.0, numpy.clip((u - uc) / wu, -1.0, 1.0), 0.0)
        cheb = numpy.cos(numpy.arange(nu0) * numpy.arccos(pos)[:, None])
        jz, wv = numpy.einsum("ij,ijk->ki", cheb, tv[:, : 2 * nu0].reshape(-1, nu0, 2))
        wv = wv * numpy.sqrt(x * f)
        out[:3, idx] = tu[:, 0] * wu**2, L, jz * wv**2
        out[9:, idx] = uc - wu, uc + wu, 0.5 * numpy.pi - wv, d
        if not angles:
            return out
        # the derivatives with respect to the labels of the parts of the generating
        # function S from the two librations, and of the actions
        series = numpy.einsum(
            "ij,ijk->ik", cheb, tv[:, 2 * nu0 :].reshape(len(x), nu0, -1)
        )
        nseries = 3 if self._rules is None else 5
        dSu, dJu = _libration(tu[:, 3:], nseries, uc - u, wu, pu, -(d**2), 1)
        dSv, dJv = _libration(series, nseries, 0.5 * numpy.pi - v, wv, pv, d**2, 2)
        dS = dSu + dSv
        if self._rules is None:
            # (the last integrand is also that of I_3)
            dE = (1.0, 0.0)
        else:
            dE = self._dE(x, lnL)
            dE = (dE[0], dE[1] / numpy.fabs(L))
            # S at fixed (R, z) also changes because u and v depend on delta
            sh, sn = numpy.sinh(u), numpy.sin(v)
            dSdd = (sn * numpy.cos(v) * pv - sh * numpy.cosh(u) * pu) / (
                (sh**2 + sn**2) * d
            )
            dd = _eval_splines(*self._tab_model, points, None, c).T[3:]
            dd[2] /= x
            dS = dS[:3] + dd * (dS[3] + dSdd)
            dJu, dJv = (dJ[:3] + dd * dJ[3] for dJ in (dJu, dJv))
        # the derivatives of the first and third label with respect to J_R and J_z, and
        # with respect to L_z at constant (J_R, J_z)
        det = dJu[0] * dJv[2] - dJu[2] * dJv[0]
        dR = numpy.array([dJv[2], -dJv[0]]) / det
        dz = numpy.array([-dJu[2], dJu[0]]) / det
        dL = -dJu[1] * dR - dJv[1] * dz
        sign = numpy.sign(L)
        out[3:6, idx] = dE[0] * dR[0], sign * (dE[0] * dL[0] + dE[1]), dE[0] * dz[0]
        out[6:9, idx] = numpy.array(
            [
                dS[0] * dR[0] + dS[2] * dR[1],
                phi[idx] + sign * (dS[0] * dL[0] + dS[1] + dS[2] * dL[1]),
                dS[0] * dz[0] + dS[2] * dz[1] + 0.5 * numpy.pi,
            ]
        ) % (2.0 * numpy.pi)
        return out


def _spline_coords(x, f, lnL):
    """The coordinates (s, psi, ln(L)) of the tables"""
    return numpy.stack([numpy.sqrt(x), numpy.arcsin(numpy.sqrt(f)), lnL], axis=1)


def _libration(series, n, y, w, p, c, step):
    """The integrals of n integrands up to a point of a libration with y = w cos(chi) and p
    = kappa w sin(chi) and over the libration divided by 2 pi (the derivatives of the
    generating function and of the action); series has the coefficients of cos(m step chi)
    of the integrands, the last of which is c / kappa"""
    series = series.reshape((len(y), n, -1)).T
    w = numpy.maximum(w, 1e-100)
    # from the coordinate, and then also from the momentum, without which the phase is
    # not precise close to the turning points
    cosx = numpy.clip(y / w, -1.0, 1.0)
    chi = numpy.arctan2(numpy.copysign(numpy.sqrt(1.0 - cosx**2), p), cosx)
    for _ in range(3):
        kappainv = polyval(numpy.exp(1j * step * chi), series[:, -1], tensor=False)
        chi = numpy.arctan2(p * kappainv.real / c, y)
    chi = chi % (2.0 * numpy.pi)
    sines = series[1:] / (step * numpy.arange(1, len(series)))[:, None, None]
    z = numpy.exp(1j * step * chi)
    return series[0] * chi + (z * polyval(z, sines, tensor=False)).imag, series[0]


def _eval_splines(knots, coefs, x, n, c):
    """The first n tensor-product splines (all for None) at the points x (N,3)"""
    n = coefs.shape[-1] if n is None else n
    if not (c and _ext_loaded):
        return interpolate.NdBSpline(knots, coefs[..., :n], _DEGREE)(x)
    flags = ("C_CONTIGUOUS", "WRITEABLE")
    double = ndpointer(dtype=numpy.float64, flags=flags)
    integer = ndpointer(dtype=numpy.int32, flags=flags)
    func = _lib.actionAngleStaeckelTables_eval
    func.restype = None
    func.argtypes = [
        ctypes.c_int,
        double,
        ctypes.c_int,
        integer,
        double,
        ctypes.c_int,
        ctypes.c_int,
        double,
        double,
    ]
    out = numpy.empty((len(x), n))
    func(
        len(x),
        numpy.require(x, dtype=numpy.float64, requirements=flags),
        _DEGREE,
        numpy.array(coefs.shape[:3], dtype=numpy.int32),
        numpy.concatenate(knots),
        coefs.shape[-1],
        n,
        coefs,
        out,
    )
    return out

###############################################################################
#   actionAngle: a Python module to calculate  actions, angles, and frequencies
#
#      class: actionAngleStaeckelTriaxial
#
#             Staeckel approximation for the actions in triaxial potentials
#             (Sanders & Binney 2015, MNRAS 447, 2479)
#
#      methods:
#             __call__: returns (jr,lz,jz) = (J_lambda,J_mu,J_nu)
#             actionsFreqs: returns (jr,lz,jz,Or,Op,Oz)
#             actionsFreqsAngles: returns (jr,lz,jz,Or,Op,Oz,ar,ap,az)
#             EccZmaxRperiRap: returns (e,zmax,rperi,rap)
#             orbit_class: returns the orbit class
#
#      function: estimateDeltaStaeckelTriaxial: estimates delta1 and delta2
#
###############################################################################
# Notation: with Dy = delta2^2 and Dx = delta1^2 + delta2^2, the ellipsoidal
# coordinates 0 <= nu <= Dy <= mu <= Dx <= lambda are the eigenvalues of
# x x^T + diag(Dx,Dy,0). They are represented by (u,p,q) through
#
#   lambda = Dx + delta1^2 sinh^2 u, mu = Dy + delta1^2 sin^2 p, nu = Dy sin^2 q
#
# in which the motion is regular at the foci and the symmetry planes:
#
#   p_u^2 = 2 G(lambda)/lambda, p_p^2 = -2 G(mu)/mu, p_q^2 = 2 G(nu)/(Dx-nu)
#
# with G(tau) = E tau^2 - a tau + b + f(tau) in a Staeckel potential.
import functools

import numpy

from ..backend import (
    bucket_size,
    coerce_coords,
    concretely_true,
    device_of,
    get_namespace,
    is_backend_array,
    name_of_namespace,
    use,
)
from ..backend._coerce import cotangent_cut, lazy_cond, map_row_chunks
from ..backend._input import _lift_param
from ..backend._namespaces import (
    as_numpy,
    as_numpy_constant,
    has_concrete_truth_value,
    like,
    namespace_from_arrays,
    param_grad_array,
    requires_backend_grad,
    stop_gradient,
    under_trace,
    untraceable_setup,
)
from ..backend.optimize import bisect_root, brentq, iterate_to_fixed_point
from ..potential import CompositePotential
from ..potential.Potential import (
    PotentialError,
    _accepts_node_array,
    _check_potential_list_and_deprecate,
    _evaluatePotentials,
)
from ..util import conversion
from ..util.conversion import actionAngle_physical_input
from .actionAngle import UnboundError, actionAngle

# smallest focal length used: the axisymmetric limit delta1 -> 0 is approached
# as delta1^2, while the ellipsoidal coordinates degenerate at delta1 = 0
_MIN_DELTA = 1e-4
# scan for turning points: steps between a point and the symmetry plane, and
# size and number of the outward steps in u (~ln r) before an orbit is unbound
_NSCAN = 24
_USTEP = 0.1
_NUSTEP = 250
_NBISECT = 52
# orders for the integrals that are not converged at the given order, the size
# of the last Legendre coefficients relative to the first at which they are (the
# relative error of the integral is about its square)
_ORDERS = (64, 256, 1024)
_TAIL = 1e-4
# angle by which orbits in the planes x=0 and y=0 are tilted: those that cross
# a focal curve are on the boundary between two orbit classes
_TILT = 1e-4
# on jax/torch: outward steps taken with one evaluation, and the largest number
# of quadrature nodes of one evaluation above the given order
_BLOCK = 25
_MAXNODES = 2**20
_CLASSES = numpy.array(
    [
        ["short-axis tube", "outer long-axis tube"],
        ["box", "inner long-axis tube"],
    ]
)


def _expand(arr, x):
    """arr, with a trailing axis if x has a quadrature axis"""
    return arr if x.ndim == 1 else arr[:, None]


def _root(xp, a):
    """sqrt(max(a,0)), on jax/torch with derivative zero where a <= 0"""
    if xp is numpy:
        return numpy.sqrt(numpy.maximum(a, 0.0))
    positive = a > 0.0
    return xp.where(positive, xp.sqrt(xp.where(positive, a, 1.0)), 0.0)


def _floor(xp, a, lowest):
    """a, but at least the number lowest"""
    return xp.where(a > lowest, a, lowest)


def _held(t):
    """t, or a tuple, list, or dict of arrays, without derivatives"""
    if isinstance(t, dict):
        return {k: _held(v) for k, v in t.items()}
    if isinstance(t, (tuple, list)):
        return tuple(_held(v) for v in t)
    return stop_gradient(t) if is_backend_array(t) else t


class actionAngleStaeckelTriaxial(actionAngle):
    """Action-angle formalism for triaxial potentials using the Staeckel approximation of Sanders & Binney (2015)

    The potential must be static and symmetric about the planes x=0, y=0, and z=0, with x the long, y the intermediate, and z the short axis. Use RotateAndTiltWrapperPotential for a potential with its axes in another order. The actions are those along the ellipsoidal coordinates (lambda,mu,nu), returned in that order. For tubes around the short axis they are the radial action, the angular momentum around the z axis (with its sign), and the vertical action, that is, the triaxial versions of the (jr,lz,jz) of actionAngleStaeckel:

    ====================  ======================  ======================  ======================
    Orbit class           first (jr)              second (lz)             third (jz)
    ====================  ======================  ======================  ======================
    box                   oscillation in x        oscillation in y        oscillation in z
    short-axis tube       radial                  rotation around z       oscillation in z
    inner long-axis tube  oscillation in x        radial                  rotation around x
    outer long-axis tube  radial                  oscillation in x        rotation around x
    ====================  ======================  ======================  ======================

    All actions are 1/(2 pi) times the integral over a full cycle. The radial action therefore jumps by a factor of two where a box turns into a tube.
    """

    def __init__(self, *args, **kwargs):
        """
        Initialize an actionAngleStaeckelTriaxial object.

        Parameters
        ----------
        pot : potential or a combined potential formed using addition (pot1+pot2+…) (3D)
            The potential; must be static and symmetric about the planes x=0, y=0, and z=0.
        delta1 : float, numpy.ndarray, or Quantity
            Focal length of the ellipsoidal coordinate system in the (x,y) plane (Delta_1 of Sanders & Binney 2015); zero in the axisymmetric limit. An array gives each phase-space point its own.
        delta2 : float, numpy.ndarray, or Quantity
            Focal length of the ellipsoidal coordinate system in the (y,z) plane (Delta_2 of Sanders & Binney 2015); the delta of actionAngleStaeckel in the axisymmetric limit. An array gives each phase-space point its own.
        order : int, optional
            Number of points to use in the Gauss-Legendre numerical integration of the actions. Default is 20. Integrals that are not converged automatically use more points; these are mainly those of orbits close to the boundary between two orbit classes.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - delta1 and delta2 smaller than 1e-4 (in internal units) are set to 1e-4.
        - 2026-12-21 - Started - Bovy (UofT).
        """
        actionAngle.__init__(self, ro=kwargs.get("ro", None), vo=kwargs.get("vo", None))
        if not "pot" in kwargs:
            raise OSError("Must specify pot= for actionAngleStaeckelTriaxial")
        self._pot = _check_potential_list_and_deprecate(kwargs["pot"])
        if not ("delta1" in kwargs and "delta2" in kwargs):
            raise OSError(
                "Must specify delta1= and delta2= for actionAngleStaeckelTriaxial"
            )
        self._delta1 = conversion.parse_length(kwargs["delta1"], ro=self._ro)
        self._delta2 = conversion.parse_length(kwargs["delta2"], ro=self._ro)
        self._order = kwargs.get("order", 20)
        self._vectorized = _vectorizes(self._pot)
        self._check_symmetry()
        # Check the units
        self._check_consistent_units()
        return None

    def _check_symmetry(self):
        """Raise an error for a potential without the required symmetry"""
        if param_grad_array(self._pot) is not None:
            # (no values to check under a trace)
            return None
        param = _lift_param(self._pot)
        xp = get_namespace() if param is None else namespace_from_arrays((param,))
        signs = numpy.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]])
        for xyz in ([0.7, 0.4, 0.3], [2.1, 1.7, 0.9]):
            x, y, z = coerce_coords(xp, *(signs * numpy.array(xyz)).T)
            pots = as_numpy(self._potential(x, y, z))
            later = as_numpy(self._potential(x, y, z, t=1.234))
            if numpy.any(
                numpy.fabs(numpy.append(pots, later) - pots[0])
                > 1e-8 * numpy.fabs(pots[0])
            ):
                raise PotentialError(
                    "actionAngleStaeckelTriaxial requires a static potential "
                    "that is symmetric about the planes x=0, y=0, and z=0"
                )
        return None

    def _potential(self, x, y, z, t=0.0):
        """The potential at arrays of Cartesian positions"""
        xp = get_namespace(x, y, z)
        if xp is not numpy:
            # (off the z axis, where phi has no derivative)
            x = xp.where((x == 0.0) & (y == 0.0), 1e-150, x)
        R, phi = xp.hypot(x, y), xp.arctan2(y, x)
        if xp is not numpy:
            # (wrappers take 1D arrays)
            R1, z1, phi1 = (xp.reshape(a, (-1,)) for a in (R, z, phi))
            out = _evaluatePotentials(self._pot, R1, z1, phi=phi1, t=t)
            return xp.reshape(out, R.shape)
        # (as_numpy: a parameter of the potential may be a jax/torch array)
        if self._vectorized:
            return as_numpy(_evaluatePotentials(self._pot, R, z, phi=phi, t=t))
        return numpy.array(
            [
                as_numpy(_evaluatePotentials(self._pot, r, zz, phi=p, t=t))
                for r, zz, p in zip(R.ravel(), z.ravel(), phi.ravel())
            ]
        ).reshape(R.shape)

    def _potential_ellipsoidal(self, lam, mu, nu, s):
        """The potential at arrays of ellipsoidal positions"""
        Dx, Dy, d1 = (_expand(s[k], lam) for k in ("Dx", "Dy", "d1"))
        root = functools.partial(_root, get_namespace(lam, mu, nu))
        return self._potential(
            root((lam - Dx) * (Dx - mu) * (Dx - nu) / (d1 * Dx)),
            root((lam - Dy) * (mu - Dy) * (Dy - nu) / (d1 * Dy)),
            root(lam * mu * nu / (Dx * Dy)),
        )

    def _parse(self, args, kwargs):
        """The phase-space points and focal lengths, in internal units"""
        if len(args) == 5 or (len(args) < 3 and args[0].phasedim() in (3, 5)):
            raise OSError(
                "Must specify phi for actionAngleStaeckelTriaxial, because the "
                "potential is not axisymmetric"
            )
        self._parse_eval_args(*args)
        coords = (
            self._eval_R,
            self._eval_vR,
            self._eval_vT,
            self._eval_z,
            self._eval_vz,
            self._eval_phi,
        )
        deltas = tuple(
            conversion.parse_length(kwargs.get(name, default), ro=self._ro)
            for name, default in (("delta1", self._delta1), ("delta2", self._delta2))
        )
        # (torch.compile takes a numpy scalar for an array)
        points = coords + tuple(
            float(d) if isinstance(d, numpy.number) else d for d in deltas
        )
        if get_namespace(*points) is numpy:
            # (an Orbit in a potential with jax/torch parameters)
            param = _lift_param(self._pot)
            if param is not None:
                points = coerce_coords(
                    namespace_from_arrays((param,)), *points, device=device_of(param)
                )
        return points

    def _setup(self, args, kwargs):
        """The ellipsoidal coordinates, their momenta, and the functions
        G(tau) of every phase-space point"""
        points = self._parse(args, kwargs)
        xp = get_namespace(*points)
        if xp is numpy:
            R, vR, vT, z, vz, phi = numpy.broadcast_arrays(
                *(
                    numpy.atleast_1d(numpy.asarray(a, dtype="float64"))
                    for a in points[:6]
                )
            )
            d1, Dy = (
                numpy.broadcast_to(numpy.maximum(d, _MIN_DELTA) ** 2.0, R.shape)
                for d in points[6:]
            )
        else:
            points = coerce_coords(xp, *points)
            dtype = points[0].dtype
            R, vR, vT, z, vz, phi, d1, Dy = xp.broadcast_arrays(
                *(xp.reshape(xp.astype(a, xp.float64), (-1,)) for a in points)
            )
            d1, Dy = (_floor(xp, d, _MIN_DELTA) ** 2.0 for d in (d1, Dy))
        Dx = d1 + Dy
        c, s = xp.cos(phi), xp.sin(phi)
        x = xp.stack([R * c, R * s, z])
        v = xp.stack([vR * c - vT * s, vR * s + vT * c, vz])
        # reflect to the octant x,y,z >= 0
        signs = xp.where(x < 0.0, -1.0, 1.0)
        x, v = x * signs, v * signs
        # tilt orbits in the planes y=0 and x=0 (and along z)
        in_x, in_y = (
            (x[k] <= _TILT * xp.sum(x, axis=0))
            & (xp.abs(v[k]) <= _TILT * xp.sum(xp.abs(v), axis=0))
            for k in range(2)
        )

        def tilt(w):
            w1 = xp.where(in_y, _TILT * xp.where(in_x, w[2], w[0]), w[1])
            w0 = xp.where(in_x, _TILT * xp.where(in_y, w[2], w1), w[0])
            return xp.stack([w0, w1, w[2]])

        x, v = tilt(x), tilt(v)
        L = [[x[i] * x[j] for j in range(3)] for i in range(3)]
        L[0][0] = L[0][0] + Dx
        L[1][1] = L[1][1] + Dy
        ev = xp.linalg.eigvalsh(
            xp.stack([xp.stack(row, axis=-1) for row in L], axis=-2)
        )
        nu, mu, lam = ev[:, 0], ev[:, 1], ev[:, 2]
        # distances to the foci: the smaller of each pair from the product of
        # the two, which keeps its relative accuracy near the symmetry planes
        if xp is numpy:
            lamx, mux = _split(lam - Dx, Dx - mu, x[0] ** 2.0 * d1 * Dx / (Dx - nu))
            muy, nuy = _split(mu - Dy, Dy - nu, x[1] ** 2.0 * d1 * Dy / (lam - Dy))
            u = numpy.arcsinh(numpy.sqrt(lamx / d1))
            p = numpy.arctan2(numpy.sqrt(muy), numpy.sqrt(mux))
            rnuy = numpy.sqrt(nuy)
        else:
            rlamx, rmux = _split_roots(
                xp, lam - Dx, Dx - mu, x[0] * xp.sqrt(d1 * Dx / (Dx - nu))
            )
            rmuy, rnuy = _split_roots(
                xp, mu - Dy, Dy - nu, x[1] * xp.sqrt(d1 * Dy / (lam - Dy))
            )
            u, p = xp.arcsinh(rlamx / xp.sqrt(d1)), xp.arctan2(rmuy, rmux)
        q = xp.arctan2(x[2] * xp.sqrt(Dx * Dy / (lam * mu)), rnuy)
        s = {"Dx": Dx, "Dy": Dy, "d1": d1, "signs": signs, "coords": (u, p, q)}
        if xp is not numpy:
            s["dtype"] = dtype
        lam, mu, nu = (_tau(k, s["coords"][k], s) for k in range(3))
        # momenta v . dx/d(u,p,q)
        su, cu, sp, cp = xp.sinh(u), xp.cosh(u), xp.sin(p), xp.cos(p)
        sq, cq, rd1 = xp.sin(q), xp.cos(q), xp.sqrt(d1)
        f, g = xp.sqrt((Dx - nu) / Dx), xp.sqrt(lam * mu / Dx)
        pu = (
            v[0] * rd1 * cu * cp * f
            + v[1] * rd1 * su * sp * cq
            + v[2] * sq * g * d1 * su * cu / lam
        )
        pp = (
            -v[0] * rd1 * su * sp * f
            + v[1] * rd1 * cu * cp * cq
            + v[2] * sq * g * d1 * sp * cp / mu
        )
        pq = (
            -v[0] * rd1 * su * cp * Dy * sq * cq / (Dx * f)
            - v[1] * rd1 * cu * sp * sq
            + v[2] * cq * g
        )
        s["momenta"] = (pu, pp, pq)
        v2 = xp.sum(v**2.0, axis=0)
        vLv = xp.sum(x * v, axis=0) ** 2.0 + Dx * v[0] ** 2.0 + Dy * v[1] ** 2.0
        E = v2 / 2.0 + self._potential(*x)
        s["G"] = self._separate(E, (lam, mu, nu), v2, vLv, s)
        # (used by every integral: see cotangent_cut)
        cut = functools.partial(cotangent_cut, xp)
        s.update({key: cut(s[key]) for key in ("Dx", "Dy", "d1")})
        s["coords"] = tuple(map(cut, s["coords"]))
        s["G"] = [tuple(map(cut, G)) for G in s["G"]]
        return s

    def _separate(self, E, taus, v2, vLv, s):
        """The parameters of the three functions G(tau): the profile of the potential along each
        coordinate at fixed reference values of the other two (nu=0 for lambda
        and mu, as in the axisymmetric actionAngleStaeckel, otherwise those of
        the point), and the constants from the phase-space point"""
        lam, mu, nu = taus
        zero = 0.0 * lam
        pu, pp, pq = s["momenta"]
        out = []
        # tau at the point, the coordinate m whose reference is that of the
        # point, the third coordinate n and its reference, G at the point
        for k, (tau0, m, n, ref, G0) in enumerate(
            (
                (lam, mu, nu, zero, pu**2.0 * lam / 2.0),
                (mu, lam, nu, zero, -(pp**2.0) * mu / 2.0),
                (nu, lam, mu, mu, pq**2.0 * (s["Dx"] - nu) / 2.0),
            )
        ):
            Phi0 = self._profile(k, tau0, m, ref, s)
            a = E * (tau0 + m) - (tau0 - ref) * Phi0 - (vLv - n * v2) / 2.0
            F0 = (tau0 - m) * (tau0 - ref) * Phi0

            out.append((E, a, F0, tau0, m, ref, G0))
        return out

    def _profile(self, k, tau, m, ref, s):
        """The potential along coordinate k at fixed values of the other two"""
        xp = get_namespace(tau)
        m, ref = (xp.broadcast_to(_expand(a, tau), tau.shape) for a in (m, ref))
        order = ((tau, m, ref), (m, tau, ref), (m, ref, tau))[k]
        return self._potential_ellipsoidal(*order, s)

    def _momentum2(self, k, x, s):
        """The squared momentum of u, p, or q for k = 0, 1, or 2"""
        t = _tau(k, x, s)
        E, a, F0, tau0, m, ref, G0 = (_expand(arr, t) for arr in s["G"][k])
        F = (t - m) * (t - ref) * self._profile(k, t, s["G"][k][4], s["G"][k][5], s)
        G = E * (t**2.0 - tau0**2.0) - a * (t - tau0) - (F - F0) + G0
        weight = 2.0 / (t, -t, _expand(s["Dx"], t) - t)[k]
        return weight * G

    def _limits(self, s):
        """The range of each coordinate in the octant and whether it reaches
        the symmetry planes: [(qmin, qmax, at_min, at_max) for u, p, q]"""
        xp = get_namespace(s["Dx"])
        if xp is not numpy:
            return self._bk_limits(xp, s)
        out = []
        for k in range(3):
            func = lambda t, k=k: self._momentum2(k, t, s)
            x0 = s["coords"][k]
            qmin, at_min = _turning_point(func, x0, numpy.zeros_like(x0))
            if k == 0:
                far = x0 + _USTEP
                for _ in range(_NUSTEP):
                    inside = func(far) >= 0.0
                    if not numpy.any(inside):
                        break
                    far = numpy.where(inside, far + _USTEP, far)
                else:
                    raise UnboundError("Orbit seems to be unbound")
            else:
                far = numpy.full_like(x0, numpy.pi / 2.0)
            qmax, at_max = _turning_point(func, x0, far)
            out.append((qmin, qmax, at_min, at_max & (k > 0)))
        return out

    def _bk_limits(self, xp, s):
        """_limits on jax/torch: each scan is one evaluation, and the turning
        points carry the derivative of the implicit function that they are"""
        out, sh = [], _held(s)
        for k in range(3):
            func = lambda t, k=k: self._momentum2(k, t, s)
            held = lambda t, k=k: self._momentum2(k, t, sh)
            x0 = sh["coords"][k]
            qmin, at_min = _bk_turning_point(xp, func, held, x0, 0.0 * x0)
            if k == 0:
                steps = like(x0, _USTEP * numpy.arange(_BLOCK))

                def step(state):  # (the outermost point so far, whether outside)
                    pts = state[0][:, None] + steps
                    allowed = held(pts) >= 0.0
                    any_out, first = _first(xp, ~allowed, pts)
                    far = xp.where(any_out, first, state[0] + _USTEP * _BLOCK)
                    more = state[1] == 0.0
                    return stop_gradient(
                        xp.stack(
                            [
                                xp.where(more, far, state[0]),
                                xp.where(more, xp.where(any_out, 1.0, 0.0), 1.0),
                            ]
                        )
                    )

                far, found = iterate_to_fixed_point(
                    step,
                    xp.stack([x0 + _USTEP, 0.0 * x0]),
                    _NUSTEP // _BLOCK,
                    done=lambda state: xp.all(state[1] > 0.0),
                )
                bound = found > 0.0
                if has_concrete_truth_value(xp.all(bound)) and not xp.all(bound):
                    raise UnboundError("Orbit seems to be unbound")
                s["bound"] = bound
            else:
                far = 0.0 * x0 + numpy.pi / 2.0
            qmax, at_max = _bk_turning_point(xp, func, held, x0, far)
            qmin, qmax = cotangent_cut(xp, qmin), cotangent_cut(xp, qmax)
            out.append((qmin, qmax, at_min, at_max & (k > 0)))
        return out

    def _bk_output(self, xp, s, out):
        """The output on jax/torch: nan for unbound orbits, which can only
        raise an error where their values are known"""
        return tuple(
            xp.astype(
                o
                if concretely_true(xp.all(s["bound"]))
                else xp.where(s["bound"], o, numpy.nan),
                s["dtype"],
            )
            for o in out
        )

    def _evaluate(self, *args, **kwargs):
        """
        Evaluate the actions (jr,lz,jz) = (J_lambda,J_mu,J_nu).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        delta1: float, numpy.ndarray, or Quantity, optional
            can be used to override the object-wide focal length delta1; can also be an array with length N to allow different delta1 for different phase-space points
        delta2: float, numpy.ndarray, or Quantity, optional
            same for delta2
        order: int, optional
            number of points to use in the Gauss-Legendre numerical integration of the actions

        Returns
        -------
        tuple
            (jr,lz,jz); see the documentation of the class for their meaning for each orbit class

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)
        """
        return self._integrate(args, kwargs)

    def _integrate(self, args, kwargs):
        """The actions"""
        s = self._setup(args, kwargs)
        xp = get_namespace(s["Dx"])
        order = min(kwargs.get("order", self._order), _ORDERS[-1])
        sx, sy, sz = s["signs"]
        actions = []
        for k, (qmin, qmax, at_min, at_max) in enumerate(self._limits(s)):
            rot, plane = at_min & at_max, at_min | at_max
            # y = q, or pi/2-q for a libration about q = pi/2, is
            # center + ampl sin(psi), or psi for a rotation
            mirror = at_max & ~at_min
            center = xp.where(plane, 0.0, (qmin + qmax) / 2.0)
            ampl = xp.where(plane, qmax - qmin, (qmax - qmin) / 2.0)
            # the integrals over a half (radial) or quarter period in psi
            start = xp.where(plane, 0.0, -numpy.pi / 2.0)
            period = xp.where(plane, 1.0, 2.0) * numpy.pi / 2.0

            motion = {"rot": rot, "mirror": mirror, "center": center, "ampl": ampl}

            def integrals(psi1, psi2, k=k, motion=motion):
                """Increase the order for the points that are not converged"""
                out = numpy.empty((len(psi1), 1))
                todo = numpy.arange(len(psi1))
                for n in (order,) + tuple(n for n in _ORDERS if n > order):
                    sub = {key: s[key][todo] for key in ("Dx", "Dy", "d1")}
                    sub["G"] = {k: tuple(arr[todo] for arr in s["G"][k])}
                    out[todo], converged = self._quadrature(
                        k,
                        psi1[todo],
                        psi2[todo],
                        n,
                        {key: arr[todo] for key, arr in motion.items()},
                        sub,
                    )
                    todo = todo[~converged]
                    if len(todo) == 0:
                        break
                return out

            norm = 1.0 / period
            if xp is not numpy:
                integrals = functools.partial(
                    self._bk_integrals, xp, k, order=order, motion=motion, s=s
                )
            action = norm * integrals(start, start + period)[:, 0]
            # sign of the rotation of tubes
            sense = (1.0, sx * sy, sy * sz)[k] * s["momenta"][k]
            actions.append(xp.where(rot & (sense < 0.0), -1.0, 1.0) * action)
        out = tuple(actions)
        return out if xp is numpy else self._bk_output(xp, s, out)

    def _bk_integrals(self, xp, k, psi1, psi2, order, motion, s):
        """The integrals of _quadrature on jax/torch, with the order increased
        for the points that are not converged: only these are evaluated again
        where they are known; under a trace all are, if there are any"""
        names, G = ("Dx", "Dy", "d1"), s["G"][k]
        rows = (*(s[n] for n in names), *G, *motion.values())
        rows = (psi1, psi2, *rows)

        def quadrature(n):
            def f(*rows):
                psi1, psi2, *rest = (cotangent_cut(xp, a) for a in rows)
                sub = dict(zip(names, rest[:3]))
                sub["G"] = {k: rest[3 : 3 + len(G)]}
                return self._quadrature(
                    k, psi1, psi2, n, dict(zip(motion, rest[3 + len(G) :])), sub
                )

            return f

        orders = (order,) + tuple(n for n in _ORDERS if n > order)
        jax = name_of_namespace(xp) == "jax"

        def refine(ii, out, converged):
            if ii == len(orders):
                return out
            f, step = quadrature(orders[ii]), max(1, _MAXNODES // orders[ii])

            def more():
                if has_concrete_truth_value(xp.all(converged)):
                    todo = numpy.flatnonzero(~as_numpy_constant(converged))
                    # (eager jax compiles every operation for every new shape)
                    m = bucket_size(len(todo)) if jax else len(todo)
                    back = numpy.zeros(len(converged), dtype=int)
                    back[todo] = numpy.arange(len(todo))
                    todo = numpy.pad(todo, (0, m - len(todo)), mode="edge")
                    todo, back = like(psi1, todo, back)
                    new = map_row_chunks(
                        xp, f, tuple(xp.take(a, todo, axis=0) for a in rows), step
                    )
                    new = tuple(xp.take(a, back, axis=0) for a in new)
                else:
                    new = map_row_chunks(xp, f, rows, step)
                return refine(
                    ii + 1,
                    xp.where(converged[:, None], out, new[0]),
                    converged | new[1],
                )

            return lazy_cond(xp, xp.all(converged), lambda: out * 1.0, more)

        return refine(1, *quadrature(order)(*rows))

    @untraceable_setup
    def _EccZmaxRperiRap(self, *args, **kwargs):
        """
        Evaluate the eccentricity, maximum height above the plane, peri- and apocenter in the Staeckel approximation.

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        delta1, delta2: optional
            override the object-wide values, as for __call__

        Returns
        -------
        tuple
            (e,zmax,rperi,rap)

        Notes
        -----
        - rperi and rap are the smallest and largest distance from the center that a non-resonant orbit reaches after a long time; for a box orbit rperi=0 and e=1.
        - 2026-12-22 - Written - Bovy (UofT)
        """
        s = self._setup(args, kwargs)
        xp = get_namespace(s["Dx"])
        limits = self._limits(s)
        limits = xp.stack([xp.stack([lim[ii] for lim in limits]) for ii in range(2)])
        # r^2 = lambda+mu+nu-Dx-Dy and z^2 = lambda mu nu/(Dx Dy) increase with
        # each coordinate, and orbits fill the range of all three
        u, p, q = (limits[:, k] for k in range(3))
        r2 = (
            s["d1"] * (xp.sinh(u) ** 2.0 + xp.sin(p) ** 2.0)
            + s["Dy"] * xp.sin(q) ** 2.0
        )
        rperi, rap = _root(xp, r2[0]), _root(xp, r2[1])
        lam, mu = (_tau(k, limits[1, k], s) for k in range(2))
        zmax = xp.sqrt(lam * mu / s["Dx"]) * xp.sin(q[1])
        out = ((rap - rperi) / (rap + rperi), zmax, rperi, rap)
        return out if xp is numpy else self._bk_output(xp, s, out)

    def _quadrature(self, k, psi1, psi2, order, motion, s):
        """The integral of the momentum between two phases with a given order,
        and whether it is converged"""
        xp = get_namespace(psi1)
        glx, glw, tail1, tail2 = like(psi1, *_legendre(order))
        wide = lambda arr: arr[:, None]
        rot, center, ampl = (wide(motion[key]) for key in ("rot", "center", "ampl"))
        half = wide(psi2 - psi1) / 2.0
        psi = wide(psi1) + half * (1.0 + glx)
        sin, cos = xp.sin(psi), xp.abs(xp.cos(psi))
        y = xp.where(rot, psi, center + ampl * sin)
        cos = xp.where(rot, 1.0, cos)
        q = _unmirror(y, motion["mirror"])
        mom2 = self._momentum2(k, q, s)
        integrand = xp.stack([_root(xp, mom2) * cos * xp.where(rot, 1.0, ampl)])
        out = xp.sum(glw * integrand, axis=-1)
        tail = xp.abs(xp.sum(tail1 * integrand, axis=-1)) + xp.abs(
            xp.sum(tail2 * integrand, axis=-1)
        )
        converged = xp.all(tail <= _TAIL * xp.abs(out), axis=0)
        return (half * out.T, converged)

    @actionAngle_physical_input
    def orbit_class(self, *args, **kwargs):
        """
        Determine the orbit class in the Staeckel approximation.

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        delta1: float, numpy.ndarray, or Quantity, optional
            can be used to override the object-wide focal length delta1; can also be an array with length N to allow different delta1 for different phase-space points
        delta2: float, numpy.ndarray, or Quantity, optional
            same for delta2

        Returns
        -------
        numpy.ndarray
            array of 'box', 'short-axis tube', 'inner long-axis tube', or 'outer long-axis tube'

        Notes
        -----
        - The class is that of the point: along an orbit close to the boundary between two classes, it can change in a potential that is not a Staeckel potential.
        - 2026-12-21 - Written - Bovy (UofT)
        """
        points = self._parse(args, kwargs)
        kwargs = {**kwargs, "delta1": points[6], "delta2": points[7]}
        # (numpy positions do not mix with jax/torch parameters)
        if (
            not under_trace(*points)
            and not requires_backend_grad(*points)
            and param_grad_array(self._pot, any_backend=True) is None
        ):
            points = tuple(as_numpy(p) for p in points)
            kwargs.update(delta1=points[6], delta2=points[7])
            with use("numpy", force=True):
                return self._orbit_class(points[:6], kwargs)
        return self._orbit_class(points[:6], kwargs)

    def _orbit_class(self, args, kwargs):
        """The classes of points whose values are known"""
        s = self._setup(args, kwargs)
        limits = self._limits(s)
        return _CLASSES[
            as_numpy_constant(limits[0][2]).astype(int),
            as_numpy_constant(limits[2][3]).astype(int),
        ]


def _vectorizes(pot):
    """Whether a potential, and any that it wraps, takes arrays of positions"""
    return all(
        _accepts_node_array(p, "_evaluate")
        and (not hasattr(p, "_pot") or _vectorizes(p._pot))
        for p in (pot if isinstance(pot, CompositePotential) else [pot])
    )


def _unmirror(y, mirror):
    """q from y = q or pi/2-q"""
    return get_namespace(y).where(_expand(mirror, y), numpy.pi / 2.0 - y, y)


def _split(a, b, product):
    """a >= 0 and b >= 0 with the smaller one computed from their product"""
    a, b = numpy.maximum(a, 0.0), numpy.maximum(b, 0.0)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        ratio_a, ratio_b = product / b, product / a
    return (
        numpy.where((a >= b) | (b == 0.0), a, ratio_a),
        numpy.where((a >= b) & (a > 0.0), ratio_b, b),
    )


def _split_roots(xp, a, b, product):
    """The square roots of a >= 0 and b >= 0 with the smaller one computed from
    the product of the roots, which has a derivative where it is zero"""
    larger = a >= b
    big = xp.sqrt(xp.where(larger, a, b))
    small = product / big
    return xp.where(larger, big, small), xp.where(larger, small, big)


def _tau(k, x, s):
    """lambda(u), mu(p), or nu(q) for k = 0, 1, or 2"""
    xp = get_namespace(x)
    Dx, Dy, d1 = (_expand(s[key], x) for key in ("Dx", "Dy", "d1"))
    if k == 0:
        return Dx + d1 * xp.sinh(x) ** 2.0
    elif k == 1:
        return Dy + d1 * xp.sin(x) ** 2.0
    return Dy * xp.sin(x) ** 2.0


@functools.lru_cache(maxsize=16)
def _legendre(order):
    """Nodes and weights of the Gauss-Legendre quadrature, and the weights for
    the last two Legendre coefficients of the integrand"""
    x, w = numpy.polynomial.legendre.leggauss(order)
    # P_{n-1} from the weights and P_{n-2} from the recurrence with P_n = 0
    P1 = numpy.sqrt(2.0 * (1.0 - x**2.0) / w) / order
    P1[order - 2 :: -2] *= -1.0
    P2 = (2.0 * order - 1.0) / max(order - 1.0, 1.0) * x * P1
    return x, w, (2.0 * order - 1.0) * w * P1, (2.0 * order - 3.0) * w * P2


def _turning_point(func, x0, end):
    """The first zero of func (>= 0 at x0) between x0 and end: (zero, False),
    or (end, True) where there is none"""
    inside, outside = x0, end
    found = numpy.zeros(x0.shape, dtype=bool)
    for ii in range(1, _NSCAN + 1):
        x = end if ii == _NSCAN else x0 + (end - x0) * ii / _NSCAN
        negative = (func(x) < 0.0) & ~found
        outside = numpy.where(negative, x, outside)
        found = found | negative
        inside = numpy.where(found, inside, x)
    for _ in range(_NBISECT):
        mid = (inside + outside) / 2.0
        negative = func(mid) < 0.0
        inside, outside = (
            numpy.where(negative, inside, mid),
            numpy.where(negative, mid, outside),
        )
    return numpy.where(found, inside, end), ~found


def _first(xp, mask, pts):
    """Whether any of the mask along the last axis holds and the first point
    at which it does (the first point if none does)"""
    first = xp.argmax(xp.where(mask, 1, 0), axis=-1)
    ii = like(pts, numpy.arange(pts.shape[-1]))
    return xp.any(mask, axis=-1), xp.sum(
        xp.where(ii == first[:, None], pts, 0.0), axis=-1
    )


def _bk_turning_point(xp, func, held, x0, end):
    """_turning_point on jax/torch, with the implicit derivative of the zero of
    func; held is func without derivatives"""
    frac = like(x0, numpy.arange(_NSCAN + 1) / _NSCAN)
    pts = x0[:, None] + (end - x0)[:, None] * frac
    pts = xp.concat([pts[:, :-1], end[:, None]], axis=1)
    found, outside = _first(xp, held(pts[:, 1:]) < 0.0, pts[:, 1:])
    inside = xp.where(found, outside - (end - x0) / _NSCAN, x0)
    outside = xp.where(found, outside, end)
    inside, outside = stop_gradient(inside), stop_gradient(outside)

    def bracketed(x):  # (rounding may make held negative at the inner end)
        val = held(x) if x.ndim == 1 else held(x.T).T
        return xp.where(x == inside, 1.0, val)

    zero = bisect_root(
        bracketed, inside, outside, xp, xtol=1e-16, maxiter=_NBISECT, stacked=True
    )
    # the derivative (its bracket is ordered: the guess is clipped to it)
    lo, hi = xp.minimum(inside, outside), xp.maximum(inside, outside)
    zero = brentq(
        # (without a zero, the slope of func can be zero as well)
        lambda x: xp.where(found, func(x), x - inside),
        lo,
        hi,
        guess=stop_gradient(zero),
        newton_steps=0,
    )
    return xp.where(found, zero, end), ~found

###############################################################################
#   galpy.lensing.projection: line-of-sight projections of a galpy potential
#   that give its gravitational-lensing properties
#
#   Notation, signs, and derivations follow chapter 15 ("Gravitational
#   lensing") of Bovy, "Dynamics and Astrophysics of Galaxies"
#   (galaxiesbook.org); docstrings refer to its sections.
#
#   This is the generic, slow-but-general path: every quantity is obtained by
#   quadrature along the line of sight, for any potential that implements
#   the density, the forces, and the second derivatives. It is the reference
#   that faster, potential-specific paths are tested against.
#
#   Conventions:
#
#     * The line of sight is the z axis of the potential and the lens plane
#       is its (x,y) plane. To view a galaxy from another direction, orient
#       it with RotateAndTiltWrapperPotential (inclination, sky_pa, ... or
#       zvec); no second rotation convention is defined here.
#     * Everything is in galpy's internal units and no factor of the speed of
#       light or of the angular-diameter distances is applied: these
#       functions return pure projections of the potential.
#
#   Quadrature. All integrals are of the form int_{-inf}^{inf} dz f(x,y,z)
#   at fixed lens-plane position, with R = sqrt(x^2+y^2). Along z, f is
#   smooth through z=0, varies on the scale R (where r=sqrt(R^2+z^2) starts
#   to grow) and on the intrinsic scales of the potential, and decays as a
#   power law at large |z|: as the density itself for the surface density,
#   and as z^-3 (finite mass) or z^-2 (isothermal) for the transverse forces
#   and second derivatives. Each half line is integrated with fixed-order
#   Gauss-Legendre quadrature after the substitution that galpy already
#   uses for its semi-infinite integrals (the t = 1/s^2-1 map of
#   EllipsoidalPotential), with R as the scale:
#
#       z = +/- R (1/u^2 - 1) ,   0 < u <= 1 ,
#
#   with n nodes in u for each half line (2n in total). The nodes and
#   weights are fixed, so the integrand is evaluated in a single vectorized
#   call for all positions and all nodes.
#
#   Accuracy with the default n=400, measured against n=3200 and relative
#   to the integral of |f|, for the surface density (the forces are
#   smoother along the line of sight and do as well or better, except
#   where noted):
#
#     * NFW, Plummer, and Miyamoto-Nagai (seen face-on) with scales within
#       a factor of 1000 of R: < 1e-9, mostly < 1e-12;
#     * R much smaller than the scale radius a: for a cored (Plummer)
#       model < 1e-12 at R = 1e-3 a, 3e-7 at R = 1e-6 a, and 7e-3 at
#       R = 1e-8 a; for NFW < 1e-12 at R = 1e-6 a and 7e-5 (1e-4 for the
#       force) at R = 1e-8 a;
#     * a thin disk of thickness b seen face-on: 2e-10 at R = 1000 b,
#       4e-3 at R = 1e4 b;
#     * a thin disk at an inclination, where the line of sight crosses the
#       disk plane far from z=0 (Miyamoto-Nagai with scale length a and
#       b = 0.1 a, at 63 degrees, 0.2 rad from the line of nodes):
#
#           R = 1 a:    7e-9 (n=200), 2e-13 (400)
#           R = 2.5 a:  4e-3 (n=200), 2e-6 (400), 3e-12 (800)
#           R = 10 a:   0.9 (n=200),  2e-3 (400), 5e-3 (800)
#           R = 30 a:   9 (n=200),    0.5 (400),  0.3 (800)
#
#       and 2e-9, 8e-6, and 2e-5 for the radial force at R = 2.5, 10, and
#       30 a with n=400. Far out the convergence is slow and not monotonic.
#
#   So the rule above with the default n is NOT sufficient for thin disks
#   at an inclination beyond a few scale lengths, for thin disks at
#   R > 1000 times their thickness, or within 1e-6 of a core radius. All
#   of these cases fail the check described next.
#
#   Second rule. Positions that fail the check are integrated again with
#   nodes that are spread in ln |z|, s = +/- sinh(75 u^2), with 2n nodes on
#   each side (_log_line_rule), and that result is used where its own
#   estimate is the smaller one. This is for R far below the scales of the
#   model, where the first rule has almost no nodes at |z| of order those
#   scales. Measured with the default n for Plummer, NFW, Hernquist,
#   Burkert, Miyamoto-Nagai, and a cored logarithmic halo: < 2e-10 from
#   R = 1e-6 to 1e-20 scale radii, without a warning. The nodes end at
#   |z| = R sinh(75) = 2e32 R; the share of the integrand in the last tenth
#   of the rule is added to the estimate, so a model that has not decayed
#   by then gives the warning (a Plummer model from R = 1e-25 core radii;
#   the result is wrong from 1e-30). Thin disks at an inclination remain
#   unresolved far out and warn: increase n and check the convergence.
#
#   Components. Each component of a combined potential is integrated on
#   its own, with its own choice of rule and its own estimate, relative to
#   its own integral; the results are added and the estimate of a position
#   is the largest among the components. In the sum, a component that both
#   rules miss leaves an estimate that looks converged, because the rules
#   agree on the rest: a thin disk (thickness 1e-6 to 0.3 scale lengths)
#   in a halo was missed without a warning in about 5% of random cases,
#   with errors up to 100%, and in none when integrated per component
#   (surface density; measured, 12000 cases,
#   R = 1e-8 to 100). For the deflection and the Hessian a few such cases
#   remain, nearly edge-on disks thinner than 1e-4 scale lengths: of 3500
#   cases (R = 1e-5 to 100), 12 deflections are wrong by more than 1e-6
#   without a warning (largest 3e-4) and 18 Hessians (largest 4e-6).
#   The number of evaluations of the first rule is unchanged. A sum inside
#   a wrapper is one component and does not have this protection.
#
#   Error estimate. Gauss-Legendre rules of different order share no nodes,
#   so the integrals are also computed with n/2 nodes (half as many
#   evaluations again). A galpyWarning that gives the largest relative
#   difference between the two and the number of positions affected is
#   issued when the difference exceeds 1e-6 at any position. The
#   difference is the error of the rule with n/2 nodes; the error of the
#   returned result is smaller by orders of magnitude once the rule is
#   converging (measured: a difference of 1e-6 goes with an error < 1e-8,
#   mostly < 1e-11), but of the same order when it is not (measured for
#   the inclined disk above: between 0.25 and 2 times the difference).
#   The difference of a function that is integrated (the radial force and
#   the torque for the deflection; these and the three second derivatives
#   for the Hessian) is relative to the integral of its own absolute value,
#   but it only counts when it exceeds 1e-14 (rounding noise is 1e-16; see
#   _NOISE_FLOOR; 1e-6 in single precision) of the largest such integral among the functions, after
#   division by the power of R that gives them the same dimension: a
#   function that is zero up to rounding has no converged digits. The
#   result of the first rule is compared with the rules of n/2 and of n/3
#   nodes, because next to a symmetry axis of an inclined disk the torque
#   is small without being noise and on the axis it is zero, so that only
#   the radial force can show a failure, and its rules with n and n/2
#   nodes can agree by accident. Measured for 900 inclined Miyamoto-Nagai
#   disks (a=1, b=1e-3 to 0.5, R=2 to 100):
#   deflection errors above 1e-6 without a warning at 7 positions on an
#   axis (largest 1e-5; 4 and 1.7e-6 when rounding noise still triggered
#   warnings, 56 of 442 of which were for results right to 1e-9), none
#   from 1e-7 rad off the axis (largest 1e-7; 2 and 9e-6 before). This is the case for the
#   derivatives with respect to the azimuth of a potential that is
#   axisymmetric around the line of sight but computes them numerically (a
#   TriaxialNFWPotential with b=1 seen face-on), for which the Hessian was
#   otherwise flagged with differences of 6% to 17% while correct to the
#   accuracy of the potential's own quadrature. (Measuring every function
#   against the largest integral instead removes warnings that are needed:
#   for thin inclined disks a small function is sometimes the only one
#   whose two rules disagree; 1 of 33 wrong deflections in 150 cases lost
#   its warning that way.)
#
#   The lensing potential. The difference of the projected potential between
#   a position and the reference position is the integral of the deflection
#   along a path in the lens plane: along the circle through the reference
#   position to the azimuth of the position, then radially. Each of the two
#   legs is integrated with a Clenshaw-Curtis rule of npath + 1 nodes
#   (default 33), which contains the rule of npath / 2 + 1 nodes, so that
#   the difference between the two costs no evaluations. A leg for which the
#   difference exceeds 1e-6 of the integral of the size of the deflection
#   along the path is bisected, and so on for each half, up to 8 times; a
#   galpyWarning is issued for the positions that are then still above the
#   tolerance. Without bisection, the deflection is evaluated 66 times for a
#   position, and the error measured for an inclined thick disk and for a
#   perfect ellipsoid (Miyamoto-Nagai a=0.5, b=0.3 at 63 degrees; axis
#   ratios 1:0.3:0.2) is 2e-12 of the largest value (1e-7 for the rule with
#   17 nodes, which is what the difference measures). A thin disk seen
#   edge-on changes the deflection across its plane within its thickness,
#   which one panel does not resolve: for a singular isothermal halo plus a
#   Miyamoto-Nagai disk (a=0.4; 60% and 40% of the radial force at R=1)
#   seen edge-on, the largest error at 48 positions at radii 0.2 to 3.2 is,
#   with one panel for each leg, 3e-3 (b=0.04), 6e-3 (b=0.012), and 7e-3
#   (b=0.004) of the largest value, above 1e-6 at 22 of the positions; with
#   the bisections, 4e-8, 1e-7, and 4e-8, for 150, 201, and 242 evaluations
#   for a position on average. The difference is the error of the rule with
#   half the nodes: it overestimates the error by orders of magnitude for a
#   smooth integrand, but only by about a factor of ten where the bisections
#   were needed.
#
#   Under a jax or torch trace (jit, vmap) there are no values to compare in
#   Python: the second line-of-sight rule and the bisections of the path are
#   then chosen in the compiled function (up to 16 panels for each leg), but
#   no warning is issued.
###############################################################################
import functools
import operator
import warnings

import numpy

from ..backend import (
    as_backend_constant,
    as_numpy,
    coerce_coords,
    get_namespace,
    has_concrete_truth_value,
    is_backend_array,
)
from ..backend._coerce import lazy_cond, map_row_chunks
from ..backend._namespaces import (
    add_at,
    as_numpy_constant,
    bucket_size,
    name_of_namespace,
    pad_edge,
    stop_gradient,
    under_trace,
    untraceable_setup,
)
from ..backend.optimize import iterate_to_fixed_point
from ..backend.quadrature import gauss_legendre_01
from ..potential import (
    evaluateDensities,
    evaluatephi2derivs,
    evaluatephitorques,
    evaluateR2derivs,
    evaluateRforces,
    evaluateRphiderivs,
    flatten,
)
from ..potential.Potential import _pot_data_namespace
from ..util import conversion, galpyWarning

_DEFAULT_N = 400
_DEFAULT_RMIN = 1e-8
# Warn when a rule with fewer nodes (see _CHECK_DIVISORS) differs by more than this
_HALF_RULE_TOL = 1e-6
_DEFAULT_NPATH = 32
# Path integral of the lensing potential: a panel of the path is bisected
# when its two rules differ by more than _HALF_RULE_TOL, at most this often
_PATH_MAX_BISECTIONS = 8
_PATH_TRACED_PANELS = 16  # for each leg, under a jax or torch trace
# Power p of R such that f / R^p has the dimension of a second derivative of
# the potential, for the functions f that are integrated together for the
# deflection and the Hessian: their line-of-sight integrals are compared on
# one scale (see estimate in _los_integrate)
_R_POWERS = {
    evaluateRforces: 1,
    evaluatephitorques: 2,
    evaluateR2derivs: 0,
    evaluatephi2derivs: 2,
    evaluateRphiderivs: 1,
}
# A difference between two rules does not count when it is below this
# fraction of the largest integral of the absolute value among the functions
# integrated together (measured rounding noise of such differences: 1e-16;
# the tolerance itself in single precision)
_NOISE_FLOOR = 1e-14
# The result of the first rule with n nodes is compared with those of the
# rules with n divided by each of these: with half the nodes alone, two
# rules that are both wrong can agree by accident
_CHECK_DIVISORS = (2, 3)
# Second rule of the line-of-sight integral, for positions at which the
# first is not converged: nodes out to |z| = R sinh(_LOG_RULE_RANGE), and the
# part of the rule (in u) whose share of the integral of the absolute value
# of the integrand has to be below the tolerance for the cut to be harmless
_LOG_RULE_RANGE = 75.0
_LOG_RULE_RANGE_F32 = 40.0  # single precision: powers of |z| overflow later
_LOG_RULE_TAIL = 0.9


@untraceable_setup
@functools.lru_cache(maxsize=32)  # fixed per n: once, not per call
def _whole_line_rule(n):
    """
    Nodes and weights of a Gauss-Legendre rule for the real line, with the substitution s = +/- (1/u^2 - 1) on each half line.

    Parameters
    ----------
    n : int
        Number of Gauss-Legendre nodes on each half line.

    Returns
    -------
    tuple of numpy.ndarray
        (nodes, weights), each of length 2n, such that int_{-inf}^{inf} ds f(s) ~ sum(weights * f(nodes)) for a function f that varies on a scale of order unity around zero.

    Notes
    -----
    - 2026-12-21 - Written, with the substitution of EllipsoidalPotential - Bovy (UofT)

    """
    us, ws = gauss_legendre_01(n)
    ss = 1.0 / us**2.0 - 1.0
    ws = 2.0 * ws / us**3.0
    nodes = numpy.concatenate((-ss, ss))
    weights = numpy.concatenate((ws, ws))
    # Cached and shared between calls: read-only
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return (nodes, weights)


@untraceable_setup
@functools.lru_cache(maxsize=32)
def _log_line_rule(n, cut=_LOG_RULE_RANGE):
    """
    Nodes and weights of a Gauss-Legendre rule for the line of sight with nodes spaced evenly in ln |s| far from zero, s = +/- sinh(T u^2) on each side.

    Parameters
    ----------
    n : int
        Number of Gauss-Legendre nodes on each side.
    cut : float, optional
        T, the end of the rule (default: _LOG_RULE_RANGE).

    Returns
    -------
    tuple of numpy.ndarray
        (nodes, weights, tail): nodes and weights of length 2n such that int ds f(s) ~ sum(weights * f(nodes)) over |s| < sinh(T) and a boolean array that marks the nodes with u > _LOG_RULE_TAIL.

    Notes
    -----
    For a position at a projected radius R far below the scale a of a model the integrand varies at |z| of order R and again at |z| of order a, and decays beyond that. In tau = asinh(z / R) these are tau of order 1 and ln(2 a / R). The rule of _whole_line_rule, s = 1/u^2 - 1, has almost no nodes at s of order a / R when that is large. With tau = T u^2 the nodes are dense near z = 0 (as u^2) and evenly spread in ln z beyond; T = 75 leaves 29 e-folds beyond a for R = 1e-20 a. The integral is cut at sinh(T): the nodes marked as tail tell whether the integrand has decayed by then.

    - 2026-12-22 - Written - Bovy (UofT)

    """
    us, ws = gauss_legendre_01(n)
    tau = cut * us**2.0
    ss = numpy.sinh(tau)
    ws = 2.0 * cut * us * ws * numpy.cosh(tau)
    out = (
        numpy.concatenate((-ss, ss)),
        numpy.concatenate((ws, ws)),
        numpy.concatenate((us, us)) > _LOG_RULE_TAIL,
    )
    # Cached and shared between calls: read-only
    for array in out:
        array.setflags(write=False)
    return out


def _evaluate_on_nodes(func, Pot, R, z, phi, t):
    # Evaluate func for arrays; potentials that only accept scalars (those
    # that raise galpy's "do not accept array inputs" error) are evaluated
    # one point at a time
    xp = get_namespace(R)
    try:
        out = func(Pot, R, z, phi=phi, t=t, use_physical=False)
    except TypeError as e:
        if "do not accept array inputs" not in str(e):
            raise
        out = [
            func(Pot, tR, tz, phi=tphi, t=t, use_physical=False)
            for tR, tz, tphi in zip(R, z, phi)
        ]
        out = numpy.array(out) if xp is numpy else xp.stack(out)
    if xp is not numpy and not is_backend_array(out):
        out = as_backend_constant(xp, out, R)
    # broadcast_to: e.g., the torque of an axisymmetric potential is a scalar
    return xp.broadcast_to(out, R.shape)


def _replace_center(xp, x, y, rmin):
    # The position exactly at the center is evaluated at (rmin, 0), with a
    # warning; every other position is used as given, however close to the
    # center. Done on x and y, before any radius is formed; on a backend as a
    # constant shift, so that derivatives there are those at (rmin, 0)
    center = (stop_gradient(x) == 0.0) & (stop_gradient(y) == 0.0)
    ncenter = xp.sum(center)
    if has_concrete_truth_value(ncenter > 0):
        if not ncenter > 0:
            return x, y
        warnings.warn(
            f"galpy.lensing: {int(ncenter)} position(s) exactly at the center evaluated at (x,y) = (rmin,0) with rmin = {float(as_numpy_constant(rmin)):g} instead; the result there is not defined for a singular model",
            galpyWarning,
        )
    if xp is numpy:
        return numpy.where(center, rmin, x), y
    return x + xp.where(center, rmin * xp.ones_like(x), xp.zeros_like(x)), y


def _los_integrate(xp, funcs, Pot, x, y, t, n, rmin):
    """
    Integrate functions of (R,z,phi,t) of a potential along the line of sight (the z axis) at lens-plane positions (x,y).

    Parameters
    ----------
    xp : module
        Array namespace of x and y.
    funcs : list of callable
        Functions with signature func(Pot,R,z,phi=,t=,use_physical=) to integrate, e.g., galpy.potential.evaluateRforces.
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…).
    x, y : array
        Lens-plane positions, arrays of the same shape.
    t : float
        Time.
    n : int
        Number of quadrature nodes on each side of z=0.
    rmin : float
        The position at the center, x = y = 0, is evaluated at (rmin, 0).

    Returns
    -------
    tuple
        (list with the integral of each function with the shape of x, R, phi) where R and phi are the polar coordinates at which the integrals were evaluated.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    if n < 2:
        raise ValueError(
            "galpy.lensing: n must be at least 2 (the convergence check uses n//2 and n//3 nodes)"
        )
    x, y = _replace_center(xp, x, y, rmin)
    R, phi = xp.sqrt(x**2.0 + y**2.0), xp.arctan2(y, x)

    def integrate(pot, R, phi, nodes, weights):
        # (copies, because the stored nodes are read-only)
        nodes, weights = (
            v if xp is numpy else as_backend_constant(xp, numpy.array(v), R)
            for v in (nodes, weights)
        )
        # Positions along the leading axes, nodes along the last axis
        Rn = R[..., None] + 0.0 * nodes
        phin = phi[..., None] + 0.0 * nodes
        zn = R[..., None] * nodes
        wn = R[..., None] * weights
        flat = [xp.reshape(v, (-1,)) for v in (Rn, zn, phin)]
        return [
            wn * xp.reshape(_evaluate_on_nodes(func, pot, *flat, t), zn.shape)
            for func in funcs
        ]

    def significant(integrands, R):
        # For each function, whether a quantity of its integrand matters:
        # relative to the largest integral of |f| among the functions,
        # after division by the power of R that makes them commensurate
        # (see _R_POWERS), it has to exceed _NOISE_FLOOR. A function that
        # is zero up to rounding (a derivative with respect to phi of a
        # potential that is axisymmetric around the line of sight but
        # computes it numerically) has no converged digits relative to
        # itself and does not need any. The floor is that of rounding
        # noise and no higher: a function that is small because of a
        # symmetry (the torque next to a symmetry axis of an inclined
        # disk) can be the only one that shows that the rule has failed
        factors = [stop_gradient(R) ** -float(_R_POWERS.get(func, 0)) for func in funcs]
        floor = _NOISE_FLOOR
        if xp is not numpy and xp.finfo(R.dtype).bits == 32:
            floor = _HALF_RULE_TOL
        floor = floor * functools.reduce(
            xp.maximum,
            [
                factor * xp.sum(xp.abs(full), axis=-1)
                for factor, full in zip(factors, integrands)
            ],
        )
        return [lambda q, factor=factor: ~(factor * q <= floor) for factor in factors]

    def relative(diff, full, matters):
        # Relative to the integral of |f|; zero when the integrand is zero
        # or the difference does not matter
        norm = xp.sum(xp.abs(full), axis=-1)
        return xp.where(matters(diff), diff, xp.zeros_like(diff)) / xp.where(
            norm > 0.0, norm, xp.ones_like(norm)
        )

    def estimate(integrands, coarser, R):
        # Largest difference with the rules of fewer nodes among the
        # functions, relative to the integral of |f|
        return functools.reduce(
            xp.maximum,
            [
                relative(
                    xp.abs(xp.sum(full, axis=-1) - xp.sum(fewer, axis=-1)),
                    full,
                    matters,
                )
                for coarse in coarser
                for matters, full, fewer in zip(
                    significant(integrands, R), integrands, coarse
                )
            ],
        )

    def first_rule(pot, R, phi):
        # Nodes on the scale of R (see _whole_line_rule); the estimate is
        # the difference with fewer nodes (see _CHECK_DIVISORS)
        full = integrate(pot, R, phi, *_whole_line_rule(n))
        fewer = [
            integrate(
                pot,
                *map(stop_gradient, (R, phi)),
                *_whole_line_rule(max(n // divisor, 1)),
            )
            for divisor in _CHECK_DIVISORS
        ]
        return (
            tuple(xp.sum(integrand, axis=-1) for integrand in full),
            stop_gradient(estimate([stop_gradient(f) for f in full], fewer, R)),
        )

    def second_rule(pot, R, phi):
        # Nodes spread in ln |z|, for a model with a scale far beyond R
        # (see _log_line_rule): 2n nodes, whose estimate from n nodes is
        # then that of the result, to which the share of the part of the
        # integrand next to the cut is added (compared with half the nodes
        # only: a third of them is too few for this rule where it is
        # accurate, e.g., 2e-6 far inside the core of a Plummer sphere whose
        # result is good to 1e-10)
        cut = _LOG_RULE_RANGE
        if xp is not numpy and xp.finfo(R.dtype).bits == 32:
            cut = _LOG_RULE_RANGE_F32
        nodes, weights, tail = _log_line_rule(2 * n, cut)
        tail = as_backend_constant(xp, 1.0 * tail, R)
        full = integrate(pot, R, phi, nodes, weights)
        half = integrate(
            pot, *map(stop_gradient, (R, phi)), *_log_line_rule(n, cut)[:2]
        )
        values = [stop_gradient(f) for f in full]
        diff = functools.reduce(
            xp.maximum,
            [
                relative(xp.sum(xp.abs(f) * tail, axis=-1), f, matters)
                for matters, f in zip(significant(values, R), values)
            ],
            estimate(values, [half], R),
        )
        return tuple(xp.sum(f, axis=-1) for f in full), stop_gradient(diff)

    def choose(use, second, first):
        return tuple(xp.where(use, b, a) for a, b in zip(first, second))

    def component(pot):
        out, diff = first_rule(pot, R, phi)
        # A position has failed unless its estimate is within the tolerance
        # (so also when the estimate is not finite)
        bad = ~(diff <= _HALF_RULE_TOL)

        # The second rule for those positions. One choice for each position,
        # the same for all functions integrated together: the second rule
        # where its estimate is finite and the smaller one (or the first is
        # not finite)
        def with_second(other, otherdiff):
            use = bad & xp.isfinite(otherdiff) & ~(otherdiff >= diff)
            return (*choose(use, other, out), xp.where(use, otherdiff, diff))

        if has_concrete_truth_value(xp.any(bad)):
            if not xp.any(bad):
                return out, diff
            isbad = as_numpy(bad)
            index = numpy.flatnonzero(isbad)
            other, otherdiff = second_rule(
                pot, *(xp.reshape(v, (-1,))[index] for v in (R, phi))
            )
            # Back to all positions; the others get a value that is not used
            back = numpy.zeros(isbad.shape, dtype=int)
            back[isbad] = numpy.arange(len(index))
            *out, diff = with_second([v[back] for v in other], otherdiff[back])
        else:
            # Traced: at all positions, but only when any has failed
            *out, diff = lazy_cond(
                xp,
                xp.any(bad),
                lambda: with_second(*second_rule(pot, R, phi)),
                lambda: (*out, diff),
            )
        return out, diff

    # Each component of a combined potential on its own, with its own choice
    # of rule and its own estimate, relative to its own integral: in the sum,
    # a component that both rules miss (a thin disk in a halo) leaves an
    # estimate that looks converged, because the rules agree on the rest.
    # The estimate of a position is the largest among the components
    outs, diffs = zip(*(component(pot) for pot in flatten(Pot)))
    out = [functools.reduce(operator.add, parts) for parts in zip(*outs)]
    if not all(has_concrete_truth_value(xp.any(diff > 0.0)) for diff in diffs):
        return out, R, phi  # traced: no values to check
    diffs = [as_numpy(diff) for diff in diffs]
    diff = functools.reduce(
        numpy.maximum, [numpy.where(numpy.isfinite(d), d, numpy.inf) for d in diffs]
    )
    nbad = numpy.sum(~(diff <= _HALF_RULE_TOL))
    maxdiff = numpy.amax(diff, initial=0.0)
    if nbad > 0:
        warnings.warn(
            f"galpy.lensing: the line-of-sight quadrature is not converged at {nbad} of {diff.size} positions: using a half or a third of the nodes changes the result by up to {maxdiff:.1e} (for each component of the potential, relative to the integral of the absolute value of its integrand; tolerance {_HALF_RULE_TOL:.0e}). The error of the result is smaller than this when the quadrature is converging, but of the same order when it is not; increase n",
            galpyWarning,
        )
    return out, R, phi


def _split_components(Pot, method):
    """
    Split a potential into the components that have a fast lensing implementation and the rest.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…).
    method : None or str
        None: components that are ellipsoidal potentials, or spherical potentials with the density of one that has a closed-form projection, use galpy.lensing.ellipsoidal; "los": all components use the line-of-sight projection; "ellipsoidal": all components must be of the former kind.

    Returns
    -------
    tuple
        (list of the components for galpy.lensing.ellipsoidal, as returned by its _as_ellipsoidal; the remaining potential or None when nothing remains).

    Notes
    -----
    The choice is by the class of each component only. Wrapped potentials (e.g., an ellipsoidal potential inside RotateAndTiltWrapperPotential) are not ellipsoidal components.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    if method == "los":
        return [], Pot
    if method is not None and method != "ellipsoidal":
        raise ValueError(
            f"galpy.lensing: method must be None, 'los', or 'ellipsoidal', not {method!r}"
        )
    # Here rather than at the top: ellipsoidal imports from this module
    from .ellipsoidal import _as_ellipsoidal

    # flatten returns a single potential or a combination; both iterate
    # over their components
    components = list(flatten(Pot))
    forms = [_as_ellipsoidal(pot) for pot in components]
    fast = [form for form in forms if form is not None]
    rest = [pot for pot, form in zip(components, forms) if form is None]
    if method == "ellipsoidal" and len(rest) > 0:
        raise TypeError(
            "galpy.lensing: method='ellipsoidal' requires every component to be an EllipsoidalPotential (e.g., TriaxialNFWPotential) that is not wrapped, or an NFWPotential, HernquistPotential, JaffePotential, or PowerSphericalPotential with 1 < alpha < 3; other components: "
            + ", ".join(type(pot).__name__ for pot in rest)
        )
    if len(rest) == 0:
        return fast, None
    return fast, rest[0] if len(rest) == 1 else functools.reduce(operator.add, rest)


def _ellipsoidal_kwargs(rmin, nu=None, n_ellipsoidal=None):
    # Only what was given, so that the defaults remain those of ellipsoidal
    kwargs = {"rmin": rmin}
    if nu is not None:
        kwargs["nu"] = nu
    if n_ellipsoidal is not None:
        kwargs["n"] = n_ellipsoidal
    return kwargs


def _physical_output(*quantities, name):
    """
    Decorator that turns a function with output in internal units into the public function with galpy's handling of physical output.

    Parameters
    ----------
    *quantities : str
        Quantity of galpy.util.conversion.physical_conversion of the output, or of each element of a tuple output.
    name : str
        Name of the public function.

    Returns
    -------
    function
        Decorator. The decorated function takes the potential as its first argument and the additional keywords use_physical and quantity; ro and vo are also passed on to the function, which uses them to convert inputs with units.

    Notes
    -----
    The computations of this module are in undecorated functions (with a leading underscore) that call each other, so that no intermediate result is converted. The conversion itself is that of galpy.util.conversion.physical_conversion.

    - 2026-12-21 - Written - Bovy (UofT)

    """

    # The conversions are built once, not at every call; each returns its
    # second argument, converted
    converters = tuple(
        conversion.physical_conversion(quantity)(lambda obj, out, **kw: out)
        for quantity in quantities
    )

    def wrapper(func):
        @functools.wraps(func)
        def wrapped(Pot, *args, **kwargs):
            phys = {
                key: kwargs.pop(key)
                for key in ("use_physical", "quantity")
                if key in kwargs
            }
            phys.update(
                {
                    key: kwargs[key]
                    for key in ("ro", "vo")
                    if kwargs.get(key) is not None
                }
            )
            out = func(Pot, *args, **kwargs)
            converted = tuple(
                convert(Pot, o, **phys)
                for convert, o in zip(
                    converters, out if isinstance(out, tuple) else (out,)
                )
            )
            return converted if isinstance(out, tuple) else converted[0]

        wrapped.__name__ = wrapped.__qualname__ = name
        return wrapped

    return wrapper


def _parse_lengths(Pot, *lengths, ro=None, vo=None):
    """
    Convert lengths that may be astropy Quantities to internal units.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential that sets the default ro and vo.
    *lengths : float, numpy.ndarray, or Quantity
        Lengths; those without units are in internal units and returned as they are.
    ro : float or Quantity, optional
        Distance scale in kpc (default: that of Pot).
    vo : float or Quantity, optional
        Velocity scale in km/s (default: that of Pot).

    Returns
    -------
    tuple
        The lengths in internal units.

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)

    """
    phys = conversion.get_physical(Pot)
    ro = phys["ro"] if ro is None else conversion.parse_length_kpc(ro)
    vo = phys["vo"] if vo is None else conversion.parse_velocity_kms(vo)
    # Only Quantities: parse_length does not accept, e.g., lists
    return tuple(
        conversion.parse_length(length, ro=ro, vo=vo)
        if conversion._APY_LOADED and isinstance(length, conversion.units.Quantity)
        else length
        for length in lengths
    )


def _parse_xy(Pot, x, y, *others):
    # The namespace (that of x, y, and others or of backend parameters of Pot),
    # the positions broadcast against each other, and whether they are scalars
    xp = _pot_data_namespace((Pot,), x, y, *others)
    if xp is numpy:
        x, y = numpy.asarray(x, dtype="float64"), numpy.asarray(y, dtype="float64")
    else:
        x, y = coerce_coords(xp, x, y)
    x, y = xp.broadcast_arrays(x, y)
    return xp, x, y, xp is numpy and x.ndim == 0


def _surface_density(
    Pot,
    x,
    y,
    t=0.0,
    n=_DEFAULT_N,
    rmin=_DEFAULT_RMIN,
    method=None,
    n_ellipsoidal=None,
    ro=None,
    vo=None,
):
    r"""
    Surface density of a potential projected along the line of sight (the z axis).

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); orient it relative to the line of sight with RotateAndTiltWrapperPotential.
    x, y : float, array, or Quantity
        Lens-plane position(s), lengths in the lens plane, in internal units or as Quantities with units of length (can be arrays that broadcast against each other).
    t : float, optional
        Time (default: 0.0).
    n : int, optional
        Number of line-of-sight quadrature nodes on each side of z=0 (default: 400); a larger n is needed for thin disks seen at an inclination, see the header of ``galpy/lensing/projection.py``.
    rmin : float or Quantity, optional
        The position exactly at the center, x = y = 0, is evaluated at (rmin, 0) instead (default: 1e-8), so that the result there is finite for a singular model (for which the direction of the deflection at the center is then arbitrary); every other position is used as given, however close to the center.
    method : str, optional
        None (default): components that are ellipsoidal potentials (EllipsoidalPotential instances such as TriaxialNFWPotential, not wrapped) or spherical potentials with the density of one that has a closed-form projection (NFWPotential, HernquistPotential, JaffePotential, and PowerSphericalPotential with 1 < alpha < 3) are computed with the fast and exact-to-quadrature expressions of ``galpy.lensing.ellipsoidal`` and all other components with the line-of-sight projection; "los": the line-of-sight projection for all components; "ellipsoidal": ``galpy.lensing.ellipsoidal`` for all components, raising a TypeError when a component is not one of these. The choice only depends on the class of each component. Convergence of the quadratures is checked for each component separately, whichever of the two it uses, relative to its own integral, so the relative error of a sum of components of opposite sign that nearly cancel can be larger than that of its parts. The components are those of the sum that is given: a sum inside a wrapper is one component.
    n_ellipsoidal : int, optional
        Number of nodes of the line-of-sight integral of the density for ellipsoidal components without a closed-form projection (default: that of ``galpy.lensing.ellipsoidal``); ``n`` only affects the components that use the line-of-sight projection.
    ro : float or Quantity, optional
        Distance scale for translation into internal units (default: that of the potential).
    vo : float or Quantity, optional
        Velocity scale for translation into internal units (default: that of the potential).

    Returns
    -------
    float or numpy.ndarray
        Surface density in internal units.

    Notes
    -----
    Output in physical units. When ro and vo are set for the potential (or given as keywords), the output is in physical units, Msun/pc^2, as a float or as a Quantity when galpy's astropy-units setting is on, as for galpy's potentials; ``use_physical=False`` gives internal units.

    Computes

    .. math::

        \Sigma(x,y) = \int_{-\infty}^{\infty} \mathrm{d}z\,\rho(x,y,z)\,,

    the surface density that sets the convergence :math:`\kappa = \Sigma/\Sigma_\mathrm{crit}` (galaxiesbook.org, Sec. 15.2.3, "The critical surface density"). The line-of-sight integral is computed with fixed-order Gauss-Legendre quadrature; see the header of ``galpy/lensing/projection.py``.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    x, y, rmin = _parse_lengths(Pot, x, y, rmin, ro=ro, vo=vo)
    xp, x, y, scalar = _parse_xy(Pot, x, y, t)
    # Once here, so that a sum of components warns once
    x, y = _replace_center(xp, x, y, rmin)
    fast, Pot = _split_components(Pot, method)
    sigma = xp.zeros_like(x)
    if Pot is not None:
        (los,), _, _ = _los_integrate(xp, [evaluateDensities], Pot, x, y, t, n, rmin)
        sigma = sigma + los
    if len(fast) > 0:
        from . import ellipsoidal

        for pot in fast:
            sigma = sigma + ellipsoidal._surface_density(
                pot, x, y, **_ellipsoidal_kwargs(rmin, None, n_ellipsoidal)
            )
    return sigma[()] if scalar else sigma


def _deflection(
    Pot,
    x,
    y,
    t=0.0,
    n=_DEFAULT_N,
    rmin=_DEFAULT_RMIN,
    method=None,
    nu=None,
    n_ellipsoidal=None,
    ro=None,
    vo=None,
):
    r"""
    Deflection of a light ray by a potential, in internal units and without the factor of the speed of light: twice the line-of-sight integral of the transverse gradient of the potential.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); orient it relative to the line of sight with RotateAndTiltWrapperPotential.
    x, y : float, array, or Quantity
        Lens-plane position(s), lengths in the lens plane, in internal units or as Quantities with units of length (can be arrays that broadcast against each other).
    t : float, optional
        Time (default: 0.0).
    n : int, optional
        Number of line-of-sight quadrature nodes on each side of z=0 (default: 400); a larger n is needed for thin disks seen at an inclination, see the header of ``galpy/lensing/projection.py``.
    rmin : float or Quantity, optional
        The position exactly at the center, x = y = 0, is evaluated at (rmin, 0) instead (default: 1e-8), so that the result there is finite for a singular model (for which the direction of the deflection at the center is then arbitrary); every other position is used as given, however close to the center.
    method : str, optional
        None (default): components that are ellipsoidal potentials (EllipsoidalPotential instances such as TriaxialNFWPotential, not wrapped) or spherical potentials with the density of one that has a closed-form projection (NFWPotential, HernquistPotential, JaffePotential, and PowerSphericalPotential with 1 < alpha < 3) are computed with the fast and exact-to-quadrature expressions of ``galpy.lensing.ellipsoidal`` and all other components with the line-of-sight projection; "los": the line-of-sight projection for all components; "ellipsoidal": ``galpy.lensing.ellipsoidal`` for all components, raising a TypeError when a component is not one of these. The choice only depends on the class of each component. Convergence of the quadratures is checked for each component separately, whichever of the two it uses, relative to its own integral, so the relative error of a sum of components of opposite sign that nearly cancel can be larger than that of its parts. The components are those of the sum that is given: a sum inside a wrapper is one component.
    nu : int, optional
        Number of nodes of the one-dimensional integral over the surface density for ellipsoidal components (default: that of ``galpy.lensing.ellipsoidal``).
    n_ellipsoidal : int, optional
        Number of nodes of the line-of-sight integral of the density for ellipsoidal components without a closed-form projection (default: that of ``galpy.lensing.ellipsoidal``); ``n`` only affects the components that use the line-of-sight projection.
    ro : float or Quantity, optional
        Distance scale for translation into internal units (default: that of the potential).
    vo : float or Quantity, optional
        Velocity scale for translation into internal units (default: that of the potential).

    Returns
    -------
    tuple of float or numpy.ndarray
        (x component, y component) of the deflection in internal units.

    Notes
    -----
    Output in physical units. When ro and vo are set for the potential (or given as keywords), the output is in physical units, km^2/s^2, as a float or as a Quantity when galpy's astropy-units setting is on, as for galpy's potentials; ``use_physical=False`` gives internal units.

    Computes

    .. math::

        c^2\,\hat{\boldsymbol{\alpha}}(x,y) = 2\int_{-\infty}^{\infty} \mathrm{d}z\,\nabla_\perp\Phi(x,y,z)\,,

    with :math:`\nabla_\perp = (\partial/\partial x,\partial/\partial y)` (galaxiesbook.org, Sec. 15.1.1, "The deflection angle"). The deflection angle :math:`\hat{\boldsymbol{\alpha}}` follows by dividing by the square of the speed of light in internal units; it points away from the lens, such that the lens equation is :math:`\boldsymbol{\beta} = \boldsymbol{\theta}-(D_\mathrm{LS}/D_\mathrm{S})\,\hat{\boldsymbol{\alpha}}` (Sec. 15.1.2). The gradient is obtained from the potential's radial force and azimuthal torque.

    - 2026-12-21 - Written, vectorized version of the function in the book - Bovy (UofT)

    """
    x, y, rmin = _parse_lengths(Pot, x, y, rmin, ro=ro, vo=vo)
    xp, x, y, scalar = _parse_xy(Pot, x, y, t)
    # Once here, so that a sum of components warns once
    x, y = _replace_center(xp, x, y, rmin)
    fast, Pot = _split_components(Pot, method)
    ax, ay = xp.zeros_like(x), xp.zeros_like(x)
    if Pot is not None:
        (int_Rforce, int_phitorque), R, phi = _los_integrate(
            xp, [evaluateRforces, evaluatephitorques], Pot, x, y, t, n, rmin
        )
        cp, sp = xp.cos(phi), xp.sin(phi)
        ax = ax - 2.0 * (int_Rforce * cp - int_phitorque * sp / R)
        ay = ay - 2.0 * (int_Rforce * sp + int_phitorque * cp / R)
    if len(fast) > 0:
        from . import ellipsoidal

        # All ellipsoidal components in one call: Gaussians are batched
        fx, fy = ellipsoidal._deflection(
            fast, x, y, **_ellipsoidal_kwargs(rmin, nu, n_ellipsoidal)
        )
        ax, ay = ax + fx, ay + fy
    return (ax[()], ay[()]) if scalar else (ax, ay)


def _hessian(
    Pot,
    x,
    y,
    t=0.0,
    n=_DEFAULT_N,
    rmin=_DEFAULT_RMIN,
    method=None,
    nu=None,
    n_ellipsoidal=None,
    ro=None,
    vo=None,
):
    r"""
    Lens-plane Hessian of the projected potential, in internal units and without the factor of the speed of light: twice the line-of-sight integral of the transverse second derivatives of the potential.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); orient it relative to the line of sight with RotateAndTiltWrapperPotential.
    x, y : float, array, or Quantity
        Lens-plane position(s), lengths in the lens plane, in internal units or as Quantities with units of length (can be arrays that broadcast against each other).
    t : float, optional
        Time (default: 0.0).
    n : int, optional
        Number of line-of-sight quadrature nodes on each side of z=0 (default: 400); a larger n is needed for thin disks seen at an inclination, see the header of ``galpy/lensing/projection.py``.
    rmin : float or Quantity, optional
        The position exactly at the center, x = y = 0, is evaluated at (rmin, 0) instead (default: 1e-8), so that the result there is finite for a singular model (for which the direction of the deflection at the center is then arbitrary); every other position is used as given, however close to the center.
    method : str, optional
        None (default): components that are ellipsoidal potentials (EllipsoidalPotential instances such as TriaxialNFWPotential, not wrapped) or spherical potentials with the density of one that has a closed-form projection (NFWPotential, HernquistPotential, JaffePotential, and PowerSphericalPotential with 1 < alpha < 3) are computed with the fast and exact-to-quadrature expressions of ``galpy.lensing.ellipsoidal`` and all other components with the line-of-sight projection; "los": the line-of-sight projection for all components; "ellipsoidal": ``galpy.lensing.ellipsoidal`` for all components, raising a TypeError when a component is not one of these. The choice only depends on the class of each component. Convergence of the quadratures is checked for each component separately, whichever of the two it uses, relative to its own integral, so the relative error of a sum of components of opposite sign that nearly cancel can be larger than that of its parts. The components are those of the sum that is given: a sum inside a wrapper is one component.
    nu : int, optional
        Number of nodes of the one-dimensional integral over the surface density for ellipsoidal components (default: that of ``galpy.lensing.ellipsoidal``).
    n_ellipsoidal : int, optional
        Number of nodes of the line-of-sight integral of the density for ellipsoidal components without a closed-form projection (default: that of ``galpy.lensing.ellipsoidal``); ``n`` only affects the components that use the line-of-sight projection.
    ro : float or Quantity, optional
        Distance scale for translation into internal units (default: that of the potential).
    vo : float or Quantity, optional
        Velocity scale for translation into internal units (default: that of the potential).

    Returns
    -------
    tuple of float or numpy.ndarray
        (xx, xy, yy) components of the Hessian in internal units.

    Notes
    -----
    Output in physical units. When ro and vo are set for the potential (or given as keywords), the output is in physical units, km/s/Myr (a velocity squared per length), as a float or as a Quantity when galpy's astropy-units setting is on, as for galpy's potentials; ``use_physical=False`` gives internal units.

    Computes

    .. math::

        H_{ij}(x,y) = 2\int_{-\infty}^{\infty} \mathrm{d}z\,\frac{\partial^2\Phi}{\partial x_i\,\partial x_j}(x,y,z)\,,\quad x_i \in (x,y)\,,

    which is the derivative of the deflection returned by :func:`deflection` and which gives the convergence and shear of galaxiesbook.org, Sec. 15.3.3 ("Convergence and shear"): :math:`\kappa \propto (H_{xx}+H_{yy})/2`, :math:`\gamma_1 \propto (H_{xx}-H_{yy})/2`, and :math:`\gamma_2 \propto H_{xy}`. From the Poisson equation, :math:`H_{xx}+H_{yy} = 8\pi G\,\Sigma`. The second derivatives are obtained analytically from the potential's cylindrical forces and second derivatives.

    - 2026-12-21 - Written, vectorized version of the function in the book - Bovy (UofT)

    """
    x, y, rmin = _parse_lengths(Pot, x, y, rmin, ro=ro, vo=vo)
    xp, x, y, scalar = _parse_xy(Pot, x, y, t)
    # Once here, so that a sum of components warns once
    x, y = _replace_center(xp, x, y, rmin)
    fast, Pot = _split_components(Pot, method)
    hxx, hxy, hyy = xp.zeros_like(x), xp.zeros_like(x), xp.zeros_like(x)
    if Pot is not None:
        (
            (int_Rforce, int_phitorque, int_R2deriv, int_phi2deriv, int_Rphideriv),
            R,
            phi,
        ) = _los_integrate(
            xp,
            [
                evaluateRforces,
                evaluatephitorques,
                evaluateR2derivs,
                evaluatephi2derivs,
                evaluateRphiderivs,
            ],
            Pot,
            x,
            y,
            t,
            n,
            rmin,
        )
        cp, sp = xp.cos(phi), xp.sin(phi)
        cp2, sp2, cpsp = cp**2.0, sp**2.0, cp * sp
        hxx = hxx + 2.0 * (
            int_R2deriv * cp2
            - 2.0 * int_Rphideriv * cpsp / R
            + int_phi2deriv * sp2 / R**2.0
            - int_Rforce * sp2 / R
            - 2.0 * int_phitorque * cpsp / R**2.0
        )
        hyy = hyy + 2.0 * (
            int_R2deriv * sp2
            + 2.0 * int_Rphideriv * cpsp / R
            + int_phi2deriv * cp2 / R**2.0
            - int_Rforce * cp2 / R
            + 2.0 * int_phitorque * cpsp / R**2.0
        )
        hxy = hxy + 2.0 * (
            int_R2deriv * cpsp
            + int_Rphideriv * (cp2 - sp2) / R
            - int_phi2deriv * cpsp / R**2.0
            + int_Rforce * cpsp / R
            + int_phitorque * (cp2 - sp2) / R**2.0
        )
    if len(fast) > 0:
        from . import ellipsoidal

        # All ellipsoidal components in one call: Gaussians are batched
        fxx, fxy, fyy = ellipsoidal._hessian(
            fast, x, y, **_ellipsoidal_kwargs(rmin, nu, n_ellipsoidal)
        )
        hxx, hxy, hyy = hxx + fxx, hxy + fxy, hyy + fyy
    return (hxx[()], hxy[()], hyy[()]) if scalar else (hxx, hxy, hyy)


def _clenshaw_curtis(npath):
    # Nodes on [0,1] and weights of the Clenshaw-Curtis rule with npath
    # intervals (npath + 1 nodes, the extrema of the Chebyshev polynomial of
    # degree npath), and the weights of the rule with npath / 2 intervals,
    # whose nodes are every other one of these. Nodes and weights:
    # Waldvogel (2006, BIT Numerical Mathematics, 46, 195), Eqs. (2.1),
    # (2.4), and (2.5), mapped from [-1,1] to [0,1]
    def weights(N):
        j = numpy.arange(N + 1)
        k = numpy.arange(1, N // 2 + 1)
        b = numpy.where(2 * k == N, 1.0, 2.0)
        c = numpy.where((j == 0) | (j == N), 1.0, 2.0)
        return (
            c
            / N
            * (
                1.0
                - numpy.sum(
                    b
                    / (4.0 * k**2.0 - 1.0)
                    * numpy.cos(2.0 * numpy.outer(j, k) * numpy.pi / N),
                    axis=1,
                )
            )
        )

    nodes = 0.5 * (1.0 - numpy.cos(numpy.arange(npath + 1) * numpy.pi / npath))
    return nodes, 0.5 * weights(npath), 0.5 * weights(npath // 2)


def _path_integrate_traced(xp, panels, leg, index, R):
    # _path_integrate where values cannot be tested, with arrays of fixed
    # shapes: up to _PATH_TRACED_PANELS panels for each leg, of which the one
    # with the largest difference is bisected until all are converged. This
    # choice carries no derivative; the integrals over the panels do. Without a
    # warning. When no leg fails (jax.jit), only the first rule is evaluated
    npanel, nleg = _PATH_TRACED_PANELS, len(leg)
    legs = as_backend_constant(xp, leg, R)
    zero = xp.zeros_like(xp.concatenate([R, R]))
    one = zero + 1.0
    first, diff, size = panels(legs, index, zero, one)
    scale = xp.sum(xp.reshape(size, (2, -1)), axis=0)
    # The differences relative to the tolerance: a panel fails above one
    tol = _HALF_RULE_TOL * scale[index]
    slots = as_backend_constant(xp, numpy.arange(npanel), R)[:, None]

    def failure(lo, hi, diff):
        # Of the panels that can still be bisected
        can = hi - lo > 1.5 * 2.0**-_PATH_MAX_BISECTIONS
        return xp.where(can & (diff > tol), diff, xp.zeros_like(diff))

    def failed(state):
        lo, hi, diff = state[0], state[1], state[2]
        full = xp.sum(1.0 * (hi > lo), axis=0) >= npanel
        return xp.any((xp.amax(failure(lo, hi, diff), axis=0) > 0.0) & ~full)

    def bisect(state):
        lo, hi, diff = state[0], state[1], state[2]
        fail = failure(lo, hi, diff)
        used = xp.sum(1.0 * (hi > lo), axis=0)
        bad = (xp.amax(fail, axis=0) > 0.0) & (used < npanel)
        old = (slots == xp.argmax(fail, axis=0)) & bad
        new = (slots == used) & bad
        a = xp.sum(xp.where(old, lo, xp.zeros_like(lo)), axis=0)
        b = xp.sum(xp.where(old, hi, xp.zeros_like(hi)), axis=0)
        mid = 0.5 * (a + b)
        _, halves, _ = panels(
            xp.concatenate([legs, legs]),
            numpy.tile(index, 2),
            xp.concatenate([a, mid]),
            xp.concatenate([mid, b]),
        )
        left, right = halves[:nleg], halves[nleg:]
        return stop_gradient(
            xp.stack(
                [
                    xp.where(new, mid, lo),
                    xp.where(new, b, xp.where(old, mid, hi)),
                    xp.where(new, right, xp.where(old, left, diff)),
                ]
            )
        )

    unused = xp.zeros_like(xp.broadcast_to(zero, (npanel - 1, nleg)))
    state = stop_gradient(
        xp.stack([xp.concatenate([v[None], unused]) for v in (zero, one, diff)])
    )
    state = iterate_to_fixed_point(
        bisect, state, npanel - 1, done=lambda s: ~failed(s), done_first=True
    )

    def refined():
        def rows(lo, hi):
            k = lo.shape[0]
            out, _, _ = panels(
                xp.reshape(xp.broadcast_to(legs, (k, nleg)), (-1,)),
                numpy.tile(index, k),
                xp.reshape(lo, (-1,)),
                xp.reshape(hi, (-1,)),
            )
            return (xp.reshape(out, (k, nleg)),)

        return xp.sum(
            map_row_chunks(xp, rows, (state[0], state[1]), 4, recompute=True)[0], axis=0
        )

    out = lazy_cond(xp, xp.any(state[1][1] > 0.0), refined, lambda: first)
    return xp.sum(xp.reshape(out, (2, -1)), axis=0)


def _path_integrate(xp, integrand, R, npath):
    """
    Integrate along the two legs of a path in the lens plane for each of a set of positions, bisecting the panels that are not converged.

    Parameters
    ----------
    xp : module
        Array namespace of the positions.
    integrand : callable
        integrand(leg, index, u): for leg number leg (0 or 1; array of shape (m,)) of the positions with indices index (shape (m,)) at the fractions u of that leg (shape (m,k), between 0 and 1), two arrays of shape (m,k): the integrand, and the size of the vector of which the integrand is the component along the path (times the same Jacobian); the integral of a leg is that over u from 0 to 1.
    R : array
        Radii of the positions, shape (npos,).
    npath : int
        Number of intervals of the Clenshaw-Curtis rule on each panel (even).

    Returns
    -------
    array
        Sum of the integrals of the two legs, shape (npos,).

    Notes
    -----
    See the header of this file ("The lensing potential") for the scheme and the warning.

    - 2026-12-23 - Written - Bovy (UofT)

    """
    npos = R.shape[0]
    leg = numpy.repeat([0, 1], npos)
    index = numpy.tile(numpy.arange(npos), 2)
    nodes, weights, half_weights = (
        v if xp is numpy else as_backend_constant(xp, v, R)
        for v in _clenshaw_curtis(npath)
    )

    def panels(leg, index, lo, hi):
        # Integrals over panels [lo,hi] of the legs, their differences with
        # the rule of half the intervals, and the integrals of the size
        width = hi - lo
        f, size = integrand(leg, index, lo[:, None] + width[:, None] * nodes)
        out = width * xp.sum(weights * f, axis=-1)
        values = stop_gradient(f)
        diff = xp.abs(
            stop_gradient(out) - width * xp.sum(half_weights * values[:, ::2], axis=-1)
        )
        diff = xp.where(xp.isfinite(diff), diff, xp.inf * xp.ones_like(diff))
        return out, diff, xp.sum(weights * size, axis=-1)

    if not has_concrete_truth_value(xp.any(R > 0.0)):
        return _path_integrate_traced(xp, panels, leg, index, R)
    lo, hi = numpy.zeros(2 * npos), numpy.ones(2 * npos)
    out, diff = xp.zeros_like(R), numpy.zeros(npos)
    for bisections in range(_PATH_MAX_BISECTIONS + 1):
        m = len(index)
        args = (leg, index, lo, hi)
        if xp is not numpy:
            # (a few lengths only, because jax compiles for each)
            if name_of_namespace(xp) == "jax":
                args = pad_edge(numpy, bucket_size(m), *args)
            args = (*args[:2], *(as_backend_constant(xp, v, R) for v in args[2:]))
            args = (as_backend_constant(xp, args[0], R), *args[1:])
        panel, panel_diff, size = (v[:m] for v in panels(*args))
        panel_diff = as_numpy(panel_diff)
        if bisections == 0:
            # Scale of the differences: the integral of the size of the
            # deflection along the whole path, rather than that of its
            # component along the path, which is zero up to rounding along
            # the circle for a circular lens
            scale = numpy.bincount(index, weights=as_numpy(size), minlength=npos)
        split = panel_diff > _HALF_RULE_TOL * scale[index]
        if bisections == _PATH_MAX_BISECTIONS:
            split[:] = False
        keep = numpy.flatnonzero(~split)
        out = add_at(xp, out, index[keep], panel[keep])
        numpy.maximum.at(diff, index[~split], panel_diff[~split])
        if not numpy.any(split):
            break
        mid = 0.5 * (lo[split] + hi[split])
        lo, hi = (
            numpy.concatenate([lo[split], mid]),
            numpy.concatenate([mid, hi[split]]),
        )
        leg, index = numpy.tile(leg[split], 2), numpy.tile(index[split], 2)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        diff = numpy.where(diff > 0.0, diff / scale, 0.0)
    # Not for a position that is itself not finite (the result there is
    # not finite either): more nodes cannot help
    bad = ~(diff <= _HALF_RULE_TOL) & numpy.isfinite(scale)
    if numpy.any(bad):
        warnings.warn(
            f"galpy.lensing: path integral of the lensing potential not converged at {numpy.sum(bad)} position(s) after {_PATH_MAX_BISECTIONS} bisections of the path: largest difference between the rules with {npath + 1} and {npath // 2 + 1} nodes on a panel is {numpy.amax(diff[bad]):.1e} (relative to the integral of the size of the deflection along the path; tolerance {_HALF_RULE_TOL:g}); increase npath",
            galpyWarning,
        )
    return out


def _lensing_potential(
    Pot,
    x,
    y,
    ref=(1.0, 0.0),
    t=0.0,
    n=_DEFAULT_N,
    rmin=_DEFAULT_RMIN,
    npath=_DEFAULT_NPATH,
    method=None,
    nu=None,
    n_ellipsoidal=None,
    ro=None,
    vo=None,
):
    r"""
    Projected potential that gives the lensing potential, relative to its value at a reference position, in internal units and without the factor of the speed of light: twice the line-of-sight integral of the potential.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential or a combined potential formed using addition (pot1+pot2+…); orient it relative to the line of sight with RotateAndTiltWrapperPotential.
    x, y : float, array, or Quantity
        Lens-plane position(s), lengths in the lens plane, in internal units or as Quantities with units of length (can be arrays that broadcast against each other).
    ref : tuple of float or Quantity, optional
        Lens-plane position (x,y), in internal units or as Quantities with units of length, where the result is zero; for the center, the potential of a component that is integrated along a path is zero at (rmin, 0) instead (default: (1.0, 0.0)).
    t : float, optional
        Time (default: 0.0).
    n : int, optional
        Number of line-of-sight quadrature nodes on each side of z=0 (default: 400); a larger n is needed for thin disks seen at an inclination, see the header of ``galpy/lensing/projection.py``.
    rmin : float or Quantity, optional
        The position exactly at the center, x = y = 0, is evaluated at (rmin, 0) instead (default: 1e-8), so that the result there is finite for a singular model (for which the direction of the deflection at the center is then arbitrary); every other position is used as given, however close to the center.
    npath : int, optional
        Number of intervals of the Clenshaw-Curtis rule (npath + 1 nodes) on each panel of the lens-plane path from the reference position (default: 32; even and at least 4); a panel is bisected, at most eight times, where the rule with half the intervals differs by more than 1e-6, and a warning is issued where that is not enough, see the Notes.
    method : str, optional
        None (default): components that are ellipsoidal potentials (EllipsoidalPotential instances such as TriaxialNFWPotential, not wrapped) or spherical potentials with the density of one that has a closed-form projection (NFWPotential, HernquistPotential, JaffePotential, and PowerSphericalPotential with 1 < alpha < 3) are computed with the fast and exact-to-quadrature expressions of ``galpy.lensing.ellipsoidal`` and all other components with the line-of-sight projection; "los": the line-of-sight projection for all components; "ellipsoidal": ``galpy.lensing.ellipsoidal`` for all components, raising a TypeError when a component is not one of these. The choice only depends on the class of each component. Convergence of the quadratures is checked for each component separately, whichever of the two it uses, relative to its own integral, so the relative error of a sum of components of opposite sign that nearly cancel can be larger than that of its parts. The components are those of the sum that is given: a sum inside a wrapper is one component.
    nu : int, optional
        Number of nodes of the one-dimensional integral over the surface density for ellipsoidal components (default: that of ``galpy.lensing.ellipsoidal``).
    n_ellipsoidal : int, optional
        Number of nodes of the line-of-sight integral of the density for ellipsoidal components without a closed-form projection (default: that of ``galpy.lensing.ellipsoidal``); ``n`` only affects the components that use the line-of-sight projection.
    ro : float or Quantity, optional
        Distance scale for translation into internal units (default: that of the potential).
    vo : float or Quantity, optional
        Velocity scale for translation into internal units (default: that of the potential).

    Returns
    -------
    float or numpy.ndarray
        Projected potential in internal units, minus its value at ref.

    Notes
    -----
    Output in physical units. When ro and vo are set for the potential (or given as keywords), the output is in physical units, km^2/s^2 kpc, as a float or as a Quantity when galpy's astropy-units setting is on, as for galpy's potentials; ``use_physical=False`` gives internal units.

    Computes

    .. math::

        \Psi(x,y) = 2\int_{-\infty}^{\infty} \mathrm{d}z\,\left[\Phi(x,y,z)-\Phi(x_\mathrm{ref},y_\mathrm{ref},z)\right]\,,

    which gives the lensing potential :math:`\psi` of galaxiesbook.org, Sec. 15.2.1 ("The lensing potential") after multiplying by :math:`D_\mathrm{LS}/(D_\mathrm{S}\,D_\mathrm{L}\,c^2)`. The line-of-sight integral of the potential itself diverges logarithmically for any mass distribution with non-zero total mass, so only differences are defined; these are all that is observable, because only differences of the Fermat potential between images enter time delays (Sec. 15.2.2), and the reference position drops out of them.

    The difference is computed as the line integral of the deflection returned by :func:`deflection`, of which :math:`\Psi` is the potential, along a path in the lens plane from the reference position that does not cross the center: first along the circle through the reference position to the azimuth of (x,y), then radially. The radial leg is integrated in :math:`\ln R`, in which the integrand is smooth for cusps and power-law tails. This also holds for potentials that do not go to zero at infinity (e.g., LogarithmicHaloPotential), for which subtracting the potential at the two positions along the line of sight loses all precision at large distances.

    Each of the two legs of the path is integrated with a Clenshaw-Curtis rule of ``npath`` + 1 nodes, and compared with the rule of ``npath``/2 + 1 nodes that these contain. Where the two differ by more than 1e-6 of the integral of the size of the deflection along the path, the leg is bisected, and so on for each half, at most eight times; this is needed for strongly flattened lenses seen close to edge-on, for which the deflection changes across the plane of the disk within its thickness. A ``galpyWarning`` that gives the largest remaining difference is issued for positions that are not converged after eight bisections: increase ``npath`` then. The difference is the error of the rule with half the intervals: measured, a difference of 1e-7 goes with an error of 2e-12 for a smooth lens, and the error that remains for a thin disk seen edge-on in a halo, where the bisections are needed, is at most 1e-7 of the largest value. The line-of-sight quadrature of each deflection along the path issues its own warning. See the header of ``galpy/lensing/projection.py`` for measured errors.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    x, y, rmin, *ref = _parse_lengths(Pot, x, y, rmin, *ref, ro=ro, vo=vo)
    xp, x, y, scalar = _parse_xy(Pot, x, y, t, *ref)
    x, y = _replace_center(xp, x, y, rmin)
    # On a backend the path ends at constants: the derivatives with respect to
    # x and y come from the deflection there, added below
    x0, y0 = stop_gradient(x), stop_gradient(y)
    if xp is numpy:
        xref, yref = map(numpy.asarray, ref)
    else:
        # (in the precision of x and y)
        xref, yref = (xp.astype(v, x0.dtype) for v in coerce_coords(xp, x, y, *ref)[2:])
    if npath < 4 or npath % 2:
        raise ValueError(
            "galpy.lensing.lensing_potential: npath must be an even integer of at least 4"
        )
    # Components with a lensing potential in closed form or as a
    # one-dimensional integral, which are all zero at the center (where their
    # expressions are 0 x infinity); the path integral is for the others
    closed = 0.0
    center = (xref == 0.0) & (yref == 0.0)
    xsafe = xp.where(center, 1.0, xref)
    # (also checks method, which the path integral may not get to see)
    _split_components(Pot, method)
    if method != "los":
        from . import ellipsoidal

        components, rest = list(flatten(Pot)), []
        # (the positions and the reference point in one evaluation)
        xall, yall = (
            (getattr(xp, "concat", None) or xp.concatenate)(
                [xp.reshape(v, (-1,)), xp.reshape(v0, (1,))]
            )
            for v, v0 in ((x, xsafe), (y, yref))
        )
        for component in components:
            form = ellipsoidal._as_ellipsoidal(component)
            value = (
                None
                if form is None
                else ellipsoidal._fast_potential(form, xall, yall, nu)
            )
            if value is None:
                rest.append(component)
            else:
                value = value[:-1] - xp.where(center, 0.0, value[-1])
                closed = closed + xp.reshape(value, x0.shape)
        if len(rest) == 0:
            out = closed + xp.zeros_like(x0)
            return out[()] if scalar else out
        if len(rest) < len(components):
            Pot = rest[0] if len(rest) == 1 else functools.reduce(operator.add, rest)
    # Polar coordinates, for the path integral of the other components
    R, phi = xp.sqrt(x0**2.0 + y0**2.0), xp.arctan2(y0, x0)
    # (the path cannot start at the center, where the deflection may be singular)
    xref, yref = _replace_center(xp, xref, yref, rmin)
    Rref, phiref = xp.sqrt(xref**2.0 + yref**2.0), xp.arctan2(yref, xref)
    shape = R.shape
    R, phi = xp.reshape(R, (-1,)), xp.reshape(phi, (-1,))
    # Leg 1: along the circle R=Rref from phiref to phi, the short way around
    dphi = xp.arctan2(xp.sin(phi - phiref), xp.cos(phi - phiref))
    # Leg 2: radially from Rref to R at fixed phi, in ln R
    dlnR = xp.log(R / Rref)

    def integrand(leg, index, u):
        circle = (leg == 0)[:, None]
        thisdphi, thisdlnR = dphi[index][:, None], dlnR[index][:, None]
        phis = xp.where(circle, phiref + thisdphi * u, phi[index][:, None])
        Rs = xp.where(circle, Rref, Rref * xp.exp(thisdlnR * u))
        cp, sp = xp.cos(phis), xp.sin(phis)
        ax, ay = _deflection(
            Pot,
            Rs * cp,
            Rs * sp,
            t=t,
            n=n,
            rmin=rmin,
            method=method,
            nu=nu,
            n_ellipsoidal=n_ellipsoidal,
        )
        jac = xp.where(circle, Rref * thisdphi, Rs * thisdlnR)
        return (
            xp.where(circle, -ax * sp + ay * cp, ax * cp + ay * sp) * jac,
            xp.sqrt(stop_gradient(ax) ** 2.0 + stop_gradient(ay) ** 2.0)
            * stop_gradient(xp.abs(jac)),
        )

    out = closed + xp.reshape(_path_integrate(xp, integrand, R, npath), shape)
    if name_of_namespace(xp) == "torch" or under_trace(x, y):
        # The integral along the line from (x0,y0) to (x,y), which is zero but
        # has the derivatives that the path to constants lacks (that path's
        # own are its quadrature error divided by R, large near the center);
        # exact up to the sixth derivative with three nodes
        u, w = (as_backend_constant(xp, v, R) for v in gauss_legendre_01(3))
        dx, dy = (x - x0)[..., None], (y - y0)[..., None]
        ax, ay = _deflection(
            Pot,
            x0[..., None] + dx * u,
            y0[..., None] + dy * u,
            t=t,
            n=n,
            rmin=rmin,
            method=method,
            nu=nu,
            n_ellipsoidal=n_ellipsoidal,
        )
        out = out + xp.sum(w * (ax * dx + ay * dy), axis=-1)
    return out[()] if scalar else out


#
# Public functions: the above with galpy's handling of physical output
#
surface_density = _physical_output("surfacedensity", name="surface_density")(
    _surface_density
)
deflection = _physical_output("velocity2", "velocity2", name="deflection")(_deflection)
hessian = _physical_output("force", "force", "force", name="hessian")(_hessian)
lensing_potential = _physical_output("velocity2distance", name="lensing_potential")(
    _lensing_potential
)

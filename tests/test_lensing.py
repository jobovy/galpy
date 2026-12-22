# Tests of galpy.lensing
import warnings

import numpy
import pytest
from scipy import integrate

from galpy import lensing, potential
from galpy.util import galpyWarning


# Positions used throughout: a range of radii and all four quadrants
def _positions():
    rs = numpy.array([1e-3, 0.03, 0.4, 1.0, 2.5, 30.0])
    phis = numpy.array([0.0, 0.7, 2.1, 3.9, 5.5, numpy.pi / 2.0])
    return rs * numpy.cos(phis), rs * numpy.sin(phis)


def _quad_los(func, x, y):
    # Adaptive line-of-sight integral of func(R,z,phi) at a single (x,y)
    R, phi = numpy.sqrt(x**2.0 + y**2.0), numpy.arctan2(y, x)
    return (
        integrate.quad(
            lambda z: func(R, z, phi), 0.0, numpy.inf, epsabs=0.0, epsrel=1e-13
        )[0]
        + integrate.quad(
            lambda z: func(R, z, phi), -numpy.inf, 0.0, epsabs=0.0, epsrel=1e-13
        )[0]
    )


def test_point_mass_deflection():
    # Deflection by a point mass is 4GM/b, pointing away from the mass
    # (galaxiesbook.org Sec. 15.1.1)
    M = 1.3
    kp = potential.KeplerPotential(amp=M)
    x, y = _positions()
    ax, ay = lensing.deflection(kp, x, y)
    b2 = x**2.0 + y**2.0
    assert numpy.all(numpy.fabs(ax / (4.0 * M * x / b2) - 1.0) < 1e-10), (
        "Deflection of a point mass is not 4GM/b"
    )
    assert numpy.all(numpy.fabs(ay - 4.0 * M * y / b2) < 1e-10 * 4.0 * M / b2**0.5), (
        "Deflection of a point mass is not 4GM/b"
    )
    return None


def test_point_mass_hessian():
    # Hessian of a point mass: H = 4GM/b^4 [[y^2-x^2,-2xy],[-2xy,x^2-y^2]]
    M = 0.7
    kp = potential.KeplerPotential(amp=M)
    x, y = _positions()
    hxx, hxy, hyy = lensing.hessian(kp, x, y)
    b2 = x**2.0 + y**2.0
    scale = 4.0 * M / b2
    assert numpy.all(numpy.fabs(hxx - scale * (y**2.0 - x**2.0) / b2) < 1e-10 * scale)
    assert numpy.all(numpy.fabs(hyy - scale * (x**2.0 - y**2.0) / b2) < 1e-10 * scale)
    assert numpy.all(numpy.fabs(hxy + scale * 2.0 * x * y / b2) < 1e-10 * scale)
    return None


def test_sis_deflection():
    # Deflection by a singular isothermal sphere is 2 pi vc^2, independent
    # of radius (galaxiesbook.org Sec. 15.1.3)
    vc = 0.9
    lp = potential.LogarithmicHaloPotential(amp=vc**2.0, q=1.0, core=0.0)
    x, y = _positions()
    ax, ay = lensing.deflection(lp, x, y)
    b = numpy.sqrt(x**2.0 + y**2.0)
    assert numpy.all(
        numpy.fabs(ax - 2.0 * numpy.pi * vc**2.0 * x / b) < 1e-10 * vc**2.0
    ), "Deflection of a singular isothermal sphere is not 2 pi vc^2"
    assert numpy.all(
        numpy.fabs(ay - 2.0 * numpy.pi * vc**2.0 * y / b) < 1e-10 * vc**2.0
    ), "Deflection of a singular isothermal sphere is not 2 pi vc^2"
    return None


def test_sis_surface_density_and_hessian():
    # SIS: Sigma = vc^2/(4 G b), H = 2 pi vc^2/b^3 [[y^2,-xy],[-xy,x^2]]
    # (kappa = gamma, galaxiesbook.org Sec. 15.3.3)
    vc = 1.1
    lp = potential.LogarithmicHaloPotential(amp=vc**2.0, q=1.0, core=0.0)
    x, y = _positions()
    b = numpy.sqrt(x**2.0 + y**2.0)
    assert numpy.all(
        numpy.fabs(lensing.surface_density(lp, x, y) * 4.0 * b / vc**2.0 - 1.0) < 1e-10
    )
    hxx, hxy, hyy = lensing.hessian(lp, x, y)
    scale = 2.0 * numpy.pi * vc**2.0 / b
    assert numpy.all(numpy.fabs(hxx - scale * y**2.0 / b**2.0) < 1e-10 * scale)
    assert numpy.all(numpy.fabs(hyy - scale * x**2.0 / b**2.0) < 1e-10 * scale)
    assert numpy.all(numpy.fabs(hxy + scale * x * y / b**2.0) < 1e-10 * scale)
    return None


def test_plummer_analytic():
    # Plummer sphere: Sigma = M a^2 / [pi (a^2+b^2)^2],
    # deflection = 4 G M(<b) / b with M(<b) = M b^2/(a^2+b^2)
    M, a = 2.0, 0.6
    pp = potential.PlummerPotential(amp=M, b=a)
    x, y = _positions()
    b2 = x**2.0 + y**2.0
    sigma = lensing.surface_density(pp, x, y)
    assert numpy.all(
        numpy.fabs(sigma / (M * a**2.0 / numpy.pi / (a**2.0 + b2) ** 2.0) - 1.0) < 1e-10
    )
    ax, ay = lensing.deflection(pp, x, y)
    assert numpy.all(numpy.fabs(ax - 4.0 * M * x / (a**2.0 + b2)) < 1e-10)
    assert numpy.all(numpy.fabs(ay - 4.0 * M * y / (a**2.0 + b2)) < 1e-10)
    return None


def test_surface_density_vs_surfdens():
    # Against the potentials' own surfdens, out to a height where the
    # remainder is negligible (Hernquist's surfdens is nan at infinite height)
    x, y = _positions()
    for pot, zmax in [
        (potential.HernquistPotential(amp=0.8, a=0.5), 1e6),
        (potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1), numpy.inf),
    ]:
        sigma = lensing.surface_density(pot, x, y)
        ref = numpy.array(
            [pot.surfdens(numpy.sqrt(xx**2.0 + yy**2.0), zmax) for xx, yy in zip(x, y)]
        )
        assert numpy.all(numpy.fabs(sigma / ref - 1.0) < 1e-9), (
            f"surface_density does not agree with surfdens for {pot.__class__.__name__}"
        )
    return None


def _test_potentials(rotated=True):
    # glorder: the order of the ellipsoidal potentials' own force quadrature
    # limits how well their derivatives satisfy the Poisson equation along
    # the line of sight (error ~glorder^-4; for the triaxial NFW 7e-8 at the
    # default glorder=50 and 2e-11 at glorder=400, in the trace of the Hessian)
    out = [
        potential.NFWPotential(amp=1.3, a=2.0),
        potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1),
        potential.PerfectEllipsoidPotential(amp=1.0, a=0.7, b=0.6, c=0.8, glorder=100),
        potential.TriaxialNFWPotential(amp=1.0, a=1.5, b=0.8, c=0.6, glorder=400),
        potential.HernquistPotential(amp=0.8, a=0.5)
        + potential.NFWPotential(amp=1.3, a=2.0),
    ]
    if rotated:
        # Only accepts scalar inputs, so slow; a disk at an angle is not
        # axisymmetric in the lens plane. Thick, because the default
        # quadrature does not resolve a thin disk at an angle far from the
        # center (see the header of galpy/lensing/projection.py); and for
        # the same reason only used out to R=2.5 below
        out.append(
            potential.RotateAndTiltWrapperPotential(
                pot=potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.3),
                inclination=1.1,
                galaxy_pa=0.4,
                sky_pa=0.3,
            )
        )
    return out


def test_against_adaptive_quadrature():
    # All quantities against scipy's adaptive quadrature of the same integrands,
    # as in the code of galaxiesbook.org Chapter 15
    for pot in _test_potentials():
        name = pot.__class__.__name__
        x, y = _positions()
        if name == "RotateAndTiltWrapperPotential":
            x, y = x[:5], y[:5]
        sigma = lensing.surface_density(pot, x, y)
        ax, ay = lensing.deflection(pot, x, y)
        for ii, (xx, yy) in enumerate(zip(x, y)):
            R, phi = numpy.sqrt(xx**2.0 + yy**2.0), numpy.arctan2(yy, xx)
            cp, sp = numpy.cos(phi), numpy.sin(phi)
            ref_sigma = _quad_los(
                lambda R, z, phi: potential.evaluateDensities(pot, R, z, phi=phi),
                xx,
                yy,
            )
            assert numpy.fabs(sigma[ii] / ref_sigma - 1.0) < 1e-8, (
                f"surface_density does not agree with adaptive quadrature for {name}"
            )
            int_Rforce = _quad_los(
                lambda R, z, phi: potential.evaluateRforces(pot, R, z, phi=phi), xx, yy
            )
            int_phitorque = _quad_los(
                lambda R, z, phi: potential.evaluatephitorques(pot, R, z, phi=phi),
                xx,
                yy,
            )
            ref_ax = -2.0 * (int_Rforce * cp - int_phitorque * sp / R)
            ref_ay = -2.0 * (int_Rforce * sp + int_phitorque * cp / R)
            norm = numpy.sqrt(ref_ax**2.0 + ref_ay**2.0)
            assert numpy.fabs(ax[ii] - ref_ax) < 1e-8 * norm, (
                f"deflection does not agree with adaptive quadrature for {name}"
            )
            assert numpy.fabs(ay[ii] - ref_ay) < 1e-8 * norm, (
                f"deflection does not agree with adaptive quadrature for {name}"
            )
    return None


def test_poisson():
    # Trace of the Hessian is 8 pi G Sigma
    for pot in _test_potentials():
        x, y = _positions()
        if pot.__class__.__name__ == "RotateAndTiltWrapperPotential":
            x, y = x[:5], y[:5]
        hxx, hxy, hyy = lensing.hessian(pot, x, y)
        sigma = lensing.surface_density(pot, x, y)
        # Relative to the size of the Hessian, because the trace is a small
        # difference of large components far from the center
        norm = numpy.sqrt(hxx**2.0 + 2.0 * hxy**2.0 + hyy**2.0)
        assert numpy.all(
            numpy.fabs(hxx + hyy - 8.0 * numpy.pi * sigma) < 1e-8 * norm
        ), f"Trace of the Hessian is not 8 pi Sigma for {pot.__class__.__name__}"
    return None


def test_hessian_is_derivative_of_deflection():
    # Fourth-order finite differences of the deflection
    x, y = _positions()
    for pot in _test_potentials(rotated=False):
        hxx, hxy, hyy = lensing.hessian(pot, x, y)
        d = 1e-3 * numpy.sqrt(x**2.0 + y**2.0)

        def deriv(dx, dy):
            fp2 = lensing.deflection(pot, x + 2 * dx, y + 2 * dy)
            fp1 = lensing.deflection(pot, x + dx, y + dy)
            fm1 = lensing.deflection(pot, x - dx, y - dy)
            fm2 = lensing.deflection(pot, x - 2 * dx, y - 2 * dy)
            return [
                (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / 12.0 / d
                for p2, p1, m1, m2 in zip(fp2, fp1, fm1, fm2)
            ]

        daxdx, daydx = deriv(d, 0.0 * d)
        daxdy, daydy = deriv(0.0 * d, d)
        norm = numpy.sqrt(hxx**2.0 + 2.0 * hxy**2.0 + hyy**2.0)
        name = pot.__class__.__name__
        assert numpy.all(numpy.fabs(hxx - daxdx) < 1e-8 * norm), f"hxx wrong for {name}"
        assert numpy.all(numpy.fabs(hxy - daxdy) < 1e-8 * norm), f"hxy wrong for {name}"
        assert numpy.all(numpy.fabs(hxy - daydx) < 1e-8 * norm), f"hyx wrong for {name}"
        assert numpy.all(numpy.fabs(hyy - daydy) < 1e-8 * norm), f"hyy wrong for {name}"
    return None


def test_orientation_edge_on():
    # An axisymmetric disk seen edge-on with RotateAndTiltWrapperPotential:
    # the surface density is the integral of the density along a line in the
    # plane of the disk
    mp = potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1)
    edge = potential.RotateAndTiltWrapperPotential(pot=mp, zvec=[0.0, 1.0, 0.0])
    # zvec = y: the disk's symmetry axis is the lens plane's y axis
    for xx, yy in [(0.3, 0.05), (1.0, 0.2), (0.1, 0.5)]:
        ref = integrate.quad(
            lambda s: mp.dens(numpy.sqrt(xx**2.0 + s**2.0), yy),
            -numpy.inf,
            numpy.inf,
            epsabs=0.0,
            epsrel=1e-13,
        )[0]
        assert numpy.fabs(lensing.surface_density(edge, xx, yy) / ref - 1.0) < 1e-10
    return None


def test_additivity():
    hp = potential.HernquistPotential(amp=0.8, a=0.5)
    np = potential.NFWPotential(amp=1.3, a=2.0)
    x, y = _positions()
    for func in [lensing.surface_density, lensing.deflection, lensing.hessian]:
        both = numpy.array(func(hp + np, x, y))
        summed = numpy.array(func(hp, x, y)) + numpy.array(func(np, x, y))
        assert numpy.all(numpy.fabs(both - summed) <= 1e-13 * numpy.fabs(both))
    return None


def test_input_shapes():
    hp = potential.HernquistPotential(amp=0.8, a=0.5)
    # Scalars in, scalars out
    assert numpy.ndim(lensing.surface_density(hp, 0.3, 0.4)) == 0
    assert all(numpy.ndim(a) == 0 for a in lensing.deflection(hp, 0.3, 0.4))
    assert all(numpy.ndim(h) == 0 for h in lensing.hessian(hp, 0.3, 0.4))
    # Grids and broadcasting
    xs = numpy.linspace(-1.0, 1.0, 4)
    X, Y = numpy.meshgrid(xs, xs + 0.1)
    sigma = lensing.surface_density(hp, X, Y)
    assert sigma.shape == (4, 4)
    assert numpy.all(
        sigma == lensing.surface_density(hp, xs[None, :], xs[:, None] + 0.1)
    )
    assert (
        numpy.fabs(sigma[1, 2] / lensing.surface_density(hp, X[1, 2], Y[1, 2]) - 1.0)
        < 1e-14
    )
    assert all(a.shape == (4, 4) for a in lensing.deflection(hp, X, Y))
    assert all(h.shape == (4, 4) for h in lensing.hessian(hp, X, Y))
    return None


def test_center():
    # The position at the center is evaluated at (rmin, 0); positions near
    # the center are not moved
    M, a, rmin = 2.0, 0.6, 1e-4
    pp = potential.PlummerPotential(amp=M, b=a)
    # with one warning per call, also for a sum of components
    with pytest.warns(galpyWarning, match="1 position.s. exactly at the center") as w:
        sigma = lensing.surface_density(pp, 0.0, 0.0, rmin=rmin)
        both = lensing.deflection(
            pp + potential.TriaxialNFWPotential(amp=1.0, a=2.0), 0.0, 0.0, rmin=rmin
        )
    assert len(w) == 2 and numpy.all(numpy.isfinite(both))
    assert sigma == lensing.surface_density(pp, rmin, 0.0)
    ax, _ = lensing.deflection(pp, rmin / 3.0, 0.0, rmin=rmin, n=1600)
    assert numpy.fabs(ax / (4.0 * M * rmin / 3.0 / a**2.0) - 1.0) < 1e-7, (
        "Position inside rmin is not evaluated where it is"
    )
    assert numpy.fabs(sigma / (M / numpy.pi / a**2.0) - 1.0) < 1e-7
    with pytest.warns(galpyWarning, match="exactly at the center"):
        ax, ay = lensing.deflection(pp, 0.0, 0.0, rmin=rmin)
        hxx, hxy, hyy = lensing.hessian(pp, 0.0, 0.0, rmin=rmin)
    assert numpy.fabs(ax - 4.0 * M * rmin / a**2.0) < 1e-10 and ay == 0.0
    assert numpy.fabs(hxx / (4.0 * M / a**2.0) - 1.0) < 1e-7
    assert numpy.fabs(hyy / (4.0 * M / a**2.0) - 1.0) < 1e-7
    assert numpy.fabs(hxy) < 1e-10
    # Default rmin: finite results at the center, with a warning because a
    # core 6e7 times larger than rmin is not resolved by default (in
    # addition to the warning that the center was replaced)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", galpyWarning)
        assert all(
            numpy.isfinite(q)
            for q in (lensing.surface_density(pp, 0.0, 0.0),)
            + lensing.deflection(pp, 0.0, 0.0)
            + lensing.hessian(pp, 0.0, 0.0)
        )
    assert any("not converged" in str(ww.message) for ww in w)
    assert sum("exactly at the center" in str(ww.message) for ww in w) == 3
    return None


def test_quadrature_convergence():
    # Doubling the number of nodes does not change the result
    x, y = _positions()
    for pot in _test_potentials(rotated=False):
        for func in [lensing.surface_density, lensing.deflection, lensing.hessian]:
            default = numpy.array(func(pot, x, y))
            fine = numpy.array(func(pot, x, y, n=800))
            norm = numpy.sqrt(numpy.sum(fine**2.0, axis=0)) if fine.ndim > 1 else fine
            assert numpy.all(numpy.fabs(default - fine) < 1e-9 * numpy.fabs(norm)), (
                f"{func.__name__} not converged for {pot.__class__.__name__}"
            )
    return None


def test_thin_inclined_disk_needs_more_nodes():
    # Documented limitation: a thin disk at an angle is under-resolved far
    # from the center with the default n, which raises a warning, and
    # converges when n is increased
    pot = potential.RotateAndTiltWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1),
        inclination=1.1,
        galaxy_pa=0.4,
        sky_pa=0.3,
    )
    x, y = 2.5, 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        fine = lensing.surface_density(pot, x, y, n=3200)
        assert (
            numpy.fabs(lensing.surface_density(pot, x, y, n=1600) / fine - 1.0) < 1e-10
        )
    with pytest.warns(
        galpyWarning, match=r"not converged at 1 of 1 positions.*by up to \d\.\de-0\d"
    ):
        coarse = lensing.surface_density(pot, x, y)
    assert numpy.fabs(coarse / fine - 1.0) > 1e-8
    # The warning counts the positions affected: only the outer ones here
    xs, ys = numpy.array([0.01, 0.1, 2.5, 30.0]), numpy.array([0.02, 0.1, 2.0, 10.0])
    with pytest.warns(galpyWarning, match="not converged at 2 of 4 positions"):
        lensing.surface_density(pot, xs, ys)
    return None


def test_no_convergence_warning_when_converged():
    # No warning for the standard set of potentials and positions
    x, y = _positions()
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        for pot in _test_potentials(rotated=False):
            lensing.surface_density(pot, x, y)
            lensing.hessian(pot, x, y)
    return None


def test_only_scalar_only_potentials_fall_back_to_loop():
    # Other TypeErrors are not hidden by the fallback for scalar-only potentials
    from galpy.lensing import projection

    def broken(*args, **kwargs):
        raise TypeError("something else")

    with pytest.raises(TypeError, match="something else"):
        projection._evaluate_on_nodes(
            broken, None, numpy.ones(2), numpy.ones(2), numpy.ones(2), 0.0
        )
    return None


def test_n_too_small_raises():
    # The convergence check needs n//2 >= 1 nodes
    pot = potential.NFWPotential(amp=1.0, a=2.0)
    with pytest.raises(ValueError, match="n must be at least 2"):
        lensing.surface_density(pot, 1.0, 0.5, n=1)
    return None


def test_quadrature_nodes_cached_and_read_only():
    from galpy.lensing.projection import _whole_line_rule

    nodes, weights = _whole_line_rule(50)
    assert _whole_line_rule(50)[0] is nodes
    assert not nodes.flags.writeable and not weights.flags.writeable
    # Integrates a Lorentzian of unit width over the whole line: pi
    assert numpy.fabs(numpy.sum(weights / (1.0 + nodes**2.0)) - numpy.pi) < 1e-12


def test_lensing_potential_analytic():
    x, y = _positions()
    b2 = x**2.0 + y**2.0
    # Point mass: Psi = 4GM ln(R/Rref)
    M = 1.3
    psi = lensing.lensing_potential(potential.KeplerPotential(amp=M), x, y)
    assert numpy.all(numpy.fabs(psi - 2.0 * M * numpy.log(b2)) < 1e-10 * M)
    # Singular isothermal sphere: Psi = 2 pi vc^2 (R-Rref)
    vc = 0.9
    lp = potential.LogarithmicHaloPotential(amp=vc**2.0, q=1.0, core=0.0)
    psi = lensing.lensing_potential(lp, x, y)
    assert numpy.all(
        numpy.fabs(psi - 2.0 * numpy.pi * vc**2.0 * (numpy.sqrt(b2) - 1.0)) < 1e-10
    )
    # Plummer: Psi = 2GM ln[(a^2+R^2)/(a^2+Rref^2)], also with another ref
    M, a = 2.0, 0.6
    pp = potential.PlummerPotential(amp=M, b=a)
    psi = lensing.lensing_potential(pp, x, y)
    assert numpy.all(
        numpy.fabs(psi - 2.0 * M * numpy.log((a**2.0 + b2) / (a**2.0 + 1.0))) < 1e-10
    )
    psi = lensing.lensing_potential(pp, x, y, ref=(-0.3, 0.4))
    assert numpy.all(
        numpy.fabs(psi - 2.0 * M * numpy.log((a**2.0 + b2) / (a**2.0 + 0.25))) < 1e-10
    )
    return None


def test_lensing_potential_vs_potential_difference():
    # For potentials that vanish at infinity: against adaptive quadrature of
    # the difference of the potential along the line of sight
    x, y = _positions()
    ref = (0.8, -0.5)
    for pot in _test_potentials(rotated=False):
        psi = lensing.lensing_potential(pot, x, y, ref=ref)
        Rref, phiref = (
            numpy.sqrt(ref[0] ** 2.0 + ref[1] ** 2.0),
            numpy.arctan2(*ref[::-1]),
        )
        for ii, (xx, yy) in enumerate(zip(x, y)):
            R, phi = numpy.sqrt(xx**2.0 + yy**2.0), numpy.arctan2(yy, xx)
            expect = 2.0 * sum(
                integrate.quad(
                    lambda z: (
                        potential.evaluatePotentials(pot, R, z, phi=phi)
                        - potential.evaluatePotentials(pot, Rref, z, phi=phiref)
                    ),
                    a,
                    b,
                    epsabs=1e-13,
                    epsrel=1e-13,
                    limit=200,
                )[0]
                for a, b in [(-numpy.inf, 0.0), (0.0, numpy.inf)]
            )
            assert numpy.fabs(psi[ii] - expect) < 1e-8 * numpy.amax(numpy.fabs(psi)), (
                f"lensing_potential does not agree with the potential difference for {pot.__class__.__name__}"
            )
    return None


def test_deflection_is_gradient_of_lensing_potential():
    # Fourth-order finite differences of the lensing potential. Not at the
    # smallest radius, where the finite difference over 1e-6 of a potential
    # known to ~1e-14 is itself only good to ~1e-8
    x, y = _positions()
    x, y = x[1:], y[1:]
    for pot in _test_potentials(rotated=False):
        ax, ay = lensing.deflection(pot, x, y)
        d = 1e-3 * numpy.sqrt(x**2.0 + y**2.0)

        def deriv(dx, dy):
            p2 = lensing.lensing_potential(pot, x + 2 * dx, y + 2 * dy)
            p1 = lensing.lensing_potential(pot, x + dx, y + dy)
            m1 = lensing.lensing_potential(pot, x - dx, y - dy)
            m2 = lensing.lensing_potential(pot, x - 2 * dx, y - 2 * dy)
            return (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / 12.0 / d

        norm = numpy.sqrt(ax**2.0 + ay**2.0)
        name = pot.__class__.__name__
        assert numpy.all(numpy.fabs(deriv(d, 0.0 * d) - ax) < 1e-8 * norm), (
            f"x deflection is not the derivative of lensing_potential for {name}"
        )
        assert numpy.all(numpy.fabs(deriv(0.0 * d, d) - ay) < 1e-8 * norm), (
            f"y deflection is not the derivative of lensing_potential for {name}"
        )
    return None


def test_lensing_potential_shapes_and_reference():
    hp = potential.HernquistPotential(amp=0.8, a=0.5)
    assert numpy.ndim(lensing.lensing_potential(hp, 0.3, 0.4)) == 0
    assert numpy.fabs(lensing.lensing_potential(hp, 1.0, 0.0)) < 1e-14
    assert numpy.fabs(lensing.lensing_potential(hp, 0.3, 0.4, ref=(0.3, 0.4))) < 1e-14
    xs = numpy.linspace(-1.0, 1.0, 4)
    X, Y = numpy.meshgrid(xs, xs + 0.1)
    assert lensing.lensing_potential(hp, X, Y).shape == (4, 4)
    # Differences do not depend on the reference position
    one = lensing.lensing_potential(hp, X, Y)
    two = lensing.lensing_potential(hp, X, Y, ref=(-2.0, 1.5))
    assert numpy.all(numpy.fabs((one - one[0, 0]) - (two - two[0, 0])) < 1e-10)
    return None


# Fast path for ellipsoidal potentials (galpy.lensing.ellipsoidal)
def _ellipsoidal_test_potentials(glorder=200):
    kw = {"zvec": [0.3, -0.5, 0.8], "pa": 0.7, "glorder": glorder}
    return [
        potential.TriaxialNFWPotential(amp=1.3, a=1.5, b=0.8, c=0.6, glorder=glorder),
        potential.TriaxialNFWPotential(amp=1.3, a=1.5, b=0.8, c=0.6, **kw),
        potential.TriaxialHernquistPotential(amp=2.0, a=1.2, b=0.5, c=0.2, **kw),
        potential.TriaxialJaffePotential(amp=1.0, a=2.0, b=0.9, c=0.4, **kw),
        potential.PerfectEllipsoidPotential(amp=1.0, a=0.7, b=0.6, c=0.3, **kw),
    ]


def _ellipsoidal_test_positions():
    Rs = numpy.array([0.03, 0.2, 0.7, 1.5, 4.0, 12.0])
    phis = numpy.array([0.3, 1.9, 3.3, 4.1, 5.5, 0.9])
    return Rs * numpy.cos(phis), Rs * numpy.sin(phis)


def test_ellipsoidal_surface_density_and_deflection_vs_projection():
    # The fast path agrees with the line-of-sight projection, for aligned
    # and rotated ellipsoids
    # glorder: the forces of the ellipsoidal potentials themselves limit the
    # projection to 3e-8 at the outer positions with glorder=200
    x, y = _ellipsoidal_test_positions()
    for pot in _ellipsoidal_test_potentials(glorder=400):
        assert numpy.all(
            numpy.fabs(
                lensing.ellipsoidal.surface_density(pot, x, y)
                / lensing.surface_density(pot, x, y)
                - 1.0
            )
            < 1e-10
        ), (
            f"Fast surface density of {type(pot).__name__} does not agree with the projection"
        )
        ax, ay = lensing.ellipsoidal.deflection(pot, x, y)
        rx, ry = lensing.deflection(pot, x, y)
        assert numpy.all(
            numpy.sqrt((ax - rx) ** 2.0 + (ay - ry) ** 2.0)
            / numpy.sqrt(rx**2.0 + ry**2.0)
            < 1e-8
        ), f"Fast deflection of {type(pot).__name__} does not agree with the projection"
    return None


def test_ellipsoidal_hessian_vs_projection():
    # Second derivatives exist in galpy only for aligned ellipsoids
    x, y = _ellipsoidal_test_positions()
    pot = _ellipsoidal_test_potentials(glorder=400)[0]
    fast = numpy.array(lensing.ellipsoidal.hessian(pot, x, y))
    ref = numpy.array(lensing.hessian(pot, x, y))
    assert numpy.all(
        numpy.sqrt(numpy.sum((fast - ref) ** 2.0, axis=0))
        / numpy.sqrt(numpy.sum(ref**2.0, axis=0))
        < 1e-8
    ), "Fast Hessian does not agree with the projection"
    return None


def test_ellipsoidal_hessian_is_derivative_of_deflection_and_poisson():
    # For rotated ellipsoids: the Hessian is the (fourth-order) finite
    # difference of the fast deflection and its trace is 8 pi Sigma
    x, y = _ellipsoidal_test_positions()
    h = 1e-3 * numpy.sqrt(x**2.0 + y**2.0)

    for pot in _ellipsoidal_test_potentials()[1:]:

        def defl(dx, dy, pot=pot):
            return numpy.array(lensing.ellipsoidal.deflection(pot, x + dx, y + dy))

        ddx = (
            8.0 * (defl(h, 0) - defl(-h, 0)) - (defl(2 * h, 0) - defl(-2 * h, 0))
        ) / (12.0 * h)
        ddy = (
            8.0 * (defl(0, h) - defl(0, -h)) - (defl(0, 2 * h) - defl(0, -2 * h))
        ) / (12.0 * h)
        pxx, pxy, pyy = lensing.ellipsoidal.hessian(pot, x, y)
        norm = numpy.sqrt(pxx**2.0 + 2.0 * pxy**2.0 + pyy**2.0)
        for fast, fd in zip((pxx, pxy, pxy, pyy), (ddx[0], ddx[1], ddy[0], ddy[1])):
            assert numpy.all(numpy.fabs(fast - fd) / norm < 1e-8), (
                f"Fast Hessian of {type(pot).__name__} is not the derivative of the fast deflection"
            )
        assert numpy.all(
            numpy.fabs(
                pxx
                + pyy
                - 8.0 * numpy.pi * lensing.ellipsoidal.surface_density(pot, x, y)
            )
            / norm
            < 1e-10
        ), f"Trace of the fast Hessian of {type(pot).__name__} is not 8 pi Sigma"
    return None


def test_ellipsoidal_node_doubling():
    # Doubling both sets of nodes does not change the results
    x, y = _ellipsoidal_test_positions()
    for pot in _ellipsoidal_test_potentials(glorder=50)[1:]:
        for func, kw in [
            (lensing.ellipsoidal.surface_density, {"n": 200}),
            (lensing.ellipsoidal.deflection, {"n": 200, "nu": 128}),
            (lensing.ellipsoidal.hessian, {"n": 200, "nu": 128}),
        ]:
            coarse = numpy.atleast_2d(func(pot, x, y))
            fine = numpy.atleast_2d(func(pot, x, y, **kw))
            assert numpy.all(
                numpy.sqrt(numpy.sum((coarse - fine) ** 2.0, axis=0))
                / numpy.sqrt(numpy.sum(fine**2.0, axis=0))
                < 1e-8
            ), (
                f"{func.__name__} of {type(pot).__name__} changes when doubling the nodes"
            )
    return None


def test_ellipsoidal_shapes_and_input_checks():
    pot = _ellipsoidal_test_potentials(glorder=50)[1]
    assert isinstance(lensing.ellipsoidal.surface_density(pot, 1.0, 0.5), float)
    assert all(
        isinstance(a, float) for a in lensing.ellipsoidal.deflection(pot, 1.0, 0.5)
    )
    assert all(isinstance(a, float) for a in lensing.ellipsoidal.hessian(pot, 1.0, 0.5))
    xs = numpy.linspace(-1.0, 1.0, 12).reshape((3, 4))
    assert lensing.ellipsoidal.surface_density(pot, xs, 0.3).shape == (3, 4)
    assert lensing.ellipsoidal.deflection(pot, xs, 0.3)[1].shape == (3, 4)
    assert lensing.ellipsoidal.hessian(pot, xs, 0.3)[2].shape == (3, 4)
    # array and scalar evaluation agree
    assert (
        numpy.fabs(
            lensing.ellipsoidal.deflection(pot, xs, 0.3)[0][1, 2]
            / lensing.ellipsoidal.deflection(pot, xs[1, 2], 0.3)[0]
            - 1.0
        )
        < 1e-13
    )
    # the center is evaluated at rmin and is finite
    with pytest.warns(galpyWarning, match="exactly at the center"):
        assert numpy.all(numpy.isfinite(lensing.ellipsoidal.deflection(pot, 0.0, 0.0)))
    # only single ellipsoidal potentials
    for notell in [potential.NFWPotential(amp=1.0, a=2.0), pot + pot]:
        with pytest.raises(TypeError, match="single EllipsoidalPotential"):
            lensing.ellipsoidal.deflection(notell, 1.0, 0.5)
    return None


def test_ellipsoidal_power_law_closed_form():
    # rho = r^-alpha: Sigma = sqrt(pi) Gamma([alpha-1]/2) / Gamma(alpha/2) R^(1-alpha)
    # and, for a spherical model, alpha_R = 8 pi Sigma R / (3-alpha); also
    # for alpha close to one, for which the line-of-sight integral
    # converges slowly
    from scipy import special

    R = numpy.array([1e-3, 0.1, 1.0, 20.0])
    for alpha in [1.1, 1.2, 1.8, 2.3, 2.9]:
        pot = potential.PowerTriaxialPotential(amp=1.0, alpha=alpha)
        exact = (
            pot._amp
            * numpy.sqrt(numpy.pi)
            * special.gamma(0.5 * (alpha - 1.0))
            / special.gamma(0.5 * alpha)
            * R ** (1.0 - alpha)
        )
        assert numpy.all(
            numpy.fabs(lensing.ellipsoidal.surface_density(pot, R, 0.0) / exact - 1.0)
            < 1e-12
        ), f"Surface density of a power law with alpha={alpha} is not the closed form"
        ax, ay = lensing.ellipsoidal.deflection(pot, 0.6 * R, 0.8 * R)
        assert numpy.all(
            numpy.fabs(
                numpy.sqrt(ax**2.0 + ay**2.0)
                / (8.0 * numpy.pi * exact * R / (3.0 - alpha))
                - 1.0
            )
            < 1e-12
        ), f"Deflection of a power law with alpha={alpha} is not the closed form"
    return None


def test_ellipsoidal_power_law_triaxial_closed_form():
    # The closed-form deflection and Hessian of a triaxial, rotated power
    # law agree with the one-dimensional integrals that are used for all
    # other profiles, and the Hessian with the derivative of the deflection
    from galpy.lensing.ellipsoidal import _deflection_and_hessian

    Rs = numpy.array([0.03, 0.4, 1.5, 12.0])
    phis = numpy.array([0.3, 1.9, 3.3, 5.5])
    x, y = Rs * numpy.cos(phis), Rs * numpy.sin(phis)
    h = 1e-3 * Rs
    for alpha, kw in [
        (1.3, {"b": 0.8, "c": 0.5}),
        (2.0, {"b": 0.6, "c": 0.3, "zvec": [0.3, -0.5, 0.8], "pa": 0.7}),
        (2.3, {"b": 0.3, "c": 0.1, "zvec": [0.9, 0.1, 0.3], "pa": -1.0}),
    ]:
        pot = potential.PowerTriaxialPotential(amp=1.3, alpha=alpha, **kw)
        ax, ay = lensing.ellipsoidal.deflection(pot, x, y)
        (qx, qy), _ = _deflection_and_hessian(pot, x, y, 256, 64, False)
        assert numpy.all(
            numpy.sqrt((ax - qx) ** 2.0 + (ay - qy) ** 2.0)
            / numpy.sqrt(qx**2.0 + qy**2.0)
            < 1e-12
        ), (
            f"Closed-form deflection of a power law with alpha={alpha} does not agree with the integral"
        )
        hess = numpy.array(lensing.ellipsoidal.hessian(pot, x, y))
        quad = numpy.array(_deflection_and_hessian(pot, x, y, 256, 64, True)[0])
        norm = numpy.sqrt(numpy.sum(quad**2.0, axis=0))
        assert numpy.all(
            numpy.sqrt(numpy.sum((hess - quad) ** 2.0, axis=0)) / norm < 1e-12
        ), (
            f"Closed-form Hessian of a power law with alpha={alpha} does not agree with the integral"
        )

        def defl(dx, dy, pot=pot):
            return numpy.array(lensing.ellipsoidal.deflection(pot, x + dx, y + dy))

        ddx = (
            8.0 * (defl(h, 0) - defl(-h, 0)) - (defl(2 * h, 0) - defl(-2 * h, 0))
        ) / (12.0 * h)
        assert numpy.all(numpy.fabs(hess[0] - ddx[0]) / norm < 1e-8) and numpy.all(
            numpy.fabs(hess[1] - ddx[1]) / norm < 1e-8
        ), (
            f"Closed-form Hessian of a power law with alpha={alpha} is not the derivative of the deflection"
        )
    return None


def test_ellipsoidal_power_law_near_alpha_one_and_large_amp():
    # alpha just above one (where a scale radius b of the power law would
    # overflow) and a large amplitude: spherical closed forms
    from scipy import special

    for alpha, amp in [
        (1.001, 1.0),
        (1.005, 1.0),
        (1.01, 1.0),
        (1.5, 1e30),
        (2.5, 1e-30),
    ]:
        pot = potential.PowerTriaxialPotential(amp=amp, alpha=alpha)
        sigma = (
            pot._amp
            * numpy.sqrt(numpy.pi)
            * special.gamma(0.5 * (alpha - 1.0))
            / special.gamma(0.5 * alpha)
        )
        ax, ay = lensing.ellipsoidal.deflection(pot, 1.0, 0.0)
        assert (
            numpy.fabs(ax / (8.0 * numpy.pi * sigma / (3.0 - alpha)) - 1.0) < 1e-12
        ), (
            f"Deflection of a power law with alpha={alpha}, amp={amp} is not the closed form"
        )
        assert numpy.fabs(ay) < 1e-12 * numpy.fabs(ax)
        pxx, pxy, pyy = lensing.ellipsoidal.hessian(pot, 1.0, 0.0)
        assert numpy.fabs((pxx + pyy) / (8.0 * numpy.pi * sigma) - 1.0) < 1e-12
        # psi_yy = alpha_R / R on the x axis
        assert numpy.fabs(pyy / ax - 1.0) < 1e-12
    # a triaxial, rotated model with alpha close to one is finite and
    # consistent with the surface density
    pot = potential.PowerTriaxialPotential(
        amp=1.0, alpha=1.001, b=0.6, c=0.3, zvec=[0.3, -0.5, 0.8], pa=0.7
    )
    pxx, pxy, pyy = lensing.ellipsoidal.hessian(pot, 0.7, -0.4)
    assert (
        numpy.fabs(
            (pxx + pyy)
            / (8.0 * numpy.pi * lensing.ellipsoidal.surface_density(pot, 0.7, -0.4))
            - 1.0
        )
        < 1e-12
    )
    assert numpy.all(numpy.isfinite(lensing.ellipsoidal.deflection(pot, 0.7, -0.4)))
    return None


def test_ellipsoidal_closed_form_profiles():
    # The closed forms of the line-of-sight integral of the density and of
    # its derivative agree with the quadrature, from far inside to far
    # outside the scale radius and around the scale radius, where the NFW
    # Hernquist, and Jaffe forms are 0/0 and a series is used
    from galpy.lensing.ellipsoidal import _abel

    es = numpy.array(
        [
            -0.26,
            -0.25,
            -0.2499,
            -0.1,
            -1e-3,
            -1e-8,
            0.0,
            1e-8,
            1e-3,
            0.1,
            0.2499,
            0.25,
            0.26,
        ]
    )
    for pot, scale, ximax in [
        (potential.TriaxialNFWPotential(amp=1.0, a=1.5), 1.5, 1e4),
        (potential.TriaxialHernquistPotential(amp=1.0, a=1.2), 1.2, 1e4),
        (potential.TriaxialJaffePotential(amp=1.0, a=2.0), 2.0, 1e6),
        (potential.PerfectEllipsoidPotential(amp=1.0, a=0.7), 0.7, 1e4),
        (potential.TriaxialGaussianPotential(amp=1.0, sigma=1.3), 1.3, 30.0),
    ]:
        xi = numpy.concatenate(
            (
                10.0 ** numpy.linspace(-8.0, numpy.log10(ximax), 97),
                scale * numpy.sqrt(1.0 + es),
                # around the switch to the expansion at large radii of the
                # Jaffe form (not for the Gaussian, which is zero there)
                scale
                * numpy.array([29.0, 29.999, 30.0, 30.001, 31.0])[
                    : 5 * (ximax > 100.0)
                ],
            )
        )
        for deriv in [False, True]:
            closed = _abel(pot, xi, 64, deriv=deriv)
            quad = _abel(pot, xi, 200, deriv=deriv, quadrature=True)
            assert numpy.all(numpy.isfinite(closed))
            assert numpy.all(numpy.fabs(closed / quad - 1.0) < 1e-11), (
                f"Closed-form projected profile of {type(pot).__name__} (deriv={deriv}) does not agree with the quadrature"
            )
    return None


def test_ellipsoidal_closed_form_not_inherited():
    # A subclass that changes the density must not get its parent's closed form
    from galpy.lensing.ellipsoidal import _abel, _abel_closed_form

    class SteeperNFW(potential.TriaxialNFWPotential):
        def _mdens(self, m):
            return self.a / m / (1.0 + m / self.a) ** 2.5

    pot = SteeperNFW(amp=1.0, a=1.5)
    xi = numpy.array([0.1, 1.0, 10.0])
    assert _abel_closed_form(pot, xi, False) is None
    assert numpy.all(
        numpy.fabs(_abel(pot, xi, 64) / _abel(pot, xi, 64, quadrature=True) - 1.0)
        < 1e-14
    )
    nfw = potential.TriaxialNFWPotential(amp=1.0, a=1.5)
    assert numpy.all(numpy.fabs(_abel(pot, xi, 64) / _abel(nfw, xi, 64) - 1.0) > 1e-3)
    return None


def test_ellipsoidal_power_law_divergent_projection_raises():
    # The projected mass of rho = r^-alpha diverges for alpha <= 1; the
    # closed form must not be continued there
    for alpha in [0.5, 0.8, 1.0, 3.0, 3.5]:
        pot = potential.PowerTriaxialPotential(amp=1.0, alpha=alpha)
        for func in [
            lensing.ellipsoidal.surface_density,
            lensing.ellipsoidal.deflection,
            lensing.ellipsoidal.hessian,
        ]:
            with pytest.raises(
                ValueError,
                match="diverges for alpha <= 1 and its central mass for alpha >= 3",
            ):
                func(pot, 1.0, 0.5)
    return None


def test_ellipsoidal_far_inside_scale_radius():
    # Positions many orders of magnitude inside the scale radius: the
    # line-of-sight integral has two very different scales
    R = numpy.array([1e-8, 1e-6, 1e-4])
    for pot in [
        potential.TriaxialNFWPotential(amp=1.0, a=1.5, b=0.8, c=0.6),
        potential.PerfectEllipsoidPotential(amp=1.0, a=1.0, b=0.8, c=0.6),
        potential.TriaxialGaussianPotential(amp=1.0, sigma=1.0, b=0.8, c=0.6),
        potential.TriaxialJaffePotential(amp=1.0, a=2.0, b=0.8, c=0.6),
    ]:
        for func, kw in [
            (lensing.ellipsoidal.surface_density, {"n": 192}),
            (lensing.ellipsoidal.deflection, {"n": 192, "nu": 256}),
            (lensing.ellipsoidal.hessian, {"n": 192, "nu": 256}),
        ]:
            coarse = numpy.atleast_2d(func(pot, R, 0.3 * R))
            fine = numpy.atleast_2d(func(pot, R, 0.3 * R, **kw))
            assert numpy.all(
                numpy.sqrt(numpy.sum((coarse - fine) ** 2.0, axis=0))
                / numpy.sqrt(numpy.sum(fine**2.0, axis=0))
                < 1e-10
            ), (
                f"{func.__name__} of {type(pot).__name__} is not converged far inside the scale radius"
            )
    return None


def test_ellipsoidal_convergence_warning():
    # Cases for which the nodes are not sufficient warn, naming the
    # integral, the size of the change, and the number of positions
    # Too few line-of-sight nodes, for a profile without a closed-form
    # projection
    pot = potential.TwoPowerTriaxialPotential(
        amp=1.0, a=2.0, alpha=1.5, beta=3.5, b=0.8, c=0.6
    )
    with pytest.warns(
        galpyWarning,
        match=r"line-of-sight integral of the density \(n\) is not converged at \d of 4 positions.*by up to \d\.\de-0\d",
    ):
        lensing.ellipsoidal.surface_density(
            pot, numpy.array([1e-6, 1e-5, 0.1, 1.0]), 0.0, n=6
        )
    # Too few nodes for the integral over the surface density
    pot = potential.PerfectEllipsoidPotential(amp=1.0, a=1.0, b=0.8, c=0.6)
    with pytest.warns(
        galpyWarning,
        match=r"one-dimensional integral over the surface density \(nu\) is not converged at 1 of 1",
    ):
        lensing.ellipsoidal.deflection(pot, 10.0, 3.0, nu=8)
    # A Gaussian (which is compared with three quarters of the nodes) with
    # too few nodes; positions far outside it use a series and do not count
    pot = potential.TriaxialGaussianPotential(amp=1.0, sigma=1.0, b=0.8, c=0.6)
    with pytest.warns(
        galpyWarning,
        match=r"not converged at 4 of 5 positions: using three quarters",
    ):
        lensing.ellipsoidal.deflection(
            pot, numpy.array([0.1, 1.0, 5.0, 8.0, 3e4]), 0.2, nu=8
        )
    # and none when converged, also for a component that is zero by symmetry
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        pot = potential.TriaxialNFWPotential(amp=1.0, a=1.5, b=0.8, c=0.6)
        lensing.ellipsoidal.hessian(pot, numpy.array([0.01, 1.0, 30.0]), 0.3)
        pot = potential.TriaxialJaffePotential(amp=1.0, a=2.0, b=0.8, c=0.6)
        lensing.ellipsoidal.hessian(pot, 1e-6, 0.0)
    return None


# Choice of method in the top-level functions
def test_method_default_vs_los_each_class():
    # Each ellipsoidal class, aligned and rotated: the default (fast) method
    # agrees with the line-of-sight projection
    x = numpy.array([0.05, 0.6, -1.3, 4.0])
    y = numpy.array([0.02, -0.4, 0.9, 2.5])
    rot = {"zvec": [0.3, -0.5, 0.8], "pa": 0.7}
    for kw in [{}, rot]:
        for pot in [
            potential.TriaxialNFWPotential(
                amp=1.3, a=1.5, b=0.8, c=0.6, glorder=400, **kw
            ),
            potential.TriaxialHernquistPotential(
                amp=2.0, a=1.2, b=0.5, c=0.3, glorder=400, **kw
            ),
            potential.TriaxialJaffePotential(
                amp=1.0, a=2.0, b=0.9, c=0.4, glorder=400, **kw
            ),
            # glorder: galpy's own force quadrature converges slowly for a
            # half-integer cusp (5e-8 at glorder=400, 8e-10 at 1600)
            potential.TwoPowerTriaxialPotential(
                amp=1.0, a=1.0, alpha=1.5, beta=3.5, b=0.7, c=0.5, glorder=1600, **kw
            ),
            potential.PerfectEllipsoidPotential(
                amp=1.0, a=0.7, b=0.6, c=0.3, glorder=400, **kw
            ),
            potential.TriaxialGaussianPotential(
                amp=1.0, sigma=1.3, b=0.8, c=0.5, glorder=400, **kw
            ),
            # alpha=2: for other slopes galpy's own force quadrature limits the
            # line-of-sight side (alpha=2.2: 9e-6 at glorder=400, 1e-7 at 6400)
            potential.PowerTriaxialPotential(
                amp=1.0, alpha=2.0, b=0.8, c=0.6, glorder=400, **kw
            ),
        ]:
            name = type(pot).__name__
            assert numpy.all(
                numpy.fabs(
                    lensing.surface_density(pot, x, y)
                    / lensing.surface_density(pot, x, y, method="los")
                    - 1.0
                )
                < 1e-9
            ), f"Default and line-of-sight surface density of {name} do not agree"
            ax, ay = lensing.deflection(pot, x, y)
            rx, ry = lensing.deflection(pot, x, y, method="los")
            assert numpy.all(
                numpy.sqrt((ax - rx) ** 2.0 + (ay - ry) ** 2.0)
                / numpy.sqrt(rx**2.0 + ry**2.0)
                < 1e-8
            ), f"Default and line-of-sight deflection of {name} do not agree"
            if not kw:
                # galpy has second derivatives for aligned ellipsoids only
                fast = numpy.array(lensing.hessian(pot, x, y))
                ref = numpy.array(lensing.hessian(pot, x, y, method="los"))
                assert numpy.all(
                    numpy.sqrt(numpy.sum((fast - ref) ** 2.0, axis=0))
                    / numpy.sqrt(numpy.sum(ref**2.0, axis=0))
                    < 1e-8
                ), f"Default and line-of-sight Hessian of {name} do not agree"
    return None


def test_method_sum_with_disk_and_wrapper():
    # In a sum, ellipsoidal components use the fast method and everything
    # else the line-of-sight projection
    x, y = numpy.array([0.3, -1.3]), numpy.array([-0.4, 0.9])
    tri = potential.TriaxialNFWPotential(
        amp=1.3, a=1.5, b=0.8, c=0.6, zvec=[0.3, -0.5, 0.8], pa=0.7, glorder=400
    )
    hern = potential.TriaxialHernquistPotential(
        amp=2.0, a=1.2, b=0.9, c=0.7, glorder=400
    )
    disk = potential.MiyamotoNagaiPotential(amp=0.7, a=0.5, b=0.3)
    wrap = potential.RotateAndTiltWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(amp=0.4, a=1.0, b=0.4),
        inclination=0.6,
        galaxy_pa=0.3,
        sky_pa=0.1,
    )
    pot = tri + disk + wrap + hern
    assert numpy.all(
        numpy.fabs(
            lensing.surface_density(pot, x, y)
            / lensing.surface_density(pot, x, y, method="los")
            - 1.0
        )
        < 1e-9
    )
    ax, ay = lensing.deflection(pot, x, y)
    rx, ry = lensing.deflection(pot, x, y, method="los")
    assert numpy.all(
        numpy.sqrt((ax - rx) ** 2.0 + (ay - ry) ** 2.0) / numpy.sqrt(rx**2.0 + ry**2.0)
        < 1e-8
    )
    # the sum is the sum of its parts
    px, py = lensing.deflection(tri + hern, x, y, method="ellipsoidal")
    qx, qy = lensing.deflection(disk + wrap, x, y)
    assert numpy.all(numpy.fabs(ax - px - qx) < 1e-12 * numpy.fabs(ax))
    assert numpy.all(numpy.fabs(ay - py - qy) < 1e-12 * numpy.fabs(ay))
    # also for the lensing potential and for scalars
    assert numpy.all(
        numpy.fabs(
            lensing.lensing_potential(tri + disk, x, y)
            - lensing.lensing_potential(tri + disk, x, y, method="los")
        )
        < 1e-8 * numpy.amax(numpy.fabs(lensing.lensing_potential(tri + disk, x, y)))
    )
    assert isinstance(lensing.surface_density(tri + disk, 1.0, 0.5), float)
    return None


def test_method_choice_and_errors():
    from galpy.lensing.projection import _split_components

    tri = potential.TriaxialNFWPotential(amp=1.3, a=1.5, b=0.8, c=0.6)
    disk = potential.MiyamotoNagaiPotential(amp=0.7, a=0.5, b=0.3)
    wrapped = potential.RotateAndTiltWrapperPotential(
        pot=tri, inclination=0.6, galaxy_pa=0.3, sky_pa=0.1
    )
    # the choice is by class: bare ellipsoids only
    fast, rest = _split_components(tri + disk + wrapped, None)
    assert fast == [tri] and len(list(rest)) == 2
    assert _split_components(tri, None) == ([tri], None)
    assert _split_components(tri + disk, "los")[0] == []

    # a subclass that overrides the density is not the ellipsoid of its _mdens
    class NotAnEllipsoid(potential.TriaxialNFWPotential):
        def _dens(self, R, z, phi=0.0, t=0.0):
            return 2.0 * super()._dens(R, z, phi=phi, t=t)

    odd = NotAnEllipsoid(amp=1.3, a=1.5, b=0.8, c=0.6)
    assert _split_components(odd, None) == ([], odd)
    assert (
        numpy.fabs(
            lensing.surface_density(odd, 1.0, 0.5)
            / lensing.surface_density(tri, 1.0, 0.5)
            - 2.0
        )
        < 1e-9
    )
    with pytest.raises(TypeError, match="single EllipsoidalPotential"):
        lensing.ellipsoidal.surface_density(odd, 1.0, 0.5)
    # errors
    with pytest.raises(TypeError, match="other components: MiyamotoNagaiPotential"):
        lensing.deflection(tri + disk, 1.0, 0.5, method="ellipsoidal")
    with pytest.raises(
        ValueError, match="method must be None, 'los', or 'ellipsoidal'"
    ):
        lensing.deflection(tri, 1.0, 0.5, method="fast")
    # a power law without a finite projection raises by default, it does
    # not fall back to the line-of-sight projection
    bad = potential.PowerTriaxialPotential(amp=1.0, alpha=0.8)
    with pytest.raises(ValueError, match="diverges for alpha <= 1"):
        lensing.surface_density(bad + disk, 1.0, 0.5)
    # and the line-of-sight projection, for which it diverges too, warns
    with pytest.warns(galpyWarning, match="not converged"):
        lensing.surface_density(bad, 1.0, 0.5, method="los")
    # nu and n_ellipsoidal reach the ellipsoidal components
    twopower = potential.TwoPowerTriaxialPotential(
        amp=1.0, a=2.0, alpha=1.5, beta=3.5, b=0.8, c=0.6
    )
    with pytest.warns(galpyWarning, match=r"density \(n\) is not converged"):
        lensing.surface_density(twopower, 1e-6, 0.0, n_ellipsoidal=6)
    with pytest.warns(galpyWarning, match=r"surface density \(nu\) is not converged"):
        lensing.deflection(twopower + disk, 10.0, 3.0, nu=8)
    return None


# Quantities that depend on the angular-diameter distances
def test_critical_surface_density():
    from astropy import constants, units

    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    pot = potential.NFWPotential(amp=1.0, a=2.0, ro=ro, vo=vo)
    Dd, Ds, Dds = 800.0 * units.Mpc, 1400.0 * units.Mpc, 900.0 * units.Mpc
    ref = (
        (constants.c**2.0 * Ds / (4.0 * numpy.pi * constants.G * Dd * Dds))
        .to(units.Msun / units.pc**2)
        .value
    )
    # physical output (Msun/pc^2), because ro and vo are set for pot
    out = lensing.critical_surface_density(pot, Dd, Ds, Dds)
    assert numpy.fabs(out / ref - 1.0) < 1e-10, (
        "Critical surface density does not agree with that from astropy constants"
    )
    # distances as floats are in units of ro
    assert (
        numpy.fabs(
            lensing.critical_surface_density(pot, 8e5 / ro, 14e5 / ro, 9e5 / ro) / out
            - 1.0
        )
        < 1e-13
    )
    # ro and vo can be given, also as Quantities; Sigma_cr in physical units
    # does not depend on them, in internal units it does
    assert (
        numpy.fabs(
            lensing.critical_surface_density(pot, Dd, Ds, Dds, use_physical=False)
            * conversion.surfdens_in_msolpc2(vo, ro)
            / ref
            - 1.0
        )
        < 1e-10
    )
    for kw in [
        {"ro": 5.0, "vo": 180.0},
        {"ro": 5.0 * units.kpc, "vo": 180.0 * units.km / units.s},
    ]:
        assert (
            numpy.fabs(
                lensing.critical_surface_density(pot, Dd, Ds, Dds, **kw) / ref - 1.0
            )
            < 1e-10
        )
    # the default scales are those of the potential, also in a sum
    assert (
        lensing.critical_surface_density(
            pot + potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1, ro=ro, vo=vo),
            Dd,
            Ds,
            Dds,
        )
        == out
    )
    for bad in [(-1.0, 2.0, 1.0), (1.0, 0.0, 1.0), (1.0, 2.0, -3.0)]:
        with pytest.raises(ValueError, match="must be positive"):
            lensing.critical_surface_density(pot, *bad)
    return None


def test_singular_isothermal_sphere_with_distances():
    # Singular isothermal sphere with circular velocity vc = sqrt(2) sigma:
    # Einstein radius theta_E = 4 pi (sigma/c)^2 D_ds / D_s,
    # kappa = gamma = theta_E / (2 theta), tangential shear, alpha = theta_E,
    # mu = 1 / (1 - theta_E / theta)
    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    pot = potential.PowerSphericalPotential(alpha=2.0, normalize=1.0, ro=ro, vo=vo)
    Dd, Ds, Dds = 1e5, 1.75e5, 1.1e5
    c = conversion._CIN10p5KMS * 1e5 / vo
    thetaE = 2.0 * numpy.pi / c**2.0 * Dds / Ds
    x = numpy.array([0.3, -1.2, 2.0, 0.01]) * thetaE * Dd
    y = numpy.array([0.4, 0.5, -3.0, 0.02]) * thetaE * Dd
    theta = numpy.sqrt(x**2.0 + y**2.0) / Dd
    kappa = lensing.convergence(pot, x, y, Dd, Ds, Dds)
    assert numpy.all(numpy.fabs(kappa / (thetaE / 2.0 / theta) - 1.0) < 1e-8), (
        "Convergence of the singular isothermal sphere is wrong"
    )
    # radians in internal units
    ax, ay = lensing.reduced_deflection(pot, x, y, Dd, Ds, Dds, use_physical=False)
    assert numpy.all(numpy.fabs(ax / (thetaE * x / Dd / theta) - 1.0) < 1e-8)
    assert numpy.all(numpy.fabs(ay / (thetaE * y / Dd / theta) - 1.0) < 1e-8)
    g1, g2 = lensing.shear(pot, x, y, Dd, Ds, Dds)
    # tangential: gamma_1 = -gamma cos 2phi, gamma_2 = -gamma sin 2phi
    phi = numpy.arctan2(y, x)
    gamma = thetaE / 2.0 / theta
    assert numpy.all(numpy.fabs(g1 + gamma * numpy.cos(2.0 * phi)) < 1e-8 * gamma)
    assert numpy.all(numpy.fabs(g2 + gamma * numpy.sin(2.0 * phi)) < 1e-8 * gamma)
    mu = lensing.magnification(pot, x, y, Dd, Ds, Dds)
    assert numpy.all(numpy.fabs(mu * (1.0 - thetaE / theta) - 1.0) < 1e-7), (
        "Magnification of the singular isothermal sphere is wrong"
    )
    # negative parity inside the Einstein radius
    assert numpy.all((mu < 0.0) == (theta < thetaE))
    return None


def test_distance_quantities_consistency():
    # For a triaxial halo plus a disk: kappa is Sigma / Sigma_cr and half the
    # trace of psi_ij, and the magnification is the inverse of the Jacobian
    # determinant of the lens mapping beta = theta - alpha(theta)
    pot = potential.TriaxialNFWPotential(
        amp=40.0, a=2.0, b=0.8, c=0.6, zvec=[0.3, -0.5, 0.8], pa=0.7
    ) + potential.MiyamotoNagaiPotential(amp=3.0, a=0.5, b=0.3)
    # distances such that the lens is close to critical at these positions
    Dd, Ds, Dds = 1e5, 2e5, 1.3e5
    sigma_cr = lensing.critical_surface_density(pot, Dd, Ds, Dds)
    scale = 0.03 / lensing.surface_density(pot, 0.5, 0.2) * sigma_cr
    pot = potential.TriaxialNFWPotential(
        amp=40.0 * scale, a=2.0, b=0.8, c=0.6, zvec=[0.3, -0.5, 0.8], pa=0.7
    ) + potential.MiyamotoNagaiPotential(amp=3.0 * scale, a=0.5, b=0.3)
    x, y = numpy.array([0.5, -0.3, 0.05]), numpy.array([0.2, 0.6, -0.02])
    args = (Dd, Ds, Dds)
    kappa = lensing.convergence(pot, x, y, *args)
    assert numpy.all(
        numpy.fabs(kappa / (lensing.surface_density(pot, x, y) / sigma_cr) - 1.0)
        < 1e-13
    )
    hxx, hxy, hyy = lensing.hessian(pot, x, y)
    strength = 1.0 / (4.0 * numpy.pi * sigma_cr)
    assert numpy.all(numpy.fabs(0.5 * strength * (hxx + hyy) / kappa - 1.0) < 1e-8), (
        "Convergence is not half the trace of the Hessian of the lensing potential"
    )
    g1, g2 = lensing.shear(pot, x, y, *args)
    mu = lensing.magnification(pot, x, y, *args)
    assert numpy.all(
        numpy.fabs(mu * ((1.0 - kappa) ** 2.0 - g1**2.0 - g2**2.0) - 1.0) < 1e-7
    )

    # Jacobian of the lens mapping by finite differences, in angle
    def beta(tx, ty):
        ax, ay = lensing.reduced_deflection(pot, tx * Dd, ty * Dd, *args)
        return tx - ax, ty - ay

    tx, ty, h = x / Dd, y / Dd, 1e-5 * 0.5 / Dd
    bxp, byp = beta(tx + h, ty)
    bxm, bym = beta(tx - h, ty)
    cxp, cyp = beta(tx, ty + h)
    cxm, cym = beta(tx, ty - h)
    det = ((bxp - bxm) * (cyp - cym) - (cxp - cxm) * (byp - bym)) / (2.0 * h) ** 2.0
    assert numpy.all(numpy.fabs(mu * det - 1.0) < 1e-6), (
        "Magnification is not the inverse Jacobian determinant of the lens mapping"
    )
    # keywords are passed on, scalars give scalars
    assert isinstance(lensing.convergence(pot, 0.5, 0.2, *args), float)
    assert (
        numpy.fabs(
            lensing.convergence(pot, 0.5, 0.2, *args, method="los", n=800)
            / lensing.convergence(pot, 0.5, 0.2, *args)
            - 1.0
        )
        < 1e-8
    )
    return None


def test_positions_with_units():
    # Positions (and rmin, ref) given as Quantities with units of length
    # give the same as the same lengths in internal units
    from astropy import units

    ro, vo = 8.0, 220.0
    tri = potential.TriaxialHernquistPotential(
        amp=2.0, a=1.2, b=0.8, c=0.6, ro=ro, vo=vo
    )
    disk = potential.MiyamotoNagaiPotential(amp=0.7, a=0.5, b=0.3, ro=ro, vo=vo)
    pot = tri + disk
    x, y = numpy.array([0.8, -0.3]), numpy.array([0.1, 0.6])
    xq, yq = x * ro * units.kpc, (y * ro * 1e3) * units.pc
    rmin, rminq = 1e-6, 1e-6 * ro * units.kpc

    def same(a, b):
        return numpy.all(numpy.array(a) == numpy.array(b))

    for func in [lensing.surface_density, lensing.deflection, lensing.hessian]:
        assert same(func(pot, xq, yq), func(pot, x, y)), (
            f"galpy.lensing.{func.__name__} with positions with units differs"
        )
        assert same(func(pot, xq, yq, rmin=rminq), func(pot, x, y, rmin=rmin))
        # scalars remain scalars
        assert same(func(pot, xq[0], yq[0]), func(pot, x[0], y[0]))
    for func in [
        lensing.ellipsoidal.surface_density,
        lensing.ellipsoidal.deflection,
        lensing.ellipsoidal.hessian,
    ]:
        assert same(func(tri, xq, yq, rmin=rminq), func(tri, x, y, rmin=rmin)), (
            f"galpy.lensing.ellipsoidal.{func.__name__} with positions with units differs"
        )
    assert same(
        lensing.lensing_potential(
            pot, xq, yq, ref=(0.5 * ro * units.kpc, 500.0 * ro * units.pc), rmin=rminq
        ),
        lensing.lensing_potential(pot, x, y, ref=(0.5, 0.5), rmin=rmin),
    )
    Dd, Ds, Dds = 800.0 * units.Mpc, 1400.0 * units.Mpc, 900.0 * units.Mpc
    for func in [
        lensing.convergence,
        lensing.reduced_deflection,
        lensing.shear,
        lensing.magnification,
    ]:
        assert same(func(pot, xq, yq, Dd, Ds, Dds), func(pot, x, y, Dd, Ds, Dds)), (
            f"galpy.lensing.{func.__name__} with positions with units differs"
        )
        assert same(
            func(pot, xq, yq, Dd, Ds, Dds, rmin=rminq),
            func(pot, x, y, Dd, Ds, Dds, rmin=rmin),
        )
        # with ro given, lengths with units are converted with that ro
        assert same(
            func(pot, xq, yq, Dd, Ds, Dds, ro=4.0, rmin=rminq),
            func(pot, 2.0 * x, 2.0 * y, Dd, Ds, Dds, ro=4.0, rmin=2.0 * rmin),
        )
    # the physical result does not depend on the length scale: the same
    # lens with ro = 16 kpc at the same physical position
    tri16 = potential.TriaxialHernquistPotential(
        amp=2.0, a=0.6, b=0.8, c=0.6, ro=16.0, vo=vo
    )
    tri8 = potential.TriaxialHernquistPotential(
        amp=2.0 * 2.0, a=1.2, b=0.8, c=0.6, ro=ro, vo=vo
    )
    assert numpy.all(
        numpy.fabs(
            lensing.convergence(tri16, xq, yq, Dd, Ds, Dds)
            / lensing.convergence(tri8, xq, yq, Dd, Ds, Dds)
            - 1.0
        )
        < 1e-12
    )
    # an angle is not a length (the functions that take the distances convert
    # angles, see test_physical_output_and_angles)
    with pytest.raises(units.UnitConversionError):
        lensing.surface_density(pot, 1.0 * units.arcsec, 1.0 * units.arcsec)
    # lists are still fine
    assert same(
        lensing.surface_density(pot, [0.8, -0.3], [0.1, 0.6]),
        lensing.surface_density(pot, x, y),
    )
    return None


def test_physical_output_and_angles():
    # galpy's physical output for every public function: with ro and vo set
    # for the potential the output is the internal one times the conversion
    # factor; use_physical=False, ro= and vo=, and quantity=True work as
    # elsewhere in galpy; and positions can be angles where the distance to
    # the deflector is known
    from astropy import units

    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    kw = {"amp": 2.0, "a": 1.2, "b": 0.8, "c": 0.6}
    tri = potential.TriaxialHernquistPotential(ro=ro, vo=vo, **kw)
    tri_int = potential.TriaxialHernquistPotential(**kw)
    disk = potential.MiyamotoNagaiPotential(amp=0.7, a=0.5, b=0.3, ro=ro, vo=vo)
    disk_int = potential.MiyamotoNagaiPotential(amp=0.7, a=0.5, b=0.3)
    pot, pot_int = tri + disk, tri_int + disk_int
    x, y = numpy.array([0.8, -0.3]), numpy.array([0.1, 0.6])
    Dd, Ds, Dds = 800.0 * units.Mpc, 1400.0 * units.Mpc, 900.0 * units.Mpc
    dist = (Dd, Ds, Dds)
    kms2 = (units.km / units.s) ** 2

    def factors(r, v):
        return {
            "surfdens": (
                conversion.surfdens_in_msolpc2(v, r),
                units.Msun / units.pc**2,
            ),
            "v2": (v**2.0, kms2),
            "force": (conversion.force_in_kmsMyr(v, r), units.km / units.s / units.Myr),
            "v2d": (v**2.0 * r, kms2 * units.kpc),
            "arcsec": (180.0 * 3600.0 / numpy.pi, units.arcsec),
            "none": (1.0, units.dimensionless_unscaled),
        }

    cases = [
        (lensing.surface_density, pot, pot_int, (), "surfdens"),
        (lensing.deflection, pot, pot_int, (), "v2"),
        (lensing.hessian, pot, pot_int, (), "force"),
        (lensing.lensing_potential, pot, pot_int, (), "v2d"),
        (lensing.ellipsoidal.surface_density, tri, tri_int, (), "surfdens"),
        (lensing.ellipsoidal.deflection, tri, tri_int, (), "v2"),
        (lensing.ellipsoidal.hessian, tri, tri_int, (), "force"),
        (lensing.convergence, pot, pot_int, dist, "none"),
        (lensing.reduced_deflection, pot, pot_int, dist, "arcsec"),
        (lensing.shear, pot, pot_int, dist, "none"),
        (lensing.magnification, pot, pot_int, dist, "none"),
    ]

    def close(a, b):
        a, b = numpy.array(a), numpy.array(b)
        return numpy.all(numpy.fabs(a - b) <= 1e-14 * numpy.fabs(b))

    for func, p, p_int, extra, kind in cases:
        name = func.__name__
        assert not name.startswith("_"), "Public function has a private name"
        # distances as Quantities need ro: give it for the potential without
        internal = numpy.array(
            func(p_int, x, y, *extra, ro=ro, vo=vo, use_physical=False)
            if extra
            else func(p_int, x, y)
        )
        fac, unit = factors(ro, vo)[kind]
        out = func(p, x, y, *extra)
        assert not isinstance(numpy.array(out).flat[0], units.Quantity)
        assert close(out, internal * fac), f"Physical output of {name} is wrong"
        assert close(func(p, x, y, *extra, use_physical=False), internal), (
            f"use_physical=False of {name} does not give internal units"
        )
        # quantity=True
        outq = func(p, x, y, *extra, quantity=True)
        for q, o in zip(
            outq if isinstance(outq, tuple) else (outq,),
            out if isinstance(out, tuple) else (out,),
        ):
            assert isinstance(q, units.Quantity), f"quantity=True of {name} failed"
            assert close(q.to(unit).value, o)
        # ro and vo as keywords, for a potential without them set
        if not extra:
            fac2, _ = factors(4.0, 110.0)[kind]
            assert close(
                func(p_int, x, y, ro=4.0, vo=110.0 * units.km / units.s),
                internal * fac2,
            ), f"Physical output of {name} with ro and vo keywords is wrong"
            # nothing set: internal units
            assert close(func(p_int, x, y), internal)
    # the critical surface density, tested against astropy constants in
    # test_critical_surface_density
    assert isinstance(
        lensing.critical_surface_density(pot, *dist, quantity=True), units.Quantity
    )
    # without ro and vo set, the reduced deflection is in radians
    Dd_int, Ds_int, Dds_int = 1e5, 1.75e5, 1.1e5
    rad = lensing.reduced_deflection(pot_int, x, y, Dd_int, Ds_int, Dds_int)
    arcsec = lensing.reduced_deflection(pot, x, y, Dd_int, Ds_int, Dds_int)
    assert close(arcsec, numpy.array(rad) * 180.0 * 3600.0 / numpy.pi)

    # Positions as angles: the same as the lengths D_d theta
    theta_x = (x * ro * units.kpc / Dd).to(
        units.arcsec, equivalencies=units.dimensionless_angles()
    )
    theta_y = (y * ro * units.kpc / Dd).to(
        units.mas, equivalencies=units.dimensionless_angles()
    )
    for func in [
        lensing.convergence,
        lensing.reduced_deflection,
        lensing.shear,
        lensing.magnification,
    ]:
        a = numpy.array(func(pot, theta_x, theta_y, *dist))
        b = numpy.array(func(pot, x, y, *dist))
        assert numpy.all(numpy.fabs(a - b) <= 1e-12 * numpy.fabs(b)), (
            f"{func.__name__} with positions as angles differs from that with lengths"
        )
    # rmin as an angle
    assert close(
        lensing.convergence(pot, theta_x, theta_y, *dist, rmin=1e-3 * units.arcsec),
        lensing.convergence(
            pot,
            theta_x,
            theta_y,
            *dist,
            rmin=(1e-3 * units.arcsec).to(units.rad).value * Dd,
        ),
    )

    # Einstein radius of a singular isothermal sphere in arcsec: the reduced
    # deflection has magnitude theta_E = 4 pi (sigma/c)^2 D_ds / D_s
    from astropy import constants

    sis = potential.PowerSphericalPotential(alpha=2.0, normalize=1.0, ro=ro, vo=vo)
    sigma = vo / numpy.sqrt(2.0) * units.km / units.s
    thetaE = (
        (4.0 * numpy.pi * (sigma / constants.c) ** 2.0 * Dds / Ds)
        .to(units.dimensionless_unscaled)
        .value
        * 180.0
        * 3600.0
        / numpy.pi
    )
    ax, ay = lensing.reduced_deflection(
        sis, 0.3 * units.arcsec, -0.7 * units.arcsec, *dist
    )
    assert numpy.fabs(numpy.hypot(ax, ay) / thetaE - 1.0) < 1e-10, (
        "Einstein radius of the singular isothermal sphere in arcsec is wrong"
    )
    # and the convergence is one half at the Einstein radius
    assert (
        numpy.fabs(
            lensing.convergence(sis, thetaE * units.arcsec, 0.0 * units.arcsec, *dist)
            - 0.5
        )
        < 1e-10
    )
    return None


# The Lens class
def test_Lens_external_shear_and_convergence():
    # Singular isothermal sphere with external shear and convergence against
    # the closed forms, in radians (potential without units)
    from galpy.util import conversion

    pot = potential.PowerSphericalPotential(alpha=2.0, normalize=1.0)
    Dd, Ds, Dds = 1e5, 1.75e5, 1.1e5
    c = conversion._CIN10p5KMS * 1e5 / 220.0
    thetaE = 2.0 * numpy.pi / c**2.0 * Dds / Ds
    g1, g2, ke = 0.05, -0.02, 0.03
    lens = lensing.Lens(pot, Dd, Ds, Dds, shear=(g1, g2), kappa_ext=ke)
    tx = numpy.array([0.3, -1.2, 2.0, 0.01]) * thetaE
    ty = numpy.array([0.4, 0.5, -3.0, 0.02]) * thetaE
    theta = numpy.sqrt(tx**2.0 + ty**2.0)
    phi = numpy.arctan2(ty, tx)
    kappa = thetaE / 2.0 / theta
    assert numpy.all(numpy.fabs(lens.convergence(tx, ty) / (kappa + ke) - 1.0) < 1e-10)
    ax, ay = lens.deflection(tx, ty)
    rx = thetaE * numpy.cos(phi) + (ke + g1) * tx + g2 * ty
    ry = thetaE * numpy.sin(phi) + g2 * tx + (ke - g1) * ty
    assert numpy.all(numpy.hypot(ax - rx, ay - ry) < 1e-10 * numpy.hypot(rx, ry))
    bx, by = lens.source_position(tx, ty)
    assert numpy.all(numpy.hypot(bx - tx + rx, by - ty + ry) < 1e-10 * theta)
    s1, s2 = lens.shear(tx, ty)
    r1 = -kappa * numpy.cos(2.0 * phi) + g1
    r2 = -kappa * numpy.sin(2.0 * phi) + g2
    assert numpy.all(numpy.hypot(s1 - r1, s2 - r2) < 1e-9 * numpy.hypot(r1, r2))
    mu = lens.magnification(tx, ty)
    ref = 1.0 / ((1.0 - kappa - ke) ** 2.0 - r1**2.0 - r2**2.0)
    assert numpy.all(numpy.fabs(mu / ref - 1.0) < 1e-7)
    pxx, pxy, pyy = lens.hessian(tx, ty)
    assert numpy.all(numpy.fabs(0.5 * (pxx + pyy) / (kappa + ke) - 1.0) < 1e-9), (
        "Half the trace of the Hessian of a Lens is not its convergence"
    )
    # the external terms add (kappa_ext + gamma_1, gamma_2, kappa_ext - gamma_1)
    # to the Hessian everywhere: gamma_1 > 0 stretches along x
    bare = lensing.Lens(pot, Dd, Ds, Dds)
    qxx, qxy, qyy = bare.hessian(tx, ty)
    assert numpy.all(numpy.fabs(pxx - qxx - (ke + g1)) < 1e-13)
    assert numpy.all(numpy.fabs(pxy - qxy - g2) < 1e-13)
    assert numpy.all(numpy.fabs(pyy - qyy - (ke - g1)) < 1e-13)
    only_g1 = lensing.Lens(
        potential.PowerSphericalPotential(alpha=2.0, amp=1e-12),
        Dd,
        Ds,
        Dds,
        shear=(0.1, 0.0),
    )
    # a source offset of (d,d) is seen at (d/[1-g1], d/[1+g1]): wider in x
    wx, wy = 1e-6 / 0.9, 1e-6 / 1.1
    bx, by = only_g1.source_position(wx, wy)
    assert numpy.fabs(bx / 1e-6 - 1.0) < 1e-6 and numpy.fabs(by / 1e-6 - 1.0) < 1e-6
    # scalars give scalars
    assert isinstance(lens.convergence(tx[0], ty[0]), float)
    return None


def test_Lens_agrees_with_functions():
    # Without external terms, the methods at angle theta are the functions
    # at the length D_d theta
    pot = potential.TriaxialNFWPotential(
        amp=4e6, a=2.0, b=0.8, c=0.6, zvec=[0.3, -0.5, 0.8], pa=0.7
    ) + potential.MiyamotoNagaiPotential(amp=3e5, a=0.5, b=0.3)
    Dd, Ds, Dds = 1e5, 2e5, 1.3e5
    lens = lensing.Lens(pot, Dd, Ds, Dds)
    x, y = numpy.array([0.5, -0.3, 0.05]), numpy.array([0.2, 0.6, -0.02])
    tx, ty = x / Dd, y / Dd
    args = (Dd, Ds, Dds)

    def same(a, b):
        a, b = numpy.array(a), numpy.array(b)
        return numpy.all(numpy.fabs(a - b) <= 1e-13 * numpy.fabs(b))

    assert same(lens.convergence(tx, ty), lensing.convergence(pot, x, y, *args))
    assert same(lens.deflection(tx, ty), lensing.reduced_deflection(pot, x, y, *args))
    assert same(lens.shear(tx, ty), lensing.shear(pot, x, y, *args))
    assert same(lens.magnification(tx, ty), lensing.magnification(pot, x, y, *args))
    assert same(
        lens.critical_surface_density(),
        lensing.critical_surface_density(pot, *args),
    )
    # keywords of the projections are passed on
    assert same(
        lens.convergence(tx, ty, method="los", n=200, rmin=1e-9),
        lensing.convergence(pot, x, y, *args, method="los", n=200, rmin=1e-9 * Dd),
    )
    # the Hessian is the derivative of the deflection, also with shear
    lens = lensing.Lens(pot, Dd, Ds, Dds, shear=(0.04, 0.03), kappa_ext=-0.02)
    h = 1e-6 / Dd
    pxx, pxy, pyy = lens.hessian(tx, ty)
    axp, ayp = lens.deflection(tx + h, ty)
    axm, aym = lens.deflection(tx - h, ty)
    bxp, byp = lens.deflection(tx, ty + h)
    bxm, bym = lens.deflection(tx, ty - h)
    assert numpy.all(numpy.fabs((axp - axm) / 2.0 / h - pxx) < 1e-6 * numpy.fabs(pxx))
    assert numpy.all(numpy.fabs((byp - bym) / 2.0 / h - pyy) < 1e-6 * numpy.fabs(pyy))
    assert numpy.all(numpy.fabs((ayp - aym) / 2.0 / h - pxy) < 1e-6 * numpy.fabs(pxx))
    assert numpy.all(numpy.fabs((bxp - bxm) / 2.0 / h - pxy) < 1e-6 * numpy.fabs(pxx))
    return None


def test_Lens_units():
    from astropy import units

    ro, vo = 8.0, 220.0
    kw = {"amp": 2e6, "a": 1.2, "b": 0.8, "c": 0.6}
    pot = potential.TriaxialHernquistPotential(ro=ro, vo=vo, **kw)
    pot_int = potential.TriaxialHernquistPotential(**kw)
    Dd, Ds, Dds = 800.0 * units.Mpc, 1400.0 * units.Mpc, 900.0 * units.Mpc
    lens = lensing.Lens(pot, Dd, Ds, Dds, shear=(0.05, -0.02), kappa_ext=0.03)
    arcsec = 180.0 * 3600.0 / numpy.pi
    # positions: angles, lengths in the lens plane, and radians agree
    tx, ty = (
        numpy.array([0.3, -0.5]) * units.arcsec,
        numpy.array([-700.0, 200.0]) * units.mas,
    )
    rx, ry = tx.to(units.rad).value, ty.to(units.rad).value
    lx, ly = rx * Dd.to(units.kpc), (ry * Dd).to(units.pc)

    def same(a, b):
        a, b = numpy.array(a), numpy.array(b)
        return numpy.all(numpy.fabs(a - b) <= 1e-12 * numpy.fabs(b))

    for name in [
        "convergence",
        "deflection",
        "source_position",
        "hessian",
        "shear",
        "magnification",
    ]:
        func = getattr(lens, name)
        out = func(tx, ty)
        assert same(func(rx, ry), out), f"Lens.{name} with radians differs"
        assert same(func(lx, ly), out), f"Lens.{name} with lengths differs"
        # physical output: arcsec for angles, nothing for the rest
        internal = numpy.array(func(tx, ty, use_physical=False))
        fac = arcsec if name in ["deflection", "source_position"] else 1.0
        assert same(out, internal * fac), f"Physical output of Lens.{name} is wrong"
        outq = func(tx, ty, quantity=True)
        for q in outq if isinstance(outq, tuple) else (outq,):
            assert isinstance(q, units.Quantity)
            assert q.unit == (
                units.arcsec if fac != 1.0 else units.dimensionless_unscaled
            )
    # rmin as an angle or a length
    assert same(
        lens.convergence(tx, ty, rmin=1.0 * units.mas),
        lens.convergence(tx, ty, rmin=(1.0 * units.mas).to(units.rad).value * Dd),
    )
    # a potential without units: radians, and distances in units of ro
    lens_int = lensing.Lens(pot_int, 1e5, 1.75e5, 1.125e5)
    lens_ro = lensing.Lens(pot_int, Dd, Ds, Dds, ro=ro, vo=vo)
    assert same(
        lens_int.deflection(rx, ry), numpy.array(lens_ro.deflection(rx, ry)) / arcsec
    )
    assert same(lens.critical_surface_density(), lens_ro.critical_surface_density())
    assert isinstance(lens.critical_surface_density(quantity=True), units.Quantity)
    # units that disagree with those of the potential, and bad distances
    with pytest.raises(AssertionError, match="not consistent"):
        lensing.Lens(pot, Dd, Ds, Dds, ro=9.0)
    with pytest.raises(ValueError, match="must be positive"):
        lensing.Lens(pot, Dd, -Ds, Dds)
    return None


def test_Lens_potential_and_time_delays():
    from astropy import constants, units

    ro, vo = 8.0, 220.0
    arcsec = 180.0 * 3600.0 / numpy.pi
    Dd, Ds, Dds = 800.0 * units.Mpc, 1400.0 * units.Mpc, 900.0 * units.Mpc
    # The gradient of the lensing potential is the reduced deflection, with
    # external shear and convergence, for a triaxial halo plus a disk
    pot = potential.TriaxialNFWPotential(
        amp=4e6, a=2.0, b=0.8, c=0.6, zvec=[0.3, -0.5, 0.8], pa=0.7, ro=ro, vo=vo
    ) + potential.MiyamotoNagaiPotential(amp=3e5, a=0.5, b=0.3, ro=ro, vo=vo)
    lens = lensing.Lens(pot, Dd, Ds, Dds, shear=(0.04, 0.03), kappa_ext=-0.02, zd=0.3)
    tx, ty = (
        numpy.array([0.9, -0.5, 0.2]) / arcsec,
        numpy.array([0.3, 1.1, -0.4]) / arcsec,
    )
    h = 1e-4 / arcsec
    kw = {"use_physical": False}
    ax, ay = lens.deflection(tx, ty, **kw)
    dx = (
        lens.lensing_potential(tx + h, ty, **kw)
        - lens.lensing_potential(tx - h, ty, **kw)
    ) / (2.0 * h)
    dy = (
        lens.lensing_potential(tx, ty + h, **kw)
        - lens.lensing_potential(tx, ty - h, **kw)
    ) / (2.0 * h)
    assert numpy.all(numpy.hypot(dx - ax, dy - ay) < 1e-7 * numpy.hypot(ax, ay)), (
        "Gradient of the lensing potential of a Lens is not its reduced deflection"
    )
    # zero at the reference position, which can be an angle or a length
    ref = (0.5 * units.arcsec, 0.2 * units.arcsec)
    assert numpy.fabs(lens.lensing_potential(*ref, ref=ref)) < 1e-15
    # differences do not depend on the reference
    psi = lens.lensing_potential(tx, ty)
    psi_ref = lens.lensing_potential(tx, ty, ref=ref)
    assert numpy.all(
        numpy.fabs((psi - psi[0]) - (psi_ref - psi_ref[0]))
        < 1e-9 * numpy.amax(numpy.fabs(psi - psi[0]))
    )
    # physical output: arcsec^2
    assert numpy.all(
        numpy.fabs(psi - lens.lensing_potential(tx, ty, **kw) * arcsec**2.0)
        < 1e-13 * numpy.fabs(psi)
    )
    assert lens.lensing_potential(tx, ty, quantity=True).unit == units.arcsec**2
    # Fermat potential: |theta - beta|^2 / 2 - psi, for a given source and
    # for the source of each ray
    bx, by = 0.1 / arcsec, -0.05 / arcsec
    fermat = lens.fermat_potential(tx, ty, bx, by, **kw)
    assert numpy.all(
        numpy.fabs(
            fermat
            - 0.5 * ((tx - bx) ** 2.0 + (ty - by) ** 2.0)
            + lens.lensing_potential(tx, ty, **kw)
        )
        < 1e-13 * numpy.fabs(fermat)
    )
    sx, sy = lens.source_position(tx, ty, **kw)
    own = lens.fermat_potential(tx, ty, **kw)
    each = numpy.array(
        [
            lens.fermat_potential(tx[ii], ty[ii], sx[ii], sy[ii], **kw)
            for ii in range(len(tx))
        ]
    )
    assert numpy.all(numpy.fabs(own - each) < 1e-12 * numpy.fabs(each))
    # the source position can be given with units
    assert numpy.all(
        numpy.fabs(
            lens.fermat_potential(tx, ty, 0.1 * units.arcsec, -50.0 * units.mas, **kw)
            - fermat
        )
        < 1e-12 * numpy.fabs(fermat)
    )
    # arrival time = (1 + zd) Dd Ds / (c Dds) x Fermat potential
    tdist = ((1.0 + 0.3) * Dd * Ds / Dds / constants.c).to(units.Gyr).value
    assert numpy.all(
        numpy.fabs(lens.arrival_time(tx, ty, bx, by) - tdist * fermat)
        < 1e-10 * numpy.fabs(tdist * fermat)
    ), "Arrival time is not the time-delay distance times the Fermat potential"
    # no deflector redshift: everything but the times works
    nozd = lensing.Lens(pot, Dd, Ds, Dds)
    nozd.fermat_potential(tx, ty)
    with pytest.raises(ValueError, match="require the deflector redshift"):
        nozd.arrival_time(tx, ty)
    with pytest.raises(ValueError, match="require the deflector redshift"):
        nozd.time_delays(tx, ty)

    # Singular isothermal sphere: images of a source at beta < theta_E are
    # at beta + theta_E and beta - theta_E, with delay
    # (1 + zd) Dd Ds / (c Dds) 2 theta_E beta, the nearer image later
    sis = potential.PowerSphericalPotential(alpha=2.0, normalize=1.0, ro=ro, vo=vo)
    lens = lensing.Lens(sis, Dd, Ds, Dds, zd=0.3)
    thetaE = numpy.hypot(*lens.deflection(1.0 * units.arcsec, 0.0 * units.arcsec))
    beta = 0.3 * thetaE
    x = numpy.array([beta + thetaE, beta - thetaE]) * units.arcsec
    y = numpy.zeros(2) * units.arcsec
    ref = (tdist * 2.0 * thetaE * beta / arcsec**2.0 * units.Gyr).to(units.day).value
    # As a Quantity, times are in days; as plain numbers, in Gyr
    delays = lens.time_delays(x, y, quantity=True)
    assert delays.unit == units.day and (
        lens.arrival_time(x, y, quantity=True).unit == units.day
    ), "Time delays as a Quantity are not in days"
    assert numpy.all(
        numpy.fabs(delays.value - lens.time_delays(x, y) * units.Gyr.to(units.day))
        <= 1e-13 * numpy.fabs(delays.value)
    ), "Time delays as plain numbers are not in Gyr"
    delays = delays.value
    assert delays[0] == 0.0
    assert numpy.fabs(delays[1] / ref - 1.0) < 1e-10, (
        "Time delay of the singular isothermal sphere is wrong"
    )
    # the same for the source given explicitly, in Gyr as plain output, and
    # independent of the zero point of the potential
    assert (
        numpy.fabs(
            lens.time_delays(x, y, beta * units.arcsec, 0.0 * units.arcsec)[1]
            * units.Gyr.to(units.day)
            / ref
            - 1.0
        )
        < 1e-10
    )
    assert (
        numpy.fabs(
            lens.time_delays(x, y, ref=(0.7 * units.arcsec, -0.3 * units.arcsec))[1]
            * units.Gyr.to(units.day)
            / ref
            - 1.0
        )
        < 1e-9
    )
    # several sources at once: images along the last axis
    xx = numpy.array(
        [[beta + thetaE, beta - thetaE], [2.0 * beta + thetaE, 2.0 * beta - thetaE]]
    )
    out = lens.time_delays(xx * units.arcsec, 0.0 * xx * units.arcsec)
    assert out.shape == (2, 2)
    assert numpy.fabs(out[1, 1] / out[0, 1] - 2.0) < 1e-9
    return None


def test_Lens_image_positions():
    from astropy import units

    ro, vo = 8.0, 220.0
    Dd, Ds, Dds = 800.0 * units.Mpc, 1400.0 * units.Mpc, 900.0 * units.Mpc
    # Singular isothermal sphere: images at beta + theta_E and, for
    # beta < theta_E, at beta - theta_E; no central image
    sis = potential.PowerSphericalPotential(alpha=2.0, normalize=1.0, ro=ro, vo=vo)
    lens = lensing.Lens(sis, Dd, Ds, Dds, zd=0.3)
    thetaE = numpy.hypot(*lens.deflection(1.0 * units.arcsec, 0.0 * units.arcsec))
    extent = 3.0 * thetaE * units.arcsec
    for beta in [0.3, 0.9, 0.99]:
        x, y = lens.image_positions(
            beta * thetaE * units.arcsec, 0.0 * units.arcsec, extent
        )
        assert len(x) == 2, "Singular isothermal sphere does not have two images"
        assert numpy.all(
            numpy.fabs(x / thetaE - numpy.array([beta - 1.0, beta + 1.0])) < 1e-9
        )
        assert numpy.all(numpy.fabs(y / thetaE) < 1e-9)
    x, y = lens.image_positions(1.2 * thetaE * units.arcsec, 0.0 * units.arcsec, extent)
    assert len(x) == 1 and numpy.fabs(x[0] / thetaE - 2.2) < 1e-9
    # off axis, and in radians for a source in radians
    arcsec = 180.0 * 3600.0 / numpy.pi
    x, y = lens.image_positions(
        0.3 * thetaE / arcsec,
        0.4 * thetaE / arcsec,
        3.0 * thetaE / arcsec,
        use_physical=False,
    )
    assert numpy.all(
        numpy.fabs(
            numpy.sort(numpy.hypot(x, y)) * arcsec / thetaE - numpy.array([0.5, 1.5])
        )
        < 1e-9
    )
    # nothing within a search disk that is too small
    x, y = lens.image_positions(
        1.2 * thetaE * units.arcsec, 0.0 * units.arcsec, 0.5 * thetaE * units.arcsec
    )
    assert len(x) == 0 and len(y) == 0
    # the images found give the closed-form time delay
    x, y = lens.image_positions(0.3 * thetaE * units.arcsec, 0.0 * units.arcsec, extent)
    delays = lens.time_delays(x[::-1] * units.arcsec, y[::-1] * units.arcsec)
    assert (
        numpy.fabs(delays[1] * units.Gyr.to(units.day) / 5.471202781960581 - 1.0) < 1e-9
    )

    # Singular isothermal ellipsoid with external shear: four images inside
    # the tangential caustic, two between it and the cut, one outside; every
    # image satisfies the lens equation and parities are as they must be
    ellipsoid = potential.PowerTriaxialPotential(
        alpha=2.0, amp=1.2 / 4.0 / numpy.pi, b=0.7, c=0.7, ro=ro, vo=vo
    )
    lens = lensing.Lens(ellipsoid, Dd, Ds, Dds, shear=(0.03, 0.01))
    expected = {0.02: 4, 0.05: 4, 0.06: 4, 0.07: 2, 0.08: 2, 0.3: 2, 0.5: 2, 0.8: 1}
    for beta, number in expected.items():
        bx, by = beta * thetaE * units.arcsec, 0.3 * beta * thetaE * units.arcsec
        x, y = lens.image_positions(bx, by, extent)
        assert len(x) == number, (
            f"Number of images of a source at {beta} Einstein radii is {len(x)}, not {number}"
        )
        sx, sy = lens.source_position(x * units.arcsec, y * units.arcsec)
        assert numpy.all(
            numpy.hypot(sx - bx.value, sy - by.value) < 1e-10 * extent.value
        ), "Image does not satisfy the lens equation"
        mu = lens.magnification(x * units.arcsec, y * units.arcsec)
        # one more image of positive parity than of negative parity, less
        # the central image that this singular lens does not have
        assert numpy.sum(mu > 0.0) == number // 2 + number % 2
        assert numpy.sum(mu < 0.0) == number // 2
        assert numpy.all(numpy.diff(x) >= 0.0), "Images are not ordered"

    # A source close to a caustic: the merging images are found (measured
    # limit with the default grid: 1e-5 Einstein radii inside a fold, 1e-4
    # inside a cusp); fold at 0.06948 along (1,0.3), and, without gamma_2,
    # cusps at 0.13616 on the x axis and 0.11302 on the y axis
    for shear, direction, caustic, inside in [
        ((0.03, 0.01), (1.0, 0.3), 0.06948, 5e-5),
        ((0.03, 0.0), (1.0, 0.0), 0.13616, 3e-4),
        ((0.03, 0.0), (0.0, 1.0), 0.11302, 3e-4),
    ]:
        lens = lensing.Lens(ellipsoid, Dd, Ds, Dds, shear=shear)
        for beta, number in [(caustic - inside, 4), (caustic + inside, 2)]:
            bx = beta * direction[0] * thetaE * units.arcsec
            by = beta * direction[1] * thetaE * units.arcsec
            x, y = lens.image_positions(bx, by, extent)
            assert len(x) == number, (
                f"Number of images {inside} Einstein radii from a caustic is {len(x)}, not {number}"
            )
            sx, sy = lens.source_position(x * units.arcsec, y * units.arcsec)
            assert numpy.all(
                numpy.hypot(sx - bx.value, sy - by.value) < 1e-10 * extent.value
            )

    # A cored lens has a central image: three images, the central one
    # strongly demagnified
    plummer = potential.PlummerPotential(amp=1.0, b=0.05, ro=ro, vo=vo)
    lens = lensing.Lens(plummer, Dd, Ds, Dds)
    x, y = lens.image_positions(
        0.2 * units.arcsec, 0.0 * units.arcsec, 6.0 * units.arcsec
    )
    assert len(x) == 3, "Cored lens does not have three images"
    mu = lens.magnification(x * units.arcsec, y * units.arcsec)
    assert numpy.fabs(x[1]) < 0.01 and 0.0 < mu[1] < 1e-3
    assert mu[0] < 0.0 < mu[2]
    sx, sy = lens.source_position(x * units.arcsec, y * units.arcsec)
    assert numpy.all(numpy.hypot(sx - 0.2, sy) < 6e-10)
    return None


def test_Lens_refine_images_fixed_form():
    # The refinement is a fixed number of Newton steps on given points: it
    # converges quadratically and returns the residual
    from galpy.lensing.Lens import _refine_images

    pot = potential.PowerSphericalPotential(alpha=2.0, normalize=1.0)
    lens = lensing.Lens(pot, 1e5, 1.75e5, 1.1e5)
    thetaE = numpy.hypot(*lens.deflection(1e-5, 0.0))
    fields = (lens._Dd, lens._strength, lens._shear, lens._kappa_ext)
    start_x = numpy.array([1.25, -0.6]) * thetaE
    start_y = numpy.array([0.05, 0.04]) * thetaE
    residuals = []
    for niter in [0, 1, 2, 3, 6]:
        x, y, res = _refine_images(
            pot, start_x, start_y, 0.3 * thetaE, 0.0, *fields, niter, thetaE
        )
        assert x.shape == start_x.shape
        residuals.append(numpy.amax(res) / thetaE)
    assert residuals[0] > 1e-2 and residuals[-1] < 1e-14
    assert residuals[2] < residuals[1] ** 1.5 and residuals[3] < residuals[2] ** 1.5
    assert numpy.all(numpy.fabs(x / thetaE - numpy.array([1.3, -0.7])) < 1e-13)
    # steps are shortened to maxstep
    x, y, res = _refine_images(
        pot, start_x, start_y, 0.3 * thetaE, 0.0, *fields, 1, 1e-3 * thetaE
    )
    assert numpy.all(
        numpy.hypot(x - start_x, y - start_y) <= 1e-3 * thetaE * (1.0 + 1e-12)
    )
    return None


def test_Lens_critical_curves_and_caustics():
    from astropy import units

    ro, vo = 8.0, 220.0
    Dd, Ds, Dds = 800.0 * units.Mpc, 1400.0 * units.Mpc, 900.0 * units.Mpc
    sis = potential.PowerSphericalPotential(alpha=2.0, normalize=1.0, ro=ro, vo=vo)
    lens = lensing.Lens(sis, Dd, Ds, Dds)
    thetaE = numpy.hypot(*lens.deflection(1.0 * units.arcsec, 0.0 * units.arcsec))
    extent = 3.0 * thetaE * units.arcsec
    # Singular isothermal sphere: the Einstein ring, with a caustic that is
    # a point, and no radial critical curve
    curves = lens.critical_curves(extent)
    assert len(curves) == 1
    x, y = curves[0]
    assert numpy.all(numpy.fabs(numpy.hypot(x, y) / thetaE - 1.0) < 1e-12)
    assert x[0] == x[-1] and y[0] == y[-1], "Critical curve is not closed"
    ((bx, by),) = lens.caustics(extent)
    assert numpy.all(numpy.hypot(bx, by) < 1e-12 * thetaE)
    # with external shear: det A = 1 - g^2 - (theta_E / theta)
    # (1 - g1 cos 2 phi - g2 sin 2 phi) = 0
    g1, g2 = 0.05, -0.03
    lens = lensing.Lens(sis, Dd, Ds, Dds, shear=(g1, g2))
    ((x, y),) = lens.critical_curves(extent)
    phi = numpy.arctan2(y, x)
    ref = (
        thetaE
        * (1.0 - g1 * numpy.cos(2.0 * phi) - g2 * numpy.sin(2.0 * phi))
        / (1.0 - g1**2.0 - g2**2.0)
    )
    assert numpy.all(numpy.fabs(numpy.hypot(x, y) - ref) < 1e-12 * thetaE), (
        "Critical curve of the singular isothermal sphere with shear is wrong"
    )
    # the points go once around, in order
    assert (
        numpy.fabs(
            numpy.fabs(numpy.sum(numpy.diff(numpy.unwrap(phi)))) - 2.0 * numpy.pi
        )
        < 1e-8
    )
    # the magnification is infinite on the curve, and of opposite sign on
    # either side
    inside = lens.magnification(0.999 * x * units.arcsec, 0.999 * y * units.arcsec)
    outside = lens.magnification(1.001 * x * units.arcsec, 1.001 * y * units.arcsec)
    assert numpy.all(inside < -100.0) and numpy.all(outside > 100.0)
    # without the refinement, the contour of the grid is good to the grid
    ((x0, y0),) = lens.critical_curves(extent, niter=0)
    phi0 = numpy.arctan2(y0, x0)
    ref0 = (
        thetaE
        * (1.0 - g1 * numpy.cos(2.0 * phi0) - g2 * numpy.sin(2.0 * phi0))
        / (1.0 - g1**2.0 - g2**2.0)
    )
    err0 = numpy.amax(numpy.fabs(numpy.hypot(x0, y0) - ref0)) / thetaE
    assert 1e-6 < err0 < 1e-2
    # radians for a potential without units and with use_physical=False
    ((xr, yr),) = lens.critical_curves(extent, use_physical=False)
    assert numpy.all(numpy.fabs(xr * 180.0 * 3600.0 / numpy.pi - x) < 1e-12 * thetaE)
    ((xq, yq),) = lens.critical_curves(extent, quantity=True)
    assert xq.unit == units.arcsec

    # Singular isothermal ellipsoid: the critical curve is the ellipse
    # kappa = 1/2; with shear along the axes the cusps of the caustic are
    # where the number of images changes from four to two
    ellipsoid = potential.PowerTriaxialPotential(
        alpha=2.0, amp=1.2 / 4.0 / numpy.pi, b=0.7, c=0.7, ro=ro, vo=vo
    )
    lens = lensing.Lens(ellipsoid, Dd, Ds, Dds)
    ((x, y),) = lens.critical_curves(extent)
    m2 = x**2.0 + y**2.0 / 0.7**2.0
    assert numpy.all(numpy.fabs(m2 / numpy.mean(m2) - 1.0) < 1e-12)
    assert numpy.all(
        numpy.fabs(lens.convergence(x * units.arcsec, y * units.arcsec) - 0.5) < 1e-12
    )
    lens = lensing.Lens(ellipsoid, Dd, Ds, Dds, shear=(0.03, 0.0))
    ((bx, by),) = lens.caustics(extent)
    for cusp, direction in [(numpy.amax(bx), (1.0, 0.0)), (numpy.amax(by), (0.0, 1.0))]:
        for offset, number in [(-1e-3 * thetaE, 4), (1e-3 * thetaE, 2)]:
            x, y = lens.image_positions(
                (cusp + offset) * direction[0] * units.arcsec,
                (cusp + offset) * direction[1] * units.arcsec,
                extent,
            )
            assert len(x) == number, (
                "Number of images does not change by two across the caustic"
            )

    # A cored lens has a radial critical curve inside the tangential one
    plummer = potential.PlummerPotential(amp=1.0, b=0.05, ro=ro, vo=vo)
    lens = lensing.Lens(plummer, Dd, Ds, Dds)
    curves = lens.critical_curves(6.0 * units.arcsec)
    assert len(curves) == 2
    radii = sorted(numpy.mean(numpy.hypot(x, y)) for x, y in curves)
    assert radii[0] < 0.2 * radii[1]
    for x, y in curves:
        assert numpy.all(
            numpy.fabs(1.0 / lens.magnification(x * units.arcsec, y * units.arcsec))
            < 1e-9
        ), "Inverse magnification is not zero on a critical curve"
    return None


def _inclined_gaussians():
    # Gaussian components of different widths, shapes and orientations
    return [
        potential.TriaxialGaussianPotential(
            amp=amp,
            sigma=sigma,
            b=b,
            c=c,
            zvec=[0.3, numpy.sin(inc), numpy.cos(inc)],
            pa=pa,
        )
        for amp, sigma, b, c, inc, pa in [
            (1.0, 0.3, 1.0, 0.6, 1.1, 0.0),
            (2.5, 1.0, 0.8, 0.5, 0.4, 0.7),
            (0.7, 3.0, 0.9, 0.2, 1.5, -0.3),
            (1.3, 0.2, 1.0, 0.9, 0.9, 0.2),
        ]
    ]


def test_gaussian_kernel_vs_generic_ellipsoidal_code():
    # The kernel for Gaussian components is the same integral as that of
    # the other profiles, for a batch of one and for several components
    from galpy.lensing import ellipsoidal

    pots = _inclined_gaussians()
    x = numpy.array([[1e-4, 0.05, 0.6], [-1.3, 2.0, 0.0]])
    y = numpy.array([[-3e-4, 0.02, -0.4], [0.9, 1.5, 1.0]])
    for hess, func in [(False, lensing.deflection), (True, lensing.hessian)]:
        total = None
        for pot in pots:
            generic, _ = ellipsoidal._deflection_and_hessian(pot, x, y, 64, 64, hess)
            generic = numpy.array(generic)
            single = numpy.array(func(pot, x, y, nu=64))
            size = numpy.sqrt(numpy.sum(generic**2.0, axis=0))
            assert numpy.all(numpy.fabs(single - generic) < 1e-13 * size), (
                "Gaussian kernel for one component differs from the generic "
                "ellipsoidal integral"
            )
            total = generic if total is None else total + generic
        batch = numpy.array(func(sum(pots[1:], pots[0]), x, y, nu=64))
        size = numpy.sqrt(numpy.sum(total**2.0, axis=0))
        assert numpy.all(numpy.fabs(batch - total) < 1e-13 * size), (
            "Gaussian kernel for several components differs from the sum of "
            "the generic ellipsoidal integrals"
        )


def test_gaussian_kernel_blocks_and_mixed_sum():
    # Results do not depend on the block size, and Gaussians mixed with
    # other profiles and non-ellipsoidal components give the sum
    from galpy.lensing import ellipsoidal

    pots = _inclined_gaussians()
    nfw = potential.TriaxialNFWPotential(amp=1.0, a=2.0, b=0.9, c=0.7)
    plummer = potential.PlummerPotential(amp=1.0, b=0.5)
    rng = numpy.random.default_rng(4)
    x, y = rng.uniform(-3.0, 3.0, (2, 7, 11))
    whole = numpy.array(lensing.deflection(pots[0] + pots[1] + pots[2], x, y))
    block = ellipsoidal._GAUSSIAN_BLOCK
    try:
        # 384 rows: blocks of five positions, the last one incomplete
        ellipsoidal._GAUSSIAN_BLOCK = 5 * 384
        blocked = numpy.array(lensing.deflection(pots[0] + pots[1] + pots[2], x, y))
    finally:
        ellipsoidal._GAUSSIAN_BLOCK = block
    assert numpy.all(numpy.fabs(blocked - whole) < 1e-13 * numpy.fabs(whole).max()), (
        "Gaussian kernel depends on the block size"
    )
    for func in [lensing.deflection, lensing.hessian]:
        mixed = numpy.array(func(pots[0] + nfw + pots[1] + plummer, x, y))
        separate = sum(
            numpy.array(func(pot, x, y)) for pot in [pots[0], nfw, pots[1], plummer]
        )
        assert numpy.all(
            numpy.fabs(mixed - separate) < 1e-13 * numpy.fabs(separate).max()
        ), "Sum of Gaussians and other components is not the sum of the components"
    # no positions
    ax, ay = lensing.deflection(pots[0] + pots[1], numpy.zeros(0), numpy.zeros(0))
    assert ax.shape == (0,) and ay.shape == (0,)


def test_gaussian_kernel_norm_and_negative_amplitude():
    # The norm of the convergence check uses the absolute values of the
    # amplitudes: it is the length of the deflection over sqrt(2) when all
    # are positive and does not cancel when two components nearly do
    from galpy.lensing import ellipsoidal

    pots = _inclined_gaussians()
    x = numpy.array([0.01, 0.5, 2.0, 6.0])
    y = numpy.array([0.02, -0.3, 1.0, 3.0])
    out, norm = ellipsoidal._gaussian_kernel(pots, x, y, 64, False)
    assert numpy.all(
        numpy.fabs(numpy.hypot(*out) / norm / numpy.sqrt(2.0) - 1.0) < 1e-13
    ), "Norm of the deflection of positive Gaussians is not its length over sqrt(2)"
    out, norm = ellipsoidal._gaussian_kernel(pots, x, y, 64, True)
    assert numpy.all(norm > 0.0) and numpy.all(
        numpy.fabs(numpy.array(out)) < 2.0 * norm
    ), "Norm of the Hessian of positive Gaussians does not bound its components"
    kwargs = dict(b=1.0, c=0.6, zvec=[0.0, numpy.sin(1.0), numpy.cos(1.0)])
    pair = [
        potential.TriaxialGaussianPotential(amp=1.0, sigma=1.0, **kwargs),
        potential.TriaxialGaussianPotential(amp=-0.999, sigma=1.001, **kwargs),
    ]
    for hess, func in [(False, lensing.deflection), (True, lensing.hessian)]:
        out, norm = ellipsoidal._gaussian_kernel(pair, x, y, 64, hess)
        _, positive = ellipsoidal._gaussian_kernel(pair[:1], x, y, 64, hess)
        assert numpy.all(norm > 1.9 * positive), (
            "Norm of nearly cancelling Gaussians is not that of the sum of "
            "their absolute values"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", galpyWarning)
            both = numpy.array(func(pair[0] + pair[1], x, y))
        separate = numpy.array(func(pair[0], x, y)) + numpy.array(func(pair[1], x, y))
        assert numpy.all(numpy.fabs(both - separate) < 1e-13 * norm), (
            "Nearly cancelling Gaussians are not the sum of the two"
        )


def test_gaussian_kernel_weights_positive():
    # The norm above assumes that every row has a positive weight and a
    # positive-definite matrix; also for a flat, nearly edge-on Gaussian
    from galpy.lensing import ellipsoidal

    pot = potential.TriaxialGaussianPotential(
        amp=1.0, sigma=1.0, b=0.3, c=0.02, zvec=[0.2, numpy.sin(1.5), numpy.cos(1.5)]
    )
    for nu in [8, 64, 512]:
        _, W, absW, f, i00, i01, i11 = ellipsoidal._gaussian_rows([pot], nu)
        assert numpy.all(W > 0.0) and numpy.all(W == absW) and numpy.all(f > 0.0)
        assert numpy.all(i00 > 0.0) and numpy.all(i00 * i11 - i01**2.0 > 0.0)


def test_gaussian_far_field():
    # Beyond ten projected major-axis widths the deflection and Hessian of
    # a Gaussian come from its multipole series; against the integral over
    # u with many nodes, on both sides of the switch, for round to very
    # flat Gaussians
    from galpy.lensing import ellipsoidal

    phi = numpy.linspace(0.05, 2.0 * numpy.pi, 12)
    for b, c, inc in [
        (1.0, 1.0, 0.0),
        (0.8, 0.9, 0.3),
        (0.8, 0.5, 1.0),
        (0.8, 0.02, 1.5),
    ]:
        pot = potential.TriaxialGaussianPotential(
            amp=1.3,
            sigma=0.7,
            b=b,
            c=c,
            zvec=[0.2, numpy.sin(inc), numpy.cos(inc)],
            pa=0.4,
        )
        P, _ = ellipsoidal._projected_shape(pot)
        major = 0.7 * numpy.sqrt(numpy.linalg.eigvalsh(P).max())
        for hess, func in [(False, lensing.deflection), (True, lensing.hessian)]:
            for R in [9.0, 9.999, 10.001, 11.0, 30.0]:
                x, y = R * major * numpy.cos(phi), R * major * numpy.sin(phi)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", galpyWarning)
                    out = numpy.array(func(pot, x, y))
                ref = numpy.array(
                    ellipsoidal._gaussian_kernel([pot], x, y, 1024, hess)[0]
                )
                size = numpy.sqrt(numpy.sum(ref**2.0, axis=0))
                assert numpy.all(
                    numpy.sqrt(numpy.sum((out - ref) ** 2.0, axis=0)) < 1e-12 * size
                ), (
                    f"Gaussian {'Hessian' if hess else 'deflection'} at {R} widths "
                    "differs from the integral with many nodes"
                )
                if hess and R > 10.0:
                    assert numpy.all(out[0] + out[2] == 0.0), (
                        "Far-field Hessian of a Gaussian is not traceless"
                    )
    return None


def test_gaussian_far_field_against_closed_forms():
    # Independent of the integral over u: very far out the field is that of
    # a point mass, and on the far side of the switch that of the closed
    # form with the complex error function, 4 M <1 / (z - d g)> for a unit
    # Gaussian variable g and d^2 = sigma^2 (1 - q^2), which is
    # -4 M i sqrt(pi/2) w(z / [sqrt(2) d]) / d above the major axis
    from scipy import special

    M, sigma, q = 1.3, 0.7, 0.4
    pot = potential.TriaxialGaussianPotential(amp=M, sigma=sigma, b=q, c=1.0)
    d = sigma * numpy.sqrt(1.0 - q**2.0)
    phi = numpy.linspace(0.05, numpy.pi - 0.05, 9)
    for R in [10.5, 20.0, 300.0]:
        x, y = R * sigma * numpy.cos(phi), R * sigma * numpy.sin(phi)
        z = x + 1j * y
        closed = (
            -4.0
            * M
            * 1j
            * numpy.sqrt(numpy.pi / 2.0)
            / d
            * special.wofz(z / numpy.sqrt(2.0) / d)
        )
        ax, ay = lensing.deflection(pot, x, y)
        assert numpy.all(
            numpy.abs(ax - 1j * ay - closed) < 1e-13 * numpy.abs(closed)
        ), "Far-field deflection of a Gaussian differs from the closed form"
    # 1e8 sigma: a point mass, deflection 4 M / R and Hessian of 4 M ln R
    rng = numpy.random.default_rng(5)
    x, y = 1e8 * sigma * rng.normal(size=(2, 6))
    R2 = x**2.0 + y**2.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        ax, ay = lensing.deflection(pot, x, y)
        hxx, hxy, hyy = lensing.hessian(pot, x, y)
    assert numpy.all(numpy.fabs(ax / (4.0 * M * x / R2) - 1.0) < 1e-13)
    assert numpy.all(numpy.fabs(ay / (4.0 * M * y / R2) - 1.0) < 1e-13)
    assert numpy.all(
        numpy.fabs(hxx - 4.0 * M * (y**2.0 - x**2.0) / R2**2.0) < 1e-13 * 4.0 * M / R2
    )
    assert numpy.all(numpy.fabs(hxy + 8.0 * M * x * y / R2**2.0) < 1e-13 * 4.0 * M / R2)
    assert numpy.all(hyy == -hxx)
    return None


def test_gaussian_far_field_sums():
    # Each position uses the series for the components it is far from and
    # the integral for the others; a lens with very narrow components is
    # accurate at the default settings without a warning, also with a
    # negative amplitude
    from galpy.lensing import ellipsoidal

    pots = [
        potential.TriaxialGaussianPotential(
            amp=amp,
            sigma=sigma,
            b=0.9,
            c=c,
            zvec=[0.0, numpy.sin(1.2), numpy.cos(1.2)],
            pa=pa,
        )
        for amp, sigma, c, pa in [
            (1.0, 1e-7, 0.5, 0.0),
            (-0.4, 1e-4, 0.8, 0.5),
            (2.0, 0.02, 0.3, 1.0),
            (1.5, 0.5, 0.7, 1.5),
            (3.0, 8.0, 0.6, 2.0),
        ]
    ]
    rng = numpy.random.default_rng(6)
    x, y = rng.uniform(-3.0, 3.0, (2, 4, 9))
    x[0, :3], y[0, :3] = [1e-6, 3e-4, 0.1], [2e-6, -1e-4, 0.15]
    total = pots[0] + pots[1] + pots[2] + pots[3] + pots[4]
    for hess, func in [(False, lensing.deflection), (True, lensing.hessian)]:
        with warnings.catch_warnings():
            warnings.simplefilter("error", galpyWarning)
            out = numpy.array(func(total, x, y))
        ref = numpy.array(ellipsoidal._gaussian_kernel(pots, x, y, 4096, hess)[0])
        size = numpy.sqrt(numpy.sum(ref**2.0, axis=0))
        assert numpy.all(
            numpy.sqrt(numpy.sum((out - ref) ** 2.0, axis=0)) < 3e-12 * size
        ), "Sum of Gaussians of very different widths differs from the integral"
        separate = sum(numpy.array(func(pot, x, y)) for pot in pots)
        assert numpy.all(
            numpy.sqrt(numpy.sum((out - separate) ** 2.0, axis=0)) < 1e-13 * size
        ), "Sum of Gaussians is not the sum of the single Gaussians"
    # blocks of positions
    block = ellipsoidal._GAUSSIAN_BLOCK
    whole = numpy.array(lensing.deflection(total, x, y))
    try:
        ellipsoidal._GAUSSIAN_BLOCK = 7 * 8 * 5
        blocked = numpy.array(lensing.deflection(total, x, y))
    finally:
        ellipsoidal._GAUSSIAN_BLOCK = block
    assert numpy.all(numpy.fabs(blocked - whole) <= 1e-13 * numpy.fabs(whole).max())
    return None


def test_gaussian_and_other_profile_use_their_own_defaults():
    # A sum of a Gaussian and another profile uses each one's default nodes
    pot = potential.TriaxialGaussianPotential(amp=1.0, sigma=1.0, b=1.0, c=0.5)
    nfw = potential.TriaxialNFWPotential(amp=1.0, a=2.0, b=0.9, c=0.7)
    x, y = numpy.array([0.3, 2.0, 5.0]), numpy.array([0.1, -1.0, 4.0])
    both = numpy.array(lensing.deflection(pot + nfw, x, y))
    separate = numpy.array(lensing.deflection(pot, x, y, nu=128)) + numpy.array(
        lensing.deflection(nfw, x, y, nu=64)
    )
    assert numpy.all(numpy.fabs(both - separate) < 1e-13 * numpy.fabs(separate).max())
    return None


def test_only_the_center_is_replaced():
    # rmin replaces the position x = y = 0 only: every other position is
    # evaluated as given, however small its radius
    from astropy import constants, units

    # Light grazing the Sun: 1.75 arcsec, by default
    sun = potential.KeplerPotential(amp=1.0 * units.Msun, ro=8.0, vo=220.0)
    ax, ay = lensing.deflection(sun, 1.0 * units.Rsun, 0.0 * units.Rsun)
    arcsec = (
        ax
        / constants.c.to_value(units.km / units.s) ** 2.0
        * units.rad.to(units.arcsec)
    )
    assert numpy.fabs(arcsec - 1.7512) < 1e-4 and ay == 0.0, (
        "Deflection of light grazing the Sun is not 1.75 arcsec"
    )
    # Point mass and singular isothermal sphere at 1e-14, generic path
    kepler = potential.KeplerPotential(amp=1.3)
    sis = potential.PowerSphericalPotential(amp=1.3, alpha=2.0)
    x, y = 1e-14 * numpy.cos(0.7), 1e-14 * numpy.sin(0.7)
    ax, ay = lensing.deflection(kepler, x, y)
    assert numpy.fabs(numpy.hypot(ax, ay) / (4.0 * 1.3 / 1e-14) - 1.0) < 1e-12
    ax, ay = lensing.deflection(sis, x, y)
    assert numpy.fabs(numpy.hypot(ax, ay) / (8.0 * numpy.pi**2.0 * 1.3) - 1.0) < 1e-12
    assert numpy.fabs(ay / ax - numpy.tan(0.7)) < 1e-12
    assert (
        numpy.fabs(lensing.surface_density(sis, x, y) / (numpy.pi * 1.3 / 1e-14) - 1.0)
        < 1e-12
    )
    # Closed-form ellipsoidal profile at 1e-14: same as with more nodes
    nfw = potential.TriaxialNFWPotential(amp=1.3, a=2.0, b=0.8, c=0.6)
    ax, ay = lensing.deflection(nfw, x, y)
    bx, by = lensing.deflection(nfw, x, y, nu=256)
    assert numpy.hypot(ax - bx, ay - by) < 1e-12 * numpy.hypot(bx, by)
    assert numpy.hypot(ax, ay) < 1e-10, "Position at 1e-14 was moved outward"
    # A cored model at 1e-10 of the generic path is not resolved by the
    # default nodes: it warns rather than return the value at rmin
    plummer = potential.PlummerPotential(amp=1.3, b=2.0)
    with pytest.warns(galpyWarning, match="not converged"):
        lensing.deflection(plummer, 1e-10, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", galpyWarning)
        # with more nodes a small radius is right where it is (the rule
        # for many more nodes is slow to build, so not 1e-8 here)
        ax, _ = lensing.deflection(plummer, 1e-6, 0.0, n=1600)
    assert numpy.fabs(ax / (4.0 * 1.3 * 1e-6 / (1e-12 + 4.0)) - 1.0) < 1e-8
    # The center itself: finite for every quantity, equal to (rmin, 0), also
    # in an array with other positions, which are unchanged
    xs, ys = numpy.array([0.0, 0.0, 1e-12, 0.3]), numpy.array([0.0, 1e-12, 0.0, 0.0])
    for pot in [kepler, sis, nfw]:
        for func in [
            lensing.surface_density,
            lensing.deflection,
            lensing.hessian,
            lensing.lensing_potential,
        ]:
            with pytest.warns(
                galpyWarning, match="1 position.s. exactly at the center"
            ):
                out = numpy.array(func(pot, xs, ys))
            assert numpy.all(numpy.isfinite(out)), (
                f"{func.__name__} is not finite at the center"
            )
            at_rmin = numpy.array(func(pot, 1e-8, 0.0))
            assert numpy.all(out[..., 0] == at_rmin), (
                f"{func.__name__} at the center is not that at (rmin, 0)"
            )
            for ii in range(1, 4):
                single = numpy.array(func(pot, xs[ii], ys[ii]))
                assert numpy.all(
                    numpy.fabs(out[..., ii] - single) <= 1e-13 * numpy.fabs(single)
                ), (
                    f"{func.__name__} of a position in an array with the center differs from that position alone"
                )

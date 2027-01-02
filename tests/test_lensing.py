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


class _LosNFWPotential(potential.NFWPotential):
    # The same model on the line-of-sight path: only the exact spherical
    # classes go through the closed forms of galpy.lensing.ellipsoidal
    pass


class _LosHernquistPotential(potential.HernquistPotential):
    pass


def test_surface_density_vs_surfdens():
    # Against the potentials' own surfdens, out to a height where the
    # remainder is negligible (Hernquist's surfdens is nan at infinite height)
    x, y = _positions()
    for pot, zmax in [
        (potential.HernquistPotential(amp=0.8, a=0.5), 1e6),
        (_LosHernquistPotential(amp=0.8, a=0.5), 1e6),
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
    # (spherical NFW both through the closed forms and, as a subclass, on
    # the line-of-sight path; the sum on the line-of-sight path)
    out = [
        potential.NFWPotential(amp=1.3, a=2.0),
        _LosNFWPotential(amp=1.3, a=2.0),
        potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1),
        potential.PerfectEllipsoidPotential(amp=1.0, a=0.7, b=0.6, c=0.8, glorder=100),
        potential.TriaxialNFWPotential(amp=1.0, a=1.5, b=0.8, c=0.6, glorder=400),
        _LosHernquistPotential(amp=0.8, a=0.5) + _LosNFWPotential(amp=1.3, a=2.0),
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
    # on the line-of-sight path, and with one component through the closed
    # forms
    x, y = _positions()
    for hp in [
        _LosHernquistPotential(amp=0.8, a=0.5),
        potential.HernquistPotential(amp=0.8, a=0.5),
    ]:
        np = _LosNFWPotential(amp=1.3, a=2.0)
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
    # Default rmin: a core 6e7 times larger than rmin is resolved (by the
    # nodes spread in ln |z|), so the only warning is that the center was
    # replaced, and the values are those of the core
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", galpyWarning)
        sigma = lensing.surface_density(pp, 0.0, 0.0)
        ax, ay = lensing.deflection(pp, 0.0, 0.0)
        hxx, hxy, hyy = lensing.hessian(pp, 0.0, 0.0)
    assert len(w) == 3
    assert all("exactly at the center" in str(ww.message) for ww in w)
    assert numpy.fabs(sigma / (M / numpy.pi / a**2.0) - 1.0) < 1e-12
    assert numpy.fabs(ax / (4.0 * M * 1e-8 / a**2.0) - 1.0) < 1e-12 and ay == 0.0
    assert numpy.fabs(hxx / (4.0 * M / a**2.0) - 1.0) < 1e-12
    assert numpy.fabs(hyy / (4.0 * M / a**2.0) - 1.0) < 1e-12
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


def test_scalar_only_potential_is_evaluated_point_by_point():
    # A potential whose forces do not accept arrays is projected one node
    # at a time, with the same result as position by position
    pot = potential.DoubleExponentialDiskPotential(amp=1.0, hr=0.5, hz=0.2)
    # (if this stops raising, this test no longer exercises the fallback)
    with pytest.raises(TypeError, match="do not accept array inputs"):
        potential.evaluateRforces(pot, numpy.ones(2), numpy.ones(2))
    xs, ys = numpy.array([0.3, 1.0, -0.4]), numpy.array([0.1, -0.5, 0.8])
    with warnings.catch_warnings():
        # 100 nodes, to be fast: a convergence warning is allowed
        warnings.simplefilter("ignore", galpyWarning)
        together = lensing.deflection(pot, xs, ys, n=100)
        for ii, (x, y) in enumerate(zip(xs, ys)):
            single = lensing.deflection(pot, x, y, n=100)
            assert numpy.fabs(single[0] / together[0][ii] - 1.0) < 1e-13
            assert numpy.fabs(single[1] / together[1][ii] - 1.0) < 1e-13
    # A disk seen face-on: alpha = 4 M(<R) / R outward, with
    # M(<R) = 2 pi Sigma_0 hr^2 [1 - (1 + R/hr) exp(-R/hr)], Sigma_0 = 2 hz amp
    R = numpy.hypot(xs, ys)
    mass = 2.0 * numpy.pi * 0.4 * 0.25 * (1.0 - (1.0 + R / 0.5) * numpy.exp(-R / 0.5))
    assert numpy.all(numpy.fabs(together[0] / (4.0 * mass * xs / R**2.0) - 1.0) < 1e-11)
    assert numpy.all(numpy.fabs(together[1] / (4.0 * mass * ys / R**2.0) - 1.0) < 1e-11)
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


def test_line_of_sight_components_are_checked_separately():
    # A thin disk that the line-of-sight quadrature misses must give the
    # warning also when it is one component of a sum: in the sum of the
    # integrands, the rules agree on the halo, such that the estimate of
    # the sum looks converged while the disk is missing
    disk = potential.MiyamotoNagaiPotential(amp=1.0, a=0.4, b=1e-6)
    halo = potential.HernquistPotential(amp=2.0, a=4.0)
    x, y = 96.0, 0.0
    # The disk alone warns, the halo alone does not
    with pytest.warns(galpyWarning, match="line-of-sight quadrature is not converged"):
        disk_alone = lensing.surface_density(disk, x, y, method="los")
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        halo_alone = lensing.surface_density(halo, x, y, method="los")
    # ... and that is a real failure: the disk is a Kuzmin disk here
    kuzmin = 0.4 / (2.0 * numpy.pi * (x**2.0 + 0.4**2.0) ** 1.5)
    assert numpy.fabs(disk_alone / kuzmin - 1.0) > 1e-3, (
        "The thin disk of this test is integrated correctly; the test needs a case that is not"
    )
    # for which the disk is a share of the total far above the tolerance
    assert kuzmin / halo_alone > 1e-3
    for pot in (disk + halo, halo + disk):
        with pytest.warns(
            galpyWarning, match="line-of-sight quadrature is not converged at 1 of 1"
        ):
            both = lensing.surface_density(pot, x, y, method="los")
        assert numpy.fabs(both / (disk_alone + halo_alone) - 1.0) < 1e-14, (
            "Line-of-sight projection of a sum is not the sum of those of its components"
        )
    # Arrays: the count is that of positions, not of positions and components
    xs = numpy.array([96.0, 0.5, 80.0])
    with pytest.warns(
        galpyWarning, match="line-of-sight quadrature is not converged at 3 of 3"
    ):
        lensing.surface_density(disk + halo, xs, 0.0 * xs, method="los")
    return None


def test_line_of_sight_rules_with_estimates_that_are_not_finite(monkeypatch):
    # The choice between the two rules of the line-of-sight integral when
    # an estimate is not finite: a first rule without a finite estimate has
    # failed, and a second rule without a finite estimate is never used.
    # The rules are told apart by how far their nodes reach (|z| / R up to
    # about 1e10 and 2e32 for n = 400)
    from galpy.lensing import projection

    evaluate = projection._evaluate_on_nodes
    poison = {"first": False, "second": False}

    def poisoned(func, Pot, R, z, phi, t):
        out = numpy.array(evaluate(func, Pot, R, z, phi, t))
        first = numpy.amax(numpy.fabs(z / R)) < 1e20
        if poison["first" if first else "second"]:
            out[::7] = numpy.nan
        return out

    monkeypatch.setattr(projection, "_evaluate_on_nodes", poisoned)
    M, a = 1.3, 2.0
    plummer = potential.PlummerPotential(amp=M, b=a)
    xs = numpy.array([0.5, 1e-12, 3.0])
    exact = 4.0 * M * xs / (xs**2.0 + a**2.0)
    # First rule not finite everywhere: the second is used, without a
    # warning, for both components and all entries of the Hessian
    poison["first"] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        ax, ay = lensing.deflection(plummer, xs, 0.0 * xs)
        hxx, hxy, hyy = lensing.hessian(plummer, xs, 0.0 * xs)
        sigma = lensing.surface_density(plummer, xs, 0.0 * xs)
    assert numpy.all(numpy.fabs(ax / exact - 1.0) < 1e-10) and numpy.all(ay == 0.0)
    assert numpy.all(
        numpy.fabs((hxx + hyy) / (8.0 * numpy.pi * sigma) - 1.0) < 1e-10
    ), "Entries of the Hessian are not all from the same rule"
    # Second rule not finite: it is not used. The converged positions are
    # those of the first rule, the other keeps the first rule's (wrong but
    # finite) value, with the warning
    poison["first"], poison["second"] = False, True
    with pytest.warns(galpyWarning, match="not converged at 1 of 3"):
        ax, _ = lensing.deflection(plummer, xs, 0.0 * xs)
    assert numpy.all(numpy.isfinite(ax))
    assert numpy.all(numpy.fabs(ax[::2] / exact[::2] - 1.0) < 1e-10)
    assert numpy.fabs(ax[1] / exact[1] - 1.0) > 0.5
    # Neither finite: the warning, for all positions
    poison["first"] = True
    with pytest.warns(galpyWarning, match="not converged at 3 of 3.*up to inf"):
        lensing.deflection(plummer, xs, 0.0 * xs)
    return None


def test_n_too_small_raises():
    # The convergence check needs n//2 >= 1 nodes
    pot = _LosNFWPotential(amp=1.0, a=2.0)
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


def test_line_of_sight_check_ignores_functions_that_are_rounding_noise():
    # The derivatives with respect to the azimuth of a potential that is
    # axisymmetric around the line of sight, but computes them numerically,
    # are zero up to rounding: no convergence warning for them (the Hessian
    # was flagged with differences of 6% to 17%), and the result agrees
    # with the one-dimensional integral to the accuracy of the potential's
    # own quadrature (1.2e-7 for the default glorder)
    pot = potential.TriaxialNFWPotential(a=2.0, b=1.0, c=0.6, normalize=1.0)
    x, y = numpy.array([0.7, -1.9, 0.02]), numpy.array([0.4, 2.2, -0.01])
    for func in (lensing.deflection, lensing.hessian):
        with warnings.catch_warnings():
            warnings.simplefilter("error", galpyWarning)
            los = func(pot, x, y, method="los")
        fast = func(pot, x, y)
        scale = numpy.sqrt(sum(f**2.0 for f in fast))
        for one, other in zip(los, fast):
            assert numpy.all(numpy.fabs(one - other) < 1e-6 * scale), (
                f"Line-of-sight {func.__name__} of a face-on axisymmetric TriaxialNFWPotential does not agree with the one-dimensional integral"
            )
    # A function that is not converged is still flagged when the others are
    # (a thin inclined disk)
    disk = potential.RotateAndTiltWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(a=1.0, b=1e-3, normalize=1.0),
        inclination=1.2,
        galaxy_pa=0.4,
    )
    for func in (lensing.deflection, lensing.hessian):
        with pytest.warns(galpyWarning, match="line-of-sight quadrature is not"):
            func(disk, 0.8, 0.3, method="los")
    # A case for which only the smaller function gives the error away: the
    # deflection is not converged (it changes by 3e-5 from n = 400 to 800,
    # and by more beyond), in the radial force and in the torque, but the
    # two rules only disagree by more than the tolerance for the torque,
    # whose integral is 20 times smaller. Measuring the torque against the
    # integral of the radial force instead loses this warning
    disk = potential.RotateAndTiltWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(
            a=1.0, b=0.0001001446752665518, normalize=1.0
        ),
        inclination=1.3368341382966755,
        galaxy_pa=0.31028412944652695,
    )
    r, phi = 10.06516641727172, 2.5037319225550925
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    with pytest.warns(galpyWarning, match="line-of-sight quadrature is not"):
        ax, ay = lensing.deflection(disk, x, y, method="los")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", galpyWarning)
        rx, ry = lensing.deflection(disk, x, y, method="los", n=800)
    assert numpy.hypot(ax - rx, ay - ry) > 1e-5 * numpy.hypot(rx, ry)
    # On a symmetry axis of an inclined disk, and next to it, the torque is
    # zero or small because of the symmetry, not because it is noise. The
    # deflection here changes by 7.7e-6 from n = 400 to 800. At 1e-7 rad
    # from the axis the torque is the only function whose rules disagree
    # (so the floor below which a difference is ignored has to be that of
    # rounding noise); on the axis itself the rules with n and n/2 nodes
    # agree by accident for the radial force, and only the rule with n/3
    # nodes shows that it is not converged
    disk = potential.RotateAndTiltWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(
            a=1.0, b=0.0012356648178602578, normalize=1.0
        ),
        inclination=1.2468524929545328,
        galaxy_pa=0.0,
    )
    r = 70.76890677425934
    for dphi in (0.0, 1e-7):
        x, y = r * numpy.cos(dphi), r * numpy.sin(dphi)
        with pytest.warns(galpyWarning, match="line-of-sight quadrature is not"):
            ax, ay = lensing.deflection(disk, x, y, method="los")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", galpyWarning)
            rx, ry = lensing.deflection(disk, x, y, method="los", n=800)
        assert numpy.hypot(ax - rx, ay - ry) > 5e-6 * numpy.hypot(rx, ry)
    return None


def _edge_on_disk_in_halo(b):
    # Singular isothermal halo plus a thin Miyamoto-Nagai disk seen edge-on
    return potential.LogarithmicHaloPotential(
        normalize=0.6
    ) + potential.RotateAndTiltWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(a=0.4, b=b, normalize=0.4),
        inclination=numpy.pi / 2.0,
        galaxy_pa=0.0,
    )


def test_lensing_potential_edge_on_thin_disk():
    # The deflection changes across the plane of an edge-on thin disk within
    # its thickness, which a single panel for each leg of the path does not
    # resolve: against the line-of-sight integral of the potential
    # difference of the disk plus the closed form of the halo,
    # 2 pi vc^2 (R-Rref). The tolerance is that of the bisection of the
    # path (largest error here: 7e-8 of the largest value, at the fourth
    # position)
    pot = _edge_on_disk_in_halo(0.04)
    disk = pot[1]
    phis = numpy.array([0.3, 1.2, 2.9, 3.3, 4.6, 6.1])
    rs = numpy.array([0.7, 1.3, 0.9, 1.1, 0.6, 1.4])
    x, y = rs * numpy.cos(phis), rs * numpy.sin(phis)
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        psi = lensing.lensing_potential(pot, x, y)
    for ii in range(len(x)):
        expect = 2.0 * numpy.pi * 0.6 * (rs[ii] - 1.0) + 2.0 * sum(
            integrate.quad(
                lambda z: (
                    potential.evaluatePotentials(disk, rs[ii], z, phi=phis[ii])
                    - potential.evaluatePotentials(disk, 1.0, z, phi=0.0)
                ),
                a,
                b,
                epsabs=1e-13,
                epsrel=1e-13,
                limit=400,
            )[0]
            for a, b in [(-numpy.inf, -3.0), (-3.0, 0.0), (0.0, 3.0), (3.0, numpy.inf)]
        )
        assert numpy.fabs(psi[ii] - expect) < 1e-6 * numpy.amax(numpy.fabs(psi)), (
            "lensing_potential of an edge-on thin disk in a halo does not agree with the potential difference"
        )
    return None


def test_lensing_potential_path_bisection_and_warning(monkeypatch):
    from galpy.lensing import projection

    # A thinner disk: converged with the bisections, without a warning
    pot = _edge_on_disk_in_halo(0.012)
    x, y = numpy.array([-0.8, 0.3, 0.9]), numpy.array([0.5, -1.1, 0.02])
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        psi = lensing.lensing_potential(pot, x, y)
        fine = lensing.lensing_potential(pot, x, y, npath=128)
    assert numpy.all(numpy.fabs(psi - fine) < 1e-6 * numpy.amax(numpy.fabs(fine))), (
        "lensing_potential of an edge-on thin disk in a halo is not converged with the default npath"
    )
    # Without bisections: the result is that of a single panel for each
    # leg, which is off by 8% of the largest value at the first position,
    # with a warning that counts that position; the other two are converged
    # with a single panel
    monkeypatch.setattr(projection, "_PATH_MAX_BISECTIONS", 0)
    with pytest.warns(galpyWarning, match="path integral of the lensing") as record:
        single = lensing.lensing_potential(pot, x, y)
    message = [str(w.message) for w in record if "path integral" in str(w.message)]
    assert len(message) == 1 and "at 1 position(s)" in message[0], (
        "The warning for the path integral of lensing_potential does not give the positions that are not converged"
    )
    assert numpy.fabs(single[0] - fine[0]) > 1e-2 * numpy.amax(numpy.fabs(fine))
    assert numpy.all(
        numpy.fabs(single[1:] - fine[1:]) < 1e-10 * numpy.amax(numpy.fabs(fine))
    )
    # A circular lens: nothing to bisect, no warning from rounding along
    # the circle, where the integrand is zero
    monkeypatch.undo()
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        psi = lensing.lensing_potential(
            potential.KeplerPotential(amp=1.3),
            numpy.array([0.6, -1.0, 0.0]),
            numpy.array([0.8, 0.0, 1.0]),
        )
    assert numpy.all(numpy.fabs(psi) < 1e-13)
    return None


def test_lensing_potential_non_finite_position():
    # A position that is not finite gives a result that is not finite,
    # without a warning about the path integral, which more nodes cannot
    # help, and without changing the other positions
    hp = potential.HernquistPotential(amp=2.0, a=1.3)
    x, y = (
        numpy.array([0.3, numpy.nan, numpy.inf, -0.8]),
        numpy.array([0.4, 0.2, 0.1, 0.5]),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with numpy.errstate(all="ignore"):
            psi = lensing.lensing_potential(hp, x, y)
    assert not numpy.any(numpy.isfinite(psi[1:3]))
    assert numpy.all(psi[[0, 3]] == lensing.lensing_potential(hp, x[[0, 3]], y[[0, 3]]))
    return None


def test_lensing_potential_npath_input():
    hp = potential.HernquistPotential(amp=2.0, a=1.3)
    for npath in (2, 33):
        with pytest.raises(ValueError, match="npath must be an even integer"):
            lensing.lensing_potential(hp, 0.3, 0.4, npath=npath)
    # Any even npath: the rule with half the intervals is contained
    assert (
        numpy.fabs(
            lensing.lensing_potential(hp, 0.3, 0.4, npath=6)
            - lensing.lensing_potential(hp, 0.3, 0.4, npath=64)
        )
        < 1e-10
    )
    return None


def test_Lens_time_delays_edge_on_thin_disk():
    # The time delay between two positions on opposite sides of an edge-on
    # disk galaxy (226 days): with a single panel for each leg of the path
    # of the lensing potential it is off by 1.6e-4
    pot = _edge_on_disk_in_halo(0.04)
    ro, vo = 8.0, 220.0
    lens = lensing.Lens(pot, 8e5 / ro, 14e5 / ro, 9e5 / ro, zd=0.5, ro=ro, vo=vo)
    theta = ro / 8e5  # angle of one internal unit of length
    tx = numpy.array([0.9, -0.7]) * numpy.cos(1.1) * theta
    ty = numpy.array([0.9, -0.7]) * numpy.sin(1.1) * theta
    xs, ys = lens.source_position(tx[0], ty[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        dt = lens.time_delays(tx, ty, xs, ys)
        fine = lens.time_delays(tx, ty, xs, ys, npath=128)
    assert numpy.fabs(dt[1] - fine[1]) < 1e-7 * numpy.fabs(fine[1]), (
        "Lens.time_delays for an edge-on thin disk in a halo is not converged with the default npath"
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
                / lensing.surface_density(pot, x, y, method="los")
                - 1.0
            )
            < 1e-10
        ), (
            f"Fast surface density of {type(pot).__name__} does not agree with the projection"
        )
        ax, ay = lensing.ellipsoidal.deflection(pot, x, y)
        rx, ry = lensing.deflection(pot, x, y, method="los")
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
    ref = numpy.array(lensing.hessian(pot, x, y, method="los"))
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
        # psi ~ R^(3-alpha): psi_xx + psi_yy = 8 pi Sigma and
        # psi_xy = (1-alpha) alpha_R / R x y / R^2
        pxx, pxy, pyy = lensing.ellipsoidal.hessian(pot, 0.6 * R, 0.8 * R)
        assert numpy.all(
            numpy.fabs((pxx + pyy) / (8.0 * numpy.pi * exact) - 1.0) < 1e-9
        ), (
            f"Hessian of a power law with alpha={alpha} does not have the closed-form trace"
        )
        assert numpy.all(
            numpy.fabs(
                pxy / ((1.0 - alpha) * 8.0 * numpy.pi * exact / (3.0 - alpha) * 0.48)
                - 1.0
            )
            < 1e-9
        ), f"Hessian of a power law with alpha={alpha} is not the closed form"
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
    # A Gaussian that goes through the integral (one whose projection is
    # nearly, but not exactly, round; it is compared with three quarters of
    # the nodes) with too few nodes: the errors at the five positions are
    # 2e-9, 2e-6, 5e-3, 3e-2, and none for the position far outside it,
    # which uses a series and does not count
    pot = potential.TriaxialGaussianPotential(amp=1.0, sigma=1.0, b=0.998, c=0.998)
    with pytest.warns(
        galpyWarning,
        match=r"not converged at 3 of 5 positions: using three quarters",
    ):
        lensing.ellipsoidal.deflection(
            pot, numpy.array([0.1, 1.0, 5.0, 8.0, 3e4]), 0.2, nu=8
        )
    # A Gaussian with a closed form does not use nu and never warns
    pot = potential.TriaxialGaussianPotential(amp=1.0, sigma=1.0, b=0.8, c=0.6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        few = lensing.ellipsoidal.deflection(
            pot, numpy.array([0.1, 1.0, 5.0, 8.0, 3e4]), 0.2, nu=8
        )
    default = lensing.ellipsoidal.deflection(
        pot, numpy.array([0.1, 1.0, 5.0, 8.0, 3e4]), 0.2
    )
    assert numpy.all(few[0] == default[0]) and numpy.all(few[1] == default[1])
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
    # Against c^2 D_s / (4 pi G D_d D_ds) with galpy's constants; the
    # tests with distances and scales as Quantities are in test_quantity.py
    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    pot = potential.NFWPotential(amp=1.0, a=2.0, ro=ro, vo=vo)
    # distances as floats are in units of ro: 800, 1400, 900 Mpc
    Dd, Ds, Dds = 8e5 / ro, 14e5 / ro, 9e5 / ro
    # c in km/s, G in pc (km/s)^2 / Msun, distances in pc: Msun / pc^2
    ref = (
        (conversion._CIN10p5KMS * 1e5) ** 2.0
        * 14e8
        / (4.0 * numpy.pi * conversion._G * 8e8 * 9e8)
    )
    # physical output (Msun/pc^2), because ro and vo are set for pot
    out = lensing.critical_surface_density(pot, Dd, Ds, Dds)
    assert numpy.fabs(out / ref - 1.0) < 1e-10, (
        "Critical surface density does not agree with c^2 D_s / (4 pi G D_d D_ds)"
    )
    # ro and vo can be given; Sigma_cr in physical units does not depend
    # on them,
    assert (
        numpy.fabs(
            lensing.critical_surface_density(
                pot, 8e5 / 5.0, 14e5 / 5.0, 9e5 / 5.0, ro=5.0, vo=180.0
            )
            / ref
            - 1.0
        )
        < 1e-10
    )
    # in internal units it does
    assert (
        numpy.fabs(
            lensing.critical_surface_density(pot, Dd, Ds, Dds, use_physical=False)
            * conversion.surfdens_in_msolpc2(vo, ro)
            / ref
            - 1.0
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


def test_Lens_critical_curve_not_around_the_center_of_the_grid():
    # A critical curve that does not enclose the center of the search grid
    # crosses the azimuth at which the polar grid closes twice, so it is
    # traced in two pieces that have to be joined: the Einstein ring of a
    # singular isothermal sphere, searched from a center outside the ring
    from galpy.util import conversion

    pot = potential.PowerSphericalPotential(alpha=2.0, normalize=1.0)
    Dd, Ds, Dds = 1e5, 1.75e5, 1.1e5
    c = conversion._CIN10p5KMS * 1e5 / 220.0
    thetaE = 2.0 * numpy.pi / c**2.0 * Dds / Ds
    lens = lensing.Lens(pot, Dd, Ds, Dds)
    for center in [(-1.5 * thetaE, 0.0), (0.4 * thetaE, 2.0 * thetaE)]:
        curves = lens.critical_curves(4.0 * thetaE, center=center, ngrid=128)
        assert len(curves) == 1, "Einstein ring is not traced as a single curve"
        tx, ty = curves[0]
        assert numpy.all(numpy.fabs(numpy.hypot(tx, ty) / thetaE - 1.0) < 1e-8)
        # closed, and all the way around
        assert numpy.hypot(tx[0] - tx[-1], ty[0] - ty[-1]) < 1e-12 * thetaE
        phi = numpy.unwrap(numpy.arctan2(ty, tx))
        assert numpy.fabs(numpy.fabs(phi[-1] - phi[0]) - 2.0 * numpy.pi) < 1e-8
    return None


def test_spherical_profiles_use_the_ellipsoidal_closed_forms():
    # NFW, Hernquist, Jaffe, and power-law spheres have the density of an
    # ellipsoidal class with b = c = 1 and go through its closed forms:
    # the same as that class to rounding, and as the line-of-sight
    # projection to its accuracy
    rng = numpy.random.default_rng(2)
    x = 10.0 ** rng.uniform(-3.0, 2.0, 30) * rng.choice([-1.0, 1.0], 30)
    y = 10.0 ** rng.uniform(-3.0, 2.0, 30) * rng.choice([-1.0, 1.0], 30)
    functions = [lensing.surface_density, lensing.deflection, lensing.hessian]
    pairs = [
        (
            potential.NFWPotential(amp=2.3, a=1.7),
            potential.TriaxialNFWPotential(amp=2.3, a=1.7),
        ),
        (
            potential.HernquistPotential(amp=2.3, a=1.7),
            potential.TriaxialHernquistPotential(amp=2.3, a=1.7),
        ),
        (
            potential.JaffePotential(amp=2.3, a=1.7),
            potential.TriaxialJaffePotential(amp=2.3, a=1.7),
        ),
        (
            potential.PowerSphericalPotential(amp=2.3, alpha=2.2, r1=1.7),
            potential.PowerTriaxialPotential(amp=2.3, alpha=2.2, r1=1.7),
        ),
        # (normalized: the amplitude as stored)
        (potential.NFWPotential(a=1.7, normalize=0.8), None),
    ]
    for spherical, triaxial in pairs:
        for func in functions:
            fast = numpy.array(func(spherical, x, y))
            assert numpy.all(
                fast == numpy.array(func(spherical, x, y, method="ellipsoidal"))
            )
            los = numpy.array(func(spherical, x, y, method="los", n=1600))
            scale = numpy.sqrt(numpy.sum(numpy.atleast_2d(los) ** 2.0, axis=0))
            assert numpy.all(numpy.fabs(fast - los) < 1e-11 * scale)
            if triaxial is not None:
                same = numpy.array(func(triaxial, x, y))
                assert numpy.all(numpy.fabs(fast - same) < 1e-14 * scale)
    # with the units of the spherical potential
    physical = potential.NFWPotential(amp=2.3, a=1.7, ro=8.0, vo=220.0)
    for func in functions:
        fast = numpy.array(func(physical, 1.0, 0.5))
        los = numpy.array(func(physical, 1.0, 0.5, method="los", n=1600))
        assert numpy.all(numpy.fabs(fast / los - 1.0) < 1e-11)
    # in a sum with a component that has no fast path, each on its own path
    disk = potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.3)
    both = numpy.array(lensing.deflection(pairs[0][0] + disk, x, y))
    parts = numpy.array(lensing.deflection(pairs[0][0], x, y)) + numpy.array(
        lensing.deflection(disk, x, y)
    )
    assert numpy.all(numpy.fabs(both - parts) < 1e-14 * numpy.fabs(parts).max())

    # Far inside the scale radius, where the default nodes of the
    # line-of-sight path are too few: with x = R / a and L = ln(2 / x),
    #   NFW:       Sigma = amp (L - 1) / (2 pi a^2),   alpha = 2 amp x (L - 1/2) / a
    #   Hernquist: Sigma = amp (2 L - 3) / (4 pi a^2), alpha = 2 amp x (L - 1) / a
    # up to terms of relative order x^2
    amp, a = 2.3, 1.7
    R = numpy.array([1e-8, 1e-10, 1e-14, 1e-20])
    xs, ys = R * numpy.cos(0.7), R * numpy.sin(0.7)
    L = numpy.log(2.0 * a / R)
    for pot, sigma, alpha in [
        (
            potential.NFWPotential(amp=amp, a=a),
            amp * (L - 1.0) / (2.0 * numpy.pi * a**2.0),
            2.0 * amp * R / a**2.0 * (L - 0.5),
        ),
        (
            potential.HernquistPotential(amp=amp, a=a),
            amp * (2.0 * L - 3.0) / (4.0 * numpy.pi * a**2.0),
            2.0 * amp * R / a**2.0 * (L - 1.0),
        ),
    ]:
        with warnings.catch_warnings():
            warnings.simplefilter("error", galpyWarning)
            ax, ay = lensing.deflection(pot, xs, ys)
            out = lensing.surface_density(pot, xs, ys)
        assert numpy.all(numpy.fabs(out / sigma - 1.0) < 1e-13)
        assert numpy.all(numpy.fabs(numpy.hypot(ax, ay) / alpha - 1.0) < 1e-13)
        assert numpy.all(numpy.fabs(ay / ax / numpy.tan(0.7) - 1.0) < 1e-13)
    # The amplitude is read at each call: one changed after set-up is seen
    pot = potential.NFWPotential(amp=amp, a=a)
    pot.normalize(0.7)
    before = numpy.array(lensing.deflection(pot, 1.0, 0.5))
    pot.normalize(1.4)
    after = numpy.array(lensing.deflection(pot, 1.0, 0.5))
    assert numpy.all(numpy.fabs(after / before - 2.0) < 1e-13)
    doubled = numpy.array(lensing.deflection(2.0 * pot, 1.0, 0.5))
    assert numpy.all(numpy.fabs(doubled / after - 2.0) < 1e-13)

    # Not included: a power law whose projection or central mass diverges,
    # spherical classes without a closed-form projection, and subclasses
    class OtherNFW(potential.NFWPotential):
        pass

    for other in [
        potential.PowerSphericalPotential(alpha=0.5),
        potential.PowerSphericalPotential(alpha=3.0),
        potential.DehnenSphericalPotential(alpha=1.5),
        potential.TwoPowerSphericalPotential(alpha=1.5, beta=3.5),
        potential.PlummerPotential(),
        OtherNFW(amp=2.3, a=1.7),
    ]:
        with pytest.raises(TypeError, match="method='ellipsoidal' requires"):
            lensing.deflection(other, 1.0, 0.5, method="ellipsoidal")
    return None


def test_Lens_source_position_needs_both_coordinates():
    # One coordinate of the source alone is an error (it was ignored, and
    # the source position of each ray used instead)
    lens = lensing.Lens(potential.HernquistPotential(amp=4e6, a=2.0), 1e5, 2e5, 1.3e5)
    x, y = numpy.array([0.5, -0.3]) / 1e5, numpy.array([0.2, 0.6]) / 1e5
    for kwargs in [{"xs": 1e-6}, {"ys": 1e-6}]:
        with pytest.raises(ValueError, match="give both xs and ys"):
            lens.fermat_potential(x, y, **kwargs)
    # both, and neither
    own = lens.fermat_potential(x, y)
    bx, by = lens.source_position(x, y)
    for k in range(2):
        given = lens.fermat_potential(x[k], y[k], xs=bx[k], ys=by[k])
        assert numpy.fabs(given / own[k] - 1.0) < 1e-12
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
            single = numpy.array(ellipsoidal._gaussian_kernel([pot], x, y, 64, hess)[0])
            size = numpy.sqrt(numpy.sum(generic**2.0, axis=0))
            assert numpy.all(numpy.fabs(single - generic) < 1e-13 * size), (
                "Gaussian kernel for one component differs from the generic "
                "ellipsoidal integral"
            )
            total = generic if total is None else total + generic
        batch = numpy.array(ellipsoidal._gaussian_kernel(pots, x, y, 64, hess)[0])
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
        P, _, _, _ = ellipsoidal._projected_shape(pot)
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
    # (light grazing the Sun, which needs units, is in test_quantity.py)
    # Point mass and singular isothermal sphere at 1e-14, generic path
    kepler = potential.KeplerPotential(amp=1.3)
    sis = potential.PowerSphericalPotential(amp=1.3, alpha=2.0)
    x, y = 1e-14 * numpy.cos(0.7), 1e-14 * numpy.sin(0.7)
    ax, ay = lensing.deflection(kepler, x, y)
    assert numpy.fabs(numpy.hypot(ax, ay) / (4.0 * 1.3 / 1e-14) - 1.0) < 1e-12
    # (the sphere also through its closed form, the default)
    for method in ["los", None]:
        ax, ay = lensing.deflection(sis, x, y, method=method)
        assert (
            numpy.fabs(numpy.hypot(ax, ay) / (8.0 * numpy.pi**2.0 * 1.3) - 1.0) < 1e-12
        )
        assert numpy.fabs(ay / ax - numpy.tan(0.7)) < 1e-12
        sigma = lensing.surface_density(sis, x, y, method=method)
        assert numpy.fabs(sigma / (numpy.pi * 1.3 / 1e-14) - 1.0) < 1e-12
    # Closed-form ellipsoidal profile at 1e-14: same as with more nodes
    nfw = potential.TriaxialNFWPotential(amp=1.3, a=2.0, b=0.8, c=0.6)
    ax, ay = lensing.deflection(nfw, x, y)
    bx, by = lensing.deflection(nfw, x, y, nu=256)
    assert numpy.hypot(ax - bx, ay - by) < 1e-12 * numpy.hypot(bx, by)
    assert numpy.hypot(ax, ay) < 1e-10, "Position at 1e-14 was moved outward"
    # A cored model on the generic path, far inside its core: the nodes
    # that scale with R alone do not reach the core, and the position is
    # then integrated with nodes spread in ln |z| (see _log_line_rule).
    # Right where it is, without a warning, down to 1e-20 of the core
    plummer = potential.PlummerPotential(amp=1.3, b=2.0)
    for small in [1e-6, 1e-8, 1e-10, 1e-14, 1e-20]:
        with warnings.catch_warnings():
            warnings.simplefilter("error", galpyWarning)
            ax, ay = lensing.deflection(plummer, small * 0.6, small * 0.8)
            sigma = lensing.surface_density(plummer, small * 0.6, small * 0.8)
            hxx, hxy, hyy = lensing.hessian(plummer, small * 0.6, small * 0.8)
        assert numpy.fabs(ax / (4.0 * 1.3 * small * 0.6 / 4.0) - 1.0) < 1e-10
        assert numpy.fabs(ay / (4.0 * 1.3 * small * 0.8 / 4.0) - 1.0) < 1e-10
        assert numpy.fabs(sigma / (1.3 / numpy.pi / 4.0) - 1.0) < 1e-10
        assert (
            numpy.fabs(hxx / 1.3 - 1.0) < 1e-10 and numpy.fabs(hyy / 1.3 - 1.0) < 1e-10
        )
        assert numpy.fabs(hxy) < 1e-10 * 1.3
    # and in an array with ordinary positions, which are unchanged
    xs = numpy.array([0.5, 1e-12, 3.0])
    ax, _ = lensing.deflection(plummer, xs, 0.0 * xs)
    assert numpy.all(numpy.fabs(ax / (4.0 * 1.3 * xs / (xs**2.0 + 4.0)) - 1.0) < 1e-10)
    assert ax[0] == lensing.deflection(plummer, 0.5, 0.0)[0]
    # Those nodes end at |z| = R sinh(75): closer than about 1e-28 of the
    # core they do not reach it either, and the result is wrong, with the
    # warning (the part of the integral that is cut off is not negligible)
    with pytest.warns(galpyWarning, match="not converged"):
        ax, _ = lensing.deflection(plummer, 1e-35, 0.0)
    assert numpy.fabs(ax / (4.0 * 1.3 * 1e-35 / 4.0) - 1.0) > 0.5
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


def test_Lens_float_output_can_be_given_as_input():
    # With ro and vo set and no Quantities, the angles that the methods of
    # Lens return are floats in radians, like those that they take: the
    # images of a source can be given back to the other methods
    ro, vo = 8.0, 330.0
    pot = potential.PowerTriaxialPotential(
        alpha=2.0, b=0.7, c=0.8, normalize=1.0, ro=ro, vo=vo
    )
    lens = lensing.Lens(pot, 8e5 / ro, 14e5 / ro, 9e5 / ro, shear=(0.03, 0.01))
    bx, by, extent = 2e-7, 1e-7, 2e-5
    images = lens.image_positions(bx, by, extent)
    assert len(images[0]) == 4, "Source inside the caustic does not have four images"
    internal = lens.image_positions(bx, by, extent, use_physical=False)
    for image, same in zip(images, internal):
        assert numpy.all(image == same), (
            "Images as floats with ro and vo set are not in radians"
        )
    sx, sy = lens.source_position(*images)
    assert numpy.all(numpy.hypot(sx - bx, sy - by) < 1e-10 * extent), (
        "Source position of the images returned as floats is not that given"
    )
    mu = lens.magnification(*images)
    assert numpy.all(
        numpy.fabs(mu / lens.magnification(*internal, use_physical=False) - 1.0) < 1e-12
    ), "Magnification at the images returned as floats is wrong"
    # (not close to one, which is what angles misread by a factor of
    # 206265 would give)
    assert numpy.all(numpy.fabs(mu) > 2.0)
    # The deflection as well: the lens equation with floats only
    ax, ay = lens.deflection(*images)
    assert numpy.all(
        numpy.hypot(images[0] - ax - bx, images[1] - ay - by) < 1e-10 * extent
    ), "Lens equation does not hold for the deflection returned as floats"
    return None


# Reference values for the projected NFW and Hernquist profiles with unit
# scale radius, computed once with mpmath at 70 digits (mpmath is not a
# dependency of the tests): x, the projected mass within x over 2 pi,
#   NFW 2 [ln(x/2) + F] and Hernquist x^2 (1-F) / (x^2-1),
# and the surface densities
#   NFW 2 (1-F) / (x^2-1) and Hernquist ([2+x^2] F - 3) / (x^2-1)^2,
# with F = arccosh(1/x) / sqrt(1-x^2) for x < 1 and arccos(1/x) /
# sqrt(x^2-1) for x > 1; at every decade from 1e-14 to 1e14, at 1 +- 10^-k
# for k = 1 to 14, and on both sides of |x^2-1| = 0.25, where the code
# switches to a series
# fmt: off
_NFW_HERNQUIST_REFERENCE = numpy.array(
    [
        (1e-14, 3.2429338482476586e-27, 3.1929338482476583e-27, 63.85867696495317, 62.85867696495317),
        (1e-13, 3.0126753389482542e-25, 2.962675338948254e-25, 59.253506778965075, 58.253506778965075),
        (1e-12, 2.782416829648849e-23, 2.7324168296488495e-23, 54.64833659297699, 53.64833659297699),
        (1e-11, 2.5521583203494446e-21, 2.5021583203494444e-21, 50.043166406988895, 49.043166406988895),
        (1e-10, 2.3218998110500405e-19, 2.2718998110500403e-19, 45.4379962210008, 44.4379962210008),
        (1e-09, 2.091641301750636e-17, 2.0416413017506358e-17, 40.832826035012715, 39.832826035012715),
        (1e-08, 1.8613827924512312e-15, 1.8113827924512316e-15, 36.22765584902463, 35.227655849024636),
        (1e-07, 1.6311242831518385e-13, 1.5811242831518503e-13, 31.62248566303701, 30.622485663037473),
        (1e-06, 1.4008657738534662e-11, 1.350865773854473e-11, 27.017315477089465, 26.017315477128992),
        (1e-05, 1.170607264640188e-09, 1.1206072647236086e-09, 22.412145294472168, 21.41214529773399),
        (0.0001, 9.403487622437286e-08, 8.903487688588443e-08, 17.806975377176887, 16.806975634281518),
        (0.001, 7.100907722723292e-06, 6.600912610908555e-06, 13.20182522181711, 12.201844024573745),
        (0.01, 0.0004798671019613396, 0.00042989871988188995, 8.597974397637799, 7.599164212778958),
        (0.1, 0.02513975260165517, 0.020285880301563825, 4.057176060312765, 3.108547414761948),
        (0.8651593783806542, 0.5226564284260345, 0.2955825816181451, 0.7897990259011635, 0.33949050551565674),
        (0.8668914291882229, 0.5238397758404333, 0.29609099270013656, 0.7879991941462112, 0.3383921152532562),
        (0.9, 0.5463942812184476, 0.3056890412098225, 0.7547877560736358, 0.318298933070833),
        (0.99, 0.6070323248663871, 0.33065711746694254, 0.6747415926271656, 0.2712919645280475),
        (0.999, 0.6130389055658507, 0.3330665714031752, 0.6674674101592587, 0.26712434338865665),
        (0.9999, 0.6136389715467951, 0.3333066657142603, 0.6667466740958731, 0.26671238628624533),
        (0.99999, 0.613698972206776, 0.33333066665714284, 0.666674666740953, 0.26667123814857197),
        (0.999999, 0.613704972213376, 0.3333330666665714, 0.6666674666674095, 0.26666712381005714),
        (0.9999999, 0.6137055722134421, 0.3333333066666657, 0.666666746666674, 0.2666667123809577),
        (0.99999999, 0.6137056322134427, 0.33333333066666665, 0.6666666746666667, 0.2666666712380953),
        (0.999999999, 0.6137056382134427, 0.3333333330666667, 0.6666666674666667, 0.2666666671238095),
        (0.9999999999, 0.6137056388134428, 0.33333333330666665, 0.6666666667466666, 0.26666666671238093),
        (0.99999999999, 0.6137056388734428, 0.33333333333066667, 0.6666666666746667, 0.2666666666712381),
        (0.999999999999, 0.6137056388794427, 0.3333333333330667, 0.6666666666674667, 0.2666666666671238),
        (0.9999999999999, 0.6137056388800427, 0.33333333333330667, 0.6666666666667467, 0.2666666666667124),
        (0.99999999999999, 0.6137056388801028, 0.33333333333333065, 0.6666666666666746, 0.2666666666666712),
        (1.00000000000001, 0.6137056388801161, 0.333333333333336, 0.6666666666666586, 0.2666666666666621),
        (1.0000000000001, 0.613705638880176, 0.33333333333335996, 0.6666666666665867, 0.266666666666621),
        (1.000000000001, 0.6137056388807761, 0.33333333333360005, 0.6666666666658666, 0.2666666666662095),
        (1.00000000001, 0.6137056388867761, 0.333333333336, 0.6666666666586667, 0.26666666666209526),
        (1.0000000001, 0.6137056389467761, 0.33333333336, 0.6666666665866666, 0.2666666666209524),
        (1.000000001, 0.6137056395467761, 0.3333333336, 0.6666666658666666, 0.2666666662095238),
        (1.00000001, 0.613705645546776, 0.333333336, 0.6666666586666667, 0.26666666209523815),
        (1.0000001, 0.6137057055467754, 0.3333333599999991, 0.666666586666674, 0.26666662095238625),
        (1.000001, 0.6137063055467094, 0.33333359999990475, 0.6666658666674096, 0.2666662095243429),
        (1.00001, 0.6137123055401094, 0.33333599999047625, 0.6666586667409516, 0.26666209529142804),
        (1.0001, 0.6137723048800904, 0.33335999904764446, 0.6665866740946033, 0.26662095771375477),
        (1.001, 0.6143722388610886, 0.3335999047873021, 0.6658674088894166, 0.26621005661232106),
        (1.01, 0.6203656201002109, 0.3359905015922393, 0.6587403226982439, 0.26214804524959495),
        (1.1, 0.6796890901422417, 0.3590729978554432, 0.5935090873643689, 0.2257995941913707),
        (1.116915954761145, 0.6907124890552163, 0.3632496128976428, 0.5823635253233499, 0.2197437862596953),
        (1.1191520227386447, 0.6921665846704442, 0.3637979913070436, 0.5809143764240453, 0.218959835917292),
        (10.0, 3.5144833573431558, 0.8608042765278006, 0.01721608553055601, 0.0012321175549660957),
        (100.0, 7.855263494971936, 0.9844897069128692, 0.00019689794138257383, 1.5314926638412069e-06),
        (1000.0, 12.432355791067437, 0.9984312013196743, 1.9968624026393486e-06, 1.5668033847264076e-09),
        (10000.0, 17.034700522099403, 0.9998429403649646, 1.999685880729929e-08, 1.570396397470066e-12),
        (100000.0, 21.639587984547102, 0.9999842922367297, 1.9999685844734593e-10, 1.5707563275017443e-15),
        (1000000.0, 26.24472989639931, 0.9999984292056732, 1.9999968584113466e-12, 1.5707923268019652e-18),
        (10000000.0, 30.849897254955994, 0.9999998429203873, 1.9999996858407748e-14, 1.5707959267949673e-21),
        (100000000.0, 35.45506715820077, 0.999999984292037, 1.999999968584074e-16, 1.5707962867948973e-24),
        (1000000000.0, 40.06023731591453, 0.9999999984292037, 1.9999999968584074e-18, 1.5707963227948965e-27),
        (10000000000.0, 44.66540749907518, 0.9999999998429203, 1.9999999996858407e-20, 1.5707963263948966e-30),
        (100000000000.0, 49.270577684780534, 0.999999999984292, 1.999999999968584e-22, 1.5707963267548967e-33),
        (1000000000000.0, 53.87574787074035, 0.9999999999984293, 1.9999999999968583e-24, 1.5707963267908968e-36),
        (10000000000000.0, 58.48091805672561, 0.9999999999998429, 1.9999999999996858e-26, 1.5707963267944966e-39),
        (100000000000000.0, 63.08608824271342, 0.9999999999999843, 1.9999999999999686e-28, 1.5707963267948566e-42),
    ]
)
# fmt: on


def test_circular_nfw_hernquist_closed_form():
    # Components with an NFW or Hernquist profile and a circular projection
    # (spherical, or axisymmetric and seen along the symmetry axis) have
    # the deflection 4 M(<R) / R and its Hessian in closed form
    from galpy.lensing import ellipsoidal

    # The projected mass within x, over 28 decades and close to x = 1,
    # where the expressions are 0/0, against 70 digits
    rng = numpy.random.default_rng(4)
    xs = _NFW_HERNQUIST_REFERENCE[:, 0]
    for hern in (False, True):
        expect = _NFW_HERNQUIST_REFERENCE[:, 2 if hern else 1]
        assert numpy.all(
            numpy.fabs(ellipsoidal._circular_mass(xs, hern) / expect - 1.0) < 1e-13
        ), "Projected mass of a circular NFW or Hernquist lens is not accurate"
    assert (
        numpy.fabs(
            ellipsoidal._circular_mass(numpy.array([1.0]), False)[0]
            - 2.0 * (1.0 - numpy.log(2.0))
        )
        < 1e-15
    )
    assert (
        numpy.fabs(ellipsoidal._circular_mass(numpy.array([1.0]), True)[0] - 1.0 / 3.0)
        < 1e-15
    )
    # Deflection and Hessian against the one-dimensional integral that was
    # used before, and against the line-of-sight path
    x, y = rng.uniform(-3.0, 3.0, (2, 200))
    for pot in (
        potential.NFWPotential(a=2.0, normalize=1.0),
        potential.HernquistPotential(a=1.3, amp=2.0),
        # (glorder: the forces of these, which the line-of-sight projection
        # integrates, are themselves quadratures)
        potential.TriaxialNFWPotential(a=2.0, b=1.0, c=0.6, normalize=1.0, glorder=400),
        potential.TriaxialHernquistPotential(a=0.7, b=1.0, c=1.4, amp=3.0, glorder=400),
    ):
        ell = ellipsoidal._as_ellipsoidal(pot)
        for hess, func in ((False, lensing.deflection), (True, lensing.hessian)):
            closed = func(pot, x, y)
            quad = ellipsoidal._deflection_and_hessian(ell, x, y, 256, 64, hess)[0]
            # (at a few positions: slow for the potentials with glorder)
            los = func(pot, x[:6], y[:6], method="los")
            scale = numpy.sqrt(sum(q**2.0 for q in quad))
            for c, q, l in zip(closed, quad, los):
                assert numpy.all(numpy.fabs(c - q) < 1e-12 * scale), (
                    f"Closed-form {func.__name__} of a circular {type(pot).__name__} does not agree with the one-dimensional integral"
                )
                assert numpy.all(numpy.fabs(c[:6] - l) < 1e-8 * scale[:6]), (
                    f"Closed-form {func.__name__} of a circular {type(pot).__name__} does not agree with the line-of-sight projection"
                )
    # The deflection and the Hessian themselves over 20 decades and next to
    # the scale radius (x = 1 +- 1e-14 to 0.1), against 70 digits:
    # NFWPotential has rho = amp / (4 pi a^3) / (x [1+x]^2), HernquistPotential
    # rho = amp / (4 pi a^3) / (x [1+x]^3); at (R, 0), psi_yy = alpha / R and
    # psi_xx = 8 pi Sigma - alpha / R
    amp, a = 1.7, 2.0
    table = _NFW_HERNQUIST_REFERENCE[
        (_NFW_HERNQUIST_REFERENCE[:, 0] > 1e-11)
        & (_NFW_HERNQUIST_REFERENCE[:, 0] < 1e11)
    ]
    xs = table[:, 0]
    for hern, pot in (
        (False, potential.NFWPotential(amp=amp, a=a)),
        (True, potential.HernquistPotential(amp=amp, a=a)),
    ):
        mass, sigma = table[:, 2 if hern else 1], table[:, 4 if hern else 3]
        alphaR = 2.0 * amp * mass / (a * xs) ** 2.0
        expect = [alphaR * a * xs, alphaR, 2.0 * amp * sigma / a**2.0 - alphaR]
        ax, ay = lensing.deflection(pot, xs * a, 0.0 * xs)
        pxx, pxy, pyy = lensing.hessian(pot, xs * a, 0.0 * xs)
        assert numpy.all(ay == 0.0) and numpy.all(pxy == 0.0)
        for name, out, ref in zip(
            ("alpha_x", "psi_yy", "psi_xx"), (ax, pyy, pxx), expect
        ):
            assert numpy.all(numpy.fabs(out / ref - 1.0) < 1e-12), (
                f"Closed-form {name} of a circular {type(pot).__name__} is not accurate"
            )
    # Not used when the projection is not circular, or for another profile
    assert (
        ellipsoidal._circular(
            potential.TriaxialNFWPotential(a=2.0, b=0.7, c=0.6), x, y, False
        )
        is None
    )
    assert (
        ellipsoidal._circular(
            ellipsoidal._as_ellipsoidal(potential.JaffePotential(a=1.0)), x, y, False
        )
        is None
    )
    return None


# Reference values for the lensing potential of a circular NFW lens with
# unit scale radius, ln^2(x/2) - arccosh^2(1/x) for x < 1 and ln^2(x/2) +
# arccos^2(1/x) for x > 1, computed once with mpmath at 70 digits at the
# values of x of _NFW_HERNQUIST_REFERENCE: x and the potential
# fmt: off
_NFW_POTENTIAL_REFERENCE = numpy.array(
    [
        (1e-14, 1.6464669241238292e-27),
        (1e-13, 1.531337669474127e-25),
        (1e-12, 1.4162084148244247e-23),
        (1e-11, 1.3010791601747222e-21),
        (1e-10, 1.18594990552502e-19),
        (1e-09, 1.070820650875318e-17),
        (1e-08, 9.556913962256156e-16),
        (1e-07, 8.405621415759162e-14),
        (1e-06, 7.254328869264767e-12),
        (1e-05, 6.103036322987702e-10),
        (0.0001, 4.9517437942121034e-08),
        (0.001, 3.8004525924409974e-06),
        (0.01, 0.0002649251781775299),
        (0.1, 0.015028848240051828),
        (0.8651593783806542, 0.3982888209409242),
        (0.8668914291882229, 0.39933531715508197),
        (0.9, 0.4193898020361214),
        (0.99, 0.4743186457096187),
        (0.999, 0.4798393347997363),
        (0.9999, 0.4803916436191584),
        (0.99999, 0.48044687686446075),
        (0.999999, 0.480452400212589),
        (0.9999999, 0.4804529525476378),
        (0.99999999, 0.480453007781145),
        (0.999999999, 0.4804530133044958),
        (0.9999999999, 0.48045301385683087),
        (0.99999999999, 0.48045301391206435),
        (0.999999999999, 0.4804530139175877),
        (0.9999999999999, 0.48045301391814005),
        (0.99999999999999, 0.4804530139181953),
        (1.00000000000001, 0.48045301391820755),
        (1.0000000000001, 0.48045301391826273),
        (1.000000000001, 0.4804530139188152),
        (1.00000000001, 0.4804530139243385),
        (1.0000000001, 0.480453013979572),
        (1.000000001, 0.48045301453190714),
        (1.00000001, 0.48045302005525775),
        (1.0000001, 0.48045307528876563),
        (1.000001, 0.48045362762386673),
        (1.00001, 0.4804591509772383),
        (1.0001, 0.4805143847468547),
        (1.001, 0.48106674599774457),
        (1.01, 0.48659267873248063),
        (1.1, 0.5420508825631215),
        (1.116915954761145, 0.5525076351396423),
        (1.1191520227386447, 0.553890514308742),
        (10.0, 4.7530397720645405),
        (100.0, 17.74000864844668),
        (1000.0, 41.08561432407017),
        (10000.0, 75.00966681091357),
        (100000.0, 119.53497180824213),
        (1000000.0, 174.66381856732303),
        (10000000.0, 240.39643610055825),
        (100000000.0, 316.7328473100612),
        (1000000000.0, 403.6730544860519),
        (10000000000.0, 501.21705785755256),
        (100000000000.0, 609.3648574474653),
        (1000000000000.0, 728.1164532580804),
        (10000000000000.0, 857.4718452896268),
        (100000000000000.0, 997.4310335421275),
    ]
)
# fmt: on


def test_lensing_potential_closed_forms():
    # Power laws at any orientation and NFW and Hernquist profiles with a
    # circular projection have the lensing potential in closed form
    from galpy.lensing import ellipsoidal, projection

    # The functions against 70 digits over 28 decades and next to x = 1; the
    # potential of the Hernquist profile, ln(x/2) + F, is half of the
    # projected mass of the NFW profile
    rng = numpy.random.default_rng(5)
    xs = _NFW_POTENTIAL_REFERENCE[:, 0]
    assert numpy.all(xs == _NFW_HERNQUIST_REFERENCE[:, 0])
    for hern, expect in (
        (False, _NFW_POTENTIAL_REFERENCE[:, 1]),
        (True, 0.5 * _NFW_HERNQUIST_REFERENCE[:, 1]),
    ):
        assert numpy.all(
            numpy.fabs(ellipsoidal._circular_potential(xs, hern) / expect - 1.0) < 1e-13
        ), "Lensing potential of a circular NFW or Hernquist lens is not accurate"
    # At the scale radius itself, where the expressions are 0/0
    one = numpy.array([1.0])
    assert (
        numpy.fabs(
            ellipsoidal._circular_potential(one, False)[0] - numpy.log(2.0) ** 2.0
        )
        < 1e-15
    )
    assert (
        numpy.fabs(ellipsoidal._circular_potential(one, True)[0] - 1.0 + numpy.log(2.0))
        < 1e-15
    )
    # Against the integral of the deflection along the path, which is what
    # was done before and is still done without the closed forms; the path
    # is not used otherwise
    x, y = rng.uniform(-3.0, 3.0, (2, 12))
    ref = (0.8, -0.5)
    disk = potential.MiyamotoNagaiPotential(a=0.5, b=0.3, normalize=0.4)
    for pot in (
        potential.NFWPotential(a=2.0, normalize=1.0),
        potential.HernquistPotential(a=1.3, amp=2.0),
        potential.TriaxialHernquistPotential(a=0.7, b=1.0, c=1.4, amp=3.0),
        potential.PowerSphericalPotential(alpha=1.6, amp=1.3),
        potential.PowerTriaxialPotential(
            alpha=2.3, b=0.7, c=0.5, normalize=1.0, zvec=[0.3, 0.2, 1.0], pa=0.4
        ),
        potential.NFWPotential(a=2.0, normalize=0.6)
        + potential.PowerTriaxialPotential(alpha=2.0, b=0.7, c=0.7, normalize=0.4),
    ):
        psi = lensing.lensing_potential(pot, x, y, ref=ref)
        assert psi.shape == x.shape
        assert numpy.ndim(lensing.lensing_potential(pot, x[0], y[0], ref=ref)) == 0
        assert numpy.fabs(lensing.lensing_potential(pot, *ref, ref=ref)) < 1e-14
        with pytest.MonkeyPatch.context() as monkeypatch:
            # no deflection is evaluated
            monkeypatch.setattr(projection, "_path_integrate", None)
            assert numpy.all(lensing.lensing_potential(pot, x, y, ref=ref) == psi)
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(ellipsoidal, "_fast_potential", lambda *args: None)
            path = lensing.lensing_potential(pot, x, y, ref=ref)
        assert numpy.all(
            numpy.fabs(psi - path) < 1e-12 * numpy.amax(numpy.fabs(path))
        ), "Closed-form lensing potential does not agree with the path integral"
    # and against the line-of-sight projection for the spherical ones
    for pot in (
        potential.NFWPotential(a=2.0, normalize=1.0),
        potential.HernquistPotential(a=1.3, amp=2.0),
    ):
        assert numpy.all(
            numpy.fabs(
                lensing.lensing_potential(pot, x, y, ref=ref)
                - lensing.lensing_potential(pot, x, y, ref=ref, method="los")
            )
            < 1e-8
        ), (
            "Closed-form lensing potential does not agree with the line-of-sight projection"
        )
    # In a sum with a component without a closed form, the path integral
    # is for that component only
    pot = potential.NFWPotential(a=2.0, normalize=0.6) + disk
    psi = lensing.lensing_potential(pot, x, y, ref=ref)
    parts = lensing.lensing_potential(
        pot[0], x, y, ref=ref
    ) + lensing.lensing_potential(disk, x, y, ref=ref)
    assert numpy.all(numpy.fabs(psi - parts) < 1e-13 * numpy.amax(numpy.fabs(psi)))
    # method is still checked when no path integral is done
    with pytest.raises(ValueError, match="method must be None"):
        lensing.lensing_potential(pot[0], x, y, method="closed")
    # Another profile: neither a closed form nor the integral
    assert (
        ellipsoidal._fast_potential(
            ellipsoidal._as_ellipsoidal(
                potential.PerfectEllipsoidPotential(a=1.0, b=0.8, c=0.6)
            ),
            x,
            y,
        )
        is None
    )
    return None


def test_lensing_potential_elliptical_nfw_hernquist_integral():
    # NFW and Hernquist profiles at any orientation: the lensing potential
    # from one integral over u of the projected mass of the circular
    # profile, against the integral of the deflection along the path
    from galpy.lensing import ellipsoidal, projection

    rng = numpy.random.default_rng(8)
    r = 10.0 ** rng.uniform(-3.0, 2.0, 30)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 30)
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    ref = (0.8, -0.5)
    for pot in (
        potential.TriaxialNFWPotential(a=2.0, b=0.7, c=0.6, normalize=1.0),
        potential.TriaxialHernquistPotential(
            a=1.3, b=0.5, c=0.3, amp=2.0, zvec=[0.3, 0.2, 1.0], pa=0.4
        ),
        potential.TriaxialNFWPotential(a=2.0, b=0.7, c=0.6, normalize=0.5)
        + potential.HernquistPotential(a=0.4, normalize=0.5),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error", galpyWarning)
            psi = lensing.lensing_potential(pot, x, y, ref=ref)
        with pytest.MonkeyPatch.context() as monkeypatch:
            # no deflection is evaluated
            monkeypatch.setattr(projection, "_path_integrate", None)
            assert numpy.all(lensing.lensing_potential(pot, x, y, ref=ref) == psi)
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(ellipsoidal, "_fast_potential", lambda *args: None)
            path = lensing.lensing_potential(pot, x, y, ref=ref, npath=64)
        assert numpy.all(
            numpy.fabs(psi - path) < 1e-12 * numpy.amax(numpy.fabs(path))
        ), (
            "Lensing potential from the one-dimensional integral does not agree with the path integral"
        )
        assert numpy.fabs(lensing.lensing_potential(pot, *ref, ref=ref)) < 1e-14
    # The potential of the elliptical NFW lens is a closed form: nu does not
    # enter and nothing warns, however few nodes
    pot = potential.TriaxialNFWPotential(a=2.0, b=0.7, c=0.6, normalize=1.0)
    psi = lensing.lensing_potential(pot, x, y, ref=ref)
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        few = lensing.lensing_potential(pot, x, y, ref=ref, nu=4)
    assert numpy.all(few == psi)
    return None


# Reference values of 2F1(1, 1/2; 3/2; -u), computed once with mpmath at 50
# digits (mpmath is not a dependency of the tests), for |u| from 1e-12 to
# 0.9999, on both sides of the hand-over to the series at |u| = 0.01, at
# five phases each: Re u, Im u, Re 2F1, Im 2F1
# fmt: off
_ISOTHERMAL_HYP2F1_REFERENCE = numpy.array(
    [
        (1e-12, 0.0, 0.9999999999996667, 0.0),
        (5.403023058681398e-13, 8.414709848078965e-13, 0.9999999999998199, -2.8049032826911697e-13),
        (-8.011436155469336e-13, 5.984721441039566e-13, 1.0000000000002671, -1.9949071470151063e-13),
        (-1e-12, 1.2246467991473533e-28, 1.0000000000003333, -4.082155997162743e-29),
        (-2.107957994307797e-13, -9.77530117665097e-13, 1.0000000000000702, 3.2584337255511476e-13),
        (1e-09, 0.0, 0.9999999996666666, 0.0),
        (5.403023058681398e-10, 8.414709848078965e-10, 0.9999999998198992, -2.8049032808743936e-10),
        (-8.011436155469337e-10, 5.984721441039565e-10, 1.000000000267048, -1.9949071489310371e-10),
        (-1e-09, 1.2246467991473533e-25, 1.0000000003333334, -4.082156002056432e-26),
        (-2.107957994307797e-10, -9.77530117665097e-10, 1.0000000000702653, 3.2584337263745603e-10),
        (1e-06, 0.0, 0.9999996666668667, 0.0),
        (5.403023058681398e-07, 8.414709848078964e-07, 0.9999998198991481, -2.804901464098336e-07),
        (-8.011436155469337e-07, 5.984721441039565e-07, 1.0000002670479287, -1.9949090648630777e-07),
        (-1e-06, 1.2246467991473532e-22, 1.0000003333335334, -4.0821608957502894e-23),
        (-2.107957994307797e-07, -9.775301176650969e-07, 1.0000000702650842, 3.2584345497861453e-07),
        (0.001, 0.0, 0.9996668665239206, 0.0),
        (0.0005403023058681397, 0.0008414709848078966, 0.9998198161433648, -0.0002803084890279369),
        (-0.0008011436155469337, 0.0005984721441039566, 1.0002671045546734, -0.0001996826336166889),
        (-0.001, 1.2246467991473531e-19, 1.0003335334763017, -4.0870598382891623e-20),
        (-0.0002107957994307797, -0.000977530117665097, 1.0000700829555094, 0.00032592568134233533),
        (0.005, 0.0, 0.998338315545352, 0.0),
        (0.002701511529340699, 0.004207354924039483, 0.9990974330556698, -0.0013979077264961563),
        (-0.004005718077734669, 0.0029923607205197826, 1.0013366514217026, -0.0010022649826391108),
        (-0.005, 6.123233995736766e-19, 1.0016716845935392, -2.0533904145770194e-19),
        (-0.0010539789971538984, -0.004887650588325485, 1.000346760103595, 0.001631263049895698),
        (0.0099, 0.0, 0.9967194644446125, 0.0),
        (0.005348992828094584, 0.008330562749598177, 0.9982089816072705, -0.002759050562421943),
        (-0.007931321793914644, 0.00592487422662917, 1.00264928532466, -0.001993885509266155),
        (-0.0099, 1.2124003311558797e-18, 1.0033197416901902, -4.089860032277935e-19),
        (-0.002086878414364719, -0.009677548164884461, 1.0006776844106136, 0.0032338155216838148),
        (0.0101, 0.0, 0.9966535892942292, 0.0),
        (0.005457053289268212, 0.008498856946559755, 0.9981726369636529, -0.002814422466183508),
        (-0.00809155051702403, 0.006044568655449961, 1.0027029187820136, -0.0020345588801898165),
        (-0.0101, 1.2368932671388267e-18, 1.0033872170183875, -4.1734945201769817e-19),
        (-0.002129037574250875, -0.009873054188417479, 1.0006910035197016, 0.0032993069348632616),
        (0.02, 0.0, 0.9934122079678984, 0.0),
        (0.010806046117362796, 0.01682941969615793, 0.9963658126024296, -0.0055372372279860966),
        (-0.016022872310938675, 0.01196944288207913, 1.0053632390463139, -0.004067609884879599),
        (-0.02, 2.4492935982947064e-18, 1.0067478275975064, -8.364543175424715e-19),
        (-0.004215915988615594, -0.01955060235330194, 1.0013317469907508, 0.006548905114685537),
        (0.1, 0.0, 0.9685340823403893, 0.0),
        (0.05403023058681398, 0.08414709848078966, 0.9812916051741729, -0.026258160457007886),
        (-0.08011436155469337, 0.05984721441039566, 1.0272123025089523, -0.02200684731451109),
        (-0.1, 1.2246467991473533e-17, 1.035488294914062, -4.630561989911246e-18),
        (-0.02107957994307797, -0.0977530117665097, 1.0051273790845139, 0.03328591887340568),
        (0.5, 0.0, 0.8704197513671031, 0.0),
        (0.2701511529340699, 0.42073549240394825, 0.9022629911781841, -0.1003344548133102),
        (-0.40057180777346685, 0.2992360720519783, 1.1320693455700883, -0.16651619568383325),
        (-0.5, 6.123233995736766e-17, 1.246450480280461, -4.6141600366177933e-17),
        (-0.10539789971538985, -0.4887650588325485, 0.9852207847698994, 0.16623252272497682),
        (0.9, 0.0, 0.8001302550877688, 0.0),
        (0.4862720752813258, 0.7573238863271069, 0.8305315777920854, -0.14060095652286714),
        (-0.7210292539922404, 0.5386249296935609, 1.1380151632065725, -0.4022766388491579),
        (-0.9, 1.1021821192326179e-16, 1.9168108714139516, -4.949525846612795e-16),
        (-0.18971621948770173, -0.8797771058985874, 0.9178987763116986, 0.2662551248269637),
        (0.9999, 0.0, 0.7854124337508775, 0.0),
        (0.540248275637553, 0.8413868377094157, 0.8144545966216139, -0.14738012249631385),
        (-0.8010635011853791, 0.5984122968895461, 1.111956906646407, -0.4581035949665528),
        (-0.9999, 1.2245243344674385e-16, 5.298557300099072, -6.119989565118607e-13),
        (-0.21077471985083662, -0.9774323646533305, 0.8981668318463537, 0.28428292180104286),
    ]
)
# fmt: on


def test_isothermal_power_law_closed_form():
    # The angular function of the power-law deflection for the isothermal
    # slope, 2F1(1, 1/2; 3/2; -u) = arctan(sqrt[u]) / sqrt(u), against 50
    # digits for |u| from 1e-12 to 1 at five phases, which covers the series
    # used for |u| < 0.01 and the hand-over
    from scipy import special

    from galpy.lensing import ellipsoidal

    rng = numpy.random.default_rng(2)
    ref = _ISOTHERMAL_HYP2F1_REFERENCE
    u, expect = ref[:, 0] + 1j * ref[:, 1], ref[:, 2] + 1j * ref[:, 3]
    out = ellipsoidal._power_law_hyp2f1(1.0, u)
    # (u = -1 is the branch point of the function: the arctangent of
    # sqrt(u) loses digits as eps / |1+u| there, measured 1.1e-14 at
    # u = -0.9999; |u| = (1-q)/(1+q) of a lens only reaches 0.9999 for an
    # axis ratio q of 5e-5)
    tol = numpy.where(numpy.absolute(1.0 + u) < 1e-3, 1e-13, 1e-14)
    assert numpy.all(numpy.absolute(out / expect - 1.0) < tol), (
        "Closed form of the isothermal angular function is not accurate"
    )
    # Any other slope goes through the general function
    assert numpy.all(
        ellipsoidal._power_law_hyp2f1(1.2, u) == special.hyp2f1(1.0, 0.6, 1.4, -u)
    )
    # The deflection and Hessian of isothermal ellipsoids are continuous in
    # the slope through the isothermal one: a slope that differs by 1e-13
    # goes through the general function and must agree to 1e-11
    xs, ys = rng.uniform(-2.0, 2.0, (2, 50))
    for b, c in ((0.7, 0.7), (1.0, 1.0), (0.9, 0.3), (0.999, 0.2)):
        iso = potential.PowerTriaxialPotential(amp=1.3, alpha=2.0, b=b, c=c)
        near = potential.PowerTriaxialPotential(amp=1.3, alpha=2.0 + 1e-13, b=b, c=c)
        if b != c:
            iso, near = (
                potential.RotateAndTiltWrapperPotential(
                    pot=p, inclination=1.1, galaxy_pa=0.4
                )
                for p in (iso, near)
            )
        for func in (lensing.deflection, lensing.hessian):
            one = numpy.array(func(iso, xs, ys))
            two = numpy.array(func(near, xs, ys))
            assert numpy.all(
                numpy.fabs(one - two) < 1e-11 * numpy.amax(numpy.fabs(two), axis=0)
            ), "Isothermal closed form does not agree with the general power law"
    return None


# Reference values for the lens with convergence exp(-[x^2 + y^2/q^2] / 2)
# (an elliptical Gaussian with unit width along its major axis, x, and unit
# central convergence): Shajib (2019, MNRAS 488, 1387) eqs. 4.11-4.14
# evaluated once with mpmath at 50 digits (mpmath is not a dependency of the
# tests) for q = 0.2, 0.5 and 0.95, each at 8 positions at any angle from
# 1e-9 to 8 widths, 8 within 1e-10 to 1e-2 rad of the major axis (where
# alpha_y is small and the two terms of the expression nearly cancel) and 8
# as close to the minor axis: q, x, y, alpha_x, alpha_y, psi_xx, psi_xy,
# psi_yy
# fmt: off
_GAUSSIAN_LENS_REFERENCE = numpy.array(
    [
        (0.2, 5.476807042768734e-09, -4.432501458638118e-09, 1.825602347589578e-09, -7.387502431063529e-09, 0.3333333333333333, 3.371660445243323e-17, 1.666666666666666),
        (0.2, -1.901226098977508e-07, -1.1270107846548295e-07, -6.337420329924789e-08, -1.878351307757905e-07, 0.3333333333333135, -2.975975441131522e-14, 1.6666666666663328),
        (0.2, -0.0842407489435565, 0.015352460639992356, -0.028005706158983484, 0.025482702900603525, 0.3310077404803157, 0.0017882557041166618, 1.656045391621906),
        (0.2, 8.452045666732881e-05, -0.000573776408874069, 2.817346617084466e-05, -0.0009562924815194944, 0.33333310252618437, 6.735521562554006e-08, 1.666658659862888),
        (0.2, 8.393264155397799e-09, 1.6200198597552813e-09, 2.797754718465933e-09, 2.7000330995921354e-09, 0.3333333333333333, -1.8885075860995237e-17, 1.6666666666666665),
        (0.2, -5.183848280494178e-06, -1.870177589828222e-05, -1.7279494255581183e-06, -3.116962644379329e-05, 0.33333333308223595, -1.3464884533744817e-10, 1.6666666581469811),
        (0.2, -3.890627280451957e-05, 3.927773834274899e-05, -1.2968757553826083e-05, 6.546289670569236e-05, 0.3333333317994668, 2.1224310958083566e-09, 1.6666666281183173),
        (0.2, 3.2095266371765026e-08, 2.0610314222641195e-08, 1.0698422123921663e-08, 3.435052370440191e-08, 0.33333333333333276, -9.18741006918673e-16, 1.6666666666666556),
        (0.2, 1.3498134118381644, -2.5958182323780176e-05, 0.2675102869161227, -2.069446546291052e-05, 0.007022098124142574, 2.1864152324377964e-05, 0.7972232063652219),
        (0.2, 0.02136225619800069, 6.04448238381135e-05, 0.007119759186014543, 0.00010072221783311206, 0.33319391166879503, -1.793022117097223e-06, 1.6663497030817147),
        (0.2, 0.13632068271362327, 6.195710219160089e-10, 0.04518310567275889, 1.0246556763386573e-09, 0.3276880193741056, -1.1634126915610931e-10, 1.6538147203365545),
        (0.2, 0.3151712031209352, 3.461530223312508e-06, 0.10192711940883639, 5.535628742130719e-06, 0.3039080894307893, -1.4498405898742685e-06, 1.59918544238287),
        (0.2, 0.17734594352426808, -4.306515200472566e-09, 0.05855054686763924, -7.08411938608121e-09, 0.32381720937310843, 1.0460323088350637e-09, 1.6449772162197054),
        (0.2, 0.5031712928311783, 4.322841351447417e-05, 0.15534502253940652, 6.485854493018646e-05, 0.2618201070815046, -2.699962399158564e-05, 1.500368357218042),
        (0.2, 1.3795250226144231, -8.261293430647647e-05, 0.26761285320759004, -6.380703131855294e-05, -7.308187433142978e-05, 6.866157631362352e-05, 0.7723612307483599),
        (0.2, 5.931643467010394, 3.333484465356856e-08, 0.06945140370306464, 4.153317067497899e-10, -0.012459340501937435, -1.546331787195125e-10, 0.012459386298814738),
        (0.2, -1.7896438371265798e-08, 0.06670883786489995, -5.910849441585392e-09, 0.10881652554567801, 0.33028076978018966, 1.617835777250982e-09, 1.5615051565040472),
        (0.2, -8.921350224843081e-05, 0.759953286580548, -1.5791867859952632e-05, 0.30266308131570424, 0.17701208233620025, 1.5625574587561304e-05, -0.1755471779378288),
        (0.2, -0.0011139553545306997, 1.0447831107769556, -0.00015060320398353516, 0.25862866798708245, 0.13519674276338084, 0.00013620115165464456, -0.1351943701067681),
        (0.2, -4.649963246042233e-11, 0.07061389576113479, -1.534106367367101e-11, 0.11489052484619537, 0.32991795551778597, 4.436536361891217e-12, 1.5492294234195685),
        (0.2, -6.345530170260156e-06, 0.010099994945978342, -2.1147273320661574e-06, 0.01682498081900867, 0.333262513182161, 8.896321670320571e-08, 1.6641888645795444),
        (0.2, -9.428735609622937e-07, 6.653264617821169, -8.018186680374256e-09, 0.058893820218065024, 0.00850398930710353, 2.2732377583969627e-09, -0.00850398930710353),
        (0.2, -5.044695239923992e-08, 0.07334382354233397, -1.662997629901217e-08, 0.11910766897444726, 0.32965274428079633, 4.9884508957816894e-09, 1.5402860965850564),
        (0.2, -1.2056907462767744e-10, 0.0813878181232754, -3.9645107195414324e-11, 0.13138663541631654, 0.32881655032884793, 1.3140141954886644e-11, 1.5122544521014958),
        (0.5, 0.007070717890728629, 0.004175303389014896, 0.004713691681775803, 0.0055668921455488555, 0.6666311445034847, -2.6241108047465518e-05, 1.3332491313950718),
        (0.5, 2.700554288532468e-07, 7.288788153385625e-07, 1.8003695256876377e-07, 9.71838420450934e-07, 0.6666666666663901, -1.749668276072713e-13, 1.333333333331412),
        (0.5, 0.09475984924172243, 0.4101925005230222, 0.056566879256647315, 0.47181153738639536, 0.594104899091209, -0.028673974005562756, 0.8280051106488778),
        (0.5, 3.3582728001290284e-07, -4.130719093819361e-07, 2.2388485334190275e-07, -5.507625458424772e-07, 0.6666666666665282, 1.2330739180216845e-13, 1.3333333333326765),
        (0.5, 0.00025501111656548207, 0.0002606980007310519, 0.0001700074002697688, 0.00034759730577420766, 0.6666666003325443, -5.909411693442876e-08, 1.3333330627830242),
        (0.5, -2.6203828286303364e-06, 8.661205854141048e-06, -1.7469218856628603e-06, 1.1548274471391577e-05, 0.6666666666295114, 2.017393341641904e-11, 1.3333333330635564),
        (0.5, -0.0011677911977156252, 5.252029112654911e-05, -0.0007785271687937966, 7.002702283089664e-05, 0.6666659078097582, 5.451795641223196e-08, 1.3333327174209089),
        (0.5, 5.175035355674595e-08, -7.173846429525327e-08, 3.450023570449716e-08, -9.565128572700384e-08, 0.6666666666666629, 3.2999919030198466e-15, 1.333333333333314),
        (0.5, 0.033329426167250195, -0.00017566418475018958, 0.022212762034272703, -0.00023413219789843797, 0.6660497155360673, 5.20200675924203e-06, 1.3328396188923963),
        (0.5, 1.4651939540118084, 6.777246527624169e-05, 0.5650883998022814, 4.6234821055934936e-05, 0.0014842487026106679, -3.926072842982218e-05, 0.6822065651657251),
        (0.5, 1.5186157972510341, -7.77939222883233e-09, 0.5645792220461987, -5.068992530488915e-09, -0.02027701503715166, 4.407691893868747e-09, 0.6515923585523801),
        (0.5, 0.44079416397606225, 1.0094789970924672e-06, 0.27853335370329074, 1.262005014951746e-06, 0.5646854229077439, -3.6681449992807124e-07, 1.2501548012235648),
        (0.5, 4.6895488448447695, 0.0002083547509931773, 0.22142130082829947, 1.0667637527835002e-05, -0.05116585682378057, -5.189636329620821e-06, 0.05119939631099858),
        (0.5, 0.03951369468967605, 1.0275615890549384e-11, 0.026331041462615574, 1.369369284120818e-11, 0.6657996586180903, -3.60694306711647e-13, 1.3326396185947789),
        (0.5, 2.93503484198607, -8.066527134738697e-05, 0.3738502513823412, -1.3358765799409407e-05, -0.13866536423206763, 1.2068948128204164e-05, 0.16560739864822707),
        (0.5, 0.030907451957391068, 2.730976002601404e-09, 0.020599501305370183, 3.640142076121516e-09, 0.6661361100331916, -7.500103014037502e-11, 1.3329088474794657),
        (0.5, -1.7160773147537442e-05, 6.260908986602788, -4.147855452894803e-07, 0.15682580276826955, 0.024170562813102377, 1.2575663596117107e-07, -0.024170562813102377),
        (0.5, -2.4768894142336698e-09, 0.643737651847258, -1.2830817068012798e-09, 0.6108027429040929, 0.5180213938611609, 9.158971240261463e-10, 0.355127530719576),
        (0.5, -5.265772806941424e-07, 0.5753908948767719, -2.8592207715107036e-07, 0.5820261648126535, 0.5429821749508886, 1.8928639376387738e-07, 0.48850107694285017),
        (0.5, -6.575006716874353e-09, 6.525599455850066, -1.4688629755963119e-10, 0.15067503495924342, 0.022340098479695314, 4.289096466045764e-11, -0.022340098479695314),
        (0.5, -1.3439121657802244e-06, 1.9159971996188796, -2.448614988013433e-07, 0.4504316398575504, 0.18220052250146312, 1.8158215287872422e-07, -0.18090513235439387),
        (0.5, -3.8082029506226943e-06, 1.9532628075267524, -6.750436574388952e-07, 0.4437764160750971, 0.17726042077827164, 4.952706501089676e-07, -0.1762895566313871),
        (0.5, -2.2372289295778782e-06, 0.014350660575548924, -1.4912812039472892e-06, 0.01913071186598188, 0.666575147597666, 2.8531882199266614e-08, 1.3326012561857612),
        (0.5, -1.660537284830947e-08, 0.11774169610724784, -1.0968719591421818e-08, 0.15507126228657975, 0.6605524423703921, 1.7113873060104591e-09, 1.2847568167619754),
        (0.95, -1.1514643099166821e-10, 1.5590601737406105e-09, -1.1219395840213825e-10, 1.5990360756313955e-09, 0.9743589743589743, 9.442220365942483e-20, 1.0256410256410258),
        (0.95, -0.00015110273113949367, -7.291116665404746e-05, -0.0001472283010771064, -7.478068320076751e-05, 0.9743589561333815, -5.794648944492737e-09, 1.0256410151442363),
        (0.95, -4.451552372682465e-08, 9.795694566657104e-08, -4.337410004152132e-08, 1.0046866222212383e-07, 0.9743589743589703, 2.293546213821169e-15, 1.0256410256410171),
        (0.95, -0.016016658426317297, -0.014788214989584771, -0.015604044460975831, -0.015165491493432243, 0.9741124236616043, -0.00012455931201615185, 1.0253887879662797),
        (0.95, -6.124462791184752e-06, -3.489076153302855e-06, -5.967425283642432e-06, -3.578539644366803e-06, 0.9743589743281281, -1.1239298922365767e-11, 1.0256410256208741),
        (0.95, 4.63088320087751e-06, 3.564152959144647e-06, 4.512142605943346e-06, 3.6555414965257577e-06, 0.9743589743398282, -8.68122343913997e-12, 1.025641025624651),
        (0.95, -0.9430466378208437, 0.3569053515502478, -0.7173505496092139, 0.2845254877897743, 0.4484763340365627, 0.12609799529684362, 0.7462381969760872),
        (0.95, -5.982181531768456e-06, 4.958085970643525e-06, -5.828792261631843e-06, 5.0852163800662115e-06, 0.9743589743261343, 1.5600352571139927e-11, 1.0256410256108408),
        (0.95, 0.10272344442042425, 4.622627114819849e-06, 0.09982368414875877, 4.728350839335756e-06, 0.9666047640522313, -2.488699035641869e-07, 1.0228709177345312),
        (0.95, 0.10215443650873754, 5.1798833905143384e-11, 0.09927365406727637, 5.298510320996418e-11, 0.9666901815012782, -2.77337275470442e-12, 1.0229014673765273),
        (0.95, 0.24786782383119152, -5.570389115466481e-10, 0.23780917802775664, -5.624142924471919e-10, 0.929845703808266, 7.11327289852326e-11, 1.009649919941174),
        (0.95, 0.018644344344943557, -2.35140134903335e-08, 0.01816469213031327, -2.4114787468405004e-08, 0.9741028042137616, 2.305598519603238e-10, 1.0255496144168867),
        (0.95, 0.38509464813423233, 6.64228206230496e-08, 0.3615323131118613, 6.559912792684293e-08, 0.8694675166550367, -1.2798739524458544e-08, 0.9875992514548383),
        (0.95, 4.70045219137261, -9.883552677532105e-05, 0.40601754050317485, -8.614306458553617e-06, -0.08712613026586143, 3.7146479447388493e-06, 0.08715799603390183),
        (0.95, 0.4290164927430862, -1.973910649840109e-08, 0.39920127271281003, -1.9318800417935137e-08, 0.8454530613705712, 4.186744235187544e-09, 0.9787069348605013),
        (0.95, 1.4366123689934012, -5.433626071773904e-09, 0.8693577984607039, -3.4312159370562013e-09, 0.08116083691632366, 2.1083287840633625e-09, 0.6314781127248272),
        (0.95, -2.9140898737144604e-07, 5.580947320796615, -1.761189275280249e-08, 0.3393881402510191, 0.06043702670828508, 6.253421574537523e-09, -0.06043696260649444),
        (0.95, -1.7500987999007243e-08, 2.767799474824775, -4.132889144593924e-09, 0.6687903330679393, 0.23615176153645523, 2.7229045021331974e-09, -0.20745628162856994),
        (0.95, -2.806402799998464e-06, 1.4375348977722249, -1.6517778670885891e-06, 0.8821700821840845, 0.5885747644935865, 1.0383206298325252e-06, 0.04795009040616582),
        (0.95, -0.007139123585813509, 2.2812491344013828, -0.0023529442625788185, 0.7745089424393301, 0.3295795324149954, 0.0016580820111740417, -0.21766668687061363),
        (0.95, -2.435308593750955e-09, 2.390029275822714, -7.436573435462024e-10, 0.7506208101573948, 0.3053647268582061, 5.192870499347088e-10, -0.2209090727713501),
        (0.95, -1.1407933160791185e-08, 0.054436483753631956, -1.1106536525104178e-08, 0.05578687659808367, 0.9735800840135617, 3.2627860894657313e-10, 1.0231391408142279),
        (0.95, -5.532894191914591e-06, 0.2498577568799383, -5.301211875245873e-06, 0.2519205892436843, 0.9581263785798303, 7.107800733934081e-07, 0.9738828898066918),
        (0.95, -0.0001179229494988409, 0.09860030680945965, -0.00011459831854127417, 0.1008589820419845, 0.9718067452130112, 6.093941311011454e-06, 1.017449877783255),
    ]
)
# fmt: on


def test_gaussian_closed_form():
    # Deflection and Hessian of Gaussian components in closed form (Shajib
    # 2019, MNRAS 488, 1387, eqs. 4.11-4.14), against a 50-digit evaluation
    # of the same expressions for a Gaussian along the axes, component by
    # component and each relative to itself. Measured at these positions:
    # deflection up to 3e-13, Hessian up to 7e-12 (with 120 random positions
    # per axis ratio: 3e-12 and 5e-11, both for q = 0.95)
    from galpy.lensing import ellipsoidal

    rng = numpy.random.default_rng(3)
    sigma = 0.7
    for q in (0.2, 0.5, 0.95):
        # b = c = q seen along z: widths 1 along x and q along y
        pot = potential.TriaxialGaussianPotential(amp=1.3, sigma=1.0, b=q, c=q)
        kappa0 = 4.0 * numpy.pi * lensing.surface_density(pot, 1e-200, 0.0)
        ref = _GAUSSIAN_LENS_REFERENCE[_GAUSSIAN_LENS_REFERENCE[:, 0] == q]
        assert len(ref) == 24
        x, y = ref[:, 1], ref[:, 2]
        out = list(lensing.deflection(pot, x, y)) + list(lensing.hessian(pot, x, y))
        for o, e in zip(out, kappa0 * ref[:, 3:].T):
            assert numpy.all(numpy.fabs(o / e - 1.0) < 1e-10), (
                "Closed form of a Gaussian component is not accurate"
            )
    # Any orientation, from 1e-6 to 300, against the integral over u of the
    # other profiles with many nodes (measured: 2e-13 to 7e-13); beyond ten
    # widths the Hessian is the far-field series, the deflection is not
    r = 10.0 ** rng.uniform(-6.0, 2.5, 60)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 60)
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    for pot in _inclined_gaussians():
        for hess, func in [(False, lensing.deflection), (True, lensing.hessian)]:
            generic = numpy.array(
                ellipsoidal._deflection_and_hessian(pot, x, y, 1024, 64, hess)[0]
            )
            out = numpy.array(func(pot, x, y))
            assert numpy.all(
                numpy.sqrt(numpy.sum((out - generic) ** 2.0, axis=0))
                < 1e-11 * numpy.sqrt(numpy.sum(generic**2.0, axis=0))
            ), "Closed form of an inclined Gaussian component is not accurate"
    # A round projection: alpha = 4 M(<R) / R with the mass of a circular
    # Gaussian, also at the center and far out (the function itself: the
    # top-level ones replace the center)
    pot = potential.TriaxialGaussianPotential(amp=1.3, sigma=sigma)
    kappa0 = 4.0 * numpy.pi * lensing.surface_density(pot, 1e-200, 0.0)
    x = numpy.array([0.0, 1e-9, 0.3, 2.0, 50.0])
    y = numpy.array([0.0, 2e-9, -0.4, 1.0, -20.0])
    R2 = x**2.0 + y**2.0
    t = R2 / (2.0 * sigma**2.0)
    g = numpy.where(t > 0.0, -numpy.expm1(-t) / numpy.where(t > 0.0, t, 1.0), 1.0)
    ax, ay = ellipsoidal._gaussian_closed_form(pot, x, y, False)
    assert numpy.all(numpy.fabs(ax - kappa0 * g * x) <= 1e-14 * kappa0 * numpy.fabs(x))
    assert numpy.all(numpy.fabs(ay - kappa0 * g * y) <= 1e-14 * kappa0 * numpy.fabs(y))
    hxx, hxy, hyy = ellipsoidal._gaussian_closed_form(pot, x, y, True)
    kappa = kappa0 * numpy.exp(-R2 / (2.0 * sigma**2.0))
    assert numpy.all(numpy.fabs(0.5 * (hxx + hyy) - kappa) < 1e-14 * kappa0)
    assert numpy.fabs(hxx[0] - kappa0) < 1e-14 * kappa0 and hxy[0] == 0.0
    return None


def test_elliptical_nfw_closed_form():
    # Components with an NFW profile and an elliptical projection have the
    # deflection and the Hessian in closed form (Heyrovsky & Karamazov
    # 2024)
    from galpy.lensing import ellipsoidal

    T = potential.TriaxialNFWPotential
    rng = numpy.random.default_rng(12)
    # Ten decades of radius, and 500 positions around the scale radius
    r = 10.0 ** rng.uniform(-6.0, 4.0, 1500)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 1500)
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    x[:500], y[:500] = rng.uniform(-3.0, 3.0, (2, 500))
    for pot in (
        T(amp=1.3, a=2.0, b=0.7, c=0.7),
        T(amp=0.8, a=1.5, b=1.0, c=0.6, zvec=[0.3, -0.5, 0.81], pa=0.7),
        T(amp=0.8, a=0.7, b=0.8, c=0.3, zvec=[-0.7, 0.1, 0.2], pa=-1.2),
        T(amp=0.8, a=1.0, b=1.0, c=0.1, zvec=[1.0, 0.0, 0.05], pa=0.2),
        T(amp=1.0, a=1.0, b=0.999, c=0.999),
    ):
        for hess, func, tol in (
            (False, lensing.deflection, 1e-12),
            (True, lensing.hessian, 3e-12),
        ):
            ref = numpy.array(
                ellipsoidal._deflection_and_hessian(pot, x, y, 512, 64, hess)[0]
            )
            out = numpy.array(func(pot, x, y))
            diff = numpy.sqrt(((out - ref) ** 2.0).sum(axis=0))
            assert numpy.all(diff < tol * numpy.sqrt((ref**2.0).sum(axis=0))), (
                f"Closed-form {func.__name__} of an elliptical NFW component does not agree with the one-dimensional integral"
            )
    # Next to the unit ellipse, where the printed expressions are 0/0
    pot = T(amp=1.3, a=2.0, b=0.7, c=0.7)
    m = 1.0 + 10.0 ** rng.uniform(-14.0, -2.0, 300) * rng.choice([-1.0, 1.0], 300)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 300)
    x, y = 2.0 * m * numpy.cos(phi), 2.0 * 0.7 * m * numpy.sin(phi)
    for hess, func in ((False, lensing.deflection), (True, lensing.hessian)):
        ref = numpy.array(
            ellipsoidal._deflection_and_hessian(pot, x, y, 512, 64, hess)[0]
        )
        out = numpy.array(func(pot, x, y))
        diff = numpy.sqrt(((out - ref) ** 2.0).sum(axis=0))
        assert numpy.all(diff < 1e-12 * numpy.sqrt((ref**2.0).sum(axis=0)))
    # Within 0.1 of a focus (at x = +- a sqrt[1-q^2]) the direct expressions
    # lose digits and a form that is regular there is used, down to the
    # focus itself; the integral over u is not used anywhere, so that there
    # is nothing to warn about
    for q in (0.7, 0.3, 0.1):
        pot = T(amp=1.3, a=2.0, b=q, c=q)
        foc = 2.0 * numpy.sqrt(1.0 - q**2.0)
        d = 2.0 * 10.0 ** rng.uniform(-10.0, -1.0, (4, 100))
        d[:2] = 2.0 * rng.uniform(0.03, 0.12, (2, 100))
        phi = rng.uniform(0.0, 2.0 * numpy.pi, (4, 100))
        x = rng.choice([-1.0, 1.0], (4, 100)) * foc + d * numpy.cos(phi)
        y = d * numpy.sin(phi)
        x[0, :2], y[0, :2] = [-foc, foc], 0.0
        for hess, func in ((False, lensing.deflection), (True, lensing.hessian)):
            with warnings.catch_warnings():
                warnings.simplefilter("error", galpyWarning)
                out = func(pot, x, y, nu=2)
            ref = numpy.array(
                ellipsoidal._deflection_and_hessian(pot, x, y, 512, 64, hess)[0]
            )
            diff = numpy.sqrt(((numpy.array(out) - ref) ** 2.0).sum(axis=0))
            assert numpy.all(diff < 5e-12 * numpy.sqrt((ref**2.0).sum(axis=0)))
            assert all(o.shape == x.shape for o in out)
    # Not used for a circular projection or for another profile
    assert ellipsoidal._elliptical_nfw(T(a=2.0, b=1.0, c=0.6), x, y, False) is None
    assert (
        ellipsoidal._elliptical_nfw(
            potential.TriaxialHernquistPotential(a=2.0, b=0.7, c=0.6), x, y, False
        )
        is None
    )


def test_elliptical_hernquist_closed_form():
    # Components with a Hernquist profile and an elliptical projection have
    # the deflection and the Hessian in closed form (derived from that of
    # the NFW lens)
    from galpy.lensing import ellipsoidal

    T = potential.TriaxialHernquistPotential
    rng = numpy.random.default_rng(13)
    # Ten decades of radius, and 500 positions around the scale radius
    r = 10.0 ** rng.uniform(-6.0, 4.0, 1500)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 1500)
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    x[:500], y[:500] = rng.uniform(-3.0, 3.0, (2, 500))
    for pot in (
        T(amp=1.3, a=2.0, b=0.7, c=0.7),
        T(amp=0.8, a=1.5, b=1.0, c=0.6, zvec=[0.3, -0.5, 0.81], pa=0.7),
        T(amp=0.8, a=0.7, b=0.8, c=0.3, zvec=[-0.7, 0.1, 0.2], pa=-1.2),
        T(amp=0.8, a=1.0, b=1.0, c=0.1, zvec=[1.0, 0.0, 0.05], pa=0.2),
        T(amp=1.0, a=1.0, b=0.999, c=0.999),
    ):
        for hess, func, tol in (
            (False, lensing.deflection, 1e-12),
            (True, lensing.hessian, 3e-12),
        ):
            ref = numpy.array(
                ellipsoidal._deflection_and_hessian(pot, x, y, 512, 64, hess)[0]
            )
            out = numpy.array(func(pot, x, y))
            diff = numpy.sqrt(((out - ref) ** 2.0).sum(axis=0))
            assert numpy.all(diff < tol * numpy.sqrt((ref**2.0).sum(axis=0))), (
                f"Closed-form {func.__name__} of an elliptical Hernquist component does not agree with the one-dimensional integral"
            )
    # Next to the unit ellipse, where the expressions are 0/0, and on both
    # sides of the hand-over to the series in a^2-1
    pot = T(amp=1.3, a=2.0, b=0.7, c=0.7)
    m = 1.0 + 10.0 ** rng.uniform(-14.0, -0.5, 400) * rng.choice([-1.0, 1.0], 400)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 400)
    x, y = 2.0 * m * numpy.cos(phi), 2.0 * 0.7 * m * numpy.sin(phi)
    for hess, func in ((False, lensing.deflection), (True, lensing.hessian)):
        ref = numpy.array(
            ellipsoidal._deflection_and_hessian(pot, x, y, 512, 64, hess)[0]
        )
        out = numpy.array(func(pot, x, y))
        diff = numpy.sqrt(((out - ref) ** 2.0).sum(axis=0))
        assert numpy.all(diff < 3e-12 * numpy.sqrt((ref**2.0).sum(axis=0)))
    # Within 0.1 of a focus (at x = +- a sqrt[1-q^2]) the direct expressions
    # lose digits and a form that is regular there is used, down to the
    # focus itself; the integral over u is not used anywhere, so that there
    # is nothing to warn about
    for q in (0.7, 0.3, 0.1):
        pot = T(amp=1.3, a=2.0, b=q, c=q)
        foc = 2.0 * numpy.sqrt(1.0 - q**2.0)
        d = 2.0 * 10.0 ** rng.uniform(-10.0, -1.0, (4, 100))
        d[:2] = 2.0 * rng.uniform(0.03, 0.12, (2, 100))
        phi = rng.uniform(0.0, 2.0 * numpy.pi, (4, 100))
        x = rng.choice([-1.0, 1.0], (4, 100)) * foc + d * numpy.cos(phi)
        y = d * numpy.sin(phi)
        x[0, :2], y[0, :2] = [-foc, foc], 0.0
        for hess, func in ((False, lensing.deflection), (True, lensing.hessian)):
            with warnings.catch_warnings():
                warnings.simplefilter("error", galpyWarning)
                out = func(pot, x, y, nu=2)
            ref = numpy.array(
                ellipsoidal._deflection_and_hessian(pot, x, y, 512, 64, hess)[0]
            )
            diff = numpy.sqrt(((numpy.array(out) - ref) ** 2.0).sum(axis=0))
            assert numpy.all(diff < 5e-12 * numpy.sqrt((ref**2.0).sum(axis=0)))
            assert all(o.shape == x.shape for o in out)
    # Not used for a circular projection or for another profile
    assert (
        ellipsoidal._elliptical_hernquist(T(a=2.0, b=1.0, c=0.6), x, y, False) is None
    )
    assert (
        ellipsoidal._elliptical_hernquist(
            potential.TriaxialNFWPotential(a=2.0, b=0.7, c=0.6), x, y, False
        )
        is None
    )


def test_elliptical_hernquist_potential_closed_form():
    # The lensing potential of a Hernquist component with an elliptical
    # projection in closed form, against the integral over u, over fourteen
    # decades of radius, next to the foci and next to the scale ellipse
    from galpy.lensing import ellipsoidal

    T = potential.TriaxialHernquistPotential
    rng = numpy.random.default_rng(14)
    r = 10.0 ** rng.uniform(-8.0, 6.0, 1500)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 1500)
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    x[:500], y[:500] = rng.uniform(-4.0, 4.0, (2, 500))
    for pot in (
        T(amp=1.3, a=2.0, b=0.7, c=0.7),
        T(amp=0.8, a=1.5, b=1.0, c=0.6, zvec=[0.3, -0.5, 0.81], pa=0.7),
        T(amp=0.8, a=0.7, b=0.8, c=0.3, zvec=[-0.7, 0.1, 0.2], pa=-1.2),
        T(amp=0.8, a=1.0, b=1.0, c=0.1, zvec=[1.0, 0.0, 0.05], pa=0.2),
        T(amp=1.0, a=1.0, b=0.999, c=0.999),
    ):
        ref = ellipsoidal._potential_integral(pot, x, y, 512)[0]
        out = ellipsoidal._fast_potential(pot, x, y)
        assert numpy.all(numpy.fabs(out / ref - 1.0) < 1e-12), (
            "Closed-form lensing potential of an elliptical Hernquist component does not agree with the one-dimensional integral"
        )
    pot = T(amp=1.3, a=2.0, b=0.7, c=0.7)
    foc = 2.0 * numpy.sqrt(1.0 - 0.7**2.0)
    d = 2.0 * 10.0 ** rng.uniform(-12.0, -1.0, 300)
    m = 1.0 + 10.0 ** rng.uniform(-14.0, -0.5, 300) * rng.choice([-1.0, 1.0], 300)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 300)
    for x, y in (
        (rng.choice([-1.0, 1.0], 300) * foc + d * numpy.cos(phi), d * numpy.sin(phi)),
        (2.0 * m * numpy.cos(phi), 2.0 * 0.7 * m * numpy.sin(phi)),
        # both sides of the hand-over between the two forms
        (2.0 * 2.0 * m * numpy.cos(phi), 2.0 * 2.0 * 0.7 * m * numpy.sin(phi)),
    ):
        ref = ellipsoidal._potential_integral(pot, x, y, 512)[0]
        out = ellipsoidal._fast_potential(pot, x, y)
        assert numpy.all(numpy.fabs(out / ref - 1.0) < 1e-12)
    # Zero at the center, and at the foci themselves
    assert ellipsoidal._fast_potential(pot, numpy.zeros(1), numpy.zeros(1))[0] == 0.0
    x, y = numpy.array([-foc, foc]), numpy.zeros(2)
    ref = ellipsoidal._potential_integral(pot, x, y, 512)[0]
    assert numpy.all(
        numpy.fabs(ellipsoidal._fast_potential(pot, x, y) / ref - 1.0) < 1e-12
    )
    # No quadrature, so nothing to warn about, whatever nu
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ellipsoidal._fast_potential(pot, x, y, nu=2)


# Reference values for elliptical NFW and Hernquist lenses with an axis ratio
# of 0.03, convergences 2 (1-F) / (a^2-1) and ([2+a^2] F - 3) / (a^2-1)^2,
# a^2 = x^2 + y^2 / 0.03^2, computed once with mpmath at 90 digits (50 are
# not enough next to the scale ellipse) from the complex deflection of
# Heyrovsky & Karamazov (2024, eq. 25), its scale derivative and their
# derivatives: 8 positions within 1e-10 to 0.1 of a focus, 8 within 1e-14 to
# 0.1 of the scale ellipse close to a focus, 8 from 1e-6 to 1e4, and the two
# foci (1e-300 above the axis); x, y, then alpha_x, alpha_y, psi_xx, psi_xy,
# psi_yy for the NFW and for the Hernquist lens
# fmt: off
_FLAT_NFW_HERNQUIST_REFERENCE = numpy.array(
    [
        (0.9995498827385564, -1.0458516893611402e-08, 0.058826261689411914, -1.3949712450088172e-08, 0.0002401855982780976, 1.6540326118427626e-08, 1.3338136364830744, 0.029533169588003054, -5.683271934021924e-09, -0.009665800925691248, 9.569250103667831e-09, 0.543410886250341),
        (0.9995553286525056, 1.3515973325361574e-06, 0.05882626299570363, 1.8027673114480874e-06, 0.00024007765892797295, -2.1375531918242497e-06, 1.3338050220903486, 0.029533116948043208, 7.344659691313163e-07, -0.009665802418918235, -1.2366581641364793e-06, 0.5434059024917361),
        (0.9998021561499606, -0.0006595246931559903, 0.05882597789280968, -0.0008793347869408452, 0.00023582080639028558, 0.0010423214541173276, 1.3330273932559757, 0.029530532303383244, -0.00035819201610932797, -0.009665410520245, 0.0006029330559305914, 0.5429586761168335),
        (0.9995129750252422, 3.6078437489483784e-05, 0.05882625178184688, 4.812400392661909e-05, 0.0002409190802618033, -5.706251858414769e-05, 1.3338708481252377, 0.029533525734886563, 1.9606626113637785e-05, -0.009665789399221025, -3.301354613029134e-05, 0.5434439936074167),
        (-0.9995499013889921, 6.333992213941512e-09, -0.05882626169389153, 8.448365001505994e-09, 0.0002401852286096906, 1.0017318355301948e-08, 1.3338136069871487, -0.029533169407731687, 3.4419602143938174e-09, -0.009665800930812929, 5.795425265063106e-09, 0.5434108691857501),
        (-0.9995498988399036, -2.1977332627161773e-10, -0.058826261693279314, -2.9313665391991804e-10, 0.00024018527913483023, -3.4757532236426333e-10, 1.3338136110186118, -0.029533169432370686, -1.1942721476569486e-10, -0.009665800930112933, -2.010864320851291e-10, 0.5434108715181151),
        (0.9995542225457784, -2.7248270671440873e-06, 0.05882626272571346, -3.6343927914807785e-06, 0.00024009959079540621, 4.3093268350769085e-06, 1.3338067664111772, 0.0295331276368912, -1.4806898683034633e-06, -0.009665802109386445, 2.4931154788655045e-06, 0.5434069116834825),
        (-0.9995498970698394, 6.2879215509815495e-09, -0.05882626169285414, 8.386915367318705e-09, 0.00024018531421909906, 9.944456883339227e-09, 1.333813613817964, -0.029533169449479757, 3.4169249402400403e-09, -0.009665800929626822, 5.7532719576802985e-09, 0.5434108731376541),
        (0.9999999366147895, 1.069342738768253e-05, 0.05882636768907273, 1.4255430824513542e-05, 0.00023127126053046343, -1.689781495103957e-05, 1.333102061845235, 0.029528819377124267, 5.806523521628707e-06, -0.009665921964592816, -9.774027571766766e-06, 0.5429992551678873),
        (0.9999987018906911, 4.833838126362744e-05, 0.058826365647692655, 6.444006144333973e-05, 0.0002312989374221308, -7.638466854967354e-05, 1.3331020343924767, 0.02952883029627612, 2.6247743225548205e-05, -0.00966591929505839, -4.418240765080276e-05, 0.5429992526264291),
        (-0.999983742938321, -0.00019256631539167168, -0.05882633473268622, -0.00025671338012344937, 0.000231645648507528, -0.00030429743716777396, 1.333094737227813, -0.02952895900893997, -0.00010456501577693443, -0.009665878699260944, -0.0001760123957988588, 0.5429952403469805),
        (-0.9999880140067193, 0.00014688919710144702, -0.058826347972778206, 0.000195820133295746, 0.0002315385209861187, 0.0002321175751566266, 1.3331017932322426, -0.029528924811490512, 7.976179618059947e-05, -0.009665896181268452, 0.00013426186502342384, 0.5429992286116849),
        (1.0169142044611865, 6.229094893378214e-05, 0.058827491911981965, 8.140080070104639e-05, -9.52608623100426e-05, -9.542862357794828e-05, 1.3067815686458601, 0.029365306921815097, 3.287937091628904e-05, -0.009667045817455477, -5.476732613916441e-05, 0.5278342027483458),
        (0.9999671898967132, 0.00024287066339401513, 0.05882631358822663, 0.00032377972298180485, 0.0002320052320299304, -0.0003837966499349456, 1.333101391263908, 0.02952910899759701, 0.0001318834423611673, -0.00966585121747382, -0.00022199781426754655, 0.5429992206437244),
        (0.9999757781709744, 0.00020880280605064573, 0.05882632773797368, 0.00027836074192642547, 0.0002318128072993364, -0.0003299583794492662, 1.3331015206615044, 0.029529033017053622, 0.00011338284646855842, -0.009665869719882147, -0.00019085585890704157, 0.5429992031306271),
        (1.00004779405612, -0.0001626766663325689, 0.058826357917744806, -0.00021685103658537408, 0.00023036238614015936, 0.00025703628885594436, 1.3330029842699964, 0.0295283447500156, -8.832547230751202e-05, -0.009665906776749389, 0.0001486712031421788, 0.5429421057161004),
        (-0.01644989957245334, 0.017142594434891367, -0.0058976731878573885, 0.08767032828498589, 0.33428667677831014, 0.08521131467320528, 2.112156537968646, -0.004967956220281546, 0.06123822681478784, 0.27788548376681405, 0.0831654154332653, 0.9790518595992934),
        (-198.66802710392096, -568.3559391814348, -0.00035801181988834774, -0.0012204810211610846, 1.4688065013175321e-06, -1.0281739759991235e-06, -1.4576641221016358e-06, -3.272396196581132e-05, -9.387183235079384e-05, 1.2901917669072157e-07, -1.0239864617392304e-07, -1.290187148178796e-07),
        (-0.16859362905875677, -0.364301308203474, -0.013487436195554175, -0.11587546351943497, 0.07432181832955077, -0.026065376966761863, -0.05037401695034313, -0.00826098516908536, -0.046564843374675036, 0.04419317977946224, -0.019666958324115198, -0.0427594899740441),
        (0.00014512134851019193, 6.209460164436869e-05, 0.0001413269480369966, 0.0016235264985447018, 0.9136995037768525, -0.13169666701450716, 22.570412015406305, 0.0001328733000410149, 0.001502957621839593, 0.8554472684215817, -0.13169607083992968, 20.628807297179993),
        (-2.6773161950552542e-06, 2.833115284294399e-07, -3.975252861162012e-06, 1.3046221439701284e-05, 1.3833987121679563, 0.14282245657614806, 43.51521958915272, -3.819292694500616e-06, 1.2496101967718974e-05, 1.325146285018004, 0.14282245648179856, 41.57347202259906),
        (146.77089585183285, -211.7434813679623, 0.0012437646413513913, -0.002270141837838644, 3.908869433457447e-06, 7.342466946487139e-06, -3.828628121410218e-06, 0.00013137669839470437, -0.00019089716952478707, 3.196551516258782e-07, 8.36048750498032e-07, -3.1964622586572225e-07),
        (0.011079480178415854, 0.17063371861223486, 0.0015359902495322576, 0.12943980158971713, 0.13848342401363398, -0.005393949471860606, -0.042662202831703945, 0.001074962472270199, 0.06105021456004861, 0.09688288971987688, -0.004618351944235225, -0.08558444345183977),
        (-3267.8891889927945, -3161.2200042770255, -0.00014506514840577613, -0.00016863223196592758, 3.2204043926737295e-09, -4.322021236209018e-08, -2.8605149559717275e-09, -9.480236598319433e-06, -9.175325070264454e-06, -9.480524286156974e-11, -2.8994765409754646e-09, 9.480792395995625e-11),
        (-0.9995498987044118, 1e-300, -0.05882626169324677, 1.3338136112328947e-300, 0.0002401852818203487, 1.5815173221773237e-300, 1.3338136112328947, -0.029533169433680322, 5.434108716420864e-301, -0.00966580093007574, 9.149719647938626e-301, 0.5434108716420863),
        (0.9995498987044118, 1e-300, 0.05882626169324677, 1.3338136112328947e-300, 0.0002401852818203487, -1.5815173221773237e-300, 1.3338136112328947, 0.029533169433680322, 5.434108716420864e-301, -0.00966580093007574, -9.149719647938626e-301, 0.5434108716420863),
    ]
)
# fmt: on


def test_elliptical_nfw_hernquist_flat():
    # A very flat lens (axis ratio 0.03), for which the integral over u with
    # its default number of nodes is wrong by up to 1e-6: the closed forms
    # against 90 digits, near the foci and the scale ellipse included
    ref = _FLAT_NFW_HERNQUIST_REFERENCE
    x, y = ref[:, 0], ref[:, 1]
    q = 0.03
    for T, col, tola, tolh in (
        (potential.TriaxialNFWPotential, 2, 1e-12, 1e-12),
        (potential.TriaxialHernquistPotential, 7, 1e-12, 1e-12),
    ):
        # b = c = q seen along z: unit scale semi-major axis along x, and
        # kappa_s = kappa_h = q for amp = 1
        pot = T(amp=1.0, a=1.0, b=q, c=q)
        with warnings.catch_warnings():
            warnings.simplefilter("error", galpyWarning)
            alpha = numpy.array(lensing.deflection(pot, x, y)) / q
            hess = numpy.array(lensing.hessian(pot, x, y)) / q
        ra, rh = ref[:, col : col + 2].T, ref[:, col + 2 : col + 5].T
        ea = numpy.sqrt(((alpha - ra) ** 2.0).sum(axis=0) / (ra**2.0).sum(axis=0))
        eh = numpy.sqrt(((hess - rh) ** 2.0).sum(axis=0) / (rh**2.0).sum(axis=0))
        assert numpy.all(ea < tola), (
            f"Closed-form deflection of a flat {T.__name__} is not accurate"
        )
        assert numpy.all(eh < tolh), (
            f"Closed-form Hessian of a flat {T.__name__} is not accurate"
        )


def test_elliptical_closed_forms_non_finite_position():
    # A position that is not a number gives results that are not numbers,
    # without numerical warnings and without changing the other positions
    x = numpy.array([0.3, numpy.nan, -0.8, 1.42])
    y = numpy.array([0.4, 0.2, numpy.nan, 0.01])
    for T in (potential.TriaxialNFWPotential, potential.TriaxialHernquistPotential):
        pot = T(amp=1.3, a=2.0, b=0.7, c=0.7)
        for func in (lensing.deflection, lensing.hessian, lensing.lensing_potential):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                out = numpy.atleast_2d(func(pot, x, y))
                good = numpy.atleast_2d(func(pot, x[[0, 3]], y[[0, 3]]))
            assert numpy.all(numpy.isnan(out[:, 1:3]))
            assert numpy.all(out[:, [0, 3]] == good)


# Reference values as in _FLAT_NFW_HERNQUIST_REFERENCE for nearly round
# lenses (axis ratios 0.985 and 1 - 1e-6), at radii from 1e-150 to 0.25:
# the axis ratio, x, y, then alpha_x, alpha_y, psi_xx, psi_xy, psi_yy for
# the NFW and for the Hernquist lens
# fmt: off
_ROUND_NFW_HERNQUIST_REFERENCE = numpy.array(
    [
        (0.985, 9.55336489125606e-151, 2.9552020666133954e-151, 6.55297662654367e-148, 2.057919941049397e-148, 684.1247406686367, -0.5681501961367905, 696.1935507872428, 6.543495453326655e-148, 2.0549424074810204e-148, 683.1322973436996, -0.5681501961367905, 695.1859941121799),
        (0.985, -4.161468365471424e-101, 9.092974268256817e-101, -1.9034734578670912e-98, 4.2224334646690796e-98, 457.0648013737308, 0.7530316066735904, 462.69170943609106, -1.8993434363658423e-98, 4.2132717777489216e-98, 456.0723580487938, 0.7530316066735904, 461.6841527610281),
        (0.985, -8.481000317104082e-51, -5.2983614090849296e-51, -1.941249448970917e-48, -1.2311909523063232e-48, 227.47231677469694, -0.9016308375065804, 231.800134058428, -1.9328325368174183e-48, -1.2258525529017037e-48, 226.4798734497599, -0.9016308375065804, 230.79257738336503),
        (0.985, 6.346928759426339e-21, -7.727644875559876e-21, 5.825088870363501e-19, -7.199698843975327e-19, 90.98567446633805, 0.9794240307390238, 91.95740099801696, 5.762099199552067e-19, -7.121838442206462e-19, 89.99323114140103, 0.9794240307390238, 90.949844322954),
        (0.985, 6.845466664428066e-13, 7.289690401258759e-13, 3.779799156851496e-11, 4.0858225769537864e-11, 54.29341203105959, -0.9974774600375464, 54.97090848762623, 3.7118617798795903e-11, 4.012374814724479e-11, 53.30096870612256, -0.9974774600375464, 53.96335181256326),
        (0.985, -8.11093014061656e-09, 5.849171928917617e-09, -2.9959703926567306e-07, 2.1929915688492544e-07, 35.63840054734837, 0.9510431423377219, 36.79602165016591, -2.9154740078858765e-07, 2.1340578466435355e-07, 34.64595722241135, 0.9510431423377194, 35.78846497510295),
        (0.985, -4.755369279959926e-06, -8.7969575997167e-06, -0.00011041911551856101, -0.00020730777865430767, 22.776236978636163, -0.8331483950724912, 22.00111096075679, -0.00010569968102706499, -0.00019844434531958595, 21.783793656100144, -0.8331483937204466, 20.993554289964173),
        (0.985, 0.0009336336440746379, -0.00035822928223682706, 0.013153796055727791, -0.005121168680707522, 12.362039290558716, 0.6726376086021617, 14.033750303002403, 0.012227226679515464, -0.004760235938591021, 11.369621365342285, 0.6726314830555664, 13.026205969993827),
        (0.985, 0.002349498185398231, 0.00972007501394976, 0.022336556123856904, 0.09374116832256911, 9.39899506660575, -0.45337598953175756, 7.739857998272169, 0.020006314674820825, 0.0839539812991928, 8.407252236335538, -0.4531183458168681, 6.734040648991554),
        (0.985, -0.04970888125919076, 0.005387682614972203, -0.31501802464073664, 0.034622548216515746, 4.395061858757734, 0.21370053473476872, 6.402725909116238, -0.26617014102436115, 0.0292477943896686, 3.4280640341972988, 0.21196768609030572, 5.405317099421891),
        (0.985, 0.002123880817364601, -0.09997744310730111, 0.010559732204076725, -0.503899377638856, 4.9710484130506085, 0.04089507989820338, 3.086014745297705, 0.008514530523427247, -0.40617219249471465, 4.0081131469202225, 0.03994763554542276, 2.153982247269104),
        (0.985, 0.2471761545466673, 0.037469302415738086, 0.8102362167632234, 0.1244324782473041, 1.5450183595409155, -0.2665772182016162, 3.279907660001778, 0.5910697255863023, 0.09071839928539162, 0.7910488624112816, -0.24608574332558605, 2.3832931830319533),
        (0.999999, 9.55336489125606e-151, 2.9552020666133954e-151, 6.602917782264027e-148, 2.0425238642925085e-148, 689.3361417980867, -0.5646427064048634, 690.9875023712513, 6.593364422149456e-148, 2.0395686607482932e-148, 688.336142298087, -0.5646427064048634, 689.987501871251),
        (0.999999, -4.161468365471424e-101, 9.092974268256817e-101, -1.9180335929248026e-98, 4.190984046052969e-98, 460.55672551175235, 0.7568022479680985, 459.24989710081627, -1.9138721266400667e-98, 4.181891067238222e-98, 459.5567260117526, 0.7568022479680985, 458.24989660081604),
        (0.999999, -8.481000317104082e-51, -5.2983614090849296e-51, -1.9560976704324105e-48, -1.2220401324797963e-48, 229.2061416028764, -0.8987082928744999, 230.08346459526584, -1.9476166743558087e-48, -1.2167417684215293e-48, 228.20614210287664, -0.8987082928744999, 229.08346409526558),
        (0.999999, 6.346928759426339e-21, -7.727644875559876e-21, 5.870252258104024e-19, -7.147278883703319e-19, 91.68398177925296, 0.9809361347535059, 91.2954119938485, 5.806783002244421e-19, -7.070002396309478e-19, 90.68398227925321, 0.9809361347535059, 90.29541149384825),
        (0.999999, 6.845466664428066e-13, 7.289690401258759e-13, 3.809386372595651e-11, 4.056593385965261e-11, 54.71110067695583, -0.9980266213821082, 54.58557038341264, 3.740931740178721e-11, 3.9836964455042027e-11, 53.71110117695608, -0.9980266213821082, 53.58556988341239),
        (0.999999, -8.11093014061656e-09, 5.849171928917617e-09, -3.019507601121105e-07, 2.1775106205900327e-07, 35.91189399616515, 0.9488446477137739, 36.54341633337003, -2.938398340269611e-07, 2.1190188720549824e-07, 34.9118944961654, 0.9488446477137714, 35.54341583336979),
        (0.999999, -4.755369279959926e-06, -8.7969575997167e-06, -0.00011133333596777714, -0.00020595573903169157, 22.95986239997115, -0.8366554080094726, 21.86442509351243, -0.00010657796907343697, -0.00019715877704817086, 21.959862902360463, -0.8366554066763352, 20.864424597646767),
        (0.999999, 0.0009336336440746379, -0.00035822928223682706, 0.013259285723941241, -0.0050875083825957885, 12.458482542473265, 0.6689035294764124, 13.945167387857028, 0.012325661674230399, -0.004729282423430385, 11.458508554928725, 0.6688974916323158, 12.94517898092372),
        (0.999999, 0.002349498185398231, 0.00972007501394976, 0.022548923626250352, 0.09328691473648269, 9.487003185817763, -0.45645694159258926, 7.708941834757955, 0.020200912341639184, 0.08357298144626064, 8.487697589467702, -0.45620232527626375, 6.71062706532107),
        (0.999999, -0.04970888125919076, 0.005387682614972203, -0.31761118383639214, 0.034424227388397864, 4.432050174366735, 0.2121497449605247, 6.3664373873906825, -0.26839022209803465, 0.029089422469170685, 3.4576336783116006, 0.21044073660820883, 5.376437170847216),
        (0.999999, 0.002123880817364601, -0.09997744310730111, 0.010678759758046464, -0.5026817188334127, 5.027070993343776, 0.04122686151410874, 3.087277334477078, 0.008616951603409967, -0.4056261259786126, 4.056317030128265, 0.040286371833346636, 2.1607741565918186),
        (0.999999, 0.2471761545466673, 0.037469302415738086, 0.8173355250705685, 0.12389956621579505, 1.5595172200494878, -0.26485362574765314, 3.2665462407562122, 0.5964435569363331, 0.09041463721781744, 0.799384808114059, -0.24461190217664486, 2.375951682176571),
    ]
)
# fmt: on


def test_elliptical_closed_forms_nearly_round():
    # For a nearly round lens the foci are next to the center, and the form
    # that is regular at the foci is then used down to the center: closed
    # forms, because the integral that is used for flatter lenses needs more
    # nodes than it has at small radii (wrong by 1e-10 at 1e-10 scale
    # lengths). Down to 1e-150, against 90 digits
    for q in (0.985, 1.0 - 1e-6):
        ref = _ROUND_NFW_HERNQUIST_REFERENCE
        ref = ref[ref[:, 0] == q]
        assert len(ref) == 12
        x, y = ref[:, 1], ref[:, 2]
        for T, col in (
            (potential.TriaxialNFWPotential, 3),
            (potential.TriaxialHernquistPotential, 8),
        ):
            pot = T(amp=1.0, a=1.0, b=q, c=q)
            with warnings.catch_warnings():
                warnings.simplefilter("error", galpyWarning)
                alpha = numpy.array(lensing.deflection(pot, x, y)) / q
                hess = numpy.array(lensing.hessian(pot, x, y)) / q
            ra, rh = ref[:, col : col + 2].T, ref[:, col + 2 : col + 5].T
            ea = numpy.sqrt(((alpha - ra) ** 2.0).sum(axis=0) / (ra**2.0).sum(axis=0))
            eh = numpy.sqrt(((hess - rh) ** 2.0).sum(axis=0) / (rh**2.0).sum(axis=0))
            assert numpy.all(ea < 1e-12) and numpy.all(eh < 1e-12), (
                f"Closed forms of a nearly round {T.__name__} are not accurate"
            )


def test_power_law_circular_projection():
    # A power law with a circular projection is computed with real
    # arithmetic; it is the limit of the general, complex expression, which
    # a lens that is elliptical by 1e-13 goes through (measured: they differ
    # by 5e-14 to 1e-13), over 24 decades of radius
    rng = numpy.random.default_rng(16)
    r = 10.0 ** rng.uniform(-12.0, 12.0, 500)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 500)
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    for alpha in (1.2, 2.0, 2.5, 2.9):
        general = potential.PowerTriaxialPotential(
            alpha=alpha, amp=1.3, b=1.0 + 1e-13, c=0.6
        )
        for pot in (
            potential.PowerSphericalPotential(alpha=alpha, amp=1.3),
            potential.PowerTriaxialPotential(alpha=alpha, amp=1.3, b=1.0, c=0.6),
        ):
            # (the spherical one has another normalization: compare shapes)
            for func in (lensing.deflection, lensing.hessian):
                out = numpy.array(func(pot, x, y))
                ref = numpy.array(func(general, x, y))
                ref *= out[0, 0] / ref[0, 0]
                diff = numpy.sqrt(((out - ref) ** 2.0).sum(axis=0))
                assert numpy.all(diff < 1e-11 * numpy.sqrt((ref**2.0).sum(axis=0))), (
                    f"{func.__name__} of a power law with a circular projection is not the limit of the elliptical one"
                )
    # The singular isothermal sphere, rho = amp / r^2: Sigma = pi amp / R,
    # M(<R) = 2 pi^2 amp R and a deflection 4 M(<R) / R = 8 pi^2 amp of
    # constant size along the radius
    size = 8.0 * numpy.pi**2.0 * 1.3
    ax, ay = lensing.deflection(
        potential.PowerSphericalPotential(alpha=2.0, amp=1.3), x, y
    )
    assert numpy.all(numpy.fabs(ax - size * x / r) < 1e-13 * size)
    assert numpy.all(numpy.fabs(ay - size * y / r) < 1e-13 * size)


def test_power_law_circular_projection_any_radius():
    # The circular power law is computed from r^(1-t), r^-t and the
    # direction, without squares of the coordinates: its exact scaling,
    # alpha(s x) = s^(1-t) alpha(x) and psi_ij(s x) = s^-t psi_ij(x), holds
    # to rounding for scalings by 1e-180 to 1e+144 (powers of two, which are
    # exact; measured: 4e-16, and 4e-14 for the powers of the steepest slope)
    rng = numpy.random.default_rng(18)
    r = rng.uniform(1.0, 2.0, 300)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 300)
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    for alpha in (1.2, 2.0, 2.9):
        t = alpha - 1.0
        pot = potential.PowerSphericalPotential(alpha=alpha, amp=1.3)
        a0 = numpy.array(lensing.deflection(pot, x, y))
        h0 = numpy.array(lensing.hessian(pot, x, y))
        for k in (-600, -400, 400, 480):
            s = 2.0**k
            a = numpy.array(lensing.deflection(pot, s * x, s * y))
            assert numpy.all(
                numpy.fabs(a - a0 * s ** (1.0 - t))
                <= 1e-12 * numpy.sqrt((a0**2.0).sum(axis=0)) * s ** (1.0 - t)
            ), "Deflection of a circular power law does not scale as r^(1-t)"
            # (where the Hessian itself does not overflow)
            if k * t > -1000.0:
                h = numpy.array(lensing.hessian(pot, s * x, s * y))
                assert numpy.all(
                    numpy.fabs(h - h0 * s ** (-t))
                    <= 1e-12 * numpy.sqrt((h0**2.0).sum(axis=0)) * s ** (-t)
                ), "Hessian of a circular power law does not scale as r^-t"


def test_series_only_where_used():
    # The power series of the closed forms are only summed where their
    # argument is not zero (the callers set it to zero where the series is
    # not used): the result is that of the plain Horner sum, to the bit,
    # for arrays of any shape, scalars, complex arguments and derivatives
    from galpy.lensing import ellipsoidal

    def horner(coeffs, e, deriv):
        if deriv:
            coeffs = coeffs[1:] * numpy.arange(1, len(coeffs))
        out = numpy.zeros_like(e) + coeffs[-1]
        for coeff in coeffs[-2::-1]:
            out = out * e + coeff
        return out

    rng = numpy.random.default_rng(17)
    e = rng.uniform(-0.2, 0.2, (7, 11))
    e[rng.uniform(size=e.shape) < 0.6] = 0.0
    for coeffs in (ellipsoidal._NFW_COEFFS, ellipsoidal._HERNQUIST_COEFFS):
        for deriv in (False, True):
            for arg in (e, e[0], e * (1.0 + 0.3j), numpy.zeros(5), 0.1, 0.0):
                out = ellipsoidal._series(coeffs, arg, deriv)
                ref = horner(coeffs, arg, deriv)
                assert numpy.shape(out) == numpy.shape(ref)
                assert numpy.all(out == ref), "Series differs from its Horner sum"


# Li2(z) at 20 digits, computed with mpmath at 50 digits: Re z, Im z, Re Li2,
# Im Li2; all regions of the reduction (inside and outside the unit circle,
# either side of Re z = 1/2, near 0, +-1 and the unit circle), |z| from
# 1e-258 to 1e236
_DILOG_REFERENCE = (
    (0.3, 0.1, 0.32215453071190913473, 0.11864721156660094848),
    (-0.7, 0.2, -0.60999206858506690362, 0.15134442208846015407),
    (0.5, 0.5, 0.45398526915029558331, 0.64376733288926874874),
    (0.5, -1.05, 0.1767072461907125271, -1.1734282488805405712),
    (0.6, 0.3, 0.6620641379273730889, 0.43895889722812001676),
    (0.99, 0.01, 1.5844181626351652688, 0.045211436422238448912),
    (1.0, 1e-08, 1.6449340511402641146, 1.9420680751806346866e-7),
    (0.999999, 0.0, 1.6449192513305103149, 0.0),
    (1.0000001, -2e-07, 1.644935291297387535, -3.4661194468957156195e-6),
    (-1.0, 1e-05, -0.82246703343377057726, 6.9314718055767379343e-6),
    (0.0, 1.0, -0.20561675835602830456, 0.91596559417721901505),
    (-0.0, -1.0, -0.20561675835602830456, -0.91596559417721901505),
    (
        0.955336489125606,
        0.29552020666133955,
        1.1961951688097574188,
        0.66156701022020093236,
    ),
    (
        -0.8011436155469337,
        -0.5984721441039565,
        -0.71955675013901510542,
        -0.43359820323553282067,
    ),
    (1.5, -0.3, 1.8220250930709658181, -1.4542740149413230726),
    (2.0, 2.0, 0.34497312626178264036, 2.7342872186403560923),
    (-3.0, 0.5, -1.948171791653847674, 0.23050460321078513629),
    (30.0, -40.0, -6.8573106572812168102, -8.6784788162656043538),
    (-1754.5, -3965.0, -36.046303698523017037, -9.6662512956788322796),
    (0.001, 0.002, 0.00099924877734192104915, 0.0020009997762762590474),
    (-5e-05, -0.002, -0.000050999307351133394709, -0.0019999491128789870532),
    (1e-10, -3e-11, 1.0000000000227500364e-10, -3.0000000001499999801e-11),
    (6e-17, -1e-16, 5.9999999999999999611e-17, -1.0000000000000000091e-16),
    (-2.6e-258, 1.5e-260, -2.6000000000000001814e-258, 1.5000000000000000324e-260),
    (1000000000000.0, 300000000000.0, -380.51147801029143548, 78.874973177543199425),
    (
        -44000000000000.0,
        220000000000000.0,
        -546.66334628619992617,
        45.38301067962872141,
    ),
    (-6.2e236, 4.8e235, -148643.67262892750718, 42.127910672016994969),
    (-0.5, 0.0, -0.44841420692364620244, 0.0),
    (-1.0, 0.0, -0.82246703342411321824, 0.0),
    (-20.0, 0.0, -6.0827514839094905872, 0.0),
    (-1e-07, 0.0, -9.9999997500000106586e-8, 0.0),
    (0.25, 0.0, 0.26765263908273260692, 0.0),
    (0.75, 0.0, 0.97846939293030610374, 0.0),
    (0.5, 0.0, 0.5822405264650125059, 0.0),
)


def test_dilog():
    # The complex dilogarithm of the closed forms: stored high-precision
    # values, special values, the branch cut, the functional equations over
    # many decades of |z|, and the shape of the output
    from galpy.lensing.ellipsoidal import _dilog

    ref = numpy.array(_DILOG_REFERENCE)
    z, li = ref[:, 0] + 1j * ref[:, 1], ref[:, 2] + 1j * ref[:, 3]
    assert numpy.all(numpy.abs(_dilog(z) - li) <= 4e-15 * numpy.abs(li)), (
        "Dilogarithm does not agree with its high-precision values"
    )
    # also one at a time, as scalars
    for zi, lii in zip(z, li):
        assert abs(_dilog(zi) - lii) <= 4e-15 * abs(lii)
    # special values
    assert _dilog(0.0) == 0.0
    assert abs(_dilog(1.0) - numpy.pi**2 / 6.0) <= 1e-15
    assert abs(_dilog(-1.0) + numpy.pi**2 / 12.0) <= 1e-15
    assert abs(_dilog(0.5) - numpy.pi**2 / 12.0 + numpy.log(2.0) ** 2 / 2.0) <= 1e-15
    # Li2(i) = -pi^2/48 + i G, with G Catalan's constant
    assert abs(_dilog(1j) - (-(numpy.pi**2) / 48.0 + 0.915965594177219015j)) <= 1e-15
    # on the cut the sign of the zero imaginary part decides the side:
    # Li2(x +- i0) = pi^2/6 - ln(x) ln(x-1) - Li2(1-x) +- i pi ln(x)
    for x in (1.5, 3.0, 1e5, 1e200):
        above, below = _dilog(complex(x, 0.0)), _dilog(complex(x, -0.0))
        assert above == _dilog(x), "Real input is not the limit from above"
        assert abs(above.imag - numpy.pi * numpy.log(x)) <= 1e-15 * above.imag
        assert below == numpy.conj(above)
    assert abs(_dilog(3.0).real - 2.3201804233130983964) <= 4e-15
    # real for real z <= 1, conjugate symmetry elsewhere
    x = numpy.concatenate((-numpy.logspace(-300, 300, 61), numpy.linspace(0, 1, 21)))
    assert numpy.all(_dilog(x).imag == 0.0)
    rng = numpy.random.default_rng(23)
    lnr = rng.uniform(-300.0, 300.0, 2000) * numpy.log(10.0)
    z = numpy.exp(lnr + 1j * rng.uniform(-numpy.pi, numpy.pi, 2000))
    assert numpy.all(_dilog(numpy.conj(z)) == numpy.conj(_dilog(z)))
    # inversion formula across the unit circle, 1e-300 to 1e300
    lhs = _dilog(z) + _dilog(1.0 / z)
    rhs = -(numpy.pi**2) / 6.0 - 0.5 * numpy.log(-z) ** 2
    assert numpy.all(numpy.abs(lhs - rhs) <= 1e-14 * numpy.abs(rhs))
    # small arguments: Li2(z) = z + z^2/4 + z^3/9 + ...
    small = z[numpy.abs(z) < 1e-6]
    assert len(small) > 100
    series = small * (1.0 + small / 4.0 + small**2 / 9.0)
    assert numpy.all(numpy.abs(_dilog(small) - series) <= 1e-15 * numpy.abs(small))
    # duplication formula Li2(z) + Li2(-z) = Li2(z^2) / 2 within |z| < 1e3
    z = z[(numpy.abs(z) > 1e-3) & (numpy.abs(z) < 1e3)]
    z = numpy.concatenate((z, rng.uniform(-2, 2, 500) + 1j * rng.uniform(-2, 2, 500)))
    lhs, rhs = _dilog(z) + _dilog(-z), 0.5 * _dilog(z * z)
    assert numpy.all(
        numpy.abs(lhs - rhs) <= 1e-14 * (numpy.abs(_dilog(z)) + numpy.abs(rhs))
    )
    # agreement with scipy's Spence function, Li2(z) = spence(1-z)
    from scipy import special

    assert numpy.all(
        numpy.abs(_dilog(z) - special.spence(1.0 - z)) <= 1e-13 * numpy.abs(_dilog(z))
    )
    # shapes: scalars in, scalars out; arrays keep their shape
    assert numpy.ndim(_dilog(0.3 + 0.1j)) == 0 and numpy.ndim(_dilog(0.3)) == 0
    assert _dilog(numpy.full((3, 4), 0.2 + 0.1j)).shape == (3, 4)
    assert _dilog([0.1, 0.2j]).shape == (2,)


# Reference values for the elliptical Jaffe lens in its own frame (major axis
# along x, scale semi-major axis 1, kappa_s = 1): convergence pi/m - 2 F(m) -
# 2 (1 - F[m]) / (m^2 - 1) with m^2 = x^2 + y^2 / q^2 and F the function of
# the NFW lens. Computed once with mpmath: the deflection by quadrature at 40
# digits of alpha_x - i alpha_y = 2 q int_0^m kappa(m') m' dm' / sqrt(z^2 -
# [1-q^2] m'^2) (Bourassa & Kantowski 1975; Bray 1984), the Hessian by central
# differences of that with a step of 1e-10 of the radius (mixed derivatives
# equal to 2e-20), the potential as the line integral of the deflection from
# the center at 22 digits; q, x, y, alpha_x, alpha_y, psi_xx, psi_xy, psi_yy,
# psi
# fmt: off
_JAFFE_LENS_REFERENCE = numpy.array(
    [
        [0.2, 9.5533648912560601964e-9, 2.9552020666133957511e-9, 1.5534088845029310622, 1.494715014247973184, 31185688.735608747211, -100814930.5847798663, 325907146.93297500568, 1.9257468437579208568e-8],
        [0.2, 0.00036235775447667357764, 0.00093203908596722634967, 0.46216942696264340899, 2.8128700193652117858, 1158.5796522246548837, -453.4932279552544409, 141.15784587259226384, 0.0028064516094454459814],
        [0.2, 0.22945265618534652788, 0.1932653061713073161, 0.61473142411338888923, 0.96839532601550966285, 0.94939934673584857629, -2.2836696575933733526, 0.014312764455074294671, 0.45493847407608585793],
        [0.2, 1.1052731928034620994, 0.46730201077038059, 0.40320740218752784094, 0.28440032147545340185, -0.10802136750335744062, -0.31882616815552225613, 0.21198765006317677362, 1.0463801048668311752],
        [0.2, 13.607883642767321633, 26.736220801843060199, 0.01160320186791745234, 0.023363772405234984014, 0.00051496148670083209976, -0.00067925688279301615592, -0.00051368282155012495337, 3.3931218509408876212],
        [0.2, 877582.56189037271612, 479425.53860420300027, 7.0206552968442782015e-7, 3.835407133140483775e-7, -4.322406180956544911e-13, -6.7317686457588812997e-13, 4.3224080695598595369e-13, 11.706551521722060951],
        [0.6, 9.5533648912560601964e-9, 2.9552020666133957511e-9, 4.0993412701196281074, 1.8118368498985129166, 51052195.139991289894, -165038042.8698089413, 533523036.40421027681, 4.4516849908969930581e-8],
        [0.6, 0.00036235775447667357764, 0.00093203908596722634967, 1.3779797559258836657, 4.8817064291169907282, 3400.1096007683285399, -1329.279284804894815, 485.86810778104323619, 0.0050651281916461124102],
        [0.6, 0.22945265618534652788, 0.1932653061713073161, 1.8558386664492296807, 2.0299496714718136018, 2.4106130998266512995, -6.1810514092653237849, 3.1885991896830580166, 1.0399745954717394634],
        [0.6, 1.1052731928034620994, 0.46730201077038059, 1.1855649100494788174, 0.60840644647187399863, -0.37320595405964932282, -0.76415536760420584031, 0.8635911190978066562, 2.668999675359991367],
        [0.6, 13.607883642767321633, 26.736220801843060199, 0.035013838625455028678, 0.069870277771229487567, 0.0015467597991363208582, -0.0020527136885801783333, -0.0015167988717457071559, 9.4917068566910067259],
        [0.6, 877582.56189037271612, 479425.53860420300027, 2.1061966288445722185e-6, 1.1506212746080248297e-6, -1.2967224521611573766e-12, -2.0195296653223710096e-12, 1.2967243312979511055e-12, 34.429217971226874862],
        [0.95, 9.5533648912560601964e-9, 2.9552020666133957511e-9, 5.7905770817743923368, 1.8539005533306230441, 54615326.707904619622, -176556731.84312949047, 570759841.77481622918, 6.0798150181697172733e-8],
        [0.95, 0.00036235775447667357764, 0.00093203908596722634967, 2.1568704468157616299, 5.7393357950892870356, 5189.7642673610960308, -2027.6330598371202787, 761.3920195707613654, 0.0061452330495576125126],
        [0.95, 0.22945265618534652788, 0.1932653061713073161, 2.8670230025296080701, 2.4821980339442452869, 2.9226970705574929646, -8.3123300570002828246, 5.6189175604200514597, 1.4016028851291237552],
        [0.95, 1.1052731928034620994, 0.46730201077038059, 1.8010804404306886955, 0.77634017288535404994, -0.61213271281461300447, -0.9704678505095184702, 1.2408705613689270556, 3.7970227090401335342],
        [0.95, 13.607883642767321633, 26.736220801843060199, 0.055914923673614076743, 0.110100220335348705, 0.0024446749879632802306, -0.0032801045425540135422, -0.0023471927980932394715, 14.283714073693068369],
        [0.95, 877582.56189037271612, 479425.53860420300027, 3.3348111552512696381e-6, 1.8218157823300133328e-6, -2.0531447504274387152e-12, -3.1975863233577044031e-12, 2.053147778529876302e-12, 53.761191374749916956],
        [0.9999, 9.5533648912560601964e-9, 2.9552020666133957511e-9, 6.0021378048332087245, 1.8568025884446653154, 54871882.824771672001, -177386114.12545530851, 573441010.98784921084, 6.2827843146447213038e-8],
        [0.9999, 0.00036235775447667357764, 0.00093203908596722634967, 2.2655268492778606645, 5.8276662226803513929, 5427.8324302987281855, -2120.4949544353679785, 798.00046830643369377, 0.0062667461050911344978],
        [0.9999, 0.22945265618534652788, 0.1932653061713073161, 3.0025229281112391741, 2.5291261085249699077, 2.9516193672808085456, -8.5362383427032029066, 5.8958837618931230489, 1.4464295417039879804],
        [0.9999, 1.1052731928034620994, 0.46730201077038059, 1.8834108569277596661, 0.79632325569668390784, -0.6441973784099411893, -0.99285755272773333513, 1.2842940817571590926, 3.9422329032530251767],
        [0.9999, 13.607883642767321633, 26.736220801843060199, 0.058933592966602896679, 0.1157908594270140564, 0.0025713568150577075786, -0.0034569875171194076446, -0.0024613320200120644682, 14.934171414211079214],
        [0.9999, 877582.56189037271612, 479425.53860420300027, 3.5099764578934232346e-6, 1.9175088785414687308e-6, -2.1609889858506470466e-12, -3.3655433866338812249e-12, 2.1609921272213203183e-12, 56.484007690301260156],
    ]
)
# fmt: on


def _jaffe_kappas(pot):
    # kappa_s of the frame of the reference table for a component seen down
    # its z axis
    from galpy.lensing import ellipsoidal

    return 4.0 * numpy.pi * pot._amp * ellipsoidal._projected_shape(pot)[3] * pot.a


def test_elliptical_jaffe_closed_form_reference():
    # Deflection, Hessian and lensing potential of the elliptical Jaffe lens
    # in closed form against arbitrary-precision quadrature, for axis ratios
    # from 0.2 to 0.9999 and radii from 1e-8 to 1e6 scale lengths
    from galpy.lensing import ellipsoidal

    for row in _JAFFE_LENS_REFERENCE:
        q, x, y = row[:3]
        pot = potential.TriaxialJaffePotential(amp=1.0, a=1.0, b=q, c=0.4)
        ks = _jaffe_kappas(pot)
        for out, ref, name in (
            (lensing.deflection(pot, x, y), row[3:5], "deflection"),
            (lensing.hessian(pot, x, y), row[5:8], "Hessian"),
            ([ellipsoidal._fast_potential(pot, x, y)], row[8:], "potential"),
        ):
            diff = numpy.sqrt(((numpy.array(out) / ks - ref) ** 2.0).sum())
            assert diff < 3e-14 * numpy.sqrt((ref**2.0).sum()), (
                f"Closed-form {name} of an elliptical Jaffe component does not agree with the reference at q = {q}, x = {x}, y = {y}"
            )


def test_elliptical_jaffe_closed_form():
    # Components with a Jaffe profile and an elliptical projection have the
    # deflection and the Hessian in closed form (see _elliptical_jaffe):
    # against the one-dimensional integral for any orientation
    from galpy.lensing import ellipsoidal

    T = potential.TriaxialJaffePotential
    rng = numpy.random.default_rng(41)
    # Twelve decades of radius, and 500 positions around the scale radius
    r = 10.0 ** rng.uniform(-6.0, 6.0, 1500)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 1500)
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    x[:500], y[:500] = rng.uniform(-3.0, 3.0, (2, 500))
    for pot in (
        T(amp=1.3, a=2.0, b=0.7, c=0.7),
        T(amp=0.8, a=1.5, b=1.0, c=0.6, zvec=[0.3, -0.5, 0.81], pa=0.7),
        T(amp=0.8, a=0.7, b=0.8, c=0.3, zvec=[-0.7, 0.1, 0.2], pa=-1.2),
        T(amp=0.8, a=1.0, b=1.0, c=0.1, zvec=[1.0, 0.0, 0.05], pa=0.2),
        T(amp=1.0, a=1.0, b=0.999, c=0.999),
    ):
        for hess, func in ((False, lensing.deflection), (True, lensing.hessian)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", galpyWarning)
                ref = numpy.array(
                    ellipsoidal._deflection_and_hessian(pot, x, y, 1024, 64, hess)[0]
                )
            # no quadrature, so nothing to warn about, whatever nu
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                out = numpy.array(func(pot, x, y, nu=2))
            diff = numpy.sqrt(((out - ref) ** 2.0).sum(axis=0))
            assert numpy.all(diff < 1e-12 * numpy.sqrt((ref**2.0).sum(axis=0))), (
                f"Closed-form {func.__name__} of an elliptical Jaffe component does not agree with the one-dimensional integral"
            )
    # Near the foci, next to and on the scale ellipse, on and next to the
    # axes: the closed form has no special places, but its ingredients do
    for q in (0.7, 0.1):
        pot = T(amp=1.3, a=2.0, b=q, c=q)
        foc = 2.0 * numpy.sqrt(1.0 - q**2.0)
        d = 2.0 * 10.0 ** rng.uniform(-12.0, -1.0, 200)
        phi = rng.uniform(0.0, 2.0 * numpy.pi, 200)
        sign = rng.choice([-1.0, 1.0], 200)
        m = 1.0 + 10.0 ** rng.uniform(-14.0, -0.5, 200) * sign
        m[:4], phi[:4] = 1.0, [0.0, numpy.pi / 2.0, numpy.pi, 1.0]
        r = 10.0 ** rng.uniform(-8.0, 6.0, 200)
        xf = sign * foc + d * numpy.cos(phi)
        yf = d * numpy.sin(phi)
        xf[:2], yf[:2] = [-foc, foc], 0.0
        for x, y in (
            (xf, yf),
            (2.0 * m * numpy.cos(phi), 2.0 * q * m * numpy.sin(phi)),
            (sign * r, numpy.zeros(200)),
            (numpy.zeros(200), sign * r),
            (r * numpy.cos(1e-9 * sign), r * numpy.sin(1e-9 * sign)),
            (r * numpy.sin(1e-9 * sign), r * numpy.cos(1e-9 * sign)),
        ):
            for hess, func in ((False, lensing.deflection), (True, lensing.hessian)):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", galpyWarning)
                    ref = numpy.array(
                        ellipsoidal._deflection_and_hessian(pot, x, y, 1024, 64, hess)[
                            0
                        ]
                    )
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    out = numpy.array(func(pot, x, y))
                diff = numpy.sqrt(((out - ref) ** 2.0).sum(axis=0))
                assert numpy.all(diff < 1e-12 * numpy.sqrt((ref**2.0).sum(axis=0)))
    # Symmetries, shapes and scalars
    pot = T(amp=1.3, a=2.0, b=0.7, c=0.5)
    x, y = rng.uniform(0.01, 5.0, (2, 3, 7))
    ax, ay = lensing.deflection(pot, x, y)
    for sx, sy in ((-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
        bx, by = lensing.deflection(pot, sx * x, sy * y)
        assert numpy.all(bx == sx * ax) and numpy.all(by == sy * ay)
    assert ax.shape == x.shape and lensing.hessian(pot, x, y)[1].shape == x.shape
    sx, sy = lensing.deflection(pot, x[1, 2], y[1, 2])
    assert numpy.ndim(sx) == 0
    assert numpy.allclose((sx, sy), (ax[1, 2], ay[1, 2]), rtol=1e-12, atol=0.0)
    # Not used for a circular projection or for another profile
    x, y = x.ravel(), y.ravel()
    assert ellipsoidal._elliptical_jaffe(T(a=2.0, b=1.0, c=0.6), x, y, False) is None
    assert (
        ellipsoidal._elliptical_jaffe(
            potential.TriaxialNFWPotential(a=2.0, b=0.7, c=0.6), x, y, False
        )
        is None
    )


def test_elliptical_jaffe_potential_closed_form():
    # The lensing potential of a Jaffe component with an elliptical
    # projection is x.alpha' with alpha' the deflection of the lens without
    # its NFW part: against the line integral of the deflection
    # from the center along the ray, int_0^inf x.alpha(x e^-u) e^-u du, for
    # any orientation and over fourteen decades of radius
    from galpy.lensing import ellipsoidal

    T = potential.TriaxialJaffePotential
    rng = numpy.random.default_rng(42)
    r = 10.0 ** rng.uniform(-8.0, 6.0, 60)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 60)
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    # composite Gauss-Legendre in u out to e^-60
    gx, gw = numpy.polynomial.legendre.leggauss(24)
    edges = numpy.linspace(0.0, 60.0, 61)
    u = (edges[:-1, None] + 0.5 * (gx + 1.0) * (edges[1] - edges[0])).ravel()
    w = numpy.tile(0.5 * gw * (edges[1] - edges[0]), 60) * numpy.exp(-u)
    t = numpy.exp(-u)
    for pot in (
        T(amp=1.3, a=2.0, b=0.7, c=0.7),
        T(amp=0.8, a=1.5, b=1.0, c=0.6, zvec=[0.3, -0.5, 0.81], pa=0.7),
        T(amp=0.8, a=1.0, b=1.0, c=0.1, zvec=[1.0, 0.0, 0.05], pa=0.2),
        T(amp=1.0, a=1.0, b=0.999, c=0.999),
    ):
        ax, ay = lensing.deflection(pot, x[:, None] * t, y[:, None] * t)
        ref = ((x[:, None] * ax + y[:, None] * ay) * w).sum(axis=1)
        out = ellipsoidal._fast_potential(pot, x, y)
        assert numpy.all(numpy.fabs(out / ref - 1.0) < 1e-12), (
            "Closed-form lensing potential of an elliptical Jaffe component does not agree with the line integral of its deflection"
        )
    # Zero at the center; no quadrature, so nothing to warn about
    assert ellipsoidal._fast_potential(pot, numpy.zeros(1), numpy.zeros(1))[0] == 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ellipsoidal._fast_potential(pot, x, y, nu=2)
    # A circular projection has its own closed form (_circular_jaffe)
    pot = T(amp=1.1, a=2.0, b=1.0, c=0.6)
    ax, ay = lensing.deflection(pot, x[:, None] * t, y[:, None] * t)
    ref = ((x[:, None] * ax + y[:, None] * ay) * w).sum(axis=1)
    assert numpy.all(
        numpy.fabs(ellipsoidal._fast_potential(pot, x, y) / ref - 1.0) < 1e-12
    ), (
        "Closed-form lensing potential of a circular Jaffe component does not agree with the line integral of its deflection"
    )


# Reference values of W of _isothermal_minus_pole, computed once with mpmath
# from the dilogarithms in its docstring with 50 digits and more: q, x1, x2,
# and the real and imaginary part of W
# fmt: off
_ISOTHERMAL_MINUS_POLE_REFERENCE = numpy.array(
    [
        [0.01, 0.0035434694283660545, 0.002511169394168865, 1.4784693542071923, -6.704250079011139],
        [0.01, 0.006003430670516333, 0.06452006085641229, 0.1287547908552452, -4.396659640281502],
        [0.01, 0.006602435147884161, 0.01995124521889302, 0.47607203321349373, -5.74283181499468],
        [0.01, 1.2712982373057546e-127, 4.4279501515696194e-132, 2.4516927799185617, -0.005470821704126692],
        [0.01, 0.8464666412001755, 0.00532459978298153, 1.3088686546123376, -0.3638949570688701],
        [0.01, 0.999949998545854, 5.3315849057985965e-12, 1.2279924362735293, -3.069819471437212e-10],
        [0.05, 52.335164619643535, 74.2875111165733, 0.029454468597548432, -0.052758432410392395],
        [0.05, 0.011765269853025303, 0.008280206289124658, 1.4483692853561676, -4.401713237550908],
        [0.05, 0.007274535969929624, 13.062716350564665, 0.00011391699317305645, -0.27335883658302745],
        [0.05, 0.5848911376127465, 54827526.78845224, 3.463092778960843e-15, -3.419347098735191e-07],
        [0.05, 55.983768605560805, 0.0, 0.08879715799972591, -4.228526672513902e-29],
        [0.05, 0.4167823896193905, 0.04545031707750835, 1.5261860968933634, -1.1971634709039858],
        [0.2, 0.05904718522503687, 0.08943695106676892, 0.7597625699120228, -2.5056571571953485],
        [0.2, 0.6537449087382925, 0.0019200500288277305, 1.290792330308687, -0.011535704866336692],
        [0.2, 3.657878941172196, 2.3313346388020086, 0.3825692581967137, -0.403298006567827],
        [0.2, 22.80043470539569, 29.509380930691528, 0.061279226924150935, -0.10050271820247082],
        [0.2, 0.0, 2.406320750072432e-12, 1.5390597961407762e-43, -3.6009432457140513],
        [0.2, 0.9365730417501776, 0.07009337285735058, 1.1244263037038587, -0.2414526332176667],
        [0.4, 0.04396087972683857, 3.5386083965605047e-10, 1.6993974607026696, -2.662112779275623e-08],
        [0.4, 19.43806982505677, 68.38537244820984, 0.01540445814270131, -0.06180146462989899],
        [0.4, 0.007722810936343376, 0.0020623898368255316, 1.6785574411842383, -0.8623843871285417],
        [0.4, 0.8544795666074219, 1.4632689193324877, 0.3155389509306263, -0.7559511065544242],
        [0.4, 12.973067132859518, 0.0, 0.22990052155831076, -3.279397855638871e-28],
        [0.4, 0.0, 408.23745002266156, 1.3647427427218e-31, -0.014990876326353531],
        [0.6, 0.00043931429153648414, 0.00427734635875948, 0.12713827908585662, -1.6970018944407494],
        [0.6, 22.232592073026403, 2.8466247701288823, 0.12928306750812082, -0.019384839905886898],
        [0.6, 40.6215577534051, 0.00011836728953422726, 0.08362535183370347, -2.8082036613719604e-07],
        [0.6, 7.564805405247556e-12, 3.930735817094423e-12, 1.2398893363637904, -0.913340450068423],
        [0.6, 0.07539680831550744, 0.0, 1.3161687295835611, -1.8670666564765526e-27],
        [0.6, 0.8000001902227726, 3.376464895544545e-08, 0.8507380457925869, -4.832272342836295e-08],
        [0.8, 4.443289941685615, 10.071986858876453, 0.059871641575215066, -0.14494107254703595],
        [0.8, 1.219089695117035e-10, 0.08953025610924027, 1.141928767063864e-09, -0.9612097144121381],
        [0.8, 152.3747473288674, 160.2403907538576, 0.01065664931658027, -0.011636827567465672],
        [0.8, 92850.66011091975, 389085.0944548875, 4.5681188576613596e-06, -1.9437198119123067e-05],
        [0.8, 0.0027511197284449556, 0.0, 1.0043329464996376, -1.1700612819462355e-30],
        [0.8, 0.6379754693388511, 0.6160453492551905, 0.39970173365079664, -0.4333530519411923],
        [0.9, 0.09449572375394374, 1.4494376402188358e-06, 0.6316026729208628, -1.0368467809018822e-05],
        [0.9, 0.01706541546631778, 0.008177934769915303, 0.614463600260273, -0.31575872927260856],
        [0.9, 0.026137748862897405, 0.05195988909249841, 0.2857908482950942, -0.6075942372006068],
        [0.9, 1.303681969192596, 4.930049951813497, 0.0448275097859181, -0.17617220059627114],
        [0.9, 8.596639144566147e-07, 0.0, 0.7084682719698796, -7.6076806963054e-37],
        [0.9, 0.7896036703515724, 0.552255462129174, 0.32168988020446393, -0.23772983315268575],
        [0.95, 0.1936746339034942, 0.24764697698087532, 0.23052335441465602, -0.303828230663254],
        [0.95, 2.5829766753043897, 25.945255265383587, 0.00424208633591644, -0.04317553618590644],
        [0.95, 0.18338813090429296, 0.00010853716356955942, 0.4136228988561051, -0.0002527133411787493],
        [0.95, 9.718555787216717e+19, 4.362807082562156e+19, 1.2417804066540956e-19, -5.580802477621389e-20],
        [0.95, 0.0, 94.62893710165724, 1.5974513755183558e-32, -0.016136941992155686],
        [0.95, 0.8299576133678315, 0.5299356151813656, 0.2339244630464085, -0.15341369421743586],
        [0.99, 0.012326616901483966, 0.13351205400077307, 0.017569510273513386, -0.19149747625566677],
        [0.99, 100.86108229610709, 115.32708882610564, 0.0032387085097170688, -0.0037101124007569574],
        [0.99, 4.051038265205478, 6.386375482424531, 0.024250544747417755, -0.03836409623919343],
        [0.99, 0.07877805059589904, 0.013183331574084948, 0.19846483890436195, -0.033426836390203225],
        [0.99, 0.6131339697080128, 0.0, 0.14469486890240826, -1.4550556173067302e-29],
        [0.99, 0.7865374771727104, 0.6113671212505881, 0.09799177899669807, -0.07656718427973773],
        [0.999, 0.7074709884312447, 3.4425514375672166, 0.004516850195378482, -0.021988051471806023],
        [0.999, 0.1968423627192461, 0.0004558132494374046, 0.05775573021345392, -0.00013382273992917923],
        [0.999, 0.872777587345886, 3.562601345966168, 0.005217755909793681, -0.021307133608997664],
        [0.999, 0.289045921829645, 0.0991930188776053, 0.05081436610473218, -0.017448541879486267],
        [0.999, 0.04471017527695739, 2.0695268248515945e-09, 0.06595165015316821, -3.054726011884765e-09],
        [0.999, 0.04471017790961797, 3.8526409381023564e-10, 0.06595164995853656, -5.686692058798954e-10],
        [0.999999, 3.4286314714820483, 6.325609043207787, 0.0002232404642223748, -0.0004118647361740957],
        [0.999999, 13.188111777276138, 0.8035084354263253, 0.0003147040089386143, -1.917388990788418e-05],
        [0.999999, 3.074183249100964, 8.501941024078167e-08, 0.0007616490184180421, -2.1064124223311176e-11],
        [0.999999, 204449.69310436616, 295393993970.2129, 8.8533765543411e-20, -1.2791578792223192e-13],
        [0.999999, 0.9105184509690379, 0.4134677475294478, 0.001130120691406544, -0.0005131897098537111],
        [0.999999, 0.0014142149611311966, 2.7438953681884548e-08, 0.002213687312947697, -4.295054552931098e-08],
        [0.9999999999, 20.99098132548753, 11.266531240478894, 1.8358443001827777e-06, -9.853563699809092e-07],
        [0.9999999999, 0.8706947822084897, 3.877005403566878e-07, 1.3008539481311593e-05, -5.792406121500892e-12],
        [0.9999999999, 0.1172310264569173, 5.897809702239671e-05, 1.9440998816702785e-05, -9.780628466282082e-09],
        [0.9999999999, 0.22279070354625657, 0.06608198338501885, 1.707714540899347e-05, -5.0652546146963385e-06],
        [0.9999999999, 1.5295700367491444e-05, 1.1010674417531703e-06, 2.215575388151213e-05, -1.594891287221037e-06],
        [0.9999999999, 0.7335247202954416, 0.6797388624902737, 9.103751456479603e-06, -8.43621692429256e-06],
        [0.9999999999999, 0.010248004670175634, 0.0013534259759733274, 6.833290836080609e-07, -9.02454049991578e-08],
        [0.9999999999999, 1.2028934834634457, 0.11964984189748, 3.6456375848971803e-07, -3.626255912473201e-08],
        [0.9999999999999, 0.4911943795121372, 0.1760016359041122, 4.4958245799150855e-07, -1.6109151769792714e-07],
        [0.9999999999999, 4.357800416433704, 3.311088426494483, 1.392635629276841e-07, -1.058134672031677e-07],
        [0.9999999999999, 1873.5534668231658, 0.0, 1.87236754941957e-09, -1.872367549419594e-58],
        [0.9999999999999, 0.0, 1.6074551064405731e-12, 7.025906812216906e-69, -7.025906812217375e-07],
    ]
)
# fmt: on


# More reference values of W, from the deflection alpha_x - i alpha_y = (4 q / S)
# B, S = sqrt(1-q^2), of the lens with density 1 / [m (m+1)] (convergence
# 2 arccosh(1/m) / sqrt(1-m^2), m^2 = x^2 + y^2 / q^2), computed once with
# mpmath from the closed form in polylogarithms with the number of digits
# raised with the cancellation (60 + 2 |log10 r| + 2 |log10 [1-q^2]|).
# Converted, with mpmath and all 20 digits, with
#   W = -(i pi / 2) ln([zeta + i S m] / z) - S (alpha_x - i alpha_y) / (4 q) ,
# z = x + i y, zeta = q x + i y / q: the isothermal lens minus this one; q, x,
# y, real and imaginary part of W
# fmt: off
_GENERATOR_REFERENCE = numpy.array(
    [
        [0.05, 10.637555722298126, 11.924597689960041, 0.12579144542804718, -0.2025291196444767],
        [0.05, 0.03613556915052271, 0.057815576500544814, 0.7732323491783618, -3.7883469976195787],
        [0.05, 0.03530732716595447, 0.0020124513549231626, 2.202870903085096, -1.381813832389157],
        [0.05, 0.029745528700559527, 0.004103583897302892, 2.1131829726353772, -2.4276453684912407],
        [0.5, 0.21062000235127953, 0.1586673148138786, 0.9137021759891493, -1.030661137298686],
        [0.5, 0.12165822721325363, 0.12576646767353758, 0.825455705237918, -1.27545441770082],
        [0.5, 0.03819037289588875, 0.012697660974610177, 1.4206052618846454, -0.7599278278400875],
        [0.5, 0.03803647120006927, 0.06143280286047911, 0.6665267288268603, -1.6181118105091117],
        [0.9, 7.513464261476493, 9.98189192451076, 0.060473763345084794, -0.08294844380065386],
        [0.9, 1.0769732573744972, 0.2642612541282925, 0.36664599190066965, -0.09502275740327258],
        [0.9, 0.054987407200611495, 0.001479648278077715, 0.6566885832838706, -0.018933056987139693],
        [0.9, 0.09891569325011929, 0.06552775315784119, 0.5091838706120688, -0.36052467659509685],
        [0.9, 0.18765489889949855, 0.10387015735257056, 0.4970311995372944, -0.2934819110171453],
        [0.9, 0.07706503363688795, 0.18565314439664085, 0.214881923963388, -0.5515673093900355],
        [0.999, 0.0018436557792958059, 0.010264562657434254, 0.012178473295572876, -0.06784856105529598],
        [0.999, 0.012425278573477597, 0.007885302884943712, 0.05780775896509019, -0.03671003710260095],
        [0.999, 4.899026640124887, 1.7950944766749135, 0.016886279041217162, -0.006189790946957894],
        [0.999, 0.05126512366313424, 5.684889214143741, 0.00015411397445640824, -0.017096346176891698],
        [0.999, 0.025811117558518698, 0.02544209499645682, 0.047420732803183055, -0.04677322997501182],
        [0.999, 0.0231891325232621, 0.01986635004400947, 0.050916055648308825, -0.04364879009069595],
        [0.999, 19.537466541691916, 20.58147272305172, 0.00399141620620102, -0.004205788567243596],
        [0.999, 28.21822977896248, 48.99423915128782, 0.0017189219008944356, -0.0029851663060769446],
        [0.999999999, 2.2880452191003915e-18, 3.017814114559795e-18, 4.244135773882179e-05, -5.597797082045563e-05],
        [0.999999999, 1.1843115884914333e-08, 2.9393280458719244e-09, 6.817966473453564e-05, -1.6921425306767302e-05],
        [0.999999999, 0.14461708982738594, 0.17562063256700464, 3.592645711019554e-05, -4.362850293107145e-05],
        [0.999999999, 0.5730529630093506, 5.559136195384184, 1.7711125863161809e-06, -1.7181406822601957e-05],
        [0.999999999, 8.459978937782804e-05, 3.0349533016439844e-05, 6.610217424762106e-05, -2.3713653850415768e-05],
        [0.999999999, 4.992860332829518e-06, 5.350431200624403e-05, 6.5257563207380065e-06, -6.993107742238093e-05],
        [0.999999999, 67.66983571787385, 28.29430541009688, 2.594784407845463e-06, -1.0849386842110799e-06],
        [0.999999999, 11.746343542191589, 17.3199541392635, 4.059816221029965e-06, -5.986188853486986e-06],
    ]
)
# fmt: on


# As _ISOTHERMAL_MINUS_POLE_REFERENCE (mpmath, 60 and 100 digits), in the two
# regions where the function needs care: close to the minor axis just outside
# the scale ellipse for axis ratios of 0.25 to 0.35, where the argument of its
# series is largest (1.92), and within 3e-9 and 3e-10 focal lengths of a focus
# of nearly round lenses (1 - q = 1e-9, 1e-11, 1e-13), where a logarithm of a
# small number is needed
# fmt: off
_ISOTHERMAL_MINUS_POLE_REGIONS_REFERENCE = numpy.array(
    [
        [0.25, 0.0707372016677029, 0.2493737466510136, 0.3105553930020426, -1.9892274241738028],
        [0.25, 0.001496326236519009, 0.2499997201258176, 0.0067712850499746305, -2.0398460821044804],
        [0.25, 0.07215194570105697, 0.2543612215840339, 0.3093330350927315, -1.9778662953840322],
        [0.25, 0.0015262527612493893, 0.2549997145283339, 0.006745138169706274, -2.0283670967427407],
        [0.25, 0.07448627335609116, 0.2625905552235173, 0.3073505564750943, -1.9595198351778624],
        [0.25, 0.0015756315270545164, 0.2632497052924859, 0.006702726159563669, -2.0098282384571733],
        [0.25, 0.0778109218344732, 0.274311121316115, 0.3045979345779494, -1.9342084225155052],
        [0.25, 0.00164595886017091, 0.27499969213839937, 0.006643826279536728, -1.9842471136401978],
        [0.3, 0.0707372016677029, 0.29924849598121633, 0.2490777999439867, -1.7877396559123968],
        [0.3, 0.001496326236519009, 0.2999996641509811, 0.005380763742345503, -1.8218472193687352],
        [0.3, 0.07215194570105697, 0.30523346590084066, 0.2480110741075686, -1.7772328326001974],
        [0.3, 0.0015262527612493893, 0.3059996574340007, 0.005358013357779567, -1.8112495638870008],
        [0.3, 0.07448627335609116, 0.31510866626822076, 0.24628247516153756, -1.7602710089230769],
        [0.3, 0.0015756315270545164, 0.31589964635098305, 0.0053211433181775784, -1.7941396447737998],
        [0.3, 0.0778109218344732, 0.329173345579338, 0.24388536884037537, -1.7368802451632632],
        [0.3, 0.00164595886017091, 0.3299996305660792, 0.0052700067958916155, -1.7705416576797526],
        [0.35, 0.0707372016677029, 0.34912324531141903, 0.20479183479089524, -1.616061068628036],
        [0.35, 0.001496326236519009, 0.3499996081761446, 0.00439853929920181, -1.6401846995507467],
        [0.35, 0.07215194570105697, 0.3561057102176474, 0.20385137137000897, -1.606332604204001],
        [0.35, 0.0015262527612493893, 0.3569996003396675, 0.004378521165517728, -1.6303842528190833],
        [0.35, 0.07448627335609116, 0.3676267773129242, 0.20232849891385057, -1.5906313998390609],
        [0.35, 0.0015756315270545164, 0.36854958740948024, 0.004346103761554633, -1.6145658217655832],
        [0.35, 0.0778109218344732, 0.384035569842561, 0.2002189774756656, -1.5689873655649884],
        [0.35, 0.00164595886017091, 0.3849995689937591, 0.004301193283209323, -1.5927580358825986],
        [0.999999999, 4.472135904057631e-05, 0.0, 7.023693811664274e-05, -6.9762328723535544e-105],
        [0.999999999, 4.4721358942300966e-05, 1.2927489431176079e-13, 7.023693811666517e-05, -2.0303212989527282e-13],
        [0.999999999, 4.472135877224816e-05, 1.6430360711477316e-29, 7.023693811670398e-05, -2.5804632528575384e-29],
        [0.999999999, 4.472135891982864e-05, 0.0, 7.023693811667031e-05, 1.395252196250617e-104],
        [0.999999999, 4.4721358910001106e-05, 1.2927489431176077e-14, 7.023693811667254e-05, -2.0303213004193343e-14],
        [0.999999999, 4.472135889299583e-05, 1.6430360711477314e-30, 7.023693811667643e-05, -2.5804632458892748e-30],
        [0.99999999999, 4.472136153417897e-06, 0.0, 7.024679913737304e-06, 8.720301797057853e-105],
        [0.99999999999, 4.472136143590363e-06, 1.2927490151995454e-14, 7.0246799137375795e-06, -2.0306063476292584e-14],
        [0.99999999999, 4.472136126585081e-06, 1.643036162761207e-30, 7.024679913738055e-06, -2.580825539177886e-30],
        [0.99999999999, 4.47213614134313e-06, 0.0, 7.024679913737642e-06, 1.7440603951885e-105],
        [0.99999999999, 4.472136140360376e-06, 1.2927490151995455e-15, 7.024679913737669e-06, -2.0306063490958837e-15],
        [0.99999999999, 4.472136138659848e-06, 1.643036162761207e-31, 7.0246799137377176e-06, -2.580825532209533e-31],
        [0.9999999999999, 4.472831208952741e-07, 0.0, 7.02589099418072e-07, 1.569654315447552e-104],
        [0.9999999999999, 4.4728311991236783e-07, 1.292949933133918e-15, 7.025890994180752e-07, -2.0309564315578414e-15],
        [0.9999999999999, 4.4728311821157533e-07, 1.6432915220212335e-31, 7.025890994180809e-07, -2.5812704828985067e-31],
        [0.9999999999999, 4.4728311968760965e-07, 0.0, 7.02589099418076e-07, 3.488120701204151e-105],
        [0.9999999999999, 4.47283119589319e-07, 1.2929499331339178e-16, 7.025890994180763e-07, -2.030956433024696e-16],
        [0.9999999999999, 4.4728311941923976e-07, 1.6432915220212336e-32, 7.025890994180768e-07, -2.5812704759290615e-32],
        # (four positions of the v2 tests, from its own reference)
        [0.3, 0.00296744635101087, 0.3108031166323653, 0.010221679898703012, -1.8028472036385264],
        [0.35, 0.005970183168169581, 0.3604939440848278, 0.016920997860177783, -1.6253917283871495],
        [0.999999999, 4.472135967297954e-05, 0.0, 7.023693811649839e-05, 1.9897721489686052e-74],
        [0.9999999999999, 4.472831208952741e-07, 1e-16, 7.02589099418072e-07, -1.5707927855892008e-16],
    ]
)
# fmt: on


def test_isothermal_minus_pole():
    # The building block of the elliptical Jaffe lens on its own, for axis
    # ratios from 0.01 to 1 - 1e-13, without the cancellation of its terms
    # for nearly round lenses and at large radii
    from galpy.lensing import ellipsoidal

    for reference in (
        _ISOTHERMAL_MINUS_POLE_REFERENCE,
        _GENERATOR_REFERENCE,
        _ISOTHERMAL_MINUS_POLE_REGIONS_REFERENCE,
    ):
        for q in numpy.unique(reference[:, 0]):
            rows = reference[reference[:, 0] == q]
            out = ellipsoidal._isothermal_minus_pole(rows[:, 1], rows[:, 2], float(q))
            ref = rows[:, 3] + 1j * rows[:, 4]
            assert numpy.all(numpy.abs(out - ref) < 3e-15 * numpy.abs(ref)), (
                f"Deflection of the isothermal minus the 1 / [m (m+1)] lens does not agree with the reference at q = {q}"
            )


def test_elliptical_closed_forms_nan_outside_range():
    # The closed forms of the elliptical NFW, Hernquist and Jaffe lenses are
    # returned from 1e-150 to 1e30 scale radii and are nan outside (they
    # under- or overflow there, in places without a sign of it)
    from galpy.lensing import ellipsoidal

    a = 1.7
    scale = numpy.array([1e-250, 1e-151, 1e-149, 1.0, 1e29, 1e31, 1e200])
    inside = numpy.array([False, False, True, True, True, False, False])
    x, y = 0.6 * a * scale, 0.8 * a * scale
    for T in (
        potential.TriaxialNFWPotential,
        potential.TriaxialHernquistPotential,
        potential.TriaxialJaffePotential,
    ):
        pot = T(amp=1.3, a=a, b=0.7, c=0.5)
        ep = ellipsoidal._as_ellipsoidal(pot)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            outs = (
                list(lensing.deflection(pot, x, y))
                + list(lensing.hessian(pot, x, y))
                + [ellipsoidal._fast_potential(ep, x, y)]
            )
        for out in outs:
            assert numpy.all(numpy.isfinite(out[inside])), (
                f"Closed form of an elliptical {T.__name__} is not finite inside its range"
            )
            assert numpy.all(numpy.isnan(out[~inside])), (
                f"Closed form of an elliptical {T.__name__} is not nan outside its range"
            )
        # values inside are those of the closed form itself, scalars stay
        # scalars, and the center is not treated as outside the range
        direct = [
            f(ep, x[inside], y[inside], hess)
            for f, hess in (
                (ellipsoidal._elliptical_nfw, False),
                (ellipsoidal._elliptical_hernquist, False),
                (ellipsoidal._elliptical_jaffe, False),
            )
        ]
        direct = [d for d in direct if d is not None][0]
        assert numpy.all(outs[0][inside] == direct[0])
        assert numpy.all(numpy.isnan(lensing.deflection(pot, x[0], y[0])))
        assert numpy.ndim(lensing.deflection(pot, x[0], y[0])[0]) == 0
        assert ellipsoidal._within_range(ep, numpy.zeros(2), numpy.zeros(2))[2] is None
        # the limits themselves are inside, also when the radius rounds to
        # one unit in the last place beyond them (as it does on some
        # platforms for positions at 1e-150)
        edge = pot.a * numpy.array(
            [
                numpy.nextafter(1e-150, 0.0),
                1e-150,
                numpy.nextafter(1e30, numpy.inf),
                1e30,
            ]
        )
        assert ellipsoidal._within_range(ep, edge, numpy.zeros(4))[2] is None
        assert numpy.all(
            ellipsoidal._within_range(
                ep, pot.a * numpy.array([0.99e-150, 1.01e30]), numpy.zeros(2)
            )[2]
        )


# Reference values of the Legendre chi function chi2(u) = [Li2(u) - Li2(-u)]
# / 2 at complex u (real part, imaginary part, then those of chi2), computed
# once with mpmath at 40 digits: inside and outside the unit circle, and
# near u = +-1
# fmt: off
_CHI2_REFERENCE = numpy.array(
    [
        [0.3, 0.1, 0.30199073101107621844, 0.10302038426263762983],
        [0.6, 0.6, 0.54498121837241650766, 0.63335266933483648645],
        [-0.2, -0.9, -0.16279622702436740267, -0.84183253908833422408],
        [0.95, 0.0, 1.1140995779290523959, 5.6051938572992682837e-45],
        [-0.9, 0.01, -1.0257378281010478482, 0.016350277577509477017],
        [3.0, 4.0, 0.89164189623327247753, 2.6883993461737153434],
        [0.3, -2.0, 0.16563677613848861929, -1.5839513699256311526],
        [-40.0, 0.001, -2.4423600938779487578, 5.7944789221324651811],
        [1.02, 0.05, 1.2338784733377103645, 0.13401797057589759681],
        [1000.0, -1000.0, 1.2332005501639476101, -11.395573141226875524],
    ]
)
# fmt: on


def test_chi_series():
    # The one series of _isothermal_minus_pole, f(X) = X sum_k c_k X^(2k),
    # and the three ways in its docstring to write the Legendre chi function
    # with it, against stored values of that function
    from galpy.lensing import ellipsoidal

    def f(X):
        return X * numpy.polyval(ellipsoidal._CHI_COEFFS[::-1], X * X)

    u = _CHI2_REFERENCE[:, 0] + 1j * _CHI2_REFERENCE[:, 1]
    ref = _CHI2_REFERENCE[:, 2] + 1j * _CHI2_REFERENCE[:, 3]
    # chi(-u) = -chi(u) and chi(u*) = chi(u)*: to the first quadrant
    sign = numpy.where(u.real < 0.0, -1.0, 1.0)
    u, ref = sign * u, sign * ref
    lower = u.imag < 0.0
    u = numpy.where(lower, numpy.conj(u), u)
    ref = numpy.where(lower, numpy.conj(ref), ref)
    X, lnu = numpy.log((1.0 + u) / (1.0 - u)), numpy.log(u)
    args = numpy.array([X, lnu, X - 1j * numpy.pi])
    out = numpy.array(
        [
            f(X),
            numpy.pi**2.0 / 8.0 + X * lnu / 2.0 + f(lnu),
            numpy.pi**2.0 / 4.0 + 0.5j * numpy.pi * lnu - f(X - 1j * numpy.pi),
        ]
    )
    # the smallest argument, each of them for some u, within the range of the
    # series
    best = numpy.argmin(numpy.abs(args), axis=0)
    assert set(best) == {0, 1, 2}
    index = (best, numpy.arange(len(u)))
    assert numpy.all(numpy.abs(args[index]) < 1.8)
    assert numpy.all(numpy.abs(out[index] - ref) < 1e-15 * numpy.abs(ref)), (
        "Series for the Legendre chi function does not agree with its reference values"
    )


def test_elliptical_jaffe_round_and_rotated():
    # A round TriaxialJaffePotential (b = c = 1) that is rotated has a
    # projected shape matrix that is a multiple of the identity only up to
    # rounding; the closed form of the elliptical lens divides by
    # sqrt(1-q^2) = 0 for it and returned nan. It has to give the lens of
    # the spherical JaffePotential
    from galpy.potential import JaffePotential, TriaxialJaffePotential

    rng = numpy.random.default_rng(4)
    x, y = rng.uniform(-3.0, 3.0, (2, 30))
    sph = JaffePotential(amp=1.3, a=1.5)
    refs = [
        lensing.deflection(sph, x, y),
        lensing.hessian(sph, x, y),
        [lensing.lensing_potential(sph, x, y)],
    ]
    for zvec, pa in [
        ([0.1, 0.2, 0.9], 0.3),
        ([1.0, 0.0, 0.0], 1.1),
        ([-0.4, 0.5, 0.2], 2.5),
    ]:
        pot = TriaxialJaffePotential(amp=1.3, a=1.5, b=1.0, c=1.0, zvec=zvec, pa=pa)
        outs = [
            lensing.deflection(pot, x, y),
            lensing.hessian(pot, x, y),
            [lensing.lensing_potential(pot, x, y)],
        ]
        for out, ref in zip(outs, refs):
            scale = numpy.sqrt(sum(r**2.0 for r in ref))
            for o, r in zip(out, ref):
                assert numpy.all(numpy.abs(o - r) < 1e-12 * scale), (
                    "Lens of a rotated, round TriaxialJaffePotential does not agree with that of the JaffePotential"
                )
    # the reported case
    ax, ay = lensing.deflection(
        TriaxialJaffePotential(a=1.5, b=1.0, c=1.0, zvec=[0.1, 0.2, 0.9], pa=0.3),
        0.4,
        0.7,
    )
    assert numpy.isfinite(ax) and numpy.isfinite(ay), (
        "Deflection of a rotated, round TriaxialJaffePotential is not finite"
    )


# Functions of the circular Jaffe lens at x = R / a, computed once with
# mpmath at 500 digits (the far field cancels to 1/x): g(x) = pi - 2 x F(x),
# with which the projected mass within x is M x g / 2, and its integral from
# zero P(x) = pi x - 2 [(x^2-1) F(x) + ln(2/x)], with F(x) = arccos(1/x) /
# sqrt(x^2-1) and its continuation below x = 1
# fmt: off
_JAFFE_CIRCULAR_REFERENCE = numpy.array(
    [
        [1e-120, 3.1415926535897932385, 3.1415926535897931713e-120],
        [1e-30, 3.1415926535897932385, 3.1415926535897935003e-30],
        [1e-8, 3.1415922713132347482, 3.1415924574515140591e-8],
        [1e-3, 3.1263908415698013507, 0.0031334917492925247083],
        [0.2, 2.205711343486223097, 0.51537863322700383448],
        [0.7, 1.3858888026197450701, 1.3786262713651063836],
        [0.97, 1.1619594704966785189, 1.7207468619348567316],
        [0.999, 1.1422597205042377892, 1.7541563663495842222],
        [1.001, 1.1409263866756662221, 1.7564395519234304142],
        [1.04, 1.1155505351278289396, 1.8004370433176567074],
        [1.6, 0.84685425569101138317, 2.3428912051639374677],
        [5, 0.34623821285518543287, 4.1228434161711588558],
        [300, 0.0066492626118562833596, 12.026499183052656298],
        [1e6, 1.9999984292050065373e-6, 28.244728325604317718],
        [1e20, 2.0e-20, 92.717109358641936742],
        [1e120, 2.00000000000000004e-120, 553.23412795745107351],
    ]
)
# fmt: on


def test_circular_jaffe_closed_form():
    # Deflection, Hessian, and lensing potential of the spherical Jaffe lens
    # in closed form, against stored values from 1e-120 to 1e120 scale radii
    # and around the scale radius
    from galpy.lensing import ellipsoidal
    from galpy.potential import JaffePotential, TriaxialJaffePotential

    x, g, P = _JAFFE_CIRCULAR_REFERENCE.T
    assert numpy.all(
        numpy.fabs(ellipsoidal._circular_jaffe_functions(x, False) - g) < 3e-15 * g
    ), "Mass function of the circular Jaffe lens does not agree with its reference"
    assert numpy.all(
        numpy.fabs(ellipsoidal._circular_jaffe_functions(x, True) - P) < 3e-15 * P
    ), "Potential function of the circular Jaffe lens does not agree with its reference"
    # the lens: alpha = 2 M g / a along the radius (M = amp), tangential
    # eigenvalue of the Hessian alpha / R, lensing potential 2 M P up to a
    # constant
    amp, a = 1.3, 1.5
    pot = JaffePotential(amp=amp, a=a)
    R = a * x
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ax, ay = lensing.deflection(pot, 0.6 * R, 0.8 * R)
        hxx, hxy, hyy = lensing.hessian(pot, 0.6 * R, 0.8 * R)
        psi = lensing.lensing_potential(pot, 0.6 * R, 0.8 * R)
    alpha = 2.0 * amp * g / a
    assert numpy.all(numpy.fabs(ax - 0.6 * alpha) < 3e-15 * alpha)
    assert numpy.all(numpy.fabs(ay - 0.8 * alpha) < 3e-15 * alpha)
    tangential = 0.64 * hxx - 0.96 * hxy + 0.36 * hyy
    assert numpy.all(numpy.fabs(tangential - alpha / R) < 1e-14 * alpha / R), (
        "Hessian of the circular Jaffe lens does not have alpha / R as its tangential eigenvalue"
    )
    dpsi = (psi[1:] - psi[:-1]) / (2.0 * amp)
    dP = P[1:] - P[:-1]
    assert numpy.all(
        numpy.fabs(dpsi - dP) < 1e-14 * numpy.maximum(numpy.fabs(psi[1:]) / amp, dP)
    ), "Lensing potential of the circular Jaffe lens does not agree with its reference"
    # and the closed form of the elliptical lens goes to it for a nearly
    # round lens (differences of the order of 1-q^2 = 1e-9), far out as well
    nearly = TriaxialJaffePotential(amp=amp, a=a, b=numpy.sqrt(1.0 - 1e-9), c=1.0)
    keep = (x > 1e-9) & (x < 1e9)
    ex, ey = lensing.deflection(nearly, 0.6 * R[keep], 0.8 * R[keep])
    assert numpy.all(numpy.fabs(ex - ax[keep]) < 1e-8 * alpha[keep])
    assert numpy.all(numpy.fabs(ey - ay[keep]) < 1e-8 * alpha[keep])
    exx, exy, eyy = lensing.hessian(nearly, 0.6 * R[keep], 0.8 * R[keep])
    for e, h in zip((exx, exy, eyy), (hxx, hxy, hyy)):
        assert numpy.all(numpy.fabs(e - h[keep]) < 1e-8 * (alpha / R)[keep])


def test_lensing_potential_reference_at_center():
    # The reference position of lensing_potential may be the center: the
    # potentials in closed form (or as a one-dimensional integral) vanish
    # there, although their expressions are 0 x infinity; the path integral
    # of the other components starts at (rmin, 0) instead, with the warning
    # for a position at the center. This returned nan
    x, y = numpy.array([0.4, 2.0, -30.0]), numpy.array([0.7, -1.0, 4.0])
    for pot in (
        potential.NFWPotential(a=1.5, amp=2.0),
        potential.HernquistPotential(a=1.5, amp=2.0),
        potential.JaffePotential(a=1.5, amp=2.0),
        potential.PowerSphericalPotential(alpha=1.8),
        potential.TriaxialNFWPotential(a=1.5, b=0.7, c=0.6),
        potential.TriaxialHernquistPotential(a=1.5, b=0.7, c=0.6),
        potential.TriaxialJaffePotential(a=1.5, b=0.7, c=0.6),
        potential.PowerTriaxialPotential(alpha=2.0, b=0.7, c=0.6),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            psi = lensing.lensing_potential(pot, x, y, ref=(0.0, 0.0))
            # the potential at a point very close to the center is far below
            # the rounding of the result
            near = lensing.lensing_potential(pot, x, y, ref=(1e-40, 0.0))
        assert numpy.all(numpy.isfinite(psi)), (
            "lensing_potential with the reference position at the center is not finite"
        )
        assert numpy.all(numpy.fabs(psi - near) < 1e-14 * numpy.fabs(psi)), (
            "lensing_potential with the reference position at the center does not agree with that for a reference position next to it"
        )
    # A component without a closed form: the path starts at (rmin, 0)
    disk = potential.MiyamotoNagaiPotential(a=0.5, b=0.1, normalize=1.0)
    for pot in (disk, potential.NFWPotential(a=1.5, amp=2.0) + disk):
        with pytest.warns(galpyWarning, match="exactly at the center"):
            psi = lensing.lensing_potential(pot, x, y, ref=(0.0, 0.0))
        near = lensing.lensing_potential(pot, x, y, ref=(1e-8, 0.0))
        assert numpy.all(numpy.fabs(psi - near) < 1e-13 * numpy.fabs(psi)), (
            "lensing_potential with the reference position at the center does not start its path at (rmin, 0)"
        )


def test_isothermal_angular_function_forms():
    # The angular function of the isothermal deflection,
    # 2F1(1, 1/2; 3/2; -u) = arctan(sqrt[u]) / sqrt(u), is computed from its
    # series for |u| < 0.01 and from the arctangent otherwise; for one lens
    # all positions have the same |u|, so that only one of the two is
    # evaluated. All three cases (series only, arctangent only, both) must
    # give the general hypergeometric function
    from scipy import special

    from galpy.lensing.ellipsoidal import _power_law_hyp2f1

    phase = numpy.exp(1j * numpy.linspace(-numpy.pi, numpy.pi, 41))
    for mods in ([0.0, 1e-8, 0.003, 0.0099], [0.0101, 0.2, 0.7, 0.99], [1e-5, 0.9]):
        u = numpy.concatenate([m * phase for m in mods])
        ref = special.hyp2f1(1.0, 0.5, 1.5, -u)
        assert numpy.all(
            numpy.absolute(_power_law_hyp2f1(1.0, u) / ref - 1.0) < 1e-13
        ), "Isothermal angular function does not agree with the hypergeometric function"
    # A scalar and the shape of the input
    assert (
        numpy.absolute(
            _power_law_hyp2f1(1.0, 0.5 + 0.0j)
            - numpy.arctan(numpy.sqrt(0.5)) / numpy.sqrt(0.5)
        )
        < 1e-15
    )
    u = (0.3 * phase[:40]).reshape(5, 8)
    assert _power_law_hyp2f1(1.0, u).shape == (5, 8)


# Reference values of the lensing potential of the elliptical NFW lens,
# psi / (kappa_s major^2) at (x, y) in units of the semi-major axis of the
# projected scale ellipse, major axis along x, as (q, x, y, value); computed
# once with mpmath from psi = 2 q Re{pi^2/6 + Li2[(zeta-z)/(zeta+z)]
# - Li2[(zeta-wz)/(zeta+z)] - Li2[(zeta+wz)/(zeta+z)]}, z = x + i y,
# zeta = q x + i y / q, w = sqrt(1 - x^2 - y^2 / q^2), at 60 digits plus 2.2
# per decade of radius below one (the terms cancel towards the center)
_ELLIPTICAL_NFW_POTENTIAL_REFERENCE = [
    (0.05, 9.55336489125606e-151, 2.9552020666133954e-151, 8.735642182919379e-299),
    (0.05, -4.161468365471424e-101, 9.092974268256817e-101, 3.6353509740253926e-198),
    (0.05, 7.648421872844886e-31, -6.4421768723769105e-31, 5.725248052225834e-59),
    (0.05, 3.6235775447667364e-09, 9.320390859672262e-09, 2.7629713675833536e-15),
    (0.05, -0.0009364566872907963, -0.00035078322768961984, 1.981254504827332e-06),
    (0.05, 0.09553364891256061, 0.029552020666133955, 0.004849922652662772),
    (0.05, 0.11458758319703635, 0.29473663799579153, 0.05467173422297052),
    (0.05, -0.4161468365471424, 0.9092974268256817, 0.16406990167835733),
    (0.05, 1.5260607931871097, -1.285383273981773, 0.25563706049389046),
    (0.05, 9.55336489125606, 2.9552020666133956, 0.7254861607739905),
    (0.05, 362.3577544766736, 932.0390859672262, 5.069142148051274),
    (0.05, -41614683.65471424, 90929742.68256818, 34.113104942464496),
    (0.05, 7.648421872844885e29, -6.442176872376911e29, 476.8035127456165),
    (0.05, 0.998749217771909, 0.0, 0.07917700580126019),
    (0.05, -0.9987492187706583, 1e-10, 0.0791770058979252),
    (0.05, 0.7648421872844885, 0.03221088436188455, 0.05752310657053583),
    (0.05, 0.0, 1e-05, 1.8260159758752897e-09),
    (0.05, 1e-05, 0.0, 1.1455049621462714e-10),
    (0.3, 9.55336489125606e-151, 2.9552020666133954e-151, 1.921319269729343e-298),
    (0.3, -4.161468365471424e-101, 9.092974268256817e-101, 3.1095967721039308e-198),
    (0.3, 7.648421872844886e-31, -6.4421768723769105e-31, 6.279149597484915e-59),
    (0.3, 3.6235775447667364e-09, 9.320390859672262e-09, 2.5350111914783935e-15),
    (0.3, -0.0009364566872907963, -0.00035078322768961984, 4.326375196230051e-06),
    (0.3, 0.09553364891256061, 0.029552020666133955, 0.015262519478287878),
    (0.3, 0.11458758319703635, 0.29473663799579153, 0.1541669534498834),
    (0.3, -0.4161468365471424, 0.9092974268256817, 0.6075096749763278),
    (0.3, 1.5260607931871097, -1.285383273981773, 1.084722586791653),
    (0.3, 9.55336489125606, 2.9552020666133956, 3.7098037431860247),
    (0.3, 362.3577544766736, 932.0390859672262, 28.300094122923465),
    (0.3, -41614683.65471424, 90929742.68256818, 199.6206109010051),
    (0.3, 7.648421872844885e29, -6.442176872376911e29, 2842.881033800284),
    (0.3, 0.9539392014169457, 0.0, 0.3814439627677151),
    (0.3, -0.9539392023708849, 1e-10, 0.38144396324546737),
    (0.3, 0.7648421872844885, 0.1932653061713073, 0.31778296422352886),
    (0.3, 0.0, 1e-05, 1.718574269217492e-09),
    (0.3, 1e-05, 0.0, 5.580308529325983e-10),
    (0.7, 9.55336489125606e-151, 2.9552020666133954e-151, 2.956155017301539e-298),
    (0.7, -4.161468365471424e-101, 9.092974268256817e-101, 2.572900910440765e-198),
    (0.7, 7.648421872844886e-31, -6.4421768723769105e-31, 6.751689990070996e-59),
    (0.7, 3.6235775447667364e-09, 9.320390859672262e-09, 2.128450557615776e-15),
    (0.7, -0.0009364566872907963, -0.00035078322768961984, 6.51951102565196e-06),
    (0.7, 0.09553364891256061, 0.029552020666133955, 0.025092940182309544),
    (0.7, 0.11458758319703635, 0.29473663799579153, 0.18697036565226258),
    (0.7, -0.4161468365471424, 0.9092974268256817, 0.8765432557945542),
    (0.7, 1.5260607931871097, -1.285383273981773, 1.8238389834291642),
    (0.7, 9.55336489125606, 2.9552020666133956, 7.338836423987499),
    (0.7, 362.3577544766736, 932.0390859672262, 60.58771965709146),
    (0.7, -41614683.65471424, 90929742.68256818, 451.71433231401835),
    (0.7, 7.648421872844885e29, -6.442176872376911e29, 6581.598167000643),
    (0.7, 0.714142842854285, 0.0, 0.4934679353591975),
    (0.7, -0.7141428435684278, 1e-10, 0.4934679360229783),
    (0.7, 0.7648421872844885, 0.4509523810663837, 0.691117101088464),
    (0.7, 0.0, 1e-05, 1.3995725884776584e-09),
    (0.7, 1e-05, 0.0, 1.0017694137300893e-09),
    (0.95, 9.55336489125606e-151, 2.9552020666133954e-151, 3.387473936130188e-298),
    (0.95, -4.161468365471424e-101, 9.092974268256817e-101, 2.3478346489010654e-198),
    (0.95, 7.648421872844886e-31, -6.4421768723769105e-31, 6.9444139244550815e-59),
    (0.95, 3.6235775447667364e-09, 9.320390859672262e-09, 1.943456905488095e-15),
    (0.95, -0.0009364566872907963, -0.00035078322768961984, 7.442980442366656e-06),
    (0.95, 0.09553364891256061, 0.029552020666133955, 0.029326982780254328),
    (0.95, 0.11458758319703635, 0.29473663799579153, 0.1903278083540968),
    (0.95, -0.4161468365471424, 0.9092974268256817, 0.950425360900566),
    (0.95, 1.5260607931871097, -1.285383273981773, 2.13393569527249),
    (0.95, 9.55336489125606, 2.9552020666133956, 9.170016447761778),
    (0.95, 362.3577544766736, 932.0390859672262, 78.69833678595425),
    (0.95, -41614683.65471424, 90929742.68256818, 603.5316638309478),
    (0.95, 7.648421872844885e29, -6.442176872376911e29, 8896.472192532703),
    (0.95, 0.31224989991992, 0.0, 0.18143400365750578),
    (0.95, -0.31224990023217, 1e-10, 0.18143400393350295),
    (0.95, 0.7648421872844885, 0.6120068028758064, 0.9161260517802683),
    (0.95, 0.0, 1e-05, 1.2473071907659269e-09),
    (0.95, 1e-05, 0.0, 1.1886903243055013e-09),
    (0.999999, 9.55336489125606e-151, 2.9552020666133954e-151, 3.460807681226454e-298),
    (
        0.999999,
        -4.161468365471424e-101,
        9.092974268256817e-101,
        2.3095173121492374e-198,
    ),
    (0.999999, 7.648421872844886e-31, -6.4421768723769105e-31, 6.977069360475252e-59),
    (0.999999, 3.6235775447667364e-09, 9.320390859672262e-09, 1.9113834195200784e-15),
    (0.999999, -0.0009364566872907963, -0.00035078322768961984, 7.600902102425031e-06),
    (0.999999, 0.09553364891256061, 0.029552020666133955, 0.030057682197713324),
    (0.999999, 0.11458758319703635, 0.29473663799579153, 0.19042076277240097),
    (0.999999, -0.4161468365471424, 0.9092974268256817, 0.9609058292817323),
    (0.999999, 1.5260607931871097, -1.285383273981773, 2.187514700007395),
    (0.999999, 9.55336489125606, 2.9552020666133956, 9.506072913158363),
    (0.999999, 362.3577544766736, 932.0390859672262, 82.17115964435547),
    (0.999999, -41614683.65471424, 90929742.68256818, 633.4650972631123),
    (0.999999, 7.648421872844885e29, -6.442176872376911e29, 9357.779442074594),
    (0.999999, 0.0014142132088399936, 0.0, 1.4508653861745817e-05),
    (0.999999, -0.001414213210254207, 1e-10, 1.4508653888763217e-05),
    (0.999999, 0.7648421872844885, 0.6442170430200037, 0.9609051325877178),
    (0.999999, 0.0, 1e-05, 1.2206077874013925e-09),
    (0.999999, 1e-05, 0.0, 1.220606641793605e-09),
    (
        0.999999999999,
        9.55336489125606e-151,
        2.9552020666133954e-151,
        3.4608091112952374e-298,
    ),
    (
        0.999999999999,
        -4.161468365471424e-101,
        9.092974268256817e-101,
        2.3095165648003924e-198,
    ),
    (
        0.999999999999,
        7.648421872844886e-31,
        -6.4421768723769105e-31,
        6.9770699970374964e-59,
    ),
    (
        0.999999999999,
        3.6235775447667364e-09,
        9.320390859672262e-09,
        1.911382792451858e-15,
    ),
    (
        0.999999999999,
        -0.0009364566872907963,
        -0.00035078322768961984,
        7.6009051848789116e-06,
    ),
    (0.999999999999, 0.09553364891256061, 0.029552020666133955, 0.030057696480089376),
    (0.999999999999, 0.11458758319703635, 0.29473663799579153, 0.19042076330468405),
    (0.999999999999, -0.4161468365471424, 0.9092974268256817, 0.9609060278362044),
    (0.999999999999, 1.5260607931871097, -1.285383273981773, 2.187515747920884),
    (0.999999999999, 9.55336489125606, 2.9552020666133956, 9.50607954412245),
    (0.999999999999, 362.3577544766736, 932.0390859672262, 82.17122864807135),
    (0.999999999999, -41614683.65471424, 90929742.68256818, 633.465694619525),
    (0.999999999999, 7.648421872844885e29, -6.442176872376911e29, 9357.788663255295),
    (0.999999999999, 1.4141979198679218e-06, 0.0, 2.8323563838632864e-11),
    (0.999999999999, -1.4141979212821197e-06, 1e-10, 2.832356402990099e-11),
    (0.999999999999, 0.7648421872844885, 0.6442176872370469, 0.9609060278355077),
    (0.999999999999, 0.0, 1e-05, 1.2206072645980631e-09),
    (0.999999999999, 1e-05, 0.0, 1.2206072645969175e-09),
]


def test_elliptical_nfw_potential_closed_form():
    # The lensing potential of the elliptical NFW lens in closed form (three
    # dilogarithms; a cancellation-free form near the center), against
    # (a) the stored arbitrary-precision values of the formula, for axis
    # ratios from 0.05 to 1 - 1e-12 and radii from 1e-150 to 1e30 scale
    # radii, with the foci, the scale ellipse and the axes;
    # (b) the one-dimensional integral over the projected mass, which does
    # not use the formula, for rotated and inclined shapes;
    # and its behavior at the center, for scalars, and outside the range
    from galpy.lensing import ellipsoidal

    T = potential.TriaxialNFWPotential
    for q in sorted({row[0] for row in _ELLIPTICAL_NFW_POTENTIAL_REFERENCE}):
        rows = numpy.array(
            [row[1:] for row in _ELLIPTICAL_NFW_POTENTIAL_REFERENCE if row[0] == q]
        )
        pot = T(amp=1.3, a=2.0, b=q, c=q)
        norm = (
            4.0 * numpy.pi * pot._amp * ellipsoidal._projected_shape(pot)[3] * 2.0**3.0
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = ellipsoidal._fast_potential(pot, 2.0 * rows[:, 0], 2.0 * rows[:, 1])
        assert numpy.all(numpy.fabs(out / norm / rows[:, 2] - 1.0) < 5e-14), (
            f"Closed-form lensing potential of the elliptical NFW lens does not agree with its arbitrary-precision values for q = {q}"
        )
    rng = numpy.random.default_rng(3)
    r = 10.0 ** rng.uniform(-4.0, 3.0, 1500)
    phi = rng.uniform(0.0, 2.0 * numpy.pi, 1500)
    x, y = r * numpy.cos(phi), r * numpy.sin(phi)
    for pot in (
        T(amp=1.3, a=2.0, b=0.7, c=0.7),
        T(amp=0.8, a=1.5, b=1.0, c=0.6, zvec=[0.3, -0.5, 0.81], pa=0.7),
        T(amp=0.8, a=0.7, b=0.8, c=0.3, zvec=[-0.7, 0.1, 0.2], pa=-1.2),
        T(amp=0.8, a=1.0, b=1.0, c=0.1, zvec=[1.0, 0.0, 0.05], pa=0.2),
        T(amp=1.0, a=1.0, b=0.999, c=0.999),
    ):
        ref = ellipsoidal._potential_integral(pot, x, y, 512)[0]
        out = ellipsoidal._fast_potential(pot, x, y)
        assert numpy.all(numpy.fabs(out / ref - 1.0) < 1e-12), (
            "Closed-form lensing potential of an elliptical NFW component does not agree with the one-dimensional integral"
        )
    # Continuous with the circular form
    out = ellipsoidal._fast_potential(
        T(amp=1.0, a=1.0, b=1.0 - 1e-13, c=1.0 - 1e-13), x, y
    )
    ref = ellipsoidal._fast_potential(T(amp=1.0, a=1.0, b=1.0, c=1.0), x, y)
    assert numpy.all(numpy.fabs(out / ref - 1.0) < 1e-11)
    # Zero at the center, a scalar for scalars, the shape of the input, and
    # nan outside the range of the closed forms
    pot = T(amp=1.3, a=2.0, b=0.7, c=0.6, zvec=[0.3, -0.5, 0.81], pa=0.7)
    assert numpy.all(
        ellipsoidal._fast_potential(pot, numpy.zeros(2), numpy.zeros(2)) == 0.0
    )
    assert numpy.ndim(ellipsoidal._fast_potential(pot, 1.0, 0.5)) == 0
    assert ellipsoidal._fast_potential(
        pot, numpy.ones((3, 4)), numpy.ones((3, 4))
    ).shape == (3, 4)
    out = ellipsoidal._fast_potential(
        pot, numpy.array([1e-160, 1.0, 1e40]), numpy.zeros(3)
    )
    assert numpy.all(numpy.isnan(out) == [True, False, True])


def test_lensing_potential_zero_at_reference():
    # The closed-form potentials are evaluated at the positions and at the
    # reference point in one call, so that the potential at the reference
    # point is zero exactly, also among other positions and for a scalar
    ref = (0.8, -0.5)
    for pot in (
        potential.PowerTriaxialPotential(amp=1.0, alpha=2.0, b=0.7, c=0.7, pa=0.3),
        potential.TriaxialNFWPotential(amp=1.3, a=2.0, b=0.7, c=0.6, pa=0.4),
        potential.TriaxialHernquistPotential(amp=1.3, a=2.0, b=0.7, c=0.6),
        potential.TriaxialJaffePotential(amp=1.0, a=2.0, b=0.7, c=0.7),
        potential.NFWPotential(amp=1.0, a=1.5)
        + potential.TriaxialHernquistPotential(amp=1.3, a=2.0, b=0.7, c=0.6),
    ):
        x = numpy.array([[0.3, ref[0], -1.2], [2.0, 0.5, ref[0]]])
        y = numpy.array([[0.4, ref[1], 0.7], [-0.1, 0.05, ref[1]]])
        psi = lensing.lensing_potential(pot, x, y, ref=ref)
        assert psi.shape == x.shape
        assert psi[0, 1] == 0.0 and psi[1, 2] == 0.0
        assert lensing.lensing_potential(pot, *ref, ref=ref) == 0.0
        # and the same values as one position at a time
        for i, j in ((0, 0), (0, 2), (1, 0), (1, 1)):
            one = lensing.lensing_potential(pot, x[i, j], y[i, j], ref=ref)
            assert numpy.fabs(one - psi[i, j]) <= 1e-14 * numpy.fabs(psi[i, j])


def test_projected_shape_flat_inclined():
    # The determinant of the projected shape matrix and the prefactor
    # sqrt(det C / det P) of an ellipsoid seen at an angle, for very flat
    # shapes, where an LU decomposition of C loses up to 1e-12; the reference
    # values are the exact determinants of the same (rounded) rotation matrix,
    # computed once with mpmath at 50 digits. The inverse of P is consistent
    # with P, and an aligned shape is exact
    from galpy.lensing import ellipsoidal

    for b, c, detref, preref in (
        (0.9, 0.01, 0.53355570412788655428, 0.012321189180966248307),
        (0.6, 0.001, 0.23712110682209800722, 0.001232157269514111526),
        (1.0, 0.01, 0.0025935162094763091016, 0.19636112728259713116),
        (0.8, 0.5, 0.50610514484863578109, 0.56226314209368636319),
    ):
        zvec, pa = ([1.0, 0.0, 0.05], 0.2) if b == 1.0 else ([0.3, -0.5, 0.81], 0.7)
        pot = potential.TriaxialNFWPotential(amp=1.0, a=2.0, b=b, c=c, zvec=zvec, pa=pa)
        P, detP, Pinv, prefac = ellipsoidal._projected_shape(pot)
        assert numpy.fabs(detP / detref - 1.0) < 5e-15
        assert numpy.fabs(prefac / preref - 1.0) < 5e-15
        inverse = numpy.array([[Pinv[0], Pinv[1]], [Pinv[1], Pinv[2]]])
        assert numpy.all(numpy.fabs(numpy.dot(P, inverse) - numpy.eye(2)) < 1e-13)
    pot = potential.TriaxialNFWPotential(amp=1.0, a=2.0, b=0.7, c=0.3)
    P, detP, Pinv, prefac = ellipsoidal._projected_shape(pot)
    assert detP == 0.7**2.0 and prefac == numpy.sqrt(0.7**2.0 * 0.3**2.0 / 0.7**2.0)
    assert Pinv == (1.0, 0.0, 1.0 / 0.7**2.0) or Pinv == (1.0, -0.0, 1.0 / 0.7**2.0)


def test_positions_not_modified_or_returned():
    # The positions are used as given when none is at the center, also as the
    # zero-stride views that broadcasting gives: the public functions do not
    # write into them and no output shares memory with them
    pots = [
        potential.PowerSphericalPotential(amp=1.0, alpha=2.0),
        potential.NFWPotential(amp=1.0, a=2.0),
        potential.PowerTriaxialPotential(amp=1.0, alpha=2.0, b=0.7, c=0.7),
        potential.TriaxialNFWPotential(amp=1.0, a=2.0, b=0.8, c=0.5, pa=0.3),
        potential.TriaxialGaussianPotential(amp=1.0, sigma=1.5, b=0.8, c=0.5),
        potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1),
    ]
    funcs = [
        lensing.surface_density,
        lensing.deflection,
        lensing.hessian,
        lambda *args: lensing.lensing_potential(*args, ref=(0.8, -0.5)),
    ]
    rng = numpy.random.default_rng(4)
    a, b = rng.normal(size=4), rng.normal(size=3)
    for xin, yin in (
        (a, a[::-1].copy()),
        (a[:, None], b[None, :]),
        (numpy.array(0.37), b),
        (a, numpy.array(-0.6)),
    ):
        for pot in pots:
            for func in funcs:
                x, y = xin.copy(), yin.copy()
                out = func(pot, x, y)
                assert numpy.array_equal(x, xin) and numpy.array_equal(y, yin)
                for o in out if isinstance(out, tuple) else (out,):
                    assert not numpy.shares_memory(o, x)
                    assert not numpy.shares_memory(o, y)
                    assert numpy.shape(o) == numpy.broadcast(x, y).shape


# Deflection of a flat isothermal ellipsoid, PowerTriaxialPotential(amp=1.3,
# alpha=2, b=0.01, c=0.01): (x, y, alpha_x, alpha_y), computed once with
# mpmath at 50 digits from the closed form of Tessore & Metcalf (2015) for the
# shape as stored (b^2 and c^2 as floats). The first twelve positions are
# within 0.3 rad of the minor axis, where the complex form used before was
# off by 2e-15 to 4e-15
_FLAT_ISOTHERMAL_REFERENCE = (
    (
        0.53356378903332,
        3.493399628321505,
        0.0015557062249580650338,
        0.054268102744538899279,
    ),
    (
        21.91075337745377,
        -90.23608720845554,
        0.0024450342894385704883,
        -0.054092444143961084879,
    ),
    (
        0.034756607776509726,
        8.407135710704905,
        0.000042434582662755505705,
        0.054386363310580519171,
    ),
    (
        0.8303960149282517,
        2.4230272130709944,
        0.0033889437916170984104,
        0.053816524938427159384,
    ),
    (
        -0.0016715070280914506,
        0.8086102456941238,
        -0.000021217852851079004744,
        0.054386429096346763243,
    ),
    (
        0.002077161587329387,
        4.637285025231982,
        4.5976885457424678371e-6,
        0.054386449996708063382,
    ),
    (
        -0.009244699241442604,
        0.04592397040760902,
        -0.0020390144590150611103,
        0.054182580299085673815,
    ),
    (
        0.001982932554157268,
        -0.03523201191484551,
        0.00057709275257183887195,
        -0.054370219584375843128,
    ),
    (
        0.01606724194932931,
        -0.035712384974437836,
        0.0043395268223008283212,
        -0.053440423346214518437,
    ),
    (
        0.004717021537023227,
        0.6668201949556881,
        0.00007260808045383901132,
        0.054386194217294784205,
    ),
    (
        4.808879883689814,
        -10.984708568689095,
        0.0042355356036528634358,
        -0.053486578185242649701,
    ),
    (
        0.6787479662010151,
        2.7637188045353582,
        0.0024719284316174203479,
        0.054085876493083063179,
    ),
    (
        -3.27237314792967,
        5.576921520840643,
        -0.0054466165227798432429,
        0.052867984874401233747,
    ),
    (
        0.02508905296016685,
        -0.055367906837245594,
        0.0043670385090070153764,
        -0.053428001284440830328,
    ),
    (
        0.10400845199345167,
        0.15215363623741526,
        0.0061546623147118365447,
        0.052418753466065941922,
    ),
    (
        0.0007755923456613954,
        0.03958798182520706,
        0.00020107018524781785411,
        0.054384481507965827747,
    ),
)


def test_isothermal_deflection_flat():
    # The isothermal deflection in real arithmetic is accurate to rounding
    # also for a very flat shape (measured: 5e-16 over 600 positions, where
    # the complex form reached 4e-15), and its two components vanish on the
    # axes they should
    pot = potential.PowerTriaxialPotential(amp=1.3, alpha=2.0, b=0.01, c=0.01)
    ref = numpy.array(_FLAT_ISOTHERMAL_REFERENCE)
    ax, ay = lensing.deflection(pot, ref[:, 0], ref[:, 1])
    err = numpy.hypot(ax - ref[:, 2], ay - ref[:, 3]) / numpy.hypot(
        ref[:, 2], ref[:, 3]
    )
    assert numpy.all(err < 1.5e-15)
    # Each position alone gives the same to rounding
    for x, y, rx, ry in _FLAT_ISOTHERMAL_REFERENCE[::5]:
        sx, sy = lensing.deflection(pot, x, y)
        assert numpy.hypot(sx - rx, sy - ry) < 1.5e-15 * numpy.hypot(rx, ry)
    # On the axes one component is exactly zero
    assert lensing.deflection(pot, 1.3, 0.0)[1] == 0.0
    assert lensing.deflection(pot, 0.0, -0.7)[0] == 0.0


# Values shared by the 1.x and 2.x branches: deflection (two rows), Hessian
# (three rows), and lensing potential (one row) at the five positions of
# test_numpy_values_shared_between_versions, from the 1.x code on 2027-01-02
_SHARED_X = (0.31, -1.2, 0.05, 1.7, -0.6)
_SHARED_Y = (-0.42, 0.8, 0.9, 1.1, -1.9)
_SHARED_VALUES = (
    (
        "JaffePotential",
        {"amp": 1.0, "a": 2.0},
        (
            (
                1.2173196148150836,
                -1.1359015973423996,
                0.09389037464878792,
                0.9515453268852114,
                -0.3445253069036756,
            ),
            (
                -1.649271736201081,
                0.7572677315615999,
                1.6900267436781826,
                0.6157057997492545,
                -1.0909968051949728,
            ),
            (
                2.128979472219039,
                -0.042951707532311256,
                1.8696840126468726,
                -0.0663073347476143,
                0.4917760755753382,
            ),
            (
                2.435807606029306,
                0.6596909146562074,
                -0.14622264591994502,
                -0.4050846282186061,
                -0.2610371026697169,
            ),
            (
                0.6267110331702423,
                0.5067907213478614,
                -0.7542001335832518,
                0.29761896226161455,
                -0.2524086469479775,
            ),
            (
                -0.8683884514099731,
                0.656834907313125,
                -0.16332225356421937,
                1.3803666596828323,
                1.343517914501743,
            ),
        ),
    ),
    (
        "TriaxialNFWPotential",
        {"amp": 1.0, "a": 2.0, "b": 0.7, "c": 0.7},
        (
            (
                0.13216321391589486,
                -0.2593018762117747,
                0.014478890361641237,
                0.27180150621383553,
                -0.09022609706063937,
            ),
            (
                -0.24131198352698657,
                0.22717531265829452,
                0.3435548618166427,
                0.22808775850306126,
                -0.3651287459795981,
            ),
            (
                0.35560843898270494,
                0.10248449235161305,
                0.2890899714657372,
                0.06293781752314981,
                0.14010689361181572,
            ),
            (
                0.130765295469401,
                0.10230944655428663,
                -0.011655995673641955,
                -0.08366563389967718,
                -0.04196543281583589,
            ),
            (
                0.32240769705445077,
                0.18779536022542115,
                0.09151901149846697,
                0.13197380445543624,
                0.013636760725845534,
            ),
            (
                -0.1168540392076211,
                0.1617674087817392,
                0.011683135396296868,
                0.3635986190939383,
                0.40687293313283235,
            ),
        ),
    ),
    (
        "TriaxialHernquistPotential",
        {"amp": 1.0, "a": 2.0, "b": 0.7, "c": 0.7},
        (
            (
                0.09374020295169261,
                -0.15021785489514075,
                0.009221496414325167,
                0.14338179935677267,
                -0.04727795543882034,
            ),
            (
                -0.16809298734717076,
                0.1273201324867443,
                0.21266958619079068,
                0.11551368288729519,
                -0.18292966583460155,
            ),
            (
                0.23811494544569767,
                0.0382801281461639,
                0.18402125876886755,
                0.016554512184224095,
                0.07158623688085972,
            ),
            (
                0.1176275051112067,
                0.07639163172309783,
                -0.009578370913626434,
                -0.05668247615190397,
                -0.028458744545723107,
            ),
            (
                0.1757472188286599,
                0.0890779380400606,
                0.0025891459774134568,
                0.055573570210294625,
                -0.0203406438529777,
            ),
            (
                -0.07894035459542173,
                0.09635008149733001,
                0.004860490783477611,
                0.20637837816539129,
                0.2238389685057574,
            ),
        ),
    ),
    (
        "TriaxialJaffePotential",
        {"amp": 1.0, "a": 2.0, "b": 0.7, "c": 0.7},
        (
            (
                0.5957588394593909,
                -0.5704882517402056,
                0.04387543576066534,
                0.4760741076957698,
                -0.16116411483357634,
            ),
            (
                -0.9701033691980498,
                0.44395707683746966,
                0.9220956586374263,
                0.3538378606319583,
                -0.5760549482435414,
            ),
            (
                1.131873005099127,
                0.00023438286365418115,
                0.8742056180981185,
                -0.021133810836402388,
                0.23411770106775825,
            ),
            (
                1.2818119940097963,
                0.37589621153333247,
                -0.06905919303728475,
                -0.22803283662878293,
                -0.12369817448331344,
            ),
            (
                0.14565653202070278,
                0.24554398608313938,
                -0.4687624585885739,
                0.14238950590394636,
                -0.1534949615680079,
            ),
            (
                -0.42434218937214396,
                0.3738615910759897,
                -0.016789289348220438,
                0.7527142506318527,
                0.7802906720974967,
            ),
        ),
    ),
    (
        "TriaxialGaussianPotential",
        {"amp": 1.0, "sigma": 1.0, "b": 0.7, "c": 0.7},
        (
            (
                0.6616735071140222,
                -1.5881277005206103,
                0.08592093132889812,
                1.4681485259472917,
                -0.4598962224958691,
            ),
            (
                -1.2636600661008814,
                1.398259304978977,
                2.1074201527960286,
                1.1768058111933013,
                -1.7447561346653597,
            ),
            (
                2.0296225727509825,
                0.5221854077097632,
                1.7164217062042357,
                0.03455981280600923,
                0.6867676742451354,
            ),
            (
                0.22319950490859572,
                0.7988411873691843,
                -0.05498464596822177,
                -0.7560911774246875,
                -0.3393154079550286,
            ),
            (
                2.519431453635306,
                0.9254161381271906,
                0.7808247136997826,
                0.3573495934101307,
                -0.5668205379731424,
            ),
            (
                -0.6488001381966132,
                1.0151671957670383,
                0.10262994311939769,
                2.1786606089502474,
                2.3374945260358415,
            ),
        ),
    ),
)


def test_numpy_values_shared_between_versions():
    # The NumPy results of the closed forms whose formulas are written
    # differently in 1.x and 2.x (the ellipsoidal ones and Jaffe) agree with
    # the same stored values on both branches to rounding: the difference is
    # measured against the largest value of each quantity over the
    # positions, because single values near zero differ by more in relative
    # terms (measured on 2027-01-02: the 2.x code is within 4.6e-15 of these
    # 1.x values; over 2,000 positions the two differ by at most 6e-13 of
    # the typical size, in the Hessian of the triaxial NFW)
    x, y = numpy.array(_SHARED_X), numpy.array(_SHARED_Y)
    for name, kwargs, stored in _SHARED_VALUES:
        pot = getattr(potential, name)(**kwargs)
        values = numpy.array(
            [
                *lensing.deflection(pot, x, y),
                *lensing.hessian(pot, x, y),
                lensing.lensing_potential(pot, x, y),
            ]
        )
        stored = numpy.array(stored)
        scale = numpy.amax(numpy.fabs(stored), axis=1, keepdims=True)
        assert numpy.all(numpy.fabs(values - stored) < 1e-13 * scale), name

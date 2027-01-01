# Tests of CylSplinePotential
import warnings

import numpy
import pytest

from galpy import potential
from galpy.backend import as_numpy
from galpy.potential import CylSplinePotential
from galpy.util import galpyWarning

_DERIVS = [
    "__call__",
    "Rforce",
    "zforce",
    "phitorque",
    "R2deriv",
    "z2deriv",
    "phi2deriv",
    "Rzderiv",
    "Rphideriv",
    "phizderiv",
    "dens",
]


def _points(n=40, seed=1):
    rng = numpy.random.default_rng(seed)
    R = 10.0 ** rng.uniform(-1.5, 1.5, n)
    z = 10.0 ** rng.uniform(-2.0, 1.5, n) * rng.choice([-1.0, 1.0], n)
    return R, z, rng.uniform(0.0, 2.0 * numpy.pi, n)


def _compare(cs, pot, points, tols):
    # Compare to the original potential, relative to a typical size of each
    # quantity: the potential, the total force, and the force divided by r
    points = [numpy.atleast_1d(x) for x in points]
    get = lambda p, name: numpy.array(
        [getattr(p, name)(R, z, phi=phi) for R, z, phi in zip(*points)]
    )
    R, z, phi = points
    r = numpy.hypot(R, z)
    force = numpy.hypot(get(pot, "Rforce"), get(pot, "zforce"))
    scales = {
        "__call__": numpy.fabs(get(pot, "__call__")),
        "Rforce": force,
        "zforce": force,
        "phitorque": force * R,
        "R2deriv": force / r,
        "z2deriv": force / r,
        "Rzderiv": force / r,
        "phi2deriv": force * r,
        "Rphideriv": force,
        "phizderiv": force,
        "dens": force / r / 4.0 / numpy.pi,
    }
    for name in _DERIVS:
        err = numpy.fabs(get(cs, name) - get(pot, name)) / scales[name]
        tol = tols[
            0
            if name == "__call__"
            else 1
            if name in ("Rforce", "zforce", "phitorque")
            else 2
        ]
        assert numpy.amax(err) < tol, (
            f"{name} of CylSplinePotential differs from that of the original potential by {numpy.amax(err):g}"
        )
    return None


def test_axisymmetric():
    mn = potential.MiyamotoNagaiPotential(a=1.0 / 3.0, b=0.05)
    cs = CylSplinePotential.from_potential(mn)
    assert not cs.isNonAxi
    _compare(cs, mn, _points(), (1e-7, 1e-5, 1e-3))
    return None


def test_combined_potential():
    pot = potential.MiyamotoNagaiPotential(
        normalize=0.6, a=0.4, b=0.1
    ) + potential.LogarithmicHaloPotential(normalize=0.4, q=0.8, core=0.3)
    cs = CylSplinePotential.from_potential(pot)
    assert numpy.fabs(cs.vcirc(1.0) - 1.0) < 1e-7
    _compare(cs, pot, _points(), (1e-7, 1e-5, 1e-3))
    return None


def test_nonaxisymmetric():
    # Does not accept arrays with a scalar time, so also tests that case
    bar = potential.SoftenedNeedleBarPotential(a=0.5, b=0.4, c=0.3, pa=0.4)
    cs = CylSplinePotential.from_potential(bar, M=17)
    assert cs.isNonAxi
    # only even harmonics
    assert cs._M == 17
    _compare(cs, bar, _points(), (3e-6, 2e-5, 2e-3))
    return None


@pytest.mark.parametrize("zsym", [True, False])
def test_on_the_axis_outside_of_the_grid(zsym):
    # The multipoles used there have finite derivatives on the axis
    cs = CylSplinePotential.from_potential(
        potential.SoftenedNeedleBarPotential(a=0.5, b=0.4, c=0.3),
        M=5,
        zsym=zsym,
        nR=24,
        nz=24 if zsym else 47,
        Rmax=10.0,
        zmax=10.0,
    )
    h = 1e-3
    for z in (-30.0, 30.0):
        for name in ("R2deriv", "z2deriv", "Rzderiv", "Rforce", "zforce"):
            f = lambda R: float(getattr(cs, name)(R, z, phi=0.3))
            # extrapolated to the axis
            near = (8.0 * f(h) - 6.0 * f(2.0 * h) + f(4.0 * h)) / 3.0
            assert abs(f(0.0) - near) < 1e-11 * abs(cs(1.0, z, phi=0.3)), name
        # d2Phi/dR2 is the derivative of the force, also there
        diff = -float(cs.Rforce(h, z, phi=0.3) - cs.Rforce(0.0, z, phi=0.3)) / h
        assert abs(cs.R2deriv(h / 2.0, z, phi=0.3) / diff - 1.0) < 1e-6
    return None


@pytest.mark.parametrize("zsym", [True, False])
def test_phisym(zsym):
    # The same as without assuming the symmetry
    bar = potential.PerfectEllipsoidPotential(amp=2.0, a=1.0, b=0.7, c=0.5)
    kwargs = {"nR": 30, "nz": 30, "Rmax": 10.0, "zmax": 10.0, "M": 7, "zsym": zsym}
    R, z, phi = _points()
    for name in ("from_potential", "from_density"):
        func = getattr(CylSplinePotential, name)
        full = func(bar, phi_order=28, **kwargs)
        # (rounded up to a multiple of 4)
        sym = func(bar, phi_order=26, phisym=True, **kwargs)
        for method in ("__call__", "Rforce", "zforce", "phitorque"):
            ref = as_numpy(getattr(full, method)(R, z, phi=phi))
            diff = as_numpy(getattr(sym, method)(R, z, phi=phi)) - ref
            assert numpy.amax(numpy.fabs(diff)) < 1e-11 * numpy.amax(numpy.fabs(ref))
        # and by default
        full, sym = func(bar, **kwargs), func(bar, phisym=True, **kwargs)
        assert abs(sym(1.0, 0.1, phi=0.3) - full(1.0, 0.1, phi=0.3)) < 1e-11
    return None


def test_phisym_error():
    # A bar that is not aligned with the axes
    bar = potential.SoftenedNeedleBarPotential(a=0.5, b=0.4, c=0.3, pa=0.4)
    for name in ("from_potential", "from_density"):
        with pytest.raises(ValueError, match="phisym=True requires"):
            getattr(CylSplinePotential, name)(bar, M=5, phisym=True)
    return None


def test_many_harmonics():
    # Roundoff near R=0 is not amplified for large m
    bar = potential.SoftenedNeedleBarPotential(a=0.5, b=0.4, c=0.3, pa=0.4)
    cs = CylSplinePotential.from_potential(bar, M=41)
    _compare(cs, bar, _points(), (1e-7, 1e-5, 1e-3))
    return None


def test_not_symmetric_in_z():
    # Tilted and offset, such that there are odd m and odd functions of z
    pot = potential.RotateAndTiltWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(a=0.5, b=0.4),
        inclination=0.3,
        galaxy_pa=0.5,
        offset=[0.05, 0.02, 0.1],
    )
    cs = CylSplinePotential.from_potential(pot, M=9, nR=50, nz=50, zsym=False)
    _compare(cs, pot, _points(10), (2e-4, 1e-2, 1e-1))
    # zsym=True only uses z >= 0
    cs = CylSplinePotential.from_potential(pot, M=9, nR=30, nz=30)
    assert numpy.fabs(cs(1.0, 0.5, phi=1.0) - pot(1.0, 0.5, phi=1.0)) < 1e-4
    assert cs(1.0, -0.5, phi=1.0) == cs(1.0, 0.5, phi=1.0)
    return None


@pytest.mark.parametrize("zsym", [True, False])
def test_derivatives_are_consistent(zsym):
    # Forces and second derivatives are exact derivatives of the spline, also
    # when it does not resolve the potential, inside and outside of the grid
    pot = potential.SoftenedNeedleBarPotential(a=0.5, b=0.2, c=0.1)
    cs = CylSplinePotential.from_potential(
        pot, M=5, nR=12, nz=12, Rmax=5.0, zmax=4.0, zsym=zsym
    )
    dx = 1e-5

    def deriv(func, x, i):
        up, down = list(x), list(x)
        up[i] += dx
        down[i] -= dx
        return (func(*up) - func(*down)) / 2.0 / dx

    for x in (
        (0.3, 0.2, 0.4),
        (1.3, -0.7, 2.0),
        (0.05, 0.01, 1.0),
        (7.0, 0.3, 0.5),
        (0.4, -6.0, 3.0),
        (8.0, 9.0, 4.0),
    ):
        for func, i, expected in (
            (cs, 0, -cs.Rforce(*x)),
            (cs, 1, -cs.zforce(*x)),
            (cs, 2, -cs.phitorque(*x)),
            (cs.Rforce, 0, -cs.R2deriv(*x)),
            (cs.zforce, 1, -cs.z2deriv(*x)),
            (cs.phitorque, 2, -cs.phi2deriv(*x)),
            (cs.Rforce, 1, -cs.Rzderiv(*x)),
            (cs.zforce, 0, -cs.Rzderiv(*x)),
            (cs.phitorque, 0, -cs.Rphideriv(*x)),
            (cs.phitorque, 1, -cs.phizderiv(*x)),
        ):
            assert numpy.fabs(deriv(func, x, i) - expected) < 1e-6, (
                f"Derivative {i} at {x} is not consistent"
            )
    return None


def test_on_the_axis():
    mn = potential.MiyamotoNagaiPotential(a=1.0 / 3.0, b=0.05)
    cs = CylSplinePotential.from_potential(mn)
    for z in (0.0, 0.1, -2.0):
        assert numpy.fabs(cs(0.0, z) / mn(0.0, z) - 1.0) < 1e-7
        assert numpy.fabs(cs.Rforce(0.0, z)) < 1e-12
        assert numpy.fabs(cs.zforce(0.0, z) - mn.zforce(0.0, z)) < 1e-5
        # limit of the density, which is itself computed from Poisson's equation
        assert numpy.fabs(cs.dens(0.0, z) - cs.dens(1e-4, z)) < 1e-5 * cs.R2deriv(
            0.0, z
        )
    # array with points on and off the axis
    R = numpy.array([0.0, 0.5])
    dens = cs.dens(R, 0.1)
    each = [float(cs.dens(x, 0.1)) for x in R]
    # (rounding depends on the size of the array for jax and torch)
    rtol = 0.0 if isinstance(dens, numpy.ndarray) else 1e-11
    assert numpy.allclose(as_numpy(dens), each, rtol=rtol, atol=0.0)
    return None


def test_undefined_on_the_axis():
    # The grid includes R=0 and z=0, where some potentials are 0/0
    class NanOnAxis(potential.MiyamotoNagaiPotential):
        def _evaluate(self, R, z, phi=0.0, t=0.0):
            return super()._evaluate(R, z) * R / R

    mn = potential.MiyamotoNagaiPotential(a=1.0 / 3.0, b=0.05)
    cs = CylSplinePotential.from_potential(NanOnAxis(a=1.0 / 3.0, b=0.05))
    _compare(cs, mn, _points(), (1e-7, 1e-5, 1e-3))
    return None


@pytest.mark.parametrize(
    "pot,tol",
    [
        (potential.MiyamotoNagaiPotential(a=1.0 / 3.0, b=0.05), 5e-3),
        (potential.NFWPotential(a=2.0), 5e-3),
        (potential.LogarithmicHaloPotential(q=0.8, core=0.1), 1e-3),
        (potential.SoftenedNeedleBarPotential(a=0.5, b=0.4, c=0.3), 5e-3),
    ],
)
def test_outside_of_the_grid(pot, tol):
    cs = CylSplinePotential.from_potential(pot, M=5 if pot.isNonAxi else None)
    _compare(
        cs,
        pot,
        (
            numpy.array([110.0, 50.0, 1.0, 200.0, 0.01]),
            numpy.array([1.0, 150.0, -120.0, 200.0, 200.0]),
            numpy.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        ),
        (tol, tol, 10.0 * tol),
    )
    # small jumps at the edge
    for x in ((100.0, 30.0, 1.0), (30.0, 100.0, 1.0)):
        lo, hi = ([y * f if y > 1.0 else y for y in x] for f in (1 - 1e-9, 1 + 1e-9))
        assert numpy.fabs(cs(*hi) / cs(*lo) - 1.0) < 1e-4
        assert numpy.fabs(cs.Rforce(*hi) / cs.Rforce(*lo) - 1.0) < 5e-3
        assert numpy.fabs(cs.zforce(*hi) / cs.zforce(*lo) - 1.0) < 5e-3
    return None


def test_from_arrays():
    mn = potential.MiyamotoNagaiPotential(a=0.5, b=0.1)
    kwargs = {"Rmax": 20.0, "zmax": 10.0, "Rscale": 0.2, "zscale": 0.1}
    R, z = CylSplinePotential.grid(60, 50, **kwargs)
    assert len(R) == 60 and len(z) == 50
    assert R[0] == 0.0 and z[0] == 0.0
    assert numpy.fabs(R[-1] - 20.0) < 1e-10 and numpy.fabs(z[-1] - 10.0) < 1e-10
    m0 = mn(R[:, None], z)
    m1 = 0.1 * m0 * (R / numpy.hypot(R, 1.0))[:, None]
    cs = CylSplinePotential(
        Phi_cos=[m0, m1], Phi_sin=[numpy.zeros_like(m0), 2.0 * m1], **kwargs
    )
    fac = lambda R, phi: (
        1.0 + 0.1 * R / numpy.hypot(R, 1.0) * (numpy.cos(phi) + 2.0 * numpy.sin(phi))
    )
    for R, z, phi in ((1.0, 0.1, 0.4), (0.2, -0.3, 3.0), (5.0, 2.0, 5.0)):
        assert numpy.fabs(cs(R, z, phi) / mn(R, z) / fac(R, phi) - 1.0) < 1e-6
    # Harmonics that are zero are dropped
    cs = CylSplinePotential(Phi_cos=[m0, 0.0 * m0], **kwargs)
    assert not cs.isNonAxi and cs._M == 1
    # The full grid in z
    _, z = CylSplinePotential.grid(60, 50, zsym=False, **kwargs)
    assert len(z) == 99 and numpy.all(z == -z[::-1])
    return None


def test_errors():
    with pytest.raises(ValueError, match="shape"):
        CylSplinePotential(Phi_cos=numpy.ones((20, 20)))
    with pytest.raises(ValueError, match="shape"):
        CylSplinePotential(Phi_cos=numpy.ones((1, 20, 4)))
    with pytest.raises(ValueError, match="shape"):
        CylSplinePotential(Phi_cos=numpy.ones((1, 20, 20)), zsym=False)
    with pytest.raises(ValueError, match="finite"):
        CylSplinePotential(Phi_cos=numpy.full((1, 20, 20), numpy.nan))
    return None


def test_normalize_and_units():
    mn = potential.MiyamotoNagaiPotential(normalize=1.0, a=0.5, b=0.1, ro=7.0, vo=210.0)
    cs = CylSplinePotential.from_potential(mn, normalize=0.5)
    assert numpy.fabs(cs.Rforce(1.0, 0.0, use_physical=False) + 0.5) < 1e-10
    # Units are those of the original potential, unless given
    assert cs._ro == 7.0 and cs._vo == 210.0
    cs = CylSplinePotential.from_potential(mn, ro=8.0, vo=220.0)
    assert cs._ro == 8.0 and cs._vo == 220.0
    cs = CylSplinePotential.from_potential(potential.MiyamotoNagaiPotential())
    assert not cs._roSet and not cs._voSet
    return None


def test_time():
    # A time-dependent potential is represented at one time
    pot = potential.DehnenSmoothWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(a=0.5, b=0.1), tform=0.0, tsteady=2.0
    )
    cs = CylSplinePotential.from_potential(pot, t=1.0)
    assert numpy.fabs(cs(1.0, 0.1) / pot(1.0, 0.1, t=1.0) - 1.0) < 1e-7
    return None


def test_orbit():
    from galpy.orbit import Orbit

    pot = potential.MiyamotoNagaiPotential(normalize=1.0, a=0.5, b=0.1)
    cs = CylSplinePotential.from_potential(pot, nR=60, nz=60)
    ts = numpy.linspace(0.0, 10.0, 101)
    o, oc = Orbit([1.0, 0.1, 1.1, 0.1, 0.1, 0.0]), Orbit([1.0, 0.1, 1.1, 0.1, 0.1, 0.0])
    o.integrate(ts, pot, method="dop853")
    oc.integrate(ts, cs, method="dop853")
    assert numpy.amax(numpy.fabs(as_numpy(o.R(ts) - oc.R(ts)))) < 1e-5
    assert numpy.amax(numpy.fabs(as_numpy(o.z(ts) - oc.z(ts)))) < 1e-5
    assert numpy.amax(numpy.fabs(as_numpy(oc.E(ts) / oc.E(0.0) - 1.0))) < 1e-9
    return None


def test_default():
    cs = CylSplinePotential()
    mn = potential.MiyamotoNagaiPotential(a=0.5, b=0.1)
    _compare(cs, mn, _points(), (1e-6, 1e-4, 1e-2))
    assert cs.OmegaP() == 0
    return None


def _c_potentials():
    kwargs = {"Rmax": 5.0, "zmax": 4.0, "nR": 30, "nz": 30}
    bar = potential.SoftenedNeedleBarPotential(a=0.5, b=0.4, c=0.3, pa=0.4)
    tilted = potential.RotateAndTiltWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(a=0.5, b=0.4),
        inclination=0.3,
        galaxy_pa=0.5,
        offset=[0.05, 0.02, 0.1],
    )
    return [
        CylSplinePotential.from_potential(
            potential.MiyamotoNagaiPotential(a=0.5, b=0.1), amp=1.3, **kwargs
        ),
        CylSplinePotential.from_potential(bar, M=5, normalize=1.0, **kwargs),
        CylSplinePotential.from_potential(tilted, M=4, zsym=False, **kwargs),
    ]


def _rect(o, ts):
    # phi can differ by a multiple of 2pi
    names = ("x", "y", "vx", "vy") + (("z", "vz") if o.dim() == 3 else ())
    return numpy.array([as_numpy(getattr(o, name)(ts)) for name in names])


@pytest.mark.parametrize("which", range(3))
def test_c_potential_and_forces(which):
    # C evaluates the same function as Python, inside and outside of the grid
    # (at phi=0, see below for other azimuths)
    from galpy.potential.interpRZPotential import calc_potential_c

    cs = _c_potentials()[which]
    assert cs.hasC and cs.hasC_dxdv and cs.hasC_dxdv3d and cs.hasC_dens
    R = numpy.array([0.0, 0.01, 0.3, 1.0, 4.9, 5.0, 5.1, 30.0])
    z = numpy.array([-20.0, -3.9, -0.1, 0.0, 0.03, 1.0, 4.0, 4.1, 50.0])
    for func, kwargs in (
        (cs._evaluate, {}),
        (cs._Rforce, {"rforce": True}),
        (cs._zforce, {"zforce": True}),
    ):
        out, err = calc_potential_c(cs, R, z, **kwargs)
        assert err == 0
        ref = as_numpy(cs._amp * func(R[:, None], z[None], phi=0.0))
        assert numpy.amax(numpy.fabs(out - ref)) < 1e-10
    return None


_C_ORBITS = numpy.array(
    [[1.0, 0.1, 0.9, 0.1, 0.1, 0.3], [4.5, 1.3, 0.4, 3.0, 0.8, 2.0]]
)
_C_KWARGS = {"rtol": 1e-10, "atol": 1e-10}


@pytest.mark.parametrize("planar", [False, True])
@pytest.mark.parametrize("which", range(3))
def test_c_orbit(which, planar):
    # Orbits in C are those in Python, also those that leave the grid
    from galpy.orbit import Orbit

    cs = _c_potentials()[which]
    ts = numpy.linspace(0.0, 2.0, 21)
    vv = _C_ORBITS[:, [0, 1, 2, 5]] if planar else _C_ORBITS
    pot = cs.toPlanar() if planar else cs
    o, oc = Orbit(vv), Orbit(vv)
    o.integrate(ts, pot, method="dop853", **_C_KWARGS)
    oc.integrate(ts, pot, method="dop853_c", **_C_KWARGS)
    assert numpy.amax(numpy.fabs(_rect(o, ts) - _rect(oc, ts))) < 1e-7
    assert numpy.amax(as_numpy(oc.R(ts))) > 5.0
    return None


@pytest.mark.parametrize("planar", [False, True])
@pytest.mark.parametrize("which", range(3))
def test_c_orbit_deviations(which, planar):
    # Deviations use the second derivatives, here inside and outside of the grid
    from galpy.orbit import Orbit

    cs = _c_potentials()[which]
    ts = numpy.linspace(0.0, 1.0, 11)
    x = _C_ORBITS[1][[0, 1, 2, 5]] if planar else _C_ORBITS[1]
    pot = cs.toPlanar() if planar else cs
    o, oc = Orbit(x), Orbit(x)
    dx = numpy.linspace(0.1, 1.0, len(x))
    o.integrate_dxdv(dx, ts, pot, method="dop853", **_C_KWARGS)
    oc.integrate_dxdv(dx, ts, pot, method="dop853_c", **_C_KWARGS)
    diff = numpy.fabs(as_numpy(o.getOrbit_dxdv()) - as_numpy(oc.getOrbit_dxdv()))
    assert numpy.amax(diff) < 1e-5
    return None


@pytest.mark.parametrize("which", range(3))
def test_c_density(which):
    # The density in C is used for dynamical friction
    from galpy.orbit import Orbit

    cs = _c_potentials()[which]
    df = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.01, dens=cs, sigmar=lambda r: 0.5
    )
    ts = numpy.linspace(0.0, 2.0, 21)
    o, oc = (Orbit([1.0, 0.1, 0.9, 0.1, 0.1, 0.3]) for _ in range(2))
    o.integrate(ts, cs + df, method="dop853")
    oc.integrate(ts, cs + df, method="dop853_c")
    assert numpy.amax(numpy.fabs(_rect(o, ts) - _rect(oc, ts))) < 1e-6
    if which == 0:
        # and almost along the axis
        o, oc = (Orbit([1e-7, 0.0, 0.0, 0.1, 0.1, 0.0]) for _ in range(2))
        ts = numpy.linspace(0.0, 0.2, 5)
        o.integrate(ts, cs + df, method="dop853")
        oc.integrate(ts, cs + df, method="dop853_c")
        assert numpy.amax(numpy.fabs(as_numpy(o.z(ts) - oc.z(ts)))) < 1e-6
    return None


def test_c_actions():
    from galpy.actionAngle import actionAngleStaeckel

    mn = potential.MiyamotoNagaiPotential(a=0.5, b=0.1)
    cs = CylSplinePotential.from_potential(mn)
    x = (1.0, 0.1, 0.8, 0.1, 0.05)
    js = [
        numpy.array(actionAngleStaeckel(pot=p, delta=0.4, c=c)(*x)).ravel()
        for p, c in ((cs, True), (cs, False), (mn, True))
    ]
    assert numpy.amax(numpy.fabs(js[0] - js[1])) < 1e-6
    assert numpy.amax(numpy.fabs(js[0] - js[2])) < 1e-6
    return None


@pytest.mark.parametrize(
    "pot,kwargs,tols",
    [
        # Miyamoto-Nagai disk
        (potential.MiyamotoNagaiPotential(a=0.5, b=0.05), {}, (1e-6, 1e-5, 1e-3)),
        # triaxial, with a core
        (
            potential.PerfectEllipsoidPotential(a=1.0, b=0.8, c=0.6),
            {"nR": 50, "nz": 50, "M": 9, "Rscale": 0.3, "zscale": 0.3},
            (1e-5, 1e-4, 1e-3),
        ),
        # steep cusp
        (
            potential.DehnenSphericalPotential(a=1.0, alpha=1.5),
            {"Rscale": 0.01, "zscale": 0.01, "nR": 100, "nz": 100},
            (1e-6, 1e-5, 1e-3),
        ),
    ],
    ids=["disk", "triaxial", "cusp"],
)
def test_from_density(pot, kwargs, tols):
    cs = CylSplinePotential.from_density(pot, **kwargs)
    assert cs.isNonAxi == pot.isNonAxi
    _compare(cs, pot, _points(), tols)
    return None


def test_from_density_exponential_disk():
    # The density and the vertical force through a thin disk
    disk = lambda R, z: numpy.exp(-3.0 * R - 80.0 * numpy.fabs(z))
    cs = CylSplinePotential.from_density(disk, zscale=1.0 / 80.0)
    R, z = numpy.array([0.1, 0.5, 1.0]), numpy.array([0.0, 0.01, 0.05])
    true = numpy.exp(-3.0 * R - 80.0 * z)
    assert numpy.all(numpy.fabs(as_numpy(cs.dens(R, z)) / true - 1.0) < 1e-3)
    # Circular velocity of a thin disk (Freeman 1970), thickness is first order
    from scipy.special import i0, i1, k0, k1

    R = numpy.linspace(1.0, 3.0, 5)
    y = 1.5 * R
    vc2 = numpy.pi * (2.0 / 80.0) * 3.0 * R**2
    vc2 *= i0(y) * k0(y) - i1(y) * k1(y)
    assert numpy.all(numpy.fabs(-R * as_numpy(cs.Rforce(R, 0.0)) / vc2 - 1.0) < 0.05)
    # Mass and quadrupole
    far = -2.0 * numpy.pi / 9.0 / 40.0 / 90.0 * (1.0 + 1.0 / 6.0 / 90.0**2)
    assert numpy.fabs(cs(90.0, 0.0) / far - 1.0) < 1e-6
    return None


def test_from_density_not_symmetric():
    # Miyamoto-Nagai disk that is tilted and not centered at the origin
    mn = potential.MiyamotoNagaiPotential(a=0.3, b=0.3)

    def shifted(func):
        def out(R, z, phi):
            x, y = R * numpy.cos(phi) - 0.1, R * numpy.sin(phi)
            c, s = numpy.cos(0.4), numpy.sin(0.4)
            z = z - 0.05
            return func(numpy.hypot(c * x + s * z, y), c * z - s * x)

        return out

    cs = CylSplinePotential.from_density(
        shifted(mn.dens), zsym=False, M=9, nR=50, nz=50
    )
    R, z, phi = _points()
    true = shifted(mn)(R, z, phi)
    assert numpy.all(
        numpy.fabs(as_numpy(cs(R, z, phi=phi)) / as_numpy(true) - 1.0) < 1e-3
    )
    return None


def test_from_density_inputs():
    # Function of r, only for scalars; time dependence; isothermal halo
    kwargs = {"nR": 10, "nz": 10, "Rmax": 10.0, "zmax": 10.0}
    R, z = numpy.array([0.5, 1.0, 5.0]), numpy.array([0.1, 1.0, 0.0])
    ref = CylSplinePotential.from_density(
        lambda R, z: 0.3 * (1.0 + R**2 + z**2) ** -2.5, **kwargs
    )
    scalar = CylSplinePotential.from_density(
        lambda r: 0.3 * (1.0 + r**2) ** -2.5 if r > 0.0 else 0.3, **kwargs
    )
    timedep = CylSplinePotential.from_density(
        lambda R, z, t=0.0: 0.1 * t * (1.0 + R**2 + z**2) ** -2.5, t=3.0, **kwargs
    )
    for cs in (scalar, timedep):
        assert not cs.isNonAxi
        assert numpy.allclose(cs(R, z), ref(R, z), rtol=1e-12, atol=0.0)
    # The potential of a mass distribution with infinite mass is not zero at infinity
    lp = potential.LogarithmicHaloPotential(core=0.5)
    cs = CylSplinePotential.from_density(lp)
    assert numpy.allclose(cs.Rforce(R, z), lp.Rforce(R, z), rtol=1e-4, atol=0.0)
    with pytest.raises(ValueError, match="finite"):
        CylSplinePotential.from_density(lambda R, z: numpy.nan * R, **kwargs)
    return None


def test_from_density_units():
    units = pytest.importorskip("astropy.units")
    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    unit = 0.3 * conversion.dens_in_msolpc3(vo, ro) * units.Msun / units.pc**3
    withunits = CylSplinePotential.from_density(
        lambda R, z: unit * (1.0 + R**2 + z**2) ** -2.5,
        nR=10,
        nz=10,
        Rmax=10.0 * ro * units.kpc,
        zmax=10.0 * ro * units.kpc,
        ro=ro,
        vo=vo,
    )
    ref = CylSplinePotential.from_density(
        lambda R, z: 0.3 * (1.0 + R**2 + z**2) ** -2.5,
        nR=10,
        nz=10,
        Rmax=10.0,
        zmax=10.0,
    )
    R, z = numpy.array([0.5, 1.0, 5.0]), numpy.array([0.1, 1.0, 0.0])
    assert withunits._roSet and withunits._voSet
    assert numpy.allclose(
        withunits(R, z, use_physical=False), ref(R, z), rtol=1e-8, atol=0.0
    )
    return None


def test_few_harmonics_of_a_bar():
    # The first harmonics do not depend on how many are computed; with M=1, the potential
    # is that of the density averaged over azimuth
    def dens(R, z, phi):
        y2 = 4.0 * numpy.sin(phi) ** 2
        return numpy.exp(
            -3.0 * numpy.sqrt(R**2 * (numpy.cos(phi) ** 2 + y2) + z**2 + 0.01)
        )

    bar = potential.SoftenedNeedleBarPotential(a=1.0, b=0.3, c=0.2, pa=0.0)
    R, z = numpy.array([0.1, 0.5, 1.0, 3.0]), numpy.array([0.0, 0.2, 0.1, 1.0])
    phis = numpy.arange(8) * numpy.pi / 4.0
    for func, arg in (
        (CylSplinePotential.from_density, dens),
        (CylSplinePotential.from_potential, bar),
    ):
        full = func(arg, M=13, phi_order=64)
        mean = numpy.mean([full.Rforce(R, z, phi=p) for p in phis], axis=0)
        for kwargs in ({}, {"phi_order": 64}, {"phisym": True}):
            one = func(arg, M=1, **kwargs)
            assert numpy.allclose(one.Rforce(R, z), mean, rtol=2e-3)
        two = func(arg, M=3).Rforce(R, z, phi=0.3)
        assert numpy.allclose(
            two, func(arg, M=3, phi_order=64).Rforce(R, z, phi=0.3), rtol=1e-3
        )
    # phi_order is not needed for an axisymmetric function
    mn = potential.MiyamotoNagaiPotential(a=0.5, b=0.1)
    assert numpy.allclose(
        CylSplinePotential.from_potential(mn, M=1, phi_order=8).Rforce(R, z),
        CylSplinePotential.from_potential(mn).Rforce(R, z),
        rtol=1e-12,
    )
    return None


def test_flat_grid():
    # The potential outside of a grid that is much wider than it is high cannot be
    # represented: this warns, and a high grid has the right mass far away
    dens = potential.DoubleExponentialDiskPotential(amp=1.0, hr=0.3, hz=0.04)
    mass = 4.0 * numpy.pi * 0.3**2.0 * 0.04
    kwargs = {"Rmax": 10.0, "Rscale": 0.1, "zscale": 0.04}
    with pytest.warns(galpyWarning, match="outside of its grid differs"):
        CylSplinePotential.from_density(dens, zmax=0.2, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("error", galpyWarning)
        pot = CylSplinePotential.from_density(dens, zmax=10.0, **kwargs)
    numpy.testing.assert_allclose(
        -(30.0**2.0) * as_numpy(pot.Rforce(30.0, 0.0)), mass, rtol=2e-3
    )

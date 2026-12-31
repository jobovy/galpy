# Tests of dynamical friction implementation
import sys

import pytest
from conftest import _ic_on_backend, _inbackend_method

from galpy.backend import as_numpy

PY3 = sys.version > "3"
PY_GE_314 = sys.version_info >= (3, 14)
import numpy

from galpy import potential
from galpy.util import galpyWarning


def test_ChandrasekharDynamicalFrictionForce_constLambda():
    # Test that the ChandrasekharDynamicalFrictionForce with constant Lambda
    # agrees with analytical solutions for circular orbits:
    # assuming that a mass remains on a circular orbit in an isothermal halo
    # with velocity dispersion sigma and for constant Lambda:
    # r_final^2 - r_initial^2 = -0.604 ln(Lambda) GM/sigma t
    # (e.g., B&T08, p. 648)
    from galpy.orbit import Orbit
    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    # Parameters
    GMs = 10.0**9.0 / conversion.mass_in_msol(vo, ro)
    const_lnLambda = 7.0
    r_init = 2.0
    dt = 2.0 / conversion.time_in_Gyr(vo, ro)
    # Compute
    lp = potential.LogarithmicHaloPotential(normalize=1.0, q=1.0)
    cdfc = potential.ChandrasekharDynamicalFrictionForce(
        GMs=GMs, const_lnLambda=const_lnLambda, dens=lp
    )  # don't provide sigmar, so it gets computed using galpy.df.jeans
    o = Orbit([r_init, 0.0, 1.0, 0.0, 0.0, 0.0])
    ts = numpy.linspace(0.0, dt, 1001)
    o.integrate(ts, lp + cdfc, method="odeint")
    r_pred = numpy.sqrt(
        o.r() ** 2.0 - 0.604 * const_lnLambda * GMs * numpy.sqrt(2.0) * dt
    )
    assert numpy.fabs(r_pred - o.r(ts[-1])) < 0.01, (
        "ChandrasekharDynamicalFrictionForce with constant lnLambda for circular orbits does not agree with analytical prediction"
    )
    return None


def test_ChandrasekharDynamicalFrictionForce_varLambda():
    # Test that dynamical friction with variable Lambda for small r ranges
    # gives ~ the same result as using a constant Lambda that is the mean of
    # the variable lambda
    # Also tests that giving an axisymmetric combined potential for the
    # density works
    from galpy.orbit import Orbit
    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    # Parameters
    GMs = 10.0**9.0 / conversion.mass_in_msol(vo, ro)
    r_init = 3.0
    dt = 2.0 / conversion.time_in_Gyr(vo, ro)
    # Compute evolution with variable ln Lambda
    cdf = potential.ChandrasekharDynamicalFrictionForce(
        GMs=GMs,
        rhm=0.125,
        dens=potential.MWPotential2014,
        sigmar=lambda r: 1.0 / numpy.sqrt(2.0),
    )
    o = Orbit([r_init, 0.0, 1.0, 0.0, 0.0, 0.0])
    ts = numpy.linspace(0.0, dt, 1001)
    o.integrate(ts, potential.MWPotential2014 + cdf, method="odeint")
    lnLs = numpy.array(
        [
            cdf.lnLambda(r, v)
            for (r, v) in zip(
                o.r(ts), numpy.sqrt(o.vx(ts) ** 2.0 + o.vy(ts) ** 2.0 + o.vz(ts) ** 2.0)
            )
        ]
    )
    cdfc = potential.ChandrasekharDynamicalFrictionForce(
        GMs=GMs,
        rhm=0.125,
        const_lnLambda=numpy.mean(lnLs),
        dens=potential.MWPotential2014,
        sigmar=lambda r: 1.0 / numpy.sqrt(2.0),
    )
    oc = o()
    oc.integrate(ts, potential.MWPotential2014 + cdfc, method="odeint")
    assert numpy.fabs(oc.r(ts[-1]) - o.r(ts[-1])) < 0.05, (
        "ChandrasekharDynamicalFrictionForce with variable lnLambda for a short radial range is not close to the calculation using a constant lnLambda"
    )
    return None


def test_ChandrasekharDynamicalFrictionForce_evaloutsideminrmaxr():
    # Test that dynamical friction returns the expected force when evaluating
    # outside of the [minr,maxr] range over which sigmar is interpolated:
    # 0 at r < minr
    # using sigmar(r) for r > maxr
    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    # Parameters
    GMs = 10.0**9.0 / conversion.mass_in_msol(vo, ro)
    # Compute evolution with variable ln Lambda
    sigmar = lambda r: 1.0 / r
    cdf = potential.ChandrasekharDynamicalFrictionForce(
        GMs=GMs,
        rhm=0.125,
        dens=potential.MWPotential2014,
        sigmar=sigmar,
        minr=0.5,
        maxr=2.0,
    )
    # cdf 2 for checking r > maxr of cdf
    cdf2 = potential.ChandrasekharDynamicalFrictionForce(
        GMs=GMs,
        rhm=0.125,
        dens=potential.MWPotential2014,
        sigmar=sigmar,
        minr=0.5,
        maxr=4.0,
    )
    v = [0.1, 0.0, 0.0]
    # r < minr
    assert numpy.fabs(cdf.Rforce(0.1, 0.0, v=v)) < 1e-16, (
        "potential.ChandrasekharDynamicalFrictionForce at r < minr not equal to zero"
    )
    assert numpy.fabs(cdf.zforce(0.1, 0.0, v=v)) < 1e-16, (
        "potential.ChandrasekharDynamicalFrictionForce at r < minr not equal to zero"
    )
    # r > maxr
    assert numpy.fabs(cdf.Rforce(3.0, 0.0, v=v) - cdf2.Rforce(3.0, 0.0, v=v)) < 1e-10, (
        "potential.ChandrasekharDynamicalFrictionForce at r > maxr not as expected"
    )
    assert numpy.fabs(cdf.zforce(3.0, 0.0, v=v) - cdf2.zforce(3.0, 0.0, v=v)) < 1e-10, (
        "potential.ChandrasekharDynamicalFrictionForce at r > maxr not as expected"
    )
    return None


def test_ChandrasekharDynamicalFrictionForce_pickling():
    # Test that ChandrasekharDynamicalFrictionForce objects can/cannot be
    # pickled as expected
    import pickle

    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    # Parameters
    GMs = 10.0**9.0 / conversion.mass_in_msol(vo, ro)
    # sigmar internally computed, should be able to be pickled
    # Compute evolution with variable ln Lambda
    cdf = potential.ChandrasekharDynamicalFrictionForce(
        GMs=GMs, rhm=0.125, dens=potential.MWPotential2014, minr=0.5, maxr=2.0
    )
    pickled = pickle.dumps(cdf)
    cdfu = pickle.loads(pickled)
    # Test a few values
    assert (
        numpy.fabs(
            cdf.Rforce(1.0, 0.2, v=[1.0, 1.0, 0.0])
            - cdfu.Rforce(1.0, 0.2, v=[1.0, 1.0, 0.0])
        )
        < 1e-10
    ), (
        "Pickling of ChandrasekharDynamicalFrictionForce object does not work as expected"
    )
    assert (
        numpy.fabs(
            cdf.zforce(2.0, -0.2, v=[1.0, 1.0, 0.0])
            - cdfu.zforce(2.0, -0.2, v=[1.0, 1.0, 0.0])
        )
        < 1e-10
    ), (
        "Pickling of ChandrasekharDynamicalFrictionForce object does not work as expected"
    )
    # Not providing dens = Logarithmic should also work
    cdf = potential.ChandrasekharDynamicalFrictionForce(
        GMs=GMs, rhm=0.125, minr=0.5, maxr=2.0
    )
    pickled = pickle.dumps(cdf)
    cdfu = pickle.loads(pickled)
    # Test a few values
    assert (
        numpy.fabs(
            cdf.Rforce(1.0, 0.2, v=[1.0, 1.0, 0.0])
            - cdfu.Rforce(1.0, 0.2, v=[1.0, 1.0, 0.0])
        )
        < 1e-10
    ), (
        "Pickling of ChandrasekharDynamicalFrictionForce object does not work as expected"
    )
    assert (
        numpy.fabs(
            cdf.zforce(2.0, -0.2, v=[1.0, 1.0, 0.0])
            - cdfu.zforce(2.0, -0.2, v=[1.0, 1.0, 0.0])
        )
        < 1e-10
    ), (
        "Pickling of ChandrasekharDynamicalFrictionForce object does not work as expected"
    )

    # Providing sigmar as a lambda function gives AttributeError
    sigmar = lambda r: 1.0 / r
    cdf = potential.ChandrasekharDynamicalFrictionForce(
        GMs=GMs,
        rhm=0.125,
        dens=potential.MWPotential2014,
        sigmar=sigmar,
        minr=0.5,
        maxr=2.0,
    )
    if PY3 and not PY_GE_314:
        with pytest.raises(AttributeError) as excinfo:
            pickled = pickle.dumps(cdf)
    else:
        with pytest.raises(pickle.PicklingError) as excinfo:
            pickled = pickle.dumps(cdf)
    return None


# Test whether dynamical friction in C works (compare to Python, which is
# tested below; put here because a test of many potentials)
def _scf_tdep():
    # Weakly time-dependent, non-axisymmetric SCF (density evaluated in C for the
    # dynamical friction); built here because normalize() is in-place.
    scf = potential.SCFPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            potential.HernquistPotential(normalize=1.0, a=3.5).dens(R, z)
            * (1.0 + 1e-4 * numpy.cos(phi + 1.3 * t))
        ),
        N=10,
        L=3,
        symmetry=None,
        a=3.5,
        tgrid=numpy.linspace(-110.0, 0.0, 12),
    )
    scf.normalize(1.0)
    return scf


def _mwpotential3021():
    import copy

    pot = copy.deepcopy(potential.MWPotential2014)
    pot[2] *= 1.5  # Increase mass by 50%
    return pot


def _mcmillan17():
    from galpy.potential.mwpotentials import McMillan17

    return McMillan17


# One case per potential, not chunks of them: the case id is what a failure -- or a
# backend ledger entry -- names. FACTORIES, not instances: conftest forces the
# backend per TEST, so building a potential at collection time would build it on
# numpy even under --backend jax.
_DYNAMFRIC_POTS = {
    "LogarithmicHaloPotential": lambda: potential.LogarithmicHaloPotential(normalize=1),
    "LogarithmicHaloPotential_nonaxi": lambda: potential.LogarithmicHaloPotential(
        normalize=1.3, q=0.9, b=0.7
    ),
    "NFWPotential": lambda: potential.NFWPotential(normalize=1.0, a=1.5),
    "ExpTruncNFWPotential": lambda: potential.ExpTruncNFWPotential(
        normalize=1.0, a=1.5, rc=10.0
    ),
    "TruncatedNFWPotential": lambda: potential.TruncatedNFWPotential(
        normalize=1.0, a=1.5, rc=10.0, n=2
    ),
    "TruncatedHernquistPotential": lambda: potential.TruncatedHernquistPotential(
        normalize=1.0, a=3.5, rc=10.0
    ),
    "MiyamotoNagaiPotential": lambda: potential.MiyamotoNagaiPotential(
        normalize=0.02, a=10.0, b=10.0
    ),
    "MiyamotoNagaiPotential_a0": lambda: potential.MiyamotoNagaiPotential(
        normalize=0.6, a=0.0, b=3.0
    ),
    "PowerSphericalPotential": lambda: potential.PowerSphericalPotential(
        alpha=2.3, normalize=2.0
    ),
    "DehnenSphericalPotential": lambda: potential.DehnenSphericalPotential(
        normalize=4.0, alpha=1.2
    ),
    "DehnenCoreSphericalPotential": lambda: potential.DehnenCoreSphericalPotential(
        normalize=4.0
    ),
    "HernquistPotential": lambda: potential.HernquistPotential(normalize=1.0, a=3.5),
    "JaffePotential": lambda: potential.JaffePotential(normalize=1.0, a=20.5),
    "DoubleExponentialDiskPotential": lambda: potential.DoubleExponentialDiskPotential(
        normalize=0.2, hr=3.0, hz=0.6
    ),
    "FlattenedPowerPotential": lambda: potential.FlattenedPowerPotential(normalize=3.0),
    "FlattenedPowerPotential_alpha0": lambda: potential.FlattenedPowerPotential(
        normalize=3.0, alpha=0
    ),
    "IsochronePotential": lambda: potential.IsochronePotential(normalize=2.0),
    "PowerSphericalPotentialwCutoff": lambda: potential.PowerSphericalPotentialwCutoff(
        normalize=0.3, rc=10.0
    ),
    "PlummerPotential": lambda: potential.PlummerPotential(normalize=0.6, b=3.0),
    "PseudoIsothermalPotential": lambda: potential.PseudoIsothermalPotential(
        normalize=0.1, a=3.0
    ),
    "BurkertPotential": lambda: potential.BurkertPotential(normalize=0.2, a=2.5),
    "TriaxialHernquistPotential": lambda: potential.TriaxialHernquistPotential(
        normalize=1.0, a=3.5, b=0.8, c=0.9
    ),
    "TriaxialNFWPotential": lambda: potential.TriaxialNFWPotential(
        normalize=1.0, a=1.5, b=0.8, c=0.9
    ),
    "TriaxialJaffePotential": lambda: potential.TriaxialJaffePotential(
        normalize=1.0, a=20.5, b=0.8, c=1.4
    ),
    "PerfectEllipsoidPotential": lambda: potential.PerfectEllipsoidPotential(
        normalize=0.3, a=3.0, b=0.7, c=1.5
    ),
    "PerfectEllipsoidPotential_rotated": lambda: potential.PerfectEllipsoidPotential(
        normalize=0.3, a=3.0, b=0.7, c=1.5, pa=3.0, zvec=[0.0, 1.0, 0.0]
    ),
    "HomogeneousSpherePotential": lambda: potential.HomogeneousSpherePotential(
        normalize=0.02, R=82.0 / 8
    ),
    "interpSphericalPotential": lambda: potential.interpSphericalPotential(
        rforce=potential.HomogeneousSpherePotential(normalize=0.02, R=82.0 / 8.0),
        rgrid=numpy.linspace(0.0, 82.0 / 8.0, 201),
    ),
    "TriaxialGaussianPotential": lambda: potential.TriaxialGaussianPotential(
        normalize=0.03, sigma=4.0, b=0.8, c=1.5, pa=3.0, zvec=[1.0, 0.0, 0.0]
    ),
    "SCFPotential_hernquist": lambda: potential.SCFPotential(
        Acos=numpy.array([[[1.0]]]),
        normalize=1.0,
        a=3.5,  # same as Hernquist
    ),
    "SCFPotential_nonaxi": lambda: potential.SCFPotential(
        Acos=numpy.array([[[1.0, 0.0], [0.3, 0.0]]]),  # nonaxi
        Asin=numpy.array([[[0.0, 0.0], [1e-1, 0.0]]]),
        normalize=1.0,
        a=3.5,
    ),
    "SCFPotential_tdep_nonaxi": lambda: _scf_tdep(),
    "EinastoPotential": lambda: potential.EinastoPotential(normalize=1.0, h=2.2),
    "TwoPowerSphericalPotential": lambda: potential.TwoPowerSphericalPotential(
        normalize=1.0, alpha=1.5, beta=3.5
    ),
    "MultipoleExpansionPotential_spherical": lambda: (
        potential.MultipoleExpansionPotential.from_density(
            dens=potential.HernquistPotential(normalize=1.0, a=3.5),
            symmetry="spherical",
            normalize=1.0,
        )
    ),
    "MultipoleExpansionPotential_nonaxi": lambda: (
        potential.MultipoleExpansionPotential.from_density(
            dens=lambda R, z, phi: (
                potential.HernquistPotential(normalize=1.0, a=3.5).dens(R, z)
                * (1 + 0.01 * (numpy.cos(phi) + numpy.sin(phi)))
            ),
            L=2,
            normalize=1.0,
        )
    ),
    "MultipoleExpansionPotential_outofbounds": lambda: (
        potential.MultipoleExpansionPotential.from_density(
            dens=potential.HernquistPotential(normalize=1.0, a=3.5),
            symmetry="spherical",
            amp=2.5,
            rgrid=numpy.geomspace(6.0045, 43.3, 201),
        )
    ),
    "MWPotential3021": lambda: _mwpotential3021(),
    "McMillan17": lambda: _mcmillan17(),
}


@pytest.mark.parametrize("potid", list(_DYNAMFRIC_POTS))
def test_dynamfric_c(potid):
    from galpy.orbit import Orbit
    from galpy.potential.Potential import _check_c

    # Basic parameters for the test
    times = numpy.linspace(0.0, -100.0, 1001)  # ~3 Gyr at the Solar circle
    integrator = "dop853_c"
    # Second arm: on numpy this is the pure-Python integrator, which is the point
    # of the test; under jax it costs ~240 s per potential against 5 s in-backend,
    # for numerics numpy already covers (see conftest._inbackend_method). Measured
    # single-process, dop853 and torchdiffeq are within noise on torch (totals
    # 1028 s vs 1087 s over the whole walk), so torch keeps dop853.
    py_integrator = _inbackend_method("dop853")
    # tolerances in log10
    tol = {}
    tol["default"] = -7.0
    # Following are a little more difficult
    tol["DoubleExponentialDiskPotential"] = -4.5
    tol["TriaxialHernquistPotential"] = -6.0
    tol["TriaxialNFWPotential"] = -6.0
    tol["TriaxialJaffePotential"] = -6.0
    tol["MWPotential3021"] = -6.0
    tol["HomogeneousSpherePotential"] = -6.0
    tol["interpSphericalPotential"] = -6.0  # == HomogeneousSpherePotential
    tol["MultipoleExpansionPotential"] = -6.0
    tol["McMillan17"] = -6.0
    p = _DYNAMFRIC_POTS[potid]()
    if not _check_c(p, dens=True):  # dynamical friction is not in C without it
        pytest.skip(f"{potid} has no C density, so C dynamical friction is unavailable")
    pname = type(p).__name__
    if pname == "CompositePotential" or pname == "list":
        if (
            isinstance(p[0], potential.PowerSphericalPotentialwCutoff)
            and len(p) > 1
            and isinstance(p[1], potential.MiyamotoNagaiPotential)
            and len(p) > 2
            and isinstance(p[2], potential.NFWPotential)
        ):
            pname = "MWPotential3021"  # Must be!
        else:
            pname = "McMillan17"
    # print(pname)
    if pname in list(tol.keys()):
        ttol = tol[pname]
    else:
        ttol = tol["default"]
    # Setup orbit, ~ LMC
    o = Orbit(
        [5.13200034, 1.08033051, 0.23323391, -3.48068653, 0.94950884, -1.54626091]
    )
    # Setup dynamical friction object
    if pname == "McMillan17":
        cdf = potential.ChandrasekharDynamicalFrictionForce(
            GMs=0.5553870441722593, rhm=5.0 / 8.0, dens=p, maxr=500.0 / 8, nr=101
        )
        ttimes = numpy.linspace(0.0, -30.0, 1001)  # ~1 Gyr at the Solar circle
    elif (
        pname == "MultipoleExpansionPotential" and p._rgrid[0] > 1.0
    ):  # Special one to test r out-of-bounds, needs some hacking to work
        cdf_tmp = potential.ChandrasekharDynamicalFrictionForce(
            GMs=0.5553870441722593,
            rhm=5.0 / 8.0,
            dens=potential.MultipoleExpansionPotential.from_density(
                dens=potential.HernquistPotential(normalize=1.0, a=3.5),
                symmetry="spherical",
                normalize=1.0,
                rgrid=numpy.geomspace(1e-3, 500.0 / 8.0, 201),
            ),
            maxr=500.0 / 8,
            nr=101,
        )
        cdf = potential.ChandrasekharDynamicalFrictionForce(
            GMs=0.5553870441722593,
            rhm=5.0 / 8.0,
            dens=p,
            # minr=5.7,
            # maxr=25.0,
            maxr=500.0 / 8,
            nr=101,
            sigmar=cdf_tmp.sigmar_orig,
        )
        ttimes = times
        # This is a more difficult test, because of the r out-of-bounds issue
        ttol = -2.0
    else:
        cdf = potential.ChandrasekharDynamicalFrictionForce(
            GMs=0.5553870441722593, rhm=5.0 / 8.0, dens=p, maxr=500.0 / 8, nr=201
        )
        ttimes = times
    # Integrate in C
    o.integrate(ttimes, p + cdf, method=integrator)
    # Integrate in Python (numpy) / in-backend (jax, torch)
    op = o() if py_integrator == "dop853" else Orbit(_ic_on_backend(o))
    op.integrate(ttimes, p + cdf, method=py_integrator)
    # Compare r (most important)
    assert numpy.amax(numpy.fabs(as_numpy(o.r(ttimes) - op.r(ttimes)))) < 10**ttol, (
        f"Dynamical friction in C does not agree with dynamical friction in Python for potential {pname}"
    )
    return None


# Test that r < minr in ChandrasekharDynamFric works properly
def test_dynamfric_c_disk_with_hole():
    # The density of an exponential disk with a central hole in C
    from galpy.orbit import Orbit

    Rhole, h, hz = 1.0, 2.0, 0.5

    def dens(R, z):
        with numpy.errstate(divide="ignore"):
            return (
                numpy.exp(-numpy.divide(Rhole, R) - R / h - numpy.fabs(z) / hz)
                / 2.0
                / hz
            )

    pot = potential.HernquistPotential(
        normalize=0.7, a=3.5
    ) + potential.DiskSCFPotential(
        dens=dens,
        Sigma={"type": "expwhole", "h": h, "amp": 1.0, "Rhole": Rhole},
        hz={"type": "exp", "h": hz},
        a=2.0,
        N=5,
        L=5,
        normalize=0.3,
    )
    cdf = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.5, rhm=5.0 / 8.0, dens=pot, maxr=20.0, nr=101
    )
    ts = numpy.linspace(0.0, 2.0, 21)
    o = Orbit([2.0, 0.1, 0.9, 0.3, 0.2, 0.0])
    o.integrate(ts, pot + cdf, method="dop853_c")
    op = o()
    op.integrate(ts, pot + cdf, method="dop853")
    nofric = o()
    nofric.integrate(ts, pot, method="dop853_c")
    assert abs(nofric.r(ts[-1]) - op.r(ts[-1])) > 1e-3, (
        "Dynamical friction has no effect on the orbit"
    )
    for c in ["R", "z", "vR", "vz", "vT"]:
        assert abs(getattr(o, c)(ts) - getattr(op, c)(ts)).max() < 1e-7, (
            f"Dynamical friction in C does not agree with Python for a disk with a hole for {c}"
        )
    return None


def test_dynamfric_c_minr():
    from galpy.orbit import Orbit

    times = numpy.linspace(0.0, -100.0, 1001)  # ~3 Gyr at the Solar circle
    integrator = "dop853_c"
    pot = potential.LogarithmicHaloPotential(normalize=1)
    # Setup orbit, ~ LMC
    o = Orbit(
        [5.13200034, 1.08033051, 0.23323391, -3.48068653, 0.94950884, -1.54626091]
    )
    # Setup dynamical friction object, with minr = 130 st always 0 for this orbit
    cdf = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.5553870441722593,
        rhm=5.0 / 8.0,
        dens=pot,
        minr=130.0 / 8.0,
        maxr=500.0 / 8,
    )
    # Integrate in C with dynamical friction
    o.integrate(times, pot + cdf, method=integrator)
    # Integrate in C without dynamical friction
    op = o()
    op.integrate(times, pot, method=integrator)
    # Compare r (most important)
    assert numpy.amax(numpy.fabs(as_numpy(o.r(times) - op.r(times)))) < 10**-8.0, (
        "Dynamical friction in C does not properly use minr"
    )
    return None


# Test that when an orbit reaches r < minr, a warning is raised to alert the user
def test_dynamfric_c_minr_warning():
    from galpy.orbit import Orbit

    times = numpy.linspace(0.0, 100.0, 1001)  # ~3 Gyr at the Solar circle
    integrator = "dop853_c"
    pot = potential.LogarithmicHaloPotential(normalize=1)
    # Setup orbit
    o = Orbit()
    # Setup dynamical friction object, with minr = 1, should thus reach it
    cdf = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.5553870441722593, rhm=5.0 / 8.0, dens=pot, minr=1.0
    )
    # Integrate, should raise warning
    with pytest.warns(galpyWarning) as record:
        o.integrate(times, pot + cdf, method=integrator)
    raisedWarning = False
    for rec in record:
        # check that the message matches
        raisedWarning += (
            str(rec.message.args[0])
            == "Orbit integration with ChandrasekharDynamicalFrictionForce entered domain where r < minr and ChandrasekharDynamicalFrictionForce is turned off; initialize ChandrasekharDynamicalFrictionForce with a smaller minr to avoid this if you wish (but note that you want to turn it off close to the center for an object that sinks all the way to r=0, to avoid numerical instabilities)"
        )
    assert raisedWarning, (
        "Integrating an orbit that goes to r < minr with dynamical friction should have raised a warning, but didn't"
    )
    return None


# The three force components are queried with identical arguments inside a single
# equation-of-motion evaluation, so the friction factor -- and the host-density
# evaluation behind it -- must be computed ONCE per step, not three times. The
# hash that guards that was computed and compared but never stored, so
# _force_hash stayed None and the cache never hit. Nothing tested it, which is
# exactly why a dead cache stayed invisible: the values are right either way.
def test_ChandrasekharDynamicalFrictionForce_sigmar_interpolation():
    # sigma_r is tabulated in log r: accurate at small r, where it varies fastest
    # (a linear grid was ~20-60% off at r < 0.03 for the default maxr)
    from galpy.df import jeans

    rs = numpy.geomspace(2e-4, 20.0, 31)
    for pot in [
        potential.MWPotential2014,
        potential.HernquistPotential(amp=2.0, a=1.0),
        potential.NFWPotential(amp=2.0, a=2.0),
    ]:
        cdf = potential.ChandrasekharDynamicalFrictionForce(GMs=0.01, dens=pot)
        exact = numpy.array(
            [jeans.sigmar(pot, r, beta=0.0, use_physical=False) for r in rs]
        )
        assert numpy.amax(numpy.fabs(cdf.sigmar(rs) / exact - 1.0)) < 1e-6, (
            "ChandrasekharDynamicalFrictionForce's interpolated sigma_r is inaccurate"
        )
    return None


def test_dynamfric_c_python_agree_sinking():
    # C and Python evaluate the same natural cubic spline of sigma_r, so an orbit
    # sinking to the center agrees (they differed by ~20% in r at r ~ 0.003)
    from galpy.orbit import Orbit

    cdf = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.008, rhm=0.0, dens=potential.MWPotential2014, maxr=10.0
    )
    ts = numpy.linspace(0.0, 10.0, 1001)
    oc = Orbit([1.0, 0.1, 1.1, 0.0, 0.05, 0.0])
    op = oc()
    oc.integrate(ts, potential.MWPotential2014 + cdf, method="dop853_c")
    op.integrate(ts, potential.MWPotential2014 + cdf, method="dop853")
    from galpy.backend import as_numpy

    assert as_numpy(oc.r(ts[-1])) < 0.005, "Test orbit does not sink to small r"
    assert (
        numpy.amax(numpy.fabs(as_numpy(oc.r(ts)) / as_numpy(op.r(ts)) - 1.0)) < 1e-8
    ), "Dynamical friction in C and Python disagree for an orbit sinking to small r"
    return None


def test_dynamfric_c_planar():
    # Planar orbits with dynamical friction are integrated in C through the
    # 3D C implementation in the plane (velocity-dependent): the same orbit as
    # the 3D one in the plane (whose C friction is checked against Python
    # above); also for FDM dynamical friction, which inherits it
    import warnings

    from galpy.orbit import Orbit

    # (to t = 2, while the orbit sinks from R = 1.2 to 0.64: closer to the
    # center, the two integrations drift apart faster than the planar force)
    ts = numpy.linspace(0.0, 2.0, 41)
    for df in (
        potential.ChandrasekharDynamicalFrictionForce(
            GMs=0.5553870441722593, rhm=5.0 / 8.0, dens=potential.MWPotential2014
        ),
        potential.FDMDynamicalFrictionForce(
            GMs=0.5553870441722593, rhm=5.0 / 8.0, dens=potential.MWPotential2014
        ),
    ):
        op = Orbit([1.2, 0.1, 1.0, 0.3])
        o3 = Orbit([1.2, 0.1, 1.0, 0.0, 0.0, 0.3])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            op.integrate(ts, potential.MWPotential2014 + df, method="dop853_c")
        assert not any("Cannot use C" in str(x.message) for x in w), (
            "Planar orbits with dynamical friction are not integrated in C"
        )
        o3.integrate(ts, potential.MWPotential2014 + df, method="dop853_c")
        assert as_numpy(op.R(ts[-1])) < 0.6 * as_numpy(op.R(0.0)), (
            "Test orbit does not sink"
        )
        for c in ("x", "y", "vx", "vy"):
            assert (
                numpy.amax(
                    numpy.fabs(
                        as_numpy(getattr(op, c)(ts)) - as_numpy(getattr(o3, c)(ts))
                    )
                )
                < 1e-8
            ), (
                "A planar orbit with dynamical friction in C is not the 3D orbit in the plane"
            )
    return None


def test_dynamfric_force_factor_computed_once_per_step():
    from galpy.orbit import Orbit

    pot = potential.LogarithmicHaloPotential(normalize=1.0)
    cdf = potential.ChandrasekharDynamicalFrictionForce(GMs=0.01, dens=pot)
    counts = {"calc": 0, "Rforce": 0}
    orig_calc, orig_Rforce = cdf._calc_force, cdf._Rforce

    def counted_calc(*args, **kwargs):
        counts["calc"] += 1
        return orig_calc(*args, **kwargs)

    def counted_Rforce(*args, **kwargs):
        counts["Rforce"] += 1
        return orig_Rforce(*args, **kwargs)

    cdf._calc_force, cdf._Rforce = counted_calc, counted_Rforce
    o = Orbit([1.0, 0.1, 1.1, 0.1, 0.1, 0.0])
    o.integrate(numpy.linspace(0.0, 2.0, 21), pot + cdf, method="dop853")
    assert counts["Rforce"] > 100, (
        "the integration did not exercise the friction force, so this test cannot "
        "say anything about its cache"
    )
    assert counts["calc"] == counts["Rforce"], (
        "the friction factor is computed %d times for %d equation-of-motion "
        "evaluations; the (R,phi,z,v,t) cache is not hitting"
        % (counts["calc"], counts["Rforce"])
    )
    return None

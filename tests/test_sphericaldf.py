# Tests of spherical distribution functions
import platform

from galpy.util._optional_deps import _JAX_LOADED

WIN32 = platform.system() == "Windows"
if _JAX_LOADED:  # Enable 64bit for JAX
    from jax import config

    config.update("jax_enable_x64", True)
import numpy
import pytest
from scipy import integrate, special

from galpy import potential
from galpy.backend import as_numpy, get_namespace, use
from galpy.df import (
    constantbetadf,
    constantbetaHernquistdf,
    constantbetaPowerLawdf,
    eddingtondf,
    isotropicHernquistdf,
    isotropicNFWdf,
    isotropicPlummerdf,
    isotropicPowerLawdf,
    jeans,
    kingdf,
    osipkovmerrittdf,
    osipkovmerrittHernquistdf,
    osipkovmerrittNFWdf,
    osipkovmerrittPowerLawdf,
)
from galpy.util import galpyWarning


############################# ISOTROPIC HERNQUIST DF ##########################
# Note that we use the Hernquist case to check a bunch of code in the
# sphericaldf realm that doesn't need to be checked for each new spherical DF
def test_isotropic_hernquist_dens_spherically_symmetric():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    numpy.random.seed(10)
    samp = dfh.sample(n=100000)
    # Check spherical symmetry for different harmonics l,m
    tol = 1e-2
    check_spherical_symmetry(samp, 0, 0, tol)
    check_spherical_symmetry(samp, 1, 0, tol)
    check_spherical_symmetry(samp, 1, -1, tol)
    check_spherical_symmetry(samp, 1, 1, tol)
    check_spherical_symmetry(samp, 2, 0, tol)
    check_spherical_symmetry(samp, 2, -1, tol)
    check_spherical_symmetry(samp, 2, -2, tol)
    check_spherical_symmetry(samp, 2, 1, tol)
    check_spherical_symmetry(samp, 2, 2, tol)
    # and some higher order ones
    check_spherical_symmetry(samp, 3, 1, tol)
    check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_isotropic_hernquist_dens_massprofile():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    numpy.random.seed(10)
    samp = dfh.sample(n=100000)
    tol = 5 * 1e-3
    check_spherical_massprofile(
        samp,
        lambda r: (
            pot.mass(r)
            / pot.mass(
                numpy.amax(as_numpy(samp.r())),
            )
        ),
        tol,
        skip=1000,
    )
    return None


def test_isotropic_hernquist_singler_is_atsingler():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    numpy.random.seed(10)
    samp = dfh.sample(R=1.3, z=0.0, n=100000)
    assert numpy.all(numpy.fabs(as_numpy(samp.r()) - 1.3) < 1e-8), (
        "Sampling a spherical distribution function at a single r does not produce orbits at a single r"
    )
    return None


def test_isotropic_hernquist_singler_is_atrandomphi():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    numpy.random.seed(10)
    samp = dfh.sample(R=1.3, z=0.0, n=100000)
    tol = 1e-2
    check_azimuthal_symmetry(samp, 0, tol)
    check_azimuthal_symmetry(samp, 1, tol)
    check_azimuthal_symmetry(samp, 2, tol)
    check_azimuthal_symmetry(samp, 3, tol)
    check_azimuthal_symmetry(samp, 4, tol)
    check_azimuthal_symmetry(samp, 5, tol)
    check_azimuthal_symmetry(samp, 6, tol)
    return None


def test_isotropic_hernquist_singlerphi_is_atsinglephi():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    numpy.random.seed(10)
    samp = dfh.sample(R=1.3, z=0.0, phi=numpy.pi - 0.3, n=100000)
    assert numpy.all(numpy.fabs(as_numpy(samp.phi()) - numpy.pi + 0.3) < 1e-8), (
        "Sampling a spherical distribution function at a single r and phi oes not produce orbits at a single phi"
    )
    return None


def test_isotropic_hernquist_givenr_are_atgivenr():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    numpy.random.seed(10)
    r = numpy.linspace(0.1, 10.0, 1001)
    theta = numpy.random.uniform(size=len(r)) * numpy.pi
    # n should be ignored in the following
    samp = dfh.sample(R=r * numpy.sin(theta), z=r * numpy.cos(theta), n=100000)
    assert len(samp) == len(r), (
        "Length of sample with given r array is not equal to length of r"
    )
    assert numpy.all(numpy.fabs(as_numpy(samp.r()) - r) < 1e-8), (
        "Sampling a spherical distribution function at given r does not produce orbits at these given r"
    )
    assert numpy.all(numpy.fabs(as_numpy(samp.R()) - r * numpy.sin(theta)) < 1e-8), (
        "Sampling a spherical distribution function at given R does not produce orbits at these given R"
    )
    assert numpy.all(numpy.fabs(as_numpy(samp.z()) - r * numpy.cos(theta)) < 1e-8), (
        "Sampling a spherical distribution function at given z does not produce orbits at these given z"
    )
    return None


def test_isotropic_hernquist_dens_massprofile_forcemassinterpolation():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)

    # Remove the inverse cumulative mass function to force its interpolation
    class isotropicHernquistdfNoICMF(isotropicHernquistdf):
        _icmf = property()

    dfh = isotropicHernquistdfNoICMF(pot=pot)
    numpy.random.seed(10)
    samp = dfh.sample(n=100000)
    tol = 5 * 1e-3
    check_spherical_massprofile(
        samp,
        lambda r: (
            pot.mass(r)
            / pot.mass(
                numpy.amax(as_numpy(samp.r())),
            )
        ),
        tol,
        skip=1000,
    )
    return None


def test_isotropic_hernquist_sigmar():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    numpy.random.seed(10)
    samp = dfh.sample(n=300000)
    tol = 0.05
    check_sigmar_against_jeans(
        samp,
        pot,
        tol,
        beta=0.0,
        rmin=pot._scale / 10.0,
        rmax=pot._scale * 10.0,
        bins=31,
    )
    return None


def test_isotropic_hernquist_singler_sigmar():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    numpy.random.seed(10)
    for r in [0.3, 1.3, 2.3]:
        samp = dfh.sample(R=r, z=0.0, n=100000)
        tol = 0.01
        check_sigmar_against_jeans(
            samp, pot, tol, beta=0.0, rmin=r - 0.1, rmax=r + 0.1, bins=1
        )
    return None


def test_isotropic_hernquist_beta():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    numpy.random.seed(10)
    samp = dfh.sample(n=1000000)
    tol = 6 * 1e-2
    check_beta(
        samp,
        pot,
        tol,
        beta=0.0,
        rmin=pot._scale / 10.0,
        rmax=pot._scale * 10.0,
        bins=31,
    )
    return None


def test_isotropic_hernquist_dens_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    tol = 1e-8
    check_dens_directint(
        dfh,
        pot,
        tol,
        lambda r: pot.dens(r, 0),
        rmin=pot._scale / 10.0,
        rmax=pot._scale * 10.0,
        bins=31,
    )
    return None


def test_isotropic_hernquist_meanvr_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    tol = 1e-8
    check_meanvr_directint(
        dfh, pot, tol, beta=0.0, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_hernquist_sigmar_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    tol = 1e-5
    check_sigmar_against_jeans_directint(
        dfh, pot, tol, beta=0.0, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_hernquist_sigmar_directint_forcevmoment():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    tol = 1e-5
    check_sigmar_against_jeans_directint_forcevmoment(
        dfh, pot, tol, beta=0.0, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_hernquist_beta_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    tol = 1e-8
    check_beta_directint(
        dfh, tol, beta=0.0, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_hernquist_energyoutofbounds():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    assert numpy.all(
        numpy.fabs(as_numpy(dfh((numpy.arange(0.1, 10.0, 0.1),)))) < 1e-8
    ), "Evaluating the isotropic Hernquist DF at E > 0 does not give zero"
    assert numpy.all(numpy.fabs(as_numpy(dfh((pot(0, 0) - 1e-4,)))) < 1e-8), (
        "Evaluating the isotropic Hernquist DF at E < -GM/a does not give zero"
    )
    return None


# Check that samples of R,vR,.. are the same as orbit samples
def test_isotropic_hernquist_phasespacesamples_vs_orbitsamples():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    numpy.random.seed(10)
    samp_orbits = dfh.sample(n=1000)
    # Reset seed such that we should get the same
    numpy.random.seed(10)
    samp_RvR = dfh.sample(n=1000, return_orbit=False)
    assert numpy.all(
        numpy.fabs(as_numpy(samp_orbits.R()) - as_numpy(samp_RvR[0])) < 1e-8
    ), (
        "Sampling R,vR,... from spherical DF does not give the same as sampling equivalent orbits"
    )
    assert numpy.all(
        numpy.fabs(as_numpy(samp_orbits.vR()) - as_numpy(samp_RvR[1])) < 1e-8
    ), (
        "Sampling R,vR,... from spherical DF does not give the same as sampling equivalent orbits"
    )
    assert numpy.all(
        numpy.fabs(as_numpy(samp_orbits.vT()) - as_numpy(samp_RvR[2])) < 1e-8
    ), (
        "Sampling R,vR,... from spherical DF does not give the same as sampling equivalent orbits"
    )
    assert numpy.all(
        numpy.fabs(as_numpy(samp_orbits.z()) - as_numpy(samp_RvR[3])) < 1e-8
    ), (
        "Sampling R,vR,... from spherical DF does not give the same as sampling equivalent orbits"
    )
    assert numpy.all(
        numpy.fabs(as_numpy(samp_orbits.vz()) - as_numpy(samp_RvR[4])) < 1e-8
    ), (
        "Sampling R,vR,... from spherical DF does not give the same as sampling equivalent orbits"
    )
    assert numpy.all(
        numpy.fabs(as_numpy(samp_orbits.phi()) - as_numpy(samp_RvR[5])) < 1e-8
    ), (
        "Sampling R,vR,... from spherical DF does not give the same as sampling equivalent orbits"
    )
    return None


def test_isotropic_hernquist_diffcalls():
    from galpy.orbit import Orbit

    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    # R,vR... vs. E
    R, vR, vT, z, vz, phi = 1.1, 0.3, 0.2, 0.9, -0.2, 2.4
    # Calculate E directly
    assert (
        numpy.fabs(
            as_numpy(dfh(R, vR, vT, z, vz, phi))
            - as_numpy(dfh((pot(R, z) + 0.5 * (vR**2.0 + vT**2.0 + vz**2.0),)))
        )
        < 1e-8
    ), (
        "Calling the isotropic Hernquist DF with R,vR,... or E[R,vR,...] does not give the same answer"
    )
    # Also L
    assert (
        numpy.fabs(
            as_numpy(dfh(R, vR, vT, z, vz, phi))
            - as_numpy(
                dfh(
                    (
                        pot(R, z) + 0.5 * (vR**2.0 + vT**2.0 + vz**2.0),
                        numpy.sqrt(
                            numpy.sum(
                                as_numpy(Orbit([R, vR, vT, z, vz, phi]).L() ** 2.0)
                            )
                        ),
                    )
                )
            )
        )
        < 1e-8
    ), (
        "Calling the isotropic Hernquist DF with R,vR,... or E[R,vR,...] does not give the same answer"
    )
    # Also as orbit
    assert (
        numpy.fabs(
            as_numpy(dfh(R, vR, vT, z, vz, phi))
            - as_numpy(dfh(Orbit([R, vR, vT, z, vz, phi])))
        )
        < 1e-8
    ), (
        "Calling the isotropic Hernquist DF with R,vR,... or E[R,vR,...] does not give the same answer"
    )
    return None


# Test that integrating the differential energy distribution dMdE over all energies equals the total mass
def test_isotropic_hernquist_dMdE_integral():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    tol = 1e-8
    check_dMdE_integral(dfh, tol)
    return None


############################# ANISOTROPIC HERNQUIST DF ########################
def test_anisotropic_hernquist_dens_spherically_symmetric():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        # Check spherical symmetry for different harmonics l,m
        tol = 1e-2
        check_spherical_symmetry(samp, 0, 0, tol)
        check_spherical_symmetry(samp, 1, 0, tol)
        check_spherical_symmetry(samp, 1, -1, tol)
        check_spherical_symmetry(samp, 1, 1, tol)
        check_spherical_symmetry(samp, 2, 0, tol)
        check_spherical_symmetry(samp, 2, -1, tol)
        check_spherical_symmetry(samp, 2, -2, tol)
        check_spherical_symmetry(samp, 2, 1, tol)
        check_spherical_symmetry(samp, 2, 2, tol)
        # and some higher order ones
        check_spherical_symmetry(samp, 3, 1, tol)
        check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_anisotropic_hernquist_dens_massprofile():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        tol = 5 * 1e-3
        check_spherical_massprofile(
            samp,
            lambda r: pot.mass(r) / pot.mass(numpy.amax(as_numpy(samp.r()))),
            tol,
            skip=1000,
        )
    return None


def test_anisotropic_hernquist_sigmar():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        numpy.random.seed(10)
        samp = dfh.sample(n=300000)
        tol = 0.05
        check_sigmar_against_jeans(
            samp,
            pot,
            tol,
            beta=beta,
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_anisotropic_hernquist_beta():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        numpy.random.seed(10)
        samp = dfh.sample(n=1000000)
        tol = 8 * 1e-2 * (beta > -0.7) + 0.12 * (beta == -0.7)
        check_beta(
            samp,
            pot,
            tol,
            beta=beta,
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_anisotropic_hernquist_dens_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        # backend float64 quadrature floor is ~6e-7 here; numpy stays tight
        tol = 1e-5 if get_namespace() is not numpy else 1e-7
        check_dens_directint(
            dfh,
            pot,
            tol,
            lambda r: pot.dens(r, 0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_anisotropic_hernquist_meanvr_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        tol = 1e-8
        check_meanvr_directint(
            dfh,
            pot,
            tol,
            beta=beta,
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_anisotropic_hernquist_sigmar_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        tol = 1e-5
        check_sigmar_against_jeans_directint(
            dfh,
            pot,
            tol,
            beta=beta,
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_anisotropic_hernquist_beta_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        tol = 1e-8
        check_beta_directint(
            dfh, tol, beta=beta, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
        )
    return None


# Test that integrating the differential energy distribution dMdE over all energies equals the total mass
def test_anisotropic_hernquist_dMdE_integral():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        # backend float64 dMdE integral floor is ~1.5e-7 here; numpy stays tight
        tol = 1e-5 if get_namespace() is not numpy else 1e-7
        check_dMdE_integral(dfh, tol)
    return None


# Also test the specific case of beta=0.5, where dMdE is particularly easy (An & Evans 2006)
def test_anisotropic_hernquist_dMdE_betap05():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    dfh = constantbetaHernquistdf(pot=pot, beta=0.5)
    tol = 1e-10

    def dMdE_betap05_analytic(E, dfh):
        if not hasattr(dfh, "_rphi"):
            dfh._rphi = dfh._setup_rphi_interpolator()
        rE = as_numpy(dfh._rphi(E))
        return 4.0 * numpy.pi**3.0 * rE**2.0 * as_numpy(dfh.fE(E))

    E = numpy.linspace(0.99 * float(pot(0, 0)), float(pot(numpy.inf, 0)) + 1e-6, 1001)
    assert numpy.all(
        numpy.fabs(as_numpy(dMdE_betap05_analytic(E, dfh)) - as_numpy(dfh.dMdE(E)))
        < tol
    ), (
        "Anisotropic Hernquist DF dMdE for beta=0.5 does not agree with analytic expression"
    )
    return None


def test_anisotropic_hernquist_energyoutofbounds():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        assert numpy.all(
            numpy.fabs(as_numpy(dfh((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
        ), "Evaluating the anisotropic Hernquist DF at E > 0 does not give zero"
        assert numpy.all(numpy.fabs(as_numpy(dfh((pot(0, 0) - 1e-4, 1.1)))) < 1e-8), (
            "Evaluating the anisotropic Hernquist DF at E < -GM/a does not give zero"
        )
    return None


def test_anisotropic_hernquist_diffcalls():
    from galpy.orbit import Orbit

    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-0.7, -0.5, -0.4, 0.0, 0.3, 0.5]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        # R,vR... vs. E
        R, vR, vT, z, vz, phi = 1.1, 0.3, 0.2, 0.9, -0.2, 2.4
        # Calculate E directly and L from Orbit
        assert (
            numpy.fabs(
                as_numpy(dfh(R, vR, vT, z, vz, phi))
                - as_numpy(
                    dfh(
                        (
                            pot(R, z) + 0.5 * (vR**2.0 + vT**2.0 + vz**2.0),
                            numpy.sqrt(
                                numpy.sum(
                                    as_numpy(Orbit([R, vR, vT, z, vz, phi]).L()) ** 2.0
                                )
                            ),
                        )
                    )
                )
            )
            < 1e-8
        ), (
            "Calling the anisotropic Hernquist DF with R,vR,... or E[R,vR,...] does not give the same answer"
        )
        # Also as orbit
        assert (
            numpy.fabs(
                as_numpy(dfh(R, vR, vT, z, vz, phi))
                - as_numpy(dfh(Orbit([R, vR, vT, z, vz, phi])))
            )
            < 1e-8
        ), (
            "Calling the anisotropic Hernquist DF with R,vR,... or E[R,vR,...] does not give the same answer"
        )
    return None


########################### OSIPKOV-MERRITT HERNQUIST DF ######################
def test_osipkovmerritt_hernquist_dens_spherically_symmetric():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [0.3, 2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        # Check spherical symmetry for different harmonics l,m
        tol = 1e-2
        check_spherical_symmetry(samp, 0, 0, tol)
        check_spherical_symmetry(samp, 1, 0, tol)
        check_spherical_symmetry(samp, 1, -1, tol)
        check_spherical_symmetry(samp, 1, 1, tol)
        check_spherical_symmetry(samp, 2, 0, tol)
        check_spherical_symmetry(samp, 2, -1, tol)
        check_spherical_symmetry(samp, 2, -2, tol)
        check_spherical_symmetry(samp, 2, 1, tol)
        check_spherical_symmetry(samp, 2, 2, tol)
        # and some higher order ones
        check_spherical_symmetry(samp, 3, 1, tol)
        check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_osipkovmerritt_hernquist_dens_massprofile():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [0.3, 2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        tol = 5 * 1e-3
        check_spherical_massprofile(
            samp,
            lambda r: pot.mass(r) / pot.mass(numpy.amax(as_numpy(samp.r()))),
            tol,
            skip=1000,
        )
    return None


def test_osipkovmerritt_hernquist_sigmar():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [0.3, 2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        tol = 0.05
        check_sigmar_against_jeans(
            samp,
            pot,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_osipkovmerritt_hernquist_beta():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [0.3, 2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        numpy.random.seed(10)
        samp = dfh.sample(n=1000000)
        tol = 0.06
        check_beta(
            samp,
            pot,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_osipkovmerritt_hernquist_dens_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [0.3, 2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        tol = 1e-5
        check_dens_directint(
            dfh,
            pot,
            tol,
            lambda r: pot.dens(r, 0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=6,
        )
    return None


def test_osipkovmerritt_hernquist_meanvr_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [0.3, 2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        tol = 1e-8
        check_meanvr_directint(
            dfh, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=6
        )
    return None


def test_osipkovmerritt_hernquist_sigmar_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [0.3, 2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        tol = 1e-4
        check_sigmar_against_jeans_directint(
            dfh,
            pot,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=6,
        )
    return None


def test_osipkovmerritt_hernquist_beta_directint():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [0.3, 2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        tol = 1e-8
        check_beta_directint(
            dfh,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=6,
        )
    return None


# Test that the differential energy distribution approaches the isotropic one at
# E=Emin and the radial one at E=Emax
def test_osipkovmerritt_hernquist_dMdE_limits():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    dfi = isotropicHernquistdf(pot=pot)
    dfr = constantbetaHernquistdf(pot=pot, beta=0.99)
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        toli, tolr = 1e-3, 1e-1
        assert (
            numpy.fabs(
                dfh.dMdE(pot(0.0, 0.0) + 0.01) / dfi.dMdE(pot(0.0, 0.0) + 0.01) - 1.0
            )
            < toli
        ), "Osipkov-Merritt Hernquist DF does not approach the isotropic DF at E=Emin"
        assert (
            numpy.fabs(
                dfh.dMdE(pot(numpy.inf, 0.0) - 0.05)
                / dfr.dMdE(pot(numpy.inf, 0.0) - 0.05)
                - 1.0
            )
            < tolr
        ), "Osipkov-Merritt Hernquist DF does not approach the radial DF at E=Emax"
    return None


# Also do the dMdE test for the general f(E,L) case that we implemented in the
# anisotropicsphericaldf superclass; need to call the super.dMdE method for this
def test_osipkovmerritt_hernquist_dMdE_limits_generalimplementation():
    from galpy.df.osipkovmerrittdf import _osipkovmerrittdf

    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    dfi = isotropicHernquistdf(pot=pot)
    dfr = constantbetaHernquistdf(pot=pot, beta=0.99)
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        toli, tolr = 1e-3, 1e-1
        assert (
            numpy.fabs(
                super(_osipkovmerrittdf, dfh)._dMdE([pot(0.0, 0.0) + 0.01])
                / dfi.dMdE(pot(0.0, 0.0) + 0.01)
                - 1.0
            )
            < toli
        ), "Osipkov-Merritt Hernquist DF does not approach the isotropic DF at E=Emin"
        assert (
            numpy.fabs(
                super(_osipkovmerrittdf, dfh)._dMdE([pot(numpy.inf, 0.0) - 0.05])
                / dfr.dMdE(pot(numpy.inf, 0.0) - 0.05)
                - 1.0
            )
            < tolr
        ), "Osipkov-Merritt Hernquist DF does not approach the radial DF at E=Emax"
    return None


def test_osipkovmerritt_hernquist_Qoutofbounds():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [0.3, 2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        assert numpy.all(
            numpy.fabs(as_numpy(dfh((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
        ), "Evaluating the Osipkov-Merritt Hernquist DF at E > 0 does not give zero"
        # The next one is not actually a physical orbit...
        assert numpy.all(numpy.fabs(as_numpy(dfh((pot(0, 0) - 1e-1, 0.1)))) < 1e-8), (
            "Evaluating the Osipkov-Merritt Hernquist DF at E < -GM/a does not give zero"
        )
        assert numpy.all(numpy.fabs(as_numpy(dfh((-1e-4, 1.1)))) < 1e-8), (
            "Evaluating the Osipkov-Merritt Hernquist DF at Q < 0 does not give zero"
        )
    return None


def test_osipkovmerritt_hernquist_diffcalls():
    from galpy.orbit import Orbit

    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    ras = [0.3, 2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittHernquistdf(pot=pot, ra=ra)
        # R,vR... vs. E
        R, vR, vT, z, vz, phi = 1.1, 0.3, 0.2, 0.9, -0.2, 2.4
        # Calculate E directly and L from Orbit
        assert (
            numpy.fabs(
                as_numpy(dfh(R, vR, vT, z, vz, phi))
                - as_numpy(
                    dfh(
                        (
                            pot(R, z) + 0.5 * (vR**2.0 + vT**2.0 + vz**2.0),
                            numpy.sqrt(
                                numpy.sum(
                                    as_numpy(Orbit([R, vR, vT, z, vz, phi]).L() ** 2.0)
                                )
                            ),
                        )
                    )
                )
            )
            < 1e-8
        ), (
            "Calling the Osipkov-Merritt anisotropic Hernquist DF with R,vR,... or E[R,vR,...] does not give the same answer"
        )
        # Also as orbit
        assert (
            numpy.fabs(
                as_numpy(dfh(R, vR, vT, z, vz, phi))
                - as_numpy(dfh(Orbit([R, vR, vT, z, vz, phi])))
            )
            < 1e-8
        ), (
            "Calling the Osipkov-Merritt isotropic Hernquist DF with R,vR,... or E[R,vR,...] does not give the same answer"
        )
    return None


@pytest.mark.parametrize("norb", [2, 100])
def test_anisotropic_diffcalls_multiorbit(norb):
    # An Orbit of many orbits: each orbit gets its own L, not one L from all orbits
    from galpy.orbit import Orbit

    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    rng = numpy.random.default_rng(11)
    vxvv = numpy.column_stack(
        [
            rng.uniform(0.5, 2.0, norb),
            rng.normal(0.0, 0.2, norb),
            rng.normal(0.2, 0.2, norb),
            rng.normal(0.0, 0.3, norb),
            rng.normal(0.0, 0.2, norb),
            rng.uniform(0.0, 2.0 * numpy.pi, norb),
        ]
    )
    o = Orbit(vxvv)
    E = as_numpy(o.E(pot=pot))
    L = numpy.linalg.norm(as_numpy(o.L()), axis=-1)
    # the numerical osipkovmerrittdf's f(Q) spline amplifies L's last-bit rounding
    for dfh, rtol in (
        (constantbetaHernquistdf(pot=pot, beta=0.3), 1e-13),
        (osipkovmerrittHernquistdf(pot=pot, ra=2.3), 1e-13),
        (osipkovmerrittdf(pot=pot, ra=2.3), 1e-11),
    ):
        ref = as_numpy(dfh(*vxvv.T))
        assert numpy.all(ref > 0.0)
        numpy.testing.assert_allclose(as_numpy(dfh(o)), ref, rtol=rtol)
        numpy.testing.assert_allclose(as_numpy(dfh((E, L))), ref, rtol=rtol)
        # a multi-dimensional Orbit keeps its shape
        numpy.testing.assert_allclose(
            as_numpy(dfh(Orbit(vxvv.reshape((2, norb // 2, 6))))),
            ref.reshape((2, norb // 2)),
            rtol=rtol,
        )
    return None


############################## OSIPKOV-MERRITT NFW DF #########################
def test_osipkovmerritt_nfw_dens_spherically_symmetric():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittNFWdf(pot=pot, ra=ra)
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        # Check spherical symmetry for different harmonics l,m
        tol = 1e-2
        check_spherical_symmetry(samp, 0, 0, tol)
        check_spherical_symmetry(samp, 1, 0, tol)
        check_spherical_symmetry(samp, 1, -1, tol)
        check_spherical_symmetry(samp, 1, 1, tol)
        check_spherical_symmetry(samp, 2, 0, tol)
        check_spherical_symmetry(samp, 2, -1, tol)
        check_spherical_symmetry(samp, 2, -2, tol)
        check_spherical_symmetry(samp, 2, 1, tol)
        check_spherical_symmetry(samp, 2, 2, tol)
        # and some higher order ones
        check_spherical_symmetry(samp, 3, 1, tol)
        check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_osipkovmerritt_nfw_dens_massprofile():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittNFWdf(pot=pot, ra=ra)
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        tol = 7 * 1e-3
        check_spherical_massprofile(
            samp,
            lambda r: pot.mass(r) / pot.mass(numpy.amax(as_numpy(samp.r()))),
            tol,
            skip=1000,
        )
    return None


def test_osipkovmerritt_nfw_sigmar():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittNFWdf(pot=pot, ra=ra)
        numpy.random.seed(10)
        samp = dfh.sample(n=1000000)
        tol = 0.17
        check_sigmar_against_jeans(
            samp,
            pot,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_osipkovmerritt_nfw_beta():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittNFWdf(pot=pot, ra=ra)
        numpy.random.seed(10)
        samp = dfh.sample(n=3000000)
        tol = 0.15
        check_beta(
            samp,
            pot,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_osipkovmerritt_nfw_dens_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittNFWdf(pot=pot, ra=ra, rmax=numpy.inf)
        tol = 0.01  # 1%
        check_dens_directint(
            dfh,
            pot,
            tol,
            lambda r: pot.dens(r, 0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=6,
        )
    return None


def test_osipkovmerritt_exptruncnfw_dens_directint():
    # The generic osipkovmerrittdf uses the potential's _ddensdr and _d2densdr2
    # (through the internal eddingtondf); check that the OM DF reproduces the
    # ExpTruncNFW density by direct integration. The finite truncation mass
    # means a finite rmax is used (cf. the rmax note for this potential).
    pot = potential.ExpTruncNFWPotential(amp=1.3, a=1.5, rc=8.0)
    for ra in [2.3, 5.7]:
        dfh = osipkovmerrittdf(pot=pot, ra=ra, rmax=10.0 * 8.0)
        check_dens_directint(
            dfh,
            pot,
            1e-3,  # the truncated profile is better-behaved than the bare NFW
            lambda r: pot.dens(r, 0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=6,
        )
    return None


_TRUNCATED_TWOPOWER = {
    "TruncatedNFW": lambda: potential.TruncatedNFWPotential(
        amp=1.3, a=1.5, rc=8.0, n=1
    ),
    "TruncatedHernquist": lambda: potential.TruncatedHernquistPotential(
        amp=1.3, a=0.8, rc=2.0, n=2
    ),
    # another outer slope (integrated by quadrature), whose untruncated mass diverges
    "TruncatedTwoPowerBeta2.5": lambda: potential.TruncatedTwoPowerSphericalPotential(
        amp=1.3, a=1.5, beta=2.5, rc=8.0, n=2
    ),
}


def test_osipkovmerritt_truncatedtwopower_dens_directint():
    # as for ExpTruncNFW: the generic osipkovmerrittdf uses _ddensdr and
    # _d2densdr2 (the default rmax: these power-law tails hold ~1% of the mass
    # beyond 10 rc, so cutting the DF there lowers the density at a few rc)
    for pot in [mk() for mk in _TRUNCATED_TWOPOWER.values()]:
        dfh = osipkovmerrittdf(pot=pot, ra=2.3)
        check_dens_directint(
            dfh,
            pot,
            1e-3,
            lambda r: pot.dens(r, 0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=6,
        )
    return None


def test_osipkovmerritt_nfw_meanvr_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittNFWdf(pot=pot, ra=ra, rmax=numpy.inf)
        tol = 1e-8
        check_meanvr_directint(
            dfh, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=6
        )
    return None


def test_osipkovmerritt_nfw_sigmar_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittNFWdf(pot=pot, ra=ra, rmax=numpy.inf)
        tol = 1e-2  # 1%
        check_sigmar_against_jeans_directint(
            dfh,
            pot,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=6,
        )
    return None


def test_osipkovmerritt_nfw_beta_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittNFWdf(pot=pot, ra=ra, rmax=numpy.inf)
        tol = 1e-8
        check_beta_directint(
            dfh,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=6,
        )
    return None


def test_osipkovmerritt_nfw_Qoutofbounds():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    ras = [2.3, 5.7]
    for ra in ras:
        dfh = osipkovmerrittNFWdf(pot=pot, ra=ra)
        assert numpy.all(
            numpy.fabs(as_numpy(dfh((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
        ), "Evaluating the Osipkov-Merritt NFW DF at E > 0 does not give zero"
        # The next one is not actually a physical orbit...
        assert numpy.all(numpy.fabs(as_numpy(dfh((pot(0, 0) - 1e-1, 0.1)))) < 1e-8), (
            "Evaluating the Osipkov-Merritt NFW DF at E < -GM/a does not give zero"
        )
        assert numpy.all(numpy.fabs(as_numpy(dfh((-1e-4, 1.1)))) < 1e-8), (
            "Evaluating the Osipkov-Merritt NFW DF at Q < 0 does not give zero"
        )
    return None


############################# ISOTROPIC PLUMMER DF ############################
def test_isotropic_plummer_dens_spherically_symmetric():
    pot = potential.PlummerPotential(amp=2.3, b=1.3)
    dfp = isotropicPlummerdf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    # Check spherical symmetry for different harmonics l,m
    tol = 1e-2
    check_spherical_symmetry(samp, 0, 0, tol)
    check_spherical_symmetry(samp, 1, 0, tol)
    check_spherical_symmetry(samp, 1, -1, tol)
    check_spherical_symmetry(samp, 1, 1, tol)
    check_spherical_symmetry(samp, 2, 0, tol)
    check_spherical_symmetry(samp, 2, -1, tol)
    check_spherical_symmetry(samp, 2, -2, tol)
    check_spherical_symmetry(samp, 2, 1, tol)
    check_spherical_symmetry(samp, 2, 2, tol)
    # and some higher order ones
    check_spherical_symmetry(samp, 3, 1, tol)
    check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_isotropic_plummer_dens_massprofile():
    pot = potential.PlummerPotential(amp=2.3, b=1.3)
    dfp = isotropicPlummerdf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    tol = 5 * 1e-3
    check_spherical_massprofile(
        samp,
        lambda r: pot.mass(r) / pot.mass(numpy.amax(as_numpy(samp.r()))),
        tol,
        skip=1000,
    )
    return None


def test_isotropic_plummer_sigmar():
    pot = potential.PlummerPotential(amp=2.3, b=1.3)
    dfp = isotropicPlummerdf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=1000000)
    tol = 0.05
    check_sigmar_against_jeans(
        samp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_plummer_beta():
    pot = potential.PlummerPotential(amp=2.3, b=1.3)
    dfp = isotropicPlummerdf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=1000000)
    tol = 6 * 1e-2
    check_beta(samp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31)
    return None


def test_isotropic_plummer_dens_directint():
    pot = potential.PlummerPotential(amp=2.3, b=1.3)
    dfp = isotropicPlummerdf(pot=pot)
    tol = 1e-7
    check_dens_directint(
        dfp,
        pot,
        tol,
        lambda r: pot.dens(r, 0),
        rmin=pot._scale / 10.0,
        rmax=pot._scale * 10.0,
        bins=31,
    )
    return None


def test_isotropic_plummer_meanvr_directint():
    pot = potential.PlummerPotential(amp=2.3, b=1.3)
    dfp = isotropicPlummerdf(pot=pot)
    tol = 1e-8
    check_meanvr_directint(
        dfp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_plummer_sigmar_directint():
    pot = potential.PlummerPotential(amp=2.3, b=1.3)
    dfp = isotropicPlummerdf(pot=pot)
    tol = 1e-5
    check_sigmar_against_jeans_directint(
        dfp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_plummer_beta_directint():
    pot = potential.PlummerPotential(amp=2.3, b=1.3)
    dfp = isotropicPlummerdf(pot=pot)
    tol = 1e-8
    check_beta_directint(
        dfp, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


# Test that integrating the differential energy distribution dMdE over all energies equals the total mass
def test_isotropic_plummer_dMdE_integral():
    pot = potential.PlummerPotential(amp=2.3, b=1.3)
    dfp = isotropicPlummerdf(pot=pot)
    tol = 1e-8
    check_dMdE_integral(dfp, tol)
    return None


def test_isotropic_plummer_energyoutofbounds():
    pot = potential.PlummerPotential(amp=2.3, b=1.3)
    dfp = isotropicPlummerdf(pot=pot)
    assert numpy.all(
        numpy.fabs(as_numpy(dfp((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
    ), "Evaluating the isotropic Plummer DF at E > 0 does not give zero"
    assert numpy.all(numpy.fabs(as_numpy(dfp((pot(0, 0) - 1e-4, 1.1)))) < 1e-8), (
        "Evaluating the isotropic Plummer DF at E < Phi(0) does not give zero"
    )
    return None


############################# ISOTROPIC NFW DF ############################
def test_isotropic_nfw_dens_spherically_symmetric():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    dfp = isotropicNFWdf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    # Check spherical symmetry for different harmonics l,m
    tol = 1e-2
    check_spherical_symmetry(samp, 0, 0, tol)
    check_spherical_symmetry(samp, 1, 0, tol)
    check_spherical_symmetry(samp, 1, -1, tol)
    check_spherical_symmetry(samp, 1, 1, tol)
    check_spherical_symmetry(samp, 2, 0, tol)
    check_spherical_symmetry(samp, 2, -1, tol)
    check_spherical_symmetry(samp, 2, -2, tol)
    check_spherical_symmetry(samp, 2, 1, tol)
    check_spherical_symmetry(samp, 2, 2, tol)
    # and some higher order ones
    check_spherical_symmetry(samp, 3, 1, tol)
    check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_isotropic_nfw_dens_massprofile():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    dfp = isotropicNFWdf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    tol = 7 * 1e-3
    check_spherical_massprofile(
        samp,
        lambda r: pot.mass(r) / pot.mass(numpy.amax(as_numpy(samp.r()))),
        tol,
        skip=1000,
    )
    return None


def test_isotropic_nfw_sigmar():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    dfp = isotropicNFWdf(pot=pot)
    numpy.random.seed(10)
    # Populate the sparsely sampled inner radial bins sufficiently.
    samp = dfp.sample(n=3000000)
    tol = 0.08
    check_sigmar_against_jeans(
        samp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_nfw_beta():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    dfp = isotropicNFWdf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=3000000)
    tol = 8 * 1e-2
    check_beta(samp, pot, tol, rmin=pot._scale / 5.0, rmax=pot._scale * 10.0, bins=31)
    return None


def test_isotropic_nfw_dens_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    dfp = isotropicNFWdf(pot=pot)
    tol = 1e-2  # only approx, normally 1e-7
    check_dens_directint(
        dfp,
        pot,
        tol,
        lambda r: pot.dens(r, 0),
        rmin=pot._scale / 10.0,
        rmax=pot._scale * 10.0,
        bins=31,
    )
    return None


def test_isotropic_nfw_meanvr_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    dfp = isotropicNFWdf(pot=pot)
    tol = 1e-8
    check_meanvr_directint(
        dfp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_nfw_sigmar_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    dfp = isotropicNFWdf(pot=pot)
    tol = 1e-3  # only approx. normally 1e-5
    check_sigmar_against_jeans_directint(
        dfp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_nfw_beta_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    dfp = isotropicNFWdf(pot=pot)
    tol = 1e-8
    check_beta_directint(
        dfp, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_nfw_energyoutofbounds():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    dfp = isotropicNFWdf(pot=pot)
    assert numpy.all(
        numpy.fabs(as_numpy(dfp((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
    ), "Evaluating the isotropic NFW DF at E > 0 does not give zero"
    assert numpy.all(numpy.fabs(as_numpy(dfp((pot(0, 0) - 1e-4, 1.1)))) < 1e-8), (
        "Evaluating the isotropic NFW DF at E < Phi(0) does not give zero"
    )
    return None


def test_isotropic_nfw_widrow_against_improved():
    # Test that using the Widrow (2000) prescription gives almost the same f(E)
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    dfp = isotropicNFWdf(pot=pot)
    dfpw = isotropicNFWdf(pot=pot, widrow=True)
    Es = numpy.linspace(-dfp._Etildemax * 0.999, 0, 101, endpoint=False)
    assert numpy.all(
        numpy.fabs(1.0 - as_numpy(dfp.fE(Es)) / as_numpy(dfpw.fE(Es))) < 1e-2
    ), "isotropic NFW with widrow=True does not agree on f(E) with widrow=False"
    return None


################################# EDDINGTON DF ################################
# For the following tests, we use a DehnenCoreSphericalPotential
def test_isotropic_eddington_selfconsist_dehnencore_dens_spherically_symmetric():
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    # Check spherical symmetry for different harmonics l,m
    tol = 1e-2
    check_spherical_symmetry(samp, 0, 0, tol)
    check_spherical_symmetry(samp, 1, 0, tol)
    check_spherical_symmetry(samp, 1, -1, tol)
    check_spherical_symmetry(samp, 1, 1, tol)
    check_spherical_symmetry(samp, 2, 0, tol)
    check_spherical_symmetry(samp, 2, -1, tol)
    check_spherical_symmetry(samp, 2, -2, tol)
    check_spherical_symmetry(samp, 2, 1, tol)
    check_spherical_symmetry(samp, 2, 2, tol)
    # and some higher order ones
    check_spherical_symmetry(samp, 3, 1, tol)
    check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_isotropic_eddington_selfconsist_dehnencore_dens_massprofile():
    # Do one with pot as list
    pot = potential.CompositePotential(
        [potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)]
    )
    dfp = eddingtondf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    tol = 5 * 1e-3
    check_spherical_massprofile(
        samp,
        lambda r: (
            potential.mass(pot, r) / potential.mass(pot, numpy.amax(as_numpy(samp.r())))
        ),
        tol,
        skip=1000,
    )
    return None


def test_isotropic_eddington_selfconsist_dehnencore_sigmar():
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=1000000)
    tol = 0.08
    check_sigmar_against_jeans(
        samp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_eddington_selfconsist_dehnencore_beta():
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot)
    numpy.random.seed(10)
    samp = dfp.sample(n=3000000)
    tol = 8 * 1e-2
    check_beta(samp, pot, tol, rmin=pot._scale / 5.0, rmax=pot._scale * 10.0, bins=31)
    return None


def test_isotropic_eddington_selfconsist_dehnencore_dens_directint():
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot)
    tol = 1e-2  # only approx, normally 1e-7
    check_dens_directint(
        dfp,
        pot,
        tol,
        lambda r: pot.dens(r, 0),
        rmin=pot._scale / 10.0,
        rmax=pot._scale * 10.0,
        bins=31,
    )
    return None


def test_isotropic_eddington_selfconsist_dehnencore_meanvr_directint():
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot)
    tol = 1e-8
    check_meanvr_directint(
        dfp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_eddington_selfconsist_dehnencore_sigmar_directint():
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot)
    tol = 1e-3  # only approx. normally 1e-5
    check_sigmar_against_jeans_directint(
        dfp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_eddington_selfconsist_dehnencore_beta_directint():
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot)
    tol = 1e-8
    check_beta_directint(
        dfp, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_eddington_selfconsist_dehnencore_energyoutofbounds():
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot)
    assert numpy.all(
        numpy.fabs(as_numpy(dfp((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
    ), "Evaluating the eddington DF at E > 0 does not give zero"
    assert numpy.all(numpy.fabs(as_numpy(dfp((pot(0, 0) - 1e-4, 1.1)))) < 1e-8), (
        "Evaluating the isotropic NFW DF at E < Phi(0) does not give zero"
    )
    return None


# For the following tests, we use a DehnenCoreSphericalPotential embedded in
# an NFW halo
def test_isotropic_eddington_dehnencore_in_nfw_dens_spherically_symmetric():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot, denspot=denspot)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    # Check spherical symmetry for different harmonics l,m
    tol = 1e-2
    check_spherical_symmetry(samp, 0, 0, tol)
    check_spherical_symmetry(samp, 1, 0, tol)
    check_spherical_symmetry(samp, 1, -1, tol)
    check_spherical_symmetry(samp, 1, 1, tol)
    check_spherical_symmetry(samp, 2, 0, tol)
    check_spherical_symmetry(samp, 2, -1, tol)
    check_spherical_symmetry(samp, 2, -2, tol)
    check_spherical_symmetry(samp, 2, 1, tol)
    check_spherical_symmetry(samp, 2, 2, tol)
    # and some higher order ones
    check_spherical_symmetry(samp, 3, 1, tol)
    check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_isotropic_eddington_dehnencore_in_nfw_dens_massprofile():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot, denspot=denspot)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    tol = 5 * 1e-3
    check_spherical_massprofile(
        samp,
        lambda r: denspot.mass(r) / denspot.mass(numpy.amax(as_numpy(samp.r()))),
        tol,
        skip=1000,
    )
    return None


def test_isotropic_eddington_dehnencore_in_nfw_sigmar():
    # Use list
    pot = potential.CompositePotential([potential.NFWPotential(amp=2.3, a=1.3)])
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot, denspot=denspot)
    numpy.random.seed(10)
    samp = dfp.sample(n=1000000)
    tol = 0.08
    check_sigmar_against_jeans(
        samp,
        pot,
        tol,
        dens=lambda r: denspot.dens(r, 0, use_physical=False),
        rmin=pot[0]._scale / 10.0,
        rmax=pot[0]._scale * 10.0,
        bins=31,
    )
    return None


def test_isotropic_eddington_dehnencore_in_nfw_beta():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    # Use list
    denspot = potential.CompositePotential(
        [potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)]
    )
    dfp = eddingtondf(pot=pot, denspot=denspot)
    numpy.random.seed(10)
    samp = dfp.sample(n=3000000)
    tol = 8 * 1e-2
    check_beta(samp, pot, tol, rmin=pot._scale / 5.0, rmax=pot._scale * 10.0, bins=31)
    return None


def test_isotropic_eddington_dehnencore_in_nfw_dens_directint():
    # Lists for all!
    pot = potential.CompositePotential([potential.NFWPotential(amp=2.3, a=1.3)])
    denspot = potential.CompositePotential(
        [potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)]
    )
    dfp = eddingtondf(pot=pot, denspot=denspot)
    tol = 1e-2  # only approx, normally 1e-7
    check_dens_directint(
        dfp,
        pot,
        tol,
        lambda r: potential.evaluateDensities(denspot, r, 0),
        rmin=pot[0]._scale / 10.0,
        rmax=pot[0]._scale * 10.0,
        bins=31,
    )
    return None


def test_isotropic_eddington_dehnencore_in_nfw_meanvr_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot, denspot=denspot)
    tol = 1e-8
    check_meanvr_directint(
        dfp, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_eddington_dehnencore_in_nfw_sigmar_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot, denspot=denspot)
    tol = 1e-3  # only approx. normally 1e-5
    check_sigmar_against_jeans_directint(
        dfp,
        pot,
        tol,
        dens=lambda r: denspot.dens(r, 0),
        rmin=pot._scale / 10.0,
        rmax=pot._scale * 10.0,
        bins=31,
    )
    return None


def test_isotropic_eddington_dehnencore_in_nfw_beta_directint():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot, denspot=denspot)
    tol = 1e-8
    check_beta_directint(
        dfp, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=31
    )
    return None


def test_isotropic_eddington_dehnencore_in_nfw_energyoutofbounds():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    dfp = eddingtondf(pot=pot, denspot=denspot)
    assert numpy.all(
        numpy.fabs(as_numpy(dfp((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
    ), "Evaluating the isotropic NFW DF at E > 0 does not give zero"
    assert numpy.all(numpy.fabs(as_numpy(dfp((pot(0, 0) - 1e-4, 1.1)))) < 1e-8), (
        "Evaluating the isotropic NFW DF at E < Phi(0) does not give zero"
    )
    return None


# For the following test use the PowerSphericalPotential to make sure that
# sampling works properly for potentials which do not have vectorized masses
def test_eddington_powerspherical_massprofile():
    rmin = 0.1  # PowerSphericalPotential behaves best w/ rmin
    rmax = 5.0  # Mass profile divergent
    pot = potential.PowerSphericalPotential(amp=1.3, alpha=1.4)
    dfp = eddingtondf(pot=pot, rmax=rmax)
    numpy.random.seed(10)
    samp = dfp.sample(n=10000, rmin=rmin)
    tol = 5 * 1e-2
    check_spherical_massprofile(
        samp,
        lambda r: (
            (pot.mass(r) - pot.mass(rmin))
            / (pot.mass(numpy.amax(as_numpy(samp.r()))) - pot.mass(rmin))
        ),
        tol,
        skip=1000,
    )
    return None


############# TEST OF dMdE AGAINST KNOWN HERNQUIST FORMULA ############
def test_eddington_hernquist_dMdE():
    # Test that dMdE for an isotropic Hernquist model is correct by comparing to the exact solution in isotropicHernquist
    pot = potential.HernquistPotential(amp=1.3, a=2.3)
    dfe = eddingtondf(pot=pot)
    dfi = isotropicHernquistdf(pot)
    Emin = pot(0.0, 0.0)
    Emax = pot(numpy.inf, 0.0)
    E = numpy.linspace(0.99 * float(Emin), float(Emax) - 0.001, 1001)
    assert numpy.all(
        numpy.fabs(as_numpy(dfe.dMdE(E)) / as_numpy(dfi.dMdE(E)) - 1.0) < 1e-4
    ), "dMdE for isotropic Hernquist DF does not agree with exact solution"
    return None


############# FURTHER TESTS OF EDDINGTONDF FOR DIFFERENT POTENTIALS############
# If you implement the required potential derivatives _ddensdr and the 2nd;
# add your potential to the tests here
def test_eddington_differentpotentials_dens_directint():
    pots = [
        potential.PowerSphericalPotential(amp=1.3, alpha=1.9),
        potential.PlummerPotential(amp=2.3, b=1.3),
        potential.PowerSphericalPotentialwCutoff(amp=1.3, alpha=1.9, rc=1.2),
        potential.ExpTruncNFWPotential(amp=1.3, a=1.5, rc=8.0),
    ]
    tols = [1e-3 for pot in pots]
    for pot, tol in zip(pots, tols):
        dfh = eddingtondf(pot=pot)
        check_dens_directint(
            dfh,
            pot,
            tol,
            lambda r: pot.dens(r, 0),
            rmin=pot._scale / 10.0 if hasattr(pot, "_scale") else 0.1,
            rmax=pot._scale * 10.0 if hasattr(pot, "_scale") else 10.0,
            bins=11,
        )
    return None


def test_eddington_differentpotentials_dMdE_integral():
    # Don't do PowerSphericalPotential, because it does not have a finite mass
    pots = [
        potential.PlummerPotential(amp=2.3, b=1.3),
        potential.PowerSphericalPotentialwCutoff(amp=1.3, alpha=1.9, rc=1.2),
        potential.ExpTruncNFWPotential(amp=1.3, a=1.5, rc=8.0),
    ]
    tols = [1e-6 for pot in pots]
    for pot, tol in zip(pots, tols):
        dfh = eddingtondf(pot=pot)
        check_dMdE_integral(dfh, tol)
    return None


@pytest.mark.parametrize("name", list(_TRUNCATED_TWOPOWER))
def test_eddington_truncatedtwopower_dens_directint(name):
    pot = _TRUNCATED_TWOPOWER[name]()
    dfh = eddingtondf(pot=pot)
    check_dens_directint(
        dfh,
        pot,
        1e-3,
        lambda r: pot.dens(r, 0),
        rmin=pot._scale / 10.0,
        rmax=pot._scale * 10.0,
        bins=11,
    )
    return None


@pytest.mark.parametrize("name", list(_TRUNCATED_TWOPOWER)[:2])
def test_eddington_truncatedtwopower_sample(name):
    # sampled radii follow the mass profile, and sigma_r the Jeans equation
    # (other slopes: test_eddington_truncatedtwopower_general_beta)
    pot = _TRUNCATED_TWOPOWER[name]()
    numpy.random.seed(10)
    samp = eddingtondf(pot=pot).sample(n=100000)
    check_spherical_massprofile(
        samp,
        lambda r: potential.mass(pot, r) / potential.mass(pot, numpy.inf),
        5e-3,
        skip=1000,
    )
    # where the bins hold enough stars (the worst bin is at <=4.3% over 8 seeds)
    scale, rc = float(as_numpy(pot._scale)), float(as_numpy(pot.rc))
    check_sigmar_against_jeans(
        samp, pot, 0.06, rmin=scale / 3.0, rmax=min(10.0 * scale, 2.0 * rc), bins=11
    )
    return None


@pytest.mark.parametrize("name", list(_TRUNCATED_TWOPOWER))
def test_eddington_truncatedtwopower_dMdE_integral(name):
    check_dMdE_integral(eddingtondf(pot=_TRUNCATED_TWOPOWER[name]()), 1e-6)
    return None


# How an isotropic halo of free outer slope is sampled (e.g., an LMC with rc ~
# 10-300 a, n = 2): beta = 2.5's slow tail, whose untruncated mass diverges, is
# the hardest case for f(E) near E -> 0
_TRUNCATED_GENERAL_EDDINGTON = {
    "beta2.5-rc10": dict(beta=2.5, rc=10.0),
    "beta2.5-rc30-tables": dict(beta=2.5, rc=30.0, interpolate=True),
    "beta2.5-rc300-tables": dict(beta=2.5, rc=300.0, interpolate=True),
    # (the default rmax = 1e4 would cut 0.2% of the mass here)
    "beta2.5-rc3000-tables": dict(beta=2.5, rc=3000.0, interpolate=True, rmax=3e5),
    "beta3.3-rc30": dict(beta=3.3, rc=30.0),
}


@pytest.mark.parametrize("name", list(_TRUNCATED_GENERAL_EDDINGTON))
def test_eddington_truncatedtwopower_general_beta(name):
    kw = dict(_TRUNCATED_GENERAL_EDDINGTON[name])
    rmax = kw.pop("rmax", 1e4)
    pot = potential.TruncatedTwoPowerSphericalPotential(amp=1.3, a=1.0, n=2, **kw)
    dfh = eddingtondf(pot=pot, rmax=rmax)
    # f(E) is positive and finite up to the DF's cut-off E = Phi(rmax)
    Einf, Emin = float(as_numpy(dfh._potInf)), float(as_numpy(dfh._Emin))
    E = Einf + (Emin - Einf) * numpy.geomspace(1e-8, 0.99, 31)
    fE = as_numpy(dfh.fE(E))
    assert numpy.all(numpy.isfinite(fE)) and numpy.all(fE > 0.0)
    n = 100000
    numpy.random.seed(1)
    samp = dfh.sample(n=n)
    Mtot = float(as_numpy(potential.mass(pot, numpy.inf)))
    check_spherical_massprofile(
        samp, lambda r: potential.mass(pot, r) / Mtot, 5e-3, skip=1000
    )
    # the density: counts in logarithmic shells out to 10 rc, within 4 sigma
    rc = float(as_numpy(pot.rc))
    edges = numpy.geomspace(0.01, 10.0 * rc, 21)
    counts, _ = numpy.histogram(as_numpy(samp.r()), bins=edges)
    expected = (
        n * numpy.diff([float(as_numpy(potential.mass(pot, e))) for e in edges]) / Mtot
    )
    assert numpy.all(numpy.fabs(counts - expected) < 4.0 * numpy.sqrt(expected)), (
        f"sampled shell counts {counts} vs expected {expected}"
    )
    # sigma_r against the isotropic Jeans equation: <v_r^2> in 10 logarithmic
    # shells between the radii of 5% and 95% of the stars, against sigma_r^2
    # averaged over the same stars, within 4 standard errors
    r = as_numpy(samp.r())
    vr2 = (as_numpy(samp.vR() * samp.R() + samp.vz() * samp.z()) / r) ** 2
    edges = numpy.geomspace(*numpy.quantile(r, [0.05, 0.95]), 11)
    rs = numpy.geomspace(edges[0], edges[-1], 41)
    s2 = numpy.interp(
        numpy.log(r),
        numpy.log(rs),
        [float(as_numpy(jeans.sigmar(pot, x))) ** 2 for x in rs],
    )
    shell = numpy.digitize(r, edges)
    for ii in range(1, len(edges)):
        v2, js2 = vr2[shell == ii], s2[shell == ii]
        err = numpy.std(v2) / numpy.sqrt(len(v2))
        assert numpy.fabs(numpy.mean(v2) - numpy.mean(js2)) < 4.0 * err, (
            f"sigma_r^2 in shell {ii} does not match Jeans"
        )
    return None


def test_sample_r_steep_tail_far_out():
    # the inverse mass profile that radii are drawn from resolves a steep tail
    # far beyond the scale radius: its 1e-4 steps in xi = (r-a)/(r+a) alone
    # are > 100% in r beyond ~2e4 a (sampled 12x too many stars at 25-50 rc)
    pot = potential.TruncatedTwoPowerSphericalPotential(
        amp=2.0, a=1.0, beta=2.5, rc=3000.0, n=2
    )
    dfh = eddingtondf(pot=pot, rmax=3e5)
    dfh._rmin_sampling = 0.0
    n = 1000000
    numpy.random.seed(1)
    counts, edges = numpy.histogram(
        as_numpy(dfh._sample_r(n=n)), bins=numpy.geomspace(300.0, 1.5e5, 10)
    )
    expected = (
        n
        * numpy.diff([float(as_numpy(potential.mass(pot, e))) for e in edges])
        / float(as_numpy(potential.mass(pot, 3e5)))
    )
    assert numpy.all(numpy.fabs(counts - expected) < 4.0 * numpy.sqrt(expected)), (
        f"sampled shell counts {counts} vs expected {expected}"
    )
    return None


def test_eddington_truncatedtwopower_general_beta_hernquist():
    # beta = 4 through the quadrature (+1e-10) with rc -> inf: the Hernquist DF
    pot = potential.TruncatedTwoPowerSphericalPotential(
        amp=1.3, a=1.0, beta=4.0 + 1e-10, rc=1e5, n=2
    )
    q = potential.HernquistPotential(amp=1.3, a=1.0)
    dfe = eddingtondf(pot=pot)
    dfi = isotropicHernquistdf(pot=q)
    E = numpy.linspace(0.99, 0.01, 101) * float(as_numpy(q(0.0, 0.0)))
    for f, tol in (("fE", 1e-5), ("dMdE", 1e-4)):
        got, want = as_numpy(getattr(dfe, f)(E)), as_numpy(getattr(dfi, f)(E))
        assert numpy.all(numpy.fabs(got / want - 1.0) < tol), f
    return None


################################# KING DF #####################################
def test_king_dens_spherically_symmetric():
    dfk = kingdf(W0=3.0, M=2.3, rt=1.76)
    numpy.random.seed(10)
    samp = dfk.sample(n=100000)
    # Check spherical symmetry for different harmonics l,m
    tol = 1e-2
    check_spherical_symmetry(samp, 0, 0, tol)
    check_spherical_symmetry(samp, 1, 0, tol)
    check_spherical_symmetry(samp, 1, -1, tol)
    check_spherical_symmetry(samp, 1, 1, tol)
    check_spherical_symmetry(samp, 2, 0, tol)
    check_spherical_symmetry(samp, 2, -1, tol)
    check_spherical_symmetry(samp, 2, -2, tol)
    check_spherical_symmetry(samp, 2, 1, tol)
    check_spherical_symmetry(samp, 2, 2, tol)
    # and some higher order ones
    check_spherical_symmetry(samp, 3, 1, tol)
    check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_king_cumulative_mass_is_made_monotone():
    # The ODE's -dW/dr r^2 can dip by roundoff where the density vanishes near
    # rt; solve() repairs that so the cumulative mass stays non-decreasing (the
    # inverse CMF used for sampling needs it). At the tight solve tolerance only
    # small W0 still dips, so exercise it there -- and check the dip is real, or
    # this test would stop covering the repair without failing.
    from galpy.df.kingdf import _scalefreekingdf

    sfk = _scalefreekingdf(0.01)
    sfk.solve(1001)
    raw = -sfk._dWdr * sfk._r**2.0
    assert numpy.any(numpy.diff(raw) < 0.0), "no dip left to repair at W0=0.01"
    assert numpy.all(numpy.diff(sfk._cumul_mass) >= 0.0)
    assert sfk.mass == sfk._cumul_mass[-1]
    return None


def test_king_cumul_mass_strictly_increasing():
    # The cumulative mass -r^2 dW/dr of a King model is made strictly
    # increasing: where the Poisson solution has a round-off decrease (as in
    # these very shallow models on a fine grid, even at the ODE's 1e-10
    # tolerance), the step is replaced by one of 2 eps
    from galpy.df.kingdf import _scalefreekingdf

    ndecrease = 0
    for W0 in (0.005, 0.01, 0.015):
        sfk = _scalefreekingdf(W0)
        sfk.solve(2001)
        ndecrease += numpy.sum(numpy.diff(-sfk._dWdr * sfk._r**2.0) < 0.0)
        assert numpy.all(numpy.diff(sfk._cumul_mass) > 0.0), (
            f"The cumulative mass of a King model with W0 = {W0} is not strictly increasing"
        )
        assert sfk.mass == sfk._cumul_mass[-1]
    assert ndecrease > 0, "None of these King models has a decrease to repair"
    return None


def test_king_dens_massprofile():
    pot = potential.KingPotential(W0=3.0, M=2.3, rt=1.76)
    dfk = kingdf(W0=3.0, M=2.3, rt=1.76)
    numpy.random.seed(10)
    samp = dfk.sample(n=100000)
    tol = 1e-2
    check_spherical_massprofile(
        samp,
        lambda r: pot.mass(r) / pot.mass(numpy.amax(as_numpy(samp.r()))),
        tol,
        skip=4000,
    )
    return None


def test_king_sigmar():
    W0s = [1.0, 3.0, 9.0]
    for W0 in W0s:
        pot = potential.KingPotential(W0=W0, M=2.3, rt=1.76)
        dfk = kingdf(W0=W0, M=2.3, rt=1.76)
        numpy.random.seed(10)
        samp = dfk.sample(n=1000000)
        # lower tolerance closer to rt because fewer stars there
        tol = 0.1
        check_sigmar_against_jeans(
            samp, pot, tol, beta=0.0, rmin=dfk._scale / 10.0, rmax=dfk.rt * 0.7, bins=31
        )
        tol = 0.2
        check_sigmar_against_jeans(
            samp, pot, tol, beta=0.0, rmin=dfk.rt * 0.8, rmax=dfk.rt * 0.95, bins=5
        )
    return None


def test_king_beta():
    pot = potential.KingPotential(W0=3.0, M=2.3, rt=1.76)
    dfk = kingdf(W0=3.0, M=2.3, rt=1.76)
    numpy.random.seed(10)
    samp = dfk.sample(n=1000000)
    tol = 6 * 1e-2
    # lower tolerance closer to rt because fewer stars there
    tol = 0.135
    check_beta(samp, pot, tol, beta=0.0, rmin=dfk._scale / 10.0, rmax=dfk.rt, bins=31)
    return None


def test_king_dens_directint():
    pot = potential.KingPotential(W0=3.0, M=2.3, rt=1.76)
    dfk = kingdf(W0=3.0, M=2.3, rt=1.76)
    tol = 0.02
    check_dens_directint(
        dfk,
        pot,
        tol,
        lambda r: dfk.dens(r),
        rmin=dfk._scale / 10.0,
        rmax=dfk.rt * 0.7,
        bins=31,
    )
    return None


def test_king_sigmar_directint():
    pot = potential.KingPotential(W0=3.0, M=2.3, rt=1.76)
    dfk = kingdf(W0=3.0, M=2.3, rt=1.76)
    tol = 0.05  # Jeans isn't that accurate for this rather difficult case
    check_sigmar_against_jeans_directint(
        dfk, pot, tol, beta=0.0, rmin=dfk._scale / 10.0, rmax=dfk.rt * 0.7, bins=31
    )
    return None


def test_king_beta_directint():
    dfk = kingdf(W0=3.0, M=2.3, rt=1.76)
    tol = 1e-8
    check_beta_directint(
        dfk, tol, beta=0.0, rmin=dfk._scale / 10.0, rmax=dfk.rt * 0.7, bins=31
    )
    return None


############################### OSIPKOV-MERRITT DF ############################
# For the following tests, we use a DehnenCoreSphericalPotential


@pytest.fixture(scope="module")
def setup_osipkovmerritt_dfs_selfconsist():
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    osipkovmerritt_dfs_selfconsist = []
    for ra in ras:
        dfh = osipkovmerrittdf(pot=pot, ra=ra)
        osipkovmerritt_dfs_selfconsist.append(dfh)
    return osipkovmerritt_dfs_selfconsist


def test_osipkovmerritt_selfconsist_dehnencore_dens_spherically_symmetric(
    setup_osipkovmerritt_dfs_selfconsist,
):
    osipkovmerritt_dfs_selfconsist = setup_osipkovmerritt_dfs_selfconsist
    for dfh in osipkovmerritt_dfs_selfconsist:
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        # Check spherical symmetry for different harmonics l,m
        tol = 1e-2
        check_spherical_symmetry(samp, 0, 0, tol)
        check_spherical_symmetry(samp, 1, 0, tol)
        check_spherical_symmetry(samp, 1, -1, tol)
        check_spherical_symmetry(samp, 1, 1, tol)
        check_spherical_symmetry(samp, 2, 0, tol)
        check_spherical_symmetry(samp, 2, -1, tol)
        check_spherical_symmetry(samp, 2, -2, tol)
        check_spherical_symmetry(samp, 2, 1, tol)
        check_spherical_symmetry(samp, 2, 2, tol)
        # and some higher order ones
        check_spherical_symmetry(samp, 3, 1, tol)
        check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_osipkovmerritt_selfconsist_dehnencore_dens_massprofile(
    setup_osipkovmerritt_dfs_selfconsist,
):
    osipkovmerritt_dfs_selfconsist = setup_osipkovmerritt_dfs_selfconsist
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras, osipkovmerritt_dfs_selfconsist):
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        tol = 5 * 1e-3
        check_spherical_massprofile(
            samp,
            lambda r: pot.mass(r) / pot.mass(numpy.amax(as_numpy(samp.r()))),
            tol,
            skip=1000,
        )
    return None


def test_osipkovmerritt_selfconsist_dehnencore_sigmar(
    setup_osipkovmerritt_dfs_selfconsist,
):
    osipkovmerritt_dfs_selfconsist = setup_osipkovmerritt_dfs_selfconsist
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras, osipkovmerritt_dfs_selfconsist):
        numpy.random.seed(10)
        samp = dfh.sample(n=300000)
        tol = 0.1
        check_sigmar_against_jeans(
            samp,
            pot,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_osipkovmerritt_selfconsist_dehnencore_beta(
    setup_osipkovmerritt_dfs_selfconsist,
):
    osipkovmerritt_dfs_selfconsist = setup_osipkovmerritt_dfs_selfconsist
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras, osipkovmerritt_dfs_selfconsist):
        numpy.random.seed(10)
        samp = dfh.sample(n=300000)
        tol = 0.1
        # rmin larger than usual to avoid low number sampling
        check_beta(
            samp,
            pot,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 3.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_osipkovmerritt_selfconsist_dehnencore_dens_directint(
    setup_osipkovmerritt_dfs_selfconsist,
):
    osipkovmerritt_dfs_selfconsist = setup_osipkovmerritt_dfs_selfconsist
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras[:1], osipkovmerritt_dfs_selfconsist[:1]):
        tol = 1e-4
        check_dens_directint(
            dfh,
            pot,
            tol,
            lambda r: pot.dens(r, 0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=3,
        )
    return None


def test_osipkovmerritt_selfconsist_dehnencore_meanvr_directint(
    setup_osipkovmerritt_dfs_selfconsist,
):
    osipkovmerritt_dfs_selfconsist = setup_osipkovmerritt_dfs_selfconsist
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras[1:], osipkovmerritt_dfs_selfconsist[1:]):
        tol = 1e-8
        check_meanvr_directint(
            dfh, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=3
        )
    return None


def test_osipkovmerritt_selfconsist_dehnencore_sigmar_directint(
    setup_osipkovmerritt_dfs_selfconsist,
):
    osipkovmerritt_dfs_selfconsist = setup_osipkovmerritt_dfs_selfconsist
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras[:1], osipkovmerritt_dfs_selfconsist[:1]):
        tol = 1e-4
        check_sigmar_against_jeans_directint(
            dfh,
            pot,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=3,
        )
    return None


def test_osipkovmerritt_selfconsist_dehnencore_beta_directint(
    setup_osipkovmerritt_dfs_selfconsist,
):
    osipkovmerritt_dfs_selfconsist = setup_osipkovmerritt_dfs_selfconsist
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras[1:], osipkovmerritt_dfs_selfconsist[1:]):
        tol = 1e-8
        check_beta_directint(
            dfh,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=3,
        )
    return None


def test_osipkovmerritt_selfconsist_dehnencore_Qoutofbounds(
    setup_osipkovmerritt_dfs_selfconsist,
):
    osipkovmerritt_dfs_selfconsist = setup_osipkovmerritt_dfs_selfconsist
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras, osipkovmerritt_dfs_selfconsist):
        assert numpy.all(
            numpy.fabs(as_numpy(dfh((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
        ), "Evaluating the Osipkov-Merritt DF at E > 0 does not give zero"
        # The next one is not actually a physical orbit...
        assert numpy.all(numpy.fabs(as_numpy(dfh((pot(0, 0) - 1e-1, 0.1)))) < 1e-8), (
            "Evaluating the Osipkov-Merritt DF at E < -GM/a does not give zero"
        )
        assert numpy.all(numpy.fabs(as_numpy(dfh((-1e-4, 1.1)))) < 1e-8), (
            "Evaluating the Osipkov-Merritt DF at Q < 0 does not give zero"
        )
    return None


# For the following tests, we use a DehnenCoreSphericalPotential embedded in
# an NFW halo


@pytest.fixture(scope="module")
def setup_osipkovmerritt_dfs_dehnencore_in_nfw():
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    osipkovmerritt_dfs_dehnencore_in_nfw = []
    for ra in ras:
        dfh = osipkovmerrittdf(pot=pot, denspot=denspot, ra=ra)
        osipkovmerritt_dfs_dehnencore_in_nfw.append(dfh)
    return osipkovmerritt_dfs_dehnencore_in_nfw


def test_osipkovmerritt_dehnencore_in_nfw_dens_spherically_symmetric(
    setup_osipkovmerritt_dfs_dehnencore_in_nfw,
):
    osipkovmerritt_dfs_dehnencore_in_nfw = setup_osipkovmerritt_dfs_dehnencore_in_nfw
    for dfh in osipkovmerritt_dfs_dehnencore_in_nfw:
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        # Check spherical symmetry for different harmonics l,m
        tol = 1e-2
        check_spherical_symmetry(samp, 0, 0, tol)
        check_spherical_symmetry(samp, 1, 0, tol)
        check_spherical_symmetry(samp, 1, -1, tol)
        check_spherical_symmetry(samp, 1, 1, tol)
        check_spherical_symmetry(samp, 2, 0, tol)
        check_spherical_symmetry(samp, 2, -1, tol)
        check_spherical_symmetry(samp, 2, -2, tol)
        check_spherical_symmetry(samp, 2, 1, tol)
        check_spherical_symmetry(samp, 2, 2, tol)
        # and some higher order ones
        check_spherical_symmetry(samp, 3, 1, tol)
        check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_osipkovmerritt_dehnencore_in_nfw_dens_massprofile(
    setup_osipkovmerritt_dfs_dehnencore_in_nfw,
):
    osipkovmerritt_dfs_dehnencore_in_nfw = setup_osipkovmerritt_dfs_dehnencore_in_nfw
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras, osipkovmerritt_dfs_dehnencore_in_nfw):
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        tol = 5 * 1e-3
        check_spherical_massprofile(
            samp,
            lambda r: denspot.mass(r) / denspot.mass(numpy.amax(as_numpy(samp.r()))),
            tol,
            skip=1000,
        )
    return None


def test_osipkovmerritt_dehnencore_in_nfw_sigmar(
    setup_osipkovmerritt_dfs_dehnencore_in_nfw,
):
    osipkovmerritt_dfs_dehnencore_in_nfw = setup_osipkovmerritt_dfs_dehnencore_in_nfw
    # Use list
    pot = potential.CompositePotential([potential.NFWPotential(amp=2.3, a=1.3)])
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras[:1], osipkovmerritt_dfs_dehnencore_in_nfw[:1]):
        numpy.random.seed(10)
        samp = dfh.sample(n=300000)
        tol = 0.07
        # rmin larger than usual to avoid low number sampling
        check_sigmar_against_jeans(
            samp,
            pot,
            tol,
            dens=lambda r: denspot.dens(r, 0),
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot[0]._scale / 3.0,
            rmax=pot[0]._scale * 10.0,
            bins=31,
        )
    return None


def test_osipkovmerritt_dehnencore_in_nfw_beta(
    setup_osipkovmerritt_dfs_dehnencore_in_nfw,
):
    osipkovmerritt_dfs_dehnencore_in_nfw = setup_osipkovmerritt_dfs_dehnencore_in_nfw
    # Use list
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = [potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)]
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras[1:], osipkovmerritt_dfs_dehnencore_in_nfw[1:]):
        numpy.random.seed(10)
        samp = dfh.sample(n=300000)
        tol = 0.07
        # rmin larger than usual to avoid low number sampling
        check_beta(
            samp,
            pot,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 3.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_osipkovmerritt_dehnencore_in_nfw_dens_directint(
    setup_osipkovmerritt_dfs_dehnencore_in_nfw,
):
    osipkovmerritt_dfs_dehnencore_in_nfw = setup_osipkovmerritt_dfs_dehnencore_in_nfw
    # Use list for both
    pot = [potential.NFWPotential(amp=2.3, a=1.3)]
    denspot = [potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)]
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras[:1], osipkovmerritt_dfs_dehnencore_in_nfw[:1]):
        tol = 3e-4
        check_dens_directint(
            dfh,
            pot,
            tol,
            lambda r: denspot[0].dens(r, 0),
            rmin=pot[0]._scale / 10.0,
            rmax=pot[0]._scale * 10.0,
            bins=3,
        )
    return None


def test_osipkovmerritt_dehnencore_in_nfw_meanvr_directint(
    setup_osipkovmerritt_dfs_dehnencore_in_nfw,
):
    osipkovmerritt_dfs_dehnencore_in_nfw = setup_osipkovmerritt_dfs_dehnencore_in_nfw
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras[1:], osipkovmerritt_dfs_dehnencore_in_nfw[1:]):
        tol = 1e-8
        check_meanvr_directint(
            dfh, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=3
        )
    return None


def test_osipkovmerritt_dehnencore_in_nfw_sigmar_directint(
    setup_osipkovmerritt_dfs_dehnencore_in_nfw,
):
    osipkovmerritt_dfs_dehnencore_in_nfw = setup_osipkovmerritt_dfs_dehnencore_in_nfw
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras[:1], osipkovmerritt_dfs_dehnencore_in_nfw[:1]):
        tol = 2e-4
        check_sigmar_against_jeans_directint(
            dfh,
            pot,
            tol,
            dens=lambda r: denspot.dens(r, 0),
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=3,
        )
    return None


def test_osipkovmerritt_dehnencore_in_nfw_beta_directint(
    setup_osipkovmerritt_dfs_dehnencore_in_nfw,
):
    osipkovmerritt_dfs_dehnencore_in_nfw = setup_osipkovmerritt_dfs_dehnencore_in_nfw
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras[1:], osipkovmerritt_dfs_dehnencore_in_nfw[1:]):
        tol = 1e-8
        check_beta_directint(
            dfh,
            tol,
            beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=3,
        )
    return None


def test_osipkovmerritt_dehnencore_in_nfw_Qoutofbounds(
    setup_osipkovmerritt_dfs_dehnencore_in_nfw,
):
    osipkovmerritt_dfs_dehnencore_in_nfw = setup_osipkovmerritt_dfs_dehnencore_in_nfw
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    ras = [2.3, 5.7]
    for ra, dfh in zip(ras, osipkovmerritt_dfs_dehnencore_in_nfw):
        assert numpy.all(
            numpy.fabs(as_numpy(dfh((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
        ), "Evaluating the Osipkov-Merritt DF at E > 0 does not give zero"
        # The next one is not actually a physical orbit...
        assert numpy.all(numpy.fabs(as_numpy(dfh((pot(0, 0) - 1e-1, 0.1)))) < 1e-8), (
            "Evaluating the Osipkov-Merritt DF at E < -GM/a does not give zero"
        )
        assert numpy.all(numpy.fabs(as_numpy(dfh((-1e-4, 1.1)))) < 1e-8), (
            "Evaluating the Osipkov-Merritt DF at Q < 0 does not give zero"
        )
    return None


################################ CONSTANT-BETA DF #############################
# Test against the known analytical solution for Hernquist
def test_constantbetadf_against_hernquist():
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    betas = [-1.7, -0.7, -0.5, -0.4, 0.0, 0.3, 0.52]
    for beta in betas:
        dfh = constantbetaHernquistdf(pot=pot, beta=beta)
        cdfh = constantbetadf(pot=pot, beta=beta, rmax=numpy.inf)
        # Check that both give the same answer for a given position
        R, vR, vT, z, vz, phi = 1.1, 0.3, 0.2, 0.9, -0.2, 2.4
        assert (
            numpy.fabs(dfh(R, vR, vT, z, vz, phi) - cdfh(R, vR, vT, z, vz, phi)) < 1e-5
        ), (
            "constantbetadf version of Hernquist does not agree with constantbetaHernquistdf"
        )
    return None


def test_constantbetadf_potential_without_rforce_jax():
    # The radial-force divisor now comes from the backend-agnostic
    # evaluateRforces, so constantbetadf works for *any* spherical potential --
    # including ones that never defined the old jax-only _rforce_jax method
    # (which previously raised AttributeError). JaffePotential is such a case.
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.JaffePotential(amp=2.0, a=1.4)
    assert not hasattr(pot, "_rforce_jax"), (
        "JaffePotential unexpectedly defines _rforce_jax (test premise invalid)"
    )
    dfj = constantbetadf(pot=pot, beta=0.0)
    Emin, potInf = float(dfj._Emin), float(dfj._potInf)
    Es = Emin + numpy.array([0.1, 0.3, 0.5, 0.7, 0.9]) * (potInf - Emin)
    fE = numpy.asarray(dfj.fE(Es))
    assert numpy.all(numpy.isfinite(fE)), "Jaffe constantbetadf fE is not finite"
    assert numpy.all(fE[fE != 0.0] > 0.0), "Jaffe constantbetadf fE is not positive"
    # out-of-bounds energy -> exactly zero (E above Phi(rmax))
    assert dfj.fE(numpy.atleast_1d(potInf + 1.0))[0] == 0.0
    return None


def test_rforce_jax_matches_forces():
    # The hand-written jax radial forces that the numpy-path constantbetadf
    # differentiates equal the potentials' radial force, and their jax
    # derivatives minus the second derivative, down to r = 1e-6 (NFW and
    # ExpTruncNFW switch to their small-r series there, where the closed forms
    # cancel). Numpy potentials, as on that path, whatever backend is forced
    if WIN32 or not _JAX_LOADED:
        return None  # skip on Windows and without jax (torch-only installs)
    import jax
    import jax.numpy as jnp

    rs = numpy.geomspace(1e-6, 1e2, 61)
    with use("numpy", force=True):
        # (potential, rtol of F_r, rtol of dF_r/dr): differentiating NFW's
        # -h(x)/r^2 cancels at r << a (as the generic chain's AD of
        # evaluateRforces does), and ExpTruncNFW's closed form cancels above its
        # series switch (r = 1e-3 a) by ~eps (a/r)^2. Both forces use the
        # potential's E_1(a/rc), but E_1((a+r)/rc) is scipy's in one and jax's
        # in the other, which differ by an ulp at some arguments from jax
        # 0.12.1 (measured 5.6e-12 in F_r; 1.2e-14 with earlier jax)
        for pot, ftol, dtol in (
            (potential.DehnenCoreSphericalPotential(amp=1.3, a=0.8), 5e-14, 3e-13),
            (potential.HernquistPotential(amp=1.7, a=1.3), 5e-14, 3e-15),
            (potential.NFWPotential(amp=2.0, a=1.6), 5e-14, 2e-9),
            (potential.PlummerPotential(amp=1.1, b=0.7), 5e-14, 1e-14),
            (potential.PowerSphericalPotential(amp=1.4, alpha=1.7), 5e-14, 3e-14),
            (
                potential.PowerSphericalPotentialwCutoff(amp=1.2, alpha=1.8, rc=1.9),
                5e-14,
                5e-14,
            ),
            (potential.ExpTruncNFWPotential(amp=1.7, a=1.3, rc=8.0), 2e-11, 2e-8),
            (
                potential.TruncatedNFWPotential(amp=1.7, a=1.3, rc=4.0, n=2),
                5e-14,
                2e-13,
            ),
            (
                potential.TruncatedHernquistPotential(amp=1.7, a=1.3, rc=0.5, n=1),
                5e-14,
                2e-13,
            ),
        ):
            name = type(pot).__name__
            fj = numpy.asarray(jax.vmap(pot._rforce_jax)(jnp.asarray(rs)))
            numpy.testing.assert_allclose(
                fj,
                potential.evaluateRforces(pot, rs, 0.0, use_physical=False),
                rtol=ftol,
                err_msg=f"{name}._rforce_jax does not match its radial force",
            )
            gj = numpy.asarray(jax.vmap(jax.grad(pot._rforce_jax))(jnp.asarray(rs)))
            numpy.testing.assert_allclose(
                gj,
                -potential.evaluateR2derivs(pot, rs, 0.0, use_physical=False),
                rtol=dtol,
                err_msg=f"jax.grad of {name}._rforce_jax does not match -R2deriv",
            )
    return None


def test_constantbetadf_numpy_chain(monkeypatch):
    # The numpy fE path's derivative chain uses the potential's hand-written
    # _rforce_jax (never evaluateRforces, whose extra primitives eager jax
    # dispatches, and compiles per array size, in every quadrature call); its
    # bucket padding changes no bit, its elementwise grad(sum(f)) reproduces
    # vmap(grad(f)) with the same force to an ulp, and the generic chain to
    # rounding. Numpy potentials (a forced backend's would take its own path)
    if WIN32 or not _JAX_LOADED:
        return None  # skip on Windows and without jax (torch-only installs)
    import importlib

    import jax

    cbmod = importlib.import_module("galpy.df.constantbetadf")

    def _no_generic(*args, **kwargs):
        raise AssertionError("the numpy fE path evaluated evaluateRforces")

    rs = numpy.geomspace(1e-3, 30.0, 37)
    with use("numpy", force=True):
        for pot, kw, gtol in (
            (potential.HernquistPotential(amp=1.7, a=1.3), {"beta": -0.3}, 3e-15),
            (potential.NFWPotential(amp=2.0, a=1.6), {"beta": -0.6}, 1e-14),
            (
                potential.TruncatedNFWPotential(amp=1.7, a=1.3, rc=4.0, n=2),
                {"beta": 0.25},
                1e-14,
            ),
            # half-integer beta: the nested-grad chain without the fE integral
            (
                potential.ExpTruncNFWPotential(amp=1.7, a=1.3, rc=8.0),
                {"twobeta": -1},
                5e-13,
            ),
        ):
            name = type(pot).__name__
            monkeypatch.setattr(cbmod, "evaluateRforces", _no_generic)
            df = constantbetadf(pot=pot, **kw)
            got = numpy.asarray(df._gradfunc(rs))
            monkeypatch.undo()
            numpy.testing.assert_array_equal(
                got,
                numpy.asarray(df._numpy_gradfunc()(rs)),
                err_msg=f"{name}: padding changes the derivative chain",
            )
            numpy.testing.assert_allclose(
                got,
                numpy.asarray(jax.vmap(df._make_func(jax.grad, pot._rforce_jax))(rs)),
                rtol=3e-16,
                err_msg=f"{name}: elementwise grad != vmap(grad)",
            )
            # the generic chain traces jax data-first
            with use("numpy", force=False):
                gen = numpy.asarray(jax.vmap(df._make_func(jax.grad))(rs))
            numpy.testing.assert_allclose(
                got,
                gen,
                rtol=gtol,
                err_msg=f"{name}: hand-written chain != the evaluateRforces chain",
            )
    return None


# For the following tests, we use a DehnenCoreSphericalPotential


@pytest.fixture(scope="module")
def setup_constantbeta_dfs_selfconsist():
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = []
    for twobeta in twobetas:
        dfh = constantbetadf(pot=pot, twobeta=twobeta)
        constantbeta_dfs_selfconsist.append(dfh)
    return constantbeta_dfs_selfconsist


def test_constantbeta_selfconsist_dehnencore_dens_spherically_symmetric(
    setup_constantbeta_dfs_selfconsist,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = setup_constantbeta_dfs_selfconsist
    for twobeta, dfh in zip(twobetas, constantbeta_dfs_selfconsist):
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        # Check spherical symmetry for different harmonics l,m
        tol = 1e-2
        check_spherical_symmetry(samp, 0, 0, tol)
        check_spherical_symmetry(samp, 1, 0, tol)
        check_spherical_symmetry(samp, 1, -1, tol)
        check_spherical_symmetry(samp, 1, 1, tol)
        check_spherical_symmetry(samp, 2, 0, tol)
        check_spherical_symmetry(samp, 2, -1, tol)
        check_spherical_symmetry(samp, 2, -2, tol)
        check_spherical_symmetry(samp, 2, 1, tol)
        check_spherical_symmetry(samp, 2, 2, tol)
        # and some higher order ones
        check_spherical_symmetry(samp, 3, 1, tol)
        check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_constantbeta_selfconsist_dehnencore_dens_massprofile(
    setup_constantbeta_dfs_selfconsist,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = setup_constantbeta_dfs_selfconsist
    for twobeta, dfh in zip(twobetas, constantbeta_dfs_selfconsist):
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        tol = 5 * 1e-3
        check_spherical_massprofile(
            samp,
            lambda r: pot.mass(r) / pot.mass(numpy.amax(as_numpy(samp.r()))),
            tol,
            skip=1000,
        )
    return None


def test_constantbeta_selfconsist_dehnencore_sigmar(setup_constantbeta_dfs_selfconsist):
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = setup_constantbeta_dfs_selfconsist
    for twobeta, dfh in zip(twobetas, constantbeta_dfs_selfconsist):
        numpy.random.seed(10)
        samp = dfh.sample(n=1000000)
        tol = 0.1
        check_sigmar_against_jeans(
            samp,
            pot,
            tol,
            beta=twobeta / 2.0,
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_constantbeta_selfconsist_dehnencore_beta(setup_constantbeta_dfs_selfconsist):
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = setup_constantbeta_dfs_selfconsist
    for twobeta, dfh in zip(twobetas, constantbeta_dfs_selfconsist):
        numpy.random.seed(10)
        samp = dfh.sample(n=1000000)
        tol = 0.1
        # rmin larger than usual to avoid low number sampling
        check_beta(
            samp,
            pot,
            tol,
            beta=twobeta / 2.0,
            rmin=pot._scale / 3.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


def test_constantbeta_selfconsist_dehnencore_dens_directint(
    setup_constantbeta_dfs_selfconsist,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = setup_constantbeta_dfs_selfconsist
    for twobeta, dfh in zip(twobetas, constantbeta_dfs_selfconsist):
        tol = 1e-4
        check_dens_directint(
            dfh,
            pot,
            tol,
            lambda r: pot.dens(r, 0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=3,
        )
    return None


def test_constantbeta_selfconsist_dehnencore_meanvr_directint(
    setup_constantbeta_dfs_selfconsist,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = setup_constantbeta_dfs_selfconsist
    for twobeta, dfh in zip(twobetas, constantbeta_dfs_selfconsist):
        tol = 1e-8
        check_meanvr_directint(
            dfh, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=3
        )
    return None


def test_constantbeta_selfconsist_dehnencore_sigmar_directint(
    setup_constantbeta_dfs_selfconsist,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = setup_constantbeta_dfs_selfconsist
    for twobeta, dfh in zip(twobetas, constantbeta_dfs_selfconsist):
        tol = 1e-4
        check_sigmar_against_jeans_directint(
            dfh,
            pot,
            tol,
            beta=twobeta / 2.0,
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=3,
        )
    return None


# We don't do this test, because it is trivially satisfied by
# any f(E,L) = L^(-2beta) f1(E)
# def test_constantbeta_selfconsist_dehnencore_beta_directint():
#    if WIN32: return None # skip on Windows, because no JAX
#    pot= potential.DehnenCoreSphericalPotential(amp=2.5,a=1.15)
#    twobetas= [-1]
#    for twobeta,dfh in zip(twobetas,constantbeta_dfs_selfconsist):
#        tol= 1e-8
#        check_beta_directint(dfh,tol,beta=twobeta/2.,
#                             rmin=pot._scale/10.,
#                             rmax=pot._scale*10.,
#                             bins=3)
#    return None


# Test that integrating the differential energy distribution dMdE over all energies equals the total mass
def test_constantbeta_selfconsist_dehnencore_dMdE_integral(
    setup_constantbeta_dfs_selfconsist,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = setup_constantbeta_dfs_selfconsist
    for twobeta, dfh in zip(twobetas, constantbeta_dfs_selfconsist):
        tol = 1e-10
        check_dMdE_integral(dfh, tol)
    return None


def test_constantbeta_selfconsist_dehnencore_Qoutofbounds(
    setup_constantbeta_dfs_selfconsist,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = setup_constantbeta_dfs_selfconsist
    for twobeta, dfh in zip(twobetas, constantbeta_dfs_selfconsist):
        assert numpy.all(
            numpy.fabs(as_numpy(dfh((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
        ), "Evaluating the constant-beta DF at E > 0 does not give zero"
        # The next one is not actually a physical orbit...
        assert numpy.all(numpy.fabs(as_numpy(dfh((pot(0, 0) - 1e-1, 0.1)))) < 1e-8), (
            "Evaluating the constant-beta DF at E < -GM/a does not give zero"
        )
        assert numpy.all(numpy.fabs(as_numpy(dfh((-1e-4, 1.1)))) < 1e-8), (
            "Evaluating the constantbeta DF at Q < 0 does not give zero"
        )
    return None


# Also some tests with rmin in sampling
def test_constantbeta_selfconsist_dehnencore_rmin_inbounds(
    setup_constantbeta_dfs_selfconsist,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    twobetas = [-1]
    constantbeta_dfs_selfconsist = setup_constantbeta_dfs_selfconsist
    rmin = 0.5
    for twobeta, dfh in zip(twobetas, constantbeta_dfs_selfconsist):
        samp = dfh.sample(n=1000000, rmin=rmin)
        assert numpy.min(as_numpy(samp.r())) >= rmin, "Sample minimum r less than rmin"
        # Change rmin
        samp = dfh.sample(n=1000000, rmin=rmin + 1.0)
        assert numpy.min(as_numpy(samp.r())) >= rmin + 1.0, (
            "Sample minimum r less than rmin"
        )
    return None


# For the following tests, we use a DehnenCoreSphericalPotential embedded in
# an NFW halo


@pytest.fixture(scope="module")
def setup_constantbeta_dfs_dehnencore_in_nfw():
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    betas = [0.25]
    constantbeta_dfs_dehnencore_in_nfw = []
    for beta in betas:
        dfh = constantbetadf(pot=pot, denspot=denspot, beta=beta)
        constantbeta_dfs_dehnencore_in_nfw.append(dfh)
    return constantbeta_dfs_dehnencore_in_nfw


def test_constantbeta_dehnencore_in_nfw_dens_spherically_symmetric(
    setup_constantbeta_dfs_dehnencore_in_nfw,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    constantbeta_dfs_dehnencore_in_nfw = setup_constantbeta_dfs_dehnencore_in_nfw
    for dfh in constantbeta_dfs_dehnencore_in_nfw:
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        # Check spherical symmetry for different harmonics l,m
        tol = 1e-2
        check_spherical_symmetry(samp, 0, 0, tol)
        check_spherical_symmetry(samp, 1, 0, tol)
        check_spherical_symmetry(samp, 1, -1, tol)
        check_spherical_symmetry(samp, 1, 1, tol)
        check_spherical_symmetry(samp, 2, 0, tol)
        check_spherical_symmetry(samp, 2, -1, tol)
        check_spherical_symmetry(samp, 2, -2, tol)
        check_spherical_symmetry(samp, 2, 1, tol)
        check_spherical_symmetry(samp, 2, 2, tol)
        # and some higher order ones
        check_spherical_symmetry(samp, 3, 1, tol)
        check_spherical_symmetry(samp, 9, -6, tol)
    return None


def test_constantbeta_dehnencore_in_nfw_dens_massprofile(
    setup_constantbeta_dfs_dehnencore_in_nfw,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    constantbeta_dfs_dehnencore_in_nfw = setup_constantbeta_dfs_dehnencore_in_nfw
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    betas = [0.25]
    for beta, dfh in zip(betas, constantbeta_dfs_dehnencore_in_nfw):
        numpy.random.seed(10)
        samp = dfh.sample(n=100000)
        tol = 5 * 1e-3
        check_spherical_massprofile(
            samp,
            lambda r: denspot.mass(r) / denspot.mass(numpy.amax(as_numpy(samp.r()))),
            tol,
            skip=1000,
        )
    return None


def test_constantbeta_dehnencore_in_nfw_sigmar(
    setup_constantbeta_dfs_dehnencore_in_nfw,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    constantbeta_dfs_dehnencore_in_nfw = setup_constantbeta_dfs_dehnencore_in_nfw
    # Use list
    pot = potential.CompositePotential([potential.NFWPotential(amp=2.3, a=1.3)])
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    betas = [0.25]
    for beta, dfh in zip(betas, constantbeta_dfs_dehnencore_in_nfw):
        numpy.random.seed(10)
        samp = dfh.sample(n=1000000)
        tol = 0.07
        # rmin larger than usual to avoid low number sampling
        check_sigmar_against_jeans(
            samp,
            pot,
            tol,
            dens=lambda r: denspot.dens(r, 0),
            beta=beta,
            rmin=pot[0]._scale / 3.0,
            rmax=pot[0]._scale * 10.0,
            bins=31,
        )
    return None


def test_constantbeta_dehnencore_in_nfw_beta(
    setup_constantbeta_dfs_dehnencore_in_nfw,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    constantbeta_dfs_dehnencore_in_nfw = setup_constantbeta_dfs_dehnencore_in_nfw
    # Use list
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = [potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)]
    betas = [0.25]
    for beta, dfh in zip(betas, constantbeta_dfs_dehnencore_in_nfw):
        numpy.random.seed(10)
        samp = dfh.sample(n=1000000)
        tol = 0.07
        # rmin larger than usual to avoid low number sampling
        check_beta(
            samp,
            pot,
            tol,
            beta=beta,
            rmin=pot._scale / 3.0,
            rmax=pot._scale * 10.0,
            bins=31,
        )
    return None


# Here in this case so it gets run before fE is changed for directint tests
def test_constantbeta_dehnencore_in_nfw_Qoutofbounds(
    setup_constantbeta_dfs_dehnencore_in_nfw,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    constantbeta_dfs_dehnencore_in_nfw = setup_constantbeta_dfs_dehnencore_in_nfw
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    betas = [0.25]
    for beta, dfh in zip(betas, constantbeta_dfs_dehnencore_in_nfw):
        assert numpy.all(
            numpy.fabs(as_numpy(dfh((numpy.arange(0.1, 10.0, 0.1), 1.1)))) < 1e-8
        ), "Evaluating the constantbeta DF at E > 0 does not give zero"
        # The next one is not actually a physical orbit...
        assert numpy.all(numpy.fabs(as_numpy(dfh((pot(0, 0) - 1e-1, 0.1)))) < 1e-8), (
            "Evaluating the constantbeta DF at E < -GM/a does not give zero"
        )
        assert numpy.all(numpy.fabs(as_numpy(dfh((-1e-4, 1.1)))) < 1e-8), (
            "Evaluating the constantbeta DF at Q < 0 does not give zero"
        )
    return None


def test_constantbeta_dehnencore_in_nfw_dens_directint(
    setup_constantbeta_dfs_dehnencore_in_nfw,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    constantbeta_dfs_dehnencore_in_nfw = setup_constantbeta_dfs_dehnencore_in_nfw
    # Use list for both
    pot = [potential.NFWPotential(amp=2.3, a=1.3)]
    denspot = [potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)]
    betas = [0.25]
    for beta, dfh in zip(betas, constantbeta_dfs_dehnencore_in_nfw):
        dfh._ensure_fE_interp()  # (not only when an earlier test built it)
        dfh.fE = lambda x: dfh._fE_interp(x)
        tol = 3e-4
        check_dens_directint(
            dfh,
            pot,
            tol,
            lambda r: denspot[0].dens(r, 0),
            rmin=pot[0]._scale / 10.0,
            rmax=pot[0]._scale * 10.0,
            bins=3,
        )
    return None


def test_constantbeta_dehnencore_in_nfw_meanvr_directint(
    setup_constantbeta_dfs_dehnencore_in_nfw,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    constantbeta_dfs_dehnencore_in_nfw = setup_constantbeta_dfs_dehnencore_in_nfw
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    betas = [0.25]
    for beta, dfh in zip(betas, constantbeta_dfs_dehnencore_in_nfw):
        dfh._ensure_fE_interp()  # (not only when an earlier test built it)
        dfh.fE = lambda x: dfh._fE_interp(x)
        tol = 1e-8
        check_meanvr_directint(
            dfh, pot, tol, rmin=pot._scale / 10.0, rmax=pot._scale * 10.0, bins=3
        )
    return None


def test_constantbeta_dehnencore_in_nfw_sigmar_directint(
    setup_constantbeta_dfs_dehnencore_in_nfw,
):
    if WIN32:
        return None  # skip on Windows, because no JAX
    constantbeta_dfs_dehnencore_in_nfw = setup_constantbeta_dfs_dehnencore_in_nfw
    pot = potential.NFWPotential(amp=2.3, a=1.3)
    denspot = potential.DehnenCoreSphericalPotential(amp=2.5, a=1.15)
    betas = [0.25]
    for beta, dfh in zip(betas, constantbeta_dfs_dehnencore_in_nfw):
        dfh._ensure_fE_interp()  # (not only when an earlier test built it)
        dfh.fE = lambda x: dfh._fE_interp(x)
        tol = 2e-4
        check_sigmar_against_jeans_directint(
            dfh,
            pot,
            tol,
            dens=lambda r: denspot.dens(r, 0),
            beta=beta,
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=3,
        )
    return None


# def test_constantbeta_dehnencore_in_nfw_beta_directint():
#    if WIN32: return None # skip on Windows, because no JAX
#    pot= potential.NFWPotential(amp=2.3,a=1.3)
#    denspot= potential.DehnenCoreSphericalPotential(amp=2.5,a=1.15)
#    betas= [0.25]
#    for beta,dfh in zip(betas,constantbeta_dfs_dehnencore_in_nfw):
#        dfh.fE= lambda x: dfh._fE_interp(x)
#        tol= 1e-8
#        check_beta_directint(dfh,tol,beta=beta,
#                             rmin=pot._scale/10.,
#                             rmax=pot._scale*10.,
#                             bins=3)
#    return None


############ FURTHER TESTS OF CONSTANTBETADF FOR DIFFERENT POTENTIALS##########
# If you implement the required potential derivatives and force in JAX,
# add your potential to the tests here; use a quick twobeta (odd int)!
def test_constantbeta_differentpotentials_dens_directint():
    if WIN32:
        return None  # skip on Windows, because no JAX
    # Combinations of potentials and betas
    pots = [
        potential.HernquistPotential(amp=2.3, a=1.3),
        potential.PowerSphericalPotential(amp=1.3, alpha=1.9),
        potential.PlummerPotential(amp=2.3, b=1.3),
        potential.PowerSphericalPotentialwCutoff(amp=1.3, alpha=1.9, rc=1.2),
    ]
    twobetas = [-1 for pot in pots]
    tols = [1e-3 for pot in pots]
    for pot, twobeta, tol in zip(pots, twobetas, tols):
        dfh = constantbetadf(pot=pot, twobeta=twobeta)
        check_dens_directint(
            dfh,
            pot,
            tol,
            lambda r: pot.dens(r, 0),
            rmin=pot._scale / 10.0 if hasattr(pot, "_scale") else 0.1,
            rmax=pot._scale * 10.0 if hasattr(pot, "_scale") else 10.0,
            bins=11,
        )
    return None


def test_constantbeta_powerspherwcut_densityunderflow_dens_directint():
    if WIN32:
        return None  # skip on Windows, because no JAX
    # The default PowerSphericalPotentialwCutoff's density underflows to zero
    # far out, where f(E) = 0; the start of the f(E) integral for a
    # non-half-integer beta was searched for until it overflowed there
    pot = potential.PowerSphericalPotentialwCutoff()
    dfh = constantbetadf(pot=pot, beta=0.3)
    check_dens_directint(
        dfh, pot, 1e-4, lambda r: pot.dens(r, 0), rmin=3.0, rmax=3.0, bins=1
    )
    return None


def test_constantbeta_exptruncnfw_dens_directint():
    if WIN32:
        return None  # skip on Windows, because no JAX
    # constant-beta uses the potential's _ddenstwobetadr and evaluateRforces (via
    # JAX autodiff); twobeta=-1 (beta=-1/2) is the demanding half-integer case
    # (nested grad). Check the DF reproduces the ExpTruncNFW density. A finite
    # rmax is used because of the finite truncation mass.
    pot = potential.ExpTruncNFWPotential(amp=1.3, a=1.5, rc=8.0)
    dfh = constantbetadf(pot=pot, twobeta=-1, rmax=10.0 * 8.0)
    check_dens_directint(
        dfh,
        pot,
        1e-3,
        lambda r: pot.dens(r, 0),
        rmin=pot._scale / 10.0,
        rmax=pot._scale * 10.0,
        bins=11,
    )
    return None


def test_constantbeta_truncatedtwopower_dens_directint():
    if WIN32:
        return None  # skip on Windows, because no JAX
    # as for ExpTruncNFW: constant-beta uses _ddenstwobetadr
    for pot in [mk() for mk in _TRUNCATED_TWOPOWER.values()]:
        dfh = constantbetadf(pot=pot, twobeta=-1)
        check_dens_directint(
            dfh,
            pot,
            1e-3,
            lambda r: pot.dens(r, 0),
            rmin=pot._scale / 10.0,
            rmax=pot._scale * 10.0,
            bins=11,
        )
    return None


def test_truncatedtwopower_density_derivatives():
    # _ddensdr, _d2densdr2 and _ddenstwobetadr (the derivatives the spherical
    # DFs use) against complex-step derivatives (exact to round-off; evaluated
    # in numpy, also under a forced backend) of the density and of _ddensdr,
    # from inside the core to far beyond the truncation, for both profiles and
    # several n and rc
    from galpy.backend import use

    betas = (0.0, 0.5, -0.5, 1.0)
    for cls in (potential.TruncatedNFWPotential, potential.TruncatedHernquistPotential):
        for n, rc in ((1, 0.3), (3, 7.0)):
            pot = cls(amp=1.7, a=1.3, rc=rc, n=n)
            with use("numpy", force=True):  # numpy parameters too
                potn = cls(amp=1.7, a=1.3, rc=rc, n=n)
            dens = lambda r: potn._amp * potn._rdens(r)
            for r in (1e-4, 0.05, 0.9, 4.0, 60.0, 1e3):
                h = 1e-30 * r
                cstep = lambda f: f(r + 1j * h).imag / h
                with use("numpy", force=True):
                    scale = dens(r) / r  # the derivatives can pass through zero
                    want = [cstep(dens), cstep(potn._ddensdr)] + [
                        cstep(lambda x: dens(x) * x ** (2.0 * beta)) for beta in betas
                    ]
                got = [pot._ddensdr(r), pot._d2densdr2(r)] + [
                    pot._ddenstwobetadr(r, beta=beta) for beta in betas
                ]
                scales = [scale, scale / r] + [scale * r ** (2.0 * b) for b in betas]
                for g, w, sc in zip(got, want, scales):
                    assert numpy.fabs(float(as_numpy(g)) - w) < 1e-12 * sc, (
                        f"{cls.__name__} n={n} rc={rc} r={r}: {g} vs {w}"
                    )
    # with a time-dependent rc, the derivatives use rc(t)
    pt = potential.TruncatedNFWPotential(rc=[2.0, 3.0, 5.0], tgrid=[0.0, 1.0, 2.0])
    ps = potential.TruncatedNFWPotential(rc=3.0)
    for m in ("_ddensdr", "_d2densdr2"):
        assert (
            numpy.fabs(
                float(as_numpy(getattr(pt, m)(1.1, t=1.0)))
                / float(as_numpy(getattr(ps, m)(1.1)))
                - 1
            )
            < 1e-14
        )
    return None


# calls the jax internals directly; a forced torch would route their helpers to torch
@pytest.mark.backend_managed
def test_truncatedtwopower_rforce_jax():
    # the jax radial force that constantbetadf differentiates, in every regime
    # (the small-r series included), and its jax derivatives
    if WIN32 or not _JAX_LOADED:
        return None  # skip on Windows and without jax (torch-only installs)
    import jax
    import jax.numpy as jnp

    rs = numpy.array([1e-6, 1e-3, 0.05, 0.13, 0.9, 4.0, 60.0, 1e3, 1e5])
    general = lambda **kw: potential.TruncatedTwoPowerSphericalPotential(beta=3.4, **kw)
    tables = lambda **kw: general(interpolate=True, **kw)
    # (with tables, jax integrates where numpy interpolates them, and their
    # second derivative uses the exact density)
    for cls, rtol, rtol_grad in (
        (potential.TruncatedNFWPotential, 1e-14, 1e-13),
        (potential.TruncatedHernquistPotential, 1e-14, 1e-13),
        (general, 1e-13, 1e-13),
        (tables, 1e-11, 1e-9),
    ):
        for n, rc in ((1, 0.3), (3, 7.0)):
            pot = cls(amp=1.7, a=1.3, rc=rc, n=n)
            fj = numpy.asarray(jax.vmap(pot._rforce_jax)(jnp.asarray(rs)))
            # (XLA orders the arithmetic differently: a few ulps)
            numpy.testing.assert_allclose(fj, pot._amp * pot._rforce(rs), rtol=rtol)
            # d F_r / dr = -d^2 Phi / dr^2
            gj = numpy.asarray(jax.vmap(jax.grad(pot._rforce_jax))(jnp.asarray(rs)))
            numpy.testing.assert_allclose(
                gj, -pot._amp * pot._r2deriv(rs), rtol=rtol_grad
            )
            # constantbetadf differentiates _ddenstwobetadr with jax
            for beta in (0.0, -0.5):
                gd = jax.vmap(jax.grad(lambda r: pot._ddenstwobetadr(r, beta=beta)))
                h = 1e-30 * rs
                numpy.testing.assert_allclose(
                    numpy.asarray(gd(jnp.asarray(rs))),
                    pot._ddenstwobetadr(rs + 1j * h, beta=beta).imag / h,
                    rtol=1e-12,
                )
    return None


# calls the jax internals directly; a forced torch would route their helpers to torch
@pytest.mark.backend_managed
def test_exptruncnfw_ddenstwobetadr_and_rforce_jax():
    # Direct checks of the two JAX functions that the anisotropic (OM /
    # constant-beta) DFs use for ExpTruncNFWPotential.
    if WIN32 or not _JAX_LOADED:
        return None  # skip on Windows and without jax (torch-only installs)
    pot = potential.ExpTruncNFWPotential(amp=1.7, a=1.3, rc=8.0)
    # _ddenstwobetadr(r, beta) == d/dr[rho(r) r^(2beta)] (finite differences)
    h = 1e-6
    for beta in [0.0, 0.5, -0.5, 1.0]:
        for r in [0.4, 1.3, 5.0]:
            g = lambda x: pot._amp * pot._rdens(x) * x ** (2.0 * beta)
            fd = (g(r + h) - g(r - h)) / (2.0 * h)
            assert numpy.fabs(
                float(pot._ddenstwobetadr(r, beta=beta)) - fd
            ) < 1e-5 * numpy.fabs(fd), (
                "ExpTruncNFW _ddenstwobetadr != d/dr[rho r^(2beta)]"
            )
    # at beta=0 it reduces to _ddensdr
    for r in [0.4, 1.3, 5.0]:
        assert numpy.fabs(
            float(pot._ddenstwobetadr(r, beta=0)) - pot._ddensdr(r)
        ) < 1e-5 * numpy.fabs(pot._ddensdr(r)), (
            "ExpTruncNFW _ddenstwobetadr(beta=0) does not reduce to _ddensdr"
        )
    # _rforce_jax(r) == amp * _rforce(r) (the internal Python radial force);
    # JAX defaults to float32, so this is the looser float32-limited check
    for r in [0.5, 1.3, 8.0]:
        py = pot._amp * float(pot._rforce(numpy.asarray(r)))
        assert numpy.fabs(float(pot._rforce_jax(r)) - py) < 1e-4 * numpy.fabs(py), (
            "ExpTruncNFW _rforce_jax does not match amp * _rforce"
        )
    return None


def test_constantbetadf_float64_without_jax_x64():
    # constantbetadf's numpy fE path takes its derivatives with jax, in float64
    # even when jax's 64-bit mode is off (the user's default; this file turns
    # it on): the same DF with it off, for the fE integral and the
    # half-integer beta derivative. Numpy potentials, as on that path
    if WIN32 or not _JAX_LOADED:
        return None  # skip on Windows and without jax (torch-only installs)
    import importlib

    import jax.numpy as jnp

    enable_x64 = importlib.import_module("galpy.df.constantbetadf")._enable_x64
    rE = numpy.array([1e-3, 1e-2, 0.1, 1.0, 10.0])
    with use("numpy", force=True):
        for pot, kw in (
            (potential.NFWPotential(amp=2.0, a=1.6), {"beta": -0.6}),
            (
                potential.ExpTruncNFWPotential(amp=1.7, a=1.3, rc=8.0),
                {"twobeta": -1, "rmax": 80.0},
            ),
        ):
            E = potential.evaluatePotentials(pot, rE, 0.0, use_physical=False)
            want = constantbetadf(pot=pot, **kw).fE(E)
            with enable_x64(False):
                got = constantbetadf(pot=pot, **kw).fE(E)
                assert jnp.asarray(1.0).dtype == jnp.float32, "x64 not restored"
            numpy.testing.assert_array_equal(
                got, want, err_msg=f"{type(pot).__name__}: fE differs without x64"
            )
    return None


################# INTERPOLATED POTENTIALS IN DFS ##############################


# Eddington DFs with interpolated potentials
def test_eddington_interpolatedpotentials_dens_directint():
    # Some potentials
    pots = [
        potential.HernquistPotential(amp=1.3, a=0.8),
    ]
    tols = [1e-3 for pot in pots]
    rmins = [0.1]
    for pot, tol, rmin in zip(pots, tols, rmins):
        ipot = potential.interpSphericalPotential(
            rforce=pot, rgrid=numpy.geomspace(0.001, 100.0, 10001)
        )
        # Make sure to use the actual galpy potential for denspot
        dfh = eddingtondf(pot=ipot, denspot=pot)
        check_dens_directint(
            dfh, pot, tol, lambda r: pot.dens(r, 0), rmin=rmin, rmax=10.0, bins=5
        )
    return None


def test_eddington_interpolatedpotentials_meanvr_directint():
    # Some potentials
    pots = [potential.PlummerPotential(amp=2.3, b=1.3)]
    tols = [1e-3 for pot in pots]
    rmins = [0.2]
    for pot, tol, rmin in zip(pots, tols, rmins):
        ipot = potential.interpSphericalPotential(
            rforce=pot, rgrid=numpy.geomspace(0.001, 100.0, 10001)
        )
        # Make sure to use the actual galpy potential for denspot
        dfh = eddingtondf(pot=ipot, denspot=pot)
        check_meanvr_directint(dfh, pot, tol, rmin=rmin, rmax=10.0, bins=5)
    return None


def test_eddington_interpolatedpotentials_sigmar():
    # Some potentials, make sure to use something stable for denspot
    denspot = potential.HernquistPotential(amp=1.3, a=0.8)
    pots = [potential.NFWPotential(amp=1.3, a=1.5)]
    tols = [5e-2 for pot in pots]
    rmins = [0.2]
    for pot, tol, rmin in zip(pots, tols, rmins):
        ipot = potential.interpSphericalPotential(
            rforce=pot, rgrid=numpy.geomspace(0.001, 100.0, 10001)
        )
        # Make sure to use the actual galpy potential for denspot
        dfh = eddingtondf(pot=ipot, denspot=denspot)
        numpy.random.seed(10)
        samp = dfh.sample(n=1000000)
        # rmin larger than usual to avoid low number sampling
        check_sigmar_against_jeans(
            samp,
            pot,
            tol,
            dens=lambda r: denspot.dens(r, 0),
            rmin=rmin,
            rmax=10.0,
            bins=31,
        )
    return None


# Constant beta DFs with interpolated potentials
def test_constantbeta_interpolatedpotentials_dens_directint():
    if WIN32:
        return None  # skip on Windows, because no JAX
    # Combinations of potentials and betas
    pots = [potential.HernquistPotential(amp=1.3, a=0.8)]
    twobetas = [-1, 1]
    tols = [1e-2 for pot in pots]
    rmins = [0.1]
    # Also test interpolated spherical potentials as source potential
    for pot, tol, rmin in zip(pots, tols, rmins):
        # Important for rgrid to extend far beyond the test range
        ipot = potential.interpSphericalPotential(
            rforce=pot, rgrid=numpy.geomspace(0.001, 100.0, 10001)
        )
        for twobeta in twobetas:
            # Make sure to use the actual galpy potential for denspot
            dfh = constantbetadf(pot=ipot, denspot=pot, twobeta=twobeta)
            check_dens_directint(
                dfh, pot, tol, lambda r: pot.dens(r, 0), rmin=rmin, rmax=10.0, bins=5
            )
    return None


def test_constantbeta_interpolatedpotentials_beta():
    if WIN32:
        return None  # skip on Windows, because no JAX
    # Combinations of potentials and betas, make sure to use something stable for denspot
    denspot = potential.HernquistPotential(amp=1.3, a=0.8)
    pots = [potential.NFWPotential(amp=1.3, a=1.5)]
    twobetas = [-1, 1]
    tols = [5e-2 for pot in pots]
    rmins = [0.2]
    for pot, tol, rmin in zip(pots, tols, rmins):
        ipot = potential.interpSphericalPotential(
            rforce=pot, rgrid=numpy.geomspace(0.001, 100.0, 10001)
        )
        for twobeta in twobetas:
            # Make sure to use the actual galpy potential for denspot
            dfh = constantbetadf(pot=ipot, denspot=denspot, twobeta=twobeta)
            numpy.random.seed(10)
            samp = dfh.sample(n=2000000)
            check_beta(samp, pot, tol, beta=twobeta / 2, rmin=rmin, rmax=10.0, bins=31)
    return None


# Test errors and warnings are raised correctly when using interpSphericalPotential
def test_constantbeta_interpolatedpotentials_beta_lt_neg05():
    if WIN32:
        return None  # skip on Windows, because no JAX
    pot = potential.HernquistPotential(amp=1.3, a=0.8)
    ipot = potential.interpSphericalPotential(rforce=pot)
    with pytest.raises(RuntimeError) as excinfo:
        dfh = constantbetadf(pot=ipot, denspot=pot, twobeta=-2)
    assert (
        str(excinfo.value)
        == "constantbetadf with beta < -0.5 is not supported for use with interpSphericalPotential."
    ), (
        "Error message when beta < -0.5 while using interpSphericalPotential is incorrect"
    )


def test_eddington_interpolatedpotentials_rmin():
    pot = potential.HernquistPotential(amp=1.3, a=0.8)
    rmin = 0.2
    ipot = potential.interpSphericalPotential(
        rforce=pot, rgrid=numpy.geomspace(rmin, 100.0, 10001)
    )
    dfh = eddingtondf(pot=ipot, denspot=pot, rmax=10.0)
    with pytest.warns(galpyWarning) as record:
        samp = dfh.sample(n=100)
    raisedWarning = False
    for rec in record:
        # check that the message matches
        raisedWarning += (
            str(rec.message.args[0])
            == "Interpolated potential grid rmin is larger than the rmin to be used for the v_vesc_interpolator grid. This may adversely affect the generated samples. Proceed with care!"
        )
    assert raisedWarning, (
        "Using an interpolated potential with rmin smaller than the rmin to be used for the v_vesc_interpolator grid should have raised a warning, but didn't"
    )


def test_eddington_interpolatedpotentials_rmax():
    pot = potential.HernquistPotential(amp=1.3, a=0.8)
    rmax = 10.0
    ipot = potential.interpSphericalPotential(
        rforce=pot, rgrid=numpy.geomspace(0.001, rmax, 10001)
    )
    with pytest.warns(galpyWarning) as record:
        dfh = eddingtondf(pot=ipot, denspot=pot)
    raisedWarning = False
    for rec in record:
        # check that the message matches
        raisedWarning += (
            str(rec.message.args[0])
            == "The interpolated potential's rmax is smaller than the DF's rmax"
        )
    assert raisedWarning, (
        "Using an interpolated potential with rmax smaller than the DF's rmax should have raised a warning, but didn't"
    )


########################### TESTS OF ERRORS AND WARNINGS#######################


def test_isotropic_hernquist_nopot():
    with pytest.raises(AssertionError) as excinfo:
        dfh = isotropicHernquistdf()
    assert str(excinfo.value) == "pot= must be potential.HernquistPotential", (
        "Error message when not supplying the potential is incorrect"
    )
    return None


def test_isotropic_hernquist_wrongpot():
    pot = potential.JaffePotential(amp=2.0, a=1.3)
    with pytest.raises(AssertionError) as excinfo:
        dfh = isotropicHernquistdf(pot=pot)
    assert str(excinfo.value) == "pot= must be potential.HernquistPotential", (
        "Error message when not supplying the potential is incorrect"
    )
    return None


def test_anisotropic_hernquist_nopot():
    with pytest.raises(AssertionError) as excinfo:
        dfh = constantbetaHernquistdf()
    assert str(excinfo.value) == "pot= must be potential.HernquistPotential", (
        "Error message when not supplying the potential is incorrect"
    )
    return None


def test_anisotropic_hernquist_wrongpot():
    pot = potential.JaffePotential(amp=2.0, a=1.3)
    with pytest.raises(AssertionError) as excinfo:
        dfh = constantbetaHernquistdf(pot=pot)
    assert str(excinfo.value) == "pot= must be potential.HernquistPotential", (
        "Error message when not supplying the potential is incorrect"
    )
    return None


def test_anisotropic_hernquist_negdf():
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    # beta > 0.5 has negative DF parts
    dfh = constantbetaHernquistdf(pot=pot, beta=0.7)
    with pytest.warns(galpyWarning) as record:
        samp = dfh.sample(n=100)
    raisedWarning = False
    for rec in record:
        # check that the message matches
        raisedWarning += (
            str(rec.message.args[0])
            == "The DF appears to have negative regions; we'll try to ignore these for sampling the DF, but this may adversely affect the generated samples. Proceed with care!"
        )
    assert raisedWarning, (
        "Using an anisotropic Hernquist DF that has negative parts should have raised a warning, but didn't"
    )


############################# TESTS OF UNIT HANDLING###########################


# Test that setting up a DF with unit conversion parameters that are
# incompatible with that of the underlying potential fails
def test_isotropic_hernquist_incompatibleunits():
    pot = potential.HernquistPotential(amp=2.0, a=1.3, ro=9.0, vo=210.0)
    with pytest.raises(RuntimeError):
        dfh = isotropicHernquistdf(pot=pot, ro=8.0, vo=210.0)
    with pytest.raises(RuntimeError):
        dfh = isotropicHernquistdf(pot=pot, ro=9.0, vo=230.0)
    with pytest.raises(RuntimeError):
        dfh = isotropicHernquistdf(pot=pot, ro=8.0, vo=230.0)
    return None


# Test that setting up a DF with unit conversion parameters that are
# incompatible between the potential and the density fails
def test_eddington_pot_denspot_incompatibleunits():
    pot = potential.HernquistPotential(amp=2.0, a=1.3, ro=9.0, vo=210.0)
    denspot = potential.NFWPotential(amp=2.0, a=1.3, ro=8.0, vo=200.0)
    with pytest.raises(RuntimeError):
        denspot = potential.NFWPotential(amp=2.0, a=1.3, ro=8.0, vo=210.0)
        dfh = eddingtondf(pot=pot, denspot=denspot)
    with pytest.raises(RuntimeError):
        denspot = potential.NFWPotential(amp=2.0, a=1.3, ro=9.0, vo=230.0)
        dfh = eddingtondf(pot=pot, denspot=denspot)
    with pytest.raises(RuntimeError):
        denspot = potential.NFWPotential(amp=2.0, a=1.3, ro=8.0, vo=230.0)
        dfh = eddingtondf(pot=pot, denspot=denspot)
    return None


################### TESTS FOR DIVERGENT POTENTIALS (ISSUE #719) ################


def test_eddington_powerspherical_divergent_auto_rmin():
    # Test that PowerSphericalPotential with alpha > 2 auto-sets rmin with warning
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    with pytest.warns(galpyWarning) as record:
        dfp = eddingtondf(pot=pot, rmax=1e4)
    raisedWarning = False
    for rec in record:
        raisedWarning += "diverges at r=0" in str(rec.message.args[0])
    assert raisedWarning, (
        "PowerSphericalPotential with alpha > 2 should warn about divergence"
    )
    assert dfp._rmin > 0, "rmin should be auto-set to positive value"
    # Verify sampling works
    numpy.random.seed(42)
    samp = dfp.sample(n=10)
    assert len(samp) == 10, "Sampling should work with auto-set rmin"
    return None


def test_eddington_powerspherical_explicit_rmin_no_warning():
    # Test that explicit rmin suppresses warning
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Should not raise any warning when rmin is explicit
        dfp = eddingtondf(pot=pot, rmax=1e4, rmin=1e-6)
    assert dfp._rmin == 1e-6, "rmin should be set to explicit value"
    return None


def test_eddington_kepler_raises():
    # Test that KeplerPotential raises ValueError (point mass has no density)
    pot = potential.KeplerPotential(amp=1.0)
    with pytest.raises(ValueError) as excinfo:
        dfp = eddingtondf(pot=pot)
    assert "point mass" in str(excinfo.value), "Error message should mention point mass"
    return None


def test_eddington_powerspherical_alpha3_raises():
    # Test that PowerSphericalPotential with alpha >= 3 raises ValueError
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=3.0)
    with pytest.raises(ValueError) as excinfo:
        dfp = eddingtondf(pot=pot)
    assert "alpha=3.0 >= 3" in str(excinfo.value), (
        "Error message should mention alpha >= 3"
    )
    return None


def test_eddington_powerspherical_composite_divergent():
    # Test that a composite potential containing a divergent potential is detected
    pot1 = potential.HernquistPotential(amp=1.0, a=1.0)
    pot2 = potential.PowerSphericalPotential(amp=0.5, alpha=2.5)
    with pytest.warns(galpyWarning) as record:
        dfp = eddingtondf(pot=pot1 + pot2, rmax=1e4)
    raisedWarning = False
    for rec in record:
        raisedWarning += "diverges at r=0" in str(rec.message.args[0])
    assert raisedWarning, (
        "Composite potential containing divergent potential should warn"
    )
    return None


def test_eddington_nfw_rmin_accepted():
    # Test that specifying rmin for a non-divergent potential is accepted
    pot = potential.NFWPotential(amp=1.0, a=1.0)
    # Should not raise - rmin is accepted for all potentials
    dfp = eddingtondf(pot=pot, rmin=1e-4)
    assert dfp._rmin == 1e-4, "rmin should be set to provided value"
    return None


def test_eddington_jaffe_divergent_auto_rmin():
    # Test that JaffePotential (divergent but not PowerSpherical) auto-sets rmin
    pot = potential.JaffePotential(amp=1.0, a=1.0)
    with pytest.warns(galpyWarning) as record:
        dfp = eddingtondf(pot=pot, rmax=1e4)
    raisedWarning = False
    for rec in record:
        raisedWarning += "diverges at r=0" in str(rec.message.args[0])
    assert raisedWarning, "JaffePotential should warn about divergence at r=0"
    assert dfp._rmin > 0, "rmin should be auto-set to positive value"
    return None


def test_eddington_hernquist_no_warning():
    # Test that HernquistPotential (non-divergent) creates DF without warning
    pot = potential.HernquistPotential(amp=1.0, a=1.0)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Should not raise any warning for non-divergent potential
        dfp = eddingtondf(pot=pot, rmax=1e4)
    assert dfp._rmin == 0.0, "rmin should be 0 for non-divergent potential"
    return None


def test_constantbeta_powerspherical_divergent_auto_rmin():
    if WIN32:
        return None  # skip on Windows, because no JAX
    # Test that constantbetadf also handles divergent potentials
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    with pytest.warns(galpyWarning) as record:
        dfp = constantbetadf(pot=pot, beta=0.0, rmax=1e4)
    raisedWarning = False
    for rec in record:
        raisedWarning += "diverges at r=0" in str(rec.message.args[0])
    assert raisedWarning, "constantbetadf should also warn about divergent potentials"
    assert dfp._rmin > 0, "rmin should be auto-set to positive value"
    return None


def test_constantbeta_kepler_raises():
    if WIN32:
        return None  # skip on Windows, because no JAX
    # Test that constantbetadf also raises for KeplerPotential
    pot = potential.KeplerPotential(amp=1.0)
    with pytest.raises(ValueError) as excinfo:
        dfp = constantbetadf(pot=pot, beta=0.0)
    assert "point mass" in str(excinfo.value), "Error message should mention point mass"
    return None


def test_osipkovmerritt_powerspherical_divergent_auto_rmin():
    # Test that osipkovmerrittdf also handles divergent potentials
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    with pytest.warns(galpyWarning) as record:
        dfp = osipkovmerrittdf(pot=pot, ra=1.0, rmax=1e4)
    raisedWarning = False
    for rec in record:
        raisedWarning += "diverges at r=0" in str(rec.message.args[0])
    assert raisedWarning, "osipkovmerrittdf should also warn about divergent potentials"
    assert dfp._rmin > 0, "rmin should be auto-set to positive value"
    return None


def test_eddington_jaffe_divergent_sample_massprofile():
    # Test that samples from a divergent potential follow expected density profile
    pot = potential.JaffePotential(amp=1.0, a=1.0)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # suppress divergence warning
        dfp = eddingtondf(pot=pot, rmax=10.0)
    numpy.random.seed(42)
    samp = dfp.sample(n=50000)
    # Jaffe mass profile: M(r) = M_total * r/(r+a)
    # Normalized: M(r)/M(rmax) = [r/(r+a)] / [rmax/(rmax+a)]
    rmax = 10.0
    a = 1.0
    mass_at_rmax = rmax / (rmax + a)
    mass_profile = lambda r: (r / (r + a)) / mass_at_rmax
    tol = 0.02  # 2% tolerance
    check_spherical_massprofile(samp, mass_profile, tol, skip=1000)
    return None


@pytest.mark.parametrize(
    "df_class, pot_class, kwargs, radial_factor",
    [
        (isotropicPlummerdf, potential.PlummerPotential, {}, 3.0),
        (isotropicHernquistdf, potential.HernquistPotential, {}, 3.0),
        (eddingtondf, potential.PlummerPotential, {}, 3.0),
        (constantbetaHernquistdf, potential.HernquistPotential, {"beta": -0.5}, 4.0),
        (constantbetaHernquistdf, potential.HernquistPotential, {"beta": 0.5}, 2.0),
        (osipkovmerrittHernquistdf, potential.HernquistPotential, {"ra": 1.4}, 3.0),
    ],
)
def test_pvr_interpolator_velocity_moment(df_class, pot_class, kwargs, radial_factor):
    # Integrate the actual sampling inverse CDF, avoiding Monte Carlo noise.
    # Both the cumulative velocity integral and the probability grid must be
    # accurate: increasing just the velocity resolution can hide cancelling errors.
    dfp = df_class(pot=pot_class(amp=2.0), **kwargs)
    dfp.sample(R=1.0, z=0.0, n=1)
    interp = dfp._v_vesc_pvr_interpolator
    probabilities = numpy.unique(interp.get_knots()[1])
    for r in [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        v = interp(numpy.log10(r / dfp._scale), probabilities)[0]
        assert numpy.all(numpy.isfinite(v))
        assert numpy.all(numpy.diff(v) >= 0.0)
        assert numpy.all((v >= 0.0) & (v <= 1.0 + 1e-12))
        # Exact integral of the square of a piecewise-linear inverse CDF.
        mean_v2 = (
            numpy.sum(
                numpy.diff(probabilities)
                * (v[:-1] ** 2 + v[:-1] * v[1:] + v[1:] ** 2)
                / 3.0
            )
            * dfp._vmax_at_r(dfp._pot, r) ** 2
        )
        # For OM this interpolator samples the transformed speed, whose radial
        # component is unchanged and whose angular distribution is isotropic.
        expected = radial_factor * dfp.sigmar(r, use_physical=False) ** 2
        # OM's square-root tail at the escape speed converges more slowly
        # on the unchanged velocity grid.
        tol = 3e-3 if df_class is osipkovmerrittHernquistdf else 1e-3
        assert numpy.fabs(mean_v2 / expected - 1.0) < tol


def test_pvr_interpolator_covers_rmax():
    # Test that the p(v|r) interpolator grid extends to cover all radii
    # up to rmax, even when rmax/scale > 1e3 (the old default r_a_end=3)
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    rmax = 1e4
    dfh = eddingtondf(pot=pot, rmax=rmax)
    numpy.random.seed(1)
    # Trigger interpolator creation via sample
    dfh.sample(n=10)
    interp = dfh._v_vesc_pvr_interpolator
    # The interpolator's radial grid should extend up to log10(rmax/scale)
    r_a_max_grid = interp.get_knots()[0][-1]
    assert r_a_max_grid >= numpy.log10((rmax - 1e-8) / dfh._scale) - 0.01, (
        f"p(v|r) interpolator grid does not extend to rmax: grid ends at "
        f"10^{r_a_max_grid}*scale but rmax/scale={rmax / dfh._scale}"
    )
    return None


def test_pvr_interpolator_rmax_default_vs_explicit():
    # Test that _sample_v passes r_a_end based on rmax, and that explicit
    # r_a_end values are correctly clamped by _make_pvr_interpolator
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    rmax = 100.0
    dfh = eddingtondf(pot=pot, rmax=rmax)
    # Set _rmin_sampling as sample() would
    dfh._rmin_sampling = 0.0
    # Passing r_a_end matching rmax: should use log10(rmax/scale)
    expected_end = numpy.log10((rmax - 1e-8) / dfh._scale)
    interp_rmax = dfh._make_pvr_interpolator(r_a_end=expected_end)
    r_a_max_rmax = interp_rmax.get_knots()[0][-1]
    assert numpy.fabs(r_a_max_rmax - expected_end) < 0.1, (
        "r_a_end based on rmax was not respected"
    )
    # Explicit smaller r_a_end: should be clamped to smaller value
    interp_explicit = dfh._make_pvr_interpolator(r_a_end=1.0)
    r_a_max_explicit = interp_explicit.get_knots()[0][-1]
    assert numpy.fabs(r_a_max_explicit - 1.0) < 0.1, (
        "Explicit r_a_end=1.0 was not respected"
    )
    return None


def test_pvr_interpolator_large_rmax_sampling():
    # Test that sampling works correctly with large rmax by checking that
    # velocities at large radii are physical (not extrapolated garbage)
    pot = potential.HernquistPotential(amp=2.3, a=1.3)
    rmax = 1e4
    dfh = eddingtondf(pot=pot, rmax=rmax)
    numpy.random.seed(42)
    samp = dfh.sample(n=10000)
    rs = as_numpy(samp.r())
    vs = numpy.sqrt(as_numpy(samp.vR() ** 2 + samp.vz() ** 2 + samp.vT() ** 2))
    # All velocities should be <= escape velocity at their radius
    vescs = as_numpy(
        numpy.sqrt(
            2.0
            * (
                potential.evaluatePotentials(pot, rmax, 0.0)
                - potential.evaluatePotentials(pot, rs, numpy.zeros_like(rs))
            )
        )
    )
    assert numpy.all(vs <= vescs * 1.01), (
        "Some sampled velocities exceed the escape velocity"
    )
    # Check samples at large radii (r > 1e3 * scale) have reasonable velocities
    large_r_mask = rs > 1e3 * dfh._scale
    if numpy.sum(large_r_mask) > 0:
        assert numpy.all(vs[large_r_mask] >= 0), (
            "Velocities at large radii should be non-negative"
        )
        assert numpy.all(vs[large_r_mask] <= vescs[large_r_mask] * 1.01), (
            "Velocities at large radii exceed escape velocity"
        )
    return None


# Test that the unit system is correctly transferred
def test_isotropic_hernquist_unittransfer():
    from galpy.util import conversion

    ro, vo = 9.0, 210.0
    pot = potential.HernquistPotential(amp=2.0, a=1.3, ro=ro, vo=vo)
    dfh = isotropicHernquistdf(pot=pot)
    phys = conversion.get_physical(dfh, include_set=True)
    assert phys["roSet"], (
        "sphericaldf's ro not set when that of the underlying potential is set"
    )
    assert phys["voSet"], (
        "sphericaldf's vo not set when that of the underlying potential is set"
    )
    assert numpy.fabs(phys["ro"] - ro) < 1e-8, (
        "Potential's unit system not correctly transferred to sphericaldf's"
    )
    assert numpy.fabs(phys["vo"] - vo) < 1e-8, (
        "Potential's unit system not correctly transferred to sphericaldf's"
    )
    # Following should not be on
    pot = potential.HernquistPotential(amp=2.0, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    phys = conversion.get_physical(dfh, include_set=True)
    assert not phys["roSet"], (
        "sphericaldf's ro set when that of the underlying potential is not set"
    )
    assert not phys["voSet"], (
        "sphericaldf's vo set when that of the underlying potential is not set"
    )
    return None


# Test that output orbits from sampling correctly have units on or off
def test_isotropic_hernquist_unitsofsamples():
    from galpy.util import conversion

    ro, vo = 9.0, 210.0
    pot = potential.HernquistPotential(amp=2.0, a=1.3, ro=ro, vo=vo)
    dfh = isotropicHernquistdf(pot=pot)
    samp = dfh.sample(n=100)
    assert conversion.get_physical(samp, include_set=True)["roSet"], (
        "Orbit samples from spherical DF with units on do not have units on"
    )
    assert conversion.get_physical(samp, include_set=True)["voSet"], (
        "Orbit samples from spherical DF with units on do not have units on"
    )
    assert (
        numpy.fabs(conversion.get_physical(samp, include_set=True)["ro"] - ro) < 1e-8
    ), "Orbit samples from spherical DF with units on do not have correct ro"
    assert (
        numpy.fabs(conversion.get_physical(samp, include_set=True)["vo"] - vo) < 1e-8
    ), "Orbit samples from spherical DF with units on do not have correct vo"
    # Also test a case where they should be off
    pot = potential.HernquistPotential(amp=2.0, a=1.3)
    dfh = isotropicHernquistdf(pot=pot)
    samp = dfh.sample(n=100)
    assert not conversion.get_physical(samp, include_set=True)["roSet"], (
        "Orbit samples from spherical DF with units off do not have units off"
    )
    assert not conversion.get_physical(samp, include_set=True)["voSet"], (
        "Orbit samples from spherical DF with units off do not have units off"
    )
    return None


######################### ISOTROPIC POWER-LAW DF #############################


def test_isotropic_powerlaw_dens_spherically_symmetric():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    tol = 1e-2
    check_spherical_symmetry(samp, 0, 0, tol)
    check_spherical_symmetry(samp, 1, 0, tol)
    check_spherical_symmetry(samp, 1, -1, tol)
    check_spherical_symmetry(samp, 2, 0, tol)
    check_spherical_symmetry(samp, 2, -2, tol)
    check_spherical_symmetry(samp, 3, 1, tol)


def test_isotropic_powerlaw_dens_massprofile():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    tol = 5e-2
    check_spherical_massprofile(
        samp,
        lambda r: (
            (pot.mass(r) - pot.mass(1e-4))
            / (pot.mass(numpy.amax(as_numpy(samp.r()))) - pot.mass(1e-4))
        ),
        tol,
        skip=4000,
    )


def test_isotropic_powerlaw_singler_is_atsingler():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(R=1.3, z=0.0, n=1000)
    assert numpy.all(numpy.fabs(as_numpy(samp.r()) - 1.3) < 1e-8), (
        "Sampling at a single r does not produce orbits at that r"
    )


def test_isotropic_powerlaw_sigmar():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(n=300000)
    tol = 0.05
    check_sigmar_against_jeans(samp, pot, tol, beta=0.0, rmin=0.3, rmax=30.0, bins=21)


def test_isotropic_powerlaw_dens_directint():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    tol = 1e-7
    check_dens_directint(
        dfp, pot, tol, lambda r: pot.dens(r, 0), rmin=0.3, rmax=30.0, bins=11
    )


def test_isotropic_powerlaw_sigmar_directint():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    tol = 1e-7
    check_sigmar_against_jeans_directint(
        dfp, pot, tol, beta=0.0, rmin=0.3, rmax=30.0, bins=11
    )


def test_isotropic_powerlaw_beta_directint():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    tol = 1e-8
    check_beta_directint(dfp, tol, beta=0.0, rmin=0.3, rmax=30.0, bins=11)


def test_isotropic_powerlaw_energyoutofbounds():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    assert numpy.all(
        numpy.fabs(as_numpy(dfp((numpy.arange(0.1, 10.0, 0.1),)))) < 1e-8
    ), "Evaluating the isotropic power-law DF at E > 0 does not give zero"
    # Also test scalar fE input (plain float, no .shape — covers the non-array return path)
    assert dfp.fE(-1.0) > 0.0


def test_isotropic_powerlaw_nonself_dens_directint():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    denspot = potential.PowerSphericalPotential(amp=1.0, alpha=2.8)
    dfp = isotropicPowerLawdf(pot=pot, denspot=denspot, rmax=100.0, rmin=1e-4)
    tol = 1e-7
    check_dens_directint(
        dfp,
        pot,
        tol,
        lambda r: denspot.dens(r, 0),
        rmin=0.3,
        rmax=30.0,
        bins=11,
    )


def test_isotropic_powerlaw_nonself_sigmar_directint():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    denspot = potential.PowerSphericalPotential(amp=1.0, alpha=2.8)
    dfp = isotropicPowerLawdf(pot=pot, denspot=denspot, rmax=100.0, rmin=1e-4)
    tol = 1e-7
    check_sigmar_against_jeans_directint(
        dfp,
        pot,
        tol,
        beta=0.0,
        dens=lambda r: denspot.dens(r, 0, use_physical=False),
        rmin=0.3,
        rmax=30.0,
        bins=11,
    )


def test_isotropic_powerlaw_nonself_different_amp():
    # Non-self-consistent with a different amplitude for the tracer
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    denspot = potential.PowerSphericalPotential(amp=2.0, alpha=2.8)
    dfp = isotropicPowerLawdf(pot=pot, denspot=denspot, rmax=100.0, rmin=1e-4)
    tol = 1e-7
    check_dens_directint(
        dfp,
        pot,
        tol,
        lambda r: denspot.dens(r, 0),
        rmin=0.3,
        rmax=30.0,
        bins=11,
    )


def test_isotropic_powerlaw_diffcalls():
    from galpy.orbit import Orbit

    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    R, vR, vT, z, vz, phi = 1.1, 0.3, 0.2, 0.9, -0.2, 2.4
    assert (
        numpy.fabs(
            as_numpy(dfp(R, vR, vT, z, vz, phi))
            - as_numpy(dfp((pot(R, z) + 0.5 * (vR**2.0 + vT**2.0 + vz**2.0),)))
        )
        < 1e-8
    ), "Calling isotropic power-law DF with R,vR,... or E does not give same answer"
    assert (
        numpy.fabs(
            as_numpy(dfp(R, vR, vT, z, vz, phi))
            - as_numpy(
                dfp(
                    (
                        pot(R, z) + 0.5 * (vR**2.0 + vT**2.0 + vz**2.0),
                        numpy.sqrt(
                            numpy.sum(
                                as_numpy(Orbit([R, vR, vT, z, vz, phi]).L()) ** 2.0
                            )
                        ),
                    )
                )
            )
        )
        < 1e-8
    ), "Calling isotropic power-law DF with R,vR,... or (E,L) does not give same answer"


###################### CONSTANT-BETA POWER-LAW DF ############################


def test_constantbeta_powerlaw_dens_spherically_symmetric():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = constantbetaPowerLawdf(pot=pot, beta=0.3, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    tol = 1e-2
    check_spherical_symmetry(samp, 0, 0, tol)
    check_spherical_symmetry(samp, 1, 0, tol)
    check_spherical_symmetry(samp, 2, 0, tol)
    check_spherical_symmetry(samp, 3, 1, tol)


def test_constantbeta_powerlaw_dens_massprofile():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = constantbetaPowerLawdf(pot=pot, beta=0.3, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    tol = 5e-2
    check_spherical_massprofile(
        samp,
        lambda r: (
            (pot.mass(r) - pot.mass(1e-4))
            / (pot.mass(numpy.amax(as_numpy(samp.r()))) - pot.mass(1e-4))
        ),
        tol,
        skip=4000,
    )


def test_constantbeta_powerlaw_sigmar():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = constantbetaPowerLawdf(pot=pot, beta=0.3, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(n=300000)
    tol = 0.05
    check_sigmar_against_jeans(samp, pot, tol, beta=0.3, rmin=0.3, rmax=30.0, bins=21)


def test_constantbeta_powerlaw_beta():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = constantbetaPowerLawdf(pot=pot, beta=0.3, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(n=1000000)
    tol = 0.1
    check_beta(samp, pot, tol, beta=0.3, rmin=0.5, rmax=20.0, bins=21)


@pytest.mark.parametrize("beta", [-0.5, 0.0, 0.3, 0.5])
def test_constantbeta_powerlaw_dens_directint(beta):
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = constantbetaPowerLawdf(pot=pot, beta=beta, rmax=100.0, rmin=1e-4)
    tol = 1e-7
    check_dens_directint(
        dfp, pot, tol, lambda r: pot.dens(r, 0), rmin=0.3, rmax=30.0, bins=11
    )


@pytest.mark.parametrize("beta", [-0.5, 0.0, 0.3, 0.5])
def test_constantbeta_powerlaw_sigmar_directint(beta):
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = constantbetaPowerLawdf(pot=pot, beta=beta, rmax=100.0, rmin=1e-4)
    tol = 1e-7
    check_sigmar_against_jeans_directint(
        dfp, pot, tol, beta=beta, rmin=0.3, rmax=30.0, bins=11
    )


@pytest.mark.parametrize("beta", [-0.5, 0.0, 0.3, 0.5])
def test_constantbeta_powerlaw_beta_directint(beta):
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = constantbetaPowerLawdf(pot=pot, beta=beta, rmax=100.0, rmin=1e-4)
    tol = 1e-8
    check_beta_directint(dfp, tol, beta=beta, rmin=0.3, rmax=30.0, bins=11)


def test_constantbeta_powerlaw_energyoutofbounds():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = constantbetaPowerLawdf(pot=pot, beta=0.3, rmax=100.0, rmin=1e-4)
    assert numpy.all(
        numpy.fabs(as_numpy(dfp((numpy.arange(0.1, 10.0, 0.1), 1.0)))) < 1e-8
    ), "Evaluating the constant-beta power-law DF at E > 0 does not give zero"


def test_constantbeta_powerlaw_beta0_equals_isotropic():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfiso = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    dfcb = constantbetaPowerLawdf(pot=pot, beta=0.0, rmax=100.0, rmin=1e-4)
    Es = numpy.linspace(-10.0, -0.1, 21)
    # as_numpy: under a forced backend the migrated fE returns a backend array;
    # pull to numpy so numpy.all/fabs work (the values match; it's a numpy.all
    # interop crash otherwise).
    assert numpy.all(
        numpy.fabs(as_numpy(dfiso.fE(Es)) / as_numpy(dfcb.fE(Es)) - 1.0) < 1e-10
    ), "constantbetaPowerLawdf with beta=0 does not match isotropicPowerLawdf"


def test_constantbeta_powerlaw_nonself_dens_directint():
    # Non-self-consistent case with denspot
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    denspot = potential.PowerSphericalPotential(amp=1.0, alpha=2.8)
    dfp = constantbetaPowerLawdf(
        pot=pot, denspot=denspot, beta=0.3, rmax=100.0, rmin=1e-4
    )
    tol = 1e-7
    check_dens_directint(
        dfp,
        pot,
        tol,
        lambda r: denspot.dens(r, 0),
        rmin=0.3,
        rmax=30.0,
        bins=11,
    )
    # Also test scalar fE input (plain float, no .shape — covers the non-array return path)
    assert dfp.fE(-1.0) > 0.0


#################### OSIPKOV-MERRITT POWER-LAW DF ############################


def test_osipkovmerritt_powerlaw_dens_spherically_symmetric():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = osipkovmerrittPowerLawdf(pot=pot, ra=2.0, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    tol = 1e-2
    check_spherical_symmetry(samp, 0, 0, tol)
    check_spherical_symmetry(samp, 1, 0, tol)
    check_spherical_symmetry(samp, 2, 0, tol)
    check_spherical_symmetry(samp, 3, 1, tol)


def test_osipkovmerritt_powerlaw_dens_massprofile():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = osipkovmerrittPowerLawdf(pot=pot, ra=2.0, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(n=100000)
    tol = 5e-2
    check_spherical_massprofile(
        samp,
        lambda r: (
            (pot.mass(r) - pot.mass(1e-4))
            / (pot.mass(numpy.amax(as_numpy(samp.r()))) - pot.mass(1e-4))
        ),
        tol,
        skip=4000,
    )


def test_osipkovmerritt_powerlaw_sigmar():
    # Use non-self-consistent case (gamma=2.8 > alpha=2.5) to avoid the
    # Q^{-0.5} singularity in fQ that biases rejection sampling
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    denspot = potential.PowerSphericalPotential(amp=1.0, alpha=2.8)
    ra = 2.0
    dfp = osipkovmerrittPowerLawdf(
        pot=pot, denspot=denspot, ra=ra, rmax=100.0, rmin=1e-4
    )
    numpy.random.seed(10)
    samp = dfp.sample(n=300000)
    tol = 0.05
    check_sigmar_against_jeans(
        samp,
        pot,
        tol,
        beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
        dens=lambda r: denspot.dens(r, 0, use_physical=False),
        rmin=1.0,
        rmax=20.0,
        bins=15,
    )


def test_osipkovmerritt_powerlaw_beta():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    ra = 2.0
    dfp = osipkovmerrittPowerLawdf(pot=pot, ra=ra, rmax=100.0, rmin=1e-4)
    numpy.random.seed(10)
    samp = dfp.sample(n=1000000)
    tol = 0.1
    check_beta(
        samp,
        pot,
        tol,
        beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
        rmin=0.5,
        rmax=20.0,
        bins=21,
    )


@pytest.mark.parametrize("ra", [0.5, 2.0, 5.0])
def test_osipkovmerritt_powerlaw_dens_directint(ra):
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = osipkovmerrittPowerLawdf(pot=pot, ra=ra, rmax=100.0, rmin=1e-4)
    tol = 1e-7
    check_dens_directint(
        dfp, pot, tol, lambda r: pot.dens(r, 0), rmin=0.3, rmax=30.0, bins=11
    )


@pytest.mark.parametrize("ra", [0.5, 2.0, 5.0])
def test_osipkovmerritt_powerlaw_sigmar_directint(ra):
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = osipkovmerrittPowerLawdf(pot=pot, ra=ra, rmax=100.0, rmin=1e-4)
    tol = 1e-4
    check_sigmar_against_jeans_directint(
        dfp,
        pot,
        tol,
        beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
        rmin=0.3,
        rmax=30.0,
        bins=11,
    )


@pytest.mark.parametrize("ra", [0.5, 2.0, 5.0])
def test_osipkovmerritt_powerlaw_beta_directint(ra):
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = osipkovmerrittPowerLawdf(pot=pot, ra=ra, rmax=100.0, rmin=1e-4)
    tol = 1e-8
    check_beta_directint(
        dfp,
        tol,
        beta=lambda r: 1.0 / (1.0 + ra**2.0 / r**2.0),
        rmin=0.3,
        rmax=30.0,
        bins=11,
    )


def test_osipkovmerritt_powerlaw_Qoutofbounds():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfp = osipkovmerrittPowerLawdf(pot=pot, ra=2.0, rmax=100.0, rmin=1e-4)
    assert numpy.all(
        numpy.fabs(as_numpy(dfp((numpy.arange(0.1, 10.0, 0.1), 1.0)))) < 1e-8
    ), "Evaluating the OM power-law DF at E > 0 does not give zero"
    # Also test scalar fQ input (plain float, no .shape — covers the non-array return path)
    assert dfp.fQ(1.0) > 0.0


def test_osipkovmerritt_powerlaw_large_ra_approaches_isotropic():
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    dfiso = isotropicPowerLawdf(pot=pot, rmax=100.0, rmin=1e-4)
    dfom = osipkovmerrittPowerLawdf(pot=pot, ra=1000.0, rmax=100.0, rmin=1e-4)
    # At large ra, OM approaches isotropic: sigma_r should match
    for r in [0.5, 1.0, 3.0]:
        sr_iso = dfiso.sigmar(r)
        sr_om = dfom.sigmar(r)
        assert numpy.fabs(sr_iso / sr_om - 1.0) < 1e-3, (
            f"OM power-law DF with large ra does not approach isotropic at r={r}"
        )


def test_osipkovmerritt_powerlaw_nonself_dens_directint():
    # Non-self-consistent case with denspot
    pot = potential.PowerSphericalPotential(amp=1.0, alpha=2.5)
    denspot = potential.PowerSphericalPotential(amp=1.0, alpha=2.8)
    dfp = osipkovmerrittPowerLawdf(
        pot=pot, denspot=denspot, ra=2.0, rmax=100.0, rmin=1e-4
    )
    tol = 1e-7
    check_dens_directint(
        dfp,
        pot,
        tol,
        lambda r: denspot.dens(r, 0),
        rmin=0.3,
        rmax=30.0,
        bins=11,
    )


############################### HELPER FUNCTIONS ##############################
def check_spherical_symmetry(samp, l, m, tol):
    """Check for spherical symmetry by Monte Carlo integration of the
    spherical harmonic Y_lm over the sample, should be zero unless l=m=0"""
    thetas = numpy.arctan2(as_numpy(samp.R()), as_numpy(samp.z()))
    phis = as_numpy(samp.phi())
    assert (
        numpy.fabs(
            numpy.sum(special.lpmv(m, l, numpy.cos(thetas)) * numpy.cos(m * phis))
            / samp.size
            - (l == 0) * (m == 0)
        )
        < tol
    ), (
        f"Sample does not appear to be spherically symmetric, fails spherical harmonics test for (l,m) = ({l},{m})"
    )
    return None


def check_azimuthal_symmetry(samp, m, tol):
    """Check for spherical symmetry by Monte Carlo integration of the
    spherical harmonic Y_lm over the sample, should be zero unless l=m=0"""
    thetas = numpy.arctan2(as_numpy(samp.R()), as_numpy(samp.z()))
    phis = as_numpy(samp.phi())
    assert numpy.fabs(numpy.sum(numpy.cos(m * phis)) / samp.size - (m == 0)) < tol, (
        f"Sample does not appear to be azimuthally symmetric, fails Fourier test for m = {m}"
    )
    return None


def check_spherical_massprofile(samp, mass_profile, tol, skip=100):
    """Check that the cumulative distribution of radii follows the
    cumulative mass profile (normalized such that total mass = 1)"""
    rs = samp.r()
    cumul_rs = numpy.sort(rs)
    cumul_mass = numpy.linspace(0.0, 1.0, len(rs))
    for ii in range(len(rs) // skip - 1):
        indx = (ii + 1) * skip
        assert (
            numpy.fabs(cumul_mass[indx] - as_numpy(mass_profile(cumul_rs[indx]))) < tol
        ), "Mass profile of samples does not agree with analytical one"
    return None


def check_sigmar_against_jeans(
    samp, pot, tol, beta=0.0, dens=None, rmin=None, rmax=None, bins=31
):
    """Check that sigma_r(r) obtained from a sampling agrees with that coming
    from the Jeans equation
    Does this by logarithmically binning in r between rmin and rmax"""
    vrs = as_numpy((samp.vR() * samp.R() + samp.vz() * samp.z()) / samp.r())
    logrs = numpy.log(as_numpy(samp.r()))
    if rmin is None:
        rmin = numpy.exp(numpy.amin(logrs))
    if rmax is None:
        rmax = numpy.exp(numpy.amax(logrs))
    w, e = numpy.histogram(
        logrs,
        range=[numpy.log(rmin), numpy.log(rmax)],
        bins=bins,
        weights=numpy.ones_like(logrs),
    )
    mv2, _ = numpy.histogram(
        logrs, range=[numpy.log(rmin), numpy.log(rmax)], bins=bins, weights=vrs**2.0
    )
    samp_sigr = numpy.sqrt(mv2 / w)
    brs = numpy.exp((numpy.roll(e, -1) + e)[:-1] / 2.0)
    for ii, br in enumerate(brs):
        assert (
            numpy.fabs(
                samp_sigr[ii] / as_numpy(jeans.sigmar(pot, br, beta=beta, dens=dens))
                - 1.0
            )
            < tol
        ), (
            "sigma_r(r) from samples does not agree with that obtained from the Jeans equation"
        )
    return None


def check_beta(samp, pot, tol, beta=0.0, rmin=None, rmax=None, bins=31):
    """Check that beta(r) obtained from a sampling agrees with the expected
    value
    Does this by logarithmically binning in r between rmin and rmax"""
    vrs = as_numpy((samp.vR() * samp.R() + samp.vz() * samp.z()) / samp.r())
    vthetas = as_numpy((samp.z() * samp.vR() - samp.R() * samp.vz()) / samp.r())
    vphis = as_numpy(samp.vT())
    logrs = numpy.log(as_numpy(samp.r()))
    if rmin is None:
        rmin = numpy.exp(numpy.amin(logrs))
    if rmax is None:
        rmax = numpy.exp(numpy.amax(logrs))
    w, e = numpy.histogram(
        logrs,
        range=[numpy.log(rmin), numpy.log(rmax)],
        bins=bins,
        weights=numpy.ones_like(logrs),
    )
    mvr2, _ = numpy.histogram(
        logrs, range=[numpy.log(rmin), numpy.log(rmax)], bins=bins, weights=vrs**2.0
    )
    mvt2, _ = numpy.histogram(
        logrs,
        range=[numpy.log(rmin), numpy.log(rmax)],
        bins=bins,
        weights=vthetas**2.0,
    )
    mvp2, _ = numpy.histogram(
        logrs, range=[numpy.log(rmin), numpy.log(rmax)], bins=bins, weights=vphis**2.0
    )
    samp_sigr = numpy.sqrt(mvr2 / w)
    samp_sigt = numpy.sqrt(mvt2 / w)
    samp_sigp = numpy.sqrt(mvp2 / w)
    samp_beta = 1.0 - (samp_sigt**2.0 + samp_sigp**2.0) / 2.0 / samp_sigr**2.0
    brs = numpy.exp((numpy.roll(e, -1) + e)[:-1] / 2.0)
    if not callable(beta):
        beta_func = lambda r: beta
    else:
        beta_func = beta
    assert numpy.all(numpy.fabs(samp_beta - beta_func(brs)) < tol), (
        f"beta(r) from samples does not agree with the expected value for beta = {beta}"
    )
    return None


def check_dens_directint(dfi, pot, tol, dens, rmin=None, rmax=None, bins=31):
    """Check that the density obtained from integrating over the DF agrees
    with the expected density"""
    rs = numpy.linspace(float(rmin), float(rmax), bins)
    intdens = numpy.array([dfi.vmomentdensity(r, 0, 0) for r in rs])
    expdens = numpy.array([dens(r) for r in rs])
    assert numpy.all(numpy.fabs(intdens / expdens - 1.0) < tol), (
        "Density from direct integration is not equal to the expected value"
    )
    return None


def check_meanvr_directint(dfi, pot, tol, beta=0.0, rmin=None, rmax=None, bins=31):
    """Check that the mean v_r(r) obtained from integrating over the DF agrees
    with the expected zero"""
    rs = numpy.linspace(rmin, rmax, bins)
    intmvr = numpy.array(
        [dfi.vmomentdensity(r, 1, 0) / dfi.vmomentdensity(r, 0, 0) for r in rs]
    )
    assert numpy.all(numpy.fabs(intmvr) < tol), (
        "mean v_r(r) from direct integration is not zero"
    )
    return None


def check_sigmar_against_jeans_directint(
    dfi, pot, tol, beta=0.0, dens=None, rmin=None, rmax=None, bins=31
):
    """Check that sigma_r(r) obtained from integrating over the DF agrees
    with that coming from the Jeans equation"""
    rs = numpy.linspace(rmin, rmax, bins)
    intsr = numpy.array([dfi.sigmar(r, use_physical=False) for r in rs])
    jeanssr = numpy.array(
        [jeans.sigmar(pot, r, beta=beta, dens=dens, use_physical=False) for r in rs]
    )
    assert numpy.all(numpy.fabs(intsr / jeanssr - 1) < tol), (
        "sigma_r(r) from direct integration does not agree with that obtained from the Jeans equation"
    )
    return None


def check_sigmar_against_jeans_directint_forcevmoment(
    dfi, pot, tol, beta=0.0, rmin=None, rmax=None, bins=31
):
    """Check that sigma_r(r) obtained from integrating over the DF agrees
    with that coming from the Jeans equation, using the general sphericaldf
    class' vmomentdensity"""
    from galpy.df.sphericaldf import sphericaldf

    rs = numpy.linspace(rmin, rmax, bins)
    intsr = numpy.array(
        [
            numpy.sqrt(
                sphericaldf._vmomentdensity(dfi, r, 2, 0)
                / sphericaldf._vmomentdensity(dfi, r, 0, 0)
            )
            for r in rs
        ]
    )
    jeanssr = numpy.array(
        [jeans.sigmar(pot, r, beta=beta, use_physical=False) for r in rs]
    )
    assert numpy.all(numpy.fabs(intsr / jeanssr - 1) < tol), (
        "sigma_r(r) from direct integration does not agree with that obtained from the Jeans equation"
    )
    return None


def check_beta_directint(dfi, tol, beta=0.0, rmin=None, rmax=None, bins=31):
    """Check that beta(r) obtained from integrating over the DF agrees
    with the expected behavior"""
    rs = numpy.linspace(rmin, rmax, bins)
    intbeta = numpy.array([dfi.beta(r) for r in rs])
    if not callable(beta):
        beta_func = lambda r: beta
    else:
        beta_func = beta
    assert numpy.all(numpy.fabs(intbeta - beta_func(rs)) < tol), (
        "beta(r) from direct integration does not agree with the expected value"
    )
    return None


def check_dMdE_integral(dfi, tol, Emax=None):
    # Check that the integral of dMdE over all energies equals the total mass
    total_mass = dfi._pot.mass(numpy.inf)
    # Integrate dMdE over all energies
    Emin = dfi._pot(0.0, 0.0)
    Emax = dfi._pot(numpy.inf, 0) if Emax is None else Emax
    assert (
        numpy.fabs(integrate.quad(lambda E: dfi.dMdE(E), Emin, Emax)[0] - total_mass)
        < tol
    ), (
        f"Integral of dMdE over all energies does not equal total mass for potential {dfi._pot.__class__.__name__}"
    )
    return None


def test_eddington_sample_converged_mass_default_rmax():
    # the mass of an exponentially truncated NFW converges well inside the
    # default rmax, so the sampling CMF reaches 1 to round-off and stays flat;
    # building its inverse used to raise "x must be increasing"
    pot = potential.ExpTruncNFWPotential(amp=1.3, a=1.5, rc=8.0)
    numpy.random.seed(10)
    samp = eddingtondf(pot=pot).sample(n=100000)
    check_spherical_massprofile(
        samp,
        lambda r: potential.mass(pot, r) / potential.mass(pot, numpy.inf),
        5e-3,
        skip=1000,
    )
    return None


def test_eddington_sample_negative_df_regions_no_crash():
    # Regression test: sampling an isotropic Eddington DF whose reconstructed
    # DF dips slightly negative near a truncation (here a sharply
    # exponentially-truncated NFW) used to crash in
    # sphericaldf._make_pvr_interpolator -- with an IndexError ("index 0 is out
    # of bounds for axis 0 with size 0") when a velocity column became entirely
    # non-positive after clamping, or a ValueError ("x must be increasing")
    # when the clamped cumulative distribution was non-monotonic. The sampler
    # should instead handle these regions gracefully (raising a galpyWarning)
    # and still return valid samples.
    pot = potential.ExpTruncNFWPotential(amp=1.0, a=1.0, rc=0.3)
    rmax = 5.0
    dfe = eddingtondf(pot=pot, rmax=rmax)
    numpy.random.seed(1)
    # The numpy f(E) used to overshoot slightly negative near the truncation
    # (raising the negative-region galpyWarning); with f(E) exact near Emin it
    # no longer does, on either path. A genuinely negative DF still drives that
    # branch in test_anisotropic_hernquist_negdf.
    samp = dfe.sample(n=2000)
    r = as_numpy(samp.r(use_physical=False))
    assert numpy.all(numpy.isfinite(r)), "Sampled radii are not all finite"
    assert numpy.all(r <= rmax), "Sampled radii exceed rmax"
    assert numpy.all(r >= 0.0), "Sampled radii are negative"
    # Speeds must be finite and below the local escape speed of the cut-off DF
    v = numpy.sqrt(
        as_numpy(samp.vR(use_physical=False)) ** 2.0
        + as_numpy(samp.vT(use_physical=False)) ** 2.0
        + as_numpy(samp.vz(use_physical=False)) ** 2.0
    )
    assert numpy.all(numpy.isfinite(v)), "Sampled velocities are not all finite"
    vesc = as_numpy(
        numpy.sqrt(
            2.0 * (pot(rmax, 0.0, use_physical=False) - pot(r, 0.0, use_physical=False))
        )
    )
    assert numpy.all(v <= vesc + 1e-7), (
        "Sampled speeds exceed the escape speed of the truncated DF"
    )
    return None


def test_sphericaldf_bad_radius_error():
    # Non-numeric input should still give the standard clear error, which
    # comes from the in-body parse_length, not from the input decorator
    pot = potential.HernquistPotential(amp=2.0, a=1.0)
    dfh = isotropicHernquistdf(pot=pot, ro=8.0, vo=220.0)
    for method in [dfh.sigmar, dfh.sigmat, dfh.beta]:
        with pytest.raises(RuntimeError, match="not understood"):
            method("foo")
    with pytest.raises(RuntimeError, match="not understood"):
        dfh.vmomentdensity("foo", 0, 0)
    return None


# --- eddingtondf f(E) near Emin ------------------------------------------------
# NFW (amp=2.3, a=1.3) against a 40-digit mpmath Eddington integral at the
# exact double energies passed. The numpy f(E) was NaN or large and negative
# within ~1e-3 of Emin: NFW's small-r potential/force cancellation made
# Phi(r) - E negative next to the turning point, and r(Phi) below the spline's
# first knot was off (negative at x=1e-8). Tolerance: scipy quad's own epsrel
# 1.5e-8 per piece; measured 6.9e-8 at x = 1e-8, <= 4e-9 above.
_EDD_NFW_GOLD = [  # (E, f(E))
    (-1.769230751559042, 1.4983431954507396e17),  # x = 1e-08
    (-1.769229002058064, 1498343239910.5228),  # x = 1e-06
    (-1.7690540519602862, 14983432.383219456),  # x = 0.0001
    (-1.7515590421824891, 149.81271594972208),  # x = 0.01
    (-1.2390789577823735, 0.02035422714067017),  # x = 0.3
]


@pytest.mark.parametrize("E,fref", _EDD_NFW_GOLD)
def test_eddington_nfw_fE_near_Emin(E, fref):
    from galpy.df import eddingtondf
    from galpy.potential import NFWPotential

    dfh = eddingtondf(pot=NFWPotential(amp=2.3, a=1.3))
    got = float(dfh.fE(numpy.array([E]))[0])
    tol = 1e-7 if E < -1.7692 else 1e-8
    assert abs(got / fref - 1.0) < tol, f"E={E}: {got} vs {fref}"


def test_eddington_rmax_inf():
    # rmax = inf: r(Phi = E) through an expanding finite bracket (brentq was
    # handed inf and failed); against the analytic Hernquist DF
    from galpy.df import eddingtondf, isotropicHernquistdf
    from galpy.potential import HernquistPotential, NFWPotential

    pot = HernquistPotential(amp=2.3, a=1.3)
    E = numpy.array([-0.8, -0.3, -0.05])
    got = as_numpy(eddingtondf(pot=pot, rmax=numpy.inf).fE(E))
    ref = as_numpy(isotropicHernquistdf(pot=pot).fE(E))
    assert numpy.all(numpy.fabs(got / ref - 1.0) < 1e-10), (got, ref)
    got = as_numpy(
        eddingtondf(pot=NFWPotential(), rmax=numpy.inf).fE(numpy.array([-0.5]))
    )
    assert abs(got[0] / 0.005951286 - 1.0) < 1e-6, got


def test_eddington_fE_at_and_near_Emin():
    # E = Emin = Phi(0) is an explicit endpoint limit: f -> inf for a cusp,
    # finite for a core; just above Emin the integrand's bulk (r ~ scale) is
    # integrated in log r, not in 1/r out to 1/rphi (Plummer was ~0 at 1e-12)
    from galpy.df import eddingtondf, isotropicPlummerdf
    from galpy.potential import HernquistPotential, PlummerPotential

    dfh = eddingtondf(pot=HernquistPotential(amp=2.3, a=1.3))
    Emin = float(as_numpy(dfh._Emin))
    assert as_numpy(dfh.fE(numpy.array([Emin])))[0] == numpy.inf
    pot = PlummerPotential(amp=2.3, b=1.3)
    dfp = eddingtondf(pot=pot)
    Emin, Einf = float(as_numpy(dfp._Emin)), float(as_numpy(dfp._potInf))
    E = Emin + numpy.array([0.0, 1e-12, 1e-10, 1e-6]) * (Einf - Emin)
    got = as_numpy(dfp.fE(E))
    ref = as_numpy(isotropicPlummerdf(pot=pot).fE(E))
    # at Emin itself: numpy's adaptive quad 4e-11, the backends' fixed GL 8e-9
    tol0 = 1e-10 if get_namespace(numpy.zeros(1)) is numpy else 2e-8
    tol = numpy.array([tol0, 1e-10, 1e-10, 1e-10])
    assert numpy.all(numpy.fabs(got / ref - 1.0) < tol), (got, ref)


def test_eddington_fE_at_Emin_with_different_tracer():
    # For a Hernquist potential, Phi = -1/[2(1+r)] and the Dehnen-core
    # tracer has nu = (1+r)^-4/(4 pi) = 4 Phi^4/pi. Its Eddington inversion
    # therefore has the finite analytic endpoint f(Phi(0)) = 16/(5 pi^3).
    from galpy.df import eddingtondf
    from galpy.potential import (
        DehnenCoreSphericalPotential,
        HernquistPotential,
        NFWPotential,
    )

    tracer = DehnenCoreSphericalPotential()
    dfh = eddingtondf(pot=HernquistPotential(), denspot=tracer)
    got = dfh.fE(numpy.array([dfh._Emin]))[0]
    assert abs(got / (16.0 / (5.0 * numpy.pi**3.0)) - 1.0) < 1e-9
    dfn = eddingtondf(pot=NFWPotential(), denspot=tracer)
    at_min = dfn.fE(numpy.array([dfn._Emin]))[0]
    near_min = dfn.fE(numpy.array([dfn._Emin + 1e-8 * (dfn._potInf - dfn._Emin)]))[0]
    assert numpy.isfinite(at_min)
    assert abs(at_min / near_min - 1.0) < 1e-6

    # A finite central density can still yield a divergent DF if the
    # potential has a harmonic center and dnu/dr does not vanish there.
    dfc = eddingtondf(pot=tracer)
    assert dfc.fE(numpy.array([dfc._Emin]))[0] == numpy.inf


def test_gaussian_ddenstwobetadr_and_rforce_jax():
    # The hooks that constantbetadf asks of a potential, for a spherical
    # Gaussian: the force (closed form with a series at small radii) against
    # the potential's own radial force and second derivative, the density
    # derivative against finite differences of the density
    if WIN32 or not _JAX_LOADED:
        return None  # skip on Windows and without jax (torch-only installs)
    import jax
    import jax.numpy as jnp

    pot = potential.TriaxialGaussianPotential(amp=2.3, sigma=0.7)
    # includes both sides of the switch to the series at r = sigma / sqrt(2)
    rs = numpy.geomspace(1e-8, 30.0, 201)
    F = numpy.asarray(pot._rforce_jax(jnp.asarray(rs)))
    assert numpy.all(
        numpy.fabs(F / numpy.array([pot.rforce(r, 0.0) for r in rs]) - 1.0) < 1e-12
    ), "_rforce_jax of a spherical TriaxialGaussianPotential is not its radial force"
    rs = numpy.geomspace(1e-3, 6.0, 51)
    dF = numpy.asarray(jax.vmap(jax.grad(pot._rforce_jax))(jnp.asarray(rs)))
    assert numpy.all(
        numpy.fabs(dF / numpy.array([-pot.R2deriv(r, 0.0) for r in rs]) - 1.0) < 1e-9
    ), "d _rforce_jax / dr of a spherical TriaxialGaussianPotential is not -R2deriv"
    # finite at the origin, where the closed form is 0 / 0
    assert numpy.isfinite(float(jax.grad(jax.grad(pot._rforce_jax))(0.0))), (
        "Second derivative of _rforce_jax of a spherical TriaxialGaussianPotential is not finite at the origin"
    )
    for beta in [0.3, -0.5, 0.0]:
        hook = numpy.asarray(pot._ddenstwobetadr(jnp.asarray(rs), beta=beta))
        eps = 1e-6
        fd = numpy.array(
            [
                (
                    pot.dens(r * (1.0 + eps), 0.0) * (r * (1.0 + eps)) ** (2.0 * beta)
                    - pot.dens(r * (1.0 - eps), 0.0) * (r * (1.0 - eps)) ** (2.0 * beta)
                )
                / (2.0 * eps * r)
                for r in rs
            ]
        )
        # for beta = 0 the derivative goes as r at small r, where the finite
        # difference of the nearly constant density is rounding noise
        good = rs > (0.03 if beta == 0.0 else 0.0)
        assert numpy.all(numpy.fabs(hook / fd - 1.0)[good] < 1e-6), (
            f"_ddenstwobetadr of a spherical TriaxialGaussianPotential is not the derivative of dens x r^(2 beta) for beta = {beta}"
        )
    # Only for a spherical Gaussian
    for kwargs in [{"b": 0.9}, {"c": 0.8}]:
        flat = potential.TriaxialGaussianPotential(amp=1.0, sigma=1.0, **kwargs)
        assert not hasattr(flat, "_rforce_jax") and not hasattr(
            flat, "_ddenstwobetadr"
        ), (
            "A TriaxialGaussianPotential that is not spherical has the hooks of constantbetadf"
        )
        # and a combination that contains it says so
        with pytest.raises(NotImplementedError, match="TriaxialGaussianPotential"):
            (flat + pot)._ddenstwobetadr(1.0)
    # the hooks survive pickling
    import pickle

    unpickled = pickle.loads(pickle.dumps(pot))
    assert float(unpickled._rforce_jax(1.3)) == float(pot._rforce_jax(1.3)), (
        "_rforce_jax of a spherical TriaxialGaussianPotential does not survive pickling"
    )
    return None


def test_composite_ddenstwobetadr_and_rforce_jax():
    # A combination of potentials sums the hooks of its potentials, each with
    # its own amplitude; the force is that of any potential, but the combination
    # says which potential lacks the density derivative
    if WIN32 or not _JAX_LOADED:
        return None  # skip on Windows and without jax (torch-only installs)
    import jax.numpy as jnp

    pots = [
        potential.TriaxialGaussianPotential(amp=2.3, sigma=0.7),
        potential.TriaxialGaussianPotential(amp=1.1, sigma=2.0),
        potential.PlummerPotential(amp=0.6, b=1.2),
    ]
    comb = pots[0] + pots[1] + pots[2]
    rs = jnp.asarray(numpy.geomspace(1e-3, 6.0, 51))
    for beta in [0.3, -0.5]:
        assert numpy.all(
            numpy.fabs(
                numpy.asarray(comb._ddenstwobetadr(rs, beta=beta))
                - sum(numpy.asarray(p._ddenstwobetadr(rs, beta=beta)) for p in pots)
            )
            < 1e-12
        ), "_ddenstwobetadr of a combination is not the sum of those of its potentials"
    assert numpy.all(
        numpy.fabs(
            numpy.asarray(comb._rforce_jax(rs))
            / numpy.array([comb.rforce(float(r), 0.0) for r in rs])
            - 1.0
        )
        < 1e-12
    ), "_rforce_jax of a combination is not its radial force"
    comb = pots[0] + potential.JaffePotential(amp=2.0, a=1.4)
    assert (
        numpy.fabs(float(comb._rforce_jax(1.3)) / float(comb.rforce(1.3, 0.0)) - 1.0)
        < 1e-12
    )
    comb = pots[0] + potential.MiyamotoNagaiPotential(amp=1.0, a=1.0, b=0.2)
    with pytest.raises(NotImplementedError, match="MiyamotoNagaiPotential"):
        comb._ddenstwobetadr(1.0, beta=0.2)
    return None


def test_constantbeta_gaussians_in_combination_directint():
    # End to end with the hooks of combinations and of spherical Gaussians: a
    # tracer that is a sum of two Gaussians in a Plummer + Gaussian potential;
    # the distribution function integrates to the tracer's density and to the
    # radial dispersion of the Jeans equation
    if WIN32 or not _JAX_LOADED:
        return None  # skip on Windows and without jax (torch-only installs)
    pot = potential.PlummerPotential(
        amp=2.0, b=1.5
    ) + potential.TriaxialGaussianPotential(amp=1.0, sigma=1.0)
    denspot = potential.TriaxialGaussianPotential(
        amp=0.7, sigma=0.8
    ) + potential.TriaxialGaussianPotential(amp=0.3, sigma=1.6)
    dens = lambda r: denspot.dens(r, 0.0, use_physical=False)
    dfg = constantbetadf(pot=pot, denspot=denspot, twobeta=-1, rmax=numpy.inf)
    for r in [1.0, 2.5]:
        d = dfg.vmomentdensity(r, 0, 0)
        assert numpy.fabs(d / dens(r) - 1.0) < 1e-8, (
            "constantbetadf of a sum of Gaussians in a combination of potentials does not integrate to the density"
        )
        sr = numpy.sqrt(dfg.vmomentdensity(r, 2, 0) / d)
        assert (
            numpy.fabs(
                sr / jeans.sigmar(pot, r, dens=dens, beta=-0.5, use_physical=False)
                - 1.0
            )
            < 1e-8
        ), (
            "constantbetadf of a sum of Gaussians in a combination of potentials does not give the radial dispersion of the Jeans equation"
        )
    return None

############################TESTS ON POTENTIALS################################
import os
import sys
import warnings

PY3 = sys.version > "3"
import numpy
import pytest
from scipy import optimize, special

try:
    import pynbody

    _PYNBODY_LOADED = True
except ImportError:
    _PYNBODY_LOADED = False
from galpy import orbit, potential
from galpy.backend import as_numpy, get_namespace, is_backend_array
from galpy.util import _rotate_to_arbitrary_vector, coords
from galpy.util._optional_deps import _APY_LOADED

try:
    import torch as _torch
except ImportError:
    _torch = None


# ---- Parametrization support: build per-test potential-name lists at module level ----
# The dir(potential) discovery+filter is byte-identical in all 12 loop-tests, so do it
# ONCE here. Each loop-test, however, appends a DIFFERENT set of test-module mock
# potentials and removes a DIFFERENT rmpots set, so each test needs its OWN final list
# (a single shared list is NOT feasible). Each list below replays exactly that test's
# original append/remove logic, so the resulting membership is identical to the loop.
#
# NOTE on instantiation inside the parametrized bodies (unchanged from the loops):
#     try:
#         tclass = getattr(potential, potname)
#     except AttributeError:
#         tclass = getattr(sys.modules[__name__], potname)
#     tp = tclass()
# i.e. real potentials come from `potential`, mock ones (testMWPotential, mock*,
# oblate*/prolate*/triaxial*, special*, nestedListPotential, *WrapperPotential, etc.)
# are looked up in this test module.
def _discover_base_pots():
    # Byte-identical to the comprehension used in every loop-test.
    return [
        p
        for p in dir(potential)
        if (
            "Potential" in p
            and not "plot" in p
            and not "RZTo" in p
            and not "FullTo" in p
            and not "toPlanar" in p
            and not "evaluate" in p
            and not "Wrapper" in p
            and not "toVertical" in p
        )
    ]


def _make_pots_normalize():
    pots = _discover_base_pots()
    pots.append("specialTwoPowerSphericalPotential")
    pots.append("DehnenTwoPowerSphericalPotential")
    pots.append("DehnenCoreTwoPowerSphericalPotential")
    pots.append("HernquistTwoPowerSphericalPotential")
    pots.append("JaffeTwoPowerSphericalPotential")
    pots.append("NFWTwoPowerSphericalPotential")
    pots.append("CoreNFWTwoPowerSphericalPotential")
    pots.append("specialMiyamotoNagaiPotential")
    pots.append("specialPowerSphericalPotential")
    pots.append("specialFlattenedPowerPotential")
    pots.append("specialMN3ExponentialDiskPotentialPD")
    pots.append("specialMN3ExponentialDiskPotentialSECH")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "MovingObjectPotential",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "SnapshotRZPotential",
        "InterpSnapshotRZPotential",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    if False:
        rmpots.append("DoubleExponentialDiskPotential")
        rmpots.append("RazorThinExponentialDiskPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_pickle():
    # Every default-constructible potential class that galpy itself ships: the
    # normalize membership minus the mock potentials defined in this module
    # (which are not attributes of galpy.potential), because this test is about
    # what the library exports, not about the mocks.
    return [p for p in _make_pots_normalize() if hasattr(potential, p)]


def _make_pots_forceAsDeriv():
    pots = _discover_base_pots()
    pots.append("mockTruncatedNFWPotentialn2")
    pots.append("mockTimeDependentTruncatedHernquistPotential")
    pots.append("mockTruncatedTwoPowerPotentialbeta2p5")
    pots.append("mockTimeDependentTruncatedTwoPowerPotential")
    pots.append("specialTwoPowerSphericalPotential")
    pots.append("DehnenTwoPowerSphericalPotential")
    pots.append("DehnenCoreTwoPowerSphericalPotential")
    pots.append("HernquistTwoPowerSphericalPotential")
    pots.append("JaffeTwoPowerSphericalPotential")
    pots.append("NFWTwoPowerSphericalPotential")
    pots.append("CoreNFWTwoPowerSphericalPotential")
    pots.append("specialMiyamotoNagaiPotential")
    pots.append("specialMN3ExponentialDiskPotentialPD")
    pots.append("specialMN3ExponentialDiskPotentialSECH")
    pots.append("specialPowerSphericalPotential")
    pots.append("specialFlattenedPowerPotential")
    pots.append("testMWPotential")
    pots.append("testplanarMWPotential")
    pots.append("testlinearMWPotential")
    pots.append("mockInterpRZPotential")
    if _PYNBODY_LOADED:
        pots.append("mockSnapshotRZPotential")
        pots.append("mockInterpSnapshotRZPotential")
    pots.append("mockCosmphiDiskPotentialnegcp")
    pots.append("mockCosmphiDiskPotentialnegp")
    pots.append("mockDehnenBarPotentialT1")
    pots.append("mockDehnenBarPotentialTm1")
    pots.append("mockDehnenBarPotentialTm1Omega0")
    pots.append("mockDehnenBarPotentialTm5")
    pots.append("mockEllipticalDiskPotentialT1")
    pots.append("mockEllipticalDiskPotentialTm1")
    pots.append("mockEllipticalDiskPotentialTm5")
    pots.append("mockSteadyLogSpiralPotentialT1")
    pots.append("mockSteadyLogSpiralPotentialTm1")
    pots.append("mockSteadyLogSpiralPotentialTm1Omega0")
    pots.append("mockSteadyLogSpiralPotentialTm5")
    pots.append("mockTransientLogSpiralPotential")
    pots.append("mockFlatEllipticalDiskPotential")  # for evaluate w/ nonaxi lists
    pots.append("mockMovingObjectPotential")
    pots.append("mockMovingObjectNonAxiPotential")
    pots.append("mockMovingObjectPotentialExplPlummer")
    pots.append("oblateHernquistPotential")
    pots.append("oblateNFWPotential")
    pots.append("oblatenoGLNFWPotential")
    pots.append("oblateJaffePotential")
    pots.append("prolateHernquistPotential")
    pots.append("prolateNFWPotential")
    pots.append("prolateJaffePotential")
    pots.append("triaxialHernquistPotential")
    pots.append("triaxialNFWPotential")
    pots.append("triaxialJaffePotential")
    pots.append("zRotatedTriaxialNFWPotential")
    pots.append("yRotatedTriaxialNFWPotential")
    pots.append("fullyRotatedTriaxialNFWPotential")
    pots.append("fullyRotatednoGLTriaxialNFWPotential")
    pots.append("HernquistTwoPowerTriaxialPotential")
    pots.append("NFWTwoPowerTriaxialPotential")
    pots.append("JaffeTwoPowerTriaxialPotential")
    pots.append("mockSCFZeeuwPotential")
    pots.append("mockSCFNFWPotential")
    pots.append("mockSCFAxiDensity1Potential")
    pots.append("mockSCFAxiDensity2Potential")
    pots.append("mockSCFDensityPotential")
    pots.append("mockAxisymmetricFerrersPotential")
    pots.append("sech2DiskSCFPotential")
    pots.append("expwholeDiskSCFPotential")
    pots.append("nonaxiDiskSCFPotential")
    pots.append("sech2DiskMultipoleExpansionPotential")
    pots.append("expwholeDiskMultipoleExpansionPotential")
    pots.append("nonaxiDiskMultipoleExpansionPotential")
    pots.append("mockMultipoleExpansionSphericalPotential")
    pots.append("mockMultipoleExpansionAxiPotential")
    pots.append("mockMultipoleExpansionPotential")
    pots.append("mockTimeDependentMultipoleExpansionPotential")
    pots.append("rotatingSpiralArmsPotential")
    pots.append("specialSpiralArmsPotential")
    pots.append("DehnenSmoothDehnenBarPotential")
    pots.append("mockDehnenSmoothBarPotentialT1")
    pots.append("mockDehnenSmoothBarPotentialTm1")
    pots.append("mockDehnenSmoothBarPotentialTm5")
    pots.append("mockDehnenSmoothBarPotentialDecay")
    pots.append("SolidBodyRotationSpiralArmsPotential")
    pots.append("triaxialLogarithmicHaloPotential")
    pots.append("KuzminOblateStaeckelWrapperPotential")
    pots.append("KuzminKutuzovOblateStaeckelWrapperPotential")
    pots.append("CorotatingRotationSpiralArmsPotential")
    pots.append("CorotatingRotation3DSpiralArmsPotential")
    pots.append("GaussianAmplitudeDehnenBarPotential")
    pots.append("nestedListPotential")
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    pots.append("mockAdiabaticContractionMWP14WrapperPotential")
    pots.append("mockAdiabaticContractionMWP14ExplicitfbarWrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotentialwInclination")
    pots.append("mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination")
    pots.append("mockRotatedTiltedOffsetMWP14WrapperPotential")
    pots.append("mockMovingTurningMWP14WrapperPotential")
    pots.append("mockKuzminLikeWrapperPotential")
    pots.append("mockOffsetMWP14WrapperPotential")
    pots.append("mockTimeDependentAmplitudeWrapperPotential")
    pots.append("MWP14CylindricallySeparablePotentialWrapper")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "MovingObjectPotential",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "SnapshotRZPotential",
        "InterpSnapshotRZPotential",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    if False:
        rmpots.append("DoubleExponentialDiskPotential")
        rmpots.append("RazorThinExponentialDiskPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_2ndDeriv():
    pots = _discover_base_pots()
    pots.append("mockTruncatedNFWPotentialn2")
    pots.append("mockTimeDependentTruncatedHernquistPotential")
    pots.append("mockTruncatedTwoPowerPotentialbeta2p5")
    pots.append("mockTimeDependentTruncatedTwoPowerPotential")
    pots.append("specialTwoPowerSphericalPotential")
    pots.append("DehnenTwoPowerSphericalPotential")
    pots.append("DehnenCoreTwoPowerSphericalPotential")
    pots.append("HernquistTwoPowerSphericalPotential")
    pots.append("JaffeTwoPowerSphericalPotential")
    pots.append("NFWTwoPowerSphericalPotential")
    pots.append("CoreNFWTwoPowerSphericalPotential")
    pots.append("specialMiyamotoNagaiPotential")
    pots.append("specialMN3ExponentialDiskPotentialPD")
    pots.append("specialMN3ExponentialDiskPotentialSECH")
    pots.append("specialPowerSphericalPotential")
    pots.append("specialFlattenedPowerPotential")
    pots.append("testMWPotential")
    pots.append("testplanarMWPotential")
    pots.append("testlinearMWPotential")
    pots.append("mockInterpRZPotential")
    pots.append("mockInterpRZPotentialwSecondDerivs")
    pots.append("mockCosmphiDiskPotentialnegcp")
    pots.append("mockCosmphiDiskPotentialnegp")
    pots.append("mockDehnenBarPotentialT1")
    pots.append("mockDehnenBarPotentialTm1")
    pots.append("mockDehnenBarPotentialTm1Omega0")
    pots.append("mockDehnenBarPotentialTm5")
    pots.append("mockEllipticalDiskPotentialT1")
    pots.append("mockEllipticalDiskPotentialTm1")
    pots.append("mockEllipticalDiskPotentialTm5")
    pots.append("mockSteadyLogSpiralPotentialT1")
    pots.append("mockSteadyLogSpiralPotentialTm1")
    pots.append("mockSteadyLogSpiralPotentialTm1Omega0")
    pots.append("mockSteadyLogSpiralPotentialTm5")
    pots.append("mockTransientLogSpiralPotential")
    pots.append("mockFlatEllipticalDiskPotential")  # for evaluate w/ nonaxi lists
    pots.append("oblateHernquistPotential")  # in case these are ever implemented
    pots.append("oblateNFWPotential")
    pots.append("oblatenoGLNFWPotential")
    pots.append("oblateJaffePotential")
    pots.append("prolateHernquistPotential")
    pots.append("prolateNFWPotential")
    pots.append("prolateJaffePotential")
    pots.append("triaxialHernquistPotential")
    pots.append("triaxialNFWPotential")
    pots.append("triaxialJaffePotential")
    pots.append("HernquistTwoPowerTriaxialPotential")
    pots.append("NFWTwoPowerTriaxialPotential")
    pots.append("JaffeTwoPowerTriaxialPotential")
    pots.append("mockAxisymmetricFerrersPotential")
    pots.append("mockMultipoleExpansionSphericalPotential")
    pots.append("mockMultipoleExpansionAxiPotential")
    pots.append("mockMultipoleExpansionPotential")
    pots.append("sech2DiskMultipoleExpansionPotential")
    pots.append("expwholeDiskMultipoleExpansionPotential")
    pots.append("nonaxiDiskMultipoleExpansionPotential")
    pots.append("rotatingSpiralArmsPotential")
    pots.append("specialSpiralArmsPotential")
    pots.append("DehnenSmoothDehnenBarPotential")
    pots.append("mockDehnenSmoothBarPotentialT1")
    pots.append("mockDehnenSmoothBarPotentialTm1")
    pots.append("mockDehnenSmoothBarPotentialTm5")
    pots.append("mockDehnenSmoothBarPotentialDecay")
    pots.append("SolidBodyRotationSpiralArmsPotential")
    pots.append("triaxialLogarithmicHaloPotential")
    pots.append("KuzminOblateStaeckelWrapperPotential")
    pots.append("KuzminKutuzovOblateStaeckelWrapperPotential")
    pots.append("CorotatingRotationSpiralArmsPotential")
    pots.append("CorotatingRotation3DSpiralArmsPotential")
    pots.append("GaussianAmplitudeDehnenBarPotential")
    pots.append("nestedListPotential")
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    pots.append("mockAdiabaticContractionMWP14WrapperPotential")
    pots.append("mockAdiabaticContractionMWP14ExplicitfbarWrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotentialwInclination")
    pots.append("mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination")
    pots.append("mockRotatedTiltedOffsetMWP14WrapperPotential")
    pots.append("mockMovingTurningMWP14WrapperPotential")
    pots.append("mockOffsetMWP14WrapperPotential")
    pots.append("mockTimeDependentAmplitudeWrapperPotential")
    pots.append("mockKuzminLikeWrapperPotential")
    pots.append("MWP14CylindricallySeparablePotentialWrapper")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "MovingObjectPotential",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "SnapshotRZPotential",
        "InterpSnapshotRZPotential",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    if False:
        rmpots.append("DoubleExponentialDiskPotential")
        rmpots.append("RazorThinExponentialDiskPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_poisson():
    pots = _discover_base_pots()
    pots.append("mockTruncatedNFWPotentialn2")
    pots.append("mockTimeDependentTruncatedHernquistPotential")
    pots.append("mockTruncatedTwoPowerPotentialbeta2p5")
    pots.append("mockTimeDependentTruncatedTwoPowerPotential")
    pots.append("specialTwoPowerSphericalPotential")
    pots.append("DehnenTwoPowerSphericalPotential")
    pots.append("DehnenCoreTwoPowerSphericalPotential")
    pots.append("HernquistTwoPowerSphericalPotential")
    pots.append("JaffeTwoPowerSphericalPotential")
    pots.append("NFWTwoPowerSphericalPotential")
    pots.append("CoreNFWTwoPowerSphericalPotential")
    pots.append("specialMiyamotoNagaiPotential")
    pots.append("specialMN3ExponentialDiskPotentialPD")
    pots.append("specialMN3ExponentialDiskPotentialSECH")
    pots.append("specialFlattenedPowerPotential")
    pots.append("specialPowerSphericalPotential")
    pots.append("testMWPotential")
    pots.append("testplanarMWPotential")
    pots.append("testlinearMWPotential")
    pots.append("oblateHernquistPotential")  # in cae these are ever implemented
    pots.append("oblateNFWPotential")
    pots.append("oblateJaffePotential")
    pots.append("prolateHernquistPotential")
    pots.append("prolateNFWPotential")
    pots.append("prolateJaffePotential")
    pots.append("triaxialHernquistPotential")
    pots.append("triaxialNFWPotential")
    pots.append("triaxialJaffePotential")
    pots.append("HernquistTwoPowerTriaxialPotential")
    pots.append("NFWTwoPowerTriaxialPotential")
    pots.append("JaffeTwoPowerTriaxialPotential")
    pots.append("rotatingSpiralArmsPotential")
    pots.append("specialSpiralArmsPotential")
    pots.append("DehnenSmoothDehnenBarPotential")
    pots.append("SolidBodyRotationSpiralArmsPotential")
    pots.append("triaxialLogarithmicHaloPotential")
    pots.append("CorotatingRotationSpiralArmsPotential")
    pots.append("GaussianAmplitudeDehnenBarPotential")
    pots.append("nestedListPotential")
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    pots.append("mockAdiabaticContractionMWP14WrapperPotential")
    pots.append("mockAdiabaticContractionMWP14ExplicitfbarWrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotentialwInclination")
    pots.append("mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination")
    pots.append("mockRotatedTiltedOffsetMWP14WrapperPotential")
    pots.append("mockMovingTurningMWP14WrapperPotential")
    pots.append("mockOffsetMWP14WrapperPotential")
    pots.append("mockTimeDependentAmplitudeWrapperPotential")
    pots.append("mockKuzminLikeWrapperPotential")
    pots.append("sech2DiskMultipoleExpansionPotential")
    pots.append("expwholeDiskMultipoleExpansionPotential")
    pots.append("nonaxiDiskMultipoleExpansionPotential")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "MovingObjectPotential",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "SnapshotRZPotential",
        "InterpSnapshotRZPotential",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    # Default DiskMultipoleExpansionPotential uses exp(-27|z|) which has a
    # derivative discontinuity at z=0 that the multipole expansion cannot
    # resolve well; the sech2/expwhole/nonaxi test cases test Poisson properly
    rmpots.append("DiskMultipoleExpansionPotential")
    if False:
        rmpots.append("DoubleExponentialDiskPotential")
        rmpots.append("RazorThinExponentialDiskPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_poisson_surfdens():
    pots = _discover_base_pots()
    pots.append("testMWPotential")
    """
    pots.append('specialTwoPowerSphericalPotential')
    pots.append('DehnenTwoPowerSphericalPotential')
    pots.append('DehnenCoreTwoPowerSphericalPotential')
    pots.append('HernquistTwoPowerSphericalPotential')
    pots.append('JaffeTwoPowerSphericalPotential')
    pots.append('NFWTwoPowerSphericalPotential')
    pots.append('CoreNFWTwoPowerSphericalPotential')
    pots.append('specialMiyamotoNagaiPotential')
    pots.append('specialMN3ExponentialDiskPotentialPD')
    pots.append('specialMN3ExponentialDiskPotentialSECH')
    pots.append('specialFlattenedPowerPotential')
    pots.append('specialPowerSphericalPotential')
    pots.append('testplanarMWPotential')
    pots.append('testlinearMWPotential')
    pots.append('oblateHernquistPotential') # in cae these are ever implemented
    pots.append('oblateNFWPotential')
    pots.append('oblateJaffePotential')
    pots.append('prolateHernquistPotential')
    pots.append('prolateNFWPotential')
    pots.append('prolateJaffePotential')
    pots.append('triaxialHernquistPotential')
    pots.append('triaxialNFWPotential')
    pots.append('triaxialJaffePotential')
    pots.append('HernquistTwoPowerTriaxialPotential')
    pots.append('NFWTwoPowerTriaxialPotential')
    pots.append('JaffeTwoPowerTriaxialPotential')
    pots.append('rotatingSpiralArmsPotential')
    pots.append('specialSpiralArmsPotential')
    pots.append('DehnenSmoothDehnenBarPotential')
    pots.append('SolidBodyRotationSpiralArmsPotential')
    pots.append('triaxialLogarithmicHaloPotential')
    pots.append('CorotatingRotationSpiralArmsPotential')
    pots.append('GaussianAmplitudeDehnenBarPotential')
    pots.append('nestedListPotential')
    """
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    pots.append("mockAdiabaticContractionMWP14WrapperPotential")
    pots.append("mockAdiabaticContractionMWP14ExplicitfbarWrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotentialwInclination")
    pots.append("mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination")
    pots.append("mockRotatedTiltedOffsetMWP14WrapperPotential")
    pots.append("mockMovingTurningMWP14WrapperPotential")
    pots.append("mockOffsetMWP14WrapperPotential")
    pots.append("mockKuzminLikeWrapperPotential")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "MovingObjectPotential",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "SnapshotRZPotential",
        "InterpSnapshotRZPotential",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    if False:
        rmpots.append("DoubleExponentialDiskPotential")
        rmpots.append("RazorThinExponentialDiskPotential")
    rmpots.append(
        "RazorThinExponentialDiskPotential"
    )  # R2deriv not implemented for |Z| > 0
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_evaluateAndDerivs():
    pots = _discover_base_pots()
    pots.append("mockTruncatedNFWPotentialn2")
    pots.append("mockTimeDependentTruncatedHernquistPotential")
    pots.append("mockTruncatedTwoPowerPotentialbeta2p5")
    pots.append("mockTimeDependentTruncatedTwoPowerPotential")
    pots.append("specialTwoPowerSphericalPotential")
    pots.append("DehnenTwoPowerSphericalPotential")
    pots.append("DehnenCoreTwoPowerSphericalPotential")
    pots.append("HernquistTwoPowerSphericalPotential")
    pots.append("JaffeTwoPowerSphericalPotential")
    pots.append("NFWTwoPowerSphericalPotential")
    pots.append("CoreNFWTwoPowerSphericalPotential")
    pots.append("specialMiyamotoNagaiPotential")
    pots.append("specialMN3ExponentialDiskPotentialPD")
    pots.append("specialMN3ExponentialDiskPotentialSECH")
    pots.append("specialFlattenedPowerPotential")
    pots.append("specialPowerSphericalPotential")
    pots.append("mockCosmphiDiskPotentialnegcp")
    pots.append("mockCosmphiDiskPotentialnegp")
    pots.append("mockDehnenBarPotentialT1")
    pots.append("mockDehnenBarPotentialTm1")
    pots.append("mockDehnenBarPotentialTm1Omega0")
    pots.append("mockDehnenBarPotentialTm5")
    pots.append("mockEllipticalDiskPotentialT1")
    pots.append("mockEllipticalDiskPotentialTm1")
    pots.append("mockSteadyLogSpiralPotentialTm1Omega0")
    pots.append("mockEllipticalDiskPotentialTm5")
    pots.append("mockSteadyLogSpiralPotentialT1")
    pots.append("mockSteadyLogSpiralPotentialTm1")
    pots.append("mockSteadyLogSpiralPotentialTm5")
    pots.append("mockTransientLogSpiralPotential")
    pots.append("mockMovingObjectPotential")
    pots.append("mockMovingObjectNonAxiPotential")
    pots.append("oblateHernquistPotential")  # in cae these are ever implemented
    pots.append("oblateNFWPotential")
    pots.append("oblateJaffePotential")
    pots.append("prolateHernquistPotential")
    pots.append("prolateNFWPotential")
    pots.append("prolateJaffePotential")
    pots.append("triaxialHernquistPotential")
    pots.append("triaxialNFWPotential")
    pots.append("triaxialJaffePotential")
    pots.append("mockSCFZeeuwPotential")
    pots.append("mockSCFNFWPotential")
    pots.append("mockSCFAxiDensity1Potential")
    pots.append("mockSCFAxiDensity2Potential")
    pots.append("mockSCFDensityPotential")
    pots.append("sech2DiskSCFPotential")
    pots.append("expwholeDiskSCFPotential")
    pots.append("nonaxiDiskSCFPotential")
    pots.append("sech2DiskMultipoleExpansionPotential")
    pots.append("expwholeDiskMultipoleExpansionPotential")
    pots.append("nonaxiDiskMultipoleExpansionPotential")
    pots.append("mockMultipoleExpansionSphericalPotential")
    pots.append("mockMultipoleExpansionAxiPotential")
    pots.append("mockMultipoleExpansionPotential")
    pots.append("mockTimeDependentMultipoleExpansionPotential")
    pots.append("rotatingSpiralArmsPotential")
    pots.append("specialSpiralArmsPotential")
    pots.append("SolidBodyRotationSpiralArmsPotential")
    pots.append("DehnenSmoothDehnenBarPotential")
    pots.append("mockDehnenSmoothBarPotentialT1")
    pots.append("mockDehnenSmoothBarPotentialTm1")
    pots.append("mockDehnenSmoothBarPotentialTm5")
    pots.append("mockDehnenSmoothBarPotentialDecay")
    pots.append("triaxialLogarithmicHaloPotential")
    pots.append("KuzminOblateStaeckelWrapperPotential")
    pots.append("KuzminKutuzovOblateStaeckelWrapperPotential")
    pots.append("CorotatingRotationSpiralArmsPotential")
    pots.append("GaussianAmplitudeDehnenBarPotential")
    pots.append("nestedListPotential")
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    pots.append("mockAdiabaticContractionMWP14WrapperPotential")
    pots.append("mockAdiabaticContractionMWP14ExplicitfbarWrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotentialwInclination")
    pots.append("mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination")
    pots.append("mockRotatedTiltedOffsetMWP14WrapperPotential")
    pots.append("mockMovingTurningMWP14WrapperPotential")
    pots.append("mockOffsetMWP14WrapperPotential")
    pots.append("mockTimeDependentAmplitudeWrapperPotential")
    pots.append("mockKuzminLikeWrapperPotential")
    pots.append("MWP14CylindricallySeparablePotentialWrapper")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "MovingObjectPotential",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "SnapshotRZPotential",
        "InterpSnapshotRZPotential",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    if False:
        rmpots.append("DoubleExponentialDiskPotential")
        rmpots.append("RazorThinExponentialDiskPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_amp_mult_divide():
    pots = _discover_base_pots()
    pots.append("mockTruncatedNFWPotentialn2")
    pots.append("mockTimeDependentTruncatedHernquistPotential")
    pots.append("mockTruncatedTwoPowerPotentialbeta2p5")
    pots.append("mockTimeDependentTruncatedTwoPowerPotential")
    pots.append("specialTwoPowerSphericalPotential")
    pots.append("DehnenTwoPowerSphericalPotential")
    pots.append("DehnenCoreTwoPowerSphericalPotential")
    pots.append("HernquistTwoPowerSphericalPotential")
    pots.append("JaffeTwoPowerSphericalPotential")
    pots.append("NFWTwoPowerSphericalPotential")
    pots.append("CoreNFWTwoPowerSphericalPotential")
    pots.append("specialMiyamotoNagaiPotential")
    pots.append("specialMN3ExponentialDiskPotentialPD")
    pots.append("specialMN3ExponentialDiskPotentialSECH")
    pots.append("specialPowerSphericalPotential")
    pots.append("specialFlattenedPowerPotential")
    pots.append("testMWPotential")
    pots.append("testplanarMWPotential")
    pots.append("testlinearMWPotential")
    pots.append("mockInterpRZPotential")
    if _PYNBODY_LOADED:
        pots.append("mockSnapshotRZPotential")
        pots.append("mockInterpSnapshotRZPotential")
    pots.append("mockCosmphiDiskPotentialnegcp")
    pots.append("mockCosmphiDiskPotentialnegp")
    pots.append("mockDehnenBarPotentialT1")
    pots.append("mockDehnenBarPotentialTm1")
    pots.append("mockDehnenBarPotentialTm1Omega0")
    pots.append("mockDehnenBarPotentialTm5")
    pots.append("mockEllipticalDiskPotentialT1")
    pots.append("mockEllipticalDiskPotentialTm1")
    pots.append("mockSteadyLogSpiralPotentialTm1Omega0")
    pots.append("mockEllipticalDiskPotentialTm5")
    pots.append("mockSteadyLogSpiralPotentialT1")
    pots.append("mockSteadyLogSpiralPotentialTm1")
    pots.append("mockSteadyLogSpiralPotentialTm5")
    pots.append("mockTransientLogSpiralPotential")
    pots.append("mockFlatEllipticalDiskPotential")  # for evaluate w/ nonaxi lists
    pots.append("mockMovingObjectPotential")
    pots.append("mockMovingObjectNonAxiPotential")
    pots.append("mockMovingObjectPotentialExplPlummer")
    pots.append("oblateHernquistPotential")
    pots.append("oblateNFWPotential")
    pots.append("oblatenoGLNFWPotential")
    pots.append("oblateJaffePotential")
    pots.append("prolateHernquistPotential")
    pots.append("prolateNFWPotential")
    pots.append("prolateJaffePotential")
    pots.append("triaxialHernquistPotential")
    pots.append("triaxialNFWPotential")
    pots.append("triaxialJaffePotential")
    pots.append("zRotatedTriaxialNFWPotential")
    pots.append("yRotatedTriaxialNFWPotential")
    pots.append("fullyRotatedTriaxialNFWPotential")
    pots.append("fullyRotatednoGLTriaxialNFWPotential")
    pots.append("HernquistTwoPowerTriaxialPotential")
    pots.append("NFWTwoPowerTriaxialPotential")
    pots.append("JaffeTwoPowerTriaxialPotential")
    pots.append("mockSCFZeeuwPotential")
    pots.append("mockSCFNFWPotential")
    pots.append("mockSCFAxiDensity1Potential")
    pots.append("mockSCFAxiDensity2Potential")
    pots.append("mockSCFDensityPotential")
    pots.append("mockAxisymmetricFerrersPotential")
    pots.append("sech2DiskSCFPotential")
    pots.append("expwholeDiskSCFPotential")
    pots.append("nonaxiDiskSCFPotential")
    pots.append("sech2DiskMultipoleExpansionPotential")
    pots.append("expwholeDiskMultipoleExpansionPotential")
    pots.append("nonaxiDiskMultipoleExpansionPotential")
    pots.append("mockMultipoleExpansionSphericalPotential")
    pots.append("mockMultipoleExpansionAxiPotential")
    pots.append("mockMultipoleExpansionPotential")
    pots.append("mockTimeDependentMultipoleExpansionPotential")
    pots.append("rotatingSpiralArmsPotential")
    pots.append("specialSpiralArmsPotential")
    pots.append("DehnenSmoothDehnenBarPotential")
    pots.append("mockDehnenSmoothBarPotentialT1")
    pots.append("mockDehnenSmoothBarPotentialTm1")
    pots.append("mockDehnenSmoothBarPotentialTm5")
    pots.append("mockDehnenSmoothBarPotentialDecay")
    pots.append("SolidBodyRotationSpiralArmsPotential")
    pots.append("triaxialLogarithmicHaloPotential")
    pots.append("CorotatingRotationSpiralArmsPotential")
    pots.append("GaussianAmplitudeDehnenBarPotential")
    pots.append("nestedListPotential")
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    pots.append("mockAdiabaticContractionMWP14WrapperPotential")
    pots.append("mockAdiabaticContractionMWP14ExplicitfbarWrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotentialwInclination")
    pots.append("mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination")
    pots.append("mockRotatedTiltedOffsetMWP14WrapperPotential")
    pots.append("mockMovingTurningMWP14WrapperPotential")
    pots.append("mockOffsetMWP14WrapperPotential")
    pots.append("mockKuzminLikeWrapperPotential")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "MovingObjectPotential",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "SnapshotRZPotential",
        "InterpSnapshotRZPotential",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "linearCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    if False:
        rmpots.append("DoubleExponentialDiskPotential")
        rmpots.append("RazorThinExponentialDiskPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_potential_array_input():
    pots = _discover_base_pots()
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    pots.append("mockAdiabaticContractionMWP14WrapperPotential")
    pots.append("mockAdiabaticContractionMWP14ExplicitfbarWrapperPotential")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "linearCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    rmpots.append("FerrersPotential")
    rmpots.append("RazorThinExponentialDiskPotential")
    rmpots.append("AnyAxisymmetricRazorThinDiskPotential")
    # These cannot be setup without arguments
    rmpots.append("MovingObjectPotential")
    rmpots.append("SnapshotRZPotential")
    rmpots.append("InterpSnapshotRZPotential")
    # 2D ones that cannot use this test
    rmpots.append("CosmphiDiskPotential")
    rmpots.append("EllipticalDiskPotential")
    rmpots.append("LopsidedDiskPotential")
    rmpots.append("HenonHeilesPotential")
    rmpots.append("TransientLogSpiralPotential")
    rmpots.append("SteadyLogSpiralPotential")
    # 1D ones that cannot use this test
    rmpots.append("IsothermalDiskPotential")
    rmpots.append("KGPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_toVertical_array():
    pots = _discover_base_pots()
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    rmpots.append("FerrersPotential")
    rmpots.append("RazorThinExponentialDiskPotential")
    rmpots.append("AnyAxisymmetricRazorThinDiskPotential")
    rmpots.append("AnySphericalPotential")
    rmpots.append("SphericalShellPotential")
    rmpots.append("HomogeneousSpherePotential")
    # These cannot be setup without arguments
    rmpots.append("MovingObjectPotential")
    rmpots.append("SnapshotRZPotential")
    rmpots.append("InterpSnapshotRZPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_potential_at_zero():
    pots = _discover_base_pots()
    pots.append("mockTruncatedNFWPotentialn2")
    pots.append("mockTimeDependentTruncatedHernquistPotential")
    pots.append("mockTruncatedTwoPowerPotentialbeta2p5")
    pots.append("mockTimeDependentTruncatedTwoPowerPotential")
    pots.append("specialTwoPowerSphericalPotential")
    pots.append("DehnenTwoPowerSphericalPotential")
    pots.append("DehnenCoreTwoPowerSphericalPotential")
    pots.append("HernquistTwoPowerSphericalPotential")
    pots.append("JaffeTwoPowerSphericalPotential")
    pots.append("NFWTwoPowerSphericalPotential")
    pots.append("CoreNFWTwoPowerSphericalPotential")
    pots.append("specialMiyamotoNagaiPotential")
    pots.append("specialMN3ExponentialDiskPotentialPD")
    pots.append("specialMN3ExponentialDiskPotentialSECH")
    pots.append("specialPowerSphericalPotential")
    pots.append("specialFlattenedPowerPotential")
    pots.append("testMWPotential")
    pots.append("mockInterpRZPotential")
    if _PYNBODY_LOADED:
        pots.append("mockSnapshotRZPotential")
        pots.append("mockInterpSnapshotRZPotential")
    pots.append("oblateHernquistPotential")
    pots.append("oblateNFWPotential")
    pots.append("oblatenoGLNFWPotential")
    pots.append("oblateJaffePotential")
    pots.append("prolateHernquistPotential")
    pots.append("prolateNFWPotential")
    pots.append("prolateJaffePotential")
    pots.append("triaxialHernquistPotential")
    pots.append("triaxialNFWPotential")
    pots.append("triaxialJaffePotential")
    pots.append("zRotatedTriaxialNFWPotential")  # Difficult bc of rotation
    pots.append("yRotatedTriaxialNFWPotential")  # Difficult bc of rotation
    pots.append("fullyRotatedTriaxialNFWPotential")  # Difficult bc of rotation
    pots.append("fullyRotatednoGLTriaxialNFWPotential")  # Difficult bc of rotation
    pots.append("HernquistTwoPowerTriaxialPotential")
    pots.append("NFWTwoPowerTriaxialPotential")
    # pots.append('JaffeTwoPowerTriaxialPotential') # not finite
    pots.append("mockSCFZeeuwPotential")
    pots.append("mockSCFNFWPotential")
    pots.append("mockSCFAxiDensity1Potential")
    pots.append("mockSCFAxiDensity2Potential")
    pots.append("mockSCFDensityPotential")
    pots.append("sech2DiskSCFPotential")
    pots.append("expwholeDiskSCFPotential")
    pots.append("nonaxiDiskSCFPotential")
    pots.append("sech2DiskMultipoleExpansionPotential")
    pots.append("expwholeDiskMultipoleExpansionPotential")
    pots.append("nonaxiDiskMultipoleExpansionPotential")
    pots.append("mockMultipoleExpansionSphericalPotential")
    pots.append("mockMultipoleExpansionAxiPotential")
    pots.append("mockMultipoleExpansionPotential")
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    pots.append("mockAdiabaticContractionMWP14WrapperPotential")
    pots.append("mockAdiabaticContractionMWP14ExplicitfbarWrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotentialwInclination")
    pots.append("mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination")
    pots.append("mockRotatedTiltedOffsetMWP14WrapperPotential")
    pots.append("mockMovingTurningMWP14WrapperPotential")
    pots.append("mockOffsetMWP14WrapperPotential")
    pots.append("mockKuzminLikeWrapperPotential")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "MovingObjectPotential",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "SnapshotRZPotential",
        "InterpSnapshotRZPotential",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "linearCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    # Remove some more potentials that we don't support for now TO DO
    rmpots.append("BurkertPotential")  # Need to figure out...
    # rmpots.append('FerrersPotential') # Need to figure out...
    # rmpots.append('KuzminKutuzovStaeckelPotential') # Need to figure out...
    rmpots.append("RazorThinExponentialDiskPotential")  # Need to figure out...
    rmpots.append("RingPotential")  # Easy, but who cares?
    # rmpots.append('SoftenedNeedleBarPotential') # Not that hard, but haven't done it
    rmpots.append("SpiralArmsPotential")
    rmpots.append("TwoPowerSphericalPotential")  # Need to figure out
    # rmpots.append('TwoPowerTriaxialPotential') # Need to figure out
    # 2D ones that cannot use this test
    rmpots.append("CosmphiDiskPotential")
    rmpots.append("EllipticalDiskPotential")
    rmpots.append("LopsidedDiskPotential")
    rmpots.append("HenonHeilesPotential")
    rmpots.append("TransientLogSpiralPotential")
    rmpots.append("SteadyLogSpiralPotential")
    # 1D ones that cannot use this test
    rmpots.append("IsothermalDiskPotential")
    rmpots.append("KGPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_potential_at_infinity():
    pots = _discover_base_pots()
    pots.append("mockTruncatedNFWPotentialn2")
    pots.append("mockTimeDependentTruncatedHernquistPotential")
    pots.append("mockTruncatedTwoPowerPotentialbeta2p5")
    pots.append("mockTimeDependentTruncatedTwoPowerPotential")
    # pots.append('specialTwoPowerSphericalPotential')
    pots.append("DehnenTwoPowerSphericalPotential")
    pots.append("DehnenCoreTwoPowerSphericalPotential")
    pots.append("HernquistTwoPowerSphericalPotential")
    pots.append("JaffeTwoPowerSphericalPotential")
    # pots.append('NFWTwoPowerSphericalPotential') # Difficult, and who cares?
    # pots.append('CoreNFWTwoPowerSphericalPotential')
    pots.append("specialMiyamotoNagaiPotential")
    pots.append("specialMN3ExponentialDiskPotentialPD")
    pots.append("specialMN3ExponentialDiskPotentialSECH")
    pots.append("specialPowerSphericalPotential")
    pots.append("specialFlattenedPowerPotential")
    pots.append("testMWPotential")
    pots.append("mockInterpRZPotential")
    # if _PYNBODY_LOADED:
    #    pots.append('mockSnapshotRZPotential')
    #    pots.append('mockInterpSnapshotRZPotential')
    pots.append("oblateHernquistPotential")
    pots.append("oblateNFWPotential")
    pots.append("oblatenoGLNFWPotential")
    pots.append("oblateJaffePotential")
    pots.append("prolateHernquistPotential")
    pots.append("prolateNFWPotential")
    pots.append("prolateJaffePotential")
    pots.append("triaxialHernquistPotential")
    pots.append("triaxialNFWPotential")
    pots.append("triaxialJaffePotential")
    # pots.append('zRotatedTriaxialNFWPotential') # Difficult bc of rotation
    # pots.append('yRotatedTriaxialNFWPotential') # Difficult bc of rotation
    # pots.append('fullyRotatedTriaxialNFWPotential') # Difficult bc of rotation
    # pots.append('fullyRotatednoGLTriaxialNFWPotential') # Difficult bc of rotation
    # pots.append('HernquistTwoPowerTriaxialPotential')
    # pots.append('NFWTwoPowerTriaxialPotential')
    # pots.append('JaffeTwoPowerTriaxialPotential')
    pots.append("mockSCFZeeuwPotential")
    pots.append("mockSCFNFWPotential")
    pots.append("mockSCFAxiDensity1Potential")
    pots.append("mockSCFAxiDensity2Potential")
    pots.append("mockSCFDensityPotential")
    pots.append("sech2DiskSCFPotential")
    pots.append("expwholeDiskSCFPotential")
    pots.append("nonaxiDiskSCFPotential")
    pots.append("sech2DiskMultipoleExpansionPotential")
    pots.append("expwholeDiskMultipoleExpansionPotential")
    pots.append("nonaxiDiskMultipoleExpansionPotential")
    pots.append("mockMultipoleExpansionSphericalPotential")
    pots.append("mockMultipoleExpansionAxiPotential")
    pots.append("mockMultipoleExpansionPotential")
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    pots.append("mockAdiabaticContractionMWP14WrapperPotential")
    pots.append("mockAdiabaticContractionMWP14ExplicitfbarWrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
    pots.append("mockRotatedAndTiltedMWP14WrapperPotentialwInclination")
    pots.append("mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination")
    pots.append("mockRotatedTiltedOffsetMWP14WrapperPotential")
    pots.append("mockMovingTurningMWP14WrapperPotential")
    pots.append("mockOffsetMWP14WrapperPotential")
    pots.append("mockKuzminLikeWrapperPotential")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "MovingObjectPotential",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "SnapshotRZPotential",
        "InterpSnapshotRZPotential",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "linearCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    # Remove some more potentials that we don't support for now TO DO
    rmpots.append("FerrersPotential")  # Need to figure out...
    rmpots.append("KuzminKutuzovStaeckelPotential")  # Need to figure out...
    rmpots.append("RazorThinExponentialDiskPotential")  # Need to figure out...
    rmpots.append("SoftenedNeedleBarPotential")  # Not that hard, but haven't done it
    rmpots.append("SpiralArmsPotential")  # Need to have 0 x cos = 0
    rmpots.append("TwoPowerTriaxialPotential")  # Need to figure out
    # 2D ones that cannot use this test
    rmpots.append("CosmphiDiskPotential")
    rmpots.append("EllipticalDiskPotential")
    rmpots.append("LopsidedDiskPotential")
    rmpots.append("HenonHeilesPotential")
    rmpots.append("TransientLogSpiralPotential")
    rmpots.append("SteadyLogSpiralPotential")
    # 1D ones that cannot use this test
    rmpots.append("IsothermalDiskPotential")
    rmpots.append("KGPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


def _make_pots_toVertical_toPlanar():
    pots = _discover_base_pots()
    pots.append("mockInterpSphericalPotential")
    pots.append("mockInterpSphericalPotentialwForce")
    rmpots = [
        "Potential",
        "MWPotential",
        "MWPotential2014",
        "MovingObjectPotential",
        "interpRZPotential",
        "linearPotential",
        "planarAxiPotential",
        "planarPotential",
        "verticalPotential",
        "PotentialError",
        "SnapshotRZPotential",
        "InterpSnapshotRZPotential",
        "EllipsoidalPotential",
        "NumericalPotentialDerivativesMixin",
        "SphericalHarmonicPotentialMixin",
        "SphericalPotential",
        "TruncatedTwoPowerSphericalPotential",
        "interpSphericalPotential",
        "CompositePotential",
        "planarCompositePotential",
        "baseCompositePotential",
        "KuijkenDubinskiDiskExpansionPotential",
    ]
    if False:
        rmpots.append("DoubleExponentialDiskPotential")
        rmpots.append("RazorThinExponentialDiskPotential")
    for p in rmpots:
        pots.remove(p)
    return pots


_NORMALIZE_POTS = _make_pots_normalize()
_FORCEASDERIV_POTS = _make_pots_forceAsDeriv()
_2NDDERIV_POTS = _make_pots_2ndDeriv()
_POISSON_POTS = _make_pots_poisson()
_POISSON_SURFDENS_POTS = _make_pots_poisson_surfdens()
_EVALANDDERIVS_POTS = _make_pots_evaluateAndDerivs()
_AMPMULTDIV_POTS = _make_pots_amp_mult_divide()
_ARRAYINPUT_POTS = _make_pots_potential_array_input()
_TOVERTICAL_ARRAY_POTS = _make_pots_toVertical_array()
_AT_ZERO_POTS = _make_pots_potential_at_zero()
_AT_INFINITY_POTS = _make_pots_potential_at_infinity()
_TOVERTICAL_TOPLANAR_POTS = _make_pots_toVertical_toPlanar()
_PICKLE_POTS = _make_pots_pickle()


# Test whether the normalization of the potential works
@pytest.mark.parametrize("potname", _NORMALIZE_POTS)
def test_normalize_potential(potname):
    p = potname
    # Setup instance of potential
    try:
        tclass = getattr(potential, p)
    except AttributeError:
        tclass = getattr(sys.modules[__name__], p)
    tp = tclass()
    if hasattr(tp, "isNonAxi") and tp.isNonAxi:
        pytest.skip(
            "skip, bc vcirc not well defined"
        )  # skip, bc vcirc not well defined
    if not hasattr(tp, "normalize"):
        pytest.skip("no normalize")
    tp.normalize(1.0)
    assert (tp.Rforce(1.0, 0.0) + 1.0) ** 2.0 < 10.0**-16.0, (
        "Normalization of %s potential fails" % p
    )
    assert (tp.vcirc(1.0) ** 2.0 - 1.0) ** 2.0 < 10.0**-16.0, (
        "Normalization of %s potential fails" % p
    )
    tp.normalize(0.5)
    if hasattr(tp, "toPlanar"):
        ptp = tp.toPlanar()
    else:
        ptp = tp
    assert (ptp.Rforce(1.0, 0.0) + 0.5) ** 2.0 < 10.0**-16.0, (
        "Normalization of %s potential fails" % p
    )
    assert (ptp.vcirc(1.0) ** 2.0 - 0.5) ** 2.0 < 10.0**-16.0, (
        "Normalization of %s potential fails" % p
    )
    return None


# SphericalShell and RingPotential's setup, bc not done elsewhere; this ran once
# after the test_normalize_potential loop, so it is its own (non-parametrized) test.
def test_normalize_potential_extra():
    # Also test SphericalShell and RingPotential's setup, bc not done elsewhere
    tp = potential.SphericalShellPotential(normalize=1.0)
    assert (tp.Rforce(1.0, 0.0) + 1.0) ** 2.0 < 10.0**-16.0, (
        "Normalization of %s potential fails" % "SphericalShellPotential"
    )
    assert (tp.vcirc(1.0) ** 2.0 - 1.0) ** 2.0 < 10.0**-16.0, (
        "Normalization of %s potential fails" % "SphericalShellPotential"
    )
    tp = potential.RingPotential(normalize=0.5)
    assert (tp.Rforce(1.0, 0.0) + 0.5) ** 2.0 < 10.0**-16.0, (
        "Normalization of %s potential fails" % "RingPotential"
    )
    assert (tp.vcirc(1.0) ** 2.0 - 0.5) ** 2.0 < 10.0**-16.0, (
        "Normalization of %s potential fails" % "RingPotential"
    )
    return None


# Potentials have to survive a pickle round-trip: multiprocessing ships them to
# worker processes by pickling them, and galpy.util.save_pickles is public API.
@pytest.mark.parametrize("potname", _PICKLE_POTS)
def test_pickling_potential(potname):
    import pickle

    tp = getattr(potential, potname)()
    up = pickle.loads(pickle.dumps(tp))
    # Exact equality, not a tolerance: unpickling has to reproduce the object,
    # so every method has to return the identical float
    nchecked = 0
    for R, z in [(0.5, 0.125), (1.0, 0.0), (2.0, -0.75)]:
        for method in ["__call__", "Rforce", "zforce", "dens"]:
            try:
                expected = getattr(tp, method)(R, z)
            except Exception:  # not supported by this potential/at this point
                continue
            got = getattr(up, method)(R, z)
            # Exact equality, with one carve-out: a NaN has to compare equal to
            # itself. Under a trace some potentials return NaN off-domain by
            # design (RazorThinExponentialDisk._R2deriv: the domain cannot be
            # decided at trace time), and `nan == nan` is False, so a plain ==
            # fails on two values that in fact agree.
            both_nan = bool(numpy.isnan(as_numpy(got))) and bool(
                numpy.isnan(as_numpy(expected))
            )
            assert both_nan or got == expected, (
                f"Unpickled {potname}.{method}({R}, {z}) differs from the original"
            )
            nchecked += 1
    assert nchecked > 0, f"No method of {potname} could be checked after unpickling"
    return None


# The callables the pickling tests below hand to potentials live at module level
# on purpose: a function defined inside the test body is a local object, which
# pickle cannot look up by name any more than it can a lambda, so the tests
# would fail on their own fixtures rather than on the potential.
def _pickletest_dens(R, z):
    xp = get_namespace(R, z)
    return 13.5 * xp.exp(-3.0 * R) * xp.exp(-27.0 * xp.abs(z))


def _pickletest_dens_tdep(R, z, t=0.0):
    return (1.0 + 0.2 * numpy.sin(0.7 * t)) * _pickletest_dens(R, z)


def _pickletest_dens_nonaxi(R, z, phi):
    return _pickletest_dens(R, z) * (1.0 + 0.05 * numpy.cos(phi))


def _pickletest_Sigma(R):
    return get_namespace(R).exp(-R / 0.3)


def _pickletest_dSigmadR(R):
    return -get_namespace(R).exp(-R / 0.3) / 0.3


def _pickletest_d2SigmadR2(R):
    return get_namespace(R).exp(-R / 0.3) / 0.3**2.0


def _pickletest_hz(z):
    xp = get_namespace(z)
    return 1.0 / 2.0 / 0.04 * xp.exp(-xp.abs(z) / 0.04)


def _pickletest_Hz(z):
    xp = get_namespace(z)
    return (xp.exp(-xp.abs(z) / 0.04) - 1.0 + xp.abs(z) / 0.04) * 0.04 / 2.0


def _pickletest_dHzdz(z):
    xp = get_namespace(z)
    return 0.5 * xp.sign(z) * (1.0 - xp.exp(-xp.abs(z) / 0.04))


def _pickletest_spherical_dens(r):
    return 0.64 / r / (1.0 + r) ** 3.0


if _APY_LOADED:
    from astropy import units as _pickletest_units

    def _pickletest_sdens_unit_output(R):
        return (
            1.5
            * numpy.exp(-3.0 * R)
            * _pickletest_units.Msun
            / _pickletest_units.pc**2.0
        )

    def _pickletest_sdens_unit_input(R):
        return 1.5 * numpy.exp(-3.0 * R / _pickletest_units.kpc)

    def _pickletest_sdens_unit_both(R):
        return (
            1.5
            * numpy.exp(-3.0 * R / _pickletest_units.kpc)
            * _pickletest_units.Msun
            / _pickletest_units.pc**2.0
        )

    def _pickletest_dens_unit_output(r):
        return (
            (0.64 / r / (1.0 + r) ** 3.0)
            * _pickletest_units.Msun
            / _pickletest_units.pc**3.0
        )

    def _pickletest_dens_unit_input(r):
        return (
            0.64
            / (r / _pickletest_units.kpc)
            / (1.0 + r / _pickletest_units.kpc) ** 3.0
        )

    def _pickletest_dens_unit_both(r):
        return (
            (
                0.64
                / (r / _pickletest_units.kpc)
                / (1.0 + r / _pickletest_units.kpc) ** 3.0
            )
            * _pickletest_units.Msun
            / _pickletest_units.pc**3.0
        )


# The potentials that take user-supplied callables build closures out of them,
# which pickle cannot look up by name; these are the configurations of those
# potentials that the default constructor does not reach.
def test_getstate_leaks_no_scipy_splines():
    import pickle

    # scipy 1.18 cannot pickle PPoly/BPoly/CubicSpline (it caches the array
    # namespace -- a module -- on them), so no __getstate__ may leave one in the
    # state it returns.
    #
    # Asserted STRUCTURALLY rather than by listing attribute names. The
    # name-list approach has now missed the same class of case three times: the
    # attributes only a TIME-DEPENDENT expansion creates (_I_*_interp, _rho_*_interp
    # on Multipole; _Acos_interp on SCF) are absent from a static instance, and a
    # time-dependent potential is not default-constructible so the enumeration in
    # _make_pots_pickle never sees one.
    from scipy.interpolate import BPoly, PPoly

    def find_splines(obj):
        if isinstance(obj, (PPoly, BPoly)):
            return [obj]
        if isinstance(obj, (list, tuple)):
            return [s for item in obj for s in find_splines(item)]
        if isinstance(obj, dict):
            return [s for item in obj.values() for s in find_splines(item)]
        return []

    _mn = potential.MiyamotoNagaiPotential(amp=1.3, a=0.5, b=0.3)
    _rgrid = numpy.geomspace(0.05, 20.0, 30)
    _tgrid = numpy.linspace(0.0, 2.0, 5)
    cases = {
        "Multipole static": potential.MultipoleExpansionPotential.from_density(
            _pickletest_dens, L=4, symmetry="axisymmetric", rgrid=_rgrid
        ),
        # the configuration that populates the _interp attributes at all
        "Multipole time-dependent": potential.MultipoleExpansionPotential.from_density(
            _pickletest_dens_tdep,
            L=4,
            symmetry="axisymmetric",
            rgrid=_rgrid,
            tgrid=_tgrid,
        ),
    }
    for name, pot in cases.items():
        state = pot.__getstate__()
        leaked = find_splines(state)
        assert not leaked, (
            f"{name}: __getstate__ leaks {len(leaked)} scipy "
            f"{type(leaked[0]).__name__} object(s), which scipy 1.18 cannot pickle"
        )
        # spline-free is necessary but not sufficient -- the packed attributes
        # must actually pickle. Whole-object pickling is NOT asserted here:
        # from_density stores an internal lambda, so any potential built through
        # it is unpicklable for an unrelated reason (the closure issue), which
        # would mask exactly what this test is checking.
        for attr in pot._PICKLE_SPLINE_ATTRS:
            if attr in state:
                pickle.dumps(state[attr])


def test_pickling_potential_user_callables():
    import pickle

    dens = _pickletest_dens
    pots = {
        # dict-specified profiles: the closures are built by _parse_Sigma_dict /
        # _parse_hz_dict, so both profile types of each have to be re-derivable
        "DiskSCF exp/exp": potential.DiskSCFPotential(dens=dens),
        "DiskSCF expwhole/sech2": potential.DiskSCFPotential(
            Sigma={"type": "expwhole", "h": 1.0 / 3.0, "amp": 1.0, "Rhole": 0.5},
            hz={"type": "sech2", "h": 1.0 / 27.0},
        ),
        # user-supplied profile callables: kept as-is, only the phiME closure
        # around them is rebuilt
        "DiskSCF callables": potential.DiskSCFPotential(
            Sigma=_pickletest_Sigma,
            dSigmadR=_pickletest_dSigmadR,
            d2SigmadR2=_pickletest_d2SigmadR2,
            Sigma_amp=1.0,
            hz=_pickletest_hz,
            Hz=_pickletest_Hz,
            dHzdz=_pickletest_dHzdz,
        ),
        # non-axisymmetric: takes the other branch of _set_dens_funcs
        "DiskSCF nonaxi": potential.DiskSCFPotential(dens=_pickletest_dens_nonaxi),
        # non-axisymmetric multipole: the ONLY configuration that populates the
        # _I_*_sin spline attributes, so an axisymmetric case alone would not
        # exercise half of what __getstate__ has to pack
        "DiskMultipole nonaxi": potential.DiskMultipoleExpansionPotential(
            dens=_pickletest_dens_nonaxi
        ),
        "AnySpherical": potential.AnySphericalPotential(
            dens=_pickletest_spherical_dens
        ),
    }
    for label, tp in pots.items():
        up = pickle.loads(pickle.dumps(tp))
        for R, z in [(0.8, 0.05), (1.0, 0.0), (1.3, -0.2)]:
            for method in ["__call__", "Rforce", "zforce", "dens"]:
                assert getattr(up, method)(R, z) == getattr(tp, method)(R, z), (
                    f"Unpickled {label}.{method}({R}, {z}) differs from the original"
                )
    return None


# A density given in / expecting astropy units is wrapped in a unit-adapting
# closure, one per combination of (input has units, output has units)
@pytest.mark.skipif(not _APY_LOADED, reason="astropy not installed")
def test_pickling_potential_unitful_dens():
    import pickle

    for label, dens in [
        ("output", _pickletest_dens_unit_output),
        ("input", _pickletest_dens_unit_input),
        ("both", _pickletest_dens_unit_both),
    ]:
        tp = potential.AnySphericalPotential(dens=dens, ro=8.0, vo=220.0)
        up = pickle.loads(pickle.dumps(tp))
        for r in [0.5, 1.0, 2.0]:
            assert up.dens(r, 0.0, use_physical=False) == tp.dens(
                r, 0.0, use_physical=False
            ), f"Unpickled AnySphericalPotential (units in/out: {label}) dens differs"
            assert up.Rforce(r, 0.0, use_physical=False) == tp.Rforce(
                r, 0.0, use_physical=False
            ), f"Unpickled AnySphericalPotential (units in/out: {label}) Rforce differs"
    return None


# A user-supplied lambda still cannot be pickled -- that is a documented
# limitation (same as FDMDynamicalFrictionForce's sigmar=), and the fix above
# must not paper over it by silently dropping the density
def test_pickling_potential_lambda_raises():
    import pickle

    for tp in [
        potential.AnySphericalPotential(dens=lambda r: 0.5 / r**3.0),
        potential.DiskSCFPotential(dens=lambda R, z: numpy.exp(-R - numpy.fabs(z))),
    ]:
        with pytest.raises((AttributeError, pickle.PicklingError)):
            pickle.dumps(tp)
    return None


def _pickletest_dens_t(R, z, phi=0.0, t=0.0):
    return _pickletest_spherical_dens(numpy.sqrt(R**2.0 + z**2.0)) * (1.0 + 0.1 * t)


def _pickletest_rho_cos_t(r, t):
    return _pickletest_spherical_dens(r) * (1.0 + 0.1 * t)


def _pickletest_acos_t(t):
    A = numpy.zeros((3, 1, 1))
    A[0, 0, 0] = 1.0 + 0.1 * t
    return A


def _pickletest_zero_t(t):
    return 0.0 * t


def _pickletest_omega_t(t):
    return 0.1 + 0.01 * t


def _pickletest_xp(x):
    # the namespace of x itself (traced under --jit), numpy for a float
    return get_namespace(x) if is_backend_array(x) else numpy


def _pickletest_a0_t(t):
    return 0.01 * _pickletest_xp(t).sin(t)


def _pickletest_sdens(R):
    return 1.5 * _pickletest_xp(R).exp(-3.0 * R)


# Configurations in which galpy itself built lambdas or closures, so that the
# potential did not pickle even when everything the user gave was picklable
def test_pickling_potential_galpy_closures():
    import pickle

    tgrid = numpy.linspace(0.0, 1.0, 5)
    rgrid = numpy.geomspace(1e-3, 30, 201)
    pots = {
        "Multipole f(r, t) without sine terms": potential.MultipoleExpansionPotential(
            rho_cos_splines=[[_pickletest_rho_cos_t]], rgrid=rgrid, tgrid=tgrid
        ),
        "Multipole.from_density time-dependent": (
            potential.MultipoleExpansionPotential.from_density(
                _pickletest_dens_t, L=1, rgrid=rgrid, tgrid=tgrid, symmetry="spherical"
            )
        ),
        "Multipole.from_scf time-dependent": (
            potential.MultipoleExpansionPotential.from_scf(
                potential.SCFPotential(Acos=_pickletest_acos_t, tgrid=tgrid),
                rgrid=rgrid,
            )
        ),
    }
    for label, tp in pots.items():
        up = pickle.loads(pickle.dumps(tp))
        for R, z, t in [(0.8, 0.05, 0.1), (1.0, 0.0, 0.5), (1.3, -0.2, 0.9)]:
            for func in [
                potential.evaluatePotentials,
                potential.evaluateRforces,
                potential.evaluatezforces,
            ]:
                assert func(up, R, z, t=t) == func(tp, R, z, t=t), (
                    f"Unpickled {label} differs from the original"
                )
    # the time-dependent SCF's radial-basis cache is left out of the state
    multipoles = (
        pots["Multipole.from_scf time-dependent"]._rho_cos_funcs[0][0]._multipoles
    )
    assert len(multipoles._cache) > 0
    assert multipoles.__getstate__()["_cache"] == {}
    frames = {
        "Omega(t), finite-difference Omegadot": potential.NonInertialFrameForce(
            Omega=_pickletest_omega_t
        ),
        "three Omega(t)": potential.NonInertialFrameForce(
            Omega=[_pickletest_zero_t, _pickletest_zero_t, _pickletest_omega_t]
        ),
        "constant a0": potential.NonInertialFrameForce(a0=[0.0, 0.01, 0.02]),
        "Omega(t), a0(t), x0(t), v0(t)": potential.NonInertialFrameForce(
            Omega=_pickletest_omega_t,
            Omegadot=_pickletest_zero_t,
            a0=[_pickletest_a0_t, _pickletest_zero_t, _pickletest_a0_t],
            x0=[_pickletest_zero_t, _pickletest_a0_t, _pickletest_zero_t],
            v0=[_pickletest_a0_t, _pickletest_zero_t, _pickletest_zero_t],
        ),
    }
    for label, tf in frames.items():
        uf = pickle.loads(pickle.dumps(tf))
        for R, z, phi, t in [(0.8, 0.05, 0.3, 0.1), (1.3, -0.2, 2.0, 0.9)]:
            v = [0.1, 1.0, -0.05]
            for func in [
                potential.evaluateRforces,
                potential.evaluatezforces,
                potential.evaluatephitorques,
            ]:
                assert func(uf, R, z, phi=phi, t=t, v=v) == func(
                    tf, R, z, phi=phi, t=t, v=v
                ), (
                    f"Unpickled NonInertialFrameForce ({label}) differs from the original"
                )
    return None


# A surface density given in / expecting astropy units is wrapped in a
# unit-adapting closure, as for AnySphericalPotential's density
@pytest.mark.skipif(not _APY_LOADED, reason="astropy not installed")
def test_pickling_anyaxisymmetricrazorthindisk_unitful_sdens():
    import pickle

    for label, sdens in [
        ("output", _pickletest_sdens_unit_output),
        ("input", _pickletest_sdens_unit_input),
        ("both", _pickletest_sdens_unit_both),
    ]:
        tp = potential.AnyAxisymmetricRazorThinDiskPotential(
            surfdens=sdens, ro=8.0, vo=220.0
        )
        up = pickle.loads(pickle.dumps(tp))
        # the rebuilt units wrapper itself (a density in astropy units cannot
        # be evaluated on traced coordinates, so not through the potential)
        for R in [0.5, 1.0, 2.0]:
            assert up._sdens(R) == tp._sdens(R), (
                f"Unpickled AnyAxisymmetricRazorThinDiskPotential's surface density (units: {label}) differs"
            )
        assert up._pot_zero == tp._pot_zero
    return None


# As test_pickling_potential_drops_units_wrapper, for the surface density of
# AnyAxisymmetricRazorThinDiskPotential
def test_pickling_anyaxisymmetricrazorthindisk_drops_units_wrapper():
    import pickle

    tp = potential.AnyAxisymmetricRazorThinDiskPotential(surfdens=_pickletest_sdens)
    tp._sdens_unit_output = True  # pretend the surface density came with units
    tp._set_sdens()
    state = tp.__getstate__()
    assert "_sdens" not in state, "the units wrapper must not be pickled"
    assert state["_sdens_input"] is _pickletest_sdens
    up = pickle.loads(pickle.dumps(tp))
    for R, z in [(0.5, 0.1), (1.0, 0.0)]:
        assert up.Rforce(R, z, use_physical=False) == tp.Rforce(
            R, z, use_physical=False
        )
    return None


# Test whether the derivative of the potential is minus the force
@pytest.mark.parametrize("potname", _FORCEASDERIV_POTS)
def test_forceAsDeriv_potential(potname):
    p = potname
    Rs = numpy.array([0.5, 1.0, 2.0])
    Zs = numpy.array([0.0, 0.125, -0.125, 0.25, -0.25])
    phis = numpy.array(
        [0.0, 0.5, -0.5, 1.0, -1.0, numpy.pi, 0.5 + numpy.pi, 1.0 + numpy.pi]
    )
    # tolerances in log10
    tol = {}
    tol["default"] = -8.0
    tol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
    tol["RazorThinExponentialDiskPotential"] = -6.0
    tol["AnyAxisymmetricRazorThinDiskPotential"] = -4.9
    tol["mockInterpRZPotential"] = -4.0
    tol["FerrersPotential"] = -7.0
    if True:
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        if hasattr(tp, "normalize"):
            tp.normalize(1.0)
        # Set tolerance
        if p in list(tol.keys()):
            ttol = tol[p]
        else:
            ttol = tol["default"]
        # Radial force
        for ii in range(len(Rs)):
            for jj in range(len(Zs)):
                dr = 10.0**-8.0
                newR = Rs[ii] + dr
                dr = newR - Rs[ii]  # Representable number
                if isinstance(tp, potential.linearPotential):
                    mpotderivR = (
                        potential.evaluatelinearPotentials(tp, Rs[ii])
                        - potential.evaluatelinearPotentials(tp, Rs[ii] + dr)
                    ) / dr
                    tRforce = potential.evaluatelinearForces(tp, Rs[ii])
                elif isinstance(tp, potential.planarPotential):
                    mpotderivR = (
                        potential.evaluateplanarPotentials(tp, Rs[ii], phi=Zs[jj])
                        - potential.evaluateplanarPotentials(
                            tp, Rs[ii] + dr, phi=Zs[jj]
                        )
                    ) / dr
                    tRforce = potential.evaluateplanarRforces(tp, Rs[ii], phi=Zs[jj])
                else:
                    mpotderivR = (
                        potential.evaluatePotentials(tp, Rs[ii], Zs[jj], phi=1.0)
                        - potential.evaluatePotentials(tp, Rs[ii] + dr, Zs[jj], phi=1.0)
                    ) / dr
                    tRforce = potential.evaluateRforces(tp, Rs[ii], Zs[jj], phi=1.0)
                if tRforce**2.0 < 10.0**ttol:
                    assert mpotderivR**2.0 < 10.0**ttol, (
                        f"Calculation of the Radial force as the Radial derivative of the {p} potential fails at (R,Z) = ({Rs[ii]:.3f},{Zs[jj]:.3f}); diff = {numpy.fabs(tRforce - mpotderivR):e}, rel. diff = {numpy.fabs((tRforce - mpotderivR) / tRforce):e}"
                    )
                else:
                    assert (tRforce - mpotderivR) ** 2.0 / tRforce**2.0 < 10.0**ttol, (
                        f"Calculation of the Radial force as the Radial derivative of the {p} potential fails at (R,Z) = ({Rs[ii]:.3f},{Zs[jj]:.3f}); diff = {numpy.fabs(tRforce - mpotderivR):e}, rel. diff = {numpy.fabs((tRforce - mpotderivR) / tRforce):e}"
                    )
        # azimuthal torque, if it exists
        if isinstance(tp, potential.linearPotential):
            return  # was `continue`: only skips the remaining sub-blocks for this potential
        for ii in range(len(Rs)):
            for jj in range(len(phis)):
                dphi = 10.0**-8.0
                newphi = phis[jj] + dphi
                dphi = newphi - phis[jj]  # Representable number
                if isinstance(tp, potential.planarPotential):
                    mpotderivphi = (
                        tp(Rs[ii], phi=phis[jj]) - tp(Rs[ii], phi=phis[jj] + dphi)
                    ) / dphi
                    tphitorque = potential.evaluateplanarphitorques(
                        tp, Rs[ii], phi=phis[jj]
                    )
                else:
                    mpotderivphi = (
                        tp(Rs[ii], 0.05, phi=phis[jj])
                        - tp(Rs[ii], 0.05, phi=phis[jj] + dphi)
                    ) / dphi
                    tphitorque = potential.evaluatephitorques(
                        tp, Rs[ii], 0.05, phi=phis[jj]
                    )
                try:
                    if tphitorque**2.0 < 10.0**ttol:
                        assert mpotderivphi**2.0 < 10.0**ttol
                    else:
                        assert (
                            tphitorque - mpotderivphi
                        ) ** 2.0 / tphitorque**2.0 < 10.0**ttol
                except AssertionError:
                    if isinstance(tp, potential.planarPotential):
                        raise AssertionError(
                            f"Calculation of the azimuthal torque as the azimuthal derivative of the {p} potential fails at (R,phi) = ({Rs[ii]:.3f},{phis[jj]:.3f}); diff = {numpy.fabs(tphitorque - mpotderivphi):e}, rel. diff = {numpy.fabs((tphitorque - mpotderivphi) / tphitorque):e}"
                        )
                    else:
                        raise AssertionError(
                            f"Calculation of the azimuthal torque as the azimuthal derivative of the {p} potential fails at (R,Z,phi) = ({Rs[ii]:.3f},0.05,{phis[jj]:.3f}); diff = {numpy.fabs(tphitorque - mpotderivphi):e}, rel. diff = {numpy.fabs((tphitorque - mpotderivphi) / tphitorque):e}"
                        )
        # Vertical force, if it exists
        if isinstance(tp, potential.planarPotential) or isinstance(
            tp, potential.linearPotential
        ):
            return  # was `continue`: only skips the remaining sub-blocks for this potential

        for ii in range(len(Rs)):
            for jj in range(len(Zs)):
                ##Excluding KuzminDiskPotential when z = 0
                if Zs[jj] == 0 and (
                    isinstance(tp, potential.KuzminDiskPotential)
                    or isinstance(tp, KuzminOblateStaeckelWrapperPotential)
                ):
                    continue
                dz = 10.0**-8.0
                newZ = Zs[jj] + dz
                dz = newZ - Zs[jj]  # Representable number
                if Zs[jj] == 0.0:
                    # At the midplane Phi may have a |z| KINK -- a razor-thin
                    # disk's is exactly 2*pi*Sigma(R)*|z| -- and there the
                    # one-sided difference measures the one-sided slope, which
                    # is +2*pi*Sigma(R), not dPhi/dz. Phi is even in z about a
                    # midplane where Fz vanishes, so the CENTRED difference is
                    # the right probe: it is 0 for the kink and -Fz for a smooth
                    # potential, and it is O(dz^2) rather than O(dz) accurate.
                    mpotderivz = (
                        tp(Rs[ii], Zs[jj] - dz, phi=1.0)
                        - tp(Rs[ii], Zs[jj] + dz, phi=1.0)
                    ) / (2.0 * dz)
                else:
                    mpotderivz = (
                        tp(Rs[ii], Zs[jj], phi=1.0) - tp(Rs[ii], Zs[jj] + dz, phi=1.0)
                    ) / dz
                tzforce = potential.evaluatezforces(tp, Rs[ii], Zs[jj], phi=1.0)
                if tzforce**2.0 < 10.0**ttol:
                    assert mpotderivz**2.0 < 10.0**ttol, (
                        f"Calculation of the vertical force as the vertical derivative of the {p} potential fails at (R,Z) = ({Rs[ii]:.3f},{Zs[jj]:.3f}); diff = {numpy.fabs(mpotderivz):e}, rel. diff = {numpy.fabs((tzforce - mpotderivz) / tzforce):e}"
                    )
                else:
                    assert (tzforce - mpotderivz) ** 2.0 / tzforce**2.0 < 10.0**ttol, (
                        f"Calculation of the vertical force as the vertical derivative of the {p} potential fails at (R,Z) = ({Rs[ii]:.3f},{Zs[jj]:.3f}); diff = {numpy.fabs(mpotderivz):e}, rel. diff = {numpy.fabs((tzforce - mpotderivz) / tzforce):e}"
                    )


# Test whether the second derivative of the potential is minus the derivative of the force
@pytest.mark.parametrize("potname", _2NDDERIV_POTS)
def test_2ndDeriv_potential(potname):
    p = potname
    Rs = numpy.array([0.5, 1.0, 2.0])
    Zs = numpy.array([0.0, 0.125, -0.125, 0.25, -0.25])
    phis = numpy.array(
        [0.0, 0.5, -0.5, 1.0, -1.0, numpy.pi, 0.5 + numpy.pi, 1.0 + numpy.pi]
    )
    # tolerances in log10
    tol = {}
    tol["default"] = -8.0
    tol["DoubleExponentialDiskPotential"] = -3.0  # these are more difficult
    tol["RazorThinExponentialDiskPotential"] = -6.0
    tol["AnyAxisymmetricRazorThinDiskPotential"] = -4.5
    tol["mockInterpRZPotential"] = -4.0
    tol["mockInterpRZPotentialwSecondDerivs"] = -4.0
    tol["DehnenBarPotential"] = -7.0
    if True:
        # if not 'NFW' in p: continue #For testing the test
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        if hasattr(tp, "normalize"):
            tp.normalize(1.0)
        # Set tolerance
        if p in list(tol.keys()):
            ttol = tol[p]
        else:
            ttol = tol["default"]
        # 2nd radial
        if hasattr(tp, "_R2deriv"):
            for ii in range(len(Rs)):
                for jj in range(len(Zs)):
                    if (
                        p == "RazorThinExponentialDiskPotential"
                        and numpy.fabs(Zs[jj]) > 0.0
                    ):
                        continue  # Not implemented
                    dr = 10.0**-8.0
                    newR = Rs[ii] + dr
                    dr = newR - Rs[ii]  # Representable number
                    if isinstance(tp, potential.linearPotential):
                        mRforcederivR = (
                            tp.Rforce(Rs[ii]) - tp.Rforce(Rs[ii] + dr)
                        ) / dr
                        tR2deriv = tp.R2deriv(Rs[ii])
                    elif isinstance(tp, potential.planarPotential):
                        mRforcederivR = (
                            tp.Rforce(Rs[ii], Zs[jj]) - tp.Rforce(Rs[ii] + dr, Zs[jj])
                        ) / dr
                        tR2deriv = potential.evaluateplanarR2derivs(
                            tp, Rs[ii], phi=Zs[jj]
                        )
                    else:
                        mRforcederivR = (
                            tp.Rforce(Rs[ii], Zs[jj], phi=1.0)
                            - tp.Rforce(Rs[ii] + dr, Zs[jj], phi=1.0)
                        ) / dr
                        tR2deriv = potential.evaluateR2derivs(
                            tp, Rs[ii], Zs[jj], phi=1.0
                        )
                    if tR2deriv**2.0 < 10.0**ttol:
                        assert mRforcederivR**2.0 < 10.0**ttol, (
                            f"Calculation of the second Radial derivative of the potential as the Radial derivative of the {p} Radial force fails at (R,Z) = ({Rs[ii]:.3f},{Zs[jj]:.3f}); diff = {numpy.fabs(tR2deriv - mRforcederivR):e}, rel. diff = {numpy.fabs((tR2deriv - mRforcederivR) / tR2deriv):e}"
                        )
                    else:
                        assert (
                            tR2deriv - mRforcederivR
                        ) ** 2.0 / tR2deriv**2.0 < 10.0**ttol, (
                            f"Calculation of the second Radial derivative of the potential as the Radial derivative of the {p} Radial force fails at (R,Z) = ({Rs[ii]:.3f},{Zs[jj]:.3f}); diff = {numpy.fabs(tR2deriv - mRforcederivR):e}, rel. diff = {numpy.fabs((tR2deriv - mRforcederivR) / tR2deriv):e}"
                        )
        # 2nd azimuthal
        if not isinstance(tp, potential.linearPotential) and hasattr(tp, "_phi2deriv"):
            for ii in range(len(Rs)):
                for jj in range(len(phis)):
                    dphi = 10.0**-8.0
                    newphi = phis[jj] + dphi
                    dphi = newphi - phis[jj]  # Representable number
                    if isinstance(tp, potential.planarPotential):
                        mphitorquederivphi = (
                            tp.phitorque(Rs[ii], phi=phis[jj])
                            - tp.phitorque(Rs[ii], phi=phis[jj] + dphi)
                        ) / dphi
                        tphi2deriv = tp.phi2deriv(Rs[ii], phi=phis[jj])
                    else:
                        mphitorquederivphi = (
                            tp.phitorque(Rs[ii], 0.05, phi=phis[jj])
                            - tp.phitorque(Rs[ii], 0.05, phi=phis[jj] + dphi)
                        ) / dphi
                        tphi2deriv = potential.evaluatephi2derivs(
                            tp, Rs[ii], 0.05, phi=phis[jj]
                        )
                    try:
                        if tphi2deriv**2.0 < 10.0**ttol:
                            assert mphitorquederivphi**2.0 < 10.0**ttol
                        else:
                            assert (
                                tphi2deriv - mphitorquederivphi
                            ) ** 2.0 / tphi2deriv**2.0 < 10.0**ttol
                    except AssertionError:
                        if isinstance(tp, potential.planarPotential):
                            raise AssertionError(
                                f"Calculation of the second azimuthal derivative of the potential as the azimuthal derivative of the {p} azimuthal torque fails at (R,phi) = ({Rs[ii]:.3f},{phis[jj]:.3f}); diff = {numpy.fabs(tphi2deriv - mphitorquederivphi):e}, rel. diff = {numpy.fabs((tphi2deriv - mphitorquederivphi) / tphi2deriv):e}"
                            )
                        else:
                            raise AssertionError(
                                f"Calculation of the second azimuthal derivative of the potential as the azimuthal derivative of the {p} azimuthal torque fails at (R,Z,phi) = ({Rs[ii]:.3f},0.05,{phis[jj]:.3f}); diff = {numpy.fabs(tphi2deriv - mphitorquederivphi):e}, rel. diff = {numpy.fabs((tphi2deriv - mphitorquederivphi) / tphi2deriv):e}"
                            )
        # mixed radial azimuthal: Isn't this the same as what's below??
        if not isinstance(tp, potential.linearPotential) and hasattr(tp, "_Rphideriv"):
            for ii in range(len(Rs)):
                for jj in range(len(phis)):
                    dphi = 10.0**-8.0
                    newphi = phis[jj] + dphi
                    dphi = newphi - phis[jj]  # Representable number
                    if isinstance(tp, potential.planarPotential):
                        mRforcederivphi = (
                            tp.Rforce(Rs[ii], phi=phis[jj])
                            - tp.Rforce(Rs[ii], phi=phis[jj] + dphi)
                        ) / dphi
                        tRphideriv = tp.Rphideriv(Rs[ii], phi=phis[jj])
                    else:
                        mRforcederivphi = (
                            tp.Rforce(Rs[ii], 0.05, phi=phis[jj])
                            - tp.Rforce(Rs[ii], 0.05, phi=phis[jj] + dphi)
                        ) / dphi
                        tRphideriv = potential.evaluateRphiderivs(
                            tp, Rs[ii], 0.05, phi=phis[jj]
                        )
                    try:
                        if tRphideriv**2.0 < 10.0**ttol:
                            assert mRforcederivphi**2.0 < 10.0**ttol
                        else:
                            assert (
                                tRphideriv - mRforcederivphi
                            ) ** 2.0 / tRphideriv**2.0 < 10.0**ttol
                    except AssertionError:
                        if isinstance(tp, potential.planarPotential):
                            raise AssertionError(
                                f"Calculation of the mixed radial, azimuthal derivative of the potential as the azimuthal derivative of the {p} Radial force fails at (R,phi) = ({Rs[ii]:.3f},{phis[jj]:.3f}); diff = {numpy.fabs(tRphideriv - mRforcederivphi):e}, rel. diff = {numpy.fabs((tRphideriv - mRforcederivphi) / tRphideriv):e}"
                            )
                        else:
                            raise AssertionError(
                                f"Calculation of the mixed radial, azimuthal derivative of the potential as the azimuthal derivative of the {p} azimuthal torque fails at (R,Z,phi) = ({Rs[ii]:.3f},0.05,{phis[jj]:.3f}); diff = {numpy.fabs(tRphideriv - mRforcederivphi):e}, rel. diff = {numpy.fabs((tRphideriv - mRforcederivphi) / tRphideriv):e}"
                            )
        # 2nd vertical
        if (
            not isinstance(tp, potential.planarPotential)
            and not isinstance(tp, potential.linearPotential)
            and hasattr(tp, "_z2deriv")
        ):
            for ii in range(len(Rs)):
                for jj in range(len(Zs)):
                    if p == "RazorThinExponentialDiskPotential":
                        continue  # Not implemented, or badly defined
                    if p == "TwoPowerSphericalPotential":
                        continue  # Not implemented, or badly defined
                    if p == "specialTwoPowerSphericalPotential":
                        continue  # Not implemented, or badly defined
                    if p == "DehnenTwoPowerSphericalPotential":
                        continue  # Not implemented, or badly defined
                    if p == "DehnenCoreTwoPowerSphericalPotential":
                        continue  # Not implemented, or badly defined
                    if p == "HernquistTwoPowerSphericalPotential":
                        continue  # Not implemented, or badly defined
                    if p == "JaffeTwoPowerSphericalPotential":
                        continue  # Not implemented, or badly defined
                    if p == "NFWTwoPowerSphericalPotential":
                        continue  # Not implemented, or badly defined
                    if p == "CoreNFWTwoPowerSphericalPotential":
                        continue  # Not implemented, or badly defined
                    # Excluding razor-thin disks at z = 0: Fz jumps from
                    # +2 pi Sigma to -2 pi Sigma across the plane, so d Fz/dz is
                    # a delta function there and this difference quotient has
                    # nothing finite to converge to.
                    if (
                        p
                        in (
                            "KuzminDiskPotential",
                            "AnyAxisymmetricRazorThinDiskPotential",
                        )
                        and Zs[jj] == 0
                    ):
                        continue
                    dz = 10.0**-8.0
                    newz = Zs[jj] + dz
                    dz = newz - Zs[jj]  # Representable number
                    mzforcederivz = (
                        tp.zforce(Rs[ii], Zs[jj], phi=1.0)
                        - tp.zforce(Rs[ii], Zs[jj] + dz, phi=1.0)
                    ) / dz
                    tz2deriv = potential.evaluatez2derivs(tp, Rs[ii], Zs[jj], phi=1.0)
                    if tz2deriv**2.0 < 10.0**ttol:
                        assert mzforcederivz**2.0 < 10.0**ttol, (
                            f"Calculation of the second vertical derivative of the potential as the vertical derivative of the {p} vertical force fails at (R,Z) = ({Rs[ii]:.3f},{Zs[jj]:.3f}); diff = {numpy.fabs(tz2deriv - mzforcederivz):e}, rel. diff = {numpy.fabs((tz2deriv - mzforcederivz) / tz2deriv):e}"
                        )
                    else:
                        assert (
                            tz2deriv - mzforcederivz
                        ) ** 2.0 / tz2deriv**2.0 < 10.0**ttol, (
                            f"Calculation of the second vertical derivative of the potential as the vertical derivative of the {p} vertical force fails at (R,Z) = ({Rs[ii]:.3f},{Zs[jj]:.3f}); diff = {numpy.fabs(tz2deriv - mzforcederivz):e}, rel. diff = {numpy.fabs((tz2deriv - mzforcederivz) / tz2deriv):e}"
                        )
        # mixed radial vertical
        if (
            not isinstance(tp, potential.planarPotential)
            and not isinstance(tp, potential.linearPotential)
            and hasattr(tp, "_Rzderiv")
        ):
            for ii in range(len(Rs)):
                for jj in range(len(Zs)):
                    # Excluding razor-thin disks at z = 0: FR has a |z| kink
                    # across the plane, so d FR/dz jumps by +-2 pi Sigma'(R)
                    # while Rzderiv is 0 there by symmetry -- the difference
                    # quotient has nothing finite to converge to.
                    if (
                        p
                        in (
                            "KuzminDiskPotential",
                            "AnyAxisymmetricRazorThinDiskPotential",
                        )
                        and Zs[jj] == 0
                    ):
                        continue
                    #                    if p == 'RazorThinExponentialDiskPotential': continue #Not implemented, or badly defined
                    dz = 10.0**-8.0
                    newz = Zs[jj] + dz
                    dz = newz - Zs[jj]  # Representable number
                    mRforcederivz = (
                        tp.Rforce(Rs[ii], Zs[jj], phi=1.0)
                        - tp.Rforce(Rs[ii], Zs[jj] + dz, phi=1.0)
                    ) / dz
                    tRzderiv = potential.evaluateRzderivs(tp, Rs[ii], Zs[jj], phi=1.0)
                    if tRzderiv**2.0 < 10.0**ttol:
                        assert mRforcederivz**2.0 < 10.0**ttol, (
                            f"Calculation of the mixed radial vertical derivative of the potential as the vertical derivative of the {p} radial force fails at (R,Z) = ({Rs[ii]:.3f},{Zs[jj]:.3f}); diff = {numpy.fabs(tRzderiv - mRforcederivz):e}, rel. diff = {numpy.fabs((tRzderiv - mRforcederivz) / tRzderiv):e}"
                        )
                    else:
                        assert (
                            tRzderiv - mRforcederivz
                        ) ** 2.0 / tRzderiv**2.0 < 10.0**ttol, (
                            f"Calculation of the mixed radial vertical derivative of the potential as the vertical derivative of the {p} radial force fails at (R,Z) = ({Rs[ii]:.3f},{Zs[jj]:.3f}); diff = {numpy.fabs(tRzderiv - mRforcederivz):e}, rel. diff = {numpy.fabs((tRzderiv - mRforcederivz) / tRzderiv):e}"
                        )
        # mixed radial, azimuthal
        if not isinstance(tp, potential.linearPotential) and hasattr(tp, "_Rphideriv"):
            for ii in range(len(Rs)):
                for jj in range(len(phis)):
                    #                    if p == 'RazorThinExponentialDiskPotential': continue #Not implemented, or badly defined
                    dphi = 10.0**-8.0
                    newphi = phis[jj] + dphi
                    dphi = newphi - phis[jj]  # Representable number
                    if isinstance(tp, potential.planarPotential):
                        mRforcederivphi = (
                            tp.Rforce(Rs[ii], phi=phis[jj])
                            - tp.Rforce(Rs[ii], phi=phis[jj] + dphi)
                        ) / dphi
                        tRphideriv = potential.evaluateplanarPotentials(
                            tp, Rs[ii], phi=phis[jj], dR=1, dphi=1
                        )
                    else:
                        mRforcederivphi = (
                            tp.Rforce(Rs[ii], 0.1, phi=phis[jj])
                            - tp.Rforce(Rs[ii], 0.1, phi=phis[jj] + dphi)
                        ) / dphi
                        tRphideriv = potential.evaluatePotentials(
                            tp, Rs[ii], 0.1, phi=phis[jj], dR=1, dphi=1
                        )
                    if tRphideriv**2.0 < 10.0**ttol:
                        assert mRforcederivphi**2.0 < 10.0**ttol, (
                            f"Calculation of the mixed radial azimuthal derivative of the potential as the azimuthal derivative of the {p} radial force fails at (R,phi) = ({Rs[ii]:.3f},{phis[jj]:.3f}); diff = {numpy.fabs(tRphideriv - mRforcederivphi):e}, rel. diff = {numpy.fabs((tRphideriv - mRforcederivphi) / tRphideriv):e}"
                        )
                    else:
                        assert (
                            tRphideriv - mRforcederivphi
                        ) ** 2.0 / tRphideriv**2.0 < 10.0**ttol, (
                            f"Calculation of the mixed radial azimuthal derivative of the potential as the azimuthal derivative of the {p} radial force fails at (R,phi) = ({Rs[ii]:.3f},{phis[jj]:.3f}); diff = {numpy.fabs(tRphideriv - mRforcederivphi):e}, rel. diff = {numpy.fabs((tRphideriv - mRforcederivphi) / tRphideriv):e}"
                        )
        # mixed azimuthal, vertical
        if (
            not isinstance(tp, potential.planarPotential)
            and not isinstance(tp, potential.linearPotential)
            and hasattr(tp, "_phizderiv")
        ):
            for ii in range(len(Rs)):
                for jj in range(len(phis)):
                    #                    if p == 'RazorThinExponentialDiskPotential': continue #Not implemented, or badly defined
                    dphi = 10.0**-8.0
                    newphi = phis[jj] + dphi
                    dphi = newphi - phis[jj]  # Representable number
                    mzforcederivphi = (
                        tp.zforce(Rs[ii], 0.1, phi=phis[jj])
                        - tp.zforce(Rs[ii], 0.1, phi=phis[jj] + dphi)
                    ) / dphi
                    tphizderiv = potential.evaluatephizderivs(
                        tp, Rs[ii], 0.1, phi=phis[jj]
                    )
                    if tphizderiv**2.0 < 10.0**ttol:
                        assert mzforcederivphi**2.0 < 10.0**ttol, (
                            f"Calculation of the mixed azimuthal vertical derivative of the potential as the azimuthal derivative of the {p} vertical force fails at (R,phi) = ({Rs[ii]:.3f},{phis[jj]:.3f}); diff = {numpy.fabs(tphizderiv - mzforcederivphi):e}, rel. diff = {numpy.fabs((tphizderiv - mzforcederivphi) / tphizderiv):e}"
                        )
                    else:
                        assert (
                            tphizderiv - mzforcederivphi
                        ) ** 2.0 / tphizderiv**2.0 < 10.0**ttol, (
                            f"Calculation of the mixed azimuthal vertical derivative of the potential as the azimuthal derivative of the {p} vertical force fails at (R,phi) = ({Rs[ii]:.3f},{phis[jj]:.3f}); diff = {numpy.fabs(tphizderiv - mzforcederivphi):e}, rel. diff = {numpy.fabs((tphizderiv - mzforcederivphi) / tphizderiv):e}"
                        )


# Test whether the Poisson equation is satisfied if _dens and the relevant second derivatives are implemented
@pytest.mark.parametrize("potname", _POISSON_POTS)
def test_poisson_potential(potname):
    p = potname
    Rs = numpy.array([0.5, 1.0, 2.0])
    Zs = numpy.array([0.0, 0.125, -0.125, 0.25, -0.25])
    phis = numpy.array(
        [0.0, 0.5, -0.5, 1.0, -1.0, numpy.pi, 0.5 + numpy.pi, 1.0 + numpy.pi]
    )
    # tolerances in log10
    tol = {}
    tol["default"] = -8.0
    tol["DoubleExponentialDiskPotential"] = -3.0  # these are more difficult
    tol["SpiralArmsPotential"] = -3  # these are more difficult
    tol["rotatingSpiralArmsPotential"] = -3
    tol["specialSpiralArmsPotential"] = -4
    tol["SolidBodyRotationSpiralArmsPotential"] = -2.9  # these are more difficult
    tol["nestedListPotential"] = -3  # these are more difficult
    tol["nonaxiDiskMultipoleExpansionPotential"] = -6.0
    # tol['RazorThinExponentialDiskPotential']= -6.
    if True:
        # if not 'NFW' in p: continue #For testing the test
        # if 'Isochrone' in p: continue #For testing the test
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        if hasattr(tp, "normalize"):
            tp.normalize(1.0)
        # Set tolerance
        if p in list(tol.keys()):
            ttol = tol[p]
        else:
            ttol = tol["default"]
        # 2nd radial
        if (
            not hasattr(tp, "_dens")
            or not hasattr(tp, "_R2deriv")
            or not hasattr(tp, "_Rforce")
            or not hasattr(tp, "phi2deriv")
            or not hasattr(tp, "_z2deriv")
        ):
            pytest.skip("Poisson test needs _dens + R2/phi2/z2 derivs")
        for ii in range(len(Rs)):
            for jj in range(len(Zs)):
                for kk in range(len(phis)):
                    tpoissondens = tp.dens(
                        Rs[ii], Zs[jj], phi=phis[kk], forcepoisson=True
                    )
                    tdens = potential.evaluateDensities(
                        tp, Rs[ii], Zs[jj], phi=phis[kk], forcepoisson=False
                    )
                    if tdens**2.0 < 10.0**ttol:
                        assert tpoissondens**2.0 < 10.0**ttol, (
                            f"Poisson equation relation between the derivatives of the potential and the implemented density is not satisfied for the {p} potential at (R,Z,phi) = ({Rs[ii]:.3f},{Zs[jj]:.3f},{phis[kk]:.3f}); diff = {numpy.fabs(tdens - tpoissondens):e}, rel. diff = {numpy.fabs((tdens - tpoissondens) / tdens):e}"
                        )
                    else:
                        assert (
                            tpoissondens - tdens
                        ) ** 2.0 / tdens**2.0 < 10.0**ttol, (
                            f"Poisson equation relation between the derivatives of the potential and the implemented density is not satisfied for the {p} potential at (R,Z,phi) = ({Rs[ii]:.3f},{Zs[jj]:.3f},{phis[kk]:.3f}); diff = {numpy.fabs(tdens - tpoissondens):e}, rel. diff = {numpy.fabs((tdens - tpoissondens) / tdens):e}"
                        )
    return None


def _explicit_surfdens(pot, R, z):
    return as_numpy(pot.surfdens(R, z, use_physical=False))


def _surfdens_direct(pot, R, z, edges):
    # 2 int_0^z dz' rho(R,z') by Gauss-Legendre quadrature between the edges,
    # and for an infinite z the remainder, with z' = edges[-1] / s
    x, w = numpy.polynomial.legendre.leggauss(40)
    x, w = 0.5 * x + 0.5, 0.5 * w
    ends = numpy.concatenate(([0.0], edges[edges < z], [min(z, edges[-1])]))
    widths = numpy.diff(ends)[:, None]
    zs, ws = (ends[:-1, None] + widths * x).ravel(), (widths * w).ravel()
    if numpy.isinf(z):
        zs = numpy.append(zs, edges[-1] / x)
        ws = numpy.append(ws, edges[-1] * w / x**2.0)
    dens = as_numpy(pot.dens(R * numpy.ones_like(zs), zs, use_physical=False))
    return 2.0 * numpy.sum(ws * dens)


# Test that the explicit surface densities of spherical potentials give the
# projection along the entire line of sight for an infinite height (they
# returned nan)
def test_surfdens_infinite_height():
    a = 1.3
    pots = [
        potential.HernquistPotential(amp=2.0, a=a),
        potential.JaffePotential(amp=2.0, a=a),
        potential.NFWPotential(amp=2.0, a=a),
        potential.PlummerPotential(amp=2.0, b=a),
        potential.IsochronePotential(amp=2.0, b=a),
        potential.BurkertPotential(amp=2.0, a=a),
        potential.PowerSphericalPotential(amp=2.0, alpha=2.2),
        potential.PowerSphericalPotential(amp=2.0, alpha=1.4),
    ]
    # Compare with a large finite height, plus the remainder beyond it for
    # the power laws, whose density falls off slowly (int_Z^inf dz z^-alpha
    # to relative order (R/Z)^2). R = a is a separate branch for some
    Z = 1e6
    for p in pots:
        for R in [0.01, 0.3, a, 2.0, 40.0]:
            ref = _explicit_surfdens(p, R, Z)
            if isinstance(p, potential.PowerSphericalPotential):
                dens = as_numpy(p.dens(Z, 0.0, use_physical=False))
                ref = ref + 2.0 * dens * Z / (p.alpha - 1.0)
            got = _explicit_surfdens(p, R, numpy.inf)
            assert numpy.fabs(got / ref - 1.0) < 1e-8, (
                f"surfdens(R={R}, inf) of {type(p).__name__} = {got:e} differs from that at a large height plus the remainder {ref:e}"
            )
    # A power law with alpha <= 1 has an infinite projection, and a point
    # mass none away from the center
    for alpha in [1.0, 0.4]:
        p = potential.PowerSphericalPotential(amp=2.0, alpha=alpha)
        assert _explicit_surfdens(p, 0.7, numpy.inf) == numpy.inf
    assert potential.KeplerPotential(amp=2.0).surfdens(0.7, numpy.inf) == 0.0
    # A negative infinite height: the explicit surface densities are odd in z
    for p in pots:
        assert _explicit_surfdens(p, 0.3, -numpy.inf) == -_explicit_surfdens(
            p, 0.3, numpy.inf
        )
        # (odd up to rounding at a finite height)
        assert (
            numpy.fabs(
                _explicit_surfdens(p, 0.3, -2.0) / _explicit_surfdens(p, 0.3, 2.0) + 1.0
            )
            < 1e-14
        )

    # Arrays of heights: each height separately (to 1e-14: vectorized
    # functions can differ from the scalar ones in the last bit), and a
    # scalar for a scalar
    def same(got, each):
        return numpy.all(
            numpy.fabs(got - each) <= 1e-14 * numpy.fabs(each)
        ) and numpy.array_equal(numpy.isinf(got), numpy.isinf(each))

    pots.append(potential.KeplerPotential(amp=2.0))
    for p in pots:
        for R in [0.3, a]:
            assert numpy.ndim(_explicit_surfdens(p, R, numpy.inf)) == 0
            finite = numpy.array([0.5, -2.0, 7.0])
            mixed = numpy.array([0.5, numpy.inf, -2.0, -numpy.inf, 7.0])
            each = numpy.array([_explicit_surfdens(p, R, z) for z in mixed])
            assert numpy.all(numpy.isfinite(each))
            assert same(_explicit_surfdens(p, R, mixed), each), (
                f"surfdens of {type(p).__name__} for an array of heights with infinite ones is not that of each height"
            )
            assert same(_explicit_surfdens(p, R, finite), each[::2]), (
                f"surfdens of {type(p).__name__} for an array of finite heights is not that of each height"
            )
    # Arrays of radii and heights, for the potentials that accept them
    Rs = numpy.array([0.3, a, 2.0, 0.7])
    for p in pots:
        if isinstance(
            p,
            (
                potential.HernquistPotential,
                potential.JaffePotential,
                potential.NFWPotential,
                potential.BurkertPotential,
            ),
        ):
            continue
        for zs in [
            numpy.array([0.5, 2.0, 7.0, 1.0]),
            numpy.array([0.5, numpy.inf, -numpy.inf, 1.0]),
            numpy.inf,
        ]:
            each = numpy.array(
                [_explicit_surfdens(p, R, z) for R, z in zip(Rs, zs * numpy.ones(4))]
            )
            assert same(_explicit_surfdens(p, Rs, zs), each), (
                f"surfdens of {type(p).__name__} for arrays of radii and heights is not that of each pair"
            )
    # Also through the function for combined potentials
    assert (
        numpy.fabs(
            potential.evaluateSurfaceDensities(
                pots[0] + pots[3], 0.3, numpy.inf, use_physical=False
            )
            / (
                pots[0].surfdens(0.3, Z, use_physical=False)
                + pots[3].surfdens(0.3, Z, use_physical=False)
            )
            - 1.0
        )
        < 1e-8
    )
    return None


# Test that the explicit surface densities of the Hernquist, Jaffe, and NFW
# profiles are accurate where the expressions used before canceled: close to
# R = a, close to the sphere r = a, at small R, and for |z| << R
def test_surfdens_hernquist_jaffe_nfw_no_cancellation():
    a = 1.3
    pots = [
        potential.HernquistPotential(amp=2.0, a=a),
        potential.JaffePotential(amp=2.0, a=a),
        potential.NFWPotential(amp=2.0, a=a),
    ]

    def direct(p, R, z):
        # in pieces that resolve R and a
        edges = numpy.geomspace(1e-3 * min(R, a), 1e6 * max(R, a), 55)
        return _surfdens_direct(p, R, z, edges)

    for p in pots:
        name = type(p).__name__
        # Close to and at R = a, on both sides
        for delta in [0.0, 1e-13, -1e-13, 1e-9, -1e-9, 1e-6, -1e-6, 1e-3, -1e-3]:
            for z in [0.1, 1.0, 30.0, numpy.inf]:
                R = a * (1.0 + delta)
                assert (
                    numpy.fabs(_explicit_surfdens(p, R, z) / direct(p, R, z) - 1.0)
                    < 1e-11
                ), (
                    f"surfdens of {name} close to R = a (R/a-1 = {delta}, z = {z}) differs from the integral of the density"
                )
        # Close to the sphere r = a
        for Rfrac in [0.1, 0.5, 0.9]:
            for delta in [0.0, 1e-12, -1e-12, 1e-8, -1e-8, 1e-4, -1e-4]:
                R = Rfrac * a
                z = numpy.sqrt(a**2.0 - R**2.0) * (1.0 + delta)
                assert (
                    numpy.fabs(_explicit_surfdens(p, R, z) / direct(p, R, z) - 1.0)
                    < 1e-11
                ), (
                    f"surfdens of {name} close to r = a (R = {R}, z = {z}) differs from the integral of the density"
                )
        # Small and large R, across the switch between the closed form and
        # the quadrature (R < a and z large enough)
        for R in [1e-10, 1e-6, 1e-3, 0.05, 0.3, 0.74, 0.76, 5.0, 300.0, 1e6]:
            for z in [1e-4 * R, R, 0.1, 1.0, 30.0, numpy.inf]:
                assert (
                    numpy.fabs(_explicit_surfdens(p, R, z) / direct(p, R, z) - 1.0)
                    < 1e-11
                ), (
                    f"surfdens of {name} at R = {R}, z = {z} differs from the integral of the density"
                )
        # Heights far below R: 2 z rho(R,0), over many decades of R
        for R in [1e-20, 1e-8, 0.1, a, 7.0, 1e10]:
            z = 1e-12 * R
            assert (
                numpy.fabs(
                    _explicit_surfdens(p, R, z)
                    / (2.0 * z * p.dens(R, 0.0, use_physical=False))
                    - 1.0
                )
                < 1e-13
            ), f"surfdens of {name} at |z| << R = {R} is not 2 z rho(R,0)"
        # Far out: the projection of the outer power law, int dz r^-4 =
        # pi / (2 R^3) (Hernquist, Jaffe) and int dz r^-3 = 2 / R^2 (NFW)
        for R in [1e8, 1e30, 1e80]:
            if isinstance(p, potential.NFWPotential):
                far = 2.0 / 4.0 / numpy.pi * 2.0 / R**2.0
            else:
                far = 2.0 * a / 4.0 / numpy.pi * numpy.pi / 2.0 / R**3.0
            assert (
                numpy.fabs(_explicit_surfdens(p, R, numpy.inf) / far - 1.0)
                < 10.0 * a / R + 1e-14
            ), f"surfdens of {name} at R = {R} is not that of its outer power law"
        # Odd in z, zero at z = 0 (also at R = a, which raised an error),
        # infinite on the axis
        assert _explicit_surfdens(p, a, 0.0) == 0.0
        assert _explicit_surfdens(p, 0.4, 0.0) == 0.0
        assert _explicit_surfdens(p, 0.4, -2.0) == -_explicit_surfdens(p, 0.4, 2.0)
        assert _explicit_surfdens(p, 0.0, 2.0) == numpy.inf
        assert _explicit_surfdens(p, 0.0, -numpy.inf) == -numpy.inf
        assert _explicit_surfdens(p, 0.0, 0.0) == 0.0
        # No warnings, also at z = 0, on the axis, and for arrays in which
        # both ways of evaluating are used
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for R in [0.4, a, 3.0, 0.0]:
                assert _explicit_surfdens(p, R, 0.0) == 0.0
                assert numpy.all(
                    numpy.isfinite(
                        _explicit_surfdens(
                            p, R + 0.1, numpy.array([0.0, -2.0, 1e-9, numpy.inf])
                        )
                    )
                )
            _explicit_surfdens(p, numpy.array([0.0, 0.4, 2.0]), 0.0)
            _explicit_surfdens(p, 0.0, numpy.array([0.0, 1.0, -numpy.inf]))
        # Arrays of R and z (R = a among them), and a scalar for scalars
        assert numpy.ndim(_explicit_surfdens(p, 0.4, 2.0)) == 0
        Rs = numpy.array([1e-6, 0.4, a, a * (1.0 + 1e-10), 3.0, 0.2])
        zs = numpy.array([2.0, numpy.inf, 0.3, -1.0, -numpy.inf, 1e-7])
        each = numpy.array([_explicit_surfdens(p, R, z) for R, z in zip(Rs, zs)])
        got = _explicit_surfdens(p, Rs, zs)
        assert numpy.all(numpy.fabs(got - each) <= 1e-14 * numpy.fabs(each)), (
            f"surfdens of {name} for arrays of radii and heights is not that of each pair"
        )
        got = _explicit_surfdens(p, Rs[:, None], zs[:3])
        assert got.shape == (6, 3)
        assert numpy.fabs(got[2, 1] / _explicit_surfdens(p, a, numpy.inf) - 1.0) < 1e-14
    return None


# Test that the explicit surface density of the isochrone potential is
# accurate at R << b, where the closed form used before (with a factor R^-3)
# canceled, and everywhere else
def test_surfdens_burkert_no_cancellation():
    # Next to and at R = a, next to and on the axis, and at infinite heights
    # the surface density of the Burkert profile is the integral of the
    # density (here with 40 digits), one position at a time and as arrays
    pot = potential.BurkertPotential(amp=1.0, a=1.3)
    table = [
        (0.0, 0.7, 1.036653944402736),
        (0.0, numpy.inf, 2.0420352248333657),
        (1e-07, 3.0, 1.866603905432381),
        (0.001, 50.0, 2.0411653890325836),
        (0.4, -2.0, -1.4610204109210094),
        (1.3, 0.7, 0.32722435305728079),
        (1.3000000013000002, 0.7, 0.32722435259013711),
        (1.2999987, 5.0, 0.88446108712230266),
        (1.3, numpy.inf, 0.95412976708376873),
        (1.3000001300000001, -numpy.inf, -0.95412967604395185),
        (1.3, 0.001, 0.00049999992603552048),
        (8.0, 0.3, 0.0021563208902754708),
    ]
    R, z, ref = numpy.array(table).T
    out = as_numpy(pot.surfdens(R, z, use_physical=False))
    assert numpy.all(numpy.fabs(out / ref - 1.0) < 1e-13)
    for Ri, zi, ri in table:
        out = as_numpy(pot.surfdens(Ri, zi, use_physical=False))
        assert numpy.fabs(out / ri - 1.0) < 1e-13
    assert as_numpy(pot.surfdens(1.3, 0.0, use_physical=False)) == 0.0
    return None


def test_surfdens_isochrone_no_cancellation():
    b = 1.3
    p = potential.IsochronePotential(amp=2.0, b=b)

    def direct(R, z):
        # in pieces that resolve b
        return _surfdens_direct(p, R, z, numpy.geomspace(1e-3 * b, 1e6 * b, 37))

    for R in [0.0, 1e-20, 1e-10, 1e-6, 1e-4, 1e-2, 0.3, b, 5.0, 300.0, 1e6]:
        for z in [1e-5, 0.1, 1.0, 30.0, numpy.inf]:
            assert (
                numpy.fabs(_explicit_surfdens(p, R, z) / direct(R, z) - 1.0) < 1e-11
            ), (
                f"surfdens of IsochronePotential at R = {R}, z = {z} differs from the integral of the density"
            )
    # Heights far below b: 2 z rho(R,0)
    for R in [0.0, 1e-20, 1e-8, 0.1, b, 7.0, 1e10]:
        z = 1e-12 * max(R, b)
        assert (
            numpy.fabs(
                _explicit_surfdens(p, R, z)
                / (2.0 * z * p.dens(R, 0.0, use_physical=False))
                - 1.0
            )
            < 1e-13
        ), f"surfdens of IsochronePotential at |z| << b, R = {R} is not 2 z rho(R,0)"
    # Far out: rho -> amp b / (2 pi r^4), so Sigma -> amp b / (4 R^3)
    for R in [1e8, 1e30, 1e80]:
        assert (
            numpy.fabs(
                _explicit_surfdens(p, R, numpy.inf) / (2.0 * b / 4.0 / R**3.0) - 1.0
            )
            < 10.0 * b / R + 1e-14
        )
    # The density itself far out, where its expression canceled before:
    # rho = amp b (2 s + b) / [4 pi (b + s)^2 s^3] -> amp b / (2 pi r^4)
    for r in [1e6, 1e9, 1e12, 1e30]:
        for R, z in [(r, 0.0), (0.0, r), (0.6 * r, 0.8 * r)]:
            assert (
                numpy.fabs(
                    p.dens(R, z, use_physical=False)
                    / (2.0 * b / 2.0 / numpy.pi / r**4.0)
                    - 1.0
                )
                < 3.0 * b / r + 1e-14
            ), (
                f"Density of IsochronePotential at r = {r} is not that of its outer power law"
            )
    assert p.dens(numpy.inf, 0.0, use_physical=False) == 0.0
    # No warnings, also at z = 0 and R = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _explicit_surfdens(p, 0.0, 0.0) == 0.0
        _explicit_surfdens(p, numpy.array([0.0, 0.4, 2.0]), 0.0)
        _explicit_surfdens(p, 0.0, numpy.array([0.0, 1.0, -numpy.inf]))
    # Odd in z, zero at z = 0, arrays of R and z, and a scalar for scalars
    assert _explicit_surfdens(p, 0.4, 0.0) == 0.0
    assert _explicit_surfdens(p, 0.4, -2.0) == -_explicit_surfdens(p, 0.4, 2.0)
    assert numpy.ndim(_explicit_surfdens(p, 0.4, 2.0)) == 0
    Rs = numpy.array([0.0, 1e-9, 0.4, b, 3.0])
    zs = numpy.array([2.0, numpy.inf, 0.3, -1.0, -numpy.inf])
    each = numpy.array([_explicit_surfdens(p, R, z) for R, z in zip(Rs, zs)])
    got = _explicit_surfdens(p, Rs, zs)
    assert numpy.all(numpy.fabs(got - each) <= 1e-14 * numpy.fabs(each))
    assert _explicit_surfdens(p, Rs[:, None], zs[:3]).shape == (5, 3)
    return None


# Test that the generic vertical surfdens quadrature stays accurate when the
# integral itself is tiny. scipy.integrate.quad's default epsabs=1.49e-8 is an
# ABSOLUTE criterion, so an integral of order 1e-8 or below is satisfied by the
# first crude estimate and quad returns immediately, reporting success -- the
# surface density was then ~1e-5 wrong with no warning. Fixed by epsabs=0.
def test_surfdens_small_integral_is_not_truncated():
    from scipy import integrate

    # PowerSphericalPotentialwCutoff has rc = 1.9/8, so its density is already
    # ~1e-31 at r=2: the vertical integral at R=1 is ~2.5e-10, well under the
    # default absolute tolerance, which is exactly the regime that broke.
    p = potential.MWPotential2014[0]
    for R, Z in ((1.0, 2.0), (1.0, 5.0), (1.0, 8.0)):
        # Reference: the same quadrature driven to its relative limit. Verified
        # against mpmath at 30 dps to 1.2e-15 when this test was written.
        ref = (
            p._amp
            * integrate.quad(
                lambda x: p._dens(R, x, phi=0.0, t=0.0),
                -Z,
                Z,
                epsabs=0.0,
                epsrel=1e-13,
                limit=2000,
            )[0]
        )
        got = p.surfdens(R, Z, use_physical=False)
        assert numpy.fabs(got / ref - 1.0) < 1e-12, (
            f"surfdens(R={R}, z={Z}) = {got:e} differs from the converged "
            f"quadrature {ref:e} by {numpy.fabs(got / ref - 1.0):e} relative; "
            "the vertical integral is being truncated by an absolute tolerance"
        )
    return None


# Test whether the (integrated) Poisson equation is satisfied if _surfdens and the relevant second derivatives are implemented
@pytest.mark.parametrize("potname", _POISSON_SURFDENS_POTS)
def test_poisson_surfdens_potential(potname):
    p = potname
    Rs = numpy.array([0.5, 1.0, 2.0])
    Zs = numpy.array([0.125, 0.25, 1.0, 10.0])
    phis = numpy.array(
        [0.0, 0.5, -0.5, 1.0, -1.0, numpy.pi, 0.5 + numpy.pi, 1.0 + numpy.pi]
    )
    # tolerances in log10
    tol = {}
    tol["default"] = -8.0
    tol["DoubleExponentialDiskPotential"] = -3.0  # these are more difficult
    tol[
        "SphericalShellPotential"
    ] = -0  # Direct integration fails to deal with delta function!
    # tol['SpiralArmsPotential']= -3 #these are more difficult
    # tol['rotatingSpiralArmsPotential']= -3
    # tol['specialSpiralArmsPotential']= -4
    # tol['SolidBodyRotationSpiralArmsPotential']= -2.9 #these are more difficult
    # tol['nestedListPotential']= -3 #these are more difficult
    # tol['RazorThinExponentialDiskPotential']= -6.
    if True:
        # if not 'NFW' in p: continue #For testing the test
        # if 'Isochrone' in p: continue #For testing the test
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        if hasattr(tp, "normalize"):
            tp.normalize(1.0)
        # Set tolerance
        if p in list(tol.keys()):
            ttol = tol[p]
        else:
            ttol = tol["default"]
        # 2nd radial
        if (
            not hasattr(tp, "_surfdens")
            or not hasattr(tp, "_R2deriv")
            or not hasattr(tp, "_Rforce")
            or not hasattr(tp, "phi2deriv")
            or not hasattr(tp, "_zforce")
            or (
                tclass._surfdens == potential.Potential._surfdens
                and not p == "FlattenedPowerPotential"
            )
        ):  # make sure _surfdens is explicitly implemented
            pytest.skip("no explicit _surfdens / missing derivs")
        for ii in range(len(Rs)):
            for kk in range(len(phis)):
                for jj in range(len(Zs)):
                    tpoissondens = tp.surfdens(
                        Rs[ii], Zs[jj], phi=phis[kk], forcepoisson=True
                    )
                    tdens = potential.evaluateSurfaceDensities(
                        tp, Rs[ii], Zs[jj], phi=phis[kk], forcepoisson=False
                    )
                    if tdens**2.0 < 10.0**ttol:
                        assert tpoissondens**2.0 < 10.0**ttol, (
                            f"Poisson equation relation between the derivatives of the potential and the implemented surface density is not satisfied for the {p} potential at (R,Z,phi) = ({Rs[ii]:.3f},{Zs[jj]:.3f},{phis[kk]:.3f}); diff = {numpy.fabs(tdens - tpoissondens):e}, rel. diff = {numpy.fabs((tdens - tpoissondens) / tdens):e}"
                        )
                    else:
                        assert (
                            tpoissondens - tdens
                        ) ** 2.0 / tdens**2.0 < 10.0**ttol, (
                            f"Poisson equation relation between the derivatives of the potential and the implemented surface density is not satisfied for the {p} potential at (R,Z,phi) = ({Rs[ii]:.3f},{Zs[jj]:.3f},{phis[kk]:.3f}); diff = {numpy.fabs(tdens - tpoissondens):e}, rel. diff = {numpy.fabs((tdens - tpoissondens) / tdens):e}"
                        )
                if p == "mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination":
                    continue  # takes a long time otherwise... skip after all z at one (R,phi)
    return None


# Test whether the _evaluate function is correctly implemented in specifying derivatives
@pytest.mark.parametrize("potname", _EVALANDDERIVS_POTS)
def test_evaluateAndDerivs_potential(potname):
    p = potname
    # tolerances in log10
    tol = {}
    tol["default"] = -12.0
    # tol['DoubleExponentialDiskPotential']= -3. #these are more difficult
    # tol['RazorThinExponentialDiskPotential']= -6.
    if True:
        # if 'Isochrone' in p: continue #For testing the test
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        if hasattr(tp, "normalize"):
            tp.normalize(1.0)
        # Set tolerance
        if p in list(tol.keys()):
            ttol = tol[p]
        else:
            ttol = tol["default"]
        # 1st radial
        if isinstance(tp, potential.linearPotential):
            pytest.skip("linearPotential has no Rforce path here")
        elif isinstance(tp, potential.planarPotential):
            tevaldr = tp(1.2, phi=0.1, dR=1)
            trforce = tp.Rforce(1.2, phi=0.1)
        else:
            tevaldr = tp(1.2, 0.1, phi=0.1, dR=1)
            trforce = tp.Rforce(1.2, 0.1, phi=0.1)
        if not tevaldr is None:
            if tevaldr**2.0 < 10.0**ttol:
                assert trforce**2.0 < 10.0**ttol, (
                    "Calculation of radial derivative through _evaluate and Rforce inconsistent for the %s potential"
                    % p
                )
            else:
                assert (tevaldr + trforce) ** 2.0 / tevaldr**2.0 < 10.0**ttol, (
                    "Calculation of radial derivative through _evaluate and Rforce inconsistent for the %s potential"
                    % p
                )
        # 2nd radial
        hasR2 = True
        from galpy.potential import PotentialError

        if "RazorThin" in p:
            R2z = 0.0
        else:
            R2z = 0.1
        try:
            if isinstance(tp, potential.planarPotential):
                tp.R2deriv(1.2)
            else:
                tp.R2deriv(1.2, R2z)
        except PotentialError:
            hasR2 = False
        if hasR2:
            if isinstance(tp, potential.planarPotential):
                tevaldr2 = tp(1.2, phi=0.1, dR=2)
                tr2deriv = tp.R2deriv(1.2, phi=0.1)
            else:
                tevaldr2 = tp(1.2, R2z, phi=0.1, dR=2)
                tr2deriv = tp.R2deriv(1.2, R2z, phi=0.1)
            if not tevaldr2 is None:
                if tevaldr2**2.0 < 10.0**ttol:
                    assert tr2deriv * 2.0 < 10.0**ttol, (
                        "Calculation of 2nd radial derivative through _evaluate and R2deriv inconsistent for the %s potential"
                        % p
                    )
                else:
                    assert (tevaldr2 - tr2deriv) ** 2.0 / tevaldr2**2.0 < 10.0**ttol, (
                        "Calculation of 2nd radial derivative through _evaluate and R2deriv inconsistent for the %s potential"
                        % p
                    )
        # 1st phi
        if isinstance(tp, potential.planarPotential):
            tevaldphi = tp(1.2, phi=0.1, dphi=1)
            tphitorque = tp.phitorque(1.2, phi=0.1)
        else:
            tevaldphi = tp(1.2, 0.1, phi=0.1, dphi=1)
            tphitorque = tp.phitorque(1.2, 0.1, phi=0.1)
        if not tevaldphi is None:
            if tevaldphi**2.0 < 10.0**ttol:
                assert tphitorque**2.0 < 10.0**ttol, (
                    "Calculation of azimuthal derivative through _evaluate and phitorque inconsistent for the %s potential"
                    % p
                )
            else:
                assert (tevaldphi + tphitorque) ** 2.0 / tevaldphi**2.0 < 10.0**ttol, (
                    "Calculation of azimuthal derivative through _evaluate and phitorque inconsistent for the %s potential"
                    % p
                )
        # 2nd phi
        hasphi2 = True
        try:
            if isinstance(tp, potential.planarPotential):
                tp.phi2deriv(1.2, phi=0.1)
            else:
                tp.phi2deriv(1.2, 0.1, phi=0.1)
        except (PotentialError, AttributeError):
            hasphi2 = False
        if hasphi2 and hasattr(tp, "_phi2deriv"):
            if isinstance(tp, potential.planarPotential):
                tevaldphi2 = tp(1.2, phi=0.1, dphi=2)
                tphi2deriv = tp.phi2deriv(1.2, phi=0.1)
            else:
                tevaldphi2 = tp(1.2, 0.1, phi=0.1, dphi=2)
                tphi2deriv = tp.phi2deriv(1.2, 0.1, phi=0.1)
            if not tevaldphi2 is None:
                if tevaldphi2**2.0 < 10.0**ttol:
                    assert tphi2deriv * 2.0 < 10.0**ttol, (
                        "Calculation of 2nd azimuthal derivative through _evaluate and phi2deriv inconsistent for the %s potential"
                        % p
                    )
                else:
                    assert (
                        tevaldphi2 - tphi2deriv
                    ) ** 2.0 / tevaldphi2**2.0 < 10.0**ttol, (
                        "Calculation of 2nd azimuthal derivative through _evaluate and phi2deriv inconsistent for the %s potential"
                        % p
                    )
        # Test that much higher derivatives are not implemented
        try:
            tp(1.2, 0.1, dR=4, dphi=10)
        except NotImplementedError:
            pass
        else:
            raise AssertionError(
                "Higher-order derivative request in potential __call__ does not raise NotImplementedError for %s"
                % p
            )
        # NOTE: in the original loop a bare `continue` here made the following
        # mixed radial,vertical block unreachable (dead code), so it is dropped.
    return None


# Test that potentials can be multiplied or divided by a number
@pytest.mark.parametrize("potname", _AMPMULTDIV_POTS)
def test_amp_mult_divide(potname):
    p = potname
    R, Z, phi = 0.75, 0.2, 1.76
    num = (
        numpy.random.uniform()
    )  # random amp change (one per potential, as in the loop)
    if True:
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        if hasattr(tp, "normalize"):
            tp.normalize(1.0)
        if isinstance(tp, potential.linearPotential):
            assert numpy.fabs(tp(R) * num - (num * tp)(R)) < 1e-10, (
                "Multiplying a linearPotential with a number does not behave as expected"
            )
            # Other way...
            assert numpy.fabs(tp(R) * num - (tp * num)(R)) < 1e-10, (
                "Multiplying a linearPotential with a number does not behave as expected"
            )
            assert numpy.allclose(tp(R) / num, (tp / num)(R), rtol=1e-10, atol=0), (
                "Dividing a linearPotential with a number does not behave as expected"
            )
        elif isinstance(tp, potential.planarPotential):
            assert numpy.fabs(tp(R, phi=phi) * num - (num * tp)(R, phi=phi)) < 1e-10, (
                "Multiplying a planarPotential with a number does not behave as expected"
            )
            # Other way...
            assert numpy.fabs(tp(R, phi=phi) * num - (tp * num)(R, phi=phi)) < 1e-10, (
                "Multiplying a planarPotential with a number does not behave as expected"
            )
            assert numpy.allclose(
                tp(R, phi=phi) / num, (tp / num)(R, phi=phi), rtol=1e-10, atol=0
            ), "Dividing a planarPotential with a number does not behave as expected"
        else:
            assert (
                numpy.fabs(tp(R, Z, phi=phi) * num - (num * tp)(R, Z, phi=phi)) < 1e-10
            ), "Multiplying a Potential with a number does not behave as expected"
            # Other way...
            assert (
                numpy.fabs(tp(R, Z, phi=phi) * num - (tp * num)(R, Z, phi=phi)) < 1e-10
            ), "Multiplying a Potential with a number does not behave as expected"
            assert numpy.allclose(
                tp(R, Z, phi=phi) / num,
                (tp / num)(R, Z, phi=phi),
                rtol=1e-10,
                atol=0,
            ), "Dividing a Potential with a number does not behave as expected"
    return None


# Test that deep-copying a MultipoleExpansionPotential (as amplitude
# multiplication/division does internally) produces an instance that is correct
# in all ways: it must be a fully independent object whose potential, all forces,
# all second derivatives, and density evaluate identically to the original
# everywhere (and at all times, for the time-dependent case). This is a
# regression test for scipy>=1.18, which stores numpy-module references on its
# PPoly objects (BPoly/CubicSpline) -- the radial-integral interpolants stored by
# this potential -- so that a naive copy.deepcopy raises
# "cannot pickle 'module' object" (see MultipoleExpansionPotential.py).
def test_MultipoleExpansion_deepcopy():
    import copy

    from galpy import potential

    def _assert_same_evaluations(p1, p2, scale=1.0, ts=(0.0,)):
        # Check Phi, every force, every second derivative, and the density match
        # (p2's values equal scale x p1's) across a range of (R, z, phi) and t.
        methods = [
            "__call__",
            "Rforce",
            "zforce",
            "phitorque",
            "R2deriv",
            "z2deriv",
            "Rzderiv",
            "phi2deriv",
            "Rphideriv",
            "dens",
        ]
        for R, z, phi in [
            (0.8, 0.2, 1.1),
            (1.3, -0.4, 4.2),
            (0.5, 0.0, 0.0),
            (2.0, 0.7, 3.0),
        ]:
            for t in ts:
                for m in methods:
                    func1 = p1.__call__ if m == "__call__" else getattr(p1, m)
                    func2 = p2.__call__ if m == "__call__" else getattr(p2, m)
                    v1 = func1(R, z, phi=phi, t=t)
                    v2 = func2(R, z, phi=phi, t=t)
                    # density is independent of the amplitude-scaling convention
                    # only through _amp like the potential/forces, so scale it too
                    assert numpy.allclose(scale * v1, v2, rtol=1e-10, atol=1e-12), (
                        f"{m} of copied/scaled MultipoleExpansionPotential differs "
                        f"at (R,z,phi,t)=({R},{z},{phi},{t}): "
                        f"{scale * v1} != {v2}"
                    )

    # A representative spread: spherical, fully triaxial (phi-dependent),
    # time-dependent, and the disk variant (which holds a MultipoleExpansion
    # internally as ._me).
    def triaxial_dens(R, z, phi):
        r = numpy.sqrt(R**2.0 + z**2.0)
        sintheta2 = R**2.0 / (r**2.0 + 1e-12)
        return numpy.exp(-r) * (1.0 + 0.3 * numpy.cos(2.0 * phi) * sintheta2)

    def timedep_dens(R, z, phi, t=0.0):
        r = numpy.sqrt(R**2.0 + z**2.0)
        return numpy.exp(-r) * (1.0 + 0.2 * t)

    tgrid = numpy.linspace(0.0, 1.0, 5)
    pots = [
        potential.MultipoleExpansionPotential(amp=1.3),
        potential.MultipoleExpansionPotential.from_density(triaxial_dens, L=4, amp=0.7),
        potential.MultipoleExpansionPotential.from_density(
            timedep_dens, L=2, tgrid=tgrid, symmetry="axisymmetric", amp=1.1
        ),
        potential.DiskMultipoleExpansionPotential(amp=0.9),
    ]
    for p in pots:
        ts = (0.0, 0.25, 0.7) if getattr(p, "_tdep", False) else (0.0,)
        # 1) copy.deepcopy is a fully independent, identical instance
        cp = copy.deepcopy(p)
        assert cp is not p, "deepcopy returned the same object"
        _assert_same_evaluations(p, cp, scale=1.0, ts=ts)
        # 2) independence: mutating the original must not affect the copy
        orig_amp = p._amp
        p._amp = orig_amp * 3.0
        _assert_same_evaluations(
            cp, cp, scale=1.0, ts=ts
        )  # copy is internally self-consistent
        cp_val = cp(0.8, 0.2, phi=1.1, t=ts[0])
        p._amp = orig_amp  # restore
        assert numpy.isclose(cp_val, cp(0.8, 0.2, phi=1.1, t=ts[0])), (
            "copy changed when the original was mutated -- state is shared"
        )
        # 3) the operations that triggered the bug: multiply and divide
        _assert_same_evaluations(p, 2.0 * p, scale=2.0, ts=ts)
        _assert_same_evaluations(p, p / 4.0, scale=0.25, ts=ts)
    return None


# Test whether __repr__ works for Force, planarForce, and linearPotential classes
def test_repr():
    # Test for 3D Potentials (inherit from Force)
    from galpy.potential import (
        EllipticalDiskPotential,
        LogarithmicHaloPotential,
        PlummerPotential,
    )

    pot = PlummerPotential()
    repr_str = repr(pot)
    # Check that repr contains class name and key information
    assert "PlummerPotential" in repr_str, (
        f"Expected 'PlummerPotential' in repr, got '{repr_str}'"
    )
    assert "internal parameters:" in repr_str, (
        f"Expected 'internal parameters:' in repr, got '{repr_str}'"
    )
    assert "amp=" in repr_str, f"Expected 'amp=' in repr, got '{repr_str}'"
    # ro and vo should NOT be in default case (not set)
    assert "ro=" not in repr_str, f"Did not expect 'ro=' in repr, got '{repr_str}'"
    assert "vo=" not in repr_str, f"Did not expect 'vo=' in repr, got '{repr_str}'"

    pot2 = LogarithmicHaloPotential()
    repr_str2 = repr(pot2)
    assert "LogarithmicHaloPotential" in repr_str2, (
        f"Expected 'LogarithmicHaloPotential' in repr, got '{repr_str2}'"
    )

    # Test with physical outputs explicitly on
    pot3 = PlummerPotential(ro=8.0, vo=220.0)
    repr_str3 = repr(pot3)
    assert "physical outputs fully on" in repr_str3, (
        f"Expected 'physical outputs fully on' in repr, got '{repr_str3}'"
    )
    assert "ro=8.0 kpc" in repr_str3, (
        f"Expected 'ro=8.0 kpc' in repr, got '{repr_str3}'"
    )
    assert "vo=220.0 km/s" in repr_str3, (
        f"Expected 'vo=220.0 km/s' in repr, got '{repr_str3}'"
    )

    # Test with partial physical outputs (ro only)
    pot4 = PlummerPotential(ro=8.0)
    repr_str4 = repr(pot4)
    assert "partially on (ro only)" in repr_str4, (
        f"Expected 'partially on (ro only)' in repr, got '{repr_str4}'"
    )
    assert "ro=" in repr_str4, f"Expected 'ro=' in repr, got '{repr_str4}'"
    assert "vo=" not in repr_str4, f"Did not expect 'vo=' in repr, got '{repr_str4}'"

    # Test for planarPotentials (inherit from planarForce)
    planar_pot = LogarithmicHaloPotential().toPlanar()
    repr_str5 = repr(planar_pot)
    # The repr should return the class name - planarPotentialFromRZPotential
    assert "planarPotentialFromRZPotential" in repr_str5, (
        f"Expected 'planarPotentialFromRZPotential' in repr, got '{repr_str5}'"
    )
    # Default case should not show ro/vo
    assert "ro=" not in repr_str5, f"Did not expect 'ro=' in repr, got '{repr_str5}'"

    # Also test for non-axi planarPotentials (inherit from planarForce)
    planar_pot = LogarithmicHaloPotential(b=0.8).toPlanar()
    repr_str5 = repr(planar_pot)
    # The repr should return the class name - planarPotentialFromFullPotential
    assert "planarPotentialFromFullPotential" in repr_str5, (
        f"Expected 'planarPotentialFromFullPotential' in repr, got '{repr_str5}'"
    )

    # Also test for intrinsically planarPotentials (inherit from planarForce, not derived from 3D)
    planar_pot = EllipticalDiskPotential()
    repr_str5 = repr(planar_pot)
    # The repr should return the class name - planarPotentialFromFullPotential
    assert "EllipticalDiskPotential" in repr_str5, (
        f"Expected 'EllipticalDiskPotential' in repr, got '{repr_str5}'"
    )
    # Test for linearPotentials
    from galpy.potential import KGPotential

    lin_pot = KGPotential()
    repr_str6 = repr(lin_pot)
    assert "KGPotential" in repr_str6, (
        f"Expected 'KGPotential' in repr, got '{repr_str6}'"
    )
    assert "amp=" in repr_str6, f"Expected 'amp=' in repr, got '{repr_str6}'"
    assert "internal parameters:" in repr_str6, (
        f"Expected 'internal parameters:' in repr, got '{repr_str6}'"
    )

    # Test planar conversion with physical outputs
    from galpy.potential import NFWPotential

    pot_planar = NFWPotential(amp=2.0, a=5.0, ro=8.0, vo=220.0).toPlanar()
    repr_planar = repr(pot_planar)
    assert "planarPotentialFromRZPotential" in repr_planar
    assert "NFWPotential" in repr_planar
    # Should show physical outputs for the planar potential itself
    assert "physical outputs" in repr_planar
    # Nested potential should NOT duplicate physical info
    lines = repr_planar.split("\n")
    physical_count = sum(1 for line in lines if "physical outputs" in line)
    # Due to stripping, should only appear once (on the outer level)
    # But currently it might appear in nested - this is a known issue we're fixing
    assert physical_count >= 1, f"Expected physical outputs info, got '{repr_planar}'"

    # Test vertical conversion
    pot_vert = LogarithmicHaloPotential(amp=1.5, q=0.9, ro=8.0, vo=220.0).toVertical(
        1.0
    )
    repr_vert = repr(pot_vert)
    assert "verticalPotential" in repr_vert
    assert "at R=1.0" in repr_vert
    assert "LogarithmicHaloPotential" in repr_vert

    # Test WrapperPotential
    from galpy.potential import DehnenSmoothWrapperPotential

    pot_wrap = DehnenSmoothWrapperPotential(
        pot=PlummerPotential(amp=2.0, b=1.5, ro=8.0, vo=220.0), tform=-4.0, tsteady=1.0
    )
    repr_wrap = repr(pot_wrap)
    assert "DehnenSmoothWrapperPotential" in repr_wrap
    assert "wrapper" in repr_wrap
    assert "PlummerPotential" in repr_wrap

    return None


# Comprehensive tests for repr with all combinations of ro/vo
def test_repr_physical_combinations():
    """Test repr with all combinations of ro/vo being set or not"""
    from galpy.potential import PlummerPotential

    # Test all combinations of ro/vo
    # Case 1: Neither set
    pot = PlummerPotential(amp=1.0, b=0.5)
    repr_str = repr(pot)
    assert "physical outputs off" in repr_str
    assert "ro=" not in repr_str
    assert "vo=" not in repr_str

    # Case 2: Only ro set
    pot_ro = PlummerPotential(amp=1.0, b=0.5, ro=8.0)
    repr_ro = repr(pot_ro)
    assert "partially on (ro only)" in repr_ro
    assert "ro=8.0 kpc" in repr_ro
    assert "vo=" not in repr_ro

    # Case 3: Only vo set
    pot_vo = PlummerPotential(amp=1.0, b=0.5, vo=220.0)
    repr_vo = repr(pot_vo)
    assert "partially on (vo only)" in repr_vo
    assert "vo=220.0 km/s" in repr_vo
    assert "ro=" not in repr_vo

    # Case 4: Both set
    pot_both = PlummerPotential(amp=1.0, b=0.5, ro=8.0, vo=220.0)
    repr_both = repr(pot_both)
    assert "fully on" in repr_both
    assert "ro=8.0 kpc" in repr_both
    assert "vo=220.0 km/s" in repr_both

    return None


# Test repr for conversion classes (planar/vertical)
def test_repr_conversion_classes():
    """Test repr for planar and vertical conversion classes"""
    from galpy.potential import LogarithmicHaloPotential, NFWPotential

    # Test planarPotentialFromRZPotential with different physical settings
    # Case 1: No physical outputs
    pot1 = NFWPotential(amp=1.0, a=5.0)
    planar1 = pot1.toPlanar()
    repr1 = repr(planar1)
    assert "planarPotentialFromRZPotential" in repr1
    assert "NFWPotential" in repr1
    assert "physical outputs off" in repr1

    # Case 2: Full physical outputs
    pot2 = NFWPotential(amp=1.0, a=5.0, ro=8.0, vo=220.0)
    planar2 = pot2.toPlanar()
    repr2 = repr(planar2)
    assert "planarPotentialFromRZPotential" in repr2
    assert "fully on" in repr2
    assert "ro=8.0 kpc" in repr2
    assert "vo=220.0 km/s" in repr2
    # Check that physical info doesn't appear twice
    assert repr2.count("physical outputs") == 1

    # Test verticalPotential
    pot3 = LogarithmicHaloPotential(amp=1.0, q=0.9, ro=8.0, vo=220.0)
    vert = pot3.toVertical(1.5)
    repr_vert = repr(vert)
    assert "verticalPotential" in repr_vert
    assert "at R=1.5" in repr_vert
    assert "LogarithmicHaloPotential" in repr_vert
    assert "fully on" in repr_vert
    # Check that physical info doesn't appear twice
    assert repr_vert.count("physical outputs") == 1

    return None


# Test repr for WrapperPotential classes
def test_repr_wrapper_classes():
    """Test repr for WrapperPotential classes"""
    from galpy.potential import DehnenSmoothWrapperPotential, PlummerPotential

    # Test with single potential
    base_pot = PlummerPotential(amp=2.0, b=1.5, ro=8.0, vo=220.0)
    wrapped = DehnenSmoothWrapperPotential(pot=base_pot, tform=-4.0, tsteady=1.0)
    repr_wrap = repr(wrapped)
    assert "DehnenSmoothWrapperPotential" in repr_wrap
    assert "wrapper" in repr_wrap
    assert "PlummerPotential" in repr_wrap
    # Check that physical info doesn't appear twice
    assert repr_wrap.count("physical outputs") == 1
    assert "fully on" in repr_wrap

    # Test wrapper with no physical outputs on base
    base_pot2 = PlummerPotential(amp=1.0, b=0.8)
    wrapped2 = DehnenSmoothWrapperPotential(pot=base_pot2, tform=-4.0, tsteady=1.0)
    repr_wrap2 = repr(wrapped2)
    assert "DehnenSmoothWrapperPotential" in repr_wrap2
    # Wrapper itself shouldn't have physical outputs if not explicitly set

    return None


# Test that wrapper reprs start with the exact public class name, both for
# wrappers created through the parentWrapperPotential factory (whose instance
# classes carry a leading underscore, e.g., _DehnenSmoothWrapperPotential) and
# for direct WrapperPotential subclasses (RotateAndTiltWrapperPotential,
# KuzminLikeWrapperPotential), which have no underscore to strip; regression
# test for the repr eating the first character of direct subclasses' names
@pytest.mark.parametrize(
    "setup_wrapper,class_name,expected_params",
    [
        (
            lambda: potential.DehnenSmoothWrapperPotential(
                pot=potential.MiyamotoNagaiPotential(normalize=1.0),
                tform=-4.0,
                tsteady=1.0,
            ),
            "DehnenSmoothWrapperPotential",
            ["tform=-4.0", "tsteady=-3.0"],
        ),
        (
            lambda: potential.DehnenSmoothWrapperPotential(
                pot=potential.MiyamotoNagaiPotential(normalize=1.0).toPlanar(),
                tform=-4.0,
                tsteady=1.0,
            ),
            "DehnenSmoothWrapperPotential",
            ["tform=-4.0", "tsteady=-3.0"],
        ),
        (
            lambda: potential.SolidBodyRotationWrapperPotential(
                pot=potential.MiyamotoNagaiPotential(normalize=1.0),
                omega=1.1,
                pa=0.3,
            ),
            "SolidBodyRotationWrapperPotential",
            ["omega=1.1", "pa=0.3"],
        ),
        (
            lambda: potential.SolidBodyRotationWrapperPotential(
                pot=potential.MiyamotoNagaiPotential(normalize=1.0).toPlanar(),
                omega=1.1,
                pa=0.3,
            ),
            "SolidBodyRotationWrapperPotential",
            ["omega=1.1", "pa=0.3"],
        ),
        (
            lambda: potential.GaussianAmplitudeWrapperPotential(
                pot=potential.MiyamotoNagaiPotential(normalize=1.0),
                to=1.0,
                sigma=1.0,
            ),
            "GaussianAmplitudeWrapperPotential",
            ["to=1.0"],
        ),
        (
            lambda: potential.GaussianAmplitudeWrapperPotential(
                pot=potential.MiyamotoNagaiPotential(normalize=1.0).toPlanar(),
                to=1.0,
                sigma=1.0,
            ),
            "GaussianAmplitudeWrapperPotential",
            ["to=1.0"],
        ),
        (
            lambda: potential.RotateAndTiltWrapperPotential(
                pot=potential.MiyamotoNagaiPotential(normalize=1.0),
                zvec=[0.0, 1.0 / numpy.sqrt(2.0), 1.0 / numpy.sqrt(2.0)],
                galaxy_pa=0.3,
            ),
            "RotateAndTiltWrapperPotential",
            ["amp=1.0"],
        ),
        (
            lambda: potential.KuzminLikeWrapperPotential(
                pot=potential.MiyamotoNagaiPotential(normalize=1.0),
                a=1.1,
                b=0.2,
            ),
            "KuzminLikeWrapperPotential",
            ["a=1.1", "b=0.2"],
        ),
        (
            lambda: potential.DehnenSmoothWrapperPotential(
                pot=potential.GaussianAmplitudeWrapperPotential(
                    pot=potential.MiyamotoNagaiPotential(normalize=1.0),
                    to=1.0,
                    sigma=1.0,
                ),
                tform=-4.0,
                tsteady=1.0,
            ),
            "DehnenSmoothWrapperPotential",
            ["tform=-4.0", "GaussianAmplitudeWrapperPotential"],
        ),
    ],
    ids=[
        "DehnenSmooth-3D",
        "DehnenSmooth-planar",
        "SolidBodyRotation-3D",
        "SolidBodyRotation-planar",
        "GaussianAmplitude-3D",
        "GaussianAmplitude-planar",
        "RotateAndTilt-directsubclass",
        "KuzminLike-directsubclass",
        "DehnenSmooth-of-GaussianAmplitude",
    ],
)
def test_repr_wrapper_class_name(setup_wrapper, class_name, expected_params):
    """Test that wrapper reprs start with the exact public class name for both
    factory-created wrappers and direct WrapperPotential subclasses"""
    wrap = setup_wrapper()
    repr_str = repr(wrap)
    assert repr_str.startswith(class_name), (
        f"Expected repr to start with '{class_name}', got '{repr_str}'"
    )
    assert not repr_str.startswith("_"), (
        f"Did not expect repr to start with an underscore, got '{repr_str}'"
    )
    for param in expected_params:
        assert param in repr_str, f"Expected '{param}' in repr, got '{repr_str}'"
    # str should agree with repr, as for all other potentials
    assert str(wrap) == repr_str, (
        f"Expected str to equal repr, got str '{str(wrap)}' and repr '{repr_str}'"
    )
    return None


# Test that both factory-created wrappers and direct WrapperPotential
# subclasses survive a pickle round trip and evaluate identically
def test_wrapper_pickling():
    import pickle

    # Factory-created wrapper (instance class built in parentWrapperPotential)
    dwrap = potential.DehnenSmoothWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(normalize=1.0), tform=-4.0, tsteady=1.0
    )
    dwrap_pickled = pickle.loads(pickle.dumps(dwrap))
    assert (
        numpy.fabs(
            dwrap(1.1, 0.2, phi=0.3, t=0.5) - dwrap_pickled(1.1, 0.2, phi=0.3, t=0.5)
        )
        < 10.0**-10.0
    ), "Pickled DehnenSmoothWrapperPotential does not evaluate as the original"
    # Direct WrapperPotential subclass (no factory, no underscore)
    kwrap = potential.KuzminLikeWrapperPotential(
        pot=potential.MiyamotoNagaiPotential(normalize=1.0), a=1.1, b=0.2
    )
    kwrap_pickled = pickle.loads(pickle.dumps(kwrap))
    assert (
        numpy.fabs(kwrap(1.1, 0.2, phi=0.3) - kwrap_pickled(1.1, 0.2, phi=0.3))
        < 10.0**-10.0
    ), "Pickled KuzminLikeWrapperPotential does not evaluate as the original"
    return None


# dens/surfdens array input for the two potentials whose branches this covers.
# test_potential_array_input only exercises the potential, the forces and the
# second derivatives, so the array branches of _rdens/_surfdens have no coverage
# there; both are selected across the discontinuity on purpose.
def test_shell_sphere_dens_surfdens_array_input():
    from galpy.potential import HomogeneousSpherePotential, SphericalShellPotential

    sp = SphericalShellPotential()
    hs = HomogeneousSpherePotential()
    # straddle the shell radius / sphere edge, where the two branches meet
    R = numpy.array([0.2 * sp.a, sp.a, 1.5 * sp.a, 3.0])
    z = numpy.zeros_like(R)
    got = numpy.asarray(sp.dens(R, z))
    ref = numpy.array([sp.dens(r, zz) for r, zz in zip(R, z)])
    assert numpy.array_equal(got, ref), (
        "SphericalShellPotential dens does not match element-by-element for array input"
    )
    # surfdens: avoid R == a exactly, where h -> 0 and BOTH the scalar and the
    # array branch divide by zero; straddle it instead, and pick z on either
    # side of h so the non-zero branch is actually selected, not just evaluated
    Rs = numpy.array([0.2 * sp.a, 0.9 * sp.a, 1.5 * sp.a])
    zs = numpy.array([0.0, 0.99 * sp.a, 0.0])
    got = numpy.asarray(sp.surfdens(Rs, zs))
    ref = numpy.array([sp.surfdens(r, zz) for r, zz in zip(Rs, zs)])
    assert numpy.array_equal(got, ref), (
        "SphericalShellPotential surfdens does not match element-by-element for array input"
    )
    assert numpy.any(got > 0.0) and numpy.any(got == 0.0), (
        "SphericalShellPotential surfdens test did not exercise both branches"
    )
    Rh = numpy.array([0.1, numpy.sqrt(hs._R2), 2.0])
    zh = numpy.zeros_like(Rh)
    got = numpy.asarray(hs.dens(Rh, zh))
    ref = numpy.array([hs.dens(r, zz) for r, zz in zip(Rh, zh)])
    assert numpy.array_equal(got, ref), (
        "HomogeneousSpherePotential dens does not match element-by-element for array input"
    )
    # and the array answer must not be a single value broadcast everywhere
    assert not numpy.all(got == got[0]), (
        "HomogeneousSpherePotential dens collapsed to one value for array input"
    )
    return None


# Test whether potentials that support array input do so correctly
@pytest.mark.parametrize("potname", _ARRAYINPUT_POTS)
def test_potential_array_input(potname):
    p = potname
    rs = numpy.linspace(0.1, 2.0, 11)
    zs = numpy.linspace(-2.0, 2.0, 11)
    phis = numpy.linspace(0.0, numpy.pi, 11)
    ts = numpy.linspace(0.0, 10.0, 11)
    if True:
        # if not 'NFW' in p: continue #For testing the test
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        # Potential itself
        tpevals = numpy.array(
            [tp(r, z, phi=phi, t=t) for (r, z, phi, t) in zip(rs, zs, phis, ts)]
        )
        assert numpy.all(
            numpy.fabs(numpy.asarray(tp(rs, zs, phi=phis, t=ts)) - tpevals)
            < 10.0**-10.0
        ), f"{p} evaluation does not work as expected for array inputs"
        # Rforce
        tpevals = numpy.array(
            [tp.Rforce(r, z, phi=phi, t=t) for (r, z, phi, t) in zip(rs, zs, phis, ts)]
        )
        assert numpy.all(
            numpy.fabs(numpy.asarray(tp.Rforce(rs, zs, phi=phis, t=ts)) - tpevals)
            < 10.0**-10.0
        ), f"{p} Rforce evaluation does not work as expected for array inputs"
        # zforce
        tpevals = numpy.array(
            [tp.zforce(r, z, phi=phi, t=t) for (r, z, phi, t) in zip(rs, zs, phis, ts)]
        )
        assert numpy.all(
            numpy.fabs(numpy.asarray(tp.zforce(rs, zs, phi=phis, t=ts)) - tpevals)
            < 10.0**-10.0
        ), f"{p} zforce evaluation does not work as expected for array inputs"
        # phitorque
        tpevals = numpy.array(
            [
                tp.phitorque(r, z, phi=phi, t=t)
                for (r, z, phi, t) in zip(rs, zs, phis, ts)
            ]
        )
        assert numpy.all(
            numpy.fabs(numpy.asarray(tp.phitorque(rs, zs, phi=phis, t=ts)) - tpevals)
            < 10.0**-10.0
        ), f"{p} zforce evaluation does not work as expected for array inputs"
        # R2deriv
        if hasattr(tp, "_R2deriv"):
            tpevals = numpy.array(
                [
                    tp.R2deriv(r, z, phi=phi, t=t)
                    for (r, z, phi, t) in zip(rs, zs, phis, ts)
                ]
            )
            assert numpy.all(
                numpy.fabs(numpy.asarray(tp.R2deriv(rs, zs, phi=phis, t=ts)) - tpevals)
                < 10.0**-10.0
            ), f"{p} R2deriv evaluation does not work as expected for array inputs"
        # z2deriv
        if (
            hasattr(tp, "_z2deriv") and not p == "TwoPowerSphericalPotential"
        ):  # latter bc done through R2deriv
            tpevals = numpy.array(
                [
                    tp.z2deriv(r, z, phi=phi, t=t)
                    for (r, z, phi, t) in zip(rs, zs, phis, ts)
                ]
            )
            assert numpy.all(
                numpy.fabs(numpy.asarray(tp.z2deriv(rs, zs, phi=phis, t=ts)) - tpevals)
                < 10.0**-10.0
            ), f"{p} z2deriv evaluation does not work as expected for array inputs"
        # phi2deriv
        if hasattr(tp, "_R2deriv"):
            tpevals = numpy.array(
                [
                    tp.phi2deriv(r, z, phi=phi, t=t)
                    for (r, z, phi, t) in zip(rs, zs, phis, ts)
                ]
            )
            assert numpy.all(
                numpy.fabs(
                    numpy.asarray(tp.phi2deriv(rs, zs, phi=phis, t=ts)) - tpevals
                )
                < 10.0**-10.0
            ), f"{p} phi2deriv evaluation does not work as expected for array inputs"
        # Rzderiv
        if hasattr(tp, "_Rzderiv"):
            tpevals = numpy.array(
                [
                    tp.Rzderiv(r, z, phi=phi, t=t)
                    for (r, z, phi, t) in zip(rs, zs, phis, ts)
                ]
            )
            assert numpy.all(
                numpy.fabs(numpy.asarray(tp.Rzderiv(rs, zs, phi=phis, t=ts)) - tpevals)
                < 10.0**-10.0
            ), f"{p} Rzderiv evaluation does not work as expected for array inputs"
        # Rphideriv
        if hasattr(tp, "_Rphideriv"):
            tpevals = numpy.array(
                [
                    tp.Rphideriv(r, z, phi=phi, t=t)
                    for (r, z, phi, t) in zip(rs, zs, phis, ts)
                ]
            )
            assert numpy.all(
                numpy.fabs(
                    numpy.asarray(tp.Rphideriv(rs, zs, phi=phis, t=ts)) - tpevals
                )
                < 10.0**-10.0
            ), f"{p} Rphideriv evaluation does not work as expected for array inputs"
        # phizderiv
        if hasattr(tp, "_phizderiv"):
            tpevals = numpy.array(
                [
                    tp.phizderiv(r, z, phi=phi, t=t)
                    for (r, z, phi, t) in zip(rs, zs, phis, ts)
                ]
            )
            assert numpy.all(
                numpy.fabs(
                    numpy.asarray(tp.phizderiv(rs, zs, phi=phis, t=ts)) - tpevals
                )
                < 10.0**-10.0
            ), f"{p} phizderiv evaluation does not work as expected for array inputs"
        # dens
        tpevals = numpy.array(
            [tp.dens(r, z, phi=phi, t=t) for (r, z, phi, t) in zip(rs, zs, phis, ts)]
        )
        assert numpy.all(
            numpy.fabs(numpy.asarray(tp.dens(rs, zs, phi=phis, t=ts)) - tpevals)
            < 10.0**-10.0
        ), f"{p} dens evaluation does not work as expected for array inputs"
    return None


# Test that 1D potentials created using toVertical can handle array input if
# their 3D versions can
@pytest.mark.parametrize("potname", _TOVERTICAL_ARRAY_POTS)
def test_toVertical_array(potname):
    p = potname
    xs = numpy.linspace(-2.0, 2.0, 11)
    ts = numpy.linspace(0.0, 10.0, 11)
    if True:
        # if not 'NFW' in p: continue #For testing the test
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        # Only do 3D --> 1D potentials
        if not isinstance(tp, potential.Potential):
            pytest.skip("only 3D --> 1D potentials")
        tp = potential.toVerticalPotential(tp, 0.8, phi=0.2)
        # Potential itself
        tpevals = numpy.array([tp(x, t=t) for (x, t) in zip(xs, ts)])
        assert numpy.all(
            numpy.fabs(numpy.asarray(tp(xs, t=ts)) - tpevals) < 10.0**-10.0
        ), (
            f"{p} evaluation does not work as expected for array inputs for toVerticalPotential potentials"
        )
        # force
        tpevals = numpy.array([tp.force(x, t=t) for (x, t) in zip(xs, ts)])
        assert numpy.all(
            numpy.fabs(numpy.asarray(tp.force(xs, t=ts)) - tpevals) < 10.0**-10.0
        ), (
            f"{p} force evaluation does not work as expected for array inputs for toVerticalPotential"
        )
    return None


# Morgan's example; this ran once after the test_toVertical_array loop, so it is its
# own (non-parametrized) test (uses MWPotential2014, not a per-potential instance).
def test_toVertical_array_mwpotential2014():
    xs = numpy.linspace(-2.0, 2.0, 11)
    ts = numpy.linspace(0.0, 10.0, 11)
    # Also test Morgan's example
    pot = potential.toVerticalPotential(potential.MWPotential2014, 1.0)
    # Potential itself
    tpevals = numpy.array(
        [potential.evaluatelinearPotentials(pot, x, t=t) for (x, t) in zip(xs, ts)]
    )
    assert numpy.all(
        numpy.fabs(
            numpy.asarray(potential.evaluatelinearPotentials(pot, xs, t=ts)) - tpevals
        )
        < 10.0**-10.0
    ), (
        f"{'MWPotential2014'} evaluation does not work as expected for array inputs for toVerticalPotential potentials"
    )
    # Rforce
    tpevals = numpy.array(
        [potential.evaluatelinearForces(pot, x, t=t) for (x, t) in zip(xs, ts)]
    )
    assert numpy.all(
        numpy.fabs(
            numpy.asarray(potential.evaluatelinearForces(pot, xs, t=ts)) - tpevals
        )
        < 10.0**-10.0
    ), (
        f"{'MWPotential2014'} force evaluation does not work as expected for array inputs for toVerticalPotential"
    )
    return None


# Test that all potentials can be evaluated at zero
@pytest.mark.parametrize("potname", _AT_ZERO_POTS)
def test_potential_at_zero(potname):
    p = potname
    if True:
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        if hasattr(tp, "normalize"):
            tp.normalize(1.0)
        assert not numpy.isnan(
            numpy.asarray(potential.evaluatePotentials(tp, 0, 0, phi=0.0, t=0.0))
        ), f"Potential {p} evaluated at zero gave NaN"
        # Also for arrays
        if (
            p == "FerrersPotential"
            or p == "HomogeneousSpherePotential"
            or p == "PerfectEllipsoidPotential"
            or p == "SphericalShellPotential"
            or p == "AnyAxisymmetricRazorThinDiskPotential"
            or p == "AnySphericalPotential"
            or p == "mockRotatedAndTiltedMWP14WrapperPotential"
            or p == "mockRotatedAndTiltedMWP14WrapperPotentialwInclination"
            or p == "mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination"
            or p == "mockRotatedTiltedOffsetMWP14WrapperPotential"
            or p == "mockMovingTurningMWP14WrapperPotential"
            or p == "mockOffsetMWP14WrapperPotential"
            or "riaxial" in p
            or "oblate" in p
            or "prolate" in p
        ):
            return  # was `continue`: scalar assert above already ran; only skip array assert
        assert not numpy.any(
            numpy.isnan(
                numpy.asarray(
                    potential.evaluatePotentials(
                        tp, numpy.zeros(4), numpy.zeros(4), phi=0.0, t=0.0
                    )
                )
            )
        ), f"Potential {p} evaluated at zero gave NaN"
    return None


# Test that all potentials can be evaluated with large numbers and with infinity
@pytest.mark.parametrize("potname", _AT_INFINITY_POTS)
def test_potential_at_infinity(potname):
    # One of the main reasons for this test is the implementation of vesc,
    # which uses the potential at infinity. Import what vesc uses for infinity
    from galpy.potential import _INF

    p = potname
    if True:
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        if hasattr(tp, "normalize"):
            tp.normalize(1.0)
        assert not numpy.isnan(
            numpy.asarray(
                potential.evaluatePotentials(tp, numpy.inf, 0, phi=0.0, t=0.0)
            )
        ), f"Potential {p} evaluated at infinity gave NaN"
        assert not numpy.isnan(
            numpy.asarray(potential.evaluatePotentials(tp, _INF, 0, phi=0.0, t=0.0))
        ), f"Potential {p} evaluated at vesc _INF gave NaN"
        # Also for arrays
        if (
            p == "HomogeneousSpherePotential"
            or p == "SphericalShellPotential"
            or p == "AnyAxisymmetricRazorThinDiskPotential"
            or p == "AnySphericalPotential"
            or p == "mockRotatedAndTiltedMWP14WrapperPotential"
            or p == "mockRotatedAndTiltedMWP14WrapperPotentialwInclination"
            or p == "mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination"
            or p == "mockRotatedTiltedOffsetMWP14WrapperPotential"
            or p == "mockMovingTurningMWP14WrapperPotential"
            or p == "mockOffsetMWP14WrapperPotential"
            or "noGL" in p  # EllipsoidalPotential using scipy.quad: no array support
        ):
            return  # was `continue`: scalar asserts above already ran; only skip array asserts
        assert not numpy.any(
            numpy.isnan(
                numpy.asarray(
                    potential.evaluatePotentials(
                        tp, numpy.inf * numpy.ones(4), numpy.zeros(4), phi=0.0, t=0.0
                    )
                )
            )
        ), f"Potential {p} evaluated at infinity gave NaN"
        assert not numpy.any(
            numpy.isnan(
                numpy.asarray(
                    potential.evaluatePotentials(
                        tp, _INF * numpy.ones(4), numpy.zeros(4), phi=0.0, t=0.0
                    )
                )
            )
        ), f"Potential {p} evaluated at vesc _INF gave NaN"
    return None


# Test that the amplitude for potentials with a finite mass and amp=mass is
# correct through the relation -r^2 F_r =~ GM at large r
def test_finitemass_amp():
    r_large = 10000.0
    # KeplerPotential
    mass = 3.0
    kp = potential.KeplerPotential(amp=mass)
    assert (
        numpy.fabs(
            mass
            + r_large**2.0
            * kp.rforce(
                r_large / numpy.sqrt(2.0),
                r_large / numpy.sqrt(2.0),
            )
        )
        < 1e-8
    ), "Mass amp parameter of KeplerPotential does not not equal total mass"
    # IsochronePotential
    r_large = 1000000000.0
    mass = 3.0
    ip = potential.IsochronePotential(amp=mass, b=0.4)
    assert (
        numpy.fabs(
            mass
            + r_large**2.0
            * ip.rforce(
                r_large / numpy.sqrt(2.0),
                r_large / numpy.sqrt(2.0),
            )
        )
        < 1e-8
    ), "Mass amp parameter of IsochronePotential does not not equal total mass"
    # PlummerPotential
    r_large = 10000.0
    mass = 3.0
    pp = potential.PlummerPotential(amp=mass, b=0.4)
    assert (
        numpy.fabs(
            mass
            + r_large**2.0
            * pp.rforce(
                r_large / numpy.sqrt(2.0),
                r_large / numpy.sqrt(2.0),
            )
        )
        < 1e-8
    ), "Mass amp parameter of PlummerPotential does not not equal total mass"
    # SphericalShellPotential
    mass = 3.0
    sp = potential.SphericalShellPotential(amp=mass, a=0.4)
    assert (
        numpy.fabs(
            mass
            + r_large**2.0
            * sp.rforce(
                r_large / numpy.sqrt(2.0),
                r_large / numpy.sqrt(2.0),
            )
        )
        < 1e-8
    ), "Mass amp parameter of SphericalShellPotential does not not equal total mass"
    # RingPotential
    mass = 3.0
    rp = potential.RingPotential(amp=mass, a=0.4)
    assert (
        numpy.fabs(
            mass
            + r_large**2.0
            * rp.rforce(
                r_large / numpy.sqrt(2.0),
                r_large / numpy.sqrt(2.0),
            )
        )
        < 1e-8
    ), "Mass amp parameter of RingPotential does not not equal total mass"
    # KuzminDiskPotential
    r_large = 1000000000.0
    mass = 3.0
    kp = potential.KuzminDiskPotential(amp=mass, a=0.4)
    assert (
        numpy.fabs(
            mass
            + r_large**2.0
            * kp.rforce(
                r_large / numpy.sqrt(2.0),
                r_large / numpy.sqrt(2.0),
            )
        )
        < 1e-8
    ), "Mass amp parameter of KuzminDiskPotential does not not equal total mass"
    # MiyamotoNagaiPotential
    r_large = 1000000000.0
    mass = 3.0
    mp = potential.MiyamotoNagaiPotential(amp=mass, a=0.4)
    assert (
        numpy.fabs(
            mass
            + r_large**2.0
            * mp.rforce(
                r_large / numpy.sqrt(2.0),
                r_large / numpy.sqrt(2.0),
            )
        )
        < 1e-8
    ), "Mass amp parameter of MiyamotoNagaiPotential does not not equal total mass"
    return None


# Test that the spherically radial force is correct
def test_rforce():
    # Spherical potentials: Rforce = rforce x R / r; zforce = rforce x z /r
    pp = potential.PlummerPotential(amp=2.0, b=2.0)
    R, z = 1.3, 0.4
    r = numpy.sqrt(R * R + z * z)
    assert numpy.fabs(pp.Rforce(R, z) * r / R - pp.rforce(R, z)) < 10.0**-10.0, (
        "rforce does not behave as expected for spherical potentials"
    )
    assert (
        numpy.fabs(
            potential.evaluateRforces(pp, R, z) * r / R
            - potential.evaluaterforces(pp, R, z)
        )
        < 10.0**-10.0
    ), "evaluaterforces does not behave as expected for spherical potentials"
    return None


def test_rforce_dissipative():
    # Use dynamical friction along a radial orbit at z=0 --> spherical
    pp = potential.PlummerPotential(amp=1.12, b=2.0)
    cdfc = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.01, const_lnLambda=8.0, dens=pp, sigmar=lambda r: 1.0 / numpy.sqrt(2.0)
    )
    R, z, phi = 1.3, 0.0, 1.1
    v = [0.1, 0.0, 0.0]
    r = numpy.sqrt(R * R + z * z)
    assert (
        numpy.fabs(
            cdfc.Rforce(R, z, phi=phi, v=v) * r / R - cdfc.rforce(R, z, phi=phi, v=v)
        )
        < 10.0**-10.0
    ), (
        "rforce does not behave as expected for spherical potentials for dissipative forces"
    )
    assert (
        numpy.fabs(
            potential.evaluateRforces(pp + cdfc, R, z, phi=phi, v=v) * r / R
            - potential.evaluaterforces(pp + cdfc, R, z, phi=phi, v=v)
        )
        < 10.0**-10.0
    ), (
        "evaluaterforces does not behave as expected for spherical potentials for dissipative forces"
    )
    assert (
        numpy.fabs(
            potential.evaluateRforces(cdfc, R, z, phi=phi, v=v) * r / R
            - potential.evaluaterforces(cdfc, R, z, phi=phi, v=v)
        )
        < 10.0**-10.0
    ), (
        "evaluaterforces does not behave as expected for spherical potentials for dissipative forces"
    )
    return None


# Test that the spherically second radial derivative is correct
def test_r2deriv():
    # Spherical potentials: Rforce = rforce x R / r; zforce = rforce x z /r
    # and R2deriv = r2deriv x (R/r)^2 - rforce x z^2/r^3
    # and z2deriv = z2deriv x (z/r)^2 - rforce x R^2/R^3
    # and Rzderiv = r2deriv x Rz/r^2 + rforce x Rz/r^3
    pp = potential.PlummerPotential(amp=2.0, b=2.0)
    R, z = 1.3, 0.4
    r = numpy.sqrt(R * R + z * z)
    assert (
        numpy.fabs(
            pp.R2deriv(R, z)
            - pp.r2deriv(R, z) * (R / r) ** 2.0
            + pp.rforce(R, z) * z**2.0 / r**3.0
        )
        < 10.0**-10.0
    ), "r2deriv does not behave as expected for spherical potentials"
    assert (
        numpy.fabs(
            pp.z2deriv(R, z)
            - pp.r2deriv(R, z) * (z / r) ** 2.0
            + pp.rforce(R, z) * R**2.0 / r**3.0
        )
        < 10.0**-10.0
    ), "r2deriv does not behave as expected for spherical potentials"
    assert (
        numpy.fabs(
            pp.Rzderiv(R, z)
            - pp.r2deriv(R, z) * R * z / r**2.0
            - pp.rforce(R, z) * R * z / r**3.0
        )
        < 10.0**-10.0
    ), "r2deriv does not behave as expected for spherical potentials"
    assert (
        numpy.fabs(
            potential.evaluateR2derivs(potential.CompositePotential([pp]), R, z)
            - potential.evaluater2derivs(potential.CompositePotential([pp]), R, z)
            * (R / r) ** 2.0
            + potential.evaluaterforces(potential.CompositePotential([pp]), R, z)
            * z**2.0
            / r**3.0
        )
        < 10.0**-10.0
    ), "r2deriv does not behave as expected for spherical potentials"
    assert (
        numpy.fabs(
            potential.evaluatez2derivs(potential.CompositePotential([pp]), R, z)
            - potential.evaluater2derivs(potential.CompositePotential([pp]), R, z)
            * (z / r) ** 2.0
            + potential.evaluaterforces(potential.CompositePotential([pp]), R, z)
            * R**2.0
            / r**3.0
        )
        < 10.0**-10.0
    ), "r2deriv does not behave as expected for spherical potentials"
    assert (
        numpy.fabs(
            potential.evaluateRzderivs(potential.CompositePotential([pp]), R, z)
            - potential.evaluater2derivs(potential.CompositePotential([pp]), R, z)
            * R
            * z
            / r**2.0
            - potential.evaluaterforces(potential.CompositePotential([pp]), R, z)
            * R
            * z
            / r**3.0
        )
        < 10.0**-10.0
    ), "r2deriv does not behave as expected for spherical potentials"
    return None


# Check that the masses are calculated correctly for spherical potentials
def test_mass_spher():
    # PowerPotential close to Kepler should be very steep
    pp = potential.PowerSphericalPotential(amp=2.0, alpha=2.999)
    kp = potential.KeplerPotential(amp=2.0)
    assert (
        numpy.fabs(
            ((3.0 - 2.999) / (4.0 * numpy.pi) * pp.mass(10.0) - kp.mass(10.0))
            / kp.mass(10.0)
        )
        < 10.0**-2.0
    ), (
        "Mass for PowerSphericalPotential close to KeplerPotential is not close to KeplerPotential's mass"
    )
    pp = potential.PowerSphericalPotential(amp=2.0)
    # mass = amp x r^(3-alpha)
    tR = 1.0
    assert (
        numpy.fabs(
            potential.mass(pp, tR, forceint=True) - pp._amp * tR ** (3.0 - pp.alpha)
        )
        < 10.0**-10.0
    ), "Mass for PowerSphericalPotential not as expected"
    tR = 2.0
    assert (
        numpy.fabs(
            potential.mass(potential.CompositePotential([pp]), tR, forceint=True)
            - pp._amp * tR ** (3.0 - pp.alpha)
        )
        < 10.0**-10.0
    ), "Mass for PowerSphericalPotential not as expected"
    tR = 20.0
    assert (
        numpy.fabs(pp.mass(tR, forceint=True) - pp._amp * tR ** (3.0 - pp.alpha))
        < 10.0**-9.0
    ), "Mass for PowerSphericalPotential not as expected"
    # Test that for a cut-off potential, the mass far beyond the cut-off is
    # 2pi rc^(3-alpha) gamma(1.5-alpha/2)
    pp = potential.PowerSphericalPotentialwCutoff(amp=2.0)
    from scipy import special

    expecMass = (
        2.0
        * pp._amp
        * numpy.pi
        * pp.rc ** (3.0 - pp.alpha)
        * special.gamma(1.5 - pp.alpha / 2.0)
    )
    tR = 5.0
    assert (
        numpy.fabs((pp.mass(tR, forceint=True) - expecMass) / expecMass) < 10.0**-6.0
    ), "Mass of PowerSphericalPotentialwCutoff far beyond the cut-off not as expected"
    tR = 15.0
    assert (
        numpy.fabs((pp.mass(tR, forceint=True) - expecMass) / expecMass) < 10.0**-6.0
    ), "Mass of PowerSphericalPotentialwCutoff far beyond the cut-off not as expected"
    tR = 50.0
    assert (
        numpy.fabs((pp.mass(tR, forceint=True) - expecMass) / expecMass) < 10.0**-6.0
    ), "Mass of PowerSphericalPotentialwCutoff far beyond the cut-off not as expected"
    # Jaffe and Hernquist both have finite masses, NFW diverges logarithmically
    jp = potential.JaffePotential(amp=2.0, a=0.1)
    hp = potential.HernquistPotential(amp=2.0, a=0.1)
    np = potential.NFWPotential(amp=2.0, a=0.1)
    tR = 10.0
    # Limiting behavior
    jaffemass = jp._amp * (1.0 - jp.a / tR)
    hernmass = hp._amp / 2.0 * (1.0 - 2.0 * hp.a / tR)
    nfwmass = np._amp * (numpy.log(tR / np.a) - 1.0 + np.a / tR)
    assert (
        numpy.fabs((jp.mass(tR, forceint=True) - jaffemass) / jaffemass) < 10.0**-3.0
    ), "Limit mass for Jaffe potential not as expected"
    assert (
        numpy.fabs((hp.mass(tR, forceint=True) - hernmass) / hernmass) < 10.0**-3.0
    ), "Limit mass for Hernquist potential not as expected"
    assert numpy.fabs((np.mass(tR, forceint=True) - nfwmass) / nfwmass) < 10.0**-2.0, (
        "Limit mass for NFW potential not as expected"
    )
    tR = 200.0
    # Limiting behavior, add z, to test that too
    jaffemass = jp._amp * (1.0 - jp.a / tR)
    hernmass = hp._amp / 2.0 * (1.0 - 2.0 * hp.a / tR)
    nfwmass = np._amp * (numpy.log(tR / np.a) - 1.0 + np.a / tR)
    assert (
        numpy.fabs((jp.mass(tR, forceint=True) - jaffemass) / jaffemass) < 10.0**-6.0
    ), "Limit mass for Jaffe potential not as expected"
    assert (
        numpy.fabs((hp.mass(tR, forceint=True) - hernmass) / hernmass) < 10.0**-6.0
    ), "Limit mass for Jaffe potential not as expected"
    assert numpy.fabs((np.mass(tR, forceint=True) - nfwmass) / nfwmass) < 10.0**-4.0, (
        "Limit mass for NFW potential not as expected"
    )
    # Burkert as an example of a SphericalPotential
    bp = potential.BurkertPotential(amp=2.0, a=3.0)
    assert numpy.fabs(bp.mass(4.2, forceint=True) - bp.mass(4.2)) < 1e-6, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )
    return None


# Check that the masses are implemented correctly for spherical potentials
def test_mass_spher_analytic():
    # TwoPowerSphericalPotentials all have explicitly implemented masses
    dcp = potential.DehnenCoreSphericalPotential(amp=2.0)
    jp = potential.JaffePotential(amp=2.0)
    hp = potential.HernquistPotential(amp=2.0)
    np = potential.NFWPotential(amp=2.0)
    tp = potential.TwoPowerSphericalPotential(amp=2.0)
    dp = potential.DehnenSphericalPotential(amp=2.0)
    pp = potential.PlummerPotential(amp=2.0, b=1.3)
    tR = 2.0
    assert numpy.fabs(dcp.mass(tR, forceint=True) - dcp.mass(tR)) < 10.0**-10.0, (
        "Explicit mass does not agree with integral of the density for Dehnen Core potential"
    )
    assert numpy.fabs(jp.mass(tR, forceint=True) - jp.mass(tR)) < 10.0**-10.0, (
        "Explicit mass does not agree with integral of the density for Jaffe potential"
    )
    assert numpy.fabs(hp.mass(tR, forceint=True) - hp.mass(tR)) < 10.0**-10.0, (
        "Explicit mass does not agree with integral of the density for Hernquist potential"
    )
    assert numpy.fabs(np.mass(tR, forceint=True) - np.mass(tR)) < 10.0**-10.0, (
        "Explicit mass does not agree with integral of the density for NFW potential"
    )
    assert numpy.fabs(tp.mass(tR, forceint=True) - tp.mass(tR)) < 10.0**-10.0, (
        "Explicit mass does not agree with integral of the density for TwoPowerSpherical potential"
    )
    assert numpy.fabs(dp.mass(tR, forceint=True) - dp.mass(tR)) < 10.0**-10.0, (
        "Explicit mass does not agree with integral of the density for DehnenSphericalPotential potential, for not z is None"
    )
    assert numpy.fabs(pp.mass(tR, forceint=True) - pp.mass(tR)) < 10.0**-10.0, (
        "Explicit mass does not agree with integral of the density for Plummer potential"
    )
    return None


# Check that the masses within (0,R) and (-z,z) are calculated correctly for spherical potentials
def test_mass_spher_z():
    from scipy import integrate

    def sphermass(pot, R, z):
        return (
            4.0
            * numpy.pi
            * integrate.dblquad(
                lambda rp, zp: rp * potential.evaluateDensities(pot, rp, 0.0, phi=0.0),
                0.0,
                z,
                lambda z: z,
                lambda z: numpy.sqrt(R**2.0 + z**2.0),
            )[0]
        )

    # TwoPowerSphericalPotential
    tp = potential.TwoPowerSphericalPotential(amp=2.0)
    assert numpy.fabs(tp.mass(4.2, 1.3) - sphermass(tp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # DehnenSphericalPotential
    dp = potential.DehnenSphericalPotential(amp=2.0)
    assert numpy.fabs(dp.mass(4.2, 1.3) - sphermass(dp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # PlummerPotential
    pp = potential.PlummerPotential(amp=2.0, b=1.3)
    assert numpy.fabs(pp.mass(4.2, 1.3) - sphermass(pp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # DehnenCoreSphericalPotential
    dcp = potential.DehnenCoreSphericalPotential(amp=2.0)
    assert numpy.fabs(dcp.mass(4.2, 1.3) - sphermass(dcp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # JaffePotential
    jp = potential.JaffePotential(amp=2.0)
    assert numpy.fabs(jp.mass(4.2, 1.3) - sphermass(jp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # HernquistPotential
    hp = potential.HernquistPotential(amp=2.0)
    assert numpy.fabs(hp.mass(4.2, 1.3) - sphermass(hp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # NFWPotential
    np = potential.NFWPotential(amp=2.0)
    assert numpy.fabs(np.mass(4.2, 1.3) - sphermass(np, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # ExpTruncNFWPotential
    etnp = potential.ExpTruncNFWPotential(amp=2.0)
    assert numpy.fabs(etnp.mass(4.2, 1.3) - sphermass(etnp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # SCF version of HernquistPotential
    hp = potential.SCFPotential.from_density(
        potential.HernquistPotential(amp=2.0), 1, 0, 1.0, symmetry="spherical"
    )
    assert numpy.fabs(hp.mass(4.2, 1.3) - sphermass(hp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # AnySphericalPotential version of HernquistPotential
    hp = potential.AnySphericalPotential(
        dens=lambda r: potential.HernquistPotential(amp=2.0).dens(r, 0.0),
    )
    assert numpy.fabs(hp.mass(4.2, 1.3) - sphermass(hp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # TwoPowerTriaxialPotential that is actually spherical
    ttp = potential.TwoPowerTriaxialPotential(amp=2.0, a=1.0, b=1.0, c=1.0)
    assert numpy.fabs(ttp.mass(4.2, 1.3) - sphermass(ttp, 4.2, 1.3)) < 1e-5, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # TriaxialHernquistPotential that is actually spherical
    thp = potential.TriaxialHernquistPotential(amp=2.0, a=1.0, b=1.0, c=1.0)
    assert numpy.fabs(thp.mass(4.2, 1.3) - sphermass(thp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # TriaxialJaffe potential that is actually spherical
    tjp = potential.TriaxialJaffePotential(amp=2.0, a=1.0, b=1.0, c=1.0)
    assert numpy.fabs(tjp.mass(4.2, 1.3) - sphermass(tjp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # TriaxialNFW potential that is actually spherical
    tnp = potential.TriaxialNFWPotential(amp=2.0, a=1.0, b=1.0, c=1.0)
    assert numpy.fabs(tnp.mass(4.2, 1.3) - sphermass(tnp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # PerfectEllipsoidPotential that is actually spherical
    pep = potential.PerfectEllipsoidPotential(amp=2.0, a=1.0, b=1.0, c=1.0)
    assert numpy.fabs(pep.mass(4.2, 1.3) - sphermass(pep, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # TriaxialGaussian potential that is actually spherical
    tgp = potential.TriaxialGaussianPotential(amp=2.0, sigma=1.0, b=1.0, c=1.0)
    assert numpy.fabs(tgp.mass(4.2, 1.3) - sphermass(tgp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    # Dummy EllipsoidalPotential for testing the general approach
    from galpy.potential.EllipsoidalPotential import EllipsoidalPotential

    class dummy(EllipsoidalPotential):
        def __init__(
            self,
            amp=1.0,
            b=1.0,
            c=1.0,
            zvec=None,
            pa=None,
            glorder=50,
            normalize=False,
            ro=None,
            vo=None,
        ):
            EllipsoidalPotential.__init__(
                self, amp=amp, b=b, c=c, zvec=zvec, pa=pa, glorder=glorder, ro=ro, vo=vo
            )
            return None

        def _mdens(self, m):
            return m**-2.0

    dp = dummy(amp=2.0, b=1.0, c=1.0)
    r = 1.9
    assert numpy.fabs(dp.mass(4.2, 1.3) - sphermass(dp, 4.2, 1.3)) < 1e-10, (
        "2D Mass computed with Potentials's general implementation incorrect for spherical potential"
    )

    return None


# Check that the masses are calculated correctly for axisymmetric potentials
def test_mass_axi():
    # For Miyamoto-Nagai, we know that mass integrated over everything should be equal to amp, so
    mp = potential.MiyamotoNagaiPotential(amp=1.0)
    assert numpy.fabs(mp.mass(200.0, 20.0) - 1.0) < 0.01, (
        "Total mass of Miyamoto-Nagai potential w/ amp=1 is not equal to 1"
    )
    # Also spherical
    assert numpy.fabs(mp.mass(200.0) - 1.0) < 0.01, (
        "Total mass of Miyamoto-Nagai potential w/ amp=1 is not equal to 1"
    )
    # For a double-exponential disk potential, the
    # mass(R,z) = amp x hR^2 x hz x (1-(1+R/hR)xe^(-R/hR)) x (1-e^(-Z/hz)
    dp = potential.DoubleExponentialDiskPotential(amp=2.0)

    def dblexpmass(r, z, dp):
        return (
            4.0
            * numpy.pi
            * dp._amp
            * dp._hr**2.0
            * dp._hz
            * (1.0 - (1.0 + r / dp._hr) * numpy.exp(-r / dp._hr))
            * (1.0 - numpy.exp(-z / dp._hz))
        )

    tR, tz = 0.01, 0.01
    assert numpy.fabs(dp.mass(tR, tz, forceint=True) - dblexpmass(tR, tz, dp)) < 5e-8, (
        "Mass for DoubleExponentialDiskPotential incorrect"
    )
    tR, tz = 0.1, 0.05
    assert numpy.fabs(dp.mass(tR, tz, forceint=True) - dblexpmass(tR, tz, dp)) < 3e-7, (
        "Mass for DoubleExponentialDiskPotential incorrect"
    )
    tR, tz = 1.0, 0.1
    assert numpy.fabs(dp.mass(tR, tz, forceint=True) - dblexpmass(tR, tz, dp)) < 1e-6, (
        "Mass for DoubleExponentialDiskPotential incorrect"
    )
    tR, tz = 5.0, 0.1
    assert (
        numpy.fabs(
            (dp.mass(tR, tz, forceint=True) - dblexpmass(tR, tz, dp))
            / dblexpmass(tR, tz, dp)
        )
        < 10.0**-5.0
    ), "Mass for DoubleExponentialDiskPotential incorrect"
    tR, tz = 5.0, 1.0
    assert (
        numpy.fabs(
            (dp.mass(tR, tz, forceint=True) - dblexpmass(tR, tz, dp))
            / dblexpmass(tR, tz, dp)
        )
        < 10.0**-5.0
    ), "Mass for DoubleExponentialDiskPotential incorrect"
    # Razor thin disk
    rp = potential.RazorThinExponentialDiskPotential(amp=2.0)

    def razexpmass(r, z, dp):
        return (
            2.0
            * numpy.pi
            * rp._amp
            * rp._hr**2.0
            * (1.0 - (1.0 + r / rp._hr) * numpy.exp(-r / rp._hr))
        )

    tR, tz = 0.01, 0.01
    assert (
        numpy.fabs((rp.mass(tR, tz) - razexpmass(tR, tz, rp)) / razexpmass(tR, tz, rp))
        < 10.0**-10.0
    ), "Mass for RazorThinExponentialDiskPotential incorrect"
    tR, tz = 0.1, 0.05
    assert (
        numpy.fabs((rp.mass(tR, tz) - razexpmass(tR, tz, rp)) / razexpmass(tR, tz, rp))
        < 10.0**-10.0
    ), "Mass for RazorThinExponentialDiskPotential incorrect"
    tR, tz = 1.0, 0.1
    assert (
        numpy.fabs((rp.mass(tR, tz) - razexpmass(tR, tz, rp)) / razexpmass(tR, tz, rp))
        < 10.0**-10.0
    ), "Mass for RazorThinExponentialDiskPotential incorrect"
    tR, tz = 5.0, 0.1
    assert (
        numpy.fabs((rp.mass(tR, tz) - razexpmass(tR, tz, rp)) / razexpmass(tR, tz, rp))
        < 10.0**-10.0
    ), "Mass for RazorThinExponentialDiskPotential incorrect"
    tR, tz = 5.0, 1.0
    assert (
        numpy.fabs((rp.mass(tR, tz) - razexpmass(tR, tz, rp)) / razexpmass(tR, tz, rp))
        < 10.0**-10.0
    ), "Mass for RazorThinExponentialDiskPotential incorrect"
    # Kuzmin disk, amp = mass
    kp = potential.KuzminDiskPotential(amp=2.0, a=3.0)
    assert numpy.fabs(kp.mass(1000.0, 20.0) - 2.0) < 1e-2, (
        "Mass for KuzminDiskPotential incorrect"
    )
    assert numpy.fabs(kp.mass(1000.0) - 2.0) < 1e-2, (
        "Mass for KuzminDiskPotential incorrect"
    )
    # Test that nonAxi raises error
    from galpy.orbit import Orbit

    mop = potential.MovingObjectPotential(Orbit([1.0, 0.1, 1.1, 0.1, 0.0, 0.0]))
    with pytest.raises(NotImplementedError) as excinfo:
        mop.mass(1.0, 0.0)
    # also for lists
    with pytest.raises(NotImplementedError) as excinfo:
        potential.mass(mop, 1.0, 0.0)
    with pytest.raises(NotImplementedError) as excinfo:
        potential.mass(potential.CompositePotential([mop]), 1.0, 0.0)
    return None


# Test that axisymmetric masses are correctly returned for negative z (issue #555)
# they should just be the same as those for positive z
def test_mass_axi_negz():
    # Example from @sferrone in issue #555
    R = 1.6303380979868902
    z = 1.2732319411637634
    assert (
        numpy.fabs(
            potential.mass(potential.MWPotential2014, R, z)
            - potential.mass(potential.MWPotential2014, R, -z)
        )
        < 1e-10
    ), "Axisymmetric mass for negative z is not the same as for positive z"
    return None


# Check that the masses are calculated correctly for spheroidal potentials
def test_mass_spheroidal():
    # PerfectEllipsoidPotential: total mass is amp, no matter what the axis ratio
    pep = potential.PerfectEllipsoidPotential(amp=2.0, a=3.0, b=1.3, c=1.9)
    assert numpy.fabs(pep.mass(1000.0) - 2.0) < 1e-2, (
        "Total mass for PerfectEllipsoidPotential is incorrect"
    )
    pep = potential.PerfectEllipsoidPotential(amp=2.0, a=3.0, b=1.0, c=1.9)
    assert numpy.fabs(pep.mass(1000.0) - 2.0) < 1e-2, (
        "Total mass for PerfectEllipsoidPotential is incorrect"
    )
    pep = potential.PerfectEllipsoidPotential(amp=2.0, a=3.0, b=1.0, c=1.0)
    assert numpy.fabs(pep.mass(1000.0) - 2.0) < 1e-2, (
        "Total mass for PerfectEllipsoidPotential is incorrect"
    )
    pep = potential.PerfectEllipsoidPotential(amp=2.0, a=3.0, b=0.7, c=0.5)
    assert numpy.fabs(pep.mass(1000.0) - 2.0) < 1e-2, (
        "Total mass for PerfectEllipsoidPotential is incorrect"
    )
    # For TwoPowerTriaxial, the masses should be bxc times that for the spherical version
    b = 0.7
    c = 0.5
    tpp = potential.TriaxialJaffePotential(amp=2.0, a=3.0, b=b, c=c)
    sp = potential.JaffePotential(amp=2.0, a=3.0)
    assert numpy.fabs(tpp.mass(1.3) / b / c - sp.mass(1.3)) < 1e-6, (
        "TwoPowerTriaxialPotential mass incorrect"
    )
    tpp = potential.TriaxialHernquistPotential(amp=2.0, a=3.0, b=b, c=c)
    sp = potential.HernquistPotential(amp=2.0, a=3.0)
    assert numpy.fabs(tpp.mass(1.3) / b / c - sp.mass(1.3)) < 1e-6, (
        "TwoPowerTriaxialPotential mass incorrect"
    )
    tpp = potential.TriaxialNFWPotential(amp=2.0, a=3.0, b=b, c=c)
    sp = potential.NFWPotential(amp=2.0, a=3.0)
    assert numpy.fabs(tpp.mass(1.3) / b / c - sp.mass(1.3)) < 1e-6, (
        "TwoPowerTriaxialPotential mass incorrect"
    )
    tpp = potential.TwoPowerTriaxialPotential(
        amp=2.0, a=3.0, b=b, c=c, alpha=1.1, beta=4.1
    )
    sp = potential.TwoPowerSphericalPotential(amp=2.0, a=3.0, alpha=1.1, beta=4.1)
    assert numpy.fabs(tpp.mass(1.3) / b / c - sp.mass(1.3)) < 1e-6, (
        "TwoPowerTriaxialPotential mass incorrect"
    )
    # For TriaxialGaussianPotential, total mass is amp, no matter b/c
    pep = potential.TriaxialGaussianPotential(amp=2.0, sigma=3.0, b=1.3, c=1.9)
    assert numpy.fabs(pep.mass(1000.0) - 2.0) < 1e-2, (
        "Total mass for TriaxialGaussianPotential is incorrect"
    )
    pep = potential.TriaxialGaussianPotential(amp=2.0, sigma=3.0, b=1.0, c=1.9)
    assert numpy.fabs(pep.mass(1000.0) - 2.0) < 1e-2, (
        "Total mass for TriaxialGaussianPotential is incorrect"
    )
    pep = potential.TriaxialGaussianPotential(amp=2.0, sigma=3.0, b=1.0, c=1.0)
    assert numpy.fabs(pep.mass(1000.0) - 2.0) < 1e-2, (
        "Total mass for TriaxialGaussianPotential is incorrect"
    )
    pep = potential.TriaxialGaussianPotential(amp=2.0, sigma=3.0, b=0.7, c=0.5)
    assert numpy.fabs(pep.mass(1000.0) - 2.0) < 1e-2, (
        "Total mass for TriaxialGaussianPotential is incorrect"
    )

    # Dummy EllipsoidalPotential for testing the general approach
    from galpy.potential.EllipsoidalPotential import EllipsoidalPotential

    class dummy(EllipsoidalPotential):
        def __init__(
            self,
            amp=1.0,
            b=1.0,
            c=1.0,
            zvec=None,
            pa=None,
            glorder=50,
            normalize=False,
            ro=None,
            vo=None,
        ):
            EllipsoidalPotential.__init__(
                self, amp=amp, b=b, c=c, zvec=zvec, pa=pa, glorder=glorder, ro=ro, vo=vo
            )
            return None

        def _mdens(self, m):
            return m**-2.0

    b = 1.2
    c = 1.7
    dp = dummy(amp=2.0, b=b, c=c)
    r = 1.9
    assert numpy.fabs(dp.mass(r) / b / c - 4.0 * numpy.pi * 2.0 * r) < 1e-6, (
        "General potential.EllipsoidalPotential mass incorrect"
    )
    r = 3.9
    assert numpy.fabs(dp.mass(r) / b / c - 4.0 * numpy.pi * 2.0 * r) < 1e-6, (
        "General potential.EllipsoidalPotential mass incorrect"
    )
    return None


# Check that toVertical and toPlanar work
@pytest.mark.parametrize("potname", _TOVERTICAL_TOPLANAR_POTS)
def test_toVertical_toPlanar(potname):
    p = potname
    if True:
        # Setup instance of potential
        try:
            tclass = getattr(potential, p)
        except AttributeError:
            tclass = getattr(sys.modules[__name__], p)
        tp = tclass()
        if not hasattr(tp, "normalize"):
            pytest.skip("no normalize")  # skip these
        tp.normalize(1.0)
        if isinstance(tp, potential.linearPotential) or isinstance(
            tp, potential.planarPotential
        ):
            pytest.skip("already linear/planar")
        tpp = tp.toPlanar()
        assert isinstance(tpp, potential.planarPotential), (
            "Conversion into planar potential of potential %s fails" % p
        )
        tlp = tp.toVertical(1.0, phi=2.0)
        assert isinstance(tlp, potential.linearPotential), (
            "Conversion into linear potential of potential %s fails" % p
        )


def test_RZToplanarPotential():
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    plp = potential.RZToplanarPotential(lp)
    assert isinstance(plp, potential.planarPotential), (
        "Running an RZPotential through RZToplanarPotential does not produce a planarPotential"
    )
    # Check that a planarPotential through RZToplanarPotential is still planar
    pplp = potential.RZToplanarPotential(plp)
    assert isinstance(pplp, potential.planarPotential), (
        "Running a planarPotential through RZToplanarPotential does not produce a planarPotential"
    )
    # Check that a combination with a mix of planar and 3D potentials produces list of planar
    ppplp = potential.RZToplanarPotential(lp + plp)
    for p in ppplp:
        assert isinstance(p, potential.planarPotential), (
            "Running a list with a mix of planar and 3D potentials through RZToPlanarPotential does not produce a list of planar potentials"
        )
    # Check that giving an object that is not a list or Potential instance produces an error
    with pytest.raises(potential.PotentialError) as excinfo:
        plp = potential.RZToplanarPotential("something else")
    # Check that a list raises a TypeError (lists of potentials are no longer supported)
    with pytest.raises(TypeError, match="Lists of potentials"):
        plp = potential.RZToplanarPotential([3, 4, 45])
    with pytest.raises(TypeError, match="Lists of potentials"):
        plp = potential.RZToplanarPotential([lp, 3, 4, 45])
    # Check that using a non-axisymmetric potential gives an error
    lpna = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9, b=0.8)
    with pytest.raises(potential.PotentialError) as excinfo:
        plp = potential.RZToplanarPotential(lpna)
    with pytest.raises(potential.PotentialError) as excinfo:
        plp = potential.RZToplanarPotential(potential.CompositePotential([lpna]))
    # Check that giving potential.ChandrasekharDynamicalFrictionForce
    # gives an error
    pp = potential.PlummerPotential(amp=1.12, b=2.0)
    cdfc = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.01, const_lnLambda=8.0, dens=pp, sigmar=lambda r: 1.0 / numpy.sqrt(2.0)
    )
    with pytest.raises(NotImplementedError) as excinfo:
        plp = potential.RZToplanarPotential(pp + cdfc)
    with pytest.raises(NotImplementedError) as excinfo:
        plp = potential.RZToplanarPotential(cdfc)
    return None


def test_toPlanarPotential():
    tnp = potential.TriaxialNFWPotential(normalize=1.0, b=0.5)
    ptnp = potential.toPlanarPotential(tnp)
    assert isinstance(ptnp, potential.planarPotential), (
        "Running a non-axisymmetric Potential through toPlanarPotential does not produce a planarPotential"
    )
    # Also for list
    ptnp = potential.toPlanarPotential(potential.CompositePotential([tnp]))
    assert isinstance(ptnp[0], potential.planarPotential), (
        "Running a non-axisymmetric Potential through toPlanarPotential does not produce a planarPotential"
    )
    # Check that a planarPotential through toPlanarPotential is still planar
    pptnp = potential.toPlanarPotential(tnp)
    assert isinstance(pptnp, potential.planarPotential), (
        "Running a planarPotential through toPlanarPotential does not produce a planarPotential"
    )
    # Check that running potential.NonInertialFrameforce through works
    nip = potential.NonInertialFrameForce(Omega=numpy.array([0.0, 1.0, 0.0]))
    assert isinstance(potential.toPlanarPotential(nip), potential.planarForce), (
        "Running a potential.NonInertialFrameForce through toPlanarPotential does not produce a planarDissipativeForce"
    )

    try:
        ptnp = potential.toPlanarPotential("something else")
    except potential.PotentialError:
        pass
    else:
        raise AssertionError(
            "Using toPlanarPotential with a string rather than an Potential or a planarPotential did not raise PotentialError"
        )
    # Check that a list raises a TypeError (lists of potentials are no longer supported)
    with pytest.raises(TypeError, match="Lists of potentials"):
        plp = potential.toPlanarPotential([3, 4, 45])
    return None


def test_RZToverticalPotential():
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    plp = potential.RZToverticalPotential(lp, 1.2)
    assert isinstance(plp, potential.linearPotential), (
        "Running an RZPotential through RZToverticalPotential does not produce a linearPotential"
    )
    # Check that a verticalPotential through RZToverticalPotential is still vertical
    pplp = potential.RZToverticalPotential(plp, 1.2)
    assert isinstance(pplp, potential.linearPotential), (
        "Running a linearPotential through RZToverticalPotential does not produce a linearPotential"
    )
    # Also for list
    pplp = potential.RZToverticalPotential(
        potential.linearCompositePotential([plp]), 1.2
    )
    assert isinstance(pplp[0], potential.linearPotential), (
        "Running a linearPotential through RZToverticalPotential does not produce a linearPotential"
    )
    # Check that giving an object that is not a list or Potential instance produces an error
    with pytest.raises(potential.PotentialError) as excinfo:
        plp = potential.RZToverticalPotential("something else", 1.2)
    # Check that a list raises a TypeError (lists of potentials are no longer supported)
    with pytest.raises(TypeError, match="Lists of potentials"):
        plp = potential.RZToverticalPotential([3, 4, 45], 1.2)
    with pytest.raises(TypeError, match="Lists of potentials"):
        plp = potential.RZToverticalPotential([lp, 3, 4, 45], 1.2)
    # Check that giving a planarPotential gives an error
    with pytest.raises(potential.PotentialError) as excinfo:
        plp = potential.RZToverticalPotential(lp.toPlanar(), 1.2)
    # Check that giving a list of planarPotential gives an error
    with pytest.raises(potential.PotentialError) as excinfo:
        plp = potential.RZToverticalPotential(
            potential.planarCompositePotential([lp.toPlanar()]), 1.2
        )
    # Check that using a non-axisymmetric potential gives an error
    lpna = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9, b=0.8)
    with pytest.raises(potential.PotentialError) as excinfo:
        plp = potential.RZToverticalPotential(lpna, 1.2)
    with pytest.raises(potential.PotentialError) as excinfo:
        plp = potential.RZToverticalPotential(potential.CompositePotential([lpna]), 1.2)
    # Check that giving potential.ChandrasekharDynamicalFrictionForce
    # gives an error
    pp = potential.PlummerPotential(amp=1.12, b=2.0)
    cdfc = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.01, const_lnLambda=8.0, dens=pp, sigmar=lambda r: 1.0 / numpy.sqrt(2.0)
    )
    with pytest.raises(NotImplementedError) as excinfo:
        plp = potential.RZToverticalPotential(pp + cdfc, 1.2)
    with pytest.raises(NotImplementedError) as excinfo:
        plp = potential.RZToverticalPotential(cdfc, 1.2)
    return None


def test_toVerticalPotential():
    tnp = potential.TriaxialNFWPotential(normalize=1.0, b=0.5)
    ptnp = potential.toVerticalPotential(tnp, 1.2, phi=0.8)
    assert isinstance(ptnp, potential.linearPotential), (
        "Running a non-axisymmetric Potential through toVerticalPotential does not produce a linearPotential"
    )
    # Also for combination
    ptnp = potential.toVerticalPotential(
        potential.CompositePotential([tnp]), 1.2, phi=0.8
    )
    assert isinstance(ptnp[0], potential.linearPotential), (
        "Running a non-axisymmetric Potential through toVerticalPotential does not produce a linearPotential"
    )
    # Check that a linearPotential through toVerticalPotential is still vertical
    ptnp = potential.toVerticalPotential(tnp, 1.2, phi=0.8)
    pptnp = potential.toVerticalPotential(ptnp, 1.2, phi=0.8)
    assert isinstance(pptnp, potential.linearPotential), (
        "Running a linearPotential through toVerticalPotential does not produce a linearPotential"
    )
    # also for list
    pptnp = potential.toVerticalPotential(
        potential.linearCompositePotential([ptnp]), 1.2, phi=0.8
    )
    assert isinstance(pptnp[0], potential.linearPotential), (
        "Running a linearPotential through toVerticalPotential does not produce a linearPotential"
    )
    try:
        ptnp = potential.toVerticalPotential("something else", 1.2, phi=0.8)
    except potential.PotentialError:
        pass
    else:
        raise AssertionError(
            "Using toVerticalPotential with a string rather than an Potential or a linearPotential did not raise PotentialError"
        )
    # Check that giving a planarPotential gives an error
    with pytest.raises(potential.PotentialError) as excinfo:
        plp = potential.toVerticalPotential(tnp.toPlanar(), 1.2, phi=0.8)
    # Check that giving a combination of planarPotentials gives an error
    with pytest.raises(potential.PotentialError) as excinfo:
        plp = potential.toVerticalPotential(
            potential.planarCompositePotential([tnp.toPlanar()]), 1.2, phi=0.8
        )
    # Check that a list raises a TypeError (lists of potentials are no longer supported)
    with pytest.raises(TypeError, match="Lists of potentials"):
        plp = potential.toVerticalPotential([3, 4, 45], 1.2)
    # Check that giving potential.ChandrasekharDynamicalFrictionForce
    # gives an error
    pp = potential.PlummerPotential(amp=1.12, b=2.0)
    cdfc = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.01, const_lnLambda=8.0, dens=pp, sigmar=lambda r: 1.0 / numpy.sqrt(2.0)
    )
    with pytest.raises(NotImplementedError) as excinfo:
        plp = potential.toVerticalPotential(pp + cdfc, 1.2, phi=0.8)
    with pytest.raises(NotImplementedError) as excinfo:
        plp = potential.toVerticalPotential(cdfc, 1.2, phi=0.8)
    # Check that running a non-axisymmetric potential through toVertical w/o
    # phi gives an error
    with pytest.raises(potential.PotentialError) as excinfo:
        ptnp = potential.toVerticalPotential(tnp, 1.2)
    return None


# Sanity check the derivative of the rotation curve and the frequencies in the plane
def test_dvcircdR_omegac_epifreq_rl_vesc():
    # Derivative of rotation curve
    # LogarithmicHaloPotential: rotation everywhere flat
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    assert lp.dvcircdR(1.0) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHaloPotential's rotation curve is not flat at R=1"
    )
    assert lp.dvcircdR(0.5) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHaloPotential's rotation curve is not flat at R=0.5"
    )
    assert lp.dvcircdR(2.0) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHaloPotential's rotation curve is not flat at R=2"
    )
    # Kepler potential, vc = vc_0(R/R0)^-0.5 -> dvcdR= -0.5 vc_0 (R/R0)**-1.5
    kp = potential.KeplerPotential(normalize=1.0)
    assert (kp.dvcircdR(1.0) + 0.5) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's rotation curve is not what it should be at R=1"
    )
    assert (kp.dvcircdR(0.5) + 0.5**-0.5) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's rotation curve is not what it should be at R=0.5"
    )
    assert (kp.dvcircdR(2.0) + 0.5**2.5) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's rotation curve is not what it should be at R=2"
    )
    # Rotational frequency
    assert (lp.omegac(1.0) - 1.0) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHalo's rotational frequency is off at R=1"
    )
    assert (lp.omegac(0.5) - 2.0) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHalo's rotational frequency is off at R=0.5"
    )
    assert (lp.omegac(2.0) - 0.5) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHalo's rotational frequency is off at R=2"
    )
    assert (lp.toPlanar().omegac(2.0) - 0.5) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHalo's rotational frequency is off at R=2 through planarPotential"
    )
    # Epicycle frequency, flat rotation curve
    assert (lp.epifreq(1.0) - numpy.sqrt(2.0) * lp.omegac(1.0)) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHalo's epicycle and rotational frequency are inconsistent with kappa = sqrt(2) Omega at R=1"
    )
    assert (lp.epifreq(0.5) - numpy.sqrt(2.0) * lp.omegac(0.5)) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHalo's epicycle and rotational frequency are inconsistent with kappa = sqrt(2) Omega at R=0.5"
    )
    assert (lp.epifreq(2.0) - numpy.sqrt(2.0) * lp.omegac(2.0)) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHalo's epicycle and rotational frequency are inconsistent with kappa = sqrt(2) Omega at R=2"
    )
    assert (
        lp.toPlanar().epifreq(2.0) - numpy.sqrt(2.0) * lp.omegac(2.0)
    ) ** 2.0 < 10.0**-16.0, (
        "LogarithmicHalo's epicycle and rotational frequency are inconsistent with kappa = sqrt(2) Omega at R=, through planar2"
    )
    # Epicycle frequency, Kepler
    assert (kp.epifreq(1.0) - kp.omegac(1.0)) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's epicycle and rotational frequency are inconsistent with kappa = Omega at R=1"
    )
    assert (kp.epifreq(0.5) - kp.omegac(0.5)) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's epicycle and rotational frequency are inconsistent with kappa = Omega at R=0.5"
    )
    assert (kp.epifreq(2.0) - kp.omegac(2.0)) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's epicycle and rotational frequency are inconsistent with kappa = Omega at R=2"
    )
    # Check radius of circular orbit, Kepler
    assert (kp.rl(1.0) - 1.0) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's radius of a circular orbit is wrong at Lz=1."
    )
    assert (kp.rl(0.5) - 1.0 / 4.0) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's radius of a circular orbit is wrong at Lz=0.5"
    )
    assert (kp.rl(2.0) - 4.0) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's radius of a circular orbit is wrong at Lz=2."
    )
    # Check radius of circular orbit, PowerSphericalPotential with close-to-flat rotation curve
    pp = potential.PowerSphericalPotential(alpha=1.8, normalize=1.0)
    assert (pp.rl(1.0) - 1.0) ** 2.0 < 10.0**-16.0, (
        "PowerSphericalPotential's radius of a circular orbit is wrong at Lz=1."
    )
    assert (pp.rl(0.5) - 0.5 ** (10.0 / 11.0)) ** 2.0 < 10.0**-16.0, (
        "PowerSphericalPotential's radius of a circular orbit is wrong at Lz=0.5"
    )
    assert (pp.rl(2.0) - 2.0 ** (10.0 / 11.0)) ** 2.0 < 10.0**-16.0, (
        "PowerSphericalPotential's radius of a circular orbit is wrong at Lz=2."
    )
    # Check radius of circular orbit, PowerSphericalPotential with steeper rotation curve
    pp = potential.PowerSphericalPotential(alpha=0.5, normalize=1.0)
    assert (pp.rl(1.0) - 1.0) ** 2.0 < 10.0**-16.0, (
        "PowerSphericalPotential's radius of a circular orbit is wrong at Lz=1."
    )
    assert (pp.rl(0.0625) - 0.0625 ** (4.0 / 7.0)) ** 2.0 < 10.0**-16.0, (
        "PowerSphericalPotential's radius of a circular orbit is wrong at Lz=0.0625"
    )
    assert (pp.rl(16.0) - 16.0 ** (4.0 / 7.0)) ** 2.0 < 10.0**-16.0, (
        "PowerSphericalPotential's radius of a circular orbit is wrong at Lz=16."
    )
    # Check radius in MWPotential2014 at very small lz, to test small lz behavior
    lz = 0.000001
    assert (
        numpy.fabs(
            potential.vcirc(
                potential.MWPotential2014, potential.rl(potential.MWPotential2014, lz)
            )
            * potential.rl(potential.MWPotential2014, lz)
            - lz
        )
        < 1e-12
    ), (
        "Radius of circular orbit at small Lz in MWPotential2014 does not work as expected"
    )
    # Escape velocity of Kepler potential
    assert (kp.vesc(1.0) ** 2.0 - 2.0) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's escape velocity is wrong at R=1"
    )
    assert (kp.vesc(0.5) ** 2.0 - 2.0 * kp.vcirc(0.5) ** 2.0) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's escape velocity is wrong at R=0.5"
    )
    assert (kp.vesc(2.0) ** 2.0 - 2.0 * kp.vcirc(2.0) ** 2.0) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's escape velocity is wrong at R=2"
    )
    assert (
        kp.toPlanar().vesc(2.0) ** 2.0 - 2.0 * kp.vcirc(2.0) ** 2.0
    ) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's escape velocity is wrong at R=2, through planar"
    )
    # W/ different interface
    assert (kp.vcirc(1.0) - potential.vcirc(kp, 1.0)) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's circular velocity does not agree between kp.vcirc and vcirc(kp)"
    )
    assert (kp.vcirc(1.0) - potential.vcirc(kp.toPlanar(), 1.0)) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's circular velocity does not agree between kp.vcirc and vcirc(kp.toPlanar)"
    )
    assert (kp.vesc(1.0) - potential.vesc(kp, 1.0)) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's escape velocity does not agree between kp.vesc and vesc(kp)"
    )
    assert (kp.vesc(1.0) - potential.vesc(kp.toPlanar(), 1.0)) ** 2.0 < 10.0**-16.0, (
        "KeplerPotential's escape velocity does not agree between kp.vesc and vesc(kp.toPlanar)"
    )
    return None


def test_rl_array():
    # An array of lz is solved for all elements at once, to machine precision
    # (relative). Kepler: rl = lz^2; the bracket has to grow (large lz) and
    # shrink (rl < 1e-5)
    from galpy.potential import MWPotential2014, rl

    kp = potential.KeplerPotential(normalize=1.0)
    lzs = numpy.array([1e-6, 1e-4, 2e-3, -0.5, 1.0, 3.0, -30.0, 100.0])
    numpy.testing.assert_allclose(rl(kp, lzs), lzs**2.0, rtol=1e-14, atol=0.0)
    # and agrees with the scalar solve to brentq's (absolute) tolerance
    lzs = numpy.array([0.01, 0.3, -1.0, 2.5, 12.0])
    numpy.testing.assert_allclose(
        rl(MWPotential2014, lzs),
        [rl(MWPotential2014, lz) for lz in lzs],
        rtol=0.0,
        atol=1e-11,
    )
    return None


def test_vcirc_phi_axi():
    # Test that giving phi to vcirc for an axisymmetric potential doesn't
    # affect the answer
    kp = potential.KeplerPotential(normalize=1.0)
    phis = numpy.linspace(0.0, numpy.pi, 101)
    vcs = numpy.array([kp.vcirc(1.0, phi) for phi in phis])
    assert numpy.all(numpy.fabs(vcs - 1.0) < 10.0**-8.0), (
        "Setting phi= in vcirc for axisymmetric potential gives different answers for different phi"
    )
    # One at a different radius
    R = 0.5
    vcs = numpy.array([kp.vcirc(R, phi) for phi in phis])
    assert numpy.all(numpy.fabs(vcs - as_numpy(kp.vcirc(R))) < 10.0**-8.0), (
        "Setting phi= in vcirc for axisymmetric potential gives different answers for different phi"
    )
    return None


def test_vcirc_phi_nonaxi():
    # Test that giving phi to vcirc for a non-axisymmetric potential does
    # affect the answer
    tnp = potential.TriaxialNFWPotential(b=0.4, normalize=1.0)
    # limited phi range
    phis = numpy.linspace(numpy.pi / 5.0, numpy.pi / 2.0, 5)
    vcs = numpy.array([tnp.vcirc(1.0, phi) for phi in phis])
    assert numpy.all(numpy.fabs(vcs - 1.0) > 0.01), (
        "Setting phi= in vcirc for axisymmetric potential does not give different answers for different phi"
    )
    # One at a different radius
    R = 0.5
    vcs = numpy.array([tnp.vcirc(R, phi) for phi in phis])
    assert numpy.all(numpy.fabs(vcs - as_numpy(tnp.vcirc(R, phi=0.0))) > 0.01), (
        "Setting phi= in vcirc for axisymmetric potential does not give different answers for different phi"
    )
    return None


def test_vcirc_vesc_special():
    # Test some special cases of vcirc and vesc
    dp = potential.EllipticalDiskPotential()
    try:
        potential.plotRotcurve(potential.planarCompositePotential([dp]))
    except (AttributeError, potential.PotentialError):  # should be raised
        pass
    else:
        raise AssertionError(
            "plotRotcurve for non-axisymmetric potential should have raised AttributeError, but didn't"
        )
    try:
        potential.plotEscapecurve(potential.planarCompositePotential([dp]))
    except AttributeError:  # should be raised
        pass
    else:
        raise AssertionError(
            "plotEscapecurve for non-axisymmetric potential should have raised AttributeError, but didn't"
        )
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    assert (
        numpy.fabs(as_numpy(potential.calcRotcurve(lp, 0.8)) - as_numpy(lp.vcirc(0.8)))
        < 10.0**-16.0
    ), (
        "Circular velocity calculated with calcRotcurve not the same as that calculated with vcirc"
    )
    assert (
        numpy.fabs(
            as_numpy(potential.calcEscapecurve(lp, 0.8)) - as_numpy(lp.vesc(0.8))
        )
        < 10.0**-16.0
    ), (
        "Escape velocity calculated with calcEscapecurve not the same as that calculated with vcirc"
    )
    return None


def test_lindbladR():
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    assert numpy.fabs(lp.lindbladR(0.5, "corotation") - 2.0) < 10.0**-10.0, (
        "Location of co-rotation resonance is wrong for LogarithmicHaloPotential"
    )
    assert (
        numpy.fabs(
            lp.omegac(lp.lindbladR(0.5, 2)) - 2.0 / (2.0 - numpy.sqrt(2.0)) * 0.5
        )
        < 10.0**-14.0
    ), "Location of m=2 resonance is wrong for LogarithmicHaloPotential"
    assert (
        numpy.fabs(
            lp.omegac(lp.lindbladR(0.5, -2)) + 2.0 / (-2.0 - numpy.sqrt(2.0)) * 0.5
        )
        < 10.0**-14.0
    ), "Location of m=-2 resonance is wrong for LogarithmicHaloPotential"
    # Also through general interface
    assert (
        numpy.fabs(
            lp.omegac(potential.lindbladR(lp, 0.5, -2))
            + 2.0 / (-2.0 - numpy.sqrt(2.0)) * 0.5
        )
        < 10.0**-14.0
    ), "Location of m=-2 resonance is wrong for LogarithmicHaloPotential"
    # Also for planar
    assert (
        numpy.fabs(
            lp.omegac(lp.toPlanar().lindbladR(0.5, -2))
            + 2.0 / (-2.0 - numpy.sqrt(2.0)) * 0.5
        )
        < 10.0**-14.0
    ), "Location of m=-2 resonance is wrong for LogarithmicHaloPotential"
    # Test non-existent ones
    mp = potential.MiyamotoNagaiPotential(normalize=1.0, a=0.3)
    assert mp.lindbladR(3.0, 2) is None, (
        "MiyamotoNagai w/ OmegaP=3 should not have a inner m=2 LindbladR"
    )
    assert mp.lindbladR(6.0, "corotation") is None, (
        "MiyamotoNagai w/ OmegaP=6 should not have a inner m=2 LindbladR"
    )
    # Test error
    try:
        lp.lindbladR(0.5, "wrong resonance")
    except OSError:
        pass
    else:
        raise AssertionError(
            "lindbladR w/ wrong m input should have raised IOError, but didn't"
        )
    return None


def test_rE_flatvc():
    # Test the rE function for the case of a flat rotation curve
    # Expected rE when vc(1)=1 is exp(E-1/2) (e.g., Dehnen 1999 epicycle)
    lp = potential.LogarithmicHaloPotential(normalize=1.0)

    def expected_rE(E):
        return numpy.exp(E - 0.5)

    Es = numpy.linspace(-10.0, 20.0, 101)
    rEs = numpy.array([lp.rE(E) for E in Es])
    assert numpy.amax(numpy.fabs(rEs - expected_rE(Es))) < 1e-6, (
        "rE method does not give the expected result for a flat rotation curve"
    )
    # Also as function
    rEs = numpy.array([potential.rE(lp, E) for E in Es])
    assert numpy.amax(numpy.fabs(rEs - expected_rE(Es))) < 1e-6, (
        "rE method does not give the expected result for a flat rotation curve"
    )
    return None


def test_rE_powervc():
    # Test the rE function for the case of a power-law rotation curve: v = r^beta
    # Expected rE when vc(1)=1 is (2 beta E / [1+beta])**(1./[2beta])
    # (e.g., Dehnen 1999 epicycle)
    betas = [-0.45, -0.2, 0.6, 0.9]

    def expected_rE(E, beta):
        return (2.0 * beta * E / (1.0 + beta)) ** (1.0 / 2.0 / beta)

    for beta in betas:
        pp = PowerSphericalPotential(alpha=2.0 - 2.0 * beta, normalize=1.0)
        rmin, rmax = 1e-8, 1e5
        Emin = as_numpy(pp.vcirc(rmin) ** 2.0 / 2.0 + pp(rmin, 0.0))
        Emax = as_numpy(pp.vcirc(rmax) ** 2.0 / 2.0 + pp(rmax, 0.0))
        Es = numpy.linspace(Emin, Emax, 101)
        # Test both method and function
        if beta < 0.0:
            rEs = numpy.array([pp.rE(E) for E in Es])
        else:
            rEs = numpy.array([potential.rE(pp, E) for E in Es])
        assert numpy.amax(numpy.fabs(rEs - expected_rE(Es, beta))) < 1e-8, (
            "rE method does not give the expected result for a power-law rotation curve"
        )
    return None


def test_rE_MWPotential2014():
    # Test the rE function for MWPotential2014
    # No closed-form true answer, so just check that the expected relation holds
    def Ec(r):
        return potential.vcirc(
            potential.MWPotential2014, r
        ) ** 2.0 / 2.0 + potential.evaluatePotentials(potential.MWPotential2014, r, 0.0)

    rmin, rmax = 1e-8, 1e5
    # Ec returns a backend array under a forced backend; land the energy grid on
    # numpy at the source so linspace does not carry Tensors into the comparison
    Emin = as_numpy(Ec(rmin))
    Emax = as_numpy(Ec(rmax))
    Es = numpy.linspace(Emin, Emax, 101)
    rEs = numpy.array(
        [as_numpy(potential.rE(potential.MWPotential2014, E)) for E in Es]
    )
    Ecs = numpy.array([as_numpy(Ec(rE)) for rE in rEs])
    assert numpy.amax(numpy.fabs(Ecs - Es)) < 1e-8, (
        "rE method does not give the expected result for MWPotential2014"
    )
    return None


def test_LcE_flatvc():
    # Test the LcE function for the case of a flat rotation curve
    # Expected LcE when vc(1)=1 is exp(E-1/2) (e.g., Dehnen 1999 epicycle)
    lp = potential.LogarithmicHaloPotential(normalize=1.0)

    def expected_LcE(E):
        return numpy.exp(E - 0.5)

    Es = numpy.linspace(-10.0, 20.0, 101)
    LcEs = numpy.array([lp.LcE(E) for E in Es])
    assert numpy.amax(numpy.fabs(LcEs - expected_LcE(Es))) < 1e-6, (
        "LcE method does not give the expected result for a flat rotation curve"
    )
    # Also as function
    LcEs = numpy.array([potential.LcE(lp, E) for E in Es])
    assert numpy.amax(numpy.fabs(LcEs - expected_LcE(Es))) < 1e-6, (
        "LcE method does not give the expected result for a flat rotation curve"
    )
    return None


def test_LcE_powervc():
    # Test the LcE function for the case of a power-law rotation curve: v = r^beta
    # Expected LcE when vc(1)=1 is (2 beta E / [1+beta])**([1.+beta]/[2beta])
    # (e.g., Dehnen 1999 epicycle)
    betas = [-0.45, -0.2, 0.6, 0.9]

    def expected_LcE(E, beta):
        return (2.0 * beta * E / (1.0 + beta)) ** ((1.0 + beta) / 2.0 / beta)

    for beta in betas:
        pp = PowerSphericalPotential(alpha=2.0 - 2.0 * beta, normalize=1.0)
        rmin, rmax = 1e-8, 1e5
        Emin = as_numpy(pp.vcirc(rmin) ** 2.0 / 2.0 + pp(rmin, 0.0))
        Emax = as_numpy(pp.vcirc(rmax) ** 2.0 / 2.0 + pp(rmax, 0.0))
        Es = numpy.linspace(Emin, Emax, 101)
        # Test both method and function
        if beta < 0.0:
            LcEs = numpy.array([pp.LcE(E) for E in Es])
        else:
            LcEs = numpy.array([potential.LcE(pp, E) for E in Es])
        assert numpy.amax(numpy.fabs(LcEs - expected_LcE(Es, beta))) < 1e-5, (
            "LcE method does not give the expected result for a power-law rotation curve"
        )
    return None


def test_vterm():
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    assert (
        numpy.fabs(lp.vterm(30.0, deg=True) - 0.5 * (lp.omegac(0.5) - 1.0))
        < 10.0**-10.0
    ), "vterm for LogarithmicHaloPotential at l=30 is incorrect"
    assert (
        numpy.fabs(
            lp.vterm(numpy.pi / 3.0, deg=False)
            - numpy.sqrt(3.0) / 2.0 * (lp.omegac(numpy.sqrt(3.0) / 2.0) - 1.0)
        )
        < 10.0**-10.0
    ), "vterm for LogarithmicHaloPotential at l=60 in rad is incorrect"
    # Also using general interface
    assert (
        numpy.fabs(potential.vterm(lp, 30.0, deg=True) - 0.5 * (lp.omegac(0.5) - 1.0))
        < 10.0**-10.0
    ), "vterm for LogarithmicHaloPotential at l=30 is incorrect"
    assert (
        numpy.fabs(
            potential.vterm(lp, numpy.pi / 3.0, deg=False)
            - numpy.sqrt(3.0) / 2.0 * (lp.omegac(numpy.sqrt(3.0) / 2.0) - 1.0)
        )
        < 10.0**-10.0
    ), "vterm for LogarithmicHaloPotential at l=60 in rad is incorrect"
    return None


def test_flattening():
    # Simple tests: LogarithmicHalo
    qs = [0.75, 1.0, 1.25]
    for q in qs:
        lp = potential.LogarithmicHaloPotential(normalize=1.0, q=q)
        assert (lp.flattening(1.0, 0.001) - q) ** 2.0 < 10.0**-16.0, (
            "Flattening of LogarithmicHaloPotential w/ q= %f is not equal to q  at (R,z) = (1.,0.001)"
            % q
        )
        assert (lp.flattening(1.0, 0.1) - q) ** 2.0 < 10.0**-16.0, (
            "Flattening of LogarithmicHaloPotential w/ q= %f is not equal to q  at (R,z) = (1.,0.1)"
            % q
        )
        assert (lp.flattening(0.5, 0.001) - q) ** 2.0 < 10.0**-16.0, (
            "Flattening of LogarithmicHaloPotential w/ q= %f is not equal to q  at (R,z) = (0.5,0.001)"
            % q
        )
        assert (lp.flattening(0.5, 0.1) - q) ** 2.0 < 10.0**-16.0, (
            "Flattening of LogarithmicHaloPotential w/ q= %f is not equal to q  at (R,z) = (0.5,0.1)"
            % q
        )
        # One test with the general interface
        assert (potential.flattening(lp, 0.5, 0.1) - q) ** 2.0 < 10.0**-16.0, (
            "Flattening of LogarithmicHaloPotential w/ q= %f is not equal to q  at (R,z) = (0.5,0.1), through potential.flattening"
            % q
        )
    # Check some spherical potentials
    kp = potential.KeplerPotential(normalize=1.0)
    assert (kp.flattening(1.0, 0.02) - 1.0) ** 2.0 < 10.0**-16.0, (
        "Flattening of KeplerPotential is not equal to 1 at (R,z) = (1.,0.02)"
    )
    np = potential.NFWPotential(normalize=1.0, a=5.0)
    assert (np.flattening(1.0, 0.02) - 1.0) ** 2.0 < 10.0**-16.0, (
        "Flattening of NFWPotential is not equal to 1 at (R,z) = (1.,0.02)"
    )
    hp = potential.HernquistPotential(normalize=1.0, a=5.0)
    assert (hp.flattening(1.0, 0.02) - 1.0) ** 2.0 < 10.0**-16.0, (
        "Flattening of HernquistPotential is not equal to 1 at (R,z) = (1.,0.02)"
    )
    # Disk potentials should be oblate everywhere
    mp = potential.MiyamotoNagaiPotential(normalize=1.0, a=0.5, b=0.05)
    assert mp.flattening(1.0, 0.1) <= 1.0, (
        "Flattening of MiyamotoNagaiPotential w/ a=0.5, b=0.05 is > 1 at (R,z) = (1.,0.1)"
    )
    assert mp.flattening(1.0, 2.0) <= 1.0, (
        "Flattening of MiyamotoNagaiPotential w/ a=0.5, b=0.05 is > 1 at (R,z) = (1.,2.)"
    )
    assert mp.flattening(3.0, 3.0) <= 1.0, (
        "Flattening of MiyamotoNagaiPotential w/ a=0.5, b=0.05 is > 1 at (R,z) = (3.,3.)"
    )
    return None


def test_verticalfreq():
    # For spherical potentials, vertical freq should be equal to rotational freq
    lp = potential.LogarithmicHaloPotential(normalize=1.0, q=1.0)
    kp = potential.KeplerPotential(normalize=1.0)
    np = potential.NFWPotential(normalize=1.0)
    bp = potential.BurkertPotential(normalize=1.0)
    ep = potential.EinastoPotential(normalize=1.0)
    rs = numpy.linspace(0.2, 2.0, 21)
    for r in rs:
        assert numpy.fabs(lp.verticalfreq(r) - lp.omegac(r)) < 10.0**-10.0, (
            "Verticalfreq for spherical potential does not equal rotational freq"
        )
        assert numpy.fabs(kp.verticalfreq(r) - kp.omegac(r)) < 10.0**-10.0, (
            "Verticalfreq for spherical potential does not equal rotational freq"
        )
        # Through general interface
        assert numpy.fabs(potential.verticalfreq(np, r) - np.omegac(r)) < 10.0**-10.0, (
            "Verticalfreq for spherical potential does not equal rotational freq"
        )
        assert (
            numpy.fabs(
                potential.verticalfreq(potential.CompositePotential([bp]), r)
                - bp.omegac(r)
            )
            < 10.0**-10.0
        ), "Verticalfreq for spherical potential does not equal rotational freq"
        assert (
            numpy.fabs(
                potential.verticalfreq(potential.CompositePotential([ep]), r)
                - ep.omegac(r)
            )
            < 10.0**-10.0
        ), "Verticalfreq for spherical potential does not equal rotational freq"
    # For Double-exponential disk potential, epi^2+vert^2-2*rot^2 =~ 0 at very large distances (no longer explicitly, because we don't use a Kepler potential anylonger)
    if True:
        dp = potential.DoubleExponentialDiskPotential(normalize=1.0, hr=0.05, hz=0.01)
        assert (
            numpy.fabs(
                dp.epifreq(1.0) ** 2.0
                + dp.verticalfreq(1.0) ** 2.0
                - 2.0 * dp.omegac(1.0) ** 2.0
            )
            < 10.0**-4.0
        ), "epi^2+vert^2-2*rot^2 !=~ 0 for dblexp potential, very far from center"
        # Closer to the center, this becomes the Poisson eqn.
        assert (
            numpy.fabs(
                dp.epifreq(0.125) ** 2.0
                + dp.verticalfreq(0.125) ** 2.0
                - 2.0 * dp.omegac(0.125) ** 2.0
                - 4.0 * numpy.pi * dp.dens(0.125, 0.0)
            )
            / 4.0
            / numpy.pi
            / dp.dens(0.125, 0.0)
            < 10.0**-3.0
        ), "epi^2+vert^2-2*rot^2 !=~ dens for dblexp potential"
    return None


def test_planar_nonaxi():
    dp = potential.EllipticalDiskPotential()
    try:
        potential.evaluateplanarPotentials(dp, 1.0)
    except potential.PotentialError:
        pass
    else:
        raise AssertionError(
            "evaluateplanarPotentials for non-axisymmetric potential w/o specifying phi did not raise PotentialError"
        )
    try:
        potential.evaluateplanarRforces(dp, 1.0)
    except potential.PotentialError:
        pass
    else:
        raise AssertionError(
            "evaluateplanarRforces for non-axisymmetric potential w/o specifying phi did not raise PotentialError"
        )
    try:
        potential.evaluateplanarphitorques(dp, 1.0)
    except potential.PotentialError:
        pass
    else:
        raise AssertionError(
            "evaluateplanarphitorques for non-axisymmetric potential w/o specifying phi did not raise PotentialError"
        )
    try:
        potential.evaluateplanarR2derivs(dp, 1.0)
    except potential.PotentialError:
        pass
    else:
        raise AssertionError(
            "evaluateplanarR2derivs for non-axisymmetric potential w/o specifying phi did not raise PotentialError"
        )
    return None


def test_ExpDisk_special():
    # Test some special cases for the ExponentialDisk potentials
    # Test that array input works
    dp = potential.DoubleExponentialDiskPotential(normalize=1.0)
    rs = numpy.linspace(0.1, 2.11)
    zs = numpy.ones_like(rs) * 0.1
    # Potential itself
    dpevals = numpy.array([dp(r, z) for (r, z) in zip(rs, zs)])
    assert numpy.all(numpy.fabs(as_numpy(dp(rs, zs)) - dpevals) < 10.0**-10.0), (
        "DoubleExppnentialDiskPotential evaluation does not work as expected for array inputs"
    )
    # Rforce
    # dpevals= numpy.array([dp.Rforce(r,z) for (r,z) in zip(rs,zs)])
    # assert numpy.all(numpy.fabs(dp.Rforce(rs,zs)-dpevals) < 10.**-10.), \
    #    'DoubleExppnentialDiskPotential Rforce evaluation does not work as expected for array inputs'
    # zforce
    # dpevals= numpy.array([dp.zforce(r,z) for (r,z) in zip(rs,zs)])
    # assert numpy.all(numpy.fabs(dp.zforce(rs,zs)-dpevals) < 10.**-10.), \
    #    'DoubleExppnentialDiskPotential zforce evaluation does not work as expected for array inputs'
    # R2deriv
    # dpevals= numpy.array([dp.R2deriv(r,z) for (r,z) in zip(rs,zs)])
    # assert numpy.all(numpy.fabs(dp.R2deriv(rs,zs)-dpevals) < 10.**-10.), \
    #    'DoubleExppnentialDiskPotential R2deriv evaluation does not work as expected for array inputs'
    # z2deriv
    # dpevals= numpy.array([dp.z2deriv(r,z) for (r,z) in zip(rs,zs)])
    # assert numpy.all(numpy.fabs(dp.z2deriv(rs,zs)-dpevals) < 10.**-10.), \
    #    'DoubleExppnentialDiskPotential z2deriv evaluation does not work as expected for array inputs'
    # Rzderiv
    # dpevals= numpy.array([dp.Rzderiv(r,z) for (r,z) in zip(rs,zs)])
    # assert numpy.all(numpy.fabs(dp.Rzderiv(rs,zs)-dpevals) < 10.**-10.), \
    #    'DoubleExppnentialDiskPotential Rzderiv evaluation does not work as expected for array inputs'
    # Check the PotentialError for z=/=0 evaluation of R2deriv of RazorThinDiskPotential
    rp = potential.RazorThinExponentialDiskPotential(normalize=1.0)
    try:
        rpR2deriv = rp.R2deriv(1.0, 0.1)
    except potential.PotentialError:
        pass  # off-plane is outside the domain: the documented refusal
    else:
        # Under a trace the domain cannot be decided at trace time -- z is a
        # tracer -- so refusing would mean refusing to trace at all. The chosen
        # contract there is NaN off-plane instead. That is the ONLY circumstance
        # in which not raising is acceptable: on numpy the refusal still stands.
        from galpy.backend import get_namespace

        assert get_namespace(1.0) is not numpy, (
            "RazorThinExponentialDiskPotential's R2deriv did not raise "
            "PotentialError for z=/=0 input on the numpy path"
        )
        assert numpy.isnan(as_numpy(rpR2deriv)), (
            "RazorThinExponentialDiskPotential's R2deriv neither raised nor "
            f"returned NaN for z=/=0 input; got {rpR2deriv!r}"
        )
    return None


def test_DehnenBar_special():
    # Test some special cases for the DehnenBar potentials
    # Test that array input works
    dp = potential.DehnenBarPotential()
    # Test from rs < rb through to rs > rb
    rb = float(dp._rb)
    rs = numpy.linspace(0.1 * rb, 2.11 * rb)
    zs = numpy.ones_like(rs) * 0.1
    phis = numpy.ones_like(rs) * 0.1
    # Potential itself
    dpevals = numpy.array([dp(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(numpy.fabs(as_numpy(dp(rs, zs, phis)) - dpevals) < 10.0**-10.0), (
        "DehnenBarPotential evaluation does not work as expected for array inputs"
    )
    # R array, z not an array
    dpevals = numpy.array([dp(r, zs[0], phi) for (r, phi) in zip(rs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp(rs, zs[0], phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential evaluation does not work as expected for array inputs"
    # z array, R not an array
    dpevals = numpy.array([dp(rs[0], z, phi) for (z, phi) in zip(zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp(rs[0], zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential evaluation does not work as expected for array inputs"
    # Rforce
    dpevals = numpy.array([dp.Rforce(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rforce(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential Rforce evaluation does not work as expected for array inputs"
    # R array, z not an array
    dpevals = numpy.array([dp.Rforce(r, zs[0], phi) for (r, phi) in zip(rs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rforce(rs, zs[0], phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential Rforce does not work as expected for array inputs"
    # z array, R not an array
    dpevals = numpy.array([dp.Rforce(rs[0], z, phi) for (z, phi) in zip(zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rforce(rs[0], zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential Rforce does not work as expected for array inputs"
    # zforce
    dpevals = numpy.array([dp.zforce(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.zforce(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential zforce evaluation does not work as expected for array inputs"
    # R array, z not an array
    dpevals = numpy.array([dp.zforce(r, zs[0], phi) for (r, phi) in zip(rs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.zforce(rs, zs[0], phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential zforce does not work as expected for array inputs"
    # z array, R not an array
    dpevals = numpy.array([dp.zforce(rs[0], z, phi) for (z, phi) in zip(zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.zforce(rs[0], zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential zforce does not work as expected for array inputs"
    # phitorque
    dpevals = numpy.array(
        [dp.phitorque(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)]
    )
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phitorque(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential zforce evaluation does not work as expected for array inputs"
    # R array, z not an array
    dpevals = numpy.array([dp.phitorque(r, zs[0], phi) for (r, phi) in zip(rs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phitorque(rs, zs[0], phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential phitorque does not work as expected for array inputs"
    # z array, R not an array
    dpevals = numpy.array([dp.phitorque(rs[0], z, phi) for (z, phi) in zip(zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phitorque(rs[0], zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential phitorque does not work as expected for array inputs"
    # R2deriv
    dpevals = numpy.array([dp.R2deriv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.R2deriv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "DehnenBarPotential R2deriv evaluation does not work as expected for array inputs"
    )
    # R array, z not an array
    dpevals = numpy.array([dp.R2deriv(r, zs[0], phi) for (r, phi) in zip(rs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.R2deriv(rs, zs[0], phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential R2deriv does not work as expected for array inputs"
    # z array, R not an array
    dpevals = numpy.array([dp.R2deriv(rs[0], z, phi) for (z, phi) in zip(zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.R2deriv(rs[0], zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential R2deriv does not work as expected for array inputs"
    # z2deriv
    dpevals = numpy.array([dp.z2deriv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.z2deriv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "DehnenBarPotential z2deriv evaluation does not work as expected for array inputs"
    )
    # R array, z not an array
    dpevals = numpy.array([dp.z2deriv(r, zs[0], phi) for (r, phi) in zip(rs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.z2deriv(rs, zs[0], phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential z2deriv does not work as expected for array inputs"
    # z array, R not an array
    dpevals = numpy.array([dp.z2deriv(rs[0], z, phi) for (z, phi) in zip(zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.z2deriv(rs[0], zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential z2deriv does not work as expected for array inputs"
    # phi2deriv
    dpevals = numpy.array(
        [dp.phi2deriv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)]
    )
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phi2deriv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "DehnenBarPotential z2deriv evaluation does not work as expected for array inputs"
    )
    # R array, z not an array
    dpevals = numpy.array([dp.phi2deriv(r, zs[0], phi) for (r, phi) in zip(rs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phi2deriv(rs, zs[0], phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential phi2deriv does not work as expected for array inputs"
    # z array, R not an array
    dpevals = numpy.array([dp.phi2deriv(rs[0], z, phi) for (z, phi) in zip(zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phi2deriv(rs[0], zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential phi2deriv does not work as expected for array inputs"
    # Rzderiv
    dpevals = numpy.array([dp.Rzderiv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rzderiv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "DehnenBarPotential Rzderiv evaluation does not work as expected for array inputs"
    )
    # R array, z not an array
    dpevals = numpy.array([dp.Rzderiv(r, zs[0], phi) for (r, phi) in zip(rs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rzderiv(rs, zs[0], phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential Rzderiv does not work as expected for array inputs"
    # z array, R not an array
    dpevals = numpy.array([dp.Rzderiv(rs[0], z, phi) for (z, phi) in zip(zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rzderiv(rs[0], zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential Rzderiv does not work as expected for array inputs"
    # Rphideriv
    dpevals = numpy.array(
        [dp.Rphideriv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)]
    )
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rphideriv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "DehnenBarPotential Rphideriv evaluation does not work as expected for array inputs"
    )
    # R array, z not an array
    dpevals = numpy.array([dp.Rphideriv(r, zs[0], phi) for (r, phi) in zip(rs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rphideriv(rs, zs[0], phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential Rphideriv does not work as expected for array inputs"
    # z array, R not an array
    dpevals = numpy.array([dp.Rphideriv(rs[0], z, phi) for (z, phi) in zip(zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rphideriv(rs[0], zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential Rphideriv does not work as expected for array inputs"
    # phizderiv
    dpevals = numpy.array(
        [dp.phizderiv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)]
    )
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phizderiv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "DehnenBarPotential phizderiv evaluation does not work as expected for array inputs"
    )
    # R array, z not an array
    dpevals = numpy.array([dp.phizderiv(r, zs[0], phi) for (r, phi) in zip(rs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phizderiv(rs, zs[0], phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential phizderiv does not work as expected for array inputs"
    # z array, R not an array
    dpevals = numpy.array([dp.phizderiv(rs[0], z, phi) for (z, phi) in zip(zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phizderiv(rs[0], zs, phis)) - dpevals) < 10.0**-10.0
    ), "DehnenBarPotential phizderiv does not work as expected for array inputs"
    return None


def test_SpiralArm_special():
    # Test some special cases for the DehnenBar potentials
    # Test that array input works
    dp = potential.SpiralArmsPotential()
    rs = numpy.linspace(0.1, 2.0, 11)
    zs = numpy.ones_like(rs) * 0.1
    phis = numpy.ones_like(rs) * 0.1
    # Potential itself
    dpevals = numpy.array([dp(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(numpy.fabs(as_numpy(dp(rs, zs, phis)) - dpevals) < 10.0**-10.0), (
        "SpiralArmsPotential evaluation does not work as expected for array inputs"
    )
    # Rforce
    dpevals = numpy.array([dp.Rforce(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rforce(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "SpiralArmsPotential Rforce evaluation does not work as expected for array inputs"
    )
    # zforce
    dpevals = numpy.array([dp.zforce(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.zforce(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "SpiralArmsPotential zforce evaluation does not work as expected for array inputs"
    )
    # phitorque
    dpevals = numpy.array(
        [dp.phitorque(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)]
    )
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phitorque(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "SpiralArmsPotential zforce evaluation does not work as expected for array inputs"
    )
    # R2deriv
    dpevals = numpy.array([dp.R2deriv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.R2deriv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "SpiralArmsPotential R2deriv evaluation does not work as expected for array inputs"
    )
    # z2deriv
    dpevals = numpy.array([dp.z2deriv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.z2deriv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "SpiralArmsPotential z2deriv evaluation does not work as expected for array inputs"
    )
    # phi2deriv
    dpevals = numpy.array(
        [dp.phi2deriv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)]
    )
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phi2deriv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "SpiralArmsPotential z2deriv evaluation does not work as expected for array inputs"
    )
    # Rzderiv
    dpevals = numpy.array([dp.Rzderiv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rzderiv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "SpiralArmsPotential Rzderiv evaluation does not work as expected for array inputs"
    )
    # Rphideriv
    dpevals = numpy.array(
        [dp.Rphideriv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)]
    )
    assert numpy.all(
        numpy.fabs(as_numpy(dp.Rphideriv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "SpiralArmsPotential Rzderiv evaluation does not work as expected for array inputs"
    )
    # phizderiv
    dpevals = numpy.array(
        [dp.phizderiv(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)]
    )
    assert numpy.all(
        numpy.fabs(as_numpy(dp.phizderiv(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "SpiralArmsPotential Rzderiv evaluation does not work as expected for array inputs"
    )
    # dens
    dpevals = numpy.array([dp.dens(r, z, phi) for (r, z, phi) in zip(rs, zs, phis)])
    assert numpy.all(
        numpy.fabs(as_numpy(dp.dens(rs, zs, phis)) - dpevals) < 10.0**-10.0
    ), (
        "SpiralArmsPotential Rzderiv evaluation does not work as expected for array inputs"
    )
    return None


def test_MovingObject_density():
    mp = mockMovingObjectPotential()
    # Just test that the density far away from the object is close to zero
    assert numpy.fabs(mp.dens(5.0, 0.0)) < 10.0**-8.0, (
        "Density far away from MovingObject is not close to zero"
    )
    return None


def test_MovingObject_2ndderivs_fd():
    # Unit-level validation of MovingObjectPotential's analytic second
    # derivatives (the kernel's Hessian at the shifted point x-x_obj(t),
    # chain-ruled to the field point's cylindrical coordinates) against
    # central finite differences of its forces, at several generic
    # (R, z, phi, t) incl. t != 0 (the object has moved). Both a 3D and a
    # planar (2D) object track are exercised (the latter covers the
    # z_obj = 0 branch). These same formulas, evaluated through the wrapped
    # potential's C pointers, make up the C Hessian used by integrate_dxdv
    # (validated against this Python reference in
    # test_orbit.test_movingobject_dxdv_3d_c_vs_python).
    from galpy.orbit import Orbit

    lp = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9)
    ts = numpy.linspace(-1.0, 5.0, 1201)
    o3 = Orbit([1.1, 0.1, 1.1, 0.1, 0.1, 1.0])
    o3.integrate(ts, lp, method="dop853_c")
    o2 = Orbit([1.1, 0.1, 1.1, 1.0])
    o2.integrate(ts, lp, method="dop853_c")
    kernel = potential.PlummerPotential(amp=0.3, b=0.3)
    eps = 1e-6
    for orb in (o3, o2):
        mop = potential.MovingObjectPotential(orb, pot=kernel, amp=1.2)
        for R, z, phi, t in [
            (1.0, 0.05, 0.2, 0.0),
            (0.8, -0.1, 2.3, 1.7),
            (1.3, 0.2, -1.0, 3.1),
            (0.9, 0.0, 4.0, 2.2),
        ]:
            checks = {
                "R2deriv": (
                    mop.R2deriv(R, z, phi=phi, t=t),
                    -(
                        mop.Rforce(R + eps / 2.0, z, phi=phi, t=t)
                        - mop.Rforce(R - eps / 2.0, z, phi=phi, t=t)
                    )
                    / eps,
                ),
                "z2deriv": (
                    mop.z2deriv(R, z, phi=phi, t=t),
                    -(
                        mop.zforce(R, z + eps / 2.0, phi=phi, t=t)
                        - mop.zforce(R, z - eps / 2.0, phi=phi, t=t)
                    )
                    / eps,
                ),
                "Rzderiv": (
                    mop.Rzderiv(R, z, phi=phi, t=t),
                    -(
                        mop.Rforce(R, z + eps / 2.0, phi=phi, t=t)
                        - mop.Rforce(R, z - eps / 2.0, phi=phi, t=t)
                    )
                    / eps,
                ),
                "phi2deriv": (
                    mop.phi2deriv(R, z, phi=phi, t=t),
                    -(
                        mop.phitorque(R, z, phi=phi + eps / 2.0, t=t)
                        - mop.phitorque(R, z, phi=phi - eps / 2.0, t=t)
                    )
                    / eps,
                ),
                "Rphideriv": (
                    mop.Rphideriv(R, z, phi=phi, t=t),
                    -(
                        mop.Rforce(R, z, phi=phi + eps / 2.0, t=t)
                        - mop.Rforce(R, z, phi=phi - eps / 2.0, t=t)
                    )
                    / eps,
                ),
                "phizderiv": (
                    mop.phizderiv(R, z, phi=phi, t=t),
                    -(
                        mop.zforce(R, z, phi=phi + eps / 2.0, t=t)
                        - mop.zforce(R, z, phi=phi - eps / 2.0, t=t)
                    )
                    / eps,
                ),
            }
            for name, (analytic, fd) in checks.items():
                assert numpy.fabs(analytic - fd) < 1e-8, (
                    f"MovingObjectPotential analytic {name} does not match the "
                    f"finite difference of the force at "
                    f"(R,z,phi,t)=({R},{z},{phi},{t}) "
                    f"({orb.dim()}D object track): "
                    f"|{analytic:g} - {fd:g}| = {numpy.fabs(analytic - fd):g}"
                )
    return None


# test specialSelf for TwoPowerSphericalPotential
def _moving_object_orbit():
    o = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.3])
    o.integrate(numpy.linspace(-1.0, 2.0, 301), potential.MWPotential2014)
    return o


_MOVING_OBJECT_FUNCS = (
    potential.evaluatePotentials,
    potential.evaluateRforces,
    potential.evaluatezforces,
    potential.evaluatephitorques,
    potential.evaluateR2derivs,
    potential.evaluatez2derivs,
    potential.evaluateRzderivs,
    potential.evaluatephi2derivs,
    potential.evaluateRphiderivs,
    potential.evaluatephizderivs,
    potential.evaluateDensities,
)
_MOVING_OBJECT_POINTS = (
    (0.9, 0.1, 0.3, 0.0),
    (1.4, -0.2, 2.1, 0.7),
    (0.5, 0.3, -1.0, 1.3),
)


def _moving_object_general(o, pot):
    # A MovingObjectPotential on the general path, which a non-axisymmetric pot
    # takes, for an axisymmetric pot: the axisymmetry check is patched for its
    # construction
    import importlib

    mod = importlib.import_module("galpy.potential.MovingObjectPotential")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "_isNonAxi", lambda pot: True)
        return potential.MovingObjectPotential(o, pot=pot)


def test_MovingObject_general_vs_fast():
    # For axisymmetric potentials, the general path agrees with the
    # axisymmetric fast path to round-off, in Python and in C (orbits and
    # variational equations); both evaluate the potential at the height
    # z - z_object, which the SCF potential with odd-l terms, which is not
    # symmetric under z -> -z, checks
    o = _moving_object_orbit()
    ts = numpy.linspace(0.0, 1.5, 101)
    A = numpy.zeros((2, 3, 3))
    A[0, 0, 0] = 1.0
    A[0, 1, 0] = 0.3
    A[1, 2, 0] = 0.1
    for pot in (
        potential.HernquistPotential(amp=0.1, a=0.2),
        potential.NFWPotential(amp=0.1, a=0.3),
        potential.MiyamotoNagaiPotential(amp=0.1, a=0.2, b=0.05),
        potential.SCFPotential(amp=0.1, Acos=A, a=0.2),
    ):
        fast = potential.MovingObjectPotential(o, pot=pot)
        gen = _moving_object_general(o, pot)
        assert not fast._general and gen._general
        for R, z, phi, t in _MOVING_OBJECT_POINTS:
            for f in _MOVING_OBJECT_FUNCS:
                vf, vg = f(fast, R, z, phi=phi, t=t), f(gen, R, z, phi=phi, t=t)
                assert numpy.fabs(vf - vg) < 1e-12 * max(1.0, numpy.fabs(vf)), (
                    f"The general path of MovingObjectPotential does not agree with the fast path for {type(pot).__name__} in {f.__name__}"
                )
        orbs = []
        for p in (fast, gen):
            orbs.append(orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.2]))
            orbs[-1].integrate_dxdv(
                [1.0, 0.5, -0.3, 0.2, 0.1, -0.4],
                ts,
                potential.MWPotential2014 + p,
                method="dop853_c",
                rectIn=True,
                rectOut=True,
            )
        assert (
            numpy.amax(numpy.fabs(orbs[0].getOrbit() - orbs[1].getOrbit())) < 1e-10
        ), (
            f"C orbit integration in the general path of MovingObjectPotential does not agree with the fast path for {type(pot).__name__}"
        )
        assert (
            numpy.amax(numpy.fabs(orbs[0].getOrbit_dxdv() - orbs[1].getOrbit_dxdv()))
            < 1e-8
        ), (
            f"C variational equations in the general path of MovingObjectPotential do not agree with the fast path for {type(pot).__name__}"
        )
    return None


def test_MovingObject_nearly_axisymmetric():
    # An axisymmetric potential plus a small m != 0 term converges (linearly)
    # to the fast path of the axisymmetric potential as the term vanishes
    o = _moving_object_orbit()
    hp = potential.HernquistPotential(amp=0.1, a=0.2)
    fast = potential.MovingObjectPotential(o, pot=hp)
    A = numpy.zeros((2, 3, 3))
    A[0, 2, 2] = 1.0
    A[1, 2, 1] = 0.3
    diffs = []
    for eps in (1e-2, 1e-4, 1e-6):
        m2 = potential.SCFPotential(amp=0.1 * eps, Acos=A, Asin=0.5 * A, a=0.2)
        gen = potential.MovingObjectPotential(o, pot=hp + m2)
        assert gen._general
        diffs.append(
            [
                (f(gen, R, z, phi=phi, t=t) - f(fast, R, z, phi=phi, t=t)) / eps
                for R, z, phi, t in _MOVING_OBJECT_POINTS
                for f in _MOVING_OBJECT_FUNCS[:4]
            ]
        )
    diffs = numpy.array(diffs)
    assert numpy.amax(numpy.fabs(diffs[1:] - diffs[0])) < 1e-6 * numpy.amax(
        numpy.fabs(diffs[0])
    ), (
        "A nearly axisymmetric moving object does not converge linearly to the axisymmetric fast path"
    )
    return None


def test_MovingObject_rotation_about_symmetry_axis():
    # Turning an axisymmetric potential about its own symmetry axis changes
    # nothing
    o = _moving_object_orbit()
    mn = potential.MiyamotoNagaiPotential(amp=0.1, a=0.2, b=0.05)
    fast = potential.MovingObjectPotential(o, pot=mn)
    tt = numpy.linspace(-1.0, 2.0, 31)
    turning = potential.RotateAndTiltWrapperPotential(
        pot=mn,
        center=o,
        orientation=(tt, _quaternions_about_axis(2.0 * tt**2, [0.0, 0.0, 1.0])),
    )
    for R, z, phi, t in _MOVING_OBJECT_POINTS:
        for f in _MOVING_OBJECT_FUNCS:
            vf, vt = f(fast, R, z, phi=phi, t=t), f(turning, R, z, phi=phi, t=t)
            assert numpy.fabs(vf - vt) < 1e-12 * max(1.0, numpy.fabs(vf)), (
                f"Turning an axisymmetric moving object about its symmetry axis changes {f.__name__}"
            )
    return None


def test_MovingObject_nonaxi_follows_object():
    # A non-axisymmetric potential moves with the object: at the object's
    # position plus d, it is the potential at d (as lmc-perturbation's
    # reference, MovingFieldPotential, tests)
    o = _moving_object_orbit()
    A = numpy.zeros((2, 3, 3))
    A[0, 2, 2] = 0.1
    A[0, 2, 1] = 0.03
    A[1, 1, 0] = 0.02
    scf = potential.SCFPotential(Acos=A, Asin=0.5 * A, a=1.0)
    mo = potential.MovingObjectPotential(o, pot=scf)
    for t in (0.0, 0.37, 1.61):
        ox, oy, oz = (float(f(t)) for f in (o.x, o.y, o.z))
        for d in ((0.3, 0.0, 0.0), (0.0, 0.3, 0.1), (-0.2, 0.1, -0.15)):
            x, y, z = ox + d[0], oy + d[1], oz + d[2]
            got = potential.evaluatePotentials(
                mo, numpy.hypot(x, y), z, phi=numpy.arctan2(y, x), t=t
            )
            want = potential.evaluatePotentials(
                scf, numpy.hypot(d[0], d[1]), d[2], phi=numpy.arctan2(d[1], d[0])
            )
            assert numpy.fabs(got - want) < 1e-12 * max(1.0, numpy.fabs(want)), (
                "A non-axisymmetric MovingObjectPotential does not follow the object"
            )
    return None


def test_MovingObject_nonaxi_planar():
    # A planar orbit in a non-axisymmetric MovingObjectPotential is integrated
    # in C through the 3D C implementation at z = 0 (the planar C
    # implementation is the axisymmetric one), also when wrapped, alone or in
    # a sum, and agrees with Python and, for an object in the plane, with the
    # C integration of the 3D orbit in the plane
    from galpy.potential.Potential import _check_c

    def xy(o, ts):
        return numpy.array([as_numpy(f(ts)) for f in (o.x, o.y, o.vx, o.vy)])

    oo = orbit.Orbit([1.0, 0.1, 1.1, 0.3])
    oo.integrate(numpy.linspace(0.0, 2.0, 201), potential.MWPotential2014)
    # symmetric under z -> -z (l + m even), so that the 3D orbit stays in the
    # plane
    A = numpy.zeros((2, 3, 3))
    A[0, 0, 0] = 1.0
    A[0, 2, 2] = 0.1
    A[1, 2, 2] = 0.02
    mo = potential.MovingObjectPotential(
        oo, pot=potential.SCFPotential(amp=0.1, Acos=A, Asin=0.5 * A, a=0.2)
    )
    assert _check_c(potential.toPlanarPotential(mo))
    ts = numpy.linspace(0.0, 1.5, 101)
    op = orbit.Orbit([1.1, 0.0, 1.0, 0.1])
    o3 = orbit.Orbit([1.1, 0.0, 1.0, 0.0, 0.0, 0.1])
    op.integrate(ts, potential.MWPotential2014 + mo, method="dop853_c")
    o3.integrate(ts, potential.MWPotential2014 + mo, method="dop853_c")
    assert numpy.amax(numpy.fabs(as_numpy(op.x(ts)) - as_numpy(o3.x(ts)))) < 1e-7, (
        "A planar orbit in a non-axisymmetric MovingObjectPotential does not agree with the 3D orbit in the plane"
    )
    # an object out of the plane (the potential at z = 0, as in Python), bare,
    # wrapped (growing during the integration), and in a wrapped sum; a
    # wrapper of potentials with a planar C implementation keeps its own
    o3d = orbit.Orbit([1.1, 0.1, 1.1, 0.1, 0.1, 1.0])
    o3d.integrate(numpy.linspace(-1.0, 6.0, 701), potential.MWPotential2014)
    mob = potential.MovingObjectPotential(
        o3d,
        pot=potential.SoftenedNeedleBarPotential(
            amp=0.3, a=0.3, b=0.0, c=0.1, pa=0.3, omegab=0.0
        ),
    )
    dsw = potential.DehnenSmoothWrapperPotential(pot=mob, tform=0.5, tsteady=1.0)
    dsws = potential.DehnenSmoothWrapperPotential(
        pot=potential.MWPotential2014 + mob, tform=0.5, tsteady=1.0
    )
    assert not dsw.hasC_planar and not dsws.hasC_planar
    assert potential.DehnenSmoothWrapperPotential(
        pot=potential.DehnenBarPotential()
    ).hasC_planar, "A wrapper of a potential with a planar C implementation lost it"
    ts = numpy.linspace(0.0, 5.0, 301)
    for pot in (
        potential.LogarithmicHaloPotential(normalize=True) + mob,
        potential.LogarithmicHaloPotential(normalize=True) + dsw,
        dsws,
    ):
        assert _check_c(potential.toPlanarPotential(pot))
        assert _check_c(potential.toPlanarPotential(pot), dxdv=True)
        oc = orbit.Orbit([1.0, 0.1, 1.0, 0.2])
        opy = orbit.Orbit([1.0, 0.1, 1.0, 0.2])
        oc.integrate(ts, pot, method="dop853_c")
        opy.integrate(ts, pot, method="dop853")
        assert numpy.amax(numpy.fabs(xy(oc, ts) - xy(opy, ts))) < 1e-8, (
            "A planar C orbit in a (wrapped) non-axisymmetric MovingObjectPotential does not agree with Python"
        )
    # the planar variational equations in C use the 3D Hessian at z = 0
    out = []
    for method in ("dop853_c", "dop853"):
        od = orbit.Orbit([1.0, 0.1, 1.0, 0.2])
        od.integrate_dxdv(
            [1.0, 0.0, 0.0, 0.0],
            ts[:121],
            potential.LogarithmicHaloPotential(normalize=True) + dsw,
            method=method,
            rectIn=True,
            rectOut=True,
        )
        out.append(as_numpy(od.getOrbit_dxdv()))
    assert numpy.amax(numpy.fabs(out[0] - out[1])) < 1e-8, (
        "The planar variational equations in C for a wrapped non-axisymmetric MovingObjectPotential do not agree with Python"
    )
    return None


def test_TwoPowerSphericalPotentialSpecialSelf():
    # TODO replace manual additions with an automatic method
    # that checks the signatures all methods in all potentials
    kw = dict(amp=1.0, a=1.0, normalize=False, ro=None, vo=None)
    Rs = numpy.array([0.5, 1.0, 2.0])
    Zs = numpy.array([0.0, 0.125, -0.125])

    pot = potential.TwoPowerSphericalPotential(alpha=0, beta=4, **kw)
    comp = potential.DehnenCoreSphericalPotential(**kw)
    assert all(pot._evaluate(Rs, Zs) == comp._evaluate(Rs, Zs))
    assert all(pot._Rforce(Rs, Zs) == comp._Rforce(Rs, Zs))
    assert all(pot._zforce(Rs, Zs) == comp._zforce(Rs, Zs))

    pot = potential.TwoPowerSphericalPotential(alpha=1, beta=4, **kw)
    comp = potential.HernquistPotential(**kw)
    assert all(pot._evaluate(Rs, Zs) == comp._evaluate(Rs, Zs))
    assert all(pot._Rforce(Rs, Zs) == comp._Rforce(Rs, Zs))
    assert all(pot._zforce(Rs, Zs) == comp._zforce(Rs, Zs))

    pot = potential.TwoPowerSphericalPotential(alpha=2, beta=4, **kw)
    comp = potential.JaffePotential(**kw)
    assert all(pot._evaluate(Rs, Zs) == comp._evaluate(Rs, Zs))
    assert all(pot._Rforce(Rs, Zs) == comp._Rforce(Rs, Zs))
    assert all(pot._zforce(Rs, Zs) == comp._zforce(Rs, Zs))

    pot = potential.TwoPowerSphericalPotential(alpha=1, beta=3, **kw)
    comp = potential.NFWPotential(**kw)
    assert all(pot._evaluate(Rs, Zs) == comp._evaluate(Rs, Zs))
    assert all(pot._Rforce(Rs, Zs) == comp._Rforce(Rs, Zs))
    assert all(pot._zforce(Rs, Zs) == comp._zforce(Rs, Zs))

    return None


def test_DehnenSphericalPotentialSpecialSelf():
    # TODO replace manual additions with an automatic method
    # that checks the signatures all methods in all potentials
    from galpy.backend import coerce_coords, get_namespace

    kw = dict(amp=1.0, a=1.0, normalize=False, ro=None, vo=None)
    # These call the no-decorator internal _evaluate/_Rforce/... directly, which
    # bypasses the public coercion boundary; coerce the coord grids onto the
    # active backend here (no-op/byte-identical on numpy) so a forced backend
    # does not feed the migrated potential a raw numpy array.
    Rs, Zs = coerce_coords(
        get_namespace(), numpy.array([0.5, 1.0, 2.0]), numpy.array([0.0, 0.125, -0.125])
    )

    pot = potential.DehnenSphericalPotential(alpha=0, **kw)
    comp = potential.DehnenCoreSphericalPotential(**kw)
    assert all(pot._evaluate(Rs, Zs) == comp._evaluate(Rs, Zs))
    assert all(pot._Rforce(Rs, Zs) == comp._Rforce(Rs, Zs))
    assert all(pot._zforce(Rs, Zs) == comp._zforce(Rs, Zs))
    assert all(pot._R2deriv(Rs, Zs) == comp._R2deriv(Rs, Zs))
    assert all(pot._Rzderiv(Rs, Zs) == comp._Rzderiv(Rs, Zs))

    pot = potential.DehnenSphericalPotential(alpha=1, **kw)
    comp = potential.HernquistPotential(**kw)
    assert all(pot._evaluate(Rs, Zs) == comp._evaluate(Rs, Zs))
    assert all(pot._Rforce(Rs, Zs) == comp._Rforce(Rs, Zs))
    assert all(pot._zforce(Rs, Zs) == comp._zforce(Rs, Zs))

    pot = potential.DehnenSphericalPotential(alpha=2, **kw)
    comp = potential.JaffePotential(**kw)
    assert all(pot._evaluate(Rs, Zs) == comp._evaluate(Rs, Zs))
    assert all(pot._Rforce(Rs, Zs) == comp._Rforce(Rs, Zs))
    assert all(pot._zforce(Rs, Zs) == comp._zforce(Rs, Zs))

    return None


# Test that MWPotential is what it's supposed to be
def test_MWPotential2014():
    pot = potential.MWPotential2014
    V0, R0 = 220.0, 8.0
    # Check the parameters of the bulge
    assert pot[0].rc == 1.9 / R0, "MWPotential2014's bulge cut-off radius is incorrect"
    assert pot[0].alpha == 1.8, (
        "MWPotential2014's bulge power-law exponent is incorrect"
    )
    assert numpy.fabs(pot[0].Rforce(1.0, 0.0) + 0.05) < 10.0**-14.0, (
        "MWPotential2014's bulge amplitude is incorrect"
    )
    # Check the parameters of the disk
    assert numpy.fabs(pot[1]._a - 3.0 / R0) < 10.0**-14.0, (
        "MWPotential2014's disk scale length is incorrect"
    )
    assert numpy.fabs(pot[1]._b - 0.28 / R0) < 10.0**-14.0, (
        "MWPotential2014's disk scale height is incorrect"
    )
    assert numpy.fabs(pot[1].Rforce(1.0, 0.0) + 0.60) < 10.0**-14.0, (
        "MWPotential2014's disk amplitude is incorrect"
    )
    # Check the parameters of the halo
    assert numpy.fabs(pot[2].a - 16.0 / R0) < 10.0**-14.0, (
        "MWPotential2014's halo scale radius is incorrect"
    )
    assert numpy.fabs(pot[2].Rforce(1.0, 0.0) + 0.35) < 10.0**-14.0, (
        "MWPotential2014's halo amplitude is incorrect"
    )
    return None


# Test that the McMillan17 potential is what it's supposed to be
def test_McMillan17():
    from galpy.potential.mwpotentials import McMillan17
    from galpy.util import conversion

    ro, vo = McMillan17[0]._ro, McMillan17[0]._vo
    # Check some numbers from Table 3 of McMillan17: vertical force at the Sun
    assert (
        numpy.fabs(
            -potential.evaluatezforces(McMillan17, 1.0, 1.1 / 8.21, use_physical=False)
            * conversion.force_in_2piGmsolpc2(vo, ro)
            - 73.9
        )
        < 0.2
    ), "Vertical force at the Sun in McMillan17 does not agree with what it should be"
    # Halo density at the Sun
    assert (
        numpy.fabs(
            potential.evaluateDensities(McMillan17[1], 1.0, 0.0, use_physical=False)
            * conversion.dens_in_msolpc3(vo, ro)
            - 0.0101
        )
        < 1e-4
    ), "Halo density at the Sun in McMillan17 does not agree with what it should be"
    # Halo concentration
    assert (
        numpy.fabs(McMillan17[1].conc(overdens=94.0, wrtcrit=True, H=70.4) - 15.4)
        < 1e-1
    ), "Halo concentration in McMillan17 does not agree with what it is supposed to be"
    # Let's compute the mass of the NFWPotenial and add the paper's number for the mass in stars and gas. The following is the total mass in units of $10^11\,M_\odot$:
    assert (
        numpy.fabs(
            (McMillan17[1].mass(50.0 / 8.21, quantity=False)) / 10.0**11.0
            + 0.543
            + 0.122
            - 5.1
        )
        < 1e-1
    ), "Mass within 50 kpc in McMillan17 does not agree with what it is supposed to be"
    # Mass of the bulge is slightly off
    assert (
        numpy.fabs((McMillan17[2].mass(50.0 / 8.21, quantity=False)) / 10.0**9.0 - 9.23)
        < 4e-1
    ), "Bulge mass in McMillan17 does not agree with what it is supposed to be"
    # Mass in stars, compute bulge+disk and subtract what's supposed to be gas
    assert (
        numpy.fabs(
            (
                McMillan17[0].mass(50.0 / 8.21, quantity=False)
                + McMillan17[2].mass(50.0 / 8.21, quantity=False)
            )
            / 10.0**10.0
            - 1.22
            - 5.43
        )
        < 1e-1
    ), "Stellar massi n McMillan17 does not agree with what it is supposed to be"
    return None


# Test that the Cautun20 potential is what it's supposed to be
def test_Cautun20():
    from galpy.potential.mwpotentials import Cautun20
    from galpy.util import conversion

    ro, vo = Cautun20[0]._ro, Cautun20[0]._vo
    # Check the rotation velocity at a few distances
    # at the Sun
    assert numpy.fabs(potential.vcirc(Cautun20, 1.0, quantity=False) - 230.1) < 1e-1, (
        "Total circular velocity at the Sun in Cautun20 does not agree with what it should be"
    )
    assert (
        numpy.fabs(potential.vcirc(Cautun20[0], 1.0, quantity=False) - 157.6) < 1e-1
    ), (
        "Halo circular velocity at the Sun in Cautun20 does not agree with what it should be"
    )
    assert (
        numpy.fabs(potential.vcirc(Cautun20[1], 1.0, quantity=False) - 151.2) < 1e-1
    ), (
        "Disc circular velocity at the Sun in Cautun20 does not agree with what it should be"
    )
    assert (
        numpy.fabs(potential.vcirc(Cautun20[2], 1.0, quantity=False) - 70.8) < 1e-1
    ), (
        "Bulge circular velocity at the Sun in Cautun20 does not agree with what it should be"
    )
    # at 50 kpc
    assert (
        numpy.fabs(potential.vcirc(Cautun20, 50.0 / ro, quantity=False) - 184.3) < 1e-1
    ), (
        "Total circular velocity at 50 kpc in Cautun20 does not agree with what it should be"
    )
    assert (
        numpy.fabs(potential.vcirc(Cautun20[0], 50.0 / ro, quantity=False) - 166.9)
        < 1e-1
    ), (
        "Halo circular velocity at 50 kpc in Cautun20 does not agree with what it should be"
    )
    assert (
        numpy.fabs(potential.vcirc(Cautun20[1], 50.0 / ro, quantity=False) - 68.9)
        < 1e-1
    ), (
        "Disc circular velocity at 50 kpc in Cautun20 does not agree with what it should be"
    )
    assert (
        numpy.fabs(potential.vcirc(Cautun20[2], 50.0 / ro, quantity=False) - 28.3)
        < 1e-1
    ), (
        "Bulge circular velocity at 50 kpc in Cautun20 does not agree with what it should be"
    )
    # check the enclosed halo mass
    assert (
        numpy.fabs((Cautun20[0].mass(50.0 / ro, quantity=False)) / 10.0**11 - 3.23)
        < 1e-2
    ), (
        "DM halo mass within 50 kpc in Cautun20 does not agree with what it is supposed to be"
    )
    assert (
        numpy.fabs((Cautun20[0].mass(200.0 / ro, quantity=False)) / 10.0**11 - 9.03)
        < 1e-2
    ), (
        "DM halo mass within 50 kpc in Cautun20 does not agree with what it is supposed to be"
    )
    # check the CGM density
    assert (
        numpy.fabs(
            potential.evaluateDensities(Cautun20[3], 1.0, 0.0, use_physical=False)
            * conversion.dens_in_msolpc3(vo, ro)
            * 1.0e5
            - 9.34
        )
        < 1e-2
    ), "CGM density at the Sun in Cautun20 does not agree with what it should be"
    assert (
        numpy.fabs(
            potential.evaluateDensities(Cautun20[3], 50.0 / ro, 0.0, use_physical=False)
            * conversion.dens_in_msolpc3(vo, ro)
            * 1.0e6
            - 6.49
        )
        < 1e-2
    ), "CGM density at 50 kpc in Cautun20 does not agree with what it should be"
    # Halo density at the Sun
    assert (
        numpy.fabs(
            potential.evaluateDensities(Cautun20[0], 1.0, 0.0, use_physical=False)
            * conversion.dens_in_msolpc3(vo, ro)
            * 1.0e3
            - 8.8
        )
        < 5e-2
    ), "Halo density at the Sun in Cautun20 does not agree with what it should be"
    return None


# Test that the Irrgang13 potentials are what they are supposed to be
def test_Irrgang13():
    from galpy.potential.mwpotentials import Irrgang13I, Irrgang13II, Irrgang13III

    # Model I
    ro, vo = Irrgang13I[0]._ro, Irrgang13I[0]._vo
    # Check some numbers from Table 1 of Irrgang13: circular velocity at the Sun
    assert (
        numpy.fabs(potential.vcirc(Irrgang13I, 1.0, quantity=False) - 242.0) < 1e-2
    ), (
        "Circular velocity at the Sun in Irrgang13I does not agree with what it should be"
    )
    # Mass of the bulge
    assert numpy.fabs(Irrgang13I[0].mass(100.0, quantity=False) / 1e9 - 9.5) < 1e-2, (
        "Mass of the bulge in Irrgang13I does not agree with what it should be"
    )
    # Mass of the disk
    assert (
        numpy.fabs(Irrgang13I[1].mass(100.0, 10.0, quantity=False) / 1e10 - 6.6) < 1e-2
    ), "Mass of the disk in Irrgang13I does not agree with what it should be"
    # Mass of the halo (go to edge in Irrgang13I)
    assert (
        numpy.fabs(Irrgang13I[2].mass(200.0 / ro, quantity=False) / 1e12 - 1.8) < 1e-1
    ), "Mass of the halo in Irrgang13I does not agree with what it should be"
    # Escape velocity at the Sun
    assert numpy.fabs(potential.vesc(Irrgang13I, 1.0, quantity=False) - 616.4) < 1e0, (
        "Escape velocity at the Sun in Irrgang13I does not agree with what it should be"
    )
    # Oort A
    assert (
        numpy.fabs(
            0.5
            * (
                potential.vcirc(Irrgang13I, 1.0, use_physical=False)
                - potential.dvcircdR(Irrgang13I, 1.0, use_physical=False)
            )
            * vo
            / ro
            - 15.06
        )
        < 1e-1
    ), "Oort A in Irrgang13I does not agree with what it should be"
    # Oort B
    assert (
        numpy.fabs(
            -0.5
            * (
                potential.vcirc(Irrgang13I, 1.0, use_physical=False)
                + potential.dvcircdR(Irrgang13I, 1.0, use_physical=False)
            )
            * vo
            / ro
            + 13.74
        )
        < 1e-1
    ), "Oort B in Irrgang13I does not agree with what it should be"

    # Model II
    ro, vo = Irrgang13II[0]._ro, Irrgang13II[0]._vo
    # Check some numbers from Table 2 of Irrgang13: circular velocity at the Sun
    assert (
        numpy.fabs(potential.vcirc(Irrgang13II, 1.0, quantity=False) - 240.4) < 3e-2
    ), (
        "Circular velocity at the Sun in Irrgang13II does not agree with what it should be"
    )
    # Mass of the bulge
    assert numpy.fabs(Irrgang13II[0].mass(100.0, quantity=False) / 1e9 - 4.1) < 1e-1, (
        "Mass of the bulge in Irrgang13II does not agree with what it should be"
    )
    # Mass of the disk
    assert (
        numpy.fabs(Irrgang13II[1].mass(100.0, 10.0, quantity=False) / 1e10 - 6.6) < 1e-1
    ), "Mass of the disk in Irrgang13II does not agree with what it should be"
    # Mass of the halo (go to edge in Irrgang13II)
    assert numpy.fabs(Irrgang13II[2].mass(100.0, quantity=False) / 1e12 - 1.6) < 1e-1, (
        "Mass of the halo in Irrgang13II does not agree with what it should be"
    )
    # Escape velocity at the Sun
    assert numpy.fabs(potential.vesc(Irrgang13II, 1.0, quantity=False) - 575.9) < 1e0, (
        "Escape velocity at the Sun in Irrgang13II does not agree with what it should be"
    )
    # Oort A
    assert (
        numpy.fabs(
            0.5
            * (
                potential.vcirc(Irrgang13II, 1.0, use_physical=False)
                - potential.dvcircdR(Irrgang13II, 1.0, use_physical=False)
            )
            * vo
            / ro
            - 15.11
        )
        < 1e-1
    ), "Oort A in Irrgang13II does not agree with what it should be"
    # Oort B
    assert (
        numpy.fabs(
            -0.5
            * (
                potential.vcirc(Irrgang13II, 1.0, use_physical=False)
                + potential.dvcircdR(Irrgang13II, 1.0, use_physical=False)
            )
            * vo
            / ro
            + 13.68
        )
        < 1e-1
    ), "Oort B in Irrgang13II does not agree with what it should be"

    # Model III
    ro, vo = Irrgang13III[0]._ro, Irrgang13III[0]._vo
    # Check some numbers from Table 3 of Irrgang13: circular velocity at the Sun
    assert (
        numpy.fabs(potential.vcirc(Irrgang13III, 1.0, quantity=False) - 239.7) < 3e-2
    ), (
        "Circular velocity at the Sun in Irrgang13III does not agree with what it should be"
    )
    # Mass of the bulge
    assert (
        numpy.fabs(Irrgang13III[0].mass(100.0, quantity=False) / 1e9 - 10.2) < 1e-1
    ), "Mass of the bulge in Irrgang13III does not agree with what it should be"
    # Mass of the disk
    assert (
        numpy.fabs(Irrgang13III[1].mass(100.0, 10.0, quantity=False) / 1e10 - 7.2)
        < 1e-1
    ), "Mass of the disk in Irrgang13III does not agree with what it should be"
    # Escape velocity at the Sun
    assert (
        numpy.fabs(potential.vesc(Irrgang13III, 1.0, quantity=False) - 811.5) < 1e0
    ), (
        "Escape velocity at the Sun in Irrgang13III does not agree with what it should be"
    )
    # Oort A
    assert (
        numpy.fabs(
            0.5
            * (
                potential.vcirc(Irrgang13III, 1.0, use_physical=False)
                - potential.dvcircdR(Irrgang13III, 1.0, use_physical=False)
            )
            * vo
            / ro
            - 14.70
        )
        < 1e-1
    ), "Oort A in Irrgang13III does not agree with what it should be"
    # Oort B
    assert (
        numpy.fabs(
            -0.5
            * (
                potential.vcirc(Irrgang13III, 1.0, use_physical=False)
                + potential.dvcircdR(Irrgang13III, 1.0, use_physical=False)
            )
            * vo
            / ro
            + 14.08
        )
        < 1e-1
    ), "Oort B in Irrgang13III does not agree with what it should be"
    return None


# Test that the Dehnen & Binney (1998) models are what they are supposed to be
def test_DehnenBinney98():
    from galpy.potential.mwpotentials import (
        DehnenBinney98I,
        DehnenBinney98II,
        DehnenBinney98III,
        DehnenBinney98IV,
    )

    check_DehnenBinney98_model(DehnenBinney98I, model="model 1")
    check_DehnenBinney98_model(DehnenBinney98II, model="model 2")
    check_DehnenBinney98_model(DehnenBinney98III, model="model 3")
    check_DehnenBinney98_model(DehnenBinney98IV, model="model 4")
    return None


def check_DehnenBinney98_model(pot, model="model 1"):
    from galpy.util import conversion

    truth = {
        "model 1": {"SigmaR0": 43.3, "vc": 222.0, "Fz": 68.0, "A": 14.4, "B": -13.3},
        "model 2": {"SigmaR0": 52.1, "vc": 217.0, "Fz": 72.2, "A": 14.3, "B": -12.9},
        "model 3": {"SigmaR0": 52.7, "vc": 217.0, "Fz": 72.5, "A": 14.1, "B": -13.1},
        "model 4": {"SigmaR0": 50.7, "vc": 220.0, "Fz": 72.1, "A": 13.8, "B": -13.6},
    }
    phys_kwargs = conversion.get_physical(pot)
    ro = phys_kwargs.get("ro")
    vo = phys_kwargs.get("vo")
    assert (
        numpy.fabs(pot[1].surfdens(1.0, 10.0 / ro) - truth[model]["SigmaR0"]) < 0.2
    ), (
        f"Surface density at R0 in Dehnen & Binney (1998) {model} does not agree with paper value"
    )
    assert numpy.fabs(potential.vcirc(pot, 1.0) - truth[model]["vc"]) < 0.5, (
        f"Circular velocity at R0 in Dehnen & Binney (1998) {model} does not agree with paper value"
    )
    assert (
        numpy.fabs(
            -potential.evaluatezforces(pot, 1.0, 1.1 / ro, use_physical=False)
            * conversion.force_in_2piGmsolpc2(vo, ro)
            - truth[model]["Fz"]
        )
        < 0.2
    ), (
        f"Vertical force at R0 in Dehnen & Binney (1998) {model} does not agree with paper value"
    )
    assert (
        numpy.fabs(
            0.5
            * (
                potential.vcirc(pot, 1.0, use_physical=False)
                - potential.dvcircdR(pot, 1.0, use_physical=False)
            )
            * vo
            / ro
            - truth[model]["A"]
        )
        < 0.05
    ), f"Oort A in Dehnen & Binney (1998) {model} does not agree with paper value"
    assert (
        numpy.fabs(
            -0.5
            * (
                potential.vcirc(pot, 1.0, use_physical=False)
                + potential.dvcircdR(pot, 1.0, use_physical=False)
            )
            * vo
            / ro
            - truth[model]["B"]
        )
        < 0.05
    ), f"Oort A in Dehnen & Binney (1998) {model} does not agree with paper value"
    return None


# Test that the virial setup of NFW works
def test_NFW_virialsetup_wrtmeanmatter():
    H, Om, overdens, wrtcrit = 71.0, 0.32, 201.0, False
    ro, vo = 220.0, 8.0
    conc, mvir = 12.0, 1.1
    np = potential.NFWPotential(
        conc=conc,
        mvir=mvir,
        vo=vo,
        ro=ro,
        H=H,
        Om=Om,
        overdens=overdens,
        wrtcrit=wrtcrit,
    )
    assert (
        numpy.fabs(conc - np.conc(H=H, Om=Om, overdens=overdens, wrtcrit=wrtcrit))
        < 10.0**-6.0
    ), "NFWPotential virial setup's concentration does not work"
    assert (
        numpy.fabs(
            mvir - np.mvir(H=H, Om=Om, overdens=overdens, wrtcrit=wrtcrit) / 10.0**12.0
        )
        < 10.0**-6.0
    ), "NFWPotential virial setup's virial mass does not work"
    return None


def test_NFW_virialsetup_wrtcrit():
    H, Om, overdens, wrtcrit = 71.0, 0.32, 201.0, True
    ro, vo = 220.0, 8.0
    conc, mvir = 12.0, 1.1
    np = potential.NFWPotential(
        conc=conc,
        mvir=mvir,
        vo=vo,
        ro=ro,
        H=H,
        Om=Om,
        overdens=overdens,
        wrtcrit=wrtcrit,
    )
    assert (
        numpy.fabs(conc - np.conc(H=H, Om=Om, overdens=overdens, wrtcrit=wrtcrit))
        < 10.0**-6.0
    ), "NFWPotential virial setup's concentration does not work"
    assert (
        numpy.fabs(
            mvir - np.mvir(H=H, Om=Om, overdens=overdens, wrtcrit=wrtcrit) / 10.0**12.0
        )
        < 10.0**-6.0
    ), "NFWPotential virial setup's virial mass does not work"
    return None


def test_EllipsoidalPotential_evaluate_array_inf():
    tp = potential.PerfectEllipsoidPotential(normalize=1.0, b=0.7, c=0.5)
    val_inf = tp(numpy.inf, 0.0, use_physical=False)
    R_arr = numpy.array([numpy.inf, 1.0])
    z_arr = numpy.array([0.0, 0.1])
    val_arr = tp(R_arr, z_arr, use_physical=False)
    assert numpy.fabs(val_inf - val_arr[0]) < 1e-10, (
        "Scalar and array inf potential results disagree"
    )
    tp2 = potential.PerfectEllipsoidPotential(
        normalize=1.0, b=0.7, c=0.5, zvec=[0.0, numpy.sin(0.3), numpy.cos(0.3)]
    )
    R_fin = numpy.array([0.5, 1.0, 2.0])
    z_fin = numpy.array([0.1, 0.2, 0.3])
    val_na = tp2(R_fin, z_fin, phi=0.5, use_physical=False)
    assert not numpy.any(numpy.isnan(as_numpy(val_na))), (
        "Non-aligned array potential evaluation returned NaN"
    )
    return None


def test_EllipsoidalPotential_array_R_scalar_z():
    # forces and second derivatives at an array of R with a scalar z (as
    # epifreq evaluates them) agree with those at each R alone
    tp = potential.PerfectEllipsoidPotential(normalize=1.0, b=1.0, c=0.5)
    Rs = numpy.array([0.8, 1.2, 1.7])
    for func in (potential.evaluateRforces, potential.evaluateR2derivs):
        arr = as_numpy(func(tp, Rs, 0.1))
        one = numpy.array([as_numpy(func(tp, R, 0.1)) for R in Rs])
        assert numpy.all(numpy.fabs(arr - one) < 1e-14), (
            f"{func.__name__} at an array of R with a scalar z disagrees with its "
            "values at each R"
        )
    assert numpy.all(
        numpy.fabs(
            as_numpy(potential.epifreq(tp, Rs))
            - numpy.array([as_numpy(potential.epifreq(tp, R)) for R in Rs])
        )
        < 1e-14
    ), "epifreq at an array of R disagrees with its values at each R"
    return None


def _check_cache_shapes(pot, methods, shapes, **kwargs):
    # Evaluate each method at the same points in one shape and then in another,
    # with the same instance, and compare to point-by-point evaluation
    n = numpy.prod(shapes[0], dtype=int)
    coords = [
        numpy.linspace(0.6, 1.9, n),
        numpy.linspace(0.3, 0.1, n),
        numpy.linspace(0.2, 2.5, n),
        numpy.linspace(0.1, 0.7, n),
    ]
    for method in methods:
        func = getattr(pot, method)
        expected = numpy.array(
            [
                as_numpy(func(R, z, phi=phi, t=t, use_physical=False, **kwargs))
                for R, z, phi, t in zip(*(c.tolist() for c in coords))
            ]
        )
        for first, second in (shapes, shapes[::-1]):
            # Somewhere else first, such that the cache holds none of the points
            func(3.0, 0.4, phi=0.1, t=0.0, use_physical=False, **kwargs)
            for shape in (first, second):
                R, z, phi, t = (c.reshape(shape)[()] for c in coords)
                val = as_numpy(func(R, z, phi=phi, t=t, use_physical=False, **kwargs))
                assert numpy.shape(val) == shape, (
                    f"{method} of {type(pot).__name__} at points of shape {shape} "
                    f"has shape {numpy.shape(val)} when evaluated at the same points "
                    f"in shapes {first} and then {second}"
                )
                assert numpy.all(
                    numpy.fabs(val - expected.reshape(shape)) < 10.0**-12.0
                ), (
                    f"{method} of {type(pot).__name__} at points of shape {shape} "
                    "disagrees with its values at each point when evaluated at the "
                    f"same points in shapes {first} and then {second}"
                )
    return None


_CACHE_SHAPES = [
    ((4,), (4, 1)),
    ((60,), (6, 10)),
    ((2, 3), (3, 2)),
    ((), (1,)),
]
_CACHE_FORCES = ["Rforce", "zforce", "phitorque"]
_CACHE_2NDDERIVS = [
    "R2deriv",
    "z2deriv",
    "phi2deriv",
    "Rzderiv",
    "Rphideriv",
    "phizderiv",
]


# Regression tests: the caches of the forces and second derivatives were keyed on
# the bytes of the input points only, so evaluating at the same points in a
# different shape returned the cached values in the old shape
@pytest.mark.parametrize("shapes", _CACHE_SHAPES)
@pytest.mark.parametrize("methods", [_CACHE_FORCES, _CACHE_2NDDERIVS])
@pytest.mark.parametrize(
    "potname",
    [
        "TriaxialNFWPotential",
        "TriaxialHernquistPotential",
        "PerfectEllipsoidPotential",
        "TwoPowerTriaxialPotential",
    ],
)
def test_EllipsoidalPotential_cache_shape(potname, methods, shapes):
    pot = getattr(potential, potname)(amp=1.3, a=1.1, b=0.7, c=0.5)
    _check_cache_shapes(pot, methods, shapes)
    return None


@pytest.mark.parametrize("shapes", _CACHE_SHAPES)
@pytest.mark.parametrize("methods", [_CACHE_FORCES, _CACHE_2NDDERIVS])
def test_SoftenedNeedleBarPotential_cache_shape(methods, shapes):
    pot = potential.SoftenedNeedleBarPotential(amp=1.3, omegab=1.2, pa=0.2)
    _check_cache_shapes(pot, methods, shapes)
    return None


def test_ChandrasekharDynamicalFrictionForce_cache_shape():
    # Only supports a single point, as scalars or as arrays of size one
    dens = potential.LogarithmicHaloPotential(normalize=1.0)
    point = numpy.array([1.1, 0.2, 0.4, 0.1, 0.1, 0.9, 0.2])
    for cdf in (
        potential.ChandrasekharDynamicalFrictionForce(GMs=0.1, dens=dens),
        potential.FDMDynamicalFrictionForce(GMs=0.1, m=1e-3, dens=dens),
    ):
        for method in _CACHE_FORCES:
            func = getattr(cdf, method)
            for shapes in (((), (1,)), ((1,), ())):
                # Somewhere else first, such that the cache does not hold the point
                func(3.0, 0.4, phi=0.1, t=0.0, v=[0.2, 0.8, 0.1], use_physical=False)
                vals = []
                for shape in shapes:
                    R, z, phi, t, *v = (c.reshape(shape)[()] for c in point)
                    vals.append(func(R, z, phi=phi, t=t, v=v, use_physical=False))
                    assert numpy.shape(vals[-1]) == shape, (
                        f"{method} of {type(cdf).__name__} at a point of shape {shape} "
                        f"has shape {numpy.shape(vals[-1])} when evaluated at the same "
                        f"point in shapes {shapes[0]} and then {shapes[1]}"
                    )
                assert numpy.fabs(numpy.squeeze(vals[0] - vals[1])) < 10.0**-12.0, (
                    f"{method} of {type(cdf).__name__} depends on the shape of its input"
                )
    return None


@pytest.mark.parametrize("shape", [(3, 3), (3, 4), (4, 3), (2, 5), (4, 1)])
def test_EllipsoidalPotential_rotated_2d_input(shape):
    # rotated ellipsoidal potentials (non-trivial zvec and/or pa) evaluated at 2D
    # arrays agree with those at each point alone
    rng = numpy.random.default_rng(1)
    Rs = rng.uniform(0.5, 2.0, shape)
    zs = rng.uniform(-1.0, 1.0, shape)
    phis = rng.uniform(0.0, 2.0 * numpy.pi, shape)
    for cls in (
        potential.TriaxialNFWPotential,
        potential.TriaxialHernquistPotential,
        potential.PerfectEllipsoidPotential,
        potential.TwoPowerTriaxialPotential,
    ):
        for rot in (
            {"zvec": [0.2, 0.1, 0.9], "pa": 0.3},
            {"zvec": [0.2, 0.1, 0.9]},
            {"pa": 0.3},
        ):
            # (not the same instance: the forces are cached)
            pot, pot1 = cls(b=0.8, c=0.6, **rot), cls(b=0.8, c=0.6, **rot)
            for func in (
                potential.evaluatePotentials,
                potential.evaluateDensities,
                potential.evaluateRforces,
                potential.evaluatezforces,
                potential.evaluatephitorques,
            ):
                arr = as_numpy(func(pot, Rs, zs, phi=phis))
                one = numpy.array(
                    [
                        as_numpy(func(pot1, R, z, phi=phi))
                        for R, z, phi in zip(Rs.flat, zs.flat, phis.flat)
                    ]
                ).reshape(shape)
                assert numpy.shape(arr) == shape, (
                    f"{func.__name__} of a rotated {cls.__name__} at input of shape "
                    f"{shape} has shape {numpy.shape(arr)}"
                )
                assert numpy.all(numpy.fabs(arr - one) <= 1e-12 * numpy.fabs(one)), (
                    f"{func.__name__} of a rotated {cls.__name__} at input of shape "
                    f"{shape} disagrees with its values at each point"
                )
    return None


def test_TriaxialNFW_virialsetup_wrtmeanmatter():
    H, Om, overdens, wrtcrit = 71.0, 0.32, 201.0, False
    ro, vo = 220.0, 8.0
    conc, mvir = 12.0, 1.1
    np = potential.NFWPotential(
        conc=conc,
        mvir=mvir,
        vo=vo,
        ro=ro,
        H=H,
        Om=Om,
        overdens=overdens,
        wrtcrit=wrtcrit,
    )
    tnp = potential.TriaxialNFWPotential(
        b=0.3,
        c=0.7,
        conc=conc,
        mvir=mvir,
        vo=vo,
        ro=ro,
        H=H,
        Om=Om,
        overdens=overdens,
        wrtcrit=wrtcrit,
    )
    assert numpy.fabs(np.a - tnp.a) < 10.0**-10.0, (
        "TriaxialNFWPotential virial setup's concentration does not work"
    )
    assert numpy.fabs(np._amp - tnp._amp * 4.0 * numpy.pi * tnp.a**3) < 10.0**-6.0, (
        "TriaxialNFWPotential virial setup's virial mass does not work"
    )
    return None


def test_TriaxialNFW_virialsetup_wrtcrit():
    H, Om, overdens, wrtcrit = 71.0, 0.32, 201.0, True
    ro, vo = 220.0, 8.0
    conc, mvir = 12.0, 1.1
    np = potential.NFWPotential(
        conc=conc,
        mvir=mvir,
        vo=vo,
        ro=ro,
        H=H,
        Om=Om,
        overdens=overdens,
        wrtcrit=wrtcrit,
    )
    tnp = potential.TriaxialNFWPotential(
        b=0.3,
        c=0.7,
        conc=conc,
        mvir=mvir,
        vo=vo,
        ro=ro,
        H=H,
        Om=Om,
        overdens=overdens,
        wrtcrit=wrtcrit,
    )
    assert numpy.fabs(np.a - tnp.a) < 10.0**-10.0, (
        "TriaxialNFWPotential virial setup's concentration does not work"
    )
    assert numpy.fabs(np._amp - tnp._amp * 4.0 * numpy.pi * tnp.a**3) < 10.0**-6.0, (
        "TriaxialNFWPotential virial setup's virial mass does not work"
    )
    return None


# Test that setting up an NFW potential with rmax,vmax works as expected
def test_NFW_rmaxvmaxsetup():
    rmax, vmax = 1.2, 3.23
    np = potential.NFWPotential(rmax=rmax, vmax=vmax)
    assert numpy.fabs(np.rmax() - rmax) < 10.0**-10.0, (
        "NFWPotential setup with rmax,vmax does not work as expected"
    )
    assert numpy.fabs(np.vmax() - vmax) < 10.0**-10.0, (
        "NFWPotential setup with rmax,vmax does not work as expected"
    )
    return None


def test_conc_attributeerror():
    pp = potential.PowerSphericalPotential(normalize=1.0)
    # This potential doesn't have a scale, so we cannot calculate the concentration
    try:
        pp.conc(220.0, 8.0)
    except AttributeError:
        pass
    else:
        raise AssertionError(
            "conc function for potential w/o scale did not raise AttributeError"
        )
    return None


def test_mvir_attributeerror():
    mp = potential.MiyamotoNagaiPotential(normalize=1.0)
    # Don't think I will ever implement the virial radius for this
    try:
        mp.mvir(220.0, 8.0)
    except AttributeError:
        pass
    else:
        raise AssertionError(
            "mvir function for potential w/o rvir did not raise AttributeError"
        )
    return None


# Test that virial quantities are correctly computed when specifying a different (ro,vo) pair from Potential setup (see issue #290)
def test_NFW_virialquantities_diffrovo():
    from galpy.util import conversion

    H, Om, overdens, wrtcrit = 71.0, 0.32, 201.0, False
    ro_setup, vo_setup = 220.0, 8.0
    ros = [7.0, 8.0, 9.0]
    vos = [220.0, 230.0, 240.0]
    for ro, vo in zip(ros, vos):
        np = potential.NFWPotential(amp=2.0, a=3.0, ro=ro_setup, vo=vo_setup)
        # Computing the overdensity in physical units
        od = (
            np.mvir(ro=ro, vo=vo, H=H, Om=Om, overdens=overdens, wrtcrit=wrtcrit)
            / 4.0
            / numpy.pi
            * 3.0
            / np.rvir(ro=ro, vo=vo, H=H, Om=Om, overdens=overdens, wrtcrit=wrtcrit)
            ** 3.0
        ) * (10.0**6.0 / H**2.0 * 8.0 * numpy.pi / 3.0 / Om * (4.302 * 10.0**-6.0))
        assert numpy.fabs(od - overdens) < 0.1, (
            "NFWPotential's virial quantities computed in physical units with different (ro,vo) from setup are incorrect"
        )
        od = (
            np.mvir(
                ro=ro,
                vo=vo,
                H=H,
                Om=Om,
                overdens=overdens,
                wrtcrit=wrtcrit,
                use_physical=False,
            )
            / 4.0
            / numpy.pi
            * 3.0
            / np.rvir(
                ro=ro,
                vo=vo,
                H=H,
                Om=Om,
                overdens=overdens,
                wrtcrit=wrtcrit,
                use_physical=False,
            )
            ** 3.0
        ) * conversion.dens_in_meanmatterdens(vo, ro, H=H, Om=Om)
        assert numpy.fabs(od - overdens) < 0.01, (
            "NFWPotential's virial quantities computed in internal units with different (ro,vo) from setup are incorrect"
        )
        # Also test concentration
        assert (
            numpy.fabs(
                np.conc(ro=ro, vo=vo, H=H, Om=Om, overdens=overdens, wrtcrit=wrtcrit)
                - np.rvir(ro=ro, vo=vo, H=H, Om=Om, overdens=overdens, wrtcrit=wrtcrit)
                / np._scale
                / ro
            )
            < 0.01
        ), (
            "NFWPotential's concentration computed for different (ro,vo) from setup is incorrect"
        )
    return None


# Test that rmax and vmax are correctly determined for an NFW potential
def test_NFW_rmaxvmax():
    # Setup with rmax,vmax
    rmax, vmax = 1.2, 3.23
    np = potential.NFWPotential(rmax=rmax, vmax=vmax)
    # Now determine rmax and vmax numerically
    rmax_opt = optimize.minimize_scalar(lambda r: -np.vcirc(r), bracket=[0.01, 100.0])[
        "x"
    ]
    assert numpy.fabs(rmax_opt - rmax) < 10.0**-7.0, (
        "NFW rmax() function does not behave as expected"
    )
    assert numpy.fabs(np.vcirc(rmax_opt) - vmax) < 10.0**-8.0, (
        "NFW rmax() function does not behave as expected"
    )
    assert numpy.fabs(np.vcirc(rmax_opt) - np.vmax()) < 10.0**-8.0, (
        "NFW vmax() function does not behave as expected"
    )
    return None


# Tests specific to the exponentially-truncated NFW potential. The generic
# correctness checks (force=-dPhi, 2nd derivs, Poisson, Phi at 0/inf, ...) are
# already covered by the auto-discovered sweep tests; the three below lock in
# the behavior unique to this class: (1) the finite total mass and the mass=
# constructor, (2) the rc->infinity reduction to NFWPotential, and (3) the
# small-r series branch used to avoid catastrophic cancellation in M(<r).
def test_ExpTruncNFW_total_mass():
    # Unlike plain NFW, the exponential cutoff gives a finite total mass
    # M_tot = amp * [exp(alpha)(1+alpha)E1(alpha) - 1] with alpha = a/rc.
    from scipy.special import exp1

    a, rc = 1.3, 2.7
    alpha = a / rc
    Ftot = numpy.exp(alpha) * (1.0 + alpha) * exp1(alpha) - 1.0
    # With amp=1, the total mass equals the dimensionless F(infinity)
    p1 = potential.ExpTruncNFWPotential(amp=1.0, a=a, rc=rc)
    assert numpy.fabs(p1.mass(1e8) - Ftot) < 1e-8, (
        "ExpTruncNFWPotential total mass does not match closed-form F(infinity)"
    )
    # mass(numpy.inf) must return the finite total mass, not NaN (the generic
    # -R^2*rforce gives inf^2*0=NaN; ExpTruncNFW overrides _mass for this)
    assert numpy.fabs(p1.mass(numpy.inf) - Ftot) < 1e-8, (
        "ExpTruncNFWPotential mass(numpy.inf) does not return the finite total mass"
    )
    # The mass= constructor reproduces a requested total mass
    Mtot = 5.0
    p2 = potential.ExpTruncNFWPotential(mass=Mtot, a=a, rc=rc)
    assert numpy.fabs(p2.mass(1e8) - Mtot) < 1e-8, (
        "ExpTruncNFWPotential mass= constructor does not reproduce requested total mass"
    )
    # amp= and mass= are mutually consistent: feeding back the amp=1 total mass
    # must recover amp=1
    p3 = potential.ExpTruncNFWPotential(mass=Ftot, a=a, rc=rc)
    assert numpy.fabs(p3._amp - 1.0) < 1e-10, (
        "ExpTruncNFWPotential mass= and amp= conventions are inconsistent"
    )
    # A Quantity mass turns on physical output and still reproduces the mass
    from galpy.util._optional_deps import _APY_LOADED

    if _APY_LOADED:
        from astropy import units

        p4 = potential.ExpTruncNFWPotential(
            mass=1e11 * units.Msun, a=2.0, rc=20.0, ro=8.0, vo=220.0
        )
        assert p4._roSet and p4._voSet, (
            "ExpTruncNFWPotential with a Quantity mass= should turn on physical output"
        )
        # With physical output on, mass() is returned in Msun (as a float or a
        # Quantity depending on the astropy-units config); handle both
        m4 = p4.mass(1e8)
        if isinstance(m4, units.Quantity):
            m4 = m4.to_value(units.Msun)
        assert numpy.fabs(m4 / 1e11 - 1.0) < 1e-6, (
            "ExpTruncNFWPotential Quantity mass= does not reproduce requested total mass"
        )
    return None


def test_ExpTruncNFW_nfwlimit():
    # As rc -> infinity the exponential cutoff vanishes and ExpTruncNFW reduces
    # to the standard NFWPotential with the same amp and a.
    a, amp = 1.3, 2.0
    etn = potential.ExpTruncNFWPotential(amp=amp, a=a, rc=1e8)
    nfw = potential.NFWPotential(amp=amp, a=a)
    for r in [0.3, 1.0, 3.0, 10.0]:
        assert (
            numpy.fabs(
                potential.evaluatePotentials(etn, r, 0.0)
                - potential.evaluatePotentials(nfw, r, 0.0)
            )
            < 1e-5
        ), (
            "ExpTruncNFWPotential potential does not reduce to NFWPotential as rc -> infinity"
        )
        assert numpy.fabs(etn.rforce(r, 0.0) - nfw.rforce(r, 0.0)) < 1e-5, (
            "ExpTruncNFWPotential force does not reduce to NFWPotential as rc -> infinity"
        )
        assert numpy.fabs(etn.dens(r, 0.0) - nfw.dens(r, 0.0)) < 1e-5, (
            "ExpTruncNFWPotential density does not reduce to NFWPotential as rc -> infinity"
        )
    return None


def test_ExpTruncNFW_smallr_series():
    # Near the origin the closed-form M(<r) suffers catastrophic cancellation,
    # so a Taylor series (_F_series) is used below _small_r_thresh. Check that
    # (a) the series and closed form agree on both sides of the threshold, and
    # (b) the public enclosed mass matches a direct integral of 4 pi r^2 rho
    #     across the branch switch.
    from scipy.integrate import quad

    a, rc = 1.3, 2.7
    p = potential.ExpTruncNFWPotential(amp=1.0, a=a, rc=rc)
    thresh = p._small_r_thresh
    # (a) the two branches agree in a neighborhood of the switch
    rr = thresh * numpy.array([0.5, 0.9, 1.0, 1.1, 2.0])
    fser = as_numpy(p._F_series(rr))
    fclo = as_numpy(p._F_closed(rr))
    assert numpy.all(numpy.fabs(fser - fclo) / numpy.fabs(fclo) < 1e-7), (
        "ExpTruncNFWPotential _F_series and _F_closed disagree near the threshold"
    )
    # (b) public mass() matches direct quadrature on both sides of the switch
    integrand = lambda s: 4.0 * numpy.pi * s**2.0 * p.dens(s, 0.0)
    for r in [0.5 * thresh, 2.0 * thresh, 0.1, 1.0, 5.0]:
        ref = quad(integrand, 0.0, r, epsabs=1e-13, epsrel=1e-13)[0]
        assert numpy.fabs(p.mass(r) - ref) < 1e-7 * numpy.fabs(ref), (
            "ExpTruncNFWPotential enclosed mass does not match direct integral"
        )
    # (c) the radial force at r=0 is the hand-substituted finite limit
    #     -F(r)/r^2 -> -1/(2 a^2), checked as a scalar and within an array (the
    #     r=0 element uses the limit, the others the closed form)
    assert numpy.fabs(p._rforce(numpy.asarray(0.0)) - (-0.5 / a**2)) < 1e-12, (
        "ExpTruncNFWPotential radial force at r=0 is not the analytic -1/(2 a^2) limit"
    )
    small = 1e-5
    assert (
        numpy.fabs(
            p._rforce(numpy.asarray(0.0)) + p._F(numpy.asarray(small)) / small**2
        )
        < 1e-4
    ), "ExpTruncNFWPotential r=0 force limit does not match the small-r extrapolation"
    farr = p._rforce(numpy.array([0.0, 0.5, 1.0]))
    assert farr[0] == -0.5 / a**2, (
        "ExpTruncNFWPotential array radial force does not use the r=0 limit at r=0"
    )
    assert numpy.fabs(farr[1] - (-p._F(numpy.asarray(0.5)) / 0.5**2)) < 1e-12, (
        "ExpTruncNFWPotential array radial force is incorrect away from r=0"
    )
    return None


def test_ExpTruncNFW_smallr_series_c():
    # Exercise the small-r Taylor-series branch of the C enclosed-mass code by
    # integrating a near-radial (low angular momentum) orbit that plunges well
    # below the series threshold 1e-3*min(a,rc). The C orbit must match the
    # pure-Python orbit (which uses the same series) and conserve energy across
    # the plunge -- both would fail if the C series branch were wrong.
    from galpy.orbit import Orbit

    a, rc = 1.5, 8.0
    p = potential.ExpTruncNFWPotential(amp=1.0, a=a, rc=rc)
    ts = numpy.linspace(0.0, 3.0, 3001)
    ic = [1.0, -0.8, 1e-4, 0.0, 0.0, 0.0]  # vT ~ 0 -> near-radial plunge to ~r=0
    oc = Orbit(ic)
    oc.integrate(ts, p, method="dop853_c")
    op = Orbit(ic)
    op.integrate(ts, p, method="dop853")
    # the orbit actually reaches below the series threshold (so the branch runs)
    assert oc.r(ts).min() < 1e-3 * min(a, rc), (
        "ExpTruncNFW plunging orbit did not reach the small-r series regime"
    )
    # C and pure-Python orbits agree (C series branch == Python series branch)
    assert numpy.amax(numpy.fabs(as_numpy(oc.r(ts)) - as_numpy(op.r(ts)))) < 1e-10, (
        "ExpTruncNFWPotential C and Python plunging orbits disagree"
    )
    # energy is conserved across the plunge (series branch is accurate)
    Ec = as_numpy(oc.E(ts))
    assert numpy.amax(numpy.fabs(Ec - Ec[0])) < 1e-10, (
        "ExpTruncNFWPotential energy not conserved through the small-r plunge"
    )
    return None


def test_gsl_special_functions_c():
    # GSL >= 2.9 reports as errors (which abort) what the C potentials met as
    # values before: the upper incomplete gamma function's underflow far
    # outside the core of PowerSphericalPotentialwCutoff and
    # EinastoPotential, and NaN arguments (also of Ci in
    # FDMDynamicalFrictionForce): the C potentials agree with the Python ones
    # far out, and NaN gives NaN
    from galpy.orbit import Orbit
    from galpy.potential.interpRZPotential import eval_force_c, eval_potential_c

    R = numpy.array([0.5, 2.0, 10.0, 100.0])
    z = 0.3 * R
    Rn, zn = numpy.array([numpy.nan, 1.0]), numpy.array([0.1, numpy.nan])
    for p in (
        potential.PowerSphericalPotentialwCutoff(alpha=1.8, rc=0.05),
        potential.EinastoPotential(h=0.05, n=0.5),
    ):
        pc = eval_potential_c(p, R, z)[0]
        assert numpy.all(
            numpy.fabs(pc / as_numpy(potential.evaluatePotentials(p, R, z)) - 1.0)
            < 1e-12
        ), f"{type(p).__name__}'s C potential far outside its core is incorrect"
        for out in (
            eval_potential_c(p, Rn, zn)[0],
            eval_force_c(p, Rn, zn)[0],
            eval_force_c(p, Rn, zn, zforce=True)[0],
        ):
            assert numpy.all(numpy.isnan(out)), (
                f"{type(p).__name__}'s C potential or force at NaN is not NaN"
            )
    nfw = potential.NFWPotential(amp=2.0, a=3.0)
    fdm = potential.FDMDynamicalFrictionForce(GMs=0.01, rhm=0.1, dens=nfw, m=1e-99)
    o = Orbit([numpy.nan, 0.1, 1.0, 0.1, 0.0, 0.0])
    ts = numpy.linspace(0.0, 1.0, 11)
    o.integrate(ts, nfw + fdm, method="rk4_c")
    assert numpy.all(numpy.isnan(as_numpy(o.R(ts)))), (
        "C orbit from NaN with FDM friction"
    )
    return None


def test_ExpTruncNFW_from_nfw():
    # The from_nfw classmethod truncates an existing NFWPotential, inheriting
    # amp and a (so the inner profile is unchanged), with the truncation set by
    # either rc directly or a desired total mass.
    from galpy.util import galpyWarning

    nfw = potential.NFWPotential(amp=2.0, a=1.5)

    # (1) rc input: amp and a inherited, inner profile = NFW * exp(-r/rc)
    rc = 10.0
    p = potential.ExpTruncNFWPotential.from_nfw(nfw, rc=rc)
    assert p._amp == nfw._amp, "from_nfw did not inherit amp"
    assert p.a == nfw.a, "from_nfw did not inherit a"
    assert p.rc == rc, "from_nfw did not set rc"
    for r in [0.05, 0.3, 1.5, 5.0]:
        assert (
            numpy.fabs(
                p.dens(r, 0.0, use_physical=False)
                - nfw.dens(r, 0.0, use_physical=False) * numpy.exp(-r / rc)
            )
            < 1e-12
        ), "from_nfw truncated density is not NFW * exp(-r/rc)"

    # (2) mass input: amp still inherited, total mass equals the request,
    #     and rc is solved consistently
    target = 1.0
    pm = potential.ExpTruncNFWPotential.from_nfw(nfw, mass=target)
    assert pm._amp == nfw._amp, "from_nfw(mass=) should still inherit amp"
    assert numpy.fabs(pm.mass(numpy.inf, use_physical=False) - target) < 1e-10, (
        "from_nfw(mass=) total mass does not match the requested mass"
    )

    # (3) rc and mass are interchangeable (keeping amp): feeding the rc-built
    #     potential's own total mass back through mass= recovers the same rc
    Mtot = p.mass(numpy.inf, use_physical=False)
    p_back = potential.ExpTruncNFWPotential.from_nfw(nfw, mass=Mtot)
    assert numpy.fabs(p_back.rc - rc) < 1e-8, (
        "from_nfw rc<->mass inversion is not self-consistent"
    )

    # (4) physical-unit NFW: the truncated potential inherits the physical state
    nfwq = potential.NFWPotential(amp=2.0, a=1.5, ro=8.0, vo=220.0)
    pq = potential.ExpTruncNFWPotential.from_nfw(nfwq, rc=10.0)
    assert pq._roSet and pq._voSet, "from_nfw did not inherit the physical state"
    # and an internal-units NFW stays internal
    assert not (p._roSet or p._voSet), "from_nfw should not turn physical on"

    # (5) error paths
    with pytest.raises(ValueError):  # neither rc nor mass
        potential.ExpTruncNFWPotential.from_nfw(nfw)
    with pytest.raises(ValueError):  # both rc and mass
        potential.ExpTruncNFWPotential.from_nfw(nfw, rc=1.0, mass=1.0)
    with pytest.raises(TypeError):  # not an NFWPotential
        potential.ExpTruncNFWPotential.from_nfw(
            potential.HernquistPotential(amp=1.0), rc=1.0
        )

    # (6a) a large mass is NOT an error (the NFW has infinite mass, so any finite
    #      mass is reachable); it just gives a large rc and a weak-truncation
    #      warning when rc lands well beyond the virial radius
    rvir = nfw.rvir(use_physical=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pw = potential.ExpTruncNFWPotential.from_nfw(nfw, mass=20.0)
        assert any(
            issubclass(wi.category, galpyWarning)
            and "weak truncation" in str(wi.message)
            for wi in w
        ), "from_nfw did not warn for a truncation well beyond rvir"
    assert pw.rc > 2.0 * rvir, "test setup: expected rc > 2 rvir for the warning"
    assert numpy.fabs(pw.mass(numpy.inf, use_physical=False) - 20.0) < 1e-8, (
        "from_nfw(mass=) with a large mass did not reproduce the requested mass"
    )

    # (6b) a requested mass small enough to force rc < a warns (sharp truncation)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ps = potential.ExpTruncNFWPotential.from_nfw(nfw, mass=0.05)
        assert any(
            issubclass(wi.category, galpyWarning)
            and "sharp truncation" in str(wi.message)
            for wi in w
        ), "from_nfw did not warn for a sub-scale-radius truncation"
    assert ps.rc < nfw.a, "test setup: expected rc < a for the warning case"

    # (6c) a mass so small it would need rc < a/690 still errors (closed-form
    #      total mass overflows there)
    with pytest.raises(ValueError):
        potential.ExpTruncNFWPotential.from_nfw(nfw, mass=1e-8)
    return None


# (F, H, d2Phi/dr2) for a = amp = 1 from 40-digit mpmath quadratures of the
# density: the enclosed mass / amp, the outer-potential integral
# int_x^inf 4 pi r rho dr / (amp/a), and w(x)/(x(1+x)^k) - 2F/x^3, keyed by
# (k, n, rc/a), at x = r/a in _TRUNC_GOLD_X
_TRUNC_GOLD_X = (1e-6, 0.03, 0.4, 2.0, 50.0, 1e4)
_TRUNC_GOLD = {
    (2, 1, 0.5): [
        (4.999993333330833e-13, 0.35518302065259266, -0.6666671666642666),
        (0.00043181796256914145, 0.32609216966838284, -0.6793578764005821),
        (0.04012079972853216, 0.10758362035007189, -0.4760248670766099),
        (0.11695681885675166, 0.005412650713131037, -0.025971230857978766),
        (0.13445638033643986, 6.47097526458727e-07, -2.1505332272438616e-06),
        (0.13450507270454354, 8.332083470818751e-14, -2.6901014290958704e-13),
    ],
    (2, 1, 3.0): [
        (4.999993333340555e-13, 0.7207580935304846, -0.6666652222244889),
        (0.00043256719158149884, 0.6916338364478265, -0.6252922256268854),
        (0.05035120417868512, 0.4364495456674946, -0.3202445807220436),
        (0.3761413329116112, 0.09722473663191959, -0.05557379476636434),
        (0.7374809382379628, 2.3246877038886517e-05, -1.1772112647419548e-05),
        (0.7392308193162845, 2.9995498920210078e-12, -1.4784615486505744e-12),
    ],
    (2, 1, 100.0): [
        (4.999993333340833e-13, 0.9851166081937608, -0.6666651667190665),
        (0.00043258862999815415, 0.9559913954614386, -0.6237414120811542),
        (0.050757580668314546, 0.6994045994481357, -0.3106845996399367),
        (0.4318827199079014, 0.31849787634865967, -0.05243733775830726),
        (2.8480849423137866, 0.008694668137555497, -3.941787887709748e-05),
        (3.635248508617865, 3.3326334409378192e-09, -7.270397047229731e-12),
    ],
    (2, 2, 0.5): [
        (4.999993333320833e-13, 0.2562318736206164, -0.6666691666594666),
        (0.00043104911373415076, 0.22717531160668095, -0.7347075938370115),
        (0.0323716757042176, 0.03757553550725922, -0.5373769850006904),
        (0.05539787409738349, 0.00018040075376250025, -0.013657234768098277),
        (0.05586420823892374, 3.869465093204981e-11, -8.938272549446537e-07),
        (0.05586421066055684, 1.2497916889857517e-22, -1.1172842132111368e-13),
    ],
    (2, 2, 3.0): [
        (4.999993333340277e-13, 0.6329848173733067, -0.6666652777799111),
        (0.00043254573527718137, 0.6038615167441199, -0.6268442278122732),
        (0.04994903154591149, 0.35006704922400905, -0.32956717590178686),
        (0.33119243225879547, 0.04550050750147769, -0.05617088912978762),
        (0.4666214698205837, 4.9898978813027925e-08, -7.465844576802719e-06),
        (0.4666245937027167, 1.6197298264609888e-19, -9.332491874054254e-13),
    ],
    (2, 2, 100.0): [
        (4.999993333340833e-13, 0.9779903988806081, -0.6666651667690664),
        (0.0004325886106849164, 0.9488651870091969, -0.6237428092581718),
        (0.05075721043350409, 0.6922796670930571, -0.3106934373123298),
        (0.43181983273653085, 0.3114185924741785, -0.052443820420570046),
        (2.755700157733004, 0.0052382815261249145, -3.917001836378958e-05),
        (3.1498659021700206, 1.9993810785501289e-13, -6.29973179434404e-12),
    ],
    (2, 3, 0.5): [
        (4.999993333310833e-13, 0.2124883111061194, -0.6666711666546666),
        (0.0004302820978693362, 0.1834659646119885, -0.7897902517097497),
        (0.02664140493290516, 0.01620871542719694, -0.5433744646678534),
        (0.035531997659765585, 7.378749368292458e-06, -0.008871691546926833),
        (0.03554955476998867, 2.7591037466407537e-15, -5.687928763121316e-07),
        (0.035549554770149726, 2.231752271201451e-31, -7.109910954029945e-14),
    ],
    (2, 3, 3.0): [
        (4.99999333334e-13, 0.5812444402180399, -0.6666653333353333),
        (0.000432524280398334, 0.5521220959852249, -0.6283960214836374),
        (0.04955137419554562, 0.2997036634006058, -0.33864850702002275),
        (0.29465154515317304, 0.024208913903562005, -0.05522865779489317),
        (0.36011850905913534, 1.276845760792388e-10, -5.761895790038656e-06),
        (0.36011851651490884, 1.0412461270650486e-26, -7.202370330298177e-13),
    ],
    (2, 3, 100.0): [
        (4.999993333340832e-13, 0.9727793065152417, -0.6666651668190663),
        (0.00043258859137167984, 0.9436540955047411, -0.6237442064350205),
        (0.05075684020249581, 0.6870698516741784, -0.3107022747770258),
        (0.4317569604831117, 0.3062544161660623, -0.05245029793408994),
        (2.672781811071234, 0.0034343767393197108, -3.8827561649188955e-05),
        (2.9105791473145852, 1.427988243087014e-17, -5.821158294628171e-12),
    ],
    (3, 1, 0.5): [
        (4.999990000004999e-13, 0.2765421573592726, -0.9999989999988),
        (0.00042341548007272426, 0.2478747218546355, -0.9688107326265658),
        (0.03263712800639519, 0.06157988506264703, -0.4643744470284068),
        (0.07463084018420477, 0.0014026276035157535, -0.01756838542731481),
        (0.07864022573121467, 9.534921066570123e-09, -1.2582285360496468e-06),
        (0.07864086329373673, 6.248500239550302e-18, -1.5728172658722356e-13),
    ],
    (3, 1, 3.0): [
        (4.999990000014722e-13, 0.44815182292342015, -0.9999970555613555),
        (0.0004241472028398533, 0.41945171304310197, -0.9166395102130913),
        (0.040505550228353344, 0.20434882528828352, -0.3706337661632804),
        (0.1987950544989696, 0.023413520523324766, -0.03687825080422958),
        (0.2725833661916202, 3.424610946946328e-07, -4.3607930283916515e-06),
        (0.2726062706045651, 2.249459955021862e-16, -5.452125412001329e-13),
    ],
    (3, 1, 100.0): [
        (4.999990000014999e-13, 0.4996840134110331, -0.9999970000559998),
        (0.00042416814024829626, 0.47098296881845925, -0.9151430076006184),
        (0.040816043714647025, 0.254788048379555, -0.36443722590779604),
        (0.2221962560460429, 0.055261537611474815, -0.03703794993862136),
        (0.4768522970759767, 0.00011437043030444936, -7.509019494393605e-06),
        (0.4854325914508442, 2.499233488664361e-13, -9.708651729056875e-13),
    ],
    (3, 2, 0.5): [
        (4.999989999995e-13, 0.2156025618403022, -1.0000009999916),
        (0.0004226645929469802, 0.1869686644188137, -1.0222200300638986),
        (0.026636153726820398, 0.023582377453265392, -0.4936384605659162),
        (0.0405006879002262, 5.1776873174471516e-05, -0.01006109405630735),
        (0.04062931174275303, 6.334514913355346e-13, -6.500689863766342e-07),
        (0.04062931178081423, 1.0413988524866576e-26, -8.125862356162845e-14),
    ],
    (3, 2, 3.0): [
        (4.999990000014444e-13, 0.4199726629981869, -0.9999971111167111),
        (0.00042412624795941053, 0.3912734886164596, -0.918137159041866),
        (0.04019819661778606, 0.17725309146617535, -0.3766650300858519),
        (0.1795906499508898, 0.01207900307674773, -0.03602192284275204),
        (0.21301210529331055, 8.166696048437591e-10, -3.4081917446865646e-06),
        (0.21301215437561977, 1.3496527356824693e-23, -4.2602430875123953e-13),
    ],
    (3, 2, 100.0): [
        (4.999990000014999e-13, 0.49941688417203706, -0.9999970001059997),
        (0.00042416812138640423, 0.47071584042151215, -0.9151443558479135),
        (0.0408157609015261, 0.25452191328551216, -0.3644429647907813),
        (0.22217029556108894, 0.05501537332619633, -0.037038861302418014),
        (0.4734107033196959, 7.547013674975856e-05, -7.478077446057518e-06),
        (0.47857351470887116, 1.6659882668701416e-17, -9.57147029416743e-13),
    ],
    (3, 3, 0.5): [
        (4.999989999984999e-13, 0.18467151743723617, -1.0000029999844),
        (0.0004219154929239611, 0.15607108643552922, -1.0753706034106671),
        (0.022165006204801267, 0.010556927962614978, -0.48610684426758755),
        (0.027811627605837153, 2.2126858222157135e-06, -0.0069491376121211005),
        (0.02781679366938052, 4.7415135381550723e-17, -4.450686987099376e-07),
        (0.02781679366938323, 1.9526042486869094e-35, -5.563358733876646e-14),
    ],
    (3, 3, 3.0): [
        (4.999990000014166e-13, 0.40008798906873133, -0.9999971666720666),
        (0.00042410529446875714, 0.37138975012988507, -0.9196346058622797),
        (0.03989422217688487, 0.15844143442768208, -0.3825287740342393),
        (0.16369283426950215, 0.006745297023255576, -0.03477846573624217),
        (0.18115645102431774, 2.19374966689049e-12, -2.898503209430113e-06),
        (0.18115645114980858, 9.110068469570743e-31, -3.6231290229961714e-13),
    ],
    (3, 3, 100.0): [
        (4.999990000014999e-13, 0.4991731868692702, -0.9999970001559995),
        (0.0004241681025245133, 0.4704721439607942, -0.915145704095045),
        (0.04081547809124945, 0.25427921011895643, -0.3644487035294249),
        (0.22214434076581038, 0.054792637285401236, -0.03703977112922326),
        (0.47022377154508727, 5.2028637935545207e-05, -7.446385299075303e-06),
        (0.4736061196464714, 1.2493668584397776e-21, -9.472122392929427e-13),
    ],
}


def _truncated_twopower_beta(beta, interpolate=False):
    # TruncatedTwoPowerSphericalPotential at an outer slope without a closed
    # form, as a class that the tests of the NFW and Hernquist ones loop over
    class cls(potential.TruncatedTwoPowerSphericalPotential):
        def __init__(self, **kw):
            potential.TruncatedTwoPowerSphericalPotential.__init__(
                self, beta=beta, interpolate=interpolate, **kw
            )

    cls.__name__ = (
        f"TruncatedTwoPowerSphericalPotential(beta={beta}, interpolate={interpolate})"
    )
    return cls


_TRUNC_CLASSES = (
    potential.TruncatedNFWPotential,
    potential.TruncatedHernquistPotential,
    _truncated_twopower_beta(2.5),
    _truncated_twopower_beta(4.7),
    _truncated_twopower_beta(3.3, interpolate=True),
)
# (the tables' force is minus the derivative of their potential to ~5e-10)
_TRUNC_TABLES = _TRUNC_CLASSES[4:]


def _forced_backend():
    from galpy.backend import name_of_namespace

    return name_of_namespace(get_namespace()) != "numpy"


def _trunc_classes():
    # under a forced backend, beta = 4.7 runs the same backend quadrature as
    # beta = 2.5, so only it (and the tables)
    if _forced_backend():
        return _TRUNC_CLASSES[:3] + _TRUNC_TABLES
    return _TRUNC_CLASSES


@pytest.mark.parametrize("interpolate", [False, True])
@pytest.mark.parametrize("beta", [1.5, 2.5, 3.5, 4.7])
def test_TruncatedTwoPower_general_vs_quadrature(beta, interpolate):
    # Other outer slopes: the enclosed mass against adaptive quadrature of
    # the density, the potential against -G M(<r)/r - G int_r^inf 4 pi r' rho
    # dr', and the radial force and its derivative against -G M(<r)/r^2 and
    # 4 pi G rho - 2 G M(<r)/r^3, for r << a, r ~ a, r << rc and r >> rc, and
    # truncations well inside and well outside a: both series regimes and the
    # Gauss-Legendre quadrature (or the tables) in between
    from scipy import integrate

    if interpolate and beta != 2.5 and _forced_backend():
        pytest.skip("the backends interpolate the tables the same at every slope")
    amp, a, k = 1.7, 0.6, beta - 1.0
    tol = 1e-10 if interpolate else 1e-12
    # int_X^inf g(s) ds as int_0^(1/X) g(1/v) / v^2 dv (scipy's infinite-range
    # rule is inaccurate for the slow tails of small beta)
    tail = lambda g, X: integrate.quad(
        lambda v: g(1.0 / v) / v**2, 0.0, 1.0 / X, epsabs=0.0, epsrel=1e-13
    )[0]
    quad = lambda g, lo, hi, tau: integrate.quad(
        g,
        lo,
        hi,
        points=[pt for pt in (1.0, tau) if lo < pt < hi] or None,
        epsabs=0.0,
        epsrel=1e-13,
        limit=500,
    )[0]
    for n in (1, 2):
        for tau in (0.5, 3.0, 100.0):
            p = potential.TruncatedTwoPowerSphericalPotential(
                amp=amp, a=a, beta=beta, rc=tau * a, n=n, interpolate=interpolate
            )
            f = lambda s: s * (1.0 + s) ** -k * (1.0 + (s / tau) ** 2) ** -n
            h = lambda s: f(s) / s
            for x in (1e-6, 0.03, 0.4, 2.0, 50.0, 1e4):
                F = quad(f, 0.0, x, tau)
                X = 10.0 * max(x, tau, 1.0)
                H = quad(h, x, X, tau) + tail(h, X)
                r2 = (1.0 + (x / tau) ** 2) ** -n / (x * (1.0 + x) ** k) - 2 * F / x**3
                r = x * a
                for got, want, what, rtol in (
                    (as_numpy(p.mass(r)), amp * F, "mass", tol),
                    (as_numpy(p(r, 0.0)), -amp * (F / x + H) / a, "potential", tol),
                    (as_numpy(p.rforce(r, 0.0)), -amp * F / x**2 / a**2, "rforce", tol),
                    # (the reference cancels at small r)
                    (as_numpy(p.r2deriv(r, 0.0)), amp * r2 / a**3, "r2deriv", 1e-7),
                ):
                    assert numpy.fabs(got / want - 1.0) < rtol, (
                        f"beta={beta} n={n} rc/a={tau} r/a={x}: {what} off by "
                        f"{numpy.fabs(got / want - 1.0):g}"
                    )
            Ftot = quad(f, 0.0, 10.0 * tau, tau) + tail(f, 10.0 * tau)
            assert numpy.fabs(as_numpy(p.mass(numpy.inf)) / (amp * Ftot) - 1.0) < tol
    return None


@pytest.mark.parametrize("interpolate", [False, True])
def test_TruncatedTwoPower_general_closed_forms(interpolate):
    # beta = 3 and 4 are the NFW and Hernquist closed forms; the quadrature
    # (or the tables) at beta = 3 and 4 (+1e-13) agree with them, for a static
    # and a time-dependent rc
    tgrid = numpy.linspace(0.0, 4.0, 9)
    R = numpy.array([1e-4, 0.05, 0.5, 2.0, 30.0, 400.0])
    z = numpy.array([0.0, 0.01, -0.2, 1.0, 10.0, 300.0])
    for cls, beta in (
        (potential.TruncatedNFWPotential, 3.0),
        (potential.TruncatedHernquistPotential, 4.0),
    ):
        for n in (1, 2):
            for kw in (dict(rc=5.0), dict(rc=2.0 + numpy.sin(tgrid), tgrid=tgrid)):
                q = cls(amp=1.3, a=0.8, n=n, **kw)
                for b, tol in (
                    (beta, 0.0),
                    (beta + 1e-13, 1e-10 if interpolate else 1e-12),
                ):
                    p = potential.TruncatedTwoPowerSphericalPotential(
                        amp=1.3, a=0.8, beta=b, n=n, interpolate=interpolate, **kw
                    )
                    assert p._general == (b != beta)
                    for t in (0.0, 1.3, 2.9):
                        for f in (
                            "__call__",
                            "Rforce",
                            "zforce",
                            "dens",
                            "R2deriv",
                            "z2deriv",
                            "Rzderiv",
                        ):
                            got = as_numpy(getattr(p, f)(R, z, t=t))
                            want = as_numpy(getattr(q, f)(R, z, t=t))
                            assert numpy.all(
                                numpy.fabs(got - want) <= tol * numpy.fabs(want)
                            ), f"beta={b} n={n} {kw.keys()}: {f} at t={t}"
                        got = as_numpy(p.mass(R, t=t))
                        want = as_numpy(q.mass(R, t=t))
                        assert numpy.all(numpy.fabs(got / want - 1.0) <= tol)
    return None


def test_TruncatedTwoPower_general_untruncated_limit():
    # rc -> infinity recovers TwoPowerSphericalPotential(alpha=1, beta) with the
    # same amp convention: the density, forces and second derivatives for any
    # beta, the potential for beta > 3 (for 2 < beta <= 3 it converges only as
    # (a/rc)^(beta-2); rc = 1e8 still differs by 1e-10 at beta = 3.5)
    for beta in (1.5, 2.5, 3.5, 4.7):
        q = potential.TwoPowerSphericalPotential(amp=1.3, a=0.8, alpha=1.0, beta=beta)
        fs = ["Rforce", "zforce", "dens", "R2deriv", "Rzderiv"]
        for n in (1, 2):
            p = potential.TruncatedTwoPowerSphericalPotential(
                amp=1.3, a=0.8, beta=beta, rc=1e10, n=n
            )
            for R, z in ((1e-4, 0.0), (0.5, 0.3), (3.0, -1.0), (40.0, 5.0)):
                for f in fs + ["__call__"] * (beta > 3):
                    got = as_numpy(getattr(p, f)(R, z))
                    want = as_numpy(getattr(q, f)(R, z))
                    assert numpy.fabs(got - want) <= 1e-10 * numpy.fabs(want), (
                        f"beta={beta} n={n} does not reduce to TwoPower for {f} "
                        f"at (R,z)=({R},{z})"
                    )
            assert numpy.fabs(as_numpy(p.mass(2.0) / q.mass(2.0)) - 1.0) < 1e-10
        # normalize= sets amp so that the radial force at R = 1 is -normalize
        p = potential.TruncatedTwoPowerSphericalPotential(
            a=0.8, beta=beta, rc=2.0, n=2, normalize=0.6
        )
        assert numpy.fabs(as_numpy(p.Rforce(1.0, 0.0)) + 0.6) < 1e-15
    return None


@pytest.mark.parametrize(
    "cls,k",
    [(potential.TruncatedNFWPotential, 2), (potential.TruncatedHernquistPotential, 3)],
)
def test_TruncatedTwoPower_vs_quadrature(cls, k):
    # The enclosed mass against quadrature of the density, and the potential
    # against -G M(<r)/r - G int_r^inf 4 pi r' rho dr', for r << a, r ~ a, r << rc
    # and r >> rc, and truncations well inside and well outside a: both series
    # regimes and the closed form in between
    amp, a = 1.7, 0.6
    for n in (1, 2, 3):
        for tau in (0.5, 3.0, 100.0):
            p = cls(amp=amp, a=a, rc=tau * a, n=n)
            for x, (F, H, r2) in zip(_TRUNC_GOLD_X, _TRUNC_GOLD[(k, n, tau)]):
                r = x * a
                for got, want, what in (
                    (p.mass(r), amp * F, "mass"),
                    (p(r, 0.0), -amp * (F / x + H) / a, "potential"),
                    (p.rforce(r, 0.0), -amp * F / x**2 / a**2, "rforce"),
                    (p.r2deriv(r, 0.0), amp * r2 / a**3, "r2deriv"),
                ):
                    tol = 1e-12 if what == "r2deriv" else 1e-13
                    assert numpy.fabs(got / want - 1.0) < tol, (
                        f"{cls.__name__} n={n} rc/a={tau} r/a={x}: {what} off by "
                        f"{numpy.fabs(got / want - 1.0):g}"
                    )
    return None


def test_TruncatedTwoPower_untruncated_limit():
    # rc -> infinity recovers NFWPotential and HernquistPotential with the same
    # amp convention (the NFW potential differs by O(a/rc): 1e-16 here)
    for cls, ref in (
        (potential.TruncatedNFWPotential, potential.NFWPotential),
        (potential.TruncatedHernquistPotential, potential.HernquistPotential),
    ):
        q = ref(amp=1.3, a=0.8)
        for n in (1, 2):
            p = cls(amp=1.3, a=0.8, rc=1e16, n=n)
            for R, z in ((1e-4, 0.0), (0.5, 0.3), (3.0, -1.0), (40.0, 5.0)):
                for f in (
                    "__call__",
                    "Rforce",
                    "zforce",
                    "dens",
                    "R2deriv",
                    "z2deriv",
                    "Rzderiv",
                ):
                    got, want = getattr(p, f)(R, z), getattr(q, f)(R, z)
                    assert numpy.fabs(got - want) <= 1e-13 * numpy.fabs(want), (
                        f"{cls.__name__} n={n} does not reduce to {ref.__name__} "
                        f"for {f} at (R,z)=({R},{z})"
                    )
            assert numpy.fabs(p.mass(2.0) / q.mass(2.0) - 1.0) < 1e-13
        # normalize= sets amp so that the radial force at R = 1 is -normalize
        p = cls(a=0.8, rc=2.0, n=2, normalize=0.6)
        assert numpy.fabs(as_numpy(p.Rforce(1.0, 0.0)) + 0.6) < 1e-15
    return None


def test_TruncatedTwoPower_mass_z():
    # mass(R, z) falls through to the general implementation, which matches
    # the density integrated over the slab |z'| < z inside the sphere r < R
    from scipy import integrate

    p = potential.TruncatedNFWPotential(amp=2.0, rc=3.0, n=2)
    R, z = 4.2, 1.3
    want = (
        4.0
        * numpy.pi
        * integrate.dblquad(
            lambda rp, zp: rp * as_numpy(p.dens(rp, 0.0)),
            0.0,
            z,
            lambda zp: zp,
            lambda zp: numpy.sqrt(R**2.0 + zp**2.0),
        )[0]
    )
    assert numpy.fabs(as_numpy(p.mass(R, z)) - want) < 1e-10
    return None


def test_TruncatedTwoPower_series_switches():
    # The small-r Taylor series and the closed form agree at the switch (to
    # round-off), and so do the outer integral's asymptotic series and closed
    # form in the potential; checked for truncations inside, at and outside a
    from galpy.potential.TruncatedTwoPowerSphericalPotential import (
        _LARGE_X,
        _SMALL_X,
        _F_closed,
        _F_series,
        _H_closed,
        _H_series,
        _r2deriv_series,
    )

    for k in (2, 3):
        for n in (1, 2, 3):
            for tau in (0.05, 1.0, 20.0):
                mu, nu = min(1.0, tau), max(1.0, tau)
                x = numpy.asarray(_SMALL_X * mu)
                F = _F_closed(numpy, x, tau, k, n)
                assert numpy.fabs(_F_series(numpy, x, tau, k, n, 0) / F - 1.0) < 1e-13
                r2c = (1.0 + (x / tau) ** 2) ** (-n) / (
                    x * (1.0 + x) ** k
                ) - 2.0 * F / x**3
                r2s = _r2deriv_series(numpy, x, tau, k, n)
                assert numpy.fabs(r2s / r2c - 1.0) < 1e-12
                x = numpy.asarray(_LARGE_X * nu)
                F = _F_closed(numpy, x, tau, k, n)
                phi_c = F / x + _H_closed(numpy, x, tau, k, n)
                phi_s = F / x + _H_series(numpy, x, tau, k, n)
                assert numpy.fabs(phi_s / phi_c - 1.0) < 1e-14
    return None


def _python_orbit(ic, method):
    # (Orbit, method) for a Python-integrated reference orbit: galpy refuses the
    # host (numpy) integrators for the CUDA forces of a forced torch backend on
    # a GPU, so integrate in-backend there
    from galpy.backend import device_type, name_of_namespace
    from galpy.orbit import Orbit

    xp = get_namespace()
    if name_of_namespace(xp) == "torch" and device_type(xp.asarray(0.0)) == "cuda":
        return Orbit(xp.asarray(ic)), "torchode"
    return Orbit(ic), method


def test_TruncatedTwoPower_c_vs_python():
    # C orbits match the Python ones inside the small-r series (r < 0.1 a) and
    # across the outer integral's series switch (r = 10 max(a, rc) = 10); C
    # conserves energy through a near-radial plunge to r < 0.01 a and out past
    # r = 10; integrate_dxdv in C matches central differences of the C orbits.
    # The Python orbits are short: under a forced backend they step eagerly
    from galpy.orbit import Orbit

    for cls in _trunc_classes():
        for n in (1, 2):
            p = cls(amp=1.5, a=0.8, rc=1.0, n=n)
            for ic, tmax, in_regime in (
                ([0.06, 0.05, 0.2, 0.02, 0.1, 0.0], 1.5, lambda r: r.max() < 0.08),
                (
                    [11.0, -1.2, 0.3, 1.0, 0.0, 1.0],
                    2.0,
                    lambda r: r.min() < 10 < r.max(),
                ),
            ):
                ts = numpy.linspace(0.0, tmax, 121)
                oc = Orbit(ic)
                oc.integrate(ts, p, method="dop853_c", rtol=1e-12, atol=1e-12)
                op, method = _python_orbit(ic, "dop853")
                op.integrate(ts, p, method=method, rtol=1e-12, atol=1e-12)
                xyz = lambda o: numpy.array(
                    [as_numpy(o.x(ts)), as_numpy(o.y(ts)), as_numpy(o.z(ts))]
                )
                assert numpy.amax(numpy.fabs(xyz(oc) - xyz(op))) < 1e-9, (
                    f"{cls.__name__} n={n}: C and Python orbits disagree"
                )
                assert in_regime(as_numpy(oc.r(ts))), "orbit misses its regime"
            ts = numpy.linspace(0.0, 10.0, 1001)
            for ic in (
                [1.0, -0.8, 1e-4, 0.0, 0.0, 0.0],  # plunges to r < 0.01 a
                [3.0, 1.4, 0.3, 0.5, 0.4, 1.0],  # out to r > 10 rc
            ):
                oc = Orbit(ic)
                oc.integrate(ts, p, method="dop853_c", rtol=1e-14, atol=1e-14)
                E = as_numpy(oc.E(ts))
                tol = 1e-9 if cls in _TRUNC_TABLES else 1e-10
                assert numpy.amax(numpy.fabs(E / E[0] - 1.0)) < tol, (
                    f"{cls.__name__} n={n}: energy not conserved in C"
                )
            assert numpy.amax(as_numpy(oc.r(ts))) > 10.0
            # integrate_dxdv in C against central differences
            ic = numpy.array([1.0, 0.1, 0.9, 0.05, 0.2, 0.3])
            ts2 = numpy.linspace(0.0, 3.0, 31)
            o = Orbit(ic)
            o.integrate_dxdv(
                numpy.eye(6)[0], ts2, p, method="dop853_c", rectIn=True,
                rectOut=True, rtol=1e-12, atol=1e-12,
            )  # fmt: skip
            eps = 1e-6
            rect = lambda o: (
                numpy.array(
                    [as_numpy(f(ts2)) for f in (o.x, o.y, o.z, o.vx, o.vy, o.vz)]
                ).T
            )
            ics = []
            for s in (1.0, -1.0):
                x, y, z = ic[0] * numpy.cos(ic[5]), ic[0] * numpy.sin(ic[5]), ic[3]
                vx = ic[1] * numpy.cos(ic[5]) - ic[2] * numpy.sin(ic[5])
                vy = ic[1] * numpy.sin(ic[5]) + ic[2] * numpy.cos(ic[5])
                R = numpy.sqrt((x + s * eps) ** 2 + y**2)
                phi = numpy.arctan2(y, x + s * eps)
                vR = vx * numpy.cos(phi) + vy * numpy.sin(phi)
                vT = -vx * numpy.sin(phi) + vy * numpy.cos(phi)
                oo = Orbit([R, vR, vT, z, ic[4], phi])
                oo.integrate(ts2, p, method="dop853_c", rtol=1e-12, atol=1e-12)
                ics.append(rect(oo))
            fd = (ics[0] - ics[1]) / (2.0 * eps)
            assert numpy.amax(numpy.fabs(as_numpy(o.getOrbit_dxdv()) - fd)) < 1e-6, (
                f"{cls.__name__} n={n}: integrate_dxdv disagrees with central differences"
            )
    return None


def test_TruncatedTwoPower_c_evaluation():
    # The C potential, forces and second derivatives match Python in the
    # small-r series (r < 0.1 a), the closed form and the outer series (r > 10
    # rc), for a static rc and for an rc(t) before tgrid starts (held at its
    # first value) and inside it; a planar C orbit in a time-dependent
    # potential matches the full C orbit in z = 0
    from galpy.orbit import Orbit
    from galpy.potential.interpRZPotential import (
        eval_2ndderiv_c,
        eval_force_c,
        eval_potential_c,
    )

    R = numpy.array([0.005, 0.03, 0.5, 2.0, 15.0, 40.0])
    z = numpy.array([0.002, -0.01, 0.3, -1.0, 5.0, 20.0])
    tgrid = numpy.array([1.0, 2.0, 3.0, 4.0])
    for cls in _trunc_classes():
        for n in (1, 2):
            for p in (
                cls(amp=1.5, a=0.8, rc=1.0, n=n),
                cls(amp=1.5, a=0.8, rc=[1.0, 2.0, 1.5, 1.2], tgrid=tgrid, n=n),
                cls(amp=1.5, a=0.8, rc=[1.0, 2.0, 1.5, 1.2], tgrid=tgrid - 2.3, n=n),
            ):
                for got, want in (
                    (eval_potential_c(p, R, z)[0], p(R, z)),
                    (eval_force_c(p, R, z)[0], p.Rforce(R, z)),
                    (eval_force_c(p, R, z, zforce=True)[0], p.zforce(R, z)),
                    (eval_2ndderiv_c(p, R, z, deriv="R2deriv")[0], p.R2deriv(R, z)),
                    (eval_2ndderiv_c(p, R, z, deriv="z2deriv")[0], p.z2deriv(R, z)),
                    (eval_2ndderiv_c(p, R, z, deriv="Rzderiv")[0], p.Rzderiv(R, z)),
                ):
                    assert numpy.all(numpy.fabs(got / as_numpy(want) - 1.0) < 1e-12), (
                        f"{cls.__name__} n={n}: C and Python disagree: {got}, {want}"
                    )
        p = cls(amp=1.5, a=0.8, rc=[1.0, 2.0, 1.5, 1.2], tgrid=tgrid - 1.0, n=2)
        ts = numpy.linspace(0.0, 3.0, 31)
        o3 = Orbit([1.0, 0.1, 0.9, 0.0, 0.0, 0.3])
        o3.integrate(ts, p, method="dop853_c", rtol=1e-12, atol=1e-12)
        o2 = Orbit([1.0, 0.1, 0.9, 0.3])
        o2.integrate(ts, p, method="dop853_c", rtol=1e-12, atol=1e-12)
        for f in ("x", "y", "vx", "vy"):
            d = as_numpy(getattr(o2, f)(ts)) - as_numpy(getattr(o3, f)(ts))
            assert numpy.amax(numpy.fabs(d)) < 1e-10, (
                f"{cls.__name__}: planar and full C orbits disagree in {f}"
            )
    return None


def test_TruncatedTwoPower_timedep():
    # A time-dependent rc equals the static potential with that rc at each node,
    # is held at its end values outside tgrid, and follows the not-a-knot cubic
    # spline in log rc in between; mass(r, t) follows rc(t)
    from scipy.interpolate import CubicSpline

    tgrid = numpy.linspace(0.0, 4.0, 9)
    rcs = 2.0 + numpy.sin(tgrid)
    spl = lambda t: numpy.exp(CubicSpline(tgrid, numpy.log(rcs))(t))
    for cls in _trunc_classes():
        # (the tables interpolate in rc as well)
        tol = 1e-10 if cls in _TRUNC_TABLES else 1e-14
        p = cls(amp=1.3, a=0.7, rc=rcs, n=2, tgrid=tgrid)
        for t, rc in list(zip(tgrid, rcs)) + [
            (-3.0, rcs[0]),
            (7.0, rcs[-1]),
            (1.37, spl(1.37)),
            (3.9, spl(3.9)),
        ]:
            q = cls(amp=1.3, a=0.7, rc=rc, n=2)
            for R, z in ((0.01, 0.0), (0.5, 0.3), (3.0, -1.0), (40.0, 5.0)):
                for f in ("__call__", "Rforce", "zforce", "dens", "R2deriv", "Rzderiv"):
                    got, want = getattr(p, f)(R, z, t=t), getattr(q, f)(R, z)
                    assert numpy.fabs(got - want) <= tol * numpy.fabs(want), (
                        f"{cls.__name__}: time-dependent {f} at t={t} does not "
                        "match the static potential with rc(t)"
                    )
            assert numpy.fabs(p.mass(2.5, t=t) / q.mass(2.5) - 1.0) < tol
    # A radius that drops by 10x per unit time stays positive in between (a
    # spline through rc itself reaches -7e-4 at t=1.5); the spline in log rc
    # reproduces the exponential exactly
    p = potential.TruncatedNFWPotential(
        a=0.5, rc=[1.0, 0.1, 0.01, 0.001], tgrid=[0.0, 1.0, 2.0, 3.0]
    )
    for t in (0.5, 1.5, 2.25):
        q = potential.TruncatedNFWPotential(a=0.5, rc=10.0**-t)
        assert numpy.fabs(p.Rforce(1.0, 0.0, t=t) / q.Rforce(1.0, 0.0) - 1.0) < 1e-13
    return None


@pytest.mark.parametrize("cls", [_TRUNC_CLASSES[1], _TRUNC_CLASSES[4]])
def test_TruncatedTwoPower_timedep_movingobject(cls):
    # A time-dependent kernel as the pot of a MovingObjectPotential: C and Python
    # (odeint) orbits agree (log rc linear in t, so the spline has no knots for
    # the adaptive step control to trip over), and the orbit converges (at second order) to
    # one integrated through a piecewise-static construction with rc evaluated at
    # each segment's midpoint
    from galpy.orbit import Orbit

    host = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9)
    sat = Orbit([1.5, 0.0, 0.9, 0.2, 0.1, 0.0])
    tsat = numpy.linspace(-0.5, 3.5, 801)
    sat.integrate(tsat, host, method="dop853_c")
    tgrid = numpy.linspace(0.0, 3.0, 13)
    rc0 = lambda t: 0.6 * numpy.exp(-0.3 * t)
    kern = cls(amp=0.05, a=0.1, rc=rc0(tgrid), n=1, tgrid=tgrid)
    pot = host + potential.MovingObjectPotential(sat, pot=kern)
    ic = [1.2, 0.1, 1.0, 0.1, 0.0, 0.3]
    ts = numpy.linspace(0.0, 3.0, 301)
    oc = Orbit(ic)
    oc.integrate(ts, pot, method="dop853_c", rtol=1e-12, atol=1e-12)
    op, method = _python_orbit(ic, "odeint")
    op.integrate(ts, pot, method=method, rtol=1e-12, atol=1e-12)
    xyz = lambda o, t: numpy.array([o.x(t), o.y(t), o.z(t)])
    assert numpy.amax(numpy.fabs(xyz(oc, ts) - xyz(op, ts))) < 1e-8
    errs = []
    for nseg in (15, 30):
        tb = numpy.linspace(0.0, 3.0, nseg + 1)
        vxvv = ic
        for t0, t1 in zip(tb[:-1], tb[1:]):
            k = cls(amp=0.05, a=0.1, rc=rc0(0.5 * (t0 + t1)), n=1)
            o = Orbit(vxvv)
            o.integrate(
                numpy.linspace(t0, t1, 3),
                host + potential.MovingObjectPotential(sat, pot=k),
                method="dop853_c",
                rtol=1e-12,
                atol=1e-12,
            )
            vxvv = o.getOrbit()[-1]
        o_end = Orbit(vxvv)
        errs.append(numpy.amax(numpy.fabs(xyz(o_end, 0.0) - xyz(oc, 3.0))))
    assert errs[1] < 0.35 * errs[0] and errs[1] < 1e-4, (
        f"piecewise-static orbits do not converge to the time-dependent one: {errs}"
    )
    return None


def test_TruncatedTwoPower_pickle_and_errors():
    import pickle

    tgrid = numpy.linspace(0.0, 2.0, 5)
    p = potential.TruncatedNFWPotential(
        amp=1.1, a=0.5, rc=1.0 + tgrid, n=2, tgrid=tgrid
    )
    q = pickle.loads(pickle.dumps(p))
    assert q.Rforce(0.8, 0.1, t=0.7) == p.Rforce(0.8, 0.1, t=0.7)
    for interpolate in (False, True):
        p = potential.TruncatedTwoPowerSphericalPotential(
            amp=1.1, a=0.5, beta=2.7, rc=1.0 + tgrid, n=2, tgrid=tgrid,
            interpolate=interpolate,
        )  # fmt: skip
        q = pickle.loads(pickle.dumps(p))
        assert as_numpy(q.Rforce(0.8, 0.1, t=0.7)) == as_numpy(
            p.Rforce(0.8, 0.1, t=0.7)
        )
    for beta in (1.0, 0.5):
        with pytest.raises(ValueError, match="beta= must be > 1"):
            potential.TruncatedTwoPowerSphericalPotential(beta=beta)
    with pytest.raises(ValueError, match="positive integer"):
        potential.TruncatedNFWPotential(n=1.5)
    with pytest.raises(ValueError, match="positive integer"):
        potential.TruncatedHernquistPotential(n=0)
    with pytest.raises(ValueError, match="one value per tgrid time"):
        potential.TruncatedNFWPotential(rc=[1.0, 2.0], tgrid=tgrid)
    with pytest.raises(ValueError, match="strictly increasing"):
        potential.TruncatedNFWPotential(rc=[1.0, 2.0], tgrid=[1.0, 0.0])
    with pytest.raises(ValueError, match="rc= must be positive"):
        potential.TruncatedNFWPotential(rc=0.0)
    with pytest.raises(ValueError, match="rc= must be positive"):
        potential.TruncatedHernquistPotential(rc=[1.0, -0.1], tgrid=[0.0, 1.0])
    return None


def test_LinShuReductionFactor():
    # Test that the LinShuReductionFactor is implemented correctly, by comparing to figure 1 in Lin & Shu (1966)
    from galpy.potential import (
        LinShuReductionFactor,
        LogarithmicHaloPotential,
        epifreq,
        omegac,
    )

    lp = LogarithmicHaloPotential(normalize=1.0)  # work in flat rotation curve
    # nu^2 = 0.2, x=4 for m=2,sigmar=0.1
    # w/ nu = m(OmegaP-omegac)/epifreq, x=sr^2*k^2/epifreq^2
    R, m, sr = 0.9, 2.0, 0.1
    tepi, tomegac = epifreq(lp, R), omegac(lp, R)
    OmegaP = tepi * numpy.sqrt(0.2) / m + tomegac  # leads to nu^2 = 0.2
    k = numpy.sqrt(4.0) * tepi / sr
    assert (
        numpy.fabs(LinShuReductionFactor(lp, R, sr, m=m, k=k, OmegaP=OmegaP) - 0.18)
        < 0.01
    ), "LinShuReductionFactor does not agree w/ Figure 1 from Lin & Shu (1966)"
    # nu^2 = 0.8, x=10
    OmegaP = tepi * numpy.sqrt(0.8) / m + tomegac  # leads to nu^2 = 0.8
    k = numpy.sqrt(10.0) * tepi / sr
    assert (
        numpy.fabs(LinShuReductionFactor(lp, R, sr, m=m, k=k, OmegaP=OmegaP) - 0.04)
        < 0.01
    ), "LinShuReductionFactor does not agree w/ Figure 1 from Lin & Shu (1966)"
    # Similar test, but using a nonaxiPot= input
    from galpy.potential import SteadyLogSpiralPotential

    sp = SteadyLogSpiralPotential(m=2.0, omegas=OmegaP, alpha=k * R)
    assert numpy.fabs(LinShuReductionFactor(lp, R, sr, nonaxiPot=sp) - 0.04) < 0.01, (
        "LinShuReductionFactor does not agree w/ Figure 1 from Lin & Shu (1966)"
    )
    # Test exception
    try:
        LinShuReductionFactor(lp, R, sr)
    except OSError:
        pass
    else:
        raise AssertionError(
            "LinShuReductionFactor w/o nonaxiPot set or k=,m=,OmegaP= set did not raise IOError"
        )
    return None


def test_nemoaccname():
    # There is no real good way to test this (I think), so I'm just testing to
    # what I think is the correct output now to make sure this isn't
    # accidentally changed
    # Log
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    assert lp.nemo_accname() == "LogPot", "Logarithmic potential's NEMO name incorrect"
    # NFW
    np = potential.NFWPotential(normalize=1.0)
    assert np.nemo_accname() == "NFW", "NFW's NEMO name incorrect"
    # Miyamoto-Nagai
    mp = potential.MiyamotoNagaiPotential(normalize=1.0)
    assert mp.nemo_accname() == "MiyamotoNagai", "MiyamotoNagai's NEMO name incorrect"
    # Power-spherical w/ cut-off
    pp = potential.PowerSphericalPotentialwCutoff(normalize=1.0)
    assert pp.nemo_accname() == "PowSphwCut", (
        "Power-spherical potential w/ cuto-ff's NEMO name incorrect"
    )
    # MN3ExponentialDiskPotential
    mp = potential.MN3ExponentialDiskPotential(normalize=1.0)
    assert mp.nemo_accname() == "MiyamotoNagai+MiyamotoNagai+MiyamotoNagai", (
        "MN3ExponentialDiskPotential's NEMO name incorrect"
    )
    # Plummer
    pp = potential.PlummerPotential(normalize=1.0)
    assert pp.nemo_accname() == "Plummer", "PlummerPotential's NEMO name incorrect"
    # Hernquist
    hp = potential.HernquistPotential(normalize=1.0)
    assert hp.nemo_accname() == "Dehnen", "HernquistPotential's NEMO name incorrect"
    return None


def test_nemoaccnamepars_attributeerror():
    # Use BurkertPotential (unlikely that I would implement that one in NEMO soon)
    bp = potential.BurkertPotential(normalize=1.0)
    try:
        bp.nemo_accname()
    except AttributeError:
        pass
    else:
        raise AssertionError(
            "nemo_accname for potential w/o accname does not raise AttributeError"
        )
    try:
        bp.nemo_accpars(220.0, 8.0)
    except AttributeError:
        pass
    else:
        raise AssertionError(
            "nemo_accpars for potential w/o accname does not raise AttributeError"
        )
    return None


def test_nemoaccnames():
    # Just test MWPotential2014 and a single potential
    # MWPotential2014
    assert (
        potential.nemo_accname(potential.MWPotential2014)
        == "PowSphwCut+MiyamotoNagai+NFW"
    ), "MWPotential2014's NEMO name is incorrect"
    # Power-spherical w/ cut-off
    pp = potential.PowerSphericalPotentialwCutoff(normalize=1.0)
    assert potential.nemo_accname(pp) == "PowSphwCut", (
        "Power-spherical potential w/ cut-off's NEMO name incorrect"
    )
    return None


def test_nemoaccpars():
    # Log
    lp = potential.LogarithmicHaloPotential(
        amp=2.0, core=3.0, q=27.0
    )  # completely ridiculous, but tests scalings
    vo, ro = 2.0, 3.0
    vo /= 1.0227121655399913
    ap = lp.nemo_accpars(vo, ro).split(",")
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, (
        "Logarithmic potential's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[1]) - 8.0) < 10.0**-8.0, (
        "Logarithmic potential's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[2]) - 729.0) < 10.0**-8.0, (
        "Logarithmic potential's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[3]) - 1.0) < 10.0**-8.0, (
        "Logarithmic potential's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[4]) - 27.0) < 10.0**-8.0, (
        "Logarithmic potential's NEMO accpars incorrect"
    )
    # Miyamoto-Nagai
    mp = potential.MiyamotoNagaiPotential(amp=3.0, a=2.0, b=5.0)
    vo, ro = 7.0, 9.0
    vo /= 1.0227121655399913
    ap = mp.nemo_accpars(vo, ro).split(",")
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, (
        "MiyamotoNagai's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[1]) - 1323.0) < 10.0**-5.0, (
        "MiyamotoNagai's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[2]) - 18.0) < 10.0**-8.0, (
        "MiyamotoNagai's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[3]) - 45.0) < 10.0**-8.0, (
        "MiyamotoNagai's NEMO accpars incorrect"
    )
    # Power-spherical w/ cut-off
    pp = potential.PowerSphericalPotentialwCutoff(amp=3.0, alpha=4.0, rc=5.0)
    vo, ro = 7.0, 9.0
    vo /= 1.0227121655399913
    ap = pp.nemo_accpars(vo, ro).split(",")
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, (
        "Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[1]) - 11907.0) < 10.0**-4.0, (
        "Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[2]) - 4.0) < 10.0**-8.0, (
        "Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[3]) - 45.0) < 10.0**-8.0, (
        "Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    # NFW
    np = potential.NFWPotential(amp=1.0 / 0.2162165954, a=1.0 / 16)
    vo, ro = 3.0, 4.0
    vo /= 1.0227121655399913
    ap = np.nemo_accpars(vo, ro).split(",")
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, "NFW's NEMO accpars incorrect"
    assert numpy.fabs(float(ap[1]) - 0.25) < 10.0**-8.0, "NFW's NEMO accpars incorrect"
    assert numpy.fabs(float(ap[2]) - 12.0) < 10.0**-8.0, "NFW's NEMO accpars incorrect"
    # MN3ExponentialDiskPotential
    mn = potential.MN3ExponentialDiskPotential(normalize=1.0, hr=2.0, hz=0.5)
    vo, ro = 3.0, 4.0
    ap = mn.nemo_accpars(vo, ro).replace("#", ",").split(",")
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, (
        "MN3ExponentialDiskPotential 's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[4]) - 0) < 10.0**-8.0, (
        "MN3ExponentialDiskPotential 's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[8]) - 0) < 10.0**-8.0, (
        "MN3ExponentialDiskPotential 's NEMO accpars incorrect"
    )
    # Test ratios
    assert (
        numpy.fabs(float(ap[1]) / float(ap[5]) - mn._mn3[0]._amp / mn._mn3[1]._amp)
        < 10.0**-8.0
    ), "MN3ExponentialDiskPotential 's NEMO accpars incorrect"
    assert (
        numpy.fabs(float(ap[1]) / float(ap[9]) - mn._mn3[0]._amp / mn._mn3[2]._amp)
        < 10.0**-8.0
    ), "MN3ExponentialDiskPotential 's NEMO accpars incorrect"
    assert (
        numpy.fabs(float(ap[2]) / float(ap[6]) - mn._mn3[0]._a / mn._mn3[1]._a)
        < 10.0**-8.0
    ), "MN3ExponentialDiskPotential 's NEMO accpars incorrect"
    assert (
        numpy.fabs(float(ap[2]) / float(ap[10]) - mn._mn3[0]._a / mn._mn3[2]._a)
        < 10.0**-8.0
    ), "MN3ExponentialDiskPotential 's NEMO accpars incorrect"
    assert numpy.fabs(float(ap[3]) / float(ap[7]) - 1.0) < 10.0**-8.0, (
        "MN3ExponentialDiskPotential 's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[3]) / float(ap[11]) - 1.0) < 10.0**-8.0, (
        "MN3ExponentialDiskPotential 's NEMO accpars incorrect"
    )
    # Plummer
    pp = potential.PlummerPotential(amp=3.0, b=5.0)
    vo, ro = 7.0, 9.0
    vo /= 1.0227121655399913
    ap = pp.nemo_accpars(vo, ro).split(",")
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, "Plummer's NEMO accpars incorrect"
    assert numpy.fabs(float(ap[1]) - 1323.0) < 10.0**-5.0, (
        "Plummer's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[2]) - 45.0) < 10.0**-8.0, (
        "Plummer's NEMO accpars incorrect"
    )
    # Hernquist
    hp = potential.HernquistPotential(amp=2.0, a=1.0 / 4.0)
    vo, ro = 3.0, 4.0
    vo /= 1.0227121655399913
    ap = hp.nemo_accpars(vo, ro).split(",")
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, (
        "Hernquist's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[1]) - 1.0) < 10.0**-8.0, (
        "Hernquist's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[2]) - 9.0 * 4) < 10.0**-7.0, (
        "Hernquist's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[3]) - 1.0) < 10.0**-8.0, (
        "Hernquist's NEMO accpars incorrect"
    )
    return None


def test_nemoaccparss():
    # Just combine a few of the above ones
    # Miyamoto + PowerSpherwCut
    mp = potential.MiyamotoNagaiPotential(amp=3.0, a=2.0, b=5.0)
    pp = potential.PowerSphericalPotentialwCutoff(amp=3.0, alpha=4.0, rc=5.0)
    vo, ro = 7.0, 9.0
    vo /= 1.0227121655399913
    ap = potential.nemo_accpars(mp, vo, ro).split(",")
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, (
        "MiyamotoNagai's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[1]) - 1323.0) < 10.0**-5.0, (
        "MiyamotoNagai's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[2]) - 18.0) < 10.0**-8.0, (
        "MiyamotoNagai's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[3]) - 45.0) < 10.0**-8.0, (
        "MiyamotoNagai's NEMO accpars incorrect"
    )
    # PowSpherwCut
    ap = potential.nemo_accpars(pp, vo, ro).split(",")
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, (
        "Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[1]) - 11907.0) < 10.0**-4.0, (
        "Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[2]) - 4.0) < 10.0**-8.0, (
        "Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[3]) - 45.0) < 10.0**-8.0, (
        "Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    # Combined
    apc = potential.nemo_accpars(mp + pp, vo, ro).split("#")
    ap = apc[0].split(",")  # should be MN
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, (
        "Miyamoto+Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[1]) - 1323.0) < 10.0**-5.0, (
        "Miyamoto+Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[2]) - 18.0) < 10.0**-8.0, (
        "Miyamoto+Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[3]) - 45.0) < 10.0**-8.0, (
        "Miyamoto+Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    ap = apc[1].split(",")  # should be PP
    assert numpy.fabs(float(ap[0]) - 0) < 10.0**-8.0, (
        "Miyamoto+Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[1]) - 11907.0) < 10.0**-4.0, (
        "Miyamoto+Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[2]) - 4.0) < 10.0**-8.0, (
        "Miyamoto+Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    assert numpy.fabs(float(ap[3]) - 45.0) < 10.0**-8.0, (
        "Miyamoto+Power-spherical potential w/ cut-off's NEMO accpars incorrect"
    )
    return None


def test_MN3ExponentialDiskPotential_inputs():
    # Test the inputs of the MN3ExponentialDiskPotential
    # IOError for hz so large that b is negative
    try:
        mn = potential.MN3ExponentialDiskPotential(amp=1.0, hz=50.0)
    except OSError:
        pass
    else:
        raise AssertionError(
            "MN3ExponentialDiskPotential with ridiculous hz should have given IOError, but didn't"
        )
    # Warning when b/Rd > 3 or (b/Rd > 1.35 and posdens)
    # Turn warnings into errors to test for them
    import warnings

    from galpy.util import galpyWarning

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", galpyWarning)
        mn = MN3ExponentialDiskPotential(normalize=1.0, hz=1.438, hr=1.0)
        # Should raise warning bc of MN3ExponentialDiskPotential,
        # might raise others
        raisedWarning = False
        for wa in w:
            raisedWarning = "MN3ExponentialDiskPotential" in str(wa.message)
            if raisedWarning:
                break
        assert raisedWarning, (
            "MN3ExponentialDiskPotential w/o posdens, but with b/Rd > 3 did not raise galpyWarning"
        )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", galpyWarning)
        mn = MN3ExponentialDiskPotential(normalize=1.0, hr=1.0, hz=0.7727, posdens=True)
        raisedWarning = False
        for wa in w:
            raisedWarning = "MN3ExponentialDiskPotential" in str(wa.message)
            if raisedWarning:
                break
        assert raisedWarning, (
            "MN3ExponentialDiskPotential w/o posdens, but with b/Rd > 1.35 did not raise galpyWarning"
        )
    return None


def test_MN3ExponentialDiskPotential_hz():
    # Test that we correctly convert from hz/Rd to b/Rd
    # exp
    mn = potential.MN3ExponentialDiskPotential(amp=1.0, hr=1.0, hz=1.0, sech=False)
    assert numpy.fabs(mn._brd - 1.875) < 0.05, (
        "b/Rd not computed correctly for exponential profile"
    )
    mn = potential.MN3ExponentialDiskPotential(amp=1.0, hr=2.0, hz=1.0, sech=False)
    assert numpy.fabs(mn._brd - 0.75) < 0.05, (
        "b/Rd not computed correctly for exponential profile"
    )
    # sech
    mn = potential.MN3ExponentialDiskPotential(amp=1.0, hr=1.0, hz=2.0, sech=True)
    assert numpy.fabs(mn._brd - 2.1) < 0.05, (
        "b/Rd not computed correctly for sech^2 profile"
    )
    mn = potential.MN3ExponentialDiskPotential(amp=1.0, hr=2.0, hz=2.0, sech=True)
    assert numpy.fabs(mn._brd - 0.9) < 0.05, (
        "b/Rd not computed correctly for sech^2 profile"
    )
    return None


def test_MN3ExponentialDiskPotential_approx():
    # Test that the 3MN approximation works to the advertised level
    # Zero thickness
    mn = potential.MN3ExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.001, sech=False)
    dp = potential.DoubleExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.001)
    dpmass = dp.mass(4.0, 5.0 * 0.001)
    assert numpy.fabs(mn.mass(4.0, 5.0 * 0.001) - dpmass) / dpmass < 0.005, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    # Finite thickness
    mn = potential.MN3ExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.62, sech=False)
    dp = potential.DoubleExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.62)
    dpmass = dp.mass(4.0, 5.0 * 0.6)
    assert numpy.fabs(mn.mass(4.0, 10.0 * 0.6) - dpmass) / dpmass < 0.01, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    # Finite thickness w/ sech
    mn = potential.MN3ExponentialDiskPotential(amp=0.5, hr=1.0, hz=1.24, sech=True)
    dp = potential.DoubleExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.62)
    dpmass = dp.mass(4.0, 5.0 * 0.6)
    assert numpy.fabs(mn.mass(4.0, 20.0 * 0.6) - dpmass) / dpmass < 0.01, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    # At 10 Rd
    # Zero thickness
    mn = potential.MN3ExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.001, sech=False)
    dp = potential.DoubleExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.001)
    dpmass = dp.mass(10.0, 5.0 * 0.001)
    assert numpy.fabs(mn.mass(10.0, 5.0 * 0.001) - dpmass) / dpmass < 0.04, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    # Finite thickness
    mn = potential.MN3ExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.62, sech=False)
    dp = potential.DoubleExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.62)
    dpmass = dp.mass(10.0, 5.0 * 0.6)
    assert numpy.fabs(mn.mass(10.0, 10.0 * 0.6) - dpmass) / dpmass < 0.04, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    # Finite thickness w/ sech
    mn = potential.MN3ExponentialDiskPotential(amp=0.5, hr=1.0, hz=1.24, sech=True)
    dp = potential.DoubleExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.62)
    dpmass = dp.mass(10.0, 5.0 * 0.6)
    assert numpy.fabs(mn.mass(10.0, 20.0 * 0.6) - dpmass) / dpmass < 0.04, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    # For posdens the deviations are larger
    # Zero thickness
    mn = potential.MN3ExponentialDiskPotential(
        amp=1.0, hr=1.0, hz=0.001, sech=False, posdens=True
    )
    dp = potential.DoubleExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.001)
    dpmass = dp.mass(4.0, 5.0 * 0.001)
    assert numpy.fabs(mn.mass(4.0, 5.0 * 0.001) - dpmass) / dpmass < 0.015, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    # Finite thickness
    mn = potential.MN3ExponentialDiskPotential(
        amp=1.0, hr=1.0, hz=0.62, sech=False, posdens=True
    )
    dp = potential.DoubleExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.62)
    dpmass = dp.mass(4.0, 5.0 * 0.6)
    assert numpy.fabs(mn.mass(4.0, 10.0 * 0.6) - dpmass) / dpmass < 0.015, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    # At 10 Rd
    # Zero thickness
    mn = potential.MN3ExponentialDiskPotential(
        amp=1.0, hr=1.0, hz=0.001, sech=False, posdens=True
    )
    dp = potential.DoubleExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.001)
    dpmass = dp.mass(10.0, 5.0 * 0.001)
    assert numpy.fabs(mn.mass(10.0, 5.0 * 0.001) - dpmass) / dpmass > 0.04, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    assert numpy.fabs(mn.mass(10.0, 5.0 * 0.001) - dpmass) / dpmass < 0.07, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    # Finite thickness
    mn = potential.MN3ExponentialDiskPotential(
        amp=1.0, hr=1.0, hz=0.62, sech=False, posdens=True
    )
    dp = potential.DoubleExponentialDiskPotential(amp=1.0, hr=1.0, hz=0.62)
    dpmass = dp.mass(10.0, 5.0 * 0.6)
    assert numpy.fabs(mn.mass(10.0, 10.0 * 0.6) - dpmass) / dpmass < 0.08, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    assert numpy.fabs(mn.mass(10.0, 10.0 * 0.6) - dpmass) / dpmass > 0.03, (
        "MN3ExponentialDiskPotential does not approximate the enclosed mass as advertised"
    )
    return None


def test_TwoPowerTriaxialPotential_vs_TwoPowerSphericalPotential():
    # Test that TwoPowerTriaxialPotential with spherical parameters is the same
    # as TwoPowerSphericalPotential
    tol = -4.0  # tough general case
    rs = numpy.linspace(0.001, 25.0, 1001)
    tnp = potential.TwoPowerTriaxialPotential(
        normalize=1.0, b=1.0, c=1.0, a=1.5, alpha=1.5, beta=3.5
    )
    np = potential.TwoPowerSphericalPotential(normalize=1.0, a=1.5, alpha=1.5, beta=3.5)
    assert numpy.all(
        numpy.fabs(
            numpy.array(
                [numpy.sqrt(tnp.Rforce(r, 0.0) / np.Rforce(r, 0.0)) for r in rs]
            )
            - 1.0
        )
        < 10.0**tol
    ), (
        "Vcirc not the same for TwoPowerSphericalPotential and spherical version of TwoPowerTriaxialPotential"
    )
    # Also do specific cases
    tol = -8.0  # much better
    # Hernquist
    tnp = potential.TriaxialHernquistPotential(normalize=1.0, b=1.0, c=1.0, a=1.5)
    np = potential.HernquistPotential(normalize=1.0, a=1.5)
    assert numpy.all(
        numpy.fabs(
            numpy.array(
                [numpy.sqrt(tnp.Rforce(r, 0.0) / np.Rforce(r, 0.0)) for r in rs]
            )
            - 1.0
        )
        < 10.0**tol
    ), "Vcirc not the same for Hernquist and spherical version of TriaxialHernquist"
    # NFW
    tnp = potential.TriaxialNFWPotential(normalize=1.0, b=1.0, c=1.0, a=1.5)
    np = potential.NFWPotential(normalize=1.0, a=1.5)
    assert numpy.all(
        numpy.fabs(
            numpy.array(
                [numpy.sqrt(tnp.Rforce(r, 0.0) / np.Rforce(r, 0.0)) for r in rs]
            )
            - 1.0
        )
        < 10.0**tol
    ), "Vcirc not the same for NFW and spherical version of TriaxialNFW"
    # Jaffe
    tnp = potential.TriaxialJaffePotential(normalize=1.0, b=1.0, c=1.0, a=1.5)
    np = potential.JaffePotential(normalize=1.0, a=1.5)
    assert numpy.all(
        numpy.fabs(
            numpy.array(
                [numpy.sqrt(tnp.Rforce(r, 0.0) / np.Rforce(r, 0.0)) for r in rs]
            )
            - 1.0
        )
        < 10.0**tol
    ), "Vcirc not the same for Jaffe and spherical version of TriaxialJaffe"
    return None


def test_EllipsoidalPotential_steep_cusp():
    # The default quadrature is accurate for non-integer central slopes, for
    # the potential, forces, and second derivatives, and for the C forces
    from galpy.orbit import Orbit

    points = [(1.0, 0.3), (0.1, 0.05), (300.0, 100.0)]
    for alpha in [-2.0, 0.7, 1.5, 2.2, 2.5, 2.8]:
        tp = potential.PowerTriaxialPotential(amp=1.0, alpha=alpha)
        sp = potential.PowerSphericalPotential(amp=1.0, alpha=alpha)
        for R, z in points:
            for name in ["Rforce", "zforce", "R2deriv", "z2deriv", "Rzderiv"]:
                assert (
                    numpy.fabs(getattr(tp, name)(R, z) / getattr(sp, name)(R, z) - 1.0)
                    < 1e-12
                ), f"{name} of PowerTriaxialPotential inaccurate for alpha={alpha}"
            assert (
                numpy.fabs((tp(R, z) - tp(2.0, 0.0)) / (sp(R, z) - sp(2.0, 0.0)) - 1.0)
                < 1e-12
            ), f"PowerTriaxialPotential inaccurate for alpha={alpha}"
    for alpha, beta in [(1.0, 3.0), (1.5, 3.5), (2.5, 4.0)]:
        tp = potential.TwoPowerTriaxialPotential(amp=1.0, a=1.0, alpha=alpha, beta=beta)
        sp = potential.TwoPowerSphericalPotential(
            amp=1.0, a=1.0, alpha=alpha, beta=beta
        )
        for r in [0.01, 1.0, 100.0, 1000.0]:
            assert numpy.fabs(tp.Rforce(r, 0.1) / sp.Rforce(r, 0.1) - 1.0) < 1e-11, (
                f"TwoPowerTriaxialPotential force inaccurate for alpha={alpha}"
            )
    # C
    ts = numpy.linspace(0.0, 3.0, 11)
    xvs = []
    for pot in [
        potential.PowerTriaxialPotential(amp=0.1, alpha=2.5),
        potential.PowerSphericalPotential(amp=0.1, alpha=2.5),
    ]:
        o = Orbit([1.0, 0.1, 0.9, 0.1, 0.05, 0.0])
        o.integrate(ts, pot, method="dop853_c", rtol=1e-13, atol=1e-13)
        xvs.append(numpy.array([o.x(ts), o.y(ts), o.z(ts)]))
    assert numpy.all(numpy.fabs(xvs[0] - xvs[1]) < 1e-10), (
        "Orbit in a PowerTriaxialPotential inaccurate in C"
    )
    return None


def test_TwoPowerTriaxialPotential_alpha2_potential():
    # The potential for alpha=2 is finite and accurate at small radii, in
    # Python and C
    from galpy.potential.interpRZPotential import calc_potential_c

    Rs, zs = numpy.array([1e-9, 1e-6, 1e-3, 1.0, 30.0]), numpy.array([0.0, 0.1])
    tp = potential.TwoPowerTriaxialPotential(amp=1.0, a=1.5, alpha=2.0, beta=4.0)
    jp = potential.TriaxialJaffePotential(amp=1.0, a=1.5)
    ref = numpy.array([[jp(R, z) for z in zs] for R in Rs])
    py = numpy.array([[tp(R, z) for z in zs] for R in Rs])
    assert numpy.all(numpy.fabs(py / ref - 1.0) < 1e-11), (
        "TwoPowerTriaxialPotential with alpha=2, beta=4 is not TriaxialJaffePotential"
    )
    c = calc_potential_c(tp, Rs, zs)[0]
    assert numpy.all(numpy.fabs(c / ref - 1.0) < 1e-11), (
        "TwoPowerTriaxialPotential with alpha=2, beta=4 is not TriaxialJaffePotential in C"
    )
    return None


def test_EllipsoidalPotential_flattened():
    # The default quadrature is accurate for strongly flattened potentials
    for b, c in [(0.9, 0.1), (0.5, 0.02), (0.05, 0.3)]:
        tp = potential.TriaxialNFWPotential(amp=1.0, a=1.0, b=b, c=c)
        ref = potential.TriaxialNFWPotential(amp=1.0, a=1.0, b=b, c=c, glorder=1000)
        for name in ["__call__", "Rforce", "zforce", "phitorque", "z2deriv"]:
            assert (
                numpy.fabs(
                    getattr(tp, name)(1.0, 0.05, phi=0.3)
                    / getattr(ref, name)(1.0, 0.05, phi=0.3)
                    - 1.0
                )
                < 1e-10
            ), f"{name} of a flattened TriaxialNFWPotential inaccurate for b={b}, c={c}"
    return None


def test_TriaxialGaussianPotential_quadrature():
    # The default quadrature is accurate from the center to many sigma, where
    # only a small part of the integration range contributes, and for strongly
    # flattened Gaussians
    def value(pot, name, *args, **kwargs):
        return as_numpy(getattr(pot, name)(*args, **kwargs))

    sigma = 0.3
    rs = sigma * numpy.array([0.1, 1.0, 3.0, 10.0, 20.0, 30.0])
    angles = numpy.array([0.05, 0.6, 1.3])
    R = (rs[:, None] * numpy.cos(angles)).flatten()
    z = (rs[:, None] * numpy.sin(angles)).flatten()
    r = numpy.sqrt(R**2.0 + z**2.0)
    for b, c, maxr, tol in [
        (1.0, 1.0, 30.0, 1e-11),
        (0.7, 2.5, 30.0, 1e-11),
        (1.0, 0.6, 30.0, 1e-11),
        (1.0, 0.2, 30.0, 1e-10),
        (0.1, 0.4, 20.0, 1e-10),
        (0.8, 0.05, 10.0, 1e-9),  # round-off of z2deriv close to z=0
        (0.8, 0.05, 20.0, 1e-7),
    ]:
        tp = potential.TriaxialGaussianPotential(sigma=sigma, b=b, c=c)
        ref = potential.TriaxialGaussianPotential(sigma=sigma, b=b, c=c, glorder=1000)
        indx = r < 1.001 * maxr * sigma
        tR, tz, tr = R[indx], z[indx], r[indx]
        force = numpy.sqrt(
            value(ref, "Rforce", tR, tz, phi=0.3) ** 2.0
            + value(ref, "zforce", tR, tz, phi=0.3) ** 2.0
        )
        for name, scale in [
            ("__call__", numpy.fabs(value(ref, "__call__", tR, tz, phi=0.3))),
            ("Rforce", force),
            ("zforce", force),
            ("phitorque", force * tr),
            ("R2deriv", force / tr),
            ("z2deriv", force / tr),
            ("Rzderiv", force / tr),
        ]:
            diff = value(tp, name, tR, tz, phi=0.3) - value(ref, name, tR, tz, phi=0.3)
            assert numpy.all(numpy.fabs(diff) < tol * scale), (
                f"{name} of TriaxialGaussianPotential inaccurate for b={b}, c={c}: "
                f"{numpy.amax(numpy.fabs(diff) / scale)}"
            )
    # Poisson equation far outside the Gaussian, where the density is zero
    tp = potential.TriaxialGaussianPotential(sigma=sigma, b=1.0, c=0.2)
    tR, tz = numpy.array([3.0, 8.0]), numpy.array([-2.0, 1.0])
    FR_R = value(tp, "Rforce", tR, tz) / tR
    lapl = value(tp, "R2deriv", tR, tz) - FR_R + value(tp, "z2deriv", tR, tz)
    assert numpy.all(numpy.fabs(lapl) < 1e-10 * numpy.fabs(FR_R))
    return None


def test_TriaxialGaussianPotential_far():
    # Far outside the Gaussian, at the default glorder
    sigma = 0.01
    angles = numpy.array([0.05, 0.6, 1.3])
    methods = ["__call__", "Rforce", "zforce", "phitorque"]
    methods += ["R2deriv", "z2deriv", "Rzderiv", "phi2deriv", "Rphideriv", "phizderiv"]
    powers = [0, 1, 1, 0, 2, 2, 2, 0, 1, 1]
    for b, c in [(1.0, 1.0), (1.0, 0.6), (0.8, 0.05), (0.7, 2.5)]:
        tp = potential.TriaxialGaussianPotential(amp=1.3, sigma=sigma, b=b, c=c)
        # against many nodes over the entire range
        ref = potential.TriaxialGaussianPotential(
            amp=1.3, sigma=sigma, b=b, c=c, glorder=1000
        )
        ref._mcut2 = 0.0
        # both close to the switch to the scaled range and farther out
        r = (sigma * numpy.array([8.5, 9.5, 30.0, 100.0, 300.0]))[:, None]
        R, z = r * numpy.cos(angles), r * numpy.sin(angles)
        for name, power in zip(methods, powers):
            diff = as_numpy(
                getattr(tp, name)(R, z, phi=0.4) - getattr(ref, name)(R, z, phi=0.4)
            )
            assert numpy.all(numpy.fabs(diff) * r ** (1.0 + power) < 1e-10), (
                f"{name} of TriaxialGaussianPotential inaccurate far out for b={b}, c={c}"
            )
        # and a point mass
        R, z = 1e7 * sigma * numpy.cos(angles), 1e7 * sigma * numpy.sin(angles)
        kp = potential.KeplerPotential(amp=1.3)
        for name in ["__call__", "Rforce", "zforce", "R2deriv", "z2deriv", "Rzderiv"]:
            point = as_numpy(getattr(kp, name)(R, z))
            assert numpy.all(
                numpy.fabs(as_numpy(getattr(tp, name)(R, z, phi=0.4)) - point)
                < 1e-12 * numpy.amax(numpy.fabs(point))
            ), f"{name} of TriaxialGaussianPotential is not that of a point mass"
    # rotated, scalar input, and infinity
    tp = potential.TriaxialGaussianPotential(
        sigma=1e-9, b=0.5, c=0.4, zvec=[0.3, -0.5, 0.8], pa=0.3
    )
    assert numpy.fabs(tp.Rforce(0.8, 0.6, phi=1.0) + 0.8) < 1e-13
    assert tp(numpy.inf, 0.0) == 0.0
    return None


# Test that ellipsoidal potentials, for which the number of quadrature nodes that are
# evaluated together depends on the number of positions, do not depend on the latter
def test_EllipsoidalPotential_number_of_positions():
    rng = numpy.random.RandomState(7)
    R = rng.uniform(0.1, 20.0, size=40000)
    z, phi = rng.uniform(-2.0, 2.0, size=(2, 40000))
    for pot in (
        potential.TriaxialNFWPotential(amp=1.0, a=2.0, b=0.8, c=0.6),
        # with a cutoff of the integral that depends on the position
        potential.TriaxialGaussianPotential(amp=1.0, sigma=0.7, b=0.8, c=0.5),
    ):
        for method in ("__call__", "Rforce", "phitorque", "R2deriv", "phi2deriv"):
            func = lambda *args, **kw: as_numpy(getattr(pot, method)(*args, **kw))
            many = func(R, z, phi=phi)
            scale = numpy.fabs(many[:50]) + 1e-10
            few = func(R[:50], z[:50], phi=phi[:50])
            grid = func(
                *(a[:50].reshape((5, 10)) for a in (R, z)),
                phi=phi[:50].reshape((5, 10)),
            )
            one = numpy.array([func(R[ii], z[ii], phi=phi[ii]) for ii in range(50)])
            assert grid.shape == (5, 10)
            for other in (few, grid.ravel(), one):
                assert numpy.all(numpy.fabs(other - many[:50]) < 1e-10 * scale), (
                    f"{method} of {type(pot).__name__} depends on the number of positions"
                )
    return None


def test_TriaxialGaussianPotential_far_c():
    # The same in C: a very narrow Gaussian is a point mass
    from galpy.actionAngle import actionAngleStaeckel
    from galpy.orbit import Orbit

    tp = potential.TriaxialGaussianPotential(sigma=1e-8, b=0.8, c=0.6)
    kp = potential.KeplerPotential()
    ts = numpy.linspace(0.0, 20.0, 101)
    vxvv = [1.0, 0.1, 1.1, 0.1, 0.2, 0.3]
    orbs = [Orbit(vxvv) for _ in range(2)]
    dorbs = [Orbit([1.0, 0.1, 1.1, 0.3]) for _ in range(2)]
    for orb, dorb, pot in zip(orbs, dorbs, [tp, kp]):
        orb.integrate(ts, pot, method="dop853_c")
        dorb.integrate_dxdv([1.0, 0.0, 0.0, 0.0], ts, pot.toPlanar(), method="dop853_c")
    assert numpy.all(numpy.fabs(orbs[0].getOrbit() - orbs[1].getOrbit()) < 1e-8)
    dxdv, kdxdv = dorbs[0].getOrbit_dxdv(), dorbs[1].getOrbit_dxdv()
    assert numpy.all(numpy.fabs(dxdv - kdxdv) < 1e-7 * numpy.fabs(kdxdv).max())
    axi = potential.TriaxialGaussianPotential(sigma=1e-8, c=0.6)
    jr, _, jz = actionAngleStaeckel(pot=axi, delta=0.1, c=True)(*vxvv[:5])
    kjr, _, kjz = actionAngleStaeckel(pot=kp, delta=0.1, c=True)(*vxvv[:5])
    assert numpy.fabs(jr / kjr - 1.0) < 1e-10 and numpy.fabs(jz / kjz - 1.0) < 1e-10
    return None


# Test that TwoPowerTriaxial setup raises an error for bad values of alpha
# and beta
def test_TwoPowerTriaxialPotential_alphahigherror():
    with pytest.raises(IOError) as excinfo:
        dummy = potential.TwoPowerTriaxialPotential(alpha=3.5)
    return None


def test_TwoPowerTriaxialPotential_betalowerror():
    with pytest.raises(IOError) as excinfo:
        dummy = potential.TwoPowerTriaxialPotential(beta=1.0)
    return None


# Test that DehnenSphericalPotential setup raises an error for bad values of alpha
def test_DehnenSphericalPotential_alphalowhigherror():
    with pytest.raises(IOError) as excinfo:
        dummy = potential.DehnenSphericalPotential(alpha=-0.5)
    with pytest.raises(IOError) as excinfo:
        dummy = potential.DehnenSphericalPotential(alpha=3.5)
    return None


# Test that FerrersPotential raises a value error for n < 0
def test_FerrersPotential_nNegative():
    with pytest.raises(ValueError) as excinfo:
        dummy = potential.FerrersPotential(n=-1.0)
    return None


# Test that SphericalShellPotential raises a value error for normalize=True and a > 1
def test_SphericalShellPotential_normalizer0():
    with pytest.raises(ValueError) as excinfo:
        dummy = potential.SphericalShellPotential(normalize=1.0, a=2.0)
    return None


# Test that RingPotential raises a value error for normalize=True and a > 1
def test_RingPotential_normalizer0():
    with pytest.raises(ValueError) as excinfo:
        dummy = potential.RingPotential(normalize=1.0, a=2.0)
    return None


def test_planeRotatedNFWPotential():
    # Test that the rotation according to pa works as expected
    tnp = potential.TriaxialNFWPotential(
        normalize=1.0, a=1.5, b=0.5, pa=30.0 / 180.0 * numpy.pi
    )
    # Compute the potential at a fixed radius, minimum should be at pa!
    Rs = 0.8
    phis = numpy.linspace(0.0, numpy.pi, 1001)
    pot = numpy.array([tnp(Rs, 0.0, phi=phi) for phi in phis])
    minphi = numpy.argmin(pot)
    minphi_pred = numpy.argmin(numpy.fabs(phis - 30.0 / 180.0 * numpy.pi))
    assert minphi == minphi_pred, (
        "Flattened NFW potential rotated around the z axis does not behave as expected"
    )
    # Same for density, but max instead
    dens = numpy.array([tnp.dens(Rs, 0.0, phi=phi) for phi in phis])
    minphi = numpy.argmax(dens)
    minphi_pred = numpy.argmin(numpy.fabs(phis - 30.0 / 180.0 * numpy.pi))
    assert minphi == minphi_pred, (
        "Flattened NFW potential rotated around the z axis does not behave as expected"
    )
    # Also do a negative angle
    tnp = potential.TriaxialNFWPotential(
        normalize=1.0, a=1.5, b=0.5, pa=-60.0 / 180.0 * numpy.pi
    )
    # Compute the potential at a fixed radius, minimum should be at pa!
    Rs = 0.8
    phis = numpy.linspace(0.0, numpy.pi, 1001)
    pot = numpy.array([tnp(Rs, 0.0, phi=phi) for phi in phis])
    minphi = numpy.argmin(pot)
    minphi_pred = numpy.argmin(numpy.fabs(phis - 120.0 / 180.0 * numpy.pi))
    assert minphi == minphi_pred, (
        "Flattened NFW potential rotated around the z axis does not behave as expected"
    )
    # Same for density, but max instead
    dens = numpy.array([tnp.dens(Rs, 0.0, phi=phi) for phi in phis])
    minphi = numpy.argmax(dens)
    minphi_pred = numpy.argmin(numpy.fabs(phis - 120.0 / 180.0 * numpy.pi))
    assert minphi == minphi_pred, (
        "Flattened NFW potential rotated around the z axis does not behave as expected"
    )
    return None


def test_zaxisRotatedNFWPotential():
    from galpy.util import coords

    # Test that the rotation according to zvec works as expected
    pa = 30.0 / 180.0 * numpy.pi
    tnp = potential.TriaxialNFWPotential(
        normalize=1.0, a=1.5, c=0.5, zvec=[0.0, -numpy.sin(pa), numpy.cos(pa)]
    )
    # Compute the potential at a fixed radius in the y/z plane,
    # minimum should be at pa!
    Rs = 0.8
    phis = numpy.linspace(0.0, numpy.pi, 1001)
    xs = numpy.zeros_like(phis)
    ys = Rs * numpy.cos(phis)
    zs = Rs * numpy.sin(phis)
    tR, tphi, tz = coords.rect_to_cyl(xs, ys, zs)
    pot = numpy.array([tnp(r, z, phi=phi) for r, z, phi in zip(tR, tz, tphi)])
    minphi = numpy.argmin(pot)
    minphi_pred = numpy.argmin(numpy.fabs(phis - 30.0 / 180.0 * numpy.pi))
    assert minphi == minphi_pred, (
        "Flattened NFW potential with rotated z axis does not behave as expected"
    )
    # Same for density, but max instead
    dens = numpy.array([tnp.dens(r, z, phi=phi) for r, z, phi in zip(tR, tz, tphi)])
    minphi = numpy.argmax(dens)
    minphi_pred = numpy.argmin(numpy.fabs(phis - 30.0 / 180.0 * numpy.pi))
    assert minphi == minphi_pred, (
        "Flattened NFW potential with rotated z axis does not behave as expected"
    )
    # Another one
    pa = -60.0 / 180.0 * numpy.pi
    tnp = potential.TriaxialNFWPotential(
        normalize=1.0, a=1.5, c=0.5, zvec=[-numpy.sin(pa), 0.0, numpy.cos(pa)]
    )
    # Compute the potential at a fixed radius in the z/z plane,
    # minimum should be at pa!
    Rs = 0.8
    phis = numpy.linspace(0.0, numpy.pi, 1001)
    xs = Rs * numpy.cos(phis)
    ys = numpy.zeros_like(phis)
    zs = Rs * numpy.sin(phis)
    tR, tphi, tz = coords.rect_to_cyl(xs, ys, zs)
    pot = numpy.array([tnp(r, z, phi=phi) for r, z, phi in zip(tR, tz, tphi)])
    minphi = numpy.argmin(pot)
    minphi_pred = numpy.argmin(numpy.fabs(phis - 120.0 / 180.0 * numpy.pi))
    assert minphi == minphi_pred, (
        "Flattened NFW potential with rotated z axis does not behave as expected"
    )
    # Same for density, but max instead
    dens = numpy.array([tnp.dens(r, z, phi=phi) for r, z, phi in zip(tR, tz, tphi)])
    minphi = numpy.argmax(dens)
    minphi_pred = numpy.argmin(numpy.fabs(phis - 120.0 / 180.0 * numpy.pi))
    assert minphi == minphi_pred, (
        "Flattened NFW potential with rotated z axis does not behave as expected"
    )
    return None


def test_nonaxierror_function():
    # Test that the code throws an exception when calling a non-axisymmetric
    # potential without phi
    tnp = potential.TriaxialNFWPotential(amp=1.0, b=0.7, c=0.9)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluatePotentials(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluateDensities(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluateRforces(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluatezforces(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluatephitorques(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluateR2derivs(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluatez2derivs(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluateRzderivs(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluatephi2derivs(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluateRphiderivs(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluatephizderivs(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluaterforces(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluater2derivs(tnp, 1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        potential.evaluateSurfaceDensities(tnp, 1.0, 0.1)
    return None


# Test that _isNonAxi raises a PotentialError if input is missing an isNonAxi attribute
def test_nonaxi_missingattr():
    # Check that giving an object that is not a list or Potential instance produces an error
    with pytest.raises(potential.PotentialError) as excinfo:
        _ = _isNonAxi("something else")
    # Check that given a list of objects that are not a Potential instances gives an error
    with pytest.raises(potential.PotentialError) as excinfo:
        _ = _isNonAxi([3, 4, 45])
    # Check that using an a actual potential w/o nonaxi attribute gives an error
    pot = potential.Potential()
    del pot.isNonAxi
    with pytest.raises(potential.PotentialError) as excinfo:
        _ = _isNonAxi(pot)
    with pytest.raises(potential.PotentialError) as excinfo:
        _ = _isNonAxi([pot, pot, pot])


# Test that positions can be arrays when the time is a single number
def test_SoftenedNeedleBarPotential_array_scalartime():
    pot = potential.SoftenedNeedleBarPotential(normalize=1.0)
    R, z = numpy.array([0.7, 1.3, 0.4]), numpy.array([0.4, 0.2, -0.3])
    phi = numpy.array([0.4, 1.1, 2.0])
    for t in (0.0, 0.3):
        for func in ("Rforce", "zforce", "phitorque", "R2deriv", "phizderiv"):
            ref = [
                float(getattr(pot, func)(*x[:2], phi=x[2], t=t)) for x in zip(R, z, phi)
            ]
            assert numpy.allclose(
                as_numpy(getattr(pot, func)(R, z, phi=phi, t=t)), ref, rtol=1e-12
            ), f"{func} of SoftenedNeedleBarPotential is wrong for arrays at one time"
    return None


def test_SoftenedNeedleBarPotential_density():
    # Some simple tests of the density of the SoftenedNeedleBarPotential
    # For a spherical softening kernel, density should be symmetric to y/z
    sbp = potential.SoftenedNeedleBarPotential(
        normalize=1.0, a=1.0, c=0.1, b=0.0, pa=0.0
    )
    assert (
        numpy.fabs(
            sbp.dens(2.0, 0.0, phi=numpy.pi / 4.0)
            - sbp.dens(numpy.sqrt(2.0), numpy.sqrt(2.0), phi=0.0)
        )
        < 10.0**-13.0
    ), (
        "SoftenedNeedleBarPotential with spherical softening kernel does not appear to have a spherically symmetric density"
    )
    # Another one
    assert (
        numpy.fabs(
            sbp.dens(4.0, 0.0, phi=numpy.pi / 4.0)
            - sbp.dens(2.0 * numpy.sqrt(2.0), 2.0 * numpy.sqrt(2.0), phi=0.0)
        )
        < 10.0**-13.0
    ), (
        "SoftenedNeedleBarPotential with spherical softening kernel does not appear to have a spherically symmetric density"
    )
    # For a flattened softening kernel, the density at (y,z) should be higher than at (z,y)
    sbp = potential.SoftenedNeedleBarPotential(
        normalize=1.0, a=1.0, c=0.1, b=0.3, pa=0.0
    )
    assert sbp.dens(2.0, 0.0, phi=numpy.pi / 4.0) > sbp.dens(
        numpy.sqrt(2.0), numpy.sqrt(2.0), phi=0.0
    ), (
        "SoftenedNeedleBarPotential with flattened softening kernel does not appear to have a consistent"
    )
    # Another one
    assert sbp.dens(4.0, 0.0, phi=numpy.pi / 4.0) > sbp.dens(
        2.0 * numpy.sqrt(2.0), 2.0 * numpy.sqrt(2.0), phi=0.0
    ), (
        "SoftenedNeedleBarPotential with flattened softening kernel does not appear to have a consistent"
    )
    return None


def test_DiskSCFPotential_SigmaDerivs():
    # Test that the derivatives of Sigma are correctly implemented in DiskSCF
    # Very rough finite difference checks
    dscfp = potential.DiskSCFPotential(
        dens=lambda R, z: 1.0,  # doesn't matter
        Sigma=[
            {"type": "exp", "h": 1.0 / 3.0, "amp": 1.0},
            {"type": "expwhole", "h": 1.0 / 3.0, "amp": 1.0, "Rhole": 0.5},
        ],
        hz=[{"type": "exp", "h": 1.0 / 27.0}, {"type": "sech2", "h": 1.0 / 27.0}],
        a=1.0,
        N=2,
        L=2,
    )
    # Sigma exp
    testRs = numpy.linspace(0.3, 1.5, 101)
    dR = 10.0**-8.0
    assert numpy.all(
        as_numpy(
            numpy.fabs(
                (
                    (dscfp._Sigma[0](testRs + dR) - dscfp._Sigma[0](testRs)) / dR
                    - dscfp._dSigmadR[0](testRs)
                )
                / dscfp._dSigmadR[0](testRs)
            )
        )
        < 10.0**-7.0
    ), (
        "Derivative dSigmadR does not agree with finite-difference derivative of Sigma for exponential profile in DiskSCFPotential"
    )
    assert numpy.all(
        as_numpy(
            numpy.fabs(
                (
                    (dscfp._dSigmadR[0](testRs + dR) - dscfp._dSigmadR[0](testRs)) / dR
                    - dscfp._d2SigmadR2[0](testRs)
                )
                / dscfp._d2SigmadR2[0](testRs)
            )
        )
        < 10.0**-7.0
    ), (
        "Derivative d2SigmadR2 does not agree with finite-difference derivative of dSigmadR for exponential profile in DiskSCFPotential"
    )
    # Sigma expwhole
    dR = 10.0**-8.0
    assert numpy.all(
        as_numpy(
            numpy.fabs(
                (
                    (dscfp._Sigma[1](testRs + dR) - dscfp._Sigma[1](testRs)) / dR
                    - dscfp._dSigmadR[1](testRs)
                )
                / dscfp._dSigmadR[1](testRs)
            )
        )
        < 10.0**-4.0
    ), (
        "Derivative dSigmadR does not agree with finite-difference derivative of Sigma for exponential-with-hole profile in DiskSCFPotential"
    )
    assert numpy.all(
        as_numpy(
            numpy.fabs(
                (
                    (dscfp._dSigmadR[1](testRs + dR) - dscfp._dSigmadR[1](testRs)) / dR
                    - dscfp._d2SigmadR2[1](testRs)
                )
                / dscfp._d2SigmadR2[1](testRs)
            )
        )
        < 10.0**-4.0
    ), (
        "Derivative d2SigmadR2 does not agree with finite-difference derivative of dSigmadR for exponential-with-hole profile in DiskSCFPotential"
    )
    return None


def test_DiskSCFPotential_verticalDerivs():
    # Test that the derivatives of Sigma are correctly implemented in DiskSCF
    # Very rough finite difference checks
    dscfp = potential.DiskSCFPotential(
        dens=lambda R, z: 1.0,  # doesn't matter
        Sigma=[
            {"type": "exp", "h": 1.0 / 3.0, "amp": 1.0},
            {"type": "expwhole", "h": 1.0 / 3.0, "amp": 1.0, "Rhole": 0.5},
        ],
        hz=[{"type": "exp", "h": 1.0 / 27.0}, {"type": "sech2", "h": 1.0 / 27.0}],
        a=1.0,
        N=2,
        L=2,
    )
    # Vertical exp
    testzs = numpy.linspace(0.1 / 27.0, 3.0 / 27, 101)
    dz = 10.0**-8.0
    assert numpy.all(
        as_numpy(
            numpy.fabs(
                (
                    (dscfp._Hz[0](testzs + dz) - dscfp._Hz[0](testzs)) / dz
                    - dscfp._dHzdz[0](testzs)
                )
                / dscfp._dHzdz[0](testzs)
            )
        )
        < 10.0**-5.5
    ), (
        "Derivative dHzdz does not agree with finite-difference derivative of Hz for exponential profile in DiskSCFPotential"
    )
    assert numpy.all(
        as_numpy(
            numpy.fabs(
                (
                    (dscfp._dHzdz[0](testzs + dz) - dscfp._dHzdz[0](testzs)) / dz
                    - dscfp._hz[0](testzs)
                )
                / dscfp._hz[0](testzs)
            )
        )
        < 10.0**-6.0
    ), (
        "Derivative hz does not agree with finite-difference derivative of dHzdz for exponential profile in DiskSCFPotential"
    )
    # Vertical sech^2
    dz = 10.0**-8.0
    assert numpy.all(
        as_numpy(
            numpy.fabs(
                (
                    (dscfp._Hz[1](testzs + dz) - dscfp._Hz[1](testzs)) / dz
                    - dscfp._dHzdz[1](testzs)
                )
                / dscfp._dHzdz[1](testzs)
            )
        )
        < 10.0**-5.5
    ), (
        "Derivative dSigmadz does not agree with finite-difference derivative of Sigma for sech2 profile in DiskSCFPotential"
    )
    assert numpy.all(
        as_numpy(
            numpy.fabs(
                (
                    (dscfp._dHzdz[1](testzs + dz) - dscfp._dHzdz[1](testzs)) / dz
                    - dscfp._hz[1](testzs)
                )
                / dscfp._hz[1](testzs)
            )
        )
        < 10.0**-6.0
    ), (
        "Derivative hz does not agree with finite-difference derivative of dHzdz for sech2 profile in DiskSCFPotential"
    )
    return None


def test_DiskSCFPotential_nhzNeqnsigmaError():
    with pytest.raises(ValueError) as excinfo:
        dummy = potential.DiskSCFPotential(
            dens=lambda R, z: (
                numpy.exp(-3.0 * R)
                * 1.0
                / numpy.cosh(z / 2.0 * 27.0) ** 2.0
                / 4.0
                * 27.0
            ),
            Sigma={"h": 1.0 / 3.0, "type": "exp", "amp": 1.0},
            hz=[{"type": "sech2", "h": 1.0 / 27.0}, {"type": "sech2", "h": 1.0 / 27.0}],
            a=1.0,
            N=5,
            L=5,
        )
    return None


def test_kuijkendubinski_t_forwarding():
    # The KuijkenDubinski layer must forward t to the embedded expansion:
    # previously every self._me call dropped t, so a time-dependent
    # DiskMultipoleExpansionPotential evaluated its inner expansion at t=0
    # (while the C orbit-integration path correctly passed t -- a silent
    # Python-vs-C inconsistency). Check every forwarded method against the
    # manual sum of the inner expansion at t and the (time-independent)
    # correction terms, and check Python-vs-C orbit integration agreement.
    from galpy.orbit import Orbit
    from galpy.potential import (
        DiskMultipoleExpansionPotential,
        MultipoleExpansionPotential,
    )

    rgrid = numpy.geomspace(1e-2, 20, 51)
    dmep = DiskMultipoleExpansionPotential(
        dens=lambda R, z: 13.5 * numpy.exp(-3.0 * R) * numpy.exp(-27.0 * numpy.fabs(z)),
        Sigma={"h": 1.0 / 3.0, "type": "exp", "amp": 1.0},
        hz={"type": "exp", "h": 1.0 / 27.0},
        L=3,
        rgrid=rgrid,
    )
    # Replace the static inner expansion by a time-dependent one (same pattern
    # as the time-dependent tests in test_MultipoleExpansionPotential)
    static_me = dmep._me
    tdep_me = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            static_me.dens(R, z, use_physical=False) * (1.0 + 0.1 * numpy.cos(t))
        ),
        L=static_me._L,
        rgrid=rgrid,
        tgrid=numpy.linspace(0.0, 10.0, 11),
        symmetry="axisymmetric",
    )
    dmep._me = tdep_me
    R, z, phi, tt = 1.1, 0.2, 0.3, 1.7
    # the inner expansion must genuinely vary with t for this test to bite
    assert (
        numpy.fabs(
            tdep_me(R, z, phi=phi, t=0.0, use_physical=False)
            - tdep_me(R, z, phi=phi, t=tt, use_physical=False)
        )
        > 1e-4
    ), "time-dependent inner expansion does not vary with t; vacuous test"
    # every forwarded method: composite(t) - inner(t) must equal the
    # time-independent correction = composite(0) - inner(0)
    pairs = [
        (dmep._evaluate, lambda *a, **k: tdep_me(*a, **k, use_physical=False)),
        (dmep._Rforce, lambda *a, **k: tdep_me.Rforce(*a, **k, use_physical=False)),
        (dmep._zforce, lambda *a, **k: tdep_me.zforce(*a, **k, use_physical=False)),
        (
            dmep._phitorque,
            lambda *a, **k: tdep_me.phitorque(*a, **k, use_physical=False),
        ),
        (dmep._R2deriv, lambda *a, **k: tdep_me.R2deriv(*a, **k, use_physical=False)),
        (dmep._z2deriv, lambda *a, **k: tdep_me.z2deriv(*a, **k, use_physical=False)),
        (dmep._Rzderiv, lambda *a, **k: tdep_me.Rzderiv(*a, **k, use_physical=False)),
        (
            dmep._phi2deriv,
            lambda *a, **k: tdep_me.phi2deriv(*a, **k, use_physical=False),
        ),
        (dmep._dens, lambda *a, **k: tdep_me.dens(*a, **k, use_physical=False)),
    ]
    for comp, inner in pairs:
        corr_t = comp(R, z, phi=phi, t=tt) - inner(R, z, phi=phi, t=tt)
        corr_0 = comp(R, z, phi=phi, t=0.0) - inner(R, z, phi=phi, t=0.0)
        assert numpy.fabs(corr_t - corr_0) < 1e-12, (
            "KuijkenDubinski layer does not forward t to the embedded expansion "
            f"for {comp.__name__} (correction-term mismatch {corr_t - corr_0:g})"
        )
    # Python-vs-C orbit integration agreement (the C path always honored t)
    ts = numpy.linspace(0.0, 2.0, 101)
    oc = Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.3])
    oc.integrate(ts, dmep, method="dop853_c")
    op = Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.3])
    op.integrate(ts, dmep, method="dop853")
    assert numpy.amax(numpy.fabs(oc.getOrbit() - op.getOrbit())) < 1e-6, (
        "Python and C orbit integration disagree for a time-dependent "
        "DiskMultipoleExpansionPotential (t not forwarded consistently)"
    )
    return None


# The DoubleExponentialDiskPotential at, near, and away from R=0: Phi, FR, Fz, and
# d2Phi/dR2, d2Phi/dz2, d2Phi/dRdz for hr=1/3, hz=1/27 from integrating over k along
# the real axis with mpmath (25 digits)
_DOUBLEEXP_REFERENCE = {
    (0.0, 0.1): (
        -0.12305837423066215,
        0.0,
        -0.23049722795939891,
        0.62924067566749213,
        -0.41395197091925178,
        0.0,
    ),
    (1e-4, 0.02): (
        -0.14031917605123719,
        -0.00012984338407572863,
        -0.13872824760847953,
        1.2977019307894224,
        4.7246981630041196,
        -0.0010153189087675624,
    ),
    (0.003, 0.02): (
        -0.14031340179209014,
        -0.0038321463781631887,
        -0.13868425579457296,
        1.2557918505400379,
        4.7242449579653708,
        -0.028797924181073154,
    ),
    (0.02, 0.1): (
        -0.12293503483217913,
        -0.01219691903743285,
        -0.22947529487106214,
        0.58825640667002543,
        -0.4027545404962511,
        -0.09897993477444036,
    ),
    (1.0, 0.1): (
        -0.054956872097787647,
        -0.048760486566430141,
        -0.023376651281877136,
        -0.061796324971311103,
        0.055082480406308811,
        -0.061475776423781879,
    ),
}


def test_DoubleExponentialDiskPotential_anyR():
    dp = potential.DoubleExponentialDiskPotential(hr=1.0 / 3.0, hz=1.0 / 27.0)
    funcs = [dp, dp.Rforce, dp.zforce, dp.R2deriv, dp.z2deriv, dp.Rzderiv]
    Rs, zs = numpy.array(list(_DOUBLEEXP_REFERENCE)).T
    refs = numpy.array(list(_DOUBLEEXP_REFERENCE.values())).T
    for ii, (func, ref) in enumerate(zip(funcs, refs)):
        # zforce and Rzderiv are odd in z
        for sign in (1.0, -1.0):
            sref = ref * (sign if ii in (2, 5) else 1.0)
            numpy.testing.assert_allclose(func(Rs, sign * zs), sref, rtol=1e-13)
            for R, z, val in zip(Rs, zs, sref):
                numpy.testing.assert_allclose(func(R, sign * z), val, rtol=1e-13)
    # Zero in the plane by symmetry
    assert dp.zforce(0.5, 0.0) == 0.0 and dp.Rzderiv(0.5, 0.0) == 0.0
    # Center: closed form of the potential
    g = 9.0
    s = numpy.sqrt(1.0 + g**2.0)
    pot0 = (
        -4.0
        * numpy.pi
        / 9.0
        * ((g - 1.0) * s + numpy.arctanh(1.0 / s) + numpy.arctanh(g / s))
        / s**3.0
    )
    numpy.testing.assert_allclose(dp(0.0, 0.0), pot0, rtol=1e-13)
    return None


def test_DoubleExponentialDiskPotential_anyR_c():
    # The C version agrees with Python, also near R=0 and for different shapes
    from galpy.potential.interpRZPotential import eval_force_c, eval_potential_c

    Rs = numpy.array([0.0, 1e-8, 1e-4, 0.003, 0.03, 0.3, 1.0, 1.0, 5.0, 50.0])
    zs = numpy.array([0.1, 0.0, 0.02, -0.02, 0.5, 0.0, 0.1, 3.0, -0.3, 1.0])
    for hr, hz in [(1.0 / 3.0, 1.0 / 27.0), (0.5, 0.5), (0.2, 1.0)]:
        dp = potential.DoubleExponentialDiskPotential(hr=hr, hz=hz)
        for cval, val in (
            (eval_potential_c(dp, Rs, zs)[0], dp(Rs, zs)),
            (eval_force_c(dp, Rs, zs)[0], dp.Rforce(Rs, zs)),
            (eval_force_c(dp, Rs, zs, zforce=True)[0], dp.zforce(Rs, zs)),
        ):
            numpy.testing.assert_allclose(cval, val, rtol=1e-11, atol=1e-15)
    return None


# As _DOUBLEEXP_REFERENCE, for (hr,hz) and (R,z) far above the disk, also for R on both
# sides of a change in the number of panels of the integration, and for a thick disk
_DOUBLEEXP_REFERENCE_FAR = {
    (1.0, 1.0 / 9.0): {
        (1.0, 60.0): (
            -0.02324868743965212,
            -6.429795279267962e-06,
            -0.0003867356440445914,
            6.42447763657899e-06,
            -1.285427291584695e-05,
            -3.203553531665569e-07,
        ),
        (1.0, 200.0): (
            -0.006980710686995265,
            -1.744485671016587e-07,
            -3.489749257109119e-05,
            1.744354925282174e-07,
            -3.488840596298761e-07,
            -2.615885727082056e-09,
        ),
        (4.443, 200.0): (
            -0.00697907665594766,
            -7.745309882890615e-07,
            -3.487299573079639e-05,
            1.740683347735182e-07,
            -3.48394463130273e-07,
            -1.160878997427652e-08,
        ),
        (4.445, 200.0): (
            -0.006979075106537547,
            -7.748791246107081e-07,
            -3.487297250800367e-05,
            1.740679868469948e-07,
            -3.483939991328684e-07,
            -1.161400274182152e-08,
        ),
        (1e-3, 1e4): (
            -0.0001396263360052317,
            -1.396263152336662e-15,
            -1.396263276966037e-08,
            1.39626315233662e-12,
            -2.792526304673282e-12,
            -4.188788958488943e-19,
        ),
    },
    (0.1, 3.0): {
        (0.2, 0.3): (
            -0.3363051732579429,
            -0.3306905998013343,
            -0.03434623194663403,
            -0.1813936918882528,
            0.06677355441923592,
            -0.08798209027517265,
        ),
        (1.0, 95.0): (
            -0.003976104056792667,
            -4.450484097261846e-07,
            -4.201950524975601e-05,
            4.448976515021377e-07,
            -8.899460612182388e-07,
            -1.417036510402734e-08,
        ),
    },
}


@pytest.mark.parametrize("hr,hz", list(_DOUBLEEXP_REFERENCE_FAR))
def test_DoubleExponentialDiskPotential_far_and_thick(hr, hz):
    from galpy.potential.interpRZPotential import eval_force_c, eval_potential_c

    dp = potential.DoubleExponentialDiskPotential(hr=hr, hz=hz)
    reference = _DOUBLEEXP_REFERENCE_FAR[hr, hz]
    Rs, zs = numpy.array(list(reference)).T
    refs = numpy.array(list(reference.values())).T
    # Together with a point at R=0, which needs many more panels, and one by one
    Rs0, zs0 = numpy.append(Rs, 0.0), numpy.append(zs, 0.1)
    funcs = [dp, dp.Rforce, dp.zforce, dp.R2deriv, dp.z2deriv, dp.Rzderiv]
    for func, ref in zip(funcs, refs):
        numpy.testing.assert_allclose(func(Rs0, zs0)[:-1], ref, rtol=1e-12)
        for R, z, val in zip(Rs, zs, ref):
            numpy.testing.assert_allclose(func(R, z), val, rtol=1e-12)
    for cval, ref in (
        (eval_potential_c(dp, Rs, zs)[0], refs[0]),
        (eval_force_c(dp, Rs, zs)[0], refs[1]),
        (eval_force_c(dp, Rs, zs, zforce=True)[0], refs[2]),
    ):
        numpy.testing.assert_allclose(cval, ref, rtol=1e-12)
    # The number of panels changes at arcsinh(10/R/kscale) = 1.5 n, kscale = 10/|z|
    R, dR = 200.0 / numpy.sinh(4.5), 1e-8
    for func in funcs:
        lo, hi = func(R - dR, 200.0), func(R + dR, 200.0)
        numpy.testing.assert_allclose(lo, hi, rtol=1e-7)
    return None


def test_DoubleExponentialDiskPotential_orbit_near_axis():
    # An orbit through the center region, where the potential used to be wrong,
    # conserves energy, in C and in Python
    from galpy.orbit import Orbit

    dp = potential.DoubleExponentialDiskPotential(normalize=1.0, hr=1.0 / 3.0, hz=0.04)
    ts = numpy.linspace(0.0, 1.22, 123)
    for method in ["dop853_c", "dop853"]:
        o = Orbit([0.3, 0.1, 0.002, 0.05, 0.1, 0.0])
        o.integrate(ts, dp, method=method)
        assert as_numpy(o.R(ts)).min() < 0.003, "Orbit does not come close to the axis"
        assert numpy.ptp(as_numpy(o.E(ts))) < 1e-9, (
            f"{method} orbit does not conserve energy"
        )
    return None


def test_DiskSCFPotential_againstDoubleExp():
    # Test that the DiskSCFPotential approx. of a dbl-exp disk agrees with
    # DoubleExponentialDiskPotential
    dp = potential.DoubleExponentialDiskPotential(amp=13.5, hr=1.0 / 3.0, hz=1.0 / 27.0)
    dscfp = potential.DiskSCFPotential(
        dens=lambda R, z: dp.dens(R, z),
        Sigma_amp=1.0,
        # namespace-agnostic so the same fixture runs under --jit; xp.exp IS
        # numpy.exp on the numpy path, so eager values are unchanged
        Sigma=lambda R: get_namespace(R).exp(-3.0 * R),
        dSigmadR=lambda R: -3.0 * get_namespace(R).exp(-3.0 * R),
        d2SigmadR2=lambda R: 9.0 * get_namespace(R).exp(-3.0 * R),
        hz={"type": "exp", "h": 1.0 / 27.0},
        a=1.0,
        N=10,
        L=10,
    )
    testRs = numpy.linspace(0.3, 1.5, 101)
    testzs = numpy.linspace(0.1 / 27.0, 3.0 / 27, 101)
    testR = 0.9 * numpy.ones_like(testzs)
    testz = 1.5 / 27.0 * numpy.ones_like(testRs)
    # Test potential
    assert numpy.all(
        as_numpy(
            numpy.fabs(
                (dp(testRs, testz) - dscfp(testRs, testz)) / dscfp(testRs, testz)
            )
        )
        < 10.0**-2.5
    ), (
        "DiskSCFPotential for double-exponential disk does not agree with DoubleExponentialDiskPotential"
    )
    assert numpy.all(
        as_numpy(
            numpy.fabs(
                (dp(testR, testzs) - dscfp(testR, testzs)) / dscfp(testRs, testz)
            )
        )
        < 10.0**-2.5
    ), (
        "DiskSCFPotential for double-exponential disk does not agree with DoubleExponentialDiskPotential"
    )
    # Rforce
    assert numpy.all(
        numpy.fabs(
            (
                numpy.array([dp.Rforce(r, z) for (r, z) in zip(testRs, testz)])
                - as_numpy(dscfp.Rforce(testRs, testz))
            )
            / as_numpy(dscfp.Rforce(testRs, testz))
        )
        < 10.0**-2.0
    ), (
        "DiskSCFPotential for double-exponential disk does not agree with DoubleExponentialDiskPotential"
    )
    assert numpy.all(
        numpy.fabs(
            (
                numpy.array([dp.Rforce(r, z) for (r, z) in zip(testR, testzs)])
                - as_numpy(dscfp.Rforce(testR, testzs))
            )
            / as_numpy(dscfp.Rforce(testRs, testz))
        )
        < 10.0**-2.0
    ), (
        "DiskSCFPotential for double-exponential disk does not agree with DoubleExponentialDiskPotential"
    )
    # zforce
    assert numpy.all(
        numpy.fabs(
            (
                numpy.array([dp.zforce(r, z) for (r, z) in zip(testRs, testz)])
                - as_numpy(dscfp.zforce(testRs, testz))
            )
            / as_numpy(dscfp.zforce(testRs, testz))
        )
        < 10.0**-1.5
    ), (
        "DiskSCFPotential for double-exponential disk does not agree with DoubleExponentialDiskPotential"
    )
    # Following has rel. large difference at high z
    assert numpy.all(
        numpy.fabs(
            (
                numpy.array([dp.zforce(r, z) for (r, z) in zip(testR, testzs)])
                - as_numpy(dscfp.zforce(testR, testzs))
            )
            / as_numpy(dscfp.zforce(testRs, testz))
        )
        < 10.0**-1.0
    ), (
        "DiskSCFPotential for double-exponential disk does not agree with DoubleExponentialDiskPotential"
    )
    return None


def test_DiskSCFPotential_againstDoubleExp_dens():
    # Test that the DiskSCFPotential approx. of a dbl-exp disk agrees with
    # DoubleExponentialDiskPotential
    dp = potential.DoubleExponentialDiskPotential(amp=13.5, hr=1.0 / 3.0, hz=1.0 / 27.0)
    dscfp = potential.DiskSCFPotential(
        dens=lambda R, z: dp.dens(R, z),
        Sigma={"type": "exp", "h": 1.0 / 3.0, "amp": 1.0},
        hz={"type": "exp", "h": 1.0 / 27.0},
        a=1.0,
        N=10,
        L=10,
    )
    testRs = numpy.linspace(0.3, 1.5, 101)
    testzs = numpy.linspace(0.1 / 27.0, 3.0 / 27, 101)
    testR = 0.9 * numpy.ones_like(testzs)
    testz = 1.5 / 27.0 * numpy.ones_like(testRs)
    # Test density
    assert numpy.all(
        numpy.fabs(
            (as_numpy(dp.dens(testRs, testz)) - as_numpy(dscfp.dens(testRs, testz)))
            / as_numpy(dscfp.dens(testRs, testz))
        )
        < 10.0**-1.25
    ), (
        "DiskSCFPotential for double-exponential disk does not agree with DoubleExponentialDiskPotential"
    )
    # difficult at high z
    assert numpy.all(
        numpy.fabs(
            (as_numpy(dp.dens(testR, testzs)) - as_numpy(dscfp.dens(testR, testzs)))
            / as_numpy(dscfp.dens(testRs, testz))
        )
        < 10.0**-1.0
    ), (
        "DiskSCFPotential for double-exponential disk does not agree with DoubleExponentialDiskPotential"
    )
    return None


def test_WrapperPotential_dims():
    # Test that WrapperPotentials get assigned to Potential/planarPotential
    # correctly, based on input pot=
    from galpy.potential.WrapperPotential import (
        WrapperPotential,
        parentWrapperPotential,
        planarWrapperPotential,
    )

    dp = potential.DehnenBarPotential()
    # 3D pot should be Potential, Wrapper, parentWrapper, not planarX
    dwp = potential.DehnenSmoothWrapperPotential(pot=dp)
    assert isinstance(dwp, potential.Potential), (
        "WrapperPotential for 3D pot= is not an instance of Potential"
    )
    assert not isinstance(dwp, potential.planarPotential), (
        "WrapperPotential for 3D pot= is an instance of planarPotential"
    )
    assert isinstance(dwp, parentWrapperPotential), (
        "WrapperPotential for 3D pot= is not an instance of parentWrapperPotential"
    )
    assert isinstance(dwp, WrapperPotential), (
        "WrapperPotential for 3D pot= is not an instance of WrapperPotential"
    )
    assert not isinstance(dwp, planarWrapperPotential), (
        "WrapperPotential for 3D pot= is an instance of planarWrapperPotential"
    )
    # 2D pot should be Potential, Wrapper, parentWrapper, not planarX
    dwp = potential.DehnenSmoothWrapperPotential(pot=dp.toPlanar())
    assert isinstance(dwp, potential.planarPotential), (
        "WrapperPotential for 3D pot= is not an instance of planarPotential"
    )
    assert not isinstance(dwp, potential.Potential), (
        "WrapperPotential for 3D pot= is an instance of Potential"
    )
    assert isinstance(dwp, parentWrapperPotential), (
        "WrapperPotential for 3D pot= is not an instance of parentWrapperPotential"
    )
    assert isinstance(dwp, planarWrapperPotential), (
        "WrapperPotential for 3D pot= is not an instance of planarWrapperPotential"
    )
    assert not isinstance(dwp, WrapperPotential), (
        "WrapperPotential for 3D pot= is an instance of WrapperPotential"
    )
    return None


def test_Wrapper_list_of_potentials_raises():
    # Lists of potentials are no longer supported: passing one to a wrapper
    # raises a TypeError (see issue with RotateAndTiltWrapperPotential failing
    # for pot=[pot1,pot2] when lists were still supported)
    pot1 = potential.MiyamotoNagaiPotential(normalize=0.6)
    pot2 = potential.LogarithmicHaloPotential(normalize=0.4)
    wrappers = [
        lambda pot: potential.RotateAndTiltWrapperPotential(
            pot=pot, galaxy_pa=0.3, zvec=[numpy.sin(0.1), 0.0, numpy.cos(0.1)]
        ),
        lambda pot: potential.OblateStaeckelWrapperPotential(
            pot=pot, delta=0.5, u0=1.0
        ),
        lambda pot: potential.CylindricallySeparablePotentialWrapper(pot=pot),
        lambda pot: potential.KuzminLikeWrapperPotential(pot=pot),
        lambda pot: potential.DehnenSmoothWrapperPotential(pot=pot),
        lambda pot: potential.GaussianAmplitudeWrapperPotential(pot=pot),
        lambda pot: potential.SolidBodyRotationWrapperPotential(pot=pot, omega=1.1),
        lambda pot: potential.CorotatingRotationWrapperPotential(pot=pot, vpo=1.0),
        lambda pot: potential.TimeDependentAmplitudeWrapperPotential(
            pot=pot, A=lambda t: 1.0
        ),
    ]
    for wrapper in wrappers:
        with pytest.raises(TypeError, match="Lists of potentials"):
            wrapper([pot1, pot2])
    # Also test the planar path
    with pytest.raises(TypeError, match="Lists of potentials"):
        potential.DehnenSmoothWrapperPotential(pot=[pot1.toPlanar(), pot2.toPlanar()])
    return None


def test_Wrapper_potinputerror():
    # Test that setting up a WrapperPotential with anything other than a
    # (list of) planar/Potentials raises an error
    with pytest.raises((ValueError, AttributeError)) as excinfo:
        potential.DehnenSmoothWrapperPotential(pot=1)
    return None


def test_Wrapper_linearpotinputerror():
    # Test that setting up a WrapperPotential with a linearPotential
    with pytest.raises(ValueError) as excinfo:
        potential.DehnenSmoothWrapperPotential(
            pot=potential.toVerticalPotential(potential.MWPotential2014, 1.0)
        )
    return None


def test_Wrapper_incompatibleunitserror():
    # Test that setting up a WrapperPotential with a potential with
    # incompatible units to the wrapper itself raises an error
    # 3D
    ro, vo = 8.0, 220.0
    hp = potential.HernquistPotential(amp=0.55, a=1.3, ro=ro, vo=vo)
    with pytest.raises(AssertionError) as excinfo:
        potential.DehnenSmoothWrapperPotential(pot=hp, ro=1.1 * ro, vo=vo)
    with pytest.raises(AssertionError) as excinfo:
        potential.DehnenSmoothWrapperPotential(pot=hp, ro=ro, vo=vo * 1.1)
    with pytest.raises(AssertionError) as excinfo:
        potential.DehnenSmoothWrapperPotential(pot=hp, ro=1.1 * ro, vo=vo * 1.1)
    # 2D
    hp = potential.HernquistPotential(amp=0.55, a=1.3, ro=ro, vo=vo).toPlanar()
    with pytest.raises(AssertionError) as excinfo:
        potential.DehnenSmoothWrapperPotential(pot=hp, ro=1.1 * ro, vo=vo)
    with pytest.raises(AssertionError) as excinfo:
        potential.DehnenSmoothWrapperPotential(pot=hp, ro=ro, vo=vo * 1.1)
    with pytest.raises(AssertionError) as excinfo:
        potential.DehnenSmoothWrapperPotential(pot=hp, ro=1.1 * ro, vo=vo * 1.1)
    return None


def test_Wrapper_Force_error():
    # Test that applying a wrapper to a DissipativeForce does not currently work
    def M(t):
        return 1.0

    # Initialize potentials and time-varying potentials
    df = potential.ChandrasekharDynamicalFrictionForce(GMs=1.0)
    with pytest.raises(RuntimeError) as excinfo:
        df_wrap = potential.TimeDependentAmplitudeWrapperPotential(A=M, amp=1, pot=df)
    assert (
        "WrapperPotential cannot currently wrap non-Potential Force objects"
        == excinfo.value.args[0]
    )
    # Also test for list
    with pytest.raises(RuntimeError) as excinfo:
        df_wrap = potential.TimeDependentAmplitudeWrapperPotential(
            A=M, amp=1, pot=potential.MWPotential2014 + df
        )
    assert (
        "WrapperPotential cannot currently wrap non-Potential Force objects"
        == excinfo.value.args[0]
    )
    return None


def test_WrapperPotential_unittransfer_3d():
    # Test that units are properly transferred between a potential and its
    # wrapper
    from galpy.util import conversion

    ro, vo = 9.0, 230.0
    hp = potential.HernquistPotential(amp=0.55, a=1.3, ro=ro, vo=vo)
    hpw = potential.DehnenSmoothWrapperPotential(pot=hp)
    hpw_phys = conversion.get_physical(hpw, include_set=True)
    assert hpw_phys["roSet"], "ro not set when wrapping a potential with ro set"
    assert hpw_phys["voSet"], "vo not set when wrapping a potential with vo set"
    assert numpy.fabs(hpw_phys["ro"] - ro) < 1e-10, (
        "ro not properly transferred to wrapper when wrapping a potential with ro set"
    )
    assert numpy.fabs(hpw_phys["vo"] - vo) < 1e-10, (
        "vo not properly transferred to wrapper when wrapping a potential with vo set"
    )
    # Just set ro
    hp = potential.HernquistPotential(amp=0.55, a=1.3, ro=ro)
    hpw = potential.DehnenSmoothWrapperPotential(pot=hp)
    hpw_phys = conversion.get_physical(hpw, include_set=True)
    assert hpw_phys["roSet"], "ro not set when wrapping a potential with ro set"
    assert not hpw_phys["voSet"], "vo not set when wrapping a potential with vo set"
    assert numpy.fabs(hpw_phys["ro"] - ro) < 1e-10, (
        "ro not properly transferred to wrapper when wrapping a potential with ro set"
    )
    # Just set vo
    hp = potential.HernquistPotential(amp=0.55, a=1.3, vo=vo)
    hpw = potential.DehnenSmoothWrapperPotential(pot=hp)
    hpw_phys = conversion.get_physical(hpw, include_set=True)
    assert not hpw_phys["roSet"], "ro not set when wrapping a potential with ro set"
    assert hpw_phys["voSet"], "vo not set when wrapping a potential with vo set"
    assert numpy.fabs(hpw_phys["vo"] - vo) < 1e-10, (
        "vo not properly transferred to wrapper when wrapping a potential with vo set"
    )
    return None


def test_WrapperPotential_unittransfer_2d():
    # Test that units are properly transferred between a potential and its
    # wrapper
    from galpy.util import conversion

    ro, vo = 9.0, 230.0
    hp = potential.HernquistPotential(amp=0.55, a=1.3, ro=ro, vo=vo).toPlanar()
    hpw = potential.DehnenSmoothWrapperPotential(pot=hp)
    hpw_phys = conversion.get_physical(hpw, include_set=True)
    assert hpw_phys["roSet"], "ro not set when wrapping a potential with ro set"
    assert hpw_phys["voSet"], "vo not set when wrapping a potential with vo set"
    assert numpy.fabs(hpw_phys["ro"] - ro) < 1e-10, (
        "ro not properly transferred to wrapper when wrapping a potential with ro set"
    )
    assert numpy.fabs(hpw_phys["vo"] - vo) < 1e-10, (
        "vo not properly transferred to wrapper when wrapping a potential with vo set"
    )
    # Just set ro
    hp = potential.HernquistPotential(amp=0.55, a=1.3, ro=ro).toPlanar()
    hpw = potential.DehnenSmoothWrapperPotential(pot=hp)
    hpw_phys = conversion.get_physical(hpw, include_set=True)
    assert hpw_phys["roSet"], "ro not set when wrapping a potential with ro set"
    assert not hpw_phys["voSet"], "vo not set when wrapping a potential with vo set"
    assert numpy.fabs(hpw_phys["ro"] - ro) < 1e-10, (
        "ro not properly transferred to wrapper when wrapping a potential with ro set"
    )
    # Just set vo
    hp = potential.HernquistPotential(amp=0.55, a=1.3, vo=vo).toPlanar()
    hpw = potential.DehnenSmoothWrapperPotential(pot=hp)
    hpw_phys = conversion.get_physical(hpw, include_set=True)
    assert not hpw_phys["roSet"], "ro not set when wrapping a potential with ro set"
    assert hpw_phys["voSet"], "vo not set when wrapping a potential with vo set"
    assert numpy.fabs(hpw_phys["vo"] - vo) < 1e-10, (
        "vo not properly transferred to wrapper when wrapping a potential with vo set"
    )
    return None


def test_WrapperPotential_serialization():
    import pickle

    from galpy.potential.WrapperPotential import WrapperPotential

    dp = potential.DehnenBarPotential()
    dwp = potential.DehnenSmoothWrapperPotential(pot=dp)
    pickled_dwp = pickle.dumps(dwp)
    unpickled_dwp = pickle.loads(pickled_dwp)
    assert isinstance(unpickled_dwp, WrapperPotential), (
        "Deserialized WrapperPotential is not an instance of WrapperPotential"
    )
    testRs = numpy.linspace(0.1, 1, 100)
    testzs = numpy.linspace(-1, 1, 100)
    testphis = numpy.linspace(0, 2 * numpy.pi, 100)
    testts = numpy.linspace(0, 1, 100)
    for R, z, phi, t in zip(testRs, testzs, testphis, testts):
        assert dwp(R, z, phi, t) == unpickled_dwp(R, z, phi, t), (
            "Deserialized WrapperPotential does not agree with original WrapperPotential"
        )


def test_WrapperPotential_print():
    dp = potential.DehnenBarPotential()
    dwp = potential.DehnenSmoothWrapperPotential(pot=dp)
    assert print(dwp) is None, "Printing a 3D wrapper potential fails"
    dp = potential.DehnenBarPotential().toPlanar()
    dwp = potential.DehnenSmoothWrapperPotential(pot=dp)
    assert print(dwp) is None, "Printing a 2D wrapper potential fails"
    return None


def test_OblateStaeckelWrapperPotential_default_u0():
    # V(v) is built along the curve u = u0, which sits at R = delta sinh(u0)
    # in the plane, so a fixed u0 wanders in radius as delta changes and
    # u0 = 0 is the symmetry axis, where V says nothing about a flattened
    # potential. The default tracks delta instead, putting the curve at R=1.
    from galpy import potential

    for delta in (0.3, 0.45, 1.3):
        asp = potential.OblateStaeckelWrapperPotential(
            pot=potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.3, normalize=True),
            delta=delta,
        )
        assert numpy.fabs(delta * numpy.sinh(asp._u0) - 1.0) < 1e-10, (
            "The default u0 of OblateStaeckelWrapperPotential does not put the "
            "reference curve at R=1 for delta=%g" % delta
        )
        assert asp._u0 > 0.0, "The default u0 lies on the symmetry axis"
    # an explicitly given u0 still wins, in both accepted forms
    mnp = potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.3, normalize=True)
    assert (
        numpy.fabs(
            potential.OblateStaeckelWrapperPotential(pot=mnp, delta=0.45, u0=1.2)._u0
            - 1.2
        )
        < 1e-10
    ), "An explicitly given u0 is not used"
    assert (
        numpy.fabs(
            potential.OblateStaeckelWrapperPotential(
                pot=mnp, delta=0.45, u0=(1.0, 0.0)
            )._u0
            - numpy.arcsinh(1.0 / 0.45)
        )
        < 1e-10
    ), "An explicitly given (R,z) u0 is not converted as expected"
    return None


def test_OblateStaeckelWrapperPotential_exact_reference_curve_derivatives():
    # The U reference curve's derivatives dU/du and d2U/du2 are exact closed
    # forms, with dR/du = delta cosh u sin v0 and dz/du = delta sinh u cos v0
    # in place of a guarded R/tanh u: in the plane the wrapper's force equals
    # the wrapped potential's to round-off at every radius (the guard biased
    # it by 1e-12 / tanh u, a part in 1e9 at R = 1e-3 delta), and both
    # derivatives agree with Richardson-extrapolated differences of U
    from galpy.potential import (
        HernquistPotential,
        MiyamotoNagaiPotential,
        MWPotential2014,
        OblateStaeckelWrapperPotential,
        evaluateRforces,
    )

    def richardson(f, u, h):
        c1 = (f(u + h) - f(u - h)) / (2.0 * h)
        c2 = (f(u + 2.0 * h) - f(u - 2.0 * h)) / (4.0 * h)
        return (4.0 * c1 - c2) / 3.0

    for pot, delta in (
        (MWPotential2014, 0.45),
        (HernquistPotential(amp=1.0, a=0.6), 0.5),
        (MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1), 0.4),
    ):
        wrap = OblateStaeckelWrapperPotential(pot=pot, delta=delta)
        # to round-off at every radius, now that the cylindrical-to-spheroidal
        # transform is exact near the axis too (the old guard's bias was 4.5e-9
        # at R = 1e-4 and 4.5e-10 at R = 1e-3)
        for R, tol in (
            (1e-4, 1e-14),
            (1e-3, 1e-14),
            (1e-2, 1e-14),
            (0.1, 1e-14),
            (1.0, 1e-14),
            (5.0, 1e-14),
        ):
            fw = wrap.Rforce(R, 0.0, use_physical=False)
            fp = evaluateRforces(pot, R, 0.0, use_physical=False)
            assert numpy.fabs(fw / fp - 1.0) < tol, (
                "The Staeckel wrapper's in-plane force is not the potential's at R = %g: %g"
                % (R, fw / fp - 1.0)
            )
        # the differences' own floor is 3e-8, at the second derivative near
        # the axis of the cusped MWPotential2014, where it scales as u^-1.8
        for u in (1e-3, 0.1, 1.0, 3.0):
            h = 1e-3 * max(u, 1e-2)
            for f, df in ((wrap._U, wrap._dUdu), (wrap._dUdu, wrap._d2Udu2)):
                num, ana = richardson(f, u, h), df(u)
                assert numpy.fabs(num - ana) < 1e-7 * numpy.fabs(ana), (
                    "The Staeckel wrapper's reference-curve derivative does not match finite differences at u = %g: %g"
                    % (u, numpy.fabs(num - ana) / numpy.fabs(ana))
                )
        # the axis itself: no division anywhere, and the axis node of a table
        # stays finite for a cusped potential too
        assert numpy.isfinite(wrap._dUdu(0.0)) and numpy.isfinite(wrap._d2Udu2(0.0)), (
            "The Staeckel wrapper's reference-curve derivatives are not finite on the axis"
        )
    return None


def test_OblateStaeckelWrapperPotential_exact_reference_curve_derivatives_c():
    # The C wrapper agrees with the Python one to round-off in the plane and
    # off it, through the forces the orbit integrator evaluates: a short
    # integration in C and in Python from a point near the axis
    from galpy.orbit import Orbit
    from galpy.potential import MWPotential2014, OblateStaeckelWrapperPotential

    wrap = OblateStaeckelWrapperPotential(pot=MWPotential2014, delta=0.45)
    # a quarter of main's 2: the Python integrator steps eagerly under a forced
    # jax (~60 s locally for this span, 600 s for main's); it already spans
    # R = 0.014 to 0.062 (0.013 over the full 2) and both signs of z
    ts = numpy.linspace(0.0, 0.25, 26)
    oc = Orbit([0.05, 0.3, 0.2, 0.02, 0.1, 0.0])
    op = Orbit([0.05, 0.3, 0.2, 0.02, 0.1, 0.0])
    oc.integrate(ts, wrap, method="dop853_c")
    op.integrate(ts, wrap, method="dop853")
    assert (
        numpy.amax(numpy.fabs(as_numpy(oc.R(ts)) - as_numpy(op.R(ts)))) < 1e-9
        and numpy.amax(numpy.fabs(as_numpy(oc.z(ts)) - as_numpy(op.z(ts)))) < 1e-9
    ), "The C and Python Staeckel wrappers integrate a near-axis orbit differently"
    return None


def test_OblateStaeckelWrapperPotential_ntab_axis_nodes():
    # The axis nodes of the tabulated dU/du and d2U/du2 are extrapolated
    # from the next three knots rather than evaluated: with the exact
    # values there (the finite part of a divergent second derivative, and
    # a vanishing first derivative where a cusp's force does not vanish)
    # the tabulated Hessian of a smooth disc was off by a third at R = 0.05
    # delta and the tabulated force of a cusp by a quarter at R = 0.02, at
    # ntab = 100; extrapolated, both are at spline accuracy or within a few
    # permille, against the exact wrapper. Where the force vanishes at the
    # centre, the dU/du node keeps its exact zero: extrapolated, it is off by
    # the cubic term, which gave a smooth disc's force the wrong sign inside
    # R ~ 1e-3 (and no circular velocity there)
    from galpy.potential import (
        HernquistPotential,
        LogarithmicHaloPotential,
        MiyamotoNagaiPotential,
        MWPotential2014,
        OblateStaeckelWrapperPotential,
        PlummerPotential,
        rl,
        vcirc,
    )

    def axis_node(tab):
        # the dU/du table's axis node, and its extrapolation from the next
        # three (uniform) knots, from the tables C reads: ntab, u, U, dU/du, ...
        n = int(tab._tabargs[0])
        dU = tab._tabargs[1 + 2 * n : 1 + 3 * n]
        return dU[0], 3.0 * dU[1] - 3.0 * dU[2] + dU[3]

    pot, delta = MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1), 0.4
    exact = OblateStaeckelWrapperPotential(pot=pot, delta=delta)
    tab = OblateStaeckelWrapperPotential(pot=pot, delta=delta, ntab=100)
    for R in (0.02, 0.05, 0.1):
        for z in (0.0, 0.05):
            for name, tol in (("R2deriv", 2e-3), ("Rzderiv", 2e-3), ("z2deriv", 2e-3)):
                a = as_numpy(getattr(tab, name)(R, z, use_physical=False))
                b = as_numpy(getattr(exact, name)(R, z, use_physical=False))
                scale = max(
                    numpy.fabs(b),
                    numpy.fabs(as_numpy(exact.R2deriv(R, 0.0, use_physical=False))),
                )
                assert numpy.fabs(a - b) < tol * scale, (
                    "The tabulated Staeckel wrapper's %s near the axis is not the exact one's at (R, z) = (%g, %g): %g"
                    % (name, R, z, numpy.fabs(a - b) / scale)
                )
    # a smooth potential's force down to the axis, its circular velocity and
    # its circular radius, to a relative error below R in the plane (measured
    # 7e-7 to 5e-4)
    for pot, delta in (
        (MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1), 0.4),
        (PlummerPotential(amp=1.0, b=0.5), 0.3),
    ):
        exact = OblateStaeckelWrapperPotential(pot=pot, delta=delta)
        tab = OblateStaeckelWrapperPotential(pot=pot, delta=delta, ntab=100)
        assert axis_node(tab)[0] == 0.0, (
            "The tabulated Staeckel wrapper's dU/du axis node of a smooth potential is not zero"
        )
        for R in (1e-5, 1e-4, 1e-3):
            for z, tol in ((0.0, R), (0.01, 2e-3), (0.05, 2e-3)):
                ft = as_numpy(tab.Rforce(R, z, use_physical=False))
                fe = as_numpy(exact.Rforce(R, z, use_physical=False))
                assert numpy.fabs(ft / fe - 1.0) < tol, (
                    "The tabulated Staeckel wrapper's force of a smooth potential near the axis is off at (R, z) = (%g, %g): %g"
                    % (R, z, ft / fe - 1.0)
                )
            ve = as_numpy(vcirc(exact, R, use_physical=False))
            vt = as_numpy(vcirc(tab, R, use_physical=False))
            assert numpy.fabs(vt / ve - 1.0) < R, (
                "The tabulated Staeckel wrapper's circular velocity of a smooth potential near the axis is off at R = %g: %g"
                % (R, vt / ve - 1.0)
            )
            re = as_numpy(rl(exact, R * ve, use_physical=False))
            rt = as_numpy(rl(tab, R * ve, use_physical=False))
            assert numpy.fabs(rt / re - 1.0) < R, (
                "The tabulated Staeckel wrapper's circular radius of a smooth potential near the axis is off at R = %g: %g"
                % (R, rt / re - 1.0)
            )
    pot, delta = HernquistPotential(amp=1.0, a=0.6), 0.5
    exact = OblateStaeckelWrapperPotential(pot=pot, delta=delta)
    tab = OblateStaeckelWrapperPotential(pot=pot, delta=delta, ntab=100)
    node, ext = axis_node(tab)
    assert numpy.fabs(node / ext - 1.0) < 1e-12, (
        "The tabulated Staeckel wrapper's dU/du axis node of a cusped potential is not extrapolated"
    )
    for R, tolf, tolh in ((0.02, 1e-3, 1e-2), (0.05, 1e-4, 1e-3), (0.1, 1e-4, 1e-3)):
        fr = as_numpy(exact.Rforce(R, 0.0, use_physical=False))
        hr = as_numpy(exact.R2deriv(R, 0.0, use_physical=False))
        ft = as_numpy(tab.Rforce(R, 0.0, use_physical=False))
        ht = as_numpy(tab.R2deriv(R, 0.0, use_physical=False))
        assert numpy.fabs(ft / fr - 1.0) < tolf, (
            "The tabulated Staeckel wrapper's force near the axis of a cusped potential is off at R = %g: %g"
            % (R, ft / fr - 1.0)
        )
        assert numpy.fabs(ht / hr - 1.0) < tolh, (
            "The tabulated Staeckel wrapper's Hessian near the axis of a cusped potential is off at R = %g: %g"
            % (R, ht / hr - 1.0)
        )
    # a central force that diverges (MWPotential2014's bulge, a core-less
    # logarithmic halo) has no finite axis value: the node stays the bounded
    # extrapolation, and the force is that of the spline beyond the first
    # intervals
    for pot, delta, tols in (
        (MWPotential2014, 0.45, (2e-2, 3e-3)),
        (LogarithmicHaloPotential(normalize=1.0, q=0.9), 0.5, (3e-2, 3e-3)),
    ):
        exact = OblateStaeckelWrapperPotential(pot=pot, delta=delta)
        tab = OblateStaeckelWrapperPotential(pot=pot, delta=delta, ntab=100)
        node, ext = axis_node(tab)
        assert numpy.fabs(node / ext - 1.0) < 1e-12, (
            "The tabulated Staeckel wrapper's dU/du axis node of a diverging central force is not extrapolated"
        )
        for R, tol in zip((0.05, 0.1), tols):
            ft = as_numpy(tab.Rforce(R, 0.0, use_physical=False))
            fe = as_numpy(exact.Rforce(R, 0.0, use_physical=False))
            assert numpy.fabs(ft / fe - 1.0) < tol, (
                "The tabulated Staeckel wrapper's force of a diverging central force is off at R = %g: %g"
                % (R, ft / fe - 1.0)
            )
    return None


def test_OblateStaeckelWrapperPotential_ntab_arrays():
    # The tabulated wrapper evaluates arrays of positions, on both sides of
    # the midplane, as it does single ones
    from galpy.potential import (
        MWPotential2014,
        OblateStaeckelWrapperPotential,
        evaluatePotentials,
        evaluateR2derivs,
        evaluateRforces,
        evaluatez2derivs,
        evaluatezforces,
    )

    tab = OblateStaeckelWrapperPotential(pot=MWPotential2014, delta=0.45, ntab=100)
    R = numpy.array([0.3, 0.8, 1.2, 2.0])
    z = numpy.array([0.2, -0.5, 0.0, -1.1])
    for func in (
        evaluatePotentials,
        evaluateRforces,
        evaluatezforces,
        evaluateR2derivs,
        evaluatez2derivs,
    ):
        many = as_numpy(func(tab, R, z, use_physical=False))
        one = numpy.array(
            [float(func(tab, r, zz, use_physical=False)) for r, zz in zip(R, z)]
        )
        assert numpy.amax(numpy.fabs(many - one)) < 1e-14 * numpy.amax(
            numpy.fabs(one)
        ), f"The tabulated Staeckel wrapper's {func.__name__} differs for arrays"
    return None


@pytest.mark.backend_managed  # numpy-only: a potential that takes single positions only is not backend-capable
def test_OblateStaeckelWrapperPotential_ntab_tables_scalar_only():
    # The tables are built in one call on their whole grid when the wrapped
    # potential evaluates arrays, and point by point when it does not: a
    # potential that only takes single positions gives the same tabulated
    # wrapper as the one that takes arrays
    from galpy.potential import (
        LogarithmicHaloPotential,
        OblateStaeckelWrapperPotential,
        evaluatePotentials,
        evaluateR2derivs,
        evaluateRforces,
        evaluatez2derivs,
        evaluatezforces,
    )

    class ScalarOnlyLogarithmicHaloPotential(LogarithmicHaloPotential):
        def _evaluate(self, R, z, phi=0.0, t=0.0):
            return super()._evaluate(float(R), float(z), phi=phi, t=t)

        def _Rforce(self, R, z, phi=0.0, t=0.0):
            return super()._Rforce(float(R), float(z), phi=phi, t=t)

        def _zforce(self, R, z, phi=0.0, t=0.0):
            return super()._zforce(float(R), float(z), phi=phi, t=t)

        def _R2deriv(self, R, z, phi=0.0, t=0.0):
            return super()._R2deriv(float(R), float(z), phi=phi, t=t)

        def _z2deriv(self, R, z, phi=0.0, t=0.0):
            return super()._z2deriv(float(R), float(z), phi=phi, t=t)

        def _Rzderiv(self, R, z, phi=0.0, t=0.0):
            return super()._Rzderiv(float(R), float(z), phi=phi, t=t)

    kw = dict(delta=0.45, u0=1.0, ntab=50)
    tab = OblateStaeckelWrapperPotential(
        pot=LogarithmicHaloPotential(normalize=1.0, q=0.8), **kw
    )
    tab_scalar = OblateStaeckelWrapperPotential(
        pot=ScalarOnlyLogarithmicHaloPotential(normalize=1.0, q=0.8), **kw
    )
    R = numpy.array([0.3, 0.8, 1.2, 2.0])
    z = numpy.array([0.2, -0.5, 0.0, -1.1])
    for func in (
        evaluatePotentials,
        evaluateRforces,
        evaluatezforces,
        evaluateR2derivs,
        evaluatez2derivs,
    ):
        many = as_numpy(func(tab, R, z, use_physical=False))
        one = as_numpy(func(tab_scalar, R, z, use_physical=False))
        assert numpy.amax(numpy.fabs(many - one)) < 1e-14 * numpy.amax(
            numpy.fabs(one)
        ), (
            f"The {func.__name__} of a tabulated Staeckel wrapper built point "
            "by point differs from that built on arrays"
        )
    return None


def test_OblateStaeckelWrapperPotential_againstKuzmin():
    # Test that wrapping a KuzminDiskPotential as an oblateStaeckelWrapper
    # behaves as expected: U(u) = -GM/Delta cosh(u) and V(v) =-GM/Delta|cos(v)|
    delta = 1.75
    kzp = potential.KuzminDiskPotential(normalize=1.0, a=delta)
    asp = potential.OblateStaeckelWrapperPotential(pot=kzp, delta=delta, u0=1.2)
    us = numpy.linspace(0.0, 3.0, 1001)
    assert (
        numpy.amax(
            numpy.fabs(
                as_numpy(asp._U(us)) + as_numpy(kzp._amp) / delta * numpy.cosh(us)
            )
        )
        < 1e-10
    ), "OblateStaeckelWrapped KuzminDisk does not have the expected U(u)"
    vs = numpy.linspace(0.0, numpy.pi, 1001)
    assert (
        numpy.amax(
            numpy.fabs(
                as_numpy(asp._V(vs))
                + as_numpy(kzp._amp) / delta * numpy.fabs(numpy.cos(vs))
            )
        )
        < 1e-10
    ), "OblateStaeckelWrapped KuzminDisk does not have the expected V(v)"
    return None


def test_dissipative_ignoreInPotentialDensity2ndDerivs():
    # Test that dissipative forces are ignored when they are included in lists
    # given to evaluatePotentials, evaluateDensities, and evaluate2ndDerivs
    lp = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9, b=0.8)
    cdfc = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.01, const_lnLambda=8.0, dens=lp, sigmar=lambda r: 1.0 / numpy.sqrt(2.0)
    )
    R, z = 2.0, 0.4
    assert (
        numpy.fabs(
            potential.evaluatePotentials(lp + cdfc, R, z, phi=1.0)
            - potential.evaluatePotentials(lp + cdfc, R, z, phi=1.0)
        )
        < 1e-10
    ), "Dissipative forces not ignored in evaluatePotentials"
    assert (
        numpy.fabs(
            potential.evaluateDensities(lp + cdfc, R, z, phi=1.0)
            - potential.evaluateDensities(lp + cdfc, R, z, phi=1.0)
        )
        < 1e-10
    ), "Dissipative forces not ignored in evaluateDensities"
    assert (
        numpy.fabs(
            potential.evaluateR2derivs(lp + cdfc, R, z, phi=1.0)
            - potential.evaluateR2derivs(lp + cdfc, R, z, phi=1.0)
        )
        < 1e-10
    ), "Dissipative forces not ignored in evaluateR2derivs"
    assert (
        numpy.fabs(
            potential.evaluatez2derivs(lp + cdfc, R, z, phi=1.0)
            - potential.evaluatez2derivs(lp + cdfc, R, z, phi=1.0)
        )
        < 1e-10
    ), "Dissipative forces not ignored in evaluatez2derivs"
    assert (
        numpy.fabs(
            potential.evaluateRzderivs(lp + cdfc, R, z, phi=1.0)
            - potential.evaluateRzderivs(lp + cdfc, R, z, phi=1.0)
        )
        < 1e-10
    ), "Dissipative forces not ignored in evaluateRzderivs"
    assert (
        numpy.fabs(
            potential.evaluatephi2derivs(lp + cdfc, R, z, phi=1.0)
            - potential.evaluatephi2derivs(lp + cdfc, R, z, phi=1.0)
        )
        < 1e-10
    ), "Dissipative forces not ignored in evaluatephi2derivs"
    assert (
        numpy.fabs(
            potential.evaluateRphiderivs(lp + cdfc, R, z, phi=1.0)
            - potential.evaluateRphiderivs(lp + cdfc, R, z, phi=1.0)
        )
        < 1e-10
    ), "Dissipative forces not ignored in evaluateRphiderivs"
    assert (
        numpy.fabs(
            potential.evaluatephizderivs(lp + cdfc, R, z, phi=1.0)
            - potential.evaluatephizderivs(lp + cdfc, R, z, phi=1.0)
        )
        < 1e-10
    ), "Dissipative forces not ignored in evaluatephizderivs"
    assert (
        numpy.fabs(
            potential.evaluater2derivs(lp + cdfc, R, z, phi=1.0)
            - potential.evaluater2derivs(lp + cdfc, R, z, phi=1.0)
        )
        < 1e-10
    ), "Dissipative forces not ignored in evaluater2derivs"
    return None


def test_dissipative_noVelocityError():
    # Test that calling evaluateXforces for a dissipative potential
    # without including velocity produces an error
    lp = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9, b=0.8)
    cdfc = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.01, const_lnLambda=8.0, dens=lp, sigmar=lambda r: 1.0 / numpy.sqrt(2.0)
    )
    R, z, phi = 2.0, 0.4, 1.1
    with pytest.raises(potential.PotentialError) as excinfo:
        dummy = potential.evaluateRforces(lp + cdfc, R, z, phi=phi)
    with pytest.raises(potential.PotentialError) as excinfo:
        dummy = potential.evaluatephitorques(lp + cdfc, R, z, phi=phi)
    with pytest.raises(potential.PotentialError) as excinfo:
        dummy = potential.evaluatezforces(lp + cdfc, R, z, phi=phi)
    with pytest.raises(potential.PotentialError) as excinfo:
        dummy = potential.evaluaterforces(lp + cdfc, R, z, phi=phi)
    return None


def test_dissipative_noVelocityError_2d():
    # Test that calling evaluateXforces for a dissipative potential
    # without including velocity produces an error in 2D
    lp = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9, b=0.8).toPlanar()
    cdfc = potential.ChandrasekharDynamicalFrictionForce(
        GMs=0.01, const_lnLambda=8.0, dens=lp, sigmar=lambda r: 1.0 / numpy.sqrt(2.0)
    ).toPlanar()
    R, z, phi = 2.0, 0.4, 1.1
    with pytest.raises(potential.PotentialError) as excinfo:
        dummy = potential.evaluateplanarRforces(lp + cdfc, R, phi=phi)
    with pytest.raises(potential.PotentialError) as excinfo:
        dummy = potential.evaluateplanarphitorques(lp + cdfc, R, phi=phi)
    return None


def test_NonInertialFrameForce_2d():
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    nip = potential.NonInertialFrameForce(Omega=0.5)
    # Total radial force on circular orbit at R=2. in the non-inertial frame should be zero
    assert (
        numpy.fabs(
            potential.evaluateplanarRforces(
                potential.toPlanarPotential(lp + nip),
                2.0,
                phi=0.0,
                v=[0.0, 0.0],
            )
        )
        < 1e-10
    ), "Non-inertial frame force does not cancel radial force on circular orbit"
    # Also splitting them up
    assert (
        numpy.fabs(
            potential.evaluateplanarRforces(
                potential.toPlanarPotential(lp), 2.0, phi=0.0
            )
            + potential.evaluateplanarRforces(
                potential.toPlanarPotential(nip),
                2.0,
                phi=0.0,
                v=[0.0, 0.0],
            )
        )
        < 1e-10
    ), "Non-inertial frame force does not cancel radial force on circular orbit"
    assert (
        numpy.fabs(
            potential.evaluateplanarRforces(
                potential.toPlanarPotential(lp), 2.0, phi=0.0
            )
            + potential.toPlanarPotential(nip).Rforce(
                2.0,
                phi=0.0,
                v=[0.0, 0.0],
            )
        )
        < 1e-10
    ), "Non-inertial frame force does not cancel radial force on circular orbit"
    # also the total azimuthal force should be zero
    assert (
        numpy.fabs(
            potential.evaluateplanarphitorques(
                potential.toPlanarPotential(lp + nip),
                2.0,
                phi=0.0,
                v=[0.0, 0.0],
            )
        )
        < 1e-10
    ), "Non-inertial frame force does not cancel phi torque on circular orbit"
    # Also splitting them up
    assert (
        numpy.fabs(
            potential.evaluateplanarphitorques(
                potential.toPlanarPotential(lp), 2.0, phi=0.0
            )
            + potential.evaluateplanarphitorques(
                potential.toPlanarPotential(nip),
                2.0,
                phi=0.0,
                v=[0.0, 0.0],
            )
        )
        < 1e-10
    ), "Non-inertial frame force does not cancel phi torque on circular orbit"
    assert (
        numpy.fabs(
            potential.evaluateplanarphitorques(
                potential.toPlanarPotential(lp), 2.0, phi=0.0
            )
            + potential.toPlanarPotential(nip).phitorque(
                2.0,
                phi=0.0,
                v=[0.0, 0.0],
            )
        )
        < 1e-10
    ), "Non-inertial frame force does not cancel phi torque on circular orbit"
    return None


def test_RingPotential_correctPotentialIntegral():
    # Test that the RingPotential's potential is correct, by comparing it to a
    # direct integral solution of the Poisson equation
    from scipy import integrate, special

    # Direct solution
    def pot(R, z, amp=1.0, a=0.75):
        return (
            -amp
            * integrate.quad(
                lambda k: (
                    special.jv(0, k * R)
                    * special.jv(0, k * a)
                    * numpy.exp(-k * numpy.fabs(z))
                ),
                0.0,
                numpy.inf,
            )[0]
        )

    rp = potential.RingPotential(amp=3.0, a=0.75)
    # Just check a bunch of (R,z)s; z=0 the direct integration doesn't work well, so we don't check that
    Rs, zs = [1.2, 1.2, 0.2, 0.2], [0.1, -1.1, -0.1, 1.1]
    for R, z in zip(Rs, zs):
        assert numpy.fabs(pot(R, z, amp=3.0) - rp(R, z)) < 1e-8, (
            f"RingPotential potential evaluation does not agree with direct integration at (R,z) = ({R},{z})"
        )
    return None


def test_DehnenSmoothWrapper_decay():
    # Test that DehnenSmoothWrapperPotential with decay=True is the opposite
    # of decay=False
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    pot_grow = potential.DehnenSmoothWrapperPotential(pot=lp, tform=4.0, tsteady=3.0)
    pot_decay = potential.DehnenSmoothWrapperPotential(
        pot=lp, tform=4.0, tsteady=3.0, decay=True
    )
    ts = numpy.linspace(0.0, 10.0, 1001)
    assert (
        numpy.amax(
            numpy.fabs(
                numpy.asarray(lp(2.0, 0.0, ts))
                - [pot_grow(2.0, 0.0, t=t) + pot_decay(2.0, 0.0, t=t) for t in ts]
            )
        )
        < 1e-10
    ), (
        "DehnenSmoothWrapper with decay=True is not the opposite of the same with decay=False"
    )
    assert (
        numpy.amax(
            numpy.fabs(
                numpy.asarray(lp.Rforce(2.0, 0.0, ts))
                - [
                    pot_grow.Rforce(2.0, 0.0, t=t) + pot_decay.Rforce(2.0, 0.0, t=t)
                    for t in ts
                ]
            )
        )
        < 1e-10
    ), (
        "DehnenSmoothWrapper with decay=True is not the opposite of the same with decay=False"
    )
    return None


def test_AdiabaticContractionWrapper():
    # Some basic tests of adiabatic contraction
    dm1 = AdiabaticContractionWrapperPotential(
        pot=potential.MWPotential2014[2],
        baryonpot=potential.MWPotential2014[:2],
        f_bar=None,
        method="cautun",
    )
    dm2 = AdiabaticContractionWrapperPotential(
        pot=potential.MWPotential2014[2],
        baryonpot=potential.MWPotential2014[:2],
        f_bar=0.157,
        method="cautun",
    )
    dm3 = AdiabaticContractionWrapperPotential(
        pot=potential.MWPotential2014[2],
        baryonpot=potential.MWPotential2014[:2],
        f_bar=0.157,
        method="blumenthal",
    )
    dm4 = AdiabaticContractionWrapperPotential(
        pot=potential.MWPotential2014[2],
        baryonpot=potential.MWPotential2014[:2],
        f_bar=0.157,
        method="gnedin",
    )
    # at large r, the contraction should be almost negligible (1% for Cautun)
    r = 50.0
    assert (
        numpy.fabs(dm1.vcirc(r) / potential.MWPotential2014[2].vcirc(r) - 1.02) < 1e-2
    ), '"cautun" adiabatic contraction at large distances'
    assert (
        numpy.fabs(dm2.vcirc(r) / potential.MWPotential2014[2].vcirc(r) - 0.97) < 1e-2
    ), '"cautun" adiabatic contraction at large distances'
    assert (
        numpy.fabs(dm3.vcirc(r) / potential.MWPotential2014[2].vcirc(r) - 0.98) < 1e-2
    ), '"blumenthal" adiabatic contraction at large distances'
    assert (
        numpy.fabs(dm4.vcirc(r) / potential.MWPotential2014[2].vcirc(r) - 0.98) < 1e-2
    ), '"gnedin" adiabatic contraction at large distances'
    # For MWPotential2014, contraction at 1 kpc should be about 4 in mass for
    # Cautun (their Fig. 2; Mstar ~ 7e10 Msun)
    r = 1.0 / dm1._ro
    assert (
        numpy.fabs(dm1.mass(r) / potential.MWPotential2014[2].mass(r) - 3.40) < 1e-2
    ), '"cautun" adiabatic contraction does not agree at R ~ 1 kpc'
    assert (
        numpy.fabs(dm2.mass(r) / potential.MWPotential2014[2].mass(r) - 3.18) < 1e-2
    ), '"cautun" adiabatic contraction does not agree at R ~ 1 kpc'
    assert (
        numpy.fabs(dm3.mass(r) / potential.MWPotential2014[2].mass(r) - 4.22) < 1e-2
    ), '"blumenthal" adiabatic contraction does not agree at R ~ 1 kpc'
    assert (
        numpy.fabs(dm4.mass(r) / potential.MWPotential2014[2].mass(r) - 4.04) < 1e-2
    ), '"gnedin" adiabatic contraction does not agree at R ~ 1 kpc'
    # At 10 kpc, it should be more like 2
    r = 10.0 / dm1._ro
    assert (
        numpy.fabs(dm1.mass(r) / potential.MWPotential2014[2].mass(r) - 1.78) < 1e-2
    ), '"cautun" adiabatic contraction does not agree at R ~ 10 kpc'
    assert (
        numpy.fabs(dm2.mass(r) / potential.MWPotential2014[2].mass(r) - 1.64) < 1e-2
    ), '"cautun" adiabatic contraction does not agree at R ~ 10 kpc'
    assert (
        numpy.fabs(dm3.mass(r) / potential.MWPotential2014[2].mass(r) - 1.67) < 1e-2
    ), '"blumenthal" adiabatic contraction does not agree at R ~ 10 kpc'
    assert (
        numpy.fabs(dm4.mass(r) / potential.MWPotential2014[2].mass(r) - 1.43) < 1e-2
    ), '"gnedin" adiabatic contraction does not agree at R ~ 10 kpc'
    return None


def test_AdiabaticContractionWrapper_amp():
    # amp scales the contracted potential (it used to be silently ignored)
    from galpy.orbit import Orbit
    from galpy.util._optional_deps import _JAX_LOADED

    kw = dict(
        pot=potential.MWPotential2014[2],
        baryonpot=potential.MWPotential2014[:2],
        method="cautun",
    )
    dm1 = AdiabaticContractionWrapperPotential(**kw)
    dm2 = AdiabaticContractionWrapperPotential(amp=2.0, **kw)
    assert dm2._amp == 2.0, "AdiabaticContractionWrapperPotential ignores amp"
    for R, z in [(0.5, 0.1), (1.2, -0.3), (80.0, 2.0)]:  # last: beyond rmax
        for func in [
            potential.evaluatePotentials,
            potential.evaluateRforces,
            potential.evaluatezforces,
            potential.evaluateR2derivs,
            potential.evaluateDensities,
        ]:
            assert numpy.fabs(
                func(dm2, R, z) - 2.0 * func(dm1, R, z)
            ) <= 1e-14 * numpy.fabs(func(dm1, R, z)), (
                f"AdiabaticContractionWrapperPotential amp does not scale {func.__name__}"
            )
    # the C implementation also uses amp: dm2 == dm1 + dm1
    ts = numpy.linspace(0.0, 10.0, 101)
    o2 = Orbit([1.0, 0.1, 1.3, 0.1, -0.05, 0.3])
    o11 = o2()
    o2.integrate(ts, dm2, method="dop853_c")
    o11.integrate(ts, dm1 + dm1, method="dop853_c")
    assert numpy.amax(numpy.fabs(o2.getOrbit() - o11.getOrbit())) < 1e-10, (
        "AdiabaticContractionWrapperPotential amp is not used in C orbit integration"
    )
    if _JAX_LOADED:
        # the jax backend (backend-agnostic forces; there is no _rforce_jax)
        import jax.numpy as jnp

        from galpy.backend import as_numpy, use

        rs = jnp.array([0.3, 1.0, 5.0])
        with use("jax", force=True):  # also under a forced torch test run
            f1 = as_numpy(potential.evaluateRforces(dm1, rs, 0.0))
            f2 = as_numpy(potential.evaluateRforces(dm2, rs, 0.0))
        assert numpy.all(numpy.fabs(f2 - 2.0 * f1) < 1e-14 * numpy.fabs(f1)), (
            "AdiabaticContractionWrapperPotential amp does not scale the jax forces"
        )
    return None


def test_AdiabaticContractionWrapper_Phi0_exact():
    # Phi0 is the exact integral of the piecewise-linear contracted force (scipy's
    # quad stopped at 50 subintervals: 3e-7 to 5e-7 off, varying with the
    # parameters, which also made d Phi/d(parameter) ~1e-5 off)
    for kw in (
        dict(
            pot=potential.MWPotential2014[2],
            baryonpot=potential.MWPotential2014[:2],
            method="cautun",
        ),
        dict(
            pot=potential.NFWPotential(amp=2.0, a=2.0),
            baryonpot=potential.HernquistPotential(amp=0.5, a=0.5),
            f_bar=0.157,
            method="cautun",
        ),
    ):
        dm = AdiabaticContractionWrapperPotential(**kw)
        rg, fg = dm._rgrid, dm._rforce_grid
        exact = numpy.sum(0.5 * (fg[1:] + fg[:-1]) * numpy.diff(rg)) + fg[-1] * rg[-1]
        assert numpy.fabs(dm._Phi0 - exact) < 1e-14 * numpy.fabs(exact), (
            "AdiabaticContractionWrapperPotential's Phi0 is not the exact integral "
            "of its force"
        )
    return None


def test_RotateAndTiltWrapper():
    # some tests of the rotate and tilt wrapper
    zvec = numpy.array([numpy.sqrt(1 / 3.0), numpy.sqrt(1 / 3.0), numpy.sqrt(1 / 3.0)])
    zvec /= numpy.sqrt(numpy.sum(zvec**2))
    rot = _rotate_to_arbitrary_vector(numpy.array([[0.0, 0.0, 1.0]]), zvec, inv=True)[0]
    galaxy_pa = 0.3
    pa_rot = numpy.array(
        [
            [numpy.cos(galaxy_pa), numpy.sin(galaxy_pa), 0.0],
            [-numpy.sin(galaxy_pa), numpy.cos(galaxy_pa), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rot = numpy.dot(pa_rot, rot)
    xyz_test = numpy.array([0.5, 0.5, 0.5])
    Rphiz_test = coords.rect_to_cyl(xyz_test[0], xyz_test[1], xyz_test[2])
    txyz_test = numpy.dot(rot, xyz_test)
    tRphiz_test = coords.rect_to_cyl(txyz_test[0], txyz_test[1], txyz_test[2])
    testpot = potential.RotateAndTiltWrapperPotential(
        zvec=zvec, galaxy_pa=galaxy_pa, pot=potential.MWPotential2014
    )
    # test against the transformed potential and a MWPotential evaluated at the transformed coords
    assert (
        evaluatePotentials(testpot, Rphiz_test[0], Rphiz_test[2], phi=Rphiz_test[1])
        - evaluatePotentials(
            potential.MWPotential2014,
            tRphiz_test[0],
            tRphiz_test[2],
            phi=tRphiz_test[1],
        )
    ) < 1e-6, (
        "Evaluating potential at same relative position in a Rotated and tilted MWPotential2014 and non-Rotated does not give same result"
    )
    # Also a triaxial NFW
    NFW_wrapped = potential.RotateAndTiltWrapperPotential(
        zvec=zvec,
        galaxy_pa=galaxy_pa,
        pot=potential.TriaxialNFWPotential(amp=1.0, b=0.7, c=0.5),
    )
    NFW_rot = potential.TriaxialNFWPotential(
        amp=1.0, zvec=zvec, pa=galaxy_pa, b=0.7, c=0.5
    )
    assert (
        evaluatePotentials(NFW_wrapped, Rphiz_test[0], Rphiz_test[2], phi=Rphiz_test[1])
        - evaluatePotentials(NFW_rot, Rphiz_test[0], Rphiz_test[2], phi=Rphiz_test[1])
    ) < 1e-6, (
        "Wrapped and Internally rotated NFW potentials do not match when evaluated at the same point"
    )
    # Try not specifying galaxy_pa, shouldn be =0
    NFW_wrapped = potential.RotateAndTiltWrapperPotential(
        zvec=zvec, pot=potential.TriaxialNFWPotential(amp=1.0, b=0.7, c=0.5)
    )
    NFW_rot = potential.TriaxialNFWPotential(amp=1.0, zvec=zvec, pa=0.0, b=0.7, c=0.5)
    assert (
        evaluatePotentials(NFW_wrapped, Rphiz_test[0], Rphiz_test[2], phi=Rphiz_test[1])
        - evaluatePotentials(NFW_rot, Rphiz_test[0], Rphiz_test[2], phi=Rphiz_test[1])
    ) < 1e-6, (
        "Wrapped and Internally rotated NFW potentials do not match when evaluated at the same point"
    )
    # Try not specifying zvec, should be =[0,0,1]
    NFW_wrapped = potential.RotateAndTiltWrapperPotential(
        galaxy_pa=galaxy_pa, pot=potential.TriaxialNFWPotential(amp=1.0, b=0.7, c=0.5)
    )
    NFW_rot = potential.TriaxialNFWPotential(
        amp=1.0, zvec=[0.0, 0.0, 1.0], pa=galaxy_pa, b=0.7, c=0.5
    )
    assert (
        evaluatePotentials(NFW_wrapped, Rphiz_test[0], Rphiz_test[2], phi=Rphiz_test[1])
        - evaluatePotentials(NFW_rot, Rphiz_test[0], Rphiz_test[2], phi=Rphiz_test[1])
    ) < 1e-6, (
        "Wrapped and Internally rotated NFW potentials do not match when evaluated at the same point"
    )
    # make sure the offset works as intended
    # triaxial NFW at x,y,z = [20.,0.,3.]
    NFW_wrapped = potential.RotateAndTiltWrapperPotential(
        zvec=zvec,
        galaxy_pa=galaxy_pa,
        offset=[20.0, 0.0, 3.0],
        pot=potential.TriaxialNFWPotential(amp=1.0, b=0.7, c=0.5),
    )
    NFW_rot = potential.TriaxialNFWPotential(
        amp=1.0, zvec=zvec, pa=galaxy_pa, b=0.7, c=0.5
    )
    assert (
        evaluatePotentials(NFW_wrapped, 0.0, 0.0, phi=0.0)
        - evaluatePotentials(NFW_rot, 20.0, -3.0, phi=numpy.pi)
    ) < 1e-6, (
        "Wrapped + Offset and Internally rotated NFW potentials do not match when evaluated at the same point"
    )


def test_RotateAndTiltWrapper_pa_inclination_rotation_matrix():
    # Test that the formula for the rotation matrix given in the documentation agrees with the code
    def rotation_matrix_docs(galaxy_pa, inclination, sky_pa):
        return numpy.dot(
            numpy.array(
                [
                    [numpy.cos(galaxy_pa), numpy.sin(galaxy_pa), 0.0],
                    [-numpy.sin(galaxy_pa), numpy.cos(galaxy_pa), 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ),
            numpy.dot(
                numpy.array(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, numpy.cos(inclination), numpy.sin(inclination)],
                        [0.0, -numpy.sin(inclination), numpy.cos(inclination)],
                    ]
                ),
                numpy.array(
                    [
                        [numpy.sin(sky_pa), -numpy.cos(sky_pa), 0.0],
                        [numpy.cos(sky_pa), numpy.sin(sky_pa), 0.0],
                        [0.0, 0.0, 1],
                    ]
                ),
            ),
        )

    galaxy_pa, inclination, sky_pa = 0.3, -0.2, 0.1
    rtwp = potential.RotateAndTiltWrapperPotential(
        pot=potential.MWPotential2014,
        galaxy_pa=galaxy_pa,
        inclination=inclination,
        sky_pa=sky_pa,
    )
    assert numpy.all(
        numpy.fabs(rtwp._rot - rotation_matrix_docs(galaxy_pa, inclination, sky_pa))
        < 1e-10
    ), (
        "Rotation matrix in RotateAndTiltWrapperPotential does not agree with the formula in the documentation"
    )

    galaxy_pa, inclination, sky_pa = -0.3, 1.2, 2.1
    rtwp = potential.RotateAndTiltWrapperPotential(
        pot=potential.MWPotential2014,
        galaxy_pa=galaxy_pa,
        inclination=inclination,
        sky_pa=sky_pa,
    )
    assert numpy.all(
        numpy.fabs(rtwp._rot - rotation_matrix_docs(galaxy_pa, inclination, sky_pa))
        < 1e-10
    ), (
        "Rotation matrix in RotateAndTiltWrapperPotential does not agree with the formula in the documentation"
    )
    return None


def test_integration_RotateAndTiltWrapper():
    ## test a quick orbit integration to hit the C code (also test pure python)
    # two potentials, one offset
    offset = [3.0, 2.0, 1.0]
    mwpot = potential.MWPotential2014
    mwpot_wrapped = potential.RotateAndTiltWrapperPotential(
        pot=potential.MWPotential2014, offset=offset
    )
    # initialise orbit
    ro = 8.0
    orb = orbit.Orbit(ro=ro)
    # another, offset by the same as the potential
    init = orb.vxvv[0]
    R, vR, vT, z, vz, phi = init
    x, y, z = coords.cyl_to_rect(R, phi, z)
    vx, vy, vz = coords.cyl_to_rect_vec(vR, vT, vz, phi)
    tx, ty, tz = x - offset[0], y - offset[1], z - offset[2]
    tR, tphi, tz = coords.rect_to_cyl(tx, ty, tz)
    tvR, tvT, tvz = coords.rect_to_cyl_vec(vx, vy, vz, tR, tphi, tz, cyl=True)
    orb_t = orbit.Orbit([tR, tvR, tvT, tz, tvz, tphi], ro=ro)
    # integrate
    ts = numpy.linspace(0.0, 1.0, 1000)
    orb.integrate(ts, pot=mwpot, method="dop853")
    orb_t.integrate(ts, pot=mwpot_wrapped, method="dop853")
    # translate other orbit to match first one:
    orb_vxvv = orb_t.getOrbit()
    R, vR, vT, z, vz, phi = (
        orb_vxvv[:, 0],
        orb_vxvv[:, 1],
        orb_vxvv[:, 2],
        orb_vxvv[:, 3],
        orb_vxvv[:, 4],
        orb_vxvv[:, 5],
    )
    x, y, z = coords.cyl_to_rect(R, phi, z)
    vx, vy, vz = coords.cyl_to_rect_vec(vR, vT, vz, phi)
    tx, ty, tz = x + offset[0], y + offset[1], z + offset[2]
    tR, tphi, tz = coords.rect_to_cyl(tx, ty, tz)
    # check equal
    Rphi = numpy.dstack([orb.R(ts), orb.z(ts)])[0]
    Rphi_t = numpy.dstack([tR * ro, tz * ro])[0]
    assert numpy.all(numpy.fabs(Rphi - Rphi_t) < 10.0**-10), (
        "Pure python orbit integration in an offset potential does not work as expected"
    )
    # reinitialise orbits, just to be sure
    orb = orbit.Orbit(ro=ro)
    init = orb.vxvv[0]
    R, vR, vT, z, vz, phi = init
    offset = [3.0, 2.0, 1.0]
    x, y, z = coords.cyl_to_rect(R, phi, z)
    vx, vy, vz = coords.cyl_to_rect_vec(vR, vT, vz, phi)
    tx, ty, tz = x - offset[0], y - offset[1], z - offset[2]
    tR, tphi, tz = coords.rect_to_cyl(tx, ty, tz)
    tvR, tvT, tvz = coords.rect_to_cyl_vec(vx, vy, vz, tR, tphi, tz, cyl=True)
    orb_t = orbit.Orbit([tR, tvR, tvT, tz, tvz, tphi], ro=ro)
    # integrate, use C
    orb.integrate(ts, pot=mwpot, method="dop853_c")
    orb_t.integrate(ts, pot=mwpot_wrapped, method="dop853_c")
    orb_vxvv = orb_t.getOrbit()
    R, vR, vT, z, vz, phi = (
        orb_vxvv[:, 0],
        orb_vxvv[:, 1],
        orb_vxvv[:, 2],
        orb_vxvv[:, 3],
        orb_vxvv[:, 4],
        orb_vxvv[:, 5],
    )
    x, y, z = coords.cyl_to_rect(R, phi, z)
    vx, vy, vz = coords.cyl_to_rect_vec(vR, vT, vz, phi)
    tx, ty, tz = x + offset[0], y + offset[1], z + offset[2]
    tR, tphi, tz = coords.rect_to_cyl(tx, ty, tz)
    # check equal
    Rphi = numpy.dstack([orb.R(ts), orb.z(ts)])[0]
    Rphi_t = numpy.dstack([tR * ro, tz * ro])[0]
    assert numpy.all(numpy.fabs(Rphi - Rphi_t) < 10.0**-10), (
        "C orbit integration in an offset potential does not work as expected"
    )
    return None


def test_integration_RotateAndTiltWrapper_timedependent_forcecache():
    # Regression test for the C force cache of RotateAndTiltWrapperPotential
    # being keyed on position only: with a time-dependent wrapped potential,
    # re-evaluating the force at the same position but a different time
    # returned stale forces. Exercised by an orbit initially at rest in a
    # potential that only forms at t > 0 (zero force before tform, so the
    # position repeats exactly at every force evaluation while t advances):
    # with the stale cache, the C-integrated orbit never starts moving
    mn = potential.MiyamotoNagaiPotential(normalize=1.0, a=0.5, b=0.05)
    tdep = potential.DehnenSmoothWrapperPotential(pot=mn, tform=1.0, tsteady=2.0)
    rotpot = potential.RotateAndTiltWrapperPotential(
        pot=tdep,
        zvec=[numpy.sin(0.3), 0.0, numpy.cos(0.3)],
        offset=[0.5, 0.3, 0.2],
    )
    ts = numpy.linspace(0.0, 5.0, 101)
    orb_py = orbit.Orbit([1.0, 0.0, 0.0, 0.3, 0.0, 0.7])
    orb_c = orbit.Orbit([1.0, 0.0, 0.0, 0.3, 0.0, 0.7])
    orb_py.integrate(ts, rotpot, method="dop853")
    orb_c.integrate(ts, rotpot, method="dop853_c")
    # The orbit should move once the potential has formed
    assert numpy.fabs(orb_c.R(ts[-1]) - orb_c.R(ts[0])) > 0.1, (
        "C-integrated orbit in a time-dependent RotateAndTiltWrapperPotential does not move, indicating that the C force cache returns stale forces"
    )
    # and the C integration should agree with the pure-Python one
    vxvv_py = orb_py.getOrbit()
    vxvv_c = orb_c.getOrbit()
    assert numpy.all(numpy.fabs(vxvv_py[:, :5] - vxvv_c[:, :5]) < 10.0**-6), (
        "C orbit integration in a time-dependent RotateAndTiltWrapperPotential does not agree with the pure-Python integration"
    )
    dphi = vxvv_py[:, 5] - vxvv_c[:, 5]
    assert numpy.all(
        numpy.fabs(numpy.arctan2(numpy.sin(dphi), numpy.cos(dphi))) < 10.0**-6
    ), (
        "C orbit integration in a time-dependent RotateAndTiltWrapperPotential does not agree with the pure-Python integration"
    )
    return None


def _quaternions_about_axis(angle, axis):
    # unit quaternions (w,x,y,z) of rotations by angle about axis
    axis = numpy.array(axis, dtype=float) / numpy.sqrt(
        numpy.sum(numpy.array(axis) ** 2)
    )
    return numpy.array(
        [numpy.cos(angle / 2.0)] + [numpy.sin(angle / 2.0) * a for a in axis]
    ).T


def _xp_of(t):
    # the namespace of a time handed to a function of time (traced under jax
    # --jit)
    return get_namespace(t) if is_backend_array(t) else numpy


def _moving_turning_timedep_scf(offset=True, timedep=True):
    # a (time-dependent,) non-axisymmetric SCF potential moving along a
    # tabulated path and turning with a tabulated orientation
    A = numpy.zeros((3, 4, 4))
    A[0, 0, 0] = 1.0
    A[0, 2, 2] = 0.1
    A[0, 2, 1] = 0.03
    A[1, 1, 0] = 0.02
    if timedep:
        tg = numpy.linspace(-1.0, 2.0, 7)
        Acos = numpy.array([A * (1.0 + 0.1 * numpy.sin(t)) for t in tg])
        scf = potential.SCFPotential(Acos=Acos, Asin=0.5 * Acos, a=1.0, tgrid=tg)
    else:
        scf = potential.SCFPotential(Acos=A, Asin=0.5 * A, a=1.0)
    tc = numpy.linspace(-1.0, 2.0, 61)
    xyz = numpy.array([0.3 * numpy.cos(tc), 0.3 * numpy.sin(tc), 0.1 * tc]).T
    q = _quaternions_about_axis(0.9 * tc + 0.2 * tc**2, [1.0, 2.0, 2.0])
    return potential.RotateAndTiltWrapperPotential(
        pot=scf,
        center=(tc, xyz),
        orientation=(tc, q),
        offset=[0.05, -0.02, 0.01] if offset else None,
    )


def test_RotateAndTiltWrapper_timedep_forces_2ndderivs_fd():
    # A moving, turning, non-axisymmetric, time-dependent wrapped potential:
    # the forces are minus the gradient of the potential and the second
    # derivatives minus the gradient of the forces, at several times
    pot = _moving_turning_timedep_scf()
    h = 1e-6
    for R, z, phi, t in (
        (1.2, 0.2, 0.4, 0.2),
        (0.8, -0.1, 1.9, 0.6),
        (1.5, 0.3, -2.0, 1.37),
        (0.6, 0.4, 3.0, -0.55),
    ):

        def pot_at(dR=0.0, dz=0.0, dphi=0.0):
            return potential.evaluatePotentials(
                pot, R + dR, z + dz, phi=phi + dphi, t=t
            )

        assert (
            numpy.fabs(
                potential.evaluateRforces(pot, R, z, phi=phi, t=t)
                + (pot_at(dR=h) - pot_at(dR=-h)) / (2.0 * h)
            )
            < 1e-8
        ), (
            "The Rforce of a moving, turning RotateAndTiltWrapperPotential is not minus its R derivative"
        )
        assert (
            numpy.fabs(
                potential.evaluatezforces(pot, R, z, phi=phi, t=t)
                + (pot_at(dz=h) - pot_at(dz=-h)) / (2.0 * h)
            )
            < 1e-8
        ), (
            "The zforce of a moving, turning RotateAndTiltWrapperPotential is not minus its z derivative"
        )
        assert (
            numpy.fabs(
                potential.evaluatephitorques(pot, R, z, phi=phi, t=t)
                + (pot_at(dphi=h) - pot_at(dphi=-h)) / (2.0 * h)
            )
            < 1e-8
        ), (
            "The phitorque of a moving, turning RotateAndTiltWrapperPotential is not minus its phi derivative"
        )
        # second derivatives from the forces
        hh = 1e-5
        for deriv, force, d in (
            (potential.evaluateR2derivs, potential.evaluateRforces, (hh, 0.0, 0.0)),
            (potential.evaluatez2derivs, potential.evaluatezforces, (0.0, hh, 0.0)),
            (potential.evaluateRzderivs, potential.evaluateRforces, (0.0, hh, 0.0)),
            (
                potential.evaluatephi2derivs,
                potential.evaluatephitorques,
                (0.0, 0.0, hh),
            ),
            (
                potential.evaluateRphiderivs,
                potential.evaluateRforces,
                (0.0, 0.0, hh),
            ),
            (
                potential.evaluatephizderivs,
                potential.evaluatephitorques,
                (0.0, hh, 0.0),
            ),
        ):
            fd = -(
                force(pot, R + d[0], z + d[1], phi=phi + d[2], t=t)
                - force(pot, R - d[0], z - d[1], phi=phi - d[2], t=t)
            ) / (2.0 * hh)
            assert numpy.fabs(deriv(pot, R, z, phi=phi, t=t) - fd) < 1e-7, (
                f"{deriv.__name__} of a moving, turning RotateAndTiltWrapperPotential does not agree with the derivative of the forces"
            )
    return None


def test_RotateAndTiltWrapper_timedep_c_vs_python():
    # C and Python agree for orbits and their variational equations in a
    # moving, turning, time-dependent wrapped potential (with a host)
    pot = potential.MWPotential2014 + _moving_turning_timedep_scf()
    ts = numpy.linspace(0.0, 1.5, 301)
    oc = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.2])
    op = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.2])
    oc.integrate(ts, pot, method="dop853_c")
    op.integrate(ts, pot, method="dop853")
    assert numpy.amax(numpy.fabs(oc.getOrbit() - op.getOrbit())) < 1e-9, (
        "C orbit integration in a moving, turning RotateAndTiltWrapperPotential does not agree with the Python integration"
    )
    dxdv = [1.0, 0.5, -0.3, 0.2, 0.1, -0.4]
    oc.integrate_dxdv(dxdv, ts, pot, method="dop853_c", rectIn=True, rectOut=True)
    op.integrate_dxdv(dxdv, ts, pot, method="dop853", rectIn=True, rectOut=True)
    assert numpy.amax(numpy.fabs(oc.getOrbit_dxdv() - op.getOrbit_dxdv())) < 1e-7, (
        "C variational equations in a moving, turning RotateAndTiltWrapperPotential do not agree with the Python ones"
    )
    return None


def test_RotateAndTiltWrapper_constant_tables():
    # A constant orientation table reproduces the constant orientation, a
    # center the equivalent offset, and angles that are functions of time the
    # rotation matrices of the angles, in Python and in C
    pot = potential.TriaxialNFWPotential(amp=1.0, b=0.8, c=0.6)
    static = potential.RotateAndTiltWrapperPotential(
        pot=pot, zvec=[0.3, 0.2, 1.0], galaxy_pa=0.4, offset=[0.1, -0.2, 0.05]
    )
    tt = numpy.linspace(-1.0, 3.0, 5)
    table = potential.RotateAndTiltWrapperPotential(
        pot=pot,
        orientation=(tt, numpy.tile(static._rot, (5, 1, 1))),
        offset=[0.1, -0.2, 0.05],
    )
    c = numpy.array([0.3, -0.1, 0.2])
    centered = potential.RotateAndTiltWrapperPotential(
        pot=pot,
        zvec=[0.3, 0.2, 1.0],
        galaxy_pa=0.4,
        offset=[0.1, -0.2, 0.05],
        center=c,
    )
    shifted = potential.RotateAndTiltWrapperPotential(
        pot=pot,
        zvec=[0.3, 0.2, 1.0],
        galaxy_pa=0.4,
        offset=numpy.array([0.1, -0.2, 0.05]) - numpy.dot(static._rot, c),
    )
    for R, z, phi, t in ((0.9, 0.1, 0.3, 0.0), (1.4, -0.2, 2.1, 0.7)):
        for f in (
            potential.evaluatePotentials,
            potential.evaluateRforces,
            potential.evaluatezforces,
            potential.evaluatephitorques,
            potential.evaluateR2derivs,
            potential.evaluateRphiderivs,
        ):
            assert (
                numpy.fabs(f(table, R, z, phi=phi, t=t) - f(static, R, z, phi=phi, t=t))
                < 1e-12
            ), (
                "A constant orientation table does not reproduce the constant orientation"
            )
            assert (
                numpy.fabs(
                    f(centered, R, z, phi=phi, t=t) - f(shifted, R, z, phi=phi, t=t)
                )
                < 1e-12
            ), "A constant center does not act as the equivalent offset"
    ts = numpy.linspace(0.0, 2.0, 101)
    for p, q in ((table, static), (centered, shifted)):
        o1 = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.2])
        o2 = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.2])
        o1.integrate(ts, p, method="dop853_c")
        o2.integrate(ts, q, method="dop853_c")
        assert numpy.amax(numpy.fabs(o1.getOrbit() - o2.getOrbit())) < 1e-10, (
            "C orbit integration with constant tables does not agree with the constant orientation or offset"
        )

    # angles that are functions of time: at every time, the rotation of the
    # constant angles at that time
    def incl(t):
        return 0.1 + 0.3 * t

    def gpa(t):
        return -0.3 + 0.4 * t

    def spa(t):
        return 0.5 + 0.5 * t

    def zv(t):
        return [0.3 * numpy.cos(t), 0.2, 1.0]

    fromangles = potential.RotateAndTiltWrapperPotential(
        pot=pot, inclination=incl, galaxy_pa=gpa, sky_pa=spa
    )
    fromzvec = potential.RotateAndTiltWrapperPotential(pot=pot, zvec=zv, galaxy_pa=0.4)
    for t in (0.0, 1.0, 2.5):
        assert numpy.all(
            fromangles._rot_at(numpy, t, None)
            == potential.RotateAndTiltWrapperPotential(
                pot=pot, inclination=incl(t), galaxy_pa=gpa(t), sky_pa=spa(t)
            )._rot
        ), "Angles that are functions of time do not give the rotation of the angles"
        assert numpy.all(
            fromzvec._rot_at(numpy, t, None)
            == potential.RotateAndTiltWrapperPotential(
                pot=pot, zvec=zv(t), galaxy_pa=0.4
            )._rot
        ), "A zvec that is a function of time does not give the rotation of zvec"
    # and the rotation matrices of a tabulated orientation are recovered at
    # the tabulated times from the quaternions it holds
    t4 = numpy.arange(4.0)
    rots = numpy.array(
        [fromangles._rot_at(numpy, t, None) for t in t4[:2]]
        + [fromzvec._rot_at(numpy, t, None) for t in t4[2:]]
    )
    table4 = potential.RotateAndTiltWrapperPotential(pot=pot, orientation=(t4, rots))
    for ii in range(4):
        assert (
            numpy.amax(numpy.fabs(table4._rot_at(numpy, float(ii), None) - rots[ii]))
            < 1e-14
        ), (
            "The orientation's rotation matrices are not recovered at the tabulated times"
        )
    return None


def test_RotateAndTiltWrapper_quaternion_matrix_roundtrip():
    # Rotation matrices are converted to quaternions from their largest
    # component (w for small angles, x, y, or z for angles near pi about that
    # axis); all four branches recover the matrix
    from galpy.potential.RotateAndTiltWrapperPotential import (
        _matrix_to_quaternion,
        _quaternion_to_matrix,
    )

    q = numpy.array(
        [
            _quaternions_about_axis(0.3, [1.0, 2.0, 2.0]),
            _quaternions_about_axis(3.0, [1.0, 0.1, 0.2]),
            _quaternions_about_axis(3.0, [0.1, 1.0, 0.2]),
            _quaternions_about_axis(3.0, [0.2, 0.1, 1.0]),
        ]
    )
    rots = numpy.array([_quaternion_to_matrix(qq) for qq in q])
    qq = _matrix_to_quaternion(rots)
    assert numpy.all(numpy.argmax(numpy.fabs(qq), axis=1) == numpy.arange(4))
    for ii in range(4):
        assert numpy.amax(numpy.fabs(_quaternion_to_matrix(qq[ii]) - rots[ii])) < 1e-14
        # the same rotation: q or -q
        assert (
            numpy.amin(
                [
                    numpy.amax(numpy.fabs(qq[ii] - q[ii])),
                    numpy.amax(numpy.fabs(qq[ii] + q[ii])),
                ]
            )
            < 1e-14
        )
    return None


def test_RotateAndTiltWrapper_rotation_about_z_is_solidbody():
    # A uniform rotation about z reproduces SolidBodyRotationWrapperPotential,
    # and a tilted one RotateAndTiltWrapperPotential(pot=SolidBody...), in
    # Python and in C
    pot = potential.LogarithmicHaloPotential(normalize=1.0, b=0.8, q=0.9)
    omega, pa = 1.3, 0.2
    sb = potential.SolidBodyRotationWrapperPotential(pot=pot, omega=omega, pa=pa)
    tt = numpy.linspace(0.0, 2.0, 401)
    # the frame of pot turns by omega t + pa: R(t) is the rotation by -(omega
    # t + pa) about z
    q = _quaternions_about_axis(-(omega * tt + pa), [0.0, 0.0, 1.0])
    rtw = potential.RotateAndTiltWrapperPotential(pot=pot, orientation=(tt, q))
    tilt = potential.RotateAndTiltWrapperPotential(
        pot=sb, zvec=[0.3, 0.2, 1.0], galaxy_pa=0.4
    )
    R0 = tilt._rot
    rots = numpy.array(
        [
            numpy.dot(
                numpy.array(
                    [
                        [numpy.cos(a), numpy.sin(a), 0.0],
                        [-numpy.sin(a), numpy.cos(a), 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                ),
                R0,
            )
            for a in omega * tt + pa
        ]
    )
    rtw_tilt = potential.RotateAndTiltWrapperPotential(pot=pot, orientation=(tt, rots))

    # the same as functions of time: a pattern speed through galaxy_pa, and
    # the orientation as a function returning the rotation matrix or the
    # quaternion
    def tilted(t):
        xp = _xp_of(t)
        a = omega * t + pa
        c, s = xp.cos(a), xp.sin(a)
        z0 = 0.0 * c
        rz = xp.stack(
            [xp.stack([c, s, z0]), xp.stack([-s, c, z0]), xp.stack([z0, z0, z0 + 1.0])]
        )
        return rz @ (R0 if xp is numpy else xp.asarray(R0))

    def quaternion(t):
        xp = _xp_of(t)
        a = -(omega * t + pa) / 2.0
        return xp.stack([xp.cos(a), 0.0 * a, 0.0 * a, xp.sin(a)])

    rtw_pa = potential.RotateAndTiltWrapperPotential(
        pot=pot, galaxy_pa=lambda t: omega * t + pa
    )
    rtw_q = potential.RotateAndTiltWrapperPotential(pot=pot, orientation=quaternion)
    rtw_tilt_f = potential.RotateAndTiltWrapperPotential(pot=pot, orientation=tilted)
    for R, z, phi, t in ((0.9, 0.1, 0.3, 0.123), (1.4, -0.2, 2.1, 0.7771)):
        for f in (
            potential.evaluatePotentials,
            potential.evaluateRforces,
            potential.evaluatezforces,
            potential.evaluatephitorques,
        ):
            # tables to their interpolation error, functions to round-off
            for p, q, tol in (
                (rtw, sb, 1e-9),
                (rtw_tilt, tilt, 1e-9),
                (rtw_pa, sb, 1e-12),
                (rtw_q, sb, 1e-12),
                (rtw_tilt_f, tilt, 1e-12),
            ):
                assert (
                    numpy.fabs(f(p, R, z, phi=phi, t=t) - f(q, R, z, phi=phi, t=t))
                    < tol
                ), (
                    "A uniform rotation about z does not reproduce SolidBodyRotationWrapperPotential (or, tilted, RotateAndTiltWrapperPotential(pot=SolidBodyRotationWrapperPotential))"
                )
    ts = numpy.linspace(0.0, 2.0, 101)
    for p, q in (
        (rtw, sb),
        (rtw_tilt, tilt),
        (rtw_pa, sb),
        (rtw_q, sb),
        (rtw_tilt_f, tilt),
    ):
        o1 = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.2])
        o2 = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.2])
        o1.integrate(ts, p, method="dop853_c")
        o2.integrate(ts, q, method="dop853_c")
        assert numpy.amax(numpy.fabs(o1.getOrbit() - o2.getOrbit())) < 1e-8, (
            "C orbit integration in a uniformly rotating RotateAndTiltWrapperPotential does not agree with that in the equivalent SolidBodyRotationWrapperPotential"
        )
    return None


def test_RotateAndTiltWrapper_tables_held_outside():
    # Outside of the tabulated times, the center and orientation are held at
    # their end values, in Python and in C
    pot = _moving_turning_timedep_scf(offset=False, timedep=False)
    for t_out, t_end in ((-3.0, -1.0), (5.0, 2.0)):
        for f in (potential.evaluatePotentials, potential.evaluateRforces):
            assert f(pot, 1.1, 0.2, phi=0.3, t=t_out) == f(
                pot, 1.1, 0.2, phi=0.3, t=t_end
            ), (
                "The tabulated center and orientation are not held outside of their times"
            )
    ts = numpy.linspace(2.5, 4.0, 51)
    oc = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.2])
    op = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.2])
    oc.integrate(ts, pot, method="dop853_c")
    op.integrate(ts, pot, method="dop853")
    assert numpy.amax(numpy.fabs(oc.getOrbit() - op.getOrbit())) < 1e-9, (
        "C and Python do not agree outside of the tabulated times"
    )
    return None


def test_RotateAndTiltWrapper_center_orbit():
    # An integrated Orbit as the center: Python evaluates it through the
    # Orbit, C through a spline of its integration output; with a fine
    # integration output, the two agree
    o = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.0])
    # backwards in time, to check that the tabulation is reversed for C
    o.integrate(numpy.linspace(2.0, -1.0, 3001), potential.MWPotential2014)
    A = numpy.zeros((2, 3, 3))
    A[0, 0, 0] = 1.0
    A[0, 2, 2] = 0.1
    A[1, 1, 0] = 0.02
    scf = potential.SCFPotential(amp=0.1, Acos=A, Asin=0.5 * A, a=0.2)
    rtw = potential.RotateAndTiltWrapperPotential(pot=scf, center=o)
    for t in (-0.5, 0.3, 1.7):
        d = numpy.array([0.2, -0.1, 0.05])
        xyz = numpy.array([o.x(t), o.y(t), o.z(t)]).flatten() + d
        R, phi, z = coords.rect_to_cyl(*xyz)
        assert (
            numpy.fabs(
                potential.evaluatePotentials(rtw, R, z, phi=phi, t=t)
                - potential.evaluatePotentials(
                    scf, numpy.hypot(d[0], d[1]), d[2], phi=numpy.arctan2(d[1], d[0])
                )
            )
            < 1e-12
        ), "The potential does not follow the center= Orbit"
    pot = potential.MWPotential2014 + rtw
    ts = numpy.linspace(0.0, 1.5, 101)
    oc = orbit.Orbit([1.1, 0.0, 1.0, 0.0, 0.0, 0.1])
    op = orbit.Orbit([1.1, 0.0, 1.0, 0.0, 0.0, 0.1])
    oc.integrate(ts, pot, method="dop853_c")
    op.integrate(ts, pot, method="dop853")
    assert numpy.amax(numpy.fabs(oc.getOrbit() - op.getOrbit())) < 1e-7, (
        "C and Python orbit integration with a center= Orbit do not agree"
    )
    return None


def test_RotateAndTiltWrapper_center_orbitlike_and_held_outside():
    # An object with an Orbit's interface can be the center= (and the orbit of
    # a non-axisymmetric MovingObjectPotential); an Orbit center is held at
    # its end positions outside of its integration times, in Python as in C
    from scipy import interpolate

    class Trajectory:
        def __init__(self, t, xyz):
            self.t = t
            self._spl = interpolate.CubicSpline(t, xyz, axis=0, bc_type="natural")

        def _xyz(self, t):
            if not is_backend_array(t):
                return self._spl(t)
            # backend (traced under jax --jit) times: the spline's coefficients
            # in their namespace
            from galpy.backend.interpolate import eval_ppoly

            return eval_ppoly(get_namespace(t), self.t, self._spl.c, t)

        def x(self, t):
            return self._xyz(t)[..., 0]

        def y(self, t):
            return self._xyz(t)[..., 1]

        def z(self, t, **kwargs):
            return self._xyz(t)[..., 2]

        # the backends read R, phi, z with _stored=True
        def R(self, t, **kwargs):
            return _xp_of(t).hypot(self.x(t), self.y(t))

        def phi(self, t, **kwargs):
            return _xp_of(t).arctan2(self.y(t), self.x(t))

        def dim(self):
            return 3

        def turn_physical_off(self):
            return None

        def _cache_backend_interp(self):
            return None

    A = numpy.zeros((2, 3, 3))
    A[0, 0, 0] = 1.0
    A[0, 2, 2] = 0.1
    A[1, 1, 0] = 0.02
    scf = potential.SCFPotential(amp=0.1, Acos=A, Asin=0.5 * A, a=0.2)
    tt = numpy.linspace(0.0, 2.0, 21)
    xyz = numpy.array([0.8 * numpy.cos(tt), 0.6 * numpy.sin(tt), 0.1 * tt]).T
    rtw_tab = potential.RotateAndTiltWrapperPotential(pot=scf, center=(tt, xyz))
    rtw_like = potential.RotateAndTiltWrapperPotential(
        pot=scf, center=Trajectory(tt, xyz)
    )
    mop = potential.MovingObjectPotential(Trajectory(tt, xyz), pot=scf)
    for t in (0.3, 1.45, 2.6):
        for f in (
            potential.evaluatePotentials,
            potential.evaluateRforces,
            potential.evaluatezforces,
            potential.evaluatephitorques,
        ):
            ref = f(rtw_tab, 1.1, 0.2, phi=0.3, t=t)
            for p in (rtw_like, mop):
                assert numpy.fabs(f(p, 1.1, 0.2, phi=0.3, t=t) - ref) < 1e-14, (
                    "An Orbit-like center= does not give the tabulated center's potential"
                )
    ts = numpy.linspace(0.0, 2.5, 101)
    oc = orbit.Orbit([1.1, 0.0, 1.0, 0.0, 0.0, 0.1])
    op = orbit.Orbit([1.1, 0.0, 1.0, 0.0, 0.0, 0.1])
    oc.integrate(ts, potential.MWPotential2014 + mop, method="dop853_c")
    op.integrate(ts, potential.MWPotential2014 + mop, method="dop853")
    assert numpy.amax(numpy.fabs(oc.getOrbit() - op.getOrbit())) < 1e-7, (
        "C and Python orbit integration with an Orbit-like center= do not agree"
    )
    # A (backward) Orbit center, held at its end positions
    o = orbit.Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.0])
    o.integrate(numpy.linspace(2.0, -1.0, 3001), potential.MWPotential2014)
    rtw = potential.RotateAndTiltWrapperPotential(pot=scf, center=o)
    for t_out, t_end in ((-1.5, -1.0), (2.6, 2.0)):
        for f in (potential.evaluatePotentials, potential.evaluateRforces):
            assert f(rtw, 1.1, 0.2, phi=0.3, t=t_out) == f(
                rtw, 1.1, 0.2, phi=0.3, t=t_end
            ), "A center= Orbit is not held outside of its integration times"
    ts = numpy.linspace(1.5, 2.5, 101)
    oc = orbit.Orbit([1.1, 0.0, 1.0, 0.0, 0.0, 0.1])
    op = orbit.Orbit([1.1, 0.0, 1.0, 0.0, 0.0, 0.1])
    oc.integrate(ts, potential.MWPotential2014 + rtw, method="dop853_c")
    op.integrate(ts, potential.MWPotential2014 + rtw, method="dop853")
    assert numpy.amax(numpy.fabs(oc.getOrbit() - op.getOrbit())) < 1e-7, (
        "C and Python do not agree outside of a center= Orbit's integration times"
    )
    return None


def test_RotateAndTiltWrapper_functions_of_time():
    # A center and an orientation given as functions of time: Python
    # evaluates them at every time, so that the potential at
    # x = c(t) + R(t)^T d is the wrapped potential at d; C tabulates them over
    # the integration's time range (cinterp_n times) and agrees with Python

    A = numpy.zeros((2, 3, 3))
    A[0, 0, 0] = 1.0
    A[0, 2, 2] = 0.1
    A[1, 1, 0] = 0.02
    scf = potential.SCFPotential(amp=0.1, Acos=A, Asin=0.5 * A, a=0.2)

    # in the namespace of t (traced under jax --jit)
    def center(t):
        xp = _xp_of(t)
        return xp.stack([0.3 * xp.cos(0.7 * t), 0.2 * xp.sin(0.7 * t), 0.05 * t])

    def orientation(t):
        xp = _xp_of(t)
        a, b = 0.9 * t, 0.3 + 0.2 * t
        ca, sa, cb, sb = xp.cos(a), xp.sin(a), xp.cos(b), xp.sin(b)
        z0, o = 0.0 * ca, 0.0 * ca + 1.0
        rz = xp.stack(
            [xp.stack([ca, sa, z0]), xp.stack([-sa, ca, z0]), xp.stack([z0, z0, o])]
        )
        rx = xp.stack(
            [xp.stack([o, z0, z0]), xp.stack([z0, cb, sb]), xp.stack([z0, -sb, cb])]
        )
        return rx @ rz

    rtw = potential.RotateAndTiltWrapperPotential(
        pot=scf, center=center, orientation=orientation
    )
    for t in (-0.4, 0.3, 1.7):
        for d in ((0.2, -0.1, 0.05), (0.0, 0.3, -0.1)):
            x, y, z = center(t) + numpy.dot(orientation(t).T, d)
            for f in (potential.evaluatePotentials, potential.evaluateDensities):
                want = f(
                    scf, numpy.hypot(d[0], d[1]), d[2], phi=numpy.arctan2(d[1], d[0])
                )
                got = f(rtw, numpy.hypot(x, y), z, phi=numpy.arctan2(y, x), t=t)
                assert numpy.fabs(got - want) < 1e-12 * max(1.0, numpy.fabs(want)), (
                    "A center and orientation given as functions of time are not followed"
                )
    ts = numpy.linspace(0.0, 2.0, 101)
    oc = orbit.Orbit([1.1, 0.0, 1.0, 0.0, 0.0, 0.1])
    op = orbit.Orbit([1.1, 0.0, 1.0, 0.0, 0.0, 0.1])
    oc.integrate(ts, potential.MWPotential2014 + rtw, method="dop853_c")
    op.integrate(ts, potential.MWPotential2014 + rtw, method="dop853")
    assert numpy.amax(numpy.fabs(oc.getOrbit() - op.getOrbit())) < 1e-7, (
        "C orbit integration with a center and orientation given as functions of time does not agree with Python"
    )
    # integrating over the same time range again reuses the tabulation
    tables = rtw._cinterp_cache
    oc2 = orbit.Orbit([1.1, 0.0, 1.0, 0.0, 0.0, 0.1])
    oc2.integrate(ts, potential.MWPotential2014 + rtw, method="dop853_c")
    assert rtw._cinterp_cache is tables and numpy.all(
        oc2.getOrbit() == oc.getOrbit()
    ), "The tabulation of the functions of time is not reused"
    # the vertical (linear) C integration tabulates them over its times too
    vp = potential.toVerticalPotential(rtw, 1.1, phi=0.3)
    ol = [orbit.Orbit([0.05, 0.02]) for _ in range(2)]
    ol[0].integrate(ts, vp, method="dop853_c")
    ol[1].integrate(ts, vp, method="dop853")
    assert (
        numpy.amax(numpy.fabs(as_numpy(ol[0].getOrbit()) - as_numpy(ol[1].getOrbit())))
        < 1e-7
    ), (
        "C vertical orbit integration with a center and orientation given as functions of time does not agree with Python"
    )
    # functions of time are tabulated over the integration times in C, which
    # a surface of section does not know in advance
    with pytest.raises(NotImplementedError, match="surface-of-section"):
        orbit.Orbit([1.1, 0.0, 1.0, 0.05, 0.02, 0.1]).SOS(
            potential.MWPotential2014 + rtw, ncross=2, method="dop853_c"
        )
    # an orientation function must return a rotation matrix or a quaternion
    bad = potential.RotateAndTiltWrapperPotential(
        pot=scf, orientation=lambda t: numpy.eye(2)
    )
    with pytest.raises(ValueError, match="orientation= function"):
        potential.evaluatePotentials(bad, 1.0, 0.1, phi=0.2, t=0.3)
    return None


def test_RotateAndTiltWrapper_planar_c():
    # Planar orbits in a RotateAndTiltWrapperPotential (a tilted bar, and a
    # bar with a center and an orientation that are functions of time)
    # integrate in C through the 3D C implementation at z = 0 and agree with
    # Python
    from galpy.potential.Potential import _check_c

    bar = potential.SoftenedNeedleBarPotential(
        amp=0.3, a=0.3, b=0.0, c=0.1, pa=0.3, omegab=0.0
    )
    ts = numpy.linspace(0.0, 5.0, 301)
    for rtw in (
        potential.RotateAndTiltWrapperPotential(
            pot=potential.DehnenBarPotential(),
            zvec=[0.36, 0.48, 0.8],
            galaxy_pa=0.4,
        ),
        potential.RotateAndTiltWrapperPotential(
            pot=bar,
            center=lambda t: [
                0.3 * _xp_of(t).cos(0.7 * t),
                0.2 * _xp_of(t).sin(0.7 * t),
                0.0,
            ],
            inclination=0.3,
            galaxy_pa=0.0,
            sky_pa=lambda t: 0.4 * t,
        ),
    ):
        pot = potential.LogarithmicHaloPotential(normalize=True) + rtw
        assert _check_c(potential.toPlanarPotential(pot))
        oc = orbit.Orbit([1.0, 0.1, 1.0, 0.2])
        op = orbit.Orbit([1.0, 0.1, 1.0, 0.2])
        oc.integrate(ts, pot, method="dop853_c")
        op.integrate(ts, pot, method="dop853")
        for f in ("x", "y", "vx", "vy"):
            assert (
                numpy.amax(
                    numpy.fabs(
                        as_numpy(getattr(oc, f)(ts)) - as_numpy(getattr(op, f)(ts))
                    )
                )
                < 1e-7
            ), (
                "A planar C orbit in a RotateAndTiltWrapperPotential does not agree with Python"
            )
    return None


def test_RotateAndTiltWrapper_center_orientation_errors():
    pot = potential.HernquistPotential()
    tt = numpy.linspace(0.0, 1.0, 5)
    q = _quaternions_about_axis(tt, [0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="not both"):
        potential.RotateAndTiltWrapperPotential(
            pot=pot, orientation=(tt, q), zvec=[0, 0, 1]
        )
    with pytest.raises(ValueError, match="constant orientation="):
        potential.RotateAndTiltWrapperPotential(pot=pot, orientation=q)
    with pytest.raises(ValueError, match="rotation matrices"):
        potential.RotateAndTiltWrapperPotential(pot=pot, orientation=2.0 * numpy.eye(3))
    with pytest.raises(ValueError, match=r"\(N,4\)"):
        potential.RotateAndTiltWrapperPotential(pot=pot, orientation=(tt, q[:, :3]))
    with pytest.raises(ValueError, match="rotation matrices"):
        potential.RotateAndTiltWrapperPotential(
            pot=pot, orientation=(tt, numpy.tile(2.0 * numpy.eye(3), (5, 1, 1)))
        )
    with pytest.raises(ValueError, match="strictly increasing or decreasing"):
        potential.RotateAndTiltWrapperPotential(
            pot=pot, orientation=(tt[[0, 2, 1, 3, 4]], q)
        )
    with pytest.raises(ValueError, match="strictly increasing or decreasing"):
        potential.RotateAndTiltWrapperPotential(
            pot=pot, center=(tt[[0, 2, 1, 3, 4]], numpy.zeros((5, 3)))
        )
    with pytest.raises(ValueError, match="at least 3"):
        potential.RotateAndTiltWrapperPotential(pot=pot, orientation=(tt[:2], q[:2]))
    with pytest.raises(ValueError, match="same length"):
        potential.RotateAndTiltWrapperPotential(pot=pot, orientation=(tt[:4], q))
    with pytest.raises(ValueError, match=r"\(t, xyz\)"):
        potential.RotateAndTiltWrapperPotential(pot=pot, center=(tt, tt, tt))
    with pytest.raises(ValueError, match="shape"):
        potential.RotateAndTiltWrapperPotential(
            pot=pot, center=(tt, numpy.zeros((5, 2)))
        )
    with pytest.raises(ValueError, match="constant center"):
        potential.RotateAndTiltWrapperPotential(pot=pot, center=[1.0, 2.0])
    with pytest.raises(ValueError, match="integrated"):
        potential.RotateAndTiltWrapperPotential(pot=pot, center=orbit.Orbit())
    with pytest.raises(ValueError, match="single object"):
        potential.RotateAndTiltWrapperPotential(
            pot=pot, center=orbit.Orbit([[1.0, 0.0, 1.0, 0.0, 0.0, 0.0]] * 2)
        )
    # an Orbit's integration times are checked like a table's
    o = orbit.Orbit([1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    o.integrate(tt[:2], potential.MWPotential2014)
    with pytest.raises(ValueError, match="at least 3"):
        potential.RotateAndTiltWrapperPotential(pot=pot, center=o)
    return None


def test_RotateAndTiltWrapper_constant_orientation_and_decreasing_tables():
    # A constant orientation=, a rotation matrix or a quaternion, is the same
    # as the angles that give that rotation, in Python and in C; and tables
    # with decreasing times are the same as the same tables reversed
    from galpy.potential.RotateAndTiltWrapperPotential import _matrix_to_quaternion

    bar = potential.SoftenedNeedleBarPotential(
        amp=0.02, a=0.3, b=0.0, c=0.1, pa=0.3, omegab=0.0
    )
    angles = potential.RotateAndTiltWrapperPotential(
        pot=bar, inclination=0.4, galaxy_pa=0.3, sky_pa=-0.7
    )
    rot = angles._rot
    tt = numpy.linspace(0.0, 2.0, 7)
    q = _quaternions_about_axis(tt, [0.2, 0.3, 1.0])
    xyz = numpy.array([0.1 * numpy.sin(tt), 0.2 * tt, 0.05 * tt**2]).T
    pairs = [
        (angles, potential.RotateAndTiltWrapperPotential(pot=bar, orientation=rot)),
        (
            angles,
            potential.RotateAndTiltWrapperPotential(
                pot=bar, orientation=_matrix_to_quaternion(rot[None])[0]
            ),
        ),
        (
            potential.RotateAndTiltWrapperPotential(
                pot=bar, orientation=(tt, q), center=(tt, xyz)
            ),
            potential.RotateAndTiltWrapperPotential(
                pot=bar, orientation=(tt[::-1], q[::-1]), center=(tt[::-1], xyz[::-1])
            ),
        ),
    ]
    ts = numpy.linspace(0.0, 2.0, 101)
    for want, got in pairs:
        for R, z, phi, t in ((0.9, 0.1, 0.3, 0.2), (1.2, -0.2, 2.0, 1.7)):
            for f in (
                potential.evaluatePotentials,
                potential.evaluateRforces,
                potential.evaluatezforces,
                potential.evaluatephitorques,
            ):
                assert numpy.fabs(
                    f(got, R, z, phi=phi, t=t) - f(want, R, z, phi=phi, t=t)
                ) < 1e-13 * (1.0 + numpy.fabs(f(want, R, z, phi=phi, t=t))), (
                    "A constant orientation= or a table with decreasing times does not give the same potential"
                )
        os = [orbit.Orbit([1.1, 0.1, 1.0, 0.05, 0.02, 0.3]) for _ in range(3)]
        os[0].integrate(ts, potential.MWPotential2014 + got, method="dop853_c")
        os[1].integrate(ts, potential.MWPotential2014 + want, method="dop853_c")
        os[2].integrate(ts, potential.MWPotential2014 + got, method="dop853")
        for o in os[1:]:
            for c in ("x", "y", "z", "vx", "vy", "vz"):
                assert (
                    numpy.amax(
                        numpy.fabs(
                            as_numpy(getattr(os[0], c)(ts))
                            - as_numpy(getattr(o, c)(ts))
                        )
                    )
                    < 1e-8
                ), "Orbits in a constant orientation= or a decreasing table differ"
    return None


def test_RotateAndTiltWrapper_triaxial_integer_zvec():
    # An integer zvec works (it used to be normalized in place, which fails
    # for integer arrays) and the input array is not modified
    zvec = numpy.array([0, 1, 1])
    rtw = potential.RotateAndTiltWrapperPotential(
        pot=potential.HernquistPotential(), zvec=zvec
    )
    rtwf = potential.RotateAndTiltWrapperPotential(
        pot=potential.HernquistPotential(), zvec=[0.0, 1.0, 1.0]
    )
    assert numpy.all(rtw._rot == rtwf._rot), (
        "An integer zvec gives a different rotation"
    )
    assert numpy.all(zvec == numpy.array([0, 1, 1])), "zvec was modified"
    zvecf = numpy.array([0.0, 1.0, 1.0])
    potential.RotateAndTiltWrapperPotential(
        pot=potential.HernquistPotential(), zvec=zvecf
    )
    assert numpy.all(zvecf == numpy.array([0.0, 1.0, 1.0])), "zvec was modified"
    # the same for the triaxial potentials' zvec
    tnfw = potential.TriaxialNFWPotential(b=0.8, c=0.6, zvec=zvec)
    tnfwf = potential.TriaxialNFWPotential(b=0.8, c=0.6, zvec=zvecf)
    assert numpy.all(tnfw._rot == tnfwf._rot), (
        "An integer zvec gives a different rotation for a triaxial potential"
    )
    assert numpy.all(zvec == numpy.array([0, 1, 1])) and numpy.all(
        zvecf == numpy.array([0.0, 1.0, 1.0])
    ), "zvec was modified by a triaxial potential"
    return None


def test_vtermnegl_issue314():
    # Test related to issue 314: vterm for negative l
    rp = potential.RazorThinExponentialDiskPotential(normalize=1.0, hr=3.0 / 8.0)
    assert numpy.fabs(rp.vterm(0.5) + rp.vterm(-0.5)) < 10.0**-8.0, (
        "vterm for negative l does not behave as expected"
    )
    return None


def test_Ferrers_Rzderiv_issue319():
    # Test that the Rz derivative works for the FerrersPotential (issue 319)
    fp = potential.FerrersPotential(normalize=1.0)
    from test_SpiralArmsPotential import deriv as derivative

    rzderiv = fp.Rzderiv(0.5, 0.2, phi=1.0)
    rzderiv_finitediff = derivative(
        lambda x: -fp.zforce(x, 0.2, phi=1.0), 0.5, dx=10.0**-8.0
    )
    assert numpy.fabs(rzderiv - rzderiv_finitediff) < 10.0**-7.0, (
        "Rzderiv for FerrersPotential does not agree with finite-difference calculation"
    )
    return None


def test_rtide():
    # Test that rtide is being calculated properly in select potentials
    lp = potential.LogarithmicHaloPotential()
    assert abs(1.0 - lp.rtide(1.0, 0.0, M=1.0) / 0.793700525984) < 10.0**-12.0, (
        "Calculation of rtide in logarithmic potential fails"
    )
    pmass = potential.PlummerPotential(b=0.0)
    assert abs(1.0 - pmass.rtide(1.0, 0.0, M=1.0) / 0.693361274351) < 10.0**-12.0, (
        "Calculation of rtide in point-mass potential fails"
    )
    # Also test function interface
    assert (
        abs(
            1.0
            - potential.rtide(potential.CompositePotential([lp]), 1.0, 0.0, M=1.0)
            / 0.793700525984
        )
        < 10.0**-12.0
    ), "Calculation of rtide in logarithmic potential fails"
    pmass = potential.PlummerPotential(b=0.0)
    assert (
        abs(
            1.0
            - potential.rtide(potential.CompositePotential([pmass]), 1.0, 0.0, M=1.0)
            / 0.693361274351
        )
        < 10.0**-12.0
    ), "Calculation of rtide in point-mass potential fails"
    return None


def test_rtide_noMError():
    # Test the running rtide without M= input raises error
    lp = potential.LogarithmicHaloPotential()
    with pytest.raises(potential.PotentialError) as excinfo:
        dummy = lp.rtide(1.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        dummy = potential.rtide(potential.CompositePotential([lp]), 1.0, 0.0)
    return None


def test_ttensor():
    pmass = potential.KeplerPotential(normalize=1.0)
    tij = as_numpy(pmass.ttensor(1.0, 0.0, 0.0))
    # Full tidal tensor here should be diag(2,-1,-1)
    assert numpy.all(numpy.fabs(tij - numpy.diag([2, -1, -1])) < 1e-10), (
        "Calculation of tidal tensor in point-mass potential fails"
    )
    # Also test eigenvalues
    tij = as_numpy(pmass.ttensor(1.0, 0.0, 0.0, eigenval=True))
    assert numpy.all(numpy.fabs(tij - numpy.array([2, -1, -1])) < 1e-10), (
        "Calculation of tidal tensor in point-mass potential fails"
    )
    # Also test function interface
    tij = as_numpy(
        potential.ttensor(potential.CompositePotential([pmass]), 1.0, 0.0, 0.0)
    )
    # Full tidal tensor here should be diag(2,-1,-1)
    assert numpy.all(numpy.fabs(tij - numpy.diag([2, -1, -1])) < 1e-10), (
        "Calculation of tidal tensor in point-mass potential fails"
    )
    # Also test eigenvalues
    tij = as_numpy(
        potential.ttensor(
            potential.CompositePotential([pmass]), 1.0, 0.0, 0.0, eigenval=True
        )
    )
    assert numpy.all(numpy.fabs(tij - numpy.array([2, -1, -1])) < 1e-10), (
        "Calculation of tidal tensor in point-mass potential fails"
    )
    # Also Test symmetry when y!=0 and z!=0
    tij = as_numpy(
        potential.ttensor(potential.CompositePotential([pmass]), 1.0, 1.0, 1.0)
    )
    assert numpy.all(numpy.fabs(tij[0][1] - tij[1][0]) < 1e-10), (
        "Calculation of tidal tensor in point-mass potential fails"
    )
    assert numpy.all(numpy.fabs(tij[0][2] - tij[2][0]) < 1e-10), (
        "Calculation of tidal tensor in point-mass potential fails"
    )
    assert numpy.all(numpy.fabs(tij[1][2] - tij[2][1]) < 1e-10), (
        "Calculation of tidal tensor in point-mass potential fails"
    )
    return None


def test_ttensor_trace():
    # Test that the trace of the tidal tensor == -4piG density for a bunch of
    # potentials
    pots = [
        potential.KeplerPotential(normalize=1.0),
        potential.LogarithmicHaloPotential(normalize=3.0, q=0.8),
        potential.MiyamotoNagaiPotential(normalize=0.5, a=3.0, b=0.5),
    ]
    R, z, phi = 1.3, -0.2, 2.0
    for pot in pots:
        assert (
            numpy.fabs(
                numpy.trace(pot.ttensor(R, z, phi=phi))
                + 4.0 * numpy.pi * pot.dens(R, z, phi=phi)
            )
            < 1e-10
        ), "Trace of the tidal tensor not equal 4piG density"
    # Also test a list
    assert (
        numpy.fabs(
            numpy.trace(potential.ttensor(potential.MWPotential2014, R, z, phi=phi))
            + 4.0
            * numpy.pi
            * potential.evaluateDensities(potential.MWPotential2014, R, z, phi=phi)
        )
        < 1e-10
    ), "Trace of the tidal tensor not equal 4piG density"
    return None


def test_ttensor_nonaxi():
    # Test that computing the tidal tensor for a non-axi potential raises error
    lp = potential.LogarithmicHaloPotential(normalize=1.0, b=0.8, q=0.7)
    with pytest.raises(potential.PotentialError) as excinfo:
        dummy = lp.ttensor(1.0, 0.0, 0.0)
    with pytest.raises(potential.PotentialError) as excinfo:
        dummy = potential.ttensor(lp, 1.0, 0.0, 0.0)
    return None


# Test that zvc_range returns the range over which the zvc is defined for a
# given E,Lz
def test_zvc_range():
    E, Lz = -1.25, 0.6
    Rmin, Rmax = potential.zvc_range(potential.MWPotential2014, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(potential.MWPotential2014, Rmin, 0.0)
            + Lz**2.0 / 2.0 / Rmin**2.0
            - E
        )
        < 1e-8
    ), "zvc_range does not return radius at which Phi_eff(R,0) = E"
    assert (
        numpy.fabs(
            potential.evaluatePotentials(potential.MWPotential2014, Rmax, 0.0)
            + Lz**2.0 / 2.0 / Rmax**2.0
            - E
        )
        < 1e-8
    ), "zvc_range does not return radius at which Phi_eff(R,0) = E"
    R_a_little_less = Rmin - 1e-4
    assert (
        potential.evaluatePotentials(potential.MWPotential2014, R_a_little_less, 0.0)
        + Lz**2.0 / 2.0 / R_a_little_less**2.0
        > E
    ), "zvc_range does not give the minimum R for which Phi_eff(R,0) < E"
    R_a_little_more = Rmax + 1e-4
    assert (
        potential.evaluatePotentials(potential.MWPotential2014, R_a_little_more, 0.0)
        + Lz**2.0 / 2.0 / R_a_little_more**2.0
        > E
    ), "zvc_range does not give the maximum R for which Phi_eff(R,0) < E"
    # Another one for good measure
    E, Lz = -2.25, 0.2
    Rmin, Rmax = potential.zvc_range(potential.MWPotential2014, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(potential.MWPotential2014, Rmin, 0.0)
            + Lz**2.0 / 2.0 / Rmin**2.0
            - E
        )
        < 1e-8
    ), "zvc_range does not return radius at which Phi_eff(R,0) = E"
    assert (
        numpy.fabs(
            potential.evaluatePotentials(potential.MWPotential2014, Rmax, 0.0)
            + Lz**2.0 / 2.0 / Rmax**2.0
            - E
        )
        < 1e-8
    ), "zvc_range does not return radius at which Phi_eff(R,0) = E"
    R_a_little_less = Rmin - 1e-4
    assert (
        potential.evaluatePotentials(potential.MWPotential2014, R_a_little_less, 0.0)
        + Lz**2.0 / 2.0 / R_a_little_less**2.0
        > E
    ), "zvc_range does not give the minimum R for which Phi_eff(R,0) < E"
    R_a_little_more = Rmax + 1e-4
    assert (
        potential.evaluatePotentials(potential.MWPotential2014, R_a_little_more, 0.0)
        + Lz**2.0 / 2.0 / R_a_little_more**2.0
        > E
    ), "zvc_range does not give the maximum R for which Phi_eff(R,0) < E"
    # Also one for a single potential
    pot = potential.PlummerPotential(normalize=True)
    E, Lz = -1.9, 0.2
    Rmin, Rmax = pot.zvc_range(E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(pot, Rmin, 0.0) + Lz**2.0 / 2.0 / Rmin**2.0 - E
        )
        < 1e-8
    ), "zvc_range does not return radius at which Phi_eff(R,0) = E"
    assert (
        numpy.fabs(
            potential.evaluatePotentials(pot, Rmax, 0.0) + Lz**2.0 / 2.0 / Rmax**2.0 - E
        )
        < 1e-8
    ), "zvc_range does not return radius at which Phi_eff(R,0) = E"
    R_a_little_less = Rmin - 1e-4
    assert (
        potential.evaluatePotentials(pot, R_a_little_less, 0.0)
        + Lz**2.0 / 2.0 / R_a_little_less**2.0
        > E
    ), "zvc_range does not give the minimum R for which Phi_eff(R,0) < E"
    R_a_little_more = Rmax + 1e-4
    assert (
        potential.evaluatePotentials(pot, R_a_little_more, 0.0)
        + Lz**2.0 / 2.0 / R_a_little_more**2.0
        > E
    ), "zvc_range does not give the maximum R for which Phi_eff(R,0) < E"
    return None


# Test that we get [NaN,NaN] when there are no orbits for this combination of E and Lz
def test_zvc_range_undefined():
    # Set up circular orbit at Rc, then ask for Lz > Lzmax(E)
    Rc = 0.6653
    E = (
        potential.evaluatePotentials(potential.MWPotential2014, Rc, 0.0)
        + potential.vcirc(potential.MWPotential2014, Rc) ** 2.0 / 2.0
    )
    Lzmax = Rc * potential.vcirc(potential.MWPotential2014, Rc)
    assert numpy.all(
        numpy.isnan(
            as_numpy(potential.zvc_range(potential.MWPotential2014, E, Lzmax + 1e-4))
        )
    ), (
        "zvc_range does not return [NaN,NaN] when no orbits exist at this combination of (E,Lz)"
    )
    return None


def test_zvc_at_rminmax():
    E, Lz = -1.25, 0.6
    Rmin, Rmax = potential.zvc_range(potential.MWPotential2014, E, Lz)
    assert numpy.fabs(potential.zvc(potential.MWPotential2014, Rmin, E, Lz)) < 1e-8, (
        "zvc at minimum from zvc_range is not at zero height"
    )
    assert numpy.fabs(potential.zvc(potential.MWPotential2014, Rmax, E, Lz)) < 1e-8, (
        "zvc at maximum from zvc_range is not at zero height"
    )
    # Another one for good measure
    E, Lz = -2.25, 0.2
    Rmin, Rmax = potential.zvc_range(potential.MWPotential2014, E, Lz)
    assert numpy.fabs(potential.zvc(potential.MWPotential2014, Rmin, E, Lz)) < 1e-8, (
        "zvc at minimum from zvc_range is not at zero height"
    )
    assert numpy.fabs(potential.zvc(potential.MWPotential2014, Rmax, E, Lz)) < 1e-8, (
        "zvc at maximum from zvc_range is not at zero height"
    )
    # Also for a single potential
    pot = potential.PlummerPotential(normalize=True)
    E, Lz = -1.9, 0.2
    Rmin, Rmax = pot.zvc_range(E, Lz)
    assert numpy.fabs(pot.zvc(Rmin, E, Lz)) < 1e-8, (
        "zvc at minimum from zvc_range is not at zero height"
    )
    assert numpy.fabs(pot.zvc(Rmax, E, Lz)) < 1e-8, (
        "zvc at maximum from zvc_range is not at zero height"
    )
    return None


def test_zvc():
    E, Lz = -1.25, 0.6
    Rmin, Rmax = potential.zvc_range(potential.MWPotential2014, E, Lz)
    Rtrial = 0.5 * (Rmin + Rmax)
    ztrial = potential.zvc(potential.MWPotential2014, Rtrial, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(potential.MWPotential2014, Rtrial, ztrial)
            + Lz**2.0 / 2.0 / Rtrial**2.0
            - E
        )
        < 1e-8
    ), "zvc does not return the height at which Phi_eff(R,z) = E"
    Rtrial = Rmin + 0.25 * (Rmax - Rmin)
    ztrial = potential.zvc(potential.MWPotential2014, Rtrial, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(potential.MWPotential2014, Rtrial, ztrial)
            + Lz**2.0 / 2.0 / Rtrial**2.0
            - E
        )
        < 1e-8
    ), "zvc does not return the height at which Phi_eff(R,z) = E"
    Rtrial = Rmin + 0.75 * (Rmax - Rmin)
    ztrial = potential.zvc(potential.MWPotential2014, Rtrial, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(potential.MWPotential2014, Rtrial, ztrial)
            + Lz**2.0 / 2.0 / Rtrial**2.0
            - E
        )
        < 1e-8
    ), "zvc does not return the height at which Phi_eff(R,z) = E"
    # Another one for good measure
    E, Lz = -2.25, 0.2
    Rmin, Rmax = potential.zvc_range(potential.MWPotential2014, E, Lz)
    Rtrial = 0.5 * (Rmin + Rmax)
    ztrial = potential.zvc(potential.MWPotential2014, Rtrial, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(potential.MWPotential2014, Rtrial, ztrial)
            + Lz**2.0 / 2.0 / Rtrial**2.0
            - E
        )
        < 1e-8
    ), "zvc does not return the height at which Phi_eff(R,z) = E"
    Rtrial = Rmin + 0.25 * (Rmax - Rmin)
    ztrial = potential.zvc(potential.MWPotential2014, Rtrial, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(potential.MWPotential2014, Rtrial, ztrial)
            + Lz**2.0 / 2.0 / Rtrial**2.0
            - E
        )
        < 1e-8
    ), "zvc does not return the height at which Phi_eff(R,z) = E"
    Rtrial = Rmin + 0.75 * (Rmax - Rmin)
    ztrial = potential.zvc(potential.MWPotential2014, Rtrial, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(potential.MWPotential2014, Rtrial, ztrial)
            + Lz**2.0 / 2.0 / Rtrial**2.0
            - E
        )
        < 1e-8
    ), "zvc does not return the height at which Phi_eff(R,z) = E"
    # Also for a single potential
    pot = potential.PlummerPotential(normalize=True)
    E, Lz = -1.9, 0.2
    Rmin, Rmax = pot.zvc_range(E, Lz)
    Rtrial = 0.5 * (Rmin + Rmax)
    ztrial = pot.zvc(Rtrial, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(pot, Rtrial, ztrial)
            + Lz**2.0 / 2.0 / Rtrial**2.0
            - E
        )
        < 1e-8
    ), "zvc does not return the height at which Phi_eff(R,z) = E"
    Rtrial = Rmin + 0.25 * (Rmax - Rmin)
    ztrial = pot.zvc(Rtrial, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(pot, Rtrial, ztrial)
            + Lz**2.0 / 2.0 / Rtrial**2.0
            - E
        )
        < 1e-8
    ), "zvc does not return the height at which Phi_eff(R,z) = E"
    Rtrial = Rmin + 0.75 * (Rmax - Rmin)
    ztrial = pot.zvc(Rtrial, E, Lz)
    assert (
        numpy.fabs(
            potential.evaluatePotentials(pot, Rtrial, ztrial)
            + Lz**2.0 / 2.0 / Rtrial**2.0
            - E
        )
        < 1e-8
    ), "zvc does not return the height at which Phi_eff(R,z) = E"
    return None


# Test that zvc outside of zvc_range is NaN
def test_zvc_undefined():
    E, Lz = -1.25, 0.6
    Rmin, Rmax = potential.zvc_range(potential.MWPotential2014, E, Lz)
    assert numpy.isnan(potential.zvc(potential.MWPotential2014, Rmin - 1e-4, E, Lz)), (
        "zvc at R < Rmin is not NaN"
    )
    assert numpy.isnan(potential.zvc(potential.MWPotential2014, Rmax + 1e-4, E, Lz)), (
        "zvc at R > Rmax is not NaN"
    )
    # Another one for good measure
    E, Lz = -2.25, 0.2
    Rmin, Rmax = potential.zvc_range(potential.MWPotential2014, E, Lz)
    assert numpy.isnan(potential.zvc(potential.MWPotential2014, Rmin - 1e-4, E, Lz)), (
        "zvc at R < Rmin is not NaN"
    )
    assert numpy.isnan(potential.zvc(potential.MWPotential2014, Rmax + 1e-4, E, Lz)), (
        "zvc at R > Rmax is not NaN"
    )
    return None


# Check that we get the correct ValueError if no solution can be found
def test_zvc_valueerror():
    E, Lz = -1.25 + 100, 0.6
    with pytest.raises(ValueError) as excinfo:
        potential.zvc(potential.MWPotential2014, 0.7, E + 100, Lz)
    return None


def test_rhalf():
    # Test some known cases
    a = numpy.pi
    # Hernquist, r12= (1+sqrt(2))a
    hp = potential.HernquistPotential(amp=1.0, a=a)
    assert numpy.fabs(hp.rhalf() - (1.0 + numpy.sqrt(2.0)) * a) < 1e-10, (
        "Half-mass radius of the Hernquist potential incorrect"
    )
    # DehnenSpherical, r12= a/(2^(1/(3-alpha)-1)
    alpha = 1.34
    hp = potential.DehnenSphericalPotential(amp=1.0, a=a, alpha=alpha)
    assert numpy.fabs(hp.rhalf() - a / (2 ** (1.0 / (3.0 - alpha)) - 1.0)) < 1e-10, (
        "Half-mass radius of the DehnenSpherical potential incorrect"
    )
    # Plummer, r12= b/sqrt(1/0.5^(2/3)-1)
    pp = potential.PlummerPotential(amp=1.0, b=a)
    assert (
        numpy.fabs(potential.rhalf(pp) - a / numpy.sqrt(0.5 ** (-2.0 / 3.0) - 1.0))
        < 1e-10
    ), "Half-mass radius of the Plummer potential incorrect"
    return None


def test_tdyn():
    # Spherical: tdyn = 2piR/vc
    a = numpy.pi
    # Hernquist
    hp = potential.HernquistPotential(amp=1.0, a=a)
    R = 1.4
    assert numpy.fabs(hp.tdyn(R) - 2.0 * numpy.pi * R / hp.vcirc(R)) < 1e-10, (
        "Dynamical time of the Hernquist potential incorrect"
    )
    # DehnenSpherical
    alpha = 1.34
    hp = potential.DehnenSphericalPotential(amp=1.0, a=a, alpha=alpha)
    assert (
        numpy.fabs(potential.tdyn(hp, R) - 2.0 * numpy.pi * R / hp.vcirc(R)) < 1e-10
    ), "Dynamical time of the DehnenSpherical potential incorrect"
    # Axi, this approx. holds
    hp = potential.MiyamotoNagaiPotential(amp=1.0, a=a, b=a / 5.0)
    R = 3.4
    assert numpy.fabs(hp.tdyn(R) / (2.0 * numpy.pi * R / hp.vcirc(R)) - 1.0) < 0.03, (
        "Dynamical time of the Miyamoto-Nagai potential incorrect"
    )
    return None


def test_NumericalPotentialDerivativesMixin():
    # Test that the NumericalPotentialDerivativesMixin works as expected
    def get_mixin_first_instance(cls, *args, **kwargs):
        # Function to return instance of a class for Potential cls where
        # the NumericalPotentialDerivativesMixin comes first, so all derivs
        # are numerical (should otherwise always be used second!)
        class NumericalPot(potential.NumericalPotentialDerivativesMixin, cls):
            def __init__(self, *args, **kwargs):
                potential.NumericalPotentialDerivativesMixin.__init__(self, kwargs)
                cls.__init__(self, *args, **kwargs)

        return NumericalPot(*args, **kwargs)

    # Function to check all numerical derivatives
    def check_numerical_derivs(Pot, NumPot, tol=1e-6, tol2=1e-5):
        # tol: tolerance for forces, tol2: tolerance for 2nd derivatives
        # Check wide range of R,z,phi
        Rs = numpy.array([0.5, 1.0, 2.0])
        Zs = numpy.array([0.0, 0.125, -0.125, 0.25, -0.25])
        phis = numpy.array(
            [0.0, 0.5, -0.5, 1.0, -1.0, numpy.pi, 0.5 + numpy.pi, 1.0 + numpy.pi]
        )
        for ii in range(len(Rs)):
            for jj in range(len(Zs)):
                for kk in range(len(phis)):
                    # Forces
                    assert (
                        numpy.fabs(
                            (
                                Pot.Rforce(Rs[ii], Zs[jj], phi=phis[kk])
                                - NumPot.Rforce(Rs[ii], Zs[jj], phi=phis[kk])
                            )
                            / Pot.Rforce(Rs[ii], Zs[jj], phi=phis[kk])
                        )
                        < tol
                    ), (
                        f"NumericalPotentialDerivativesMixin applied to {Pot.__class__.__name__} Potential does not give the correct Rforce"
                    )
                    assert (
                        numpy.fabs(
                            (
                                Pot.zforce(Rs[ii], Zs[jj], phi=phis[kk])
                                - NumPot.zforce(Rs[ii], Zs[jj], phi=phis[kk])
                            )
                            / Pot.zforce(Rs[ii], Zs[jj], phi=phis[kk]) ** (Zs[jj] > 0.0)
                        )
                        < tol
                    ), (
                        f"NumericalPotentialDerivativesMixin applied to {Pot.__class__.__name__} Potential does not give the correct zforce"
                    )
                    assert (
                        numpy.fabs(
                            (
                                Pot.phitorque(Rs[ii], Zs[jj], phi=phis[kk])
                                - NumPot.phitorque(Rs[ii], Zs[jj], phi=phis[kk])
                            )
                            / Pot.phitorque(Rs[ii], Zs[jj], phi=phis[kk])
                            ** Pot.isNonAxi
                        )
                        < tol
                    ), (
                        f"NumericalPotentialDerivativesMixin applied to {Pot.__class__.__name__} Potential does not give the correct phitorque"
                    )
                    # Second derivatives
                    assert (
                        numpy.fabs(
                            (
                                Pot.R2deriv(Rs[ii], Zs[jj], phi=phis[kk])
                                - NumPot.R2deriv(Rs[ii], Zs[jj], phi=phis[kk])
                            )
                            / Pot.R2deriv(Rs[ii], Zs[jj], phi=phis[kk])
                        )
                        < tol2
                    ), (
                        f"NumericalPotentialDerivativesMixin applied to {Pot.__class__.__name__} Potential does not give the correct R2deriv"
                    )
                    assert (
                        numpy.fabs(
                            (
                                Pot.z2deriv(Rs[ii], Zs[jj], phi=phis[kk])
                                - NumPot.z2deriv(Rs[ii], Zs[jj], phi=phis[kk])
                            )
                            / Pot.z2deriv(Rs[ii], Zs[jj], phi=phis[kk])
                        )
                        < tol2
                    ), (
                        f"NumericalPotentialDerivativesMixin applied to {Pot.__class__.__name__} Potential does not give the correct z2deriv"
                    )
                    assert (
                        numpy.fabs(
                            (
                                Pot.phi2deriv(Rs[ii], Zs[jj], phi=phis[kk])
                                - NumPot.phi2deriv(Rs[ii], Zs[jj], phi=phis[kk])
                            )
                            / Pot.phi2deriv(Rs[ii], Zs[jj], phi=phis[kk])
                            ** Pot.isNonAxi
                        )
                        < tol2
                    ), (
                        f"NumericalPotentialDerivativesMixin applied to {Pot.__class__.__name__} Potential does not give the correct phi2deriv"
                    )
                    assert (
                        numpy.fabs(
                            (
                                Pot.Rzderiv(Rs[ii], Zs[jj], phi=phis[kk])
                                - NumPot.Rzderiv(Rs[ii], Zs[jj], phi=phis[kk])
                            )
                            / Pot.Rzderiv(Rs[ii], Zs[jj], phi=phis[kk])
                            ** (Zs[jj] > 0.0)
                        )
                        < tol2
                    ), (
                        f"NumericalPotentialDerivativesMixin applied to {Pot.__class__.__name__} Potential does not give the correct Rzderiv"
                    )
                    assert (
                        numpy.fabs(
                            (
                                Pot.Rphideriv(Rs[ii], Zs[jj], phi=phis[kk])
                                - NumPot.Rphideriv(Rs[ii], Zs[jj], phi=phis[kk])
                            )
                            / Pot.Rphideriv(Rs[ii], Zs[jj], phi=phis[kk])
                            ** Pot.isNonAxi
                        )
                        < tol2
                    ), (
                        f"NumericalPotentialDerivativesMixin applied to {Pot.__class__.__name__} Potential does not give the correct Rphideriv"
                    )
                    assert (
                        numpy.fabs(
                            (
                                Pot.phizderiv(Rs[ii], Zs[jj], phi=phis[kk])
                                - NumPot.phizderiv(Rs[ii], Zs[jj], phi=phis[kk])
                            )
                            / Pot.phizderiv(Rs[ii], Zs[jj], phi=phis[kk])
                            ** (Pot.isNonAxi * (Zs[jj] != 0.0))
                        )
                        < tol2
                    ), (
                        f"NumericalPotentialDerivativesMixin applied to {Pot.__class__.__name__} Potential does not give the correct phizderiv"
                    )
        return None

    # Now check some potentials
    # potential.MiyamotoNagaiPotential
    mp = potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.05)
    num_mp = get_mixin_first_instance(
        potential.MiyamotoNagaiPotential, amp=1.0, a=0.5, b=0.05
    )
    check_numerical_derivs(mp, num_mp)
    # potential.DehnenBarPotential
    dp = potential.DehnenBarPotential()
    num_dp = get_mixin_first_instance(potential.DehnenBarPotential)
    check_numerical_derivs(dp, num_dp)
    return None


def test_harmonic_planar_stm_vs_fd_of_flow():
    # Ground-truth (finite-difference-of-the-flow) check of the C planar
    # variational state-transition matrix for the spherical-harmonic family
    # (SCFPotential, MultipoleExpansionPotential). Their C planar second
    # derivatives feed the 2D variational equations (integrate_dxdv); a
    # sign/factor error there is invisible to the Liouville det(M)=1 test -- a
    # wrong-but-symmetric Hessian is still a Hamiltonian flow -- but it shifts the
    # actual deviation vectors. FD of the flow uses only the (trusted) forces, so
    # it is independent of any second-derivative code and pins their absolute
    # value. This regression-guards the SCF planar 2nd-deriv sign fix and the
    # DiskSCF planar variational wiring (the disk correction terms vanish
    # identically at z=0 because H(0)=0, so the planar STM is driven by the
    # embedded SCF part plus the trivially-zero correction Hessian). (The 3D
    # Hessian is validated in the variational-3D PR, where that C code lives.)
    from galpy.orbit import Orbit
    from galpy.potential import (
        DiskSCFPotential,
        SCFPotential,
        scf_compute_coeffs_spherical,
    )

    def _hern(R, z=0.0, phi=0.0):
        r = numpy.sqrt(R**2 + z**2)
        return 1.0 / (2.0 * numpy.pi) / (r * (1.0 + r) ** 3)

    Acos_s, _ = scf_compute_coeffs_spherical(_hern, 6, a=1.3)
    Nn = Acos_s.shape[0]
    Acos = numpy.zeros((Nn, 3, 3))
    Asin = numpy.zeros((Nn, 3, 3))
    Acos[:, 0, 0] = Acos_s[:, 0, 0]
    Acos[0, 2, 2] = 0.05 * Acos_s[0, 0, 0]  # l=2,m=2 -> non-axisymmetric
    Asin[0, 2, 2] = 0.03 * Acos_s[0, 0, 0]
    scf_axi = SCFPotential(Acos=Acos_s, a=1.3, normalize=True)
    scf_nonaxi = SCFPotential(Acos=Acos, Asin=Asin, a=1.3, normalize=True)
    mp_axi = mockMultipoleExpansionAxiPotential()
    mp_axi.normalize(1.0)
    mp_nonaxi = mockMultipoleExpansionPotential()
    mp_nonaxi.normalize(1.0)
    dscf = DiskSCFPotential(normalize=1.0)
    # (label, planar potential, tolerance): the FD of the flow is central with
    # eps = 1e-4, where the adaptive integrator's error over eps (~2e-8 here,
    # ~1e-5 for the grid-spline non-axisymmetric Multipole, which integrates
    # less accurately) still dominates the eps^2 truncation; forward FD with
    # eps = 1e-6 amplified that error 100x more, to as much as 5.5e-4 for the
    # Multipole depending on the machine's rounding. Far tighter than the O(1)
    # shift a sign/factor error would produce.
    pots = [
        ("SCF (axi)", scf_axi.toPlanar(), 5e-7),
        ("SCF (non-axi)", scf_nonaxi.toPlanar(), 5e-7),
        ("Multipole (axi)", mp_axi.toPlanar(), 5e-7),
        ("Multipole (non-axi)", mp_nonaxi.toPlanar(), 5e-5),
        ("DiskSCF", dscf.toPlanar(), 5e-7),
    ]
    times = numpy.linspace(0.0, 2.0, 101)
    R0, vR0, vT0, phi0 = 1.0, 0.1, 1.1, 0.3

    def cyl2rect(R, vR, vT, phi):
        c, s = numpy.cos(phi), numpy.sin(phi)
        return numpy.array([R * c, R * s, vR * c - vT * s, vR * s + vT * c])

    def rect2cyl(x, y, vx, vy):
        R = numpy.hypot(x, y)
        c, s = x / R, y / R
        return [R, vx * c + vy * s, -vx * s + vy * c, numpy.arctan2(y, x)]

    eps = 1e-4
    for name, ptp, tol in pots:

        def flow(rect0):
            o = Orbit(rect2cyl(*rect0))
            o.integrate(times, ptp, method="dop853_c")
            of = o.getOrbit()[-1]
            return cyl2rect(of[0], of[1], of[2], of[3])

        rect0 = cyl2rect(R0, vR0, vT0, phi0)
        for ii in range(4):
            pert = numpy.zeros(4)
            pert[ii] = eps
            fd = (flow(rect0 + pert) - flow(rect0 - pert)) / (2.0 * eps)
            o = Orbit([R0, vR0, vT0, phi0])
            dxdv = numpy.zeros(4)
            dxdv[ii] = 1.0
            o.integrate_dxdv(
                dxdv, times, ptp, method="dop853_c", rectIn=True, rectOut=True
            )
            stm = o.getOrbit_dxdv()[-1, :]
            assert numpy.all(numpy.fabs(stm - fd) < tol), (
                f"{name} C planar STM column {ii} disagrees with "
                f"finite-difference-of-the-flow by {numpy.amax(numpy.fabs(stm - fd)):g}"
            )
    return None


# Test that we don't get the "FutureWarning: Using a non-tuple sequence for multidimensional indexing is deprecated" numpy warning for the SCF potential; issue #347
def test_scf_analytic_2ndderiv():
    # SCFPotential's second derivatives are now analytic (via the
    # spherical-harmonic Hessian + SphericalHarmonicPotentialMixin chain rule),
    # not the NumericalPotentialDerivativesMixin finite differences. They must
    # match a finite-difference of the (analytic) forces to ~analytic precision,
    # for an axisymmetric and a genuinely non-axisymmetric SCF instance.
    from galpy.potential import (
        NumericalPotentialDerivativesMixin,
        SCFPotential,
        scf_compute_coeffs_spherical,
    )

    assert not isinstance(
        SCFPotential(Acos=numpy.ones((2, 1, 1))), NumericalPotentialDerivativesMixin
    ), "SCFPotential should no longer use NumericalPotentialDerivativesMixin"

    def _hern(R, z=0.0, phi=0.0):
        r = numpy.sqrt(R**2 + z**2)
        return 1.0 / (2.0 * numpy.pi) / (r * (1.0 + r) ** 3)

    Acos_s, _ = scf_compute_coeffs_spherical(_hern, 6, a=1.3)
    Nn = Acos_s.shape[0]
    Acos = numpy.zeros((Nn, 3, 3))
    Asin = numpy.zeros((Nn, 3, 3))
    Acos[:, 0, 0] = Acos_s[:, 0, 0]
    Acos[0, 2, 2] = 0.05 * Acos_s[0, 0, 0]  # l=2,m=2 -> non-axisymmetric
    Asin[0, 2, 2] = 0.03 * Acos_s[0, 0, 0]
    pots = [
        SCFPotential(Acos=Acos_s, a=1.3, normalize=True),  # axisymmetric
        SCFPotential(Acos=Acos, Asin=Asin, a=1.3, normalize=True),  # non-axi
    ]
    h = 1e-6
    for p in pots:
        for R, z, phi in [(1.0, 0.3, 0.4), (2.0, 0.1, 1.1), (0.7, -0.5, 2.5)]:
            kw = dict(use_physical=False)
            checks = {
                "R2": (
                    p.R2deriv(R, z, phi=phi, **kw),
                    -(
                        p.Rforce(R + h, z, phi=phi, **kw)
                        - p.Rforce(R - h, z, phi=phi, **kw)
                    )
                    / (2 * h),
                ),
                "z2": (
                    p.z2deriv(R, z, phi=phi, **kw),
                    -(
                        p.zforce(R, z + h, phi=phi, **kw)
                        - p.zforce(R, z - h, phi=phi, **kw)
                    )
                    / (2 * h),
                ),
                "Rz": (
                    p.Rzderiv(R, z, phi=phi, **kw),
                    -(
                        p.Rforce(R, z + h, phi=phi, **kw)
                        - p.Rforce(R, z - h, phi=phi, **kw)
                    )
                    / (2 * h),
                ),
                "phi2": (
                    p.phi2deriv(R, z, phi=phi, **kw),
                    -(
                        p.phitorque(R, z, phi=phi + h, **kw)
                        - p.phitorque(R, z, phi=phi - h, **kw)
                    )
                    / (2 * h),
                ),
                "Rphi": (
                    p.Rphideriv(R, z, phi=phi, **kw),
                    -(
                        p.Rforce(R, z, phi=phi + h, **kw)
                        - p.Rforce(R, z, phi=phi - h, **kw)
                    )
                    / (2 * h),
                ),
                "phiz": (
                    p.phizderiv(R, z, phi=phi, **kw),
                    -(
                        p.zforce(R, z, phi=phi + h, **kw)
                        - p.zforce(R, z, phi=phi - h, **kw)
                    )
                    / (2 * h),
                ),
            }
            for name, (ana, fd) in checks.items():
                assert numpy.fabs(ana - fd) < 1e-6, (
                    f"SCF analytic {name}deriv differs from FD by {numpy.fabs(ana - fd):g}"
                )
    # Degenerate-point branches: at r=0 the radial basis' 2nd derivative and the
    # full spherical 2nd-derivative set are defined to be zero, and a
    # non-axisymmetric (m>0) expansion evaluated on the z-axis must nudge off the
    # pole so the angular derivatives stay finite.
    axi, nonaxi = pots
    N, L, _ = axi._Acos.shape
    assert numpy.all(as_numpy(axi._d2phiTilde(0.0, N, L)) == 0.0), (
        "SCF _d2phiTilde should vanish at r=0"
    )
    assert axi._compute_spher_2nd_derivs_at_point(0.0, 0.0, 0.0) == (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ), "SCF spherical 2nd derivs should vanish at the origin"
    onaxis = nonaxi._compute_spher_2nd_derivs_at_point(0.0, 0.5, 0.3)
    assert numpy.all(numpy.isfinite(onaxis)), (
        "non-axi SCF 2nd derivs should stay finite on the z-axis (pole nudge)"
    )
    return None


def test_scf_tupleindexwarning():
    import warnings

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("error", FutureWarning)
        p = mockSCFZeeuwPotential()
        p.Rforce(1.0, 0.0)
    # another one reported by Nil, now problem is with array input
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("error", FutureWarning)
        p = mockSCFZeeuwPotential()
        p.Rforce(numpy.atleast_1d(1.0), numpy.atleast_1d(0.0))
    return None


# Test that conversion between xi and R works as expected
def test_scf_xiToR():
    from galpy.potential.SCFPotential import _RToxi, _xiToR

    a = numpy.pi
    r = 1.4
    assert numpy.fabs(_xiToR(_RToxi(r, a=a), a=a) - r) < 1e-10, (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    xi = 1.3
    assert numpy.fabs(_RToxi(_xiToR(xi, a=a), a=a) - xi) < 1e-10, (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    # Also for arrays
    r = numpy.linspace(0.1, 5.3, 21)
    assert numpy.all(numpy.fabs(_xiToR(_RToxi(r, a=a), a=a) - r) < 1e-10), (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    xi = numpy.linspace(-0.9, 0.9, 21)
    assert numpy.all(numpy.fabs(_RToxi(_xiToR(xi, a=a), a=a) - xi) < 1e-10), (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    # Check 0 and inf
    r = 0
    assert numpy.fabs(_RToxi(r, a=a) + 1) < 1e-10, (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    xi = -1.0
    assert numpy.fabs(_xiToR(xi, a=a)) < 1e-10, (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    r = numpy.inf
    assert numpy.fabs(_RToxi(r, a=a) - 1) < 1e-10, (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    xi = 1.0
    assert numpy.isinf(_xiToR(xi, a=a)), (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    # Also for arrays with zero and inf
    r = numpy.concatenate((numpy.linspace(0.0, 5.3, 21), [numpy.inf]))
    assert numpy.all(numpy.fabs(_xiToR(_RToxi(r, a=a), a=a)[:-1] - r[:-1]) < 1e-10), (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    assert numpy.fabs(_RToxi(r, a=a)[-1] - 1.0) < 1e-10, (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    xi = numpy.linspace(-1, 1, 21)
    assert numpy.all(numpy.fabs(_RToxi(_xiToR(xi, a=a), a=a) - xi) < 1e-10), (
        "_RToxi and _xiToR aren't each other's inverse in  r <-> xi conversion used in SCF potential"
    )
    return None


# Test that attempting to multiply or divide a potential by something other than a number raises an error
def test_mult_divide_error():
    # 3D
    pot = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9)
    with pytest.raises(TypeError) as excinfo:
        pot * [1.0, 2.0]
    with pytest.raises(TypeError) as excinfo:
        [1.0, 2.0] * pot
    with pytest.raises(TypeError) as excinfo:
        pot / [1.0, 2.0]
    # 2D
    pot = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9).toPlanar()
    with pytest.raises(TypeError) as excinfo:
        pot * [1.0, 2.0]
    with pytest.raises(TypeError) as excinfo:
        [1.0, 2.0] * pot
    with pytest.raises(TypeError) as excinfo:
        pot / [1.0, 2.0]
    # 1D
    pot = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9).toVertical(1.1)
    with pytest.raises(TypeError) as excinfo:
        pot * [1.0, 2.0]
    with pytest.raises(TypeError) as excinfo:
        [1.0, 2.0] * pot
    with pytest.raises(TypeError) as excinfo:
        pot / [1.0, 2.0]
    return None


# Test that arithmetically adding potentials returns CompositePotential
def test_add_potentials():
    assert (
        potential.MWPotential2014
        == potential.MWPotential2014[0]
        + potential.MWPotential2014[1]
        + potential.MWPotential2014[2]
    ), (
        "Potential addition of components of MWPotential2014 does not give MWPotential2014"
    )
    # 3D
    pot1 = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9)
    pot2 = potential.MiyamotoNagaiPotential(normalize=0.2, a=0.4, b=0.1)
    pot3 = potential.HernquistPotential(normalize=0.4, a=0.1)
    assert pot1 + pot2 == potential.CompositePotential(pot1, pot2)
    assert pot1 + pot2 + pot3 == potential.CompositePotential(pot1, pot2, pot3)
    assert (pot1 + pot2) + pot3 == potential.CompositePotential(pot1, pot2, pot3)
    assert pot1 + (pot2 + pot3) == potential.CompositePotential(pot1, pot2, pot3)
    # 2D
    pot1 = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9).toPlanar()
    pot2 = potential.MiyamotoNagaiPotential(normalize=0.2, a=0.4, b=0.1).toPlanar()
    pot3 = potential.HernquistPotential(normalize=0.4, a=0.1).toPlanar()
    assert pot1 + pot2 == [pot1, pot2]
    assert pot1 + pot2 + pot3 == [pot1, pot2, pot3]
    assert (pot1 + pot2) + pot3 == [pot1, pot2, pot3]
    assert pot1 + (pot2 + pot3) == [pot1, pot2, pot3]
    # 1D
    pot1 = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9).toVertical(1.1)
    pot2 = potential.MiyamotoNagaiPotential(normalize=0.2, a=0.4, b=0.1).toVertical(1.1)
    pot3 = potential.HernquistPotential(normalize=0.4, a=0.1).toVertical(1.1)
    assert pot1 + pot2 == [pot1, pot2]
    assert pot1 + pot2 + pot3 == [pot1, pot2, pot3]
    assert (pot1 + pot2) + pot3 == [pot1, pot2, pot3]
    assert pot1 + (pot2 + pot3) == [pot1, pot2, pot3]
    return None


# Test that attempting to multiply or divide a potential by something other
# than a number raises a TypeError (test both left and right)
def test_add_potentials_error():
    # 3D
    pot = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9)
    with pytest.raises(TypeError) as excinfo:
        3 + pot
    with pytest.raises(TypeError) as excinfo:
        pot + 3
    # 2D
    pot = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9).toPlanar()
    with pytest.raises(TypeError) as excinfo:
        3 + pot
    with pytest.raises(TypeError) as excinfo:
        pot + 3
    # 1D
    pot = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9).toVertical(1.1)
    with pytest.raises(TypeError) as excinfo:
        3 + pot
    with pytest.raises(TypeError) as excinfo:
        pot + 3
    return None


# Test that adding potentials with incompatible unit systems raises an error
def test_add_potentials_unitserror():
    # 3D
    ro, vo = 8.0, 220.0
    pot = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9, ro=ro, vo=vo)
    potro = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9, ro=ro * 1.1, vo=vo)
    potvo = potential.LogarithmicHaloPotential(normalize=1.0, q=0.9, ro=ro, vo=vo * 1.1)
    potrovo = potential.LogarithmicHaloPotential(
        normalize=1.0, q=0.9, ro=ro * 1.1, vo=vo * 1.1
    )
    with pytest.raises(AssertionError) as excinfo:
        pot + potro
    with pytest.raises(AssertionError) as excinfo:
        pot + potvo
    with pytest.raises(AssertionError) as excinfo:
        pot + potrovo
    with pytest.raises(AssertionError) as excinfo:
        potro + pot
    with pytest.raises(AssertionError) as excinfo:
        potvo + pot
    with pytest.raises(AssertionError) as excinfo:
        potrovo + pot
    # 2D
    pot = potential.LogarithmicHaloPotential(
        normalize=1.0, q=0.9, ro=ro, vo=vo
    ).toPlanar()
    potro = potential.LogarithmicHaloPotential(
        normalize=1.0, q=0.9, ro=ro * 1.1, vo=vo
    ).toPlanar()
    potvo = potential.LogarithmicHaloPotential(
        normalize=1.0, q=0.9, ro=ro, vo=vo * 1.1
    ).toPlanar()
    potrovo = potential.LogarithmicHaloPotential(
        normalize=1.0, q=0.9, ro=ro * 1.1, vo=vo * 1.1
    ).toPlanar()
    with pytest.raises(AssertionError) as excinfo:
        pot + potro
    with pytest.raises(AssertionError) as excinfo:
        pot + potvo
    with pytest.raises(AssertionError) as excinfo:
        pot + potrovo
    with pytest.raises(AssertionError) as excinfo:
        potro + pot
    with pytest.raises(AssertionError) as excinfo:
        potvo + pot
    with pytest.raises(AssertionError) as excinfo:
        potrovo + pot
    # 1D
    pot = potential.LogarithmicHaloPotential(
        normalize=1.0, q=0.9, ro=ro, vo=vo
    ).toVertical(1.1)
    potro = potential.LogarithmicHaloPotential(
        normalize=1.0, q=0.9, ro=ro * 1.1, vo=vo
    ).toVertical(1.1)
    potvo = potential.LogarithmicHaloPotential(
        normalize=1.0, q=0.9, ro=ro, vo=vo * 1.1
    ).toVertical(1.1)
    potrovo = potential.LogarithmicHaloPotential(
        normalize=1.0, q=0.9, ro=ro * 1.1, vo=vo * 1.1
    ).toVertical(1.1)
    with pytest.raises(AssertionError) as excinfo:
        pot + potro
    with pytest.raises(AssertionError) as excinfo:
        pot + potvo
    with pytest.raises(AssertionError) as excinfo:
        pot + potrovo
    with pytest.raises(AssertionError) as excinfo:
        potro + pot
    with pytest.raises(AssertionError) as excinfo:
        potvo + pot
    with pytest.raises(AssertionError) as excinfo:
        potrovo + pot
    return None


def test_CompositePotential_basic():
    # Test basic CompositePotential functionality
    pot1 = potential.MiyamotoNagaiPotential(normalize=0.2)
    pot2 = potential.LogarithmicHaloPotential(normalize=0.8)
    comp = pot1 + pot2
    # Check that it's a CompositePotential
    assert isinstance(comp, potential.CompositePotential)
    # Check length
    assert len(comp) == 2
    # Check iteration
    pots = list(comp)
    assert pots[0] == pot1
    assert pots[1] == pot2
    # Check getitem
    assert comp[0] == pot1
    assert comp[1] == pot2
    return None


def test_CompositePotential_hasC_dxdv3d():
    # CompositePotential must aggregate hasC_dxdv3d from its components like the
    # other hasC flags; previously it did not, so _check_c(comp, dxdv3d=True) was
    # False even when every component had the full 3D C Hessian, silently forcing
    # 3D integrate_dxdv (and lyapunov) of e.g. MWPotential2014 onto the slow
    # Python fallback
    from galpy.potential.Potential import _check_c

    comp = potential.MWPotential2014  # a CompositePotential, all components wired
    assert all(p.hasC_dxdv3d for p in comp), (
        "all MWPotential2014 components should have hasC_dxdv3d"
    )
    assert comp.hasC_dxdv3d, "CompositePotential should aggregate hasC_dxdv3d"
    assert _check_c(comp, dxdv3d=True), (
        "_check_c(CompositePotential, dxdv3d=True) should be True when all "
        "components have the 3D C Hessian"
    )
    # and it must turn False if any component lacks the flag
    weak = potential.MiyamotoNagaiPotential(normalize=1.0)
    weak.hasC_dxdv3d = False
    comp2 = potential.CompositePotential(
        weak, potential.LogarithmicHaloPotential(normalize=1.0)
    )
    assert not comp2.hasC_dxdv3d, (
        "CompositePotential hasC_dxdv3d should be False when a component lacks it"
    )
    return None


def test_CompositePotential_evaluation():
    # Test that CompositePotential evaluates correctly
    import numpy as np

    pot1 = potential.MiyamotoNagaiPotential(normalize=0.2)
    pot2 = potential.LogarithmicHaloPotential(normalize=0.8)
    comp = pot1 + pot2
    pot_list = [pot1, pot2]

    R, z = 1.0, 0.1
    # Test potential evaluation
    assert np.allclose(
        comp(R, z, use_physical=False),
        sum(potential.evaluatePotentials(p, R, z) for p in pot_list),
    )
    # Test forces
    assert np.allclose(
        comp.Rforce(R, z, use_physical=False),
        sum(potential.evaluateRforces(p, R, z) for p in pot_list),
    )
    assert np.allclose(
        comp.zforce(R, z, use_physical=False),
        sum(potential.evaluatezforces(p, R, z) for p in pot_list),
    )
    # Test derivatives
    assert np.allclose(
        comp.R2deriv(R, z, use_physical=False),
        sum(potential.evaluateR2derivs(p, R, z) for p in pot_list),
    )
    assert np.allclose(
        comp.z2deriv(R, z, use_physical=False),
        sum(potential.evaluatez2derivs(p, R, z) for p in pot_list),
    )
    assert np.allclose(
        comp.Rzderiv(R, z, use_physical=False),
        sum(potential.evaluateRzderivs(p, R, z) for p in pot_list),
    )
    # Test density
    assert np.allclose(
        comp.dens(R, z, use_physical=False),
        sum(potential.evaluateDensities(p, R, z) for p in pot_list),
    )
    return None


def test_CompositePotential_addition():
    # Test adding CompositePotentials
    pot1 = potential.MiyamotoNagaiPotential(normalize=0.2)
    pot2 = potential.LogarithmicHaloPotential(normalize=0.8)
    pot3 = potential.HernquistPotential(normalize=0.4)

    # Test adding individual to CompositePotential
    comp12 = pot1 + pot2
    comp123 = comp12 + pot3
    assert len(comp123) == 3
    assert comp123[0] == pot1
    assert comp123[1] == pot2
    assert comp123[2] == pot3

    # Test adding CompositePotential to individual
    comp23 = pot2 + pot3
    comp123_2 = pot1 + comp23
    assert len(comp123_2) == 3
    assert comp123_2[0] == pot1

    # Test adding two CompositePotentials
    comp12 = pot1 + pot2
    comp3 = pot3 + pot3
    comp_all = comp12 + comp3
    assert len(comp_all) == 4

    return None


def test_CompositePotential_nested_list():
    # Test that nested lists are flattened
    pot1 = potential.MiyamotoNagaiPotential(normalize=0.2)
    pot2 = potential.LogarithmicHaloPotential(normalize=0.8)
    pot3 = potential.HernquistPotential(normalize=0.4)

    # Create CompositePotential from nested list
    comp = potential.CompositePotential([[pot1, pot2], pot3])
    assert len(comp) == 3
    assert comp[0] == pot1
    assert comp[1] == pot2
    assert comp[2] == pot3
    return None


def test_CompositePotential_mul_div():
    # Test __mul__, __rmul__, __div__, __truediv__ for CompositePotential
    pot1 = potential.MiyamotoNagaiPotential(normalize=0.2)
    pot2 = potential.LogarithmicHaloPotential(normalize=0.8)
    comp = pot1 + pot2

    orig_val = comp(1.0, 0.1, use_physical=False)

    # Test __mul__
    comp_mul = comp * 2
    assert isinstance(comp_mul, potential.CompositePotential)
    assert numpy.isclose(comp_mul(1.0, 0.1, use_physical=False), 2 * orig_val), (
        "__mul__ failed"
    )

    # Test __rmul__
    comp_rmul = 2 * comp
    assert isinstance(comp_rmul, potential.CompositePotential)
    assert numpy.isclose(comp_rmul(1.0, 0.1, use_physical=False), 2 * orig_val), (
        "__rmul__ failed"
    )

    # Test __truediv__
    comp_div = comp / 2
    assert isinstance(comp_div, potential.CompositePotential)
    assert numpy.isclose(comp_div(1.0, 0.1, use_physical=False), orig_val / 2), (
        "__truediv__ failed"
    )

    # Test that multiplying/dividing by non-number raises TypeError
    with pytest.raises(TypeError):
        comp * "not a number"
    with pytest.raises(TypeError):
        comp / "not a number"

    return None


def test_CompositePotential_all_methods():
    # Test that all Force and Potential methods can be called on MWPotential2014
    # (which is now a CompositePotential) and that results match module-level functions
    from galpy.potential import MWPotential2014

    assert isinstance(MWPotential2014, potential.CompositePotential)

    # Test basic evaluation methods (Potential)
    R, z, phi, t = 1.0, 0.1, 0.5, 0.0

    # __call__ - compare with evaluatePotentials
    val = MWPotential2014(R, z, phi=phi, t=t, use_physical=False)
    func_val = potential.evaluatePotentials(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(val, func_val), (
        f"Potential __call__ mismatch: {val} vs {func_val}"
    )

    # Rforce - compare with evaluateRforces
    rforce = MWPotential2014.Rforce(R, z, phi=phi, t=t, use_physical=False)
    func_rforce = potential.evaluateRforces(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(rforce, func_rforce), (
        f"Rforce mismatch: {rforce} vs {func_rforce}"
    )

    # zforce - compare with evaluatezforces
    zforce = MWPotential2014.zforce(R, z, phi=phi, t=t, use_physical=False)
    func_zforce = potential.evaluatezforces(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(zforce, func_zforce), (
        f"zforce mismatch: {zforce} vs {func_zforce}"
    )

    # rforce (from Force) - compare with evaluaterforces
    rf = MWPotential2014.rforce(R, z, phi=phi, t=t, use_physical=False)
    func_rf = potential.evaluaterforces(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(rf, func_rf), f"rforce mismatch: {rf} vs {func_rf}"

    # phitorque - compare with evaluatephitorques
    phitorque = MWPotential2014.phitorque(R, z, phi=phi, t=t, use_physical=False)
    func_phitorque = potential.evaluatephitorques(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(phitorque, func_phitorque), (
        f"phitorque mismatch: {phitorque} vs {func_phitorque}"
    )

    # dens - compare with evaluateDensities
    dens = MWPotential2014.dens(R, z, phi=phi, t=t, use_physical=False)
    func_dens = potential.evaluateDensities(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(dens, func_dens), f"dens mismatch: {dens} vs {func_dens}"

    # mass (spherical) - compare with mass function
    mass_val = MWPotential2014.mass(R, t=t, use_physical=False)
    func_mass = potential.mass(MWPotential2014, R, t=t)
    assert numpy.isclose(mass_val, func_mass), (
        f"mass mismatch: {mass_val} vs {func_mass}"
    )

    # R2deriv - compare with evaluateR2derivs
    R2deriv = MWPotential2014.R2deriv(R, z, phi=phi, t=t, use_physical=False)
    func_R2deriv = potential.evaluateR2derivs(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(R2deriv, func_R2deriv), (
        f"R2deriv mismatch: {R2deriv} vs {func_R2deriv}"
    )

    # z2deriv - compare with evaluatez2derivs
    z2deriv = MWPotential2014.z2deriv(R, z, phi=phi, t=t, use_physical=False)
    func_z2deriv = potential.evaluatez2derivs(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(z2deriv, func_z2deriv), (
        f"z2deriv mismatch: {z2deriv} vs {func_z2deriv}"
    )

    # Rzderiv - compare with evaluateRzderivs
    Rzderiv = MWPotential2014.Rzderiv(R, z, phi=phi, t=t, use_physical=False)
    func_Rzderiv = potential.evaluateRzderivs(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(Rzderiv, func_Rzderiv), (
        f"Rzderiv mismatch: {Rzderiv} vs {func_Rzderiv}"
    )

    # phi2deriv - compare with evaluatephi2derivs
    phi2deriv = MWPotential2014.phi2deriv(R, z, phi=phi, t=t, use_physical=False)
    func_phi2deriv = potential.evaluatephi2derivs(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(phi2deriv, func_phi2deriv), (
        f"phi2deriv mismatch: {phi2deriv} vs {func_phi2deriv}"
    )

    # Rphideriv - compare with evaluateRphiderivs
    Rphideriv = MWPotential2014.Rphideriv(R, z, phi=phi, t=t, use_physical=False)
    func_Rphideriv = potential.evaluateRphiderivs(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(Rphideriv, func_Rphideriv), (
        f"Rphideriv mismatch: {Rphideriv} vs {func_Rphideriv}"
    )

    # phizderiv - compare with evaluatephizderivs
    phizderiv = MWPotential2014.phizderiv(R, z, phi=phi, t=t, use_physical=False)
    func_phizderiv = potential.evaluatephizderivs(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(phizderiv, func_phizderiv), (
        f"phizderiv mismatch: {phizderiv} vs {func_phizderiv}"
    )

    # r2deriv - compare with evaluater2derivs
    r2deriv = MWPotential2014.r2deriv(R, z, phi=phi, t=t, use_physical=False)
    func_r2deriv = potential.evaluater2derivs(MWPotential2014, R, z, phi=phi, t=t)
    assert numpy.isclose(r2deriv, func_r2deriv), (
        f"r2deriv mismatch: {r2deriv} vs {func_r2deriv}"
    )

    # vcirc - compare with vcirc function
    vcirc = MWPotential2014.vcirc(R, phi=phi, t=t, use_physical=False)
    func_vcirc = potential.vcirc(MWPotential2014, R, phi=phi, t=t)
    assert numpy.isclose(vcirc, func_vcirc), f"vcirc mismatch: {vcirc} vs {func_vcirc}"

    # omegac - compare with omegac function
    omegac = MWPotential2014.omegac(R, t=t, use_physical=False)
    func_omegac = potential.omegac(MWPotential2014, R, t=t)
    assert numpy.isclose(omegac, func_omegac), (
        f"omegac mismatch: {omegac} vs {func_omegac}"
    )

    # epifreq - compare with epifreq function
    epifreq = MWPotential2014.epifreq(R, t=t, use_physical=False)
    func_epifreq = potential.epifreq(MWPotential2014, R, t=t)
    assert numpy.isclose(epifreq, func_epifreq), (
        f"epifreq mismatch: {epifreq} vs {func_epifreq}"
    )

    # verticalfreq - compare with verticalfreq function
    verticalfreq = MWPotential2014.verticalfreq(R, t=t, use_physical=False)
    func_verticalfreq = potential.verticalfreq(MWPotential2014, R, t=t)
    assert numpy.isclose(verticalfreq, func_verticalfreq), (
        f"verticalfreq mismatch: {verticalfreq} vs {func_verticalfreq}"
    )

    # vesc - compare with vesc function
    vesc = MWPotential2014.vesc(R, t=t, use_physical=False)
    func_vesc = potential.vesc(MWPotential2014, R, t=t)
    assert numpy.isclose(vesc, func_vesc), f"vesc mismatch: {vesc} vs {func_vesc}"

    # flattening - compare with flattening function
    flattening = MWPotential2014.flattening(R, z, t=t)
    func_flattening = potential.flattening(MWPotential2014, R, z, t=t)
    assert numpy.isclose(flattening, func_flattening), (
        f"flattening mismatch: {flattening} vs {func_flattening}"
    )

    # Test turn_physical_off and turn_physical_on
    MWPotential2014.turn_physical_off()
    val_off = MWPotential2014(R, z)
    assert val_off is not None, "turn_physical_off failed"

    MWPotential2014.turn_physical_on(ro=8.0, vo=220.0)
    val_on = MWPotential2014(R, z)
    assert val_on is not None, "turn_physical_on failed"

    # Reset to default state (MWPotential2014 has physical units off by default)
    MWPotential2014.turn_physical_off()

    return None


def test_list_of_potentials_raises():
    # Lists of potentials are no longer supported: passing one raises a TypeError
    pot1 = potential.MiyamotoNagaiPotential(normalize=0.2)
    pot2 = potential.LogarithmicHaloPotential(normalize=0.8)
    with pytest.raises(TypeError, match="Lists of potentials"):
        potential.evaluatePotentials([pot1, pot2], 1.0, 0.1)
    return None


def test_CompositePotential_setitem():
    # Test that item assignment works on CompositePotential
    from galpy.potential import (
        CompositePotential,
        LogarithmicHaloPotential,
        MiyamotoNagaiPotential,
        NFWPotential,
    )

    pot1 = MiyamotoNagaiPotential(normalize=0.3)
    pot2 = NFWPotential(normalize=0.4)
    pot3 = LogarithmicHaloPotential(normalize=0.3)
    comp = CompositePotential(pot1, pot2, pot3)

    # Test simple item assignment
    original_amp = comp[1]._amp
    comp[1] *= 1.5
    assert numpy.isclose(comp[1]._amp, original_amp * 1.5), (
        "Item assignment via *= failed"
    )

    # Test that the modification persists
    assert numpy.isclose(comp[1]._amp, original_amp * 1.5), (
        "Modified amplitude did not persist"
    )

    # Test assignment with a different potential
    new_pot = NFWPotential(normalize=0.6)
    comp[1] = new_pot
    assert comp[1] == new_pot, "Direct item assignment failed"

    return None


def test_CompositePotential_planar_conversion():
    # Test that CompositePotential can be converted to planar potential
    from galpy.potential import (
        CompositePotential,
        MiyamotoNagaiPotential,
        NFWPotential,
        planarCompositePotential,
        toPlanarPotential,
    )

    pot1 = MiyamotoNagaiPotential(normalize=0.5)
    pot2 = NFWPotential(normalize=0.5)
    comp = CompositePotential(pot1, pot2)

    # Test conversion to planar potential
    planar_comp = toPlanarPotential(comp)

    # Should return a planarCompositePotential
    assert isinstance(planar_comp, planarCompositePotential), (
        "toPlanarPotential should return a planarCompositePotential"
    )

    # Test that we can evaluate the planar potential
    from galpy.potential import evaluateplanarPotentials

    R = 1.0
    phi = 0.1
    val = evaluateplanarPotentials(planar_comp, R, phi=phi)
    assert numpy.asarray(val).ndim == 0, "Planar potential evaluation failed"

    return None


def test_CompositePotential_slicing():
    # Test that slicing CompositePotential returns appropriate types
    from galpy.potential import CompositePotential, MWPotential2014

    # Test single item access (should return single Potential)
    single = MWPotential2014[0]
    assert not isinstance(single, CompositePotential), (
        "Single item access should return a Potential, not CompositePotential"
    )

    # Test slicing (should return CompositePotential)
    sliced = MWPotential2014[1:]
    assert isinstance(sliced, CompositePotential), (
        "Slicing should return a CompositePotential"
    )
    assert len(sliced) == 2, "Sliced potential should have 2 components"

    # Test that sliced CompositePotential methods work
    R, z, phi, t = 1.0, 0.1, 0.2, 0.0
    val = sliced(R, z, phi=phi, t=t)
    assert numpy.asarray(val).ndim == 0, "Sliced CompositePotential evaluation failed"

    force = sliced.Rforce(R, z, phi=phi, t=t)
    assert numpy.asarray(force).ndim == 0, "Sliced CompositePotential Rforce failed"

    # Test multiple item slice
    middle = MWPotential2014[0:2]
    assert isinstance(middle, CompositePotential), (
        "Multi-item slice should return CompositePotential"
    )
    assert len(middle) == 2, "Multi-item slice should have 2 components"

    # Test that sliced potential can be evaluated correctly
    val_middle = middle(R, z, phi=phi, t=t)
    assert numpy.asarray(val_middle).ndim == 0, "Middle slice evaluation failed"

    return None


def test_CompositePotential_explicit_units():
    # Test that explicit ro/vo initialization works correctly
    from galpy.potential import CompositePotential, LogarithmicHaloPotential

    pot1 = LogarithmicHaloPotential(normalize=0.5)
    pot2 = LogarithmicHaloPotential(normalize=0.5)

    # Create CompositePotential with explicit ro and vo
    comp = CompositePotential(pot1, pot2, ro=8.5, vo=220.0)

    # Check that ro and vo are set correctly
    assert comp._ro == 8.5, "Explicit ro not set correctly"
    assert comp._vo == 220.0, "Explicit vo not set correctly"
    assert comp._roSet, "roSet should be True when ro is explicitly provided"
    assert comp._voSet, "voSet should be True when vo is explicitly provided"

    # Test with only ro set
    comp_ro = CompositePotential(pot1, pot2, ro=9.0)
    assert comp_ro._ro == 9.0, "Explicit ro not set correctly"
    assert comp_ro._roSet, "roSet should be True when ro is explicitly provided"

    # Test with only vo set
    comp_vo = CompositePotential(pot1, pot2, vo=230.0)
    assert comp_vo._vo == 230.0, "Explicit vo not set correctly"
    assert comp_vo._voSet, "voSet should be True when vo is explicitly provided"

    return None


def test_planarCompositePotential_explicit_units():
    # Test that explicit ro/vo initialization works correctly
    from galpy.potential import LogarithmicHaloPotential, planarCompositePotential

    pot1 = LogarithmicHaloPotential(normalize=0.5).toPlanar()
    pot2 = LogarithmicHaloPotential(normalize=0.5).toPlanar()

    # Create CompositePotential with explicit ro and vo
    comp = planarCompositePotential(pot1, pot2, ro=8.5, vo=220.0)
    # Check that ro and vo are set correctly
    assert comp._ro == 8.5, "Explicit ro not set correctly"
    assert comp._vo == 220.0, "Explicit vo not set correctly"
    assert comp._roSet, "roSet should be True when ro is explicitly provided"
    assert comp._voSet, "voSet should be True when vo is explicitly provided"

    # Test with only ro set
    comp_ro = planarCompositePotential(pot1, pot2, ro=9.0)
    assert comp_ro._ro == 9.0, "Explicit ro not set correctly"
    assert comp_ro._roSet, "roSet should be True when ro is explicitly provided"

    # Test with only vo set
    comp_vo = planarCompositePotential(pot1, pot2, vo=230.0)
    assert comp_vo._vo == 230.0, "Explicit vo not set correctly"
    assert comp_vo._voSet, "voSet should be True when vo is explicitly provided"

    return None


def test_CompositePotential_turn_physical():
    # Test that turn_physical_on/off propagates to component potentials
    # This is the behavior described in issue
    # https://github.com/jobovy/galpy/issues/854
    from galpy.potential import HernquistPotential, NFWPotential
    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    # Initialize with physical units ON so turn_physical_off has something to do
    combo_pot = NFWPotential(ro=ro, vo=vo) + HernquistPotential(ro=ro, vo=vo)

    # Components should start with physical on
    assert combo_pot[0]._roSet, "Component should have roSet=True initially"
    # Use Rforce: depends on both ro and vo (scales as force_in_kmsMyr(vo,ro))
    force_on = combo_pot[0].Rforce(1.0, 0.0)

    # Turn physical off - should propagate to components
    combo_pot.turn_physical_off()
    assert not combo_pot._roSet, "CompositePotential should have roSet=False"
    assert not combo_pot[0]._roSet, (
        "Component should have roSet=False after turn_physical_off"
    )
    assert not combo_pot[1]._roSet, (
        "Component should have roSet=False after turn_physical_off"
    )
    force_off = combo_pot[0].Rforce(1.0, 0.0)

    # Force output scales by force_in_kmsMyr(vo, ro) which depends on both ro and vo
    assert (
        numpy.fabs(force_on / force_off / conversion.force_in_kmsMyr(vo, ro) - 1.0)
        < 1e-10
    ), "Component Rforce should scale correctly after turn_physical_off"

    # Turn physical on - should propagate to components
    combo_pot.turn_physical_on(ro=ro, vo=vo)
    assert combo_pot._roSet, "CompositePotential should have roSet=True"
    assert combo_pot[0]._roSet, (
        "Component should have roSet=True after turn_physical_on"
    )
    assert combo_pot[1]._roSet, (
        "Component should have roSet=True after turn_physical_on"
    )
    force_on_again = combo_pot[0].Rforce(1.0, 0.0)

    # Should be back to physical units
    assert (
        numpy.fabs(
            force_on_again / force_off / conversion.force_in_kmsMyr(vo, ro) - 1.0
        )
        < 1e-10
    ), "Component Rforce should be in physical units after turn_physical_on"

    return None


def test_planarCompositePotential_turn_physical():
    # Test that turn_physical_on/off propagates to component potentials
    # This is the behavior described in issue
    # https://github.com/jobovy/galpy/issues/854
    from galpy.potential import HernquistPotential, NFWPotential
    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    # Initialize with physical units ON so turn_physical_off has something to do
    planar_combo = (
        NFWPotential(ro=ro, vo=vo).toPlanar()
        + HernquistPotential(ro=ro, vo=vo).toPlanar()
    )

    # Components should start with physical on
    assert planar_combo[0]._roSet, "Component should have roSet=True initially"
    # Use Rforce: depends on both ro and vo (scales as force_in_kmsMyr(vo,ro))
    force_on = planar_combo[0].Rforce(1.0, 0.0)

    # Turn physical off - should propagate to components
    planar_combo.turn_physical_off()
    assert not planar_combo._roSet, "planarCompositePotential should have roSet=False"
    assert not planar_combo[0]._roSet, (
        "Component should have roSet=False after turn_physical_off"
    )
    assert not planar_combo[1]._roSet, (
        "Component should have roSet=False after turn_physical_off"
    )
    force_off = planar_combo[0].Rforce(1.0, 0.0)

    # Force output scales by force_in_kmsMyr(vo, ro) which depends on both ro and vo
    assert (
        numpy.fabs(force_on / force_off / conversion.force_in_kmsMyr(vo, ro) - 1.0)
        < 1e-10
    ), "Component Rforce should scale correctly after turn_physical_off"

    # Turn physical on - should propagate to components
    planar_combo.turn_physical_on(ro=ro, vo=vo)
    assert planar_combo._roSet, "planarCompositePotential should have roSet=True"
    assert planar_combo[0]._roSet, (
        "Component should have roSet=True after turn_physical_on"
    )
    assert planar_combo[1]._roSet, (
        "Component should have roSet=True after turn_physical_on"
    )
    force_on_again = planar_combo[0].Rforce(1.0, 0.0)

    # Should be back to physical units
    assert (
        numpy.fabs(
            force_on_again / force_off / conversion.force_in_kmsMyr(vo, ro) - 1.0
        )
        < 1e-10
    ), "Component Rforce should be in physical units after turn_physical_on"

    return None


def test_linearCompositePotential_turn_physical():
    # Test that turn_physical_on/off propagates to component potentials
    # This is the behavior described in issue
    # https://github.com/jobovy/galpy/issues/854
    from galpy.potential import HernquistPotential, NFWPotential
    from galpy.util import conversion

    ro, vo = 8.0, 220.0
    # Initialize with physical units ON so turn_physical_off has something to do
    lin_combo = NFWPotential(ro=ro, vo=vo).toVertical(1.0) + HernquistPotential(
        ro=ro, vo=vo
    ).toVertical(1.0)

    # Components should start with physical on
    assert lin_combo[0]._roSet, "Component should have roSet=True initially"
    # Use force: depends on both ro and vo (scales as force_in_kmsMyr(vo,ro))
    force_on = lin_combo[0].force(1.0)

    # Turn physical off - should propagate to components
    lin_combo.turn_physical_off()
    assert not lin_combo._roSet, "linearCompositePotential should have roSet=False"
    assert not lin_combo[0]._roSet, (
        "Component should have roSet=False after turn_physical_off"
    )
    assert not lin_combo[1]._roSet, (
        "Component should have roSet=False after turn_physical_off"
    )
    force_off = lin_combo[0].force(1.0)

    # Force output scales by force_in_kmsMyr(vo, ro) which depends on both ro and vo
    assert (
        numpy.fabs(force_on / force_off / conversion.force_in_kmsMyr(vo, ro) - 1.0)
        < 1e-10
    ), "Component force should scale correctly after turn_physical_off"

    # Turn physical on - should propagate to components
    lin_combo.turn_physical_on(ro=ro, vo=vo)
    assert lin_combo._roSet, "linearCompositePotential should have roSet=True"
    assert lin_combo[0]._roSet, (
        "Component should have roSet=True after turn_physical_on"
    )
    assert lin_combo[1]._roSet, (
        "Component should have roSet=True after turn_physical_on"
    )
    force_on_again = lin_combo[0].force(1.0)

    # Should be back to physical units
    assert (
        numpy.fabs(
            force_on_again / force_off / conversion.force_in_kmsMyr(vo, ro) - 1.0
        )
        < 1e-10
    ), "Component force should be in physical units after turn_physical_on"

    return None


def test_CompositePotential_setitem_error():
    # Test that __setitem__ raises TypeError for non-Potential values
    from galpy.potential import CompositePotential, LogarithmicHaloPotential

    pot1 = LogarithmicHaloPotential(normalize=0.5)
    pot2 = LogarithmicHaloPotential(normalize=0.5)
    comp = CompositePotential(pot1, pot2)

    # Try to set with a non-Potential value
    try:
        comp[0] = "not a potential"
        assert False, "Should have raised TypeError"
    except TypeError as e:
        assert "Can only assign Force" in str(e)

    # Try with a number
    try:
        comp[1] = 42
        assert False, "Should have raised TypeError"
    except TypeError as e:
        assert "Can only assign Force" in str(e)

    return None


def test_CompositePotential_add_error():
    # Test that __add__ raises TypeError for incompatible types
    from galpy.potential import CompositePotential, LogarithmicHaloPotential

    pot1 = LogarithmicHaloPotential(normalize=0.5)
    pot2 = LogarithmicHaloPotential(normalize=0.5)
    comp = CompositePotential(pot1, pot2)

    # Try to add a string
    try:
        result = comp + "not a potential"
        assert False, "Should have raised TypeError"
    except TypeError as e:
        assert "Can only add Potential" in str(e)

    # Try to add a number
    try:
        result = comp + 42
        assert False, "Should have raised TypeError"
    except TypeError as e:
        assert "Can only add Potential" in str(e)

    return None


def test_CompositePotential_repr():
    # Test __repr__ method
    from galpy.potential import (
        CompositePotential,
        LogarithmicHaloPotential,
        MiyamotoNagaiPotential,
    )

    # Test with single potential
    pot1 = LogarithmicHaloPotential(normalize=1.0)
    comp_single = CompositePotential(pot1)
    repr_single = repr(comp_single)
    assert "CompositePotential" in repr_single, (
        "repr should contain 'CompositePotential'"
    )
    assert "single potential" in repr_single, "repr should indicate single potential"
    assert "LogarithmicHaloPotential" in repr_single, (
        "repr should contain potential class name"
    )

    # Test with multiple potentials
    pot2 = MiyamotoNagaiPotential(normalize=0.5)
    comp_multi = CompositePotential(pot1, pot2)
    repr_multi = repr(comp_multi)
    assert "CompositePotential" in repr_multi, (
        "repr should contain 'CompositePotential'"
    )
    assert "2 potentials" in repr_multi, "repr should indicate 2 potentials"

    return None


def test_CompositePotential_dimension_checking():
    # Test that CompositePotential checks dimensions of constituent potentials
    from galpy.potential import (
        CompositePotential,
        LogarithmicHaloPotential,
        linearCompositePotential,
        planarCompositePotential,
    )

    # Test CompositePotential requires 3D potentials
    pot3d_1 = LogarithmicHaloPotential(normalize=0.5)
    pot3d_2 = LogarithmicHaloPotential(normalize=0.5, q=0.9)
    pot2d = pot3d_1.toPlanar()
    pot1d = pot3d_1.toVertical(1.1)

    # 3D potentials should work
    comp3d = CompositePotential(pot3d_1, pot3d_2)
    assert comp3d.dim == 3, "CompositePotential should have dim=3"

    # 2D potential should raise ValueError
    with pytest.raises(ValueError) as excinfo:
        CompositePotential(pot3d_1, pot2d)
    assert "must be 3D" in str(excinfo.value)
    assert "dimensionality 2" in str(excinfo.value)

    # 1D potential should raise ValueError
    with pytest.raises(ValueError) as excinfo:
        CompositePotential(pot3d_1, pot1d)
    assert "must be 3D" in str(excinfo.value)
    assert "dimensionality 1" in str(excinfo.value)

    # Test planarCompositePotential requires 2D potentials
    pot2d_1 = LogarithmicHaloPotential(normalize=0.5).toPlanar()
    pot2d_2 = LogarithmicHaloPotential(normalize=0.5, q=0.9).toPlanar()

    # 2D potentials should work
    comp2d = planarCompositePotential(pot2d_1, pot2d_2)
    assert comp2d.dim == 2, "planarCompositePotential should have dim=2"

    # 3D potential should raise ValueError
    with pytest.raises(ValueError) as excinfo:
        planarCompositePotential(pot2d_1, pot3d_1)
    assert "must be 2D" in str(excinfo.value)
    assert "dimensionality 3" in str(excinfo.value)

    # 1D potential should raise ValueError
    with pytest.raises(ValueError) as excinfo:
        planarCompositePotential(pot2d_1, pot1d)
    assert "must be 2D" in str(excinfo.value)
    assert "dimensionality 1" in str(excinfo.value)

    # Test linearCompositePotential requires 1D potentials
    pot1d_1 = LogarithmicHaloPotential(normalize=0.5).toVertical(1.1)
    pot1d_2 = LogarithmicHaloPotential(normalize=0.5, q=0.9).toVertical(1.1)

    # 1D potentials should work
    comp1d = linearCompositePotential(pot1d_1, pot1d_2)
    assert comp1d.dim == 1, "linearCompositePotential should have dim=1"

    # 3D potential should raise ValueError
    with pytest.raises(ValueError) as excinfo:
        linearCompositePotential(pot1d_1, pot3d_1)
    assert "must be 1D" in str(excinfo.value)
    assert "dimensionality 3" in str(excinfo.value)

    # 2D potential should raise ValueError
    with pytest.raises(ValueError) as excinfo:
        linearCompositePotential(pot1d_1, pot2d_1)
    assert "must be 1D" in str(excinfo.value)
    assert "dimensionality 2" in str(excinfo.value)

    return None


def test_CompositePotential_automatic_conversion():
    # Test automatic conversion when adding 3D and 2D potentials
    from galpy.potential import (
        CompositePotential,
        LogarithmicHaloPotential,
        MiyamotoNagaiPotential,
        MWPotential2014,
        planarCompositePotential,
    )

    # Test adding 3D to planarCompositePotential converts 3D to planar
    pot2d_1 = LogarithmicHaloPotential(normalize=0.5).toPlanar()
    pot2d_2 = MiyamotoNagaiPotential(normalize=0.3, a=0.4, b=0.1).toPlanar()
    comp2d = planarCompositePotential(pot2d_1, pot2d_2)

    pot3d = LogarithmicHaloPotential(normalize=0.2, q=0.8)
    result = comp2d + pot3d

    # Should return planarCompositePotential with 3 potentials
    assert isinstance(result, planarCompositePotential)
    assert len(result._potlist) == 3
    # All should be 2D
    for pot in result._potlist:
        assert pot.dim == 2, f"All potentials should be 2D, got {pot.dim}"

    # Test adding 2D to CompositePotential converts 3D to planar
    pot3d_1 = LogarithmicHaloPotential(normalize=0.5)
    pot3d_2 = MiyamotoNagaiPotential(normalize=0.3, a=0.4, b=0.1)
    comp3d = CompositePotential(pot3d_1, pot3d_2)

    pot2d = LogarithmicHaloPotential(normalize=0.2, q=0.8).toPlanar()
    result = comp3d + pot2d

    # Should return planarCompositePotential with 3 potentials
    assert isinstance(result, planarCompositePotential)
    assert len(result._potlist) == 3
    # All should be 2D
    for pot in result._potlist:
        assert pot.dim == 2, f"All potentials should be 2D, got {pot.dim}"

    pot2d_1 = LogarithmicHaloPotential(normalize=0.5).toPlanar()
    result = pot2d_1 + MWPotential2014
    # Should return planarCompositePotential with 4 potentials
    assert isinstance(result, planarCompositePotential)
    assert len(result._potlist) == 4
    # All should be 2D
    for pot in result._potlist:
        assert pot.dim == 2, f"All potentials should be 2D, got {pot.dim}"

    return None


def test_SpiralArmsPotential_multidim_array_error():
    # Test that SpiralArmsPotential raises ValueError for multi-dimensional arrays
    import numpy

    from galpy.potential import SpiralArmsPotential

    # Create a SpiralArmsPotential
    sp = SpiralArmsPotential()

    # Test with 2D array for R
    R_2d = numpy.array([[1.0, 1.1], [1.2, 1.3]])
    z = 0.1
    phi = 0.0
    t = 0.0

    # Test _evaluate
    try:
        sp._evaluate(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _Rforce
    try:
        sp._Rforce(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _zforce
    try:
        sp._zforce(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _phitorque
    try:
        sp._phitorque(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _R2deriv
    try:
        sp._R2deriv(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _z2deriv
    try:
        sp._z2deriv(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _phi2deriv
    try:
        sp._phi2deriv(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _Rzderiv
    try:
        sp._Rzderiv(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _Rphideriv
    try:
        sp._Rphideriv(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _phizderiv
    try:
        sp._phizderiv(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _dens
    try:
        sp._dens(R_2d, z, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D R array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test with 2D array for z
    R = 1.0
    z_2d = numpy.array([[0.1, 0.2], [0.3, 0.4]])

    try:
        sp._evaluate(R, z_2d, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D z array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _Rphideriv with 2D z
    try:
        sp._Rphideriv(R, z_2d, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D z array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _phizderiv with 2D z
    try:
        sp._phizderiv(R, z_2d, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D z array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    # Test _dens with 2D z
    try:
        sp._dens(R, z_2d, phi=phi, t=t)
        assert False, "Should have raised ValueError for 2D z array"
    except ValueError as e:
        assert "more than one dimension" in str(e)

    return None


def test_planarCompositePotential_basic():
    """Test basic planarCompositePotential functionality."""
    from galpy.potential import (
        LogarithmicHaloPotential,
        MiyamotoNagaiPotential,
        planarCompositePotential,
        toPlanarPotential,
    )

    # Create 3D potentials and convert to planar
    pot1 = MiyamotoNagaiPotential(normalize=0.6)
    pot2 = LogarithmicHaloPotential(normalize=0.4)

    # Convert to planar potentials
    planar1 = toPlanarPotential(pot1)
    planar2 = toPlanarPotential(pot2)

    # Create a planarCompositePotential
    planar_comp = planarCompositePotential(planar1, planar2)

    # Check that the composite has the correct number of potentials
    assert len(planar_comp) == 2, "planarCompositePotential should have 2 potentials"

    # Check that the composite is a planarCompositePotential
    assert isinstance(planar_comp, planarCompositePotential), (
        "Result should be a planarCompositePotential"
    )

    # Test evaluation
    R, phi = 1.0, 0.5
    val = planar_comp(R, phi=phi)
    expected = planar1(R, phi=phi) + planar2(R, phi=phi)
    assert numpy.fabs(val - expected) < 1e-10, (
        "planarCompositePotential evaluation is incorrect"
    )

    # Test Rforce
    rforce_val = planar_comp.Rforce(R, phi=phi)
    expected_rforce = planar1.Rforce(R, phi=phi) + planar2.Rforce(R, phi=phi)
    assert numpy.fabs(rforce_val - expected_rforce) < 1e-10, (
        "planarCompositePotential Rforce is incorrect"
    )

    return None


def test_planarCompositePotential_from_addition():
    """Test that adding planar potentials returns planarCompositePotential."""
    from galpy.potential import (
        LogarithmicHaloPotential,
        MiyamotoNagaiPotential,
        planarCompositePotential,
        toPlanarPotential,
    )

    # Create planar potentials
    pot1 = MiyamotoNagaiPotential(normalize=0.6)
    pot2 = LogarithmicHaloPotential(normalize=0.4)
    pot3 = LogarithmicHaloPotential(normalize=0.2)
    planar1 = toPlanarPotential(pot1)
    planar2 = toPlanarPotential(pot2)
    planar3 = toPlanarPotential(pot3)

    # Add them together
    combined = planar1 + planar2

    # Check that the result is a planarCompositePotential
    assert isinstance(combined, planarCompositePotential), (
        "Adding planar potentials should return planarCompositePotential"
    )

    # Check evaluation matches individual potentials
    R = 1.0
    val = combined(R)
    expected = planar1(R) + planar2(R)
    assert numpy.fabs(val - expected) < 1e-10, (
        "planarCompositePotential from addition evaluates incorrectly"
    )

    # Some further testing copied from CompositePotential
    # Test adding individual to planarCompositePotential
    comp12 = planar1 + planar2
    comp123 = comp12 + planar3
    assert len(comp123) == 3
    assert comp123[0] == planar1
    assert comp123[1] == planar2
    assert comp123[2] == planar3

    # Test adding planarCompositePotential to individual
    comp23 = planar2 + planar3
    comp123_2 = planar1 + comp23
    assert len(comp123_2) == 3
    assert comp123_2[0] == planar1

    # Test adding two planarCompositePotentials
    comp12 = planar1 + planar2
    comp3 = planar3 + planar3
    comp_all = comp12 + comp3
    assert len(comp_all) == 4
    return None


def test_planarCompositePotential_add_error():
    # Test that __add__ raises TypeError for incompatible types
    from galpy.potential import LogarithmicHaloPotential, planarCompositePotential

    pot1 = LogarithmicHaloPotential(normalize=0.5).toPlanar()
    pot2 = LogarithmicHaloPotential(normalize=0.5).toPlanar()
    comp = planarCompositePotential(pot1, pot2)

    # Try to add a string
    try:
        result = comp + "not a potential"
        assert False, "Should have raised TypeError"
    except TypeError as e:
        assert "Can only add planarPotential" in str(e)

    # Try to add a number
    try:
        result = comp + 42
        assert False, "Should have raised TypeError"
    except TypeError as e:
        assert "Can only add planarPotential" in str(e)

    return None


def test_planarCompositePotential_from_toPlanarPotential():
    """Test that toPlanarPotential returns planarCompositePotential for multiple potentials."""
    from galpy.potential import (
        LogarithmicHaloPotential,
        MiyamotoNagaiPotential,
        MWPotential2014,
        planarCompositePotential,
        toPlanarPotential,
    )

    # Test with combination of potentials
    pot1 = MiyamotoNagaiPotential(normalize=0.6)
    pot2 = LogarithmicHaloPotential(normalize=0.4)
    planar = toPlanarPotential(pot1 + pot2)

    # Should be a planarCompositePotential
    assert isinstance(planar, planarCompositePotential), (
        "toPlanarPotential with list should return planarCompositePotential"
    )
    assert len(planar) == 2, "Should have 2 potentials"

    # Test with MWPotential2014 (a CompositePotential)
    planar_mw = toPlanarPotential(MWPotential2014)
    assert isinstance(planar_mw, planarCompositePotential), (
        "toPlanarPotential with MWPotential2014 should return planarCompositePotential"
    )
    assert len(planar_mw) == 3, "MWPotential2014 should have 3 components"

    return None


def test_planarCompositePotential_slicing():
    """Test that slicing planarCompositePotential returns correct types."""
    from galpy.potential import (
        LogarithmicHaloPotential,
        MiyamotoNagaiPotential,
        PowerSphericalPotentialwCutoff,
        planarCompositePotential,
        toPlanarPotential,
    )

    # Create planar composite with 3 potentials
    pot1 = MiyamotoNagaiPotential(normalize=0.3)
    pot2 = LogarithmicHaloPotential(normalize=0.4)
    pot3 = PowerSphericalPotentialwCutoff(normalize=0.3)
    planar = toPlanarPotential(pot1 + pot2 + pot3)

    # Single item access should return individual potential
    single = planar[0]
    assert not isinstance(single, planarCompositePotential), (
        "Single item access should not return planarCompositePotential"
    )

    # Slice should return planarCompositePotential
    sliced = planar[1:]
    assert isinstance(sliced, planarCompositePotential), (
        "Slice should return planarCompositePotential"
    )
    assert len(sliced) == 2, "Sliced composite should have 2 potentials"

    return None


def test_planarCompositePotential_vcirc_omegac():
    """Test that vcirc and omegac work for planar composite potentials."""
    from galpy.potential import MWPotential2014

    # Test with MWPotential2014 converted to planar
    planar_mw = MWPotential2014.toPlanar()

    # Test that vcirc and omegac methods exist and work
    R = 1.0
    vcirc_val = planar_mw.vcirc(R)
    omegac_val = planar_mw.omegac(R)

    # Check that the values are reasonable (non-zero, positive)
    assert vcirc_val > 0, "vcirc should be positive"
    assert omegac_val > 0, "omegac should be positive"

    # Check that vcirc = R * omegac (basic relationship)
    assert numpy.fabs(vcirc_val - R * omegac_val) < 1e-10, (
        "vcirc should equal R * omegac"
    )

    # Test at different radii
    R2 = 2.0
    vcirc_val2 = planar_mw.vcirc(R2)
    omegac_val2 = planar_mw.omegac(R2)
    assert vcirc_val2 > 0, "vcirc should be positive at R=2"
    assert omegac_val2 > 0, "omegac should be positive at R=2"
    assert numpy.fabs(vcirc_val2 - R2 * omegac_val2) < 1e-10, (
        "vcirc should equal R * omegac at R=2"
    )

    return None


def test_planar_list_of_potentials_raises():
    """Test that passing a list of planar potentials raises a TypeError."""
    from galpy.potential import (
        MiyamotoNagaiPotential,
        evaluateplanarphitorques,
        evaluateplanarPotentials,
        evaluateplanarR2derivs,
        evaluateplanarRforces,
        toPlanarPotential,
    )

    pot1 = toPlanarPotential(MiyamotoNagaiPotential(normalize=0.5))
    pot2 = toPlanarPotential(MiyamotoNagaiPotential(normalize=0.5))
    pot_list = [pot1, pot2]
    for func in [
        evaluateplanarPotentials,
        evaluateplanarRforces,
        evaluateplanarphitorques,
        evaluateplanarR2derivs,
    ]:
        with pytest.raises(TypeError, match="Lists of potentials"):
            func(pot_list, 1.0)
    return None


def test_planar_functions_reject_3d_potentials():
    """Test that planar evaluation functions reject 3D potentials with PotentialError."""
    from galpy.potential import (
        MiyamotoNagaiPotential,
        PotentialError,
        evaluateplanarphitorques,
        evaluateplanarR2derivs,
    )

    # Create a 3D potential (not a planar potential)
    pot_3d = MiyamotoNagaiPotential(normalize=1.0)

    # evaluateplanarphitorques should raise PotentialError for 3D potentials
    with pytest.raises(PotentialError) as excinfo:
        evaluateplanarphitorques(pot_3d, 1.0)
    assert "planarForce" in str(excinfo.value) or "planarPotential" in str(
        excinfo.value
    ), "Error message should mention planarForce or planarPotential"

    # evaluateplanarR2derivs should raise PotentialError for 3D potentials
    with pytest.raises(PotentialError) as excinfo:
        evaluateplanarR2derivs(pot_3d, 1.0)
    assert "planarPotential" in str(excinfo.value), (
        "Error message should mention planarPotential"
    )

    return None


# Tests for linearCompositePotential
def test_linearCompositePotential_basic():
    """Test basic linearCompositePotential functionality."""
    from galpy.potential import (
        IsothermalDiskPotential,
        KGPotential,
        linearCompositePotential,
    )

    # Create linear potentials
    kg = KGPotential()
    iso = IsothermalDiskPotential()

    # Create a linearCompositePotential
    linear_comp = linearCompositePotential(kg, iso)

    # Check that the composite has the correct number of potentials
    assert len(linear_comp) == 2, "linearCompositePotential should have 2 potentials"

    # Check that the composite is a linearCompositePotential
    assert isinstance(linear_comp, linearCompositePotential), (
        "Result should be a linearCompositePotential"
    )

    # Test evaluation
    x = 0.1
    val = linear_comp(x)
    expected = kg(x) + iso(x)
    assert numpy.fabs(val - expected) < 1e-10, (
        "linearCompositePotential evaluation is incorrect"
    )

    # Test force
    force_val = linear_comp.force(x)
    expected_force = kg.force(x) + iso.force(x)
    assert numpy.fabs(force_val - expected_force) < 1e-10, (
        "linearCompositePotential force is incorrect"
    )

    return None


def test_linearCompositePotential_from_addition():
    """Test that adding linear potentials returns linearCompositePotential."""
    from galpy.potential import (
        IsothermalDiskPotential,
        KGPotential,
        linearCompositePotential,
    )

    # Create linear potentials
    kg = KGPotential()
    iso = IsothermalDiskPotential()

    # Add them together
    combined = kg + iso

    # Check that the result is a linearCompositePotential
    assert isinstance(combined, linearCompositePotential), (
        "Adding linear potentials should return linearCompositePotential"
    )

    # Check evaluation matches individual potentials
    x = 0.1
    val = combined(x)
    expected = kg(x) + iso(x)
    assert numpy.fabs(val - expected) < 1e-10, (
        "linearCompositePotential from addition evaluates incorrectly"
    )

    return None


def test_linearCompositePotential_from_toVerticalPotential():
    """Test that toVerticalPotential returns linearCompositePotential for multiple potentials."""
    from galpy.potential import (
        LogarithmicHaloPotential,
        MiyamotoNagaiPotential,
        MWPotential2014,
        linearCompositePotential,
        toVerticalPotential,
    )

    # Test with combination of potentials
    pot1 = MiyamotoNagaiPotential(normalize=0.6)
    pot2 = LogarithmicHaloPotential(normalize=0.4)
    linear = toVerticalPotential(pot1 + pot2, 1.0)

    # Should be a linearCompositePotential
    assert isinstance(linear, linearCompositePotential), (
        "toVerticalPotential with list should return linearCompositePotential"
    )
    assert len(linear) == 2, "Should have 2 potentials"

    # Test with MWPotential2014 (a CompositePotential)
    linear_mw = toVerticalPotential(MWPotential2014, 1.0)
    assert isinstance(linear_mw, linearCompositePotential), (
        "toVerticalPotential with MWPotential2014 should return linearCompositePotential"
    )
    assert len(linear_mw) == 3, "MWPotential2014 should have 3 components"

    return None


def test_linearCompositePotential_slicing():
    """Test that slicing linearCompositePotential returns correct types."""
    from galpy.potential import (
        IsothermalDiskPotential,
        KGPotential,
        linearCompositePotential,
        linearPotential,
    )

    # Create linear composite with 3 potentials
    kg = KGPotential()
    iso1 = IsothermalDiskPotential()
    iso2 = IsothermalDiskPotential()
    linear = linearCompositePotential(kg, iso1, iso2)

    # Single index should return linearPotential
    single = linear[0]
    assert isinstance(single, linearPotential), (
        "Single index should return linearPotential"
    )

    # Slice should return linearCompositePotential
    sliced = linear[1:]
    assert isinstance(sliced, linearCompositePotential), (
        "Slice should return linearCompositePotential"
    )
    assert len(sliced) == 2, "Sliced composite should have 2 potentials"

    return None


def test_linear_list_of_potentials_raises():
    """Test that passing a list of linear potentials raises a TypeError."""
    from galpy.potential import (
        IsothermalDiskPotential,
        KGPotential,
        evaluatelinearForces,
        evaluatelinearPotentials,
    )

    pot_list = [KGPotential(), IsothermalDiskPotential()]
    for func in [evaluatelinearPotentials, evaluatelinearForces]:
        with pytest.raises(TypeError, match="Lists of potentials"):
            func(pot_list, 0.1)
    return None


def test_linearCompositePotential_mul_div():
    """Test __mul__, __rmul__, __div__, __truediv__ for linearCompositePotential."""
    from galpy.potential import (
        IsothermalDiskPotential,
        KGPotential,
        linearCompositePotential,
    )

    kg = KGPotential()
    iso = IsothermalDiskPotential()
    comp = kg + iso

    orig_val = comp(0.1, use_physical=False)

    # Test __mul__
    comp_mul = comp * 2
    assert isinstance(comp_mul, linearCompositePotential), (
        "Result should be linearCompositePotential"
    )
    assert numpy.isclose(comp_mul(0.1, use_physical=False), 2 * orig_val), (
        "__mul__ failed"
    )

    # Test __rmul__
    comp_rmul = 2 * comp
    assert isinstance(comp_rmul, linearCompositePotential), (
        "Result should be linearCompositePotential"
    )
    assert numpy.isclose(comp_rmul(0.1, use_physical=False), 2 * orig_val), (
        "__rmul__ failed"
    )

    # Test __truediv__
    comp_div = comp / 2
    assert isinstance(comp_div, linearCompositePotential), (
        "Result should be linearCompositePotential"
    )
    assert numpy.isclose(comp_div(0.1, use_physical=False), orig_val / 2), (
        "__truediv__ failed"
    )

    # Test that multiplying/dividing by non-number raises TypeError
    with pytest.raises(TypeError):
        comp * "not a number"
    with pytest.raises(TypeError):
        comp / "not a number"

    return None


def test_linearCompositePotential_add_error():
    """Test that __add__ raises TypeError for incompatible types."""
    from galpy.potential import (
        IsothermalDiskPotential,
        KGPotential,
        linearCompositePotential,
    )

    kg = KGPotential()
    iso = IsothermalDiskPotential()
    comp = linearCompositePotential(kg, iso)

    # Try to add a string
    with pytest.raises(TypeError) as excinfo:
        comp + "not a potential"
    assert "Can only add linearPotential or linearCompositePotential" in str(
        excinfo.value
    )

    # Try to add a number
    with pytest.raises(TypeError) as excinfo:
        comp + 42
    assert "Can only add linearPotential or linearCompositePotential" in str(
        excinfo.value
    )

    return None


def test_linearCompositePotential_add_composite():
    """Test adding linearCompositePotential to linearCompositePotential."""
    from galpy.potential import (
        IsothermalDiskPotential,
        KGPotential,
        linearCompositePotential,
    )

    kg = KGPotential()
    iso1 = IsothermalDiskPotential()
    iso2 = IsothermalDiskPotential()

    # Create two linearCompositePotentials
    comp1 = linearCompositePotential(kg, iso1)
    comp2 = linearCompositePotential(iso2)

    # Add them together
    comp_combined = comp1 + comp2

    # Check that result is a linearCompositePotential
    assert isinstance(comp_combined, linearCompositePotential), (
        "Adding linearCompositePotentials should return linearCompositePotential"
    )

    # Check that it has the correct number of potentials
    assert len(comp_combined) == 3, "Combined composite should have 3 potentials"

    # Check that evaluation is correct
    x = 0.1
    expected = kg(x) + iso1(x) + iso2(x)
    actual = comp_combined(x)
    assert numpy.fabs(expected - actual) < 1e-10, (
        "Combined composite evaluation is incorrect"
    )

    return None


def test_evaluatelinearPotentials_error():
    """Test that evaluatelinearPotentials raises PotentialError for invalid input."""
    from galpy.potential import (
        MiyamotoNagaiPotential,
        PotentialError,
        evaluatelinearPotentials,
    )

    # Try to evaluate a 3D potential (not a linearPotential)
    pot_3d = MiyamotoNagaiPotential(normalize=1.0)

    with pytest.raises(PotentialError) as excinfo:
        evaluatelinearPotentials(pot_3d, 0.1)
    assert "linearPotential" in str(excinfo.value), (
        "Error message should mention linearPotential"
    )

    return None


def test_evaluatelinearForces_error():
    """Test that evaluatelinearForces raises PotentialError for invalid input."""
    from galpy.potential import (
        MiyamotoNagaiPotential,
        PotentialError,
        evaluatelinearForces,
    )

    # Try to evaluate forces with a 3D potential (not a linearPotential)
    pot_3d = MiyamotoNagaiPotential(normalize=1.0)

    with pytest.raises(PotentialError) as excinfo:
        evaluatelinearForces(pot_3d, 0.1)
    assert "linearPotential" in str(excinfo.value), (
        "Error message should mention linearPotential"
    )

    return None


# Test unit handling of interpolated Spherical potentials
def test_interSphericalPotential_unithandling():
    pot = potential.HernquistPotential(amp=1.0, a=2.0, ro=8.3, vo=230.0)
    # Test that setting up the interpolated potential with inconsistent units
    # raises a RuntimeError
    with pytest.raises(RuntimeError):
        ipot = potential.interpSphericalPotential(
            rforce=pot, rgrid=numpy.geomspace(0.01, 5.0, 201), ro=7.5
        )
    with pytest.raises(RuntimeError):
        ipot = potential.interpSphericalPotential(
            rforce=pot, rgrid=numpy.geomspace(0.01, 5.0, 201), vo=210.0
        )
    # Check that units are properly transferred
    ipot = potential.interpSphericalPotential(
        rforce=pot, rgrid=numpy.geomspace(0.01, 5.0, 201)
    )
    assert ipot._roSet, (
        "ro of interpSphericalPotential not set, even though that of parent was set"
    )
    assert ipot._ro == pot._ro, (
        "ro of interpSphericalPotential does not agree with that of the parent potential"
    )
    assert ipot._voSet, (
        "vo of interpSphericalPotential not set, even though that of parent was set"
    )
    assert ipot._vo == pot._vo, (
        "vo of interpSphericalPotential does not agree with that of the parent potential"
    )
    return None


# Test that the amplitude of the isothermal disk potential is set correctly (issue #400)
def test_isodisk_amplitude_issue400():
    # Morgan's example
    z = numpy.linspace(-0.1, 0.1, 10001)
    pot = potential.IsothermalDiskPotential(amp=0.1, sigma=20.5 / 220.0)
    # Density at z=0 should be 0.1, no density or 2nd deriv for 1D at this
    # point, so manually compute
    z = numpy.linspace(-2e-4, 2e-4, 5)
    dens_at_0 = 1.0 / (numpy.pi * 4) * numpy.gradient(numpy.gradient(pot(z), z), z)[2]
    assert numpy.fabs(dens_at_0 - 0.1) < 1e-7, (
        "Density at z=0 for IsothermalDiskPotential is not correct"
    )
    return None


def test_TimeDependentAmplitudeWrapperPotential_against_DehnenSmooth():
    # Test that TimeDependentAmplitudeWrapperPotential acts the same as DehnenSmooth
    # Test = LogPot + DehnenBar grown smoothly
    # Both using the DehnenSmoothWrapper and the new TimeDependentAmplitudeWrapperPotential
    from galpy.orbit import Orbit

    lp = potential.LogarithmicHaloPotential()
    dbp = potential.DehnenBarPotential(tform=-100000.0, tsteady=1.0)
    dp = potential.DehnenSmoothWrapperPotential(pot=dbp)
    tp = potential.TimeDependentAmplitudeWrapperPotential(pot=dbp, A=dp._smooth)
    # Orbit of the Sun
    o = Orbit()
    ts = numpy.linspace(0.0, -20.0, 1001)
    o.integrate(ts, lp + dp)
    ott = o()
    ott.integrate(ts, lp + tp)
    tol = 1e-10
    assert numpy.amax(numpy.fabs(as_numpy(o.x(ts)) - as_numpy(ott.x(ts)))) < tol, (
        "Integrating an orbit in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    assert numpy.amax(numpy.fabs(as_numpy(o.y(ts)) - as_numpy(ott.y(ts)))) < tol, (
        "Integrating an orbit in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    assert numpy.amax(numpy.fabs(as_numpy(o.z(ts)) - as_numpy(ott.z(ts)))) < tol, (
        "Integrating an orbit in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    assert numpy.amax(numpy.fabs(as_numpy(o.vx(ts)) - as_numpy(ott.vx(ts)))) < tol, (
        "Integrating an orbit in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    assert numpy.amax(numpy.fabs(as_numpy(o.vy(ts)) - as_numpy(ott.vy(ts)))) < tol, (
        "Integrating an orbit in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    assert numpy.amax(numpy.fabs(as_numpy(o.vz(ts)) - as_numpy(ott.vz(ts)))) < tol, (
        "Integrating an orbit in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    return None


def test_TimeDependentAmplitudeWrapperPotential_against_DehnenSmooth_2d():
    # Test that TimeDependentAmplitudeWrapperPotential acts the same as DehnenSmooth
    # Test = LogPot + DehnenBar grown smoothly
    # Both using the DehnenSmoothWrapper and the new TimeDependentAmplitudeWrapperPotential
    from galpy.orbit import Orbit

    lp = potential.LogarithmicHaloPotential()
    dbp = potential.DehnenBarPotential(tform=-100000.0, tsteady=1.0)
    dp = potential.DehnenSmoothWrapperPotential(pot=dbp)
    tp = potential.TimeDependentAmplitudeWrapperPotential(pot=dbp, A=dp._smooth)
    # Orbit of the Sun
    o = Orbit().toPlanar()
    ts = numpy.linspace(0.0, -20.0, 1001)
    o.integrate(ts, lp + dp)
    ott = o()
    ott.integrate(ts, lp + tp)
    tol = 1e-10
    assert numpy.amax(numpy.fabs(as_numpy(o.x(ts)) - as_numpy(ott.x(ts)))) < tol, (
        "Integrating an orbit in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    assert numpy.amax(numpy.fabs(as_numpy(o.y(ts)) - as_numpy(ott.y(ts)))) < tol, (
        "Integrating an orbit in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    assert numpy.amax(numpy.fabs(as_numpy(o.vx(ts)) - as_numpy(ott.vx(ts)))) < tol, (
        "Integrating an orbit in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    assert numpy.amax(numpy.fabs(as_numpy(o.vy(ts)) - as_numpy(ott.vy(ts)))) < tol, (
        "Integrating an orbit in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    return None


def test_TimeDependentAmplitudeWrapperPotential_against_DehnenSmooth_2d_dxdv():
    # Test that TimeDependentAmplitudeWrapperPotential acts the same as DehnenSmooth
    # Test = LogPot + DehnenBar grown smoothly
    # Both using the DehnenSmoothWrapper and the new TimeDependentAmplitudeWrapperPotential
    from galpy.orbit import Orbit

    lp = potential.LogarithmicHaloPotential()
    dbp = potential.DehnenBarPotential(tform=-100000.0, tsteady=1.0)
    dp = potential.DehnenSmoothWrapperPotential(pot=dbp)
    tp = potential.TimeDependentAmplitudeWrapperPotential(pot=dbp, A=dp._smooth)
    # Orbit of the Sun
    o = Orbit().toPlanar()
    ts = numpy.linspace(0.0, -20.0, 1001)
    o.integrate_dxdv([1.0, 0.0, 0.0, 0.0], ts, lp + dp, rectIn=True, rectOut=True)
    ott = o()
    ott.integrate_dxdv([1.0, 0.0, 0.0, 0.0], ts, lp + tp, rectIn=True, rectOut=True)
    tol = 1e-10
    assert numpy.amax(numpy.fabs(o.getOrbit_dxdv() - ott.getOrbit_dxdv())) < tol, (
        "Integrating an orbit with dxdv in a growing DehnenSmoothWrapper does not agree between DehnenSmooth and TimeDependentWrapper"
    )
    return None


def test_TimeDependentAmplitudeWrapperPotential_inputerrors():
    # TypeError when A not supplied
    lp = potential.LogarithmicHaloPotential()
    with pytest.raises(
        TypeError,
        match="A= input to TimeDependentAmplitudeWrapperPotential should be a function",
    ):
        tp = TimeDependentAmplitudeWrapperPotential(pot=lp)
    # TypeError when supplying a function with no argument
    with pytest.raises(
        TypeError,
        match="A= input to TimeDependentAmplitudeWrapperPotential should be a function that can be called with a single parameter",
    ):
        tp = TimeDependentAmplitudeWrapperPotential(pot=lp, A=lambda: 1.0)
    # TypeError when supplying a function with more than 1 argument
    with pytest.raises(
        TypeError,
        match="A= input to TimeDependentAmplitudeWrapperPotential should be a function that can be called with a single parameter",
    ):
        tp = TimeDependentAmplitudeWrapperPotential(pot=lp, A=lambda x, y: x + y)
    # But having additional arguments have defaults should be allowed
    tp = TimeDependentAmplitudeWrapperPotential(pot=lp, A=lambda x, y=1.0: x + y)
    # Return value should be a number
    with pytest.raises(
        TypeError,
        match=r"A= function needs to return a number \(specifically, a numbers.Number\)",
    ):
        tp = TimeDependentAmplitudeWrapperPotential(pot=lp, A=lambda t: (t, t + 1))
    with pytest.raises(
        TypeError,
        match=r"A= function needs to return a number \(specifically, a numbers.Number\)",
    ):
        tp = TimeDependentAmplitudeWrapperPotential(
            pot=lp, A=lambda t: numpy.array([t])
        )
    return None


def test_KuzminLikeWrapperPotential_against_KuzminDisk():
    # Test that the KuzminLikeWrapperPotential applied to a KeplerPotential gives the
    # same potential as the KuzminDiskPotential
    from galpy.potential import (
        KeplerPotential,
        KuzminDiskPotential,
        KuzminLikeWrapperPotential,
    )

    kp = KeplerPotential(amp=1.0)
    kdp = KuzminDiskPotential(amp=1.0, a=1.3)
    kwp = KuzminLikeWrapperPotential(pot=kp, a=1.3)
    # Check that the potentials are the same in all ways
    R, z = 1.1, 0.2
    tol = 1e-10
    assert numpy.fabs(kdp(R, z) - kwp(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same potential as KuzminDiskPotential"
    )
    assert numpy.fabs(kdp.Rforce(R, z) - kwp.Rforce(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same Rforce as KuzminDiskPotential"
    )
    assert numpy.fabs(kdp.zforce(R, z) - kwp.zforce(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same zforce as KuzminDiskPotential"
    )
    assert numpy.fabs(kdp.R2deriv(R, z) - kwp.R2deriv(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same R2deriv as KuzminDiskPotential"
    )
    assert numpy.fabs(kdp.z2deriv(R, z) - kwp.z2deriv(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same z2deriv as KuzminDiskPotential"
    )
    assert numpy.fabs(kdp.Rzderiv(R, z) - kwp.Rzderiv(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same Rzderiv as KuzminDiskPotential"
    )
    return None


def test_KuzminLikeWrapperPotential_against_MiyamotoNagai():
    # Test that the KuzminLikeWrapperPotential applied to a KeplerPotential with non-zero
    # b gives the same potential as the MiyamotoNagaiPotential
    from galpy.potential import (
        KeplerPotential,
        KuzminLikeWrapperPotential,
        MiyamotoNagaiPotential,
    )

    kp = KeplerPotential(amp=1.0)
    mnp = MiyamotoNagaiPotential(amp=1.0, a=1.3, b=0.2)
    kwp = KuzminLikeWrapperPotential(pot=kp, a=1.3, b=0.2)
    # Check that the potentials are the same in all ways
    R, z = 1.1, 0.2
    tol = 1e-10
    assert numpy.fabs(mnp(R, z) - kwp(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same potential as MiyamotoNagaiPotential"
    )
    assert numpy.fabs(mnp.Rforce(R, z) - kwp.Rforce(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same Rforce as MiyamotoNagaiPotential"
    )
    assert numpy.fabs(mnp.zforce(R, z) - kwp.zforce(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same zforce as MiyamotoNagaiPotential"
    )
    assert numpy.fabs(mnp.R2deriv(R, z) - kwp.R2deriv(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same R2deriv as MiyamotoNagaiPotential"
    )
    assert numpy.fabs(mnp.z2deriv(R, z) - kwp.z2deriv(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same z2deriv as MiyamotoNagaiPotential"
    )
    assert numpy.fabs(mnp.Rzderiv(R, z) - kwp.Rzderiv(R, z)) < tol, (
        "KuzminLikeWrapperPotential does not give the same Rzderiv as MiyamotoNagaiPotential"
    )
    return None


def test_KuzminLikeWrapperPotential_NonAxiError():
    # Test that the KuzminLikeWrapperPotential applied to a non-axisymmetric potential
    # raises a RuntimeError
    from galpy.potential import KuzminLikeWrapperPotential, LogarithmicHaloPotential

    with pytest.raises(RuntimeError) as excinfo:
        kwp = KuzminLikeWrapperPotential(
            pot=LogarithmicHaloPotential(q=0.8, b=0.9), a=1.3
        )
    assert (
        "KuzminLikeWrapperPotential only works for spherical or axisymmetric potentials"
        == excinfo.value.args[0]
    )
    return None


def test_phiforce_deprecation():
    # Test that phiforce is being deprecated correctly for phitorque
    import warnings

    # Check that we've removed phiforce in the correct version
    from packaging.version import parse as parse_version

    deprecation_version = parse_version("1.8.3")
    from galpy import __version__ as galpy_version

    galpy_version = parse_version(galpy_version)
    should_be_removed = galpy_version > deprecation_version
    # Now test
    lp = potential.LogarithmicHaloPotential()
    # Method
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", FutureWarning)
        try:
            lp.phiforce(1.0, 0.1)
        except AttributeError:
            if not should_be_removed:
                raise AssertionError(
                    "phiforce stopped working before it is supposed to have been removed"
                )
        else:
            if should_be_removed:
                raise AssertionError(
                    "phiforce not removed when it was supposed to be removed"
                )
            raisedWarning = False
            for wa in w:
                raisedWarning = (
                    str(wa.message)
                    == "phiforce has been renamed phitorque, because it has always really been a torque (per unit mass); please switch to the new method name, because the old name will be removed in v1.9 and may be reused for the actual phi force component"
                )
                if raisedWarning:
                    break
            assert raisedWarning, (
                "phiforce deprecation did not raise the expected warning"
            )
    # Function
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", FutureWarning)
        try:
            potential.evaluatephiforces(lp, 1.0, 0.1)
        except AttributeError:
            if not should_be_removed:
                raise AssertionError(
                    "phiforce stopped working before it is supposed to have been removed"
                )
        else:
            if should_be_removed:
                raise AssertionError(
                    "phiforce not removed when it was supposed to be removed"
                )
            raisedWarning = False
            for wa in w:
                raisedWarning = (
                    str(wa.message)
                    == "evaluatephiforces has been renamed evaluatephitorques, because it has always really been a torque (per unit mass); please switch to the new method name, because the old name will be removed in v1.9 and may be reused for the actual phi force component"
                )
                if raisedWarning:
                    break
            assert raisedWarning, (
                "phiforce deprecation did not raise the expected warning"
            )


def test_phiforce_deprecation_2d():
    # Test that phiforce is being deprecated correctly for phitorque
    import warnings

    # Check that we've removed phiforce in the correct version
    from packaging.version import parse as parse_version

    deprecation_version = parse_version("1.8.3")
    from galpy import __version__ as galpy_version

    galpy_version = parse_version(galpy_version)
    should_be_removed = galpy_version > deprecation_version
    # Now test
    lp = potential.LogarithmicHaloPotential().toPlanar()
    # Method
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", FutureWarning)
        try:
            lp.phiforce(1.0, 0.1)
        except AttributeError:
            if not should_be_removed:
                raise AssertionError(
                    "phiforce stopped working before it is supposed to have been removed"
                )
        else:
            if should_be_removed:
                raise AssertionError(
                    "phiforce not removed when it was supposed to be removed"
                )
            raisedWarning = False
            for wa in w:
                raisedWarning = (
                    str(wa.message)
                    == "phiforce has been renamed phitorque, because it has always really been a torque (per unit mass); please switch to the new method name, because the old name will be removed in v1.9 and may be reused for the actual phi force component"
                )
                if raisedWarning:
                    break
            assert raisedWarning, (
                "phiforce deprecation did not raise the expected warning"
            )
    # Function
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", FutureWarning)
        try:
            potential.evaluateplanarphiforces(lp, 1.0, 0.1)
        except AttributeError:
            if not should_be_removed:
                raise AssertionError(
                    "phiforce stopped working before it is supposed to have been removed"
                )
        else:
            if should_be_removed:
                raise AssertionError(
                    "phiforce not removed when it was supposed to be removed"
                )
            raisedWarning = False
            for wa in w:
                raisedWarning = (
                    str(wa.message)
                    == "evaluateplanarphiforces has been renamed evaluateplanarphitorques, because it has always really been a torque (per unit mass); please switch to the new method name, because the old name will be removed in v1.9 and may be reused for the actual phi force component"
                )
                if raisedWarning:
                    break
            assert raisedWarning, (
                "phiforce deprecation did not raise the expected warning"
            )


# Test that Pot is required to be a positional argument for Potential functions
def test_potential_Pot_is_positional():
    from galpy import potential
    from galpy.potential import MWPotential2014

    for func in [
        potential.evaluatePotentials,
        potential.evaluateRforces,
        potential.evaluatezforces,
        potential.evaluateR2derivs,
        potential.evaluatez2derivs,
        potential.evaluateRzderivs,
        potential.evaluaterforces,
        potential.evaluatephitorques,
        potential.evaluateDensities,
        potential.evaluateSurfaceDensities,
        potential.flattening,
        potential.rtide,
        potential.ttensor,
    ]:
        with pytest.raises(TypeError) as excinfo:
            func(Pot=MWPotential2014, R=1.0, z=0.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
    for func in [
        potential.omegac,
        potential.epifreq,
        potential.verticalfreq,
        potential.rhalf,
        potential.tdyn,
    ]:
        with pytest.raises(TypeError) as excinfo:
            func(Pot=MWPotential2014, R=1.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
        # Special cases
        with pytest.raises(TypeError) as excinfo:
            potential.lindbladR(Pot=MWPotential2014, OmegaP=1.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
        with pytest.raises(TypeError) as excinfo:
            potential.rl(Pot=MWPotential2014, lz=1.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
        with pytest.raises(TypeError) as excinfo:
            potential.rE(Pot=MWPotential2014, E=1.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
        with pytest.raises(TypeError) as excinfo:
            potential.LcE(Pot=MWPotential2014, E=1.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
        with pytest.raises(TypeError) as excinfo:
            potential.vterm(Pot=MWPotential2014, l=1.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
        with pytest.raises(TypeError) as excinfo:
            potential.zvc_range(Pot=MWPotential2014, E=1.0, Lz=1.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
        with pytest.raises(TypeError) as excinfo:
            potential.zvc(Pot=MWPotential2014, R=1.0, E=1.0, Lz=1.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
        with pytest.raises(TypeError) as excinfo:
            potential.rhalf(Pot=MWPotential2014)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
    return None


# Test that Pot is required to be a positional argument for Potential functions
def test_potential_Pot_is_positional_planar():
    from galpy import potential
    from galpy.potential import MWPotential2014

    for func in [
        potential.evaluateplanarPotentials,
        potential.evaluateplanarRforces,
        potential.evaluateplanarR2derivs,
        potential.evaluateplanarphitorques,
    ]:
        with pytest.raises(TypeError) as excinfo:
            func(Pot=potential.toPlanarPotential(MWPotential2014), R=1.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
    return None


# Test that Pot is required to be a positional argument for Potential functions
def test_potential_Pot_is_positional_linear():
    from galpy import potential
    from galpy.potential import MWPotential2014

    for func in [potential.evaluatelinearPotentials, potential.evaluatelinearForces]:
        with pytest.raises(TypeError) as excinfo:
            func(Pot=potential.toVerticalPotential(MWPotential2014, 1.0), x=1.0)
        assert "required positional argument: 'Pot'" in excinfo.value.args[0]
    return None


# Issue #495
def test_diskscf_overflow():
    from galpy.actionAngle import estimateDeltaStaeckel
    from galpy.orbit import Orbit
    from galpy.potential.mwpotentials import McMillan17
    from galpy.util import conversion

    ro17 = conversion.get_physical(McMillan17)["ro"]
    vo17 = conversion.get_physical(McMillan17)["vo"]
    o17 = Orbit([209.3, 26.8, 46.5, -1.16, -0.88, 189.11], radec=True, ro=ro17, vo=vo17)
    delta = estimateDeltaStaeckel(
        McMillan17, o17.R(use_physical=False), o17.z(use_physical=False)
    )
    assert not numpy.isnan(delta), (
        "estimateDeltaStaeckel returns NaN due to overflow in DiskSCFPotential"
    )


def test_InterpSnapshotRZPotential_pickling():
    # Test that InterpSnapshotRZPotential can be pickled (see #507, #509)
    if not _PYNBODY_LOADED:
        pytest.skip()
    import pickle

    import pynbody

    from galpy.potential import InterpSnapshotRZPotential

    # Set up simple snapshot: 1 star!
    s = pynbody.new(star=1)
    s["mass"] = 1.0
    s["eps"] = 0.0
    spi = InterpSnapshotRZPotential(s)
    test = pickle.dumps(spi)
    newspi = pickle.loads(test)
    # Inside the grid
    assert numpy.fabs(newspi(1.0, 0.0) - spi(1.0, 0.0)) < 1e-10, (
        "Unpickled InterpSnapshotRZPotential does not return the same potential as original instance"
    )
    # Outside the grid, needs _origPot
    assert numpy.fabs(newspi(1.0, 10.0) - spi(1.0, 10.0)) < 1e-10, (
        "Unpickled InterpSnapshotRZPotential does not return the same potential as original instance"
    )
    return None


# Test that the King potential goes as -GM/r at r > rt
def test_king_potential_beyond_tidal():
    mass = 3.0
    kp = potential.KingPotential(W0=6.0, rt=2.0, M=mass)
    r = numpy.linspace(2.1, 10.0, 1001)
    # Accuracy is limited because of the numerical solution of the King ODE and
    # the fact that interpSphericalPotential doesn't directly use the solved W potential
    assert numpy.all(numpy.fabs(as_numpy(kp(r, 0.0)) / mass * r + 1.0) < 1e-3), (
        "King potential does not go as GM/r at r > rt"
    )
    return None


def test_dehnen_bar_python_c_consistency():
    ## test a quick orbit integration to ensure C and python Dehnen bar potentials are consistent
    ## (context: there had been a bug where r was used instead of R in the C implementation)
    diskp = potential.MiyamotoNagaiPotential(amp=10.0, a=0.5, b=0.03, normalize=False)
    barp = potential.DehnenBarPotential(
        omegab=0.0, rb=0.5, Af=200.0, barphi=0.0, tform=-10000, tsteady=0
    )
    pot = diskp + barp
    # initialize orbits to be integrated
    orb_p = orbit.Orbit(vxvv=[0.2, 2.0, 0.0, 1, 0.0, 2.0], ro=8.0)
    orb_c = orbit.Orbit(vxvv=[0.2, 2.0, 0.0, 1, 0.0, 2.0], ro=8.0)
    # integrate one in Python and one in C
    ts = numpy.linspace(0.0, 1.0, 100) * 0.3
    orb_p.integrate(ts, pot=pot, method="dop853")
    orb_c.integrate(ts, pot=pot, method="dop853_c")
    # check equal
    assert numpy.all(
        numpy.fabs(as_numpy(orb_p.E(ts)) / as_numpy(orb_c.E(ts)) - 1.0) < 10.0**-10
    ), "C orbit integration in a Dehnen bar potential does not work as expected"


# Test the rm2 definition of EinastoPotential
def test_einasto_potential_rm2_definition():
    from galpy.potential import EinastoPotential

    for n in [1.0, 1.5, 2.0, 3.0, 4.0]:
        # Define an Einasto potential with the rm2 definition
        rm2 = 2.5
        ep = EinastoPotential(normalize=1.0, rm2=rm2, n=n)
        # Numerically compute the logarithmic density derivatives at rm2 and check that it is -2
        dr = 1e-6
        rho_prime = (ep.dens(rm2 + dr, 0.0) - ep.dens(rm2 - dr, 0.0)) / (2.0 * dr)
        slope = (rm2 / ep.dens(rm2, 0.0)) * rho_prime
        assert numpy.fabs(slope + 2.0) < 1e-8, (
            "EinastoPotential with rm2= definition does not have dln(rho)/dln(r) = -2 at rm2"
        )
    return None


# Test the rs definition of EinatoPotential: rs is the half-mass radius
def test_einasto_potential_rs_definition():
    from scipy.integrate import quad

    from galpy.potential import EinastoPotential

    for n in [1.0, 1.5, 2.0, 3.0, 4.0]:
        # Define an Einasto potential with the rs definition
        rs = 2.5
        ep = EinastoPotential(normalize=1.0, rs=rs, n=n)
        # Numerically compute the mass within rs and check that it is half the total mass
        # Use scipy.integrate.quad for this
        mass_within_rs = (
            4.0 * numpy.pi * quad(lambda r: r**2 * ep.dens(r, 0.0), 0.0, rs)[0]
        )
        total_mass = (
            4.0 * numpy.pi * quad(lambda r: r**2 * ep.dens(r, 0.0), 0.0, numpy.inf)[0]
        )
        assert numpy.fabs(mass_within_rs / total_mass - 0.5) < 1e-8, (
            "EinastoPotential with rs= definition does not have half-mass radius at rs"
        )
    return None


def test_einasto_n6_smallr_force_from_density_integral():
    from scipy import special
    from scipy.integrate import quad

    from galpy.potential import EinastoPotential

    def enclosed_mass(ep, r):
        mass, _err = quad(lambda s: s**2 * ep.dens(s, 0.0), 0.0, r, epsabs=1e-14)
        return 4.0 * numpy.pi * mass

    def check_radius(ep, r, h, n, force_atol=1e-7, r2_atol=1e-6):
        mass = enclosed_mass(ep, r)
        dens = ep.dens(r, 0.0)
        force_expect = -mass / r**2
        r2_expect = 4.0 * numpy.pi * dens + 2.0 * force_expect / r
        force = ep.Rforce(r, 0.0)
        r2 = ep.r2deriv(r, 0.0)
        assert numpy.isfinite(force), (
            "EinastoPotential Python force is non-finite at "
            f"amp=1, h={h}, n={n}, r={r}; got {force}"
        )
        assert numpy.fabs(force - force_expect) < force_atol, (
            "EinastoPotential Python force disagrees with density-integral "
            f"-M(<r)/r^2 at amp=1, h={h}, n={n}, r={r}: "
            f"got {force}, expected {force_expect}"
        )
        assert numpy.fabs(r2 - r2_expect) < r2_atol, (
            "EinastoPotential second derivative disagrees with "
            f"4 pi rho + 2 F_r/r at amp=1, h={h}, n={n}, r={r}: "
            f"got {r2}, expected {r2_expect}"
        )
        return dens, force, r2, force_expect

    r, h, n = 1.0, 2.0, 6.0
    s = r / h
    q = special.gammaincc(3 * n, s ** (1 / n))
    assert q == 1.0, (
        f"gammaincc(3n, (r/h)**(1/n)) should round to 1 at "
        f"h={h}, n={n}, r={r}; got Q={q}"
    )
    ep = EinastoPotential(amp=1.0, h=h, n=n)
    dens, force, r2, force_expect = check_radius(ep, r, h, n)
    four_pi_rho = 4.0 * numpy.pi * dens
    # Old _r2deriv dropped the enclosed-mass term and returned 4 pi rho.
    assert numpy.fabs(r2 - four_pi_rho) > 1.0, (
        "EinastoPotential r2deriv still matches the old leftover 4 pi rho "
        f"at h={h}, n={n}, r={r}: r2deriv={r2}, 4 pi rho={four_pi_rho}"
    )
    assert numpy.fabs(force) > 1.0, (
        f"EinastoPotential Python force vanished at h={h}, n={n}, r={r} "
        f"where density is finite (dens={dens}, force={force}, "
        f"density-integral expected {force_expect})"
    )
    # r=h: Q is not exactly 1, but Q-1 is still a bad enclosed mass.
    check_radius(ep, 2.0, h, n)
    # n=1 is well away from the rounding; density integral still governs.
    ep1 = EinastoPotential(amp=1.0, h=h, n=1.0)
    check_radius(ep1, 0.1, h, 1.0)
    return None


# Test that CylindricallySeparablePotentialWrapper creates a separable potential for
# MWPotential2014
def test_CylindricallySeparablePotentialWrapper_separability():
    from galpy.potential import CylindricallySeparablePotentialWrapper, MWPotential2014

    mwp14_sep = CylindricallySeparablePotentialWrapper(pot=MWPotential2014, Rp=1.0)
    Rtest = numpy.linspace(0.1, 3.0, 10)
    ztest = numpy.linspace(-1.0, 1.0, 10)
    Rgrid, zgrid = numpy.meshgrid(Rtest, ztest, indexing="ij")
    # Compute potential on grid
    phigrid = mwp14_sep(Rgrid, zgrid)
    # Now check separability: phi(R,z)=phi_R(R)+phi_z(z)
    # Compute phi_R(R) = phi(R,0)
    phiR = mwp14_sep(Rtest, 0.0)
    # Compute phi_z(z) = phi(R=1,z) - phi(R=1,0)
    phiz = mwp14_sep(1.0, ztest) - mwp14_sep(1.0, 0.0)
    # Reconstruct potential from separable components
    phigrid_sep = phiR[:, None] + phiz[None, :]
    # Check that the difference is small
    assert numpy.amax(numpy.fabs(as_numpy(phigrid) - as_numpy(phigrid_sep))) < 1e-10, (
        "CylindricallySeparablePotentialWrapper does not create a separable potential for MWPotential2014"
    )
    return None


# Test that trying to plot a potential with xy=True and effective=True raises a RuntimeError
def test_plotting_xy_effective_error():
    # First a single potential
    kp = potential.KeplerPotential(normalize=1.0)
    with pytest.raises(RuntimeError) as excinfo:
        kp.plot(xy=True, effective=True)
    assert "xy and effective cannot be True at the same time" in excinfo.value.args[0]
    # Then a combined potential
    with pytest.raises(RuntimeError) as excinfo:
        potential.plotPotentials(potential.MWPotential2014, xy=True, effective=True)
    assert "xy and effective cannot be True at the same time" in excinfo.value.args[0]
    return None


@pytest.mark.parametrize(
    "plot",
    [
        lambda f: potential.plotlinearPotentials(
            potential.KGPotential(), savefilename=f
        ),
        lambda f: potential.plotPotentials(potential.MWPotential2014, savefilename=f),
        lambda f: potential.plotplanarPotentials(
            potential.LogarithmicHaloPotential(normalize=1.0).toPlanar(),
            savefilename=f,
        ),
        lambda f: potential.plotRotcurve(potential.MWPotential2014, savefilename=f),
    ],
    ids=["linear", "Rz", "planar", "rotcurve"],
)
def test_plotting_savefile_does_not_run_code(plot, tmp_path):
    # gh#1979: a crafted plot save file is refused instead of run
    import pickle

    marker = tmp_path / "ran"

    class RunsCode:
        def __reduce__(self):
            return (exec, (f"open({str(marker)!r}, 'w').close()",))

    with open(tmp_path / "plot.sav", "wb") as savefile:
        pickle.dump(RunsCode(), savefile)
    with pytest.raises(pickle.UnpicklingError):
        plot(str(tmp_path / "plot.sav"))
    assert not marker.exists(), "Restoring a plot save file ran code from it"
    return None


def test_plotting():
    import tempfile

    # Some tests of the plotting routines, to make sure they don't fail
    kp = potential.KeplerPotential(normalize=1.0)
    # Plot the rotation curve
    kp.plotRotcurve()
    kp.toPlanar().plotRotcurve()  # through planar interface
    kp.plotRotcurve(Rrange=[0.01, 10.0], grid=101, savefilename=None)
    potential.plotRotcurve(potential.CompositePotential([kp]))
    potential.plotRotcurve(
        potential.CompositePotential([kp]),
        Rrange=[0.01, 10.0],
        grid=101,
        savefilename=None,
    )
    # Also while saving the result
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        os.remove(tmp_savefilename)
        # First save
        kp.plotRotcurve(Rrange=[0.01, 10.0], grid=101, savefilename=tmp_savefilename)
        # Then plot using the saved file
        kp.plotRotcurve(Rrange=[0.01, 10.0], grid=101, savefilename=tmp_savefilename)
    finally:
        os.remove(tmp_savefilename)
    # Plot the escape-velocity curve
    kp.plotEscapecurve()
    kp.toPlanar().plotEscapecurve()  # Through planar interface
    kp.plotEscapecurve(Rrange=[0.01, 10.0], grid=101, savefilename=None)
    potential.plotEscapecurve(potential.CompositePotential([kp]))
    potential.plotEscapecurve(
        potential.CompositePotential([kp]),
        Rrange=[0.01, 10.0],
        grid=101,
        savefilename=None,
    )
    # Also while saving the result
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        os.remove(tmp_savefilename)
        # First save
        kp.plotEscapecurve(Rrange=[0.01, 10.0], grid=101, savefilename=tmp_savefilename)
        # Then plot using the saved file
        kp.plotEscapecurve(Rrange=[0.01, 10.0], grid=101, savefilename=tmp_savefilename)
    finally:
        os.remove(tmp_savefilename)
    # Plot the potential itself
    kp.plot()
    kp.plot(
        t=1.0,
        rmin=0.01,
        rmax=1.8,
        nrs=11,
        zmin=-0.55,
        zmax=0.55,
        nzs=11,
        effective=False,
        Lz=None,
        xy=True,
        xrange=[0.01, 1.8],
        yrange=[-0.55, 0.55],
        justcontours=True,
        ncontours=11,
        savefilename=None,
    )
    # Also while saving the result
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        os.remove(tmp_savefilename)
        # First save
        kp.plot(
            t=1.0,
            rmin=0.01,
            rmax=1.8,
            nrs=11,
            zmin=-0.55,
            zmax=0.55,
            nzs=11,
            effective=False,
            Lz=None,
            xrange=[0.01, 1.8],
            yrange=[-0.55, 0.55],
            ncontours=11,
            savefilename=tmp_savefilename,
        )
        # Then plot using the saved file
        kp.plot(
            t=1.0,
            rmin=0.01,
            rmax=1.8,
            nrs=11,
            zmin=-0.55,
            zmax=0.55,
            nzs=11,
            effective=False,
            Lz=None,
            xrange=[0.01, 1.8],
            yrange=[-0.55, 0.55],
            ncontours=11,
            savefilename=tmp_savefilename,
        )
    finally:
        os.remove(tmp_savefilename)
    potential.plotPotentials(potential.CompositePotential([kp]))
    # Also while saving the result
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        os.remove(tmp_savefilename)
        # First save
        potential.plotPotentials(
            potential.CompositePotential([kp]),
            rmin=0.01,
            rmax=1.8,
            nrs=11,
            zmin=-0.55,
            zmax=0.55,
            nzs=11,
            justcontours=True,
            xy=True,
            ncontours=11,
            savefilename=tmp_savefilename,
        )
        # Then plot using the saved file
        potential.plotPotentials(
            potential.CompositePotential([kp]),
            t=1.0,
            rmin=0.01,
            rmax=1.8,
            nrs=11,
            zmin=-0.55,
            zmax=0.55,
            nzs=11,
            ncontours=11,
            savefilename=tmp_savefilename,
        )
    finally:
        os.remove(tmp_savefilename)
    # Plot the effective potential
    kp.plot()
    kp.plot(effective=True, Lz=1.0)
    try:
        kp.plot(effective=True, Lz=None)
    except RuntimeError:
        pass
    else:
        raise AssertionError(
            "Potential.plot with effective=True, but Lz=None did not return a RuntimeError"
        )
    potential.plotPotentials(potential.CompositePotential([kp]), effective=True, Lz=1.0)
    try:
        potential.plotPotentials(
            potential.CompositePotential([kp]), effective=True, Lz=None
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError(
            "Potential.plot with effective=True, but Lz=None did not return a RuntimeError"
        )
    # Plot the density of a LogarithmicHaloPotential
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    lp.plotDensity()
    lp.plotDensity(
        t=1.0,
        rmin=0.05,
        rmax=1.8,
        nrs=11,
        zmin=-0.55,
        zmax=0.55,
        nzs=11,
        aspect=1.0,
        log=True,
        justcontours=True,
        xy=True,
        ncontours=11,
        savefilename=None,
    )
    # Also while saving the result
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        os.remove(tmp_savefilename)
        # First save
        lp.plotDensity(savefilename=tmp_savefilename)
        # Then plot using the saved file
        lp.plotDensity(savefilename=tmp_savefilename)
    finally:
        os.remove(tmp_savefilename)
    potential.plotDensities(potential.CompositePotential([lp]))
    potential.plotDensities(
        potential.CompositePotential([lp]),
        t=1.0,
        rmin=0.05,
        rmax=1.8,
        nrs=11,
        zmin=-0.55,
        zmax=0.55,
        nzs=11,
        aspect=1.0,
        log=True,
        xy=True,
        justcontours=True,
        ncontours=11,
        savefilename=None,
    )
    # Plot the surface density of a LogarithmicHaloPotential
    lp = potential.LogarithmicHaloPotential(normalize=1.0)
    lp.plotSurfaceDensity()
    lp.plotSurfaceDensity(
        t=1.0,
        z=2.0,
        xmin=0.05,
        xmax=1.8,
        nxs=11,
        ymin=-0.55,
        ymax=0.55,
        nys=11,
        aspect=1.0,
        log=True,
        justcontours=True,
        ncontours=11,
        savefilename=None,
    )
    # Also while saving the result
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        os.remove(tmp_savefilename)
        # First save
        lp.plotSurfaceDensity(savefilename=tmp_savefilename)
        # Then plot using the saved file
        lp.plotSurfaceDensity(savefilename=tmp_savefilename)
    finally:
        os.remove(tmp_savefilename)
    potential.plotSurfaceDensities(potential.CompositePotential([lp]))
    potential.plotSurfaceDensities(
        potential.CompositePotential([lp]),
        t=1.0,
        z=2.0,
        xmin=0.05,
        xmax=1.8,
        nxs=11,
        ymin=-0.55,
        ymax=0.55,
        nys=11,
        aspect=1.0,
        log=True,
        justcontours=True,
        ncontours=11,
        savefilename=None,
    )
    # Plot the potential itself for a 2D potential
    kp.toPlanar().plot()
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        os.remove(tmp_savefilename)
        # First save
        kp.toPlanar().plot(Rrange=[0.01, 1.8], grid=11, savefilename=tmp_savefilename)
        # Then plot using the saved file
        kp.toPlanar().plot(Rrange=[0.01, 1.8], grid=11, savefilename=tmp_savefilename)
    finally:
        os.remove(tmp_savefilename)
    dp = potential.EllipticalDiskPotential()
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        os.remove(tmp_savefilename)
        # First save
        dp.plot(
            xrange=[0.01, 1.8],
            yrange=[0.01, 1.8],
            gridx=11,
            gridy=11,
            ncontours=11,
            savefilename=tmp_savefilename,
        )
        # Then plot using the saved file
        dp.plot(
            xrange=[0.01, 1.8],
            yrange=[0.01, 1.8],
            gridx=11,
            gridy=11,
            ncontours=11,
            savefilename=tmp_savefilename,
        )
    finally:
        os.remove(tmp_savefilename)
    potential.plotplanarPotentials(
        potential.planarCompositePotential([dp]), gridx=11, gridy=11
    )
    # Tests of linearPotential plotting
    lip = potential.RZToverticalPotential(
        potential.MiyamotoNagaiPotential(normalize=1.0), 1.0
    )
    lip.plot()
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        os.remove(tmp_savefilename)
        # First save
        lip.plot(t=0.0, min=-15.0, max=15, ns=21, savefilename=tmp_savefilename)
        # Then plot using the saved file
        lip.plot(t=0.0, min=-15.0, max=15, ns=21, savefilename=tmp_savefilename)
    finally:
        os.remove(tmp_savefilename)
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        os.remove(tmp_savefilename)
        # First save
        potential.plotlinearPotentials(
            lip, t=0.0, min=-15.0, max=15, ns=21, savefilename=tmp_savefilename
        )
        # Then plot using the saved file
        potential.plotlinearPotentials(
            lip, t=0.0, min=-15.0, max=15, ns=21, savefilename=tmp_savefilename
        )
    finally:
        os.remove(tmp_savefilename)
    return None


def test_Force_len_iter():
    """Test that single Force instances support len() and iteration."""
    from galpy.potential import MiyamotoNagaiPotential

    # Create a single 3D potential (Force)
    pot = MiyamotoNagaiPotential(normalize=1.0)

    # Test len()
    assert len(pot) == 1, "len() of single Force should return 1"

    # Test iteration
    count = 0
    for p in pot:
        count += 1
        assert p is pot, "Iteration should yield the Force itself"
    assert count == 1, "Single Force should iterate exactly once"

    # Test that list() works
    pot_list = list(pot)
    assert len(pot_list) == 1, "list() of single Force should have length 1"
    assert pot_list[0] is pot, "list() should contain the Force itself"

    return None


def test_planarForce_len_iter():
    """Test that single planarForce instances support len() and iteration."""
    from galpy.potential import LogarithmicHaloPotential

    # Create a single planar potential (planarForce)
    pot_3d = LogarithmicHaloPotential(normalize=1.0)
    pot = pot_3d.toPlanar()

    # Test len()
    assert len(pot) == 1, "len() of single planarForce should return 1"

    # Test iteration
    count = 0
    for p in pot:
        count += 1
        assert p is pot, "Iteration should yield the planarForce itself"
    assert count == 1, "Single planarForce should iterate exactly once"

    # Test that list() works
    pot_list = list(pot)
    assert len(pot_list) == 1, "list() of single planarForce should have length 1"
    assert pot_list[0] is pot, "list() should contain the planarForce itself"

    return None


def test_linearPotential_len_iter():
    """Test that single linearPotential instances support len() and iteration."""
    from galpy.potential import KGPotential

    # Create a single linear potential
    pot = KGPotential(K=1.0, D=1.0, F=0.5)

    # Test len()
    assert len(pot) == 1, "len() of single linearPotential should return 1"

    # Test iteration
    count = 0
    for p in pot:
        count += 1
        assert p is pot, "Iteration should yield the linearPotential itself"
    assert count == 1, "Single linearPotential should iterate exactly once"

    # Test that list() works
    pot_list = list(pot)
    assert len(pot_list) == 1, "list() of single linearPotential should have length 1"
    assert pot_list[0] is pot, "list() should contain the linearPotential itself"

    return None


# Classes for testing Integer TwoSphericalPotential and for testing special
# cases of some other potentials
from galpy.potential import (
    BurkertPotential,
    DiskMultipoleExpansionPotential,
    DiskSCFPotential,
    EinastoPotential,
    FerrersPotential,
    FlattenedPowerPotential,
    LogarithmicHaloPotential,
    MiyamotoNagaiPotential,
    MN3ExponentialDiskPotential,
    MWPotential,
    NullPotential,
    PowerSphericalPotential,
    SoftenedNeedleBarPotential,
    SpiralArmsPotential,
    TriaxialHernquistPotential,
    TriaxialJaffePotential,
    TriaxialNFWPotential,
    TwoPowerSphericalPotential,
    TwoPowerTriaxialPotential,
    interpRZPotential,
)


class mockSphericalSoftenedNeedleBarPotential(SoftenedNeedleBarPotential):
    def __init__(self):
        SoftenedNeedleBarPotential.__init__(
            self, amp=1.0, a=0.000001, b=0.0, c=10.0, omegab=0.0, pa=0.0
        )
        self.normalize(1.0)
        self.isNonAxi = False
        return None

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        if phi is None:
            phi = 0.0
        x, y, z = self._compute_xyz(R, phi, z, t)
        Tp, Tm = self._compute_TpTm(x, y, z)
        return numpy.log((x - self._a + Tm) / (x + self._a + Tp)) / 2.0 / self._a


class specialTwoPowerSphericalPotential(TwoPowerSphericalPotential):
    def __init__(self):
        TwoPowerSphericalPotential.__init__(self, amp=1.0, a=5.0, alpha=1.5, beta=3.0)
        return None


class DehnenTwoPowerSphericalPotential(TwoPowerSphericalPotential):
    def __init__(self):
        TwoPowerSphericalPotential.__init__(self, amp=1.0, a=5.0, alpha=1.5, beta=4.0)
        return None


class DehnenCoreTwoPowerSphericalPotential(TwoPowerSphericalPotential):
    def __init__(self):
        TwoPowerSphericalPotential.__init__(self, amp=1.0, a=5.0, alpha=0, beta=4.0)
        return None


class HernquistTwoPowerSphericalPotential(TwoPowerSphericalPotential):
    def __init__(self):
        TwoPowerSphericalPotential.__init__(self, amp=1.0, a=5.0, alpha=1.0, beta=4.0)
        return None


class JaffeTwoPowerSphericalPotential(TwoPowerSphericalPotential):
    def __init__(self):
        TwoPowerSphericalPotential.__init__(self, amp=1.0, a=5.0, alpha=2.0, beta=4.0)
        return None


class NFWTwoPowerSphericalPotential(TwoPowerSphericalPotential):
    def __init__(self):
        TwoPowerSphericalPotential.__init__(self, amp=1.0, a=5.0, alpha=1.0, beta=3.0)
        return None


class CoreNFWTwoPowerSphericalPotential(TwoPowerSphericalPotential):
    def __init__(self):
        TwoPowerSphericalPotential.__init__(self, amp=1.0, a=5.0, alpha=0.0, beta=3.0)
        return None


class specialPowerSphericalPotential(PowerSphericalPotential):
    def __init__(self):
        PowerSphericalPotential.__init__(self, amp=1.0, alpha=2.0)
        return None


class specialMiyamotoNagaiPotential(MiyamotoNagaiPotential):
    def __init__(self):
        MiyamotoNagaiPotential.__init__(self, amp=1.0, a=0.0, b=0.1)
        return None


class specialEinastoN6Potential(EinastoPotential):
    def __init__(self):
        # n=6, h=2 puts the Solar-circle Jacobi orbit at s=r/h=1/2, where
        # gammaincc(18, 0.5**(1/6)) rounds to 1.
        EinastoPotential.__init__(self, amp=1.0, h=2.0, n=6.0)
        return None


class specialFlattenedPowerPotential(FlattenedPowerPotential):
    def __init__(self):
        FlattenedPowerPotential.__init__(self, alpha=0.0)
        return None


class specialMN3ExponentialDiskPotentialPD(MN3ExponentialDiskPotential):
    def __init__(self):
        MN3ExponentialDiskPotential.__init__(self, normalize=1.0, posdens=True)
        return None


class specialMN3ExponentialDiskPotentialSECH(MN3ExponentialDiskPotential):
    def __init__(self):
        MN3ExponentialDiskPotential.__init__(self, normalize=1.0, sech=True)
        return None


class BurkertPotentialNoC(BurkertPotential):
    def __init__(self):
        # Just to force not using C
        BurkertPotential.__init__(self)
        self.hasC = False
        self.hasC_dxdv = False
        return None


class oblateHernquistPotential(TriaxialHernquistPotential):
    def __init__(self):
        TriaxialHernquistPotential.__init__(self, normalize=1.0, b=1.0, c=0.2)
        return None


class oblateNFWPotential(TriaxialNFWPotential):
    def __init__(self):
        TriaxialNFWPotential.__init__(self, normalize=1.0, b=1.0, c=0.2)
        return None


class oblatenoGLNFWPotential(TriaxialNFWPotential):
    def __init__(self):
        TriaxialNFWPotential.__init__(self, normalize=1.0, b=1.0, c=0.2, glorder=None)
        return None


class oblateJaffePotential(TriaxialJaffePotential):
    def __init__(self):
        TriaxialJaffePotential.__init__(self, normalize=1.0, b=1.0, c=0.2)
        return None


class prolateHernquistPotential(TriaxialHernquistPotential):
    def __init__(self):
        TriaxialHernquistPotential.__init__(self, normalize=1.0, b=1.0, c=1.8)
        return None


class prolateNFWPotential(TriaxialNFWPotential):
    def __init__(self):
        TriaxialNFWPotential.__init__(self, normalize=1.0, b=1.0, c=1.8)
        return None


class prolateJaffePotential(TriaxialJaffePotential):
    def __init__(self):
        TriaxialJaffePotential.__init__(self, normalize=1.0, b=1.0, c=1.8)
        return None


class rotatingSpiralArmsPotential(SpiralArmsPotential):
    def __init__(self):
        SpiralArmsPotential.__init__(self, omega=1.1)


class specialSpiralArmsPotential(SpiralArmsPotential):
    def __init__(self):
        SpiralArmsPotential.__init__(
            self,
            omega=1.3,
            N=4.0,
            Cs=[8.0 / 3.0 / numpy.pi, 1.0 / 2.0, 8.0 / 15.0 / numpy.pi],
        )


class triaxialHernquistPotential(TriaxialHernquistPotential):
    def __init__(self):
        TriaxialHernquistPotential.__init__(self, normalize=1.0, b=1.4, c=0.6)
        return None


class triaxialNFWPotential(TriaxialNFWPotential):
    def __init__(self):
        TriaxialNFWPotential.__init__(self, normalize=1.0, b=0.2, c=1.8)
        return None


class triaxialJaffePotential(TriaxialJaffePotential):
    def __init__(self):
        TriaxialJaffePotential.__init__(self, normalize=1.0, b=0.4, c=0.7)
        return None


class zRotatedTriaxialNFWPotential(TriaxialNFWPotential):
    def __init__(self):
        TriaxialNFWPotential.__init__(
            self,
            normalize=1.0,
            b=1.5,
            c=0.2,
            zvec=[numpy.sin(0.5), 0.0, numpy.cos(0.5)],
        )
        return None


class yRotatedTriaxialNFWPotential(TriaxialNFWPotential):
    def __init__(self):
        TriaxialNFWPotential.__init__(self, normalize=1.0, b=1.5, c=0.2, pa=0.2)
        return None


class fullyRotatedTriaxialNFWPotential(TriaxialNFWPotential):
    def __init__(self):
        TriaxialNFWPotential.__init__(
            self,
            normalize=1.0,
            b=1.5,
            c=0.2,
            zvec=[numpy.sin(0.5), 0.0, numpy.cos(0.5)],
            pa=0.2,
        )
        return None


class fullyRotatednoGLTriaxialNFWPotential(TriaxialNFWPotential):
    def __init__(self):
        TriaxialNFWPotential.__init__(
            self,
            normalize=1.0,
            b=1.5,
            c=0.2,
            zvec=[numpy.sin(0.5), 0.0, numpy.cos(0.5)],
            pa=0.2,
            glorder=None,
        )
        return None


class triaxialLogarithmicHaloPotential(LogarithmicHaloPotential):
    def __init__(self):
        LogarithmicHaloPotential.__init__(self, normalize=1.0, b=0.7, q=0.9, core=0.5)
        return None

    def OmegaP(self):
        return 0.0


# Implementations through TwoPowerTriaxialPotential
class HernquistTwoPowerTriaxialPotential(TwoPowerTriaxialPotential):
    def __init__(self):
        TwoPowerTriaxialPotential.__init__(
            self, amp=1.0, a=5.0, alpha=1.0, beta=4.0, b=0.3, c=1.8
        )
        return None


class NFWTwoPowerTriaxialPotential(TwoPowerTriaxialPotential):
    def __init__(self):
        TwoPowerTriaxialPotential.__init__(
            self, amp=1.0, a=2.0, alpha=1.0, beta=3.0, b=1.3, c=0.8
        )
        self.isNonAxi = True  # to test planar-from-full
        return None


class JaffeTwoPowerTriaxialPotential(TwoPowerTriaxialPotential):
    def __init__(self):
        TwoPowerTriaxialPotential.__init__(
            self, amp=1.0, a=5.0, alpha=2.0, beta=4.0, b=1.3, c=1.8
        )
        return None


class testNullPotential(NullPotential):
    def normalize(self, norm):
        pass


# Other DiskSCFPotentials
class sech2DiskSCFPotential(DiskSCFPotential):
    def __init__(self):
        DiskSCFPotential.__init__(
            self,
            dens=lambda R, z: (
                numpy.exp(-3.0 * R)
                * 1.0
                / numpy.cosh(z / 2.0 * 27.0) ** 2.0
                / 4.0
                * 27.0
            ),
            Sigma={"h": 1.0 / 3.0, "type": "exp", "amp": 1.0},
            hz={"type": "sech2", "h": 1.0 / 27.0},
            a=1.0,
            N=5,
            L=5,
        )
        return None


class expwholeDiskSCFPotential(DiskSCFPotential):
    def __init__(self):
        # Add a Hernquist potential because otherwise the density near the
        # center is zero
        from galpy.potential import HernquistPotential

        hp = HernquistPotential(normalize=0.5)
        DiskSCFPotential.__init__(
            self,
            dens=lambda R, z: (
                13.5
                * numpy.exp(-0.5 / (R + 10.0**-10.0) - 3.0 * R - numpy.fabs(z) * 27.0)
                + hp.dens(R, z)
            ),
            Sigma={"h": 1.0 / 3.0, "type": "expwhole", "amp": 1.0, "Rhole": 0.5},
            hz={"type": "exp", "h": 1.0 / 27.0},
            a=1.0,
            N=5,
            L=5,
        )
        return None


# Same as above, but specify type as 'exp' and give Rhole, to make sure that
# case is handled correctly
class altExpwholeDiskSCFPotential(DiskSCFPotential):
    def __init__(self):
        # Add a Hernquist potential because otherwise the density near the
        # center is zero
        from galpy.potential import HernquistPotential

        hp = HernquistPotential(normalize=0.5)
        DiskSCFPotential.__init__(
            self,
            dens=lambda R, z: (
                13.5
                * numpy.exp(-0.5 / (R + 10.0**-10.0) - 3.0 * R - numpy.fabs(z) * 27.0)
                + hp.dens(R, z)
            ),
            Sigma={"h": 1.0 / 3.0, "type": "exp", "amp": 1.0, "Rhole": 0.5},
            hz={"type": "exp", "h": 1.0 / 27.0},
            a=1.0,
            N=5,
            L=5,
        )
        return None


def _exp_disk_profile_callables(thp):
    """dens/Sigma/hz callables shared by the nonaxi DiskSCF and
    DiskMultipoleExpansion mocks, written namespace-agnostically.

    These are USER-supplied callables. galpy traces whatever the user hands it,
    so a numpy-only lambda cannot be traced -- that is correct behaviour, not a
    galpy gap. Resolving the namespace from the argument keeps the numpy path
    byte-identical (``xp.exp`` IS ``numpy.exp`` for numpy input) while letting
    the same fixture run under ``--jit``.
    """
    from galpy.backend import get_namespace

    def dens(R, z, phi):
        xp = get_namespace(R, z)
        return 13.5 * xp.exp(-3.0 * R) * xp.exp(-27.0 * xp.abs(z)) + thp.dens(
            R, z, phi=phi
        )

    def sigma(R):
        return get_namespace(R).exp(-3.0 * R)

    def dsigmadr(R):
        return -3.0 * get_namespace(R).exp(-3.0 * R)

    def d2sigmadr2(R):
        return 9.0 * get_namespace(R).exp(-3.0 * R)

    def hz(z):
        xp = get_namespace(z)
        return 13.5 * xp.exp(-27.0 * xp.abs(z))

    def Hz(z):
        xp = get_namespace(z)
        return (xp.exp(-27.0 * xp.abs(z)) - 1.0 + 27.0 * xp.abs(z)) / 54.0

    def dHzdz(z):
        xp = get_namespace(z)
        return 0.5 * xp.sign(z) * (1.0 - xp.exp(-27.0 * xp.abs(z)))

    return dict(
        dens=dens,
        Sigma_amp=[0.5, 0.5],
        Sigma=[sigma, sigma],
        dSigmadR=[dsigmadr, dsigmadr],
        d2SigmadR2=[d2sigmadr2, d2sigmadr2],
        hz=hz,
        Hz=Hz,
        dHzdz=dHzdz,
    )


class nonaxiDiskSCFPotential(DiskSCFPotential):
    def __init__(self):
        thp = triaxialHernquistPotential()
        DiskSCFPotential.__init__(
            self,
            **_exp_disk_profile_callables(thp),
            N=5,
            L=5,
        )
        return None


# DiskMultipoleExpansionPotentials
class sech2DiskMultipoleExpansionPotential(DiskMultipoleExpansionPotential):
    def __init__(self):
        DiskMultipoleExpansionPotential.__init__(
            self,
            dens=lambda R, z: (
                numpy.exp(-3.0 * R)
                * 1.0
                / numpy.cosh(z / 2.0 * 27.0) ** 2.0
                / 4.0
                * 27.0
            ),
            Sigma={"h": 1.0 / 3.0, "type": "exp", "amp": 1.0},
            hz={"type": "sech2", "h": 1.0 / 27.0},
            L=5,
        )
        return None


class expwholeDiskMultipoleExpansionPotential(DiskMultipoleExpansionPotential):
    def __init__(self):
        # Add a Hernquist potential because otherwise the density near the
        # center is zero
        from galpy.potential import HernquistPotential

        hp = HernquistPotential(normalize=0.5)
        DiskMultipoleExpansionPotential.__init__(
            self,
            dens=lambda R, z: (
                13.5
                * numpy.exp(-0.5 / (R + 10.0**-10.0) - 3.0 * R - numpy.fabs(z) * 27.0)
                + hp.dens(R, z)
            ),
            Sigma={"h": 1.0 / 3.0, "type": "expwhole", "amp": 1.0, "Rhole": 0.5},
            hz={"type": "exp", "h": 1.0 / 27.0},
            L=5,
        )
        return None


class nonaxiDiskMultipoleExpansionPotential(DiskMultipoleExpansionPotential):
    def __init__(self):
        thp = triaxialHernquistPotential()
        DiskMultipoleExpansionPotential.__init__(
            self,
            **_exp_disk_profile_callables(thp),
            L=5,
        )
        return None


# An axisymmetric FerrersPotential
class mockAxisymmetricFerrersPotential(FerrersPotential):
    def __init__(self):
        FerrersPotential.__init__(self, normalize=1.0, b=1.0, c=0.2)
        return None


class mockInterpRZPotential(interpRZPotential):
    def __init__(self):
        interpRZPotential.__init__(
            self,
            RZPot=MWPotential,
            rgrid=(0.01, 2.1, 101),
            zgrid=(0.0, 0.26, 101),
            logR=True,
            interpPot=True,
            interpRforce=True,
            interpzforce=True,
            interpDens=True,
        )


class mockInterpRZPotentialwSecondDerivs(interpRZPotential):
    # Also interpolates the 2nd derivatives (R2deriv/z2deriv/Rzderiv; together
    # the full 3D Hessian); the grid covers the (R,z) points used by
    # test_2ndDeriv_potential (R=0.5,1,2; |z|<=0.25), so the interpolated
    # (rather than the passed-through exact) 2nd derivatives are exercised
    # against finite differences of the interpolated forces there
    def __init__(self):
        interpRZPotential.__init__(
            self,
            RZPot=MWPotential,
            rgrid=(numpy.log(0.35), numpy.log(2.5), 151),
            zgrid=(0.0, 0.3, 151),
            logR=True,
            interpPot=True,
            interpRforce=True,
            interpzforce=True,
            interpR2deriv=True,
            interpz2deriv=True,
            interpRzderiv=True,
        )


class mockSnapshotRZPotential(potential.SnapshotRZPotential):
    def __init__(self):
        # Test w/ equivalent of KeplerPotential: one mass
        kp = potential.KeplerPotential(amp=1.0)
        s = pynbody.new(star=1)
        s["mass"] = 1.0 / numpy.fabs(kp.Rforce(1.0, 0.0))  # forces vc(1,0)=1
        s["eps"] = 0.0
        potential.SnapshotRZPotential.__init__(self, s)


class mockInterpSnapshotRZPotential(potential.InterpSnapshotRZPotential):
    def __init__(self):
        # Test w/ equivalent of KeplerPotential: one mass
        kp = potential.KeplerPotential(amp=1.0)
        s = pynbody.new(star=1)
        s["mass"] = 1.0 / numpy.fabs(kp.Rforce(1.0, 0.0))  # forces vc(1,0)=1
        s["eps"] = 0.0
        potential.InterpSnapshotRZPotential.__init__(
            self,
            s,
            rgrid=(0.01, 2.0, 101),
            zgrid=(0.0, 0.3, 101),
            logR=False,
            interpPot=True,
            zsym=True,
        )


# Some special cases of 2D, non-axisymmetric potentials, to make sure they
# are covered; need 3 to capture all of the transient behavior
from galpy.potential import (
    CosmphiDiskPotential,
    DehnenBarPotential,
    EllipticalDiskPotential,
    HenonHeilesPotential,
    SteadyLogSpiralPotential,
    TransientLogSpiralPotential,
)


class mockDehnenBarPotentialT1(DehnenBarPotential):
    def __init__(self):
        DehnenBarPotential.__init__(
            self,
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            tform=0.5,
            tsteady=0.5,
            alpha=0.01,
            Af=0.04,
        )


class mockDehnenBarPotentialTm1(DehnenBarPotential):
    def __init__(self):
        DehnenBarPotential.__init__(
            self,
            omegab=1.9,
            rb=0.6,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            tform=-1.0,
            tsteady=1.01,
            alpha=0.01,
            Af=0.04,
        )


# Also one with omegab=0. to test that that works
class mockDehnenBarPotentialTm1Omega0(DehnenBarPotential):
    def __init__(self):
        DehnenBarPotential.__init__(
            self,
            omegab=0.0,
            rb=0.6,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            tform=-1.0,
            tsteady=1.01,
            alpha=0.01,
            Af=0.04,
        )


class mockDehnenBarPotentialTm5(DehnenBarPotential):
    def __init__(self):
        DehnenBarPotential.__init__(
            self,
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            tform=-5.0,
            tsteady=2.0,
            alpha=0.01,
            Af=0.04,
        )


class mockCosmphiDiskPotentialnegcp(CosmphiDiskPotential):
    def __init__(self):
        CosmphiDiskPotential.__init__(
            self,
            amp=1.0,
            phib=25.0 * numpy.pi / 180.0,
            p=1.0,
            phio=0.01,
            m=1.0,
            rb=0.9,
            cp=-0.05,
            sp=0.05,
        )


class mockCosmphiDiskPotentialnegp(CosmphiDiskPotential):
    def __init__(self):
        CosmphiDiskPotential.__init__(
            self,
            amp=1.0,
            phib=25.0 * numpy.pi / 180.0,
            p=-1.0,
            phio=0.01,
            m=1.0,
            cp=-0.05,
            sp=0.05,
        )


class mockEllipticalDiskPotentialT1(EllipticalDiskPotential):
    def __init__(self):
        EllipticalDiskPotential.__init__(
            self,
            amp=1.0,
            phib=25.0 * numpy.pi / 180.0,
            p=1.0,
            twophio=0.02,
            tform=0.5,
            tsteady=1.0,
            cp=0.05,
            sp=0.05,
        )


class mockEllipticalDiskPotentialTm1(EllipticalDiskPotential):
    def __init__(self):
        EllipticalDiskPotential.__init__(
            self,
            amp=1.0,
            phib=25.0 * numpy.pi / 180.0,
            p=1.0,
            twophio=0.02,
            tform=-1.0,
            tsteady=None,
            cp=-0.05,
            sp=0.05,
        )


class mockEllipticalDiskPotentialTm5(EllipticalDiskPotential):
    def __init__(self):
        EllipticalDiskPotential.__init__(
            self,
            amp=1.0,
            phib=25.0 * numpy.pi / 180.0,
            p=1.0,
            twophio=0.02,
            tform=-5.0,
            tsteady=-1.0,
            cp=-0.05,
            sp=0.05,
        )


class mockSteadyLogSpiralPotentialT1(SteadyLogSpiralPotential):
    def __init__(self):
        SteadyLogSpiralPotential.__init__(
            self,
            amp=1.0,
            omegas=0.65,
            A=-0.035,
            m=2,
            gamma=numpy.pi / 4.0,
            p=-0.3,
            tform=0.5,
            tsteady=1.0,
        )


class mockSteadyLogSpiralPotentialTm1(SteadyLogSpiralPotential):
    def __init__(self):
        SteadyLogSpiralPotential.__init__(
            self,
            amp=1.0,
            omegas=0.65,
            A=-0.035,
            m=2,
            gamma=numpy.pi / 4.0,
            p=-0.3,
            tform=-1.0,
            tsteady=None,
        )


# Also one with omegab=0. to test that that works
class mockSteadyLogSpiralPotentialTm1Omega0(SteadyLogSpiralPotential):
    def __init__(self):
        SteadyLogSpiralPotential.__init__(
            self,
            amp=1.0,
            omegas=0.0,
            A=-0.035,
            m=2,
            gamma=numpy.pi / 4.0,
            p=-0.3,
            tform=-1.0,
            tsteady=None,
        )


class mockSteadyLogSpiralPotentialTm5(SteadyLogSpiralPotential):
    def __init__(self):
        SteadyLogSpiralPotential.__init__(
            self,
            amp=1.0,
            omegas=0.65,
            A=-0.035,
            m=2,
            gamma=numpy.pi / 4.0,
            p=-0.3,
            tform=-1.0,
            tsteady=-5.0,
        )


class mockTransientLogSpiralPotential(TransientLogSpiralPotential):
    def __init__(self):
        TransientLogSpiralPotential.__init__(
            self, amp=1.0, omegas=0.65, A=-0.035, m=2, gamma=numpy.pi / 4.0, p=-0.3
        )


##Potentials used for mock SCF
def rho_Zeeuw(R, z=0.0, phi=0.0, a=1.0):
    r, theta, phi = coords.cyl_to_spher(R, z, phi)
    return 3.0 / (4 * numpy.pi) * numpy.power((a + r), -4.0) * a


def axi_density1(R, z=0, phi=0.0):
    r, theta, phi = coords.cyl_to_spher(R, z, phi)
    h = potential.HernquistPotential()
    return h.dens(R, z, phi) * (1 + numpy.cos(theta) + numpy.cos(theta) ** 2.0)


def axi_density2(R, z=0, phi=0.0):
    r, theta, phi = coords.cyl_to_spher(R, z, phi)
    return rho_Zeeuw(R, z, phi) * (1 + numpy.cos(theta) + numpy.cos(theta) ** 2)


def scf_density(R, z=0, phi=0.0):
    eps = 0.1
    return axi_density2(R, z, phi) * (1 + eps * (numpy.cos(phi) + numpy.sin(phi)))


##Mock SCF class
class mockSCFZeeuwPotential(potential.SCFPotential):
    def __init__(self):
        Acos, Asin = potential.scf_compute_coeffs_spherical(rho_Zeeuw, 2)
        potential.SCFPotential.__init__(self, amp=1.0, Acos=Acos, Asin=Asin)


class mockSCFNFWPotential(potential.SCFPotential):
    def __init__(self):
        nfw = potential.NFWPotential()
        Acos, Asin = potential.scf_compute_coeffs_spherical(nfw.dens, 10)
        potential.SCFPotential.__init__(self, amp=1.0, Acos=Acos, Asin=Asin)


class mockSCFAxiDensity1Potential(potential.SCFPotential):
    def __init__(self):
        Acos, Asin = potential.scf_compute_coeffs_axi(axi_density1, 10, 2)
        potential.SCFPotential.__init__(self, amp=1.0, Acos=Acos, Asin=Asin)


class mockSCFAxiDensity2Potential(potential.SCFPotential):
    def __init__(self):
        Acos, Asin = potential.scf_compute_coeffs_axi(axi_density2, 10, 2)
        potential.SCFPotential.__init__(self, amp=1.0, Acos=Acos, Asin=Asin)


class mockSCFDensityPotential(potential.SCFPotential):
    def __init__(self):
        Acos, Asin = potential.scf_compute_coeffs(scf_density, 10, 10, phi_order=30)
        potential.SCFPotential.__init__(self, amp=1.0, Acos=Acos, Asin=Asin)


##Mock MultipoleExpansionPotential classes
class mockMultipoleExpansionSphericalPotential(potential.MultipoleExpansionPotential):
    def __init__(self):
        hp = potential.HernquistPotential(amp=2.0, a=1.0)
        temp = potential.MultipoleExpansionPotential.from_density(
            dens=hp,
            symmetry="spherical",
            rgrid=numpy.geomspace(1e-3, 50, 401),
        )
        potential.MultipoleExpansionPotential.__init__(
            self,
            rho_cos_splines=temp._rho_cos_splines,
            rho_sin_splines=temp._rho_sin_splines,
            rgrid=temp._rgrid,
        )


class mockMultipoleExpansionAxiPotential(potential.MultipoleExpansionPotential):
    def __init__(self):
        temp = potential.MultipoleExpansionPotential.from_density(
            dens=axi_density2,
            L=10,
            symmetry="axisymmetric",
            rgrid=numpy.geomspace(1e-3, 50, 401),
        )
        potential.MultipoleExpansionPotential.__init__(
            self,
            rho_cos_splines=temp._rho_cos_splines,
            rho_sin_splines=temp._rho_sin_splines,
            rgrid=temp._rgrid,
        )


class mockMultipoleExpansionPotential(potential.MultipoleExpansionPotential):
    def __init__(self):
        temp = potential.MultipoleExpansionPotential.from_density(
            dens=scf_density,
            L=10,
            phi_order=30,
            rgrid=numpy.geomspace(1e-3, 50, 401),
        )
        potential.MultipoleExpansionPotential.__init__(
            self,
            rho_cos_splines=temp._rho_cos_splines,
            rho_sin_splines=temp._rho_sin_splines,
            rgrid=temp._rgrid,
        )


# A multipole expansion potential with a limited grid, to test radial extrapolation
class mockMultipoleExpansionLimitedGridPotential(potential.MultipoleExpansionPotential):
    def __init__(self):
        hp = potential.HernquistPotential(amp=2.0, a=1.0)
        temp = potential.MultipoleExpansionPotential.from_density(
            dens=lambda R, z: hp.dens(R, z) * (1 + 1e-8 * z**2.0),
            symmetry="axisymmetric",
            L=10,
            rgrid=numpy.geomspace(0.1, 1.245, 201),
        )
        potential.MultipoleExpansionPotential.__init__(
            self,
            rho_cos_splines=temp._rho_cos_splines,
            rho_sin_splines=temp._rho_sin_splines,
            rgrid=temp._rgrid,
        )
        # Hack to end up with a very limited grid, but still a reasonable potential
        self._rgrid = numpy.geomspace(0.98, 1.245, 201)


##Mock time-dependent MultipoleExpansionPotential classes
class mockTimeDependentMultipoleExpansionPotential(
    potential.MultipoleExpansionPotential
):
    def __init__(self):
        omega = 1.3
        hp = potential.HernquistPotential(amp=2.0, a=1.0)
        temp = potential.MultipoleExpansionPotential.from_density(
            dens=lambda R, z, phi, t=0.0: (
                hp.dens(R, z, use_physical=False)
                * (1 + 0.1 * numpy.cos(phi + omega * t))
            ),
            L=6,
            rgrid=numpy.geomspace(1e-3, 50, 201),
            tgrid=numpy.linspace(0, 300, 76),
        )
        potential.MultipoleExpansionPotential.__init__(
            self,
            rho_cos_splines=temp._rho_cos_funcs,
            rho_sin_splines=temp._rho_sin_funcs,
            rgrid=temp._rgrid,
            tgrid=temp._tgrid,
        )


class mockTDMultipoleExpansionLimitedGridPotential(
    potential.MultipoleExpansionPotential
):
    """Time-dep multipole with a limited grid, to test below/above grid C paths."""

    def __init__(self):
        hp = potential.HernquistPotential(amp=2.0, a=1.0)
        temp = potential.MultipoleExpansionPotential.from_density(
            dens=lambda R, z, phi, t=0.0: (
                hp.dens(R, z, use_physical=False)
                * (1 + 1e-8 * numpy.cos(phi))
                * (1 + 1e-8 * t)
            ),
            L=3,
            rgrid=numpy.geomspace(0.1, 1.245, 101),
            tgrid=numpy.linspace(0, 300, 11),
        )
        potential.MultipoleExpansionPotential.__init__(
            self,
            rho_cos_splines=temp._rho_cos_funcs,
            rho_sin_splines=temp._rho_sin_funcs,
            rgrid=temp._rgrid,
            tgrid=temp._tgrid,
        )
        # Hack to end up with a very limited grid
        self._rgrid = numpy.geomspace(0.98, 1.245, 101)


# Test interpSphericalPotential
class mockInterpSphericalPotential(potential.interpSphericalPotential):
    def __init__(self):
        hp = potential.HomogeneousSpherePotential(normalize=1.0, R=1.1)
        potential.interpSphericalPotential.__init__(
            self, rforce=hp, rgrid=numpy.linspace(0.0, 1.1, 201)
        )


class mockInterpSphericalPotentialwForce(potential.interpSphericalPotential):
    def __init__(self):
        hp = potential.HomogeneousSpherePotential(normalize=1.0, R=1.1)
        potential.interpSphericalPotential.__init__(
            self,
            rforce=lambda r: hp.Rforce(r, 0.0),
            Phi0=hp(0.0, 0.0),
            rgrid=numpy.linspace(0.0, 1.1, 201),
        )


# Class to test potentials given as lists, st we can use their methods as class.
from galpy.potential import (
    Potential,
    _isNonAxi,
    evaluateDensities,
    evaluatephitorques,
    evaluatephizderivs,
    evaluateplanarphitorques,
    evaluateplanarPotentials,
    evaluateplanarR2derivs,
    evaluateplanarRforces,
    evaluatePotentials,
    evaluateR2derivs,
    evaluateRforces,
    evaluateRzderivs,
    evaluateSurfaceDensities,
    evaluatez2derivs,
    evaluatezforces,
    planarPotential,
)


class testMWPotential(Potential):
    """Initialize with potential in natural units"""

    def __init__(self, potlist=MWPotential):
        self._potlist = (
            potential.CompositePotential(potlist)
            if not isinstance(potlist, potential.CompositePotential)
            else potlist
        )
        Potential.__init__(self, amp=1.0)
        self.isNonAxi = self._potlist.isNonAxi
        # Mock wraps migrated members but evaluates them through the public API,
        # so it is backend-compatible iff every component is; derive the gate
        # flag from the component list so coerce_coords fires at the boundary.
        from galpy.potential import _check_backend_compatible

        self._backend_compatible = _check_backend_compatible(list(self._potlist))
        return None

    def _evaluate(self, R, z, phi=0, t=0, dR=0, dphi=0):
        return evaluatePotentials(self._potlist, R, z, phi=phi, t=t, dR=dR, dphi=dphi)

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        return evaluateRforces(self._potlist, R, z, phi=phi, t=t)

    def _phitorque(self, R, z, phi=0.0, t=0.0):
        return evaluatephitorques(self._potlist, R, z, phi=phi, t=t)

    def _zforce(self, R, z, phi=0.0, t=0.0):
        return evaluatezforces(self._potlist, R, z, phi=phi, t=t)

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        return evaluateR2derivs(self._potlist, R, z, phi=phi, t=t)

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        return evaluatez2derivs(self._potlist, R, z, phi=phi, t=t)

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        return evaluateRzderivs(self._potlist, R, z, phi=phi, t=t)

    def _phi2deriv(self, R, z, phi=0.0, t=0.0):
        return evaluatePotentials(self._potlist, R, z, phi=phi, t=t, dphi=2)

    def _Rphideriv(self, R, z, phi=0.0, t=0.0):
        return evaluatePotentials(self._potlist, R, z, phi=phi, t=t, dR=1, dphi=1)

    def _phizderiv(self, R, z, phi=0.0, t=0.0):
        return evaluatephizderivs(self._potlist, R, z, phi=phi, t=t)

    def _dens(self, R, z, phi=0.0, t=0.0, forcepoisson=False):
        return evaluateDensities(
            self._potlist, R, z, phi=phi, t=t, forcepoisson=forcepoisson
        )

    def _surfdens(self, R, z, phi=0.0, t=0.0, forcepoisson=False):
        return evaluateSurfaceDensities(
            self._potlist, R, z, phi=phi, t=t, forcepoisson=forcepoisson
        )

    def _surfdens_poisson(self, R, z, phi=0.0, t=0.0):
        # Completes the delegation: Potential.surfdens(forcepoisson=True) raises
        # before it reaches _surfdens above, so without this the Poisson route
        # would integrate at THIS object's mid-plane (0) instead of at each
        # component's own -- wrong for a displaced or tilted component.
        return evaluateSurfaceDensities(
            self._potlist, R, z, phi=phi, t=t, forcepoisson=True
        )

    def vcirc(self, R):
        return potential.vcirc(self._potlist, R)

    def normalize(self, norm, t=0.0):
        self._amp = norm

    def OmegaP(self):
        return 1.0


# Class to test lists of planarPotentials
class testplanarMWPotential(planarPotential):
    """Initialize with potential in natural units"""

    def __init__(self, potlist=MWPotential):
        self._potlist = [p.toPlanar() for p in potlist if isinstance(p, Potential)]
        self._potlist.extend([p for p in potlist if isinstance(p, planarPotential)])
        self._potlist = potential.planarCompositePotential(self._potlist)
        planarPotential.__init__(self, amp=1.0)
        self.isNonAxi = _isNonAxi(self._potlist)
        # Derive the backend-compat gate from the (migrated) source potentials;
        # toPlanar() wrappers re-enter the public coercing API, so backend
        # compatibility is that of the underlying 3D/planar members in potlist.
        from galpy.potential import _check_backend_compatible

        self._backend_compatible = _check_backend_compatible(list(potlist))
        return None

    def _evaluate(self, R, phi=0, t=0, dR=0, dphi=0):
        return evaluateplanarPotentials(self._potlist, R, phi=phi, t=t)

    def _Rforce(self, R, phi=0.0, t=0.0):
        return evaluateplanarRforces(self._potlist, R, phi=phi, t=t)

    def _phitorque(self, R, phi=0.0, t=0.0):
        return evaluateplanarphitorques(self._potlist, R, phi=phi, t=t)

    def _R2deriv(self, R, phi=0.0, t=0.0):
        return evaluateplanarR2derivs(self._potlist, R, phi=phi, t=t)

    def _phi2deriv(self, R, phi=0.0, t=0.0):
        return evaluateplanarPotentials(self._potlist, R, phi=phi, t=t, dphi=2)

    def _Rphideriv(self, R, phi=0.0, t=0.0):
        return evaluateplanarPotentials(self._potlist, R, phi=phi, t=t, dR=1, dphi=1)

    def vcirc(self, R):
        return potential.vcirc(self._potlist, R)

    def normalize(self, norm, t=0.0):
        self._amp = norm

    def OmegaP(self):
        return 1.0


class mockFlatEllipticalDiskPotential(testplanarMWPotential):
    def __init__(self):
        testplanarMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.EllipticalDiskPotential(
                    phib=numpy.pi / 2.0,
                    p=0.0,
                    tform=None,
                    tsteady=None,
                    twophio=14.0 / 220.0,
                ),
            ],
        )

    def OmegaP(self):
        return 0.0


class mockSlowFlatEllipticalDiskPotential(testplanarMWPotential):
    def __init__(self):
        testplanarMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.EllipticalDiskPotential(
                    phib=numpy.pi / 2.0,
                    p=0.0,
                    twophio=14.0 / 220.0,
                    tform=1.0,
                    tsteady=250.0,
                ),
            ],
        )

    def OmegaP(self):
        return 0.0


class mockFlatLopsidedDiskPotential(testplanarMWPotential):
    def __init__(self):
        testplanarMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.LopsidedDiskPotential(
                    phib=numpy.pi / 2.0, p=0.0, phio=10.0 / 220.0
                ),
            ],
        )

    def OmegaP(self):
        return 0.0


class mockFlatCosmphiDiskPotential(testplanarMWPotential):
    def __init__(self):
        testplanarMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.CosmphiDiskPotential(
                    phib=numpy.pi / 2.0, p=0.0, phio=10.0 / 220.0
                ),
            ],
        )

    def OmegaP(self):
        return 0.0


class mockFlatCosmphiDiskwBreakPotential(testplanarMWPotential):
    def __init__(self):
        testplanarMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.CosmphiDiskPotential(
                    phib=numpy.pi / 2.0, p=0.0, phio=10.0 / 220.0, rb=0.99, m=6
                ),
            ],
        )

    def OmegaP(self):
        return 0.0


class mockFlatDehnenBarPotential(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.DehnenBarPotential(),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class mockSlowFlatDehnenBarPotential(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.DehnenBarPotential(tform=1.0, tsteady=250.0, rolr=2.5),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class mockFlatSoftenedNeedleBarPotential(testMWPotential):
    # Realistic configuration of the softened-needle bar: a rotating
    # bar-strength perturbation (default amp -> ~2.6% of the radial force at
    # R=1) on a flat-rotation-curve halo, following the mockFlatDehnenBar
    # idiom. (The BARE normalized needle bar -- the entire rotation curve from
    # a fast-rotating needle -- makes the fixed test_liouville_planar orbit
    # strongly chaotic, so |det M - 1| saturates at the double-precision
    # cancellation floor for every integrator; see test_liouville_planar.)
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.SoftenedNeedleBarPotential(),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class mockFlatSteadyLogSpiralPotential(testplanarMWPotential):
    def __init__(self):
        testplanarMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.SteadyLogSpiralPotential(),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class mockSlowFlatSteadyLogSpiralPotential(testplanarMWPotential):
    def __init__(self):
        testplanarMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.SteadyLogSpiralPotential(tform=0.1, tsteady=25.0),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class mockFlatTransientLogSpiralPotential(testplanarMWPotential):
    def __init__(self):
        testplanarMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.TransientLogSpiralPotential(to=-10.0),
            ],
        )  # this way, it's basically a steady spiral

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class mockFlatActiveTransientLogSpiralPotential(testplanarMWPotential):
    # Transient spiral whose Gaussian envelope peaks INSIDE the
    # test_liouville_planar integration window [0, 28] (the plain
    # mockFlatTransientLogSpiralPotential peaks at to=-10, so its perturbation
    # is ~exp(-50) there and the test would be vacuous for the spiral Hessian)
    def __init__(self):
        testplanarMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.TransientLogSpiralPotential(to=14.0, sigma=4.0),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class mockFlatSpiralArmsPotential(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.SpiralArmsPotential(),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class mockRotatingFlatSpiralArmsPotential(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.SpiralArmsPotential(omega=1.3),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class mockSpecialRotatingFlatSpiralArmsPotential(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                potential.SpiralArmsPotential(
                    omega=1.3, N=4, Cs=[8 / 3 / numpy.pi, 1 / 2, 8 / 15 / numpy.pi]
                ),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


# Class to test lists of linearPotentials
from galpy.potential import (
    RZToverticalPotential,
    evaluatelinearForces,
    evaluatelinearPotentials,
    linearPotential,
)


class testlinearMWPotential(linearPotential):
    """Initialize with potential in natural units"""

    def __init__(self, potlist=MWPotential):
        self._potlist = RZToverticalPotential(potlist, 1.0)
        linearPotential.__init__(self, amp=1.0)
        return None

    def _evaluate(self, R, phi=0, t=0, dR=0, dphi=0):
        return evaluatelinearPotentials(self._potlist, R, t=t)

    def _force(self, R, t=0.0):
        return evaluatelinearForces(self._potlist, R, t=t)

    def normalize(self, norm, t=0.0):
        self._amp = norm


class mockCombLinearPotential(testlinearMWPotential):
    def __init__(self):
        testlinearMWPotential.__init__(
            self,
            potlist=potential.MWPotential[0].toVertical(1.0)
            + potential.MWPotential[1].toVertical(1.0)
            + potential.MWPotential[2].toVertical(1.0),
        )


class mockSimpleLinearPotential(testlinearMWPotential):
    def __init__(self):
        testlinearMWPotential.__init__(
            self,
            potlist=potential.MiyamotoNagaiPotential(normalize=1.0).toVertical(1.0),
        )


from galpy.potential import PlummerPotential


class mockMovingObjectPotential(testMWPotential):
    def __init__(self, rc=0.75, maxt=1.0, nt=50):
        from galpy.orbit import Orbit

        self._rc = rc
        o1 = Orbit([self._rc, 0.0, 1.0, 0.0, 0.0, 0.0])
        o2 = Orbit([self._rc, 0.0, 1.0, 0.0, 0.0, numpy.pi])
        lp = potential.LogarithmicHaloPotential(normalize=1.0)
        times = numpy.linspace(0.0, maxt, nt)
        o1.integrate(times, lp, method="dopr54_c")
        o2.integrate(times, lp, method="dopr54_c")
        self._o1p = potential.MovingObjectPotential(o1)
        self._o2p = potential.MovingObjectPotential(o2)
        testMWPotential.__init__(self, [self._o1p, self._o2p])
        self.isNonAxi = True
        return None

    def phi2deriv(self, R, z, phi=0.0, t=0.0):
        raise AttributeError

    def OmegaP(self):
        return 1.0 / self._rc


class mockMovingObjectPotentialExplPlummer(testMWPotential):
    def __init__(self, rc=0.75, maxt=1.0, nt=50):
        from galpy.orbit import Orbit

        self._rc = rc
        o1 = Orbit([self._rc, 0.0, 1.0, 0.0, 0.0, 0.0])
        o2 = Orbit([self._rc, 0.0, 1.0, 0.0, 0.0, numpy.pi])
        lp = potential.LogarithmicHaloPotential(normalize=1.0)
        times = numpy.linspace(0.0, maxt, nt)
        o1.integrate(times, lp, method="dopr54_c")
        o2.integrate(times, lp, method="dopr54_c")
        oplum = potential.PlummerPotential(amp=0.06, b=0.01)
        self._o1p = potential.MovingObjectPotential(o1, pot=oplum)
        self._o2p = potential.MovingObjectPotential(o2, pot=oplum)
        testMWPotential.__init__(self, [self._o1p, self._o2p])
        self.isNonAxi = True
        return None

    def phi2deriv(self, R, z, phi=0.0, t=0.0):
        raise AttributeError

    def OmegaP(self):
        return 1.0 / self._rc


class mockMovingObjectNonAxiPotential(testMWPotential):
    # a non-axisymmetric (SCF) potential moving along an orbit (the general
    # path of MovingObjectPotential)
    def __init__(self, rc=0.75):
        from galpy.orbit import Orbit

        self._rc = rc
        o = Orbit([self._rc, 0.0, 1.0, 0.1, 0.05, 0.0])
        o.integrate(
            numpy.linspace(-1.0, 1.0, 51),
            potential.LogarithmicHaloPotential(normalize=1.0),
            method="dopr54_c",
        )
        A = numpy.zeros((2, 3, 3))
        A[0, 0, 0] = 1.0
        A[0, 2, 2] = 0.1
        A[0, 2, 1] = 0.03
        A[1, 1, 0] = 0.02
        self._op = potential.MovingObjectPotential(
            o, pot=potential.SCFPotential(amp=0.06, Acos=A, Asin=0.5 * A, a=0.1)
        )
        testMWPotential.__init__(self, [self._op])
        self.isNonAxi = True
        return None

    def OmegaP(self):
        return 1.0 / self._rc


class mockMovingObjectLongIntPotential(mockMovingObjectPotential):
    def __init__(self, rc=0.75):
        mockMovingObjectPotential.__init__(self, rc=rc, maxt=15.0, nt=3001)
        return None


# Classes to test wrappers
from galpy.potential import (
    AdiabaticContractionWrapperPotential,
    CorotatingRotationWrapperPotential,
    DehnenSmoothWrapperPotential,
    GaussianAmplitudeWrapperPotential,
    KuzminLikeWrapperPotential,
    OblateStaeckelWrapperPotential,
    RotateAndTiltWrapperPotential,
    SolidBodyRotationWrapperPotential,
    TimeDependentAmplitudeWrapperPotential,
)
from galpy.potential.WrapperPotential import parentWrapperPotential


class DehnenSmoothDehnenBarPotential(DehnenSmoothWrapperPotential):
    # This wrapped potential should be the same as the default DehnenBar
    # for t > -99
    #
    # Need to use __new__ because new Wrappers are created using __new__
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        dpn = DehnenBarPotential(tform=-100.0, tsteady=1.0)  # on after t=-99
        return DehnenSmoothWrapperPotential.__new__(
            cls, amp=1.0, pot=dpn, tform=-4.0 * 2.0 * numpy.pi / dpn.OmegaP()
        )


# Additional DehnenSmooth instances to catch all smoothing cases
class mockDehnenSmoothBarPotentialT1(DehnenSmoothWrapperPotential):
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        dpn = DehnenBarPotential(
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            alpha=0.01,
            Af=0.04,
            tform=-99.0,
            tsteady=1.0,
        )
        return DehnenSmoothWrapperPotential.__new__(
            cls,
            amp=1.0,
            pot=dpn,  #                               tform=-4.*2.*numpy.pi/dpn.OmegaP())
            tform=0.5,
            tsteady=0.5,
        )


class mockDehnenSmoothBarPotentialTm1(DehnenSmoothWrapperPotential):
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        dpn = DehnenBarPotential(
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            alpha=0.01,
            Af=0.04,
            tform=-99.0,
            tsteady=1.0,
        )
        return DehnenSmoothWrapperPotential.__new__(
            cls, amp=1.0, pot=dpn, tform=-1.0, tsteady=1.01
        )


class mockDehnenSmoothBarPotentialTm5(DehnenSmoothWrapperPotential):
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        dpn = DehnenBarPotential(
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            alpha=0.01,
            Af=0.04,
            tform=-99.0,
            tsteady=1.0,
        )
        return DehnenSmoothWrapperPotential.__new__(
            cls, amp=1.0, pot=dpn, tform=-5.0, tsteady=2.0
        )


class mockDehnenSmoothBarPotentialDecay(DehnenSmoothWrapperPotential):
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        dpn = DehnenBarPotential(
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            alpha=0.01,
            Af=0.04,
            tform=-99.0,
            tsteady=1.0,
        )
        return DehnenSmoothWrapperPotential.__new__(
            cls,
            amp=1.0,
            pot=dpn,  #                               tform=-4.*2.*numpy.pi/dpn.OmegaP())
            tform=-0.5,
            tsteady=1.0,
            decay=True,
        )


class mockFlatDehnenSmoothBarPotential(testMWPotential):
    def __init__(self):
        dpn = DehnenBarPotential(
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            alpha=0.01,
            Af=0.04,
            tform=-99.0,
            tsteady=1.0,
        )
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                DehnenSmoothWrapperPotential(
                    amp=1.0,
                    pot=dpn,
                    tform=-4.0 * 2.0 * numpy.pi / dpn.OmegaP(),
                    tsteady=2.0 * 2 * numpy.pi / dpn.OmegaP(),
                ),
            ],
        )

    def OmegaP(self):
        return self._potlist[1]._pot.OmegaP()


class mockSlowFlatDehnenSmoothBarPotential(testMWPotential):
    def __init__(self):
        dpn = DehnenBarPotential(
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            alpha=0.01,
            Af=0.04,
            tform=-99.0,
            tsteady=1.0,
        )
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                DehnenSmoothWrapperPotential(
                    amp=1.0, pot=dpn, tform=0.1, tsteady=500.0
                ),
            ],
        )

    def OmegaP(self):
        return self._potlist[1]._pot.OmegaP()


class mockSlowFlatDecayingDehnenSmoothBarPotential(testMWPotential):
    def __init__(self):
        dpn = DehnenBarPotential(
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            alpha=0.01,
            Af=0.04,
            tform=-99.0,
            tsteady=1.0,
        )
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                DehnenSmoothWrapperPotential(
                    amp=1.0, pot=dpn, tform=-250.0, tsteady=500.0, decay=True
                ),
            ],
        )

    def OmegaP(self):
        return self._potlist[1]._pot.OmegaP()


# A DehnenSmoothWrappered version of LogarithmicHaloPotential for simple aAtest
class mockSmoothedLogarithmicHaloPotential(DehnenSmoothWrapperPotential):
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        return DehnenSmoothWrapperPotential.__new__(
            cls,
            amp=1.0,
            pot=potential.LogarithmicHaloPotential(normalize=1.0),
            tform=-1.0,
            tsteady=0.5,
        )


# SolidBodyWrapperPotential
class SolidBodyRotationSpiralArmsPotential(SolidBodyRotationWrapperPotential):
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        spn = potential.SpiralArmsPotential(omega=0.0, phi_ref=0.0)
        return SolidBodyRotationWrapperPotential.__new__(
            cls, amp=1.0, pot=spn.toPlanar(), omega=1.1, pa=0.4
        )


class mockFlatSolidBodyRotationSpiralArmsPotential(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                SolidBodyRotationWrapperPotential(
                    amp=1.0, pot=potential.SpiralArmsPotential(), omega=1.3
                ),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class mockFlatSolidBodyRotationMultipoleExpansionPotential(testMWPotential):
    def __init__(self):
        omega = 1.3
        hp = potential.HernquistPotential(amp=0.02, a=1.0)
        tdep_mp = potential.MultipoleExpansionPotential.from_density(
            dens=lambda R, z, phi, t=0.0: (
                hp.dens(R, z, use_physical=False)
                * (1 + 0.5 * numpy.cos(phi + omega * t))
            ),
            L=4,
            rgrid=numpy.geomspace(1e-3, 50, 101),
            tgrid=numpy.linspace(0, 300, 41),
        )
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                tdep_mp,
            ],
        )

    def OmegaP(self):
        return 1.3


class mockFlatWeaklyTDMultipoleExpansionPotential(testMWPotential):
    """Weakly time-dependent rotating multipole (epsilon=1e-4).

    Should conserve the Jacobi integral to nearly the same level as a static
    potential conserves energy, confirming that the C time-reconstruction is
    not introducing significant error.
    """

    def __init__(self):
        omega = 1.3
        epsilon = 1e-4
        hp = potential.HernquistPotential(amp=0.02, a=1.0)
        tdep_mp = potential.MultipoleExpansionPotential.from_density(
            dens=lambda R, z, phi, t=0.0: (
                hp.dens(R, z, use_physical=False)
                * (1 + epsilon * numpy.cos(phi + omega * t))
            ),
            L=4,
            rgrid=numpy.geomspace(1e-3, 50, 101),
            tgrid=numpy.linspace(0, 300, 41),
        )
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                tdep_mp,
            ],
        )

    def OmegaP(self):
        return 1.3


class mockFlatWeaklyTDNonaxiM3MultipoleExpansionPotential(testMWPotential):
    """Weakly time-dep, non-axi L=3 (M=3) multipole for actionAngle/liouville tests.

    Exercises the Chebyshev cos/sin recurrence for mm>=2 and the time-dep
    non-axi potential/force/2nd-deriv C paths.
    """

    def __init__(self):
        omega = 1.3
        epsilon = 1e-4
        hp = potential.HernquistPotential(amp=0.02, a=1.0)
        tdep_mp = potential.MultipoleExpansionPotential.from_density(
            dens=lambda R, z, phi, t=0.0: (
                hp.dens(R, z, use_physical=False)
                * (1 + epsilon * numpy.cos(phi + omega * t))
            ),
            L=3,
            rgrid=numpy.geomspace(1e-3, 50, 51),
            tgrid=numpy.linspace(0, 300, 11),
        )
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                tdep_mp,
            ],
        )

    def OmegaP(self):
        return 1.3


class mockFlatWeaklyTDNonaxiM3SCFPotential(testMWPotential):
    """Weakly time-dep, non-axi L=3 (M=3) SCF for actionAngle/orbit/liouville tests.

    The SCFPotential analogue of mockFlatWeaklyTDNonaxiM3MultipoleExpansionPotential:
    exercises the time-dependent non-axi SCF potential/force/2nd-deriv C paths, with
    a weakly time-dependent (epsilon=1e-4) rotating (omega=1.3) perturbation so the
    Jacobi integral is conserved during C orbit integration.
    """

    def __init__(self):
        omega = 1.3
        epsilon = 1e-4
        hp = potential.HernquistPotential(amp=0.02, a=1.0)
        tdep_scf = potential.SCFPotential.from_density(
            dens=lambda R, z, phi, t=0.0: (
                hp.dens(R, z, use_physical=False)
                * (1 + epsilon * numpy.cos(phi + omega * t))
            ),
            N=10,
            L=3,
            symmetry=None,
            tgrid=numpy.linspace(0, 300, 11),
        )
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                tdep_scf,
            ],
        )

    def OmegaP(self):
        return 1.3


# Special case to test handling of pure planarWrapper, not necessary for new wrappers
class mockFlatSolidBodyRotationPlanarSpiralArmsPotential(testplanarMWPotential):
    def __init__(self):
        testplanarMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0).toPlanar(),
                SolidBodyRotationWrapperPotential(
                    amp=1.0, pot=potential.SpiralArmsPotential().toPlanar(), omega=1.3
                ),
            ],
        )

    def OmegaP(self):
        return self._potlist[1].OmegaP()


class testorbitHenonHeilesPotential(testplanarMWPotential):
    # Need this class, bc orbit tests skip potentials that do not have
    # .normalize, and HenonHeiles as a non-axi planarPotential instance
    # does not
    def __init__(self):
        testplanarMWPotential.__init__(self, potlist=[HenonHeilesPotential(amp=1.0)])

    def OmegaP(self):
        # Non-axi, so need to set this to zero for Jacobi
        return 0.0


class KuzminOblateStaeckelWrapperPotential(OblateStaeckelWrapperPotential):
    # Kuzmin-wrapped-as-oblate-staeckel = Kuzmin!
    #
    # Need to use __new__ because new Wrappers are created using __new__
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        kzp = potential.KuzminDiskPotential(normalize=1.0, a=2.0)
        return OblateStaeckelWrapperPotential.__new__(
            cls, amp=1.0, pot=kzp, delta=2.0, u0=1.0
        )


class KuzminKutuzovOblateStaeckelWrapperPotential(OblateStaeckelWrapperPotential):
    # Kuzmin-wrapped-as-oblate-staeckel = Kuzmin!
    #
    # Need to use __new__ because new Wrappers are created using __new__
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        kzp = potential.KuzminKutuzovStaeckelPotential(normalize=1.0, ac=2.0, Delta=3.0)
        return OblateStaeckelWrapperPotential.__new__(
            cls, amp=1.0, pot=kzp, delta=3.0, u0=1.0
        )


# Test CylindricallySeparablePotentialWrapper
class MWP14CylindricallySeparablePotentialWrapper(
    potential.CylindricallySeparablePotentialWrapper
):
    # Need to use __new__ because new Wrappers are created using __new__
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        return potential.CylindricallySeparablePotentialWrapper.__new__(
            cls,
            amp=1.0,
            pot=potential.MWPotential2014,
            Rp=0.9,
        )


# CorotatingWrapperPotential
class CorotatingRotationSpiralArmsPotential(CorotatingRotationWrapperPotential):
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        spn = potential.SpiralArmsPotential(omega=0.0, phi_ref=0.0)
        return CorotatingRotationWrapperPotential.__new__(
            cls, amp=1.0, pot=spn.toPlanar(), vpo=1.1, beta=-0.2, pa=0.4, to=3.0
        )


class CorotatingRotation3DSpiralArmsPotential(CorotatingRotationWrapperPotential):
    # 3D version of CorotatingRotationSpiralArmsPotential above (wraps the FULL
    # 3D SpiralArms rather than its planar reduction): unit-FD-checks ALL six
    # cylindrical 2nd derivatives of the R-dependent phi-shift chain rule
    # against the forces -- in particular the Rzderiv cross term
    # -(ds/dR) d2Phi_w/dz/dphi', which only exists in 3D. to=3.0 makes t-to
    # nonzero at the t=0 of the generic force/2nd-deriv FD loops, so the
    # ds/dR / d2s/dR2 terms are genuinely exercised there.
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        spn = potential.SpiralArmsPotential(omega=0.0, phi_ref=0.0)
        return CorotatingRotationWrapperPotential.__new__(
            cls, amp=1.0, pot=spn, vpo=1.1, beta=-0.2, pa=0.4, to=3.0
        )


class mockFlatCorotatingRotationSpiralArmsPotential(testMWPotential):
    # With beta=1 this has a fixed pattern speed --> Jacobi conserved
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                CorotatingRotationWrapperPotential(
                    amp=1.0,
                    pot=potential.SpiralArmsPotential(),
                    vpo=1.3,
                    beta=1.0,
                    pa=0.3,
                    to=3.0,
                ),
            ],
        )

    def OmegaP(self):
        return 1.3


# beta =/= 1 --> Liouville should still hold!
class mockFlatTrulyCorotatingRotationSpiralArmsPotential(testMWPotential):
    # With beta=1 this has a fixed pattern speed --> Jacobi conserved
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                CorotatingRotationWrapperPotential(
                    amp=1.0,
                    pot=potential.SpiralArmsPotential(),
                    vpo=1.3,
                    beta=0.1,
                    pa=-0.3,
                    to=-3.0,
                ),
            ],
        )

    def OmegaP(self):
        return 1.3


# GaussianAmplitudeWrapperPotential
class GaussianAmplitudeDehnenBarPotential(GaussianAmplitudeWrapperPotential):
    # Need to use __new__ because new Wrappers are created using __new__
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        dpn = DehnenBarPotential(tform=-100.0, tsteady=1.0)  # on after t=-99
        return GaussianAmplitudeWrapperPotential.__new__(
            cls, amp=1.0, pot=dpn, to=0.0, sigma=1.0
        )


# Basically constant
class mockFlatGaussianAmplitudeBarPotential(testMWPotential):
    def __init__(self):
        dpn = DehnenBarPotential(
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            alpha=0.01,
            Af=0.04,
            tform=-99.0,
            tsteady=1.0,
        )
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                GaussianAmplitudeWrapperPotential(
                    amp=1.0, pot=dpn, to=10, sigma=1000000.0
                ),
            ],
        )

    def OmegaP(self):
        return self._potlist[1]._pot.OmegaP()


# For Liouville
class mockFlatTrulyGaussianAmplitudeBarPotential(testMWPotential):
    def __init__(self):
        dpn = DehnenBarPotential(
            omegab=1.9,
            rb=0.4,
            barphi=25.0 * numpy.pi / 180.0,
            beta=0.0,
            alpha=0.01,
            Af=0.04,
            tform=-99.0,
            tsteady=1.0,
        )
        testMWPotential.__init__(
            self,
            potlist=[
                potential.LogarithmicHaloPotential(normalize=1.0),
                GaussianAmplitudeWrapperPotential(amp=1.0, pot=dpn, to=10, sigma=1.0),
            ],
        )

    def OmegaP(self):
        return self._potlist[1]._pot.OmegaP()


# A GaussianAmplitudeWrappered version of LogarithmicHaloPotential for simple aAtest
class mockGaussianAmplitudeSmoothedLogarithmicHaloPotential(
    GaussianAmplitudeWrapperPotential
):
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        return GaussianAmplitudeWrapperPotential.__new__(
            cls,
            amp=1.0,
            pot=potential.LogarithmicHaloPotential(normalize=1.0),
            to=0.0,
            sigma=100000000000000.0,
        )


class nestedListPotential(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self, potlist=[potential.MWPotential2014, potential.SpiralArmsPotential()]
        )

    def OmegaP(self):
        return self._potlist[-1].OmegaP()


class mockAdiabaticContractionMWP14WrapperPotential(
    AdiabaticContractionWrapperPotential
):
    def __init__(self):
        AdiabaticContractionWrapperPotential.__init__(
            self,
            pot=potential.MWPotential2014[2],
            baryonpot=potential.MWPotential2014[:2],
            f_bar=None,
        )


class mockAdiabaticContractionMWP14ExplicitfbarWrapperPotential(
    AdiabaticContractionWrapperPotential
):
    def __init__(self):
        AdiabaticContractionWrapperPotential.__init__(
            self,
            pot=potential.MWPotential2014[2],
            baryonpot=potential.MWPotential2014[:2],
            f_bar=0.1,
        )

    def normalize(self, norm):
        self._amp *= norm / numpy.fabs(self.Rforce(1.0, 0.0, use_physical=False))


class mockRotatedAndTiltedMWP14WrapperPotential(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                RotateAndTiltWrapperPotential(
                    pot=potential.MWPotential2014,
                    zvec=[
                        numpy.sqrt(1 / 3.0),
                        numpy.sqrt(1 / 3.0),
                        numpy.sqrt(1 / 3.0),
                    ],
                    galaxy_pa=0.4,
                )
            ],
        )

    def OmegaP(self):
        return 0.0


class mockRotatedAndTiltedMWP14WrapperPotentialwInclination(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                RotateAndTiltWrapperPotential(
                    pot=potential.MWPotential2014,
                    inclination=2.0,
                    galaxy_pa=0.3,
                    sky_pa=None,
                )
            ],
        )

    def OmegaP(self):
        return 0.0


class mockRotatedAndTiltedTriaxialLogHaloPotentialwInclination(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                RotateAndTiltWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(normalize=1.0, b=0.7, q=0.5),
                    inclination=2.0,
                    galaxy_pa=0.3,
                    sky_pa=None,
                )
            ],
        )

    def OmegaP(self):
        return 0.0


class mockRotatedTiltedOffsetMWP14WrapperPotential(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                RotateAndTiltWrapperPotential(
                    pot=potential.MWPotential2014,
                    zvec=[
                        numpy.sqrt(1 / 3.0),
                        numpy.sqrt(1 / 3.0),
                        numpy.sqrt(1 / 3.0),
                    ],
                    galaxy_pa=0.4,
                    offset=[1.0, 1.0, 1.0],
                ),
            ],
        )

    def OmegaP(self):
        return 0.0


class mockMovingTurningMWP14WrapperPotential(testMWPotential):
    # MWPotential2014 moving along a tabulated path and turning with a
    # tabulated orientation (unit quaternions), with an offset
    def __init__(self):
        tc = numpy.linspace(-1.0, 2.0, 31)
        xyz = numpy.array([0.2 * numpy.cos(tc), 0.2 * numpy.sin(tc), 0.05 * tc]).T
        ang = 0.9 * tc + 0.2 * tc**2
        axis = numpy.array([1.0, 2.0, 2.0]) / 3.0
        q = numpy.array(
            [numpy.cos(ang / 2.0)] + [numpy.sin(ang / 2.0) * a for a in axis]
        ).T
        testMWPotential.__init__(
            self,
            potlist=[
                RotateAndTiltWrapperPotential(
                    pot=potential.MWPotential2014,
                    center=(tc, xyz),
                    orientation=(tc, q),
                    offset=[0.1, -0.1, 0.05],
                ),
            ],
        )

    def OmegaP(self):
        return 0.0


class mockOffsetMWP14WrapperPotential(testMWPotential):
    def __init__(self):
        testMWPotential.__init__(
            self,
            potlist=[
                RotateAndTiltWrapperPotential(
                    pot=potential.MWPotential2014,
                    zvec=None,
                    galaxy_pa=None,
                    offset=[1.0, 1.0, 1.0],
                ),
            ],
        )

    def OmegaP(self):
        return 0.0


# TimeDependentAmplitudeWrapperPotential
class mockTimeDependentAmplitudeWrapperPotential(
    TimeDependentAmplitudeWrapperPotential
):
    # Need to use __new__ because new Wrappers are created using __new__
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        dpn = DehnenBarPotential(tform=-100.0, tsteady=1.0)  # on after t=-99
        dps = DehnenSmoothWrapperPotential(
            pot=dpn, tform=-4.0 * 2.0 * numpy.pi / dpn.OmegaP()
        )
        return DehnenSmoothWrapperPotential.__new__(
            cls, amp=1.0, pot=dpn, A=dps._smooth
        )


# A TimeDependentAmplitudeWrapperPotential version of LogarithmicHaloPotential for simple aAtest
class mockSmoothedLogarithmicHaloPotentialwTimeDependentAmplitudeWrapperPotential(
    TimeDependentAmplitudeWrapperPotential
):
    def __new__(cls, *args, **kwargs):
        if kwargs.get("_init", False):
            return parentWrapperPotential.__new__(cls, *args, **kwargs)
        dps = DehnenSmoothWrapperPotential(
            pot=potential.LogarithmicHaloPotential(normalize=1.0),
            tform=-1.0,
            tsteady=0.5,
        )
        return TimeDependentAmplitudeWrapperPotential.__new__(
            cls,
            amp=1.0,
            pot=potential.LogarithmicHaloPotential(normalize=1.0),
            A=dps._smooth,
        )


class mockKuzminLikeWrapperPotential(KuzminLikeWrapperPotential):
    def __init__(self):
        KuzminLikeWrapperPotential.__init__(
            self,
            pot=LogarithmicHaloPotential(normalize=1.0),
            a=1.0,
            b=0.1,
        )


def test_anyaxisymrazorthin_smallz_limit():
    # For a razor-thin disk Fz(z -> 0+) -> -2*pi*Sigma(R), a CONSTANT -- not
    # O(z). The integrands carry a peak of width ~|z| at a=R; once |z| << R
    # quad's adaptive bisection steps over it and used to return ~0 with the
    # WRONG SIGN (zforce(0.5, 1e-8) came back +1.9e-8 instead of -1.86),
    # silently, across roughly 1e-30 <= |z| <= 1e-6. An ODE solver drifting off
    # the plane by roundoff lands in that band and poisons the whole orbit.
    #
    # NB an earlier version of this test asserted Fz/z was constant there. That
    # is the wrong physics and it passed *because* the values were garbage: a
    # correct implementation fails it.
    # as_numpy at every readout: under a forced backend these return Tensors, and
    # numpy.all/numpy.fabs on a Tensor raise (numpy forwards axis=/out=, which
    # torch rejects). The assertions below are about VALUES, so cast once here
    # rather than teaching each one about backends; as_numpy is a no-op on numpy.
    tp = potential.AnyAxisymmetricRazorThinDiskPotential(normalize=1.0)
    R = 0.5
    limit = float(as_numpy(-2.0 * numpy.pi * tp.surfdens(R, 0.0, use_physical=False)))
    zs = numpy.array([1e-5, 1e-6, 1e-8, 1e-12, 1e-20, 1e-30])
    fz = numpy.array([float(as_numpy(tp.zforce(R, z, use_physical=False))) for z in zs])
    assert numpy.all(numpy.fabs(fz / limit - 1.0) < 3e-4), (
        f"zforce does not approach -2 pi Sigma(R) as z->0+: Fz/limit = {fz / limit}"
    )
    # Above the plane the disk pulls back toward it, and Fz is odd in z.
    assert numpy.all(fz < 0.0), f"zforce has the wrong sign above the plane: {fz}"
    fz_neg = numpy.array(
        [float(as_numpy(tp.zforce(R, -z, use_physical=False))) for z in zs]
    )
    assert numpy.all(numpy.fabs(fz_neg + fz) < 3e-4 * numpy.fabs(limit)), (
        f"zforce is not odd in z: Fz(-z) = {fz_neg}, -Fz(z) = {-fz}"
    )
    # The other methods keep only the ellip-parameter clamp: it stops them
    # returning nan, but their quadrature has the same unresolved peak and they
    # are NOT accurate here, so this asserts nothing about their values. They
    # need the same treatment, per method -- the substitution used above is only
    # valid for zforce, whose -4z prefactor cancels the 1/|z| the peak
    # contributes. Rforce and the second derivatives have no such prefactor and
    # a naive substitution overflows on their odd-part cancellation.
    for name in ("__call__", "Rforce"):
        val = float(as_numpy(getattr(tp, name)(R, 1e-5, use_physical=False)))
        assert numpy.isfinite(val), f"{name} non-finite just below the peak scale"
    return None


# The RazorThinExponentialDiskPotential force quadrature has a square-root
# singularity at the panel edge k=R as |z| -> 0 (the 1/sqrt(R^2+z^2-k^2+...)
# factor), against which fixed-order Gauss-Legendre converges only
# algebraically. Just above the |z|=1e-6 handover -- where the exact Bessel
# closed form is given up -- that cost ~3 significant digits. The nodes are
# substituted so the Jacobian cancels the singularity; this pins the result.
def test_razorthinexponentialdisk_forces_at_the_closedform_handover():
    from scipy import special

    hr = 1.0 / 3.0
    alpha = 1.0 / hr
    p = potential.RazorThinExponentialDiskPotential(amp=1.0, hr=hr)

    def exact_Rforce(R):
        # The z=0 limit in closed form; verified against an mpmath quadrature of
        # the same integral at 40 dps to <= 2.8e-9 when this test was written.
        y = 0.5 * alpha * R
        return (
            -2.0
            * numpy.pi
            * y
            * (special.i0(y) * special.k0(y) - special.i1(y) * special.k1(y))
        )

    # |z| <= 1e-5 so the true vertical dependence (which is what the closed form
    # does NOT capture) stays far below the quadrature error being pinned.
    for R in (0.5, 1.0, 2.0, 4.0):
        ref = exact_Rforce(R)
        for z in (1e-6, 1e-5):
            got = p.Rforce(R, z, use_physical=False)
            rel = numpy.fabs(got / ref - 1.0)
            assert rel < 2e-4, (
                f"RazorThinExponentialDiskPotential.Rforce({R}, {z}) is {rel:e} "
                f"relative from the exact z->0 limit; the endpoint singularity at "
                "k=R is not being resolved (this was 5.2e-03 before the node "
                "substitution)"
            )
    # The two branches must also join smoothly across the handover.
    for R in (0.5, 1.0, 2.0):
        lo = p.Rforce(R, 9.99e-7, use_physical=False)  # closed-form branch
        hi = p.Rforce(R, 1.001e-6, use_physical=False)  # quadrature branch
        assert numpy.fabs(hi / lo - 1.0) < 2e-4, (
            f"RazorThinExponentialDiskPotential.Rforce jumps by "
            f"{numpy.fabs(hi / lo - 1.0):e} across the |z|=1e-6 handover at R={R}"
        )
    return None


def _anyaxisym_surfdens(R):
    """Sigma(R) = exp(-R/0.3), usable on every path AnyAxisym evaluates it on.

    Dispatch on ``is_backend_array``, NOT on ``get_namespace``, copying
    ``AnyAxisymmetricRazorThinDiskPotential._default_surfdens``, whose comment
    spells out why: under a FORCED backend ``get_namespace`` returns that
    backend's namespace even for a plain float, and ``torch.exp`` rejects a
    float where ``jax.numpy.exp`` accepts one. The potential's concrete-scalar
    branch hands ``_sdens`` a Python float (it reuses scipy's adaptive quad
    there), so a bare ``get_namespace(R).exp`` raises
    ``TypeError: exp(): argument 'input' must be Tensor, not float`` on torch --
    measured, not hypothesised. Guarding this way keeps a numpy / float / Quantity
    R on ``numpy.exp`` (byte-identical) and sends only a real backend array to
    the namespace, which is what the traced run needs.
    """
    return (get_namespace(R) if is_backend_array(R) else numpy).exp(-R / 0.3)


# AnyAxisymmetricRazorThinDiskPotential's second derivatives are Hadamard
# finite-part integrals: the integrand diverges as C/(a-R)^2 with the SAME sign
# on both sides of a=R, so the halves add rather than cancel. Evaluating them
# with a rule built for integrable singularities (QUADPACK's QAGP, via
# points=[R]) returned an extrapolation artifact -- ~1e-5 for R2deriv and ~5e-7
# for z2deriv at small R, improving outward as the singularity weakens.
def test_anyaxisymmetricrazorthindisk_second_derivs_at_z0():
    # Gold values: the Hankel-transform form of each derivative, evaluated with
    #   mpmath.quadosc at 25 dps over the Bessel zeros, for Sigma(R)=exp(-R/0.3):
    #     R2deriv = -2pi Int k^2 (J1(kR)/(kR) - J0(kR)) Sigmatilde(k) dk
    #     z2deriv = -2pi Int k^2 J0(kR) Sigmatilde(k) dk
    #   with Sigmatilde(k) = hr^2 (1+(k hr)^2)^(-3/2), hr = 0.3.
    gold_R2 = {
        0.1: 5.5888795714e00,
        0.2: 6.0373468138e-01,
        0.3: -1.1823292800e00,
        0.5: -1.9316472211e00,
        1.0: -1.0271497109e00,
        2.0: -1.7859053254e-01,
    }
    gold_z2 = {
        0.1: -2.0840815646e01,
        0.2: -9.5528281577e00,
        0.3: -4.6392259813e00,
        0.5: -8.7079146148e-01,
        1.0: 3.8734081084e-01,
        2.0: 9.7856791896e-02,
    }
    p = potential.AnyAxisymmetricRazorThinDiskPotential(
        # Not bare numpy.exp: it raises TracerArrayConversionError on a tracer,
        # so the --jit run failed here for a reason that had nothing to do with
        # the potential. Same function either way, so the mpmath gold values
        # below (for exactly Sigma(R)=exp(-R/0.3)) are unaffected.
        surfdens=_anyaxisym_surfdens
    )
    for R, ref in gold_R2.items():
        got = p.R2deriv(R, 0.0, use_physical=False)
        assert numpy.fabs(got / ref - 1.0) < 1e-8, (
            f"AnyAxisym R2deriv({R}, 0) = {got:e} is "
            f"{numpy.fabs(got / ref - 1.0):e} relative from the Hankel reference "
            f"{ref:e}; the finite part at a=R is not being taken (this was "
            "9.9e-06 at R=0.2 before the fix)"
        )
    # _Rzderiv is NOT touched by this change, but the R2deriv/z2deriv edits sit
    # directly around it in the file, so pin that it still exists and is right --
    # a splice that silently dropped it would otherwise pass every other test.
    gold_Rz = {  # -2pi Int k^2 J1(kR) exp(-kz) Sigmatilde(k) dk, at z=1e-3
        0.2: -1.0683375594e01,
        0.5: -3.9465142998e00,
        1.0: -7.4727577704e-01,
    }
    for R, ref in gold_Rz.items():
        got = p.Rzderiv(R, 1e-3, use_physical=False)
        assert numpy.fabs(got / ref - 1.0) < 1e-8, (
            f"AnyAxisym Rzderiv({R}, 1e-3) = {got:e} differs from the Hankel "
            f"reference {ref:e} by {numpy.fabs(got / ref - 1.0):e}"
        )
    for R, ref in gold_z2.items():
        got = p.z2deriv(R, 0.0, use_physical=False)
        assert numpy.fabs(got / ref - 1.0) < 1e-8, (
            f"AnyAxisym z2deriv({R}, 0) = {got:e} is "
            f"{numpy.fabs(got / ref - 1.0):e} relative from the Hankel reference "
            f"{ref:e} (this was 5.1e-07 at R=0.2 before the fix)"
        )
    return None


@pytest.mark.backend_managed  # numpy-only contract: see test_backend_array_inputs
def test_anyaxisymmetricrazorthindisk_all_methods_reject_arrays():
    """Every evaluation method must keep @check_potential_inputs_not_arrays.

    This potential integrates with scipy.quad, which needs scalars; the decorator
    is what turns an array call into a clean TypeError instead of a wrong number
    or an opaque failure deep in the integrand.

    Pinning the SET, not one method, and pinning the CONTRACT rather than the
    decorator's presence: the gold-value test above calls Rzderiv with scalars,
    so it passes whether or not the decorator is attached. A rewrite of these
    methods dropped `@check_potential_inputs_not_arrays` from `_Rzderiv` while
    every other test stayed green -- exactly the blind spot this closes.
    """
    p = potential.AnyAxisymmetricRazorThinDiskPotential(
        # Not bare numpy.exp: it raises TracerArrayConversionError on a tracer,
        # so the --jit run failed here for a reason that had nothing to do with
        # the potential. Same function either way, so the mpmath gold values
        # below (for exactly Sigma(R)=exp(-R/0.3)) are unaffected.
        surfdens=_anyaxisym_surfdens
    )
    arr = numpy.array([0.8, 1.2])
    for name in ("__call__", "Rforce", "zforce", "R2deriv", "z2deriv", "Rzderiv"):
        meth = getattr(p, name)
        # scalar still works -- proves the method is live, so a NameError or a
        # deleted method cannot masquerade as the TypeError we want below
        assert numpy.isfinite(meth(1.0, 0.1, use_physical=False)), (
            f"{name} is not usable on scalars"
        )
        with pytest.raises(TypeError):
            meth(arr, 0.1, use_physical=False)
        with pytest.raises(TypeError):
            meth(1.0, arr, use_physical=False)


# The units wrapper is dropped from the pickled state only when the density
# needs numpy, and `_dens_needs_numpy` can only become True under astropy -- so
# the coverage shard, which has no astropy, never reaches that branch. Force the
# flag instead of requiring the optional dependency, and assert the contract
# directly: the wrapper leaves the state, the callable it wraps stays, and
# unpickling rebuilds an equivalent wrapper.
def test_pickling_potential_drops_units_wrapper():
    import pickle

    tp = potential.AnySphericalPotential(dens=_pickletest_spherical_dens)
    tp._dens_needs_numpy = True  # pretend the density came in with units
    state = tp.__getstate__()
    assert "_rawdens" not in state, (
        "the units wrapper must not be pickled -- it is a closure"
    )
    assert state["_dens_input"] is _pickletest_spherical_dens, (
        "the wrapped callable must stay in the state, or the density is lost"
    )
    up = pickle.loads(pickle.dumps(tp))
    assert hasattr(up, "_rawdens"), "__setstate__ must rebuild the wrapper"
    for r in [0.5, 1.0, 2.0]:
        assert up.dens(r, 0.0, use_physical=False) == tp.dens(
            r, 0.0, use_physical=False
        ), "rebuilt density differs from the original"
    return None


# Test that the second derivative of 1D potentials is the derivative of
# their force, for each 1D potential and for a composite
def test_linear_x2deriv():
    from galpy.potential import (
        IsothermalDiskPotential,
        KGPotential,
        MWPotential2014,
        PotentialError,
        RZToverticalPotential,
        evaluatelinearForces,
        evaluatelinearx2derivs,
    )

    pots = [
        KGPotential(),
        IsothermalDiskPotential(amp=1.0, sigma=0.5),
        RZToverticalPotential(MWPotential2014, 1.0),
        KGPotential() + IsothermalDiskPotential(amp=1.0, sigma=0.5),
    ]
    xs = numpy.array([-1.3, -0.4, 0.0, 0.2, 0.9, 2.5])
    dx = 1e-5
    for pot in pots:
        fd = -(
            evaluatelinearForces(pot, xs + dx, use_physical=False)
            - evaluatelinearForces(pot, xs - dx, use_physical=False)
        ) / (2.0 * dx)
        d2 = evaluatelinearx2derivs(pot, xs, use_physical=False)
        d2, fd = as_numpy(d2), as_numpy(fd)
        assert numpy.all(numpy.fabs(d2 - fd) < 1e-7 * (1.0 + numpy.fabs(fd))), (
            "The second derivative of a 1D potential is not the derivative of its force"
        )
        # the method agrees with the function, element by element
        if hasattr(pot, "x2deriv"):
            assert numpy.all(
                numpy.fabs(
                    numpy.array([pot.x2deriv(x, use_physical=False) for x in xs]) - d2
                )
                < 1e-12
            ), "x2deriv and evaluatelinearx2derivs disagree"
    # and the function refuses a non-linear potential
    with pytest.raises(PotentialError):
        evaluatelinearx2derivs(MWPotential2014, 1.0)
    return None


# --- small-r accuracy and radial edge limits -----------------------------------
# 50-digit (mpmath) references, a = 1.3, amp = 1. The closed forms of NFW,
# Burkert and Einasto lose ~eps/x^k at x = r/a << 1 (NFW's R2deriv was 3e2 off
# at x = 1e-6; Einasto's force returned exactly 0 below r/h ~ 1e-6) and the
# generic TwoPower Phi carried a +1e-11 shift in r; all now to ~1e-15.
_GOLD_A = 1.3
_GOLD_NFW = [  # x = r/a, Phi, dPhi/dr, d2Phi/dr2, mass
    (
        1e-12,
        -7.6923076923038462e-1,
        2.95857988165286e-1,
        -3.034440904256562e-1,
        4.9999999999933333e-25,
    ),
    (
        1e-8,
        -7.6923076538461541e-1,
        2.9585798422090734e-1,
        -3.0344408359884702e-1,
        4.9999999333333341e-17,
    ),
    (
        1e-4,
        -7.6919231025621796e-1,
        2.9581854487132155e-1,
        -3.0337582642846325e-1,
        4.9993334083253342e-9,
    ),
    (
        0.1,
        -7.3315522926403738e-1,
        2.604194612564468e-1,
        -2.447496497726657e-1,
        4.401088895233951e-3,
    ),
    (
        0.2499,
        -6.8662402842379745e-1,
        2.1913435629998048e-1,
        -1.831806222800876e-1,
        2.3127553234448712e-2,
    ),
]
_GOLD_NFW_OFFPLANE = [  # (R/a, z/a), Rforce, zforce, R2deriv, z2deriv, Rzderiv
    (
        0.6e-6,
        0.8e-6,
        -1.7751455621328402e-1,
        -2.3668607495104536e-1,
        1.4565285996101654e5,
        8.1929600971580943e4,
        -1.0923987255331816e5,
    ),
    (
        0.06,
        0.08,
        -1.5625167675386808e-1,
        -2.0833556900515744e-1,
        1.1939551661135785,
        5.6452180916334664e-1,
        -1.0790286119146831,
    ),
]
_GOLD_BURKERT = [  # x, Phi, Rforce
    (1e-12, -1.6679631437841016e1, -5.4454272662182139e-12),
    (1e-8, -1.6679631437841016e1, -5.4454272253816038e-8),
    (1e-4, -1.6679631402447509e1, -5.4450188591773418e-4),
    (0.1, -1.6646005456731088e1, -5.037233189848449e-1),
    (0.2499, -1.6486107070180246e1, -1.1075435518614308),
]
_GOLD_EINASTO = [  # n, s = r/h, Phi, Rforce
    (0.5, 1e-12, -1.0618583169133501e1, -5.4454272662223083e-12),
    (0.5, 1e-6, -1.0618583169129962e1, -5.445427266219041e-6),
    (0.5, 0.01, -1.0618229226979527e1, -5.4451005522548051e-2),
    (0.5, 0.5, -9.796301461871681, -2.3485239609871852),
    (0.5, 2, -4.6832273048778609, -1.7264389115546235),
    (2, 1e-12, -2.5484599605920403e2, -5.445422598715265e-12),
    (2, 1e-6, -2.5484599605920049e2, -5.4407617985672883e-6),
    (2, 0.01, -2.5484566551463484e2, -4.9985050322442739e-2),
    (2, 0.5, -2.5429694557547066e2, -1.491095653548569),
    (2, 2, -2.4930821758583672e2, -3.2945038281050218),
    (4, 1e-12, -4.2814127337946277e5, -5.4404030510052204e-12),
    (4, 1e-6, -4.2814127337946276e5, -5.2887848177365962e-6),
    (4, 0.01, -4.2814127310622973e5, -4.0679138969292757e-2),
    (4, 0.5, -4.2814082750923698e5, -1.2551669307440114),
    (4, 2, -4.2813588783341619e5, -3.6471553013114419),
]
_GOLD_TWOPOWER = [  # alpha, beta, x, Phi
    (0.5, 4, 0, -2.0512820512820513e-1),
    (0.5, 4, 1e-12, -2.0512820512820513e-1),
    (0.5, 4, 1e-6, -2.0512820492307723e-1),
    (0.5, 4, 0.01, -2.0492611582834019e-1),
    (0.5, 4, 0.4999, -1.6565915929662416e-1),
    (0.5, 4, 0.5001, -1.6564336852004264e-1),
    (0.5, 4, 2, -9.3470553035524645e-2),
    (1.5, 3.5, 0, -1.2083048667653051),
    (1.5, 3.5, 1e-12, -1.2083038411242795),
    (1.5, 3.5, 1e-6, -1.2072792261499202),
    (1.5, 3.5, 0.01, -1.106148402630721),
    (1.5, 3.5, 0.4999, -5.9393854492963185e-1),
    (1.5, 3.5, 0.5001, -5.9384988327469184e-1),
    (1.5, 3.5, 2, -2.9694710503545727e-1),
    (0, 5, 0, -6.4102564102564103e-2),
    (0, 5, 1e-12, -6.4102564102564103e-2),
    (0, 5, 1e-6, -6.4102564102435898e-2),
    (0, 5, 0.01, -6.4090058421811958e-2),
    (0, 5, 0.4999, -5.2234567964535892e-2),
    (0, 5, 0.5001, -5.2228869958857583e-2),
    (0, 5, 2, -2.6115859449192783e-2),
    (1.9, 3.2, 0, -7.4868571757768359),
    (1.9, 3.2, 1e-12, -7.0456282635529518),
    (1.9, 3.2, 1e-6, -5.7302933463978764),
    (1.9, 3.2, 0.01, -3.0772883870599602),
    (1.9, 3.2, 0.4999, -1.1317987178294817),
    (1.9, 3.2, 0.5001, -1.1316020533692173),
    (1.9, 3.2, 2, -5.4513348768870408e-1),
]

# TwoPower Phi where the old closed forms failed: beta -> 3 (Gamma(beta-3)
# poles; 2e-4 off and discontinuous across the old small/generic switch),
# alpha -> 2 and alpha >= 2 (up to 170% off), alpha = beta and beta = 180 (the
# C implementation aborted the process in GSL's gamma), and alpha > beta
# (signed hypergeometric terms in C).
_GOLD_TWOPOWER_EDGES = [  # alpha, beta, x, Phi
    (1.5, 3.000000000001, 0.4999, -8.9990698995174121e-1),
    (1.5, 3.000000000001, 0.5, -8.998570605467053e-1),
    (1.5, 3.000000000001, 0.5001, -8.9980713926872348e-1),
    (1.5, 3.000000000001, 5.0, -3.2838750072885674e-1),
    (1.5, 2.999999999999, 0.4999, -8.9990698995352877e-1),
    (1.5, 2.999999999999, 0.5001, -8.99807139270511e-1),
    (0.5, 3.0, 0.3, -4.8749256381952134e-1),
    (1.999999999999, 100.0, 0.499999, -1.5860459952400355e-2),
    (1.999999999999, 4.0, 0.1, -1.8445348252254593),
    (2.000000000001, 4.0, 0.3, -1.1279515913815144),
    (2.0, 3.5, 1e-06, -1.0924465899295271e1),
    (2.0, 3.5, 0.3, -1.3778812079773539),
    (2.5, 2.5, 1.0, -3.0769230769230768),
    (1.5, 180.0, 0.5, -5.7776775211212935e-4),
    (1.5, 180.0, 5.0, -5.7776775211212935e-5),
    (1.96, 3.02, 1e-12, -1.3083549975270426e1),  # |q log(s2/s1)| > 1
    (2.9, 2.1, 0.1, -7.6929690042510023e1),  # alpha > beta: signed 2F1 terms
    (2.9, 2.1, 10.0, -7.6929690042510023),
]
_GOLD_BURKERT_RZ = [  # x, Rzderiv at (R, z) = (0.6, 0.8) x a
    (1e-12, -1.5079644737231007e-12),
    (1e-06, -1.5079644737231006e-6),
    (0.1, -1.5048942954165946e-1),
    (0.2499, -3.6702233690422336e-1),
]


@pytest.mark.parametrize("x,phi,dphidr,d2phidr2,m", _GOLD_NFW)
def test_nfw_small_r_accuracy(x, phi, dphidr, d2phidr2, m):
    from galpy import potential

    pot = potential.NFWPotential(amp=1.0, a=_GOLD_A)
    r = x * _GOLD_A
    for got, ref in (
        (potential.evaluatePotentials(pot, r, 0.0), phi),
        (-potential.evaluateRforces(pot, r, 0.0), dphidr),
        (potential.evaluateR2derivs(pot, r, 0.0), d2phidr2),
        (potential.evaluatez2derivs(pot, 0.0, r), d2phidr2),
        (pot.mass(r, use_physical=False), m),
    ):
        assert abs(got / ref - 1.0) < 2e-14, f"x={x}: {got} vs {ref}"


@pytest.mark.parametrize("Rx,zx,Rf,zf,R2,z2,Rz", _GOLD_NFW_OFFPLANE)
def test_nfw_small_r_accuracy_offplane(Rx, zx, Rf, zf, R2, z2, Rz):
    from galpy import potential

    pot = potential.NFWPotential(amp=1.0, a=_GOLD_A)
    R, z = Rx * _GOLD_A, zx * _GOLD_A
    for got, ref in (
        (potential.evaluateRforces(pot, R, z), Rf),
        (potential.evaluatezforces(pot, R, z), zf),
        (potential.evaluateR2derivs(pot, R, z), R2),
        (potential.evaluatez2derivs(pot, R, z), z2),
        (potential.evaluateRzderivs(pot, R, z), Rz),
    ):
        assert abs(got / ref - 1.0) < 2e-14, f"(R,z)=({R},{z}): {got} vs {ref}"


@pytest.mark.parametrize("x,phi,rforce", _GOLD_BURKERT)
def test_burkert_small_r_accuracy(x, phi, rforce):
    from galpy import potential

    pot = potential.BurkertPotential(amp=1.0, a=_GOLD_A)
    r = x * _GOLD_A
    assert abs(potential.evaluatePotentials(pot, r, 0.0) / phi - 1.0) < 2e-14
    assert abs(potential.evaluateRforces(pot, r, 0.0) / rforce - 1.0) < 2e-14


@pytest.mark.parametrize("n,s,phi,rforce", _GOLD_EINASTO)
def test_einasto_small_r_accuracy(n, s, phi, rforce):
    from galpy import potential

    pot = potential.EinastoPotential(amp=1.0, h=_GOLD_A, n=n)
    r = s * _GOLD_A
    assert abs(potential.evaluatePotentials(pot, r, 0.0) / phi - 1.0) < 2e-14
    assert abs(potential.evaluateRforces(pot, r, 0.0) / rforce - 1.0) < 2e-14


@pytest.mark.parametrize("alpha,beta,x,phi", _GOLD_TWOPOWER)
def test_twopower_phi_accuracy(alpha, beta, x, phi):
    from galpy import potential

    pot = potential.TwoPowerSphericalPotential(
        amp=1.0, a=_GOLD_A, alpha=alpha, beta=beta
    )
    got = potential.evaluatePotentials(pot, x * _GOLD_A, 0.0)
    assert abs(got / phi - 1.0) < 2e-14, f"x={x}: {got} vs {phi}"


@pytest.mark.parametrize("alpha,beta,x,phi", _GOLD_TWOPOWER_EDGES)
def test_twopower_phi_accuracy_edges(alpha, beta, x, phi):
    from galpy import potential
    from galpy.potential.interpRZPotential import eval_potential_c

    pot = potential.TwoPowerSphericalPotential(
        amp=1.0, a=_GOLD_A, alpha=alpha, beta=beta
    )
    r = x * _GOLD_A
    got = potential.evaluatePotentials(pot, r, 0.0)
    assert abs(got / phi - 1.0) < 2e-13, f"python: {got} vs {phi}"
    got = eval_potential_c(pot, numpy.array([r]), numpy.array([0.0]))[0][0]
    assert abs(got / phi - 1.0) < 2e-14, f"C: {got} vs {phi}"


def test_twopower_phi_center_and_infinity():
    # Phi(0) = -B(2-alpha, beta-2)/a for alpha < 2 and -inf otherwise,
    # Phi(inf) = 0; python and C
    from galpy import potential
    from galpy.potential.interpRZPotential import eval_potential_c

    r = numpy.array([0.0, numpy.inf])
    for alpha, phi0 in ((1.5, -special.beta(0.5, 1.5) / _GOLD_A), (2.5, -numpy.inf)):
        pot = potential.TwoPowerSphericalPotential(
            amp=1.0, a=_GOLD_A, alpha=alpha, beta=3.5
        )
        for got in (
            potential.evaluatePotentials(pot, r, numpy.zeros(2)),
            eval_potential_c(pot, r, numpy.zeros(2))[0],
        ):
            assert got[0] == phi0 or abs(got[0] / phi0 - 1.0) < 1e-14, (alpha, got)
            assert got[1] == 0.0, (alpha, got)


def test_twopower_phi_continuous_in_beta_and_r():
    # Phi depends on beta smoothly through beta = 3 and on r smoothly through
    # the internal r = a/2 switch
    from galpy import potential

    r = numpy.array([0.4999, 0.5, 0.5001, 5.0])
    phis = [
        potential.evaluatePotentials(
            potential.TwoPowerSphericalPotential(amp=1.0, a=1.0, alpha=1.5, beta=b),
            r,
            0.0 * r,
        )
        for b in (3.0 - 1e-12, 3.0, 3.0 + 1e-12)
    ]
    for phi in phis[1:]:  # dPhi/dbeta x 2e-12 apart (2e-4 before)
        assert numpy.all(numpy.fabs(as_numpy(phi / phis[0]) - 1.0) < 5e-12)
    phi = potential.evaluatePotentials(
        potential.TwoPowerSphericalPotential(amp=1.0, a=1.0, alpha=1.5, beta=3.5),
        0.5 + numpy.array([-1e-9, 0.0, 1e-9]),
        numpy.zeros(3),
    )
    # a jump shows up in the second difference (smooth: Phi'' x 1e-18)
    assert abs(phi[0] - 2.0 * phi[1] + phi[2]) < 1e-15


# TwoPower forces and second derivatives, 50-digit references (a = 1.3,
# amp = 1): dPhi/dr and Phi'' at (r, 0); R2deriv, z2deriv, Rzderiv at
# (R, z) = (0.6, 0.8) r. The hyp2f1(-r/a) closed forms were 4e-3 off at
# beta = 3 -+ 1e-12, 1e-7 at beta -> 2 (C and python), NaN at r/a = 1e4 for
# beta = 100 and 180, 8e-5 off in Phi'' at alpha = 1, r/a = 1e-12 (python) and
# 5e-9 in Rzderiv at alpha = 0, r/a = 1e-8 (C).
_GOLD_TWOPOWER_DERIVS = [  # alpha, beta, x, dPhi/dr, Phi'', R2deriv, z2deriv, Rzderiv
    (
        1.5,
        3.000000000001,
        0.4999,
        0.38410361076102557,
        -0.4810391843658321,
        0.20509587206561302,
        -0.095088215123144173,
        -0.51460129232358389,
    ),
    (
        1.5,
        2.999999999999,
        5.0,
        0.029898888674446108,
        -6.4296051658683742e-3,
        6.2923271746361773e-4,
        -2.4590088564941291e-3,
        -5.2941284124989935e-3,
    ),
    (
        0.5,
        2.999999999999,
        3.16,
        0.029306933448929009,
        -7.0139653580890549e-3,
        2.0408043618655846e-3,
        -1.9206573906145702e-3,
        -6.7910772899659796e-3,
    ),
    (
        1.999999999999,
        4.0,
        0.1,
        5.3792361484486376,
        -45.140443203727169,
        10.231833792866899,
        -13.993537393143011,
        -41.529207747445546,
    ),
    (
        2.0,
        3.5,
        1e-06,
        5.9171553254474848e5,
        -4.5516613563922389e11,
        1.2744629949960169e11,
        -1.2744664087363446e11,
        -4.3695932635411923e11,
    ),
    (
        2.5,
        2.5,
        1.0,
        1.1834319526627218,
        -1.3654984069185251,
        0.091033227127901675,
        -0.54619936276741005,
        -1.0923987255348201,
    ),
    (
        1.5,
        180.0,
        10000.0,
        2.2221836619697284e-12,
        -3.4187440953380436e-16,
        -1.3674976381352175e-17,
        -1.5726222838555001e-16,
        -2.4614957486433914e-16,
    ),
    (
        1.5,
        100.0,
        10000.0,
        5.4679861844378321e-12,
        -8.4122864375966648e-16,
        -3.3649145750386659e-17,
        -3.8696517612944658e-16,
        -6.0568462350695987e-16,
    ),
    (
        0.0,
        180.0,
        0.03,
        2.0884226368155323e-4,
        -8.484144965787037e-3,
        3.7286290862933524e-4,
        -3.5020780364278276e-3,
        -6.6427559058122783e-3,
    ),
    (
        1.0,
        3.5,
        1e-12,
        0.29585798816518736,
        -0.37930511303192797,
        1.4565316340426338e11,
        8.1929904414732174e10,
        -1.0923987255348199e11,
    ),
    (
        1.0,
        3.5,
        1e-06,
        0.2958574950696807,
        -0.37930411735879415,
        1.456527841002067e5,
        8.1929525110814936e4,
        -1.0923987255324305e5,
    ),
    (
        0.0,
        5.5,
        1e-08,
        1.9723865064102584e-9,
        0.15172203269610122,
        0.151722036701563,
        0.15172203494917347,
        -3.0040963390077424e-9,
    ),
    (
        0.3,
        2.0001,
        10.0,
        0.038484275769437878,
        -2.0507712102564733e-3,
        1.1563328637261499e-3,
        -2.4677516864124797e-4,
        -2.4053280554869672e-3,
    ),
    (
        2.9,
        2.1,
        10.0,
        0.11834927563540097,
        -0.014305609382951336,
        6.7640649957264462e-4,
        -5.8782254490315975e-3,
        -0.011236511911892984,
    ),
    (
        2.9999,
        3.5,
        100000000.0,
        5.9179798970076275e-13,
        -9.1045844114181982e-21,
        -3.6418336189141166e-22,
        -4.1881088210593808e-21,
        -6.5553007871450899e-21,
    ),
    (
        0.5,
        4.5,
        1e-12,
        2.3668639053186812e-7,
        9.1033227127121388e4,
        1.4929449248914492e5,
        1.2380518889325961e5,
        -4.3695949021517645e4,
    ),
    (
        0.5,
        2.000000001,
        30.0,
        0.016605817242454971,
        -3.7011309672850514e-4,
        1.392650040282813e-4,
        -8.3587915052812844e-5,
        -3.8203357556758976e-4,
    ),
    # alpha > beta (p + q < 0): above the split with |beta - 3| < 0.05 the
    # reflected series once took log1p(q/p) = log1p(-2) (NaN; python looped)
    (
        2.99,
        2.98,
        2.0,
        14.897914064249623,
        -11.402009505623668,
        -0.43754457543999803,
        -5.2344979823953538,
        -8.2233486976377527,
    ),
    (
        2.999,
        2.97,
        50.0,
        0.23768021437680308,
        -0.0073091402477886787,
        -0.00029105453226309403,
        -0.0033614670328055373,
        -0.0052635642866441885,
    ),
    (
        2.97,
        2.96,
        10000.0,
        2.6323029502987384e-7,
        -3.9839052573501685e-11,
        -1.3830290172975870e-12,
        -1.8207539323136880e-11,
        -2.8842017667153074e-11,
    ),
    (
        2.95,
        2.9,
        5.0,
        0.51644002194542849,
        -0.15458827869942430,
        -0.0048023012479351747,
        -0.070333666382961669,
        -0.11233948308861685,
    ),
    (
        2.5,
        2.2,
        0.7,
        2.1456856366179633,
        -3.4139468884445380,
        0.28003275470446808,
        -1.3360833391732221,
        -2.7704847323617545,
    ),
    (
        2.6,
        2.01,
        0.3,
        10.651236804246786,
        -42.463191938952749,
        2.1922036063819935,
        -17.344531944701957,
        -33.491546659001057,
    ),
    # beta = 1 exactly (q + 1 = -1): the reflected antiderivative's 2F1 has a
    # pole there; integrated by parts past each negative integer q instead
    (
        0.5,
        1.0,
        10.0,
        0.27204609105358602,
        0.0015451434449008453,
        0.013949289968956231,
        0.0085224758646820000,
        -0.0093031098930415396,
    ),
    (
        1.5,
        1.0,
        50.0,
        0.30163289185078697,
        -8.7106787614494108e-5,
        0.0029385654146819154,
        0.0016148338261772362,
        -0.0022692541517223071,
    ),
    # alpha >= beta + 2 (p + q + 2 <= 0): the split's mass-centre formula is
    # negative there; and beta < 2 above the split (q + 1 < 0 in the reflected
    # series' Pochhammer denominators)
    (
        2.5,
        0.3,
        50.0,
        3.6325289775191193,
        0.035257630486208565,
        0.048459186138300258,
        0.042683505540510142,
        -0.0099011667390687688,
    ),
    (
        2.5,
        0.3,
        0.05,
        109.80054099058211,
        -2471.9915809728054,
        191.19604983398318,
        -973.94853864398691,
        -1997.3907231050913,
    ),
    (
        0.5,
        0.8,
        50.0,
        0.58195032238188827,
        0.0018823823844640434,
        0.0064076300633979556,
        0.0044278342038643688,
        -0.0033939357592004339,
    ),
    (
        1.5,
        1.7,
        500.0,
        0.005864753321504844,
        -6.3032511233654564e-6,
        3.5053559429162823e-6,
        -7.8590964858197871e-7,
        -7.3564552997113036e-6,
    ),
]


@pytest.mark.parametrize("alpha,beta,x,dphidr,d2,R2,z2,Rz", _GOLD_TWOPOWER_DERIVS)
def test_twopower_forces_2nd_derivs_accuracy(alpha, beta, x, dphidr, d2, R2, z2, Rz):
    from galpy import potential
    from galpy.potential.interpRZPotential import eval_2ndderiv_c, eval_force_c

    pot = potential.TwoPowerSphericalPotential(
        amp=1.0, a=_GOLD_A, alpha=alpha, beta=beta
    )
    r = x * _GOLD_A
    Ro, zo = 0.6 * r, 0.8 * r
    refs = [
        -dphidr,
        -dphidr,
        d2,
        d2,
        dphidr / r,
        -0.6 * dphidr,
        -0.8 * dphidr,
        R2,
        z2,
        Rz,
    ]
    kw = dict(use_physical=False)
    py = [
        pot.Rforce(r, 0.0, **kw),
        pot.zforce(0.0, r, **kw),
        pot.R2deriv(r, 0.0, **kw),
        pot.z2deriv(0.0, r, **kw),
        pot.z2deriv(r, 0.0, **kw),
        pot.Rforce(Ro, zo, **kw),
        pot.zforce(Ro, zo, **kw),
        pot.R2deriv(Ro, zo, **kw),
        pot.z2deriv(Ro, zo, **kw),
        pot.Rzderiv(Ro, zo, **kw),
    ]

    def c(fn, R, z, **kw):
        return fn(pot, numpy.array([R]), numpy.array([z]), **kw)[0][0]

    cc = [
        c(eval_force_c, r, 0.0),
        c(eval_force_c, 0.0, r, zforce=True),
        c(eval_2ndderiv_c, r, 0.0, deriv="R2deriv"),
        c(eval_2ndderiv_c, 0.0, r, deriv="z2deriv"),
        c(eval_2ndderiv_c, r, 0.0, deriv="z2deriv"),
        c(eval_force_c, Ro, zo),
        c(eval_force_c, Ro, zo, zforce=True),
        c(eval_2ndderiv_c, Ro, zo, deriv="R2deriv"),
        c(eval_2ndderiv_c, Ro, zo, deriv="z2deriv"),
        c(eval_2ndderiv_c, Ro, zo, deriv="Rzderiv"),
    ]
    for label, got in (("python", py), ("C", cc)):
        err = [abs(float(as_numpy(g)) / ref - 1.0) for g, ref in zip(got, refs)]
        # numpy.max propagates NaN (the builtin max skips it unless it is first)
        assert numpy.max(err) < 5e-14, f"{label}: rel errs {err}"
    # the enclosed mass is dPhi/dr r^2
    got = float(as_numpy(pot.mass(r, use_physical=False)))
    assert abs(got / (dphidr * r**2) - 1.0) < 5e-14, got


def test_twopower_nan_and_infinite_radius():
    # a NaN radius gives NaN (the series never converges on NaN: it used to loop
    # forever near beta = 3 and beta = 2), only where it is NaN; and the limits
    # at r = inf (below)
    from galpy import potential

    for beta in (3.02, 2.02, 3.5):
        pot = potential.TwoPowerSphericalPotential(amp=1.0, a=1.3, alpha=1.5, beta=beta)
        kw = dict(use_physical=False)
        for fn in (pot.Rforce, pot.zforce, pot.R2deriv, pot.z2deriv, pot.Rzderiv):
            assert numpy.isnan(fn(numpy.nan, 0.3, **kw)), (beta, fn)
        assert numpy.isnan(pot.mass(numpy.nan, **kw))
        R = numpy.array([numpy.nan, 5.0, 20.0])
        got = numpy.asarray(pot.Rforce(R, 0.0 * R, **kw))
        assert numpy.isnan(got[0]) and numpy.all(numpy.isfinite(got[1:]))
        numpy.testing.assert_array_equal(got[1:], pot.Rforce(R[1:], 0.0 * R[1:], **kw))
        R = numpy.full(2, numpy.nan)  # all-NaN arrays
        assert numpy.all(numpy.isnan(numpy.asarray(pot.Rforce(R, 0.0 * R, **kw))))
    # r = inf, where the expressions are inf * 0: the force along an infinite
    # coordinate is -dPhi/dr(inf) = 0 (beta > 1), -1/(2 a^2) (beta = 1; M ~
    # x^2 / 2) or -inf (beta < 1); the transverse force and every second
    # derivative -> 0; both coordinates infinite has no direction (0 when
    # dPhi/dr -> 0, else NaN). amp = 0 is 0 everywhere (no 0 * inf). beta = 0
    # and beta < 0 below. Python and C alike.
    from galpy.potential.interpRZPotential import eval_2ndderiv_c, eval_force_c

    inf, nan = numpy.inf, numpy.nan
    kw = dict(use_physical=False)

    def c(fn, R, z, **kw):
        return fn(pot, numpy.array([R]), numpy.array([z]), **kw)[0][0]

    for amp, alpha, beta, F in (
        (1.0, 1.5, 3.02, 0.0),
        (1.0, 1.5, 2.02, 0.0),
        (1.0, 1.5, 3.5, 0.0),
        (1.0, 0.5, 1.0, 0.5 / 1.3**2.0),
        (1.0, 0.5, 0.8, inf),
        (0.0, 0.5, 0.8, 0.0),  # amp = 0: 0, not 0 * inf
    ):
        pot = potential.TwoPowerSphericalPotential(
            amp=amp, a=1.3, alpha=alpha, beta=beta
        )
        both = 0.0 if F == 0.0 else nan
        tr = 0.0  # transverse force / second derivatives
        for R, z, fR, fz in (
            (inf, 0.0, -F, tr),
            (0.0, inf, tr, -F),
            (0.0, -inf, tr, F),
            (inf, inf, both, both),
        ):
            got = [
                pot.Rforce(R, z, **kw),
                pot.zforce(R, z, **kw),
                c(eval_force_c, R, z),
                c(eval_force_c, R, z, zforce=True),
            ]
            numpy.testing.assert_allclose(
                got, [fR, fz, fR, fz], rtol=0.0, atol=0.0, err_msg=f"{beta} {R} {z}"
            )
            got = [
                *(fn(R, z, **kw) for fn in (pot.R2deriv, pot.z2deriv, pot.Rzderiv)),
                *(
                    c(eval_2ndderiv_c, R, z, deriv=d)
                    for d in ("R2deriv", "z2deriv", "Rzderiv")
                ),
            ]
            numpy.testing.assert_allclose(
                got, tr, rtol=0.0, atol=0.0, err_msg=f"{beta} {R} {z}"
            )

    # beta = 0 (M ~ x^3 / 3): dPhi/dr / r and Phi'' both -> 1/(3 a^3), so the
    # forces are -(R, z)/(3 a^3), R2deriv = z2deriv = 1/(3 a^3), Rzderiv 0 --
    # the limits of the finite-radius values
    g = 1.0 / (3.0 * 1.3**3.0)
    pot = potential.TwoPowerSphericalPotential(amp=1.0, a=1.3, alpha=0.5, beta=0.0)
    for R, z in ((1.0, inf), (inf, 1.0), (0.0, -inf), (inf, inf)):
        with numpy.errstate(invalid="ignore"):
            want = [-R * g, -z * g, -R * g, -z * g, g, g, 0.0, g, g, 0.0]
        got = [
            pot.Rforce(R, z, **kw),
            pot.zforce(R, z, **kw),
            c(eval_force_c, R, z),
            c(eval_force_c, R, z, zforce=True),
            *(fn(R, z, **kw) for fn in (pot.R2deriv, pot.z2deriv, pot.Rzderiv)),
            *(
                c(eval_2ndderiv_c, R, z, deriv=d)
                for d in ("R2deriv", "z2deriv", "Rzderiv")
            ),
        ]
        numpy.testing.assert_allclose(
            got, want, rtol=1e-15, atol=0.0, err_msg=f"{R} {z}"
        )
    numpy.testing.assert_allclose(
        [pot.Rforce(1.0, 1e8, **kw), pot.R2deriv(1.0, 1e8, **kw)], [-g, g], rtol=1e-7
    )
    # beta < 0 (a density increasing outward): finite radii as usual (mpmath
    # references), r = inf undefined (direction- and beta-dependent) -> NaN
    pot = potential.TwoPowerSphericalPotential(amp=1.0, a=1.3, alpha=0.5, beta=-0.5)
    for R, fR, d2 in (
        (1.0, -0.32164687098586672, 0.27488260960139673),
        (10.0, -4.2633177185657113, 0.57385266414873492),
    ):
        got = [
            pot.Rforce(R, 0.0, **kw),
            c(eval_force_c, R, 0.0),
            pot.R2deriv(R, 0.0, **kw),
            c(eval_2ndderiv_c, R, 0.0, deriv="R2deriv"),
        ]
        numpy.testing.assert_allclose(got, [fR, fR, d2, d2], rtol=1e-14)
    for R, z in ((inf, 0.0), (0.0, inf), (inf, inf)):
        got = [
            pot.Rforce(R, z, **kw),
            pot.zforce(R, z, **kw),
            c(eval_force_c, R, z),
            c(eval_force_c, R, z, zforce=True),
            *(fn(R, z, **kw) for fn in (pot.R2deriv, pot.z2deriv, pot.Rzderiv)),
            *(
                c(eval_2ndderiv_c, R, z, deriv=d)
                for d in ("R2deriv", "z2deriv", "Rzderiv")
            ),
        ]
        assert numpy.all(numpy.isnan(got)), (R, z, got)


def test_twopower_forces_near_alpha_3():
    # near alpha = 3 the closed-form 1 + G of the alpha ~ 0, 1 cancellation
    # form itself cancels (G -> -1): 9.5e-13 (python) / 6.3e-13 (C) off at
    # alpha = 2.9999, beta = 0.001, r/a = 9 before; the mass is now always
    # E 2F1(1, beta - alpha; 4 - alpha; w), summed through Euler's
    # transformation (positive terms) for beta < alpha. mpmath references at
    # the exact binary alpha (at 3 - alpha = 1e-4 a 1-ulp change moves them ~1e-12)
    from galpy import potential
    from galpy.potential.interpRZPotential import eval_2ndderiv_c, eval_force_c

    pot = potential.TwoPowerSphericalPotential(amp=1.0, a=1.3, alpha=2.9999, beta=0.001)
    for x, dphidr, d2 in (
        (9.0, 75.921732913576178, -12.355146021554692),
        (0.5, 23671.531974043701, -72823.199842859376),
    ):
        r = numpy.array([x * 1.3])
        g = dphidr / r[0]
        for got, want, sc in (
            (pot.Rforce(r[0], 0.0, use_physical=False), -dphidr, dphidr),
            (eval_force_c(pot, r, 0.0 * r)[0][0], -dphidr, dphidr),
            (pot.R2deriv(r[0], 0.0, use_physical=False), d2, abs(d2) + 4.0 * g),
            (
                eval_2ndderiv_c(pot, r, 0.0 * r, deriv="R2deriv")[0][0],
                d2,
                abs(d2) + 4.0 * g,
            ),
        ):
            assert abs(got - want) < 5e-15 * sc, (x, got, want)


def test_twopower_negative_beta_accuracy():
    # beta << 0: 2F1(1, beta - alpha; c; w)'s direct series alternates and
    # cancels (C was 12.9% off at alpha = 2.9, beta = -50, R = 5 and had the
    # wrong sign at beta = -100); now summed through Euler's transformation.
    # Includes the reflected branch (R = 20, 100 > the split's r/a = 9). The
    # floor is s^beta's |beta| eps rounding. mpmath references (a = 1).
    from galpy import potential
    from galpy.potential.interpRZPotential import eval_2ndderiv_c, eval_force_c

    for alpha, beta, R, fR, d2 in (
        (2.9, -50.0, 5.0, -1.5580290059151626e38, 1.3091545890351332e39),
        (2.9, -100.0, 2.0, -4.8865703096835084e46, 1.6214175365234034e48),
        (0.5, -100.0, 1.0, -3.430089689576445e28, 1.7241268774016276e30),
        (1.0, -50.0, 20.0, -5.366358336591114e65, 1.3020065734373438e66),
        (0.0, -10.0, 100.0, -8.5677737679035401e20, 9.3326665005313371e19),
        (1.5, -3.0, 0.01, -6.8489312947821514, -323.99217182246637),
        # the Euler series' sum (~1e241) passes its 1e200 rescaling
        (2.9, -250.0, 8.0, -1.8208982772777936e237, 5.0709386236931776e238),
    ):
        pot = potential.TwoPowerSphericalPotential(
            amp=1.0, a=1.0, alpha=alpha, beta=beta
        )
        Ra = numpy.array([R])
        tol = 5e-16 * (20.0 + abs(beta))
        for got, want in (
            (pot.Rforce(R, 0.0, use_physical=False), fR),
            (eval_force_c(pot, Ra, 0.0 * Ra)[0][0], fR),
            (pot.R2deriv(R, 0.0, use_physical=False), d2),
            (eval_2ndderiv_c(pot, Ra, 0.0 * Ra, deriv="R2deriv")[0][0], d2),
        ):
            assert abs(got / want - 1.0) < tol, (alpha, beta, R, got, want)
    # an array mixing a finite force with one that overflows (R = 8 at
    # beta = -500: ~9^501) keeps the finite one: the Euler series rescales
    # each entry on its own (a shared rescaling NaN'ed it)
    pot = potential.TwoPowerSphericalPotential(amp=1.0, a=1.0, alpha=2.9, beta=-500.0)
    # R = 8 below the split, R = 20 above it (whose constants overflow too)
    Ra = numpy.array([0.01, 8.0, 20.0])
    with numpy.errstate(over="ignore"):
        for got in (
            pot.Rforce(Ra, 0.0 * Ra, use_physical=False),
            eval_force_c(pot, Ra, 0.0 * Ra)[0],
        ):
            got = numpy.asarray(got)
            assert abs(got[0] / -295893.15211491261 - 1.0) < 5e-16 * 520.0, got
            # beyond float64 (~9^501, ~20^501): non-finite, without raising
            assert not numpy.any(numpy.isfinite(got[1:])), got


def test_twopower_c_matches_python_all_derivatives():
    # C and python forces and second derivatives agree to 1e-14 over alpha,
    # beta (below beta ~ 8, where (1+x)^-beta costs beta eps) and r/a
    # = 1e-10..1e6, on and off the plane; Phi'' (which crosses zero for
    # alpha < 1) against its conditioning scale 4 pi rho + 2 Phi'/r
    from galpy import potential
    from galpy.potential.interpRZPotential import eval_2ndderiv_c, eval_force_c

    r = 10.0 ** numpy.linspace(-10.0, 6.0, 33) * _GOLD_A
    for alpha in (0.0, 0.5, 1.0, 1.5, 1.999999999999, 2.5, 2.9):
        for beta in (2.0001, 2.5, 2.999999999999, 3.000000000001, 3.5, 4.5, 7.0):
            pot = potential.TwoPowerSphericalPotential(
                amp=1.0, a=_GOLD_A, alpha=alpha, beta=beta
            )
            for R, z in ((r, 0.0 * r), (0.6 * r, 0.8 * r)):
                f1 = as_numpy(potential.evaluatez2derivs(pot, r, 0.0 * r))  # Phi'/r
                d2 = as_numpy(potential.evaluateR2derivs(pot, r, 0.0 * r))  # Phi''
                scale = numpy.fabs(d2) + 4.0 * f1
                for cfn, pyfn, kw, sc in (
                    (eval_force_c, potential.evaluateRforces, {}, None),
                    (eval_force_c, potential.evaluatezforces, {"zforce": True}, None),
                    (
                        eval_2ndderiv_c,
                        potential.evaluateR2derivs,
                        {"deriv": "R2deriv"},
                        scale,
                    ),
                    (
                        eval_2ndderiv_c,
                        potential.evaluatez2derivs,
                        {"deriv": "z2deriv"},
                        scale,
                    ),
                    (
                        eval_2ndderiv_c,
                        potential.evaluateRzderivs,
                        {"deriv": "Rzderiv"},
                        None,
                    ),
                ):
                    got = cfn(pot, R, z, **kw)[0]
                    ref = as_numpy(pyfn(pot, R, z))
                    nz = ref != 0.0  # z = 0: zforce and Rzderiv vanish
                    assert numpy.all(got[~nz] == 0.0)
                    den = numpy.fabs(ref) if sc is None else sc
                    err = numpy.fabs(got - ref)[nz] / den[nz]
                    assert numpy.all(err < 1e-14), (alpha, beta, pyfn, err)


def test_twopower_orbit_energy_beta3():
    # an orbit integrated in C (forces, and the planar dxdv's R2deriv) at
    # beta = 3 - 1e-12, where the old hyp2f1 forces were 1e-3 off and so
    # inconsistent with Phi: E is conserved, and C matches python
    from galpy.orbit import Orbit

    pot = potential.TwoPowerSphericalPotential(
        amp=1.0, a=1.3, alpha=0.5, beta=2.999999999999, normalize=1.0
    )
    ts = numpy.linspace(0.0, 30.0, 301)
    oc = Orbit([3.0, 0.1, 0.4, 0.5, 0.05, 0.0])
    op = Orbit([3.0, 0.1, 0.4, 0.5, 0.05, 0.0])
    oc.integrate(ts, pot, method="dop853_c")
    op.integrate(ts, pot, method="dop853")
    E = as_numpy(oc.E(ts, pot=pot, use_physical=False))
    assert numpy.amax(numpy.fabs(E / E[0] - 1.0)) < 1e-10
    assert numpy.amax(numpy.fabs(as_numpy(oc.R(ts) - op.R(ts)))) < 1e-8
    assert numpy.amax(numpy.fabs(as_numpy(oc.z(ts) - op.z(ts)))) < 1e-8
    dc, dp = Orbit([3.0, 0.1, 0.4, 0.0]), Orbit([3.0, 0.1, 0.4, 0.0])
    dc.integrate_dxdv([1.0, 0.0, 0.0, 0.0], ts[:101], pot, method="dop853_c")
    dp.integrate_dxdv([1.0, 0.0, 0.0, 0.0], ts[:101], pot, method="dop853")
    dxc, dxp = as_numpy(dc.getOrbit_dxdv()), as_numpy(dp.getOrbit_dxdv())
    assert numpy.amax(numpy.fabs(dxc - dxp)) < 1e-8 * numpy.amax(numpy.fabs(dxp))


def test_twopower_mass_inf_large_beta():
    # B(3-alpha, beta-3), not a ratio of Gammas that overflows to inf/inf
    from galpy import potential

    for beta, ref in ((180.0, 3.7554903887288409e-4), (60.0, special.beta(1.5, 57.0))):
        pot = potential.TwoPowerSphericalPotential(amp=1.0, a=1.0, alpha=1.5, beta=beta)
        got = pot.mass(numpy.inf, use_physical=False)  # NaN before
        # scipy's beta itself is 1e-13 off at beta = 180
        assert abs(got / ref - 1.0) < 2e-13, f"beta={beta}: {got} vs {ref}"


@pytest.mark.parametrize("x,rz", _GOLD_BURKERT_RZ)
def test_burkert_Rzderiv_small_r_accuracy(x, rz):
    # Rzderiv = R z (Phi'' - Phi'/r) / r^2 cancels to O(r) at r << a; summed
    # directly (was 2e-4 off at r/a = 1e-12, python and C)
    from galpy import potential
    from galpy.potential.interpRZPotential import eval_2ndderiv_c

    pot = potential.BurkertPotential(amp=1.0, a=_GOLD_A)
    R, z = 0.6 * x * _GOLD_A, 0.8 * x * _GOLD_A
    got = potential.evaluateRzderivs(pot, R, z)
    assert abs(got / rz - 1.0) < 2e-14, f"python: {got} vs {rz}"
    got = eval_2ndderiv_c(pot, numpy.array([R]), numpy.array([z]), deriv="Rzderiv")
    assert abs(got[0][0] / rz - 1.0) < 2e-14, f"C: {got[0][0]} vs {rz}"


def test_radial_edge_limits_numpy():
    # finite (or genuinely infinite) limits where the numpy formula was NaN
    from galpy import potential

    inf = numpy.inf
    a, amp = 1.5, 2.0
    tp = potential.TwoPowerSphericalPotential(amp=amp, a=a, alpha=1.5, beta=3.5)
    ein = potential.EinastoPotential(amp=amp, h=a, n=2.0)
    bur = potential.BurkertPotential(amp=amp, a=a)
    mtot_ein = 4.0 * numpy.pi * a**3.0 * 2.0 * special.gamma(6.0) * amp
    cases = [
        (potential.NFWPotential(amp=amp, a=a).mass(inf, use_physical=False), inf),
        (tp.mass(inf, use_physical=False), amp * numpy.pi / 2.0),  # B(3/2, 1/2)
        (bur.mass(0.0, use_physical=False), 0.0),
        (bur.mass(inf, use_physical=False), inf),
        (potential.evaluatePotentials(bur, 0.0, 0.0), -(numpy.pi**2) * a**2 * amp),
        (ein.mass(0.0, use_physical=False), 0.0),
        (ein.mass(inf, use_physical=False), mtot_ein),
        (
            potential.evaluateDensities(
                potential.IsochronePotential(amp=amp, b=a), inf, 0.0
            ),
            0.0,
        ),
        (
            potential.evaluateDensities(
                potential.LogarithmicHaloPotential(amp=amp, core=0.3), inf, 0.0
            ),
            0.0,
        ),
        (
            potential.evaluateDensities(potential.KeplerPotential(amp=amp), 0.0, 0.0),
            0.0,
        ),
    ]
    for got, ref in cases:
        assert got == ref or abs(got / ref - 1.0) < 1e-14, f"{got} vs {ref}"
    # the finite limits are the limits: approached from inside the domain
    assert abs(tp.mass(1e10, use_physical=False) / (amp * numpy.pi / 2.0) - 1) < 1e-4
    assert abs(ein.mass(1e5, use_physical=False) / mtot_ein - 1.0) < 1e-12
    assert (
        abs(
            potential.evaluatePotentials(bur, 1e-9, 0.0) / (-(numpy.pi**2) * a**2 * amp)
            - 1
        )
        < 1e-8
    )


def test_burkert_einasto_mass_with_z_uses_general_implementation():
    # mass(R, z) goes to the general integration over the slab R' < R,
    # |z'| < z: bounded by the enclosed spherical masses at min(R, z) and at
    # sqrt(R^2 + z^2)
    from galpy import potential

    R, z = 1.0, 0.5
    for pot in (
        potential.BurkertPotential(amp=2.0, a=1.5),
        potential.EinastoPotential(amp=2.0, h=1.5, n=2.0),
    ):
        m = pot.mass(R, z=z, use_physical=False)
        assert pot.mass(min(R, z), use_physical=False) < m
        assert m < pot.mass(numpy.sqrt(R**2 + z**2), use_physical=False)


def test_small_r_accuracy_c():
    # the C implementations (orbit integration, interpRZPotential(use_c))
    # against the same 50-digit references as the python ones above
    from galpy import potential
    from galpy.potential.interpRZPotential import (
        eval_2ndderiv_c,
        eval_force_c,
        eval_potential_c,
    )

    def c(fn, pot, r, **kw):
        return fn(pot, numpy.array([r]), numpy.array([0.0]), **kw)[0][0]

    checks = []
    nfw = potential.NFWPotential(amp=1.0, a=_GOLD_A)
    for x, phi, dphidr, d2phidr2, _ in _GOLD_NFW:
        r = x * _GOLD_A
        checks += [
            (c(eval_potential_c, nfw, r), phi),
            (-c(eval_force_c, nfw, r), dphidr),
            (c(eval_2ndderiv_c, nfw, r, deriv="R2deriv"), d2phidr2),
        ]
    bur = potential.BurkertPotential(amp=1.0, a=_GOLD_A)
    for x, phi, rforce in _GOLD_BURKERT:
        r = x * _GOLD_A
        checks += [
            (c(eval_potential_c, bur, r), phi),
            (c(eval_force_c, bur, r), rforce),
        ]
    for n, s, phi, rforce in _GOLD_EINASTO:
        ein = potential.EinastoPotential(amp=1.0, h=_GOLD_A, n=n)
        r = s * _GOLD_A
        checks += [
            (c(eval_potential_c, ein, r), phi),
            (c(eval_force_c, ein, r), rforce),
        ]
    for alpha, beta, x, phi in _GOLD_TWOPOWER:
        if x == 0:
            continue  # the C force/potential grid never evaluates r = 0
        tp = potential.TwoPowerSphericalPotential(
            amp=1.0, a=_GOLD_A, alpha=alpha, beta=beta
        )
        checks.append((c(eval_potential_c, tp, x * _GOLD_A), phi))
    errs = [abs(got / ref - 1.0) for got, ref in checks]
    assert max(errs) < 5e-14, f"max rel err {max(errs)}"


def test_small_r_c_matches_python_all_derivatives():
    # every C function touched by the small-r rewrite (3D forces and second
    # derivatives off the plane, and the planar ones through an orbit
    # integration) agrees with the python implementation near the center
    from galpy import potential
    from galpy.orbit import Orbit
    from galpy.potential.interpRZPotential import (
        eval_2ndderiv_c,
        eval_force_c,
        eval_potential_c,
    )

    R = numpy.array([1e-6, 1e-3, 0.05, 0.2, 0.4]) * _GOLD_A
    z = 0.6 * R
    for pot in (
        potential.NFWPotential(amp=1.0, a=_GOLD_A),
        potential.BurkertPotential(amp=1.0, a=_GOLD_A),
        potential.TwoPowerSphericalPotential(amp=1.0, a=_GOLD_A, alpha=0.5, beta=4.0),
    ):
        for got, ref in (
            (eval_potential_c(pot, R, z)[0], potential.evaluatePotentials(pot, R, z)),
            (eval_force_c(pot, R, z)[0], potential.evaluateRforces(pot, R, z)),
            (
                eval_force_c(pot, R, z, zforce=True)[0],
                potential.evaluatezforces(pot, R, z),
            ),
            (
                eval_2ndderiv_c(pot, R, z, deriv="R2deriv")[0],
                potential.evaluateR2derivs(pot, R, z),
            ),
            (
                eval_2ndderiv_c(pot, R, z, deriv="z2deriv")[0],
                potential.evaluatez2derivs(pot, R, z),
            ),
            (
                eval_2ndderiv_c(pot, R, z, deriv="Rzderiv")[0],
                potential.evaluateRzderivs(pot, R, z),
            ),
        ):
            assert numpy.all(numpy.fabs(as_numpy(got / ref) - 1.0) < 1e-12), (
                pot,
                got,
                ref,
            )
    # planar C force and R2deriv: an orbit (and its dxdv) confined to r < a/4
    for pot in (
        potential.NFWPotential(amp=1.0, a=10.0),
        potential.BurkertPotential(amp=1.0, a=10.0),
    ):
        ts = numpy.linspace(0.0, 3.0, 31)
        oc, op = Orbit([0.5, 0.05, 0.3, 0.2]), Orbit([0.5, 0.05, 0.3, 0.2])
        oc.integrate(ts, pot, method="dop853_c")
        op.integrate(ts, pot, method="dop853")
        assert numpy.amax(numpy.fabs(as_numpy(oc.R(ts) - op.R(ts)))) < 1e-8
        assert numpy.amax(as_numpy(oc.r(ts))) < 2.5  # inside the small-r branch
        dc, dp = Orbit([0.5, 0.05, 0.3, 0.2]), Orbit([0.5, 0.05, 0.3, 0.2])
        dc.integrate_dxdv([1.0, 0.0, 0.0, 0.0], ts, pot, method="dopr54_c")
        dp.integrate_dxdv([1.0, 0.0, 0.0, 0.0], ts, pot, method="odeint")
        assert (
            numpy.amax(numpy.fabs(as_numpy(dc.getOrbit_dxdv() - dp.getOrbit_dxdv())))
            < 1e-6
        )


# special.pow_or_inf: x**y for a Python float, inf (not OverflowError) beyond
# float64; exact x**y just below the overflow threshold and for arrays
def test_special_pow_or_inf():
    from galpy.util import special

    assert special.pow_or_inf(0.1, -500.0) == numpy.inf
    # 2**1024 overflows; 2**(1024 - 1e-8) is within 1e-6 of log(max) yet finite
    assert special.pow_or_inf(2.0, 1024.0) == numpy.inf
    assert special.pow_or_inf(2.0, 1024.0 - 1e-8) == 2.0 ** (1024.0 - 1e-8)
    assert special.pow_or_inf(3.0, 2.5) == 3.0**2.5
    x = numpy.array([0.5, 2.0])
    numpy.testing.assert_array_equal(special.pow_or_inf(x, 3.0), x**3.0)


class mockTruncatedNFWPotentialn2(potential.TruncatedNFWPotential):
    def __init__(self):
        potential.TruncatedNFWPotential.__init__(self, amp=1.3, a=0.7, rc=1.5, n=2)


class mockTruncatedTwoPowerPotentialbeta2p5(
    potential.TruncatedTwoPowerSphericalPotential
):
    def __init__(self):
        potential.TruncatedTwoPowerSphericalPotential.__init__(
            self, amp=1.3, a=0.7, beta=2.5, rc=1.5, n=2
        )


class mockTimeDependentTruncatedTwoPowerPotential(
    potential.TruncatedTwoPowerSphericalPotential
):
    def __init__(self):
        tgrid = numpy.linspace(-1.0, 3.0, 9)
        potential.TruncatedTwoPowerSphericalPotential.__init__(
            self,
            amp=1.3,
            a=0.7,
            beta=4.7,
            rc=1.5 + 0.5 * numpy.sin(tgrid),
            n=1,
            tgrid=tgrid,
            interpolate=True,
        )


class mockTimeDependentTruncatedHernquistPotential(
    potential.TruncatedHernquistPotential
):
    def __init__(self):
        tgrid = numpy.linspace(-1.0, 3.0, 9)
        potential.TruncatedHernquistPotential.__init__(
            self, amp=1.3, a=0.7, rc=1.5 + 0.5 * numpy.sin(tgrid), n=1, tgrid=tgrid
        )


# Tests of TriaxialStaeckelWrapperPotential
def _triaxial_staeckel_points(n):
    rng = numpy.random.RandomState(1)
    x = rng.normal(size=(3, n))
    x *= rng.uniform(0.05, 2.5, n) / numpy.sqrt(numpy.sum(x**2.0, axis=0))
    return numpy.hypot(x[0], x[1]), x[2], numpy.arctan2(x[1], x[0])


_SECOND_DERIVS = (
    "R2deriv",
    "z2deriv",
    "Rzderiv",
    "phi2deriv",
    "Rphideriv",
    "phizderiv",
)


# Test that a potential that is already of Staeckel form is not changed
def test_TriaxialStaeckelWrapperPotential_exact():
    from galpy.potential import (
        PerfectEllipsoidPotential,
        TriaxialStaeckelWrapperPotential,
    )

    pot = PerfectEllipsoidPotential(amp=1.0, a=1.0, b=0.8, c=0.6)
    R, z, phi = _triaxial_staeckel_points(200)
    # also in the symmetry planes
    z[:20], phi[20:40], phi[40:60] = 0.0, 0.0, numpy.pi / 2.0
    for kw in ({}, {"u0": 0.7, "p0": 1.0, "q0": 0.4}):
        wrap = TriaxialStaeckelWrapperPotential(
            pot=pot, delta1=0.6, delta2=numpy.sqrt(0.28), **kw
        )
        for func, tol in (
            *((f, 1e-9) for f in ("__call__", "Rforce", "zforce", "phitorque")),
            *((f, 1e-6) for f in ("dens", *_SECOND_DERIVS)),
        ):
            assert numpy.all(
                numpy.fabs(
                    as_numpy(
                        getattr(wrap, func)(R, z, phi=phi)
                        - getattr(pot, func)(R, z, phi=phi)
                    )
                )
                < tol
            ), (
                f"TriaxialStaeckelWrapperPotential changes {func} of a Staeckel potential"
            )
    return None


# Test the second derivatives for potentials that are not of Staeckel form
def test_TriaxialStaeckelWrapperPotential_2ndderivs():
    from galpy.potential import (
        LogarithmicHaloPotential,
        TriaxialStaeckelWrapperPotential,
    )

    delta1, delta2 = 0.33, 0.46
    pot = LogarithmicHaloPotential(normalize=1.0, b=0.9, q=0.75, core=0.2)
    wrap = TriaxialStaeckelWrapperPotential(pot=pot, delta1=delta1, delta2=delta2)
    R, z, phi = _triaxial_staeckel_points(100)
    dx = 1e-5
    for func, force, d in zip(
        _SECOND_DERIVS,
        ("Rforce", "zforce", "Rforce", "phitorque", "Rforce", "zforce"),
        ((1, 0, 0), (0, 1, 0), (0, 1, 0), (0, 0, 1), (0, 0, 1), (0, 0, 1)),
    ):
        plus, minus = (
            as_numpy(
                getattr(wrap, force)(
                    R + s * dx * d[0], z + s * dx * d[1], phi=phi + s * dx * d[2]
                )
            )
            for s in (1.0, -1.0)
        )
        second = as_numpy(getattr(wrap, func)(R, z, phi=phi))
        diff = numpy.fabs(second + (plus - minus) / 2.0 / dx)
        assert numpy.all(diff < 1e-3) and numpy.median(diff) < 1e-7, (
            f"{func} of TriaxialStaeckelWrapperPotential is not a derivative"
        )
        assert numpy.ndim(as_numpy(getattr(wrap, func)(R[0], z[0], phi=phi[0]))) == 0
    # Through points on the focal curves: the change of the force along a line is the
    # integral of the second derivatives; where lambda = mu (x=0) and mu = nu (y=0)
    Dx, Dy = delta1**2.0 + delta2**2.0, delta2**2.0
    t = numpy.concatenate(([0.0], numpy.geomspace(1e-7, 0.05, 60)))
    t = numpy.concatenate((-t[::-1], t[1:]))
    node, weight = numpy.polynomial.legendre.leggauss(8)
    width = 0.5 * numpy.diff(t)[:, None]
    s = (0.5 * (t[1:] + t[:-1])[:, None] + width * node).ravel()
    for point in (
        (0.0, delta1 * 0.8, numpy.sqrt(Dx) * 0.6),
        (numpy.sqrt(0.7 / Dx) * delta1, 0.0, numpy.sqrt((Dx + 0.7) / Dx) * delta2),
    ):
        # a direction in which all of (R,z,phi) change
        direc = numpy.array([0.48, 0.64, 0.6])
        x, y, zs = (p + n * s for p, n in zip(point, direc))
        Rs, phis = numpy.hypot(x, y), numpy.arctan2(y, x)
        dR = (x * direc[0] + y * direc[1]) / Rs
        dphi = (x * direc[1] - y * direc[0]) / Rs**2.0
        change = numpy.sum(
            (width * weight).ravel()
            * (
                as_numpy(wrap.Rzderiv(Rs, zs, phi=phis)) * dR
                + as_numpy(wrap.z2deriv(Rs, zs, phi=phis)) * direc[2]
                + as_numpy(wrap.phizderiv(Rs, zs, phi=phis)) * dphi
            )
        )
        x, y, zs = (p + n * numpy.array([-0.05, 0.05]) for p, n in zip(point, direc))
        force = as_numpy(wrap.zforce(numpy.hypot(x, y), zs, phi=numpy.arctan2(y, x)))
        assert numpy.fabs(change + force[1] - force[0]) < 1e-5, (
            "The second derivatives of TriaxialStaeckelWrapperPotential are wrong "
            "close to a focal curve"
        )
    return None


# Test the potential and the forces for potentials that are not of Staeckel form
def test_TriaxialStaeckelWrapperPotential_general():
    from galpy.potential import (
        LogarithmicHaloPotential,
        MiyamotoNagaiPotential,
        TriaxialNFWPotential,
        TriaxialStaeckelWrapperPotential,
    )

    delta1, delta2, u0, p0 = 0.33, 0.46, 1.6, 0.5
    R, z, phi = _triaxial_staeckel_points(100)
    dx = 1e-5
    for pot in (
        LogarithmicHaloPotential(normalize=1.0, b=0.9, q=0.75, core=0.2),
        MiyamotoNagaiPotential(a=0.4, b=0.1, normalize=0.6)
        + TriaxialNFWPotential(normalize=0.4, a=2.0, b=0.9, c=0.75),
    ):
        wrap = TriaxialStaeckelWrapperPotential(
            pot=pot, delta1=delta1, delta2=delta2, u0=u0, p0=p0
        )
        for func, d in (
            ("Rforce", (dx, 0.0, 0.0)),
            ("zforce", (0.0, dx, 0.0)),
            ("phitorque", (0.0, 0.0, dx)),
        ):
            deriv = as_numpy(
                wrap(R + d[0], z + d[1], phi=phi + d[2])
                - wrap(R - d[0], z - d[1], phi=phi - d[2])
            ) / (2.0 * dx)
            force = as_numpy(getattr(wrap, func)(R, z, phi=phi))
            assert numpy.all(numpy.fabs(force + deriv) < 1e-3), (
                f"{func} of TriaxialStaeckelWrapperPotential is not a derivative"
            )
            assert numpy.median(numpy.fabs(force + deriv)) < 1e-8, (
                f"{func} of TriaxialStaeckelWrapperPotential is not a derivative"
            )
            # scalar input gives scalar output
            assert (
                numpy.ndim(as_numpy(getattr(wrap, func)(R[0], z[0], phi=phi[0]))) == 0
            )
            assert numpy.isclose(
                as_numpy(getattr(wrap, func)(R[0], z[0], phi=phi[0])),
                force[0],
                rtol=1e-12,
            )
        # close to the wrapped potential on the reference ellipsoid at z=0 for
        # mu > delta2^2 and outside it on the line with mu = mu0, up to the corrections
        u = numpy.array([u0, u0, u0, 1.8, 2.5])
        p = numpy.array([0.2, 0.7, 1.4, p0, p0])
        x = delta1 * numpy.sinh(u) * numpy.cos(p)
        y = delta1 * numpy.cosh(u) * numpy.sin(p)
        args = (numpy.hypot(x, y), numpy.zeros(5))
        phis = numpy.arctan2(y, x)
        assert numpy.allclose(
            as_numpy(wrap(*args, phi=phis)),
            as_numpy(evaluatePotentials(pot, *args, phi=phis)),
            atol=1e-2,
        ), "TriaxialStaeckelWrapperPotential is not close on its reference lines"
        # does not diverge where two coordinates meet at a focus
        # (x = 0, on y^2/delta1^2 + z^2/(delta1^2 + delta2^2) = 1)
        t = numpy.linspace(0.1, 1.4, 8)
        y0 = delta1 * numpy.cos(t)
        z0 = numpy.sqrt(delta1**2.0 + delta2**2.0) * numpy.sin(t)
        for x0 in (0.0, 1e-4):
            for func, evaluate in (
                ("__call__", evaluatePotentials),
                ("Rforce", evaluateRforces),
                ("zforce", evaluatezforces),
            ):
                args = (numpy.hypot(x0, y0), z0)
                phis = numpy.arctan2(y0, x0)
                assert numpy.all(
                    numpy.fabs(
                        as_numpy(
                            getattr(wrap, func)(*args, phi=phis)
                            - evaluate(pot, *args, phi=phis)
                        )
                    )
                    < 20.0
                ), "TriaxialStaeckelWrapperPotential diverges at a focal curve"
    return None


# Test that the potential and the force are continuous at the curves where two of the
# ellipsoidal coordinates meet
def test_TriaxialStaeckelWrapperPotential_continuous():
    from galpy.potential import (
        LogarithmicHaloPotential,
        TriaxialStaeckelWrapperPotential,
    )

    halo = LogarithmicHaloPotential(normalize=1.0, b=0.9, q=0.75, core=0.2)
    delta1, delta2 = 0.33, 0.46
    wrap = TriaxialStaeckelWrapperPotential(
        pot=halo, delta1=delta1, delta2=delta2, u0=1.4
    )
    # points on the y axis (z axis) are on these curves at delta1 (the other two)
    for axis, focus in (
        ("y", delta1),
        ("z", delta2),
        ("z", numpy.sqrt(delta1**2.0 + delta2**2.0)),
    ):
        diffs = []
        for eps in (1e-3, 1e-4, 1e-6, 1e-8):
            x = focus + eps * numpy.array([-1.0, 1.0])
            tiny = numpy.full(2, 1e-8)
            R, z = (x, tiny) if axis == "y" else (tiny, x)
            phi = numpy.pi / 2.0
            force = as_numpy(
                wrap.Rforce(R, z, phi=phi)
                if axis == "y"
                else wrap.zforce(R, z, phi=phi)
            )
            diffs.append(numpy.fabs((force[1] - force[0]) / force[0]))
            assert (
                numpy.fabs(numpy.diff(as_numpy(wrap(R, z, phi=phi)))[0]) < 50.0 * eps
            ), "TriaxialStaeckelWrapperPotential is not continuous at a focal curve"
        assert diffs[1] < 0.2 * diffs[0] and numpy.all(numpy.array(diffs[1:]) < 0.02), (
            "The force of TriaxialStaeckelWrapperPotential is not continuous at a "
            "focal curve"
        )
    return None


# Test the axisymmetric limit: OblateStaeckelWrapperPotential, except for the
# correction at the focus, which is only zero for a potential of Staeckel form
def test_TriaxialStaeckelWrapperPotential_oblate():
    from galpy.potential import (
        KuzminKutuzovStaeckelPotential,
        LogarithmicHaloPotential,
        OblateStaeckelWrapperPotential,
        TriaxialStaeckelWrapperPotential,
    )

    R, z, phi = _triaxial_staeckel_points(100)
    for pot, delta1, tol in (
        # (the difference decreases as delta1^2)
        (KuzminKutuzovStaeckelPotential(normalize=1.0, ac=5.0, Delta=0.5), 1e-2, 1e-4),
        (KuzminKutuzovStaeckelPotential(normalize=1.0, ac=5.0, Delta=0.5), 1e-3, 1e-6),
        (KuzminKutuzovStaeckelPotential(normalize=1.0, ac=5.0, Delta=0.5), 1e-4, 1e-8),
        (LogarithmicHaloPotential(normalize=1.0, q=0.75, core=0.2), 1e-3, 1e-3),
    ):
        oblate = OblateStaeckelWrapperPotential(pot=pot, delta=0.5)
        wrap = TriaxialStaeckelWrapperPotential(pot=pot, delta1=delta1, delta2=0.5)
        diff = as_numpy(wrap(R, z, phi=phi) - oblate(R, z))
        assert numpy.median(numpy.fabs(diff)) < tol, (
            "TriaxialStaeckelWrapperPotential does not go to OblateStaeckelWrapperPotential"
        )
    return None


# Test the potential and the forces close to the z axis for small delta1, where the
# range of mu is very small
def test_TriaxialStaeckelWrapperPotential_smalldelta1():
    from galpy.potential import (
        KuzminKutuzovStaeckelPotential,
        LogarithmicHaloPotential,
        PerfectEllipsoidPotential,
        TriaxialStaeckelWrapperPotential,
    )

    R, z = numpy.meshgrid(
        [1e-7, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0], [0.1, 0.4, 1.3, 2.0]
    )
    R, z = R.ravel(), z.ravel()
    phi = numpy.linspace(0.1, 6.0, len(R))
    for delta1, tol in ((1e-2, 1e-6), (1e-3, 1e-3)):
        pot = PerfectEllipsoidPotential(
            amp=1.0, a=1.0, b=numpy.sqrt(1.0 - delta1**2.0), c=0.6
        )
        wrap = TriaxialStaeckelWrapperPotential(
            pot=pot, delta1=delta1, delta2=numpy.sqrt(0.64 - delta1**2.0)
        )
        assert numpy.all(
            numpy.fabs(as_numpy(wrap(R, z, phi=phi) - pot(R, z, phi=phi))) < 1e-6
        ), (
            "TriaxialStaeckelWrapperPotential with a small delta1 changes a Staeckel potential"
        )
        for func in ("Rforce", "zforce", "phitorque"):
            diff = as_numpy(
                getattr(wrap, func)(R, z, phi=phi) - getattr(pot, func)(R, z, phi=phi)
            )
            assert numpy.all(numpy.fabs(diff) < tol), (
                f"TriaxialStaeckelWrapperPotential with a small delta1 changes {func} of a Staeckel potential"
            )
    # an axisymmetric potential with the smallest delta1 of actionAngleStaeckelTriaxial
    pot = KuzminKutuzovStaeckelPotential(normalize=1.0, ac=5.0, Delta=0.8)
    wrap = TriaxialStaeckelWrapperPotential(pot=pot, delta1=1e-4, delta2=0.8)
    assert numpy.all(numpy.fabs(as_numpy(wrap(R, z, phi=phi) - pot(R, z))) < 1e-5), (
        "TriaxialStaeckelWrapperPotential with a small delta1 changes an axisymmetric Staeckel potential"
    )
    far = R > 5e-4
    for func in ("Rforce", "zforce"):
        diff = as_numpy(getattr(wrap, func)(R, z, phi=phi) - getattr(pot, func)(R, z))
        assert numpy.all(numpy.fabs(diff[far]) < 1e-3), (
            f"TriaxialStaeckelWrapperPotential with a small delta1 changes {func} of an axisymmetric Staeckel potential"
        )
    # not axisymmetric for a delta1 that is not small
    halo = LogarithmicHaloPotential(normalize=1.0, q=0.75, core=0.2)
    wrap = TriaxialStaeckelWrapperPotential(pot=halo, delta1=0.33, delta2=0.46)
    assert wrap.isNonAxi and abs(float(wrap.phitorque(0.5, 0.2, phi=0.4))) > 0.05
    return None


# Test that the actions in the Staeckel approximation are exactly conserved
def test_TriaxialStaeckelWrapperPotential_actions():
    from galpy.actionAngle import actionAngleStaeckelTriaxial
    from galpy.orbit import Orbit
    from galpy.potential import (
        LogarithmicHaloPotential,
        TriaxialStaeckelWrapperPotential,
    )

    setup = {"delta1": 0.33, "delta2": 0.46}
    wrap = TriaxialStaeckelWrapperPotential(
        pot=LogarithmicHaloPotential(normalize=1.0, b=0.9, q=0.75, core=0.2), **setup
    )
    aA = actionAngleStaeckelTriaxial(pot=wrap, **setup)
    ts = numpy.linspace(0.0, 3.0, 11)
    # a short-axis tube and a box
    for vxvv in ([1.0, 0.2, 0.9, 0.1, 0.2, 0.3], [0.8, 0.05, 0.05, 0.3, 0.6, 1.4]):
        o = Orbit(vxvv)
        o.integrate(ts, wrap, method="dop853")
        js = aA(o.R(ts), o.vR(ts), o.vT(ts), o.z(ts), o.vz(ts), o.phi(ts))
        js = numpy.array([as_numpy(j) for j in js])
        assert numpy.all(numpy.std(js, axis=1) < 1e-8), (
            "Actions are not conserved in a TriaxialStaeckelWrapperPotential"
        )
    return None


# Test that potentials that do not accept arrays can be wrapped
def test_TriaxialStaeckelWrapperPotential_scalar_potential():
    from galpy.potential import (
        DoubleExponentialDiskPotential,
        TriaxialStaeckelWrapperPotential,
    )

    wrap = TriaxialStaeckelWrapperPotential(
        pot=DoubleExponentialDiskPotential(normalize=1.0, hr=0.4, hz=0.1)
    )
    R, z, phi = _triaxial_staeckel_points(3)
    for func in ("__call__", "Rforce"):
        out = as_numpy(getattr(wrap, func)(R, z, phi=phi))
        for o, *x in zip(out, R, z, phi):
            assert numpy.fabs(o - float(getattr(wrap, func)(*x[:2], phi=x[2]))) < 1e-10
    return None


# Test the errors
def test_TriaxialStaeckelWrapperPotential_errors():
    from galpy.potential import (
        DehnenSmoothWrapperPotential,
        LogarithmicHaloPotential,
        RotateAndTiltWrapperPotential,
        TriaxialStaeckelWrapperPotential,
    )

    pot = LogarithmicHaloPotential(normalize=1.0, b=0.9, q=0.75, core=0.2)
    for bad in (
        RotateAndTiltWrapperPotential(pot=pot, galaxy_pa=0.3),
        DehnenSmoothWrapperPotential(pot=pot, tform=-1.0, tsteady=3.0),
    ):
        with pytest.raises(ValueError, match="requires a static potential"):
            TriaxialStaeckelWrapperPotential(pot=bad)
    for kw in ({"delta1": 0.0}, {"delta2": -0.1}, {"delta1": numpy.nan}):
        with pytest.raises(ValueError, match="delta1 and delta2 have to be positive"):
            TriaxialStaeckelWrapperPotential(pot=pot, **kw)
    with pytest.raises(ValueError, match="p0 has to be between 0 and pi/2"):
        TriaxialStaeckelWrapperPotential(pot=pot, p0=0.0)
    return None


def test_RotateAndTiltWrapperPotential_evaluate_arrays():
    # The potential, unlike the forces, takes arrays of positions, but not of times
    from galpy.backend import use
    from galpy.potential import RotateAndTiltWrapperPotential, TriaxialNFWPotential

    pot = RotateAndTiltWrapperPotential(
        pot=TriaxialNFWPotential(normalize=1.0, a=2.0, b=0.8, c=0.6),
        inclination=0.3,
        galaxy_pa=0.4,
        offset=[0.1, 0.0, -0.1],
        center=[0.0, 0.2, 0.1],
    )
    R = numpy.array([[0.5, 1.0, numpy.inf], [1.5, 0.0, 0.3]])
    z = numpy.array([[0.1, -0.3, 0.2], [0.0, 0.2, 0.4]])
    phi = numpy.array([[0.2, 3.0, 1.0], [5.0, 0.0, 0.1]])
    out = as_numpy(pot(R, z, phi=phi))
    assert out.shape == R.shape
    for o, tR, tz, tphi in zip(out.flat, R.flat, z.flat, phi.flat):
        single = as_numpy(pot(tR, tz, phi=tphi))
        assert numpy.ndim(single) == 0
        assert numpy.fabs(o - single) < 1e-12
    # (jax and torch take those too)
    with use("numpy", force=True):
        pot = RotateAndTiltWrapperPotential(
            pot=TriaxialNFWPotential(normalize=1.0, b=0.8, c=0.6), galaxy_pa=0.4
        )
        with pytest.raises(TypeError, match="arrays of times"):
            pot(1.0, 0.1, phi=0.2, t=numpy.array([0.0, 1.0]))
    return None


def test_calc_potential_c_threads():
    # Threads that share a potential overwrote each other's forces when the
    # potential keeps its last force. The number of threads is set when galpy's
    # library is loaded, so run this in a new process
    import os
    import subprocess

    code = """
import numpy
from galpy import potential
from galpy.potential.interpRZPotential import calc_potential_c
mp = potential.MultipoleExpansionPotential.from_density(
    potential.MiyamotoNagaiPotential(a=0.5, b=0.2), L=4
)
R, z = numpy.linspace(0.1, 3.0, 101), numpy.linspace(-1.0, 1.0, 101)
for kw, func in (({}, mp), ({"rforce": True}, mp.Rforce), ({"zforce": True}, mp.zforce)):
    out, err = calc_potential_c(mp, R, z, **kw)
    ref = numpy.array([func(R, zz) for zz in z]).T
    assert err == 0 and numpy.amax(numpy.fabs(out - ref)) < 1e-10, str(kw)
"""
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "OMP_NUM_THREADS": "4"},
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    return None

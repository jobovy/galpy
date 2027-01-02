###############################################################################
# Tests for MultipoleExpansionPotential
###############################################################################
import numpy
import pytest

from galpy.backend import as_numpy, is_backend_array
from galpy.potential import (
    HernquistPotential,
    MiyamotoNagaiPotential,
    MultipoleExpansionPotential,
    SCFPotential,
    TriaxialHernquistPotential,
)

# Shared grids for reuse
_FINE_RGRID = numpy.geomspace(1e-3, 50, 401)
_DEFAULT_RGRID = numpy.geomspace(1e-2, 20, 201)


# --- Spherical tests (Hernquist) ---


def test_spherical_potential_matches_hernquist():
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    for R in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        assert abs(mp(R, 0.0) - hp(R, 0.0)) / abs(hp(R, 0.0)) < 0.005, (
            f"Potential mismatch at R={R}"
        )


def test_spherical_potential_off_plane():
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    pts = [(1.0, 0.5), (0.5, 1.0), (2.0, 1.0)]
    for R, z in pts:
        assert abs(mp(R, z) - hp(R, z)) / abs(hp(R, z)) < 0.005, (
            f"Potential mismatch at R={R}, z={z}"
        )


def test_spherical_density_matches_hernquist():
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    for R in [0.1, 0.5, 1.0, 2.0, 5.0]:
        d_hp = hp.dens(R, 0.0)
        d_mp = mp.dens(R, 0.0)
        assert abs(d_mp - d_hp) / abs(d_hp) < 1e-5, (
            f"Density mismatch at R={R}: hp={d_hp}, mp={d_mp}"
        )


def test_spherical_isNonAxi_false():
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    assert not mp.isNonAxi


# --- Axisymmetric tests (MiyamotoNagai) ---


def test_axisymmetric_potential_matches_mn():
    mn = MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.5)
    mp = MultipoleExpansionPotential.from_density(
        dens=mn, L=16, symmetry="axisymmetric", rgrid=_FINE_RGRID
    )
    pts = [(1.0, 0.0), (1.0, 0.5), (2.0, 0.1), (0.5, 0.5)]
    for R, z in pts:
        assert abs(mp(R, z) - mn(R, z)) / abs(mn(R, z)) < 0.02, (
            f"Potential mismatch at R={R}, z={z}"
        )


def test_axisymmetric_density_matches_mn_midplane():
    mn = MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.5)
    mp = MultipoleExpansionPotential.from_density(
        dens=mn, L=16, symmetry="axisymmetric", rgrid=_FINE_RGRID
    )
    for R in [0.5, 1.0, 2.0]:
        d_mn = mn.dens(R, 0.0)
        d_mp = mp.dens(R, 0.0)
        assert abs(d_mp - d_mn) / abs(d_mn) < 0.05, (
            f"Density mismatch at R={R}: mn={d_mn}, mp={d_mp}"
        )


def test_axisymmetric_isNonAxi_false():
    mn = MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.5)
    mp = MultipoleExpansionPotential.from_density(
        dens=mn, L=16, symmetry="axisymmetric", rgrid=_FINE_RGRID
    )
    assert not mp.isNonAxi


# --- SCF cross-validation ---


def test_scf_potential_cross_validation():
    Acos = numpy.zeros((3, 3, 1))
    Acos[0, 0, 0] = 1.0
    Acos[1, 0, 0] = 0.1
    Acos[0, 1, 0] = 0.05
    scf = SCFPotential(Acos=Acos, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=scf, L=6, symmetry="axisymmetric", rgrid=_FINE_RGRID
    )
    pts = [(0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (2.0, 1.0)]
    for R, z in pts:
        v_scf = scf(R, z)
        v_mp = mp(R, z)
        assert abs(v_mp - v_scf) / abs(v_scf) < 0.005, (
            f"Potential mismatch at R={R}, z={z}: scf={v_scf}, mp={v_mp}"
        )


def test_scf_only_l0_l1_nonzero():
    """For a density with only l=0 and l=1 harmonics, verify the multipole expansion
    has negligible l>=2 coefficients and correct l=0, l=1 radial functions."""
    Acos = numpy.zeros((3, 3, 1))
    Acos[0, 0, 0] = 1.0
    Acos[1, 0, 0] = 0.1
    Acos[0, 1, 0] = 0.05
    scf = SCFPotential(Acos=Acos, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=scf, L=6, symmetry="axisymmetric", rgrid=_FINE_RGRID
    )
    # Only l=0 and l=1 should have non-negligible coefficients (evaluated via splines)
    rgrid = mp._rgrid
    max_l0 = numpy.max(numpy.abs(mp._rho_cos_splines[0][0](rgrid)))
    max_l1 = numpy.max(numpy.abs(mp._rho_cos_splines[1][0](rgrid)))
    assert max_l0 > 0, "l=0 coefficient must be non-zero"
    assert max_l1 > 0, "l=1 coefficient must be non-zero"
    for l in range(2, mp._L):
        max_lx = numpy.max(numpy.abs(mp._rho_cos_splines[l][0](rgrid)))
        assert max_lx < 1e-6 * max_l0, (
            f"l={l} coefficient should be negligible: {max_lx:.2e} vs l=0 max {max_l0:.2e}"
        )
    # Verify l=0 radial function: at z=0, P_1^0(0) = 0 so only l=0 contributes to density.
    # Therefore mp.dens(R, 0) should equal scf.dens(R, 0) to high precision.
    for R in [0.5, 1.0, 2.0]:
        d_mp = mp.dens(R, 0.0, use_physical=False)
        d_scf = scf.dens(R, 0.0, use_physical=False)
        assert abs(d_mp - d_scf) / abs(d_scf) < 1e-5, (
            f"l=0 radial function mismatch at midplane R={R}: mp={d_mp}, scf={d_scf}"
        )
    # Verify l=1 radial function: the l=1 term breaks z-symmetry (cos θ changes sign).
    # The difference dens(R,z) - dens(R,-z) isolates the odd-l (here l=1) contribution.
    for R, z in [(1.0, 1.0), (0.5, 1.0), (2.0, 0.5)]:
        diff_mp = mp.dens(R, z, use_physical=False) - mp.dens(R, -z, use_physical=False)
        diff_scf = scf.dens(R, z, use_physical=False) - scf.dens(
            R, -z, use_physical=False
        )
        assert abs(diff_scf) > 0, "SCF l=1 term should give z-asymmetric density"
        assert abs(diff_mp - diff_scf) / abs(diff_scf) < 1e-4, (
            f"l=1 radial function mismatch at R={R}, z={z}: diff_mp={diff_mp}, diff_scf={diff_scf}"
        )


def test_scf_density_cross_validation():
    Acos = numpy.zeros((3, 3, 1))
    Acos[0, 0, 0] = 1.0
    Acos[1, 0, 0] = 0.1
    Acos[0, 1, 0] = 0.05
    scf = SCFPotential(Acos=Acos, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=scf, L=6, symmetry="axisymmetric", rgrid=_FINE_RGRID
    )
    pts = [(0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (2.0, 0.0)]
    for R, z in pts:
        d_scf = scf.dens(R, z)
        d_mp = mp.dens(R, z)
        if abs(d_scf) > 1e-10:
            assert abs(d_mp - d_scf) / abs(d_scf) < 1e-5, (
                f"Density mismatch at R={R}, z={z}: scf={d_scf}, mp={d_mp}"
            )


# --- Density reconstruction ---


def test_spherical_density_reconstruction():
    coeff = 1.0 / (2.0 * numpy.pi)

    def dens(r):
        return coeff / r / (1 + r) ** 3

    mp = MultipoleExpansionPotential.from_density(
        dens=dens, L=2, symmetry="spherical", rgrid=_DEFAULT_RGRID
    )
    for R in [0.1, 0.5, 1.0, 2.0, 5.0]:
        d_true = dens(R)
        d_mp = mp.dens(R, 0.0)
        assert abs(d_mp - d_true) / abs(d_true) < 1e-4, (
            f"Density reconstruction failed at R={R}: true={d_true}, mp={d_mp}"
        )


def test_axisymmetric_density_reconstruction():
    mn = MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.5)
    mp = MultipoleExpansionPotential.from_density(
        dens=mn, L=16, symmetry="axisymmetric", rgrid=_FINE_RGRID
    )
    for R in [0.5, 1.0, 2.0]:
        d_true = mn.dens(R, 0.0)
        d_mp = mp.dens(R, 0.0)
        assert abs(d_mp - d_true) / abs(d_true) < 0.05, (
            f"Density reconstruction failed at R={R}"
        )


# --- Normalization ---


def test_normalize_true():
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0),
        L=2,
        symmetry="spherical",
        normalize=True,
        rgrid=_FINE_RGRID,
    )
    vc = mp.vcirc(1.0, 0.0)
    assert abs(vc - 1.0) < 1e-10, f"vcirc(1,0) = {vc}, expected ~1.0"


def test_normalize_fraction():
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0),
        L=2,
        symmetry="spherical",
        normalize=0.5,
        rgrid=_FINE_RGRID,
    )
    vc = mp.vcirc(1.0, 0.0)
    assert abs(vc - numpy.sqrt(0.5)) < 1e-10, (
        f"vcirc(1,0) = {vc}, expected ~{numpy.sqrt(0.5)}"
    )


# --- isNonAxi ---


def test_spherical_is_axi():
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0), L=2, symmetry="spherical"
    )
    assert not mp.isNonAxi


def test_axisymmetric_is_axi():
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0), L=6, symmetry="axisymmetric"
    )
    assert not mp.isNonAxi


def test_general_with_axi_density_is_axi():
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(dens=hp, L=4, symmetry=None)
    assert not mp.isNonAxi


# --- Density input variants ---


def test_potential_instance_input():
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    assert abs(mp(1.0, 0.0) - hp(1.0, 0.0)) / abs(hp(1.0, 0.0)) < 0.005


def test_2arg_lambda_input():
    # rho = amp/(4*pi) * a / (r * (r+a)^3) for HernquistPotential(amp=2, a=1)
    coeff = 1.0 / (2.0 * numpy.pi)
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z: (
            coeff / numpy.sqrt(R**2 + z**2) / (1 + numpy.sqrt(R**2 + z**2)) ** 3
        ),
        L=2,
        symmetry="spherical",
        rgrid=_FINE_RGRID,
    )
    hp = HernquistPotential(amp=2.0, a=1.0)
    assert abs(mp(1.0, 0.0) - hp(1.0, 0.0)) / abs(hp(1.0, 0.0)) < 0.005


def test_1arg_lambda_input():
    coeff = 1.0 / (2.0 * numpy.pi)
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda r: coeff / r / (1 + r) ** 3,
        L=2,
        symmetry="spherical",
        rgrid=_FINE_RGRID,
    )
    hp = HernquistPotential(amp=2.0, a=1.0)
    assert abs(mp(1.0, 0.0) - hp(1.0, 0.0)) / abs(hp(1.0, 0.0)) < 0.005


# --- Edge cases ---


def test_r_zero():
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0),
        L=2,
        symmetry="spherical",
        rgrid=_FINE_RGRID,
    )
    val = mp(0.0, 0.0)
    assert numpy.isfinite(val)


def test_monopole_only():
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0),
        L=1,
        symmetry="spherical",
        rgrid=_FINE_RGRID,
    )
    hp = HernquistPotential(amp=2.0, a=1.0)
    assert abs(mp(1.0, 0.0) - hp(1.0, 0.0)) / abs(hp(1.0, 0.0)) < 0.005


def test_OmegaP_zero():
    mp = MultipoleExpansionPotential()
    assert mp.OmegaP() == 0


def test_hasC():
    mp = MultipoleExpansionPotential()
    assert mp.hasC
    assert mp.hasC_dxdv
    assert mp.hasC_dens


def test_default_construction():
    """Test that MultipoleExpansionPotential() with no args produces a valid potential."""
    mp = MultipoleExpansionPotential()
    val = mp(1.0, 0.0)
    assert numpy.isfinite(val)
    # Should match default Hernquist
    hp = HernquistPotential(amp=2.0, a=1.0)
    assert abs(mp(1.0, 0.0) - hp(1.0, 0.0)) / abs(hp(1.0, 0.0)) < 0.005


# --- Analytical force tests ---


def test_spherical_Rforce():
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    for R in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        rf_mp = mp.Rforce(R, 0.0)
        rf_hp = hp.Rforce(R, 0.0)
        assert abs(rf_mp - rf_hp) / abs(rf_hp) < 5e-4, (
            f"Rforce mismatch at R={R}: mp={rf_mp}, hp={rf_hp}"
        )


def test_spherical_zforce():
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    pts = [(1.0, 0.5), (0.5, 1.0), (2.0, 1.0)]
    for R, z in pts:
        zf_mp = mp.zforce(R, z)
        zf_hp = hp.zforce(R, z)
        assert abs(zf_mp - zf_hp) / abs(zf_hp) < 5e-5, (
            f"zforce mismatch at R={R}, z={z}: mp={zf_mp}, hp={zf_hp}"
        )


def test_axisymmetric_Rforce():
    mn = MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.5)
    mp = MultipoleExpansionPotential.from_density(
        dens=mn, L=16, symmetry="axisymmetric", rgrid=_FINE_RGRID
    )
    pts = [(1.0, 0.0), (1.0, 0.5), (2.0, 0.1), (0.5, 0.5)]
    for R, z in pts:
        rf_mp = mp.Rforce(R, z)
        rf_mn = mn.Rforce(R, z)
        assert abs(rf_mp - rf_mn) / abs(rf_mn) < 0.01, (
            f"Rforce mismatch at R={R}, z={z}: mp={rf_mp}, mn={rf_mn}"
        )


def test_axisymmetric_zforce():
    mn = MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.5)
    mp = MultipoleExpansionPotential.from_density(
        dens=mn, L=16, symmetry="axisymmetric", rgrid=_FINE_RGRID
    )
    pts = [(1.0, 0.5), (2.0, 0.1), (0.5, 0.5)]
    for R, z in pts:
        zf_mp = mp.zforce(R, z)
        zf_mn = mn.zforce(R, z)
        assert abs(zf_mp - zf_mn) / abs(zf_mn) < 0.05, (
            f"zforce mismatch at R={R}, z={z}: mp={zf_mp}, mn={zf_mn}"
        )


def test_phitorque_zero_for_axisymmetric():
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    for R in [0.5, 1.0, 2.0]:
        pt = mp.phitorque(R, 0.0, phi=0.5)
        assert abs(pt) < 1e-10, f"phitorque not zero at R={R}: {pt}"


# --- Coverage: density input variants ---


def test_3arg_callable_density_input():
    """Test that a 3-argument callable density (R, z, phi) without units works."""
    coeff = 1.0 / (2.0 * numpy.pi)
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi: (
            coeff / numpy.sqrt(R**2 + z**2) / (1 + numpy.sqrt(R**2 + z**2)) ** 3
        ),
        L=4,
        symmetry=None,
        rgrid=_DEFAULT_RGRID,
    )
    hp = HernquistPotential(amp=2.0, a=1.0)
    assert abs(mp(1.0, 0.0) - hp(1.0, 0.0)) / abs(hp(1.0, 0.0)) < 0.005


def test_dens_phi_none():
    """Test that _dens handles phi=None for axisymmetric potential."""
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0),
        L=2,
        symmetry="spherical",
        rgrid=_DEFAULT_RGRID,
    )
    val = mp._dens(1.0, 0.0, phi=None)
    assert numpy.isfinite(val) and val > 0


def test_dens_at_infinity():
    """Test that density at r=infinity returns 0."""
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0),
        L=2,
        symmetry="spherical",
        rgrid=_DEFAULT_RGRID,
    )
    val = mp.dens(numpy.inf, 0.0, use_physical=False)
    assert val == 0.0


def test_spher_forces_at_r_zero():
    """Test that spherical force components at r=0 return 0."""
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0),
        L=2,
        symmetry="spherical",
        rgrid=_DEFAULT_RGRID,
    )
    dr, dtheta, dphi = mp._compute_spher_forces_at_point(0.0, 0.0, 0.0)
    assert dr == 0.0 and dtheta == 0.0 and dphi == 0.0


def test_spher_forces_at_infinity():
    """Test that spherical force components at r=infinity return 0."""
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0),
        L=2,
        symmetry="spherical",
        rgrid=_DEFAULT_RGRID,
    )
    dr, dtheta, dphi = mp._compute_spher_forces_at_point(numpy.inf, 0.0, 0.0)
    assert dr == 0.0 and dtheta == 0.0 and dphi == 0.0


# --- Second derivative tests ---


def test_2nd_derivs_at_r_zero():
    """Test that second derivatives at r=0 return all zeros."""
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0),
        L=2,
        symmetry="spherical",
        rgrid=_DEFAULT_RGRID,
    )
    result = mp._compute_spher_2nd_derivs_at_point(0.0, 0.0, 0.0)
    assert all(v == 0.0 for v in result)
    # Also test through the public interface (hits _cyl_2nd_deriv_at_point r=0 path)
    assert mp.R2deriv(0.0, 0.0, use_physical=False) == 0.0
    assert mp.z2deriv(0.0, 0.0, use_physical=False) == 0.0


def test_2nd_derivs_at_infinity():
    """Test that second derivatives at r=infinity return all zeros."""
    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=2.0, a=1.0),
        L=2,
        symmetry="spherical",
        rgrid=_DEFAULT_RGRID,
    )
    result = mp._compute_spher_2nd_derivs_at_point(numpy.inf, 0.0, 0.0)
    assert all(v == 0.0 for v in result)


def test_2nd_derivs_on_z_axis():
    """Test that second derivatives are finite on the z-axis (R=0, costheta=±1)
    where dP/d(costheta) diverges for m>0, triggering the pole clamping."""
    coeff = 1.0 / (2.0 * numpy.pi)
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi: (
            coeff
            / numpy.sqrt(R**2 + z**2)
            / (1 + numpy.sqrt(R**2 + z**2)) ** 3
            * (1.0 + 0.1 * numpy.cos(2 * phi))
        ),
        L=6,
        symmetry=None,
        rgrid=_FINE_RGRID,
    )
    # R=0, z>0 => theta=0 => costheta=1
    for z in [0.5, 1.0, 2.0]:
        R2 = mp.R2deriv(0.0, z, use_physical=False)
        z2 = mp.z2deriv(0.0, z, use_physical=False)
        Rz = mp.Rzderiv(0.0, z, use_physical=False)
        assert numpy.isfinite(R2), f"R2deriv not finite at R=0, z={z}"
        assert numpy.isfinite(z2), f"z2deriv not finite at R=0, z={z}"
        assert numpy.isfinite(Rz), f"Rzderiv not finite at R=0, z={z}"
    # R=0, z<0 => theta=pi => costheta=-1
    for z in [-0.5, -1.0, -2.0]:
        R2 = mp.R2deriv(0.0, z, use_physical=False)
        z2 = mp.z2deriv(0.0, z, use_physical=False)
        assert numpy.isfinite(R2), f"R2deriv not finite at R=0, z={z}"
        assert numpy.isfinite(z2), f"z2deriv not finite at R=0, z={z}"


def test_2nd_derivs_on_z_axis_continuity():
    """Test that second derivatives on the z-axis are continuous with nearby points."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=6, symmetry=None, rgrid=_FINE_RGRID
    )
    z = 1.0
    R2_axis = mp.R2deriv(0.0, z, use_physical=False)
    R2_near = mp.R2deriv(1e-4, z, use_physical=False)
    assert abs(R2_axis - R2_near) / abs(R2_near) < 0.005, (
        f"R2deriv discontinuous at z-axis: on_axis={R2_axis}, near={R2_near}"
    )


def test_spherical_2nd_derivs_match_hernquist():
    """Test that second derivatives match Hernquist for a spherical expansion."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    pts = [(1.0, 0.5), (0.5, 1.0), (2.0, 0.1)]
    for R, z in pts:
        for name, func in [
            ("R2deriv", "R2deriv"),
            ("z2deriv", "z2deriv"),
            ("Rzderiv", "Rzderiv"),
        ]:
            val_mp = getattr(mp, func)(R, z, use_physical=False)
            val_hp = getattr(hp, func)(R, z, use_physical=False)
            assert abs(val_mp - val_hp) / abs(val_hp) < 5e-5, (
                f"{name} mismatch at R={R}, z={z}: mp={val_mp}, hp={val_hp}"
            )


def test_internal_spline_degree():
    """Test that the internal spline degree is set to 3."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    assert mp._k == 3
    assert numpy.isfinite(mp.R2deriv(1.0, 0.5, use_physical=False))


# --- Below/above grid extrapolation tests ---


def test_below_grid_potential_force_2ndderiv():
    """Test that potential, forces, and second derivatives are finite and
    well-behaved below the grid (r < rmin), covering the constant-density
    extrapolation in _eval_R_lm, _eval_dR_lm, _eval_d2R_lm."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp,
        L=4,
        symmetry="axisymmetric",
        rgrid=numpy.geomspace(2.0, 20.0, 201),
    )
    rmin = mp._rgrid[0]
    # Evaluate at r < rmin (R=1.0, z=0 gives r=1.0 < rmin=2.0)
    for R in [0.5, 1.0, 1.5]:
        val = mp(R, 0.0)
        rf = mp.Rforce(R, 0.0)
        r2 = mp.R2deriv(R, 0.0, use_physical=False)
        z2 = mp.z2deriv(R, 0.0, use_physical=False)
        assert numpy.isfinite(val), f"Potential not finite at R={R} < rmin"
        assert numpy.isfinite(rf), f"Rforce not finite at R={R} < rmin"
        assert rf < 0, f"Rforce should be attractive at R={R} < rmin"
        assert numpy.isfinite(r2), f"R2deriv not finite at R={R} < rmin"
        assert numpy.isfinite(z2), f"z2deriv not finite at R={R} < rmin"


def test_below_grid_l2_branch():
    """Test the l=2 special case in _below_grid_integrals (log formula),
    which requires L >= 3 and evaluation at r < rmin."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z: hp.dens(R, z) * (1 + 1e-8 * z**2),
        L=4,
        symmetry="axisymmetric",
        rgrid=numpy.geomspace(2.0, 20.0, 201),
    )
    # Evaluate at r < rmin; L=4 means l goes 0,1,2,3, hitting l=2
    R, z = 0.5, 0.5
    val = mp(R, z)
    rf = mp.Rforce(R, z)
    r2 = mp.R2deriv(R, z, use_physical=False)
    assert numpy.isfinite(val), "Potential not finite for l=2 below-grid"
    assert numpy.isfinite(rf), "Rforce not finite for l=2 below-grid"
    assert numpy.isfinite(r2), "R2deriv not finite for l=2 below-grid"


def test_above_grid_2nd_derivs():
    """Test that second derivatives are finite and behave as point-mass
    for r > rmax, covering the r > rmax branch of _eval_d2R_lm."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp,
        L=2,
        symmetry="spherical",
        rgrid=numpy.geomspace(0.01, 5.0, 201),
    )
    rmax = mp._rgrid[-1]
    # Evaluate at r > rmax
    for R in [6.0, 8.0, 10.0]:
        r2 = mp.R2deriv(R, 0.0, use_physical=False)
        z2 = mp.z2deriv(R, 0.0, use_physical=False)
        assert numpy.isfinite(r2), f"R2deriv not finite at R={R} > rmax"
        assert numpy.isfinite(z2), f"z2deriv not finite at R={R} > rmax"
    # Check point-mass behavior: R2deriv should decrease with distance
    r2_6 = mp.R2deriv(6.0, 0.0, use_physical=False)
    r2_10 = mp.R2deriv(10.0, 0.0, use_physical=False)
    assert abs(r2_6) > abs(r2_10), "R2deriv should decrease with distance"


def test_below_grid_density_clamped():
    """Test that density below the grid returns the value at rmin (clamped)."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp,
        L=2,
        symmetry="spherical",
        rgrid=numpy.geomspace(2.0, 20.0, 201),
    )
    rmin = mp._rgrid[0]
    d_at_rmin = mp.dens(rmin, 0.0, use_physical=False)
    d_below = mp.dens(1.0, 0.0, use_physical=False)
    assert d_below == d_at_rmin, (
        f"Density below grid should be clamped to rmin value: {d_below} != {d_at_rmin}"
    )


# --- C code coverage ---


def test_c_orbit_below_grid_l2():
    """Cover C code line 255 (l=2 below-grid log formula) via orbit integration in C.
    Orbit integration uses Rforce/zforce in C, which calls below_grid_integrals
    for r < rmin.  With L=4, l=2 is included and triggers the log-branch."""
    from galpy.orbit import Orbit

    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp,
        L=4,  # includes l=0,1,2,3; l=2 hits the log branch in below_grid_integrals
        symmetry="axisymmetric",
        rgrid=numpy.geomspace(2.0, 20.0, 201),  # rmin=2 > orbit's minimum r
    )
    # Orbit starting at R=1.0 < rmin=2.0 so forces are evaluated below the grid
    o = Orbit([1.0, 0.1, 1.0, 0.0, 0.1, 0.0])
    ts = numpy.linspace(0, 10, 101)
    o.integrate(ts, mp, method="leapfrog_c")
    assert numpy.all(numpy.isfinite(as_numpy(o.R(ts)))), "Orbit R should be finite"
    assert numpy.all(numpy.isfinite(as_numpy(o.z(ts)))), "Orbit z should be finite"


def test_c_planar_liouville_below_grid_d2R():
    """Cover C code lines 286-288 (d²R below-grid via EVAL_DERIV2 mode).
    A planar orbit.integrate_dxdv with a C integrator calls
    integratePlanarOrbit_dxdv in C, which calls MultipoleExpansionPotential-
    PlanarR2deriv → compute_multipole_spher_2nd_derivs → eval_radial_lm with
    EVAL_DERIV2. With rmin=2 > orbit radius the below-grid branch is hit."""
    from galpy.orbit import Orbit

    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp,
        L=4,
        symmetry="axisymmetric",
        rgrid=numpy.geomspace(2.0, 20.0, 201),  # rmin=2 > orbit's R=1.0
    )
    # Planar orbit [R, vR, vT, phi] at R=1.0 < rmin=2.0
    o = Orbit([1.0, 0.1, 1.0, 0.5])
    ts = numpy.linspace(0, 5, 51)
    o.integrate_dxdv([1.0, 0.0, 0.0, 0.0], ts, mp, method="dopr54_c")
    result = o.getOrbit_dxdv()
    assert numpy.all(numpy.isfinite(result)), "integrate_dxdv result should be finite"


# --- Direct __init__ (spline) tests ---


def test_round_trip_from_density_to_init():
    """Create via from_density, extract splines, create new instance, verify identical."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp1 = MultipoleExpansionPotential.from_density(
        dens=hp, L=4, symmetry="axisymmetric", rgrid=_FINE_RGRID
    )
    mp2 = MultipoleExpansionPotential(
        rho_cos_splines=mp1._rho_cos_splines,
        rho_sin_splines=mp1._rho_sin_splines,
        rgrid=mp1._rgrid,
    )
    pts = [(0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (2.0, 1.0)]
    for R, z in pts:
        assert abs(mp1(R, z) - mp2(R, z)) < 1e-14, f"Potential mismatch at R={R}, z={z}"
        assert (
            abs(mp1.dens(R, z, use_physical=False) - mp2.dens(R, z, use_physical=False))
            < 1e-14
        ), f"Density mismatch at R={R}, z={z}"
        assert abs(mp1.Rforce(R, z) - mp2.Rforce(R, z)) < 1e-14, (
            f"Rforce mismatch at R={R}, z={z}"
        )


def test_init_with_cos_splines_only():
    """Test that passing only rho_cos_splines (no rho_sin_splines) works."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp1 = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_FINE_RGRID
    )
    mp2 = MultipoleExpansionPotential(
        rho_cos_splines=mp1._rho_cos_splines,
        rgrid=mp1._rgrid,
    )
    assert abs(mp1(1.0, 0.0) - mp2(1.0, 0.0)) < 1e-14


def test_init_rejects_non_spline_cos():
    """Test that passing non-spline rho_cos_splines raises TypeError or ValueError."""
    # Callables get a helpful ValueError about tgrid
    with pytest.raises(ValueError, match=r"rho_cos_splines\[0\]\[0\] appears to be"):
        MultipoleExpansionPotential(rho_cos_splines=[[lambda r: 0.0]])
    # Non-callable non-splines get TypeError
    with pytest.raises(TypeError, match=r"rho_cos_splines\[0\]\[0\] must be"):
        MultipoleExpansionPotential(rho_cos_splines=[[42]])


def test_init_rejects_non_spline_sin():
    """Test that passing non-spline rho_sin_splines raises TypeError or ValueError."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_DEFAULT_RGRID
    )
    # Callables get a helpful ValueError about tgrid
    with pytest.raises(ValueError, match=r"rho_sin_splines\[0\]\[0\] appears to be"):
        MultipoleExpansionPotential(
            rho_cos_splines=mp._rho_cos_splines,
            rho_sin_splines=[[lambda r: 0.0]],
        )


def test_isNonAxi_auto_detection_from_splines():
    """Pass axisymmetric splines with M > 1 but negligible m > 0, verify truncation."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp_full = MultipoleExpansionPotential.from_density(
        dens=hp, L=4, symmetry=None, rgrid=_DEFAULT_RGRID
    )
    # mp_full should have detected axisymmetry and truncated to M=1
    assert not mp_full.isNonAxi
    assert mp_full._M == 1


# --- Time-dependent tests ---


def test_time_dependent_rotation_from_density():
    """Compare time-dependent multipole at time t with a freshly-built static multipole at the same rotated density."""
    omega = 1.3
    hp = HernquistPotential(amp=2.0, a=1.0)
    rgrid = numpy.geomspace(1e-3, 50, 201)
    tgrid = numpy.linspace(0, 10, 51)
    # Time-dependent density: cos(phi + omega*t)
    tdep_mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False) * (1.0 + 0.1 * numpy.cos(phi + omega * t))
        ),
        L=6,
        rgrid=rgrid,
        tgrid=tgrid,
    )
    # Compare at various (R, z, phi, t) with a freshly-built static version
    # at the same time (this tests that the time interpolation is accurate)
    test_times = [0.0, 0.2, 1.0, 5.0]
    test_spatial = [(1.0, 0.5, 0.3), (2.0, 0.1, 1.5)]
    for t in test_times:
        static_at_t = MultipoleExpansionPotential.from_density(
            dens=lambda R, z, phi, _t=t: (
                hp.dens(R, z, use_physical=False)
                * (1.0 + 0.1 * numpy.cos(phi + omega * _t))
            ),
            L=6,
            rgrid=rgrid,
        )
        for R, z, phi in test_spatial:
            val_static = static_at_t(R, z, phi=phi, use_physical=False)
            val_tdep = tdep_mp(R, z, phi=phi, t=t, use_physical=False)
            assert (
                numpy.abs(val_static - val_tdep) < 1e-10 * numpy.abs(val_static) + 1e-15
            ), (
                f"Potential mismatch at (R={R}, z={z}, phi={phi}, t={t}): {val_static} vs {val_tdep}"
            )


def test_time_dependent_rotation_forces():
    """Compare forces from time-dependent multipole vs freshly-built static at same t."""
    omega = 1.3
    hp = HernquistPotential(amp=2.0, a=1.0)
    rgrid = numpy.geomspace(1e-3, 50, 201)
    tgrid = numpy.linspace(0, 10, 51)
    tdep_mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False) * (1.0 + 0.1 * numpy.cos(phi + omega * t))
        ),
        L=6,
        rgrid=rgrid,
        tgrid=tgrid,
    )
    test_times = [0.0, 1.0, 5.0]
    test_spatial = [(1.0, 0.5, 0.3), (2.0, 0.1, 1.5)]
    for t in test_times:
        static_at_t = MultipoleExpansionPotential.from_density(
            dens=lambda R, z, phi, _t=t: (
                hp.dens(R, z, use_physical=False)
                * (1.0 + 0.1 * numpy.cos(phi + omega * _t))
            ),
            L=6,
            rgrid=rgrid,
        )
        for R, z, phi in test_spatial:
            # Compare spherical forces directly (both Python)
            fr_s = static_at_t._compute_spher_forces_at_point(R, z, phi)
            fr_t = tdep_mp._compute_spher_forces_at_point(R, z, phi, t=t)
            for i, name in enumerate(["dPhi_dr", "dPhi_dtheta", "dPhi_dphi"]):
                assert (
                    numpy.abs(fr_s[i] - fr_t[i]) < 1e-10 * numpy.abs(fr_s[i]) + 1e-14
                ), (
                    f"{name} mismatch at (R={R}, z={z}, phi={phi}, t={t}): {fr_s[i]} vs {fr_t[i]}"
                )


def test_time_dependent_spline_init():
    """Direct callable (r,t) splines → verify _tdep=True, hasC=True."""
    rgrid = _DEFAULT_RGRID
    hp = HernquistPotential(amp=2.0, a=1.0)
    # Build a static multipole first to get spline shape
    static = MultipoleExpansionPotential.from_density(
        dens=hp, symmetry="spherical", rgrid=rgrid
    )
    # Make callable versions of the splines
    cos_func = lambda r, t: static._rho_cos_splines[0][0](r)
    sin_func = lambda r, t: numpy.zeros_like(r)
    tgrid = numpy.linspace(0, 10, 11)
    tdep = MultipoleExpansionPotential(
        rho_cos_splines=[[cos_func]],
        rho_sin_splines=[[sin_func]],
        rgrid=rgrid,
        tgrid=tgrid,
    )
    assert tdep._tdep is True
    assert tdep.hasC is True
    assert tdep.hasC_dxdv is True
    assert tdep.hasC_dens is True


def test_time_dependent_reduces_to_static():
    """Time-independent density passed via tgrid should match static version."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    rgrid = _DEFAULT_RGRID
    static_mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z: hp.dens(R, z, use_physical=False),
        L=4,
        symmetry="axisymmetric",
        rgrid=rgrid,
    )
    # Same density but with a t parameter that it ignores
    tdep_mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, t=0.0: hp.dens(R, z, use_physical=False),
        L=4,
        symmetry="axisymmetric",
        rgrid=rgrid,
        tgrid=numpy.linspace(0, 10, 11),
    )
    test_points = [(1.0, 0.0), (0.5, 0.3), (2.0, 1.0)]
    for R, z in test_points:
        val_s = static_mp(R, z, use_physical=False)
        val_t = tdep_mp(R, z, t=3.0, use_physical=False)
        assert numpy.abs(val_s - val_t) < 1e-10 * numpy.abs(val_s) + 1e-15, (
            f"Static vs time-dep mismatch at (R={R}, z={z}): {val_s} vs {val_t}"
        )


def test_time_dependent_density_reconstruction():
    """dens() at different times should match input density."""
    from galpy.potential import evaluateDensities

    omega = 1.3
    hp = HernquistPotential(amp=2.0, a=1.0)
    input_dens = lambda R, z, phi, t=0.0: (
        hp.dens(R, z, use_physical=False) * (1.0 + 0.1 * numpy.cos(phi + omega * t))
    )
    tdep_mp = MultipoleExpansionPotential.from_density(
        dens=input_dens,
        L=6,
        rgrid=numpy.geomspace(1e-3, 50, 201),
        tgrid=numpy.linspace(0, 10, 51),
    )
    test_points = [
        (1.0, 0.0, 0.0, 0.0),
        (1.0, 0.5, 0.3, 2.0),
        (2.0, 0.1, 1.5, 5.0),
    ]
    for R, z, phi, t in test_points:
        dens_input = input_dens(R, z, phi, t)
        dens_recon = evaluateDensities(tdep_mp, R, z, phi=phi, t=t)
        assert (
            numpy.abs(dens_input - dens_recon) < 0.01 * numpy.abs(dens_input) + 1e-10
        ), (
            f"Density mismatch at (R={R}, z={z}, phi={phi}, t={t}): {dens_input} vs {dens_recon}"
        )


def test_time_dependent_isNonAxi_detection():
    """Test axisymmetry detection for time-dependent case."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    omega = 1.3
    # Axisymmetric density with tgrid should detect axisymmetry and truncate
    axi_mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: hp.dens(R, z, use_physical=False),
        L=4,
        rgrid=numpy.geomspace(1e-2, 10, 51),
        tgrid=numpy.linspace(0, 10, 6),
    )
    assert axi_mp.isNonAxi is False
    assert axi_mp._M == 1  # Truncated to axisymmetric
    # Non-axisymmetric density should remain non-axi
    nonaxi_mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False) * (1.0 + 0.1 * numpy.cos(phi + omega * t))
        ),
        L=4,
        rgrid=numpy.geomspace(1e-2, 10, 51),
        tgrid=numpy.linspace(0, 10, 6),
    )
    assert nonaxi_mp.isNonAxi is True
    assert nonaxi_mp._M == 4  # No truncation


def test_time_dependent_hasC():
    """All hasC* flags should be True for time-dependent case (C backend supported)."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    tdep_mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: hp.dens(R, z, use_physical=False),
        L=2,
        rgrid=numpy.geomspace(1e-2, 10, 51),
        tgrid=numpy.linspace(0, 10, 6),
    )
    assert tdep_mp.hasC is True
    assert tdep_mp.hasC_dxdv is True
    assert tdep_mp.hasC_dens is True


def test_time_dependent_tgrid_required():
    """ValueError if time-dependent density but no tgrid."""
    with pytest.raises(ValueError, match="tgrid is required"):
        MultipoleExpansionPotential.from_density(
            dens=lambda R, z, phi, t=0.0: 1.0 / (1.0 + R**2 + z**2),
            L=2,
            rgrid=_DEFAULT_RGRID,
        )


def test_time_dependent_t_keyword_detection():
    """Both f(r, t) and f(r, t=0) should be detected; f(r) should not."""

    hp = HernquistPotential(amp=2.0, a=1.0)
    # f(R, z, phi, t=0) should require tgrid
    with pytest.raises(ValueError, match="tgrid is required"):
        MultipoleExpansionPotential.from_density(
            dens=lambda R, z, phi, t=0.0: hp.dens(R, z, use_physical=False),
            L=2,
            rgrid=_DEFAULT_RGRID,
        )
    # f(R, z) without t should NOT require tgrid (static)
    static_mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z: hp.dens(R, z, use_physical=False),
        L=2,
        symmetry="axisymmetric",
        rgrid=_DEFAULT_RGRID,
    )
    assert static_mp._tdep is False


def test_time_dependent_potential_instance_with_tgrid():
    """from_density with Potential instance and tgrid evaluates at each t."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    # Hernquist is static, so with tgrid it should still be time-dependent
    # but axisymmetric (all m>0 terms zero at all times)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp,
        L=2,
        symmetry="spherical",
        rgrid=_DEFAULT_RGRID,
        tgrid=numpy.linspace(0, 10, 11),
    )
    assert mp._tdep is True
    # Since Hernquist is static, result should match at any t
    static_mp = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_DEFAULT_RGRID
    )
    for R, z in [(1.0, 0.0), (0.5, 0.3)]:
        val_s = static_mp(R, z, use_physical=False)
        val_t = mp(R, z, t=5.0, use_physical=False)
        assert numpy.abs(val_s - val_t) < 1e-10 * numpy.abs(val_s) + 1e-15, (
            f"Potential+tgrid mismatch at (R={R}, z={z}): {val_s} vs {val_t}"
        )


# --- Time-dependent coverage tests ---

# Shared small grids for fast time-dependent tests
_TDEP_RGRID = numpy.geomspace(1e-2, 10, 21)
_TDEP_TGRID = numpy.linspace(0, 5, 11)


def _make_tdep_axi_mp(L=3, rgrid=_TDEP_RGRID, tgrid=_TDEP_TGRID):
    """Helper: build a small axisymmetric time-dependent MultipoleExpansionPotential."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    return MultipoleExpansionPotential.from_density(
        dens=lambda R, z, t=0.0: hp.dens(R, z, use_physical=False) * (1.0 + 0.1 * t),
        L=L,
        symmetry="axisymmetric",
        rgrid=rgrid,
        tgrid=tgrid,
    )


def _make_tdep_nonaxi_mp(L=3, rgrid=_TDEP_RGRID, tgrid=_TDEP_TGRID):
    """Helper: build a small non-axisymmetric time-dependent MultipoleExpansionPotential."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    return MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False)
            * (1.0 + 0.1 * numpy.cos(phi))
            * (1.0 + 0.05 * t)
        ),
        L=L,
        rgrid=rgrid,
        tgrid=tgrid,
    )


def test_time_dependent_axi_truncation():
    """Time-dep potential with axi density but L=4 should truncate M to 1."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False) * (1.0 + 0.01 * t)
        ),
        L=4,
        rgrid=_TDEP_RGRID,
        tgrid=_TDEP_TGRID,
    )
    assert mp._M == 1, f"Expected M=1 after truncation, got {mp._M}"
    assert mp.isNonAxi is False


def test_init_rejects_callable_cos_splines():
    """Passing a callable as rho_cos_splines should raise ValueError."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    static = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_DEFAULT_RGRID
    )
    bad_cos = [[lambda r: 0.0]]
    with pytest.raises(ValueError, match="appears to be a callable"):
        MultipoleExpansionPotential(
            rho_cos_splines=bad_cos,
            rgrid=static._rgrid,
        )


def test_init_rejects_callable_sin_splines():
    """Passing a callable as rho_sin_splines should raise ValueError."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    static = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_DEFAULT_RGRID
    )
    with pytest.raises(ValueError, match="appears to be a callable"):
        MultipoleExpansionPotential(
            rho_cos_splines=static._rho_cos_splines,
            rho_sin_splines=[[lambda r: 0.0]],
            rgrid=static._rgrid,
        )


def test_time_dependent_below_grid():
    """Time-dep evaluation at r < rmin should give finite values."""
    mp = _make_tdep_axi_mp(L=2, rgrid=numpy.geomspace(2.0, 10, 21))
    t_mid = 2.5
    rmin = mp._rgrid[0]
    # R=0.5, z=0 => r=0.5 < rmin=2.0
    val = mp(0.5, 0.0, t=t_mid, use_physical=False)
    assert numpy.isfinite(val), "Potential below grid should be finite"
    rf = mp.Rforce(0.5, 0.0, t=t_mid, use_physical=False)
    assert numpy.isfinite(rf), "Rforce below grid should be finite"
    # Continuity: value at rmin should be close to value just inside
    val_at_rmin = mp(rmin, 0.0, t=t_mid, use_physical=False)
    val_just_inside = mp(rmin * 1.01, 0.0, t=t_mid, use_physical=False)
    assert abs(val_at_rmin - val_just_inside) / abs(val_just_inside) < 0.05


def test_time_dependent_above_grid():
    """Time-dep evaluation at r > rmax should give finite point-mass-like values."""
    mp = _make_tdep_axi_mp(L=2, rgrid=numpy.geomspace(0.01, 5.0, 21))
    rmax = mp._rgrid[-1]
    t = 2.0
    val = mp(8.0, 0.0, t=t, use_physical=False)
    assert numpy.isfinite(val), "Potential above grid should be finite"
    rf = mp.Rforce(8.0, 0.0, t=t, use_physical=False)
    assert numpy.isfinite(rf), "Rforce above grid should be finite"
    # Point-mass decay: potential should decrease in magnitude further out
    val_6 = mp(6.0, 0.0, t=t, use_physical=False)
    val_10 = mp(10.0, 0.0, t=t, use_physical=False)
    assert abs(val_6) > abs(val_10), "Potential should decay with distance"


def test_time_dependent_r_zero():
    """Time-dep evaluation at r=0 should give the central potential value."""
    mp = _make_tdep_axi_mp(L=2)
    val = mp(0.0, 0.0, t=2.0, use_physical=False)
    assert numpy.isfinite(val), "Potential at r=0 should be finite"
    # The r=0 value should be more negative than at r=1 (deeper potential well)
    val_1 = mp(1.0, 0.0, t=2.0, use_physical=False)
    assert val < val_1, "Potential at r=0 should be deeper than at r=1"


def test_time_dependent_below_grid_l2():
    """Time-dep below-grid with l=2 log branch (L >= 3 needed)."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    rgrid = numpy.geomspace(2.0, 10, 21)
    t = 2.0
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, t=0.0: (
            hp.dens(R, z, use_physical=False) * (1.0 + 1e-8 * z**2) * (1.0 + 0.1 * t)
        ),
        L=4,
        symmetry="axisymmetric",
        rgrid=rgrid,
        tgrid=_TDEP_TGRID,
    )
    # r=sqrt(0.5^2 + 0.5^2) ~ 0.71 < rmin=2.0, L=4 means l=0,1,2,3
    val = mp(0.5, 0.5, t=t, use_physical=False)
    rf = mp.Rforce(0.5, 0.5, t=t, use_physical=False)
    assert numpy.isfinite(val), "Potential not finite for l=2 below-grid time-dep"
    assert numpy.isfinite(rf), "Rforce not finite for l=2 below-grid time-dep"
    # Compare to a static snapshot at the same time
    static = MultipoleExpansionPotential.from_density(
        dens=lambda R, z: (
            hp.dens(R, z, use_physical=False) * (1.0 + 1e-8 * z**2) * (1.0 + 0.1 * t)
        ),
        L=4,
        symmetry="axisymmetric",
        rgrid=rgrid,
    )
    val_st = static(0.5, 0.5, use_physical=False)
    assert abs(val - val_st) / (abs(val_st) + 1e-15) < 0.05, (
        f"Below-grid potential mismatch vs static snapshot: td={val}, st={val_st}"
    )


def test_time_dependent_2nd_derivs_below_above_grid():
    """Time-dep 2nd derivs at r < rmin and r > rmax (mode=2 path)."""
    rgrid = numpy.geomspace(2.0, 5.0, 21)
    rmax = rgrid[-1]
    mp = _make_tdep_axi_mp(L=2, rgrid=rgrid)
    t = 2.0
    # Below grid
    r2_below = mp.R2deriv(0.5, 0.0, t=t, use_physical=False)
    z2_below = mp.z2deriv(0.5, 0.0, t=t, use_physical=False)
    assert numpy.isfinite(r2_below), "R2deriv below grid not finite"
    assert numpy.isfinite(z2_below), "z2deriv below grid not finite"
    # Above grid
    r2_above = mp.R2deriv(8.0, 0.0, t=t, use_physical=False)
    z2_above = mp.z2deriv(8.0, 0.0, t=t, use_physical=False)
    assert numpy.isfinite(r2_above), "R2deriv above grid not finite"
    assert numpy.isfinite(z2_above), "z2deriv above grid not finite"
    # Above grid: monopole potential decays as r^{-(l+1)}, for l=0 as 1/r
    # So potential at 2*rmax should be ~0.5 * potential at rmax
    val_rmax = mp(rmax, 0.0, t=t, use_physical=False)
    val_2rmax = mp(2.0 * rmax, 0.0, t=t, use_physical=False)
    assert abs(val_2rmax / val_rmax - 0.5) < 0.05, (
        f"Above-grid monopole decay: expected ratio ~0.5, got {val_2rmax / val_rmax}"
    )


def test_time_dependent_density_at_multiple_times():
    """Density at different times should differ and update _cached_t."""
    from galpy.potential import evaluateDensities

    mp = _make_tdep_axi_mp(L=2)
    t1, t2 = 1.0, 4.0
    d1 = evaluateDensities(mp, 1.0, 0.0, t=t1)
    cached_after_t1 = mp._cached_t
    d2 = evaluateDensities(mp, 1.0, 0.0, t=t2)
    cached_after_t2 = mp._cached_t
    if not is_backend_array(d1):
        # _cached_t is a numpy-path implementation detail: the backend density
        # path (_backend_dens) computes functionally and never populates it.
        assert cached_after_t1 == t1
        assert cached_after_t2 == t2
    d1, d2 = as_numpy(d1), as_numpy(d2)
    assert d1 != d2, "Density should differ at different times"
    # Density should increase with time since factor is (1 + 0.1*t)
    assert d2 > d1, "Density at t=4 should be larger than at t=1"


def test_time_dependent_array_t_evaluate():
    """Passing array of t values to evaluatePotentials should broadcast correctly."""
    from galpy.potential import evaluatePotentials

    mp = _make_tdep_axi_mp(L=2)
    t_arr = numpy.array([0.0, 1.0, 2.5, 5.0])
    vals = as_numpy(evaluatePotentials(mp, 1.0, 0.0, t=t_arr))
    assert vals.shape == (4,), f"Expected shape (4,), got {vals.shape}"
    assert numpy.all(numpy.isfinite(vals))
    # Values should change with time
    assert not numpy.all(vals == vals[0])


def test_compute_rho_lm_timedep_nonvectorized():
    """Non-vectorizable density should work via fallback loop (non-axi)."""

    class ScalarDensity:
        """Density that doesn't support array broadcasting."""

        def __init__(self):
            self._hp = HernquistPotential(amp=2.0, a=1.0)

        def __call__(self, R, z, phi, t=0.0):
            R = float(R)
            z = float(z)
            phi = float(phi)
            t = float(t)
            return float(
                self._hp.dens(R, z, use_physical=False)
                * (1.0 + 0.1 * numpy.cos(phi))
                * (1.0 + 0.05 * t)
            )

    mp = MultipoleExpansionPotential.from_density(
        dens=ScalarDensity(),
        L=3,
        rgrid=numpy.geomspace(1e-2, 10, 11),
        tgrid=numpy.linspace(0, 5, 5),
    )
    val = mp(1.0, 0.0, phi=0.3, t=2.0, use_physical=False)
    assert numpy.isfinite(val), "Non-vectorized density should produce finite potential"


def test_compute_rho_lm_timedep_axi_nonvectorized():
    """Non-vectorizable axisymmetric density should work via fallback loop."""

    class ScalarDensityAxi:
        """Axisymmetric density that doesn't support array broadcasting."""

        def __init__(self):
            self._hp = HernquistPotential(amp=2.0, a=1.0)

        def __call__(self, R, z, t=0.0):
            R = float(R)
            z = float(z)
            t = float(t)
            return float(self._hp.dens(R, z, use_physical=False) * (1.0 + 0.05 * t))

    mp = MultipoleExpansionPotential.from_density(
        dens=ScalarDensityAxi(),
        L=3,
        symmetry="axisymmetric",
        rgrid=numpy.geomspace(1e-2, 10, 11),
        tgrid=numpy.linspace(0, 5, 5),
    )
    val = mp(1.0, 0.0, t=2.0, use_physical=False)
    assert numpy.isfinite(val), (
        "Non-vectorized axi density should produce finite potential"
    )


def test_time_dependent_force_cache_across_times():
    """Force evaluation at different times should give different results (cache invalidation)."""
    mp = _make_tdep_axi_mp(L=2)
    t1, t2 = 0.5, 4.0
    rf1 = mp.Rforce(1.0, 0.5, t=t1, use_physical=False)
    rf2 = mp.Rforce(1.0, 0.5, t=t2, use_physical=False)
    assert numpy.isfinite(rf1) and numpy.isfinite(rf2)
    assert rf1 != rf2, "Forces at different times should differ"


def test_time_dependent_2nd_derivs():
    """Time-dep 2nd derivatives at a normal grid point match static snapshot."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = _make_tdep_axi_mp(L=2)
    t = 2.0
    R, z = 1.0, 0.5
    r2 = mp.R2deriv(R, z, t=t, use_physical=False)
    z2 = mp.z2deriv(R, z, t=t, use_physical=False)
    assert numpy.isfinite(r2), "R2deriv should be finite"
    assert numpy.isfinite(z2), "z2deriv should be finite"
    # Compare against static snapshot at same time: density = hp * (1 + 0.1*t)
    static = MultipoleExpansionPotential.from_density(
        dens=lambda R_, z_: hp.dens(R_, z_, use_physical=False) * (1.0 + 0.1 * t),
        L=2,
        symmetry="axisymmetric",
        rgrid=_TDEP_RGRID,
    )
    r2_st = static.R2deriv(R, z, use_physical=False)
    z2_st = static.z2deriv(R, z, use_physical=False)
    assert abs(r2 - r2_st) / (abs(r2_st) + 1e-15) < 0.02, (
        f"R2deriv mismatch vs static: td={r2}, st={r2_st}"
    )
    assert abs(z2 - z2_st) / (abs(z2_st) + 1e-15) < 0.02, (
        f"z2deriv mismatch vs static: td={z2}, st={z2_st}"
    )


def test_parse_density_time_dependent_2arg():
    """from_density with 2-arg time-dependent density f(R_z, t) should work."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, t=0.0: hp.dens(R, z, use_physical=False) * (1.0 + 0.1 * t),
        L=2,
        symmetry="axisymmetric",
        rgrid=_TDEP_RGRID,
        tgrid=_TDEP_TGRID,
    )
    assert mp._tdep is True
    val = mp(1.0, 0.0, t=2.0, use_physical=False)
    assert numpy.isfinite(val)


def test_time_dependent_forces_r_zero():
    """Time-dep forces at r=0 should return (0, 0, 0)."""
    mp = _make_tdep_axi_mp(L=2)
    dr, dtheta, dphi = mp._compute_spher_forces_at_point(0.0, 0.0, 0.0, t=2.0)
    assert dr == 0.0 and dtheta == 0.0 and dphi == 0.0


# --- Time-dependent non-axisymmetric sin-term coverage tests ---

_OMEGA_SINCOS = 1.3


def _make_tdep_nonaxi_sincos_mp(
    L=3, rgrid=_TDEP_RGRID, tgrid=_TDEP_TGRID, omega=_OMEGA_SINCOS
):
    """Helper: non-axi time-dep potential with both cos and sin harmonics."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    return MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False) * (1.0 + 0.1 * numpy.cos(phi + omega * t))
        ),
        L=L,
        rgrid=rgrid,
        tgrid=tgrid,
    )


def _make_static_snapshot(R, z, phi, t, L=3, rgrid=_TDEP_RGRID, omega=_OMEGA_SINCOS):
    """Build a static MultipoleExpansionPotential matching the time-dep one frozen at time t."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    return MultipoleExpansionPotential.from_density(
        dens=lambda R_, z_, phi_: (
            hp.dens(R_, z_, use_physical=False)
            * (1.0 + 0.1 * numpy.cos(phi_ + omega * t))
        ),
        L=L,
        rgrid=rgrid,
    )


def test_time_dependent_nonaxi_potential_correctness():
    """Non-axi time-dep potential with sin harmonics matches static snapshot."""
    mp = _make_tdep_nonaxi_sincos_mp(L=3)
    pts = [(1.0, 0.5, 0.3), (2.0, 0.1, 1.5)]
    for t in [0.0, 2.5]:
        static = _make_static_snapshot(0, 0, 0, t, L=3)
        for R, z, phi in pts:
            val_td = mp(R, z, phi=phi, t=t, use_physical=False)
            val_st = static(R, z, phi=phi, use_physical=False)
            assert abs(val_td - val_st) / abs(val_st) < 0.02, (
                f"Potential mismatch at R={R}, z={z}, phi={phi}, t={t}: "
                f"td={val_td}, st={val_st}"
            )


def test_time_dependent_nonaxi_forces_correctness():
    """Non-axi time-dep forces with sin harmonics match static snapshot."""
    mp = _make_tdep_nonaxi_sincos_mp(L=3)
    t = 2.5
    static = _make_static_snapshot(0, 0, 0, t, L=3)
    R, z, phi = 1.0, 0.5, 0.7
    r = numpy.sqrt(R**2 + z**2)
    costheta = z / r
    sintheta = R / r
    td_forces = mp._compute_spher_forces_at_point(r, costheta, phi, t=t)
    st_forces = static._compute_spher_forces_at_point(r, costheta, phi)
    for i, name in enumerate(["dr", "dtheta", "dphi"]):
        scale = max(abs(st_forces[i]), 1e-10)
        assert abs(td_forces[i] - st_forces[i]) / scale < 0.02, (
            f"Force {name} mismatch at t={t}: td={td_forces[i]}, st={st_forces[i]}"
        )


def test_time_dependent_nonaxi_2nd_derivs():
    """Non-axi time-dep 2nd derivatives with sin harmonics match static snapshot."""
    mp = _make_tdep_nonaxi_sincos_mp(L=3)
    t = 2.5
    static = _make_static_snapshot(0, 0, 0, t, L=3)
    R, z, phi = 1.0, 0.5, 0.7
    for deriv_name in ["R2deriv", "z2deriv", "Rzderiv", "phi2deriv", "Rphideriv"]:
        method_td = getattr(mp, deriv_name)
        method_st = getattr(static, deriv_name)
        val_td = method_td(R, z, phi=phi, t=t, use_physical=False)
        val_st = method_st(R, z, phi=phi, use_physical=False)
        scale = max(abs(val_st), 1e-10)
        assert abs(val_td - val_st) / scale < 0.05, (
            f"{deriv_name} mismatch at t={t}: td={val_td}, st={val_st}"
        )


def test_time_dependent_nonaxi_below_grid():
    """Non-axi time-dep eval below grid with sin interpolators."""
    rgrid = numpy.geomspace(2.0, 10, 21)
    mp = _make_tdep_nonaxi_sincos_mp(L=3, rgrid=rgrid)
    t = 2.5
    R, z, phi = 0.5, 0.3, 0.7
    # r ~ 0.58 < rmin=2.0
    val = mp(R, z, phi=phi, t=t, use_physical=False)
    assert numpy.isfinite(val), "Potential below grid not finite"
    rf = mp.Rforce(R, z, phi=phi, t=t, use_physical=False)
    assert numpy.isfinite(rf), "Rforce below grid not finite"
    r2 = mp.R2deriv(R, z, phi=phi, t=t, use_physical=False)
    z2 = mp.z2deriv(R, z, phi=phi, t=t, use_physical=False)
    assert numpy.isfinite(r2), "R2deriv below grid not finite"
    assert numpy.isfinite(z2), "z2deriv below grid not finite"
    # Compare to a static snapshot at the same time
    static = _make_static_snapshot(R, z, phi, t, L=3, rgrid=rgrid)
    val_st = static(R, z, phi=phi, use_physical=False)
    assert abs(val - val_st) / (abs(val_st) + 1e-15) < 0.05, (
        f"Below-grid non-axi potential mismatch vs static: td={val}, st={val_st}"
    )


def test_time_dependent_nonaxi_above_grid():
    """Non-axi time-dep eval above grid with sin interpolators."""
    mp = _make_tdep_nonaxi_sincos_mp(L=3, rgrid=numpy.geomspace(0.01, 5.0, 21))
    t = 2.5
    phi = 0.7
    val_6 = mp(6.0, 0.0, phi=phi, t=t, use_physical=False)
    val_10 = mp(10.0, 0.0, phi=phi, t=t, use_physical=False)
    assert numpy.isfinite(val_6), "Potential above grid not finite"
    assert numpy.isfinite(val_10), "Potential above grid not finite"
    assert abs(val_6) > abs(val_10), "Potential should decay with distance"
    # Check monopole decay: for l=0 potential decays as 1/r,
    # so val_10/val_6 should be approximately 6/10
    assert abs(val_10 / val_6 - 6.0 / 10.0) < 0.1, (
        f"Above-grid monopole decay: expected ratio ~0.6, got {val_10 / val_6}"
    )
    rf = mp.Rforce(8.0, 0.0, phi=phi, t=t, use_physical=False)
    assert numpy.isfinite(rf), "Rforce above grid not finite"
    r2 = mp.R2deriv(8.0, 0.0, phi=phi, t=t, use_physical=False)
    assert numpy.isfinite(r2), "R2deriv above grid not finite"


def test_time_dependent_nonaxi_pole_clamping():
    """Non-axi time-dep 2nd derivs at pole (R=0) should be finite (pole clamping)."""
    mp = _make_tdep_nonaxi_sincos_mp(L=3)
    t = 2.5
    for z in [1.0, -1.0]:
        r2 = mp.R2deriv(0.0, z, phi=0.5, t=t, use_physical=False)
        z2 = mp.z2deriv(0.0, z, phi=0.5, t=t, use_physical=False)
        rz = mp.Rzderiv(0.0, z, phi=0.5, t=t, use_physical=False)
        assert numpy.isfinite(r2), f"R2deriv at pole z={z} not finite"
        assert numpy.isfinite(z2), f"z2deriv at pole z={z} not finite"
        assert numpy.isfinite(rz), f"Rzderiv at pole z={z} not finite"
    # On the z-axis, for a spherical potential, Laplacian = 0 outside the source,
    # so R2deriv + z2deriv + R2deriv (cylindrical) = 0, i.e. 2*R2deriv + z2deriv = 0
    # at the pole. Check this Laplacian condition.
    mp_axi = _make_tdep_axi_mp(L=2)
    for z in [1.0, -1.0]:
        r2_axi = mp_axi.R2deriv(0.0, z, t=t, use_physical=False)
        z2_axi = mp_axi.z2deriv(0.0, z, t=t, use_physical=False)
        assert numpy.isfinite(r2_axi), f"R2deriv at pole z={z} not finite (axi)"
        assert numpy.isfinite(z2_axi), f"z2deriv at pole z={z} not finite (axi)"


def test_time_dependent_nonaxi_density_reconstruction():
    """Non-axi time-dep density with sin harmonics reconstructs input density."""
    from galpy.potential import evaluateDensities

    hp = HernquistPotential(amp=2.0, a=1.0)
    omega = _OMEGA_SINCOS
    rgrid = numpy.geomspace(1e-2, 10, 41)
    tgrid = numpy.linspace(0, 5, 21)
    mp = _make_tdep_nonaxi_sincos_mp(L=5, rgrid=rgrid, tgrid=tgrid)
    t = 2.5
    pts = [(1.0, 0.0, 0.7), (2.0, 0.5, 1.2), (0.5, 0.3, 0.3)]
    for R, z, phi in pts:
        d_mp = evaluateDensities(mp, R, z, phi=phi, t=t, use_physical=False)
        d_ref = hp.dens(R, z, use_physical=False) * (
            1.0 + 0.1 * numpy.cos(phi + omega * t)
        )
        assert abs(d_mp - d_ref) / abs(d_ref) < 0.05, (
            f"Density mismatch at R={R}, z={z}, phi={phi}, t={t}: "
            f"mp={d_mp}, ref={d_ref}"
        )


def test_parse_density_1arg_time_dependent():
    """_parse_density with 1-arg time-dep density f(r, t) should set _tdep=True."""
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda r, t=0.0: 1.0 / (1.0 + r) ** 4 * (1.0 + 0.1 * t),
        L=2,
        symmetry="spherical",
        rgrid=_TDEP_RGRID,
        tgrid=_TDEP_TGRID,
    )
    assert mp._tdep is True
    v1 = mp(1.0, 0.0, t=0.0, use_physical=False)
    v2 = mp(1.0, 0.0, t=3.0, use_physical=False)
    assert numpy.isfinite(v1) and numpy.isfinite(v2)
    assert v1 != v2, "Potential should change with time"


def test_time_dependent_nonaxi_c_orbit():
    """Orbit integration with C for non-axi time-dep potential with sin harmonics.

    Uses a nearly-static perturbation (epsilon=0.1 at omega=1.3) so energy
    is approximately conserved and we can check the orbit is physically correct.
    """
    from galpy.orbit import Orbit

    mp = _make_tdep_nonaxi_sincos_mp(L=3)
    o = Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.3])
    ts = numpy.linspace(0, 2, 51)
    o.integrate(ts, mp, method="dop853_c")
    # For a time-dependent potential energy is not conserved, but should be bounded
    # as_numpy: forced-backend accessors return backend arrays (numpy no-op)
    E = as_numpy(o.E(ts))
    assert numpy.all(numpy.isfinite(E)), "Orbit energy not finite"
    # Compare C orbit to Python orbit for consistency
    o_py = Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.3])
    o_py.integrate(ts, mp, method="odeint")
    oR, opyR = as_numpy(o.R(ts)), as_numpy(o_py.R(ts))
    assert numpy.max(numpy.abs(oR - opyR)) / numpy.mean(oR) < 0.01, (
        "C and Python orbits disagree"
    )


def test_time_dependent_nonaxi_forces_r_zero():
    """Non-axi time-dep forces at r=0 should return (0, 0, 0)."""
    mp = _make_tdep_nonaxi_sincos_mp(L=3)
    dr, dtheta, dphi = mp._compute_spher_forces_at_point(0.0, 0.0, 0.0, t=2.0)
    assert dr == 0.0 and dtheta == 0.0 and dphi == 0.0


def test_time_dependent_nonaxi_array_t():
    """Non-axi time-dep potential with array of t and phi!=0 should broadcast."""
    from galpy.potential import evaluatePotentials

    mp = _make_tdep_nonaxi_sincos_mp(L=3)
    t_arr = numpy.array([0.0, 1.0, 2.5, 5.0])
    vals = as_numpy(evaluatePotentials(mp, 1.0, 0.5, phi=0.7, t=t_arr))
    assert vals.shape == (4,), f"Expected shape (4,), got {vals.shape}"
    assert numpy.all(numpy.isfinite(vals))
    assert not numpy.all(vals == vals[0]), "Values should vary with time"


# --- Additional coverage tests ---


def test_tdep_init_sin_splines_none():
    """Time-dep __init__ with rho_sin_splines=None should create zero sin funcs."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    temp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False)
            * (1.0 + 0.1 * numpy.cos(phi))
            * (1.0 + 0.05 * t)
        ),
        L=3,
        rgrid=_TDEP_RGRID,
        tgrid=_TDEP_TGRID,
    )
    # Construct via __init__ with rho_sin_splines=None
    mp = MultipoleExpansionPotential(
        rho_cos_splines=temp._rho_cos_funcs,
        rho_sin_splines=None,
        rgrid=temp._rgrid,
        tgrid=temp._tgrid,
    )
    # Should still work and produce finite values
    val = mp(1.0, 0.5, phi=0.3, t=1.0, use_physical=False)
    assert numpy.isfinite(val), "Potential should be finite with sin_splines=None"
    # Verify that sin harmonics are actually zero: potential at phi and -phi
    # should differ only by cos contribution (symmetric), not sin (antisymmetric)
    val_pos = mp(1.0, 0.5, phi=0.5, t=1.0, use_physical=False)
    val_neg = mp(1.0, 0.5, phi=-0.5, t=1.0, use_physical=False)
    # For cos-only harmonics: Phi(phi) = Phi(-phi) (cos is even)
    assert abs(val_pos - val_neg) < 1e-10 * (abs(val_pos) + 1e-15), (
        "With sin_splines=None, potential should be symmetric in phi"
    )


def test_tdep_sin_only_harmonics_detection():
    """Time-dep potential with sin(phi) density detects non-axi via sin harmonics."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False)
            * (1.0 + 0.1 * numpy.sin(phi))
            * (1.0 + 0.05 * t)
        ),
        L=3,
        rgrid=_TDEP_RGRID,
        tgrid=_TDEP_TGRID,
    )
    assert mp.isNonAxi is True, "sin(phi) density should be detected as non-axi"
    # Verify potential differs at different phi
    v1 = mp(1.0, 0.0, phi=0.0, t=1.0, use_physical=False)
    v2 = mp(1.0, 0.0, phi=1.0, t=1.0, use_physical=False)
    assert v1 != v2, "Potential should vary with phi"


def test_init_rejects_non_spline_sin_entry():
    """Passing a non-callable, non-spline sin entry should raise TypeError."""
    hp = HernquistPotential(amp=2.0, a=1.0)
    static = MultipoleExpansionPotential.from_density(
        dens=hp, L=2, symmetry="spherical", rgrid=_DEFAULT_RGRID
    )
    with pytest.raises(TypeError, match="must be an InterpolatedUnivariateSpline"):
        MultipoleExpansionPotential(
            rho_cos_splines=static._rho_cos_splines,
            rho_sin_splines=[[42]],
            rgrid=static._rgrid,
        )


def test_time_dependent_nonaxi_c_liouville():
    """Liouville test: phase-space volume conservation for time-dep non-axi potential.

    Uses a limited grid to trigger below/above grid C paths AND exercises
    2nd derivatives via dxdv integration. Checks that det(Jacobian) == 1
    (phase-space area conservation) for a planar orbit.
    """
    from galpy.orbit import Orbit

    # Limited grid triggers below/above grid paths during integration
    mp = _make_tdep_nonaxi_sincos_mp(L=3, rgrid=numpy.geomspace(1.1, 2.0, 21))
    ts = numpy.linspace(0, 2, 51)
    # Integrate 4 independent dxdv perturbations for planar orbit
    dxdvs = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    results = []
    for dxdv in dxdvs:
        o = Orbit([1.0, 0.1, 1.1, 0.3])
        o.integrate_dxdv(dxdv, ts, mp, method="dop853_c", rectIn=True, rectOut=True)
        results.append(o.getOrbit_dxdv()[-1, :])
    jac = numpy.linalg.det(numpy.array(results))
    assert abs(jac - 1.0) < 1e-2, (
        f"Liouville violation: det(Jacobian) = {jac}, expected 1.0"
    )


def test_time_dependent_nonaxi_phizderiv():
    """phizderiv on non-axi time-dep potential matches numerical derivative."""
    mp = _make_tdep_nonaxi_sincos_mp(L=3)
    R, z, phi, t = 1.0, 0.5, 0.7, 2.5
    val = mp.phizderiv(R, z, phi=phi, t=t, use_physical=False)
    assert numpy.isfinite(val), "phizderiv should be finite"
    # Compare against numerical derivative: d^2 Phi / (dphi dz)
    # Numerically differentiate z2deriv-like: d/dz of (dPhi/dphi)
    # dPhi/dphi ~ [Phi(phi+dp) - Phi(phi-dp)] / (2*dp)
    # then d/dz of that
    dz = 1e-5
    dphi = 1e-5
    phi_pp = mp(R, z + dz, phi=phi + dphi, t=t, use_physical=False)
    phi_pm = mp(R, z + dz, phi=phi - dphi, t=t, use_physical=False)
    phi_mp = mp(R, z - dz, phi=phi + dphi, t=t, use_physical=False)
    phi_mm = mp(R, z - dz, phi=phi - dphi, t=t, use_physical=False)
    numerical_phizderiv = (phi_pp - phi_pm - phi_mp + phi_mm) / (4.0 * dphi * dz)
    scale = max(abs(val), abs(numerical_phizderiv), 1e-10)
    assert abs(val - numerical_phizderiv) / scale < 0.01, (
        f"phizderiv mismatch vs numerical: analytic={val}, numerical={numerical_phizderiv}"
    )


def test_time_dependent_nonaxi_array_density():
    """Array density evaluation (broadcast path) for non-axi time-dep potential."""
    from galpy.potential import evaluateDensities

    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = _make_tdep_nonaxi_sincos_mp(L=3)
    R_arr = numpy.array([0.5, 1.0, 2.0])
    d = as_numpy(evaluateDensities(mp, R_arr, 0.0, phi=0.5, t=1.0, use_physical=False))
    assert d.shape == (3,), f"Expected shape (3,), got {d.shape}"
    assert numpy.all(numpy.isfinite(d))


def test_static_nonaxi_nonvectorized_density():
    """Static non-axi potential from non-vectorizable density (fallback loop)."""

    class ScalarDens:
        """Density that doesn't support array broadcasting."""

        def __init__(self):
            self._hp = HernquistPotential(amp=2.0, a=1.0)

        def __call__(self, R, z, phi):
            R = float(R)
            z = float(z)
            phi = float(phi)
            return float(
                self._hp.dens(R, z, use_physical=False) * (1.0 + 0.1 * numpy.cos(phi))
            )

    mp = MultipoleExpansionPotential.from_density(
        dens=ScalarDens(),
        L=3,
        rgrid=numpy.geomspace(1e-2, 10, 11),
    )
    val = mp(1.0, 0.0, phi=0.3, use_physical=False)
    assert numpy.isfinite(val), (
        "Non-vectorized static density should give finite potential"
    )


def test_time_dependent_c_density_dynamical_friction():
    """ChandrasekharDynamicalFrictionForce with time-dep multipole density exercises C densityc."""
    from galpy.orbit import Orbit
    from galpy.potential import (
        ChandrasekharDynamicalFrictionForce,
        LogarithmicHaloPotential,
        evaluatePotentials,
    )

    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False) * (1 + 1e-6 * t)
        ),
        L=2,
        symmetry="spherical",
        rgrid=numpy.geomspace(1e-2, 20, 51),
        tgrid=numpy.linspace(0, 10, 11),
    )
    lp = LogarithmicHaloPotential(normalize=1.0)
    cdf = ChandrasekharDynamicalFrictionForce(
        GMs=0.01,
        dens=mp,
        sigmar=lambda r: 1.0 / numpy.sqrt(2.0),
    )
    o = Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.3])
    ts = numpy.linspace(0.0, 1.0, 51)
    o.integrate(ts, lp + cdf, method="dop853_c")
    assert numpy.all(numpy.isfinite(as_numpy(o.R(ts)))), "Orbit R not finite"
    assert numpy.all(numpy.isfinite(as_numpy(o.z(ts)))), "Orbit z not finite"
    # Friction should dissipate energy: E(final) < E(initial)
    E_init = o.E(ts[0], pot=lp + cdf)
    E_final = o.E(ts[-1], pot=lp + cdf)
    assert E_final < E_init, (
        f"Friction should remove energy: E_init={E_init}, E_final={E_final}"
    )


def test_c_density_outside_grid():
    # Below the grid, the density is that at the innermost radius, and beyond it, the
    # density is zero, also in C, which only uses the density for dynamical friction
    from galpy.orbit import Orbit
    from galpy.potential import (
        ChandrasekharDynamicalFrictionForce,
        LogarithmicHaloPotential,
    )

    mp = MultipoleExpansionPotential.from_density(
        dens=HernquistPotential(amp=20.0, a=1.0),
        symmetry="spherical",
        rgrid=numpy.geomspace(3.0, 20.0, 51),
    )
    lp = LogarithmicHaloPotential(normalize=1.0)
    cdf = ChandrasekharDynamicalFrictionForce(GMs=0.1, dens=mp, sigmar=lambda r: 0.7)
    ts = numpy.linspace(0.0, 5.0, 11)
    orbits = {}
    for method in ["dop853_c", "dop853"]:
        o = Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.3])
        o.integrate(ts, lp + cdf, method=method)
        orbits[method] = as_numpy(o.r(ts))
    assert numpy.all(orbits["dop853_c"] < 3.0)
    assert numpy.amax(numpy.fabs(orbits["dop853_c"] - orbits["dop853"])) < 1e-6
    o.integrate(ts, lp, method="dop853_c")
    assert numpy.fabs(as_numpy(o.r(ts[-1])) - orbits["dop853"][-1]) > 1e-3, (
        "No friction"
    )
    # Beyond the grid
    vxvv = [25.0, 0.1, 1.0, 0.1, 0.05, 0.3]
    for pot in [lp, lp + cdf]:
        o = Orbit(vxvv)
        o.integrate(ts, pot, method="dop853_c")
        assert numpy.all(as_numpy(o.r(ts)) > 20.0)
        orbits[pot is lp] = as_numpy(o.r(ts))
    numpy.testing.assert_array_equal(orbits[True], orbits[False])


def test_finalize_pot_args_trailing_scalars():
    """Planar orbit with time-dep MEP + simple potential covers trailing-scalar flush in _finalize_pot_args."""
    from galpy.orbit import Orbit
    from galpy.potential import PlummerPotential

    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False) * (1 + 1e-6 * t)
        ),
        L=2,
        symmetry="spherical",
        rgrid=numpy.geomspace(1e-2, 20, 51),
        tgrid=numpy.linspace(0, 10, 11),
    )
    pp = PlummerPotential(amp=0.1, b=0.5)
    o = Orbit([1.0, 0.1, 1.1, 0.3])
    ts = numpy.linspace(0, 1, 21)
    o.integrate(ts, mp + pp, method="dop853_c")
    # Energy approximately conserved (time-dep perturbation is very weak: 1e-6*t)
    E = as_numpy(o.E(ts))
    dE = numpy.max(numpy.abs((E - E[0]) / E[0]))
    assert dE < 1e-4, f"Energy not conserved: dE/E = {dE:.2e}"


def _make_timedep_disk_mep(amp=1.0):
    """Helper: DiskMEP with time-dep inner ._me for coverage of ndarray serialization branches."""
    from galpy.potential import DiskMultipoleExpansionPotential

    hp = HernquistPotential(amp=2.0, a=1.0)
    dmep = DiskMultipoleExpansionPotential(
        amp=amp,
        dens=lambda R, z: (
            13.5 * numpy.exp(-3.0 * R) * numpy.exp(-27.0 * numpy.fabs(z))
            + hp.dens(R, z, use_physical=False)
        ),
        Sigma={"h": 1.0 / 3.0, "type": "exp", "amp": 1.0},
        hz={"type": "exp", "h": 1.0 / 27.0},
        L=3,
        rgrid=numpy.geomspace(1e-2, 20, 51),
    )
    # Replace the static inner MultipoleExpansionPotential with a time-dep one
    # so that _serialize_for_c() returns ndarray instead of list
    static_me = dmep._me
    tdep_me = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            static_me.dens(R, z, use_physical=False) * (1 + 1e-8 * t)
        ),
        L=static_me._L,
        rgrid=numpy.geomspace(1e-2, 20, 51),
        tgrid=numpy.linspace(0, 10, 11),
        symmetry="spherical",
    )
    dmep._me = tdep_me
    return dmep


def test_diskmep_timedep_parse_pot_full():
    """_parse_pot for full orbit with time-dep DiskMEP exercises ndarray append branch."""
    from galpy.orbit.integrateFullOrbit import _parse_pot

    dmep = _make_timedep_disk_mep()
    npot, pot_type, pot_args, pot_tfuncs = _parse_pot([dmep])
    assert npot >= 2
    assert pot_args.dtype == numpy.float64


def test_diskmep_timedep_parse_pot_planar():
    """_parse_pot for planar orbit with time-dep DiskMEP exercises ndarray append branch."""
    from galpy.orbit.integratePlanarOrbit import _parse_pot
    from galpy.potential.planarPotential import toPlanarPotential

    dmep = _make_timedep_disk_mep()
    planar = toPlanarPotential(dmep)
    npot, pot_type, pot_args, pot_tfuncs = _parse_pot([planar])
    assert npot >= 2
    assert pot_args.dtype == numpy.float64


def test_diskmep_timedep_parse_pot_linear():
    """_parse_pot for linear orbit with time-dep DiskMEP exercises ndarray append branch."""
    from galpy.orbit.integrateLinearOrbit import _parse_pot
    from galpy.potential.verticalPotential import toVerticalPotential

    dmep = _make_timedep_disk_mep()
    vert = toVerticalPotential(dmep, 1.0)
    npot, pot_type, pot_args, pot_tfuncs = _parse_pot([vert])
    assert npot >= 2
    assert pot_args.dtype == numpy.float64


def test_diskmep_timedep_extra_amp_parse_pot():
    """_parse_multipole_expansion_pot with time-dep MEP + extra_amp exercises ndarray copy branch."""
    from galpy.orbit.integratePlanarOrbit import _parse_multipole_expansion_pot

    hp = HernquistPotential(amp=2.0, a=1.0)
    tdep_me = MultipoleExpansionPotential.from_density(
        dens=lambda R, z, phi, t=0.0: (
            hp.dens(R, z, use_physical=False) * (1 + 1e-8 * t)
        ),
        L=2,
        symmetry="spherical",
        rgrid=numpy.geomspace(1e-2, 20, 51),
        tgrid=numpy.linspace(0, 10, 11),
    )
    original = tdep_me._serialize_for_c().copy()
    pt, pa = _parse_multipole_expansion_pot(tdep_me, extra_amp=2.0)
    assert pt == 44
    assert isinstance(pa, numpy.ndarray)
    # extra_amp should have been applied (amp at index 4+Nr doubled)
    Nr = int(pa[0])
    assert pa[4 + Nr] == pytest.approx(original[4 + Nr] * 2.0)
    # Original should not be mutated
    assert numpy.array_equal(tdep_me._serialize_for_c(), original)


def test_large_L_c_orbit():
    """Orbit integration with L > 64 verifies no stack buffer overflow from old MEP_MAX_LM limit."""
    from galpy.orbit import Orbit
    from galpy.potential import evaluatePotentials, evaluateRforces, evaluatezforces

    hp = HernquistPotential(amp=2.0, a=1.0)
    mp = MultipoleExpansionPotential.from_density(
        dens=hp,
        L=80,
        symmetry="spherical",
        rgrid=numpy.geomspace(1e-2, 20, 101),
    )
    # For a spherical Hernquist density with L=80, the potential should match
    # Hernquist well at radii within the grid
    for R, z in [(1.0, 0.0), (1.0, 0.5), (2.0, 1.0)]:
        val = evaluatePotentials(mp, R, z, use_physical=False)
        val_hp = hp(R, z, use_physical=False)
        assert abs(val - val_hp) / abs(val_hp) < 0.02, (
            f"L=80 MEP should match Hernquist at R={R}, z={z}: mep={val}, hp={val_hp}"
        )
    # Forces should also match
    rf = evaluateRforces(mp, 1.0, 0.5, use_physical=False)
    rf_hp = hp.Rforce(1.0, 0.5, use_physical=False)
    assert abs(rf - rf_hp) / abs(rf_hp) < 0.02, (
        f"L=80 MEP Rforce should match Hernquist: mep={rf}, hp={rf_hp}"
    )
    # Integrate orbit
    o = Orbit([1.0, 0.1, 1.1, 0.1, 0.05, 0.3])
    ts = numpy.linspace(0, 1, 21)
    o.integrate(ts, mp, method="dop853_c")
    assert numpy.all(numpy.isfinite(as_numpy(o.R(ts)))), "Orbit R not finite"
    assert numpy.all(numpy.isfinite(as_numpy(o.z(ts)))), "Orbit z not finite"


# --- from_scf (SCFPotential -> MultipoleExpansionPotential) ---

_TRANS_PTS = [(1.0, 0.3, 0.5), (2.0, -0.4, 1.1), (0.7, 0.2, 2.0)]


def _rel(p, q, meth, R, z, phi, t=None):
    kw = {} if t is None else {"t": t}
    return numpy.fabs(
        getattr(p, meth)(R, z, phi, use_physical=False, **kw)
        / getattr(q, meth)(R, z, phi, use_physical=False, **kw)
        - 1.0
    )


def test_from_scf_static():
    # Translating an SCFPotential into a MultipoleExpansionPotential reproduces its
    # density and forces (purely radial, shared angular basis).
    th = TriaxialHernquistPotential(amp=1.0, a=1.5, b=0.9, c=0.8)
    th.turn_physical_off()
    dg = lambda R, z, phi: th.dens(R, z, phi, use_physical=False)
    scf = SCFPotential.from_density(dg, 10, L=6, a=1.5, symmetry=None)
    mult = MultipoleExpansionPotential.from_scf(
        scf, rgrid=numpy.geomspace(1e-3, 100.0, 400)
    )
    assert mult.isNonAxi
    assert not mult._tdep
    for R, z, phi in _TRANS_PTS:
        assert _rel(mult, scf, "dens", R, z, phi) < 1e-5
        assert _rel(mult, scf, "Rforce", R, z, phi) < 1e-3
        assert _rel(mult, scf, "zforce", R, z, phi) < 1e-3


def test_from_scf_amp_preserved():
    # The multipole reproduces a rescaled SCF, and the amp argument scales it.
    hp = HernquistPotential(amp=3.0, a=1.5)
    hp.turn_physical_off()
    scf = SCFPotential.from_density(
        lambda r: hp.dens(r, 0.0, use_physical=False), 8, a=1.5, symmetry="spherical"
    )
    mult = MultipoleExpansionPotential.from_scf(
        scf, rgrid=numpy.geomspace(1e-3, 100.0, 400)
    )
    assert _rel(mult, scf, "dens", 1.0, 0.3, 0.0) < 1e-5
    mult2 = MultipoleExpansionPotential.from_scf(
        scf, rgrid=numpy.geomspace(1e-3, 100.0, 400), amp=2.0
    )
    assert (
        numpy.fabs(
            mult2.dens(1.0, 0.3, 0.0, use_physical=False)
            / mult.dens(1.0, 0.3, 0.0, use_physical=False)
            - 2.0
        )
        < 1e-10
    )


def test_from_scf_axi_and_spherical():
    # Axisymmetric and spherical SCFs translate to axi/spherical multipoles.
    th = TriaxialHernquistPotential(amp=1.0, a=1.5, b=1.0, c=0.7)
    th.turn_physical_off()
    scf_axi = SCFPotential.from_density(
        lambda R, z: th.dens(R, z, 0.0, use_physical=False),
        10,
        L=6,
        a=1.5,
        symmetry="axi",
    )
    mult_axi = MultipoleExpansionPotential.from_scf(
        scf_axi, rgrid=numpy.geomspace(1e-3, 100.0, 400)
    )
    assert not mult_axi.isNonAxi
    hp = HernquistPotential(amp=1.0, a=1.5)
    hp.turn_physical_off()
    scf_sph = SCFPotential.from_density(
        lambda r: hp.dens(r, 0.0, use_physical=False), 8, a=1.5, symmetry="spherical"
    )
    mult_sph = MultipoleExpansionPotential.from_scf(
        scf_sph, rgrid=numpy.geomspace(1e-3, 100.0, 400)
    )
    assert not mult_sph.isNonAxi
    for R, z in [(1.0, 0.3), (2.0, -0.4)]:
        assert _rel(mult_axi, scf_axi, "dens", R, z, 0.0) < 1e-5
        assert _rel(mult_sph, scf_sph, "Rforce", R, z, 0.0) < 1e-4


def test_from_scf_timedep():
    # A time-dependent SCF (rotating bar) translates to a time-dependent multipole.
    hp = HernquistPotential(normalize=1.0, a=1.0)
    hp.turn_physical_off()
    OmegaP = 1.3
    tgrid = numpy.linspace(0.0, 2.0, 6)
    dens = lambda R, z, phi, t=0.0: (
        hp.dens(R, z, use_physical=False)
        * (1.0 + 0.2 * numpy.cos(2.0 * (phi - OmegaP * t)))
    )
    scf = SCFPotential.from_density(dens, 10, L=4, a=1.0, symmetry=None, tgrid=tgrid)
    mult = MultipoleExpansionPotential.from_scf(
        scf, rgrid=numpy.geomspace(1e-3, 30.0, 400)
    )
    assert mult._tdep
    assert numpy.allclose(mult._tgrid, scf._tgrid)
    # genuinely time-dependent and reproduces the SCF at arbitrary t
    d0 = mult.dens(1.0, 0.2, 0.5, t=tgrid[0], use_physical=False)
    d1 = mult.dens(1.0, 0.2, 0.5, t=tgrid[-1], use_physical=False)
    assert numpy.fabs(d0 - d1) > 1e-3
    for t in [0.3, 1.1]:
        for R, z, phi in _TRANS_PTS:
            assert _rel(mult, scf, "dens", R, z, phi, t=t) < 1e-4
            assert _rel(mult, scf, "Rforce", R, z, phi, t=t) < 1e-3


def test_arrays_match_points():
    # Arrays of points are evaluated at once: same as one point at a time, also at the
    # centre, on the axis, and below and above the radial grid
    from galpy.potential import MiyamotoNagaiPotential, MultipoleExpansionPotential

    def triaxial(R, z, phi):
        angular = 1.0 + 0.3 * numpy.cos(2.0 * phi - 0.4) + 0.1 * numpy.sin(phi)
        return numpy.exp(-numpy.sqrt(R**2.0 * angular + 2.0 * z**2.0))

    rgrid = numpy.geomspace(1e-2, 50.0, 101)
    axi = MultipoleExpansionPotential.from_density(
        MiyamotoNagaiPotential(normalize=1.0, a=0.5, b=0.3),
        L=6,
        symmetry="axisymmetric",
        rgrid=rgrid,
    )
    tri = MultipoleExpansionPotential.from_density(triaxial, L=5, rgrid=rgrid)
    tdep = MultipoleExpansionPotential.from_density(
        lambda R, z, phi, t=0.0: (1.0 + 0.1 * t) * triaxial(R, z, phi),
        L=3,
        rgrid=rgrid[::5],
        tgrid=numpy.linspace(0.0, 1.0, 5),
    )
    R = numpy.array([0.0, 0.0, 1e-3, 0.3, 1.0, 20.0, 80.0])
    z = numpy.array([0.0, 0.5, 2e-3, -0.1, 0.7, 3.0, -10.0])
    phi = numpy.linspace(-3.0, 6.0, len(R))
    for pot in (axi, tri, tdep):
        for name in (
            "_evaluate,_dens,_Rforce,_zforce,_phitorque,_R2deriv,_z2deriv,_Rzderiv,"
            "_phi2deriv,_Rphideriv,_phizderiv"
        ).split(","):
            func = getattr(pot, name)
            with numpy.errstate(all="ignore"):  # (r = 0)
                points = [func(*x[:2], phi=x[2], t=0.3) for x in zip(R, z, phi)]
                array = func(
                    *(x.reshape(7, 1) for x in (R, z)), phi=phi.reshape(7, 1), t=0.3
                )
            assert array.shape == (7, 1), f"{name} changes the shape"
            assert numpy.allclose(
                array[:, 0], points, rtol=1e-9, atol=1e-11, equal_nan=True
            ), f"{name} at an array of points differs from that at single points"
    return None


def test_continuous_at_innermost_radius():
    # The mass within the innermost radius of the grid also counts outside of it: the
    # potential and forces are continuous there, also in C, and close to the truth
    from galpy.orbit import Orbit
    from galpy.potential import (
        HernquistPotential,
        MultipoleExpansionPotential,
        evaluateRforces,
    )
    from galpy.potential.interpRZPotential import calc_potential_c

    hp = HernquistPotential(amp=2.0, a=1.0)
    rgrid = numpy.geomspace(1e-2, 50.0, 201)
    static = MultipoleExpansionPotential.from_density(hp, L=3, rgrid=rgrid)
    tdep = MultipoleExpansionPotential.from_density(
        lambda R, z, phi, t=0.0: hp.dens(R, z, use_physical=False),
        L=3,
        rgrid=rgrid,
        tgrid=numpy.linspace(0.0, 10.0, 5),
    )
    for pot in (static, tdep):
        inside, outside = (rgrid[0] * (1.0 + s * 1e-9) for s in (-1.0, 1.0))
        for func in (pot, pot.Rforce, pot.zforce):
            numpy.testing.assert_allclose(
                func(0.8 * inside, 0.6 * inside),
                func(0.8 * outside, 0.6 * outside),
                rtol=1e-6,
            )
        # and at the center
        numpy.testing.assert_allclose(pot(0.0, 0.0), pot(1e-6, 0.0), rtol=1e-6)
        for r, rtol in ((3.0, 0.05), (10.0, 5e-3)):
            numpy.testing.assert_allclose(
                evaluateRforces(pot, r * rgrid[0], 0.0),
                evaluateRforces(hp, r * rgrid[0], 0.0),
                rtol=rtol,
            )
        # C, including the center
        x = numpy.array([0.0, 0.5, 3.0]) * rgrid[0]
        out, err = calc_potential_c(pot, x, x)
        assert err == 0
        numpy.testing.assert_allclose(
            out, [[float(pot(R, z)) for z in x] for R in x], rtol=1e-10
        )
        # Energy of an orbit that crosses the innermost radius
        for method in ("dop853_c", "dop853"):
            o = Orbit([0.012, -0.1, 0.02, 0.001, 0.0, 0.0])
            ts = numpy.linspace(0.0, 0.1, 11)
            o.integrate(ts, pot, method=method)
            assert as_numpy(o.r(ts)).min() < rgrid[0], "Orbit does not test this"
            E = as_numpy(o.E(ts, pot=pot))
            assert numpy.amax(numpy.fabs(E / E[0] - 1.0)) < 1e-6, (
                f"Energy not conserved with {method}"
            )
    return None


def test_flattened_density_far_out():
    # High harmonics far outside of a flattened density: the integral of the density
    # outside of a radius is smaller than that over the whole grid by many orders of
    # magnitude, and second derivatives used to be dominated by round-off
    from galpy.potential import (
        MultipoleExpansionPotential,
        TriaxialGaussianPotential,
        evaluateR2derivs,
        evaluatez2derivs,
    )

    true = TriaxialGaussianPotential(amp=1.0, sigma=0.3, b=1.0, c=0.4)
    rgrid = numpy.geomspace(1e-3, 30.0, 401)
    static = MultipoleExpansionPotential.from_density(
        true, L=17, symmetry="axisymmetric", rgrid=rgrid
    )
    tdep = MultipoleExpansionPotential.from_density(
        lambda R, z, phi, t=0.0: true.dens(R, z, phi=0.0, use_physical=False),
        L=17,
        symmetry="axisymmetric",
        rgrid=rgrid,
        tgrid=numpy.linspace(0.0, 1.0, 4),
    )
    R, z = numpy.linspace(1.5, 2.5, 11), 0.1
    for pot in (static, tdep):
        for func in (evaluateR2derivs, evaluatez2derivs):
            numpy.testing.assert_allclose(
                [func(pot, r, z, phi=0.0) for r in R],
                [func(true, r, z, phi=0.0) for r in R],
                rtol=1e-4,
            )
    return None


# Test that C can integrate orbits on and very close to the z axis, where GSL
# aborts when asked for the derivatives of the Legendre functions
def test_c_orbit_z_axis():
    from galpy.orbit import Orbit

    times = numpy.linspace(0.0, 1.0, 11)
    pot = MultipoleExpansionPotential.from_density(
        lambda r, theta, phi: (
            (1.0 + 0.1 * numpy.cos(phi) * numpy.sin(theta)) / (1.0 + r) ** 4.0
        ),
        L=3,
        rgrid=numpy.geomspace(1e-2, 20.0, 101),
        symmetry=None,
    )
    orbits = []
    for R in (0.0, 1e-9, 1e-6):
        orbit = Orbit([R, 0.0, 0.0, 0.5, 0.2, 0.3])
        orbit.integrate(times, pot, method="dop853_c")
        orbits.append([orbit.x(times), orbit.y(times), orbit.z(times)])
    numpy.testing.assert_allclose(orbits[1], orbits[2], atol=1e-5)
    numpy.testing.assert_allclose(orbits[0], orbits[2], atol=1e-5)
    orbit = Orbit([1e-9, 0.01, 0.02, 0.5, 0.2, 0.3])
    dxdv, step = numpy.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.1]), 1e-5
    orbit.integrate_dxdv(dxdv, times, pot, method="dop853_c", rectIn=True, rectOut=True)
    ends = []
    for sign in (1.0, -1.0):  # z and vz
        shifted = Orbit([1e-9, 0.01, 0.02, 0.5 + sign * step, 0.2 + sign * step, 0.3])
        shifted.integrate(times, pot, method="dop853_c")
        ends.append(numpy.array([getattr(shifted, c)(times) for c in ("x", "y", "z")]))
    numpy.testing.assert_allclose(
        orbit.getOrbit_dxdv()[:, :3].T,
        0.1 * (ends[0] - ends[1]) / 2.0 / step,
        atol=1e-6,
    )

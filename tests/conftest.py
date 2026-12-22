import pytest


def _liouville3d_tdep_amp(t):
    # Smooth, strictly-positive time-dependent amplitude used by the
    # TimeDependentAmplitudeWrapperPotential registry entry (module-level so it
    # is shared identically by the C and pure-Python integration paths).
    import numpy

    return 1.0 + 0.3 * numpy.sin(t)


def _moving_object_orbit_3d():
    # an object's orbit over the 3D variational tests' times
    import numpy

    from galpy.orbit import Orbit
    from galpy.potential import LogarithmicHaloPotential

    o = Orbit([1.2, 0.1, 0.9, 0.1, 0.05, 0.4])
    o.integrate(
        numpy.linspace(-1.0, 6.0, 141), LogarithmicHaloPotential(normalize=True)
    )
    return o


def pytest_generate_tests(metafunc):
    # galpy imports must be hear to not interfere with different config settings
    # in different files
    # Maybe I should define a cmdline option to set the config instead...
    import numpy

    from galpy import potential

    if metafunc.function.__name__ in (
        "test_liouville_3d",
        "test_liouville_3d_2d_bridge",
        "test_dxdv_3d_c_vs_python",
    ):
        # Single CATEGORIZED registry of EVERY potential that currently advertises a
        # complete 3D C Hessian (hasC_dxdv3d=True). Each entry is
        # (potential_instance, id_string, category) with
        # category in {"spherical", "axisymmetric", "nonaxisymmetric"}. The
        # parametrized 3D variational tests (det(M)/symplecticity/flow/FD-of-flow in
        # test_liouville_3d, the 2D-reduction bridge in test_liouville_3d_2d_bridge,
        # and the C-vs-Python dxdv check in test_dxdv_3d_c_vs_python) all run over the
        # FULL registry, so adding a future potential is a one-line append below.
        # NB: future Pvar-pot families (e.g. additional non-axisymmetric potentials
        # that gain a full 3D C Hessian incl. zphideriv) append their potentials here.
        liouville3d_registry = [
            (
                potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1, normalize=True),
                "MiyamotoNagaiPotential",
                "axisymmetric",
            ),
            # a==0 exercises the disk->spherical special branch of the C Hessian
            (
                potential.MiyamotoNagaiPotential(amp=1.0, a=0.0, b=0.3, normalize=True),
                "MiyamotoNagaiPotential_a0",
                "axisymmetric",
            ),
            # MN3 expands to three MiyamotoNagai disks in C; exercises that the 3D
            # Hessian is correctly summed over the expanded components.
            (
                potential.MN3ExponentialDiskPotential(
                    amp=1.0, hr=1.0, hz=0.3, normalize=True
                ),
                "MN3ExponentialDiskPotential",
                "axisymmetric",
            ),
            # NOTE: KuzminDiskPotential has a verified-correct full 3D C Hessian
            # (hasC_dxdv3d=True), but it is intentionally NOT in this registry: its
            # potential ~ (a+|z|) is only C^0 across the disk plane, so d2Phi/dz2 and
            # d2Phi/dRdz are discontinuous at z=0. The registry's fixed IC crosses z=0,
            # where the two adaptive integrators legitimately diverge (~4e-6) at the
            # kink -- not a Hessian error. Off-plane the C vs Python dxdv agree to ~1e-11;
            # this is covered by test_orbit.test_kuzmindisk_dxdv_3d_c_vs_python_offplane.
            (
                potential.KuzminKutuzovStaeckelPotential(
                    amp=1.0, ac=5.0, Delta=1.0, normalize=True
                ),
                "KuzminKutuzovStaeckelPotential",
                "axisymmetric",
            ),
            (
                potential.FlattenedPowerPotential(
                    amp=1.0, alpha=0.5, q=0.9, normalize=True
                ),
                "FlattenedPowerPotential",
                "axisymmetric",
            ),
            # alpha==0 exercises the log-potential (LogarithmicHalo-like) branch of
            # the C Hessian (the alpha!=0 power-law branch is the default above).
            (
                potential.FlattenedPowerPotential(
                    amp=1.0, alpha=0.0, q=0.8, normalize=True
                ),
                "FlattenedPowerPotential_alpha0",
                "axisymmetric",
            ),
            # NOTE: DoubleExponentialDiskPotential has a verified-correct full 3D C
            # Hessian (hasC_dxdv3d=True) -- its C R2deriv/z2deriv/Rzderiv reproduce the
            # pure-Python reference dxdv to ~1e-9 -- but it is intentionally NOT in this
            # strict registry. Its forces (and 2nd derivatives) are evaluated by an
            # Ogata/Hankel Bessel quadrature, whose finite absolute accuracy means the
            # registry's finite-difference-of-the-flow check (eps=1e-7 differencing of
            # full nonlinear orbits) sits right at the ~1.2e-4 floor (just over the 1e-4
            # bound) -- NOT a Hessian error (the C-vs-Python dxdv gate passes at ~1e-9).
            # This follows the KuzminDisk/Einasto precedent: covered instead by the
            # dedicated test_orbit.test_doubleexp_dxdv_3d_c_vs_python.
            (
                potential.PlummerPotential(amp=1.0, b=0.7, normalize=True),
                "PlummerPotential",
                "spherical",
            ),
            (
                potential.HernquistPotential(amp=1.0, a=1.3, normalize=True),
                "HernquistPotential",
                "spherical",
            ),
            (
                potential.NFWPotential(amp=1.0, a=2.1, normalize=True),
                "NFWPotential",
                "spherical",
            ),
            (
                potential.JaffePotential(amp=1.0, a=1.7, normalize=True),
                "JaffePotential",
                "spherical",
            ),
            (
                potential.PowerSphericalPotential(amp=1.0, alpha=1.8, normalize=True),
                "PowerSphericalPotential",
                "spherical",
            ),
            (
                potential.PowerSphericalPotentialwCutoff(
                    amp=1.0, alpha=1.0, rc=2.0, normalize=True
                ),
                "PowerSphericalPotentialwCutoff",
                "spherical",
            ),
            (
                potential.DehnenSphericalPotential(
                    amp=1.0, a=1.5, alpha=1.5, normalize=True
                ),
                "DehnenSphericalPotential",
                "spherical",
            ),
            (
                potential.DehnenCoreSphericalPotential(amp=1.0, a=1.6, normalize=True),
                "DehnenCoreSphericalPotential",
                "spherical",
            ),
            (
                potential.BurkertPotential(amp=1.0, a=1.0, normalize=True),
                "BurkertPotential",
                "spherical",
            ),
            (
                potential.IsochronePotential(amp=1.0, b=1.2, normalize=True),
                "IsochronePotential",
                "spherical",
            ),
            (
                potential.HomogeneousSpherePotential(amp=1.0, R=3.0, normalize=True),
                "HomogeneousSpherePotential",
                "spherical",
            ),
            (
                potential.TwoPowerSphericalPotential(
                    amp=1.0, a=1.4, alpha=1.0, beta=4.0, normalize=True
                ),
                "TwoPowerSphericalPotential",
                "spherical",
            ),
            # Closed-form (E_1-based) NFW with an exponential truncation, exactly
            # like the other clean closed-form spherical entries above (not
            # spline-based, so it belongs in the strict registry rather than the
            # relaxed Einasto/interpSpherical precedent below).
            (
                potential.ExpTruncNFWPotential(amp=1.0, a=1.6, rc=4.0, normalize=True),
                "ExpTruncNFWPotential",
                "spherical",
            ),
            # NOTE: PseudoIsothermalPotential, EinastoPotential, and
            # interpSphericalPotential all have verified-correct full 3D C Hessians
            # (hasC_dxdv3d=True; their C-vs-Python unit-deviation dxdv agrees to ~1e-7
            # for every C integrator -- see test_spherical_dxdv_3d_c_vs_python_extra).
            # They are intentionally NOT in this strict registry, which also runs the
            # pure-Python odeint integrator and a 1e-9 3D->2D bridge tolerance:
            #  - Einasto and interpSpherical are spline-interpolated, so the loose
            #    odeint finite-difference-of-flow check (~1e-2 / and the unit-deviation
            #    bridge ~5e-9) is limited by the interpolation accuracy, not the Hessian.
            #  - PseudoIsothermal's (1/r^2)*atan(r/a) profile makes only the odeint
            #    FD-of-flow check marginally exceed 1e-4 (~1.8e-4) at the registry IC,
            #    while every C integrator agrees to ~1.6e-7.
            # NOTE: interpRZPotential also has a verified-correct full 3D C Hessian
            # (hasC_dxdv3d=True when the potential, forces, AND the three 2nd
            # derivatives are interpolated with enable_c; every C integrator matches
            # the pure-Python analytic dxdv of the UNDERLYING potential to ~1.0e-4,
            # interpolation-limited). It is intentionally NOT in this strict registry
            # (the interpSphericalPotential precedent): all its checks sit at spline
            # accuracy rather than the registry's analytic tolerances, and its
            # pure-Python integrator path with enable_c re-packs the full
            # interpolation grids into C per RHS evaluation, far too slow for the
            # registry sweep. Covered by the dedicated
            # test_orbit.test_interprz_dxdv_3d (C-vs-Python-on-underlying-potential,
            # det(M)=1/symplecticity, FD-of-flow).
            (
                potential.SpiralArmsPotential(),
                "SpiralArmsPotential",
                "nonaxisymmetric",
            ),
            # triaxial (b!=1) -> isNonAxi, exercises the full non-axi C Hessian
            # incl. zphideriv (nonzero off-plane for z!=0, phi!=0)
            (
                potential.LogarithmicHaloPotential(
                    amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                ),
                "LogarithmicHaloPotential_triaxial",
                "nonaxisymmetric",
            ),
            # axisymmetric (b=None) -> the C Hessian's faster onem1overb2>=1
            # branch (no sin(phi) term), which the triaxial entry above never
            # exercises; covers those else-branches of R2/z2/Rz/phi2/Rphi/zphi.
            (
                potential.LogarithmicHaloPotential(
                    amp=1.0, core=0.5, q=0.8, normalize=True
                ),
                "LogarithmicHaloPotential_axi",
                "axisymmetric",
            ),
            # EllipsoidalPotential family: full 3D C Hessian via the Gauss-Legendre
            # angle integral over the ellipsoidal density. An oblate (b==1) instance
            # exercises the axisymmetric path; the triaxial (b!=1) instances exercise
            # the genuine non-axisymmetric path (nonzero zphideriv along the orbit).
            (
                potential.PerfectEllipsoidPotential(
                    amp=1.0, a=1.0, b=1.0, c=0.7, normalize=True
                ),
                "PerfectEllipsoidPotential_oblate",
                "axisymmetric",
            ),
            (
                potential.PerfectEllipsoidPotential(
                    amp=1.0, a=1.0, b=0.8, c=0.6, normalize=True
                ),
                "PerfectEllipsoidPotential_triaxial",
                "nonaxisymmetric",
            ),
            (
                potential.TriaxialNFWPotential(
                    amp=1.0, a=2.0, b=0.8, c=0.6, normalize=True
                ),
                "TriaxialNFWPotential",
                "nonaxisymmetric",
            ),
            (
                potential.TriaxialHernquistPotential(
                    amp=1.0, a=1.5, b=0.9, c=0.6, normalize=True
                ),
                "TriaxialHernquistPotential",
                "nonaxisymmetric",
            ),
            (
                # larger scale radius a keeps the fixed IC away from the steep
                # ~1/m central cusp, where the pure-Python odeint reference
                # integrator's finite-difference-of-flow check is otherwise noisy
                # (an integrator/FD-accuracy effect, not a Hessian error: the C
                # Hessian matches Python to ~1e-10 regardless, see
                # test_dxdv_3d_c_vs_python)
                potential.TriaxialJaffePotential(
                    amp=1.0, a=5.0, b=0.9, c=0.6, normalize=True
                ),
                "TriaxialJaffePotential",
                "nonaxisymmetric",
            ),
            (
                potential.TwoPowerTriaxialPotential(
                    amp=1.0, a=1.5, alpha=1.0, beta=4.0, b=0.8, c=0.6, normalize=True
                ),
                "TwoPowerTriaxialPotential",
                "nonaxisymmetric",
            ),
            (
                potential.TriaxialGaussianPotential(
                    amp=1.0, sigma=1.0, b=0.8, c=0.6, normalize=True
                ),
                "TriaxialGaussianPotential",
                "nonaxisymmetric",
            ),
            (
                potential.PowerTriaxialPotential(
                    amp=1.0, alpha=1.0, r1=1.0, b=0.8, c=0.6, normalize=True
                ),
                "PowerTriaxialPotential",
                "nonaxisymmetric",
            ),
            # Time-dependent, non-axisymmetric 3D bar: tform=-4 (in bar periods)
            # keeps the smoothing prefactor at 1 over the test interval, so the
            # full cos/sin(2(phi-Omega_b t-barphi)) angular dependence (incl. a
            # nonzero zphideriv off-plane) is exercised. alpha=0.05 (a standard
            # bar strength) raises |d2Phi/dz/dphi| along the fixed IC above the
            # 1e-3 guard so the C zphideriv coupling is genuinely tested.
            (
                potential.DehnenBarPotential(alpha=0.05),
                "DehnenBarPotential",
                "nonaxisymmetric",
            ),
            # Rotating softened-needle bar (Long & Murali 1992): closed-form
            # Cartesian Hessian in the bar-aligned frame rotated to cylindrical
            # coordinates. b!=0 exercises the triaxial-softening branch; the
            # pattern rotation (omegab!=0) makes it explicitly time-dependent
            # (flow-direction identity auto-skipped), with the full
            # cos/sin(phi - pa - omegab t) angular dependence exercised.
            # omegab=0.9 (not the class default 1.8) keeps the registry IC away
            # from a bar resonance: at omegab=1.8 the orbit is sensitive enough
            # that the default-tolerance odeint FD-of-flow reference orbits
            # accumulate ~1e-3 of integration noise (an integrator-accuracy
            # effect, not a Hessian error: tightening odeint's tolerances or
            # using any C integrator gives ~2e-6; the faster-rotating bar is
            # covered by the dedicated planar dxdv tests in test_orbit.py).
            (
                potential.SoftenedNeedleBarPotential(
                    a=4.0, b=0.5, c=1.0, pa=0.4, omegab=0.9, normalize=True
                ),
                "SoftenedNeedleBarPotential",
                "nonaxisymmetric",
            ),
            # Static (omegab=0) prolate (b=0) needle bar: autonomous, so the
            # flow-direction identity (check 3) -- the strongest free check of
            # the Hessian -- runs; the shorter bar (a=1.5) puts the registry IC
            # near the bar end where the Hessian structure is richest.
            (
                potential.SoftenedNeedleBarPotential(
                    a=1.5, b=0.0, c=0.5, pa=0.4, omegab=0.0, normalize=True
                ),
                "SoftenedNeedleBarPotential_static",
                "nonaxisymmetric",
            ),
            # ---- WrapperPotentials (Pvar-pot.6): the wrapper's full 3D C Hessian
            # is modulation x calc<deriv>(wrapped), so it is complete iff the
            # wrapped potential's 3D Hessian is in C (hasC_dxdv3d). Each wraps a
            # triaxial LogarithmicHalo so the genuine non-axisymmetric zphideriv
            # coupling is exercised; the smooth, time-dependent modulations keep
            # det(M)=1 / symplecticity (Hamiltonian flow) while making the
            # modulation factor non-trivial (!= 1) over the test interval. The
            # flow-direction identity (check 3) is auto-skipped for these
            # explicitly time-dependent potentials.
            (
                potential.DehnenSmoothWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    tform=-2.0,
                    tsteady=8.0,
                ),
                "DehnenSmoothWrapperPotential",
                "nonaxisymmetric",
            ),
            (
                potential.GaussianAmplitudeWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    to=2.5,
                    sigma=2.0,
                ),
                "GaussianAmplitudeWrapperPotential",
                "nonaxisymmetric",
            ),
            (
                potential.TimeDependentAmplitudeWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    A=_liouville3d_tdep_amp,
                ),
                "TimeDependentAmplitudeWrapperPotential",
                "nonaxisymmetric",
            ),
            # SolidBodyRotation only does something to an axisymmetric child
            # (phi -> phi - Omega t - pa is invisible to it), so wrapping the
            # triaxial Log makes the rotating-frame phi-shift -- and hence the
            # zphideriv coupling -- genuinely non-trivial.
            (
                potential.SolidBodyRotationWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    omega=1.3,
                    pa=0.2,
                ),
                "SolidBodyRotationWrapperPotential",
                "nonaxisymmetric",
            ),
            # ---- RotateAndTiltWrapperPotential: the wrapper's full 3D C Hessian
            # evaluates the wrapped potential's cylindrical Hessian at the
            # rotated (and optionally offset) point, builds the Cartesian Hessian
            # there, and conjugates back with the rotation matrix
            # (H = rot^T H' rot). Tilting breaks the z -> -z symmetry, so the
            # z=0 plane is NOT invariant and the 3D->2D bridge check is
            # auto-skipped for these entries (see _planar_invariant in
            # test_orbit.py). Three entries cover the C branch combinations:
            # rotation only, rotation+offset, and offset only (rotSet=false).
            (
                potential.RotateAndTiltWrapperPotential(
                    pot=potential.TriaxialNFWPotential(
                        amp=1.0, a=2.0, b=0.8, c=0.6, normalize=True
                    ),
                    galaxy_pa=0.3,
                    zvec=[numpy.sin(0.4), 0.0, numpy.cos(0.4)],
                ),
                "RotateAndTiltWrapperPotential_tiltedTriaxialNFW",
                "nonaxisymmetric",
            ),
            # inclination/sky_pa angle parametrization + offset: exercises the
            # offsetSet branch of the C Hessian (and the offset force path).
            # The offset is kept small because the default-tolerance pure-Python
            # odeint base orbit of the flow-direction check in test_liouville_3d
            # is otherwise marginally too inaccurate at the fixed registry IC
            # (an integrator-accuracy effect, NOT a Hessian error: the C
            # integrators pass regardless and the C Hessian matches the
            # pure-Python reference to ~4e-11, see test_dxdv_3d_c_vs_python);
            # the larger-offset C paths are covered by the norot entry below.
            (
                potential.RotateAndTiltWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    inclination=0.4,
                    galaxy_pa=0.3,
                    sky_pa=0.2,
                    offset=[0.03, -0.04, 0.02],
                ),
                "RotateAndTiltWrapperPotential_offset",
                "nonaxisymmetric",
            ),
            # offset WITHOUT rotation (norot): exercises the rotSet=false branch
            # of the C Hessian (no conjugation, offset-only point transform)
            (
                potential.RotateAndTiltWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    offset=[0.1, -0.15, 0.07],
                ),
                "RotateAndTiltWrapperPotential_norot_offset",
                "nonaxisymmetric",
            ),
            # moving along a tabulated path and turning with a tabulated
            # orientation: exercises the center and orientation splines of the
            # C Hessian (centerMode 2, orientSet)
            (
                potential.RotateAndTiltWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    center=(
                        numpy.linspace(-1.0, 6.0, 71),
                        0.05
                        * numpy.array(
                            [
                                numpy.cos(numpy.linspace(-1.0, 6.0, 71)),
                                numpy.sin(numpy.linspace(-1.0, 6.0, 71)),
                                0.2 * numpy.linspace(-1.0, 6.0, 71),
                            ]
                        ).T,
                    ),
                    orientation=(
                        numpy.linspace(-1.0, 6.0, 71),
                        numpy.array(
                            [
                                numpy.cos(0.25 * numpy.linspace(-1.0, 6.0, 71)),
                                0.6 * numpy.sin(0.25 * numpy.linspace(-1.0, 6.0, 71)),
                                0.0 * numpy.linspace(-1.0, 6.0, 71),
                                0.8 * numpy.sin(0.25 * numpy.linspace(-1.0, 6.0, 71)),
                            ]
                        ).T,
                    ),
                    offset=[0.03, -0.04, 0.02],
                ),
                "RotateAndTiltWrapperPotential_moving_turning",
                "nonaxisymmetric",
            ),
            # a non-axisymmetric MovingObjectPotential (its general path: a
            # RotateAndTiltWrapperPotential centered on the orbit) in a host;
            # a bar rather than an SCF kernel, whose odeint finite-difference-
            # of-flow error sat at 9.4e-5 of test_liouville_3d's 1e-4 bound
            (
                potential.LogarithmicHaloPotential(normalize=True)
                + potential.MovingObjectPotential(
                    _moving_object_orbit_3d(),
                    pot=potential.SoftenedNeedleBarPotential(
                        amp=0.02, a=0.3, b=0.0, c=0.1, pa=0.3, omegab=0.0
                    ),
                ),
                "MovingObjectPotential_nonaxisymmetric",
                "nonaxisymmetric",
            ),
            # CorotatingRotation has an R-DEPENDENT phi-shift
            # (phi -> phi - vpo R^(beta-1) (t-to) - pa), so -- unlike the clean
            # wrappers above -- the chain rule d/dR -> d/dR - (ds/dR) d/dphi'
            # generates ds/dR (and d2s/dR2) cross terms in every R-derivative of
            # its C Hessian (R2deriv/Rphideriv/Rzderiv). Wrapping SpiralArms
            # (full 3D C Hessian, genuine z-phi coupling) exercises all of them;
            # beta=0 (a vpo/R pattern speed) and to=-1 keep ds/dR and d2s/dR2
            # nonzero over the whole test interval (including at t=0).
            (
                potential.CorotatingRotationWrapperPotential(
                    pot=potential.SpiralArmsPotential(),
                    vpo=1.0,
                    beta=0.0,
                    to=-1.0,
                    pa=0.3,
                ),
                "CorotatingRotationWrapperPotential",
                "nonaxisymmetric",
            ),
            # KuzminLike is a COORDINATE-substituting wrapper (not an amplitude
            # modulation): Phi(R,z) = Phi_wrapped(xi,0) with
            # xi = sqrt(R^2+(a+sqrt(z^2+b^2))^2), so its C Hessian chain-rules the
            # wrapped potential's in-plane Rforce/R2deriv through dxi/dR, dxi/dz,
            # and the three second derivatives of xi. The wrapper output is
            # axisymmetric by construction. b!=0 keeps d2xi/dz2 smooth across the
            # disk plane (b=0 reduces to the C^0 Kuzmin-disk |z| kink excluded
            # above); amp renormalizes the wrapped-Hernquist combination to
            # vc(R=1,z=0)=1 so the shared registry IC gives a well-behaved orbit.
            (
                potential.KuzminLikeWrapperPotential(
                    amp=2.9671384684971,
                    pot=potential.HernquistPotential(amp=1.0, a=1.3, normalize=True),
                    a=1.1,
                    b=0.3,
                ),
                "KuzminLikeWrapperPotential",
                "axisymmetric",
            ),
            # NOTE: MovingObjectPotential has a verified-correct full 3D (and
            # planar) C Hessian -- the kernel's Hessian at the shifted point
            # x-x_obj(t), with hasC_dxdv3d/hasC_dxdv gated on the kernel's
            # capability exactly like hasC -- but it is intentionally NOT in
            # this registry: an entry would need an object orbit integrated at
            # collection time, the physically meaningful configuration is the
            # host+object composite (a bare moving object leaves the registry
            # IC in near-free motion), and its forces/Hessian are evaluated on
            # a spline-interpolated object track (GSL in C, Orbit interpolation
            # in Python), following the precedent of the other interpolated
            # potentials excluded above. It is instead validated by the
            # dedicated tests test_orbit.test_movingobject_dxdv_3d_c_vs_python
            # (C-vs-Python dxdv at ~6e-11 for unit deviations, incl. a nonzero-
            # zphideriv guard), test_orbit.test_movingobject_dxdv_3d
            # (det(M)/symplecticity/FD-of-flow), the planar
            # test_orbit.test_movingobject_dxdv_planar, and the unit-level
            # test_potential.test_MovingObject_2ndderivs_fd (analytic vs FD of
            # the forces at ~3e-10).
            # ---- "Staeckel-approximation" wrappers: NOT amplitude modulations
            # but coordinate-resplittings of the wrapped potential, so their C
            # Hessians chain-rule the wrapped potential's forces and second
            # derivatives along reference curves. Both are axisymmetric by
            # construction, and both reduce to the wrapped potential exactly in
            # the z=0 plane, so the normalized wrapped MiyamotoNagai keeps
            # vc(1,0)=1 for the shared registry IC.
            # OblateStaeckel: Phi(u,v) = (U(u)-V(v))/(sinh^2 u + sin^2 v) in
            # prolate spheroidal coordinates (focal length delta), with U/V
            # built from the wrapped potential along the v=pi/2 and u=u0
            # reference curves (delta=0.45 puts the registry orbit at u~1.5,
            # comfortably away from the u=0 axis guard in dUdu/d2Udu2).
            (
                potential.OblateStaeckelWrapperPotential(
                    pot=potential.MiyamotoNagaiPotential(
                        amp=1.0, a=0.5, b=0.3, normalize=True
                    ),
                    delta=0.45,
                    u0=1.15,
                ),
                "OblateStaeckelWrapperPotential",
                "axisymmetric",
            ),
            # CylindricallySeparable: Phi(R,z) = Phi_w(R,0) + Phi_w(Rp,z)
            # - Phi_w(Rp,0), so R2deriv/z2deriv are the wrapped potential's own
            # second derivatives along the two reference curves and Rzderiv = 0
            # identically (NULL in the parser).
            (
                potential.CylindricallySeparablePotentialWrapper(
                    pot=potential.MiyamotoNagaiPotential(
                        amp=1.0, a=0.5, b=0.3, normalize=True
                    ),
                    Rp=1.0,
                ),
                "CylindricallySeparablePotentialWrapper",
                "axisymmetric",
            ),
            # ---- Composite potential: MWPotential2014 (bulge + disk + halo;
            # Bovy 2015), a CompositePotential whose hasC_dxdv3d aggregates
            # over its components. Each component family is individually in
            # this registry (PowerSphericalPotentialwCutoff + MiyamotoNagai +
            # NFW), so this entry's job is to exercise the multi-component
            # path of the 3D variational machinery: the Cartesian Hessian
            # summed over the components in both the C parser and the
            # pure-Python _EOM. MWPotential2014 is normalized (vc(1,0)=1 by
            # construction), so the shared registry IC is a typical disk orbit.
            (
                potential.MWPotential2014,
                "MWPotential2014",
                "axisymmetric",
            ),
        ]
        ids = [entry[1] for entry in liouville3d_registry]
        if metafunc.function.__name__ == "test_dxdv_3d_c_vs_python":
            # This test also wants the category, to switch on the non-axi check.
            metafunc.parametrize(
                "pot,pot_category",
                [(entry[0], entry[2]) for entry in liouville3d_registry],
                ids=ids,
            )
        else:
            # The det(M)/symplecticity/flow/FD-of-flow and 2D-bridge tests only need
            # the potential instance (the historical `pot` argument name).
            metafunc.parametrize(
                "pot",
                [entry[0] for entry in liouville3d_registry],
                ids=ids,
            )
    if metafunc.function.__name__ == "test_energy_jacobi_conservation":
        # Generate orbit integration tests for all potentials
        # Grab all of the potentials
        pots = [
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
        pots.append("mockFlatEllipticalDiskPotential")
        pots.append("mockFlatLopsidedDiskPotential")
        pots.append("mockFlatCosmphiDiskPotential")
        pots.append("mockFlatCosmphiDiskwBreakPotential")
        pots.append("mockSlowFlatEllipticalDiskPotential")
        pots.append("mockFlatDehnenBarPotential")
        pots.append("mockSlowFlatDehnenBarPotential")
        pots.append("mockFlatSteadyLogSpiralPotential")
        pots.append("mockSlowFlatSteadyLogSpiralPotential")
        pots.append("mockFlatTransientLogSpiralPotential")
        pots.append("specialMiyamotoNagaiPotential")
        pots.append("specialEinastoN6Potential")
        pots.append("specialFlattenedPowerPotential")
        pots.append("BurkertPotentialNoC")
        pots.append("testMWPotential")
        pots.append("testplanarMWPotential")
        pots.append("mockMovingObjectLongIntPotential")
        pots.append("oblateHernquistPotential")
        pots.append("oblateNFWPotential")
        pots.append("prolateNFWPotential")
        pots.append("prolateJaffePotential")
        pots.append("triaxialNFWPotential")
        pots.append("fullyRotatedTriaxialNFWPotential")
        pots.append("NFWTwoPowerTriaxialPotential")  # for planar-from-full
        pots.append("mockSCFZeeuwPotential")
        pots.append("mockSCFNFWPotential")
        pots.append("mockSCFAxiDensity1Potential")
        pots.append("mockSCFAxiDensity2Potential")
        pots.append("mockSCFDensityPotential")
        pots.append("sech2DiskSCFPotential")
        pots.append("expwholeDiskSCFPotential")
        pots.append("altExpwholeDiskSCFPotential")
        pots.append("sech2DiskMultipoleExpansionPotential")
        pots.append("expwholeDiskMultipoleExpansionPotential")
        pots.append("mockFlatSpiralArmsPotential")
        pots.append("mockRotatingFlatSpiralArmsPotential")
        pots.append("mockSpecialRotatingFlatSpiralArmsPotential")
        pots.append("mockFlatDehnenSmoothBarPotential")
        pots.append("mockSlowFlatDehnenSmoothBarPotential")
        pots.append("mockSlowFlatDecayingDehnenSmoothBarPotential")
        pots.append("mockFlatSolidBodyRotationSpiralArmsPotential")
        pots.append("mockFlatSolidBodyRotationPlanarSpiralArmsPotential")
        pots.append("triaxialLogarithmicHaloPotential")
        pots.append("testorbitHenonHeilesPotential")
        pots.append("KuzminKutuzovOblateStaeckelWrapperPotential")
        pots.append("mockFlatCorotatingRotationSpiralArmsPotential")
        pots.append("mockFlatGaussianAmplitudeBarPotential")
        pots.append("nestedListPotential")
        pots.append("mockInterpSphericalPotential")
        pots.append("mockAdiabaticContractionMWP14WrapperPotential")
        pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
        pots.append("testNullPotential")
        pots.append("mockKuzminLikeWrapperPotential")
        pots.append("MWP14CylindricallySeparablePotentialWrapper")
        pots.append("mockMultipoleExpansionSphericalPotential")
        pots.append("mockMultipoleExpansionAxiPotential")
        pots.append("mockMultipoleExpansionPotential")
        pots.append("mockFlatSolidBodyRotationMultipoleExpansionPotential")
        pots.append("mockFlatWeaklyTDMultipoleExpansionPotential")
        pots.append("mockFlatWeaklyTDNonaxiM3MultipoleExpansionPotential")
        pots.append("mockFlatWeaklyTDNonaxiM3SCFPotential")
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
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -10.0
        tol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
        jactol = {}
        jactol["default"] = -10.0
        jactol["RazorThinExponentialDiskPotential"] = -9.0  # these are more difficult
        jactol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
        jactol["mockFlatDehnenBarPotential"] = -8.0  # these are more difficult
        jactol["mockFlatDehnenSmoothBarPotential"] = -8.0  # these are more difficult
        jactol["mockMovingObjectLongIntPotential"] = -8.0  # these are more difficult
        jactol[
            "mockSlowFlatEllipticalDiskPotential"
        ] = -6.0  # these are more difficult (and also not quite conserved)
        jactol[
            "mockSlowFlatSteadyLogSpiralPotential"
        ] = -8.0  # these are more difficult (and also not quite conserved)
        jactol[
            "mockSlowFlatDehnenSmoothBarPotential"
        ] = -8.0  # these are more difficult (and also not quite conserved)
        jactol[
            "mockSlowFlatDecayingDehnenSmoothBarPotential"
        ] = -8.0  # these are more difficult (and also not quite conserved)
        jactol[
            "mockFlatSolidBodyRotationMultipoleExpansionPotential"
        ] = -4.0  # time-dependent, C integration
        jactol[
            "mockFlatWeaklyTDNonaxiM3MultipoleExpansionPotential"
        ] = -6.0  # time-dependent non-axi M=3, C integration
        jactol[
            "mockFlatWeaklyTDNonaxiM3SCFPotential"
        ] = -6.0  # time-dependent non-axi M=3 SCF, C integration
        # Now generate all inputs and run tests
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        jactols = [jactol[p] if p in jactol else tol["default"] for p in pots]
        firstTest = [True if ii == 0 else False for ii in range(len(pots))]
        metafunc.parametrize(
            "pot,ttol,tjactol,firstTest", list(zip(pots, tols, jactols, firstTest))
        )
    elif metafunc.function.__name__ == "test_energy_conservation_linear":
        # Generate linear orbit integration tests for all potentials
        # Grab all of the potentials
        pots = [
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
        pots.append("specialMiyamotoNagaiPotential")
        pots.append("specialFlattenedPowerPotential")
        pots.append("BurkertPotentialNoC")
        pots.append("testMWPotential")
        pots.append("testplanarMWPotential")
        pots.append("testlinearMWPotential")
        pots.append("mockCombLinearPotential")
        pots.append("mockSimpleLinearPotential")
        pots.append("oblateNFWPotential")
        pots.append("prolateNFWPotential")
        pots.append("triaxialNFWPotential")
        pots.append("fullyRotatedTriaxialNFWPotential")
        pots.append("NFWTwoPowerTriaxialPotential")  # for planar-from-full
        pots.append("mockSCFZeeuwPotential")
        pots.append("mockSCFNFWPotential")
        pots.append("mockSCFAxiDensity1Potential")
        pots.append("mockSCFAxiDensity2Potential")
        pots.append("sech2DiskSCFPotential")
        pots.append("expwholeDiskSCFPotential")
        pots.append("altExpwholeDiskSCFPotential")
        pots.append("sech2DiskMultipoleExpansionPotential")
        pots.append("expwholeDiskMultipoleExpansionPotential")
        pots.append("triaxialLogarithmicHaloPotential")
        pots.append("nestedListPotential")
        pots.append("mockInterpSphericalPotential")
        pots.append("mockAdiabaticContractionMWP14WrapperPotential")
        pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
        pots.append("testNullPotential")
        pots.append("mockKuzminLikeWrapperPotential")
        pots.append("MWP14CylindricallySeparablePotentialWrapper")
        pots.append("mockMultipoleExpansionSphericalPotential")
        pots.append("mockMultipoleExpansionAxiPotential")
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
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        rmpots.append("SoftenedNeedleBarPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -10.0
        tol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
        # Now generate all inputs and run tests
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        firstTest = [True if ii == 0 else False for ii in range(len(pots))]
        metafunc.parametrize("pot,ttol,firstTest", list(zip(pots, tols, firstTest)))
    elif metafunc.function.__name__ == "test_liouville_planar":
        # Phase-space-volume (Liouville) check over every planar potential.
        # One case per potential: the nodeid then names the potential that
        # failed, and a per-test timeout applies per potential rather than to
        # the whole walk (which is what the backend runs need).
        # Grab all of the potentials
        pots = [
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
        pots.append("mockFlatEllipticalDiskPotential")
        pots.append("mockFlatLopsidedDiskPotential")
        pots.append("mockFlatCosmphiDiskPotential")
        pots.append("mockFlatCosmphiDiskwBreakPotential")
        pots.append("mockSlowFlatEllipticalDiskPotential")
        pots.append("mockFlatDehnenBarPotential")
        pots.append("mockFlatDehnenBarPotential")
        pots.append("mockSlowFlatDehnenBarPotential")
        pots.append("mockFlatSoftenedNeedleBarPotential")
        pots.append("specialFlattenedPowerPotential")
        pots.append("BurkertPotentialNoC")
        pots.append("NFWTwoPowerTriaxialPotential")  # for planar-from-full
        pots.append("mockSCFZeeuwPotential")
        pots.append("mockSCFNFWPotential")
        pots.append("mockSCFAxiDensity1Potential")
        pots.append("mockSCFAxiDensity2Potential")
        pots.append("mockSCFDensityPotential")
        pots.append("mockFlatSpiralArmsPotential")
        pots.append("mockRotatingFlatSpiralArmsPotential")
        pots.append("mockSpecialRotatingFlatSpiralArmsPotential")
        pots.append("mockFlatSteadyLogSpiralPotential")
        # active transient (peaks mid-window; the plain mockFlatTransientLogSpiral
        # peaks at to=-10, which would be vacuous for the spiral Hessian here)
        pots.append("mockFlatActiveTransientLogSpiralPotential")
        pots.append("mockFlatDehnenSmoothBarPotential")
        pots.append("mockSlowFlatDehnenSmoothBarPotential")
        pots.append("mockSlowFlatDecayingDehnenSmoothBarPotential")
        pots.append("mockFlatSolidBodyRotationSpiralArmsPotential")
        pots.append("triaxialLogarithmicHaloPotential")
        pots.append("testorbitHenonHeilesPotential")
        pots.append("mockFlatTrulyCorotatingRotationSpiralArmsPotential")
        pots.append("mockFlatTrulyGaussianAmplitudeBarPotential")
        pots.append("nestedListPotential")
        pots.append("mockInterpSphericalPotential")
        pots.append("mockAdiabaticContractionMWP14WrapperPotential")
        pots.append("testNullPotential")
        pots.append("mockKuzminLikeWrapperPotential")
        pots.append("mockMultipoleExpansionSphericalPotential")
        pots.append("mockMultipoleExpansionAxiPotential")
        pots.append("mockMultipoleExpansionPotential")
        pots.append("mockMultipoleExpansionLimitedGridPotential")
        pots.append("mockTDMultipoleExpansionLimitedGridPotential")
        pots.append("mockFlatWeaklyTDNonaxiM3MultipoleExpansionPotential")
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
        # rmpots.append('BurkertPotential')
        # Don't have C implementations of the relevant 2nd derivatives
        # (DoubleExponentialDiskPotential now wires the planar R2deriv in C)
        rmpots.append("RazorThinExponentialDiskPotential")
        # Doesn't have C at all
        rmpots.append("AnyAxisymmetricRazorThinDiskPotential")
        # rmpots.append('PowerSphericalPotentialwCutoff')
        # SoftenedNeedleBarPotential now HAS the full analytic Hessian (Python and C;
        # the planar variational equations are exercised here through the realistic
        # mockFlatSoftenedNeedleBarPotential halo+bar configuration appended above, and
        # the Hessian values are pinned by the dedicated
        # test_softenedneedlebar_planar_dxdv_* tests and the liouville3d_registry). The
        # BARE normalized potential -- the entire flat rotation curve generated by a
        # fast-rotating (Omega_b=1.8) needle -- makes the fixed IC here strongly
        # chaotic (||STM|| ~ 6e4 over the 28-time-unit horizon, Lyapunov time ~2.5), so
        # |det M - 1| saturates at the double-precision cancellation floor (~0.1 for
        # the adaptive C integrators, ~4e4 for default-tolerance odeint) REGARDLESS of
        # Hessian correctness; no meaningful det-tolerance exists, hence it stays out.
        rmpots.append("SoftenedNeedleBarPotential")
        # Doesn't have the R2deriv
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -8.0
        tol["KeplerPotential"] = -6.5  # more difficult
        tol["MN3ExponentialDiskPotential"] = -7.0  # more difficult
        tol["NFWPotential"] = -6.0  # more difficult for rk4_c, only one that does this
        tol["TriaxialNFWPotential"] = -4.0  # more difficult
        tol["triaxialLogarithmicHaloPotential"] = -7.0  # more difficult
        tol["FerrersPotential"] = -2.0
        # numerical Ogata/Hankel-quadrature forces -> the adaptive C integrators reach
        # ~1.5e-8 over ~1 Gyr (a quadrature-accuracy effect, not a Hessian error)
        tol["DoubleExponentialDiskPotential"] = -7.0
        tol["HomogeneousSpherePotential"] = -4.0
        tol["KingPotential"] = -6.0
        tol["mockInterpSphericalPotential"] = -4.0  # == HomogeneousSpherePotential
        tol["mockFlatCosmphiDiskwBreakPotential"] = -7.0  # more difficult
        # rotating halo+bar: the fixed-step rk4_c reaches ~3e-7 over the ~1 Gyr horizon
        tol["mockFlatSoftenedNeedleBarPotential"] = -6.0
        # halo+transient spiral: the fixed-step rk4_c reaches ~2e-7 over the horizon
        tol["mockFlatActiveTransientLogSpiralPotential"] = -6.0
        tol[
            "mockFlatTrulyCorotatingRotationSpiralArmsPotential"
        ] = -5.0  # more difficult
        tol["mockMultipoleExpansionPotential"] = -6.5
        tol["mockMultipoleExpansionLimitedGridPotential"] = -5.0
        tol["mockTDMultipoleExpansionLimitedGridPotential"] = -4.0
        tol["mockFlatWeaklyTDNonaxiM3MultipoleExpansionPotential"] = -4.0
        # grid-spline-interpolated embedded Multipole part -> grid-level accuracy
        tol["DiskMultipoleExpansionPotential"] = -5.5
        tol["DiskSCFPotential"] = -7.0  # more difficult
        firstTest = True
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        firstTest = [ii == 0 for ii in range(len(pots))]
        metafunc.parametrize(
            "p,ttol,firstTest", list(zip(pots, tols, firstTest)), ids=pots
        )
    elif metafunc.function.__name__ == "test_zmax":
        # zmax of orbits launched with vz=0, one case per potential.
        # Grab all of the potentials
        pots = [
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
        pots.append("testMWPotential")
        pots.append("mockInterpSphericalPotential")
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
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        # No C and therefore annoying
        rmpots.append("AnyAxisymmetricRazorThinDiskPotential")
        if False:  # _GHACTIONS:
            rmpots.append("DoubleExponentialDiskPotential")
            rmpots.append("RazorThinExponentialDiskPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -16.0
        tol["RazorThinExponentialDiskPotential"] = -6.0  # these are more difficult
        tol["KuzminDiskPotential"] = -6.0  # these are more difficult
        #    tol['DoubleExponentialDiskPotential']= -6. #these are more difficult
        firstTest = True
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        firstTest = [ii == 0 for ii in range(len(pots))]
        metafunc.parametrize(
            "p,ttol,firstTest", list(zip(pots, tols, firstTest)), ids=pots
        )
    elif metafunc.function.__name__ == "test_analytic_ecc_rperi_rap":
        # Analytic vs numerical ecc/rperi/rap, one case per potential.
        # Grab all of the potentials
        pots = [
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
        pots.append("testMWPotential")
        pots.append("testplanarMWPotential")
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
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        rmpots.append(
            "HomogeneousSpherePotential"
        )  # fails currently, because delta estimation gives a NaN due to a 0/0; delta should just be zero, but don't want to special-case
        # No C and therefore annoying
        rmpots.append("AnyAxisymmetricRazorThinDiskPotential")
        if False:  # _GHACTIONS:
            rmpots.append("DoubleExponentialDiskPotential")
            rmpots.append("RazorThinExponentialDiskPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -10.0
        tol["NFWPotential"] = -9.0  # these are more difficult
        tol["ExpTruncNFWPotential"] = -8.0  # these are more difficult, like NFW
        tol["PlummerPotential"] = -9.0  # these are more difficult
        tol["EinastoPotential"] = -9.0  # these are more difficult
        tol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
        tol["RazorThinExponentialDiskPotential"] = -8.0  # these are more difficult
        tol["IsochronePotential"] = -6.0  # these are more difficult
        tol["DehnenSphericalPotential"] = -8.0  # these are more difficult
        tol["DehnenCoreSphericalPotential"] = -8.0  # these are more difficult
        tol["JaffePotential"] = -6.0  # these are more difficult
        tol["TriaxialHernquistPotential"] = -8.0  # these are more difficult
        tol["TriaxialJaffePotential"] = -8.0  # these are more difficult
        tol["TriaxialNFWPotential"] = -8.0  # these are more difficult
        tol["PowerSphericalPotential"] = -8.0  # these are more difficult
        tol["PowerSphericalPotentialwCutoff"] = -8.0  # these are more difficult
        tol["FlattenedPowerPotential"] = -8.0  # these are more difficult
        tol["KeplerPotential"] = -8.0  # these are more difficult
        tol["PseudoIsothermalPotential"] = -7.0  # these are more difficult
        tol["KuzminDiskPotential"] = -8.0  # these are more difficult
        tol["DiskSCFPotential"] = -8.0  # these are more difficult
        tol["DiskMultipoleExpansionPotential"] = -8.0  # these are more difficult
        tol["PowerTriaxialPotential"] = -8.0  # these are more difficult
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        metafunc.parametrize("p,ttol", list(zip(pots, tols)), ids=pots)
    elif metafunc.function.__name__ == "test_analytic_zmax":
        # Analytic vs numerical zmax, one case per potential.
        # Grab all of the potentials
        pots = [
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
        pots.append("testMWPotential")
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
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        rmpots.append(
            "HomogeneousSpherePotential"
        )  # fails currently, because delta estimation gives a NaN due to a 0/0; delta should just be zero, but don't want to special-case
        # No C and therefore annoying
        rmpots.append("AnyAxisymmetricRazorThinDiskPotential")
        if False:  # _GHACTIONS:
            rmpots.append("DoubleExponentialDiskPotential")
            rmpots.append("RazorThinExponentialDiskPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -9.0
        tol["IsochronePotential"] = -4.0  # these are more difficult
        tol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
        tol["RazorThinExponentialDiskPotential"] = -4.0  # these are more difficult
        tol["KuzminKutuzovStaeckelPotential"] = -4.0  # these are more difficult
        tol["PlummerPotential"] = -4.0  # these are more difficult
        tol["PseudoIsothermalPotential"] = -4.0  # these are more difficult
        tol["DehnenSphericalPotential"] = -8.0  # these are more difficult
        tol["DehnenCoreSphericalPotential"] = -8.0  # these are more difficult
        tol["HernquistPotential"] = -8.0  # these are more difficult
        tol["TriaxialHernquistPotential"] = -8.0  # these are more difficult
        tol["JaffePotential"] = -8.0  # these are more difficult
        tol["TriaxialJaffePotential"] = -8.0  # these are more difficult
        tol["TriaxialNFWPotential"] = -8.0  # these are more difficult
        tol["MiyamotoNagaiPotential"] = -7.0  # these are more difficult
        tol["MN3ExponentialDiskPotential"] = -6.0  # these are more difficult
        tol["LogarithmicHaloPotential"] = -7.0  # these are more difficult
        tol["KeplerPotential"] = -7.0  # these are more difficult
        tol["PowerSphericalPotentialwCutoff"] = -8.0  # these are more difficult
        tol["FlattenedPowerPotential"] = -8.0  # these are more difficult
        tol["testMWPotential"] = -6.0  # these are more difficult
        tol["KuzminDiskPotential"] = -4  # these are more difficult
        tol["SCFPotential"] = -8.0  # these are more difficult
        tol["DiskSCFPotential"] = -6.0  # these are more difficult
        tol["MultipoleExpansionPotential"] = -8.0
        tol["DiskMultipoleExpansionPotential"] = -6.0  # these are more difficult
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        metafunc.parametrize("p,ttol", list(zip(pots, tols)), ids=pots)
    return None


def pytest_collection_modifyitems(config, items):
    # galpy.util.multi.parallel_map deliberately forks (spawn fails with pickling
    # issues, #457), while the process typically has other libraries' threads
    # alive (e.g., numexpr's thread pool). Python >= 3.12 warns about this on every
    # fork and from Python 3.15 on, the warning propagates such that running the
    # tests with -W error::DeprecationWarning makes the fork itself raise. Ignore
    # just this warning in the tests; added as a mark, because marks take
    # precedence over -W command-line filters
    import pytest

    fork_warning = pytest.mark.filterwarnings(
        r"ignore:.*is multi-threaded, use of fork\(\) may lead to deadlocks"
        ":DeprecationWarning"
    )
    for item in items:
        item.add_marker(fork_warning)


@pytest.fixture(autouse=True, scope="session")
def _simbad_responses():
    # SIMBAD's queries are answered from recorded responses, unless
    # GALPY_TEST_SIMBAD=live (tests/simbad_replay.py)
    import simbad_replay

    uninstall = simbad_replay.install()
    yield
    uninstall()


def pytest_terminal_summary(terminalreporter):
    import simbad_replay

    if simbad_replay.missed:
        terminalreporter.write_line(
            f"SIMBAD: {len(simbad_replay.missed)} requests were not recorded and "
            "went to SIMBAD; record them with GALPY_TEST_SIMBAD=record"
        )

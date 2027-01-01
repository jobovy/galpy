# galpy.potential.mwpotentials.bar: models of the Milky Way with a bar
import copy
from functools import lru_cache, wraps

import numpy
from scipy import special

from ...backend import use
from ...util import conversion
from .. import (
    CylSplinePotential,
    DehnenSmoothWrapperPotential,
    EinastoPotential,
    MultipoleExpansionPotential,
    PlummerPotential,
    Potential,
    SolidBodyRotationWrapperPotential,
    evaluatePotentials,
    mwpot_helpers,
)
from . import MWPotential2014

__all__ = [
    "Sormani22",
    "Hunter24",
    "BanikBovy19",
    "Khalil25",
    "define_sormani22_model",
    "define_hunter24_model",
    "define_banikbovy19_model",
    "define_khalil25_model",
]


def _numpy_setup(func):
    """Set up fixed potentials with numpy, whichever backend is in use"""

    @wraps(func)
    def wrapped():
        with use("numpy", force=True):
            return func()

    return wrapped


def _sech(x):
    return 2.0 * numpy.exp(-x) / (1.0 + numpy.exp(-2.0 * x))


def _rotating(pot, omega, pa):
    """Rotate a potential with a pattern speed in km/s/kpc and an angle in degrees"""
    return SolidBodyRotationWrapperPotential(
        pot=pot,
        omega=omega / conversion.freq_in_kmskpc(pot._vo, pot._ro),
        pa=pa * numpy.pi / 180.0,
    )


def _scaled(pot, factor):
    """A copy of a potential with its amplitude multiplied by a number that can be traced"""
    out = copy.deepcopy(pot)
    out._amp = out._amp * factor
    return out


def _oval(x, y, xs, ys, c):
    return ((x / xs) ** c + (y / ys) ** c) ** (1.0 / c)


################################ Sormani et al. (2022) ########################
# Densities in 1e10 Msun/kpc^3 as functions of |x|, |y|, |z| in kpc, with x along
# the bar. The parameters are those of Table 1 of the paper, with the additional
# digits in the version that its authors distribute with AGAMA.
def _sormani22_xbar(x, y, z):
    a = _oval(
        _oval(x, y, 0.490209137, 0.392017253, 2.23179266),
        z,
        1.0,
        0.229482096,
        1.99110223,
    )
    xshape = sum(
        numpy.exp(
            -(
                (numpy.hypot((x + s * 1.34152138 * z) / 0.750504078, y / 0.468875471))
                ** 1.94025114
            )
        )
        for s in (1.0, -1.0)
    )
    return (
        0.316273226
        * _sech(a**0.87322794)
        * (1.0 + 0.625670015 * xshape)
        * numpy.exp(-(x**2 + y**2 + z**2) / 4.36983774**2)
    )


def _sormani22_longbar(x, y, z, rho, xs, ys, zs, cperp, n, R2, R1, n2, n1):
    R = numpy.maximum(numpy.hypot(x, y), 1e-10)
    with numpy.errstate(over="ignore", under="ignore"):
        return (
            rho
            * _sech(z / zs) ** 2
            * numpy.exp(
                -(_oval(x, y, xs, ys, cperp) ** n) - (R / R2) ** n2 - (R1 / R) ** n1
            )
        )


_SORMANI22_LONGBARS = (
    # rho, x, y, z, c_perp, n, R2, R1, n2, n1 (cutoffs inside R1 and outside R2)
    (0.0495381575, 5.36363324, 0.958522229, 0.610542494, 0.96964522)
    + (3.05125124, 3.19043585, 0.558255674, 16.7310332, 3.19575493),
    (1743.04936, 0.477961423, 0.266853061, 0.25151692, 1.87882599)
    + (0.98013671, 2.20415408, 7.60708626, -27.2907665, 1.62966434),
)


def _sormani22_bar(R, z, phi):
    """The three components of the bar"""
    x, y, z = (numpy.fabs(w) for w in (R * numpy.cos(phi), R * numpy.sin(phi), z))
    return _sormani22_xbar(x, y, z) + sum(
        _sormani22_longbar(x, y, z, *p) for p in _SORMANI22_LONGBARS
    )


def _portail17_center(R, z, phi):
    """The central mass of Portail et al. (2017)"""
    m = R * numpy.hypot(numpy.cos(phi), numpy.sin(phi) / 0.5)
    norm = 0.2 / (4.0 * numpy.pi * 0.25**2 * 0.05 * 0.5)
    return norm * numpy.exp(-m / 0.25 - numpy.fabs(z) / 0.05)


def _sormani22_disk(R, z):
    return (
        0.103063359
        / (4.0 * 0.151100601)
        * numpy.exp(
            -((R / 4.75409497) ** 1.5360878) - 4.68804907 / numpy.maximum(R, 1e-10)
        )
        * _sech((numpy.fabs(z) / 0.151100601) ** 0.715915848)
    )


def _sormani22_halo(R, z):
    return 0.0263 * numpy.exp(-((numpy.hypot(R, z / 0.8) / 1.84) ** 0.74))


@lru_cache(maxsize=None)
@_numpy_setup
def _sormani22_components():
    """Bar (at rest, along the x axis), disk, and halo of the Sormani et al. (2022) model"""
    ro, vo = 8.2, 238.0
    units = {"ro": ro, "vo": vo}
    amp = 10.0 / conversion.dens_in_msolpc3(vo, ro)  # from 1e10 Msun/kpc^3
    grid = {"nR": 60, "nz": 60, "Rscale": 0.1 / ro, "zscale": 0.03 / ro} | units
    return (
        CylSplinePotential.from_density(
            lambda R, z, phi: (
                amp
                * (
                    _sormani22_bar(ro * R, ro * z, phi)
                    + _portail17_center(ro * R, ro * z, phi)
                )
            ),
            M=25,
            phisym=True,
            **grid,
        ),
        CylSplinePotential.from_density(
            lambda R, z: amp * _sormani22_disk(ro * R, ro * z), **grid
        ),
        MultipoleExpansionPotential.from_density(
            lambda R, z: amp * _sormani22_halo(ro * R, ro * z),
            L=13,
            symmetry="axisymmetric",
            rgrid=numpy.geomspace(1e-4, 100.0, 401),
            **units,
        ),
    )


def define_sormani22_model(omega=39.0, pa=28.0):
    """
    Set up the barred Milky Way model of Sormani et al. (2022).

    This is an analytical fit to the density of the bar and disk in the dynamical model of Portail et al. (2017), with the central mass and the dark halo of that model.

    Parameters
    ----------
    omega : float, optional
        Pattern speed of the bar in km/s/kpc. Default: 39, the value from Portail et al. (2017).
    pa : float, optional
        Angle in degrees between the bar and the line from the Galactic center to the Sun at t=0. Default: 28, the value from Portail et al. (2017). For positive values, the near end of the bar is at positive Galactic longitude, as in the Milky Way.

    Returns
    -------
    CompositePotential
        Bar (SolidBodyRotationWrapperPotential), disk (CylSplinePotential), and halo (MultipoleExpansionPotential).

    Notes
    -----
    - The model represents the Milky Way well within about 5 kpc, but is not a good model of the disk farther out.
    - The first component is a wrapper: its attribute ``_pot`` is the bar at rest, along the x axis.
    - 2026-12-30 - Written - Bovy (UofT)

    References
    ----------
    .. [1] Sormani et al. (2022), MNRAS, 514, L5. ADS: https://ui.adsabs.harvard.edu/abs/2022MNRAS.514L...5S.
    .. [2] Portail et al. (2017), MNRAS, 465, 1621. ADS: https://ui.adsabs.harvard.edu/abs/2017MNRAS.465.1621P.

    """
    bar, disk, halo = _sormani22_components()
    return _rotating(bar, omega, pa) + disk + halo


################################ Hunter et al. (2024) #########################
def _hunter24_stellar_disk(R, z):
    return sum(
        mwpot_helpers.expexp_dens_with_hole(R, z, *p)
        for p in ((2.0, 2.4, 0.3, 0.13719), (2.8, 2.4, 0.9, 0.092391))
    )


def _hunter24_gas_disk(R, z):
    return sum(
        mwpot_helpers.expsech2_dens_with_hole(R, z, *p)
        for p in ((7.0, 4.0, 0.085, 0.00531), (1.5, 12.0, 0.045, 0.218))
    )


def _hunter24_nuclear(R, z):
    """Nuclear star cluster and nuclear stellar disk"""
    a = numpy.hypot(R, z / 0.73)
    cluster = (
        (3.0 - 0.71)
        * 0.0061
        / (4.0 * numpy.pi * 0.73)
        * 0.0059
        / (a**0.71 * (a + 0.0059) ** (4.0 - 0.71))
    )
    a = numpy.hypot(R, z / 0.37)
    return cluster + 153.0 * (
        1.311 * numpy.exp(-((a / 0.00506) ** 0.72)) + numpy.exp(-((a / 0.0246) ** 0.79))
    )


def _hunter24_spiral(R, z, phi):
    """Perturbation of the density of the stellar disk by the spiral arms; the
    azimuth increases in the direction of rotation, opposite to that in the paper"""
    s, wind = (R / 5.0) ** 2, 2.0 / numpy.tan(numpy.radians(12.5))
    wind = wind * numpy.log(numpy.maximum(R, 1e-10) / 9.64)
    shape = -2.0 * special.i0e(s) + sum(
        numpy.exp(-s * (1.0 - numpy.cos(2.0 * (numpy.radians(gamma) - phi) - wind)))
        for gamma in (139.5, 69.75)
    )
    # the limit of 1.5 (R > 16.7 kpc) avoids negative densities, as in the AGAMA version
    strength = numpy.minimum(0.36 * (R / 8.179) ** 2, 1.5)
    return strength * shape * _hunter24_stellar_disk(R, z)


_HUNTER24_UNITS = {"ro": 8.179, "vo": 229.0}


def _hunter24_spline(dens, Rscale, zscale, **kwargs):
    """The potential of a density in 1e10 Msun/kpc^3 as a function of R and z in kpc"""
    ro = _HUNTER24_UNITS["ro"]
    amp = 10.0 / conversion.dens_in_msolpc3(_HUNTER24_UNITS["vo"], ro)
    return CylSplinePotential.from_density(
        lambda R, z, *phi: amp * dens(ro * R, ro * z, *phi),
        Rscale=Rscale / ro,
        zscale=zscale / ro,
        **kwargs,
        **_HUNTER24_UNITS,
    )


@lru_cache(maxsize=None)
@_numpy_setup
def _hunter24_components():
    """Bar (at rest, along the x axis), disks, center, and halo of the Hunter et al. (2024) model"""
    ro, vo = _HUNTER24_UNITS["ro"], _HUNTER24_UNITS["vo"]
    amp = 10.0 / conversion.dens_in_msolpc3(vo, ro)  # from 1e10 Msun/kpc^3
    grid = {"nR": 60, "nz": 60}
    center = PlummerPotential(
        amp=4.154e-4 / conversion.mass_in_1010msol(vo, ro),
        b=1e-4 / ro,
        **_HUNTER24_UNITS,
    ) + MultipoleExpansionPotential.from_density(
        lambda R, z: amp * _hunter24_nuclear(ro * R, ro * z),
        L=17,
        symmetry="axisymmetric",
        rgrid=numpy.geomspace(1e-6, 100.0, 801),
        **_HUNTER24_UNITS,
    )
    # Einasto profile with a mass of 1.1e12 Msun, n=4.5, and a half-mass radius of 96 kpc
    n = 4.5
    rs = 96.0 * (3.0 * n - 1.0 / 3.0) ** -n / ro
    halo = EinastoPotential(
        amp=110.0
        / conversion.mass_in_1010msol(vo, ro)
        / (4.0 * numpy.pi * rs**3 * n * special.gamma(3.0 * n)),
        h=rs,
        n=n,
        **_HUNTER24_UNITS,
    )
    return (
        _hunter24_spline(_sormani22_bar, 0.1, 0.03, M=25, phisym=True, **grid),
        _hunter24_spline(_hunter24_stellar_disk, 0.1, 0.03, **grid),
        _hunter24_spline(_hunter24_gas_disk, 0.1, 0.03, **grid),
        center,
        halo,
    )


@lru_cache(maxsize=None)
@_numpy_setup
def _hunter24_spiral_arms():
    """Spiral arms (at rest, for a bar along the x axis) of the Hunter et al. (2024) model"""
    return _hunter24_spline(
        _hunter24_spiral, 2.0, 0.1, M=21, nR=160, nz=60, Rmax=10.0, zmax=5.0
    )


def define_hunter24_model(omega=37.5, pa=28.0, spiral=False, omega_spiral=22.5):
    """
    Set up the Milky Way model of Hunter et al. (2024).

    This is a model of the entire Galaxy: the bar of Sormani et al. (2022), stellar and gas disks, spiral arms, the nuclear stellar disk and star cluster, the central black hole, and a dark halo, fit to the circular velocity curve.

    Parameters
    ----------
    omega : float, optional
        Pattern speed of the bar in km/s/kpc.
    pa : float, optional
        Angle in degrees between the bar and the line from the Galactic center to the Sun at t=0. For positive values, the near end of the bar is at positive Galactic longitude, as in the Milky Way.
    spiral : bool, optional
        If True, include the spiral arms.
    omega_spiral : float, optional
        Pattern speed of the spiral arms in km/s/kpc.

    Returns
    -------
    CompositePotential
        Bar (SolidBodyRotationWrapperPotential), stellar disk and gas disk (CylSplinePotential), central black hole (PlummerPotential), nuclear star cluster and stellar disk (MultipoleExpansionPotential), halo (EinastoPotential), and, if requested, spiral arms (SolidBodyRotationWrapperPotential).

    Notes
    -----
    - The parameters are those in the paper, which reproduce its circular velocity at the Sun (229 km/s) and its table of resonances. The version of this model that comes with AGAMA uses slightly different parameters for the disk and halo.
    - The spiral arms are at the given phase with respect to the bar at t=0. Because their strength increases with R, it is limited to that at R=16.7 kpc farther out, such that the density does not become negative (as in the AGAMA version).
    - Wrappers have the potential at rest, for a bar along the x axis, as their attribute ``_pot``.
    - 2026-12-30 - Written - Bovy (UofT)

    References
    ----------
    .. [1] Hunter et al. (2024), A&A, 692, A216. ADS: https://ui.adsabs.harvard.edu/abs/2024A&A...692A.216H.
    .. [2] Sormani et al. (2022), MNRAS, 514, L5. ADS: https://ui.adsabs.harvard.edu/abs/2022MNRAS.514L...5S.

    """
    bar, *rest = _hunter24_components()
    out = _rotating(bar, omega, pa)
    for pot in rest:
        out = out + pot
    if spiral:
        out = out + _rotating(_hunter24_spiral_arms(), omega_spiral, pa)
    return out


################################ Banik & Bovy (2019) ###########################
# The bar of Wang et al. (2012): lengths in kpc and density in units of its rho_0
def _banikbovy19_bar(R, z, phi):
    s2 = R**2 * ((numpy.cos(phi) / 1.49) ** 2 + (numpy.sin(phi) / 0.58) ** 2)
    return numpy.exp(-numpy.sqrt(s2**2 + (z / 0.4) ** 4) / 2.0)


def _banikbovy19_spheroid(R, z):
    r2 = numpy.hypot(0.6 * R, z) / 0.4
    return r2**-1.85 * numpy.exp(-r2)


@lru_cache(maxsize=None)
@_numpy_setup
def _banikbovy19_components():
    """Bar (at rest, along the x axis), its azimuthal average, and the spheroid for a total mass of 1e10 Msun"""
    ro, vo = 8.0, 220.0  # those of MWPotential2014
    units = {"ro": ro, "vo": vo}
    c, w = numpy.polynomial.legendre.leggauss(50)
    c = (c + 1.0) / 2.0
    volume = 4.0 * numpy.pi * numpy.sqrt(numpy.pi / 2.0) * 1.49 * 0.58 * 0.4 * (
        numpy.sum(w / 2.0 * ((1.0 - c**2) ** 2 + c**4) ** -0.75)
    ) + 4.0 * numpy.pi * 0.4**3 / 0.6**2 * special.gamma(1.15)
    amp = 10.0 / conversion.dens_in_msolpc3(vo, ro) / volume
    bar, average = (
        CylSplinePotential.from_density(
            lambda R, z, phi: amp * _banikbovy19_bar(ro * R, ro * z, phi),
            M=M,
            phisym=True,
            nR=60,
            nz=60,
            Rscale=0.2 / ro,
            zscale=0.1 / ro,
            Rmax=20.0,
            zmax=20.0,
            **units,
        )
        for M in (21, 1)
    )
    spheroid = MultipoleExpansionPotential.from_density(
        lambda R, z: amp * _banikbovy19_spheroid(ro * R, ro * z),
        L=17,
        symmetry="axisymmetric",
        rgrid=numpy.geomspace(1e-5, 10.0, 401),
        **units,
    )
    return bar, average, spheroid


def define_banikbovy19_model(mass=1e10, omega=39.0, pa=27.0, age=None):
    """
    Set up the barred version of MWPotential2014 of Banik & Bovy (2019).

    The bulge of MWPotential2014 is replaced by the bar of Wang et al. (2012). When the bar is more massive than the bulge (5e9 Msun), the mass of the disk is reduced by the difference.

    Parameters
    ----------
    mass : float, optional
        Mass of the bar in Msun, including its axisymmetric central part.
    omega : float, optional
        Pattern speed of the bar in km/s/kpc.
    pa : float, optional
        Angle in degrees between the bar and the line from the Galactic center to the Sun at t=0. For positive values, the near end of the bar is at positive Galactic longitude, as in the Milky Way.
    age : float, optional
        Age of the bar at t=0 in Gyr. The bar then grows from its azimuthal average over two rotation periods, as in Dehnen (2000). Default: the bar does not change.

    Returns
    -------
    CompositePotential
        Bar (SolidBodyRotationWrapperPotential), axisymmetric central part of the bar (MultipoleExpansionPotential), and the disk and halo of MWPotential2014. If ``age`` is set, the bar is a DehnenSmoothWrapperPotential, and its azimuthal average, which it replaces, is added at the end.

    Notes
    -----
    - 2026-12-30 - Written - Bovy (UofT)

    References
    ----------
    .. [1] Banik & Bovy (2019), MNRAS, 484, 2009. ADS: https://ui.adsabs.harvard.edu/abs/2019MNRAS.484.2009B.
    .. [2] Wang et al. (2012), MNRAS, 427, 1429. ADS: https://ui.adsabs.harvard.edu/abs/2012MNRAS.427.1429W.

    """
    bar, average, spheroid = _banikbovy19_components()
    ro, vo = bar._ro, bar._vo
    _, disk, halo = MWPotential2014
    disk_mass = disk._amp * conversion.mass_in_1010msol(vo, ro)
    disk = _scaled(disk, 1.0 - (mass / 1e10 - 0.5) / disk_mass)
    bar = _rotating(_scaled(bar, mass / 1e10), omega, pa)
    out = _scaled(spheroid, mass / 1e10) + disk + _scaled(halo, 1.0)
    if age is not None:
        times = {
            "tform": -age / conversion.time_in_Gyr(vo, ro),
            "tsteady": 4.0 * numpy.pi / bar._omega,
        }
        bar = DehnenSmoothWrapperPotential(pot=bar, **times)
        out = out + DehnenSmoothWrapperPotential(
            pot=_scaled(average, mass / 1e10), decay=True, **times
        )
    out = bar + out
    out.turn_physical_on(ro=ro, vo=vo)
    return out


################################ Khalil et al. (2025) #########################
# Lengths in kpc and densities in 1e10 Msun/kpc^3. The parameters are those of
# Tables 1 and 2 of the paper, with the additional digits in the version that its
# first author distributes with AGAMA, which also adds the bar's dependence on z.
_KHALIL25_UNITS = {"ro": 8.275, "vo": 241.5}


def _khalil25_disk(R, z):
    """Stellar and gas disk"""
    return sum(
        surfdens / 2.0 / hz * numpy.exp(-R / hR - numpy.fabs(z) / hz)
        for surfdens, hR, hz in ((0.118814, 2.4, 0.3), (0.0071772, 4.8, 0.13))
    )


def _khalil25_bulge(R, z):
    r = numpy.hypot(R, z)
    x = r / 8.1581
    return (
        0.010834
        * x**-1.30368
        * (1.0 + x) ** (1.30368 - 2.9067)
        * numpy.exp(-((r / 0.83073) ** 2.0))
    )


def _khalil25_halo(R, z):
    return 0.0456 * numpy.exp(-((numpy.hypot(R, z / 0.8) / 0.65) ** 0.499))


def _khalil25_bar(R, z, phi):
    """Potential of the bar relative to that of the axisymmetric model at z=0"""
    x = R / 12.0
    return sum(
        K
        * x ** (a - 1.0)
        * numpy.maximum(1.0 - x, 0.0) ** (b - 1.0)
        * numpy.cos(m * phi)
        / (1.0 + (z / (0.45 * R + z0)) ** 2.0)
        for m, K, a, b, z0 in (
            (2, 0.25552453, 1.80362025, 5.08270614, 0.05),
            (4, 8.45479173, 4.08573902, 10.69978858, 0.025),
            (6, 210.40997238, 5.95902218, 16.06541472, 0.05),
        )
    )


# m, amplitude, phase, pitch angle, and the position and width of the cutoffs
_KHALIL25_ARMS = (
    (2, 0.00148275, 3.9765, 0.1415, 6.6461, 26.404, 0.3),
    (3, 0.00062510, 1.4261, 0.2386, 7.9695, 19.653, 1.1612),
)


def _khalil25_arms(R, z, phi, m, K, phase, pitch, R1, R2, width):
    """Potential of spiral arms relative to that of the axisymmetric model at the Sun:
    that of Cox & Gomez (2002) without its exponential decline"""

    def kh(R):
        return m * 0.13 / R / numpy.sin(pitch)

    def strength(R):
        return R * (1.0 + 0.3 * kh(R)) / (1.0 + kh(R) + 0.3 * kh(R) ** 2.0)

    R, ro = numpy.maximum(R, 1e-3), _KHALIL25_UNITS["ro"]
    beta = kh(R) * (1.0 + 0.4 * kh(R))
    # sech^beta, which does not overflow
    x = numpy.fabs(z) * kh(R) / 0.13 / beta
    vertical = numpy.exp(-beta * (x + numpy.log((1.0 + numpy.exp(-2.0 * x)) / 2.0)))
    cutoff = (
        (1.0 + numpy.tanh((R - R1) / width))
        * (1.0 - numpy.tanh((R - R2) / width))
        / 4.0
    )
    phase = phi - phase + numpy.log(R / ro) / numpy.tan(pitch)
    return K * strength(R) / strength(ro) * cutoff * vertical * numpy.cos(m * phase)


class _FunctionPotential(Potential):
    """A potential given as a function of (R, z, phi), to represent by splines"""

    def __init__(self, func):
        Potential.__init__(self, **_KHALIL25_UNITS)
        self.isNonAxi = True
        self._func = func

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        return self._func(R, z, phi)


@lru_cache(maxsize=None)
@_numpy_setup
def _khalil25_axisymmetric():
    """Disks, bulge, and halo of the Khalil et al. (2025) model"""
    ro, vo = _KHALIL25_UNITS["ro"], _KHALIL25_UNITS["vo"]
    amp = 10.0 / conversion.dens_in_msolpc3(vo, ro)
    disk = CylSplinePotential.from_density(
        lambda R, z: amp * _khalil25_disk(ro * R, ro * z),
        nR=60,
        nz=60,
        Rscale=0.5 / ro,
        zscale=0.05 / ro,
        **_KHALIL25_UNITS,
    )
    bulge, halo = (
        MultipoleExpansionPotential.from_density(
            lambda R, z, dens=dens: amp * dens(ro * R, ro * z),
            L=L,
            symmetry=symmetry,
            rgrid=numpy.geomspace(*rgrid, 401),
            **_KHALIL25_UNITS,
        )
        for dens, L, symmetry, rgrid in (
            (_khalil25_bulge, 1, "spherical", (1e-5, 1.0)),
            (_khalil25_halo, 9, "axisymmetric", (1e-4, 100.0)),
        )
    )
    return disk, bulge, halo


@lru_cache(maxsize=None)
@_numpy_setup
def _khalil25_bar_and_arms():
    """Bar (at rest, along the x axis) and spiral arms (at rest, at t=0) of the Khalil et al. (2025) model"""
    ro = _KHALIL25_UNITS["ro"]
    disk, bulge, halo = _khalil25_axisymmetric()
    axi = disk + bulge + halo

    def Phi0(R):
        R, indx = numpy.unique(R, return_inverse=True)
        return evaluatePotentials(axi, R, 0.0, use_physical=False)[indx]

    bar = CylSplinePotential.from_potential(
        _FunctionPotential(
            lambda R, z, phi: Phi0(R) * _khalil25_bar(ro * R, ro * z, phi)
        ),
        M=7,
        phisym=True,
        nR=120,
        Rmax=4.0,
        zmax=4.0,
        **_KHALIL25_UNITS,
    )
    arms = [
        CylSplinePotential.from_potential(
            _FunctionPotential(
                lambda R, z, phi, p=p: (
                    Phi0(1.0) * _khalil25_arms(ro * R, ro * z, phi, *p)
                )
            ),
            M=p[0] + 1,
            nR=300,
            nz=40,
            Rmax=4.0,
            zmax=2.0,
            Rscale=3.0,
            zscale=0.02,
            **_KHALIL25_UNITS,
        )
        for p in _KHALIL25_ARMS
    ]
    return bar, arms


def define_khalil25_model(
    omega=37.0, pa=28.0, spiral=True, omega_spiral=(13.071, 16.406)
):
    """
    Set up the Milky Way model of Khalil et al. (2025).

    This is a model for orbits in the plane of the disk: axisymmetric disks, bulge, and halo, a bar, and two sets of spiral arms, one with two and one with three arms, with parameters found by comparing the velocities of stars near the Sun in Gaia DR3 to the model's.

    Parameters
    ----------
    omega : float, optional
        Pattern speed of the bar in km/s/kpc.
    pa : float, optional
        Angle in degrees between the bar and the line from the Galactic center to the Sun at t=0. For positive values, the near end of the bar is at positive Galactic longitude, as in the Milky Way.
    spiral : bool, optional
        If False, leave out the spiral arms.
    omega_spiral : tuple of float, optional
        Pattern speeds of the two-armed and three-armed spirals in km/s/kpc.

    Returns
    -------
    CompositePotential
        Bar (SolidBodyRotationWrapperPotential), stellar and gas disk (CylSplinePotential), bulge and halo (MultipoleExpansionPotential), and, if requested, two-armed and three-armed spiral (SolidBodyRotationWrapperPotential).

    Notes
    -----
    - The bar and the arms are perturbations of the potential, without a net mass, that the paper defines for z=0 only. Their dependence on z is a simple assumption: that of the version of the model that its first author distributes with AGAMA for the bar and that of Cox & Gomez (2002) for the arms. The model is not meant for the vertical structure of the bar, or for its center, where its potential is not smooth.
    - The arms are cut off smoothly at the inner and outer radii given in the paper, with the widths of the AGAMA version.
    - In the paper, the bar and the arms grow in time. Use DehnenSmoothWrapperPotential for this.
    - Wrappers have the potential at rest as their attribute ``_pot``.
    - 2026-12-30 - Written - Bovy (UofT)

    References
    ----------
    .. [1] Khalil et al. (2025), A&A, 699, A263. ADS: https://ui.adsabs.harvard.edu/abs/2025A&A...699A.263K.
    .. [2] Cox & Gomez (2002), ApJS, 142, 261. ADS: https://ui.adsabs.harvard.edu/abs/2002ApJS..142..261C.

    """
    bar, arms = _khalil25_bar_and_arms()
    out = _rotating(bar, omega, pa)
    for pot in _khalil25_axisymmetric():
        out = out + pot
    if spiral:
        for arm, omega_arm in zip(arms, omega_spiral):
            out = out + _rotating(arm, omega_arm, 0.0)
    return out


# Set up when they are first used
_MODELS = {
    "Sormani22": define_sormani22_model,
    "Hunter24": define_hunter24_model,
    "BanikBovy19": define_banikbovy19_model,
    "Khalil25": define_khalil25_model,
}


def __getattr__(name):
    if name not in _MODELS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = _MODELS[name]()
    return globals()[name]


def __dir__():
    return sorted({*globals(), *__all__})

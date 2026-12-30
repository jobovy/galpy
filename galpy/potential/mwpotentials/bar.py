# galpy.potential.mwpotentials.bar: models of the Milky Way with a bar
from functools import lru_cache

import numpy

from ...util import conversion
from .. import (
    CylSplinePotential,
    MultipoleExpansionPotential,
    SolidBodyRotationWrapperPotential,
)

__all__ = ["Sormani22", "define_sormani22_model"]


def _sech(x):
    return 2.0 * numpy.exp(-x) / (1.0 + numpy.exp(-2.0 * x))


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
    """The three components of the bar and the central mass of Portail et al. (2017)"""
    x, y, z = (numpy.fabs(w) for w in (R * numpy.cos(phi), R * numpy.sin(phi), z))
    central = (
        0.2
        / (4.0 * numpy.pi * 0.25**2 * 0.05 * 0.5)
        * numpy.exp(-numpy.hypot(x, y / 0.5) / 0.25 - z / 0.05)
    )
    return (
        _sormani22_xbar(x, y, z)
        + sum(_sormani22_longbar(x, y, z, *p) for p in _SORMANI22_LONGBARS)
        + central
    )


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
def _sormani22_components():
    """Bar (at rest, along the x axis), disk, and halo of the Sormani et al. (2022) model"""
    ro, vo = 8.2, 238.0
    units = {"ro": ro, "vo": vo}
    amp = 10.0 / conversion.dens_in_msolpc3(vo, ro)  # from 1e10 Msun/kpc^3
    grid = {"nR": 60, "nz": 60, "Rscale": 0.1 / ro, "zscale": 0.03 / ro} | units
    return (
        CylSplinePotential.from_density(
            lambda R, z, phi: amp * _sormani22_bar(ro * R, ro * z, phi),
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
    return (
        SolidBodyRotationWrapperPotential(
            pot=bar,
            omega=omega / conversion.freq_in_kmskpc(bar._vo, bar._ro),
            pa=numpy.radians(pa),
        )
        + disk
        + halo
    )


def __getattr__(name):
    if name != "Sormani22":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = define_sormani22_model()
    return globals()[name]


def __dir__():
    return sorted({*globals(), *__all__})

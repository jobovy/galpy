# McMillan (2017) potential as first implemented in the galpy framework by
# Mackereth & Bovy (2018)
import numpy

from ..potential import CylSplinePotential, NFWPotential, mwpot_helpers
from ..util import conversion

# Suppress the numpy floating-point warnings that this code generates...
old_error_settings = numpy.seterr(all="ignore")
# Unit normalizations
ro = 8.21
vo = 233.1
sigo = conversion.surfdens_in_msolpc2(vo=vo, ro=ro)
rhoo = conversion.dens_in_msolpc3(vo=vo, ro=ro)
# gas disk parameters (fixed in McMillan 2017...)
Rd_HI = 7.0 / ro
Rm_HI = 4.0 / ro
zd_HI = 0.085 / ro
Sigma0_HI = 53.1 / sigo
Rd_H2 = 1.5 / ro
Rm_H2 = 12.0 / ro
zd_H2 = 0.045 / ro
Sigma0_H2 = 2180.0 / sigo
# parameters of best-fitting model in McMillan (2017)
# stellar disks
Sigma0_thin = 896.0 / sigo
Rd_thin = 2.5 / ro
zd_thin = 0.3 / ro
Sigma0_thick = 183.0 / sigo
Rd_thick = 3.02 / ro
zd_thick = 0.9 / ro
# bulge
rho0_bulge = 98.4 / rhoo
r0_bulge = 0.075 / ro
rcut = 2.1 / ro
# DM halo
rho0_halo = 0.00854 / rhoo
rh = 19.6 / ro


def gas_dens(R, z):
    return mwpot_helpers.expsech2_dens_with_hole(
        R, z, Rd_HI, Rm_HI, zd_HI, Sigma0_HI
    ) + mwpot_helpers.expsech2_dens_with_hole(R, z, Rd_H2, Rm_H2, zd_H2, Sigma0_H2)


def stellar_dens(R, z):
    return mwpot_helpers.expexp_dens(
        R, z, Rd_thin, zd_thin, Sigma0_thin
    ) + mwpot_helpers.expexp_dens(R, z, Rd_thick, zd_thick, Sigma0_thick)


def bulge_dens(R, z):
    return mwpot_helpers.core_pow_dens_with_cut(
        R, z, 1.8, r0_bulge, rcut, rho0_bulge, 0.5
    )


# generate separate disk, bulge, and halo potentials - and combined potential
_GRID = {"nR": 120, "nz": 120, "Rscale": 0.01, "zscale": 0.005}
McMillan_bulge = CylSplinePotential.from_density(bulge_dens, ro=ro, vo=vo, **_GRID)
McMillan_disk = CylSplinePotential.from_density(
    lambda R, z: gas_dens(R, z) + stellar_dens(R, z), ro=ro, vo=vo, **_GRID
)
McMillan_halo = NFWPotential(amp=rho0_halo * (4 * numpy.pi * rh**3), a=rh, ro=ro, vo=vo)
# Go back to old floating-point warnings settings
numpy.seterr(**old_error_settings)
McMillan17 = McMillan_disk + McMillan_halo + McMillan_bulge

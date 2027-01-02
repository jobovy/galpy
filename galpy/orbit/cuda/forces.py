"""Forces of a potential, evaluated on a GPU."""

import numpy

from . import driver, nvrtc, source


def evaluate_forces(pot, R, z, phi=0.0, t=0.0, v=(0.0, 0.0, 0.0)):
    """
    Evaluate the forces of a potential on a GPU, with the code used to integrate orbits.

    Parameters
    ----------
    pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        The potential.
    R : float or numpy.ndarray
        Cylindrical Galactocentric radius (in internal units).
    z : float or numpy.ndarray
        Vertical height (in internal units).
    phi : float or numpy.ndarray, optional
        Azimuth (in rad; default: 0.0).
    t : float or numpy.ndarray, optional
        Time (in internal units; default: 0.0).
    v : sequence or numpy.ndarray, optional
        Velocity in cylindrical coordinates along the first axis (vR, vT, vz; in internal units; default: zero), for forces that depend on it.

    Returns
    -------
    numpy.ndarray
        The radial force, vertical force, and azimuthal torque along the first axis.

    Notes
    -----
    - 2026-12-31 - Written - Bovy (UofT)
    """
    points = numpy.stack(numpy.broadcast_arrays(R, z, phi, t, *v)).astype("float64")
    code, args, tables = source.potential_source(pot, t=points[3])
    program = nvrtc.compile(
        code + source.kernel_source("forces"), source.headers(), driver.arch()
    )
    out = driver.run(
        program,
        "forces",
        [points[0].size, points],
        numpy.empty((3, points[0].size)),
        constants={"galpy_args": args},
        pointers={"galpy_tables": tables},
    )
    return out.reshape((3, *points.shape[1:]))

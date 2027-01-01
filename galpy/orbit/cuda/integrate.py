"""Integrate 3D orbits on a GPU."""

import numpy

from ...potential.Potential import _check_c
from ..integrateFullOrbit import _parse_tol
from . import driver, nvrtc, source

_THREADS = 128  # in a block
_BLOCKS_PER_PROCESSOR = 6  # what fits on a multiprocessor of an H100


def check_cuda(pot, dim, t):
    """
    Check whether orbits can be integrated on a GPU, and raise an error if not.

    Parameters
    ----------
    pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        The potential to integrate the orbits in.
    dim : int
        The dimension of the orbits.
    t : numpy.ndarray
        The times at which one wants the result.

    Notes
    -----
    - 2026-12-31 - Written - Bovy (UofT)
    """
    if dim != 3:
        raise ValueError("Only three-dimensional orbits can be integrated on a GPU")
    if t.ndim > 1:
        raise ValueError("Orbits on a GPU must all use the same time array")
    if not _check_c(pot):
        raise NotImplementedError(
            "Orbit integration on a GPU requires potentials that are implemented in C"
        )
    source.potential_source(pot, t=t)
    nvrtc._load()
    driver.arch()


def integrateFullOrbit_cuda(
    pot, yo, t, int_method="dop853_cuda", rtol=None, atol=None, dt=None
):
    """
    Integrate 3D orbits on an NVIDIA GPU.

    Parameters
    ----------
    pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        The potential to integrate the orbits in.
    yo : numpy.ndarray
        Initial conditions [R,vR,vT,z,vz,phi] of each orbit, with shape [N,6].
    t : numpy.ndarray
        The times at which one wants the result.
    int_method : str, optional
        Integration method: 'dop853_cuda', 'leapfrog_cuda', 'symplec4_cuda', 'symplec6_cuda', 'rk4_cuda', or 'rk6_cuda'.
    rtol : float, optional
        Relative tolerance.
    atol : float, optional
        Absolute tolerance.
    dt : float, optional
        Step for the methods with a fixed step; must be an integer divisor of the time between outputs (default: determined from the tolerances for each orbit).

    Returns
    -------
    tuple
        (y, err)
        y : array, shape (N,len(t),6)
            The orbits; NaN from the time at which an orbit cannot be continued.
        err : array of ints, shape (N,)
            1 for orbits that could not be integrated to the end, 0 for all others.

    Notes
    -----
    - 2026-12-31 - Written - Bovy (UofT)
    """
    t = numpy.asarray(t, dtype="float64")
    method = int_method.replace("_cuda", "")
    kernel = source.kernel_name(method)
    code, args, tables = source.potential_source(pot, t=t)
    program = nvrtc.compile(
        code + source.kernel_source(method),
        source.headers(),
        driver.arch(),
    )
    yo = numpy.asarray(yo, dtype="float64")
    rtol, atol = (float(tol) for tol in _parse_tol(rtol, atol))  # logarithms
    if kernel == "fixed_step":
        # dt must have the sign of the output times; -9999.99 to determine it
        options = [-9999.99 if dt is None else float(dt), rtol, atol]
    else:
        options = [float(numpy.exp(rtol)), float(numpy.exp(atol))]
    # In parts when the orbits don't fit in the memory of the GPU
    orbit_nbytes = 8 * 6 * (len(t) + 1)
    chunk = max(int(0.8 * driver.free_memory()) // orbit_nbytes, 1)
    out = numpy.empty((len(yo), len(t), 6))
    for start in range(0, len(yo), chunk):
        part = yo[start : start + chunk]
        blocks = min(
            -(-len(part) // _THREADS), _BLOCKS_PER_PROCESSOR * driver.processors()
        )
        driver.run(
            program,
            kernel,
            [
                len(part),
                part,
                len(t),
                t,
                *options,
                numpy.zeros(1, dtype=numpy.int32),
            ],
            out[start : start + chunk],
            constants={"galpy_args": args},
            pointers={"galpy_tables": tables},
            threads=_THREADS,
            blocks=blocks,
            interruptible=True,
        )
    return out, numpy.isnan(out[:, -1, 0]).astype(numpy.int32)

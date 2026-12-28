import ctypes

import numpy
from numpy.ctypeslib import ndpointer

from ..backend._namespaces import param_grad_array
from ..util import _load_extension_libs

_lib, _ext_loaded = _load_extension_libs.load_libgalpy()

# columns of the input and output arrays of the C code
_NCOLIN, _NCOLOUT = 16, 16


def actionAngleStaeckelTriaxial_c(pot, points, mode, order):
    """
    Use C to calculate the orbit class, actions, frequencies, and angles in the triaxial Staeckel approximation

    Parameters
    ----------
    pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential
    points : numpy.ndarray
        Array of shape [N,16] with the coordinates (u,p,q), their momenta, the signs of (x,y,z), delta1^2, delta2^2, v^2 / 2, v^T (L-nu) v / 2, and the kinetic part of G(tau) at tau = Delta1^2+Delta2^2, Delta2^2, and 0
    mode : int
        0: only the class and the limits, 1: also the actions, 2: also the frequencies, 3: also the angles
    order : int
        Order of the Gauss-Legendre integration

    Returns
    -------
    tuple
        (out,err) where:
           * out: array of shape [N,16] with the actions, frequencies, angles, the class (the sum of 8 if u reaches 0, 4 if p reaches 0, 2 if p reaches pi/2, and 1 if q reaches pi/2; sums that are not those of one of the four orbit classes are inconsistent), and the smallest and largest (u,p,q)
           * err: number of unbound orbits, or -1 if the potential cannot be evaluated in C

    Notes
    -----
    - 2026-12-21 - Written - Bovy (UofT)
    """
    # Parse the potential
    from ..orbit.integrateFullOrbit import _parse_pot
    from ..orbit.integratePlanarOrbit import _prep_tfuncs

    npot, pot_type, pot_args, pot_tfuncs = _parse_pot(pot, potforactions=True)
    pot_tfuncs = _prep_tfuncs(pot_tfuncs)

    # Set up the C code
    ndarrayFlags = ("C_CONTIGUOUS", "WRITEABLE")
    evalFunc = _lib.actionAngleStaeckelTriaxial_eval
    evalFunc.restype = None
    evalFunc.argtypes = [
        ctypes.c_int,
        ndpointer(dtype=numpy.float64, flags=ndarrayFlags),
        ctypes.c_int,
        ndpointer(dtype=numpy.int32, flags=ndarrayFlags),
        ndpointer(dtype=numpy.float64, flags=ndarrayFlags),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ndpointer(dtype=numpy.float64, flags=ndarrayFlags),
        ctypes.POINTER(ctypes.c_int),
    ]

    # Run the C code
    points = numpy.require(points, dtype=numpy.float64, requirements=["C", "W"])
    out = numpy.zeros((len(points), _NCOLOUT))
    err = ctypes.c_int(0)
    evalFunc(
        len(points),
        points,
        npot,
        pot_type,
        pot_args,
        pot_tfuncs,
        mode,
        order,
        out,
        ctypes.byref(err),
    )
    return (out, err.value)


def potential_in_c(pot):
    """Whether the value of the potential, rather than just its forces, is implemented in
    C; False for a parameter that is traced or differentiated, which C cannot take"""
    if param_grad_array(pot) is not None:
        return False
    point = numpy.ones((1, _NCOLIN))
    return actionAngleStaeckelTriaxial_c(pot, point, 0, 1)[1] >= 0

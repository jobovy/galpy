import ctypes

import numpy
from numpy.ctypeslib import ndpointer

from ..util import _load_extension_libs

_lib, _ext_loaded = _load_extension_libs.load_libgalpy()

# number of columns of the output array of the C code
_NCOLOUT = 14


def actionAngleStaeckelInterp_c(ips, nharm, params, points, maxiter=30):
    """
    Use C to find the tori of a family of actionAngleStaeckelInverse (setup_interp=True) through phase-space points

    Parameters
    ----------
    ips : tuple of HermiteFamily3D
        Interpolants of the family of (J_R, J_z, u_c[, delta]) as a function of the labels (x, y) and abs(L_z) of the tori, and of the half-widths and the harmonics of the u and the v map
    nharm : tuple of numpy.ndarray
        Numbers of harmonics of the u and the v map in each cell
    params : tuple of float
        GM and b of the auxiliary isochrone, and the focal length (not used if this is a table of the family)
    points : numpy.ndarray
        Array of shape [N,7] with (R,vR,vT,z,vz,phi) and the label x of the torus to start from
    maxiter : int, optional
        Maximum number of iterations. Default is 30.

    Returns
    -------
    numpy.ndarray
        Array of shape [N,14] with J_R, J_z, the angles (R,phi,z), the labels x and y, the center and half-width of the libration in u, the half-width of that in v, the focal length, and the derivatives of x with respect to (J_R, J_z, L_z). All are nan for points that are not on a torus of the family

    Notes
    -----
    - 2026-12-31 - Written - Bovy (UofT)
    """
    # Set up the C code
    ndarrayFlags = ("C_CONTIGUOUS", "WRITEABLE")
    double = ndpointer(dtype=numpy.float64, flags=ndarrayFlags)
    integer = ndpointer(dtype=numpy.int32, flags=ndarrayFlags)
    evalFunc = _lib.actionAngleStaeckelInterp_eval
    evalFunc.restype = None
    evalFunc.argtypes = [
        ctypes.c_int,
        double,
        integer,
        double,
        double,
        double,
        double,
        integer,
        integer,
        double,
        ctypes.c_int,
        double,
    ]

    def array(x, dtype=numpy.float64):
        return numpy.require(x, dtype=dtype, requirements=["C", "W"])

    # Run the C code
    out = numpy.empty((len(points), _NCOLOUT))
    evalFunc(
        len(points),
        array(points),
        array(
            [n for ip in ips for n in (*ip._nodes.shape[:3], ip._nodes.shape[-1])],
            numpy.int32,
        ),
        array(numpy.concatenate([x for ip in ips for x in (ip._x, ip._y, ip._z)])),
        *(array(ip._nodes) for ip in ips),
        *(array(n, numpy.int32) for n in nharm),
        array(params),
        maxiter,
        out,
    )
    return out

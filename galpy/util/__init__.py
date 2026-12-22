import hashlib
import os
import pickle
import pickletools
import shutil
import tempfile
import warnings

import numpy
import scipy.linalg as linalg

from ..util.config import __config__

_SHOW_WARNINGS = __config__.getboolean("warnings", "verbose")


class galpyWarning(Warning):
    pass


# galpy warnings only shown if verbose = True in the configuration
class galpyWarningVerbose(galpyWarning):
    pass


def _warning(
    message, category=galpyWarning, filename="", lineno=-1, file=None, line=None
):
    if issubclass(category, galpyWarning):
        if not issubclass(category, galpyWarningVerbose) or _SHOW_WARNINGS:
            print("galpyWarning: " + str(message))
    else:
        print(warnings.formatwarning(message, category, filename, lineno))


warnings.showwarning = _warning


def save_pickles(savefilename, *args, **kwargs):
    """
    Save things to a pickle file.

    Parameters
    ----------
    savefilename : str
        Name of the file to save to; actual save operation will be performed on a temporary file and then that file will be shell mv'ed to savefilename.
    *args : tuple
        Things to pickle (as many as you want!).
    **kwargs : dict
        testKeyboardInterrupt : bool, optional
            If True, raises KeyboardInterrupt to test if the function can handle it.

    Returns
    -------
    None

    Notes
    -----
    - 2010-? - Written - Bovy (NYU)
    - 2011-08-23 - generalized and added to galpy.util - Bovy (NYU)
    """

    saving = True
    interrupted = False
    file, tmp_savefilename = tempfile.mkstemp()  # savefilename+'.tmp'
    os.close(file)  # Easier this way
    while saving:
        try:
            savefile = open(tmp_savefilename, "wb")
            file_open = True
            if kwargs.get("testKeyboardInterrupt", False) and not interrupted:
                raise KeyboardInterrupt
            for f in args:
                pickle.dump(f, savefile, pickle.HIGHEST_PROTOCOL)
            savefile.close()
            file_open = False
            shutil.move(tmp_savefilename, savefilename)
            saving = False
            if interrupted:
                raise KeyboardInterrupt
        except KeyboardInterrupt:
            if not saving:
                raise
            print("KeyboardInterrupt ignored while saving pickle ...")
            interrupted = True
        finally:
            if file_open:
                savefile.close()


# The globals that pickled numpy arrays need (protocols 3-5; numpy >= 2 and < 2
# module paths): galpy's save files hold nothing else, and any other global
# could run code when loaded
_reconstruct = numpy.ones(1).__reduce__()[0]
_frombuffer = numpy.ones(1).__reduce_ex__(5)[0]
_SAVEFILE_GLOBALS = {
    ("numpy", "ndarray"): numpy.ndarray,
    ("numpy", "dtype"): numpy.dtype,
    ("numpy._core.multiarray", "_reconstruct"): _reconstruct,
    ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
    ("numpy._core.numeric", "_frombuffer"): _frombuffer,
    ("numpy.core.numeric", "_frombuffer"): _frombuffer,
}


class _SavefileUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return _SAVEFILE_GLOBALS[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(
                f"galpy save files only hold numbers and numpy arrays; refusing to load {module}.{name}"
            ) from None


def load_pickle(savefile):
    """
    Load one object from an open galpy save file (e.g., written by save_pickles).

    Parameters
    ----------
    savefile : file object
        Open, seekable binary file.

    Returns
    -------
    object
        The next object in the file.

    Notes
    -----
    - Unlike pickle.load, this only loads numbers, strings, containers, and numpy arrays, so a crafted file cannot run code when loaded.
    - 2026-12-02 - Written - Bovy (UofT)
    """
    # Extension opcodes fetch already-loaded callables without find_class
    start = savefile.tell()
    for opcode, _, _ in pickletools.genops(savefile):
        if opcode.name in ("EXT1", "EXT2", "EXT4"):
            raise pickle.UnpicklingError(
                "galpy save files do not use pickle extension codes; refusing to load"
            )
    savefile.seek(start)
    return _SavefileUnpickler(savefile).load()


def logsumexp(arr, axis=0):
    """Faster logsumexp?"""
    minarr = numpy.amax(arr, axis=axis)
    if axis == 1:
        minarr = numpy.reshape(minarr, (arr.shape[0], 1))
    if axis == 0:
        minminarr = numpy.tile(minarr, (arr.shape[0], 1))
    elif axis == 1:
        minminarr = numpy.tile(minarr, (1, arr.shape[1]))
    elif axis == None:
        minminarr = numpy.tile(minarr, arr.shape)
    else:
        raise NotImplementedError("'galpy.util.logsumexp' not implemented for axis > 2")
    if axis == 1:
        minarr = numpy.reshape(minarr, (arr.shape[0]))
    return minarr + numpy.log(numpy.sum(numpy.exp(arr - minminarr), axis=axis))


_TINY = 0.000000001


def stable_cho_factor(x, tiny=_TINY):
    """
    Stable version of the cholesky decomposition

    Parameters
    ----------
    x : numpy.ndarray
        Positive definite matrix
    tiny : float, optional
        Tiny number to add to the covariance matrix to make the decomposition stable (has a default)

    Returns
    -------
    tuple
        (L, lowerFlag) - output from scipy.linalg.cho_factor for lower=True

    Notes
    -----
    - 2009-09-25 - Written - Bovy (NYU)
    """

    return linalg.cho_factor(
        x + numpy.sum(numpy.diag(x)) * tiny * numpy.eye(x.shape[0]), lower=True
    )


def fast_cholesky_invert(A, logdet=False, tiny=_TINY):
    """
    Invert a positive definite matrix by using its Cholesky decomposition.

    Parameters
    ----------
    A : numpy.ndarray
        Matrix to be inverted.
    logdet : bool, optional
        If True, return the logarithm of the determinant as well.
    tiny : float, optional
        Tiny number to add to the covariance matrix to make the decomposition stable (has a default).

    Returns
    -------
    numpy.ndarray or tuple
        If logdet is False, the inverse of the input matrix. If logdet is True, the inverse and the logarithm of the determinant of the input matrix.

    Notes
    -----
    - 2009-10-07 - Written - Bovy (NYU)
    """

    L = stable_cho_factor(A, tiny=tiny)
    if logdet:
        return (
            linalg.cho_solve(L, numpy.eye(A.shape[0])),
            2.0 * numpy.sum(numpy.log(numpy.diag(L[0]))),
        )
    else:
        return linalg.cho_solve(L, numpy.eye(A.shape[0]))


def _zvec_pa_rotation(zvec, pa):
    """The rotation pa_rot(pa) . zvec_rot(zvec) of the triaxial potentials and
    RotateAndTiltWrapperPotential (either may be None). numpy unless pa or zvec
    holds a backend array, which gives that backend's (differentiable) matrix."""
    from ..backend import as_backend_constant, is_backend_array, promote_scalars
    from ..backend._namespaces import namespace_from_arrays

    zlist = isinstance(zvec, (list, tuple))
    refs = [x for x in [pa] + (list(zvec) if zlist else [zvec]) if is_backend_array(x)]
    if not refs:
        if not pa is None:
            pa_rot = numpy.array(
                [
                    [numpy.cos(pa), numpy.sin(pa), 0.0],
                    [-numpy.sin(pa), numpy.cos(pa), 0.0],
                    [0.0, 0.0, 1.0],
                ]
            )
        else:
            pa_rot = numpy.eye(3)
        if not zvec is None:
            # a float copy: an integer zvec cannot be normalized in place, and
            # the caller's array is not to be modified
            zvec = numpy.array(zvec, dtype=float)
            zvec /= numpy.sqrt(numpy.sum(zvec**2.0))
            zvec_rot = _rotate_to_arbitrary_vector(
                numpy.array([[0.0, 0.0, 1.0]]), zvec, inv=True
            )[0]
        else:
            zvec_rot = numpy.eye(3)
        return numpy.dot(pa_rot, zvec_rot)
    ref = refs[0]
    xp = namespace_from_arrays((ref,))
    eye = as_backend_constant(xp, numpy.eye(3), ref)
    if pa is None:
        pa_rot = eye
    else:
        if not is_backend_array(pa):  # a plain pa with a backend zvec
            pa = as_backend_constant(xp, pa, ref)
        c, s = xp.cos(pa), xp.sin(pa)
        z0, one = xp.zeros_like(c), xp.ones_like(c)
        pa_rot = xp.stack(
            [xp.stack([c, s, z0]), xp.stack([-s, c, z0]), xp.stack([z0, z0, one])]
        )
    if zvec is None:
        zvec_rot = eye
    else:
        if zlist and any(is_backend_array(x) for x in zvec):
            zvec = xp.stack(promote_scalars(xp, *zvec))
        elif not is_backend_array(zvec):
            zvec = as_backend_constant(xp, numpy.asarray(zvec, dtype=float), ref)
        zvec = zvec / xp.sqrt(xp.sum(zvec**2.0))
        zvec_rot = _rotate_to_arbitrary_vector(
            numpy.array([[0.0, 0.0, 1.0]]), zvec, inv=True
        )[0]
    return pa_rot @ zvec_rot


def _array_cache_key(arr):
    """Key identifying a (C-contiguous) array, for caches of values computed at
    it: its bytes alone do not tell apart the same points in different shapes"""
    return arr.shape, arr.dtype.str, hashlib.md5(arr).hexdigest()


def _rotate_to_arbitrary_vector(v, a, inv=False, _dontcutsmall=False):
    r"""Return a rotation matrix that rotates v to align with unit vector a
    i.e. R . v = |v|\hat{a}"""
    from ..backend import (
        as_backend_constant,
        asarray_on_device,
        device_of,
        is_backend_array,
        promote_scalars,
    )
    from ..backend._namespaces import namespace_from_arrays

    # Dispatch DATA-first (not via the forced-context get_namespace): this leaf is
    # called from numpy-context code (streamspraydf/streamgapdf/rotated potentials)
    # that may feed it numpy data even under a forced backend, so numpy v and a
    # take the byte-identical numpy branch regardless of the forced default. A
    # backend a (a differentiated zvec) takes the backend branch with a numpy v.
    if isinstance(a, (list, tuple)) and any(is_backend_array(x) for x in a):
        ref = next(x for x in a if is_backend_array(x))
        xp = namespace_from_arrays((ref,))
        a = xp.stack(promote_scalars(xp, *a))
    if not (is_backend_array(v) or is_backend_array(a)):
        normv = v / numpy.tile(numpy.sqrt(numpy.sum(v**2.0, axis=1)), (3, 1)).T
        rotaxis = numpy.cross(normv, a)
        rotaxis /= numpy.tile(numpy.sqrt(numpy.sum(rotaxis**2.0, axis=1)), (3, 1)).T
        crossmatrix = numpy.empty((len(v), 3, 3))
        crossmatrix[:, 0, :] = numpy.cross(rotaxis, [1, 0, 0])
        crossmatrix[:, 1, :] = numpy.cross(rotaxis, [0, 1, 0])
        crossmatrix[:, 2, :] = numpy.cross(rotaxis, [0, 0, 1])
        costheta = numpy.dot(normv, a)
        sintheta = numpy.sqrt(1.0 - costheta**2.0)
        if inv:
            sgn = 1.0
        else:
            sgn = -1.0
        out = (
            numpy.tile(costheta, (3, 3, 1)).T * numpy.tile(numpy.eye(3), (len(v), 1, 1))
            + sgn * numpy.tile(sintheta, (3, 3, 1)).T * crossmatrix
            + numpy.tile(1.0 - costheta, (3, 3, 1)).T
            * (rotaxis[:, :, numpy.newaxis] * rotaxis[:, numpy.newaxis, :])
        )
        if not _dontcutsmall:
            out[numpy.fabs(costheta - 1.0) < 10.0**-10.0] = numpy.eye(3)
            out[numpy.fabs(costheta + 1.0) < 10.0**-10.0] = -numpy.eye(3)
        return out
    # genuine backend array (jax/torch): out-of-place, differentiable in v and a.
    # The rotaxis-normalization denominator is guarded so a v parallel to a --
    # whose row is degenerate and cut/masked below anyway -- does not NaN-poison
    # AD. The namespace is the backend operand's own; the other one (a Python
    # list axis, a numpy v) joins it as a constant.
    ref = v if is_backend_array(v) else a
    xp = namespace_from_arrays((ref,))
    if not is_backend_array(v):
        v = as_backend_constant(xp, numpy.asarray(v, dtype=float), ref)
    if not is_backend_array(a):
        a = as_backend_constant(xp, numpy.asarray(a, dtype=float), ref)
    elif ref is v:  # both backend: one device
        a = asarray_on_device(xp, a, device_of(v))
    normv = v / xp.sqrt(xp.sum(v**2.0, axis=1))[:, None]
    nx, ny, nz = normv[:, 0], normv[:, 1], normv[:, 2]
    rotaxis = xp.stack(
        [ny * a[2] - nz * a[1], nz * a[0] - nx * a[2], nx * a[1] - ny * a[0]], axis=-1
    )
    raxnorm = xp.sqrt(xp.sum(rotaxis**2.0, axis=1))
    rotaxis = (
        rotaxis / xp.where(raxnorm == 0.0, xp.ones_like(raxnorm), raxnorm)[:, None]
    )
    rx, ry, rz = rotaxis[:, 0], rotaxis[:, 1], rotaxis[:, 2]
    zero = xp.zeros_like(rx)
    crossmatrix = xp.stack(
        [
            xp.stack([zero, rz, -ry], axis=-1),
            xp.stack([-rz, zero, rx], axis=-1),
            xp.stack([ry, -rx, zero], axis=-1),
        ],
        axis=1,
    )
    costheta = xp.sum(normv * a, axis=1)
    sintheta = xp.sqrt(1.0 - costheta**2.0)
    sgn = 1.0 if inv else -1.0
    eye = as_backend_constant(xp, numpy.eye(3), v)
    out = (
        costheta[:, None, None] * eye
        + sgn * sintheta[:, None, None] * crossmatrix
        + (1.0 - costheta)[:, None, None] * (rotaxis[:, :, None] * rotaxis[:, None, :])
    )
    if not _dontcutsmall:
        out = xp.where((xp.abs(costheta - 1.0) < 1e-10)[:, None, None], eye, out)
        out = xp.where((xp.abs(costheta + 1.0) < 1e-10)[:, None, None], -eye, out)
    return out

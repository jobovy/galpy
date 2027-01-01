"""Run compiled code on NVIDIA GPUs (a small ctypes interface to the CUDA driver)."""

import ctypes
import functools
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy

_HOST_THREADS = 8
_NOT_READY = 600  # CUresult
_HOSTALLOC_DEVICEMAP = 2

# CUdevice_attribute
_MULTIPROCESSOR_COUNT = 16
_COMPUTE_CAPABILITY_MAJOR, _COMPUTE_CAPABILITY_MINOR = 75, 76


@functools.cache
def _load():
    """Load the CUDA driver, which comes with the driver of the GPU."""
    name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
    try:
        return ctypes.CDLL(name)
    except OSError as error:
        raise RuntimeError("No NVIDIA driver found to run on a GPU") from error


def _call(name, *args):
    """Call a function of the driver and check whether it succeeded."""
    status = getattr(_load(), name)(*args)
    if status:
        raise RuntimeError(f"{name} failed with CUDA error {status}")


@functools.cache
def _context():
    """Start using the first GPU (CUDA_VISIBLE_DEVICES selects which one that is)."""
    device, context = ctypes.c_int(), ctypes.c_void_p()
    _call("cuInit", 0)
    _call("cuDeviceGet", ctypes.byref(device), 0)
    # The context that other libraries in this process, e.g., jax, use as well
    _call("cuDevicePrimaryCtxRetain", ctypes.byref(context), device)
    return device, context


def _attribute(attribute):
    device, _ = _context()
    value = ctypes.c_int()
    _call("cuDeviceGetAttribute", ctypes.byref(value), attribute, device)
    return value.value


def arch():
    """Return the architecture of the GPU, e.g., 'sm_90'."""
    major, minor = map(
        _attribute, (_COMPUTE_CAPABILITY_MAJOR, _COMPUTE_CAPABILITY_MINOR)
    )
    return f"sm_{major}{minor}"


def processors():
    """Return the number of multiprocessors of the GPU."""
    return _attribute(_MULTIPROCESSOR_COUNT)


def free_memory():
    """Return the free memory of the GPU in bytes."""
    _, context = _context()
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    _call("cuCtxPushCurrent_v2", context)
    _call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
    _call("cuCtxPopCurrent_v2", ctypes.byref(ctypes.c_void_p()))
    return free.value


def _pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def _wait():
    """Wait for the kernel, without blocking CTRL-C."""
    while (status := _load().cuStreamQuery(None)) == _NOT_READY:
        time.sleep(5e-4)
    if status:
        raise RuntimeError(f"Running on the GPU failed with CUDA error {status}")


def run(
    code,
    kernel,
    args,
    out,
    constants=None,
    pointers=None,
    threads=128,
    blocks=None,
    interruptible=False,
):
    """
    Run a kernel.

    Parameters
    ----------
    code : bytes
        The compiled code.
    kernel : str
        The name of the kernel.
    args : list
        The kernel's arguments: ints, floats, and numpy arrays, which are copied to the GPU. The last argument of the kernel is the output and is not included.
    out : numpy.ndarray
        A contiguous array of doubles that is filled with the output.
    constants : dict, optional
        Values for the code's global variables, {name: numpy.ndarray}.
    pointers : dict, optional
        Values for the memory that the code's global pointers point to, {name: numpy.ndarray}. Empty arrays are skipped.
    threads : int, optional
        The number of threads in a block.
    blocks : int, optional
        The number of blocks (default: one thread for each element of the last axis of the output).
    interruptible : bool, optional
        True for kernels that stop when what their global pointer galpy_interrupted points to becomes non-zero, which CTRL-C then does.

    Returns
    -------
    numpy.ndarray
        out.

    Notes
    -----
    - 2026-12-31 - Written - Bovy (UofT)
    """
    if blocks is None:
        blocks = -(-out.shape[-1] // threads)
    _, context = _context()
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    buffers = []
    flag = ctypes.c_void_p()  # in the CPU's memory, readable by the GPU

    def allocate(nbytes):
        buffer = ctypes.c_uint64()
        _call("cuMemAlloc_v2", ctypes.byref(buffer), ctypes.c_size_t(max(nbytes, 1)))
        buffers.append(buffer)
        return buffer

    def copy_to(address, array):
        nbytes = ctypes.c_size_t(array.nbytes)
        _call("cuMemcpyHtoD_v2", address, _pointer(array), nbytes)

    _call("cuCtxPushCurrent_v2", context)
    try:
        _call("cuModuleLoadData", ctypes.byref(module), code)
        _call("cuModuleGetFunction", ctypes.byref(function), module, kernel.encode())
        constants = dict(constants or {})
        if interruptible:
            _call(
                "cuMemHostAlloc",
                ctypes.byref(flag),
                ctypes.c_size_t(ctypes.sizeof(ctypes.c_int)),
                _HOSTALLOC_DEVICEMAP,
            )
            ctypes.c_int.from_address(flag.value).value = 0
            address = ctypes.c_uint64()
            _call("cuMemHostGetDevicePointer_v2", ctypes.byref(address), flag, 0)
            constants["galpy_interrupted"] = numpy.array(
                [address.value], dtype=numpy.uint64
            )
        for name, value in (pointers or {}).items():
            if value.size > 0:
                buffer = allocate(value.nbytes)
                copy_to(buffer, value)
                constants[name] = numpy.array([buffer.value], dtype=numpy.uint64)
        for name, value in constants.items():
            address, size = ctypes.c_uint64(), ctypes.c_size_t()
            _call(
                "cuModuleGetGlobal_v2",
                ctypes.byref(address),
                ctypes.byref(size),
                module,
                name.encode(),
            )
            copy_to(address, value)
        values = []
        for arg in args:
            if isinstance(arg, numpy.ndarray):
                arg = numpy.ascontiguousarray(arg)
                values.append(allocate(arg.nbytes))
                copy_to(values[-1], arg)
            else:
                values.append(
                    (ctypes.c_int if isinstance(arg, int) else ctypes.c_double)(arg)
                )
        values.append(allocate(out.nbytes))
        addresses = (ctypes.c_void_p * len(values))(
            *[ctypes.addressof(value) for value in values]
        )
        try:
            _call(
                "cuLaunchKernel",
                function,
                blocks,
                1,
                1,
                threads,
                1,
                1,
                0,
                None,
                addresses,
                None,
            )
            # The first use of new memory takes long: do that while the kernel runs,
            # and with several threads
            with ThreadPoolExecutor(_HOST_THREADS) as pool:
                parts = numpy.array_split(out.reshape(-1), _HOST_THREADS)
                list(pool.map(lambda part: part.fill(0.0), parts))
            _wait()
        except KeyboardInterrupt:
            if interruptible:
                ctypes.c_int.from_address(flag.value).value = 1
            _load().cuCtxSynchronize()
            raise
        _call("cuMemcpyDtoH_v2", _pointer(out), values[-1], ctypes.c_size_t(out.nbytes))
    finally:
        if flag:
            _load().cuMemFreeHost(flag)
        for buffer in buffers:
            _load().cuMemFree_v2(buffer)
        if module:
            _load().cuModuleUnload(module)
        _load().cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
    return out

"""Compile code for NVIDIA GPUs at run time with NVRTC (a small ctypes interface)."""

import ctypes
import ctypes.util
import functools
import importlib.util
import pathlib


@functools.cache
def _load():
    """Load the NVRTC library: from the nvidia-cuda-nvrtc-cu* package or the system."""
    names = []
    try:
        spec = importlib.util.find_spec("nvidia.cuda_nvrtc")
    except ModuleNotFoundError:
        spec = None
    for folder in spec.submodule_search_locations if spec else ():
        names += sorted(
            str(path)
            for pattern in ("lib*/libnvrtc.so.*", "bin/nvrtc64_*_0.dll")
            for path in pathlib.Path(folder).glob(pattern)
        )
    names.append(ctypes.util.find_library("nvrtc"))
    for name in filter(None, names):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise ImportError(
        "Orbit integration on a GPU requires NVIDIA's runtime compiler NVRTC; "
        "install it with, e.g., 'pip install nvidia-cuda-nvrtc-cu12'"
    )


def _get(lib, what, program):
    """Get the log or the compiled code of a program."""
    size = ctypes.c_size_t()
    getattr(lib, f"nvrtcGet{what}Size")(program, ctypes.byref(size))
    out = ctypes.create_string_buffer(size.value)
    getattr(lib, f"nvrtcGet{what}")(program, out)
    return out.raw


@functools.lru_cache(maxsize=32)
def _compile(source, headers, options):
    lib = _load()
    program = ctypes.c_void_p()
    strings = lambda items: (ctypes.c_char_p * len(items))(*[s.encode() for s in items])
    lib.nvrtcCreateProgram(
        ctypes.byref(program),
        source.encode(),
        b"galpy.cu",
        len(headers),
        strings([code for _, code in headers]),
        strings([name for name, _ in headers]),
    )
    try:
        if lib.nvrtcCompileProgram(program, len(options), strings(options)):
            log = _get(lib, "ProgramLog", program).rstrip(b"\0").decode()
            raise RuntimeError(f"Compiling for the GPU failed:\n{log}")
        return _get(lib, "CUBIN", program)
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(program))


def compile(source, headers, arch):
    """
    Compile CUDA C++ code.

    Parameters
    ----------
    source : str
        The code. Functions without an execution space are functions for the GPU.
    headers : dict
        The headers that the code includes, {name: code}.
    arch : str
        The architecture to compile for (e.g., 'sm_90').

    Returns
    -------
    bytes
        The compiled code. Compiled programs are kept, so compiling the same code again is free.

    Notes
    -----
    - 2026-12-31 - Written - Bovy (UofT)
    """
    # On an H100, with fewer registers, more threads fit at the same time (see
    # _BLOCKS_PER_PROCESSOR in integrate.py), which makes dop853 faster
    return _compile(
        source,
        tuple(sorted(headers.items())),
        (f"-arch={arch}", "-default-device", "-fmad=true", "-maxrregcount=80"),
    )

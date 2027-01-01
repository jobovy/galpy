# Tests of orbit integration on GPUs. CI's machines have no GPU: there, the
# compiler for the GPU is run, but the same source is then compiled for the CPU
# and run through a stand-in for the CUDA driver
import ctypes
import ctypes.util
import importlib.util
import shutil
import subprocess
import types

import numpy
import pytest

from galpy import potential
from galpy.orbit.cuda import driver, forces, nvrtc, source

try:
    nvrtc._load()
except ImportError:
    pytest.skip("NVRTC is not installed", allow_module_level=True)

# What the CUDA language adds to C++, for the CPU
_CPU_PRELUDE = """
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#define __device__
#define __constant__
#define __global__
#define __noinline__
extern "C" { struct { int x; } blockIdx, blockDim, threadIdx; }
"""
_SYSTEM_HEADERS = ("math.h", "stdbool.h", "stdio.h", "stdlib.h", "string.h")
_KERNEL_ARGTYPES = {"forces": (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)}


class CPUDriver:
    """The functions of the CUDA driver that galpy uses, running on the CPU"""

    def __init__(self):
        self.memory = {}

    def __getattr__(self, name):  # anything without an effect here
        if not name.startswith("cu"):
            raise AttributeError(name)
        return lambda *args: 0

    def cuDeviceGetAttribute(self, value, attribute, device):
        value._obj.value = {75: 9, 76: 0}[attribute]
        return 0

    def cuMemAlloc_v2(self, address, nbytes):
        buffer = ctypes.create_string_buffer(nbytes.value)
        address._obj.value = ctypes.addressof(buffer)
        self.memory[address._obj.value] = buffer
        return 0

    def cuMemFree_v2(self, address):
        del self.memory[address.value]
        return 0

    def cuMemcpyHtoD_v2(self, address, array, nbytes):
        ctypes.memmove(address.value, array, nbytes.value)
        return 0

    def cuMemcpyDtoH_v2(self, array, address, nbytes):
        ctypes.memmove(array, address.value, nbytes.value)
        return 0

    def cuModuleLoadData(self, module, code):
        self.lib = ctypes.CDLL(code.decode())
        module._obj.value = 1
        return 0

    def cuModuleGetFunction(self, function, module, name):
        self.kernel = name.decode()
        return 0

    def cuModuleGetGlobal_v2(self, address, size, module, name):
        address._obj.value = ctypes.addressof(
            ctypes.c_char.in_dll(self.lib, name.decode())
        )
        return 0

    def cuLaunchKernel(self, function, blocks, _y, _z, threads, *args):
        argtypes = _KERNEL_ARGTYPES[self.kernel]
        values = [kind.from_address(p) for kind, p in zip(argtypes, args[4])]
        index = {
            name: ctypes.c_int.in_dll(self.lib, name)
            for name in ("blockIdx", "blockDim", "threadIdx")
        }
        index["blockDim"].value = threads
        for index["blockIdx"].value in range(blocks):
            for index["threadIdx"].value in range(threads):
                getattr(self.lib, self.kernel)(*values)
        return 0


@pytest.fixture(params=["cpu", "gpu"])
def device(request, monkeypatch, tmp_path):
    if request.param == "gpu":
        try:
            driver._context()
        except RuntimeError:
            pytest.skip("No GPU")
        yield request.param
        return
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("No C++ compiler")
    compile_gpu = nvrtc.compile

    def compile_both(code, headers, arch):
        assert compile_gpu(code, headers, arch)[:4] == b"\x7fELF"
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        for name, header in headers.items():
            if name not in _SYSTEM_HEADERS:
                path = folder / "include" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(header)
        (folder / "code.cpp").write_text(_CPU_PRELUDE + code)
        command = [compiler, "-O1", "-w", "-shared", "-fPIC", "-ffp-contract=off"]
        command += [f"-I{folder / 'include'}", "-o", str(folder / "code.so")]
        subprocess.run([*command, str(folder / "code.cpp")], check=True)
        return str(folder / "code.so").encode()

    cpu_driver = CPUDriver()
    driver._context.cache_clear()
    monkeypatch.setattr(driver, "_load", lambda: cpu_driver)
    monkeypatch.setattr(nvrtc, "compile", compile_both)
    yield request.param
    assert not cpu_driver.memory, "Memory of the GPU was not freed"
    driver._context.cache_clear()


def _supported_potentials():
    p = potential
    return [
        p.BurkertPotential(a=1.3),
        p.DehnenBarPotential(omegab=1.3, rb=0.8, Af=0.05, tform=-1.0, tsteady=2.0),
        p.DehnenCoreSphericalPotential(a=1.3),
        p.DehnenSphericalPotential(alpha=1.2, a=1.3),
        p.FlattenedPowerPotential(alpha=0.4, q=0.8, core=0.1),
        p.HernquistPotential(a=1.3),
        p.HomogeneousSpherePotential(R=1.1),
        p.IsochronePotential(b=0.7),
        p.JaffePotential(a=1.3),
        p.KeplerPotential(),
        p.KuzminDiskPotential(a=0.7),
        p.KuzminKutuzovStaeckelPotential(ac=3.0, Delta=0.7),
        p.LogarithmicHaloPotential(q=0.8, core=0.1, b=0.9),
        p.MN3ExponentialDiskPotential(hr=0.4, hz=0.05),
        p.MiyamotoNagaiPotential(a=0.5, b=0.1),
        p.NFWPotential(a=1.3),
        p.PlummerPotential(b=0.7),
        p.PowerSphericalPotential(alpha=2.2),
        p.PowerSphericalPotentialwCutoff(alpha=1.8, rc=0.3),
        p.PowerSphericalPotentialwCutoff(alpha=-6.0, rc=0.3),
        p.PseudoIsothermalPotential(a=0.7),
        p.SoftenedNeedleBarPotential(a=1.3, b=0.2, c=0.3, omegab=1.3, pa=0.4),
    ]


# Test that the forces are those of the CPU for all potentials that work on the GPU
def test_forces(device):
    rng = numpy.random.default_rng(1)
    R, z = rng.uniform(0.05, 4.0, 200), rng.uniform(-2.0, 2.0, 200)
    phi, t = rng.uniform(0.0, 6.28, 200), rng.uniform(-10.0, 30.0, 200)
    single = _supported_potentials()
    # all in one program, then a few of the combinations that one uses
    combined = potential.MWPotential2014 + single[1]
    for pot in (*single, sum(single[1:], start=single[0]), combined):
        expected = numpy.array(
            [
                [func(pot, *point, use_physical=False) for point in zip(R, z, phi, t)]
                for func in (
                    lambda p, R, z, phi, t, **kw: potential.evaluateRforces(
                        p, R, z, phi=phi, t=t, **kw
                    ),
                    lambda p, R, z, phi, t, **kw: potential.evaluatezforces(
                        p, R, z, phi=phi, t=t, **kw
                    ),
                    lambda p, R, z, phi, t, **kw: potential.evaluatephitorques(
                        p, R, z, phi=phi, t=t, **kw
                    ),
                )
            ]
        )
        numpy.testing.assert_allclose(
            forces.evaluate_forces(pot, R, z, phi, t),
            expected,
            rtol=1e-10,
            atol=1e-13 * numpy.amax(numpy.fabs(expected)),
            err_msg=type(pot).__name__,
        )


# Test the shapes of the output and that only the parameters change between calls
def test_forces_shapes(device):
    R = numpy.linspace(0.5, 1.5, 6).reshape((2, 3))
    out = forces.evaluate_forces(potential.NFWPotential(a=2.0), R, 0.1)
    assert out.shape == (3, 2, 3)
    assert forces.evaluate_forces(potential.NFWPotential(a=2.0), 1.0, 0.1).shape == (3,)
    code, args = source.potential_source(potential.NFWPotential(a=2.0))
    code2, args2 = source.potential_source(potential.NFWPotential(a=3.0))
    assert code == code2 and not numpy.array_equal(args, args2)


# Test that potentials that don't work on the GPU (yet) say so
def test_forces_unsupported():
    for pot, name in (
        (potential.DoubleExponentialDiskPotential(), "DoubleExponentialDisk"),
        (potential.TriaxialNFWPotential(b=0.8), "EllipsoidalPotential"),
        (potential.MultipoleExpansionPotential(), "MultipoleExpansionPotential"),
        (potential.TwoPowerSphericalPotential(alpha=1.3), "TwoPowerSpherical"),
        (
            potential.DehnenSmoothWrapperPotential(pot=potential.NFWPotential()),
            "DehnenSmoothWrapper",
        ),
    ):
        with pytest.raises(NotImplementedError, match=name):
            source.potential_source(potential.NFWPotential() + pot)


# Test that errors of the compiler are shown and that compiled code is kept
def test_compile():
    with pytest.raises(RuntimeError, match="undefined_name"):
        nvrtc.compile("double f(){ return undefined_name; }", {}, "sm_90")
    code = "double f(){ return 1.; }"
    assert nvrtc.compile(code, {}, "sm_90") is nvrtc.compile(code, {}, "sm_90")


# Test the messages when the compiler or the driver isn't there or fails
def test_missing_libraries(monkeypatch):
    def not_found(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(importlib.util, "find_spec", not_found)
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: "not-a-library.so")
    with pytest.raises(ImportError, match="nvidia-cuda-nvrtc-cu12"):
        nvrtc._load.__wrapped__()

    def cannot_load(name):
        raise OSError(name)

    monkeypatch.setattr(driver, "ctypes", types.SimpleNamespace(CDLL=cannot_load))
    with pytest.raises(RuntimeError, match="No NVIDIA driver"):
        driver._load.__wrapped__()
    failing = types.SimpleNamespace(cuInit=lambda flags: 100)
    monkeypatch.setattr(driver, "_load", lambda: failing)
    with pytest.raises(RuntimeError, match="cuInit failed with CUDA error 100"):
        driver._call("cuInit", 0)

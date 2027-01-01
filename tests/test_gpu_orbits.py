# Tests of orbit integration on GPUs. CI's machines have no GPU: there, the
# compiler for the GPU is run, but the same source is then compiled for the CPU
# and run through a stand-in for the CUDA driver
import ctypes
import ctypes.util
import importlib.util
import re
import shutil
import subprocess
import time
import types

import numpy
import pytest

from galpy import potential
from galpy.orbit import Orbit
from galpy.orbit.cuda import driver, forces, integrate, nvrtc, source
from galpy.orbit.integrateFullOrbit import integrateFullOrbit_c
from galpy.potential.interpRZPotential import eval_force_c
from galpy.util import galpyWarning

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
#define __forceinline__ inline
static int atomicAdd(int * value,int n) { *value+= n; return *value-n; }
extern "C" { struct { int x; } blockIdx, blockDim, threadIdx; }
#include "pow.h"
"""
_SYSTEM_HEADERS = ("math.h", "stdbool.h", "stdio.h", "stdlib.h", "string.h")
_INT, _DOUBLE, _POINTER = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
_KERNEL_ARGTYPES = {
    "forces": (_INT, _POINTER, _POINTER),
    "dop853": (_INT, _POINTER, _INT, _POINTER, *[_DOUBLE] * 2, _POINTER, _POINTER),
    "fixed_step": (_INT, _POINTER, _INT, _POINTER, *[_DOUBLE] * 3, _POINTER, _POINTER),
}


class CPUDriver:
    """The functions of the CUDA driver that galpy uses, running on the CPU"""

    def __init__(self):
        self.memory = {}
        self.interrupted = 0  # what a kernel finds

    def __getattr__(self, name):  # anything without an effect here
        if not name.startswith("cu"):
            raise AttributeError(name)
        return lambda *args: 0

    def cuDeviceGetAttribute(self, value, attribute, device):
        value._obj.value = {75: 9, 76: 0, 16: 2}[attribute]
        return 0

    def cuMemGetInfo_v2(self, free, total):
        free._obj.value = total._obj.value = 10**9
        return 0

    def cuMemAlloc_v2(self, address, nbytes):
        buffer = ctypes.create_string_buffer(nbytes.value)
        address._obj.value = ctypes.addressof(buffer)
        self.memory[address._obj.value] = buffer
        return 0

    def cuMemFree_v2(self, address):
        del self.memory[address.value]
        return 0

    def cuMemHostAlloc(self, address, nbytes, flags):
        return self.cuMemAlloc_v2(address, nbytes)

    def cuMemHostGetDevicePointer_v2(self, device_address, address, flags):
        device_address._obj.value = address.value
        self.flag = ctypes.c_int.from_address(address.value)
        return 0

    def cuMemFreeHost(self, address):
        return self.cuMemFree_v2(address)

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
        if self.interrupted:
            self.flag.value = 1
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
        p.DoubleExponentialDiskPotential(hr=0.4, hz=0.05),
        p.EinastoPotential(h=1.3, n=3.0),
        p.ExpTruncNFWPotential(a=1.3, rc=2.0),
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
        p.PerfectEllipsoidPotential(a=1.3, b=0.8, c=0.7),
        p.PlummerPotential(b=0.7),
        p.PowerSphericalPotential(alpha=2.2),
        p.PowerSphericalPotentialwCutoff(alpha=1.8, rc=0.3),
        p.PowerSphericalPotentialwCutoff(alpha=-6.0, rc=0.3),
        p.PowerTriaxialPotential(alpha=1.4, b=0.8, c=0.7, pa=0.3),
        p.PseudoIsothermalPotential(a=0.7),
        *_scf_potentials(),
        p.SoftenedNeedleBarPotential(a=1.3, b=0.2, c=0.3, omegab=1.3, pa=0.4),
        p.SpiralArmsPotential(omega=1.3, Cs=[1.0, 0.3]),
        p.TriaxialGaussianPotential(sigma=1.3, b=0.8, c=0.7),
        p.TriaxialHernquistPotential(a=1.3, b=0.8, c=0.7),
        p.TriaxialJaffePotential(a=1.3, b=0.8, c=0.7),
        p.TriaxialNFWPotential(a=1.3, b=0.8, c=0.7, zvec=[0.1, 0.2, 1.0], pa=0.3),
        p.TwoPowerTriaxialPotential(alpha=0.7, beta=3.5, a=1.3, b=0.8, c=0.7),
        p.TwoPowerSphericalPotential(alpha=1.3, beta=3.6, a=1.3),
        p.TwoPowerSphericalPotential(alpha=0.5, beta=2.01, a=1.3),
        p.TwoPowerSphericalPotential(alpha=0.5, beta=1.0, a=0.3),
        p.TruncatedNFWPotential(a=1.3, rc=3.0),
        p.TruncatedTwoPowerSphericalPotential(beta=3.5, a=1.3, rc=3.0),
        p.TruncatedTwoPowerSphericalPotential(beta=3.5, rc=3.0, interpolate=True),
        p.TruncatedHernquistPotential(
            a=1.3, rc=[3.0, 2.5, 2.0, 1.5], tgrid=[-20.0, 0.0, 10.0, 20.0]
        ),
        *_wrapper_potentials(),
    ]


def _scf_potentials():
    p = potential
    rng = numpy.random.default_rng(3)
    n, l, m = numpy.indices((4, 5, 5))
    coefficients = rng.normal(size=(2, 4, 5, 5)) * (m <= l) * 0.1 ** (n + l)
    axi = p.SCFPotential(Acos=coefficients[0][:, :, :1], a=1.3)
    bar = p.SCFPotential(Acos=coefficients[0], Asin=coefficients[1], a=1.3)
    return [
        axi,
        bar,
        p.SCFPotential(
            Acos=coefficients[0] * numpy.array([1.0, 1.1, 0.8])[:, None, None, None],
            Asin=coefficients[1] * numpy.array([1.0, 0.9, 1.2])[:, None, None, None],
            a=1.3,
            tgrid=[-10.0, 0.0, 30.0],
        ),
        p.SolidBodyRotationWrapperPotential(pot=bar + axi, omega=1.3),
    ]


def _wrapper_potentials():
    p = potential
    bar = p.SoftenedNeedleBarPotential(a=1.3, b=0.2, c=0.3, omegab=0.0)
    disk = p.MiyamotoNagaiPotential(a=0.5, b=0.1)
    return [
        p.CorotatingRotationWrapperPotential(pot=bar, vpo=1.1, beta=-0.2, to=3.0),
        p.CylindricallySeparablePotentialWrapper(pot=disk, Rp=1.1),
        p.DehnenSmoothWrapperPotential(pot=bar, tform=-5.0, tsteady=20.0),
        p.GaussianAmplitudeWrapperPotential(pot=bar + disk, to=3.0, sigma=8.0),
        p.KuzminLikeWrapperPotential(pot=p.LogarithmicHaloPotential(), a=0.4, b=0.1),
        p.SolidBodyRotationWrapperPotential(pot=bar + disk, omega=1.3, pa=0.4),
        # a wrapper in a wrapper, next to a potential that isn't a wrapper
        p.DehnenSmoothWrapperPotential(
            pot=p.SolidBodyRotationWrapperPotential(pot=bar + disk, omega=1.3) + disk,
            tform=-5.0,
            tsteady=20.0,
            decay=True,
        ),
    ]


def _interpolating_potentials(tmax=30.0):
    p = potential
    disk = p.MiyamotoNagaiPotential(a=0.5, b=0.1)
    satellite = Orbit([1.5, 0.1, 1.0, 0.3, 0.1, 0.5])
    satellite.integrate(
        numpy.linspace(0.0, tmax, 301), p.MWPotential2014, method="dop853_c"
    )
    interpolated = p.interpSphericalPotential(
        rforce=p.NFWPotential(a=1.3), rgrid=numpy.geomspace(0.01, 20.0, 201)
    )
    rotated = p.RotateAndTiltWrapperPotential
    return [
        interpolated,
        p.MovingObjectPotential(satellite, pot=p.PlummerPotential(b=0.1)),
        rotated(pot=disk, zvec=[0.3, 0.1, 1.0], galaxy_pa=0.3, offset=[0.1, 0.0, 0.2]),
        rotated(pot=disk + interpolated, center=satellite),
        # the potential of the interpolation is integrated in this one's forces
        p.OblateStaeckelWrapperPotential(pot=interpolated + disk, delta=0.4, u0=1.1),
    ]


# Test that the forces are those of the CPU for all potentials that work on the GPU
@pytest.mark.parametrize("part", [0, 1, 2, 3, "sums"])
def test_forces(device, part):
    rng = numpy.random.default_rng(1)
    R, z = rng.uniform(0.05, 4.0, 200), rng.uniform(-2.0, 2.0, 200)
    phi, t = rng.uniform(0.0, 6.28, 200), rng.uniform(-10.0, 30.0, 200)
    pots = _supported_potentials()
    if part == "sums":
        # all in one program, and a combination that one uses
        pots = [sum(pots[1:], start=pots[0]), potential.MWPotential2014 + pots[1]]
    else:
        pots = pots[part::4]
    for pot in pots:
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


# Test the forces of potentials that interpolate against those in C and, less
# precisely because it uses other splines, in Python
def test_forces_tables(device):
    rng = numpy.random.default_rng(3)
    R, z = rng.uniform(0.15, 4.0, 200), rng.uniform(-2.0, 2.0, 200)
    phi, t = rng.uniform(0.0, 6.28, 200), rng.uniform(0.0, 30.0, 200)
    for pot in _interpolating_potentials():
        for zforce in (False, True):
            expected, err = eval_force_c(pot, R, z, zforce=zforce)
            assert err == 0
            numpy.testing.assert_allclose(
                forces.evaluate_forces(pot, R, z)[int(zforce)],
                expected,
                rtol=1e-10,
                atol=1e-12,
                err_msg=type(pot).__name__,
            )
        numpy.testing.assert_allclose(
            forces.evaluate_forces(pot, R, z, phi, t)[0],
            [
                potential.evaluateRforces(pot, *point[:2], phi=point[2], t=point[3])
                for point in zip(R, z, phi, t)
            ],
            atol=3e-4,
            err_msg=type(pot).__name__,
        )


# Test the shapes of the output and that only the parameters change between calls
def test_forces_shapes(device):
    R = numpy.linspace(0.5, 1.5, 6).reshape((2, 3))
    out = forces.evaluate_forces(potential.NFWPotential(a=2.0), R, 0.1)
    assert out.shape == (3, 2, 3)
    assert forces.evaluate_forces(potential.NFWPotential(a=2.0), 1.0, 0.1).shape == (3,)
    code, args, _ = source.potential_source(potential.NFWPotential(a=2.0))
    code2, args2, _ = source.potential_source(potential.NFWPotential(a=3.0))
    assert code == code2 and not numpy.array_equal(args, args2)


# Test a force that depends on the velocity, with constants and with functions of time
def test_noninertial_frame(device):
    frame = potential.NonInertialFrameForce
    rng = numpy.random.default_rng(1)
    R, z, phi, t = rng.uniform(0.3, 1.0, (4, 50))
    v = rng.normal(size=(3, 50))
    force = frame(
        Omega=numpy.array([0.1, 0.2, 1.0]), Omegadot=numpy.array([0.01, 0.02, -0.03])
    )
    expected = [
        [func(*p[:2], phi=p[2], t=p[3], v=p[4:]) for p in zip(R, z, phi, t, *v)]
        for func in (force.Rforce, force.zforce, force.phitorque)
    ]
    numpy.testing.assert_allclose(
        forces.evaluate_forces(force, R, z, phi, t, v), expected, rtol=1e-11
    )
    times = numpy.linspace(0.0, 5.0, 6)
    for force in (
        frame(Omega=1.1),
        frame(
            a0=[lambda t: 0.05 * numpy.sin(t), lambda t: 0.03 * t, lambda t: 0.02],
            Omega=lambda t: 1.0 + 0.1 * numpy.sin(t),
            Omegadot=lambda t: 0.1 * numpy.cos(t),
            x0=[lambda t: 0.1 * t, lambda t: 0.0, lambda t: 0.2],
            v0=[lambda t: 0.1, lambda t: 0.0, lambda t: 0.0],
        ),
    ):
        pot = potential.MWPotential2014 + force
        orbits = [Orbit(_initial_conditions(3)) for _ in range(2)]
        for orbit, method in zip(orbits, ("dop853_cuda", "dop853_c")):
            orbit.integrate(times, pot, method=method)
        numpy.testing.assert_allclose(
            orbits[0].getOrbit(), orbits[1].getOrbit(), rtol=1e-8, atol=1e-9
        )


# Test dynamical friction, with densities that need more than the forces do
def test_dynamical_friction(device):
    times = numpy.linspace(0.0, 10.0, 6)
    mwp = potential.MWPotential2014
    halo = potential.TriaxialNFWPotential(a=2.0, b=0.9, c=0.8, normalize=1.0)
    for pot, kwargs in (
        (mwp, {"rhm": 0.1, "dens": mwp}),
        (mwp, {"const_lnLambda": 3.0, "dens": potential.SCFPotential(normalize=1.0)}),
        (halo, {"dens": halo, "sigmar": lambda r: 0.7}),
        (mwp, {"dens": potential.ExpTruncNFWPotential(normalize=1.0)}),
    ):
        friction = potential.ChandrasekharDynamicalFrictionForce(GMs=0.005, **kwargs)
        vxvv = _initial_conditions(3) + numpy.array([1.5, 0.0, 0.0, 0.0, 0.0, 0.0])
        orbits = [Orbit(vxvv) for _ in range(3)]
        for orbit, method in zip(orbits, ("dop853_cuda", "dop853_c")):
            orbit.integrate(times, pot + friction, method=method)
        orbits[2].integrate(times, pot, method="dop853_c")
        out, expected, without = (orbit.getOrbit() for orbit in orbits)
        numpy.testing.assert_allclose(out, expected, rtol=1e-9, atol=1e-10)
        assert numpy.amax(numpy.fabs(expected - without)) > 1e-3


# Test that CTRL-C stops an integration that would take very long, both while the
# kernel runs and when it was just launched
@pytest.mark.parametrize("when", ["cuLaunchKernel", "cuStreamQuery"])
def test_interrupt(device, monkeypatch, when):
    cuda = driver._load()
    if device == "cpu":
        cuda.interrupted = 1
    call = getattr(cuda, when)

    def interrupt(*args):
        call(*args)
        if when == "cuStreamQuery":  # let the kernel run for a bit
            time.sleep(1.0)
        raise KeyboardInterrupt

    monkeypatch.setattr(cuda, when, interrupt, raising=False)
    yo = _initial_conditions(3)
    with pytest.raises(KeyboardInterrupt):
        integrate.integrateFullOrbit_cuda(
            potential.MWPotential2014, yo, numpy.array([0.0, 1e9])
        )


# Test that an error while running on the GPU is reported
def test_run_error(device, monkeypatch):
    if device == "gpu":
        pytest.skip("Would make the GPU unusable for the other tests")
    status = iter([600, 700])
    monkeypatch.setattr(
        driver._load(), "cuStreamQuery", lambda stream: next(status), raising=False
    )
    with pytest.raises(RuntimeError, match="700"):
        forces.evaluate_forces(potential.NFWPotential(), 1.0, 0.1)


# Test that potentials that don't work on the GPU (yet) say so
def test_forces_unsupported():
    for pot, name in (
        (
            potential.OblateStaeckelWrapperPotential(
                pot=potential.TwoPowerTriaxialPotential(c=0.8), delta=0.4, u0=1.1
            ),
            "EllipsoidalPotential",
        ),
        (potential.MultipoleExpansionPotential(), "MultipoleExpansionPotential"),
        (
            potential.NonInertialFrameForce(Omega=lambda t: 1.0, cinterp=False),
            "NonInertialFrameForce",
        ),
        (
            potential.FDMDynamicalFrictionForce(dens=potential.NFWPotential()),
            "FDMDynamicalFrictionForce",
        ),
        (
            potential.DehnenSmoothWrapperPotential(
                pot=potential.MultipoleExpansionPotential()
            ),
            "MultipoleExpansionPotential",
        ),
    ):
        with pytest.raises(NotImplementedError, match=name):
            source.potential_source(potential.NFWPotential() + pot)


def _initial_conditions(n):
    rng = numpy.random.default_rng(2)
    return numpy.column_stack(
        [
            rng.uniform(0.5, 1.5, n),
            rng.normal(0.0, 0.15, n),
            rng.normal(1.0, 0.1, n),
            rng.normal(0.0, 0.05, n),
            rng.normal(0.0, 0.1, n),
            rng.uniform(0.0, 6.28, n),
        ]
    )


# Test that orbits are those of the C integrator
def test_dop853(device):
    bar = potential.DehnenBarPotential(tform=-1.0, tsteady=2.0)
    yo = _initial_conditions(150)
    nfw = potential.NFWPotential(a=2.0)
    needle = potential.SoftenedNeedleBarPotential(
        amp=0.1, a=0.5, b=0.1, c=0.1, omegab=0.0
    )
    wrapped_bar = potential.DehnenSmoothWrapperPotential(
        pot=potential.SolidBodyRotationWrapperPotential(pot=needle, omega=1.3),
        tform=1.0,
        tsteady=3.0,
    )
    for pot, t in (
        (potential.MWPotential2014, numpy.linspace(0.0, 10.0, 101)),
        (potential.MWPotential2014, numpy.linspace(0.0, -10.0, 11)),
        (potential.MWPotential2014 + bar, numpy.array([0.0, 0.01, 0.5, 3.0, 5.0])),
        (potential.LogarithmicHaloPotential(q=0.8, core=0.1), numpy.array([0.0, 5.0])),
        (potential.MWPotential2014 + wrapped_bar, numpy.linspace(0.0, 8.0, 5)),
        *(
            (nfw + pot, numpy.linspace(0.0, 8.0, 5))
            for pot in _interpolating_potentials(8.0)
        ),
        (
            # C tabulates these functions of time over the range of the times
            potential.RotateAndTiltWrapperPotential(
                pot=potential.MWPotential2014,
                center=lambda t: numpy.array([0.01 * t, 0.1 * numpy.sin(t), 0.0]),
                zvec=lambda t: numpy.array([0.1 * numpy.sin(t), 0.0, 1.0]),
            ),
            numpy.linspace(0.0, 8.0, 5),
        ),
    ):
        orbits, err = integrate.integrateFullOrbit_cuda(
            pot, yo, t, rtol=1e-12, atol=1e-12
        )
        expected, _ = integrateFullOrbit_c(
            pot, yo.copy(), t, "dop853_c", rtol=1e-12, atol=1e-12, progressbar=False
        )
        assert orbits.shape == (len(yo), len(t), 6)
        assert numpy.all(err == 0)
        difference = orbits - expected
        # phi = pi and -pi are the same
        difference[..., 5] = numpy.sin(difference[..., 5] / 2.0)
        assert numpy.amax(numpy.fabs(difference)) < 1e-8, (
            f"Orbits on the GPU differ by {numpy.amax(numpy.fabs(difference))}"
        )


# Test the powers that are written out for the GPU against Python's
def test_powers(tmp_path):
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("No C++ compiler")
    header = source.headers()["pow.h"]
    powers = [float(y) for y in re.findall(r"y == (-?[\d.]+)", header)]
    assert len(powers) > 10
    (tmp_path / "pow.h").write_text(header)
    (tmp_path / "code.cpp").write_text(
        _CPU_PRELUDE + 'extern "C" double power(double x,double y){return pow(x,y);}'
    )
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-o", "code.so", "code.cpp", "-I."],
        cwd=tmp_path,
        check=True,
    )
    power = ctypes.CDLL(str(tmp_path / "code.so")).power
    power.restype, power.argtypes = _DOUBLE, (_DOUBLE, _DOUBLE)
    for y in [*powers, 0.3, -7.0]:
        for x in [1e-3, 0.7, 1.0, 123.4]:
            assert abs(power(x, y) / x**y - 1.0) < 1e-15 * 4, f"{x}**{y}"


# Test that integrating in parts, because of the memory, gives the same
def test_dop853_parts(device, monkeypatch):
    yo, t = _initial_conditions(7), numpy.linspace(0.0, 3.0, 4)
    pot = potential.MWPotential2014
    expected, _ = integrate.integrateFullOrbit_cuda(pot, yo, t)
    monkeypatch.setattr(driver, "free_memory", lambda: 3 * 8 * 6 * 5 / 0.8 + 1)
    parts = []
    run = driver.run
    monkeypatch.setattr(
        driver,
        "run",
        lambda *args, **kwargs: parts.append(args[2][0]) or run(*args, **kwargs),
    )
    orbits, _ = integrate.integrateFullOrbit_cuda(pot, yo, t)
    assert parts == [3, 3, 1]
    assert numpy.array_equal(orbits, expected)


# Test that an orbit that cannot be integrated ends as NaN, without affecting others
def test_dop853_failed(device):
    yo, t = _initial_conditions(5), numpy.linspace(0.0, 3.0, 4)
    expected, err = integrate.integrateFullOrbit_cuda(potential.MWPotential2014, yo, t)
    assert numpy.all(err == 0)
    yo[2, 1] = numpy.nan
    orbits, err = integrate.integrateFullOrbit_cuda(potential.MWPotential2014, yo, t)
    assert numpy.array_equal(err, [0, 0, 1, 0, 0])
    assert numpy.all(numpy.isnan(orbits[2, 1:, 0]))
    good = err == 0
    assert numpy.array_equal(orbits[good], expected[good])


# Test the method of Orbit.integrate: shapes, continuing, and orbits without phi
def test_orbit_integrate(device):
    vxvv = _initial_conditions(6)
    times = numpy.linspace(0.0, 4.0, 9)
    pot = potential.MWPotential2014
    tol = {"rtol": 1e-12, "atol": 1e-12}
    for ic in (vxvv.reshape((2, 3, 6)), vxvv[:, :5], vxvv[0]):
        orbits, expected = Orbit(ic), Orbit(ic)
        orbits.integrate(times[:5], pot, method="dop853_cuda", **tol)
        orbits.integrate(times[4:], pot, method="dop853_cuda", **tol)
        expected.integrate(times, pot, method="dop853_c", progressbar=False, **tol)
        assert orbits.getOrbit().shape == ic.shape[:-1] + (9, ic.shape[-1])
        assert numpy.array_equal(orbits.time(), times)
        for quantity in ("R", "vR", "vT", "z", "vz"):
            numpy.testing.assert_allclose(
                getattr(orbits, quantity)(times),
                getattr(expected, quantity)(times),
                rtol=0.0,
                atol=1e-8,
            )
        numpy.testing.assert_allclose(orbits.E(times), expected.E(times), rtol=1e-9)


# Test the integrators with a fixed step: steps set by the tolerances and by the user
# (few and many per output), backward in time, and forces with GALPY_VELOCITY
@pytest.mark.parametrize("method", ["leapfrog", "symplec4", "symplec6", "rk4", "rk6"])
def test_fixed_step(device, method):
    vxvv = _initial_conditions(5)
    pot = potential.MWPotential2014
    accelerated = pot + potential.NonInertialFrameForce(
        a0=[lambda t: 0.05 * numpy.sin(t), lambda t: 0.03 * t, lambda t: 0.02]
    )
    times = numpy.linspace(0.0, 2.0, 11)
    for this_pot, this_times, kwargs in (
        (pot, times, {"rtol": 1e-7, "atol": 1e-7}),
        (pot, -times, {"rtol": 1e-7, "atol": 1e-7}),
        (pot, times, {"dt": 0.1}),
        (pot, times, {"dt": 0.01}),
        (accelerated, times, {"dt": 0.01}),
    ):
        orbits = [Orbit(vxvv) for _ in range(2)]
        for orbit, where in zip(orbits, ("cuda", "c")):
            orbit.integrate(this_times, this_pot, method=f"{method}_{where}", **kwargs)
        numpy.testing.assert_allclose(
            orbits[0].getOrbit(), orbits[1].getOrbit(), rtol=1e-11, atol=1e-11
        )


# Test that symplectic integrators aren't used for forces without a potential
def test_symplectic_dissipative(device):
    times = numpy.linspace(0.0, 1.0, 3)
    pot = potential.MWPotential2014 + potential.NonInertialFrameForce(Omega=1.0)
    orbits = [Orbit(_initial_conditions(2)) for _ in range(2)]
    with pytest.warns(galpyWarning, match="dop853_cuda instead"):
        orbits[0].integrate(times, pot, method="leapfrog_cuda")
    orbits[1].integrate(times, pot, method="dop853_cuda")
    assert numpy.array_equal(orbits[0].getOrbit(), orbits[1].getOrbit())


# Test that what doesn't work on the GPU raises an error, without changing the orbit
def test_orbit_integrate_errors(device):
    times = numpy.linspace(0.0, 1.0, 3)
    pot = potential.LogarithmicHaloPotential(q=0.8)
    orbits = Orbit(_initial_conditions(2))
    orbits.integrate(times, pot, method="dop853_cuda")
    before = orbits.getOrbit().copy()

    class PythonPotential(potential.Potential):
        def _Rforce(self, R, z, phi=0.0, t=0.0):
            return -1.0 / R

    for error, match, bad_times, bad_pot in (
        (ValueError, "same time array", numpy.tile(times, (2, 1)), pot),
        (NotImplementedError, "implemented in C", times, PythonPotential()),
        (
            NotImplementedError,
            "MultipoleExpansionPotential",
            times + 1.0,
            pot + potential.MultipoleExpansionPotential(),
        ),
    ):
        with pytest.raises(error, match=match):
            orbits.integrate(bad_times, bad_pot, method="dop853_cuda")
        assert numpy.array_equal(orbits.getOrbit(), before)
        assert numpy.array_equal(orbits.time(), times)
    with pytest.raises(ValueError, match="three-dimensional"):
        Orbit([1.0, 0.1, 1.1, 0.0]).integrate(times, pot, method="dop853_cuda")
    with pytest.raises(ValueError, match="is not a valid `method`"):
        orbits.integrate_SOS(times, pot, method="dop853_cuda")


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

###############################################################################
# test_backend_device.py: device placement on mixed scalar/array coordinate
# inputs. A Python-scalar coordinate must be anchored on the device of a sibling
# backend-array coordinate, not left on the CPU default, or torch raises
# "Expected all tensors to be on the same device" on CUDA. The CPU cases here
# exercise the device-anchoring branch (a CPU torch/jax array still carries a
# .device); the CUDA case (skipped without a GPU) is where it is load-bearing.
###############################################################################
import numpy
import pytest

from galpy.backend import as_numpy

pytestmark = pytest.mark.backend_managed

BACKENDS = []
try:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    BACKENDS.append("jax")
except ImportError:  # pragma: no cover
    jax = None
try:
    import torch

    torch.set_default_dtype(torch.float64)

    BACKENDS.append("torch")
except ImportError:  # pragma: no cover
    torch = None


def _arr(backend, x):
    return jnp.asarray(x) if backend == "jax" else torch.tensor(x)


def _scf():
    from galpy.potential import SCFPotential, scf_compute_coeffs_spherical

    Acos, Asin = scf_compute_coeffs_spherical(lambda r: numpy.exp(-r), 5)
    return SCFPotential(Acos=Acos, Asin=Asin)


@pytest.mark.parametrize("backend", BACKENDS)
def test_scf_mixed_scalar_array_coords(backend):
    # SCF with scalar R,z and a backend-ARRAY phi: the scalar coords must follow
    # phi's device. On CPU this just checks parity vs numpy (and covers the
    # device-anchoring branch); under CUDA it is the difference between working
    # and a mixed-device crash.
    from galpy.potential import evaluatephitorques, evaluateRforces, evaluatezforces

    scf = _scf()
    phin = numpy.array([0.1, 0.7, 1.3])
    phib = _arr(backend, [0.1, 0.7, 1.3])
    for name, fn in [
        ("pot", lambda p: scf(1.5, 0.3, phi=p)),
        ("Rforce", lambda p: evaluateRforces(scf, 1.5, 0.3, phi=p)),
        ("zforce", lambda p: evaluatezforces(scf, 1.5, 0.3, phi=p)),
        ("phitorque", lambda p: evaluatephitorques(scf, 1.5, 0.3, phi=p)),
        ("R2deriv", lambda p: scf.R2deriv(1.5, 0.3, phi=p)),
        ("phi2deriv", lambda p: scf.phi2deriv(1.5, 0.3, phi=p)),
    ]:
        ref = numpy.asarray(fn(phin))
        got = as_numpy(fn(phib))
        numpy.testing.assert_allclose(
            got, ref, rtol=1e-10, atol=1e-12, err_msg=f"SCF {name} ({backend})"
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_cyl_to_spher_mixed(backend):
    # array phi + scalar R,z: r, theta, phi must come back on one namespace and
    # match the numpy values.
    from galpy.util import coords

    phib = _arr(backend, [0.1, 0.2, 0.3])
    r, th, ph = coords.cyl_to_spher(1.5, 0.3, phib)
    r_ref, theta_ref, phi_ref = coords.cyl_to_spher(
        1.5, 0.3, numpy.array([0.1, 0.2, 0.3])
    )
    numpy.testing.assert_allclose(
        as_numpy(r), numpy.broadcast_to(r_ref, (3,)), rtol=1e-12
    )
    numpy.testing.assert_allclose(
        as_numpy(th), numpy.broadcast_to(theta_ref, (3,)), rtol=1e-12
    )
    numpy.testing.assert_allclose(as_numpy(ph), phi_ref, rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_doubleexp_scalar_R_array_z(backend):
    # DoubleExp._evaluate's scalar-R path. The backend coercion promotes the
    # scalar R to a 0-d array, which must still take the scalar path and return
    # the SAME value numpy does (DoubleExp's scalar-R path returns the R-scalar
    # result, out[0]) -- regression for the 0-d-R reshape error, and a device
    # check (scalar R + backend-array z must not mix devices).
    from galpy.potential import DoubleExponentialDiskPotential as DEDP

    dp = DEDP()
    zb = _arr(backend, [0.3, 0.6])
    ref = numpy.asarray(dp(1.5, numpy.array([0.3, 0.6])))
    numpy.testing.assert_allclose(as_numpy(dp(1.5, zb)), ref, rtol=1e-8, atol=1e-10)
    # supported array combo (same-shape R, z) stays a full array, matching numpy
    Rb, zb2 = _arr(backend, [1.5, 2.0]), _arr(backend, [0.3, 0.6])
    ref2 = numpy.asarray(dp(numpy.array([1.5, 2.0]), numpy.array([0.3, 0.6])))
    numpy.testing.assert_allclose(as_numpy(dp(Rb, zb2)), ref2, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("exc", [ValueError, TypeError, AttributeError])
def test_asarray_on_device_rejecting_device_fallback(exc):
    # asarray_on_device (the helper the anchoring/coercion paths build on) must
    # fall back to a device-less asarray when the namespace rejects the device
    # value: array-api jax exposes .device as the string 'cpu' and
    # jnp.asarray(device='cpu') raises ValueError; a namespace without a device=
    # kwarg raises TypeError; and a jax vmap tracer exposes .device as a
    # SingleDeviceSharding, which jnp.asarray(device=...) rejects with
    # AttributeError under tracing. Driven deterministically with a tiny stub so
    # the fallback is covered on every CI runner regardless of the installed
    # jax's .device behaviour.
    from galpy.backend._namespaces import asarray_on_device

    class _Xp:
        def asarray(self, v, dtype=None, device=None):
            if device is not None:
                raise exc(f"backend rejects device={device!r}")
            return numpy.asarray(v, dtype=dtype)

    out = asarray_on_device(_Xp(), 2.5, "device-the-namespace-rejects")
    assert float(out) == 2.5  # fell back to the device-less asarray


@pytest.mark.skipif(
    torch is None or not torch.cuda.is_available(),
    reason="needs a CUDA torch device",
)
def test_mixed_coords_cross_device_cuda():
    # The load-bearing case: scalar R,z + a CUDA-array phi. Pre-fix these raised
    # "Expected all tensors to be on the same device"; now they return on CUDA.
    from galpy.potential import DoubleExponentialDiskPotential as DEDP
    from galpy.potential import evaluateRforces
    from galpy.util import coords

    scf = _scf()
    phi = torch.tensor([0.1, 0.2, 0.3], device="cuda")
    refp = numpy.asarray(scf(1.5, 0.3, phi=numpy.array([0.1, 0.2, 0.3])))
    out = scf(1.5, 0.3, phi=phi)
    assert out.device.type == "cuda"
    numpy.testing.assert_allclose(out.detach().cpu().numpy(), refp, rtol=1e-10)
    fr = evaluateRforces(scf, 1.5, 0.3, phi=phi)
    assert fr.device.type == "cuda"
    r, th, ph = coords.cyl_to_spher(1.5, 0.3, phi)
    assert r.device.type == "cuda" and th.device.type == "cuda"
    zc = torch.tensor([0.3, 0.6], device="cuda")
    de = DEDP()(1.5, zc)
    assert de.device.type == "cuda"
    # A numpy ARRAY sibling, not a scalar. The scalar cases above pass even with
    # a per-coordinate device anchor, because torch accepts a 0-dim CPU tensor
    # in a binary op with a CUDA one -- only a non-0-dim numpy sibling exposes a
    # split anchor. Both orders, since the anchor must not depend on which
    # coordinate happens to be the backend array.
    for R, z in (
        (torch.tensor([1.2, 1.3], device="cuda"), numpy.array([0.1, 0.2])),
        (numpy.array([1.2, 1.3]), torch.tensor([0.1, 0.2], device="cuda")),
    ):
        out = evaluateRforces(_scf(), R, z, phi=0.0)
        assert out.device.type == "cuda"


@pytest.mark.skipif(torch is None, reason="needs torch")
def test_backend_input_anchors_all_coords_on_one_device():
    """Every declared coordinate of a call must land on ONE device.

    Coercing them one at a time gives each its own anchor, so a numpy sibling
    anchors to None -> the backend default device while a CUDA coordinate stays
    on the GPU. Uses torch's ``meta`` device as a second device so this runs on
    every runner: without a shared anchor the numpy coordinate lands on ``cpu``
    and the assertion below fails, exactly as it would on a real GPU.
    """
    from galpy.backend._input import backend_input

    class _Target:
        _backend_compatible = True

        @backend_input("R", "z", "phi")
        def evaluate(self, R, z, phi=0.0):
            return R, z, phi

    R, z, phi = _Target().evaluate(
        torch.tensor([1.2, 1.3], device="meta"), numpy.array([0.1, 0.2]), phi=0.3
    )
    assert {R.device.type, z.device.type, phi.device.type} == {"meta"}, (
        f"split anchor: R={R.device}, z={z.device}, phi={phi.device}"
    )


@pytest.mark.skipif(torch is None, reason="needs torch")
def test_staeckel_triaxial_parameter_on_device():
    # A parameter of the potential on a GPU, also without a gradient, takes the points
    # at which the symmetry is checked, and actions that are numbers, to its device
    from galpy.actionAngle import (
        actionAngleStaeckelTriaxial,
        actionAngleStaeckelTriaxialInverse,
    )
    from galpy.potential import LogarithmicHaloPotential

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tensor = lambda x, grad=False: torch.tensor(x, device=device, requires_grad=grad)
    kwargs = dict(delta1=0.33, delta2=0.46)
    js, angles = (0.06, 0.8, 0.1), (0.3, 1.0, 2.0)
    torus = dict(jrs=js[0], jphis=js[1], jzs=js[2], orbit_class="short-axis tube")
    pot = lambda q: LogarithmicHaloPotential(amp=1.0, b=0.9, q=q, core=0.2)
    ref = [
        actionAngleStaeckelTriaxialInverse(pot=pot(0.75), **torus, **kwargs)(
            *js, *angles
        )
    ]
    ref.append(actionAngleStaeckelTriaxial(pot=pot(0.75), **kwargs)(*ref[0]))
    for grad in (False, True):
        halo = pot(tensor(0.75, grad))
        aAI = actionAngleStaeckelTriaxialInverse(pot=halo, **torus, **kwargs)
        xv = aAI(*js, *(tensor([a]) for a in angles))
        out = actionAngleStaeckelTriaxial(pot=halo, **kwargs)(*xv)
        for values, expected in zip((xv, out), ref):
            assert all(v.device.type == device for v in values)
            assert numpy.allclose(
                [as_numpy(v)[0] for v in values],
                numpy.ravel(expected),
                rtol=0.0,
                atol=1e-9,
            )

###############################################################################
# test_backend_staeckel_grad.py: accurate Staeckel ACTION gradients under
# jax/torch AD: the chi-anomaly action quadrature (C parity; numpy path
# byte-identical) differentiated directly, through the refined turning points.
###############################################################################
import numpy
import pytest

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

from backend_jit_helpers import assert_jit_matches_eager

from galpy.actionAngle import actionAngleStaeckel
from galpy.actionAngle.actionAngleStaeckel import _staeckel_actions
from galpy.backend import get_namespace
from galpy.potential import MiyamotoNagaiPotential

_MP = MiyamotoNagaiPotential(normalize=1.0, a=0.5, b=0.0375)
_DELTA, _ORDER = 0.45, 10

# (R, vR, vT, z, vz): generic / eccentric-inclined / near-circular, plus the
# turning-point edge orbits (vR=0 at the u turning point, vz=0 at the v one,
# z=0 in the plane) that historically hide bracketing/AD bugs.
_ORBITS = {
    "generic": (1.0, 0.2, 1.1, 0.1, 0.15),
    "eccentric": (1.2, 0.35, 0.85, 0.25, -0.2),
    "nearcirc": (1.0, 0.02, 1.0, 0.02, 0.02),
    "edge_vR0": (1.0, 0.0, 1.1, 0.1, 0.15),
    "edge_vz0": (1.0, 0.2, 1.1, 0.1, 0.0),
    "edge_z0": (1.0, 0.2, 1.1, 0.0, 0.15),
}
_COORDS = ("R", "vR", "vT", "z", "vz")


def _np_actions(*orbit):
    out = _staeckel_actions(
        numpy, *[numpy.array([c]) for c in orbit], _MP, _DELTA, _ORDER
    )
    return float(out[0][0]), float(out[2][0])


_FD_CACHE = {}


def _fd_grad(orbit, eps=1e-5):
    # central finite differences of the numpy plain-GL actions -- the gold
    # reference the backend AD gradients must reproduce.
    if orbit in _FD_CACHE:
        return _FD_CACHE[orbit]
    gjr, gjz = [], []
    for i in range(5):
        up = list(orbit)
        dn = list(orbit)
        up[i] += eps
        dn[i] -= eps
        jru, jzu = _np_actions(*up)
        jrd, jzd = _np_actions(*dn)
        gjr.append((jru - jrd) / (2.0 * eps))
        gjz.append((jzu - jzd) / (2.0 * eps))
    _FD_CACHE[orbit] = (gjr, gjz)
    return gjr, gjz


def _backend_grads(backend, orbit, c=False):
    # c=False exercises the internal vectorised donor-graft path; c=True routes
    # through the public API to the C-native Jacobian vjp / autograd.Function.
    if c:
        aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True)
        if backend == "jax":
            args = [jnp.asarray([x]) for x in orbit]
            gjr = jax.grad(lambda *a: jnp.sum(aAS(*a)[0]), argnums=(0, 1, 2, 3, 4))(
                *args
            )
            gjz = jax.grad(lambda *a: jnp.sum(aAS(*a)[2]), argnums=(0, 1, 2, 3, 4))(
                *args
            )
            return [float(g[0]) for g in gjr], [float(g[0]) for g in gjz]
        args = [torch.tensor([x], requires_grad=True) for x in orbit]
        out = aAS(*args)
        gjr = torch.autograd.grad(out[0].sum(), args, retain_graph=True)
        gjz = torch.autograd.grad(out[2].sum(), args)
        return [float(g[0]) for g in gjr], [float(g[0]) for g in gjz]
    if backend == "jax":

        def f(i, *coords):
            return jnp.sum(_staeckel_actions(jnp, *coords, _MP, _DELTA, _ORDER)[i])

        args = [jnp.asarray([c]) for c in orbit]
        gjr = jax.grad(lambda *a: f(0, *a), argnums=(0, 1, 2, 3, 4))(*args)
        gjz = jax.grad(lambda *a: f(2, *a), argnums=(0, 1, 2, 3, 4))(*args)
        return [float(g[0]) for g in gjr], [float(g[0]) for g in gjz]
    xt = get_namespace(torch.tensor(0.0))
    args = [torch.tensor([c], requires_grad=True) for c in orbit]
    out = _staeckel_actions(xt, *args, _MP, _DELTA, _ORDER)
    gjr = torch.autograd.grad(out[0].sum(), args, retain_graph=True)
    gjz = torch.autograd.grad(out[2].sum(), args)
    return [float(g[0]) for g in gjr], [float(g[0]) for g in gjz]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit", list(_ORBITS))
@pytest.mark.parametrize("c", [False, True])
def test_staeckel_action_grad_vs_fd(backend, orbit, c):
    # d(jr,jz)/d(R,vR,vT,z,vz) via backend AD vs numpy central FD, for both the
    # c=False internal donor-graft path and the c=True C-native Jacobian. The
    # residual is the plain-GL-vs-donor quadrature offset (~5e-4 relative at
    # order 10); the pre-fix failure modes were ~6e2 (naive d(sqrt S)) and ~6e0
    # (the (E,Lz,I3)-only chain missing the u0/v0u geometry) times larger.
    coords = _ORBITS[orbit]
    fjr, fjz = _fd_grad(coords)
    gjr, gjz = _backend_grads(backend, coords, c=c)
    numpy.testing.assert_allclose(gjr, fjr, rtol=2e-3, atol=2e-6)
    numpy.testing.assert_allclose(gjz, fjz, rtol=2e-3, atol=2e-6)
    assert numpy.all(numpy.isfinite(gjr)) and numpy.all(numpy.isfinite(gjz))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit", list(_ORBITS))
def test_staeckel_c_native_matches_donor_grad(backend, orbit):
    # DECISIVE cross-check: the C-native Jacobian (c=True) and the internal
    # donor-graft gradient (c=False) use the same t^2 derivative integrals, so
    # they must agree to ~machine precision (not merely the FD floor).
    coords = _ORBITS[orbit]
    gjr_c, gjz_c = _backend_grads(backend, coords, c=True)
    gjr_d, gjz_d = _backend_grads(backend, coords, c=False)
    numpy.testing.assert_allclose(gjr_c, gjr_d, rtol=1e-6, atol=1e-9)
    numpy.testing.assert_allclose(gjz_c, gjz_d, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_action_value_c_true_matches_numpy(backend):
    # c=True backend forward (no-grad and under an AD trace) == numpy c=True
    # action values EXACTLY (the vjp forward is the plain round-trip C action).
    aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True)
    for orbit in _ORBITS.values():
        jr_np, _, jz_np = (float(x[0]) for x in aAS(*[numpy.array([c]) for c in orbit]))
        if backend == "jax":
            out = aAS(*[jnp.asarray([c]) for c in orbit])
            jr_b, jz_b = float(out[0][0]), float(out[2][0])
        else:
            out = aAS(*[torch.tensor([c]) for c in orbit])
            jr_b, jz_b = float(out[0].detach()[0]), float(out[2].detach()[0])
        numpy.testing.assert_allclose(jr_b, jr_np, rtol=1e-15)
        numpy.testing.assert_allclose(jz_b, jz_np, rtol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_action_value_unchanged(backend):
    # the graft must not change the forward action value: no-grad backend
    # forward == numpy forward, and the value under an AD trace == the no-grad
    # forward (the donor terms cancel exactly).
    coords = _ORBITS["generic"]
    jr_np, jz_np = _np_actions(*coords)
    if backend == "jax":
        args = [jnp.asarray([c]) for c in coords]
        out = _staeckel_actions(jnp, *args, _MP, _DELTA, _ORDER)
        jr_fwd, jz_fwd = float(out[0][0]), float(out[2][0])
        val, _ = jax.value_and_grad(
            lambda R: jnp.sum(
                _staeckel_actions(jnp, R, *args[1:], _MP, _DELTA, _ORDER)[0]
            )
        )(args[0])
        jr_traced = float(val)
    else:
        xt = get_namespace(torch.tensor(0.0))
        args = [torch.tensor([c]) for c in coords]
        out = _staeckel_actions(xt, *args, _MP, _DELTA, _ORDER)
        jr_fwd, jz_fwd = float(out[0][0]), float(out[2][0])
        gargs = [torch.tensor([c], requires_grad=True) for c in coords]
        jr_traced = float(
            _staeckel_actions(xt, *gargs, _MP, _DELTA, _ORDER)[0].detach()[0]
        )
    numpy.testing.assert_allclose(jr_fwd, jr_np, rtol=1e-14)
    numpy.testing.assert_allclose(jz_fwd, jz_np, rtol=1e-14)
    numpy.testing.assert_allclose(jr_traced, jr_fwd, rtol=1e-14)


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b == "jax"])
@pytest.mark.parametrize("c", [False, True])
def test_staeckel_action_grad_jit(backend, c):
    # the gradient must survive the user's jit unchanged -- for c=False (donor
    # graft) and c=True (the C-native Jacobian through jax.pure_callback).
    coords = _ORBITS["generic"]
    if c:
        aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True)

        def djr_dR(R):
            args = [R] + [jnp.asarray([x]) for x in coords[1:]]
            return jnp.sum(aAS(*args)[0])

    else:

        def djr_dR(R):
            args = [R] + [jnp.asarray([x]) for x in coords[1:]]
            return jnp.sum(_staeckel_actions(jnp, *args, _MP, _DELTA, _ORDER)[0])

    R0 = jnp.asarray([coords[0]])
    assert_jit_matches_eager(jax.grad(djr_dR), R0, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("c", [False, True])
def test_staeckel_action_grad_public_api(backend, c):
    # same gradients through the public actionAngleStaeckel(...) call, c in
    # (False, True).
    coords = _ORBITS["generic"]
    aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=c)
    fjr, _ = _fd_grad(coords)
    if backend == "jax":
        g = jax.grad(
            lambda R: jnp.sum(aAS(R, *[jnp.asarray([x]) for x in coords[1:]])[0])
        )(jnp.asarray([coords[0]]))
        djr_dR = float(g[0])
    else:
        args = [torch.tensor([x], requires_grad=True) for x in coords]
        aAS(*args)[0].sum().backward()
        djr_dR = float(args[0].grad[0])
    numpy.testing.assert_allclose(djr_dR, fjr[0], rtol=2e-3, atol=2e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_actionsfreqs_c_true_backend(backend):
    # c=True on backend arrays through actionsFreqs / actionsFreqsAngles: the
    # freq/angle VALUES are byte-identical to numpy c=True (ungrafted, Phase-2),
    # and the ACTIONS stay differentiable (djr matches the FD gold).
    aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True)
    mk = (
        (lambda c: jnp.asarray([c]))
        if backend == "jax"
        else (lambda c: torch.tensor([c]))
    )
    det = (
        (lambda x: numpy.asarray(x))
        if backend == "jax"
        else (lambda x: numpy.asarray(x.detach().cpu()))
    )
    # freq/angle VALUES byte-identical to numpy c=True over all orbits (incl. the
    # near-circular one, which drives the NaN->epifreq/omegac substitution).
    for orbit in _ORBITS.values():
        ref_f = [
            numpy.asarray(x)
            for x in aAS.actionsFreqs(*[numpy.array([c]) for c in orbit])
        ]
        ref_a = [
            numpy.asarray(x)
            for x in aAS.actionsFreqsAngles(*[numpy.array([c]) for c in (*orbit, 0.7)])
        ]
        gotf = [det(x) for x in aAS.actionsFreqs(*[mk(c) for c in orbit])]
        gota = [det(x) for x in aAS.actionsFreqsAngles(*[mk(c) for c in (*orbit, 0.7)])]
        for g, r in zip(gotf, ref_f):
            numpy.testing.assert_allclose(g, r, rtol=1e-15, atol=1e-15, equal_nan=True)
        for g, r in zip(gota, ref_a):
            numpy.testing.assert_allclose(g, r, rtol=1e-15, atol=1e-15, equal_nan=True)
    # the ACTIONS stay differentiable through actionsFreqs (djr matches FD gold).
    orbit = _ORBITS["generic"]
    fjr, _ = _fd_grad(orbit)
    if backend == "jax":
        af = [jnp.asarray([c]) for c in orbit]
        g = jax.grad(lambda R: jnp.sum(aAS.actionsFreqs(R, *af[1:])[0]))(af[0])
        djr_dR = float(g[0])
    else:
        gargs = [torch.tensor([c], requires_grad=True) for c in orbit]
        aAS.actionsFreqs(*gargs)[0].sum().backward()
        djr_dR = float(gargs[0].grad[0])
    numpy.testing.assert_allclose(djr_dR, fjr[0], rtol=2e-3, atol=2e-6)


# --- coverage for the C-native reference-u0 host branches + circular-freq fix ---
def _fd_grad_aAS(aAS, orbit, eps=1e-5):
    # central-FD of a specific aAS's numpy actions (config-matched gold).
    gjr, gjz = [], []
    for i in range(5):
        up, dn = list(orbit), list(orbit)
        up[i] += eps
        dn[i] -= eps
        jru, _, jzu = (float(x[0]) for x in aAS(*[numpy.array([c]) for c in up]))
        jrd, _, jzd = (float(x[0]) for x in aAS(*[numpy.array([c]) for c in dn]))
        gjr.append((jru - jrd) / (2 * eps))
        gjz.append((jzu - jzd) / (2 * eps))
    return gjr, gjz


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit", list(_ORBITS))
def test_staeckel_c_useu0_grad_vs_fd(backend, orbit):
    # useu0=True routes the C-native gradient through the calcu0 reference-u0
    # branch. The computed reference u0=u0(E,Lz) tracks the coordinates, so the
    # C Jacobian now adds the EXACT dJ/du0*du0/dx term (du0/d(E,Lz) by implicit
    # differentiation of the u0 stationarity condition df/du=0; f'' via a
    # forces-only central FD of the stationarity residual). Both d(jr,jz)/dx
    # then match the numpy useu0 FD gold to the same plain-GL-vs-donor
    # quadrature floor as the default path: dJr/dx is u0-independent, dJz/dx
    # carries the full du0 chain. Pre-fix (du0/dx=0) this omitted that term and
    # was ~20-60% off on several dJz components.
    coords = _ORBITS[orbit]
    aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True, useu0=True)
    fjr, fjz = _fd_grad_aAS(aAS, coords)
    if backend == "jax":
        args = [jnp.asarray([x]) for x in coords]
        gjr = jax.grad(lambda *a: jnp.sum(aAS(*a)[0]), argnums=(0, 1, 2, 3, 4))(*args)
        gjz = jax.grad(lambda *a: jnp.sum(aAS(*a)[2]), argnums=(0, 1, 2, 3, 4))(*args)
        gjr = [float(g[0]) for g in gjr]
        gjz = [float(g[0]) for g in gjz]
    else:
        args = [torch.tensor([x], requires_grad=True) for x in coords]
        out = aAS(*args)
        gjr = [
            float(g[0])
            for g in torch.autograd.grad(out[0].sum(), args, retain_graph=True)
        ]
        gjz = [float(g[0]) for g in torch.autograd.grad(out[2].sum(), args)]
    numpy.testing.assert_allclose(gjr, fjr, rtol=2e-3, atol=2e-6)
    numpy.testing.assert_allclose(gjz, fjz, rtol=2e-3, atol=2e-6)
    assert numpy.all(numpy.isfinite(gjr)) and numpy.all(numpy.isfinite(gjz))


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_c_u0kwarg_grad(backend):
    # an explicit u0= kwarg routes through the fixed-u0 branch of
    # _staeckel_c_backend_refu0 (du0/dx=0); the grad is still finite + close to FD.
    coords = _ORBITS["generic"]
    aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True)
    u0 = 0.8
    fjr, _ = _fd_grad_aAS(lambda *a: aAS(*a, u0=u0), coords)
    if backend == "jax":
        djr = float(
            jax.grad(
                lambda R: jnp.sum(
                    aAS(R, *[jnp.asarray([x]) for x in coords[1:]], u0=u0)[0]
                )
            )(jnp.asarray([coords[0]]))[0]
        )
    else:
        args = [torch.tensor([x], requires_grad=True) for x in coords]
        aAS(*args, u0=u0)[0].sum().backward()
        djr = float(args[0].grad[0])
    numpy.testing.assert_allclose(djr, fjr[0], rtol=2e-3, atol=2e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_c_freqs_circular_substitution(backend):
    # a near-circular orbit (jr,jz -> 0) makes the C freqs NaN -> the host
    # epifreq/omegac/verticalfreq substitution (_staeckel_c_freq_circ_fix) runs.
    circ = (1.0, 0.0, 1.0, 0.0, 0.0)  # vR=vz=z=0, vT~vc -> jr,jz ~ 0
    aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True)
    ref = aAS.actionsFreqs(*[numpy.array([x]) for x in circ])
    arr = jnp.asarray if backend == "jax" else (lambda v: torch.tensor(v))
    got = aAS.actionsFreqs(*[arr([x]) for x in circ])
    for i in (3, 4, 5):  # Or, Op, Oz
        g = (
            got[i].detach().cpu().numpy()
            if backend == "torch"
            else numpy.asarray(got[i])
        )
        assert numpy.all(numpy.isfinite(g))
        numpy.testing.assert_allclose(g, numpy.asarray(ref[i]), rtol=1e-6, atol=1e-8)
    # differentiated, the fused C Jacobian zeroes the frequency rows of such
    # points and keeps their action rows: at a planar orbit (jz = 0), the
    # gradients of jr through actionsFreqs and through actions agree
    planar = (1.0, 0.2, 1.1, 0.0, 0.0)
    if backend == "jax":
        args = [jnp.asarray([x]) for x in planar]
        grads = [
            jax.grad(lambda *a: jnp.sum(f(*a)[i]), argnums=(0, 1, 2, 3, 4))(*args)
            for f, i in ((aAS.actionsFreqs, 0), (aAS, 0), (aAS.actionsFreqs, 3))
        ]
    else:
        grads = []
        for f, i in ((aAS.actionsFreqs, 0), (aAS, 0), (aAS.actionsFreqs, 3)):
            args = [torch.tensor([x], requires_grad=True) for x in planar]
            grads.append(torch.autograd.grad(f(*args)[i].sum(), args))
    gf, ga, gO = (numpy.array([float(g[0]) for g in gs]) for gs in grads)
    assert numpy.all(numpy.isfinite(gO))
    numpy.testing.assert_allclose(gf, ga, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_c_useu0_planar_grad_finite(backend):
    # a planar orbit (z=vz=0 -> jz=0) exercises the C Jacobian's degenerate
    # dJz/du0=0 guard on the useu0 path; grad must stay finite (jz and its grad
    # are ~0).
    planar = (1.0, 0.2, 1.1, 0.0, 0.0)
    aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True, useu0=True)
    if backend == "jax":
        args = [jnp.asarray([x]) for x in planar]
        gjr = jax.grad(lambda *a: jnp.sum(aAS(*a)[0]), argnums=(0, 1, 2, 3, 4))(*args)
        gjz = jax.grad(lambda *a: jnp.sum(aAS(*a)[2]), argnums=(0, 1, 2, 3, 4))(*args)
        gjr, gjz = [float(g[0]) for g in gjr], [float(g[0]) for g in gjz]
    else:
        args = [torch.tensor([x], requires_grad=True) for x in planar]
        out = aAS(*args)
        gjr = [
            float(g[0])
            for g in torch.autograd.grad(out[0].sum(), args, retain_graph=True)
        ]
        gjz = [float(g[0]) for g in torch.autograd.grad(out[2].sum(), args)]
    assert numpy.all(numpy.isfinite(gjr)) and numpy.all(numpy.isfinite(gjz))


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_c_useu0_unbound_grad_finite(backend):
    # a vertically-unbound orbit (large vz) makes the Jz/Jr turning-point
    # bracketing fail, so C returns the 9999.99 sentinel action; the Jacobian's
    # vmin/umin==-9999.99 sentinel guards zero out those derivative rows. Grad
    # must stay finite rather than differentiating through the sentinel.
    unbound = (1.0, 0.1, 1.1, 0.2, 1.5)
    aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True, useu0=True)
    if backend == "jax":
        args = [jnp.asarray([x]) for x in unbound]
        gjr = jax.grad(lambda *a: jnp.sum(aAS(*a)[0]), argnums=(0, 1, 2, 3, 4))(*args)
        gjz = jax.grad(lambda *a: jnp.sum(aAS(*a)[2]), argnums=(0, 1, 2, 3, 4))(*args)
        gjr, gjz = [float(g[0]) for g in gjr], [float(g[0]) for g in gjz]
    else:
        args = [torch.tensor([x], requires_grad=True) for x in unbound]
        out = aAS(*args)
        gjr = [
            float(g[0])
            for g in torch.autograd.grad(out[0].sum(), args, retain_graph=True)
        ]
        gjz = [float(g[0]) for g in torch.autograd.grad(out[2].sum(), args)]
    assert numpy.all(numpy.isfinite(gjr)) and numpy.all(numpy.isfinite(gjz))


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_inverse_c_true_backend(backend):
    # actionAngleStaeckel.from_inverse(, c=True) with backend inputs: each point in
    # its own model runs the backend (c=False) code, for the actions, the
    # frequencies, and the orbital parameters, equal to C's (a family with a
    # single model)
    from galpy.actionAngle import actionAngleStaeckelInverse
    from galpy.potential import MWPotential2014

    jr, Lz, jz = (
        numpy.array([0.08, 0.05]),
        numpy.array([0.9, 1.1]),
        numpy.array([0.06, 0.03]),
    )
    aAI = actionAngleStaeckelInverse(
        pot=MWPotential2014, delta=0.45, jrs=jr, Lzs=Lz, jzs=jz, mm_npt=64,
        progressbar=False,
    )  # fmt: skip
    aAS = actionAngleStaeckel.from_inverse(aAI, c=True)
    x = numpy.array(
        aAI(jr, Lz, jz, *numpy.array([[0.7, 1.0, 2.0], [2.5, 0.3, 4.0]]).T)[:5]
    )
    if backend == "jax":
        T, N = jnp.asarray, numpy.asarray
    else:
        T, N = torch.tensor, lambda a: a.numpy()
    for method in (aAS, aAS.actionsFreqs, aAS.EccZmaxRperiRap):
        ref = numpy.array(method(*x))
        out = numpy.array([N(q) for q in method(*[T(q) for q in x])])
        numpy.testing.assert_allclose(out, ref, rtol=0.0, atol=1e-7)


def _inverse_model_grad_check(backend, aAI, x0, polish=False):
    # actionAngleStaeckel.from_inverse(aAI) at the point x0 = (R, vR, vT, z, vz) on
    # a backend: equal to numpy's, and its Jacobian of (J_R, J_z, Omega_R,
    # Omega_z, theta_R, theta_z) in x0 equal to central differences
    aAS = actionAngleStaeckel.from_inverse(aAI, order=20, polish=polish)
    keep = (0, 2, 3, 5, 6, 8)

    def f_np(x):
        out = aAS.actionsFreqsAngles(
            *[numpy.array([c]) for c in x], numpy.zeros(1), c=False
        )
        return numpy.array([float(out[k][0]) for k in keep])

    ref = f_np(x0)

    def cd(h):
        return numpy.stack(
            [(f_np(x0 + h * e) - f_np(x0 - h * e)) / (2.0 * h) for e in numpy.eye(5)],
            axis=1,
        )

    fd = (4.0 * cd(5e-4) - cd(1e-3)) / 3.0  # Richardson
    if backend == "jax":

        def f(x):
            out = aAS.actionsFreqsAngles(
                *[x[i : i + 1] for i in range(5)], jnp.zeros(1)
            )
            y = jnp.stack([out[k][0] for k in keep])
            return y, y  # (the value comes with the Jacobian)

        jac, val = (numpy.asarray(t) for t in jax.jacrev(f, has_aux=True)(x0))
    else:
        xb = torch.tensor(x0, requires_grad=True)
        out = aAS.actionsFreqsAngles(
            *[xb[i : i + 1] for i in range(5)], torch.zeros(1, dtype=torch.float64)
        )
        val = numpy.array([float(out[k][0]) for k in keep])
        jac = numpy.stack(
            [
                torch.autograd.grad(out[k][0], xb, retain_graph=True)[0].numpy()
                for k in keep
            ]
        )
    numpy.testing.assert_allclose(val, ref, rtol=0.0, atol=1e-10)
    for row, frow in zip(jac, fd):
        numpy.testing.assert_allclose(
            row, frow, rtol=0.0, atol=1e-6 * numpy.amax(numpy.fabs(frow))
        )


def _delta_rule_ELzf(E, Lz, f):
    return 0.45 * (1.0 + 0.1 * f + 0.05 * (Lz - 1.0))


def _u0_rule_ELzI3(E, Lz, I3):
    return numpy.arcsinh((0.5 + 0.5 * Lz + 0.1 * E) / 0.45) + 0.02 * numpy.tanh(I3)


# every rule on torch; on jax the rule C evaluates and a callable (whose value
# jax gets from the host, linearized in the integrals)
_INVERSE_RULES = [
    (bk, u0)
    for bk in BACKENDS
    for u0 in (
        ("torus", "planar", "shell", _u0_rule_ELzI3)
        if bk == "torch"
        else ("torus", _u0_rule_ELzI3)
    )
]


@pytest.mark.parametrize("backend,u0", _INVERSE_RULES)
def test_staeckel_inverse_torus_model_grad(backend, u0):
    # actionAngleStaeckel.from_inverse() of tori that each have their own Staeckel
    # model (a rule for the reference curve) on a backend: the backend
    # (c=False) code in each point's model, equal to numpy's, and
    # differentiable in the phase-space point through the model's fixed point
    # (its implicit-function step)
    from galpy.actionAngle import actionAngleStaeckelInverse
    from galpy.potential import MWPotential2014

    jr, Lz, jz = numpy.array([0.08]), numpy.array([0.9]), numpy.array([0.06])
    aAI = actionAngleStaeckelInverse(
        pot=MWPotential2014, delta=0.45, u0=u0, jrs=jr, Lzs=Lz, jzs=jz,
        mm_npt=64, progressbar=False,
    )  # fmt: skip
    x0 = numpy.array([q[0] for q in aAI(jr, Lz, jz, 0.7, 1.0, 2.0)[:5]])
    _inverse_model_grad_check(backend, aAI, x0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_inverse_deltafit_model_grad(backend):
    # the same for a family whose focal length follows its tori (delta='fit'):
    # the fixed point in the focal length and the reference curve together,
    # with the focal length from the family's rule, in the backend; at a torus
    # inside a cell (at a node, the interpolant's second derivatives, which
    # the focal length's derivatives carry, jump)
    from galpy.actionAngle import actionAngleStaeckelInverse
    from galpy.potential import MWPotential2014

    aAI = actionAngleStaeckelInverse(
        pot=MWPotential2014, delta="fit", delta_deg=(1, 1, 1), setup_interp=True,
        Rmin=0.85, Rmax=1.15, Rinf=2.5, nE=4, nLz=4, nI3=4, mm_npt=64,
        progressbar=False,
    )  # fmt: skip
    jr, jz = 0.5 * (aAI._A_tab[1, 2, 1][:2] + aAI._A_tab[2, 1, 2][:2])
    Lz = 0.5 * (aAI._Lzgrid[1] + aAI._Lzgrid[2])
    x0 = numpy.array([q[0] for q in aAI(jr, Lz, jz, 0.7, 1.0, 2.0)[:5]])
    _inverse_model_grad_check(backend, aAI, x0)
    if backend != "torch":
        return None
    # a point beyond the grid's energies: the fitted rule at the edge of its
    # range, with the warning, as numpy's (the code is the backends' shared
    # one, which eager jax would compile anew for this shape: torch alone)
    from galpy.util import galpyWarning

    far = numpy.array([[1.0], [0.1], [1.6], [0.1], [0.01]])
    aAS = actionAngleStaeckel.from_inverse(aAI)
    ref = numpy.array(aAS.actionsFreqs(*far))
    with pytest.warns(galpyWarning, match="1 of the 1 points lie outside"):
        out = aAS.actionsFreqs(*[torch.tensor(q) for q in far])
    numpy.testing.assert_allclose(
        numpy.array([q.numpy() for q in out]), ref, rtol=0.0, atol=1e-7
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_inverse_delta_callable_backend(backend):
    # actionAngleStaeckel.from_inverse() of a family with a callable rule for its
    # focal length, with backend inputs, equal to numpy's, for the actions
    # alone and with the frequencies: the rule itself, and for a pickled
    # family, which does not keep the callable, the focal lengths of its table
    # through the label inversion
    import pickle

    from galpy.actionAngle import actionAngleStaeckelInverse
    from galpy.potential import MWPotential2014

    aAI = actionAngleStaeckelInverse(
        pot=MWPotential2014, delta=_delta_rule_ELzf, setup_interp=True,
        Rmin=0.85, Rmax=1.15, Rinf=2.5, nE=4, nLz=4, nI3=4, mm_npt=32,
        progressbar=False,
    )  # fmt: skip
    jr, jz = 0.5 * (aAI._A_tab[1, 2, 1][:2] + aAI._A_tab[2, 1, 2][:2])
    Lz = 0.5 * (aAI._Lzgrid[1] + aAI._Lzgrid[2])
    one = numpy.ones(2)
    angles = numpy.array([[0.7, 1.0, 2.0], [2.5, 0.3, 4.0]]).T
    x = numpy.array(aAI(jr * one, Lz * one, jz * one, *angles)[:5])
    T, N = (jnp.asarray, numpy.asarray) if backend == "jax" else (torch.tensor, None)
    N = N or (lambda a: a.numpy())
    for fam in (aAI, pickle.loads(pickle.dumps(aAI))):
        aAS = actionAngleStaeckel.from_inverse(fam)
        for method in (aAS, aAS.actionsFreqs):
            ref = numpy.array(method(*x))
            out = numpy.array([N(q) for q in method(*[T(q) for q in x])])
            numpy.testing.assert_allclose(out, ref, rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_inverse_delta_rule_in_backend(backend):
    # a delta='fit' family's focal-length rule in the backend (the rule of the
    # models of actionAngleStaeckel.from_inverse()): equal to numpy's over the whole
    # range of the energy variable, beyond the grid's energies and |L_z| (held
    # at the edge), and nan for a non-finite energy; its closed-form partials
    # equal numpy's and the backend's autodiff of the value (off the energy
    # range's exact ends, where the one-sided derivative in the energy depends
    # on the round-off of the ends' potential)
    from galpy.actionAngle import actionAngleStaeckelInverse
    from galpy.backend import use
    from galpy.potential import MWPotential2014, evaluatePotentials

    aAI = actionAngleStaeckelInverse(
        pot=MWPotential2014, delta="fit", delta_deg=(1, 1, 1), setup_interp=True,
        Rmin=0.85, Rmax=1.15, Rinf=2.5, nE=4, nLz=4, nI3=4, mm_npt=64,
        progressbar=False,
    )  # fmt: skip
    L = numpy.linspace(aAI._Lzgrid[0], aAI._Lzgrid[-1], 7)
    t = numpy.array([0.0, 1e-12, 0.1, 0.5, 0.9, 1.0 - 1e-12, 1.0, -0.2, 1.2])
    L, t = (a.ravel() for a in numpy.meshgrid(L, t))
    with use("numpy", force=True):
        ed = aAI._delta_edges(L)
        phic, phim = (
            evaluatePotentials(aAI._chart_pot, ed[:, k], 0.0 * L) for k in (0, 1)
        )
    E = phic + t * (phim - phic)
    Lz = numpy.concatenate([L, -L, [0.5 * aAI._Lzgrid[0], 1.5 * aAI._Lzgrid[-1]]])
    E = numpy.concatenate([E, E, [E[3], numpy.nan]])
    f = numpy.linspace(0.0, 1.0, len(E))
    end = numpy.concatenate([(t == 0.0) | (t == 1.0)] * 2 + [[False, False]])
    with use("numpy", force=True):
        ref, dref = aAI._delta_of(E, Lz, f, aAI._delta_edges(Lz), deriv=True)
    if backend == "jax":
        T, N = jnp.asarray, numpy.asarray
    else:
        T, N = torch.tensor, lambda a: a.detach().numpy()
    val, grad = aAI._bk_delta_of(T(E), T(Lz), T(f), deriv=True)
    numpy.testing.assert_allclose(N(val), ref, rtol=1e-12, atol=0.0)
    for g, gref in zip(grad, dref):
        numpy.testing.assert_allclose(N(g)[~end], gref[~end], rtol=0.0, atol=1e-11)
    # (at the points' shape: eager jax reuses the value's compiled ops)
    ok = numpy.isfinite(E) & ~end
    q = [T(a) for a in (numpy.where(ok, E, E[3]), Lz, f)]
    if backend == "jax":
        ad = jax.grad(lambda *a: jnp.sum(aAI._bk_delta_of(*a)), argnums=(0, 1, 2))(*q)
    else:
        for a in q:
            a.requires_grad_(True)
        ad = torch.autograd.grad(aAI._bk_delta_of(*q).sum(), q)
    for g, gref, sign in zip(ad, dref, (1.0, numpy.sign(Lz), 1.0)):
        numpy.testing.assert_allclose(N(g)[ok], (sign * gref)[ok], rtol=0.0, atol=1e-10)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_staeckel_inverse_polish_backend_family():
    # polish=True with a family that was set up on a backend: values from C, as for
    # one that was set up with numpy
    from galpy.actionAngle import actionAngleStaeckelInverse
    from galpy.backend import use
    from galpy.potential import MWPotential2014

    kw = dict(pot=MWPotential2014, delta=0.45, setup_interp=True, progressbar=False)
    kw.update(Rmin=0.7, Rmax=1.5, Rinf=4.0, nE=4, nLz=4, nI3=4, mm_npt=32)
    x = numpy.array([[1.0, 0.1, 1.0, 0.05, 0.1, 1.0], [0.9, -0.1, 1.1, 0.1, 0.05, 2.0]])
    ref = actionAngleStaeckel.from_inverse(
        actionAngleStaeckelInverse(**kw), polish=True
    ).actionsFreqsAngles(*x.T)
    with use("torch", force=True):
        aAI = actionAngleStaeckelInverse(**kw)
    out = actionAngleStaeckel.from_inverse(aAI, polish=True).actionsFreqsAngles(
        *torch.tensor(x.T)
    )
    for o, r in zip(out, ref):
        numpy.testing.assert_allclose(o.numpy(), r, rtol=0.0, atol=1e-10)


@pytest.mark.parametrize(
    "backend,rule",
    [(bk, rule) for bk in BACKENDS for rule in ("const", "fit")],
)
def test_staeckel_inverse_polish_grad(backend, rule):
    # actionAngleStaeckel.from_inverse(, polish=True) on a backend: the family's
    # torus through the point, equal to numpy's, and differentiable in the
    # point (the implicit-function step of the family's map); at a torus
    # inside a cell (at a node, the interpolant's second derivatives jump)
    from galpy.actionAngle import actionAngleStaeckelInverse
    from galpy.potential import MWPotential2014

    kw = dict(pot=MWPotential2014, delta=0.45, setup_interp=True, progressbar=False)
    kw.update(Rmin=0.7, Rmax=1.5, Rinf=4.0, nE=4, nLz=4, nI3=4, mm_npt=32)
    if rule == "fit":
        kw.update(delta="fit", delta_deg=(1, 1, 1))
    aAI = actionAngleStaeckelInverse(**kw)
    jr, jz = 0.5 * (aAI._A_tab[1, 2, 1][:2] + aAI._A_tab[2, 1, 2][:2])
    Lz = 0.5 * (aAI._Lzgrid[1] + aAI._Lzgrid[2])
    x0 = numpy.array([q[0] for q in aAI(jr, Lz, jz, 0.7, 1.0, 2.0)[:5]])
    _inverse_model_grad_check(backend, aAI, x0, polish=True)
    # a point that no torus of the family passes through (unbound): nan
    from galpy.util import galpyWarning

    xp = jnp if backend == "jax" else torch
    xb = xp.asarray(numpy.array([1.0, 0.9, 1.0, 0.0, 2.0, 0.0]))
    aAS = actionAngleStaeckel.from_inverse(aAI, polish=True)
    points = [[xb[i : i + 1] for i in range(6)]]
    if backend == "torch":  # (with derivatives: natively)
        points.append([p.clone().requires_grad_(True) for p in points[0]])
    for point in points:
        with pytest.warns(galpyWarning, match="not on a torus of the inverse"):
            off = aAS.actionsFreqsAngles(*point)
        off = numpy.array([float(o[0]) for o in off])
        assert numpy.all(numpy.isnan(off[[0, 2, 3, 4, 5, 6, 7, 8]])) and off[1] == 1.0
    if backend == "torch":
        # with a point that it holds: that point's torus, the other's nan
        # (the backends' shared code, which eager jax would compile anew)
        unb = numpy.array([1.0, 0.9, 1.0, 0.0, 2.0, 0.0])
        both = [numpy.array([c, u]) for c, u in zip([*x0, 0.0], unb)]
        ref = numpy.array(aAS.actionsFreqsAngles(*[b[:1] for b in both]))[:, 0]
        with pytest.warns(galpyWarning, match="not on a torus of the inverse"):
            mixed = aAS.actionsFreqsAngles(
                *[torch.tensor(b, requires_grad=True) for b in both]
            )
        mixed = numpy.array([o.detach().numpy() for o in mixed])
        numpy.testing.assert_allclose(mixed[:, 0], ref, rtol=0.0, atol=1e-9)
        assert numpy.all(numpy.isnan(mixed[[0, 2, 3, 4, 5, 6, 7, 8], 1]))
    if backend == "jax" and rule == "const":
        # the family's inversion under jit (which tori it holds is then not
        # concrete) equals the eager one
        x = [jnp.asarray(c) for c in aAI(jr, Lz, jz, 0.7, 1.0, 2.0)[:6]]
        # (and values without C are those with it)
        for o, r in zip(aAS(*x[:5], c=False), aAS(*x[:5])):
            numpy.testing.assert_allclose(o, r, rtol=0.0, atol=1e-9)
        start = aAS._actionsFreqsAngles(*x, _direct=True)
        inv = lambda *a: aAI._bk_invert_family(jnp, *a)  # noqa: E731
        numpy.testing.assert_allclose(
            numpy.asarray(jax.jit(inv)(*x, start[0], start[2])),
            numpy.asarray(inv(*x, start[0], start[2])),
            rtol=0.0,
            atol=1e-12,
        )

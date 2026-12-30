###############################################################################
# test_backend_staeckel_angle_grad.py: c=True C-native Staeckel ANGLE gradients
# (#131 PR-B). actionsFreqsAngles with a jax/torch input now returns
# differentiable angle{r,phi,z} via the fused C angle Jacobian (N,3,5): the
# angle rows compose PR-A's action Hessians (dOmega/dcoord, d(dI3dJ)/dcoord)
# through the same dP/dcoord chain, PLUS the angle-specific current-position
# boundary term [f(ux)/sqrt(S(ux))]*dux/dcoord over the partial integrals.
# phi enters analytically (d(angle_phi)/dphi == 1). First-order only. numpy path
# byte-identical. Mirrors test_backend_staeckel_freq_grad.py (the freq grads).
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

from galpy.actionAngle import actionAngleStaeckel
from galpy.potential import KuzminKutuzovStaeckelPotential, MiyamotoNagaiPotential

_MP = MiyamotoNagaiPotential(normalize=1.0, a=0.5, b=0.0375)
_DELTA, _ORDER = 0.45, 10
_AAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True)
# (R,vR,vT,z,vz,phi). Interior orbits are used for grad-vs-FD; the vR0/vz0/z0
# edges are checked for finiteness here and against exact relations in
# test_staeckel_angle_grad_turning_points.
_ORBITS = {
    "generic": (1.0, 0.2, 1.1, 0.1, 0.15, 0.3),
    "eccentric": (1.2, 0.35, 0.85, 0.25, -0.2, -0.7),
    # z<0 exercises the above-panel (vx>pi/2) v-side branch (reflected endpoint
    # pi-vx, dvx_eff=-dvx) -- the one v-branch z>=0 orbits never hit.
    "generic_zneg": (1.0, 0.2, 1.1, -0.1, 0.15, 0.3),
    "eccentric_zneg": (1.2, 0.35, 0.85, -0.25, -0.2, -0.7),
}
_EDGE_ORBITS = {
    "edge_vR0": (1.0, 0.0, 1.1, 0.1, 0.15, 0.3),
    "edge_vz0": (1.0, 0.2, 1.1, 0.1, 0.0, 0.3),
    "edge_z0": (1.0, 0.2, 1.1, 0.0, 0.15, 0.3),
    # small |z| (vx just below pi/2) -> the v-side "high panel" (base=pi/2 regular
    # point) branch of calcAnglePartialDerivV, which the interior/z<0 orbits skip.
    "high_v_panel": (1.0, 0.15, 1.05, 0.01, 0.4, 0.3),
}
# unbound orbit: the Staeckel turning-point solve fails (umin/umax=-9999.99), so the
# C zeroes the angle-Jacobian rows (degenerate guard). Kept out of the value grid --
# the 9999.99 angle sentinel is not phi-remainder-invariant on the backend path.
_DEGEN_ORBIT = (1.0, 3.0, 0.05, 0.0, 3.0, 0.3)


def _wrap(d):
    # unwrap a mod-2pi angle DIFFERENCE onto (-pi,pi] so central FD across the
    # [0,2pi) seam is correct (the wrap has unit derivative a.e., so AD == this).
    while d > numpy.pi:
        d -= 2.0 * numpy.pi
    while d <= -numpy.pi:
        d += 2.0 * numpy.pi
    return d


def _np_angles(orbit):
    out = _AAS.actionsFreqsAngles(*[numpy.array([c]) for c in orbit])
    return float(out[6][0]), float(out[7][0]), float(out[8][0])


_FD_CACHE = {}


def _fd_angle_grad(orbit, eps=1e-6):
    # central FD of the c=True numpy angles over the 6 coords (R,vR,vT,z,vz,phi).
    if orbit in _FD_CACHE:
        return _FD_CACHE[orbit]
    g = [[], [], []]  # d(angle_r,angle_phi,angle_z) over the 6 coords
    for i in range(6):
        up = list(orbit)
        dn = list(orbit)
        up[i] += eps
        dn[i] -= eps
        fu = _np_angles(tuple(up))
        fd = _np_angles(tuple(dn))
        for k in range(3):
            g[k].append(_wrap(fu[k] - fd[k]) / (2.0 * eps))
    _FD_CACHE[orbit] = g
    return g


def _backend_angle_grads(backend, orbit, useu0=False):
    aAS = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True, useu0=useu0)
    if backend == "jax":
        args = [jnp.asarray([x]) for x in orbit]
        return [
            [
                float(g[0])
                for g in jax.grad(
                    lambda *a: jnp.sum(aAS.actionsFreqsAngles(*a)[6 + k]),
                    argnums=(0, 1, 2, 3, 4, 5),
                )(*args)
            ]
            for k in range(3)
        ]
    args = [torch.tensor([x], requires_grad=True) for x in orbit]
    out = aAS.actionsFreqsAngles(*args)
    # allow_unused: angle_r/angle_z do not depend on phi (the 6th input), so its
    # grad is legitimately None -> 0 (jax returns 0 for such; torch needs this).
    return [
        [
            float(g[0]) if g is not None else 0.0
            for g in torch.autograd.grad(
                out[6 + k].sum(), args, retain_graph=True, allow_unused=True
            )
        ]
        for k in range(3)
    ]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit", list(_ORBITS))
def test_staeckel_angle_grad_vs_fd(backend, orbit):
    # d(angle{r,phi,z})/d(R,vR,vT,z,vz,phi) via c=True backend AD vs numpy central
    # FD, on interior orbits. Residual is the GL-vs-fixed_quad quadrature + FD
    # floor; pre-#131-PR-B the angles were stop_gradient'd (NO gradient).
    coords = _ORBITS[orbit]
    fd = _fd_angle_grad(coords)
    g = _backend_angle_grads(backend, coords)
    for k in range(3):
        numpy.testing.assert_allclose(g[k], fd[k], rtol=3e-3, atol=3e-5)
        assert numpy.all(numpy.isfinite(g[k]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_angle_value_c_true_matches_numpy(backend):
    # the c=True backend angle VALUES equal the numpy c=True values (same C path)
    arr = jnp.asarray if backend == "jax" else (lambda x: torch.tensor(x))
    for orbit in list(_ORBITS.values()) + list(_EDGE_ORBITS.values()):
        ref = _np_angles(orbit)
        out = _AAS.actionsFreqsAngles(*[arr([x]) for x in orbit])
        got = [float(out[6 + k][0]) for k in range(3)]
        numpy.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_angle_phi_dphi_is_one(backend):
    # angle_phi = raw(R..vz) + phi (mod 2pi) -> d(angle_phi)/dphi == 1 exactly,
    # and no other angle depends on phi.
    for orbit in _ORBITS.values():
        g = _backend_angle_grads(backend, orbit)
        # g[1] = d(angle_phi)/d(coords); phi is the 6th coord (index 5)
        numpy.testing.assert_allclose(g[1][5], 1.0, rtol=1e-10, atol=1e-10)
        # angle_r, angle_z do not depend on phi
        numpy.testing.assert_allclose(g[0][5], 0.0, atol=1e-10)
        numpy.testing.assert_allclose(g[2][5], 0.0, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("orbit", list(_EDGE_ORBITS))
def test_staeckel_angle_grad_finite_edges(backend, orbit):
    # near-turning-point edge orbits (vR=0/vz=0/z=0): the angle grad must be
    # FINITE
    g = _backend_angle_grads(backend, _EDGE_ORBITS[orbit])
    for k in range(3):
        assert numpy.all(numpy.isfinite(g[k])), f"non-finite angle grad row {k}"


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_angle_grad_degenerate(backend):
    # unbound orbit -> Staeckel turning-point solve fails -> the C degenerate guard
    # zeroes the freq+angle Jacobian rows. The grad must be FINITE (not NaN/inf).
    g = _backend_angle_grads(backend, _DEGEN_ORBIT)
    for k in range(3):
        assert numpy.all(numpy.isfinite(g[k])), f"non-finite grad row {k}"


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_angle_grad_useu0(backend):
    # useu0=True: the reference u0=calcu0(E,Lz) is coordinate-dependent, so the C
    # Jacobian adds the du0/dx term. The FD reference must use the SAME useu0
    # numpy path (angles are gauge-invariant only up to the u0 quadrature offset).
    coords = _ORBITS["generic"]
    eps = 1e-6
    aASU = actionAngleStaeckel(pot=_MP, delta=_DELTA, c=True, useu0=True)
    fd = [[], [], []]
    for i in range(6):
        up = list(coords)
        dn = list(coords)
        up[i] += eps
        dn[i] -= eps
        fu = aASU.actionsFreqsAngles(*[numpy.array([c]) for c in up])
        fdn = aASU.actionsFreqsAngles(*[numpy.array([c]) for c in dn])
        for k in range(3):
            fd[k].append(
                _wrap(float(fu[6 + k][0]) - float(fdn[6 + k][0])) / (2.0 * eps)
            )
    g = _backend_angle_grads(backend, coords, useu0=True)
    for k in range(3):
        numpy.testing.assert_allclose(g[k], fd[k], rtol=3e-3, atol=3e-5)


# Orbits at a turning point in u, in v, in both, in the plane, and next to these
_TURNING = {
    "vR0": (1.007, 0.0, 0.96, 0.1, 0.05, 1.4),
    "apocenter": (1.007, 0.0, 0.8, 0.1, 0.0, 1.4),
    "pericenter": (0.8, 0.0, 1.25, -0.05, 0.0, 0.3),
    "z0": (1.007, 0.1, 0.96, 0.0, 0.05, 1.4),
    "z0_down": (1.007, -0.1, 0.96, 0.0, -0.05, 1.4),
    "z0_vR0": (1.007, 0.0, 0.9, 0.0, 0.1, 1.4),
    "near": (1.007, 1e-7, 0.8, -0.1, -1e-7, 1.4),
    "near_pericenter": (0.8, -1e-5, 1.25, 0.05, 1e-5, 0.3),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("c", [True, False])
def test_staeckel_angle_grad_turning_points(backend, c):
    # In a Staeckel potential, (J, angle) are canonical: the Jacobian with respect
    # to (R, phi, z, vR, Lz, vz) is symplectic, at each point of the orbit
    pot = KuzminKutuzovStaeckelPotential(normalize=1.0, ac=5.0, Delta=_DELTA)
    aA = actionAngleStaeckel(pot=pot, delta=_DELTA, c=c)
    w = numpy.array(list(_TURNING.values()))
    if backend == "jax":
        out, vjp = jax.vjp(
            lambda *a: jnp.stack(aA.actionsFreqsAngles(*a)), *map(jnp.array, w.T)
        )
        rows = [vjp(jnp.zeros_like(out).at[i].set(1.0)) for i in range(9)]
        jac = numpy.array(rows)
    else:
        x = [torch.tensor(a, requires_grad=True) for a in w.T]
        out = aA.actionsFreqsAngles(*x)
        rows = [
            torch.autograd.grad(o.sum(), x, retain_graph=True, allow_unused=True)
            for o in out
        ]
        jac = numpy.array(
            [
                [numpy.zeros(len(w)) if g is None else g.detach().numpy() for g in r]
                for r in rows
            ]
        )
    unit = numpy.block(
        [[numpy.zeros((3, 3)), numpy.eye(3)], [-numpy.eye(3), numpy.zeros((3, 3))]]
    )
    for ii, name in enumerate(_TURNING):
        R, vT = w[ii, 0], w[ii, 2]
        # rows (angler, anglephi, anglez, jr, Lz, jz); columns R, vR, vT, z, vz, phi
        M = jac[[6, 7, 8, 0, 1, 2], :, ii]
        # at fixed Lz instead of vT
        M = numpy.stack(
            [M[:, 0] - M[:, 2] * vT / R, M[:, 5], M[:, 3], M[:, 1], M[:, 2] / R, M[:, 4]],
            axis=1,
        )  # fmt: skip
        numpy.testing.assert_allclose(
            M.T @ unit @ M, unit, atol=1e-6, err_msg=f"{name}, c={c}"
        )

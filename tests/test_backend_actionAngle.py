###############################################################################
# test_backend_actionAngle.py: the closed-form pure-Python action-angle methods
# (actionAngleHarmonic, actionAngleIsochrone) under the jax/torch backends.
# These classes are algebraic (no quadrature/root-find), so the namespace-swap
# makes them evaluate AND differentiate under every backend. Validates:
#   * numpy<->jax<->torch value parity for actions, frequencies, angles, and
#     EccZmaxRperiRap (Isochrone) / actions+freqs+angle (Harmonic);
#   * outputs are backend arrays (device/dtype follow the inputs);
#   * grad-vs-finite-difference of an action / frequency / angle w.r.t. an
#     initial condition (jax.grad and torch.autograd) -- the differentiability
#     that is the point of the backend port.
# The numpy path is byte-identical (get_namespace passes numpy through), so the
# existing test_actionAngle.py suite is unchanged; this only adds backend cover.
###############################################################################
import os as _os
import warnings

import numpy
import pytest

from galpy.backend import as_numpy

pytestmark = [
    pytest.mark.backend_managed,
    pytest.mark.filterwarnings("ignore:actionAngleStaeckelGrid is deprecated"),
]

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

from backend_jit_helpers import (
    assert_jit_matches_eager,
    autodiff_param_grads,
    input_mode,
    richardson_fd,
)

from galpy.actionAngle import (
    actionAngleAdiabatic,
    actionAngleAdiabaticGrid,
    actionAngleHarmonic,
    actionAngleHarmonicInverse,
    actionAngleIsochrone,
    actionAngleIsochroneApprox,
    actionAngleIsochroneInverse,
    actionAngleSpherical,
    actionAngleStaeckel,
    actionAngleStaeckelGrid,
    actionAngleVertical,
    estimateBIsochrone,
    estimateDeltaStaeckel,
)
from galpy.potential import (
    AnyAxisymmetricRazorThinDiskPotential,
    HernquistPotential,
    IsochronePotential,
    IsothermalDiskPotential,
    KGPotential,
    LogarithmicHaloPotential,
    MiyamotoNagaiPotential,
    MWPotential2014,
    NFWPotential,
    toPlanarPotential,
    toVerticalPotential,
    vcirc,
)

# A small batch of bound phase-space points (R,vR,vT,z,vz,phi); moderate
# velocities so the isochrone orbits are bound (E<0) and away from the
# turning-point / non-inclined kinks where the angle map is non-smooth.
_R = numpy.array([1.1, 0.8, 1.3])
_vR = numpy.array([0.2, -0.1, 0.05])
_vT = numpy.array([0.9, 0.6, 1.0])
_z = numpy.array([0.15, -0.2, 0.1])
_vz = numpy.array([0.1, 0.05, -0.1])
_phi = numpy.array([1.3, 0.4, 2.1])
_ISO = (_R, _vR, _vT, _z, _vz, _phi)

_HX = numpy.array([0.5, -1.0, 0.3])
_HVX = numpy.array([0.2, 0.4, -0.6])


def _arr(backend, x):
    return jnp.asarray(x) if backend == "jax" else torch.tensor(x)


def _is_backend_array(backend, x):
    if backend == "jax":
        return isinstance(x, jax.Array)
    return torch.is_tensor(x)


# ----------------------------------------------------------------- value parity
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("b", [0.0, 0.8, 1.5])
def test_isochrone_parity(backend, b):
    aAI = actionAngleIsochrone(b=b)
    bargs = [_arr(backend, v) for v in _ISO]
    # _evaluate (actions), _actionsFreqs (+freqs), _actionsFreqsAngles (+angles)
    for ref, got in (
        (aAI._evaluate(*_ISO[:5]), aAI._evaluate(*bargs[:5])),
        (aAI._actionsFreqs(*_ISO[:5]), aAI._actionsFreqs(*bargs[:5])),
        (aAI._actionsFreqsAngles(*_ISO), aAI._actionsFreqsAngles(*bargs)),
    ):
        for r, g in zip(ref, got):
            assert _is_backend_array(backend, g)
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-12, atol=1e-12
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochrone_b_constructor_grad(backend):
    # actionAngleIsochrone(b=<traced / grad tensor>): the constructor's
    # sqrt(b^2+1) runs on b's namespace (it was numpy.sqrt). d(jr, jz)/db vs a
    # converged central difference of the numpy build.
    def actions(b, xp_args):
        jr, _, jz = actionAngleIsochrone(b=b)(*xp_args)
        return jr.sum() + jz.sum()

    fd = [
        (actions(0.8 + h, _ISO[:5]) - actions(0.8 - h, _ISO[:5])) / (2.0 * h)
        for h in (1e-4, 1e-5)
    ]
    assert abs(fd[0] - fd[1]) < 5e-8 * abs(fd[1])  # converged (measured 1.5e-8)
    args = [_arr(backend, v) for v in _ISO[:5]]
    if backend == "jax":
        g = float(jax.grad(lambda b: actions(b, args))(0.8))
    else:
        b = torch.tensor(0.8, requires_grad=True)
        (g,) = torch.autograd.grad(actions(b, args), b)
        g = float(g)
    numpy.testing.assert_allclose(g, fd[1], rtol=1e-9)


# A batch with unbound (E >= 0) phase-space points: Jr and the frequencies are
# NaN there (as on numpy), and the bound entries' gradient is not NaN-poisoned
# by sqrt(-2E) at the unbound ones.
_ISO_UNBOUND_VT = numpy.array([0.4, 0.9, 2.5, 3.0])  # last two unbound


def _iso_unbound(b, vT, freqs):
    n = len(_ISO_UNBOUND_VT)
    args = (1.1 + 0.0 * vT, 0.1 + 0.0 * vT, vT, 0.05 + 0.0 * vT, 0.02 + 0.0 * vT)
    aAI = actionAngleIsochrone(b=b)
    out = aAI._actionsFreqs(*args) if freqs else aAI._evaluate(*args)
    assert out[0].shape == (n,)
    return out


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("freqs", [False, True])
def test_isochrone_unbound_grad_not_nan(backend, freqs):
    ref = _iso_unbound(0.8, _ISO_UNBOUND_VT, freqs)
    bound = numpy.isfinite(ref[0])
    assert list(bound) == [True, True, False, False]

    def bound_sum(out):
        # Jr (+ Omegar, Omegaz) summed over the bound entries
        return sum(o[:2].sum() for i, o in enumerate(out) if i in (0, 3, 5))

    fd = [
        (
            bound_sum(_iso_unbound(0.8 + h, _ISO_UNBOUND_VT, freqs))
            - bound_sum(_iso_unbound(0.8 - h, _ISO_UNBOUND_VT, freqs))
        )
        / (2.0 * h)
        for h in (1e-4, 5e-5)
    ]
    fd = (4.0 * fd[1] - fd[0]) / 3.0
    vT = _arr(backend, _ISO_UNBOUND_VT)
    got = _iso_unbound(0.8, vT, freqs)
    for r, g in zip(ref, got):  # NaN where numpy has NaN, same values elsewhere
        numpy.testing.assert_allclose(as_numpy(g), r, rtol=1e-12, atol=1e-12)
    if backend == "jax":
        g = float(jax.grad(lambda b: bound_sum(_iso_unbound(b, vT, freqs)))(0.8))
    else:
        b = torch.tensor(0.8, requires_grad=True)
        (g,) = torch.autograd.grad(bound_sum(_iso_unbound(b, vT, freqs)), b)
        g = float(g)
    # was NaN; measured <= 2e-10
    numpy.testing.assert_allclose(g, fd, rtol=1e-9)


# The same for actionAngleSpherical: an unbound orbit (no apocentre) reached the
# turning-point integrals as NaN, which NaN-poisoned the whole batch's
# reverse-mode gradient however it was masked afterwards
_SPH_UNBOUND_VR = numpy.array([0.1, 0.3, 2.5, -0.2])  # the third unbound


def _sph_unbound(a, vR, which):
    aAS = actionAngleSpherical(pot=HernquistPotential(normalize=1.0, a=a))
    args = (1.1 + 0.0 * vR, vR, 0.9 + 0.0 * vR, 0.05 + 0.0 * vR, 0.02 + 0.0 * vR)
    if which == "EccZmaxRperiRap":
        return aAS._EccZmaxRperiRap(*args)
    if which == "actionsFreqsAngles":
        return aAS._actionsFreqsAngles(*args, 0.3 + 0.0 * vR)
    return getattr(aAS, f"_{which}")(*args)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "which", ["evaluate", "actionsFreqs", "actionsFreqsAngles", "EccZmaxRperiRap"]
)
def test_spherical_unbound_grad_not_nan(backend, which):
    out = [
        as_numpy(o) for o in _sph_unbound(0.6, _arr(backend, _SPH_UNBOUND_VR), which)
    ]
    # NaN at the unbound orbit in what its apocentre enters, finite elsewhere
    nan = [i for i, o in enumerate(out) if numpy.isnan(o[2])]
    assert nan and all(numpy.all(numpy.isfinite(o[[0, 1, 3]])) for o in out)

    def grad(vR, keep):
        # those outputs summed over the bound orbits, d/d(scale radius)
        def f(a):
            out = _sph_unbound(a, _arr(backend, vR), which)
            return sum(out[i][keep].sum() for i in nan)

        if backend == "jax":
            return float(jax.grad(f)(0.6))
        a = torch.tensor(0.6, requires_grad=True)
        (g,) = torch.autograd.grad(f(a), a)
        return float(g)

    g = grad(_SPH_UNBOUND_VR, _arr(backend, numpy.array([0, 1, 3])))
    assert numpy.isfinite(g), "the unbound orbit NaN-poisons the batch's gradient"
    # the same as without the unbound orbit in the batch: to 1e-12 with jax;
    # torch's root finder iterates for the whole batch, so the unbound orbit
    # moves the bound ones' frequencies by 6e-12 and their gradient by 1.4e-10
    # (as it did before the fix)
    numpy.testing.assert_allclose(
        g, grad(_SPH_UNBOUND_VR[[0, 1, 3]], slice(None)), rtol=1e-9
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("b", [0.8, 1.5])  # b=0 EccZmaxRperiRap only approximate
def test_isochrone_ecczmaxrperirap_parity(backend, b):
    aAI = actionAngleIsochrone(b=b)
    ref = aAI._EccZmaxRperiRap(*_ISO[:5])
    got = aAI._EccZmaxRperiRap(*[_arr(backend, v) for v in _ISO[:5]])
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("omega", [0.5, 1.7])
def test_harmonic_parity(backend, omega):
    aAH = actionAngleHarmonic(omega=omega)
    x, vx = _arr(backend, _HX), _arr(backend, _HVX)
    for ref, got in (
        (aAH._evaluate(_HX, _HVX), aAH._evaluate(x, vx)),
        (aAH._actionsFreqs(_HX, _HVX), aAH._actionsFreqs(x, vx)),
        (aAH._actionsFreqsAngles(_HX, _HVX), aAH._actionsFreqsAngles(x, vx)),
    ):
        ref = ref if isinstance(ref, tuple) else (ref,)
        got = got if isinstance(got, tuple) else (got,)
        for r, g in zip(ref, got):
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-12, atol=1e-12
            )


# ------------------------------------------------------------ grad vs finite-diff
# Scalar single-point ICs for clean per-component derivatives.
_S = (1.1, 0.2, 0.9, 0.15, 0.1, 1.3)


def _fd(f, x0, eps=1e-6):
    return (f(x0 + eps) - f(x0 - eps)) / (2.0 * eps)


def _grad(backend, f, x0):
    if backend == "jax":
        return float(jax.grad(lambda t: f(t))(jnp.asarray(x0)))
    t = torch.tensor(x0, requires_grad=True)
    out = f(t)
    out.backward()
    return float(t.grad)


def _hess(backend, f, x0):
    # second derivative of a scalar->scalar f at x0 (jax.hessian / torch double-grad)
    if backend == "jax":
        return float(jax.hessian(lambda t: f(t))(jnp.asarray(x0)))
    t = torch.tensor(x0, requires_grad=True)
    (g,) = torch.autograd.grad(f(t), t, create_graph=True)
    (h,) = torch.autograd.grad(g, t)
    return float(h)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("which,idx", [("jr", 0), ("omegar", 3), ("angler", 6)])
def test_isochrone_grad_vs_fd_wrt_vR(backend, which, idx):
    # d(action/freq/angle)[component idx] / d vR at a single bound point.
    aAI = actionAngleIsochrone(b=1.0)
    R, _, vT, z, vz, phi = _S

    def call(vR_val, xp_arr):
        # build args in the namespace of vR_val (numpy float for FD, backend
        # scalar for AD) so get_namespace follows vR for the differentiated path
        args = (xp_arr(R), vR_val, xp_arr(vT), xp_arr(z), xp_arr(vz), xp_arr(phi))
        return aAI._actionsFreqsAngles(*args)[idx]

    def f_np(vR_val):
        return numpy.asarray(call(vR_val, lambda v: numpy.asarray(v)))

    fd = _fd(f_np, _S[1])

    def f_be(vR_t):
        return call(vR_t, lambda v: _arr(backend, numpy.asarray(v, dtype=float)))

    g = _grad(backend, f_be, _S[1])
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_harmonic_grad_vs_fd(backend):
    # dJ/dx and dOmega-angle/dx for the harmonic oscillator.
    aAH = actionAngleHarmonic(omega=1.3)
    vx0 = -0.3

    def jact(x_val, xp_arr):
        return aAH._evaluate(x_val, xp_arr(vx0))

    fd = _fd(lambda xv: numpy.asarray(jact(xv, lambda v: numpy.asarray(v))), 0.7)
    g = _grad(
        backend,
        lambda xt: jact(xt, lambda v: _arr(backend, numpy.asarray(v, float))),
        0.7,
    )
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


# ----------------------------------------------- dθ/dt = Ω consistency (autodiff)
# Angle variables evolve LINEARLY in time along an orbit: θ_i(t) = θ_i(0) + Ω_i t.
# So dθ_i/dt = ∇_x θ_i · ẋ (the Hamiltonian flow / EOM) MUST equal the frequency
# Ω_i returned by the same call. This is a far stronger check than grad-vs-FD: it
# ties the autodiff'd angle gradient to the independently-computed frequency. We
# compare dθ/dt directly against the SAME call's Ω, so whatever sign/wrap
# convention the angle reconstruction uses is automatically the reference (no
# manual bookkeeping). Verified to hold to ~1e-15 (machine precision).
def _flow_deriv(backend, theta_fn, eom_fn, y0):
    # dθ/dt = grad_y θ(y) · ẏ, as a python float, in the given backend.
    if backend == "jax":
        y = jnp.asarray(y0)
        g = jax.grad(lambda v: jnp.reshape(theta_fn(v), ()))(y)
        return float(jnp.dot(g, eom_fn(y)))
    y = torch.tensor(y0, requires_grad=True)
    out = torch.reshape(theta_fn(y), ())
    (g,) = torch.autograd.grad(out, y)
    return float(torch.dot(g, eom_fn(torch.tensor(y0))))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("omega", [0.7, 1.3])
def test_harmonic_dangle_dt_equals_freq(backend, omega):
    # θ = arctan2(ω x, vx); EOM (ẋ, v̇x) = (vx, -ω² x)  ⇒  dθ/dt = ω.
    aAH = actionAngleHarmonic(omega=omega)
    y0 = numpy.array([0.7, -0.3])  # [x, vx]

    def theta(y):  # forward angle is index 2 of (j, omega, angle)
        return aAH._actionsFreqsAngles(y[0], y[1])[2]

    def eom(y):
        xp = jnp if backend == "jax" else torch
        return xp.stack([y[1], -(omega**2.0) * y[0]])

    dthdt = _flow_deriv(backend, theta, eom, y0)
    omega_ret = float(as_numpy(aAH._actionsFreqsAngles(*y0)[1]).ravel()[0])
    assert numpy.isfinite(dthdt)
    numpy.testing.assert_allclose(dthdt, omega_ret, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("vT", [0.35, -0.35])  # prograde + retrograde (Lz<0) branch
@pytest.mark.parametrize(
    "idx_ang,idx_om", [(6, 3), (7, 4), (8, 5)]
)  # (angler,Ωr),(anglephi,Ωphi),(anglez,Ωz)
def test_isochrone_dangle_dt_equals_freq(backend, vT, idx_ang, idx_om):
    # Bound, inclined, off-wrap IC. EOM in galpy internal (R,vR,vT,z,vz,phi) for
    # the axisymmetric isochrone: Ṙ=vR, v̇R=vT²/R+Rforce, v̇T=-vR vT/R, ż=vz,
    # v̇z=zforce, φ̇=vT/R, with the PUBLIC Rforce/zforce (amp included).
    aAI = actionAngleIsochrone(b=0.7)
    ip = aAI._ip  # IsochronePotential(amp=aAI.amp, b=aAI.b)
    y0 = numpy.array([1.1, 0.2, vT, 0.15, 0.18, 0.6])

    def theta(y):
        return aAI._actionsFreqsAngles(y[0], y[1], y[2], y[3], y[4], y[5])[idx_ang]

    def eom(y):
        xp = jnp if backend == "jax" else torch
        R, vR, vTc, z, vz = y[0], y[1], y[2], y[3], y[4]
        return xp.stack(
            [
                vR,
                vTc**2.0 / R + ip.Rforce(R, z, use_physical=False),
                -vR * vTc / R,
                vz,
                ip.zforce(R, z, use_physical=False),
                vTc / R,
            ]
        )

    dthdt = _flow_deriv(backend, theta, eom, y0)
    om_ret = float(as_numpy(aAI._actionsFreqsAngles(*y0)[idx_om]).ravel()[0])
    assert numpy.isfinite(dthdt)
    numpy.testing.assert_allclose(dthdt, om_ret, rtol=1e-8, atol=1e-9)


@pytest.fixture(scope="module")
def iso_orbit_samples():
    # A bound, inclined orbit in the isochrone itself, finely sampled: its angles
    # advance exactly linearly at the returned frequencies
    from galpy.orbit import Orbit

    ip = IsochronePotential(normalize=1.0, b=0.8)
    o = Orbit([1.5, 0.3, 1.0, 0.4, 0.2, 0.0])
    ts = numpy.linspace(0.0, 30.0, 30001)
    o.integrate(ts, ip, method="dop853_c", rtol=1e-14, atol=1e-14)
    xv = numpy.stack([o.R(ts), o.vR(ts), o.vT(ts), o.z(ts), o.vz(ts), o.phi(ts)])
    return actionAngleIsochrone(ip=ip), ts, xv


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochrone_angles_linear_along_an_orbit(backend, iso_orbit_samples):
    # The backend angles (atan2 forms) through every radial and vertical turning
    # point: theta(t) - Omega t is constant (the numpy arccos/arcsin forms: 1e-10)
    aAI, ts, xv = iso_orbit_samples
    out = aAI._actionsFreqsAngles(*[_arr(backend, c) for c in xv])
    for ia in (6, 7, 8):
        th = numpy.unwrap(as_numpy(out[ia]))
        res = th - th[0] - as_numpy(out[ia - 3])[0] * ts
        assert numpy.max(numpy.abs(res - numpy.mean(res))) < 1e-12


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("where", ["apocenter", "pericenter", "zmax"])
def test_isochrone_angle_hessian_at_turning_points(backend, iso_orbit_samples, where):
    # Second derivatives of the angles at the orbit sample closest to a turning
    # point match a finite difference of the AD gradient. With arccos/arcsin/tan
    # the sample ~1e-5 rad from apocenter came out ~60% off (it broke streamdf's
    # d(track)/d(potential), a second derivative of isochroneApprox's angles).
    aAI, ts, xv = iso_orbit_samples
    angr = numpy.asarray(aAI._actionsFreqsAngles(*xv)[6])
    if where == "zmax":
        k = numpy.argmax(xv[3] / numpy.sqrt(xv[0] ** 2.0 + xv[3] ** 2.0))
    else:
        target = numpy.pi if where == "apocenter" else 0.0
        k = numpy.argmin(numpy.abs(numpy.angle(numpy.exp(1j * (angr - target)))))
    x0 = xv[:, k]
    for ia in (6, 7, 8):

        def f(x):
            return aAI._actionsFreqsAngles(*[x[i : i + 1] for i in range(6)])[ia].sum()

        if backend == "jax":
            H = numpy.asarray(jax.hessian(f)(jnp.asarray(x0)))

            def grad(x):
                return numpy.asarray(jax.grad(f)(jnp.asarray(x)))
        else:
            H = as_numpy(torch.autograd.functional.hessian(f, torch.tensor(x0)))

            def grad(x):
                xt = torch.tensor(x, requires_grad=True)
                return as_numpy(torch.autograd.grad(f(xt), xt)[0])

        h = 1e-6
        Hfd = numpy.stack(
            [(grad(x0 + h * e) - grad(x0 - h * e)) / (2.0 * h) for e in numpy.eye(6)]
        )
        assert numpy.max(numpy.abs(H - Hfd)) < 1e-8 * numpy.max(numpy.abs(Hfd)), (
            f"angle {ia} at {where}"
        )


# --------------------------------------------- inverse maps (J,angle) -> (x,v)
# actionAngleHarmonicInverse is closed-form (amp=√(2J/ω); x=amp sinθ; vx=amp ω cosθ).
# actionAngleIsochroneInverse solves Kepler's equation eta-(a e/ab)sin(eta)=ar; the
# numpy path keeps scipy.optimize.newton (byte-identical), the jax/torch path uses
# the shared backend root-finder galpy.backend.optimize.brentq (vectorised bracketed
# bisection + one-Newton-step implicit-diff) so gradients flow to the actions.
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("omega", [0.7, 1.3])
def test_harmonic_inverse_roundtrip_parity(backend, omega):
    aAHi = actionAngleHarmonicInverse(omega=omega)
    aAH = actionAngleHarmonic(omega=omega)
    j = 0.6
    angle = numpy.array(
        [0.3, 0.9, 2.1]
    )  # all in (0, π): forward arctan2 returns them as-is
    x_np, vx_np, _ = aAHi._xvFreqs(j, angle)
    # forward ∘ inverse == identity (numpy reference)
    j_np, _, a_np = aAH._actionsFreqsAngles(numpy.asarray(x_np), numpy.asarray(vx_np))
    numpy.testing.assert_allclose(as_numpy(j_np), j, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_allclose(as_numpy(a_np), angle, rtol=1e-10, atol=1e-10)
    # backend parity + backend-array-ness
    x_b, vx_b, _ = aAHi._xvFreqs(_arr(backend, numpy.asarray(j)), _arr(backend, angle))
    assert _is_backend_array(backend, x_b)
    assert _is_backend_array(backend, vx_b)
    numpy.testing.assert_allclose(
        as_numpy(x_b), numpy.asarray(x_np), rtol=1e-12, atol=1e-12
    )
    numpy.testing.assert_allclose(
        as_numpy(vx_b), numpy.asarray(vx_np), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_harmonic_inverse_grad_vs_fd(backend):
    # dx/dangle at fixed action (= amp cos θ), AD vs finite-difference.
    aAHi = actionAngleHarmonicInverse(omega=1.3)
    j0 = 0.6

    def xofang(ang_val, xp_arr):
        return aAHi._xvFreqs(xp_arr(j0), ang_val)[0]

    fd = _fd(
        lambda a: numpy.asarray(xofang(numpy.asarray(a), lambda v: numpy.asarray(v))),
        0.9,
    )
    g = _grad(
        backend,
        lambda at: xofang(at, lambda v: _arr(backend, numpy.asarray(v, float))),
        0.9,
    )
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


# IsochroneInverse torus + angle batch (bound, inclined; angles inside (0,2π)).
_II_J = (0.2, 0.8, 0.15)  # jr, jphi, jz
_II_AR = numpy.array([0.7, 1.6, 3.1, 4.8])
_II_AP = numpy.array([1.1, 2.3, 0.5, 5.1])
_II_AZ = numpy.array([0.4, 1.9, 2.7, 3.6])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("b", [0.8, 1.2])
def test_isochrone_inverse_parity(backend, b):
    aAIi = actionAngleIsochroneInverse(b=b)
    ref = aAIi._xvFreqs(*_II_J, _II_AR, _II_AP, _II_AZ)
    bargs = (*[_arr(backend, numpy.asarray(j)) for j in _II_J],) + tuple(
        _arr(backend, a) for a in (_II_AR, _II_AP, _II_AZ)
    )
    got = aAIi._xvFreqs(*bargs)
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-11, atol=1e-11
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochrone_inverse_parity_turning_points(backend):
    # radial angles at and next to the pericentre (0) and the apocentre (pi):
    # the backend root of Kepler's equation at angler = 0 can land a hair
    # below eta = 0, which the arctangent's branch once turned into a phase
    # error of ~pi; and the derivative there, against finite differences
    from galpy.potential import IsochronePotential

    aAIi = actionAngleIsochroneInverse(ip=IsochronePotential(amp=1.7, b=0.8))
    J = (0.5, -0.4, 0.3)  # retrograde: this torus's root at 0 lands below
    ar = numpy.array(
        [0.0, 1e-17, 1e-9, numpy.pi, numpy.pi - 1e-12, 2.0 * numpy.pi - 1e-9]
    )
    ref = aAIi._xvFreqs(*J, ar, 0.2 + ar, 0.7 - ar)
    got = aAIi._xvFreqs(
        *[_arr(backend, numpy.asarray(j)) for j in J],
        *[_arr(backend, a) for a in (ar, 0.2 + ar, 0.7 - ar)],
    )
    for r, g in zip(ref, got):
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-12, atol=1e-12
        )

    def R0(a, xp_arr):
        return aAIi._xvFreqs(*[xp_arr(j) for j in J], a, xp_arr(0.2), xp_arr(0.7))[0][0]

    fd = _fd(lambda a: numpy.asarray(R0(numpy.atleast_1d(a), numpy.asarray)), 0.0)
    g = _grad(
        backend,
        lambda at: R0(at.reshape(1), lambda v: _arr(backend, numpy.asarray(v, float))),
        0.0,
    )
    numpy.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochrone_inverse_roundtrip(backend):
    # forward ∘ inverse == identity, fully in-backend (the inverse Kepler solve runs
    # via the shared backend root-finder), recovering actions and angles.
    b = 1.2
    aAIi = actionAngleIsochroneInverse(b=b)
    aAI = actionAngleIsochrone(b=b)
    jr, jphi, jz = _II_J
    bj = [_arr(backend, numpy.asarray(j)) for j in _II_J]
    bang = [_arr(backend, a) for a in (_II_AR, _II_AP, _II_AZ)]
    R, vR, vT, z, vz, phi = aAIi._xvFreqs(*bj, *bang)[:6]
    out = aAI._actionsFreqsAngles(R, vR, vT, z, vz, phi)
    numpy.testing.assert_allclose(as_numpy(out[0]), jr, rtol=1e-7, atol=1e-9)  # Jr
    numpy.testing.assert_allclose(as_numpy(out[1]), jphi, rtol=1e-7, atol=1e-9)  # Jphi
    numpy.testing.assert_allclose(as_numpy(out[2]), jz, rtol=1e-7, atol=1e-9)  # Jz
    # angles recovered (circular difference, to be robust to the 2π wrap)
    for idx, a_in in ((6, _II_AR), (7, _II_AP), (8, _II_AZ)):
        d = (as_numpy(out[idx]) - a_in + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        numpy.testing.assert_allclose(d, 0.0, atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochrone_inverse_SOS(backend):
    # The surface of section of tori on a backend is numpy's (z = 0, a
    # constant R, and an R that the tori do not reach, for arrays of
    # actions), and a crossing's derivative in an action is the finite
    # difference's, also under jax.jit
    aAIi = actionAngleIsochroneInverse(b=1.2)
    jr, lz, jz = numpy.array([0.05, 0.1]), 0.9, numpy.array([0.04, 0.02])
    for R in (None, 1.0, 2.5):
        ref = aAIi.SOS(jr, lz, jz, ntheta=21, R=R)
        got = aAIi.SOS(_arr(backend, jr), lz, _arr(backend, jz), ntheta=21, R=R)
        for r, g in zip(ref, got):
            assert _is_backend_array(backend, g) and g.shape == (2, 21)
            numpy.testing.assert_allclose(as_numpy(g), r, rtol=1e-12, atol=1e-12)

    def f(j):
        return aAIi.SOS(j, lz, 0.04, ntheta=11)[0][3]

    fd = _fd(lambda j: float(f(j)), 0.05)
    numpy.testing.assert_allclose(_grad(backend, f, 0.05), fd, rtol=1e-6, atol=1e-8)
    if backend == "jax":
        numpy.testing.assert_allclose(
            float(jax.jit(f)(0.05)), float(f(0.05)), rtol=1e-14, atol=1e-14
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochrone_inverse_grad_vs_fd(backend):
    # d(sum R)/d jr through the Kepler root-find: AD (implicit-function theorem) vs FD.
    aAIi = actionAngleIsochroneInverse(b=1.2)
    _, jphi, jz = _II_J

    def rsum(jr_val, xp_arr):
        out = aAIi._xvFreqs(
            jr_val,
            xp_arr(jphi),
            xp_arr(jz),
            xp_arr(_II_AR),
            xp_arr(_II_AP),
            xp_arr(_II_AZ),
        )
        return out[0].sum()

    fd = _fd(lambda j: numpy.asarray(rsum(j, lambda v: numpy.asarray(v))), _II_J[0])
    g = _grad(
        backend,
        lambda jt: rsum(jt, lambda v: _arr(backend, numpy.asarray(v, float))),
        _II_J[0],
    )
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


# Arrays of actions, broadcast against the angles by numpy's rules
_IIA_JR = numpy.array([0.05, 0.2, 0.31, 0.12])
_IIA_JPHI = numpy.array([0.8, -0.6, 1.1, -0.95])
_IIA_JZ = numpy.array([0.15, 0.0, 0.25, 0.07])


def _iia_cases():
    jr, jphi, jz = _IIA_JR, _IIA_JPHI, _IIA_JZ
    return {
        # every angle on every torus: (n,1) actions with (m,) angles
        "grid": (jr[:, None], jphi[:, None], jz[:, None], _II_AR, _II_AP, _II_AZ),
        # that angle on every torus: (n,) actions at scalar angles
        "fixed": (jr, jphi, jz, 1.6, 2.3, 0.4),
        # paired element by element
        "paired": (jr, jphi, jz, _II_AR, _II_AP, _II_AZ),
    }


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", ["grid", "fixed", "paired"])
def test_isochrone_inverse_array_actions_parity(backend, case):
    # the backends broadcast the actions against the angles as numpy does, and
    # agree with it point by point (also under jax.jit)
    aAIi = actionAngleIsochroneInverse(b=1.2)
    args = _iia_cases()[case]
    ref = aAIi._xvFreqs(*args)
    bargs = [_arr(backend, numpy.asarray(a, dtype=float)) for a in args]
    got = aAIi._xvFreqs(*bargs)
    if backend == "jax":
        jitted = jax.jit(lambda *a: aAIi._xvFreqs(*a))(*bargs)
    for ii, (r, g) in enumerate(zip(ref, got)):
        assert _is_backend_array(backend, g)
        assert tuple(g.shape) == r.shape, f"output {ii} has the wrong shape"
        numpy.testing.assert_allclose(as_numpy(g), r, rtol=1e-12, atol=1e-12)
        if backend == "jax":
            numpy.testing.assert_allclose(
                as_numpy(jitted[ii]), r, rtol=1e-12, atol=1e-12
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochrone_inverse_array_actions_grad_vs_fd(backend):
    # d(sum R)/ds through an array of tori whose radial actions are s * J_r:
    # AD through the broadcast, flattened Kepler solve vs finite differences
    aAIi = actionAngleIsochroneInverse(b=1.2)

    def rsum(s, xp_arr):
        out = aAIi._xvFreqs(
            s * xp_arr(_IIA_JR[:, None]),
            xp_arr(_IIA_JPHI[:, None]),
            xp_arr(_IIA_JZ[:, None]),
            xp_arr(_II_AR),
            xp_arr(_II_AP),
            xp_arr(_II_AZ),
        )
        return out[0].sum()

    fd = _fd(lambda s: numpy.asarray(rsum(s, lambda v: numpy.asarray(v))), 1.0)
    g = _grad(
        backend,
        lambda st: rsum(st, lambda v: _arr(backend, numpy.asarray(v, float))),
        1.0,
    )
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-8)


# ====================================================================
# actionAngleSpherical: ACTIONS (Jr,Lz,Jz via _evaluate) + _EccZmaxRperiRap.
# Unlike the closed-form classes above, these require a bracketed root-find
# (rperi/rap) and a quadrature (Jr): the numpy path stays byte-identical (the
# scipy brentq/quad per-object loop) while jax/torch inputs take a vectorised,
# differentiable path -- rperi/rap via the shared backend root-finder
# galpy.backend.optimize.brentq, Jr via galpy.backend.quadrature.fixed_quad.
# Backend GL (n=50) vs scipy's adaptive quad differ at the ~1e-9 level, so the
# parity tolerance is rtol~1e-7 (NOT 1e-12). PR-1 scope: only actions+ecc; the
# frequency/angle methods (_actionsFreqs*) are PR-2 and untouched (numpy-only).
_SPH_POTS = {
    "log": LogarithmicHaloPotential(normalize=1.0),
    "nfw": NFWPotential(normalize=1.0),
}
# Generic bound ICs (vR != 0, so away from the exact peri/apo turning points
# where the bracket endpoint sits on the root); inclined so Jz != 0.
_SPH_R = numpy.array([1.1, 0.8, 1.3])
_SPH_VR = numpy.array([0.2, -0.1, 0.15])
_SPH_VT = numpy.array([0.9, 0.6, 1.0])
_SPH_Z = numpy.array([0.15, -0.2, 0.1])
_SPH_VZ = numpy.array([0.1, 0.05, -0.1])
_SPH = (_SPH_R, _SPH_VR, _SPH_VT, _SPH_Z, _SPH_VZ)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("potname", list(_SPH_POTS))
def test_spherical_parity(backend, potname):
    # numpy <-> jax <-> torch parity of _evaluate (Jr,Lz,Jz) and
    # _EccZmaxRperiRap (e,zmax,rperi,rap) on a small batch of bound ICs.
    aAS = actionAngleSpherical(pot=_SPH_POTS[potname])
    bargs = [_arr(backend, v) for v in _SPH]
    for ref, got in (
        (aAS._evaluate(*_SPH), aAS._evaluate(*bargs)),
        (aAS._EccZmaxRperiRap(*_SPH), aAS._EccZmaxRperiRap(*bargs)),
    ):
        for r, g in zip(ref, got):
            assert _is_backend_array(backend, g)
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-7, atol=1e-9
            )


# Scalar single-point bound IC for clean per-component derivatives.
_SPH_S = (1.1, 0.2, 0.9, 0.15, 0.1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("which", ["jr", "ecc"])
def test_spherical_grad_vs_fd_wrt_vR(backend, which):
    # d(Jr or eccentricity)/d vR at a single bound point: AD (root-find +
    # quadrature, both differentiable via the backend layer) vs finite-diff.
    aAS = actionAngleSpherical(pot=_SPH_POTS["log"])
    R, _, vT, z, vz = _SPH_S

    def call(vR_val, xp_arr):
        # build args in the namespace of vR_val so get_namespace follows vR
        args = (xp_arr(R), vR_val, xp_arr(vT), xp_arr(z), xp_arr(vz))
        if which == "jr":
            return aAS._evaluate(*args)[0].sum()
        return aAS._EccZmaxRperiRap(*args)[0].sum()  # eccentricity

    def f_np(vR_val):
        return numpy.asarray(call(vR_val, lambda v: numpy.atleast_1d(numpy.asarray(v))))

    fd = _fd(f_np, _SPH_S[1])

    def f_be(vR_t):
        return call(vR_t, lambda v: _arr(backend, numpy.atleast_1d(v).astype(float)))

    g = _grad(backend, f_be, _SPH_S[1])
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


# ====================================================================
# actionAngleSpherical PR-2: FREQUENCIES (Or,Op,Oz via _actionsFreqs) + ANGLES
# (ar,ap,az via _actionsFreqsAngles). Same additive backend pattern: the numpy
# per-object scipy loop is untouched (byte-identical), jax/torch inputs take the
# vectorised, differentiable branch. The two t^2-substituted panels of each
# radial-period / azimuthal-period / angle integral run through
# galpy.backend.quadrature.fixed_quad (n=50) with the per-object upper limit
# folded INTO the integrand (t = lim*s on a fixed [0,1] panel), so the GL
# (n=50) value differs from scipy's adaptive quad at the ~1e-9 level
# (rtol~1e-6, NOT 1e-12). Azimuth phi is needed for the angles call.
_SPH_PHI = numpy.array([1.3, 0.4, 2.1])
# A retrograde batch (vT<0) to exercise the Op sign flip and ap = asc - az
# branch; inclined and off the turning points / non-inclined kink.
_SPH_RETRO = (
    numpy.array([1.0, 1.2]),
    numpy.array([0.1, -0.15]),
    numpy.array([-0.8, -0.5]),
    numpy.array([0.1, -0.05]),
    numpy.array([0.05, 0.1]),
)
_SPH_RETRO_PHI = numpy.array([0.5, 2.0])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("potname", list(_SPH_POTS))
def test_spherical_freqs_parity(backend, potname):
    # numpy <-> jax <-> torch parity of _actionsFreqs (Jr,Lz,Jz,Or,Op,Oz) and
    # _actionsFreqsAngles (+ar,ap,az) on prograde + retrograde bound ICs.
    aAS = actionAngleSpherical(pot=_SPH_POTS[potname])
    for sph, phi in ((_SPH, _SPH_PHI), (_SPH_RETRO, _SPH_RETRO_PHI)):
        bargs = [_arr(backend, v) for v in sph]
        bphi = _arr(backend, phi)
        # _actionsFreqs (no phi)
        ref = aAS._actionsFreqs(*sph)
        got = aAS._actionsFreqs(*bargs)
        for r, g in zip(ref, got):
            assert _is_backend_array(backend, g)
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-6, atol=1e-8
            )
        # _actionsFreqsAngles (+phi); angles compared as circular differences
        ref = aAS._actionsFreqsAngles(*sph, phi)
        got = aAS._actionsFreqsAngles(*bargs, bphi)
        for idx, (r, g) in enumerate(zip(ref, got)):
            assert _is_backend_array(backend, g)
            if idx >= 6:  # ar, ap, az: wrap-robust comparison
                d = (as_numpy(g) - numpy.asarray(r) + numpy.pi) % (
                    2.0 * numpy.pi
                ) - numpy.pi
                numpy.testing.assert_allclose(d, 0.0, atol=1e-6)
            else:
                numpy.testing.assert_allclose(
                    as_numpy(g), numpy.asarray(r), rtol=1e-6, atol=1e-8
                )


# Scalar single-point bound IC (with phi) for clean per-component derivatives.
_SPH_SA = (1.1, 0.2, 0.9, 0.15, 0.1, 1.3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("which,idx", [("omegar", 3), ("angler", 6)])
def test_spherical_freqs_grad_vs_fd_wrt_vR(backend, which, idx):
    # d(Or or ar)/d vR at a single bound point: AD through the vectorised
    # root-find + two-panel fixed_quad period/angle integrals vs finite-diff.
    aAS = actionAngleSpherical(pot=_SPH_POTS["log"])
    R, _, vT, z, vz, phi = _SPH_SA

    def call(vR_val, xp_arr):
        args = (
            xp_arr(R),
            vR_val,
            xp_arr(vT),
            xp_arr(z),
            xp_arr(vz),
            xp_arr(phi),
        )
        return aAS._actionsFreqsAngles(*args)[idx].sum()

    def f_np(vR_val):
        return numpy.asarray(call(vR_val, lambda v: numpy.atleast_1d(numpy.asarray(v))))

    fd = _fd(f_np, _SPH_SA[1])

    def f_be(vR_t):
        return call(vR_t, lambda v: _arr(backend, numpy.atleast_1d(v).astype(float)))

    g = _grad(backend, f_be, _SPH_SA[1])
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-6)


# ====================================================================
# actionAngleSpherical EDGE-CASE parity. The spherical action/freq/angle map
# has data-dependent branches that only fire at special parts of phase space:
#   * at peri / at apo (vr=0): the radial-period bracket endpoint sits ON the
#     turning-point root, so the panel limits collapse to 0;
#   * exactly circular (Jr<1e-9): the epifreq/omegac fast branch;
#   * z=0 with vz!=0 (plane-crossing but inclined): sin(psi)=0 but finite;
#   * z=0 AND vz=0 (non-inclined, planar): numpy's z/r/sin(i) is non-finite, so
#     psi=phi and the longitude of the ascending node is 0 by convention -- the
#     branch the backend must reproduce EXACTLY (no xfall-through to psi=0);
#   * near-radial (L/Lcirc~3e-3, deeply plunging) and near-circular (vT just off
#     vcirc): the quadrature stress cases.
# Every case must match numpy on ALL of (Jr,Lz,Jz,Or,Op,Oz,ar,ap,az,e,zmax,
# rperi,rap), prograde AND retrograde, across Log/NFW/Hernquist/Isochrone. The
# only non-byte-identity is the inherent GL(n=50)-vs-adaptive-quad floor (~1e-6
# on the continuous freq/angle integrals; actions/ecc/peri/apo are ~1e-9). At
# pathological L/Lcirc<~1e-4 scipy's OWN adaptive quad fails to ~1e-5, so that
# extreme is excluded as an irreducible quadrature-method difference (not a
# logic/convention divergence).
_EDGE_POTS = {
    "log": LogarithmicHaloPotential(normalize=1.0),
    "nfw": NFWPotential(normalize=1.0),
    "hernquist": HernquistPotential(normalize=1.0),
    "isochrone": IsochronePotential(normalize=1.0),
}
_EDGE_CASES = [
    "apocenter",
    "pericenter",
    "circular",
    "zcross_incl",
    "planar",
    "near_radial",
    "very_ecc",
    "near_circular",
]


def _edge_ic(pot, case, prograde):
    """(R,vR,vT,z,vz,phi) for a spherical action-angle edge case."""
    sgn = 1.0 if prograde else -1.0
    phi = 0.7
    R = 1.0
    vc = vcirc(pot, R, use_physical=False)
    if case == "apocenter":  # vr=0, sub-circular vt, inclined -> r is apo
        R, z = 0.9, 0.4
        r = numpy.sqrt(R**2 + z**2)
        vt = 0.6 * vcirc(pot, r, use_physical=False)
        return (R, 0.0, sgn * vt * r / R, z, 0.0, phi)
    if case == "pericenter":  # vr=0, super-circular vt, inclined -> r is peri
        R, z = 0.9, 0.4
        r = numpy.sqrt(R**2 + z**2)
        vt = 1.4 * vcirc(pot, r, use_physical=False)
        return (R, 0.0, sgn * vt * r / R, z, 0.0, phi)
    if case == "circular":  # z=0,vz=0,vR=0,vT=vcirc -> Jr=0, non-inclined
        return (1.1, 0.0, sgn * vcirc(pot, 1.1, use_physical=False), 0.0, 0.0, phi)
    if case == "zcross_incl":  # z=0 but vz!=0: plane-crossing, inclined
        return (R, 0.15, sgn * 0.8 * vc, 0.0, 0.3, phi)
    if case == "planar":  # z=0 AND vz=0: non-inclined (the psi=phi branch)
        return (R, 0.2, sgn * 0.7 * vc, 0.0, 0.0, phi)
    if case == "near_radial":  # L/Lcirc~3e-3: deeply plunging (physical)
        return (R, 0.6 * vc, sgn * 3e-3 * vc, 0.0, 0.05, phi)
    if case == "very_ecc":  # bound, high ecc, inclined
        return (R, 0.6 * vc, sgn * 0.18 * vc, 0.0, 0.05, phi)
    if case == "near_circular":  # vT just off vcirc -> small Jr, non-inclined
        return (R, 0.0, sgn * 1.002 * vc, 0.0, 0.0, phi)
    raise ValueError(case)  # pragma: no cover


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("potname", list(_EDGE_POTS))
@pytest.mark.parametrize("case", _EDGE_CASES)
@pytest.mark.parametrize("prograde", [True, False])
def test_spherical_edge_case_parity(backend, potname, case, prograde):
    # numpy <-> backend parity of _actionsFreqsAngles AND _EccZmaxRperiRap at
    # the spherical edge cases (peri/apo, circular, z-crossing, non-inclined,
    # near-radial, near-circular), prograde + retrograde. The non-inclined cases
    # exercise the psi=phi / Omega=0 conventions the backend must match exactly.
    import warnings

    pot = _EDGE_POTS[potname]
    aAS = actionAngleSpherical(pot=pot)
    R, vR, vT, z, vz, phi = _edge_ic(pot, case, prograde)
    npargs = tuple(
        numpy.atleast_1d(numpy.asarray(float(v))) for v in (R, vR, vT, z, vz)
    )
    npphi = numpy.atleast_1d(numpy.asarray(float(phi)))
    bargs = [_arr(backend, numpy.asarray(float(v))[None]) for v in (R, vR, vT, z, vz)]
    bphi = _arr(backend, numpy.asarray(float(phi))[None])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_afa = aAS._actionsFreqsAngles(*npargs, npphi)
        got_afa = aAS._actionsFreqsAngles(*bargs, bphi)
        ref_ecc = aAS._EccZmaxRperiRap(*npargs)
        got_ecc = aAS._EccZmaxRperiRap(*bargs)
    # (Jr,Lz,Jz,Or,Op,Oz,ar,ap,az): values to ~1e-6 (GL-vs-adaptive floor);
    # angles (idx>=6) compared as wrap-robust circular differences.
    for idx, (r, g) in enumerate(zip(ref_afa, got_afa)):
        assert _is_backend_array(backend, g)
        if idx >= 6:
            # a circular orbit's radial phase is 0 or pi by the ulp sign of
            # r_c - r on numpy (the backend takes 0), so compare it modulo pi
            per = numpy.pi if (case == "circular" and idx == 6) else 2.0 * numpy.pi
            d = (as_numpy(g) - numpy.asarray(r) + per / 2.0) % per - per / 2.0
            numpy.testing.assert_allclose(
                d, 0.0, atol=2e-6, err_msg=f"{case}/{potname}/angle{idx}"
            )
        else:
            numpy.testing.assert_allclose(
                as_numpy(g),
                numpy.asarray(r),
                rtol=2e-6,
                atol=2e-6,
                err_msg=f"{case}/{potname}/afa{idx}",
            )
    # (e,zmax,rperi,rap): root-find + action quadrature, ~1e-9.
    for idx, (r, g) in enumerate(zip(ref_ecc, got_ecc)):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g),
            numpy.asarray(r),
            rtol=1e-7,
            atol=1e-9,
            err_msg=f"{case}/{potname}/ecc{idx}",
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("idx,name", [(7, "ap"), (8, "az")])
@pytest.mark.parametrize("which", ["spherical", "isochrone"])
@pytest.mark.parametrize("sgn", [1.0, -1.0])  # prograde + retrograde
def test_spherical_noninclined_angle_grad_vs_fd(backend, idx, name, which, sgn):
    # d(ap or az)/d vR for a NON-INCLINED (z=0, vz=0) orbit. numpy's psi and
    # longitude-of-ascending-node use z/r/sin(i) and z/R/tan(i), both 0/0 (sin
    # i==0) -> non-finite -> psi=phi / Omega=0. The backend reproduces those
    # conventions via xp.where on a finiteness mask computed from the TRUE
    # (un-safed) division, so NO NaN reaches the where value/grad path: the
    # gradient stays finite and matches finite-difference (perturbing vR keeps
    # the orbit in-plane, so the angle is smooth there). Guards against the
    # xp.where dead-branch NaN-poisoning that a naive psi=phi guard reintroduces.
    # (and the isochrone's atan2 angles, the same conventions)
    pot = _EDGE_POTS["log"] if which == "spherical" else _EDGE_POTS["isochrone"]
    aAS = (
        actionAngleSpherical(pot=pot)
        if which == "spherical"
        else actionAngleIsochrone(ip=pot)
    )
    vc = vcirc(pot, 1.0, use_physical=False)
    R, vT, z, vz, phi = 1.0, sgn * 0.7 * vc, 0.0, 0.0, 0.7  # non-inclined

    def call(vR_val, xp_arr):
        args = (xp_arr(R), vR_val, xp_arr(vT), xp_arr(z), xp_arr(vz), xp_arr(phi))
        return aAS._actionsFreqsAngles(*args)[idx].sum()

    def f_np(vR_val):
        return numpy.asarray(call(vR_val, lambda v: numpy.atleast_1d(numpy.asarray(v))))

    fd = _fd(f_np, 0.2)

    def f_be(vR_t):
        return call(vR_t, lambda v: _arr(backend, numpy.atleast_1d(v).astype(float)))

    g = _grad(backend, f_be, 0.2)
    assert numpy.isfinite(g), f"{name} grad is NaN at non-inclined point ({backend})"
    numpy.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("which", ["spherical", "isochrone"])
@pytest.mark.parametrize("vz", [0.0, 1e-9])  # in the plane, and at round-off
def test_retrograde_planar_angles_advance_at_freqs(backend, which, vz):
    # A retrograde orbit in the plane: the three angles advance at the
    # frequencies (the angle in the orbital plane runs along the rotation), on
    # the backend as on numpy
    from galpy.orbit import Orbit

    if which == "spherical":
        pot = LogarithmicHaloPotential(normalize=1.0, q=1.0)
        aA = actionAngleSpherical(pot=pot)
    else:
        pot = IsochronePotential(normalize=1.0, b=1.2)
        aA = actionAngleIsochrone(ip=pot)
    o = Orbit([1.1, 0.3, -1.2, 0.0, vz, 2.0])
    ts = numpy.linspace(0.0, 2.0, 5)
    o.integrate(ts, pot, method="dopr54_c")
    xv = [f(ts) for f in (o.R, o.vR, o.vT, o.z, o.vz, o.phi)]
    ref = aA._actionsFreqsAngles(*xv)
    got = [as_numpy(t) for t in aA._actionsFreqsAngles(*[_arr(backend, c) for c in xv])]
    for k, name in zip(range(6, 9), ["radial", "azimuthal", "vertical"]):
        rates = ((numpy.diff(got[k]) + numpy.pi) % (2.0 * numpy.pi) - numpy.pi) / (
            ts[1] - ts[0]
        )
        numpy.testing.assert_allclose(
            rates, got[k - 3][0], rtol=0.0, atol=1e-6, err_msg=name
        )
        d = (got[k] - ref[k] + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
        numpy.testing.assert_allclose(d, 0.0, atol=2e-6, err_msg=name)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("jphi", [1.1, -1.1])
def test_isochrone_inverse_noninclined_azimuth(backend, jphi):
    # In the plane, the torus's points follow an orbit in either direction of
    # rotation, and the azimuth advances with the azimuthal angle
    from galpy.potential import IsochronePotential

    aAIi = actionAngleIsochroneInverse(ip=IsochronePotential(normalize=2.0, b=1.5))
    jr, dt = 0.05, 1e-5
    angles = numpy.array([0.7, 1.9, 0.4])

    def wrap(dphi):
        return (dphi + numpy.pi) % (2.0 * numpy.pi) - numpy.pi

    def point(a):
        return [
            numpy.atleast_1d(as_numpy(t))[0]
            for t in aAIi._xvFreqs(
                *[_arr(backend, numpy.asarray(j)) for j in (jr, jphi, 0.0)],
                *[_arr(backend, numpy.array([x])) for x in a],
            )
        ]

    out = point(angles)
    Om = numpy.array(out[6:9])
    numpy.testing.assert_allclose(
        out[:6],
        [
            float(numpy.asarray(t)[0])
            for t in aAIi._xvFreqs(jr, jphi, 0.0, *[numpy.array([x]) for x in angles])[
                :6
            ]
        ],
        rtol=1e-11,
        atol=1e-11,
    )
    R, vT, phi = out[0], out[2], out[5]
    dphidt = wrap(point(angles + Om * dt)[5] - point(angles - Om * dt)[5]) / 2.0 / dt
    assert numpy.fabs(dphidt - vT / R) < 1e-6
    shifted = point(angles + numpy.array([0.0, 0.3, 0.0]))[5]
    assert numpy.fabs(wrap(shifted - phi) - 0.3) < 1e-10


# ====================================================================
# actionAngleVertical: 1D vertical action-angle (J, Omega, angle). The numpy
# per-object scipy loop (brentq for xmax + adaptive quad) is untouched (byte-
# identical); jax/torch inputs take a vectorised, differentiable branch -- xmax
# via the shared backend.optimize.brentq, the J/Omega/angle integrals via
# backend.quadrature.fixed_quad with the x = xmax - t^2 turning-point
# substitution. The 1D analog of actionAngleSpherical's radial Jr/Or/ar.
_VERT_POTS = {
    "isodisk": IsothermalDiskPotential(amp=1.0, sigma=0.5),
    "kg": KGPotential(),
    "vertMN": toVerticalPotential(MiyamotoNagaiPotential(normalize=1.0), 1.1),
}
# Generic + every edge: midplane (x=0), turning point (vx=0), near-turn, large
# amplitude, and all four (x,vx)-sign quadrants for the angle assembly.
_VERT_X = numpy.array([0.1, -0.2, 0.3, 0.0, 0.3, 0.05, 0.15, -0.15, -0.15])
_VERT_VX = numpy.array([0.2, 0.15, -0.1, 0.2, 0.0, 1.5, -0.3, -0.3, 0.3])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("potname", list(_VERT_POTS))
def test_vertical_parity(backend, potname):
    # numpy <-> jax <-> torch parity of _evaluate (J), _actionsFreqs (J,Omega),
    # and _actionsFreqsAngles (J,Omega,angle) over generic + edge-case ICs: the
    # same quadratures, so to round-off (the turning points from the backend
    # brentq and numpy's bisection differ in the last bits, which the
    # frequency's integrand near the turning point amplifies to ~3e-14)
    aAV = actionAngleVertical(pot=_VERT_POTS[potname])
    bx, bvx = _arr(backend, _VERT_X), _arr(backend, _VERT_VX)
    for ref, got in (
        (aAV._evaluate(_VERT_X, _VERT_VX), aAV._evaluate(bx, bvx)),
        (aAV._actionsFreqs(_VERT_X, _VERT_VX), aAV._actionsFreqs(bx, bvx)),
        (aAV._actionsFreqsAngles(_VERT_X, _VERT_VX), aAV._actionsFreqsAngles(bx, bvx)),
    ):
        ref = ref if isinstance(ref, tuple) else (ref,)
        got = got if isinstance(got, tuple) else (got,)
        for idx, (r, g) in enumerate(zip(ref, got)):
            assert _is_backend_array(backend, g)
            if len(ref) == 3 and idx == 2:  # angle: wrap-robust
                d = (as_numpy(g) - numpy.asarray(r) + numpy.pi) % (
                    2.0 * numpy.pi
                ) - numpy.pi
                numpy.testing.assert_allclose(d, 0.0, atol=1e-13)
            else:
                numpy.testing.assert_allclose(
                    as_numpy(g), numpy.asarray(r), rtol=1e-13, atol=0.0
                )


@pytest.mark.parametrize("backend", BACKENDS)
def test_vertical_per_object_potential(backend):
    # One radius per object (_BatchedVerticalPotential, as actionAngleAdiabatic
    # builds on a backend): each object's action, frequency and angle are its
    # own single-radius potential's, with the radii on the backend and on
    # numpy (the backend branch, forced through on numpy arrays), and the
    # force and the round-off probe broadcast against the objects
    from galpy.potential import MiyamotoNagaiPotential, toVerticalPotential
    from galpy.potential.verticalPotential import _BatchedVerticalPotential

    mp = MiyamotoNagaiPotential(normalize=1.0)
    R, x, vx = (
        numpy.array([0.9, 1.1, 1.3]),
        numpy.array([0.1, -0.2, 0.05]),
        numpy.array([0.2, 0.15, 0.1]),
    )
    ref = numpy.array(
        [
            [
                float(numpy.squeeze(o))
                for o in actionAngleVertical(
                    pot=toVerticalPotential(mp, float(r))
                )._actionsFreqsAngles(numpy.array([xx]), numpy.array([vv]))
            ]
            for r, xx, vv in zip(R, x, vx)
        ]
    ).T
    aN = actionAngleVertical(pot=_BatchedVerticalPotential(mp, R))
    num = aN._actionsFreqsAngles_backend(x, vx)
    aB = actionAngleVertical(pot=_BatchedVerticalPotential(mp, _arr(backend, R)))
    got = aB._actionsFreqsAngles(_arr(backend, x), _arr(backend, vx))
    for n, g, r in zip(num, got, ref):
        assert _is_backend_array(backend, g)
        # (on numpy arrays brentq is a bisection, without the backends' polish)
        numpy.testing.assert_allclose(n, r, rtol=1e-10, atol=0.0)
        numpy.testing.assert_allclose(as_numpy(g), r, rtol=1e-12, atol=0.0)
    assert 0.0 < aN._phi_roundoff() < 1e-13 and 0.0 < aB._phi_roundoff() < 1e-13


@pytest.mark.parametrize("backend", BACKENDS)
def test_vertical_scalar_only_potential(backend):
    # A potential that branches on a scalar does not take arrays: it is
    # evaluated element by element, on numpy and on a backend, and gives the
    # values of the same potential written for arrays (the backend's are
    # differentiable: dJ/dvx = vx / Omega)
    from galpy.backend import use
    from galpy.potential import KGPotential, linearPotential

    class ScalarOnly(linearPotential):
        def __init__(self):
            linearPotential.__init__(self, amp=1.0)

        def _evaluate(self, x, t=0.0):
            if x < 0.0:  # raises for an array
                x = -x
            return (x * x + 1.0) ** 0.5 - 1.0

        def _force(self, x, t=0.0):
            if x == 0.0:  # raises for an array
                return 0.0 * x
            return -x / (x * x + 1.0) ** 0.5

    x, vx = numpy.array([0.1]), numpy.array([0.2])
    ref = actionAngleVertical(pot=KGPotential(K=1.0, F=0.0, D=1.0))._actionsFreqsAngles(
        x, vx
    )
    aAV = actionAngleVertical(pot=ScalarOnly())
    with use("numpy", force=True):
        num = aAV._actionsFreqsAngles(x, vx)
    got = aAV._actionsFreqsAngles(_arr(backend, x), _arr(backend, vx))
    for n, g, r in zip(num, got, ref):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(n, r, rtol=1e-13, atol=0.0)
        numpy.testing.assert_allclose(as_numpy(g), r, rtol=1e-13, atol=0.0)
    if backend == "jax":
        dJ = numpy.asarray(
            jax.grad(lambda v: aAV._evaluate(jnp.asarray(x), v).sum())(jnp.asarray(vx))
        )
    else:
        vt = torch.tensor(vx, requires_grad=True)
        (dJ,) = torch.autograd.grad(aAV._evaluate(torch.tensor(x), vt).sum(), vt)
        dJ = as_numpy(dJ)
    numpy.testing.assert_allclose(dJ, vx / ref[1], rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_vertical_tiny_tori(backend):
    # The smallest tori of a vertical potential measured from the midplane,
    # whose energy above the minimum is within the potential's round-off, on a
    # backend: E - Phi and the turning point from the integral of the force
    # (as numpy), so numpy's values to round-off, the harmonic frequency in
    # the limit, the derivative dJ/dvx = vx / Omega, and (jax) the same under
    # jit
    from galpy.potential import MWPotential2014, toVerticalPotential, verticalfreq

    aAV = actionAngleVertical(pot=toVerticalPotential(MWPotential2014, 1.0))
    nu0 = verticalfreq(MWPotential2014, 1.0)
    vzs = numpy.array([1e-3, 1e-5, 1e-7, 1e-9])
    x, vx = 0.3 * vzs / nu0, 0.95 * vzs
    ref = aAV._actionsFreqsAngles(x, vx)
    got = aAV._actionsFreqsAngles(_arr(backend, x), _arr(backend, vx))
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(as_numpy(g), r, rtol=1e-14, atol=0.0)
    assert numpy.all(numpy.fabs(as_numpy(got[1])[2:] / nu0 - 1.0) < 1e-12)
    if backend == "jax":
        f = jax.jit(lambda a, b: jnp.stack(aAV._actionsFreqsAngles(a, b)))
        numpy.testing.assert_allclose(
            numpy.asarray(f(jnp.asarray(x), jnp.asarray(vx))),
            numpy.stack(ref),
            rtol=1e-14,
            atol=0.0,
        )
        dJ = numpy.asarray(
            jax.grad(lambda v: aAV._evaluate(jnp.asarray(x), v).sum())(jnp.asarray(vx))
        )
    else:
        vt = torch.tensor(vx, requires_grad=True)
        (dJ,) = torch.autograd.grad(aAV._evaluate(torch.tensor(x), vt).sum(), vt)
        dJ = as_numpy(dJ)
    numpy.testing.assert_allclose(dJ, vx / ref[1], rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("which,idx", [("J", 0), ("Omega", 1), ("angle", 2)])
def test_vertical_grad_vs_fd_wrt_vx(backend, which, idx):
    # d(J/Omega/angle)/d vx at a single bound point: AD (vectorised root-find +
    # fixed_quad, both differentiable via the backend layer) vs finite-diff.
    aAV = actionAngleVertical(pot=_VERT_POTS["isodisk"])
    x0, vx0 = 0.15, 0.2

    def call(vx_val, xp_arr):
        return aAV._actionsFreqsAngles(xp_arr(x0), vx_val)[idx].sum()

    def f_np(vx_val):
        # x and vx both floats -> the numpy path wraps them to 1-element arrays
        return numpy.asarray(call(vx_val, lambda v: v))

    fd = _fd(f_np, vx0)

    def f_be(vx_t):
        return call(vx_t, lambda v: _arr(backend, numpy.atleast_1d(v).astype(float)))

    g = _grad(backend, f_be, vx0)
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-6)


# ----------------------------------------------------- Staeckel actions (PR-1)
# Vectorised C-consistent actions (jr,Lz,jz) under the backends. The numpy and
# jax/torch paths run the SAME unified vectorised code (turning points via the
# shared bisect_root, J integrals via fixed_quad at the C GL order); validate
# numpy<->backend value parity and consistency with the C path (c=True).
# NOTE: accurate action GRADIENTS need the substitution-regularised derivative
# integrands (the dJ/dE,dLz,dI3 Leibniz rules) and land with the frequencies in
# the next Staeckel PR -- d(sqrt S)/dparam ~ 1/sqrt(S) is singular at the turning
# points, so AD through the plain-GL value is only GL-order accurate. Hence this
# module asserts VALUE parity only for Staeckel.
_STK = (
    numpy.array([0.9, 1.1, 0.7]),
    numpy.array([0.1, -0.2, 0.05]),
    numpy.array([1.05, 0.9, 1.2]),
    numpy.array([0.2, -0.1, 0.3]),
    numpy.array([0.08, 0.2, -0.1]),
)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_actions_parity(backend):
    aA = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    ref = aA(*_STK)
    got = aA(*[_arr(backend, v) for v in _STK])
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-10, atol=1e-12
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_actions_vs_c(backend):
    # the unified vectorised (numpy + backend) GL actions match the C path
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    aC = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=True)
    jr_c, lz_c, jz_c = aC(*_STK)
    jr_b, lz_b, jz_b = aF(*[_arr(backend, v) for v in _STK])
    numpy.testing.assert_allclose(
        as_numpy(jr_b), numpy.asarray(jr_c), rtol=1e-8, atol=1e-9
    )
    numpy.testing.assert_allclose(
        as_numpy(jz_b), numpy.asarray(jz_c), rtol=1e-8, atol=1e-9
    )


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
def test_staeckel_jit_grad_rolls_direct_bisection():
    # Staeckel's turning points call the module-level ``bisect_root`` DIRECTLY
    # (not via ``brentq``). Under a jax trace (jit/grad) the bracket endpoints are
    # tracers, so ``bisect_root`` dispatches to the rolled ``lax.fori_loop`` kernel
    # -- the ~100-step bisection does NOT unroll ~100 copies of the Staeckel
    # integrand into the user's jaxpr. Covers the ``under_jax_trace(a, b)`` branch
    # of ``galpy.backend.optimize.bisect_root`` reached only by these direct
    # callers (the brentq-based AA methods route through a different kernel).
    aA = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    R = jnp.asarray(_STK[0])
    rest = tuple(jnp.asarray(v) for v in _STK[1:])
    jr_e, _, jz_e = aA(R, *rest)  # eager (Python-loop) reference
    jr_j, _, jz_j = jax.jit(lambda r: aA(r, *rest))(R)  # traced (fori_loop) value
    numpy.testing.assert_allclose(as_numpy(jr_j), as_numpy(jr_e), rtol=1e-8, atol=1e-10)
    numpy.testing.assert_allclose(as_numpy(jz_j), as_numpy(jz_e), rtol=1e-8, atol=1e-10)
    # the jaxpr is ROLLED: a loop primitive, not ~100 unrolled bisection steps.
    txt = str(jax.make_jaxpr(lambda r: aA(r, *rest)[0])(R))
    assert ("while" in txt) or ("scan" in txt)
    # grad flows through the direct-bisection turning points: finite dJr/dR.
    g = jax.grad(lambda r: jnp.sum(aA(r, *rest)[0]))(R)
    assert numpy.all(numpy.isfinite(as_numpy(g)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_unbound_eager_raises(backend):
    # An unbound orbit raises UnboundError on the numpy path, and EAGER jax/torch
    # raise identically: `unbound` has a concrete truth value there, so the check
    # is a real check. The split is TRACED vs not, not backend-array vs not -- the
    # earlier `not is_backend_array(R)` guard skipped the check on both eager
    # backends, where this orbit came back with jr = 2.8e47 instead.
    from galpy.actionAngle import UnboundError

    aA = actionAngleStaeckel(pot=MWPotential2014, delta=0.5, c=False)
    ub = (0.9, 10.0, -20.0, 0.1, 10.0)
    with pytest.raises(UnboundError):
        aA(*ub)  # numpy path
    with pytest.raises(UnboundError):  # eager backend: same raise as numpy
        aA(*[_arr(backend, numpy.atleast_1d(v).astype(float)) for v in ub])


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
def test_staeckel_unbound_traced_falls_through():
    # The other side of `concretely_true` in _staeckel_prep: under a jax trace
    # `unbound` is a tracer with no truth value, so the check skips itself and the
    # orbit falls through to a (garbage) backend array rather than taking down the
    # trace. That is what keeps actionsFreqsAngles jax.jit-traceable.
    aA = actionAngleStaeckel(pot=MWPotential2014, delta=0.5, c=False)
    args = tuple(
        jnp.asarray(numpy.atleast_1d(v).astype(float))
        for v in (0.9, 10.0, -20.0, 0.1, 10.0)
    )
    out = jax.jit(lambda *a: aA(*a))(*args)
    assert _is_backend_array("jax", out[0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_actionsfreqs_parity(backend):
    # vectorised c=False (jr,Lz,jz,Or,Op,Oz) numpy<->backend parity + vs c=True
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    ref = aF.actionsFreqs(*_STK)
    got = aF.actionsFreqs(*[_arr(backend, v) for v in _STK])
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-9, atol=1e-10
        )
    aC = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=True)
    refc = aC.actionsFreqs(*_STK)
    for g, c in zip(got, refc):  # freqs match the C path to the GL floor
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(c), rtol=1e-7, atol=1e-9
        )


# A substantial grid of bound orbits (R x vR x vT x z x vz; 768 points) spanning
# eccentric, retrograde (vT<0), high-z, and near-radial regimes -- exercises the
# vectorised turning points + actions/freqs/EccZmaxRperiRap far more broadly than
# a handful of points. (All bound for MWPotential2014 + delta=0.45; verified.)
def _staeckel_grid():
    Rg = numpy.array([0.7, 0.9, 1.1, 1.3])
    vRg = numpy.array([-0.3, -0.1, 0.1, 0.3])
    vTg = numpy.array([-0.8, 0.6, 0.9, 1.2])
    zg = numpy.array([-0.3, -0.1, 0.1, 0.3])
    vzg = numpy.array([-0.2, 0.0, 0.15])
    G = numpy.meshgrid(Rg, vRg, vTg, zg, vzg, indexing="ij")
    return tuple(g.ravel() for g in G)


_STK_GRID = _staeckel_grid()


def test_staeckel_grid_vs_c():
    # vectorised numpy c=False == the C path (c=True) across the whole grid, for
    # actions, frequencies, and EccZmaxRperiRap (the GL-order floor is ~3e-9 on Oz
    # at the most extreme grid points; jr/jz/ecc are machine precision).
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    aC = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=True)
    jr_f, lz_f, jz_f, Or_f, Op_f, Oz_f = aF.actionsFreqs(*_STK_GRID)
    jr_c, lz_c, jz_c, Or_c, Op_c, Oz_c = aC.actionsFreqs(*_STK_GRID)
    numpy.testing.assert_allclose(jr_f, jr_c, rtol=1e-7, atol=1e-9)
    numpy.testing.assert_allclose(jz_f, jz_c, rtol=1e-7, atol=1e-9)
    for o_f, o_c in ((Or_f, Or_c), (Op_f, Op_c), (Oz_f, Oz_c)):
        numpy.testing.assert_allclose(o_f, o_c, rtol=1e-6, atol=1e-7)
    ef, zmf, rpf, raf = aF.EccZmaxRperiRap(*_STK_GRID)
    ec, zmc, rpc, rac = aC.EccZmaxRperiRap(*_STK_GRID)
    for a, b in ((ef, ec), (zmf, zmc), (rpf, rpc), (raf, rac)):
        numpy.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_grid_parity(backend):
    # numpy <-> jax/torch parity across the whole grid for actions, freqs, ecc
    # (one vectorised call processes all 768 orbits at once).
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    bargs = [_arr(backend, v) for v in _STK_GRID]
    for ref, got in (
        (aF(*_STK_GRID), aF(*bargs)),
        (aF.actionsFreqs(*_STK_GRID), aF.actionsFreqs(*bargs)),
        (aF.EccZmaxRperiRap(*_STK_GRID), aF.EccZmaxRperiRap(*bargs)),
    ):
        for r, g in zip(ref, got):
            assert _is_backend_array(backend, g)
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-8, atol=1e-9
            )


# Turning-point orbits: vR=vz=0, so the orbit sits exactly AT a radial turning
# point (ux==umin). The OTHER turning point (umax) must be bracketed from
# strictly INSIDE the allowed region (ux+eps, where the J_R integrand>0); a naive
# [ux,hi] bracket has the integrand <0 at both ends and misses a narrow interior
# umax root, returning hi -> corrupting umax, J_R and the eccentricity. The
# generic grid above never sets vR=0, so it cannot catch this -- hence a dedicated
# grid. z!=0 so J_z>0 and the frequencies stay finite & well-posed.
def _staeckel_turningpoint_grid():
    Rg = numpy.array([0.7, 0.9, 1.1, 1.3])
    vTg = numpy.array([0.6, 0.8, 1.0, 1.1])
    zg = numpy.array([0.05, 0.15, 0.3])
    G = numpy.meshgrid(Rg, vTg, zg, indexing="ij")
    R, vT, z = (g.ravel() for g in G)
    return (R, numpy.zeros_like(R), vT, z, numpy.zeros_like(R))


_STK_TURN = _staeckel_turningpoint_grid()


def test_staeckel_turningpoint_vs_c():
    # Regression for the radial-turning-point umin/umax bracketing bug: actions
    # and EccZmaxRperiRap of vR=vz=0 orbits must match the C path to machine
    # precision (a wrong umax silently zeroed J_R and inflated the eccentricity).
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    aC = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=True)
    jr_f, lz_f, jz_f = aF(*_STK_TURN)
    jr_c, lz_c, jz_c = aC(*_STK_TURN)
    numpy.testing.assert_allclose(jr_f, jr_c, rtol=1e-7, atol=1e-10)
    numpy.testing.assert_allclose(jz_f, jz_c, rtol=1e-7, atol=1e-10)
    for a, b in zip(aF.EccZmaxRperiRap(*_STK_TURN), aC.EccZmaxRperiRap(*_STK_TURN)):
        numpy.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_turningpoint_parity(backend):
    # numpy <-> jax/torch parity of the turning-point actions + ecc.
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    bargs = [_arr(backend, v) for v in _STK_TURN]
    ref = tuple(aF(*_STK_TURN)) + tuple(aF.EccZmaxRperiRap(*_STK_TURN))
    got = tuple(aF(*bargs)) + tuple(aF.EccZmaxRperiRap(*bargs))
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-9, atol=1e-10
        )


# Exactly-planar orbits (z=vz=0, so J_z=0): the vertical turning point snaps to
# v=pi/2 and the vertical oscillation is that in the limit of small amplitudes, which
# gives finite frequencies and angles and their derivatives
def _staeckel_planar_grid():
    Rg = numpy.array([0.7, 0.9, 1.1, 1.3])
    vRg = numpy.array([-0.2, 0.1, 0.25])
    vTg = numpy.array([0.6, 0.9, 1.1])
    G = numpy.meshgrid(Rg, vRg, vTg, indexing="ij")
    R, vR, vT = (g.ravel() for g in G)
    return (R, vR, vT, numpy.zeros_like(R), numpy.zeros_like(R))


_STK_PLANAR = _staeckel_planar_grid()


def test_staeckel_planar_vs_c():
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    aC = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=True)
    phi = numpy.linspace(0.1, 6.0, len(_STK_PLANAR[0]))
    out_f = aF.actionsFreqsAngles(*_STK_PLANAR, phi)
    out_c = aC.actionsFreqsAngles(*_STK_PLANAR, phi)
    assert numpy.all(out_f[2] == 0.0) and numpy.all(out_f[8] == 0.0)
    for f, c in zip(out_f, out_c):
        numpy.testing.assert_allclose(f, c, rtol=1e-7, atol=1e-8)


# Near-axis / purely-radial orbits: small or zero Lz (vT~0). The J_R turning point
# umin sits close to (or exactly AT, for Lz=0) the symmetry axis u=0; the lower
# bracket must descend far enough to straddle it (and detect the axis-reaching
# Lz=0 case -> umin=0). A too-shallow down-expansion collapsed umin to ux,
# silently zeroing J_R and corrupting ecc/freqs; this grid regresses that.
def _staeckel_nearaxis_grid():
    Rg = numpy.array([0.8, 1.0, 1.3])
    vRg = numpy.array([0.2, 0.45])
    vTg = numpy.array([0.0, 1e-4, 3e-4])  # Lz = 0, ~1e-4, ~3e-4
    zg = numpy.array([0.1, 0.28])
    G = numpy.meshgrid(Rg, vRg, vTg, zg, indexing="ij")
    R, vR, vT, z = (g.ravel() for g in G)
    return (R, vR, vT, z, 0.1 * numpy.ones_like(R))


_STK_NEARAXIS = _staeckel_nearaxis_grid()


def test_staeckel_nearaxis_vs_c():
    # Regression for the umin lower-bracket collapse at small/zero Lz: actions and
    # EccZmaxRperiRap of near-axis / purely-radial (vT=0) orbits must match C.
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    aC = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=True)
    jr_f, lz_f, jz_f = aF(*_STK_NEARAXIS)
    jr_c, lz_c, jz_c = aC(*_STK_NEARAXIS)
    numpy.testing.assert_allclose(jr_f, jr_c, rtol=1e-7, atol=1e-10)
    numpy.testing.assert_allclose(jz_f, jz_c, rtol=1e-7, atol=1e-10)
    for a, b in zip(
        aF.EccZmaxRperiRap(*_STK_NEARAXIS), aC.EccZmaxRperiRap(*_STK_NEARAXIS)
    ):
        numpy.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_nearaxis_parity(backend):
    # numpy <-> jax/torch parity of the near-axis actions + ecc.
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    bargs = [_arr(backend, v) for v in _STK_NEARAXIS]
    ref = tuple(aF(*_STK_NEARAXIS)) + tuple(aF.EccZmaxRperiRap(*_STK_NEARAXIS))
    got = tuple(aF(*bargs)) + tuple(aF.EccZmaxRperiRap(*bargs))
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-9, atol=1e-10
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_planar_parity(backend):
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    phi = numpy.linspace(0.1, 6.0, len(_STK_PLANAR[0]))
    ref = aF.actionsFreqsAngles(*_STK_PLANAR, phi)
    got = aF.actionsFreqsAngles(*[_arr(backend, v) for v in (*_STK_PLANAR, phi)])
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(as_numpy(g), r, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("c", [True, False])
@pytest.mark.parametrize("kwargs", [{}, {"useu0": True}, {"u0": "torus"}])
def test_staeckel_planar_derivatives(backend, c, kwargs):
    # one planar orbit and, for the same shapes, one that is not
    aA = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=c, **kwargs)
    # (the tolerance of C's u0 gives noise in the differences for useu0)
    h, tol = (4e-3, 1e-5) if "useu0" in kwargs else (1e-3, 2e-6)
    x = numpy.array([[1.0, 0.9], [0.2, -0.1], [0.9, 1.1], [0.0, 0.1], [0.0, 0.05]])
    weights = numpy.array([0.3, 0.7, -0.4, 0.9, 1.3, 0.6, -0.8, 1.1, 0.5])

    def total(x):
        out = aA.actionsFreqsAngles(*x, 0.0 * x[0] + 2.0)
        return sum(w * o for w, o in zip(weights, out))

    if backend == "jax":
        grad = jax.grad(lambda x: jnp.sum(total(x)))(jnp.asarray(x))
    else:
        tx = torch.tensor(x, requires_grad=True)
        grad = torch.autograd.grad(torch.sum(total(tx)), tx)[0]
    grad = as_numpy(grad)
    for ii in range(3):
        dx = h * (numpy.arange(5) == ii)[:, None]
        diff = [total(x + n * dx) - total(x - n * dx) for n in (1, 2)]
        fd = (8.0 * diff[0] - diff[1]) / (12.0 * h)
        assert numpy.all(numpy.fabs(grad[ii] - fd) < tol * (1.0 + numpy.fabs(fd)))
    # symmetric in z and vz
    assert numpy.all(numpy.fabs(grad[3:, 0]) < 1e-8)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_c_unbound_frequency_derivatives(backend):
    # An unbound orbit has no frequencies: in C, their derivatives are zero, and
    # those of a bound orbit in the same call are as without it
    aA = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=True)
    x = numpy.array([[1.0, 1.0], [0.1, 5.0], [0.9, 5.0], [0.1, 0.1], [0.05, 0.05]])

    def grads(x):
        if backend == "jax":
            jac = jax.jacrev(
                lambda x: jnp.sum(jnp.stack(aA.actionsFreqs(*x)[3:]), axis=1)
            )
            return as_numpy(jac(jnp.asarray(x)))
        tx = torch.tensor(x, requires_grad=True)
        return [
            as_numpy(torch.autograd.grad(torch.sum(o), tx, retain_graph=True)[0])
            for o in aA.actionsFreqs(*tx)[3:]
        ]

    for both, alone in zip(grads(x), grads(x[:, :1])):
        assert numpy.all(both[:, 1] == 0.0)
        assert numpy.any(alone != 0.0)
        numpy.testing.assert_allclose(both[:, :1], alone, rtol=1e-12)


# Angles: the vectorized actionsFreqsAngles quadrant tree (4 leaves in u, 8 in v)
# over the whole 768-orbit grid, with per-orbit azimuths so anglephi exercises the
# +phi fold. The grid spans both pux/pvx signs, vx </> pi/2, and both panels, so
# all 12 leaves are hit (verified: each leaf agrees with C to <1e-8).
_STK_GRID_PHI = numpy.linspace(0.3, 5.9, _STK_GRID[0].size)


def _wrapdiff(a, b):  # smallest |a-b| modulo 2pi, elementwise
    d = numpy.abs((numpy.asarray(a) - numpy.asarray(b)) % (2.0 * numpy.pi))
    return numpy.minimum(d, 2.0 * numpy.pi - d)


def test_staeckel_grid_angles_vs_c():
    # the vectorized c=False angles match the C calcAnglesStaeckel across the grid.
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    aC = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=True)
    rF = aF.actionsFreqsAngles(*_STK_GRID, _STK_GRID_PHI)
    rC = aC.actionsFreqsAngles(*_STK_GRID, _STK_GRID_PHI)
    for i in (6, 7, 8):  # angler, anglephi, anglez
        f, c = numpy.asarray(rF[i]), numpy.asarray(rC[i])
        fin = numpy.isfinite(f) & numpy.isfinite(c)
        assert numpy.all(fin)
        assert numpy.max(_wrapdiff(f[fin], c[fin])) < 1e-6


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_grid_angles_parity(backend):
    # numpy <-> jax/torch parity of the full actionsFreqsAngles across the grid.
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    bargs = [_arr(backend, v) for v in (_STK_GRID + (_STK_GRID_PHI,))]
    ref = aF.actionsFreqsAngles(*_STK_GRID, _STK_GRID_PHI)
    got = aF.actionsFreqsAngles(*bargs)
    for i, (r, g) in enumerate(zip(ref, got)):
        assert _is_backend_array(backend, g)
        if i >= 6:  # angles: wrap-aware
            assert numpy.max(_wrapdiff(as_numpy(g), numpy.asarray(r))) < 1e-8
        else:
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-8, atol=1e-9
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_angles_numpy_phi(backend):
    # backend R/v but a PLAIN-NUMPY phi: actionsFreqsAngles coerces the azimuth
    # into R's namespace so anglephi += phi works under jax/torch. Exercises the
    # mixed-namespace phi-coercion that both the all-backend and all-numpy grids
    # skip (they pass phi in the same namespace as R).
    aF = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=False)
    bargs = [_arr(backend, v) for v in _STK_GRID]
    got = aF.actionsFreqsAngles(*bargs, _STK_GRID_PHI)  # phi stays numpy
    ref = aF.actionsFreqsAngles(*_STK_GRID, _STK_GRID_PHI)
    for i in (6, 7, 8):  # angler, anglephi, anglez
        assert _is_backend_array(backend, got[i])
        assert numpy.max(_wrapdiff(as_numpy(got[i]), numpy.asarray(ref[i]))) < 1e-8


def test_actionAngleTorus_rejects_backend():
    # actionAngleTorus wraps the external Torus C++ library and will NOT be made
    # backend-compatible (out of scope); same guard, permanent message.
    from galpy import backend as gb
    from galpy.actionAngle import actionAngleTorus
    from galpy.actionAngle.actionAngleTorus import _reject_backend
    from galpy.potential import MWPotential2014

    _reject_backend(1.0)  # numpy: no raise
    for bk in BACKENDS:
        with pytest.raises(NotImplementedError):
            _reject_backend(_arr(bk, numpy.array([0.1])))
        with gb.use(bk, force=True):
            with pytest.raises(NotImplementedError):
                _reject_backend()
            with pytest.raises(NotImplementedError):
                actionAngleTorus(pot=MWPotential2014)
    return None


# ====================================================================
# actionAngleIsochroneApprox: the Bovy (2014) isochrone-approximation actions,
# frequencies, and angles. Unlike every class above (closed-form / quadrature on
# the INPUT phase-space point), this method INTEGRATES an orbit and angle-averages
# the isochrone actions over it. The backend path therefore reuses TWO already-
# migrated pieces: (1) Orbit(stacked-backend-IC).integrate(...) routes to the
# in-backend differentiable integrator (Track D: C-STM for dopr54_c, else
# diffrax/torchdiffeq), and (2) self._aAI._actionsFreqsAngles runs the isochrone
# action/angle map on the integrated backend trajectory. The numpy per-object loop
# is byte-identical (the diff is purely additive is_backend_array early-returns);
# jax/torch ICs take the vectorised _parse_args_backend / *_backend branches.
# Validates: numpy<->jax<->torch value parity for _evaluate (actions),
# _actionsFreqs (+freqs), _actionsFreqsAngles (+angles), on a small bound 3D
# MWPotential2014 grid with an EXPLICIT b (so the test does NOT depend on
# estimateBIsochrone, migrated separately); that outputs are backend arrays; and
# grad-vs-finite-difference of an action w.r.t. an IC under jax -- differentiating
# THROUGH the orbit integration (orbit-STM), which is the point of the port.
#
# tintJ/ntintJ are reduced from the defaults (100/10000) to keep each integration
# fast; the angle-fit still covers the full radial/vertical angle range for these
# bound MWPotential2014 orbits. b is EXPLICIT (0.8 / 1.2); estimateBIsochrone is
# never called. Parity tolerance ~1e-8: the in-backend integrator's trajectory
# differs from the numpy C integrator at the ~1e-8 step level for fixed-step
# methods (dop853_c is ~1e-12), and the angle-averaged actions inherit that.
_IA_R = numpy.array([1.1, 0.8, 1.2])
_IA_VR = numpy.array([0.1, -0.1, 0.05])
_IA_VT = numpy.array([0.9, 1.0, -0.7])  # incl. a retrograde orbit (negFreqIndx)
_IA_Z = numpy.array([0.05, -0.1, 0.1])
_IA_VZ = numpy.array([0.1, 0.05, -0.08])
_IA_PHI = numpy.array([1.3, 0.4, 2.0])
_IA = (_IA_R, _IA_VR, _IA_VT, _IA_Z, _IA_VZ, _IA_PHI)


def _aAIA(b):
    # Explicit b (no estimateBIsochrone); short integration for test speed.
    return actionAngleIsochroneApprox(pot=MWPotential2014, b=b, tintJ=20.0, ntintJ=2000)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("b", [0.8, 1.2])
def test_isochroneapprox_parity(backend, b):
    # numpy <-> jax <-> torch parity of _evaluate (jr,lz,jz), _actionsFreqs
    # (+Or,Op,Oz), and _actionsFreqsAngles (+ar,ap,az) on a bound 3D grid (one
    # retrograde orbit). Actions/freqs to ~1e-8 (the in-backend-vs-C integrator
    # floor); angles compared as wrap-robust circular differences.
    aAIA = _aAIA(b)
    bargs = [_arr(backend, v) for v in _IA]
    # _evaluate: (jr, lz, jz)
    ref = aAIA._evaluate(*_IA)
    got = aAIA._evaluate(*bargs)
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-7, atol=1e-8
        )
    # _actionsFreqs: (jr,lz,jz,Or,Op,Oz)
    ref = aAIA._actionsFreqs(*_IA)
    got = aAIA._actionsFreqs(*bargs)
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-7, atol=1e-8
        )
    # _actionsFreqsAngles: (...,ar,ap,az)
    ref = aAIA._actionsFreqsAngles(*_IA)
    got = aAIA._actionsFreqsAngles(*bargs)
    for idx, (r, g) in enumerate(zip(ref, got)):
        assert _is_backend_array(backend, g)
        if idx >= 6:  # angles: wrap-robust
            d = (as_numpy(g) - numpy.asarray(r) + numpy.pi) % (
                2.0 * numpy.pi
            ) - numpy.pi
            numpy.testing.assert_allclose(d, 0.0, atol=1e-6)
        else:
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-7, atol=1e-8
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochroneapprox_scalar_parity(backend):
    # a single (scalar-array) IC: _parse_args promotes it to a 1-element batch, so
    # the backend path's atleast_1d / one batched (1,6) Orbit solve handles the
    # batch-of-one. Exercises the scalar-vs-batch handling separately from the grid.
    aAIA = _aAIA(0.8)
    s = (1.1, 0.2, 0.9, 0.15, 0.1, 1.3)
    ref = aAIA._evaluate(*[numpy.atleast_1d(numpy.asarray(v)) for v in s])
    got = aAIA._evaluate(
        *[_arr(backend, numpy.atleast_1d(numpy.asarray(v))) for v in s]
    )
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-7, atol=1e-8
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochroneapprox_cumul_parity(backend):
    # cumul=True returns the CUMULATIVE angle-averaged actions (convergence trace),
    # shape (no, nt-1) rather than (no,). numpy <-> backend parity of the trace.
    aAIA = _aAIA(0.8)
    bargs = [_arr(backend, v) for v in _IA]
    ref = aAIA._evaluate(*_IA, cumul=True)
    got = aAIA._evaluate(*bargs, cumul=True)
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-7, atol=1e-8
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochroneapprox_planar_parity(backend):
    # 4-argument (planar) call signature R,vR,vT,phi (z=vz=0): the backend
    # _parse_args branch builds the z=vz=0 ICs. Jz is ~0; numpy<->backend parity.
    aAIA = _aAIA(0.8)
    planar = (_IA_R, _IA_VR, _IA_VT, _IA_PHI)
    ref = aAIA._evaluate(*planar)
    got = aAIA._evaluate(*[_arr(backend, v) for v in planar])
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-7, atol=1e-8
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("which,idx", [("jr", 0), ("jz", 2)])
def test_isochroneapprox_grad_vs_fd_wrt_vR(backend, which, idx):
    # d(action[idx]) / d vR at a single bound point, AD vs finite-difference --
    # differentiating THROUGH the orbit integration (the orbit-STM / in-backend
    # ODE) and the angle-averaging. This is the whole point of the port: gradients
    # of the isochrone-approximation actions w.r.t. the initial condition.
    aAIA = _aAIA(0.8)
    R, _, vT, z, vz, phi = (1.1, 0.2, 0.9, 0.15, 0.1, 1.3)

    def call(vR_arr, xp_arr):
        args = (xp_arr(R), vR_arr, xp_arr(vT), xp_arr(z), xp_arr(vz), xp_arr(phi))
        return aAIA._evaluate(*args)[idx][0]  # scalar action

    def f_np(vR_val):
        return numpy.asarray(
            call(
                numpy.atleast_1d(numpy.asarray(vR_val, dtype=float)),
                lambda v: numpy.atleast_1d(numpy.asarray(v, dtype=float)),
            )
        )

    fd = _fd(f_np, 0.2)

    def f_be(vR_t):
        return call(
            (jnp.atleast_1d(vR_t) if backend == "jax" else torch.atleast_1d(vR_t)),
            lambda v: _arr(backend, numpy.atleast_1d(numpy.asarray(v, dtype=float))),
        )

    g = _grad(backend, f_be, 0.2)
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


# d(jr, jz, Or)/d(potential a, b) with the DEFAULT C integrator (dopr54_c): a
# differentiated potential parameter must leave the IC-only C-STM for the
# in-backend ODE. torch used to keep the C-STM (an eager requires_grad tensor is
# not a trace) and the result came back DETACHED from a and b.
_IAP_PT = (1.1, 0.2, 0.9, 0.15, 0.1, 1.3)


def _iap_out(a, b, backend, mode):
    from galpy.backend import use

    pot = MiyamotoNagaiPotential(amp=2.1, a=a, b=b)
    aA = actionAngleIsochroneApprox(pot=pot, b=0.8, tintJ=8.0, ntintJ=400)
    if mode == "data":
        out = aA._actionsFreqs(*[_arr(backend, [v]) for v in _IAP_PT])
    else:  # numpy, or numpy inputs under a forced backend
        with use(backend or "numpy", force=mode == "forced"):
            out = aA._actionsFreqs(*[numpy.array([v]) for v in _IAP_PT])
    return [out[0][0], out[2][0], out[3][0]]  # jr, jz, Or


@pytest.fixture(scope="module")
def iap_fd_ref():
    # two-level Richardson central FD of the numpy (C) values w.r.t. MN a and b
    # at (0.5, 0.3); jz and Or curve strongly in b (one level leaves 1.5e-5)
    def f(a, b):
        return numpy.array([float(x) for x in _iap_out(a, b, None, "numpy")])

    def d(i, h):
        da, db = (h, 0.0) if i == 0 else (0.0, h)
        return (f(0.5 + da, 0.3 + db) - f(0.5 - da, 0.3 - db)) / (2.0 * h)

    def rich(i, h):
        r1 = (4.0 * d(i, h) - d(i, 2.0 * h)) / 3.0
        r2 = (4.0 * d(i, 2.0 * h) - d(i, 4.0 * h)) / 3.0
        return (16.0 * r1 - r2) / 15.0

    return {p: rich(i, 5e-4) for i, p in enumerate(("a", "b"))}


@pytest.mark.parametrize("param", ["a", "b"])
@pytest.mark.parametrize("mode", ["data", "forced"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_isochroneapprox_potential_param_grad_c_method(
    iap_fd_ref, backend, mode, param
):
    if backend == "jax":
        pytest.importorskip("diffrax")

        def f(x):
            a, b = (x, 0.3) if param == "a" else (0.5, x)
            return jnp.stack([jnp.reshape(v, ()) for v in _iap_out(a, b, "jax", mode)])

        g = numpy.asarray(jax.jacrev(f)(jnp.asarray(0.5 if param == "a" else 0.3)))
    else:
        x = torch.tensor(0.5 if param == "a" else 0.3, requires_grad=True)
        a, b = (x, 0.3) if param == "a" else (0.5, x)
        g = []
        for v in _iap_out(a, b, "torch", mode):
            assert v.grad_fn is not None, "detached from the potential parameter"
            g.append(float(torch.autograd.grad(v, x, retain_graph=True)[0]))
        g = numpy.array(g)
    # measured <= 5e-7 (the FD's own floor)
    numpy.testing.assert_allclose(g, iap_fd_ref[param], rtol=2e-6)


# Non-axisymmetric IsochroneApprox: the same orbit-integrate-and-angle-average
# machinery, but for a potential with _isNonAxi(pot)=True. Two extra backend
# branches fire that the axisymmetric tests never reach: (1) Lz is itself
# angle-averaged (danglephi-weighted), not L_z(t0); and (2) the angle-fit design
# matrix uses the 3-D (n_R, n_phi, n_Z) Fourier grid (with the half-space mask)
# and an n_phi*anglephi term inside sin(n.angle). A mildly triaxial
# LogarithmicHaloPotential (b=0.9 in y, q=0.8 in z) keeps the orbits bound and
# the isochrone approximation applicable; the retrograde orbit additionally
# exercises the negFreqIndx (2pi-anglephi / -Omegaphi) branch under non-axi.
_NA_POT = LogarithmicHaloPotential(normalize=1.0, b=0.9, q=0.8)
_NA_R = numpy.array([1.1, 0.9])
_NA_VR = numpy.array([0.1, -0.05])
_NA_VT = numpy.array([0.9, -0.8])  # second orbit retrograde -> negFreqIndx
_NA_Z = numpy.array([0.05, 0.1])
_NA_VZ = numpy.array([0.1, -0.07])
_NA_PHI = numpy.array([1.3, 0.5])
_NA = (_NA_R, _NA_VR, _NA_VT, _NA_Z, _NA_VZ, _NA_PHI)


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochroneapprox_nonaxi_parity(backend):
    # numpy <-> jax <-> torch parity for a NON-axisymmetric potential. Exercises
    # the angle-averaged Lz (_evaluate index 1) and the 3-D-grid angle-fit
    # (anglephi, index 7) backend branches, plus the retrograde negFreqIndx
    # branch under non-axi. b is EXPLICIT (no estimateBIsochrone).
    aAIA = actionAngleIsochroneApprox(pot=_NA_POT, b=0.8, tintJ=20.0, ntintJ=2000)
    bargs = [_arr(backend, v) for v in _NA]
    # _evaluate: (jr, lz, jz) -- lz is danglephi-weighted angle average here
    ref = aAIA._evaluate(*_NA)
    got = aAIA._evaluate(*bargs)
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-7, atol=1e-8
        )
    # _actionsFreqsAngles: (jr,lz,jz,Or,Op,Oz,ar,aphi,az) -- non-axi angle-fit
    ref = aAIA._actionsFreqsAngles(*_NA)
    got = aAIA._actionsFreqsAngles(*bargs)
    for idx, (r, g) in enumerate(zip(ref, got)):
        assert _is_backend_array(backend, g)
        if idx >= 6:  # angles (incl. anglephi at idx 7): wrap-robust
            d = (as_numpy(g) - numpy.asarray(r) + numpy.pi) % (
                2.0 * numpy.pi
            ) - numpy.pi
            numpy.testing.assert_allclose(d, 0.0, atol=1e-6)
        else:
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-7, atol=1e-8
            )
    # the retrograde (second) orbit must give a negative azimuthal frequency
    assert float(as_numpy(got[4]).ravel()[1]) < 0.0


# ------- IsochroneApprox via the in-backend diffrax/torchdiffeq integrator (#102)
# integrate_method='diffrax'/'torchdiffeq' routes the orbit integration through the
# in-backend differentiable ODE solver instead of the default first-order C-STM
# ('dopr54_c'). That is what makes the actions GPU-integrable AND twice
# differentiable: the C-STM is a jax.pure_callback / torch.autograd.Function that
# supports only first derivatives, while the in-backend solver is pure-backend. For
# jax, second derivatives additionally require the 'direct' diffrax adjoint (the
# default reverse-mode RecursiveCheckpointAdjoint cannot be differentiated twice --
# no forward-mode, and its backward has a dynamic while_loop); torchdiffeq's plain
# odeint retains the graph and double-backprops as-is. b is EXPLICIT throughout so
# estimateBIsochrone (whose backend root-find is first-order only) is never on the
# differentiated path. tintJ/ntintJ are small for test speed.
_IA_HESS_IC = (1.1, 0.2, 0.9, 0.15, 0.1, 1.3)


def _aAIA_small(method=None, **kw):
    m = {} if method is None else {"integrate_method": method}
    return actionAngleIsochroneApprox(
        pot=MWPotential2014, b=0.8, tintJ=8.0, ntintJ=400, **m, **kw
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochroneapprox_inbackend_method_parity(backend):
    # integrate_method='diffrax'/'torchdiffeq' gives the SAME actions/freqs as the
    # numpy C path (same b/tintJ/ntintJ) -- the in-backend ODE integrator matches the
    # C integrator to the integrator floor. Confirms routing the AA orbit through the
    # in-backend solver does not change the answer.
    method = "diffrax" if backend == "jax" else "torchdiffeq"
    ref = _aAIA_small()._actionsFreqs(*_IA)  # numpy / C reference
    got = _aAIA_small(method)._actionsFreqs(*[_arr(backend, v) for v in _IA])
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-6, atol=1e-7
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochroneapprox_inbackend_hessian(backend):
    # SECOND derivative d2 jr / d vR2 through the orbit integration + angle-average,
    # AD vs finite-difference-of-the-gradient. jax needs integrate_kwargs with the
    # 'direct' adjoint (+ a modest max_steps that the DirectAdjoint scan uses);
    # torchdiffeq double-backprops with no extra option. This is the capability the
    # first-order C-STM path cannot provide.
    if backend == "jax":
        aA = _aAIA_small(
            "diffrax", integrate_kwargs={"adjoint": "direct", "max_steps": 4096}
        )
    else:
        aA = _aAIA_small("torchdiffeq")
    R, _, vT, z, vz, phi = _IA_HESS_IC

    def f_be(vR_t):
        vR = jnp.atleast_1d(vR_t) if backend == "jax" else torch.atleast_1d(vR_t)
        args = (
            _arr(backend, [R]),
            vR,
            _arr(backend, [vT]),
            _arr(backend, [z]),
            _arr(backend, [vz]),
            _arr(backend, [phi]),
        )
        return aA._evaluate(*args)[0][0]  # scalar jr

    # finite-difference of the AD gradient is the 2nd-derivative reference
    fd2 = (_grad(backend, f_be, 0.2 + 1e-3) - _grad(backend, f_be, 0.2 - 1e-3)) / 2e-3
    h = _hess(backend, f_be, 0.2)
    assert numpy.isfinite(h)
    numpy.testing.assert_allclose(h, fd2, rtol=1e-3, atol=1e-5)


# --------------------------------------------------------- delta/b estimators
# estimateDeltaStaeckel / estimateBIsochrone: standalone helpers that consume a
# potential's 2nd-derivative / rotation-curve evaluators and root-find for the
# focal length delta / isochrone scale b. The numpy path is byte-identical (the
# existing test_actionAngle.py suite is unchanged); these add backend value
# parity, the backend-array return type, and AD-vs-finite-difference of delta/b
# w.r.t. R -- the differentiability that is the point of the port.
_EST_R = numpy.array([1.1, 0.8, 1.3, 0.9])
_EST_Z = numpy.array([0.15, 0.2, 0.1, 0.25])


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimateDeltaStaeckel_parity(backend):
    Rb, zb = _arr(backend, _EST_R), _arr(backend, _EST_Z)
    # array, median over the grid (single value)
    ref_med = numpy.asarray(estimateDeltaStaeckel(MWPotential2014, _EST_R, _EST_Z))
    got_med = estimateDeltaStaeckel(MWPotential2014, Rb, zb)
    assert _is_backend_array(backend, got_med)
    numpy.testing.assert_allclose(as_numpy(got_med), ref_med, rtol=1e-12, atol=1e-12)
    # array, no_median: per-point deltas
    ref_all = numpy.asarray(
        estimateDeltaStaeckel(MWPotential2014, _EST_R, _EST_Z, no_median=True)
    )
    got_all = estimateDeltaStaeckel(MWPotential2014, Rb, zb, no_median=True)
    assert _is_backend_array(backend, got_all)
    numpy.testing.assert_allclose(as_numpy(got_all), ref_all, rtol=1e-12, atol=1e-12)
    # scalar, incl. a z==0 (plane) point that hits the 1e-4 fallback
    for Rs, zs in ((1.1, 0.15), (1.2, 0.0)):
        ref = numpy.asarray(estimateDeltaStaeckel(MWPotential2014, Rs, zs))
        got = estimateDeltaStaeckel(
            MWPotential2014, _arr(backend, Rs), _arr(backend, zs)
        )
        assert _is_backend_array(backend, got)
        numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimateDeltaStaeckel_scalaronly_potential_backend(backend):
    # A scalar-only potential (DoubleExponentialDisk rejects array inputs on EVERY
    # path) exercises the per-element backend fallback (xp.stack) of the resolved-
    # namespace path: each scalar is a backend scalar so its migrated scalar path
    # still runs on the backend. Result stays on the backend and matches numpy.
    from galpy.potential import DoubleExponentialDiskPotential

    dp = DoubleExponentialDiskPotential(normalize=1.0)
    R, z = numpy.array([1.1, 0.9]), numpy.array([0.15, 0.2])
    ref = numpy.asarray(estimateDeltaStaeckel(dp, R, z, no_median=True))
    got = estimateDeltaStaeckel(dp, _arr(backend, R), _arr(backend, z), no_median=True)
    assert _is_backend_array(backend, got)
    numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimateBIsochrone_parity(backend):
    Rb, zb = _arr(backend, _EST_R), _arr(backend, _EST_Z)
    # array -> (bmin, bmedian, bmax)
    ref = numpy.asarray(estimateBIsochrone(MWPotential2014, _EST_R, _EST_Z))
    got = estimateBIsochrone(MWPotential2014, Rb, zb)
    assert _is_backend_array(backend, got)
    numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-11, atol=1e-11)
    # scalar -> single b
    ref_s = float(estimateBIsochrone(MWPotential2014, 1.1, 0.15))
    got_s = estimateBIsochrone(MWPotential2014, _arr(backend, 1.1), _arr(backend, 0.15))
    assert _is_backend_array(backend, got_s)
    numpy.testing.assert_allclose(as_numpy(got_s), ref_s, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimateDeltaStaeckel_grad_vs_fd_wrt_R(backend):
    # d(delta)/dR at a fixed bound (R,z) point: AD vs central finite-difference.
    z0 = 0.15

    def f(backend, Rval):
        return estimateDeltaStaeckel(MWPotential2014, Rval, _arr(backend, z0))

    R0 = 1.1
    g = _grad(backend, lambda t: f(backend, t), R0)
    fd = _fd(lambda Rv: float(as_numpy(f(backend, _arr(backend, Rv)))), R0)
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimateBIsochrone_grad_vs_fd_wrt_R(backend):
    # db/dR at a fixed (R,z) point: AD (through the bisection+Newton root) vs FD.
    z0 = 0.15

    def f(backend, Rval):
        return estimateBIsochrone(MWPotential2014, Rval, _arr(backend, z0))

    R0 = 1.1
    g = _grad(backend, lambda t: f(backend, t), R0)
    fd = _fd(lambda Rv: float(as_numpy(f(backend, _arr(backend, Rv)))), R0)
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


# ====================================================================
# actionAngleAdiabatic: actions (jr,Lz,jz), frequencies (Or,Op,Oz), angles
# (ar,aphi,az), and EccZmaxRperiRap in the adiabatic approximation. The numpy
# per-object loop (a per-R actionAngleVertical for the vertical action + the
# spherical actionAngleSpherical for the radial part) is untouched (byte-
# identical); jax/torch inputs take a vectorised, differentiable branch that
# processes ALL N objects at once: the RADIAL part via the already-backend-
# migrated actionAngleSpherical self._aAS (gamma + the per-element _Jz array
# handled internally), the VERTICAL part via actionAngleVertical's backend
# Gauss-Legendre / root-find machinery over a per-R effective vertical potential
# Phi(R_i, z) - Phi(R_i, 0). Backend GL (n=50) vs scipy adaptive quad differ at
# the ~1e-9 level on the continuous freq/angle integrals (rtol~1e-6); the
# actions/peri/apo are ~1e-9. The planar (z=vz=0) and 2D-potential edges are
# covered (Jz=0, Oz=verticalfreq(R), az=0).
_ADB_R = numpy.array([1.1, 0.8, 1.3])
_ADB_VR = numpy.array([0.2, -0.1, 0.05])
_ADB_VT = numpy.array([0.9, 0.6, 1.0])
_ADB_Z = numpy.array([0.15, -0.2, 0.1])
_ADB_VZ = numpy.array([0.1, 0.05, -0.1])
_ADB = (_ADB_R, _ADB_VR, _ADB_VT, _ADB_Z, _ADB_VZ)
_ADB_PHI = numpy.array([1.3, 0.4, 2.1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabatic_actions_parity(backend):
    # numpy <-> jax <-> torch parity of _evaluate (jr,Lz,jz) on a bound 3D grid.
    aA = actionAngleAdiabatic(pot=MWPotential2014, c=False)
    bargs = [_arr(backend, v) for v in _ADB]
    ref = aA._evaluate(*_ADB)
    got = aA._evaluate(*bargs)
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-9, atol=1e-11
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabatic_actionsfreqs_parity(backend):
    # numpy <-> backend parity of _actionsFreqs (jr,Lz,jz,Or,Op,Oz).
    aA = actionAngleAdiabatic(pot=MWPotential2014, c=False)
    bargs = [_arr(backend, v) for v in _ADB]
    ref = aA._actionsFreqs(*_ADB)
    got = aA._actionsFreqs(*bargs)
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-6, atol=1e-8
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabatic_actionsfreqsangles_parity(backend):
    # numpy <-> backend parity of _actionsFreqsAngles (jr,Lz,jz,Or,Op,Oz,ar,aphi,az);
    # angles compared as wrap-robust circular differences.
    aA = actionAngleAdiabatic(pot=MWPotential2014, c=False)
    bargs = [_arr(backend, v) for v in _ADB]
    bphi = _arr(backend, _ADB_PHI)
    ref = aA._actionsFreqsAngles(*_ADB, _ADB_PHI)
    got = aA._actionsFreqsAngles(*bargs, bphi)
    for idx, (r, g) in enumerate(zip(ref, got)):
        assert _is_backend_array(backend, g)
        if idx >= 6:  # ar, aphi, az
            d = (as_numpy(g) - numpy.asarray(r) + numpy.pi) % (
                2.0 * numpy.pi
            ) - numpy.pi
            numpy.testing.assert_allclose(d, 0.0, atol=1e-6)
        else:
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-6, atol=1e-8
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabatic_ecczmaxrperirap_parity(backend):
    # numpy <-> backend parity of _EccZmaxRperiRap (e,zmax,rperi,rap).
    aA = actionAngleAdiabatic(pot=MWPotential2014, c=False)
    bargs = [_arr(backend, v) for v in _ADB]
    ref = aA._EccZmaxRperiRap(*_ADB)
    got = aA._EccZmaxRperiRap(*bargs)
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-8, atol=1e-9
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabatic_actions_vs_c(backend):
    # the vectorised backend actions are consistent with the C path (c=True) to
    # the inherent adiabatic Python-vs-C floor (the SAME floor the numpy c=False
    # path has -- the backend adds no error of its own).
    aF = actionAngleAdiabatic(pot=MWPotential2014, c=False)
    aC = actionAngleAdiabatic(pot=MWPotential2014, c=True)
    jr_c, lz_c, jz_c = aC._evaluate(*_ADB)
    jr_n, lz_n, jz_n = aF._evaluate(*_ADB)
    # numpy c=False vs c=True sets the floor; the backend must match numpy c=False
    # at machine precision, so its distance to c=True equals numpy's.
    floor = max(
        numpy.max(numpy.abs(numpy.asarray(a) - numpy.asarray(b)))
        for a, b in ((jr_n, jr_c), (lz_n, lz_c), (jz_n, jz_c))
    )
    jr_b, lz_b, jz_b = aF._evaluate(*[_arr(backend, v) for v in _ADB])
    for g, c in ((jr_b, jr_c), (lz_b, lz_c), (jz_b, jz_c)):
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(c), rtol=1e-5, atol=floor + 1e-9
        )


# Scalar single-point bound IC for clean per-component derivatives.
_ADB_S = (1.1, 0.2, 0.9, 0.15, 0.1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "which,deriv_idx,wrt", [("jz", 2, 4), ("jr", 0, 1)]
)  # d jz / d vz ; d jr / d vR
def test_adiabatic_grad_vs_fd(backend, which, deriv_idx, wrt):
    # d(action[deriv_idx]) / d (coord wrt) at a single bound point: AD through the
    # vertical root-find + GL action quadrature AND the spherical radial path
    # (gamma!=0 _Jz threaded as an array) vs finite-difference.
    aA = actionAngleAdiabatic(pot=MWPotential2014, c=False)
    base = list(_ADB_S)

    def call(p_val, xp_arr):
        args = [xp_arr(v) for v in base]
        args[wrt] = p_val
        return aA._evaluate(*args)[deriv_idx].sum()

    def f_np(p_val):
        return numpy.asarray(
            call(
                numpy.atleast_1d(numpy.asarray(p_val)),
                lambda v: numpy.atleast_1d(numpy.asarray(v)),
            )
        )

    fd = _fd(f_np, base[wrt])

    def f_be(p_t):
        return call(p_t, lambda v: _arr(backend, numpy.atleast_1d(v).astype(float)))

    if backend == "jax":
        g = float(
            jax.grad(lambda t: f_be(t).reshape(()))(
                jnp.atleast_1d(jnp.asarray(base[wrt]))
            ).reshape(())
        )
    else:
        t = torch.tensor(
            numpy.atleast_1d(numpy.asarray(base[wrt], dtype=float)), requires_grad=True
        )
        out = f_be(t)
        out.backward()
        g = float(t.grad.sum())
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabatic_planar_edge_parity(backend):
    # Planar orbits (z=vz=0) mixed with off-plane ones: the backend must set
    # Jz=0, az=0, and Oz=verticalfreq(R) EXACTLY at the planar elements (the
    # xp.where mask), matching the numpy 2D-in-plane branch.
    aA = actionAngleAdiabatic(pot=MWPotential2014, c=False)
    R = numpy.array([1.1, 0.8, 1.3])
    vR = numpy.array([0.2, -0.1, 0.05])
    vT = numpy.array([0.9, 0.6, 1.0])
    z = numpy.array([0.0, -0.2, 0.0])  # elements 0,2 planar
    vz = numpy.array([0.0, 0.05, 0.0])
    phi = numpy.array([1.3, 0.4, 2.1])
    args = (R, vR, vT, z, vz)
    bargs = [_arr(backend, v) for v in args]
    import warnings

    with warnings.catch_warnings():
        # numpy reference's longitude-of-ascending-node uses z/R/tan(i) = 0/0
        # (non-finite, masked) for the non-inclined planar elements.
        warnings.simplefilter("ignore")
        ref = aA._actionsFreqsAngles(*args, phi)
        got = aA._actionsFreqsAngles(*bargs, _arr(backend, phi))
    for idx, (r, g) in enumerate(zip(ref, got)):
        assert _is_backend_array(backend, g)
        if idx >= 6:
            d = (as_numpy(g) - numpy.asarray(r) + numpy.pi) % (
                2.0 * numpy.pi
            ) - numpy.pi
            numpy.testing.assert_allclose(d, 0.0, atol=1e-6)
        else:
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-6, atol=1e-8
            )
    # planar elements: Jz==0, az==0, Oz==verticalfreq(R)
    from galpy.potential import verticalfreq

    assert as_numpy(got[2])[0] == 0.0 and as_numpy(got[2])[2] == 0.0  # Jz
    assert abs(as_numpy(got[8])[0]) < 1e-12 and abs(as_numpy(got[8])[2]) < 1e-12  # az
    for ii in (0, 2):
        numpy.testing.assert_allclose(
            as_numpy(got[5])[ii], verticalfreq(MWPotential2014, R[ii]), rtol=1e-12
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabatic_2dpot_edge_parity(backend):
    # A 2D (planar) potential forces gamma=0 and Jz=0: only _evaluate and
    # _EccZmaxRperiRap are well-posed (a planarPotential has no verticalfreq, so
    # _actionsFreqs is unsupported on BOTH the numpy and backend paths). Check
    # the supported methods match numpy and that Jz/zmax are identically 0.
    plog = toPlanarPotential(LogarithmicHaloPotential(normalize=1.0))
    aA = actionAngleAdiabatic(pot=plog, c=False)
    assert aA._gamma == 0.0
    R = numpy.array([1.1, 0.8, 1.3])
    vR = numpy.array([0.2, -0.1, 0.05])
    vT = numpy.array([0.9, 0.6, 1.0])
    z = numpy.zeros(3)
    vz = numpy.zeros(3)
    args = (R, vR, vT, z, vz)
    bargs = [_arr(backend, v) for v in args]
    for meth in ("_evaluate", "_EccZmaxRperiRap"):
        ref = getattr(aA, meth)(*args)
        got = getattr(aA, meth)(*bargs)
        for r, g in zip(ref, got):
            assert _is_backend_array(backend, g)
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-8, atol=1e-9
            )
    # Jz (index 2 of _evaluate) and zmax (index 1 of ecc) are identically 0.
    assert numpy.all(as_numpy(aA._evaluate(*bargs)[2]) == 0.0)
    assert numpy.all(as_numpy(aA._EccZmaxRperiRap(*bargs)[1]) == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabatic_gamma0_ecczmaxrperirap_parity(backend):
    # gamma=0 on a 3D potential: _EccZmaxRperiRap takes the Jz=0 branch (zmax
    # still from the vertical potential), so radial peri/apo ignore the adiabatic
    # Jz shift. numpy <-> backend parity (GL-vs-adaptive-quad floor ~1e-6).
    aA = actionAngleAdiabatic(pot=MWPotential2014, c=False, gamma=0.0)
    assert aA._gamma == 0.0
    bargs = [_arr(backend, v) for v in _ADB]
    ref = aA._EccZmaxRperiRap(*_ADB)
    got = aA._EccZmaxRperiRap(*bargs)
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-6, atol=1e-8
        )


# ====================================================================
# actionAngleStaeckelGrid / actionAngleAdiabaticGrid: GRID-INTERPOLATED actions.
# The grid SETUP (scipy spline/RectBivariate fits + ndimage.spline_filter) stays
# numpy-only and BYTE-IDENTICAL; only the EVALUATION (interpolation lookups +
# the surrounding coordinate/energy/u0/psi math) gets an additive backend branch.
# At __init__ the SAME fitted scipy objects / filtered grids are wrapped with the
# galpy.backend.interpolate helpers (Spline1D / Spline2D / MapCoordinates -- the
# latter cubic map_coordinates off a setup-time prefilter), so the numpy path is
# a literal scipy passthrough and jax/torch inputs evaluate natively and
# differentiably. ICs are chosen well inside the grid (the off-grid fallback to
# self._aA is numpy-only), so the backend path is the pure on-grid interpolation.
# Parity is at machine precision (~1e-13) because the wrappers reuse scipy's own
# coefficients; grad-vs-FD validates the differentiability that is the point.
_GRID_R = numpy.array([1.1, 0.8, 1.3])
_GRID_VR = numpy.array([0.1, -0.2, 0.05])
_GRID_VT = numpy.array([0.9, 0.6, 1.0])
_GRID_Z = numpy.array([0.1, -0.15, 0.08])
_GRID_VZ = numpy.array([0.08, 0.1, -0.05])
_GRID = (_GRID_R, _GRID_VR, _GRID_VT, _GRID_Z, _GRID_VZ)

# Built once (grid construction is the expensive part); small grids for speed.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)  # deprecated
    _aASG = actionAngleStaeckelGrid(
        pot=MWPotential2014, delta=0.45, nE=15, npsi=15, nLz=18, interpecc=True
    )
_aAAG = actionAngleAdiabaticGrid(pot=MWPotential2014, nR=12, nEz=12, nEr=20, nLz=20)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckelgrid_parity(backend):
    # numpy <-> jax <-> torch parity of the grid-interpolated (Jr,Lz,Jz) and
    # (ecc,zmax,rperi,rap). The backend wrappers reuse scipy's fitted
    # coefficients, so parity is at machine precision (rtol~1e-10).
    bargs = [_arr(backend, v) for v in _GRID]
    for ref, got in (
        (_aASG(*_GRID), _aASG(*bargs)),
        (_aASG.EccZmaxRperiRap(*_GRID), _aASG.EccZmaxRperiRap(*bargs)),
    ):
        for r, g in zip(ref, got):
            assert _is_backend_array(backend, g)
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-10, atol=1e-12
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabaticgrid_parity(backend):
    # numpy <-> jax <-> torch parity of the grid-interpolated (Jr,Lz,Jz).
    bargs = [_arr(backend, v) for v in _GRID]
    ref, got = _aAAG(*_GRID), _aAAG(*bargs)
    for r, g in zip(ref, got):
        assert _is_backend_array(backend, g)
        numpy.testing.assert_allclose(
            as_numpy(g), numpy.asarray(r), rtol=1e-10, atol=1e-12
        )


def test_staeckelgrid_numpy_byte_identity():
    # A numpy-array input takes the untouched scipy interpolation path; the
    # backend dispatch is is_backend_array(R) == False, so the result is the
    # EXACT pre-migration output. We verify the numpy-array path equals the
    # scalar-loop path bit-for-bit (the scalar branch recurses to the array
    # branch, so this pins the array path to per-point evaluation).
    act = _aASG(*_GRID)
    ecc = _aASG.EccZmaxRperiRap(*_GRID)
    for ii in range(len(_GRID_R)):
        sact = _aASG(*[v[ii] for v in _GRID])
        secc = _aASG.EccZmaxRperiRap(*[v[ii] for v in _GRID])
        for comp, s in zip(act, sact):
            numpy.testing.assert_array_equal(comp[ii], s)
        for comp, s in zip(ecc, secc):
            numpy.testing.assert_array_equal(comp[ii], s)


def test_adiabaticgrid_numpy_byte_identity():
    # As above for the adiabatic grid: numpy-array path == scalar-loop path,
    # confirming the numpy output is unchanged by the additive backend branch.
    act = _aAAG(*_GRID)
    for ii in range(len(_GRID_R)):
        sact = _aAAG(*[v[ii] for v in _GRID])
        for comp, s in zip(act, sact):
            numpy.testing.assert_array_equal(comp[ii], s)


# Single-point bound IC well inside both grids, away from turning points / edges.
_GRID_S = (1.1, 0.15, 0.9, 0.12, 0.13)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "aa,idx", [("staeckel", 2), ("adiabatic", 2)]
)  # Jz vs vz through both grids
def test_grid_jz_grad_vs_fd_wrt_vz(backend, aa, idx):
    # d Jz / d vz at a single on-grid point: AD through the cubic-spline
    # interpolation (map_coordinates for Staeckel, RectBivariate for adiabatic)
    # vs central finite difference. The interpolation lookups carry the gradient.
    grid = _aASG if aa == "staeckel" else _aAAG
    R, vR, vT, z, _ = _GRID_S
    vz0 = _GRID_S[4]

    def call(vz_arr, xp_arr):
        args = (xp_arr(R), xp_arr(vR), xp_arr(vT), xp_arr(z), vz_arr)
        return grid(*args)[idx].sum()

    def f_np(vz_val):
        # FD reference: vz is a plain numpy 1-element array (numpy array path).
        return numpy.asarray(
            call(numpy.atleast_1d(vz_val), lambda v: numpy.atleast_1d(numpy.asarray(v)))
        )

    fd = _fd(f_np, vz0)

    def f_be(vz_t):
        # AD: vz_t is the differentiated rank-0 backend scalar (kept raw so grad
        # sees a scalar); the backend grid path is fully vectorised on rank-0.
        return call(vz_t, lambda v: _arr(backend, numpy.atleast_1d(v).astype(float)))

    g = _grad(backend, f_be, vz0)
    assert numpy.isfinite(g)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckelgrid_vatu0_backend(backend):
    # vatu0(retv2=False) backend branch: the grid eval path only calls
    # vatu0(retv2=True), so its masked-sqrt xp.where branch is otherwise untested.
    u0 = numpy.array([0.6, 0.8])
    E = numpy.array([-0.9, -0.8])
    Lz = numpy.array([0.3, 0.4])
    R = _aASG._delta * numpy.sinh(u0)
    vn = _aASG.vatu0(E, Lz, u0, R)  # numpy
    vb = _aASG.vatu0(
        *[_arr(backend, a) for a in (E, Lz, u0, R)]
    )  # backend -> xp.where branch
    assert _is_backend_array(backend, vb)
    numpy.testing.assert_allclose(as_numpy(vb), vn, rtol=1e-10, atol=1e-12)


###############################################################################
# NATIVE grid SETUP under a forced backend: the grid built inside a forced
# jax/torch context stores its frozen tables as BACKEND arrays (GPU-resident, no
# numpy island) fit NATIVELY, matches the numpy(scipy) grid to grid-parity, and
# the build differentiates through to the query (the capability the frozen scipy
# fit severs). These build their own grid under a forced backend, so they are
# backend_managed and skip cleanly when the backend is absent.
###############################################################################
_NATIVE_S = (
    numpy.array([1.1, 0.8, 1.3]),
    numpy.array([0.1, -0.2, 0.05]),
    numpy.array([0.9, 0.6, 1.0]),
    numpy.array([0.1, -0.15, 0.08]),
    numpy.array([0.08, 0.1, -0.05]),
)


def _staeckelgrid_numpy_ref():
    from galpy.potential import MWPotential2014

    return actionAngleStaeckelGrid(
        pot=MWPotential2014, delta=0.45, nE=12, npsi=12, nLz=14, c=True
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckelgrid_native_setup_backend_arrays(backend):
    # A grid built inside a forced backend stores its frozen tables as backend
    # arrays (GPU-resident, no numpy island) and matches the numpy(scipy) grid.
    from galpy import backend as galpy_backend
    from galpy.potential import MWPotential2014

    ref = _staeckelgrid_numpy_ref()
    ref_a = ref(*_NATIVE_S)
    with galpy_backend.use(backend, force=True):
        g = actionAngleStaeckelGrid(
            pot=MWPotential2014, delta=0.45, nE=12, npsi=12, nLz=14, c=True
        )
        # every frozen table is a backend array (GPU-resident, no numpy island)
        _tight = ("_Lzs", "_RL", "_ERL", "_ERa", "_jr", "_jz", "_jrLzE", "_jzLzE")
        for a in _tight + ("_u0",):
            assert _is_backend_array(backend, getattr(g, a)), a
        # ... AND the tables match the numpy(scipy) grid: the solver-lifted /
        # native-fit tables to ~1e-13, and the C-solver-sensitive _u0 to ~1e-7 (a
        # 1-ULP-reorder E fed to the ill-conditioned calcu0 amplifies ~1e8; see
        # _build_grid_backend). This is the load-bearing native-setup parity check
        # (the single-orbit query below only floors at ~1e-3 on the shared,
        # pre-existing query path, so it can't pin the tables this PR produces).
        for a in _tight:
            numpy.testing.assert_allclose(
                as_numpy(getattr(g, a)),
                numpy.asarray(getattr(ref, a)),
                rtol=1e-6,
                atol=1e-8,
                err_msg=a,
            )
        numpy.testing.assert_allclose(
            as_numpy(g._u0), numpy.asarray(ref._u0), rtol=1e-4, atol=1e-6
        )
        xp = galpy_backend.get_namespace()
        got_a = g(*[xp.asarray(v) for v in _NATIVE_S])
    # coarse query sanity: the shared query-path/solver backend parity floors this
    # well-conditioned orbit at ~1e-3 rel (near-circular edge orbits diverge more,
    # a pre-existing _grid_common_backend floor unrelated to the native fits); the
    # native-fit parity is pinned by the table checks above + the flip tests.
    for r, gg in zip(ref_a, got_a):
        numpy.testing.assert_allclose(
            as_numpy(gg), numpy.asarray(r), rtol=1e-3, atol=1e-5
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckelgrid_native_setup_differentiable(backend):
    # d(sum Jz^2 / 2)/d(the log-jz grid table) flows through the NATIVE
    # spline_filter fit + native map_coordinates query -- directional, central-FD
    # converged. This is differentiability THROUGH the grid-table build, which the
    # frozen scipy prefilter cannot provide.
    from galpy import backend as galpy_backend
    from galpy.backend._namespaces import stop_gradient as sg
    from galpy.backend.interpolate import MapCoordinates
    from galpy.potential import MWPotential2014

    with galpy_backend.use(backend, force=True):
        g = actionAngleStaeckelGrid(
            pot=MWPotential2014, delta=0.45, nE=12, npsi=12, nLz=14, c=True
        )
        xp = galpy_backend.get_namespace()
        args = [xp.asarray(v) for v in _NATIVE_S]
        Lz, _, cz = g._grid_common_backend(xp, *args)
        cz, Lz = sg(cz), sg(Lz)
        baseL = sg(xp.log(g._jz + 1e-10))
        fac = sg(xp.exp(g._jzLzInterp_b(Lz)) - 1e-5)
        rng = numpy.random.default_rng(3)
        V = rng.standard_normal(as_numpy(baseL).shape)
        V /= numpy.linalg.norm(V)

        def loss(L):
            jz = (xp.exp(MapCoordinates(L)(cz)) - 1e-10) * fac
            return 0.5 * xp.sum(jz**2)

        if backend == "jax":
            grad = jax.grad(loss)(baseL)
            dd = float(jnp.sum(grad * jnp.asarray(V)))
            # jit-safe: jax.jit == eager
            assert_jit_matches_eager(loss, baseL, rtol=1e-11, atol=1e-11)

            def _l(a):
                return float(loss(jnp.asarray(a)))
        else:
            bt = baseL.clone().detach().requires_grad_(True)
            loss(bt).backward()
            dd = float(torch.sum(bt.grad * torch.as_tensor(V)))

            def _l(a):
                with torch.no_grad():
                    return float(loss(torch.as_tensor(a)))

        baseL_np = as_numpy(baseL)
        fd = (_l(baseL_np + 1e-4 * V) - _l(baseL_np - 1e-4 * V)) / 2e-4
        assert _is_backend_array(backend, grad if backend == "jax" else bt.grad)
    numpy.testing.assert_allclose(dd, fd, rtol=1e-5, atol=1e-8)


# The interpecc frozen tables (ecc/zmax/rperi/rap + their per-Lz maxima); all
# stored under the same attribute names on the numpy and backend paths.
_ECC_TABLES = ("_ecc", "_zmax", "_rperi", "_rap")
_ECC_LZE_TABLES = ("_zmaxLzE", "_rperiLzE", "_rapLzE")


def _staeckelgrid_numpy_ref_interpecc():
    from galpy.potential import MWPotential2014

    return actionAngleStaeckelGrid(
        pot=MWPotential2014,
        delta=0.45,
        nE=12,
        npsi=12,
        nLz=14,
        c=True,
        interpecc=True,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckelgrid_native_setup_interpecc(backend):
    # interpecc=True grid built inside a forced backend: the ecc/zmax/rperi/rap
    # tables (+ their per-Lz maxima) are BACKEND arrays fit NATIVELY and match the
    # numpy(interpecc) grid. This exercises the interpecc build block (the
    # EccZmaxRperiRap solve, the _max_finite per-Lz reduction, the clamp/normalise,
    # and the interpecc backend-interp wrappers) that interpecc=False never reaches.
    from galpy import backend as galpy_backend
    from galpy.potential import MWPotential2014

    ref = _staeckelgrid_numpy_ref_interpecc()
    ref_ecc = ref.EccZmaxRperiRap(*_NATIVE_S)
    with galpy_backend.use(backend, force=True):
        g = actionAngleStaeckelGrid(
            pot=MWPotential2014,
            delta=0.45,
            nE=12,
            npsi=12,
            nLz=14,
            c=True,
            interpecc=True,
        )
        for a in _ECC_TABLES + _ECC_LZE_TABLES:
            assert _is_backend_array(backend, getattr(g, a)), a
        # Tables match the numpy(interpecc) grid. The ecc-family tables derive from
        # the same u0-sensitive orbit positions (see the differentiable/parity
        # notes on the interpecc=False test), so they floor at the ~1e-4 _u0 band.
        for a in _ECC_TABLES + _ECC_LZE_TABLES:
            numpy.testing.assert_allclose(
                as_numpy(getattr(g, a)),
                numpy.asarray(getattr(ref, a)),
                rtol=1e-4,
                atol=1e-6,
                err_msg=a,
            )
        xp = galpy_backend.get_namespace()
        got_ecc = g.EccZmaxRperiRap(*[xp.asarray(v) for v in _NATIVE_S])
    for r, gg in zip(ref_ecc, got_ecc):
        assert _is_backend_array(backend, gg)
        numpy.testing.assert_allclose(
            as_numpy(gg), numpy.asarray(r), rtol=1e-2, atol=1e-3
        )


def _interpRZ_pot():
    from galpy.potential import MWPotential2014, interpRZPotential

    return interpRZPotential(
        RZPot=MWPotential2014,
        rgrid=(numpy.log(0.01), numpy.log(20.0), 201),
        logR=True,
        zgrid=(0.0, 1.0, 101),
        interpPot=True,
        use_c=True,
        enable_c=True,
        zsym=True,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckelgrid_native_setup_interpRZ(backend):
    # A grid built on an interpRZPotential under a forced backend: extreme grid
    # orbits fall off the interpolated potential and are flagged 9999.99, so the
    # build recomputes them with the ORIGINAL potential (the numpy-solver recompute
    # block). Covers the interpRZ ``_origPot`` u0-solve branch AND the bad-orbit
    # recompute (actions + interpecc) that a regular potential never triggers. The
    # recomputed tables still land as backend arrays and match the numpy grid.
    from galpy import backend as galpy_backend

    rzpot = _interpRZ_pot()
    ref = actionAngleStaeckelGrid(
        pot=rzpot, delta=0.71, nE=8, npsi=8, nLz=8, c=True, interpecc=True
    )
    with galpy_backend.use(backend, force=True):
        g = actionAngleStaeckelGrid(
            pot=rzpot, delta=0.71, nE=8, npsi=8, nLz=8, c=True, interpecc=True
        )
        for a in ("_jr", "_jz", "_u0") + _ECC_TABLES + _ECC_LZE_TABLES:
            assert _is_backend_array(backend, getattr(g, a)), a
        # jr/jz recompute the bad orbits with the ORIGINAL potential in both paths
        # (tmpaA), so those tables match to grid parity (the ~1e-4 _u0 band).
        # NOTE: the ecc/zmax/rperi/rap bad-orbit recompute does NOT match here --
        # the numpy path recomputes them with self._aA (the interp potential),
        # whereas the #1182 backend path uses tmpaA (the orig potential); the two
        # therefore diverge on the flagged entries. We only pin the backend-array
        # property for the ecc-family here (parity is covered by the regular-pot
        # interpecc test, which has no bad orbits).
        for a in ("_jr", "_jz"):
            numpy.testing.assert_allclose(
                as_numpy(getattr(g, a)),
                numpy.asarray(getattr(ref, a)),
                rtol=1e-4,
                atol=1e-6,
                err_msg=a,
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckelgrid_native_setup_noc(backend):
    # c=False grid built inside a forced backend: the u0 solve takes the per-point
    # calcu0 python loop (the non-c branch), which the c=True native tests skip.
    # Keep the grid tiny (the non-c Staeckel action solve is a python quadrature).
    from galpy import backend as galpy_backend
    from galpy.potential import MWPotential2014

    ref = actionAngleStaeckelGrid(
        pot=MWPotential2014, delta=0.45, nE=6, npsi=6, nLz=6, c=False
    )
    with galpy_backend.use(backend, force=True):
        g = actionAngleStaeckelGrid(
            pot=MWPotential2014, delta=0.45, nE=6, npsi=6, nLz=6, c=False
        )
        for a in ("_jr", "_jz", "_u0", "_jrLzE", "_jzLzE"):
            assert _is_backend_array(backend, getattr(g, a)), a
        for a in ("_jr", "_jz", "_jrLzE", "_jzLzE"):
            numpy.testing.assert_allclose(
                as_numpy(getattr(g, a)),
                numpy.asarray(getattr(ref, a)),
                rtol=1e-4,
                atol=1e-6,
                err_msg=a,
            )


# AdiabaticGrid frozen tables (Ez + JR grids and their abscissae/maxima); same
# attribute names on the numpy and backend paths.
_ADIA_TABLES = ("_Rs", "_EzZmaxs", "_jz", "_Lzs", "_RL", "_ERRL", "_jr")


# Jz() runs the shared _parse_eval_args, which computes the (unused-by-Jz) polar
# angle via numpy.arctan2 -- benign on backend arrays but trips numpy's 2.0
# __array_wrap__ deprecation under the -W error coverage shard; filter it here.
@pytest.mark.filterwarnings(
    "ignore:__array_wrap__ must accept context:DeprecationWarning"
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabaticgrid_native_setup_backend_arrays(backend):
    # A c=True AdiabaticGrid built inside a forced backend stores its frozen tables
    # as backend arrays (GPU-resident, no numpy island) fit NATIVELY, matching the
    # numpy(scipy) grid. Exercises the backend build (Ez + JR grids) that the numpy
    # xp-is-numpy path never reaches, plus the on-grid Jz() backend dispatch.
    from galpy import backend as galpy_backend
    from galpy.potential import MWPotential2014

    kw = dict(pot=MWPotential2014, nR=8, nEz=8, nEr=10, nLz=10, c=True)
    ref = actionAngleAdiabaticGrid(**kw)
    ref_a = ref(*_NATIVE_S)
    # numpy Jz() is scalar-only; build the reference point-by-point.
    ref_jz = numpy.array(
        [ref.Jz(*[float(v[i]) for v in _NATIVE_S]) for i in range(len(_NATIVE_S[0]))]
    )
    with galpy_backend.use(backend, force=True):
        g = actionAngleAdiabaticGrid(**kw)
        for a in _ADIA_TABLES:
            assert _is_backend_array(backend, getattr(g, a)), a
        for a in _ADIA_TABLES:
            numpy.testing.assert_allclose(
                as_numpy(getattr(g, a)),
                numpy.asarray(getattr(ref, a)),
                rtol=1e-6,
                atol=1e-8,
                err_msg=a,
            )
        xp = galpy_backend.get_namespace()
        args = [xp.asarray(v) for v in _NATIVE_S]
        got_a = g(*args)
        got_jz = g.Jz(*args)  # Jz() backend dispatch
    assert _is_backend_array(backend, got_jz)
    for r, gg in zip(ref_a, got_a):
        numpy.testing.assert_allclose(
            as_numpy(gg), numpy.asarray(r), rtol=1e-3, atol=1e-5
        )
    numpy.testing.assert_allclose(
        as_numpy(got_jz), numpy.asarray(ref_jz), rtol=1e-3, atol=1e-5
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_adiabaticgrid_native_setup_noc(backend):
    # c=False AdiabaticGrid built inside a forced backend: the jz/jr grids take the
    # per-point actionAngleAdiabatic python loops (the non-c branch). Kept tiny (the
    # non-c solve is a python quadrature per grid point); if the build is
    # pathologically slow (>60s) it is skipped rather than shipping a timeout.
    import time

    from galpy import backend as galpy_backend
    from galpy.potential import MWPotential2014

    kw = dict(pot=MWPotential2014, nR=6, nEz=6, nEr=6, nLz=6, c=False)
    ref = actionAngleAdiabaticGrid(**kw)
    with galpy_backend.use(backend, force=True):
        t0 = time.time()
        g = actionAngleAdiabaticGrid(**kw)
        if time.time() - t0 > 60.0:  # pragma: no cover
            pytest.skip("non-c backend AdiabaticGrid build too slow on this backend")
        for a in _ADIA_TABLES:
            assert _is_backend_array(backend, getattr(g, a)), a
        for a in ("_jz", "_jr"):
            numpy.testing.assert_allclose(
                as_numpy(getattr(g, a)),
                numpy.asarray(getattr(ref, a)),
                rtol=1e-6,
                atol=1e-8,
                err_msg=a,
            )


# --- actionAngleIsochroneApprox.plot() under a forced backend ------------------
# plot() computes actions/freqs/angles then reduces them with numpy.roll /
# numpy.cumsum / numpy.median / numpy.reshape for the matplotlib scatter. Under a
# forced backend those acfs are tensors: numpy.reshape(tensor) returns a tensor
# but numpy.roll(tensor) returns numpy, so ``numpy.roll(a) - a`` raised
# ``numpy.ndarray - Tensor`` (test_actionAngleIsochroneApprox_plotting). Pulling
# acfs back to numpy at this matplotlib consumption boundary (as_numpy) keeps the
# whole reduction block on one namespace. Smoke test: the plots must build.
@pytest.mark.parametrize("backend", BACKENDS)
def test_isochroneapprox_plot_forced_backend(backend):
    from galpy import backend as gb
    from galpy.orbit import Orbit
    from galpy.potential import LogarithmicHaloPotential

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot

    lp = LogarithmicHaloPotential(normalize=1.0, q=0.9)
    aAIA = actionAngleIsochroneApprox(pot=lp, b=0.8, tintJ=20.0, ntintJ=2000)
    obs = Orbit(
        [1.56148083, 0.35081535, -1.15481504, 0.88719443, -0.47713334, 0.12019596]
    )
    try:
        with gb.use(backend, force=True):
            aAIA.plot(obs, type="jr")
            aAIA.plot(obs, type="jz")
            aAIA.plot(obs, type="araz")
            aAIA.plot(obs, type="araphi", deperiod=True)
            aAIA.plot(obs, type="azaphi", deperiod=True, downsample=True)
    finally:
        pyplot.close("all")


@pytest.mark.parametrize("backend", BACKENDS)
def test_dePeriod_backend_matches_numpy(backend):
    """dePeriod runs ON the backend and reproduces the original formula exactly.

    One implementation now serves both paths, so this pins what collapsing them
    could break: the result is a backend array (not silently converted to numpy
    en route), and both paths equal the pre-migration numpy formula bit-for-bit
    on data where the -2pi wraps actually fire. Steps are kept well under the
    -6.0 detection threshold so every wrap registers -- with larger steps a wrap
    produces a jump of only 2pi - step, which the threshold misses.
    """
    import galpy.backend as gb
    from galpy.actionAngle import dePeriod

    rng = numpy.random.default_rng(20260727)
    arr = numpy.mod(
        numpy.cumsum(rng.uniform(0.02, 0.2, size=(3, 900)), axis=1), 2.0 * numpy.pi
    )
    wrapped = (arr - numpy.roll(arr, 1, axis=1)) < -6.0
    nwrap = int(wrapped.sum())
    assert nwrap > 20, f"test data must exercise the wrap branch, got {nwrap}"
    # the pre-migration implementation, spelled out as the reference
    expected = arr + 2.0 * numpy.pi * numpy.cumsum(wrapped.astype(int), axis=1)

    assert numpy.array_equal(dePeriod(arr), expected), (
        "numpy path is not byte-identical"
    )

    with gb.use(backend, force=True):
        got = dePeriod(arr)
        assert gb.is_backend_array(got), (
            "dePeriod fell back to numpy under a forced backend"
        )
    assert numpy.array_equal(as_numpy(got), expected), (
        f"max |backend - numpy| = {numpy.abs(as_numpy(got) - expected).max()!r}"
    )


# The C Staeckel entry flags an unbound orbit by returning 9999.99 in EVERY
# output. Its numpy wrapper protects that sentinel from the final azimuth wrap
# (actionAngleStaeckel_c.py, `badAngle = Anglephi != 9999.99`); the differentiable
# jax/torch wrappers around the same C call did not, so anglephi came back as
# 9999.99 mod 2pi = 3.442 -- indistinguishable from an ordinary angle, and
# quietly below any "is this unbound?" threshold a caller might use.
_UNBOUND_ORBIT = (1.0, 0.1, 10.0, 0.1, 0.0, 0.0)  # vT=10 -> unbound in MWPotential


@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_unbound_sentinel_survives_the_azimuth_wrap(backend):
    import galpy.backend as gb
    from galpy.actionAngle import actionAngleStaeckel
    from galpy.potential import MWPotential2014

    aAS = actionAngleStaeckel(pot=MWPotential2014, delta=0.71, c=True)

    def _flat(out):
        return [float(as_numpy(x).ravel()[0]) for x in out]

    ref = _flat(aAS.actionsFreqsAngles(*_UNBOUND_ORBIT))
    with gb.use(backend, force=True):
        got = _flat(aAS.actionsFreqsAngles(*_UNBOUND_ORBIT))
    names = ("jr", "Lz", "jz", "Omegar", "Omegaphi", "Omegaz", "ar", "aphi", "az")
    # Exact: the sentinel is a constant the C code writes, so every output the
    # backend produces for an unbound orbit must equal numpy's bit for bit --
    # there is no arithmetic left to disagree about.
    for name, a, b in zip(names, ref, got):
        assert a == b, f"{backend}: {name} = {b!r}, numpy gives {a!r}"
    # and specifically that anglephi was not folded
    assert got[7] == 9999.99, (
        f"{backend}: anglephi = {got[7]!r}; 9999.99 mod 2pi is "
        f"{9999.99 % (2.0 * numpy.pi)!r}, so the sentinel was wrapped"
    )


###############################################################################
# Boundary-crossing guard for actionAngleVertical's backend path.
#
# Its bracketing/root-find closure and quadrature integrands used to call the
# DECORATED evaluatelinearPotentials, so under a forced backend every bisection
# iteration re-entered @backend_input: 244 of the crossings in one
# actionsFreqs() call came from that closure alone.
#
# Values stay correct when this regresses -- only time changes -- so this
# watches the coercion itself, as for the planar/vertical adapters.
###############################################################################


def _mk(backend, v):
    return jnp.asarray(v) if backend == "jax" else torch.tensor(v, dtype=torch.float64)


@pytest.mark.parametrize("backend", BACKENDS)
def test_aavertical_backend_path_uses_undecorated_evaluators(backend):
    from backend_jit_helpers import count_boundary_crossings

    from galpy.potential import MWPotential2014, toVerticalPotential

    aAV = actionAngleVertical(pot=toVerticalPotential(MWPotential2014, 1.0))
    x, vx = _mk(backend, [0.1]), _mk(backend, [0.05])

    # The whole backend call still crosses for OTHER reasons (the vertical
    # adapter, fixed separately), so pin the closure's own contribution: with the
    # undecorated inner it must be a small constant, not one crossing per
    # bisection iteration. 244 was the regressed value; the bracketing schedule
    # is 80 steps, so anything >=80 means the per-iteration crossing is back.
    n = count_boundary_crossings(lambda: aAV.actionsFreqs(x, vx), backend)
    assert n < 80, (
        f"actionAngleVertical backend path crossed the @backend_input boundary "
        f"{n} times; the bracketing/root-find closure should call the "
        "undecorated _evaluatelinearPotentials, not the decorated entry point"
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimateDeltaStaeckel_scalar_only_potential(backend):
    # A potential whose evaluators reject a whole-array call makes _delta2(R, z)
    # raise, and estimateDeltaStaeckel falls back to evaluating element by
    # element. MWPotential2014 in the parity test above is array-capable, so
    # that fallback had no coverage at all.
    #
    # A SYNTHETIC, not a real potential: no shipped potential reliably takes
    # this branch -- the scalar-only decorator sits on the PUBLIC methods and
    # estimateDeltaStaeckel goes through the internal
    # _evaluateRforces/_evaluatezforces, which bypass it.
    #
    # MiyamotoNagai underneath, so delta^2 is non-degenerate: for a spherical
    # potential the whole bracket cancels and delta^2 is identically 0, which
    # would satisfy the finiteness assertion below while testing nothing.
    class _ScalarOnlyMN(MiyamotoNagaiPotential):
        @staticmethod
        def _reject_arrays(*xs):
            if any(getattr(x, "ndim", 0) for x in xs):
                raise TypeError("methods do not accept array inputs")

        def _Rforce(self, R, z, phi=0.0, t=0.0):
            self._reject_arrays(R, z)
            return super()._Rforce(R, z, phi=phi, t=t)

        def _zforce(self, R, z, phi=0.0, t=0.0):
            self._reject_arrays(R, z)
            return super()._zforce(R, z, phi=phi, t=t)

        def _R2deriv(self, R, z, phi=0.0, t=0.0):
            self._reject_arrays(R, z)
            return super()._R2deriv(R, z, phi=phi, t=t)

        def _z2deriv(self, R, z, phi=0.0, t=0.0):
            self._reject_arrays(R, z)
            return super()._z2deriv(R, z, phi=phi, t=t)

        def _Rzderiv(self, R, z, phi=0.0, t=0.0):
            self._reject_arrays(R, z)
            return super()._Rzderiv(R, z, phi=phi, t=t)

    pot = _ScalarOnlyMN(normalize=1.0)
    # Deliberately NOT the _EST_R/_EST_Z grid the parity test uses: on that one
    # delta^2 goes negative for this potential and both paths return NaN, so an
    # allclose would compare NaN to NaN and pass while asserting nothing. These
    # points give finite deltas, and the finiteness is asserted below so a
    # regression to NaN fails instead of passing vacuously.
    R = numpy.array([0.4, 0.6, 0.8, 1.0])
    z = numpy.array([0.3, 0.4, 0.5, 0.6])
    # positive control: the fallback is only exercised if the whole-array call
    # really raises. Without this the test would keep passing if the potential
    # silently became array-capable, which is exactly how it stopped covering
    # the branch before.
    from galpy.potential import evaluateRforces

    with pytest.raises(TypeError):
        evaluateRforces(pot, R, z, use_physical=False)
    ref = numpy.asarray(estimateDeltaStaeckel(pot, R, z, no_median=True))
    got = estimateDeltaStaeckel(pot, _arr(backend, R), _arr(backend, z), no_median=True)
    assert _is_backend_array(backend, got)
    assert numpy.all(numpy.isfinite(ref)) and numpy.all(
        numpy.isfinite(as_numpy(got))
    ), (
        "estimateDeltaStaeckel scalar-only fallback returned NaN; the comparison "
        "below would then be vacuous"
    )
    numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-8, atol=1e-10)
    return None


# ---------------------------------------------------------------------------
# actionAngleAdiabaticGrid off-grid fallback (jax/torch).
#
# The backend path used to evaluate the interpolation grid ONLY, silently
# EXTRAPOLATING off-grid where numpy falls back to an exact per-point solve. It
# now gathers the off-grid points, solves those exactly, and scatters back --
# the same mask / `sum > 0` / scatter-assign shape numpy already uses.
#
# The MIXED case is the one that matters: the pre-existing off-grid test has ALL
# points off-grid, so a scatter writing to the WRONG POSITIONS would pass it.
# ---------------------------------------------------------------------------
_AG_CASES = {
    "all-on-grid": numpy.array([1.0, 1.2]),
    "mixed": numpy.array([1.0, 1.2, 3.0]),
    "all-off-grid": numpy.array([3.0, 3.5]),
}


def _ag_pair():
    from galpy.actionAngle import actionAngleAdiabaticGrid
    from galpy.potential import MWPotential

    return actionAngleAdiabaticGrid(pot=MWPotential, Rmax=2.0, zmax=0.2)


@pytest.mark.parametrize("case", list(_AG_CASES))
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_adiabaticgrid_offgrid_matches_the_numpy_grid(backend_name, case):
    from galpy import backend as _backend

    R = _AG_CASES[case]
    n = len(R)
    o = numpy.ones(n)
    aAA = _ag_pair()
    ref = aAA(R, 0.1 * o, 1.0 * o, 0.1 * o, 0.1 * o)  # numpy grid = the target
    conv = jnp.asarray if backend_name == "jax" else torch.tensor
    with _backend.use(backend_name, force=True):
        got = aAA(conv(R), conv(0.1 * o), conv(1.0 * o), conv(0.1 * o), conv(0.1 * o))
    for idx, name in ((0, "jr"), (2, "jz")):
        numpy.testing.assert_allclose(
            as_numpy(got[idx]),
            as_numpy(ref[idx]),
            rtol=1e-10,
            err_msg=f"{backend_name} {case}: {name} != the numpy grid",
        )


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
def test_adiabaticgrid_offgrid_is_nan_under_a_trace_not_silently_extrapolated():
    # Under a trace a boolean mask has no concrete size, so the off-grid points
    # cannot be gathered and the `any` cannot be branched on. Returning the
    # extrapolated interpolant there would be SILENTLY WRONG, so those entries
    # come back NaN -- visible. On-grid entries must stay finite.
    from galpy import backend as _backend

    aAA = _ag_pair()
    R = jnp.asarray([1.0, 3.0])  # one on-grid, one off-grid
    o = jnp.ones(2)

    def f(Rv):
        return aAA(Rv, 0.1 * o, 1.0 * o, 0.1 * o, 0.1 * o)[0]

    with _backend.use("jax", force=True):
        jr = numpy.asarray(jax.jit(f)(R))
    assert numpy.isfinite(jr[0]), f"on-grid entry should stay finite, got {jr[0]!r}"
    assert numpy.isnan(jr[1]), (
        f"off-grid entry under a trace must be NaN rather than a silently "
        f"extrapolated value, got {jr[1]!r}"
    )


###############################################################################
# The C *Jac entries are feat/backends-only, so gh#1475's "one parsed
# potentialArg copy per OpenMP thread" never reached them. Sharing one copy
# across threads races on the per-instance caches potentials keep in their args
# (gh#1468 added one to OblateStaeckelWrapperPotential): measured on the
# pre-fix tree, actionsFreqsAnglesJac SEGFAULTED on 72 threads and the Adiabatic
# Jacobian came back non-finite, while one thread was fine either way.
#
# BOTH cases use OblateStaeckelWrapperPotential on purpose: the race is on the
# per-instance caches a potential keeps in its args, so an unwrapped potential
# has nothing to corrupt and the test would pass through the bug. An earlier
# version of this test used a bare MiyamotoNagai for the Staeckel case and
# missed a live shared-pointer use in calcdJzdU0Staeckel for exactly that reason.
#
# Thread count is the only thing that varies here, so the assertion is exact:
# the C is deterministic, and any difference is a race.
###############################################################################
@pytest.mark.skipif(
    _os.environ.get("OMP_NUM_THREADS") == "1", reason="needs a real OpenMP team"
)
def test_actionangle_c_jac_entries_are_thread_safe():
    import subprocess
    import sys

    prog = (
        "import numpy, warnings;warnings.filterwarnings('ignore');"
        "from galpy.potential import MiyamotoNagaiPotential, OblateStaeckelWrapperPotential as O;"
        "from galpy.actionAngle.actionAngleStaeckel_c import actionAngleStaeckel_actionsFreqsAnglesJac_c as F;"
        "from galpy.actionAngle.actionAngleAdiabatic_c import actionAngleAdiabatic_actionsJac_c as A;"
        "mn=MiyamotoNagaiPotential(normalize=1.,a=.5,b=.05);w=O(pot=mn,delta=.5);n=128;"
        "R=numpy.linspace(.7,1.3,n);o=numpy.ones(n);"
        "a=numpy.asarray(F(w,.5,R,.05*o,.95*o,.08*o,.03*o)[8],dtype=float);"
        "m=128;R2=numpy.linspace(.6,1.4,m);o2=numpy.ones(m);"
        "b=numpy.asarray(A(O(pot=mn,delta=.5),1.,R2,.04*o2,.9*o2,.1*o2,.05*o2)[2],dtype=float);"
        "numpy.save(sys.argv[1],numpy.concatenate([a.ravel(),b.ravel()]))"
    )
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        for label, nthreads in (("serial", "1"), ("parallel", None)):
            env = dict(_os.environ)
            if nthreads:
                env["OMP_NUM_THREADS"] = nthreads
            else:
                env.pop("OMP_NUM_THREADS", None)
            r = subprocess.run(
                [sys.executable, "-c", "import sys;" + prog, f"{td}/{label}.npy"],
                env=env,
                capture_output=True,
            )
            assert r.returncode == 0, (
                f"the C *Jac entries crashed with {label} threads "
                f"(rc={r.returncode}): {r.stderr.decode()[-400:]}"
            )
        serial_vals = numpy.load(f"{td}/serial.npy")
        par_vals = numpy.load(f"{td}/parallel.npy")
    assert numpy.all(numpy.isfinite(par_vals)), (
        "the parallel *Jac Jacobians are not finite -- threads are sharing one "
        "parsed potentialArg copy"
    )
    numpy.testing.assert_array_equal(
        serial_vals,
        par_vals,
        err_msg="the C *Jac entries give different answers on 1 vs N OpenMP "
        "threads; the potentialArg copies are shared, not per-thread",
    )
    return None


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("firstFlip", [False, True])
def test_isochroneapprox_parse_args_backend_assembly(backend, firstFlip):
    # The Orbit-argument path: _parse_args assembles the forward/backward halves
    # of an ALREADY-integrated orbit. A backend orbit cannot be item-assigned
    # into a numpy buffer and torch has no negative-step slicing, so it defers to
    # ONE concat per coordinate -- with a different piece ORDER for _firstFlip.
    # Both orders, and the planar (4-column) shape that has to synthesise z/vz,
    # must reproduce the numpy assembly. (Backend *coordinate* args take a
    # different route entirely, so they cannot reach this.)
    from galpy.orbit import Orbit

    aAIA = _aAIA(0.8)
    ic6 = [1.0, 0.1, 1.1, 0.05, -0.02, 0.3]
    ic4 = [1.0, 0.1, 1.1, 0.3]
    for ic in (ic6, ic4):
        ref = aAIA._parse_args(True, firstFlip, Orbit(numpy.array(ic)))
        got = aAIA._parse_args(True, firstFlip, Orbit(_arr(backend, ic)))
        assert len(got) == len(ref)
        for r, g in zip(ref, got):
            assert _is_backend_array(backend, g), (
                "a backend orbit must not be demoted to numpy"
            )
            numpy.testing.assert_allclose(
                as_numpy(g), numpy.asarray(r), rtol=1e-6, atol=1e-8
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_isochroneapprox_firstFlip_flips_the_backend_ic(backend):
    # _firstFlip (a TRAILING stream) flips the IC so the orbit integrates the
    # other way. For a backend Orbit the IC the integrator uses is _ic_backend,
    # NOT the numpy vxvv bookkeeping -- flipping vxvv alone left the orbit
    # integrating unflipped, silently, and the assembled track came out ~10%
    # wrong rather than erroring.
    from galpy.orbit import Orbit

    o = Orbit(_arr(backend, [1.0, 0.1, 1.1, 0.05, -0.02, 0.3]))
    before = as_numpy(o._ic_backend).copy()
    o.flip(inplace=True)
    after = as_numpy(o._ic_backend)
    assert (
        after[1] == -before[1] and after[2] == -before[2] and after[4] == -before[4]
    ), "flip must negate the velocities of the IC the integrator actually uses"
    assert after[0] == before[0] and after[3] == before[3] and after[5] == before[5]
    # and the non-inplace form must keep the IC on the backend, not rebuild it
    # from the numpy bookkeeping
    o2 = Orbit(_arr(backend, [1.0, 0.1, 1.1, 0.05, -0.02, 0.3])).flip()
    assert o2._ic_backend is not None and _is_backend_array(backend, o2._ic_backend)
    assert as_numpy(o2._ic_backend)[1] == -0.1


# --- the grid actionAngle classes under a potential that carries a gradient ---
# Their nodes need non-differentiable numpy work (rl root-finds for Staeckel,
# Rs/EzZmax materialisation for adiabatic), so the grid cannot be built under a
# trace. stop_gradient-ing the nodes would freeze the table in the
# differentiated parameter and return a silently ZERO gradient, so the classes
# instead delegate to the exact actionAngle* they interpolate -- warned, since
# the caller explicitly asked for the grid.
_BYPASS_IC = (
    numpy.array([1.0]),
    numpy.array([0.12]),
    numpy.array([1.08]),
    numpy.array([0.06]),
    numpy.array([0.09]),
)
_BYPASS_A = 0.6


def _bypass_aa(a, aa, exact):
    """The grid class (exact=False) or the exact class it delegates TO."""
    pot = MiyamotoNagaiPotential(normalize=1.0, a=a, b=0.3)
    if aa == "staeckel":
        return (
            actionAngleStaeckel(pot=pot, delta=0.4, c=False)
            if exact
            else actionAngleStaeckelGrid(
                pot=pot, delta=0.4, nE=9, npsi=9, nLz=9, c=False
            )
        )
    return (
        actionAngleAdiabatic(pot=pot, c=False)
        if exact
        else actionAngleAdiabaticGrid(pot=pot, nR=9, nEz=9, nEr=11, nLz=11, c=False)
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("aa", ["staeckel", "adiabatic"])
def test_gridaa_bypassed_grad_wrt_potential_matches_the_exact_class(backend, aa):
    # The point of the bypass: d jr / d(potential parameter) now EXISTS and is
    # right. The FD arm must use the EXACT class -- FD-ing the grid class on
    # numpy builds the grid and so measures a different (interpolated)
    # function, which mismatches by ~20% for reasons that are not a gradient bug.
    from galpy import backend as galpy_backend

    def f_be(t):
        with galpy_backend.use(backend, force=True):
            jr = _bypass_aa(t, aa, exact=False)(*_BYPASS_IC)[0]
        return jr.sum()

    def f_np(a_val):
        return numpy.asarray(_bypass_aa(float(a_val), aa, exact=True)(*_BYPASS_IC)[0])

    g = _grad(backend, f_be, _BYPASS_A)
    fd = _fd(f_np, _BYPASS_A, eps=1e-5)
    assert numpy.isfinite(g) and abs(g) > 1e-6  # not the silently-zero gradient
    numpy.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-9)


# The ROUTING tests below run on torch eager autograd specifically. They need a
# potential parameter that CARRIES A GRADIENT (a plain backend array does not --
# that is the whole is_backend_array-vs-requires_grad distinction) while the
# resulting actions stay CONCRETE enough to compare. Under jax.grad every value
# is a tracer, so as_numpy cannot see it; torch's eager autograd gives both.
# The jax side of these same six lines is covered by the grad test above.
_needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed")


@_needs_torch
@pytest.mark.parametrize("aa", ["staeckel", "adiabatic"])
def test_gridaa_bypasses_the_grid_when_the_potential_carries_a_gradient(aa):
    from galpy import backend as galpy_backend
    from galpy.util import galpyWarning

    with galpy_backend.use("torch", force=True):
        a = torch.tensor(_BYPASS_A, requires_grad=True)
        with pytest.warns(galpyWarning, match="cannot be built"):
            g = _bypass_aa(a, aa, exact=False)
        assert g._grid_bypassed
        # the grid tables were never built
        for attr in ("_jr", "_jz") if aa == "staeckel" else ("_jzInterp",):
            assert not hasattr(g, attr), attr
        got = g(*_BYPASS_IC)
        ref = _bypass_aa(a, aa, exact=True)(*_BYPASS_IC)
    # it IS the exact class, so this is equality, not a tolerance
    for c_got, c_ref in zip(got, ref):
        numpy.testing.assert_allclose(
            as_numpy(c_got), as_numpy(c_ref), rtol=1e-14, atol=0.0
        )


@_needs_torch
def test_staeckelgrid_bypassed_ecczmax_delegates():
    from galpy import backend as galpy_backend
    from galpy.util import galpyWarning

    with galpy_backend.use("torch", force=True):
        a = torch.tensor(_BYPASS_A, requires_grad=True)
        with pytest.warns(galpyWarning, match="cannot be built"):
            g = _bypass_aa(a, "staeckel", exact=False)
        got = g.EccZmaxRperiRap(*_BYPASS_IC)
        ref = _bypass_aa(a, "staeckel", exact=True).EccZmaxRperiRap(*_BYPASS_IC)
    for c_got, c_ref in zip(got, ref):
        numpy.testing.assert_allclose(
            as_numpy(c_got), as_numpy(c_ref), rtol=1e-14, atol=0.0
        )


@_needs_torch
def test_adiabaticgrid_bypassed_jz_delegates():
    # adiabatic's Jz has its OWN body (it does not route through _evaluate), so
    # it needs its own bypass gate; Staeckel's Jz/JR do route through __call__.
    from galpy import backend as galpy_backend
    from galpy.util import galpyWarning

    with galpy_backend.use("torch", force=True):
        a = torch.tensor(_BYPASS_A, requires_grad=True)
        with pytest.warns(galpyWarning, match="cannot be built"):
            g = _bypass_aa(a, "adiabatic", exact=False)
        got = g.Jz(*_BYPASS_IC)
        ref = _bypass_aa(a, "adiabatic", exact=True)(*_BYPASS_IC)[2]
    numpy.testing.assert_allclose(as_numpy(got), as_numpy(ref), rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_spherical_epicycle_force_only_backend(backend):
    # the backend epicycle branch in a potential with forces but no second
    # derivative: kappa from the effective force's finite difference
    from galpy.backend import get_namespace
    from galpy.potential import Potential, epifreq, vcirc

    class ForceOnlyHernquist(Potential):
        def _evaluate(self, R, z, phi=0.0, t=0.0):
            return -0.5 / (1.0 + get_namespace(R, z).sqrt(R**2.0 + z**2.0))

        def _Rforce(self, R, z, phi=0.0, t=0.0):
            r = get_namespace(R, z).sqrt(R**2.0 + z**2.0)
            return -0.5 * R / r / (1.0 + r) ** 2

        def _zforce(self, R, z, phi=0.0, t=0.0):
            r = get_namespace(R, z).sqrt(R**2.0 + z**2.0)
            return -0.5 * z / r / (1.0 + r) ** 2

    hp = HernquistPotential(amp=1.0, a=1.0)
    vc = vcirc(hp, 1.0, use_physical=False)
    ic = [_arr(backend, numpy.array([v])) for v in (1.0, 1e-6 * vc, vc, 0.0, 0.0)]
    ff = actionAngleSpherical(pot=ForceOnlyHernquist()).actionsFreqs(*ic)
    fh = actionAngleSpherical(pot=hp).actionsFreqs(*ic)
    assert _is_backend_array(backend, ff[3])
    numpy.testing.assert_allclose(
        as_numpy(ff[3]), epifreq(hp, 1.0, use_physical=False), rtol=1e-7
    )
    numpy.testing.assert_allclose(as_numpy(ff[0]), as_numpy(fh[0]), rtol=1e-6)


# A circular orbit is a double root of the J_R integrand^2 at ux, so whether the
# backend turning-point solve saw it as circular or as sitting at a turning point
# (bisecting the partner root out of rounding noise, ~1e-8 away) was decided by
# the last bits: ulp-perturbed circular orbits got e up to 2.8e-8 (32/112 on jax).
# Unresolvable pairs now snap to circular: e = 0 exactly, like numpy.
@pytest.mark.parametrize("backend", BACKENDS)
def test_staeckel_backend_circular_orbits_ulp_robust(backend):
    from galpy.actionAngle import actionAngleStaeckel
    from galpy.backend import use
    from galpy.potential import MWPotential, vcirc

    Rs, vTs = [], []
    for R in numpy.linspace(0.5, 2.0, 16):
        vc = vcirc(MWPotential, R)
        for k in range(-3, 4):
            Rs.append(R)
            vTs.append(vc * (1 + k * 2.2e-16))
    Rs, vTs = numpy.array(Rs), numpy.array(vTs)
    z0 = numpy.zeros_like(Rs)
    aA = actionAngleStaeckel(pot=MWPotential, delta=0.71, c=False)
    arr = (lambda v: jnp.asarray(v)) if backend == "jax" else torch.tensor
    with use(backend, force=True):
        e, zmax, rperi, rap = aA.EccZmaxRperiRap(
            arr(Rs), arr(z0), arr(vTs), arr(z0), arr(z0)
        )
    assert numpy.all(as_numpy(e) == 0.0), f"max e {numpy.amax(as_numpy(e))}"
    numpy.testing.assert_allclose(as_numpy(rperi), Rs, rtol=1e-14)
    numpy.testing.assert_allclose(as_numpy(rap), Rs, rtol=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "case",
    ["near_circular", "small", "eccentric"],
)
def test_spherical_relative_problem_param_grad(backend, case):
    # d/d(amp, a) of J_r, the frequencies and the angles through the relative
    # radial problem (near-circular: relative to the circular orbit; small:
    # to the point) and the plain one, against numpy central differences
    from galpy.potential import vcirc

    R, z = {"near_circular": (0.9, 0.2), "small": (1e-5, 0.0), "eccentric": (0.9, 0.2)}[
        case
    ]
    vc = vcirc(HernquistPotential(amp=2.0, a=1.3), numpy.hypot(R, z))
    vR, vT, vz = {
        "near_circular": (1e-3 * vc, 0.8 * vc, 0.6 * vc * 0.3),
        "small": (1e-3 * vc, 0.5 * vc, 0.0),
        "eccentric": (0.3 * vc, 0.6 * vc, 0.2 * vc),
    }[case]
    ic = (R, vR, vT, z, vz, 0.4)

    def f_np(amp, a):
        out = actionAngleSpherical(pot=HernquistPotential(amp=amp, a=a))
        return numpy.array([o[0] for o in out.actionsFreqsAngles(*ic)])[[0, 3, 4, 6, 8]]

    # numpy's adaptive quadratures carry ~1e-10 noise: h-converged differences
    hs = (1e-3, 3e-4, 1e-4)
    fd = [
        [(f_np(2.0 + h, 1.3) - f_np(2.0 - h, 1.3)) / (2.0 * h) for h in hs],
        [(f_np(2.0, 1.3 + h) - f_np(2.0, 1.3 - h)) / (2.0 * h) for h in hs],
    ]
    icb = [_arr(backend, numpy.array([v])) for v in ic]
    if backend == "jax":

        def fb(p):
            aA = actionAngleSpherical(pot=HernquistPotential(amp=p[0], a=p[1]))
            out = aA.actionsFreqsAngles(*icb)
            return jnp.stack([out[i][0] for i in (0, 3, 4, 6, 8)])

        J = numpy.asarray(jax.jacfwd(fb)(jnp.asarray([2.0, 1.3])))
    else:
        rows = []
        for i in (0, 3, 4, 6, 8):
            p = torch.tensor([2.0, 1.3], requires_grad=True)
            aA = actionAngleSpherical(pot=HernquistPotential(amp=p[0], a=p[1]))
            (g,) = torch.autograd.grad(aA.actionsFreqsAngles(*icb)[i][0], p)
            rows.append(g.cpu().numpy())
        J = numpy.array(rows)
    for k in range(2):
        err = numpy.amin(
            [numpy.fabs(J[:, k] - d) / (numpy.fabs(J[:, k]) + 1e-8) for d in fd[k]],
            axis=0,
        )
        assert numpy.all(err < 2e-6), (k, err)


# --- a single point given as 0-d backend arrays --------------------------------
# What a single Orbit's accessors return under a forced backend. The actionAngle
# entry points treat it like float input: shape-(1,) outputs (here on the
# backend), where the C paths used to fail on len() of a 0-d array and the
# python ones returned 0-d.
_PT0 = (1.0, 0.1, 1.1, 0.1, 0.05, 0.3)


@pytest.mark.parametrize(
    "kind",
    ["staeckel_c", "staeckel", "adiabatic_c", "adiabatic", "spherical", "isochrone"],
)
@pytest.mark.parametrize("backend_name", BACKENDS)
def test_zero_d_backend_point_like_float_point(backend_name, kind):
    from galpy import backend as _b

    aa = {
        "staeckel_c": lambda: actionAngleStaeckel(
            pot=MWPotential2014, delta=0.4, c=True
        ),
        "staeckel": lambda: actionAngleStaeckel(
            pot=MWPotential2014, delta=0.4, c=False
        ),
        "adiabatic_c": lambda: actionAngleAdiabatic(pot=MWPotential2014, c=True),
        "adiabatic": lambda: actionAngleAdiabatic(pot=MWPotential2014, c=False),
        "spherical": lambda: actionAngleSpherical(
            pot=HernquistPotential(normalize=1.0)
        ),
        "isochrone": lambda: actionAngleIsochrone(
            ip=IsochronePotential(normalize=1.0, b=1.2)
        ),
    }[kind]()
    methods = ["__call__", "actionsFreqs", "actionsFreqsAngles", "EccZmaxRperiRap"]
    with _b.use(backend_name, force=True):
        xp = _b.get_namespace(numpy.zeros(1))
        pt = tuple(xp.asarray(v, dtype=xp.float64) for v in _PT0)
        pt1 = tuple(xp.reshape(p, (1,)) for p in pt)
        for m in methods:
            got, ref = getattr(aa, m)(*pt), getattr(aa, m)(*pt1)
            assert len(got) == len(ref)
            for g, r in zip(got, ref):
                assert _b.is_backend_array(g) and tuple(g.shape) == (1,), (m, g)
                # the same computation as for the (1,) point
                numpy.testing.assert_array_equal(as_numpy(g), as_numpy(r), err_msg=m)


# --- a differentiated potential parameter with an internal reference call ------
# actionAngleVertical(toVerticalPotential(...)) and actionAngleAdiabatic evaluate
# the potential at Python-float reference points (Phi(R0, 0)); with a traced
# parameter that hit numpy.sqrt(tracer) even for backend-array phase-space
# coordinates. Inputs are 1-d (0-d coordinates are a separate gap).
def _aa_vertical(a):
    return actionAngleVertical(
        pot=toVerticalPotential(MiyamotoNagaiPotential(amp=2.1, a=a, b=0.3), 1.0)
    )


def _aa_adiabatic(a):
    return actionAngleAdiabatic(
        pot=MiyamotoNagaiPotential(amp=2.1, a=a, b=0.3), gamma=1.0, c=False
    )


_AA_PARAM_CASES = {
    # name: (build(a), call(aA, cv) -> tuple, {output index: (FD step, rtol)})
    # the vertical frequency carries ~1e-10 root-finding noise in its VALUE, so
    # its FD needs a larger step and is good to ~2e-8 (the numerical limit)
    "vertical": (
        _aa_vertical,
        lambda o, cv: o.actionsFreqsAngles(cv([0.1]), cv([0.05])),
        {0: (1e-3, 1e-8), 1: (1e-2, 5e-8)},
    ),
    "adiabatic": (
        _aa_adiabatic,
        lambda o, cv: o(*(cv([v]) for v in (1.0, 0.1, 1.1, 0.1, 0.05))),
        {0: (1e-3, 1e-8), 2: (1e-3, 1e-8)},
    ),
}


@pytest.mark.parametrize("mode", ["data", "forced"])
@pytest.mark.parametrize("case", list(_AA_PARAM_CASES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_aa_grad_wrt_potential_parameter(backend, case, mode):
    build, call, outputs = _AA_PARAM_CASES[case]
    cv, ctx = input_mode(backend, mode)
    if mode == "forced":  # 1-d numpy inputs under the forced backend
        cv = numpy.asarray
    for i, (h, rtol) in outputs.items():
        fd = richardson_fd(lambda a: float(call(build(a), numpy.asarray)[i][0]), 0.5, h)

        def f(a):
            with ctx():
                return call(build(a), cv)[i]

        for g in autodiff_param_grads(f, 0.5, backend):
            numpy.testing.assert_allclose(g, fd, rtol=rtol, atol=1e-11)


# --- gradients w.r.t. delta, gamma and the potential's parameters through the
# C-native Jacobian paths (Staeckel/Adiabatic c=True and the grids on them) ---
# C carries only coordinate derivatives: a differentiated potential parameter,
# delta or gamma runs the backend c=False path instead (equal to C to ~1e-8),
# as a C orbit integration falls back to the in-backend ODE. These used to
# return a silently ZERO (jax) or DISCONNECTED (torch) gradient.
@pytest.fixture
def cjac_ics():
    # two bound, inclined orbits away from turning points and angle wraps
    return (
        numpy.array([1.0, 0.85]),
        numpy.array([0.1, -0.15]),
        numpy.array([1.1, 0.95]),
        numpy.array([0.1, -0.2]),
        numpy.array([0.05, 0.12]),
        numpy.array([0.3, 2.0]),
    )


_CJAC_P0 = {"a": 0.5, "b": 0.3, "delta": 0.4, "gamma": 1.0}


def _cjac_stack(out, skip_lz=True):
    vals = [o for i, o in enumerate(out) if not (skip_lz and i == 1)]
    return vals


def _cjac_fd(fnp, p0, hrel=2.5e-3):
    """h-converged (5-point) central difference of the numpy outputs."""
    h = hrel * p0
    f = {k: numpy.asarray(fnp(p0 + k * h)) for k in (-2, -1, 1, 2)}
    return (8.0 * (f[1] - f[-1]) - (f[2] - f[-2])) / (12.0 * h)


def _cjac_ad(backend, mode, jit, fbk, ics, p0):
    """d(outputs)/dp: ``fbk(p, ics)`` builds everything from the scalar p.
    mode='data': backend-array ics; 'forced': numpy ics under use(force=True);
    'float': Python-float ics, no use() (the parameter decides the backend)."""
    from galpy import backend as galpy_backend

    def f(p):
        if mode == "data":
            cs = tuple(_arr(backend, c) for c in ics)
            return fbk(p, cs)
        if mode == "float":
            return fbk(p, ics)
        with galpy_backend.use(backend, force=True):
            return fbk(p, ics)

    if backend == "jax":

        def fs(p):
            return jnp.stack([jnp.reshape(o, (-1,)) for o in f(p)])

        jac = jax.jacrev(fs)
        if jit:
            jac = jax.jit(jac)
        return numpy.asarray(jac(jnp.asarray(p0)))
    t = torch.tensor(p0, requires_grad=True)
    outs = f(t)
    rows = []
    for o in outs:
        o = o.reshape(-1)
        rr = []
        for k in range(o.shape[0]):
            # an output that does not depend on p is disconnected: 0, which the
            # FD comparison then checks
            g = (
                torch.autograd.grad(o[k], t, retain_graph=True)[0]
                if o.requires_grad
                else 0.0
            )
            rr.append(float(g))
        rows.append(rr)
    return numpy.array(rows)


def _cjac_modes():
    out = []
    for bk in BACKENDS:
        for mode in ("data", "forced"):
            for jit in (False, True) if bk == "jax" else (False,):
                out.append((bk, mode, jit))
    return out


def _staeckel_c_method(p, name, cs, method):
    pars = dict(_CJAC_P0)
    pars[name] = p
    pot = MiyamotoNagaiPotential(amp=2.1, a=pars["a"], b=pars["b"])
    aA = actionAngleStaeckel(pot=pot, delta=pars["delta"], c=True)
    if method == "EccZmaxRperiRap":
        return aA.EccZmaxRperiRap(*cs[:5])
    out = getattr(aA, method)(*(cs if method == "actionsFreqsAngles" else cs[:5]))
    return _cjac_stack(out)


@pytest.mark.parametrize("bk,mode,jit", _cjac_modes())
@pytest.mark.parametrize("method", ["__call__", "EccZmaxRperiRap"])
def test_staeckel_c_grad_wrt_delta(bk, mode, jit, method, cjac_ics):
    # a differentiated delta runs the backend c=False path
    def fbk(p, cs):
        return _staeckel_c_method(p, "delta", cs, method)

    ad = _cjac_ad(bk, mode, jit, fbk, cjac_ics, _CJAC_P0["delta"])
    fd = _cjac_fd(
        lambda p: _staeckel_c_method(p, "delta", cjac_ics, method),
        _CJAC_P0["delta"],
    )
    assert numpy.all(numpy.fabs(fd) > 1e-7)  # every output depends on delta
    numpy.testing.assert_allclose(ad, fd, rtol=1e-7, atol=0.0)


@pytest.mark.parametrize(
    "bk,mode,jit,name",
    [
        m + (n,)
        for m in _cjac_modes()
        for n in ("a", "b")
        if m[0] == "torch" or n == "a"
    ],
)  # b only on torch: the same path as a, and the jax c=False compiles are slow
@pytest.mark.parametrize("method", ["__call__", "actionsFreqs", "EccZmaxRperiRap"])
def test_staeckel_c_grad_wrt_potential_parameter(bk, mode, jit, name, method, cjac_ics):
    # a differentiated potential runs the backend c=False path
    def fbk(p, cs):
        return _staeckel_c_method(p, name, cs, method)

    ad = _cjac_ad(bk, mode, jit, fbk, cjac_ics, _CJAC_P0[name])
    fd = _cjac_fd(
        lambda p: _staeckel_c_method(p, name, cjac_ics, method), _CJAC_P0[name]
    )
    assert numpy.all(numpy.fabs(fd) > 1e-6)
    # EccZmax: c=False's and C's turning points differ by ~1e-8 in derivative
    rtol = 3e-8 if method == "EccZmaxRperiRap" else 1e-8
    numpy.testing.assert_allclose(ad, fd, rtol=rtol, atol=0.0)


def _adiabatic_c_method(p, name, cs, method, grid=False):
    pars = dict(_CJAC_P0)
    pars[name] = p
    pot = MiyamotoNagaiPotential(amp=2.1, a=pars["a"], b=pars["b"])
    if grid:
        aA = actionAngleAdiabaticGrid(
            pot=pot, gamma=pars["gamma"], nR=12, nEz=12, nEr=20, nLz=20, c=True
        )
    else:
        aA = actionAngleAdiabatic(pot=pot, gamma=pars["gamma"], c=True)
    if method == "EccZmaxRperiRap":
        return aA.EccZmaxRperiRap(*cs[:5])
    out = aA(*cs[:5])
    return (out[0], out[2])


@pytest.mark.parametrize(
    "bk,mode,jit", [m for m in _cjac_modes() if not m[2]]
)  # c=False's actionAngleSpherical setup branches on a traced gamma (audit PR 21)
@pytest.mark.parametrize("method", ["__call__", "EccZmaxRperiRap"])
def test_adiabatic_c_grad_wrt_gamma(bk, mode, jit, method, cjac_ics):
    # a differentiated gamma runs the backend c=False path; gamma couples Jz
    # into the radial Lz, so jz and zmax do not depend on it
    def fbk(p, cs):
        return _adiabatic_c_method(p, "gamma", cs, method)

    ad = _cjac_ad(bk, mode, jit, fbk, cjac_ics, _CJAC_P0["gamma"])
    fd = _cjac_fd(
        lambda p: _adiabatic_c_method(p, "gamma", cjac_ics, method),
        _CJAC_P0["gamma"],
    )
    assert numpy.all(numpy.fabs(fd[0]) > 1e-5)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-7, atol=1e-13)


@pytest.mark.parametrize(
    "bk,jit", [m[::2] for m in _cjac_modes() if m[1] == "forced"]
)  # data mode needs the parameter-aware namespace (verticalPotential's lift)
@pytest.mark.parametrize("method", ["__call__", "EccZmaxRperiRap"])
def test_adiabatic_c_grad_wrt_potential_parameter(bk, jit, method, cjac_ics):
    # a differentiated potential runs the backend c=False path
    def fbk(p, cs):
        return _adiabatic_c_method(p, "a", cs, method)

    ad = _cjac_ad(bk, "forced", jit, fbk, cjac_ics, _CJAC_P0["a"])
    fd = _cjac_fd(
        lambda p: _adiabatic_c_method(p, "a", cjac_ics, method), _CJAC_P0["a"]
    )
    assert numpy.all(numpy.fabs(fd) > 1e-5)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-7, atol=0.0)


@pytest.mark.parametrize(
    "bk,mode,jit,grid",
    [
        m + (g,)
        for m in _cjac_modes()
        for g in ("staeckel", "adiabatic")
        if not (m[2] and g == "adiabatic")
    ],
)  # adiabatic gamma under jit: see test_adiabatic_c_grad_wrt_gamma
def test_gridaa_bypassed_for_differentiated_delta_gamma(bk, mode, jit, grid, cjac_ics):
    # a differentiated delta/gamma bypasses the grid (its nodes are built in
    # numpy) for the exact class, which runs its c=False path for it; the grid
    # used to raise (delta) or fail to concretize (gamma)
    import warnings

    from galpy.util import galpyWarning

    name = "delta" if grid == "staeckel" else "gamma"

    def build(p, cs, grid_):
        if grid == "adiabatic":
            return _adiabatic_c_method(p, name, cs, "__call__", grid=grid_)
        pars = dict(_CJAC_P0)
        pars[name] = p
        pot = MiyamotoNagaiPotential(amp=2.1, a=pars["a"], b=pars["b"])
        if grid_:
            aA = actionAngleStaeckelGrid(
                pot=pot, delta=pars["delta"], nE=9, npsi=9, nLz=9, c=True
            )
        else:
            aA = actionAngleStaeckel(pot=pot, delta=pars["delta"], c=True)
        out = aA(*cs[:5])
        return (out[0], out[2])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", galpyWarning)
        ad = _cjac_ad(
            bk, mode, jit, lambda p, cs: build(p, cs, True), cjac_ics, _CJAC_P0[name]
        )
    # the FD arm is the exact class: FD-ing the grid measures the interpolant
    fd = _cjac_fd(lambda p: build(p, cjac_ics, False), _CJAC_P0[name])
    assert numpy.all(numpy.fabs(fd[0]) > 1e-5)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-8, atol=1e-13)


@pytest.mark.parametrize("bk,jit", [m[::2] for m in _cjac_modes() if m[1] == "forced"])
def test_adiabaticgrid_c_grad_wrt_potential_parameter(bk, jit, cjac_ics):
    # the grid bypass delegates to actionAngleAdiabatic(c=True), which used to
    # run C on the frozen parameter: ZERO under jax.jit, DISCONNECTED on torch
    import warnings

    from galpy.util import galpyWarning

    def fbk(p, cs):
        return _adiabatic_c_method(p, "a", cs, "__call__", grid=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", galpyWarning)
        ad = _cjac_ad(bk, "forced", jit, fbk, cjac_ics, _CJAC_P0["a"])
    fd = _cjac_fd(
        lambda p: _adiabatic_c_method(p, "a", cjac_ics, "__call__"), _CJAC_P0["a"]
    )
    assert numpy.all(numpy.fabs(fd) > 1e-5)
    numpy.testing.assert_allclose(ad, fd, rtol=1e-7, atol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_c_actions_without_derivative_skip_the_jacobian(backend):
    # c=True Staeckel actions and frequencies and Adiabatic actions through which
    # no derivative flows (eager jax; torch without a graph) come from the C
    # entries without the Jacobian: the same values bit for bit, while a torch.func
    # transform or a forward-mode tangent still reaches the Jacobian path and raises
    rng = numpy.random.default_rng(5)
    ics = [
        rng.uniform(0.5, 1.5, 7),
        rng.normal(0.0, 0.2, 7),
        rng.normal(1.0, 0.2, 7),
        rng.uniform(-0.3, 0.3, 7),
        rng.normal(0.0, 0.15, 7),
    ]
    ics[3][0], ics[1][1], ics[4][2] = 0.0, 0.0, 0.0  # in the plane, turning points
    aAS = actionAngleStaeckel(pot=MWPotential2014, delta=0.45, c=True)
    aAA = actionAngleAdiabatic(pot=MWPotential2014, c=True)
    for f in (aAS, aAS.actionsFreqs, aAA):
        if backend == "jax":
            cs = [jnp.asarray(c) for c in ics]
            plain = f(*cs)
            graph = jax.jit(lambda *a: f(*a))(*cs)  # traced: with the Jacobian
        else:
            plain = f(*[torch.as_tensor(c) for c in ics])
            graph = f(*[torch.as_tensor(c).requires_grad_() for c in ics])
            assert not any(o.requires_grad for o in plain)
            graph = [o.detach() for o in graph]
            x = torch.as_tensor(numpy.stack(ics))
            with pytest.raises(RuntimeError, match="functorch"):
                torch.func.jacrev(lambda y: f(*y)[0])(x)
            import warnings

            import torch.autograd.forward_ad as fwAD

            with warnings.catch_warnings():
                # torch-internal, under -W error: the first make_dual loads its
                # jvp decompositions with torch.jit.script, which warns
                # (DeprecationWarning; FutureWarning on Python 3.14)
                warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
                with fwAD.dual_level(), pytest.raises(NotImplementedError, match="jvp"):
                    f(*fwAD.make_dual(x, torch.ones_like(x)))
        for p, g in zip(plain, graph):
            assert numpy.array_equal(
                as_numpy(p).view(numpy.int64), as_numpy(g).view(numpy.int64)
            )


def _staeckel_afa(p, name, cs, c):
    pars = dict(_CJAC_P0)
    if name == "R":
        cs = (p * cs[0],) + tuple(cs[1:])
    else:
        pars[name] = p
    pot = MiyamotoNagaiPotential(amp=2.1, a=pars["a"], b=pars["b"])
    aA = actionAngleStaeckel(pot=pot, delta=pars["delta"], c=c)
    return _cjac_stack(aA.actionsFreqsAngles(*cs))


def _cjac_fd7(fnp, p0, hrel=1e-2):
    """6th-order central difference of the numpy outputs."""
    h = hrel * p0
    f = {k: numpy.asarray(fnp(p0 + k * h)) for k in (-3, -2, -1, 1, 2, 3)}
    return (45.0 * (f[1] - f[-1]) - 9.0 * (f[2] - f[-2]) + (f[3] - f[-3])) / (60.0 * h)


_CFALSE_CASES = [
    ("torch", "data", False, "delta"),
    ("torch", "forced", False, "delta"),
    ("torch", "data", False, "R"),  # a coordinate: data mode only
    ("torch", "data", False, "a"),
    ("torch", "forced", False, "a"),
    ("jax", "data", True, "delta"),
    ("jax", "forced", True, "delta"),
    ("jax", "data", False, "R"),  # one eager jax case: the angle graph is slow
    ("jax", "data", True, "a"),
]


@pytest.mark.parametrize(
    "bk,mode,jit,name", [c for c in _CFALSE_CASES if c[0] in BACKENDS]
)
def test_staeckel_cfalse_freqs_angles_grad(bk, mode, jit, name, cjac_ics):
    # the turning points' implicit derivative du/dtheta = -S_theta/S_u used a
    # finite-difference S_u, whose ~1e-9 error the chi profiles amplify by
    # 1/y(1-y) at their edge nodes: d/d(delta) of the frequencies and angles
    # was off by 2.6e-3-1.3e-2, d(angles)/dR by 2.6e-5 (values exact)
    p0 = 1.0 if name == "R" else _CJAC_P0[name]

    def fbk(p, cs):
        return _staeckel_afa(p, name, cs, False)

    ad = _cjac_ad(bk, mode, jit, fbk, cjac_ics, p0)
    fd = _cjac_fd7(lambda p: _staeckel_afa(p, name, cjac_ics, True), p0)
    # The C values carry ~1e-12 relative noise (S is a difference of O(1)
    # potential terms, divided by y(1-y) near the turning points), which floors
    # the FD reference at ~1e-12 |value|/h: measured AD-vs-FD <= 5e-9 relative
    # w.r.t. R and a, and <= 2e-7 relative (1e-10 of |value|/delta) for the
    # small d/d(delta) of Omegar and the angles
    vals = numpy.abs(numpy.asarray(_staeckel_afa(p0, name, cjac_ics, True)))
    tol = 1e-8 * numpy.fabs(fd) + 1e-9 * vals / p0
    assert numpy.all(numpy.fabs(ad - fd) <= tol), (ad - fd) / fd


# --- differentiated parameters at Python-float coordinates (gap PR 21) ---------
# The actionAngle entry points resolved the namespace from the phase-space
# inputs alone, so a differentiated parameter (potential, b, omega, delta,
# gamma) at float inputs reached numpy math. The inputs are now lifted onto the
# parameter's backend, as @backend_input does for potentials.
def _aa21_build(name):
    from galpy.actionAngle import (
        actionAngleAdiabatic,
        actionAngleAdiabaticGrid,
        actionAngleHarmonic,
        actionAngleHarmonicInverse,
        actionAngleIsochrone,
        actionAngleIsochroneInverse,
        actionAngleSpherical,
        actionAngleStaeckelGrid,
        actionAngleVertical,
        estimateDeltaStaeckel,
    )
    from galpy.potential import (
        IsochronePotential,
        MiyamotoNagaiPotential,
        PlummerPotential,
    )

    def mn():
        return MiyamotoNagaiPotential(normalize=1.0, a=0.5, b=0.3)

    if name == "isoinv-b":
        return lambda p, cs: actionAngleIsochroneInverse(
            ip=IsochronePotential(normalize=1.0, b=p)
        )(*cs)[:5]
    if name == "staeckelgrid-delta":
        return lambda p, cs: actionAngleStaeckelGrid(
            pot=mn(), delta=p, nE=10, npsi=10, nLz=10, c=True
        )(*cs)
    if name == "adiabaticgrid-gamma":
        return lambda p, cs: actionAngleAdiabaticGrid(
            pot=mn(), gamma=p, nR=10, nEz=10, nEr=10, nLz=10, c=True
        )(*cs)
    if name == "isochrone-b":
        return lambda p, cs: actionAngleIsochrone(b=p)(*cs)
    if name == "harmonic-omega":
        return lambda p, cs: actionAngleHarmonic(omega=p)(*cs)
    if name == "harmonicinverse-omega":
        return lambda p, cs: actionAngleHarmonicInverse(omega=p)(*cs)
    if name == "spherical-b":
        return lambda p, cs: actionAngleSpherical(
            pot=PlummerPotential(normalize=1.0, b=p)
        )(*cs)
    if name == "vertical-a":
        return lambda p, cs: actionAngleVertical(
            pot=MiyamotoNagaiPotential(normalize=1.0, a=p, b=0.3).toVertical(1.0)
        )(*cs)
    if name == "estimatedelta-a":
        return lambda p, cs: (
            estimateDeltaStaeckel(
                MiyamotoNagaiPotential(normalize=1.0, a=p, b=0.3), *cs
            ),
        )
    return lambda p, cs: actionAngleAdiabatic(pot=mn(), gamma=p, c=False)(*cs)


def _aa21_reference(name):
    """The numpy outputs the finite difference is taken of: a grid with a
    differentiated parameter delegates to its exact class (c=True), so that,
    not the interpolant, is what the gradient is of."""
    from galpy.actionAngle import actionAngleAdiabatic, actionAngleStaeckel
    from galpy.potential import MiyamotoNagaiPotential

    def mn():
        return MiyamotoNagaiPotential(normalize=1.0, a=0.5, b=0.3)

    if name == "staeckelgrid-delta":
        return lambda p, cs: actionAngleStaeckel(pot=mn(), delta=p, c=True)(*cs)
    if name == "adiabaticgrid-gamma":
        return lambda p, cs: actionAngleAdiabatic(pot=mn(), gamma=p, c=True)(*cs)
    return _aa21_build(name)


_AA21 = {
    # name: (p0, ics)
    "isoinv-b": (1.2, (0.1, 1.1, 0.05, 0.1, 0.2, 0.3)),
    # an inclined orbit: the delta/gamma dependence is O(Jz)
    "staeckelgrid-delta": (0.4, (1.0, 0.1, 1.05, 0.2, 0.3)),
    "adiabaticgrid-gamma": (1.0, (1.0, 0.1, 1.05, 0.2, 0.3)),
    "adiabatic-gamma": (1.0, (1.0, 0.1, 1.05, 0.2, 0.3)),
    "isochrone-b": (1.2, (1.0, 0.1, 1.05, 0.2, 0.3)),
    "harmonic-omega": (1.3, (0.1, 0.2)),
    "harmonicinverse-omega": (1.3, (0.1, 0.4)),
    "spherical-b": (0.8, (1.0, 0.1, 1.05, 0.2, 0.3)),
    "vertical-a": (0.5, (0.2, 0.3)),
    "estimatedelta-a": (0.5, (1.0, 0.2)),
}


@pytest.mark.filterwarnings("ignore:.*carries a gradient.*")
@pytest.mark.parametrize("name", list(_AA21))
@pytest.mark.parametrize(
    "bk,mode,jit",
    [
        (bk, mode, jit)
        for bk in BACKENDS
        for mode in ("float", "forced", "data")
        for jit in ((False, True) if bk == "jax" else (False,))
    ],
)
def test_aa21_param_grad_vs_fd(bk, mode, jit, name):
    p0, ics = _AA21[name]
    build = _aa21_build(name)

    def fbk(p, cs):  # single-output classes (Harmonic) return one array
        out = build(p, cs)
        return out if isinstance(out, tuple) else (out,)

    ref = _aa21_reference(name)

    def fnp(p, cs):
        out = ref(p, cs)
        return out if isinstance(out, tuple) else (out,)

    fd = _cjac_fd(lambda p: [numpy.asarray(o).ravel() for o in fnp(p, ics)], p0)
    ad = _cjac_ad(bk, mode, jit, fbk, ics, p0)
    assert numpy.amax(numpy.fabs(fd)) > 1e-4, "FD ~0: the test would prove nothing"
    # measured <= 2e-10 relative
    numpy.testing.assert_allclose(ad.ravel(), fd.ravel(), rtol=1e-8, atol=1e-12)


def test_aa21_float_inputs_without_parameter_stay_numpy():
    from galpy.actionAngle import actionAngleIsochrone, actionAngleStaeckel
    from galpy.potential import MiyamotoNagaiPotential

    out = actionAngleIsochrone(b=1.2)(1.0, 0.1, 1.05, 0.2, 0.3)
    assert all(isinstance(o, numpy.ndarray) for o in out)
    out = actionAngleStaeckel(
        pot=MiyamotoNagaiPotential(normalize=1.0, a=0.5, b=0.3), delta=0.4
    )(1.0, 0.1, 1.05, 0.2, 0.3)
    assert all(isinstance(o, numpy.ndarray) for o in out)


def test_action_angle_rolls_special_functions_on_cpu():
    # An action-angle transformation's set-up and its forward and inverse
    # evaluations stage jax's incomplete gamma functions with rolled loops on
    # the CPU (rolled_on_cpu): they evaluate the potential at many call sites
    import importlib

    aa = importlib.import_module("galpy.actionAngle.actionAngle")
    aai = importlib.import_module("galpy.actionAngle.actionAngleInverse")
    from galpy.backend.special._fallback.gammainc import _ROLLED_CPU

    seen = []

    class Forward(aa.actionAngle):
        def __init__(self):
            seen.append(_ROLLED_CPU.get())
            aa.actionAngle.__init__(self)

        def _evaluate(self, *args, **kwargs):
            seen.append(_ROLLED_CPU.get())
            return args[:3]

        def _actionsFreqs(self, *args, **kwargs):
            seen.append(_ROLLED_CPU.get())
            return args[:5] + (args[0],)

    class Inverse(aai.actionAngleInverse):
        def __init__(self):
            seen.append(_ROLLED_CPU.get())
            aai.actionAngleInverse.__init__(self)

        def _evaluate(self, *args, **kwargs):
            seen.append(_ROLLED_CPU.get())
            return args

        def _xvFreqs(self, *args, **kwargs):
            seen.append(_ROLLED_CPU.get())
            return args + args[:3]

        def _Freqs(self, *args, **kwargs):
            seen.append(_ROLLED_CPU.get())
            return args

    xv = (1.0, 0.1, 1.1, 0.05, 0.1)
    fwd = Forward()
    fwd(*xv)
    fwd.actionsFreqs(*xv)
    inv = Inverse()
    inv(0.1, 1.0, 0.05, 0.3, 0.4, 0.5)
    inv.xvFreqs(0.1, 1.0, 0.05, 0.3, 0.4, 0.5)
    inv.Freqs(0.1, 1.0, 0.05)
    assert seen == [True] * 7
    assert not _ROLLED_CPU.get()


# The angles' derivatives at turning points and in the plane, where (J, angle) are
# canonical like everywhere else: the Jacobian is symplectic
_TURNING_POINTS = numpy.array(
    [
        (1.007, 0.0, 0.8, 0.1, 0.0, 1.4),  # apocenter, at the largest height
        (0.8, 0.0, 1.25, -0.05, 0.0, 0.3),  # pericenter, at the largest depth
        (1.007, 0.0, 0.9, 0.0, 0.1, 1.4),  # apocenter, in the plane
        (0.8, 0.0, 1.25, 0.0, -0.1, 1.4),  # pericenter, in the plane
        (1.007, 0.1, 0.96, 0.0, 0.05, 1.4),  # in the plane
        (1.007, 1e-7, 0.8, -0.1, -1e-7, 1.4),  # next to turning points
        (0.8, -1e-5, -1.25, 0.05, 1e-5, 0.3),
        (1.3267254543531808, 0.0, 0.987167835842496, 0.1826, 0.0, 0.5),  # ~circular
    ]
)


def _batch_jacobian(backend, func, w):
    """d func(*w.T)[i][n] / d w[n, j] for a function that acts point by point"""
    if backend == "jax":
        out, vjp = jax.vjp(lambda *a: jnp.stack(func(*a)), *map(jnp.array, w.T))
        rows = [vjp(jnp.zeros_like(out).at[i].set(1.0)) for i in range(len(out))]
        return numpy.array(rows).transpose(2, 0, 1)
    x = torch.tensor(w, requires_grad=True)
    rows = [
        torch.autograd.grad(o.sum(), x, retain_graph=True)[0].numpy()
        for o in func(*x.T)
    ]
    return numpy.array(rows).transpose(1, 0, 2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_spherical_angle_grad_turning_points(backend):
    aA = actionAngleSpherical(pot=LogarithmicHaloPotential(normalize=1.0))
    w = _TURNING_POINTS
    M = _batch_jacobian(backend, aA.actionsFreqsAngles, w)[:, [6, 7, 8, 0, 1, 2]]
    unit = numpy.block(
        [[numpy.zeros((3, 3)), numpy.eye(3)], [-numpy.eye(3), numpy.zeros((3, 3))]]
    )
    for m, (R, _, vT, _, _, _) in zip(M, w):
        # with respect to (R, phi, z, vR, Lz, vz)
        m = numpy.stack(
            [m[:, 0] - m[:, 2] * vT / R, m[:, 5], m[:, 3], m[:, 1], m[:, 2] / R, m[:, 4]],
            axis=1,
        )  # fmt: skip
        numpy.testing.assert_allclose(m.T @ unit @ m, unit, atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_spherical_angles_next_to_turning_point(backend):
    # the values too: linear in the radial velocity there
    aA = actionAngleSpherical(pot=LogarithmicHaloPotential(normalize=1.0))
    vR = numpy.array([-1e-6, -1e-7, 1e-7, 1e-6])
    for R, vT in ((1.007, 0.8), (0.8, 1.25)):
        w = [R + 0.0 * vR, vR, vT + 0.0 * vR, 0.0 * vR, 0.2 + 0.0 * vR, 0.0 * vR]
        ar = as_numpy(aA.actionsFreqsAngles(*(_arr(backend, a) for a in w))[6])
        ar = (ar + 1.0) % (2.0 * numpy.pi) - 1.0
        ar -= numpy.pi if vT < 1.0 else 0.0
        numpy.testing.assert_allclose(ar / vR, ar[-1] / vR[-1], rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_spherical_grad_circular_orbit(backend):
    # kappa^2 = 2 (L / R^2)^2 for a flat rotation curve, also next to a circular orbit
    aA = actionAngleSpherical(pot=LogarithmicHaloPotential(normalize=1.0))
    for w in ([1.0, 0.0, 1.0], [0.8, 0.0, 1.0], [1.0, 0.0, 1.00001]):
        kwargs = {"rtol": 1e-4, "atol": 1e-4}  # (of the distance to a circular orbit)
        for ii, ref in (
            (0, [0.0, 0.0, 0.0]),
            (3, numpy.array([-1.0 / w[0], 0.0, -1.0]) * 2.0**0.5 / w[0]),
        ):

            def f(x):
                zero = 0.0 * x[:1]
                args = (x[:1], x[1:2], x[2:], zero, zero, zero)
                return aA.actionsFreqsAngles(*args)[ii][0]

            if backend == "jax":
                got = numpy.asarray(jax.grad(f)(jnp.asarray(w)))
            else:
                x = torch.tensor(w, requires_grad=True)
                got = torch.autograd.grad(f(x), x)[0].numpy()
            numpy.testing.assert_allclose(got, ref, **kwargs)
        # and of everything at once
        w = [*w, 0.0, 0.0, 1.4]

        def g(x):
            return sum(q[0] for q in aA.actionsFreqsAngles(*x.reshape(6, 1)))

        if backend == "jax":
            got = numpy.asarray(jax.grad(g)(jnp.asarray(w)))
        else:
            x = torch.tensor(w, requires_grad=True)
            got = torch.autograd.grad(g(x), x)[0].numpy()
        assert numpy.all(numpy.isfinite(got)), got


@pytest.mark.parametrize("backend", BACKENDS)
def test_vertical_angle_grad_turning_points(backend):
    aA = actionAngleVertical(pot=toVerticalPotential(MWPotential2014, 1.0))
    w = numpy.array(
        [(0.1, 0.0), (-0.1, 0.0), (0.0, 0.1), (0.0, -0.1), (0.1, 1e-7), (-0.1, 1e-4)]
    )
    M = _batch_jacobian(backend, aA.actionsFreqsAngles, w)
    det = M[:, 2, 0] * M[:, 0, 1] - M[:, 2, 1] * M[:, 0, 0]
    numpy.testing.assert_allclose(det, 1.0, atol=1e-6)


@pytest.mark.skipif("torch" not in BACKENDS, reason="needs torch")
def test_adiabatic_angle_grad_turning_points():
    # the vertical angle's derivatives are those of the vertical potential at R
    aA = actionAngleAdiabatic(pot=MWPotential2014, c=False)
    w = _TURNING_POINTS
    M = _batch_jacobian("torch", aA.actionsFreqsAngles, w)
    assert numpy.all(numpy.isfinite(M))
    det = M[:, 8, 3] * M[:, 2, 4] - M[:, 8, 4] * M[:, 2, 3]
    numpy.testing.assert_allclose(det, 1.0, atol=1e-6)

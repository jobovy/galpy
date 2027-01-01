###############################################################################
# test_backend_actionAngleLiftInverse.py: the lifted tori of
# actionAngleLiftInverse set up and evaluated natively under jax/torch, and
# the forward transformation through a family of them (actionAngleLift) --
# values against the numpy path, derivatives in the potential's parameters
# and in the actions against finite differences of the numpy set-up, and
# jit of the evaluation and of the set-up.
###############################################################################
import copy
import warnings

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

_J = (0.01, 1.0, 0.002)
_TH = (0.7, 0.3, 1.9)


def _arr(backend, x, grad=False):
    if backend == "jax":
        return jnp.asarray(x)
    return torch.tensor(x, requires_grad=grad)


def _is_backend(backend, x):
    return type(x).__module__.split(".")[0] == (
        "jaxlib" if backend == "jax" else "torch"
    )


def _pot(amp=None):
    # MWPotential2014 with the disk's amplitude as a parameter
    from galpy.potential import MiyamotoNagaiPotential, MWPotential2014

    if amp is None:
        amp = MWPotential2014[1]._amp
    return (
        MWPotential2014[0]
        + MiyamotoNagaiPotential(amp=amp, a=3.0 / 8.0, b=0.28 / 8.0)
        + MWPotential2014[2]
    )


def _lift(pot=None, jr=_J[0], **kw):
    from galpy.actionAngle import actionAngleLiftInverse

    kw = {"Lzs": _J[1], "jzs": _J[2], "delta": 0.45, "nmodes": (24, 24), **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return actionAngleLiftInverse(pot=_pot() if pot is None else pot, jrs=jr, **kw)


def _fd(f, x0, h):
    return (-f(x0 + 2 * h) + 8 * f(x0 + h) - 8 * f(x0 - h) + f(x0 - 2 * h)) / (12 * h)


_NUMPY = {}


def _numpy_lift():
    if "aA" not in _NUMPY:
        _NUMPY["aA"] = _lift()
    return _NUMPY["aA"]


def _core():
    # the module (the package's name for it is the class)
    import importlib

    return importlib.import_module("galpy.actionAngle.actionAngleLiftInverse")


def _on(backend, x):
    return x if backend == "numpy" else _arr(backend, x)


def _grid(backend, *args):
    from galpy.backend import get_namespace

    xp = get_namespace(_on(backend, numpy.zeros(1)))
    return _core()._TorusGrid(*args, xp=xp)


@pytest.mark.parametrize("backend", ["numpy", *BACKENDS])
def test_grid(backend):
    # The operations of a torus's grid on a function of the angles that the
    # grid holds, against closed forms: f = cos(tau) + 0.3 sin(2 zeta - tau)
    # with theta_R = tau - e sin(tau) and theta_z = zeta + g(tau)
    core = _core()
    e, g = 0.3, (-0.2, 0.05)
    G = _grid(backend, (8, 8), (4, 4), e, g)
    tau, zeta = numpy.meshgrid(
        *(2.0 * numpy.pi * numpy.arange(n) / n for n in (G.Nr, G.Nz)), indexing="ij"
    )

    def f(tau, zeta):
        return numpy.cos(tau) + 0.3 * numpy.sin(2.0 * zeta - tau)

    def close(x, y, tol=1e-13):
        return numpy.amax(numpy.fabs(as_numpy(x) - y)) < tol

    F = _on(backend, f(tau, zeta))
    dz = 0.6 * numpy.cos(2.0 * zeta - tau)
    dtau = -numpy.sin(tau) - 0.5 * dz
    dg = g[0] * numpy.cos(tau) + 2.0 * g[1] * numpy.cos(2.0 * tau)
    dr, dzz = G.d(F)
    assert close(dr, (dtau - dg * dz) / (1.0 - e * numpy.cos(tau)), 1e-12)
    assert close(dzz, dz, 1e-12)
    # the average is over the angles, not over (tau, zeta)
    assert close(G.mean(F), -0.5 * e)
    # modes beyond those that the torus holds are cut
    assert close(G.trunc(F + _on(backend, numpy.cos(9.0 * zeta))), f(tau, zeta))
    # the kept modes, on a finer grid and summed at points
    K = F[None]
    fine = _grid(backend, (12, 8), (4, 4), e, g)
    on = [2.0 * numpy.pi * numpy.arange(n) / n for n in (fine.Nr, fine.Nz)]
    assert close(G.resample(K, fine)[0], f(*numpy.meshgrid(*on, indexing="ij")))
    coeffs, nr, nz = G.coefficients(K)
    assert coeffs.shape == (1, 17, 17)
    th = numpy.random.default_rng(1).uniform(0.0, 6.0, (2, 10))
    t = core._anomaly(e, _on(backend, th[0]), G.xp)
    assert close(t - e * G.xp.sin(t), th[0])
    t = as_numpy(t)
    if backend == "numpy":
        er, ez = (numpy.exp(1j * x[:, None] * n) for x, n in ((t, nr), (th[1], nz)))
        assert close(core._fourier_sum(coeffs, er, ez)[0].real, f(t, th[1]))
    # the outer modes' amplitudes relative to the largest (0.5, of cos(tau))
    outer = F + _on(backend, 1e-3 * numpy.cos(7.0 * tau) + 1e-4 * numpy.cos(8.0 * zeta))
    assert close(numpy.array([float(x) for x in G.tails(outer[None])]), [1e-3, 1e-4])


@pytest.mark.parametrize("backend", BACKENDS)
def test_values_match_numpy(backend):
    # Tori set up from backend actions are the numpy tori (to the
    # convergence of the iteration), and the numpy tori evaluate on a
    # backend for backend angles
    from galpy.potential import evaluatePotentials

    aAn = _numpy_lift()
    th = numpy.linspace(0.0, 6.0, 7)
    ref = aAn.xvFreqs(*_J, th, 0.2, th[::-1])

    def diff(out):
        assert all(_is_backend(backend, o) for o in out)
        return max(
            numpy.amax(numpy.fabs(as_numpy(o) - r))
            for o, r in zip(out, ref[-len(out) :])
        )

    aAb = _lift(jr=_arr(backend, [_J[0]]))
    assert diff(aAb.xvFreqs(*_J, th, 0.2, th[::-1])) < 1e-12
    assert _is_backend(backend, aAb.resonance_distance(*_J))
    assert aAb.resonance_distance(*_J).shape == (0,)
    assert diff(aAn.xvFreqs(*_J, _arr(backend, th), 0.2, th[::-1])) < 1e-14
    # (again, from the backend copy of the tori)
    assert diff(aAn.Freqs(*(_arr(backend, j) for j in _J))) < 1e-14
    # the Hessian dOmega/dJ, also of the numpy tori for backend actions
    href = aAn.hessianFreqs(*_J, nosym=True)[0]
    for out in (
        aAb.hessianFreqs(*_J, nosym=True),
        aAn.hessianFreqs(*(_arr(backend, j) for j in _J), nosym=True),
    ):
        assert diff(out[1:]) < 1e-12
        assert numpy.amax(numpy.fabs(as_numpy(out[0]) - href)) < 1e-9 * numpy.amax(
            numpy.fabs(href)
        )
    sym = aAb.hessianFreqs(*_J)[0]
    assert _is_backend(backend, sym) and numpy.all(as_numpy(sym == sym.T))
    # the torus has the actions asked for, the averages of p . dq/dtheta over
    # it, and one energy
    n = 64
    k = 1j * numpy.fft.fftfreq(n, 1.0 / n)
    tr, tz = numpy.meshgrid(*(2.0 * numpy.pi * numpy.arange(n) / n,) * 2, indexing="ij")
    R, vR, vT, z, vz = (
        as_numpy(x).reshape((n, n)) for x in aAb(*_J, tr.ravel(), 0.0, tz.ravel())[:5]
    )
    for j, ks in ((_J[0], k[:, None]), (_J[2], k)):
        dR, dz = (numpy.fft.ifft2(ks * numpy.fft.fft2(x)).real for x in (R, z))
        assert numpy.fabs(numpy.mean(vR * dR + vz * dz) - j) < 1e-12
    H = 0.5 * (vR**2 + vT**2 + vz**2) + as_numpy(
        evaluatePotentials(_pot(), R.ravel(), z.ravel())
    ).reshape((n, n))
    assert numpy.ptp(H) < 1e-8
    # (array actions)
    acts = [_arr(backend, [j] * len(th)) for j in _J]
    assert diff(aAn.xvFreqs(*acts, th, 0.2, th[::-1])) < 1e-14
    assert diff(aAn.Freqs(*acts)) < 1e-14
    with pytest.raises(ValueError, match="not one of the set-up tori"):
        aAn.Freqs(_arr(backend, 2.0 * _J[0]), _J[1], _J[2])
    with pytest.raises(ValueError, match="not one of the set-up tori"):
        aAn.Freqs(_arr(backend, [_J[0], 2.0 * _J[0]]), _J[1], _J[2])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ratio", [0.9, 4.0])
def test_sheared_grid_solve(backend, ratio):
    # The solve of Omega . du/dtheta = v on a sheared grid, whose radial
    # modes depend on Omega_R / Omega_z: those of the general eigenproblem
    # when the shear is too strong for the frequencies (ratio 4), as in numpy
    # (there scipy's QZ and the backends' eig of B^-1 N agree less closely)
    from galpy.backend import get_namespace

    grid = _core()._TorusGrid
    G = grid((8, 8), (4, 4), 0.2, (-0.5, 0.05))
    v = numpy.random.default_rng(3).normal(size=(G.Nr, G.Nz))
    Om = numpy.array([ratio, 1.0])
    ref = G.solve(v, Om, 1e-3)
    assert numpy.iscomplexobj(G._modes[ratio][0]) == (ratio > 1.0)
    vb = _arr(backend, v)
    Gb = grid((8, 8), (4, 4), 0.2, (-0.5, 0.05), xp=get_namespace(vb))
    tol = 1e-12 if ratio < 1.0 else 1e-10
    out = Gb.solve(vb, _arr(backend, Om), 1e-3)
    assert numpy.amax(numpy.fabs(as_numpy(out) - ref)) < tol
    if backend == "jax":
        out = jax.jit(lambda v, Om: Gb.solve(v, Om, 1e-3))(
            jnp.asarray(v), jnp.asarray(Om)
        )
        assert numpy.amax(numpy.fabs(numpy.asarray(out) - ref)) < tol


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_shear_off():
    # Without the shear, the grid's radial modes do not depend on the
    # frequencies: set up once, on the host
    th = numpy.linspace(0.0, 6.0, 7)
    ref = _lift(shear=False, nmodes=(16, 16)).xvFreqs(*_J, th, 0.2, th[::-1])
    aAb = _lift(jr=_arr("torch", [_J[0]]), shear=False, nmodes=(16, 16))
    assert numpy.all(as_numpy(aAb._bk["shear"]) == 0.0)
    out = aAb.xvFreqs(*_J, th, 0.2, th[::-1])
    assert (
        max(numpy.amax(numpy.fabs(as_numpy(o) - r)) for o, r in zip(out, ref)) < 1e-12
    )


@pytest.mark.skipif(torch is None, reason="torch not installed")
@pytest.mark.parametrize("J", [(0.01, 1.0, 0.0), (0.3, 0.6, 1e-5)])
def test_shear_without_a_crossing(J):
    # The shear is fit to the radial anomalies at which the torus crosses the
    # disk near theta_z = 0 (for this J_r >> J_z, about half; for J_z = 0,
    # none: no shear), as in numpy (torch only: eager jax takes a minute for
    # the Staeckel approximation, with the same code)
    aA = _lift(nmodes=(16, 16))
    _, e0, shear0 = aA._start_parameters(*J, 0.45)
    _, (e, shear), *_ = aA._bk_start(
        *(_arr("torch", x) for x in (*J, 0.45)), torch, None
    )
    shear = numpy.array([float(as_numpy(g)) for g in shear])
    assert numpy.fabs(float(as_numpy(e)) - e0) < 1e-12
    assert numpy.amax(numpy.fabs(shear - shear0)) < 1e-9
    assert numpy.all(shear == 0.0) == (J[2] == 0.0)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_default_focal_length():
    # Tori set up on a backend without a focal length estimate it along the
    # torus as numpy does; their invariance errors are numpy's (torch only:
    # eager jax takes minutes for the estimate, which the forced-jax suite
    # runs)
    aAn = _lift(delta=None)
    aAb = _lift(jr=_arr("torch", [_J[0]]), delta=None)
    th = numpy.linspace(0.0, 6.0, 7)
    for o, r in zip(aAb.xvFreqs(*_J, th, 0.2, th), aAn.xvFreqs(*_J, th, 0.2, th)):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-12
    eb, en = as_numpy(aAb.invariance_error(*_J)), aAn.invariance_error(*_J)
    assert eb.shape == en.shape
    # (the start agrees to the convergence of the Staeckel inverse, ~1e-11,
    # which the focal lengths estimated along it differ in the last bits)
    assert numpy.fabs(eb[0] / en[0] - 1.0) < 1e-8


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_automatic_modes():
    # Without nmodes= a torus set up on a backend refines its modes as on
    # numpy (here once, from the lifted torus) and is numpy's torus (torch
    # only: the forced-jax suite runs it in jax)
    kw = dict(nmodes=None, maxmodes=(48, 48), mode_tol=1e-13)
    aAn = _lift(**kw)
    aAb = _lift(jr=_arr("torch", [_J[0]]), **kw)
    assert aAb._bk["coeffs"][0].shape == aAn._tori[0]["coeffs"].shape
    assert aAn._tori[0]["coeffs"].shape[1:] != (49, 49)
    th = numpy.linspace(0.0, 6.0, 7)
    for o, r in zip(aAb.xvFreqs(*_J, th, 0.2, th), aAn.xvFreqs(*_J, th, 0.2, th)):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-12


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_default_precision():
    # With torch's own default precision (single), nothing of a torus set up
    # from double-precision actions is rounded to it, nor are actions given as
    # Python floats
    th = numpy.linspace(0.0, 6.0, 7)
    ref = _numpy_lift().xvFreqs(*_J, th, 0.2, th)
    jr = _arr("torch", [_J[0]])
    try:
        torch.set_default_dtype(torch.float32)
        out = _lift(jr=jr).xvFreqs(*_J, th, 0.2, th)
    finally:
        torch.set_default_dtype(torch.float64)
    for o, r in zip(out, ref):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-12


@pytest.mark.parametrize("backend", BACKENDS)
def test_unconverged_torus(backend):
    # A torus with too few modes to hold it: on a backend as on numpy, the
    # iteration ends when no shortened step lowers the error, with a warning
    from galpy.actionAngle import actionAngleLiftInverse
    from galpy.util import galpyWarning

    kw = dict(pot=_pot(), Lzs=0.6, jzs=0.2, delta=0.45, nmodes=(6, 6))
    with pytest.warns(galpyWarning, match="did not converge"):
        aAn = actionAngleLiftInverse(jrs=0.3, **kw)
    with pytest.warns(galpyWarning, match="did not converge"):
        aAb = actionAngleLiftInverse(jrs=_arr(backend, [0.3]), **kw)
    en = aAn.invariance_error(0.3, 0.6, 0.2)
    eb = as_numpy(aAb.invariance_error(0.3, 0.6, 0.2))
    assert eb.shape == en.shape
    assert numpy.amax(numpy.fabs(eb / en - 1.0)) < 1e-8


@pytest.mark.parametrize("backend", BACKENDS)
def test_resonance(backend):
    # A torus within the island of the 1:1 resonance: on a backend as on
    # numpy, that of the potential without the resonant terms
    from galpy.actionAngle import actionAngleLiftInverse
    from galpy.util import galpyWarning

    J = (0.097, 0.983, 0.0475)
    kw = dict(pot=_pot(), Lzs=J[1], jzs=J[2], delta=0.45, nmodes=(16, 16))
    with pytest.warns(galpyWarning, match="lies within the resonance"):
        aAn = actionAngleLiftInverse(jrs=J[0], **kw)
    with pytest.warns(galpyWarning, match="lies within the resonance"):
        aAb = actionAngleLiftInverse(jrs=_arr(backend, [J[0]]), **kw)
    assert aAb.resonances(*J) == aAn.resonances(*J) == [(2, -2)]
    th = numpy.linspace(0.0, 6.0, 7)
    for o, r in zip(aAb.xvFreqs(*J, th, 0.2, th), aAn.xvFreqs(*J, th, 0.2, th)):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-10


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_start_previous():
    # A sequence of tori, each started from the previous one, set up on a
    # backend as on numpy (torch only: the forced-jax suite runs it in jax)
    from galpy.actionAngle import actionAngleLiftInverse

    jzs = numpy.array([0.02, 0.0225])
    kw = dict(pot=_pot(), Lzs=0.983, jzs=jzs, nmodes=(24, 24), start="previous")
    aAn = actionAngleLiftInverse(jrs=0.097, **kw)
    aAb = actionAngleLiftInverse(jrs=_arr("torch", [0.097]), **kw)
    th = numpy.linspace(0.0, 6.0, 7)
    for jz in jzs:
        en = aAn.invariance_error(0.097, 0.983, jz)
        eb = as_numpy(aAb.invariance_error(0.097, 0.983, jz))
        assert eb.shape == en.shape
        for o, r in zip(
            aAb.xvFreqs(0.097, 0.983, jz, th, 0.2, th),
            aAn.xvFreqs(0.097, 0.983, jz, th, 0.2, th),
        ):
            assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-11


@pytest.mark.parametrize("backend", BACKENDS)
def test_derivatives_wrt_angles(backend):
    # The evaluation is differentiable in the angles: dR/dtheta_R and
    # dz/dtheta_z against finite differences of the numpy tori
    aAn = _numpy_lift()
    for k, c in ((0, 0), (2, 3)):

        def f(t):
            th = list(_TH)
            th[k] = t
            return aAn(*_J, *th)[c]

        if backend == "jax":
            g = float(jax.grad(f)(jnp.asarray(_TH[k])))
        else:
            t = torch.tensor(_TH[k], requires_grad=True)
            g = float(torch.autograd.grad(f(t), t)[0])
        assert numpy.fabs(g - _fd(lambda t: float(f(t)), _TH[k], 1e-3)) < 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_derivatives_wrt_potential_parameters(backend):
    # The set-up is differentiable in the potential's parameters (by the
    # Newton step at the converged torus: the implicit-function theorem):
    # (x, v, Omega) of a torus against a 5-point finite difference of the
    # numpy set-up (whose floor, the convergence of the tori, is ~1e-8 at
    # this step)
    p0 = float(_pot()[1]._amp)

    def num(p):
        return numpy.array(_lift(pot=_pot(p)).xvFreqs(*_J, *_TH))

    fd = _fd(num, p0, 3e-3 * p0)
    if backend == "jax":
        g = jax.jacfwd(lambda p: jnp.stack(_lift(pot=_pot(p)).xvFreqs(*_J, *_TH)))(
            jnp.asarray(p0)
        )
        g = numpy.asarray(g)
    else:
        pt = torch.tensor(p0, requires_grad=True)
        y = _lift(pot=_pot(pt)).xvFreqs(*_J, *_TH)
        g = numpy.array(
            [
                float(torch.autograd.grad(y[k], pt, retain_graph=True)[0])
                for k in range(9)
            ]
        )
    assert numpy.amax(numpy.fabs(g - fd)) < 5e-8


@pytest.mark.parametrize("backend", BACKENDS)
def test_derivatives_wrt_actions(backend):
    # Tori set up from differentiated actions: d(x, v, Omega)/dJ at fixed
    # angles (the torus's own linearized invariance equation) against 5-point
    # finite differences of the numpy set-up; dOmega/dJ is also the Hessian
    # of the torus itself (at this J_z the differences do not cross the 7:4
    # resonance; jax starts from a family: eagerly, its Staeckel
    # approximation takes minutes)
    J = (0.01, 1.0, 0.0024)

    def xvOm(*J, **kw):
        aA = _lift(jr=J[0], Lzs=J[1], jzs=J[2], **kw)
        return aA.xvFreqs(*J, *_TH)

    if "dJ" not in _NUMPY:
        _NUMPY["dJ"] = numpy.transpose(
            [
                _fd(
                    lambda j: numpy.array(xvOm(*J[:k], j, *J[k + 1 :])),
                    J[k],
                    1e-2 * J[k],
                )
                for k in range(3)
            ]
        )
    fd = _NUMPY["dJ"]
    hess = _lift(jzs=J[2]).hessianFreqs(*J, nosym=True)[0]
    if backend == "jax":
        fam = _family(nmodes=(24, 24))
        g = jax.jacfwd(lambda J: jnp.stack(xvOm(*J, start=fam)))(jnp.asarray(J))
    else:
        Jt = [torch.tensor(j, requires_grad=True) for j in J]
        g = [torch.autograd.grad(o, Jt, retain_graph=True) for o in xvOm(*Jt)]
    g = numpy.array(g, dtype=float)
    assert numpy.amax(numpy.fabs(g - fd)) < 1e-6
    assert numpy.amax(numpy.fabs(hess - fd[6:])) < 1e-6
    assert numpy.amax(numpy.fabs(g[6:] - hess)) < 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_refit_start(backend, monkeypatch):
    # A torus that does not converge from the focal length along it (here a
    # bad one): on a backend it starts from the torus that the other starts
    # give with NumPy, and has the same values, and in torch derivatives with
    # respect to a parameter of the potential and to an action (jax needs a
    # focal length or a family to start from when it differentiates a set-up)
    J, p0 = (0.02, 0.6, 0.01), float(_pot()[1]._amp)
    LI = _core().actionAngleLiftInverse
    hosts, host = [], LI._host_torus
    monkeypatch.setattr(LI, "_torus_delta", lambda *args, **kwargs: 2.0)
    monkeypatch.setattr(LI, "_host_torus", lambda *args: hosts.append(1) or host(*args))

    def xvOm(p, jr):
        kw = dict(Lzs=J[1], jzs=J[2], delta=None, nmodes=(32, 48))
        aA = _lift(pot=_pot(p), jr=jr, **kw)
        return aA.xvFreqs(jr, *J[1:], *_TH)

    ref = numpy.array(xvOm(p0, J[0]))
    assert not hosts
    args = [_arr(backend, x, grad=True) for x in (p0, J[0])]
    out = xvOm(*args)
    assert hosts
    assert numpy.amax(numpy.fabs([float(o) for o in out] - ref)) < 1e-9
    if backend == "torch":
        fd = [
            _fd(lambda p: numpy.array(xvOm(p, J[0])), p0, 3e-3 * p0),
            _fd(lambda jr: numpy.array(xvOm(p0, jr)), J[0], 3e-3 * J[0]),
        ]
        g = [torch.autograd.grad(o, args, retain_graph=True) for o in out]
        assert numpy.amax(numpy.fabs(numpy.array(g, dtype=float).T - fd)) < 1e-6


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jit():
    # The evaluation traces under jax.jit, where actions that are not one
    # of the tori evaluate the nearest (nothing can be raised); the tables
    # copied to the backend within a trace are not kept for the next one
    aAn = _numpy_lift()
    ref = numpy.array(aAn.xvFreqs(*_J, *_TH))
    f = jax.jit(lambda jr, a: jnp.stack(aAn.xvFreqs(jr, *_J[1:], a, *_TH[1:])))
    assert numpy.amax(numpy.fabs(numpy.asarray(f(_J[0], _TH[0])) - ref)) < 1e-14
    assert numpy.amax(numpy.fabs(numpy.asarray(f(1.1 * _J[0], _TH[0])) - ref)) < 1e-14
    g = jax.jit(lambda jr: jnp.stack(aAn.Freqs(jr, *_J[1:])))
    assert numpy.amax(numpy.fabs(numpy.asarray(g(_J[0])) - ref[6:])) < 1e-14


_FAM = dict(jrs=[0.01, 0.012], Lzs=[0.95, 1.0], jzs=[0.002, 0.0025], nnodes=(2, 2, 2))
_JF = (0.011, 0.97, 0.0022)


def _family(**kw):
    from galpy.actionAngle import actionAngleLiftInverse

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = {"delta": 0.45, "nmodes": (16, 16), **_FAM, **kw}
        return actionAngleLiftInverse(pot=_pot(), setup_interp=True, **kw)


def _numpy_family():
    if "fam" not in _NUMPY:
        _NUMPY["fam"] = _family()
    return _NUMPY["fam"]


def _numpy_family_res():
    # (without the terms of the 1:1 resonance)
    if "famres" not in _NUMPY:
        _NUMPY["famres"] = _family(resonant_terms=[(2, -2)])
    return _NUMPY["famres"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_family_values_match_numpy(backend):
    # A family of tori evaluates on a backend as on numpy, for backend
    # actions anywhere in its box; its derivatives in the actions are those
    # of its interpolation, and actions outside of the box raise (evaluate
    # under jax.jit)
    fam = _numpy_family()
    th = numpy.linspace(0.0, 6.0, 7)
    ref = fam.xvFreqs(*_JF, th, 0.2, th[::-1])
    out = fam.xvFreqs(*(_arr(backend, [j] * 7) for j in _JF), th, 0.2, th[::-1])
    for o, r in zip(out, ref):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-13
    acts = [_arr(backend, j) for j in _JF]
    for o, r in zip(fam.Freqs(*acts), fam.Freqs(*_JF)):
        assert numpy.fabs(as_numpy(o) - r) < 1e-14
    for o, r in zip(fam.hessianFreqs(*acts), fam.hessianFreqs(*_JF)):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-13
    with pytest.raises(ValueError, match="outside of the box"):
        fam.Freqs(_arr(backend, 0.02), *_JF[1:])

    def f(jr):
        return fam.xvFreqs(jr, *_JF[1:], *_TH)

    fd = _fd(lambda jr: numpy.array(f(jr)), _JF[0], 1e-5)
    if backend == "jax":
        g = numpy.asarray(jax.jacfwd(lambda jr: jnp.stack(f(jr)))(jnp.asarray(_JF[0])))
        jf = jax.jit(lambda jr: jnp.stack(f(jr)))
        assert (
            numpy.amax(numpy.fabs(numpy.asarray(jf(_JF[0])) - numpy.array(f(_JF[0]))))
            < 1e-13
        )
        assert numpy.all(numpy.isfinite(numpy.asarray(jf(0.02))))
    else:
        jt = torch.tensor(_JF[0], requires_grad=True)
        y = f(jt)
        g = numpy.array(
            [
                float(torch.autograd.grad(y[k], jt, retain_graph=True)[0])
                for k in range(9)
            ]
        )
    assert numpy.amax(numpy.fabs(g - fd)) < 1e-7 * numpy.amax(numpy.fabs(fd))


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_family_setup_on_backend():
    # A family set up on a backend is the numpy family (torch only: the
    # forced-jax suite sets families up in jax)
    fam, famb = _numpy_family(), _family(jrs=_arr("torch", _FAM["jrs"]))
    for o, r in zip(famb.xvFreqs(*_JF, *_TH), fam.xvFreqs(*_JF, *_TH)):
        assert numpy.fabs(as_numpy(o) - r) < 1e-11
    for o, r in zip(famb.hessianFreqs(*_JF), fam.hessianFreqs(*_JF)):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-9
    # (the forward transformation through it, from numpy points)
    from galpy.actionAngle import actionAngleLift

    xv = fam(*_JF, *_TH)[:6]
    for o, r in zip(
        actionAngleLift(famb).actionsFreqsAngles(*xv),
        actionAngleLift(fam).actionsFreqsAngles(*xv),
    ):
        assert numpy.fabs(as_numpy(o) - r) < 1e-9


def _forward_points(fam):
    # two points of the family, one in its box of L_z on no torus of the
    # family, and one outside of its box of L_z
    J = numpy.array([[0.0105, 0.011], [0.96, 0.99], [0.0021, 0.0024]])
    th = numpy.array([[0.5, 4.0], [0.3, 1.0], [1.0, 5.5]])
    return [
        numpy.append(x, extra)
        for x, extra in zip(
            fam(*J, *th)[:6],
            ([1.0, 1.0], [0.0, 0.4], [0.97, 0.9], [0.0, 0.3], [0.01, 0.3], [0.2, 0.1]),
        )
    ]


@pytest.mark.parametrize("backend", BACKENDS)
def test_forward(backend):
    # The forward transformation through a family on a backend is numpy's,
    # also for the points that are on no torus of the family (nan, with the
    # warning); the derivatives of the actions and angles of the family's
    # own points with respect to their actions and angles are the identity
    # (also under jax.jit)
    from galpy.actionAngle import actionAngleLift
    from galpy.util import galpyWarning

    fam = _numpy_family()
    aAL = actionAngleLift(fam)
    xv = _forward_points(fam)
    with pytest.warns(galpyWarning, match="2 points are not on a torus"):
        ref = aAL.actionsFreqsAngles(*xv)
    with pytest.warns(galpyWarning, match="2 points are not on a torus"):
        out = aAL.actionsFreqsAngles(*(_arr(backend, x) for x in xv))
    for o, r in zip(out, ref):
        assert _is_backend(backend, o)
        numpy.testing.assert_allclose(as_numpy(o), r, rtol=0.0, atol=1e-8)

    def roundtrip(q):
        # (J_R, L_z, J_z, theta_R, theta_phi, theta_z) through the family
        # and back
        out = aAL.actionsFreqsAngles(*fam(*(q[k] for k in range(6)))[:6])
        return [out[k][0] for k in (0, 1, 2, 6, 7, 8)]

    q0 = [0.011, 0.97, 0.0022, 0.5, 0.3, 1.0]
    if backend == "jax":
        jac = numpy.asarray(
            jax.jacfwd(lambda q: jnp.stack(roundtrip(q)))(jnp.asarray(q0))
        )
        jf = jax.jit(lambda *x: jnp.stack(aAL.actionsFreqsAngles(*x)))
        numpy.testing.assert_allclose(
            numpy.asarray(jf(*xv)), numpy.array(ref), rtol=0.0, atol=1e-8
        )
    else:
        jac = torch.autograd.functional.jacobian(
            lambda q: torch.stack(roundtrip(q)), torch.tensor(q0)
        ).numpy()
    assert numpy.amax(numpy.fabs(jac - numpy.eye(6))) < 1e-6


@pytest.mark.parametrize("backend", BACKENDS)
def test_resonance_distance(backend):
    # The distance from the resonances whose terms were left out, of a
    # family evaluated with backend actions, is numpy's
    fam = _numpy_family_res()
    ref = fam.resonance_distance(*_JF)
    out = fam.resonance_distance(*(_arr(backend, j) for j in _JF))
    assert _is_backend(backend, out) and out.shape == ref.shape == (1,)
    assert numpy.amax(numpy.fabs(as_numpy(out) / ref - 1.0)) < 1e-10


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_resonant_terms_setup_on_backend():
    # Tori and families without a resonance's terms set up on a backend are
    # numpy's, and so is their distance from the resonance (torch only: the
    # forced-jax suite sets them up in jax)
    terms = [(2, -2)]
    for aAn, aAb, J in (
        (
            _lift(resonant_terms=terms),
            _lift(jr=_arr("torch", [_J[0]]), resonant_terms=terms),
            _J,
        ),
        (
            _numpy_family_res(),
            _family(jrs=_arr("torch", _FAM["jrs"]), resonant_terms=terms),
            _JF,
        ),
    ):
        assert aAb.resonances(*J) == aAn.resonances(*J) == terms
        for o, r in zip(aAb.xvFreqs(*J, *_TH), aAn.xvFreqs(*J, *_TH)):
            assert numpy.fabs(as_numpy(o) - r) < 1e-9
        d = aAb.resonance_distance(*J)
        assert _is_backend("torch", d)
        assert (
            numpy.amax(numpy.fabs(as_numpy(d) / aAn.resonance_distance(*J) - 1.0))
            < 1e-6
        )


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_start_family():
    # A torus started from a family's torus, set up on a backend, is the
    # numpy torus (torch only: the forced-jax suite sets it up in jax)
    fam = _numpy_family()
    aAn, aAb = _lift(start=fam), _lift(jr=_arr("torch", [_J[0]]), start=fam)
    for o, r in zip(aAb.xvFreqs(*_J, *_TH), aAn.xvFreqs(*_J, *_TH)):
        assert numpy.fabs(as_numpy(o) - r) < 1e-11
    assert (
        numpy.amax(
            numpy.fabs(
                as_numpy(aAb.invariance_error(*_J)) / aAn.invariance_error(*_J) - 1.0
            )
        )
        < 1e-6
    )


@pytest.mark.skipif(jax is None or torch is None, reason="jax and torch needed")
def test_jit_family_started_from_family():
    # A family set up under jax.jit from a potential with traced parameters,
    # started from a family set up beforehand (its tori one lax.scan, with
    # the anomaly and the focal length of the start family): at the start
    # family's parameters numpy's family, and its derivatives in them those
    # of the eager set-up
    from galpy.actionAngle import actionAngleLiftInverse

    kw = dict(setup_interp=True, delta=0.45, nmodes=(8, 8), **_FAM)
    p0 = float(_pot()[1]._amp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = actionAngleLiftInverse(pot=_pot(), **kw)

        def f(p):
            aA = actionAngleLiftInverse(pot=_pot(p), start=start, **kw)
            return aA.xvFreqs(*_JF, *_TH)

        ref = numpy.array(f(p0))
        out = numpy.asarray(jax.jit(lambda p: jnp.stack(f(p)))(p0))
        g = numpy.asarray(jax.jit(jax.jacfwd(lambda p: jnp.stack(f(p))))(p0))
        pt = torch.tensor(p0, requires_grad=True)
        y = f(pt)
    gt = numpy.array(
        [float(torch.autograd.grad(y[k], pt, retain_graph=True)[0]) for k in range(9)]
    )
    assert numpy.amax(numpy.fabs(out - ref)) < 1e-13
    assert numpy.amax(numpy.fabs(g - gt)) < 1e-11


def _scale_errors(monkeypatch):
    # a family's tori with their errors multiplied by scale[0] (in the order
    # in which they are set up): one raised a hundred millionfold did not
    # converge
    from galpy.actionAngle import actionAngleLiftInverse

    setup, scale = actionAngleLiftInverse._setup_family, [None]

    def scaled(self, order, tori, *args):
        tori = [dict(t, errors=t["errors"] * s) for t, s in zip(tori, scale[0])]
        return setup(self, order, tori, *args)

    monkeypatch.setattr(actionAngleLiftInverse, "_setup_family", scaled)
    return scale


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_family_fit(monkeypatch):
    # A family one of whose tori did not converge, set up on a backend, is
    # numpy's family fit to the other tori, as is the forward transformation
    # through it; with too few left there is no family (torch only: the
    # forced-jax suite sets families up in jax)
    from galpy.actionAngle import actionAngleLift

    scale = _scale_errors(monkeypatch)
    scale[0] = [1e8] + [1.0] * 11
    kw = dict(nnodes=(2, 2, 3))
    fam, famb = _family(**kw), _family(jrs=_arr("torch", _FAM["jrs"]), **kw)
    assert "fit" in fam._family and "fit" in famb._family
    for o, r in zip(famb.xvFreqs(*_JF, *_TH), fam.xvFreqs(*_JF, *_TH)):
        assert numpy.fabs(as_numpy(o) - r) < 1e-11
    for o, r in zip(famb.hessianFreqs(*_JF), fam.hessianFreqs(*_JF)):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-9
    xv = fam(*_JF, *_TH)[:6]
    for o, r in zip(
        actionAngleLift(famb).actionsFreqsAngles(*xv),
        actionAngleLift(fam).actionsFreqsAngles(*xv),
    ):
        assert numpy.fabs(as_numpy(o) - r) < 1e-9
    # (the fit's basis on a backend, at higher degrees too)
    from galpy.backend import get_namespace

    fam._family["degree"] = [3, 1, 2]
    x = numpy.random.default_rng(1).uniform(-1.0, 1.0, (3, 5))
    xt = _arr("torch", x)
    for o, r in zip(fam._family_basis(xt, get_namespace(xt)), fam._family_basis(x)):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-14
    scale[0] = [1e8] * 5 + [1.0] * 7
    for jrs in (_FAM["jrs"], _arr("torch", _FAM["jrs"])):
        with pytest.raises(RuntimeError, match="too few for a family"):
            _family(jrs=jrs, **kw)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jit_family_fit(monkeypatch):
    # Under jax.jit, where which tori converged is not known, a family is
    # the fit to those that did unless all did: with one that did not,
    # numpy's fitted family; with too few left, NaN
    from galpy.actionAngle import actionAngleLiftInverse

    kw = dict(setup_interp=True, delta=0.45, nmodes=(8, 8), **_FAM)
    p0 = float(_pot()[1]._amp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = actionAngleLiftInverse(pot=_pot(), **kw)
        scale = _scale_errors(monkeypatch)

        def f(p, s):
            scale[0] = s
            aA = actionAngleLiftInverse(
                pot=_pot(p), start=start, **{**kw, "nnodes": (2, 2, 3)}
            )
            return aA.xvFreqs(*_JF, *_TH)

        one = [1e8] + [1.0] * 11
        ref = numpy.array(f(p0, one))
        jf = jax.jit(lambda p, s: jnp.stack(f(p, s)))
        out = numpy.asarray(jf(p0, jnp.asarray(one)))
        bad = numpy.asarray(jf(p0, jnp.asarray([1e8] * 5 + [1.0] * 7)))
    assert numpy.amax(numpy.fabs(out - ref)) < 1e-13
    assert numpy.all(numpy.isnan(bad))


@pytest.mark.skipif(jax is None, reason="jax not installed")
@pytest.mark.parametrize("start", ["staeckel", "previous"])
def test_jit_setup_traces(start):
    # Tori set up under jax.jit from traced actions trace, their starts from
    # the Staeckel approximation included (the tori after the first of a
    # chain one lax.scan), as does their evaluation (a lax.scan over the
    # tori); a trace only: compiling the Staeckel start takes minutes
    def f(jr):
        return jnp.stack(
            _lift(jr=jr, nmodes=(6, 6), start=start).xvFreqs(jr, *_J[1:], *_TH)
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jaxpr = jax.make_jaxpr(f)(jnp.asarray([_J[0], 1.1 * _J[0], 1.2 * _J[0]]))
        # (a chain of one torus: no scan after the first)
        one = jax.make_jaxpr(f)(jnp.asarray([_J[0]]))
    # (the scans over the tori, all of them or those after the first, and
    # over the tori in the evaluation; the first torus's start has its own)
    lengths = [e.params["length"] for e in jaxpr.eqns if e.primitive.name == "scan"]
    assert sorted(n for n in lengths if n <= 3) == (
        [3, 3] if start == "staeckel" else [2, 3]
    )
    lengths = [e.params["length"] for e in one.eqns if e.primitive.name == "scan"]
    assert sorted(n for n in lengths if n <= 3) == ([1] if start == "staeckel" else [])


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_fitted_focal_lengths():
    # A family set up on a backend from focal lengths fitted there
    # (delta="fit") has the tori of one started from a single focal length,
    # and one focal length, a float, for the forward transformation's start
    # (torch only: the forced-jax suite fits in jax)
    fam = _family(jrs=_arr("torch", _FAM["jrs"]), delta="fit")
    for o, r in zip(fam.xvFreqs(*_JF, *_TH), _numpy_family().xvFreqs(*_JF, *_TH)):
        assert numpy.fabs(as_numpy(o) - r) < 1e-8
    assert isinstance(fam._family["delta"], float)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jit_focal_length_rule():
    # Under jax.jit, a torus starts from a rule for the focal length, delta(E,
    # Lz, f); a family in a potential with traced parameters, which starts
    # from another family, does not fit one
    from galpy.actionAngle import actionAngleLiftInverse

    def f(jr):
        return jnp.stack(_lift(jr=jr, delta=lambda E, Lz, f: 0.4 + 0.02 * E)._bk["Om"])

    out = numpy.asarray(jax.jit(f)(jnp.asarray([_J[0]])))[0]
    assert numpy.amax(numpy.fabs(out - numpy.ravel(_numpy_lift().Freqs(*_J)))) < 1e-10
    kw = dict(setup_interp=True, delta="fit", nmodes=(16, 16), **_FAM)
    jax.make_jaxpr(
        lambda p: actionAngleLiftInverse(pot=_pot(p), start=_numpy_family(), **kw)._bk[
            "Om"
        ]
    )(float(_pot()[1]._amp))


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jit_setup_errors():
    # Under jax.jit, tori need their modes, the focal length of their start
    # and, in a potential with traced parameters, a family to start from
    def build(kw):
        return lambda x: _lift(**kw(x))._bk["coeffs"][0]

    jr = jnp.asarray([_J[0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="need their modes"):
            jax.make_jaxpr(build(lambda x: dict(jr=x, nmodes=None)))(jr)
        with pytest.raises(ValueError, match="focal length of their start"):
            jax.make_jaxpr(build(lambda x: dict(jr=x, delta=None)))(jr)
        with pytest.raises(ValueError, match="start=<family>"):
            jax.make_jaxpr(build(lambda x: dict(pot=_pot(x))))(float(_pot()[1]._amp))


_JB = (0.097, 0.983, 0.0475)


@pytest.mark.parametrize("backend", BACKENDS)
def test_resonance_band(backend):
    # A torus with the modes near a resonance tied to the Staeckel
    # approximation, inside the island of the 1:1 resonance: on a backend as
    # on numpy
    kw = dict(Lzs=_JB[1], jzs=_JB[2], nmodes=(12, 16), resonance_band=0.02)
    aAn = _lift(jr=_JB[0], **kw)
    aAb = _lift(jr=_arr(backend, [_JB[0]]), **kw)
    en, eb = (as_numpy(a.invariance_error(*_JB)) for a in (aAn, aAb))
    assert eb.shape == en.shape and len(en) > 6
    assert numpy.amax(numpy.fabs(eb[-1] / en[-1] - 1.0)) < 1e-8
    th = numpy.linspace(0.0, 6.0, 7)
    for o, r in zip(aAb.xvFreqs(*_JB, th, 0.2, th), aAn.xvFreqs(*_JB, th, 0.2, th)):
        assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-10
    hn, hb = (as_numpy(a.hessianFreqs(*_JB)[0]) for a in (aAn, aAb))
    assert numpy.amax(numpy.fabs(hb - hn)) < 1e-9 * numpy.amax(numpy.fabs(hn))


@pytest.mark.parametrize("backend", BACKENDS)
def test_resonance_band_derivatives(backend, monkeypatch):
    # The derivatives in the actions of a torus with tied modes, at fixed
    # tied modes: against differences of numpy tori that are all tied to the
    # torus of the central actions. The iteration is not Newton's own there,
    # so that a single last step would give them to 1e-3 only
    core = _core()
    kw = dict(nmodes=(12, 16), resonance_band=0.05, tol=1e-12, maxiter=30)

    def torus(jr, lz, jz):
        aA = _lift(jr=jr, Lzs=lz, jzs=jz, **kw)
        return aA.xvFreqs(jr, lz, jz, *_TH)

    def flat(J):
        return jnp.stack([*torus(*J)])

    if backend == "jax":
        jac = numpy.array(jax.jit(jax.jacfwd(flat))(jnp.array(_JB)))
    else:
        J = [_arr(backend, x, grad=True) for x in _JB]
        jac = numpy.array(
            [
                [float(g) for g in torch.autograd.grad(o, J, retain_graph=True)]
                for o in torus(*J)
            ]
        )
    kept, cls = {}, core.actionAngleLiftInverse
    lift_tied, start = core._LiftedTorus.lift_tied, cls._start_parameters

    def tied(self, K0, ref, *args):
        return lift_tied(self, K0, kept.setdefault("ref", ref), *args)

    def parameters(self, *args):
        return kept.setdefault("start", start(self, *args))

    monkeypatch.setattr(core._LiftedTorus, "lift_tied", tied)
    monkeypatch.setattr(cls, "_start_parameters", parameters)
    torus(*_JB)
    for k in range(3):

        def f(x):
            J = list(_JB)
            J[k] = x
            return numpy.array(torus(*J))

        fd = _fd(f, _JB[k], 2e-4 * _JB[k])
        assert numpy.amax(numpy.fabs(jac[:, k] - fd)) < 1e-5 * numpy.amax(
            numpy.fabs(fd)
        )


_BAND = dict(
    jrs=[0.03, 0.046],
    Lzs=[0.79, 0.81],
    jzs=[0.045, 0.07],
    setup_interp=True,
    nnodes=(2, 2, 2),
    nmodes=(12, 16),
    resonance_band=0.02,
    delta=0.45,
)


def _band_family(terms):
    from galpy.actionAngle import actionAngleLiftInverse

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return actionAngleLiftInverse(pot=_pot(), resonant_terms=terms, **_BAND)


def _numpy_band_family(terms):
    if str(terms) not in _NUMPY:
        _NUMPY[str(terms)] = _band_family(terms)
    return _NUMPY[str(terms)]


# (within the band of the 1:1 resonance, where the tied modes are restored in
# part)
_JBF = numpy.array([[0.034, 0.8, 0.049], [0.04, 0.803, 0.0575], [0.036, 0.797, 0.0645]])


@pytest.mark.parametrize("terms", [None, [(2, -2)]])
@pytest.mark.parametrize("backend", BACKENDS)
def test_resonance_band_family(backend, terms):
    # A family across the 1:1 resonance with tied modes, restored where it is
    # evaluated, or without the terms of the tied resonances: set up on a
    # backend as on numpy (rounding does not decide where the iteration
    # ends), with the forward transformation
    from galpy.actionAngle import actionAngleLift
    from galpy.backend import use

    fam = _numpy_band_family(terms)
    with use(backend, force=True):
        famb = _band_family(terms)
    assert famb.resonances(*_JBF[0]) == fam.resonances(*_JBF[0])
    assert (2, -2) in fam.resonances(*_JBF[0])
    th = numpy.array([[0.7, 2.0, 4.0], [0.3, 0.4, 0.5], [1.9, 3.0, 0.2]])
    ref = numpy.array(fam.xvFreqs(*_JBF.T, *th))
    out = famb.xvFreqs(*_JBF.T, *th)
    assert all(_is_backend(backend, o) for o in out)
    assert numpy.amax(numpy.fabs(numpy.array([as_numpy(o) for o in out]) - ref)) < 1e-10
    # (the numpy family on the backend's angles, frequencies alone)
    out = fam.xvFreqs(*_JBF.T, *(_arr(backend, t) for t in th))
    assert numpy.amax(numpy.fabs(numpy.array([as_numpy(o) for o in out]) - ref)) < 1e-12
    for a in (famb, fam):
        Om = a.Freqs(*(_arr(backend, t) for t in _JBF.T))
        assert (
            numpy.amax(numpy.fabs(numpy.array([as_numpy(o) for o in Om]) - ref[6:]))
            < 1e-12
        )
    assert (
        numpy.amax(
            numpy.fabs(
                as_numpy(famb.hessianFreqs(*_JBF[0])[0]) - fam.hessianFreqs(*_JBF[0])[0]
            )
        )
        < 1e-9
    )
    back = actionAngleLift(famb).actionsFreqsAngles(
        *(_arr(backend, t) for t in ref[:6])
    )
    back = numpy.array([as_numpy(o) for o in back])
    assert numpy.amax(numpy.fabs(back[:3] - _JBF.T)) < 1e-9
    assert numpy.amax(numpy.fabs(back[3:6] - ref[6:])) < 1e-9
    # a torus that starts from the family
    one = _lift(
        jr=_arr(backend, [_JBF[0, 0]]),
        Lzs=_JBF[0, 1],
        jzs=_JBF[0, 2],
        nmodes=None,
        start=famb,
        maxiter=0,
    )
    x = fam(*_JBF[0], *_TH)
    for o, r in zip(one(*_JBF[0], *_TH)[:5], x):
        assert abs(float(as_numpy(o)) - r) < 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_resonance_band_family_derivatives(backend):
    # The evaluation of a family with tied modes is differentiable in the
    # actions, through the weight with which these are restored
    fam = _numpy_band_family(None)
    J0 = _JBF[1]

    def f(J):
        return fam.xvFreqs(*J, *_TH)

    if backend == "jax":
        jac = numpy.array(jax.jacfwd(lambda J: jnp.stack(f(J)))(jnp.array(J0)))
    else:
        J = [_arr(backend, x, grad=True) for x in J0]
        jac = numpy.array(
            [
                [
                    0.0 if g is None else float(g)
                    for g in torch.autograd.grad(
                        o, J, retain_graph=True, allow_unused=True
                    )
                ]
                for o in f(J)
            ]
        )
    for k in range(3):

        def g(x):
            J = J0.copy()
            J[k] = x
            return numpy.array(f(J))

        fd = _fd(g, J0[k], 1e-5)
        assert numpy.amax(numpy.fabs(jac[:, k] - fd)) < 1e-6 * numpy.amax(
            numpy.fabs(fd)
        )


@pytest.mark.skipif(jax is None, reason="jax not installed")
@pytest.mark.parametrize("terms", [None, [(2, -2)]])
def test_jit_setup_resonance_band_family(terms):
    # The set-up of such families under jax.jit
    from galpy.backend import use

    ref = _numpy_band_family(terms).xvFreqs(*_JBF[0], *_TH)

    @jax.jit
    def f(J):
        with use("jax", force=True):
            fam = _band_family(terms)
        return jnp.stack(fam.xvFreqs(*J, *_TH))

    assert numpy.amax(numpy.fabs(numpy.array(f(jnp.array(_JBF[0]))) - ref)) < 1e-10


# (at the 1:1 resonance; J_z of a trapped torus and of one that is not)
_RT = {"jrs": [0.036, 0.044], "Lzs": [0.79, 0.81], "jzs": [0.045, 0.065]}
_RT_J = {True: (0.04, 0.8, 0.056), False: (0.04, 0.8, 0.05)}
_RT_KW = {"angle": 0.5, "ngrid": (17, 64, 16)}


def _numpy_family_trap():
    if "famtrap" not in _NUMPY:
        _NUMPY["famtrap"] = _family(nmodes=(16, 32), resonant_terms=[(2, -2)], **_RT)
    return _NUMPY["famtrap"]


def _torus_and_freqs(torus, *angles):
    return [*torus(*angles), *torus.Freqs()]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("trapped", [True, False])
def test_resonant_torus(backend, trapped):
    # The torus at a resonance set up on a backend is that of numpy, whose
    # slow motion scipy integrates, and so is numpy's torus evaluated at
    # backend angles; its derivatives in the actions and the resonant angle
    # are those of numpy's torus
    fam, J = _numpy_family_trap(), _RT_J[trapped]
    ref = fam.resonant_torus(*J, **_RT_KW)
    assert ref.trapped == trapped
    th = numpy.linspace(-9.0, 40.0, 12).reshape((3, 4))
    bth = _arr(backend, th)
    x = numpy.array(ref(th, 0.3, 1.0 + 2.0 * th))
    acts = [_arr(backend, j) for j in J]
    torus = fam.resonant_torus(*acts, **_RT_KW)
    assert torus.trapped == trapped
    for t in (torus, ref, ref):
        out = t(bth, 0.3, 1.0 + 2.0 * bth)
        for o, r in zip(out, x):
            assert o.shape == th.shape
            assert numpy.amax(numpy.fabs(as_numpy(o) - r)) < 1e-8
    for o, r in zip(torus.Freqs(), ref.Freqs()):
        assert numpy.fabs(as_numpy(o) / r - 1.0) < 1e-8
    # (the grid of the motion at the resonance is kept)
    n = len(fam._charts)
    fam.resonant_torus(*acts, **{**_RT_KW, "angle": 0.45})
    assert len(fam._charts) == n
    with pytest.raises(ValueError, match="leaves the box"):
        fam.resonant_torus(_arr(backend, 0.037), J[1], 0.055, **_RT_KW)

    def f(x):
        kw = {**_RT_KW, "angle": x[3]}
        return fam.resonant_torus(x[0], x[1], x[2], **kw).Freqs()

    x0, h = numpy.array([*J, _RT_KW["angle"]]), (1e-6, 1e-6, 1e-6, 1e-4)
    fd = numpy.array(
        [
            _fd(lambda v: numpy.array(f([*x0[:k], v, *x0[k + 1 :]])), x0[k], h[k])
            for k in range(4)
        ]
    ).T
    if backend == "jax":
        g = numpy.asarray(jax.jacfwd(lambda x: jnp.stack(f(x)))(jnp.asarray(x0)))
    else:
        xt = torch.tensor(x0, requires_grad=True)
        g = [torch.autograd.grad(o, xt, retain_graph=True)[0] for o in f(xt)]
        g = numpy.array([as_numpy(v) for v in g])
    assert numpy.all(numpy.fabs(g - fd) < 1e-4 * numpy.amax(numpy.fabs(fd), axis=0))


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jit_resonant_torus():
    # Under jax.jit the torus is set up for traced actions, whether it is
    # trapped or not; one that does not close in the box is nan, and the
    # resonance is needed when the family has several
    fam = _numpy_family_trap()
    th = (1.3, 0.3, 2.1)

    def f(*J):
        return jnp.stack(_torus_and_freqs(fam.resonant_torus(*J, **_RT_KW), *th))

    jf = jax.jit(f)
    for J in _RT_J.values():
        ref = numpy.array(_torus_and_freqs(fam.resonant_torus(*J, **_RT_KW), *th))
        assert numpy.amax(numpy.fabs(numpy.asarray(jf(*J)) - ref)) < 1e-8
    assert numpy.all(numpy.isnan(numpy.asarray(jf(0.037, 0.8, 0.055))))
    # numpy's torus at traced angles
    torus = fam.resonant_torus(*_RT_J[False], **_RT_KW)
    ref = numpy.array(torus(*th))
    out = jax.jit(lambda a: jnp.stack(torus(a, *th[1:])))(th[0])
    assert numpy.amax(numpy.fabs(numpy.asarray(out) - ref)) < 1e-8
    two = copy.copy(fam)
    two._terms = ((2, -2), (4, -2))
    J = _RT_J[False]
    same = two.resonant_torus(*(jnp.asarray(j) for j in J), **_RT_KW)
    assert numpy.fabs(float(same.Freqs()[0]) - float(torus.Freqs()[0])) < 1e-8
    with pytest.raises(ValueError, match="needs term="):
        jax.jit(lambda jr: two.resonant_torus(jr, *J[1:], **_RT_KW).Freqs()[0])(J[0])

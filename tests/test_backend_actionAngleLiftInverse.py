###############################################################################
# test_backend_actionAngleLiftInverse.py: the lifted tori of
# actionAngleLiftInverse set up and evaluated natively under jax/torch --
# values against the numpy path, derivatives in the potential's parameters
# and in the actions against finite differences of the numpy set-up, and
# jit of the evaluation and of the set-up.
###############################################################################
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

    kw = {"delta": 0.45, "nmodes": (24, 24), **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return actionAngleLiftInverse(
            pot=_pot() if pot is None else pot, jrs=jr, Lzs=_J[1], jzs=_J[2], **kw
        )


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


_NUMPY_START = {}


def _start(modes=(24, 24), J=_J):
    # the torus of the Staeckel approximation on a torus's grid (numpy)
    if (modes, J) not in _NUMPY_START:
        from galpy.actionAngle import actionAngleStaeckelInverse

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            aAS = actionAngleStaeckelInverse(
                pot=_pot(),
                delta=0.45,
                u0="torus",
                jrs=J[0],
                Lzs=J[1],
                jzs=J[2],
                progressbar=False,
            )
        G = _grid("numpy", modes, (4, 8), 0.1, (-0.02, 0.0))
        R, vR, _, z, vz, _ = aAS(*J, G.tr.ravel(), 0.0, G.tz.ravel())
        _NUMPY_START[(modes, J)] = numpy.array(
            [numpy.reshape(x, G.tr.shape) for x in (R, z, vR, vz)]
        )
    return _NUMPY_START[(modes, J)]


def _lifted(backend, modes=(24, 24), J=_J, start=_J, pot=None, jrz=None, tol=1e-10):
    # -> the torus, and K, Omega, and the errors of its Newton iteration
    G = _grid(backend, modes, (4, 8), 0.1, (-0.02, 0.0))
    torus = _core()._LiftedTorus(_pot() if pot is None else pot, J[1], G)
    jrz = _on(backend, numpy.array([J[0], J[2]])) if jrz is None else jrz
    K0 = _on(backend, _start(modes, start))
    return (torus, *torus.lift(K0, jrz, tol, 20, 1e-3)[:3])


@pytest.mark.parametrize("backend", ["numpy", *BACKENDS])
def test_torus_iteration(backend):
    # Newton's iteration from the torus of the Staeckel approximation gives a
    # torus of the potential: the invariance error goes to the tolerance, the
    # energy is the same all over it, and it has the actions asked for
    from galpy.potential import evaluatePotentials

    torus, K, Om, errs = _lifted(backend)
    errs = as_numpy(errs)
    assert errs[0] > 1e-3 and errs[-1] < 1e-10 and numpy.all(numpy.diff(errs) < 0.0)
    assert numpy.amax(numpy.fabs(as_numpy(torus.actions(K)) - [_J[0], _J[2]])) < 1e-12
    assert numpy.amax(numpy.fabs(as_numpy(torus.frequencies(K)) - as_numpy(Om))) < 1e-10
    # phi - theta_phi has no mean, and the rate of phi is L_z / R^2
    Omphi, dphi = torus.azimuth(K, Om, 1e-3)
    dr, dz = torus.G.d(dphi)
    R, z, pR, pz = as_numpy(K)
    rate = float(Omphi) + float(Om[0]) * as_numpy(dr) + float(Om[1]) * as_numpy(dz)
    assert numpy.fabs(float(torus.G.mean(dphi))) < 1e-14
    assert numpy.amax(numpy.fabs(rate - _J[1] / R**2)) < 1e-7
    H = 0.5 * (pR**2 + pz**2 + _J[1] ** 2 / R**2) + as_numpy(
        evaluatePotentials(_pot(), R.ravel(), z.ravel())
    ).reshape(R.shape)
    assert numpy.ptp(H) < 1e-8
    if backend != "numpy":
        _, Kn, Omn, errsn = _lifted("numpy")
        assert len(errs) == len(errsn)
        assert numpy.amax(numpy.fabs(as_numpy(K) - Kn)) < 1e-12
        assert numpy.amax(numpy.fabs(as_numpy(Om) - Omn)) < 1e-12
    # with too few modes the iteration ends when no shortened step lowers the
    # error
    errs = as_numpy(_lifted(backend, (6, 6), (0.3, 0.6, 0.2), (0.3, 0.6, 0.2))[-1])
    assert len(errs) < 21 and errs[-1] > 1e-4


@pytest.mark.parametrize("backend", ["numpy", *BACKENDS])
def test_torus_derivatives(backend):
    # The derivatives of a torus and of its frequencies with respect to the
    # actions, from the torus alone, against finite differences of tori; on a
    # backend, the iteration's own derivatives with respect to J_R and J_z
    # (the implicit-function theorem) are the same, and those with respect to
    # a parameter of the potential agree with finite differences
    def num(J=_J, pot=None):
        _, K, Om, _ = _lifted("numpy", J=J, pot=pot)
        return numpy.append(K.ravel(), Om)

    torus, K, Om, _ = _lifted(backend)
    dK, hess = (as_numpy(x) for x in torus.derivatives(K, Om, 1e-2))
    assert dK.shape == (3, *K.shape)
    assert numpy.amax(numpy.fabs(hess - hess.T)) < 1e-6 * numpy.amax(numpy.fabs(hess))
    fd = []
    for k in range(3):
        fd.append(
            _fd(
                lambda x: num(tuple(x if i == k else _J[i] for i in range(3))),
                _J[k],
                1e-2 * _J[k],
            )
        )
        # (the points of a torus move along it freely: its frequencies)
        assert numpy.amax(numpy.fabs(hess[::2, k] - fd[k][-2:])) < 1e-6
    if backend == "numpy":
        return
    p0 = float(_pot()[1]._amp)
    fdp = _fd(lambda p: num(pot=_pot(p)), p0, 3e-3 * p0)[-2:]
    j0 = numpy.array([_J[0], _J[2]])
    if backend == "jax":
        gp = jax.jacfwd(lambda p: _lifted(backend, pot=_pot(p))[2])(jnp.asarray(p0))
        gj = jax.jacfwd(lambda j: _lifted(backend, jrz=j)[2])(jnp.asarray(j0))
    else:
        p, j = (
            torch.tensor(p0, requires_grad=True),
            torch.tensor(j0, requires_grad=True),
        )
        Omp, Omj = _lifted(backend, pot=_pot(p))[2], _lifted(backend, jrz=j)[2]
        gp, gj = (
            torch.stack(
                [torch.autograd.grad(o[k], x, retain_graph=True)[0] for k in range(2)]
            )
            for o, x in ((Omp, p), (Omj, j))
        )
    assert numpy.amax(numpy.fabs(as_numpy(gp) - fdp)) < 5e-8
    assert numpy.amax(numpy.fabs(as_numpy(gj) - hess[::2, ::2])) < 1e-6


@pytest.mark.parametrize("backend", BACKENDS)
def test_values_match_numpy(backend):
    # Tori set up from backend actions are the numpy tori (to the
    # convergence of the iteration), and the numpy tori evaluate on a
    # backend for backend angles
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
        *(_arr("torch", x) for x in (*J, 0.45)), torch, None, (16, 16)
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


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_derivatives_wrt_actions():
    # Tori set up from differentiated actions: d(x, v, Omega)/dJ_R at fixed
    # angles (the torus's own linearized invariance equation) against a
    # 5-point finite difference of the numpy set-up
    def num(jr):
        return numpy.array(_lift(jr=jr).xvFreqs(jr, *_J[1:], *_TH))

    fd = _fd(num, _J[0], 2e-4)
    jt = torch.tensor(_J[0], requires_grad=True)
    y = _lift(jr=jt).xvFreqs(jt, *_J[1:], *_TH)
    g = numpy.array(
        [float(torch.autograd.grad(y[k], jt, retain_graph=True)[0]) for k in range(9)]
    )
    assert numpy.amax(numpy.fabs(g - fd)) < 1e-6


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


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_resonant_terms_setup_on_backend():
    # A torus without a resonance's terms set up on a backend is numpy's, and
    # so is its distance from the resonance (torch only: the forced-jax suite
    # sets them up in jax)
    terms = [(2, -2)]
    aAn = _lift(resonant_terms=terms)
    aAb = _lift(jr=_arr("torch", [_J[0]]), resonant_terms=terms)
    assert aAb.resonances(*_J) == aAn.resonances(*_J) == terms
    for o, r in zip(aAb.xvFreqs(*_J, *_TH), aAn.xvFreqs(*_J, *_TH)):
        assert numpy.fabs(as_numpy(o) - r) < 1e-9
    d, ref = aAb.resonance_distance(*_J), aAn.resonance_distance(*_J)
    assert _is_backend("torch", d) and d.shape == ref.shape == (1,)
    assert numpy.amax(numpy.fabs(as_numpy(d) / ref - 1.0)) < 1e-6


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


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jit_setup_errors():
    # Under jax.jit, tori need their modes, the focal length of their start
    # and a potential without traced parameters
    def build(kw):
        return lambda x: _lift(**kw(x))._bk["coeffs"][0]

    jr = jnp.asarray([_J[0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="need their modes"):
            jax.make_jaxpr(build(lambda x: dict(jr=x, nmodes=None)))(jr)
        with pytest.raises(ValueError, match="focal length of their start"):
            jax.make_jaxpr(build(lambda x: dict(jr=x, delta=None)))(jr)
        with pytest.raises(ValueError, match="traced parameters"):
            jax.make_jaxpr(build(lambda x: dict(pot=_pot(x))))(float(_pot()[1]._amp))

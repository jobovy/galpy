###############################################################################
# test_backend_actionAngleLiftInverse.py: the numerical core of
# actionAngleLiftInverse (a torus's grid and the Newton iteration on it) under
# numpy and jax/torch -- closed forms and properties of the torus, values
# against the numpy path, and derivatives in the potential's parameters and in
# the actions against finite differences.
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


def _fd(f, x0, h):
    return (-f(x0 + 2 * h) + 8 * f(x0 + h) - 8 * f(x0 - h) + f(x0 - 2 * h)) / (12 * h)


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

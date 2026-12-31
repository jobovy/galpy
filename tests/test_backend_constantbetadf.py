###############################################################################
# test_backend_constantbetadf.py: Track F Pdf.2 -- backend (jax/torch)
# coverage for the constant-beta spherical-DF family: the closed-form
# constantbetaHernquistdf (algebraic beta=0,+-0.5 branches + the general-beta
# hyp2f1 branch, routed through galpy.backend.special via a Pfaff transform so
# the z<=0 fallback covers the DF's z=Etilde in [0,1] regime) and
# constantbetaPowerLawdf, plus the shared anisotropic _constantbetadf base
# machinery (_vmomentdensity, _dMdE, _p_v_at_r). The numpy path is
# byte-identical (test_sphericaldf unchanged); this exercises the
# resolved-namespace dispatch: parity numpy<->jax<->torch of fE / __call__ /
# moments / dM/dE, grad-vs-FD, and the numpy-side sampling contract.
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

import galpy.backend
from galpy.backend import as_numpy, use
from galpy.df import constantbetadf, constantbetaHernquistdf, constantbetaPowerLawdf
from galpy.potential import (
    DehnenCoreSphericalPotential,
    HernquistPotential,
    PlummerPotential,
    PowerSphericalPotential,
    TriaxialGaussianPotential,
)


def _arr(backend, x):
    return jnp.asarray(x) if backend == "jax" else torch.tensor(x)


def _is_backend_array(backend, x):
    if backend == "jax":
        return isinstance(x, jax.Array)
    return torch.is_tensor(x)


_HP = HernquistPotential(amp=2.3, a=1.3)
_PSI0 = float(-_HP(0, 0, use_physical=False))
_PP = PowerSphericalPotential(amp=1.0, alpha=2.5)
# smooth, finite core -> exercises the generic constantbetadf fE inversion
_DC = DehnenCoreSphericalPotential(amp=2.5, a=1.15)

# beta with closed-form (algebraic) fE and beta needing the hyp2f1 branch
_ALG_BETAS = [-0.5, 0.0, 0.5]
_HYP_BETAS = [-0.4, 0.3]

# in-bounds E grid (Etilde in (0,1)) + out-of-bounds points (E>0, E<-psi0). E==0
# is excluded: for beta=0 the numpy arcsin term is 0/0 -> NaN there (a known
# 1-D numpy edge), which the backend maps to the correct fE->0 limit (tested
# separately in test_fE_zero_edge)
_EGRID = numpy.concatenate(
    [numpy.linspace(0.99 * _HP(0, 0), -1e-4, 21), [0.5, -1.5 * _PSI0]]
)
_ENEG = numpy.linspace(-0.95 * _PSI0, -0.05 * _PSI0, 11)
_RS = numpy.array([0.13, 0.5, 1.3, 5.2, 13.0])
# power-law: relative energy eps=-E>0 is bound; out-of-bounds is E>=0
_EGRIDP = numpy.concatenate([numpy.linspace(-10.0, -0.1, 21), [0.5, 0.0, 1e-8]])
_RSP = numpy.array([0.5, 1.3, 5.0, 20.0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_fE_parity_hernquist(backend):
    # algebraic branches (beta=0,+-0.5) are exact closed forms; the general-beta
    # branch goes through the Pfaff-transformed backend hyp2f1 fallback, whose
    # floor is ~3e-7 over Etilde in [0,1] (validated vs scipy)
    for beta in _ALG_BETAS:
        dfh = constantbetaHernquistdf(pot=_HP, beta=beta)
        ref = dfh.fE(_EGRID)
        got = dfh.fE(_arr(backend, _EGRID))
        assert _is_backend_array(backend, got)
        numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-12)
    for beta in _HYP_BETAS:
        dfh = constantbetaHernquistdf(pot=_HP, beta=beta)
        ref = dfh.fE(_EGRID)
        got = dfh.fE(_arr(backend, _EGRID))
        assert _is_backend_array(backend, got)
        numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fE_parity_powerlaw(backend):
    # closed-form power-law fE = eta * (-E)^n; exact on the backend
    for beta in [-0.5, 0.0, 0.3, 0.5]:
        dfp = constantbetaPowerLawdf(pot=_PP, beta=beta, rmax=100.0, rmin=1e-4)
        ref = dfp.fE(_EGRIDP)
        got = dfp.fE(_arr(backend, _EGRIDP))
        assert _is_backend_array(backend, got)
        numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-12)
    # scalar (0-d) input: numpy returns out[0]; backend returns a 0-d array
    dfp = constantbetaPowerLawdf(pot=_PP, beta=0.3, rmax=100.0, rmin=1e-4)
    got = dfp.fE(_arr(backend, -1.0))
    assert float(as_numpy(got)) == pytest.approx(float(dfp.fE(-1.0)), rel=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fE_zero_edge(backend):
    # E == 0 (Etilde == 0) is 0/0 in the numpy arcsin term for beta=0 (NaN in
    # 1-D numpy); the backend branch implements the correct fE -> 0 limit,
    # NaN-free (special-fn edge testing)
    dfh = constantbetaHernquistdf(pot=_HP, beta=0.0)
    got = as_numpy(dfh.fE(_arr(backend, numpy.array([0.0, -0.0, -1e-300]))))
    assert numpy.all(got == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fE_outofbounds(backend):
    # out-of-bounds E -> exactly 0 on the dead branch (functional masking)
    dfh = constantbetaHernquistdf(pot=_HP, beta=0.3)
    oob = as_numpy(dfh.fE(_arr(backend, numpy.array([0.5, 1.0, -1.5 * _PSI0, 0.0]))))
    assert numpy.all(oob == 0.0)
    dfp = constantbetaPowerLawdf(pot=_PP, beta=0.3, rmax=100.0, rmin=1e-4)
    oobp = as_numpy(dfp.fE(_arr(backend, numpy.array([0.5, 0.0, 1e-8]))))
    assert numpy.all(oobp == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_call_parity(backend):
    # anisotropic __call__: (E, L) tuple form (f = L^{-2beta} fE) and the
    # 6-coordinate form
    dfh = constantbetaHernquistdf(pot=_HP, beta=0.3)
    E = numpy.linspace(0.99 * _HP(0, 0), -1e-4, 8)
    L = numpy.linspace(0.2, 1.5, 8)
    ref = dfh((E, L))
    got = dfh((_arr(backend, E), _arr(backend, L)))
    assert _is_backend_array(backend, got)
    numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-6)
    R = numpy.array([0.5, 1.1, 1.7, 2.9])
    vR = numpy.array([0.1, -0.2, 0.3, 0.05])
    vT = numpy.array([0.3, 0.5, 0.2, 0.4])
    z = numpy.array([0.2, -0.3, 0.5, 0.1])
    vz = numpy.array([-0.1, 0.2, 0.05, 0.1])
    ref6 = dfh(R, vR, vT, z, vz, numpy.zeros_like(R))
    got6 = dfh(*(_arr(backend, c) for c in (R, vR, vT, z, vz)))
    assert _is_backend_array(backend, got6)
    numpy.testing.assert_allclose(as_numpy(got6), ref6, rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_moments_parity(backend):
    # sigmar/sigmat (GL-vs-adaptive quadrature over v) and beta(r); the
    # anisotropic constant-beta base _vmomentdensity. beta=0 hits the GL floor
    # (~1e-9), the hyp2f1-fE betas ~1e-8 (measured); scalar + vector r
    for pot, betas, rs, ctor in (
        (_HP, [-0.5, 0.0, 0.3, 0.5], _RS, _mk_hern),
        (_PP, [0.3], _RSP, _mk_pl),
    ):
        for beta in betas:
            df = ctor(beta)
            for name in ("sigmar", "sigmat"):
                f = getattr(df, name)
                ref = numpy.array([f(r) for r in rs])
                got = numpy.array([float(f(_arr(backend, r))) for r in rs])
                gotv = f(_arr(backend, rs))
                assert _is_backend_array(backend, gotv)
                numpy.testing.assert_allclose(got, ref, rtol=1e-7)
                numpy.testing.assert_allclose(as_numpy(gotv), ref, rtol=1e-7)
            refb = numpy.array([df.beta(r) for r in rs])
            gotb = numpy.array([float(as_numpy(df.beta(_arr(backend, r)))) for r in rs])
            numpy.testing.assert_allclose(gotb, refb, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_vmomentdensity_divergent_potential(backend):
    # a divergent potential (alpha<2 -> Phi(inf)=inf -> v_esc=inf) drives the base
    # _vmomentdensity onto the fixed_quad_semiinfinite branch (integrate the v_esc=inf
    # tail via a reciprocal map instead of to an infinite fixed_quad limit -> NaN)
    # (correctness of the divergent case is covered by test_sphericaldf's
    # test_constantbeta_differentpotentials_dens_directint; here we just need the
    # backend semiinfinite branch to run and return a finite, positive density.)
    df = constantbetadf(pot=PowerSphericalPotential(amp=1.3, alpha=1.9), twobeta=-1)
    got = df.vmomentdensity(_arr(backend, 1.3), 0, 0)
    assert _is_backend_array(backend, got)
    val = float(as_numpy(got))
    assert numpy.isfinite(val) and val > 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_dMdE_parity(backend):
    # anisotropic constant-beta dM/dE (GL after the r = rphi - s^2 turning-point
    # substitution). rtol 1e-5 is the numpy adaptive-quad floor at the
    # (E-Phi)^{1/2-beta} endpoint (measured ~1.3e-6 at beta=-0.4, ~4.9e-7 at
    # beta=0) plus the hyp2f1-fE floor; the algebraic betas hit ~1e-15
    for beta in [-0.5, -0.4, 0.0, 0.3, 0.5]:
        dfh = constantbetaHernquistdf(pot=_HP, beta=beta)
        ref = dfh.dMdE(_ENEG)
        got = dfh.dMdE(_arr(backend, _ENEG))
        assert _is_backend_array(backend, got)
        numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-5)
    # out-of-bounds E -> exactly zero on the dead branch
    dfh = constantbetaHernquistdf(pot=_HP, beta=0.3)
    assert numpy.all(as_numpy(dfh.dMdE(_arr(backend, numpy.array([0.5])))) == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fE_grad_vs_fd(backend):
    # d fE/dE through the closed-form and hyp2f1 branches; out-of-bounds grad
    # is a finite 0 (dead-branch guards)
    for pot, beta, E0, ctor in (
        (_HP, -0.5, -0.5 * _PSI0, _mk_hern),
        (_HP, 0.3, -0.5 * _PSI0, _mk_hern),
        (_PP, 0.3, -2.0, _mk_pl),
    ):
        df = ctor(beta)
        eps = 1e-6
        fd = (
            df.fE(numpy.atleast_1d(E0 + eps))[0] - df.fE(numpy.atleast_1d(E0 - eps))[0]
        ) / (2.0 * eps)
        if backend == "jax":
            g = float(jax.grad(lambda E: df.fE(E))(jnp.asarray(E0)))
            goob = float(jax.grad(lambda E: df.fE(E))(jnp.asarray(0.5)))
        else:
            t = torch.tensor(E0, requires_grad=True)
            df.fE(t).backward()
            g = float(t.grad)
            t = torch.tensor(0.5, requires_grad=True)
            df.fE(t).backward()
            goob = float(t.grad)
        numpy.testing.assert_allclose(g, fd, rtol=1e-6)
        assert goob == 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_moment_grad_vs_fd(backend):
    # d(sigma_r)/dr through the GL moment integrals (limits + Phi(r) + fE)
    dfh = constantbetaHernquistdf(pot=_HP, beta=0.3)
    r0, eps = 1.3, 1e-5
    fd = (dfh.sigmar(r0 + eps) - dfh.sigmar(r0 - eps)) / (2.0 * eps)
    if backend == "jax":
        g = float(jax.grad(lambda r: dfh.sigmar(r))(jnp.asarray(r0)))
    else:
        t = torch.tensor(r0, requires_grad=True)
        dfh.sigmar(t).backward()
        g = float(t.grad)
    numpy.testing.assert_allclose(g, fd, rtol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sample_numpy_side_forced(backend):
    # sampling is numpy-side by design: under a forced backend the numpy RNG
    # draw sequence is unchanged and the outputs are numpy arrays; only the
    # deterministic sub-steps (fE/vesc/pvr grids, closed-form icmf) run on the
    # backend, so draws match the pure-numpy ones to the grids' fp noise
    # (Hernquist's pvr grid inherits the hyp2f1 floor -> looser tol)
    for ctor, kw, rtol, atol in (
        (constantbetaHernquistdf, dict(pot=_HP, beta=0.3), 1e-6, 1e-8),
        (
            constantbetaPowerLawdf,
            dict(pot=_PP, beta=0.3, rmax=100.0, rmin=1e-4),
            1e-9,
            1e-11,
        ),
    ):
        ref_df = ctor(**kw)
        numpy.random.seed(10)
        ref = ref_df.sample(n=100, return_orbit=False)
        dfb = ctor(**kw)
        numpy.random.seed(10)
        with galpy.backend.use(backend, force=True):
            got = dfb.sample(n=100, return_orbit=False)
        for g, r in zip(got, ref):
            assert isinstance(g, numpy.ndarray) and not _is_backend_array(backend, g)
            numpy.testing.assert_allclose(g, r, rtol=rtol, atol=atol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("beta", [0.5, 0.7, 0.9])
def test_general_beta_hernquist_past_the_old_hyp2f1_limit(backend, beta):
    # beta >= 0.5 gives b = 1-2beta <= 0, so BOTH 2F1 parameters are
    # non-positive and no Euler labeling exists. The fallback used to raise
    # NotImplementedError here, which made this whole DF family numpy-only; it
    # now takes the Pfaff series route (see the hyp2f1 fallback). scipy on the
    # numpy path is the reference, and the agreement is at double precision --
    # the series is exact at the |z| these DFs evaluate at -- so this is a tight
    # bound, not a smoke check.
    dfh = constantbetaHernquistdf(pot=_HP, beta=beta)
    Es = numpy.array([-0.8, -0.5, -0.3]) * _PSI0
    ref = dfh.fE(Es)
    assert numpy.all(numpy.isfinite(ref))
    got = as_numpy(dfh.fE(_arr(backend, Es)))
    numpy.testing.assert_allclose(got, ref, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_general_constantbetadf_fE_backend(backend):
    # The generic constantbetadf (no closed form): the fE inversion integral
    # (non-halfint beta) and the halfint derivative branch, via the backend GL
    # fixed_quad path (_fE_backend / _deriv / _raw_gradfunc). The DF is built
    # *under the forced backend*, so this also exercises the backend
    # construction branches (_autodiff_xp / _make_gradfunc / _make_func, the
    # backend _potInf/_Emin, and the _evalpot_asnumpy startt calibration). The
    # scipy-adaptive numpy path on the same DF is the reference; the fixed-order
    # GL floor is ~1e-5 for the integral inversion, ~1e-6 for the halfint case.
    for kw, rtol in ((dict(beta=0.25), 5e-5), (dict(twobeta=-1), 1e-5)):
        with galpy.backend.use(backend, force=True):
            df = constantbetadf(pot=_DC, **kw)
            Emin, pinf = float(df._Emin), float(df._potInf)
            Es = Emin + numpy.linspace(0.1, 0.9, 7) * (pinf - Emin)
            got = df.fE(_arr(backend, Es))
        assert _is_backend_array(backend, got)
        ref = df.fE(Es)  # numpy default context -> scipy-adaptive, same DF
        numpy.testing.assert_allclose(as_numpy(got), ref, rtol=rtol)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_generic_fE_jit_traceable():
    # The generic constantbetadf reads its fE integration limits off two frozen
    # interpolators, r(Phi) and log10(startt). Both used to be queried with a
    # concrete numpy energy (as_numpy of the clamped E), which made fE
    # untraceable: under jax.jit that clamped energy is a tracer and the
    # conversion raises. Both are Spline1D now, so the clamp stays on-backend.
    # Covers both branches -- twobeta=-1 (half-integer, queries only r(Phi)) and
    # beta=0.25 (the inversion integral, which also queries log10(startt)) --
    # and the out-of-bounds clamp, which is the line that used to force numpy.
    for kw in (dict(twobeta=-1), dict(beta=0.25)):
        with galpy.backend.use("jax", force=True):
            df = constantbetadf(pot=_DC, **kw)
            Emin, pinf = float(df._Emin), float(df._potInf)
            Es = numpy.concatenate(
                [
                    Emin + numpy.linspace(0.1, 0.9, 7) * (pinf - Emin),
                    [pinf + 1.0, Emin - 1.0],  # out of bounds -> exactly zero
                ]
            )
            # tracing must not perturb the value: same kernel, same GL nodes
            traced = assert_jit_matches_eager(
                df.fE, jnp.asarray(Es), rtol=1e-12, atol=0.0
            )
        assert numpy.all(traced[-2:] == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_autodiff_ops_dispatch(backend):
    # autodiff_ops returns the functional (grad, vmap) pair for the backend's
    # namespace and differentiates a simple scalar function correctly; numpy has
    # no autodiff and raises. This is the engine the generic constantbetadf fE
    # derivative chain is built with.
    from galpy.backend import autodiff_ops

    if backend == "jax":
        grad, vmap = autodiff_ops(jnp)
        assert grad is jax.grad and vmap is jax.vmap
        g = vmap(grad(lambda x: x**3))(jnp.asarray([1.0, 2.0]))
        numpy.testing.assert_allclose(as_numpy(g), [3.0, 12.0])
    else:
        grad, vmap = autodiff_ops(torch)
        assert grad is torch.func.grad and vmap is torch.func.vmap
        g = vmap(grad(lambda x: x**3))(torch.tensor([1.0, 2.0]))
        numpy.testing.assert_allclose(as_numpy(g), [3.0, 12.0])
    with pytest.raises(ValueError):
        autodiff_ops(numpy)


@pytest.mark.parametrize("backend", BACKENDS)
def test_general_constantbetadf_cutoff_force(backend):
    # constantbetadf on PowerSphericalPotentialwCutoff: its _Rforce re-coerces
    # coords, so the evaluateRforces divisor is coerced twice under the fE
    # derivative chain's vmap -- which exposes the vmap-tracer's
    # SingleDeviceSharding device to asarray_on_device. Exercises that
    # backend-native force path (fE finite on jax/torch).
    from galpy.potential import PowerSphericalPotentialwCutoff

    pot = PowerSphericalPotentialwCutoff(amp=1.1, alpha=1.4, rc=2.0)
    with galpy.backend.use(backend, force=True):
        df = constantbetadf(pot=pot, beta=0.0)
        Emin, pinf = float(df._Emin), float(df._potInf)
        Es = Emin + numpy.linspace(0.15, 0.9, 5) * (pinf - Emin)
        got = as_numpy(df.fE(_arr(backend, Es)))
    assert numpy.all(numpy.isfinite(got))
    assert numpy.all(got[got != 0.0] > 0.0)


@pytest.mark.skipif("torch" not in BACKENDS, reason="torch-only fallback needs torch")
def test_torch_only_install_autodiff_fallback(monkeypatch):
    # On a torch-only install (no jax) the numpy-eval fE derivative chain is built
    # with torch autodiff instead of jax: _autodiff_xp() returns the torch namespace
    # and _make_gradfunc wraps a torch-vmapped closure so it takes/returns numpy.
    # Force _JAX_LOADED=False so both torch branches run on the normal (jax+torch)
    # CI (the end-to-end torch-built DF is covered by the --backend torch tests).
    import sys

    cbd = sys.modules["galpy.df.constantbetadf"]
    monkeypatch.setattr(cbd, "_JAX_LOADED", False)
    assert cbd._autodiff_xp() is torch
    # _make_gradfunc's torch branch: numpy in -> torch grad -> numpy out.
    vmapped = torch.func.vmap(torch.func.grad(lambda x: x**3))
    gradfunc = cbd._make_gradfunc(vmapped, "torch")
    out = gradfunc(numpy.array([1.0, 2.0]))
    assert isinstance(out, numpy.ndarray)
    numpy.testing.assert_allclose(out, [3.0, 12.0])  # d(x^3)/dx = 3 x^2


def _mk_hern(beta):
    return constantbetaHernquistdf(pot=_HP, beta=beta)


def _mk_pl(beta):
    return constantbetaPowerLawdf(pot=_PP, beta=beta, rmax=100.0, rmin=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "mk,E0,name",
    [(_mk_hern, -0.1, "Hernquist"), (_mk_pl, -1.0, "PowerLaw")],
    ids=["Hernquist", "PowerLaw"],
)
def test_fE_differentiable_in_beta(backend, mk, E0, name):
    # d f_E / d beta -- differentiating the DF w.r.t. its own anisotropy
    # parameter, which is the point of having a constant-beta family.
    #
    # The Hernquist variant could not do this: its normalisation calls
    # scipy.special.gamma on beta, which raises TracerArrayConversionError on a
    # jax tracer and "Can't call numpy() on Tensor that requires grad" on torch.
    # The PowerLaw sibling was already routed, which is why only one of the two
    # worked. Both are checked here so the pair cannot drift apart again.
    #
    # E0 is chosen INSIDE the bound range: outside it f_E is identically 0 for
    # every beta, so the derivative is 0 too and the test would pass while
    # measuring nothing.
    b0, h = 0.3, 1e-6
    val = float(numpy.atleast_1d(mk(b0).fE(numpy.atleast_1d(E0)))[0])
    assert abs(val) > 1e-12, f"{name}: f_E is 0 at E={E0}; pick a bound energy"
    ref = (
        float(numpy.atleast_1d(mk(b0 + h).fE(numpy.atleast_1d(E0)))[0])
        - float(numpy.atleast_1d(mk(b0 - h).fE(numpy.atleast_1d(E0)))[0])
    ) / (2.0 * h)

    with use(backend, force=True):
        if backend == "jax":
            import jax
            import jax.numpy as jnp

            got = float(jax.grad(lambda b: mk(b).fE(jnp.asarray(E0)))(b0))
        else:
            import torch

            b = torch.tensor(b0, dtype=torch.float64, requires_grad=True)
            out = mk(b).fE(torch.tensor(E0, dtype=torch.float64))
            (grad,) = torch.autograd.grad(out, b)
            got = float(grad)
    # h=1e-6 central differences on a smooth function: good to ~1e-9
    assert got == pytest.approx(ref, rel=1e-6), f"{name} d f_E/d beta"


# (beta, rtol) -- each bar is ~10x the MEASURED numpy-vs-jit agreement, and the
# spread across betas is not noise: under a trace every beta takes the general
# hyp2f1 branch, and the fallback's accuracy depends on the (A, B, c) that
# branch happens to request. beta=0 and 0.3 land on the Gauss-Legendre route
# (1e-9..1e-10); the others land on parameters it handles exactly.
_JIT_BETAS = [
    (0.3, 1e-9),  # -> B=0.4, GL route; measured 7.8e-11
    (0.0, 1e-8),  # -> B=1.0, GL route; measured 6.8e-10
    (0.5, 1e-13),  # measured 1.3e-15
    (-0.5, 1e-13),  # measured 5.7e-15
    (-1.5, 1e-12),  # measured 2.3e-14
]


@pytest.mark.skipif(jax is None, reason="jax not installed")
@pytest.mark.parametrize("beta,rtol", _JIT_BETAS, ids=[str(b) for b, _ in _JIT_BETAS])
def test_fE_traceable_in_beta_under_external_jit(beta, rtol):
    # d f_E / d beta works eagerly, but the EXTERNAL-jit contract is stronger:
    # constructing and evaluating the DF with a dynamic beta inside jax.jit used
    # to raise TracerBoolConversionError at ``if self._beta == 0.0``. Those
    # exact-beta closed forms cannot be selected from a tracer, so they now go
    # through concretely_true and a traced beta falls through to the general
    # hyp2f1 branch -- of which they are all special cases.
    #
    # beta = 0, +-0.5 are parametrized precisely BECAUSE they are the branches
    # being skipped: they are where falling through could silently give a
    # different number, and they are checked against the numpy path, which does
    # take the closed form.
    with use("jax", force=True):
        got = jax.jit(lambda b: _mk_hern(b).fE(jnp.asarray(-0.1)))(jnp.asarray(beta))
    want = float(numpy.atleast_1d(_mk_hern(beta).fE(numpy.atleast_1d(-0.1)))[0])
    numpy.testing.assert_allclose(float(numpy.ravel(as_numpy(got))[0]), want, rtol=rtol)


# NOT TESTED HERE: d f_E/d beta THROUGH an external jit, i.e.
# jax.jit(jax.grad(...)). It is a real contract and it does work, but the trace
# costs >25 MINUTES to compile on this DF -- measured, after a CI runner died
# mid-test and made me time what I had already shipped. A 25-minute test does
# not belong in a shard, and the two halves of what it covered are covered
# cheaply and separately: the value under jit by the parametrized test above
# (~3 s per beta), and the gradient by test_fE_differentiable_in_beta (eager
# grad vs finite differences, both DF classes, both backends). What is left
# uncovered is specifically grad-composed-with-jit; closing it needs the
# compile cost brought down first, not a slower test.


# --------------------------------------------------------- eta sampling in beta
@pytest.mark.parametrize("backend", BACKENDS)
def test_sample_eta_grid_matches_scipy_and_pins_its_endpoints(backend):
    # With a BACKEND beta the cos(eta) inverse-CDF grid is rebuilt through the
    # backend special functions instead of scipy's. It must be the same grid.
    #
    # The endpoints are asserted EXACTLY, not to a tolerance: the backend hyp2f1
    # returns NaN at z = 1 (measured; it is 1e-16..1e-14 accurate for z < 1), so
    # the series is never evaluated there and the analytic values are pinned
    # instead -- 2F1(0.5,b;1.5;1) = G(1.5)G(1-b)/G(1.5-b) makes the CDF exactly 1
    # at cos(eta)=+1 and 0 at -1 for ANY beta. A NaN leaking in here would make
    # the whole inverse-CDF NaN, so this is the load-bearing assertion.
    from scipy import special as sp

    from galpy.df.constantbetadf import _NCOSETA

    b0 = 0.3
    cosetas = numpy.linspace(-1.0, 1.0, _NCOSETA)
    ref = (
        cosetas
        * sp.hyp2f1(0.5, b0, 1.5, cosetas**2.0)
        / numpy.sqrt(numpy.pi)
        / sp.gamma(1.0 - b0)
        * sp.gamma(1.5 - b0)
        + 0.5
    )
    with use(backend, force=True):
        beta = (
            jnp.asarray(b0)
            if backend == "jax"
            else torch.tensor(b0, dtype=torch.float64)
        )
        xp = galpy.backend.get_namespace(beta)
        cg, vg = _mk_hern(beta)._coseta_icmf_grid_backend(xp, beta)
        cg, vg = as_numpy(cg), as_numpy(vg)
    numpy.testing.assert_allclose(cg, ref, rtol=0.0, atol=1e-11)
    numpy.testing.assert_array_equal(vg, cosetas)
    assert cg[0] == 0.0 and cg[-1] == 1.0, "CDF endpoints are not pinned exactly"
    assert numpy.all(numpy.isfinite(cg)), "NaN leaked out of hyp2f1 at z=1"


@pytest.mark.parametrize("backend", BACKENDS)
def test_sample_eta_differentiable_in_beta(backend):
    # d<cos eta>/d beta. Before this, the grid was built with scipy.special on
    # beta and frozen via as_backend_constant, so differentiating the SAMPLER
    # did not return a zero gradient -- it RAISED (TracerArrayConversionError
    # out of scipy's hyp2f1 on a traced beta).
    #
    # Held to h-CONVERGENCE rather than one finite difference: the quantity is a
    # mean over a fixed set of draws, so the FD error is dominated by the
    # truncation term and must shrink with h. A constant offset would be a real
    # gradient bug that a single loose comparison could hide.
    from galpy.backend import random as grandom

    b0, n = 0.3, 4000

    def mean_coseta(beta, key):
        eta = _mk_hern(beta)._sample_eta(1.0, n=n, key=key)
        xp = galpy.backend.get_namespace(eta)
        return xp.mean(xp.cos(eta))

    with use(backend, force=True):
        key = grandom.key(7, backend)
        if backend == "jax":
            got = float(jax.grad(lambda b: mean_coseta(b, key))(b0))
        else:
            b = torch.tensor(b0, dtype=torch.float64, requires_grad=True)
            (grad,) = torch.autograd.grad(mean_coseta(b, key), b)
            got = float(grad)
        errs = []
        for h in (1e-3, 1e-5):
            fd = float(
                as_numpy(
                    (mean_coseta(b0 + h, key) - mean_coseta(b0 - h, key)) / (2.0 * h)
                )
            )
            errs.append(abs(got - fd) / abs(fd))
    assert errs[1] < 1e-3, f"AD vs FD(h=1e-5) off by {errs[1]:.2e}"
    assert errs[1] < errs[0], (
        f"FD error did not shrink with h ({errs[0]:.2e} -> {errs[1]:.2e}); "
        "a constant offset means the gradient is wrong, not merely approximate"
    )


def test_sample_eta_numpy_beta_keeps_the_frozen_grid():
    # A numpy beta must keep reusing the cached scipy grid -- the rebuild is for
    # a backend beta only, so the ordinary path pays nothing and stays identical.
    df = _mk_hern(0.3)
    numpy.random.seed(42)
    eta = df._sample_eta(1.0, n=50)
    assert hasattr(df, "_coseta_icmf_interp"), "the numpy path stopped caching"
    numpy.random.seed(42)
    numpy.testing.assert_array_equal(eta, df._sample_eta(1.0, n=50))


# --- constantbetadf under jax.jit, differentiated w.r.t. the potential ---------
# Inside jit the potential has no concrete value, so construction keeps its tables
# traced: the energy bounds, the r(Phi) root-find and the sampling grids. The
# backend fE needs no calibrated lower limit (its small-r integrand is regular to
# t = 0), so nothing discrete differs from the eager construction under a gradient
# (eager-traced), the reference. Measured: values <= 3.3e-16, gradients <= 8e-15.
from galpy.backend import random as _grandom

_JIT_Q = {
    "fE": lambda d: d.fE(jnp.asarray(-0.8)),
    "dMdE": lambda d: d.dMdE(jnp.asarray(-0.5)),
    "sigmar": lambda d: d.sigmar(jnp.asarray(0.7)),
    "sample_v2": lambda d: sum(
        (x**2).sum()
        for i, x in enumerate(
            d.sample(n=3, key=_grandom.key(3, "jax"), return_orbit=False)
        )
        if i in (1, 2, 4)
    ),
}


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
@pytest.mark.parametrize("beta", [-0.2, 0.5])
@pytest.mark.parametrize("which", list(_JIT_Q))
def test_constantbetadf_under_jit_matches_eager_traced(which, beta):
    def f(a):
        with use("jax", force=True):
            d = constantbetadf(
                pot=HernquistPotential(amp=2.0, a=a), beta=beta, rmin=0.0
            )
            return jnp.sum(jnp.asarray(_JIT_Q[which](d)))

    v_jit = float(jax.jit(f)(1.2))
    g_jit = float(jax.jit(jax.grad(f))(1.2))
    v_eager, g_eager = (float(x) for x in jax.jvp(f, (1.2,), (1.0,)))
    numpy.testing.assert_allclose(v_jit, v_eager, rtol=1e-13)
    numpy.testing.assert_allclose(g_jit, g_eager, rtol=1e-13)


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
def test_constantbetadf_under_jit_needs_an_explicit_rmin():
    def f(a):
        with use("jax", force=True):
            return constantbetadf(pot=HernquistPotential(amp=2.0, a=a), beta=-0.2)._Emin

    with pytest.raises(ValueError, match="pass rmin explicitly"):
        jax.jit(f)(1.2)


@pytest.mark.skipif("jax" not in BACKENDS, reason="jax not installed")
@pytest.mark.parametrize("beta", [-0.45, -0.2, 0.3])
def test_constantbetadf_backend_fE_vs_analytic_hernquist(beta):
    # the backend fE's small-r integrand (Phi - E as the mean force times the
    # offset) is regular to t = 0, so no calibrated lower limit truncates it:
    # against Hernquist's closed form, eager and under jax.jit. Measured
    # <= 7.7e-12; beta = 0.3 (alpha = 0.2) 4.8e-10, the fixed GL order's limit
    # on the substitution's t^0.25 at t = 0 (6.5e-12 at n = 400, and as before).
    # The numpy path is 1e-8 .. 7e-5 off here.
    from galpy.df import constantbetaHernquistdf

    Es = numpy.array([-0.8, -0.5, -0.2, -0.05, -0.01])
    ref = constantbetaHernquistdf(pot=HernquistPotential(amp=2.0, a=1.2), beta=beta).fE(
        Es
    )

    def f(a):
        with use("jax", force=True):
            d = constantbetadf(
                pot=HernquistPotential(amp=2.0, a=a), beta=beta, rmin=0.0
            )
            return d.fE(jnp.asarray(Es))

    rtol = 1e-9 if beta == 0.3 else 5e-11
    numpy.testing.assert_allclose(numpy.asarray(f(jnp.asarray(1.2))), ref, rtol=rtol)
    numpy.testing.assert_allclose(numpy.asarray(jax.jit(f)(1.2)), ref, rtol=rtol)


###############################################################################
# Parameter gradients (gap audit PR 25): beta (and the potential's parameters)
# differentiated through constantbetaHernquistdf / constantbetaPowerLawdf /
# the general constantbetadf, the DF built INSIDE the differentiated function.
# Reference: a Richardson-extrapolated central FD of the numpy DF.
###############################################################################
_C = dict(R=0.9, vR=0.1, vT=0.3, z=0.2, vz=0.05, r=1.1)
_GRAD_RTOL = numpy.array([1e-9, 2e-7, 2e-7])  # (f, vmomentdensity, sigmar)


def _richardson(f, x0, h):
    d = lambda h: (f(x0 + h) - f(x0 - h)) / (2.0 * h)
    d1, d2 = d(h), d(h / 2.0)
    return (4.0 * d2 - d1) / 3.0, numpy.fabs(d2 - d1)


def _outs(df, coords, stack):
    c = coords
    vals = [
        df(c["R"], c["vR"], c["vT"], c["z"], c["vz"]),
        df.vmomentdensity(c["r"], 2, 0),
        df.sigmar(c["r"]),
    ]
    return stack([v.reshape(()) if hasattr(v, "reshape") else v for v in vals])


@pytest.fixture
def df_outputs():
    import contextlib

    def q(build, P, backend=None, mode="numpy"):
        """build(P) -> df; mode 'data': backend coords; 'forced': plain
        coords under use(backend, force=True)"""
        if mode == "numpy":
            return numpy.array([float(as_numpy(v)) for v in _outs(build(P), _C, list)])
        coords = (
            _C if mode == "forced" else {k: _arr(backend, v) for k, v in _C.items()}
        )
        ctx = use(backend, force=True) if mode == "forced" else contextlib.nullcontext()
        stack = jnp.stack if backend == "jax" else torch.stack
        with ctx:
            return _outs(build(P), coords, stack)

    return q


def _ad(backend, q, build, P, key, mode, jit=False):
    if backend == "jax":
        g = lambda x: q(build, {**P, key: x}, "jax", mode)
        jac = jax.jit(jax.jacrev(g)) if jit else jax.jacrev(g)
        return numpy.asarray(jac(jnp.asarray(P[key])))
    t = torch.tensor(P[key], requires_grad=True)
    out = q(build, {**P, key: t}, "torch", mode)
    return numpy.array(
        [float(torch.autograd.grad(o, t, retain_graph=True)[0]) for o in out]
    )


def _hernquist_beta(P):
    return constantbetaHernquistdf(
        pot=HernquistPotential(amp=P["amp"], a=P["a"]), beta=P["beta"]
    )


@pytest.mark.parametrize("mode", ["data", "forced"])
@pytest.mark.parametrize("key", ["beta", "amp", "a"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_hernquist_beta_family_grad_vs_fd(backend, key, mode, df_outputs):
    P = {"amp": 2.3, "a": 1.3, "beta": 0.2}
    fd, err = _richardson(
        lambda x: df_outputs(_hernquist_beta, {**P, key: x}), P[key], 1e-3
    )
    assert numpy.all(err < 1e-5 * numpy.fabs(fd))
    gs = [_ad(backend, df_outputs, _hernquist_beta, P, key, mode)]
    if backend == "jax":
        gs.append(_ad(backend, df_outputs, _hernquist_beta, P, key, mode, jit=True))
    # f is closed form; vmomentdensity/sigmar are a fixed-order GL over v vs
    # numpy's adaptive quad -- the GL floor of d/dbeta (log v weights) is
    # measured at 7e-8 for sigmar
    for g in gs:
        for gi, fi, rt in zip(g, fd, _GRAD_RTOL):
            numpy.testing.assert_allclose(gi, fi, rtol=rt, atol=1e-12)


def _powerlaw_beta(P):
    return constantbetaPowerLawdf(
        pot=PowerSphericalPotential(amp=P["amp"], alpha=2.5),
        beta=P["beta"],
        rmax=1e4,
        rmin=1e-4,
    )


@pytest.mark.parametrize("key", ["beta", "amp"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_powerlaw_beta_family_grad_vs_fd(backend, key, df_outputs):
    # FORCED mode (plain coordinates). Data mode evaluates Phi(rmax) at a plain
    # rmax with backend parameters: the parameter-aware namespace (gap PR 1).
    P = {"amp": 1.0, "beta": 0.2}
    fd, err = _richardson(
        lambda x: df_outputs(_powerlaw_beta, {**P, key: x}), P[key], 1e-3
    )
    assert numpy.all(err < 1e-5 * numpy.fabs(fd))
    gs = [_ad(backend, df_outputs, _powerlaw_beta, P, key, "forced")]
    if backend == "jax":
        gs.append(_ad(backend, df_outputs, _powerlaw_beta, P, key, "forced", jit=True))
    for g in gs:
        for gi, fi, rt in zip(g, fd, _GRAD_RTOL):
            numpy.testing.assert_allclose(gi, fi, rtol=rt, atol=1e-12)


def _general_beta(P):
    return constantbetadf(
        pot=HernquistPotential(amp=P["amp"], a=P["a"]), beta=P["beta"], rmin=1e-4
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_general_constantbetadf_beta_grad_matches_hernquist(backend, df_outputs):
    # the general (numerically inverted) DF of a Hernquist potential IS
    # constantbetaHernquistdf: compare d/dbeta against the closed form's AD
    # (itself pinned to FD above). f and sigmar only (no vmomentdensity: the
    # general DF's moments are covered by the existing parity tests).
    P = {"amp": 2.3, "a": 1.3, "beta": 0.2}
    ref = _ad(backend, df_outputs, _hernquist_beta, P, "beta", "forced")
    g = _ad(backend, df_outputs, _general_beta, P, "beta", "forced")
    # the general fE inversion vs the closed form: measured <= 2e-9
    numpy.testing.assert_allclose(g[[0, 2]], ref[[0, 2]], rtol=1e-7)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_general_constantbetadf_traced_beta_says_why():
    # floor(1.5 - beta) picks the inversion's derivative order: no value under jit
    with pytest.raises(NotImplementedError, match="derivative order"):
        jax.jit(lambda b: _general_beta({"amp": 2.3, "a": 1.3, "beta": b})._m)(0.2)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_built_inside_jit_from_plain_parameters():
    # built inside a user's jax.jit from plain parameters, differentiated in a
    # coordinate: the numpy-side setup must run on concrete values there (its jax
    # derivative chain and as_numpy_constant staged them into tracers)
    from galpy.potential import HernquistPotential

    def f(R):
        df = constantbetadf(pot=HernquistPotential(amp=2.3, a=1.3), beta=0.2, rmin=1e-4)
        return jnp.reshape(df(R, 0.1, 0.3, 0.2, 0.05), ())

    ve, ge = jax.value_and_grad(f)(jnp.asarray(0.9))
    vj, gj = jax.jit(jax.value_and_grad(f))(jnp.asarray(0.9))
    numpy.testing.assert_allclose(float(vj), float(ve), rtol=1e-12)
    numpy.testing.assert_allclose(float(gj), float(ge), rtol=1e-10)

    # FD of the closed-form twin (the quadrature DF's own FD is noise-limited)
    ref = constantbetaHernquistdf(pot=HernquistPotential(amp=2.3, a=1.3), beta=0.2)

    def fd(h):
        return (
            float(ref(0.9 + h, 0.1, 0.3, 0.2, 0.05))
            - float(ref(0.9 - h, 0.1, 0.3, 0.2, 0.05))
        ) / (2.0 * h)

    numpy.testing.assert_allclose(
        float(gj), (4.0 * fd(5e-4) - fd(1e-3)) / 3.0, rtol=1e-7
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_gaussians_in_combination(backend):
    # A tracer that is a sum of spherical Gaussians in a combination of potentials:
    # the backend f(E) is numpy's, and differentiates in a Gaussian's sigma
    def mk(sigma):
        return constantbetadf(
            pot=PlummerPotential(amp=2.0, b=1.5)
            + TriaxialGaussianPotential(amp=1.0, sigma=1.0),
            denspot=TriaxialGaussianPotential(amp=0.7, sigma=sigma)
            + TriaxialGaussianPotential(amp=0.3, sigma=1.6),
            twobeta=-1,
            rmax=numpy.inf,
        )

    Es = numpy.array([-1.8, -1.2, -0.6])
    with use("numpy", force=True):
        dfg = mk(0.8)
        ref = dfg.fE(Es)
        # 4th-order finite difference
        h = 1e-3
        fm2, fm1, fp1, fp2 = (mk(0.8 + k * h).fE(Es) for k in (-2, -1, 1, 2))
        fd = (8.0 * (fp1 - fm1) - (fp2 - fm2)) / (12.0 * h)
    assert numpy.all(ref > 0.0)
    got = dfg.fE(_arr(backend, Es))
    assert _is_backend_array(backend, got)
    numpy.testing.assert_allclose(as_numpy(got), ref, rtol=1e-8)
    if backend == "jax":
        g = jax.jacrev(lambda s: mk(s).fE(jnp.asarray(Es)))(0.8)
    else:
        g = torch.autograd.functional.jacobian(
            lambda s: mk(s).fE(torch.tensor(Es)), torch.tensor(0.8)
        )
    numpy.testing.assert_allclose(as_numpy(g), fd, rtol=1e-7)
    # an axis ratio that is differentiated is not fixed to spherical
    if backend == "torch":
        flat = TriaxialGaussianPotential(c=torch.tensor(1.0, requires_grad=True))
        assert not hasattr(flat, "_ddenstwobetadr")

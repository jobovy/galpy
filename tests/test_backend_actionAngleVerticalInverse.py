###############################################################################
# test_backend_actionAngleVerticalInverse.py: the momentum-matched map of
# actionAngleVerticalInverse evaluated natively under jax/torch -- values
# against the numpy path, derivatives in the action and the angle against
# converged finite differences of the numpy path, canonicity, the J(E)/E(J)
# inverses, jit/compile, and the construction/legacy-mode contract.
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


def _arr(backend, x, grad=False):
    if backend == "jax":
        return jnp.asarray(x)
    return torch.tensor(x, requires_grad=grad)


def _is_backend(backend, x):
    return type(x).__module__.split(".")[0] == (
        "jaxlib" if backend == "jax" else "torch"
    )


def _aAVI(**kw):
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.potential import KGPotential

    kw.setdefault("Es", numpy.linspace(0.0, 0.6, 9))
    return actionAngleVerticalInverse(pot=KGPotential(K=1.0, F=0.5, D=0.5), **kw)


# angles through both turning points (pi/2, 3pi/2) and the midplane crossings
_ANGLES = numpy.array([0.0, 0.3, 0.5 * numpy.pi, 2.0, numpy.pi, 1.5 * numpy.pi, 5.9])


def _fd(f, x0, h):
    return (-f(x0 + 2 * h) + 8 * f(x0 + h) - 8 * f(x0 - h) + f(x0 - 2 * h)) / (12 * h)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "kw",
    [
        {"Es": [0.1, 0.3]},
        {"setup_interp": True},
        {"Es": [0.2]},
    ],
    ids=["two_tori", "interp", "one_torus"],
)
def test_values_match_numpy(backend, kw):
    # a numpy-built family evaluated on a backend gives the numpy path's
    # (x, v, Omega) to round-off, on and between the grid tori (a single torus
    # only at its own action) and at J = 0. A
    # family BUILT on a backend (forced) agrees to ~1e-11: its turning points are
    # polished roots (E - Phi(xmax) ~ 1e-17, against ~2e-14 for numpy's
    # calcxmax), which the frequency amplifies through the samples next to them
    from galpy import backend as gb

    aA = _aAVI(**kw)
    js = list(aA._js) + ([0.137] if len(aA._js) > 1 else [])
    for j in js:
        ref = aA.xvFreqs(j, _ANGLES)
        got = aA.xvFreqs(_arr(backend, j), _arr(backend, _ANGLES))
        with gb.use(backend, force=True):
            gotf = _aAVI(**kw).xvFreqs(j, _ANGLES)
        for g, gf, r in zip(got, gotf, ref):
            assert _is_backend(backend, g) and _is_backend(backend, gf)
            numpy.testing.assert_allclose(as_numpy(g), r, rtol=0.0, atol=2e-14)
            numpy.testing.assert_allclose(as_numpy(gf), r, rtol=0.0, atol=1e-11)
        Om = aA.Freqs(_arr(backend, j))
        assert _is_backend(backend, Om)
        assert abs(float(as_numpy(Om)) - aA.Freqs(j)) < 1e-14


def _jac_backend(backend, aA, j0, angles):
    # d(x, v)/dJ, d(x, v)/dtheta (per angle), and dOmega/dJ by autodiff
    if backend == "jax":

        def f(j, a):
            x, v, O = aA.xvFreqs(j, a)
            return jnp.concatenate([x, v, jnp.atleast_1d(O)])

        gJ = numpy.asarray(
            jax.jacfwd(f, argnums=0)(jnp.asarray(j0), jnp.asarray(angles))
        )
        gA = numpy.asarray(
            jax.jacfwd(f, argnums=1)(jnp.asarray(j0), jnp.asarray(angles))
        )
        n = len(angles)
        return (
            gJ[:n],
            gJ[n : 2 * n],
            numpy.diag(gA[:n]),
            numpy.diag(gA[n : 2 * n]),
            gJ[-1],
        )
    jt, at = _arr(backend, j0, grad=True), _arr(backend, angles, grad=True)
    x, v, O = aA.xvFreqs(jt, at)
    n = len(angles)
    dxdJ, dvdJ = numpy.empty(n), numpy.empty(n)
    for k in range(n):  # per-angle d/dJ (x[k] depends on J only through itself)
        (dxdJ[k],) = torch.autograd.grad(x[k], jt, retain_graph=True)
        (dvdJ[k],) = torch.autograd.grad(v[k], jt, retain_graph=True)
    # x[k] depends on angle k alone, so the gradient of the sum is the diagonal
    (dxda,) = torch.autograd.grad(x.sum(), at, retain_graph=True)
    (dvda,) = torch.autograd.grad(v.sum(), at, retain_graph=True)
    (dOdJ,) = torch.autograd.grad(O, jt)
    return dxdJ, dvdJ, as_numpy(dxda), as_numpy(dvda), float(dOdJ)


@pytest.mark.parametrize("backend", BACKENDS)
def test_derivatives_vs_finite_difference(backend):
    # d(x, v)/dJ, d(x, v)/dtheta and dOmega/dJ against a converged 5-point FD of
    # the numpy path, through both turning points (where the momentum's
    # sin(eta)/sin(tau) form is regularized) and between the grid tori
    aA = _aAVI(setup_interp=True)
    j0, h = 0.137, 3e-4
    n = len(_ANGLES)

    def npxv(j, a):
        x, v, O = aA.xvFreqs(j, numpy.atleast_1d(a))
        return numpy.concatenate([x, v, [O]])

    dJ = _fd(lambda j: npxv(j, _ANGLES), j0, h)
    dA = numpy.array([_fd(lambda a: npxv(j0, a)[:2], a, h) for a in _ANGLES])
    dxdJ, dvdJ, dxda, dvda, dOdJ = _jac_backend(backend, aA, j0, _ANGLES)
    numpy.testing.assert_allclose(dxdJ, dJ[:n], rtol=0.0, atol=1e-10)
    numpy.testing.assert_allclose(dvdJ, dJ[n : 2 * n], rtol=0.0, atol=1e-10)
    numpy.testing.assert_allclose(dOdJ, dJ[-1], rtol=0.0, atol=1e-10)
    numpy.testing.assert_allclose(dxda, dA[:, 0], rtol=0.0, atol=1e-11)
    numpy.testing.assert_allclose(dvda, dA[:, 1], rtol=0.0, atol=1e-11)
    # the map is canonical: {x, v} = dx/dtheta dv/dJ - dx/dJ dv/dtheta = 1
    numpy.testing.assert_allclose(dxda * dvdJ - dxdJ * dvda, 1.0, rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_zero_action_torus(backend):
    # J = 0 is the point at the bottom, with finite derivatives; J < 0 raises
    aA = _aAVI()
    x, v, O = aA.xvFreqs(_arr(backend, 0.0), _arr(backend, _ANGLES))
    assert numpy.all(as_numpy(x) == 0.0) and numpy.all(as_numpy(v) == 0.0)
    assert abs(float(as_numpy(O)) - aA.Freqs(0.0)) < 1e-14
    dxdJ, dvdJ, dxda, dvda, dOdJ = _jac_backend(backend, aA, 0.0, _ANGLES)
    assert all(numpy.all(numpy.isfinite(d)) for d in (dxdJ, dvdJ, dxda, dvda, dOdJ))
    with pytest.raises(ValueError, match="non-negative"):
        aA(_arr(backend, -0.1), _arr(backend, _ANGLES))


@pytest.mark.parametrize("backend", BACKENDS)
def test_J_and_E_inverses(backend):
    # setup_interp=True: E(J) and J(E) invert each other (also off the grid), and
    # dJ/dE = 1 / Omega; without interpolation J(E) looks up a grid torus, with
    # dJ/dE = 1 / Omega of that torus
    aAi = _aAVI(setup_interp=True)
    for E in (0.05, 0.27, 0.5):
        Et = _arr(backend, E, grad=backend == "torch")
        J = aAi.J(Et)
        assert _is_backend(backend, J)
        assert abs(float(as_numpy(J)) - float(aAi.J(E))) < 1e-13
        assert abs(float(as_numpy(aAi.E(J))) - E) < 1e-13
        if backend == "jax":
            dJdE = float(jax.grad(aAi.J)(jnp.asarray(E)))
        else:
            (dJdE,) = torch.autograd.grad(J, Et)
        assert abs(float(dJdE) * aAi.Freqs(float(aAi.J(E))) - 1.0) < 1e-10
    # a one-torus family: J(E) and E(J) only at the torus's own energy and
    # action
    aA1 = _aAVI(Es=[0.3], setup_interp=True)
    J = aA1.J(_arr(backend, 0.3))
    assert abs(float(as_numpy(J)) - float(aA1.J(0.3))) < 1e-14
    assert abs(float(as_numpy(aA1.E(J))) - 0.3) < 1e-14
    with pytest.raises(ValueError, match="Energy outside of the range"):
        aA1.J(_arr(backend, 0.35))
    with pytest.raises(ValueError, match="a single torus can only be evaluated"):
        aA1.E(1.1 * J)
    aA = _aAVI(Es=[0.1, 0.3])
    Et = _arr(backend, 0.3, grad=backend == "torch")
    J = aA.J(Et)
    assert float(as_numpy(J)) == aA._js[1]
    if backend == "jax":
        dJdE = float(jax.grad(aA.J)(jnp.asarray(0.3)))
    else:
        (dJdE,) = torch.autograd.grad(J, Et)
    assert abs(float(dJdE) - 1.0 / aA._Omegas[1]) < 1e-14
    with pytest.raises(ValueError, match="Given energy not found"):
        aA.J(_arr(backend, 0.2))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["interp", "two_tori", "legacy"])
def test_public_energy(backend, kind):
    # E(j) on a backend: the numpy E to round-off, as an array for arrays and
    # a 0-d array for a scalar, with derivative dE/dJ = Omega (between the
    # nodes of an interpolated family, at an explicit torus of a
    # momentum-matched or a torus-mapping instance); an action outside the
    # family, or not among the set-up tori, raises
    if kind == "interp":
        aA = _aAVI(setup_interp=True)
    elif kind == "two_tori":
        aA = _aAVI(Es=[0.1, 0.3])
    else:
        aA = _aAVI(Es=[0.1, 0.3], momentum_matched=False)
    js = numpy.asarray(aA._js)
    j = 0.5 * (js[2] + js[3]) if kind == "interp" else js[1]
    if kind == "interp":
        got = aA.E(_arr(backend, js))
        assert _is_backend(backend, got) and tuple(got.shape) == js.shape
        numpy.testing.assert_allclose(as_numpy(got), aA.E(js), rtol=0.0, atol=1e-14)
    got = aA.E(_arr(backend, j))
    assert _is_backend(backend, got) and got.ndim == 0
    assert abs(float(as_numpy(got)) - aA.E(j)) < 1e-14
    if backend == "jax":
        dEdj = float(jax.grad(aA.E)(jnp.asarray(j)))
    else:
        jt = _arr(backend, j, grad=True)
        (dEdj,) = torch.autograd.grad(aA.E(jt), jt)
    Om = aA.Freqs(j) if kind == "interp" else aA._Omegas[1]
    assert abs(float(dEdj) / float(Om) - 1.0) < 1e-12
    if kind == "interp":
        with pytest.raises(ValueError, match="Action outside of the range"):
            aA.E(_arr(backend, 2.0 * js[-1]))
    else:
        with pytest.raises(ValueError, match="Given action not found"):
            aA.E(_arr(backend, 1.5 * j))
    if kind == "legacy":
        return
    # the family built on a backend (forced) takes its tori's actions and
    # frequencies from the backend tables: numpy's E and dE/dJ = Omega to the
    # construction's ~1e-11
    from galpy import backend as gb

    with gb.use(backend, force=True):
        aB = _aAVI(setup_interp=True) if kind == "interp" else _aAVI(Es=[0.1, 0.3])
    assert aB._mm_bk is not None
    got = aB.E(_arr(backend, j))
    assert _is_backend(backend, got) and got.ndim == 0
    assert abs(float(as_numpy(got)) - aA.E(j)) < 1e-11
    if backend == "jax":
        dEdj = float(jax.grad(aB.E)(jnp.asarray(j)))
    else:
        jt = _arr(backend, j, grad=True)
        (dEdj,) = torch.autograd.grad(aB.E(jt), jt)
    assert abs(float(dEdj) / float(Om) - 1.0) < 1e-10


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("built", ["numpy", "backend"])
def test_actions_outside_the_tori(backend, built):
    # as on numpy: actions beyond a family's tori, or other than a single
    # torus's own, and energies beyond its tori's raise, and those within
    # round-off of the range are moved onto it; under jax.jit (no concrete
    # values) they are clipped
    from galpy import backend as gb

    with gb.use(backend if built == "backend" else "numpy", force=built == "backend"):
        aA, aA1 = _aAVI(), _aAVI(Es=[0.3])
    jtop, j1 = float(numpy.amax(aA._js)), float(aA1._js[0])
    ref = [as_numpy(t) for t in aA.xvFreqs(_arr(backend, jtop), _arr(backend, _ANGLES))]
    got = aA.xvFreqs(_arr(backend, jtop * (1.0 + 1e-13)), _arr(backend, _ANGLES))
    for g, r in zip(got, ref):
        numpy.testing.assert_allclose(as_numpy(g), r, rtol=0.0, atol=1e-10)
    for call in (
        lambda: aA.xvFreqs(_arr(backend, [0.5 * jtop, 1.01 * jtop]), 1.0),
        lambda: aA.Freqs(_arr(backend, 1.01 * jtop)),
    ):
        with pytest.raises(ValueError, match="Action outside of the range"):
            call()
    with pytest.raises(ValueError, match="must be non-negative"):
        aA.xvFreqs(_arr(backend, -0.1), 1.0)
    aA1.xvFreqs(_arr(backend, j1), _arr(backend, _ANGLES))
    for call in (
        lambda: aA1.xvFreqs(_arr(backend, 0.9 * j1), 1.0),
        lambda: aA1.Freqs(_arr(backend, 1.1 * j1)),
    ):
        with pytest.raises(ValueError, match="a single torus can only be evaluated"):
            call()
    # the energies of a family set up for interpolation, the same way
    with gb.use(backend if built == "backend" else "numpy", force=built == "backend"):
        aAi = _aAVI(setup_interp=True)
    Etop = float(numpy.amax(aAi._Es))
    Jtop = float(as_numpy(aAi.J(_arr(backend, Etop))))
    assert (
        abs(float(as_numpy(aAi.J(_arr(backend, Etop * (1.0 + 1e-13))))) - Jtop) < 1e-10
    )
    with pytest.raises(ValueError, match="Energy outside of the range"):
        aAi.J(_arr(backend, 1.01 * Etop))
    if backend == "jax":
        Om = jax.jit(aA.Freqs)(jnp.asarray(1.01 * jtop))
        assert abs(float(Om) - float(as_numpy(aA.Freqs(_arr(backend, jtop))))) < 1e-14
        J = jax.jit(aAi.J)(jnp.asarray(1.01 * Etop))
        assert abs(float(J) - Jtop) < 1e-14


@pytest.mark.parametrize("backend", BACKENDS)
def test_float32_in_float32_out(backend):
    # computed in float64, returned in the dtype of a float32 input
    aA = _aAVI(setup_interp=True)
    if backend == "jax":
        f32 = lambda x: jnp.asarray(x, dtype=jnp.float32)  # noqa: E731
    else:
        f32 = lambda x: torch.tensor(x, dtype=torch.float32)  # noqa: E731
    ref = aA.xvFreqs(0.137, _ANGLES)
    got = aA.xvFreqs(f32(0.137), f32(_ANGLES))
    for g, r in zip(got, ref):
        assert str(g.dtype).endswith("float32")
        numpy.testing.assert_allclose(as_numpy(g), r, rtol=0.0, atol=2e-6)
    for out in (aA.Freqs(f32(0.137)), aA.E(f32(0.137)), aA.J(f32(0.27))):
        assert str(out.dtype).endswith("float32")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "kw",
    [{"setup_interp": True}, {"Es": [0.1, 0.3]}, {"Es": [0.3]}],
    ids=["interp", "two_tori", "one_torus"],
)
def test_array_actions(backend, kw):
    # Arrays of actions, broadcast against the angles: each point is its own
    # torus, as on numpy. A numpy-built family on backend inputs agrees with the
    # numpy array evaluation to round-off and a family built on a backend
    # (forced) to ~1e-11 (as for a single torus), with the J = 0 torus among
    # the points of the family that holds it; the outputs take the broadcast shape (a (tori, angles) grid
    # too), and the frequencies are an array. Each point's derivatives in its
    # action and its angle are those of the single-torus evaluation.
    from galpy import backend as gb

    aA = _aAVI(**kw)
    if "Es" in kw and len(kw["Es"]) == 1:
        # one torus: a family built on a backend stores its tables as the
        # torus's tangent lines, a row of D per point
        js = numpy.array([aA._js[0]] * 3)
    elif "Es" in kw:
        js = numpy.array(
            [aA._js[0], aA._js[1], 0.5 * (aA._js[0] + aA._js[1]), aA._js[1], aA._js[0]]
        )
    else:
        js = numpy.array([0.02, 0.137, 0.0, 0.31, 0.137])
    ang = _ANGLES[: len(js)]
    ref = aA.xvFreqs(js, ang)
    ref2 = aA(js[:, None], _ANGLES[None, :])
    with gb.use(backend, force=True):
        aB = _aAVI(**kw)
    for fam, tol in ((aA, 2e-14), (aB, 1e-11)):
        got = fam.xvFreqs(_arr(backend, js), _arr(backend, ang))
        got2 = fam(_arr(backend, js)[:, None], _arr(backend, _ANGLES)[None, :])
        for g, r in zip(got + got2, ref + ref2):
            assert _is_backend(backend, g) and g.shape == r.shape
            numpy.testing.assert_allclose(as_numpy(g), r, rtol=0.0, atol=tol)
        Om = fam.Freqs(_arr(backend, js))
        assert _is_backend(backend, Om) and Om.shape == js.shape
        numpy.testing.assert_allclose(as_numpy(Om), aA.Freqs(js), rtol=0.0, atol=tol)
    # per-point derivatives (the librating points) against the single torus's
    lib = js > 0.0
    jl, al = js[lib], ang[lib]
    if backend == "jax":
        # jitted, so that the single torus compiles once for all the points

        def f(j, a):
            return jnp.stack(aA.xvFreqs(j, a)[:2])

        dJ, dA = (
            numpy.asarray(d)
            for d in jax.jit(jax.jacfwd(f, argnums=(0, 1)))(
                jnp.asarray(jl), jnp.asarray(al)
            )
        )
        # the Jacobian is diagonal: each point depends on its own (J, theta)
        n = len(jl)
        off = ~numpy.eye(n, dtype=bool)
        assert numpy.all(dJ[:, off] == 0.0) and numpy.all(dA[:, off] == 0.0)
        dJ = numpy.stack([numpy.diag(dJ[q]) for q in range(2)])
        dA = numpy.stack([numpy.diag(dA[q]) for q in range(2)])
        one = jax.jit(jax.jacfwd(lambda j, a: f(j, a)[:, 0], argnums=(0, 1)))
        ref1 = [
            numpy.concatenate(
                [
                    numpy.ravel(d)
                    for d in one(jnp.asarray(jl[k]), jnp.asarray(al[k : k + 1]))
                ]
            )
            for k in range(n)
        ]
    else:
        jt = _arr(backend, jl, grad=True)
        at = _arr(backend, al, grad=True)
        x, v = aA.xvFreqs(jt, at)[:2]
        dJ, dA = [], []
        for q in (x, v):
            gJ, gA = torch.autograd.grad(q.sum(), (jt, at), retain_graph=True)
            dJ.append(as_numpy(gJ))
            dA.append(as_numpy(gA))
        dJ, dA = numpy.stack(dJ), numpy.stack(dA)
        ref1 = []
        for k in range(len(jl)):
            one = _jac_backend(backend, aA, jl[k], al[k : k + 1])
            ref1.append([one[0][0], one[1][0], one[2][0], one[3][0]])
    for k in range(len(jl)):
        numpy.testing.assert_allclose(
            [dJ[0, k], dJ[1, k], dA[0, k], dA[1, k]], ref1[k], rtol=1e-12, atol=1e-14
        )


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jax_jit():
    # the evaluation (bracketed root find included) traces under jax.jit
    aA = _aAVI(setup_interp=True)
    ref = numpy.concatenate([numpy.ravel(v) for v in aA.xvFreqs(0.137, _ANGLES)])

    def f(j, a):
        return jnp.concatenate([jnp.ravel(v) for v in aA.xvFreqs(j, a)])

    got = jax.jit(f)(jnp.asarray(0.137), jnp.asarray(_ANGLES))
    numpy.testing.assert_allclose(numpy.asarray(got), ref, rtol=0.0, atol=2e-14)
    # and an array of actions, one per angle
    js = numpy.array([0.02, 0.137, 0.0, 0.31, 0.137, 0.2, 0.05])
    ref = numpy.concatenate([numpy.ravel(v) for v in aA.xvFreqs(js, _ANGLES)])
    got = jax.jit(f)(jnp.asarray(js), jnp.asarray(_ANGLES))
    numpy.testing.assert_allclose(numpy.asarray(got), ref, rtol=0.0, atol=2e-14)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_compile():
    aA = _aAVI(setup_interp=True)
    ref = numpy.concatenate([numpy.ravel(v) for v in aA.xvFreqs(0.137, _ANGLES)])
    f = torch.compile(
        lambda j, a: torch.cat([torch.atleast_1d(v).ravel() for v in aA.xvFreqs(j, a)]),
        backend="eager",
    )
    got = f(torch.tensor(0.137), torch.tensor(_ANGLES))
    numpy.testing.assert_allclose(as_numpy(got), ref, rtol=0.0, atol=2e-14)


def test_construction_and_legacy_contract():
    # Under a forced backend, or for a potential with backend parameters, the
    # momentum-matched family is built natively and evaluates there (numpy
    # inputs included). The legacy modes (momentum_matched=False / a point
    # transformation) construct on numpy -- under a forced backend too -- and
    # evaluate natively for backend inputs or under a forced backend; a legacy
    # construction cannot take a potential with backend parameters.
    from galpy import backend as gb
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.potential import IsothermalDiskPotential

    isopot = IsothermalDiskPotential(amp=1.0, sigma=0.5)
    legacy = actionAngleVerticalInverse(pot=isopot, Es=[0.3], momentum_matched=False)
    j0 = legacy._js[0]
    for bk in BACKENDS:
        assert _is_backend(bk, legacy(_arr(bk, j0), _arr(bk, numpy.array([0.1])))[0])
        assert _is_backend(bk, legacy.Freqs(_arr(bk, j0)))
        assert _is_backend(bk, legacy.J(_arr(bk, 0.3)))
        with gb.use(bk, force=True):
            aA = actionAngleVerticalInverse(pot=isopot, Es=[0.3])
            assert _is_backend(bk, aA(aA._js[0], numpy.array([0.1]))[0])
            for kw in ({"momentum_matched": False}, {"use_pointtransform": True}):
                aL = actionAngleVerticalInverse(pot=isopot, Es=[0.3], **kw)
                assert _is_backend(bk, aL(aL._js[0], numpy.array([0.1]))[0])
        gpot = IsothermalDiskPotential(amp=_arr(bk, 1.0), sigma=0.5)
        aA = actionAngleVerticalInverse(pot=gpot, Es=[0.3])
        assert _is_backend(bk, aA(float(aA._js[0]), numpy.array([0.1]))[0])
        assert _is_backend(bk, aA.Freqs(float(aA._js[0])))
        assert _is_backend(bk, aA.J(0.3))
        with pytest.raises(NotImplementedError, match="legacy construction"):
            actionAngleVerticalInverse(pot=gpot, Es=[0.3], momentum_matched=False)
        with gb.use(bk, force=True):
            with pytest.raises(NotImplementedError, match="legacy construction"):
                actionAngleVerticalInverse(pot=gpot, Es=[0.3], use_pointtransform=True)


def _param_case(name, backend, p):
    from galpy.potential import IsothermalDiskPotential, KGPotential

    if name == "iso_sigma":
        return IsothermalDiskPotential(amp=1.0, sigma=p)
    return KGPotential(K=p, F=0.5, D=0.5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name,p0", [("iso_sigma", 0.5), ("kg_K", 1.0)])
@pytest.mark.parametrize(
    "kw",
    [
        {"setup_interp": True},
        {"Es": [0.1, 0.3]},
        {"zmax": 1.3, "nE": 9, "setup_interp": True},
    ],
    ids=["interp", "two_tori", "zmax"],
)
def test_derivatives_wrt_potential_parameters(backend, name, p0, kw):
    # the construction is differentiable in the potential's parameters: the
    # (x, v, Omega) of a torus of fixed action at fixed angles, against a
    # 5-point FD of the backend construction itself (numpy's calcxmax roots are
    # too noisy for a sharper reference than ~1e-8); h = 1e-3, since the
    # construction's values are noisy at ~1.4e-13 in the parameter, ~2e-10 in
    # the FD at that step (3e-4 put the FD's noise at the tolerance)
    from galpy.actionAngle import actionAngleVerticalInverse

    J0 = 0.06 if name == "iso_sigma" else 0.11  # (within each family)

    def out(p):
        aA = actionAngleVerticalInverse(pot=_param_case(name, backend, p), **kw)
        x, v, O = aA.xvFreqs(J0, _ANGLES)
        return x, v, O

    def num(p):
        x, v, O = out(_arr(backend, p))
        return numpy.concatenate([as_numpy(x), as_numpy(v), [float(as_numpy(O))]])

    h = 1e-3
    fd = (-num(p0 + 2 * h) + 8 * num(p0 + h) - 8 * num(p0 - h) + num(p0 - 2 * h)) / (
        12 * h
    )
    if backend == "jax":
        g = numpy.asarray(
            jax.jacfwd(
                lambda p: jnp.concatenate(
                    [jnp.ravel(o) for o in out(p)[:2]] + [jnp.atleast_1d(out(p)[2])]
                )
            )(jnp.asarray(p0))
        )
    else:
        pt = torch.tensor(p0, requires_grad=True)
        x, v, O = out(pt)
        flat = torch.cat([x, v, O.reshape(1)])
        g = numpy.array(
            [
                float(torch.autograd.grad(flat[k], pt, retain_graph=True)[0])
                for k in range(len(flat))
            ]
        )
    numpy.testing.assert_allclose(g, fd, rtol=0.0, atol=3e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_zmax_family(backend):
    # zmax= on a backend: the tori of numpy's zmax= family, with energies that
    # follow the potential's parameters (through Phi(0) and Phi(zmax), at fixed
    # zmax). The largest torus's
    # energy is Phi(zmax), exactly in its derivative too, and J(E) at that
    # energy carries the torus's own dJ/dp (before, the energies were constants
    # of the parameter: dE/dp = 0, and J(E) added dPhi/dp / Omega)
    from galpy import backend as gb
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.potential import IsothermalDiskPotential, evaluatelinearPotentials

    zmax, nE, s0 = 1.3, 9, 0.5
    aN = actionAngleVerticalInverse(
        pot=IsothermalDiskPotential(amp=1.0, sigma=s0), zmax=zmax, nE=nE
    )
    with gb.use(backend, force=True):
        aB = actionAngleVerticalInverse(
            pot=IsothermalDiskPotential(amp=1.0, sigma=s0), zmax=zmax, nE=nE
        )
    assert _is_backend(backend, aB._mm_bk["Es"])
    numpy.testing.assert_allclose(aB._Es, aN._Es, rtol=1e-15, atol=1e-15)
    numpy.testing.assert_allclose(
        as_numpy(aB._mm_bk["js"]), aN._js, rtol=1e-12, atol=0.0
    )
    for j in aN._js[1:]:
        ref = aN.xvFreqs(j, _ANGLES)
        with gb.use(backend, force=True):
            got = aB.xvFreqs(float(j), _ANGLES)
        for g, r in zip(got[:2], ref[:2]):
            numpy.testing.assert_allclose(
                as_numpy(g), r, rtol=0.0, atol=1e-12 * numpy.max(numpy.abs(r))
            )

    def fam(s):
        return actionAngleVerticalInverse(
            pot=IsothermalDiskPotential(amp=1.0, sigma=s), zmax=zmax, nE=nE
        )

    def phimax(s):
        return evaluatelinearPotentials(
            IsothermalDiskPotential(amp=1.0, sigma=s), zmax, use_physical=False
        )

    def E_top(s):  # E(j) at the largest torus's own (moving) action
        aA = fam(s)
        return aA.E(aA._mm_bk["js"][-1])

    def J_top(s):  # J(E) at the largest torus's (moving) energy
        return fam(s).J(phimax(s))

    def j_top(s):  # the largest torus's action, from the tables
        return fam(s)._mm_bk["js"][-1]

    if backend == "jax":
        grads = [
            float(jax.grad(f)(jnp.asarray(s0))) for f in (E_top, phimax, J_top, j_top)
        ]
    else:
        grads = []
        for f in (E_top, phimax, J_top, j_top):
            st = torch.tensor(s0, requires_grad=True)
            grads.append(float(torch.autograd.grad(f(st), st)[0]))
    dE, dphi, dJ, dj = grads
    assert abs(dphi) > 1.0  # the energies do move with sigma
    assert abs(dE - dphi) < 1e-13 * abs(dphi)
    assert abs(dJ - dj) < 1e-13 * abs(dj)
    # the largest torus's dJ/dsigma at fixed height against a 5-point FD of
    # the backend construction (as test_derivatives_wrt_potential_parameters)
    fd = _fd(lambda s: float(as_numpy(j_top(_arr(backend, s)))), s0, 1e-3)
    assert abs(dj - fd) < 3e-10


@pytest.mark.parametrize("backend", BACKENDS)
def test_small_tori_on_a_backend(backend):
    # The smallest tori of a vertical potential measured from the midplane,
    # built on a backend: the sweep samples the momentum through the forward
    # transformation's radicand (the force where the potential's round-off
    # would spoil E - Phi), so the family is numpy's to round-off, actions,
    # frequencies, and the tori's (x, v) relative to their size (both used to
    # carry the round-off of E - Phi, ~2e-5 apart)
    from galpy import backend as gb
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.potential import (
        MWPotential2014,
        evaluatelinearPotentials,
        toVerticalPotential,
    )

    pot = toVerticalPotential(MWPotential2014, 1.0)
    Phi0 = float(evaluatelinearPotentials(pot, 0.0, use_physical=False))
    Es = Phi0 + numpy.geomspace(1e-9, 1e-3, 7)
    aN = actionAngleVerticalInverse(pot=pot, Es=Es)
    with gb.use(backend, force=True):
        aB = actionAngleVerticalInverse(
            pot=toVerticalPotential(MWPotential2014, 1.0), Es=Es
        )
    numpy.testing.assert_allclose(
        as_numpy(aB._mm_bk["js"]), aN._js, rtol=1e-12, atol=0.0
    )
    numpy.testing.assert_allclose(
        as_numpy(aB._mm_bk["Om"]), aN._Omegas, rtol=1e-12, atol=0.0
    )
    for j in aN._js:
        ref = aN.xvFreqs(j, _ANGLES)
        with gb.use(backend, force=True):
            got = aB.xvFreqs(float(j), _ANGLES)
        for g, r in zip(got[:2], ref[:2]):
            assert _is_backend(backend, g)
            numpy.testing.assert_allclose(
                as_numpy(g), r, rtol=0.0, atol=1e-12 * numpy.max(numpy.abs(r))
            )


@pytest.mark.skipif(jax is None, reason="jax not installed")
@pytest.mark.parametrize(
    "grid",
    [{"Es": numpy.linspace(0.0, 0.6, 9)}, {"zmax": 1.3, "nE": 9}],
    ids=["Es", "zmax"],
)
def test_jax_jit_construction(grid):
    # the whole pipeline -- construction and evaluation -- traces under jax.jit,
    # and its derivative in a potential parameter does too (with zmax=, the
    # grid's energies are traced as well)
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.potential import IsothermalDiskPotential

    def f(s):
        aA = actionAngleVerticalInverse(
            pot=IsothermalDiskPotential(amp=1.0, sigma=s),
            setup_interp=True,
            **grid,
        )
        x, v, O = aA.xvFreqs(0.11, jnp.asarray(_ANGLES))
        return jnp.concatenate([x, v, jnp.atleast_1d(O)])

    s0 = jnp.asarray(0.5)
    # (jax 0.12 on CI's CPU: 1.15e-14 with a cubic family, 7.4e-14 in the
    # frequency with the quintic one)
    numpy.testing.assert_allclose(
        numpy.asarray(jax.jit(f)(s0)), numpy.asarray(f(s0)), rtol=0.0, atol=1e-13
    )
    numpy.testing.assert_allclose(
        numpy.asarray(jax.jit(jax.jacfwd(f))(s0)),
        numpy.asarray(jax.jacfwd(f)(s0)),
        rtol=0.0,
        atol=1e-11,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_construction_warns_unconverged(backend):
    # the backend construction checks the map's convergence like numpy does
    from galpy import backend as gb
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.potential import LogarithmicHaloPotential
    from galpy.util import galpyWarning

    pot = LogarithmicHaloPotential(normalize=1.0).toVertical(1.0)
    with gb.use(backend, force=True):
        with pytest.warns(galpyWarning, match="not converged"):
            actionAngleVerticalInverse(pot=pot, Es=[0.5, 4.0], mm_npt=6)


def _offset_oscillator():
    # a harmonic oscillator whose potential is 1, not 0, at the midplane
    from galpy.potential.linearPotential import linearPotential

    class _Offset(linearPotential):
        def __init__(self):
            linearPotential.__init__(self, amp=1.0)

        def _evaluate(self, x, t=0.0):
            return 1.0 + 0.5 * x**2.0

        def _force(self, x, t=0.0):
            return -x

        def _x2deriv(self, x, t=0.0):
            return 1.0 + 0.0 * x

    return _Offset()


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_construction_edge_grids(backend):
    # the backend construction handles the same edge grids as numpy: a bottom
    # torus at E = Phi(0) != 0, a family of bottom tori only, and an energy
    # without a turning point (above Phi at infinity), which raises
    from galpy import backend as gb
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.potential import KGPotential, PlummerPotential

    # Phi(0) = 1: an exact harmonic oscillator, whose bottom torus has the
    # frequency sqrt(Phi''(0)) = 1 exactly (numpy approximates it there by the
    # torus at E + 1e-5, to ~5e-9)
    with gb.use(backend, force=True):
        aA = actionAngleVerticalInverse(pot=_offset_oscillator(), Es=[1.0, 1.5, 2.0])
        for j in (0.0, 0.5, 1.0):
            x, v, O = aA.xvFreqs(j, _ANGLES)
            amp = numpy.sqrt(2.0 * j)
            numpy.testing.assert_allclose(
                as_numpy(x), amp * numpy.sin(_ANGLES), rtol=0.0, atol=1e-13
            )
            numpy.testing.assert_allclose(
                as_numpy(v), amp * numpy.cos(_ANGLES), rtol=0.0, atol=1e-13
            )
            assert abs(float(as_numpy(O)) - 1.0) < 1e-13
    # a family of the bottom torus only
    kg = KGPotential(K=1.0, F=0.5, D=0.5)
    ref = actionAngleVerticalInverse(pot=kg, Es=[0.0])
    with gb.use(backend, force=True):
        aA = actionAngleVerticalInverse(pot=kg, Es=[0.0])
        for g, r in zip(aA.xvFreqs(0.0, _ANGLES), ref.xvFreqs(0.0, _ANGLES)):
            assert _is_backend(backend, g)
            numpy.testing.assert_allclose(
                as_numpy(g), as_numpy(r), rtol=0.0, atol=1e-14
            )
    plummer = PlummerPotential(normalize=1.0).toVertical(1.0)
    with pytest.raises(RuntimeError, match="turning point could not be found"):
        actionAngleVerticalInverse(pot=plummer, Es=[0.1, 3.28])
    with gb.use(backend, force=True):
        with pytest.raises(RuntimeError, match="turning point could not be found"):
            actionAngleVerticalInverse(pot=plummer, Es=[0.1, 3.28])
        actionAngleVerticalInverse(pot=plummer, Es=[0.1, 1.0])  # bound: no raise


_LEGACY_MODES = {
    "no_mm": {"momentum_matched": False},
    "poly_pt": {"use_pointtransform": True, "pt_deg": 7},
    "exact_pt": {"use_pointtransform": "exact"},
    "exact_pt_only": {"use_pointtransform": "exact", "pt_only": True},
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", list(_LEGACY_MODES))
@pytest.mark.parametrize("interp", [False, True], ids=["grid", "interp"])
def test_legacy_values_match_numpy(backend, mode, interp):
    # the legacy evaluation (built on numpy) gives the numpy path's
    # (x, v, Omega) natively, for backend inputs and under a forced backend, on
    # the grid tori and (interpolated) between them
    from galpy import backend as gb
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.potential import KGPotential

    # angle_tol: numpy's root of the angle relation to round-off, as sharp as
    # the backend's polished one (the default 1e-12 leaves ~3e-13 in x)
    kw = dict(
        pot=KGPotential(K=1.0, F=0.5, D=0.5),
        Es=numpy.linspace(0.0, 0.6, 31) if interp else [0.1, 0.3],
        nta=64,
        setup_interp=interp,
        angle_tol=1e-15,
        **_LEGACY_MODES[mode],
    )
    aA = actionAngleVerticalInverse(**kw)
    with gb.use(backend, force=True):
        aAf = actionAngleVerticalInverse(**kw)
    js = list(aA._js[1:3]) + ([float(aA.J(0.27))] if interp else [])
    for j in js:
        ref = aA.xvFreqs(j, _ANGLES)
        got = aA.xvFreqs(_arr(backend, j), _arr(backend, _ANGLES))
        with gb.use(backend, force=True):
            gotf = aAf.xvFreqs(j, _ANGLES)
        for g, gf, r in zip(got, gotf, ref):
            assert _is_backend(backend, g) and _is_backend(backend, gf)
            numpy.testing.assert_allclose(as_numpy(g), r, rtol=0.0, atol=1e-13)
            numpy.testing.assert_allclose(as_numpy(gf), r, rtol=0.0, atol=1e-13)
        assert abs(float(as_numpy(aA.Freqs(_arr(backend, j)))) - aA.Freqs(j)) < 1e-14
    if interp:
        # the interpolated coefficient tables, NaN off the grid
        for meth in ("nSn", "dSndJ", "pt_coeffs", "pt_deriv_coeffs"):
            E = numpy.array([0.05, 0.27, 0.7])
            got, ref = getattr(aA, meth)(_arr(backend, E)), getattr(aA, meth)(E)
            assert _is_backend(backend, got)
            numpy.testing.assert_allclose(
                as_numpy(got), ref, rtol=0.0, atol=1e-14, equal_nan=True
            )
            assert numpy.all(numpy.isnan(as_numpy(got)[-1]))
        assert abs(float(as_numpy(aA.E(_arr(backend, js[-1])))) - aA.E(js[-1])) < 1e-14
    else:
        with pytest.raises(ValueError, match="Given action/energy not found"):
            aA(_arr(backend, 0.123), _arr(backend, _ANGLES))
        with pytest.raises(ValueError, match="Given action/energy not found"):
            aA.Freqs(_arr(backend, 0.123))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", ["no_mm", "poly_pt", "exact_pt"])
def test_legacy_derivatives_vs_finite_difference(backend, mode):
    # d(x, v)/dJ and d(x, v)/dtheta of the (interpolated) legacy evaluation
    # against a converged 5-point FD of the numpy path, through the turning points
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.potential import KGPotential

    # angle_tol: numpy's values to round-off (the default 1e-12 leaves ~3e-13
    # in x, which the FD would amplify to ~1e-9)
    aA = actionAngleVerticalInverse(
        pot=KGPotential(K=1.0, F=0.5, D=0.5),
        Es=numpy.linspace(0.0, 0.6, 31),
        nta=64,
        setup_interp=True,
        angle_tol=1e-15,
        **_LEGACY_MODES[mode],
    )
    j0, h, n = float(aA.J(0.27)), 3e-4, len(_ANGLES)

    def npxv(j, a):
        x, v, O = aA.xvFreqs(j, numpy.atleast_1d(a))
        return numpy.concatenate([x, v, [O]])

    dJ = _fd(lambda j: npxv(j, _ANGLES), j0, h)
    dA = numpy.array([_fd(lambda a: npxv(j0, a)[:2], a, h) for a in _ANGLES])
    dxdJ, dvdJ, dxda, dvda, _ = _jac_backend(backend, aA, j0, _ANGLES)
    numpy.testing.assert_allclose(dxdJ, dJ[:n], rtol=0.0, atol=1e-10)
    numpy.testing.assert_allclose(dvdJ, dJ[n : 2 * n], rtol=0.0, atol=1e-10)
    numpy.testing.assert_allclose(dxda, dA[:, 0], rtol=0.0, atol=1e-10)
    numpy.testing.assert_allclose(dvda, dA[:, 1], rtol=0.0, atol=1e-10)


# --- CUDA potential parameters with torch's default device left on the CPU ----
# Every table the native construction creates must follow the potential's
# device; --device cuda sets torch's DEFAULT device to cuda, which hides a
# device-less constructor, so keep the default on the CPU here.
@pytest.mark.skipif(
    torch is None or not torch.cuda.is_available(), reason="needs a CUDA GPU"
)
@pytest.mark.parametrize("momentum_matched", [True, False])
def test_cuda_potential_parameters_cpu_default_device(momentum_matched):
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.backend import use
    from galpy.potential import IsothermalDiskPotential

    Es = numpy.linspace(0.0, 2.0, 9)  # includes the bottom torus
    angles = numpy.linspace(0.0, 2.0 * numpy.pi, 17)
    ref = actionAngleVerticalInverse(
        pot=IsothermalDiskPotential(amp=1.0, sigma=0.5),
        Es=Es,
        setup_interp=True,
        momentum_matched=momentum_matched,
    )
    xr, vr, Or = ref.xvFreqs(0.3, angles)
    with torch.device("cpu"):
        cuda = torch.device("cuda")
        kw = dict(dtype=torch.float64, device=cuda)
        pot = IsothermalDiskPotential(
            amp=torch.tensor(1.0, **kw), sigma=torch.tensor(0.5, **kw)
        )
        with use("torch"):
            if momentum_matched:
                aA = actionAngleVerticalInverse(pot=pot, Es=Es, setup_interp=True)
            else:  # legacy: built on numpy, evaluated natively
                aA = actionAngleVerticalInverse(
                    pot=IsothermalDiskPotential(amp=1.0, sigma=0.5),
                    Es=Es,
                    setup_interp=True,
                    momentum_matched=False,
                )
        x, v, O = aA.xvFreqs(torch.tensor(0.3, **kw), torch.tensor(angles, **kw))
    assert x.device.type == "cuda" and v.device.type == "cuda"
    numpy.testing.assert_allclose(as_numpy(x), xr, rtol=0.0, atol=1e-10)
    numpy.testing.assert_allclose(as_numpy(v), vr, rtol=0.0, atol=1e-10)
    numpy.testing.assert_allclose(float(as_numpy(O)), Or, rtol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_second_order_tables(backend):
    # Each torus's one-node family to second order, set up on a backend (a
    # potential with jax/torch parameters): numpy's values (zero second
    # derivatives at J = 0), differentiable in the parameter
    from galpy.actionAngle import actionAngleVerticalInverse
    from galpy.potential import IsothermalDiskPotential

    Es = [0.0, 0.3, 1.0]

    def nodes(sigma):
        aA = actionAngleVerticalInverse(
            pot=IsothermalDiskPotential(amp=1.0, sigma=sigma), Es=Es, nta=128
        )
        return [aA._quadratic_node(ii) for ii in range(len(Es))]

    ref, got = nodes(0.5), nodes(_arr(backend, 0.5))
    for r, g in zip(ref, got):
        for k in r:
            assert _is_backend(backend, g[k]), k
            # (relative to each table's largest entry: its higher modes are
            # small)
            numpy.testing.assert_allclose(
                as_numpy(g[k]),
                r[k],
                rtol=0.0,
                atol=1e-9 * numpy.amax(numpy.fabs(r[k])) + 1e-14,
                err_msg=k,
            )

    def d2K(s):
        return nodes(s)[2]["d2K"]

    fd = _fd(lambda s: float(as_numpy(d2K(_arr(backend, s)))), 0.5, 1e-3)
    if backend == "jax":
        g = float(jax.grad(d2K)(jnp.asarray(0.5)))
    else:
        s = torch.tensor(0.5, requires_grad=True)
        g = float(torch.autograd.grad(d2K(s), s)[0])
    numpy.testing.assert_allclose(g, fd, rtol=1e-6)

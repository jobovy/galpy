# Test the functions in galpy/util/__init__.py
import numpy
import pytest


def test_save_pickles():
    import os
    import pickle
    import tempfile

    from galpy.util import save_pickles

    savethis = numpy.linspace(0.0, 100.0, 1001)
    savefile, tmp_savefilename = tempfile.mkstemp()
    try:
        os.close(savefile)  # Easier this way
        save_pickles(tmp_savefilename, savethis)
        savefile = open(tmp_savefilename, "rb")
        restorethis = pickle.load(savefile)
        savefile.close()
        assert numpy.all(numpy.fabs(restorethis - savethis) < 10.0**-10.0), (
            "save_pickles did not work as expected"
        )
    finally:
        os.remove(tmp_savefilename)
    # Also test the handling of KeyboardInterrupt
    try:
        save_pickles(tmp_savefilename, savethis, testKeyboardInterrupt=True)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError(
            "save_pickles with testKeyboardInterrupt=True did not raise KeyboardInterrupt"
        )
    savefile = open(tmp_savefilename, "rb")
    restorethis = pickle.load(savefile)
    savefile.close()
    assert numpy.all(numpy.fabs(restorethis - savethis) < 10.0**-10.0), (
        "save_pickles did not work as expected when KeyboardInterrupted"
    )
    if os.path.exists(tmp_savefilename):
        os.remove(tmp_savefilename)
    return None


class _RunsCode:
    # a crafted save file: unpickling it calls exec
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (exec, (f"open({self.marker!r}, 'w').close()",))


def test_load_pickle(tmp_path):
    import copyreg
    import io
    import pickle

    from galpy.util import load_pickle, save_pickles

    # Round trip: arrays at every protocol galpy writes (save_pickles uses the
    # highest, the plot caches the default), and the diskdf corrections' lists
    arrs = [numpy.linspace(0.0, 1.0, 11), numpy.ones((3, 4)).T, numpy.arange(5)]
    for protocol in range(3, pickle.HIGHEST_PROTOCOL + 1):
        with open(tmp_path / "f.sav", "wb") as savefile:
            for a in arrs:
                pickle.dump(a, savefile, protocol)
        with open(tmp_path / "f.sav", "rb") as savefile:
            for a in arrs:
                b = load_pickle(savefile)
                assert type(b) is numpy.ndarray and b.dtype == a.dtype
                assert numpy.array_equal(b, a), "load_pickle changed an array"
    save_pickles(str(tmp_path / "g.sav"), [[1.0, 2.0], [3.0]])
    with open(tmp_path / "g.sav", "rb") as savefile:
        assert load_pickle(savefile) == [[1.0, 2.0], [3.0]]
    # A crafted file does not run code
    marker = tmp_path / "ran"
    with open(tmp_path / "h.sav", "wb") as savefile:
        pickle.dump(_RunsCode(marker), savefile)
    with open(tmp_path / "h.sav", "rb") as savefile:
        with pytest.raises(pickle.UnpicklingError, match="builtins.exec"):
            load_pickle(savefile)
    assert not marker.exists(), "load_pickle ran code from a crafted file"
    # ... also when it reaches exec through an extension code whose callable
    # an earlier unpickle cached (code 240 is for private use)
    copyreg.add_extension("builtins", "exec", 240)
    try:
        crafted = pickle.dumps(_RunsCode(marker), 2)
        pickle.loads(pickle.dumps(exec, 2))
        with pytest.raises(pickle.UnpicklingError, match="extension codes"):
            load_pickle(io.BytesIO(crafted))
    finally:
        copyreg.remove_extension("builtins", "exec", 240)
    assert not marker.exists(), "load_pickle ran code from a crafted file"
    return None


def test_logsumexp():
    from galpy.util import logsumexp

    sumthis = numpy.array([[0.0, 1.0]])
    sum = numpy.log(numpy.exp(0.0) + numpy.exp(1.0))
    assert numpy.all(numpy.fabs(logsumexp(sumthis, axis=0) - sumthis) < 10.0**-10.0), (
        "galpy.util.logsumexp did not work as expected"
    )
    assert numpy.fabs(logsumexp(sumthis, axis=1) - sum) < 10.0**-10.0, (
        "galpy.util.logsumexp did not work as expected"
    )
    assert numpy.fabs(logsumexp(sumthis, axis=None) - sum) < 10.0**-10.0, (
        "galpy.util.logsumexp did not work as expected"
    )
    return None


def test_fast_cholesky_invert():
    from galpy.util import fast_cholesky_invert

    matrix = numpy.array([[2.0, 1.0], [1.0, 4.0]])
    invmatrix = fast_cholesky_invert(matrix)
    unit = numpy.dot(invmatrix, matrix)
    assert numpy.all(numpy.fabs(numpy.diag(unit) - 1.0) < 10.0**-8.0), (
        "fast_cholesky_invert did not work as expected"
    )
    assert numpy.fabs(unit[0, 1] - 0.0) < 10.0**-8.0, (
        "fast_cholesky_invert did not work as expected"
    )
    assert numpy.fabs(unit[1, 0] - 0.0) < 10.0**-8.0, (
        "fast_cholesky_invert did not work as expected"
    )
    # Check the other way around
    unit = numpy.dot(matrix, invmatrix)
    assert numpy.all(numpy.fabs(numpy.diag(unit) - 1.0) < 10.0**-8.0), (
        "fast_cholesky_invert did not work as expected"
    )
    assert numpy.fabs(unit[0, 1] - 0.0) < 10.0**-8.0, (
        "fast_cholesky_invert did not work as expected"
    )
    assert numpy.fabs(unit[1, 0] - 0.0) < 10.0**-8.0, (
        "fast_cholesky_invert did not work as expected"
    )
    # Also check determinant
    invmatrix, logdet = fast_cholesky_invert(matrix, logdet=True)
    assert numpy.fabs(logdet - numpy.log(7.0)) < 10.0**-8.0, (
        "fast_cholesky_invert's determinant did not work as expected"
    )
    return None


def test_quadpack():
    from galpy.util.quadpack import dblquad

    int = dblquad(lambda y, x: 4.0 * x * y, 0.0, 1.0, lambda z: 0.0, lambda z: 1.0)
    assert numpy.fabs(int[0] - 1.0) < int[1], (
        "galpy.util.quadpack.dblquad did not work as expected"
    )
    return None


def test_quadpack_quadrature_many():
    # Many integrals at once are the same integrals one by one
    from galpy.util import quadpack

    p, a, b = numpy.array([0.3, 2.0, 7.0]), 0.1, numpy.array([1.0, 2.5, 1.7])
    func = lambda x, p: numpy.exp(-p * x) * numpy.sin(p * x)
    many = quadpack.quadrature_many(lambda x, i: func(x, p[i]), a, b)
    one = [quadpack.quadrature(func, a, bb, args=(pp,))[0] for pp, bb in zip(p, b)]
    numpy.testing.assert_allclose(many, one, rtol=1e-13)
    with pytest.warns(quadpack.AccuracyWarning, match="exceeded for 2 integrals"):
        quadpack.quadrature_many(lambda x, i: func(x, p[i]), a, b, maxiter=4)


def test_quad_over_limits():
    from scipy.integrate import quad

    from galpy.util.quadpack import quad_over_limits

    f = lambda x: numpy.exp(-x) * x**2
    # Scalar in, scalar out, and exactly the plain quad call
    assert quad_over_limits(f, 0.0, 1.3) == quad(f, 0.0, 1.3)[0], (
        "quad_over_limits does not reproduce quad exactly for scalar limits"
    )
    assert numpy.ndim(quad_over_limits(f, 0.0, 1.3)) == 0, (
        "quad_over_limits does not return a scalar for scalar limits"
    )
    # Array upper limit: every element integrated to its own limit, which is
    # exactly what a bare quad(f, 0, b) silently fails to do (it uses b[0])
    b = numpy.array([0.3, 1.0, 2.5, 7.0])
    got = quad_over_limits(f, 0.0, b)
    ref = numpy.array([quad(f, 0.0, x)[0] for x in b])
    assert got.shape == b.shape, "quad_over_limits did not preserve shape"
    assert numpy.all(got == ref), (
        "quad_over_limits does not match element-by-element quad"
    )
    assert not numpy.all(got == got[0]), "quad_over_limits collapsed to a single limit"
    # Array lower limit, and both limits arrays (broadcast)
    a = numpy.array([0.1, 0.5, 1.0, 2.0])
    assert numpy.all(
        quad_over_limits(f, a, numpy.inf)
        == numpy.array([quad(f, x, numpy.inf)[0] for x in a])
    ), "quad_over_limits does not handle an array lower limit"
    assert numpy.all(
        quad_over_limits(f, a, b)
        == numpy.array([quad(f, x, y)[0] for x, y in zip(a, b)])
    ), "quad_over_limits does not handle two array limits"
    # 2D shape is preserved, with the limits deliberately not monotonic
    b2 = numpy.array([[0.3, 1.0, 2.5], [4.0, 0.2, 6.0]])
    got2 = quad_over_limits(f, 0.0, b2)
    assert got2.shape == b2.shape, "quad_over_limits did not preserve a 2D shape"
    assert numpy.all(
        got2 == numpy.array([[quad(f, 0.0, x)[0] for x in row] for row in b2])
    ), "quad_over_limits is wrong on a 2D grid of limits"
    # kwargs reach scipy
    assert (
        quad_over_limits(f, 0.0, 1.3, epsabs=1e-3) == quad(f, 0.0, 1.3, epsabs=1e-3)[0]
    ), "quad_over_limits does not pass kwargs through to quad"
    return None


def test_parallel_map_numcores_one_does_not_fork():
    # Regression: `numcores=1` used to fall through to the fork-based path and
    # spawn ONE CHILD PER TASK. A fork alone costs ~10 ms, so asking for a single
    # core was slower than not parallelizing at all -- and that is what
    # Orbit.lyapunov did for every one of its short renormalization segments,
    # costing ~100x. Assert the contract directly: with numcores=1 no
    # multiprocessing context is created at all.
    import multiprocessing

    from galpy.util import multi

    calls = []
    orig_get_context = multiprocessing.get_context

    def spy(*args, **kwargs):
        calls.append(args)
        return orig_get_context(*args, **kwargs)

    multiprocessing.get_context = spy
    try:
        out = multi.parallel_map(lambda x: x * x, numpy.arange(8), numcores=1)
    finally:
        multiprocessing.get_context = orig_get_context
    assert not calls, (
        "parallel_map(numcores=1) must not create a multiprocessing context"
    )
    assert numpy.array_equal(numpy.asarray(out), numpy.arange(8) ** 2), (
        "parallel_map(numcores=1) returned the wrong result"
    )


def _fake_pypi(monkeypatch, releases, version):
    # Point galpy's new-version check at a fake PyPI JSON response, with
    # galpy.__version__ set to version
    import http.client
    import io
    import json
    import urllib.request

    import galpy

    class _Connection:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", _Connection)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda url, timeout: io.BytesIO(json.dumps({"releases": releases}).encode()),
    )
    monkeypatch.setattr(galpy, "__version__", version)
    return galpy


_FAKE_RELEASES = {
    "1.11.2": [{"yanked": False}],
    "1.12.1": [{"yanked": False}, {"yanked": False}],
    "1.12.2": [{"yanked": True}],  # yanked
    "1.13.0": [],  # no files
    "2.0.0b1": [{"yanked": False}],
    "2.0.0b2": [{"yanked": False}],
}


def test_latest_pypi_version_skips_prereleases_and_yanked(monkeypatch):
    galpy = _fake_pypi(monkeypatch, _FAKE_RELEASES, "1.12.1")
    assert galpy.latest_pypi_version("galpy") == "1.12.1", (
        "latest_pypi_version should skip pre-releases, yanked releases and releases without files"
    )
    assert not galpy.check_pypi_version("galpy"), (
        "check_pypi_version should not report a newer version when running the latest release"
    )
    # A .devN version is not a pre-release for this purpose
    galpy = _fake_pypi(monkeypatch, _FAKE_RELEASES, "1.12.1.dev0")
    assert galpy.latest_pypi_version("galpy") == "1.12.1", (
        "latest_pypi_version should skip pre-releases when running a .devN version"
    )
    return None


def test_latest_pypi_version_running_prerelease(monkeypatch):
    galpy = _fake_pypi(monkeypatch, _FAKE_RELEASES, "2.0.0b1")
    assert galpy.latest_pypi_version("galpy") == "2.0.0b2", (
        "latest_pypi_version should include pre-releases when running a pre-release"
    )
    assert galpy.check_pypi_version("galpy"), (
        "check_pypi_version should report a newer pre-release when running a pre-release"
    )
    return None


def test_latest_pypi_version_bad_response(monkeypatch):
    # Anything unexpected from PyPI falls back to the installed version
    galpy = _fake_pypi(monkeypatch, {"not a version": [{"yanked": False}]}, "1.12.1")
    assert galpy.latest_pypi_version("galpy") == "1.12.1", (
        "latest_pypi_version should return the installed version when PyPI's response cannot be parsed"
    )
    return None

import atexit
import ctypes
import os
import shutil
import signal
import sys
import tempfile
import threading
import time

import numpy
import pytest

# torch.compile caches generated kernels on DISK, and that cache changes the
# verdict of every test that compiles: with it warm, code that fails a cold
# compile can pass, so consecutive runs disagree. Concurrent xdist workers also
# collide in the shared directory, which surfaces as an InductorError wrapping
# an ImportError on a half-written .so. Give every process -- and so every
# worker, which imports this file itself -- a private, empty cache, so what is
# measured is always the cold compile a user actually hits. Set here rather than
# per test module because it must land before torch is imported ANYWHERE, and it
# applies equally to the always-on jit shard and to `--backend torch --jit`.
# The dir is tagged with the owning PID: os._exit (_backend_force_exit), a crash
# or a SIGKILL skips atexit, so each session also sweeps the dirs of dead PIDs.
_INDUCTOR_PREFIX = "torchinductor_galpy_"


def _sweep_dead_inductor_caches(tmpdir=None):
    """Remove this user's ``torchinductor_galpy_<pid>_*`` dirs whose PID is dead."""
    if os.name != "posix":
        return  # os.kill(pid, 0) TERMINATES the process on Windows
    tmpdir = tempfile.gettempdir() if tmpdir is None else tmpdir
    try:
        names = os.listdir(tmpdir)
    except OSError:
        return
    for name in names:
        if not name.startswith(_INDUCTOR_PREFIX):
            continue
        pid = name[len(_INDUCTOR_PREFIX) :].split("_", 1)[0]
        if not pid.isdigit():
            continue  # untagged dirs: owner unknown, leave alone
        path = os.path.join(tmpdir, name)
        try:
            if os.stat(path).st_uid != os.getuid():
                continue
            os.kill(int(pid), 0)
        except ProcessLookupError:
            shutil.rmtree(path, ignore_errors=True)
        except OSError:
            continue  # alive (EPERM) or vanished


def _remove_inductor_cache():
    shutil.rmtree(_inductor_cache, ignore_errors=True)


_sweep_dead_inductor_caches()
_inductor_cache = tempfile.mkdtemp(prefix=f"{_INDUCTOR_PREFIX}{os.getpid()}_")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = _inductor_cache
atexit.register(_remove_inductor_cache)

# galpy.backend.jit("torch") verifies that galpy code TRACES and produces the
# right value under torch.compile; the inductor kernel it generates is torch's
# concern, not galpy's, and its per-graph codegen dominates the jit tests (one
# second-derivative test alone is ~10min of it on CI). Default the tests to the
# eager backend -- dynamo still traces, the value is still checked, codegen is
# skipped. setdefault so GALPY_JIT_TORCH_BACKEND=inductor still exercises the
# real path when wanted; test_hyp2f1_survives_inductor_fusion pins inductor
# directly (raw torch.compile) regardless.
os.environ.setdefault("GALPY_JIT_TORCH_BACKEND", "eager")


def torch_compiles():
    """Whether torch.compile actually WORKS on this interpreter.

    dynamo trails the Python release and refuses to run on one it does not
    support yet, so `import torch` succeeding does not imply that compiling
    works, and CI runs the backend shards on 3.11 through 3.14. Probing is only
    reliable this way. Deliberately a function, not a module-level constant, so
    importing this conftest never drags torch into a numpy-only session.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover - torch not installed
        return False
    try:
        torch.compile(lambda x: x + 1.0, fullgraph=True)(torch.tensor(1.0))
        return True
    except Exception:  # pragma: no cover - interpreter-dependent
        return False


def _to_numpy(x):
    """Coerce a (possibly jax/torch) accessor result to numpy for backend-
    agnostic value assertions in the orbit tests (imported as ``from conftest
    import _to_numpy`` by test_orbit.py/test_orbits.py). Thin lazy wrapper over
    the canonical ``galpy.backend.as_numpy``: the import is deferred to call time
    so that merely loading conftest does NOT import galpy at session start --
    an early galpy import here locks in the default astropy-units config before
    tests that toggle it (e.g. test_quantity) can, making Orbit accessors return
    plain numpy instead of Quantities. numpy input passes through unchanged."""
    from galpy.backend import as_numpy

    return as_numpy(x)


# ---------------------------------------------------------------------------
# Backend xfail-ledger
# ---------------------------------------------------------------------------
# When the existing test suite is run under a non-numpy array backend
# (--backend=jax / --backend=torch), many tests currently fail because the
# backend ports are still in progress. To keep the all-backend CI job GREEN
# while that work proceeds, a checked-in ledger (tests/backend_xfail.txt) lists
# the nodeids that are known to fail per backend, and the
# pytest_collection_modifyitems hook below marks each of them
# xfail(strict=False). strict=False means a ledgered test is GREEN whether it
# fails OR (flakily) passes, so the few slow-jax tests that flip
# pass<->300s-timeout across runs do not red the run; only a genuinely
# un-ledgered failure does (which still catches regressions). The ledger is
# kept current (shrinking as ports land) by the scheduled regen run, which
# rewrites it from real no-xfail outcomes. numpy runs ignore the ledger
# entirely (byte-identical behaviour).
#
# Ledger file format (tests/backend_xfail.txt):
#   # comments start with '#'
#   <backend> <nodeid>
# e.g.
#   jax tests/test_potential.py::test_normalize_potential
#   torch tests/test_orbit.py::test_energy_jacobi_conservation[PlummerPotential-...]
#
# Nodeid matching convention (robust to parametrization): a ledger entry
# matches a collected item if the ledger nodeid equals EITHER
#   (a) the item's full parametrized nodeid
#       ("tests/test_x.py::test_y[ParamId]"), OR
#   (b) the item's base nodeid with the "[...]" parametrization id stripped
#       ("tests/test_x.py::test_y").
# So a single base-nodeid ledger line xfails every parametrization of that
# test, while a fully-qualified line xfails just that one case. This keeps the
# seed ledger compact (one line per failing test function) while allowing
# surgical per-parametrization entries when only some cases fail.
#
# Regenerate mode (GALPY_BACKEND_XFAIL_REGEN=1): the hook does NOT xfail
# anything; instead everything runs, and the session-finish hook writes the set
# of failing nodeids to /var/tmp/pillar1/backend_xfail_new.txt for committing.
# This lets CI (or a local run) re-seed/complete the ledger from a real run
# without needing the ledger to be correct up front.

_LEDGER_FILENAME = "backend_xfail.txt"
# Tests that are *unrunnable* under a backend -- not wrong, just pathologically
# slow until the relevant backend port is vectorized (e.g. the jax spherical-DF
# sampling/nested-quadrature tests, each ~minutes under jax because the DF is
# sampled / integrated by scipy at scalar points and every scalar evaluation
# dispatches an XLA graph; the Track F spherical-DF migration replaces that with
# vectorized backend sampling + GL quadrature and makes them fast -- distinct
# from Track A #39, which vectorizes the SCF/assoc_legendre *potential* path).
# These are SKIPPED (not run) under the listed backend rather than
# xfail-ledgered: running them only to hit the per-test timeout each CI run
# wastes minutes and risks stacking up against the session cap, and they would
# pollute the xfail burndown with tests that actually pass (just slowly). Skip is
# the efficient form of the same deferral -- numpy still exercises them fully --
# and the skip-count is its own burndown that drops to zero as the ports land.
# Same file format as the xfail-ledger: "<backend> <nodeid>".
_SLOW_SKIP_FILENAME = "backend_slow_skip.txt"
_REGEN_ENV = "GALPY_BACKEND_XFAIL_REGEN"
# Default regen output; overridable via GALPY_BACKEND_XFAIL_OUT so parallel
# per-backend regen runs can write to distinct files without racing.
_REGEN_OUTFILE_DEFAULT = "/var/tmp/pillar1/backend_xfail_new.txt"


def _regen_outfile():
    return os.environ.get("GALPY_BACKEND_XFAIL_OUT", _REGEN_OUTFILE_DEFAULT)


def _ledger_path():
    return os.path.join(os.path.dirname(__file__), _LEDGER_FILENAME)


def _slow_skip_path():
    return os.path.join(os.path.dirname(__file__), _SLOW_SKIP_FILENAME)


def _strip_param(nodeid):
    # "tests/test_x.py::test_y[Param]" -> "tests/test_x.py::test_y"
    return nodeid.split("[", 1)[0]


def _load_backend_nodeids(path, backend_name, inherit_eager=True):
    """Parse a "<backend> <nodeid>" file, returning the nodeids for one backend.

    Shared by the xfail-ledger and the slow-skip list (same format). Lines may
    carry trailing "# ..." comments; blank/comment-only lines are ignored.

    With `inherit_eager`, a traced backend ("<backend>-jit") also picks up the
    eager "<backend>" entries, so "<backend>-jit" means "applies ONLY when
    traced" and the eager list stays the single place a shared entry is written
    and later pruned.

    That is right for FAILURES and wrong for SLOWNESS, so it is a property of
    the list being read, not of the backend name:

    * xfail-ledger (inherit): tracing cannot repair an eager failure -- not a
      numerical gap, a `_reject_backend` guard, or an out-of-scope family.
    * slow-skip (do NOT inherit): tracing changes the runtime in BOTH
      directions. The dominant eager cost in this suite is per-call dispatch,
      which is exactly what tracing removes -- the streamdf and streamTrack
      entries below name "per-trackpoint XLA dispatch" as their reason and say
      to un-skip once jit-vectorized. Inheriting made them unmeasurable under
      --jit: skipped for a cost the traced run may not pay.
    """
    names = {backend_name}
    if inherit_eager and backend_name.endswith("-jit"):
        names.add(backend_name[: -len("-jit")])
    entries = set()
    if not os.path.exists(path):
        return entries
    with open(path) as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            be, nodeid = parts[0].strip(), parts[1].strip()
            if be in names:
                entries.add(nodeid)
    return entries


def _load_ledger(backend_name):
    """Return the set of ledger nodeids for the given backend, or empty set."""
    return _load_backend_nodeids(_ledger_path(), backend_name)


def _regen_entries(backend_name, failed):
    """Sorted nodeids to write for a regen run of `backend_name`.

    Regen xfails nothing, so a traced run reports the eager failures too. Those
    are already inherited from the eager list, so writing them again duplicates
    every entry and leaves two places to prune. Emit only what fails ONLY when
    traced -- which is what "-jit" means.
    """
    failed = set(failed)
    if backend_name.endswith("-jit"):
        eager = _load_backend_nodeids(_ledger_path(), backend_name[: -len("-jit")])
        # A base entry ("::test_y") covers every parametrization of that test,
        # the same way the xfail hook matches it.
        failed = {n for n in failed if n not in eager and _strip_param(n) not in eager}
    return sorted(failed)


def _load_slow_skip(backend_name):
    """Return the set of slow-skip nodeids for the given backend, or empty set.

    No eager inheritance: a traced run defers only what is measured slow WHEN
    TRACED. See _load_backend_nodeids.
    """
    return _load_backend_nodeids(_slow_skip_path(), backend_name, inherit_eager=False)


# Tests skipped under a backend for a PERMANENT reason -- one no amount of porting
# work will change. Two kinds qualify (see the file's header): (a) the test belongs
# to a family that is out of scope for the backend goal and stays _reject_backend-
# guarded (actionAngleTorus via streamdf's useTM), so it fails by design; (b)
# one potential of a per-potential walk whose eager-jax cost no port removes.
# Distinct from backend_slow_skip.txt
# (slow-but-meaningful, a burndown that shrinks as ports vectorize): these are a
# PERMANENT exclusion, not pending work, so they are NOT part of any burndown.
# numpy still exercises them. Same "<backend> <nodeid>" format.
_BACKEND_SKIP_FILENAME = "backend_skip.txt"


def _backend_skip_path():
    return os.path.join(os.path.dirname(__file__), _BACKEND_SKIP_FILENAME)


def _load_backend_skip(backend_name):
    """Return the set of backend-exempt nodeids for the given backend (or empty)."""
    return _load_backend_nodeids(_backend_skip_path(), backend_name)


def _backend_integrators(integrators):
    """Prune an integrator list to the C integrators under a non-numpy backend.

    The pure-Python integrators (odeint/dop853/leapfrog/rk4/rk6) step in Python,
    so each force eval pays eager per-step jax/torch dispatch (~1 ms) -- ~95% of
    the runtime for ~0 unique backend coverage (their numerics are backend
    -agnostic and the numpy run exercises all of them; the jax/torch-relevant
    force path is shared with the C integrators). numpy runs the list unchanged.

    Lives here, not in a test module, because both test_orbit.py and
    test_orbits.py need it.
    """
    from galpy.backend import backend

    if backend() == "numpy":
        return integrators
    return [i for i in integrators if i.endswith("_c")]


def _inbackend_method(numpy_method="dop853"):
    """The in-backend ODE solver under jax, else `numpy_method`.

    For a test arm whose point is the PYTHON-level force implementation: under a
    backend the pure-Python integrator also steps in Python and pays eager
    per-step dispatch on every force evaluation, which is what makes these tests
    time out. `diffrax` evaluates the same Python/backend force but runs the ODE
    inside jax, so the arm keeps its meaning and drops the per-step cost. It is
    also the path a jax user actually integrates with, and its friction numerics
    are checked directly in tests/test_backend_dynamfric.py.

    torch is deliberately NOT switched. Its eager dispatch is cheap -- 3.2 s for
    the same 1001-step friction orbit that costs jax ~240 s -- and `torchdiffeq`
    measured SLOWER on the unchunked FDM tests (ledgered torch runtime 619 s; the
    torchdiffeq run had not finished after 58 minutes). So torch keeps the Python
    integrator and skips a backend-IC conversion it does not need.
    """
    from galpy.backend import backend

    return "diffrax" if backend() == "jax" else numpy_method


def _ic_on_backend(o):
    """An Orbit's initial condition(s) as a native backend array.

    `diffrax`/`torchdiffeq` refuse a numpy initial condition ("requires a
    jax/torch initial condition"), because that is what selects the in-backend
    path in the first place. Taken from `o.vxvv` so it carries the orbit's own
    phase-space dimension (a planar orbit stays 4-D); a single orbit gives shape
    (phasedim,) and a multi-orbit Orbit (N, phasedim), which integrates as ONE
    batched solve.
    """
    import importlib

    from galpy.backend import backend

    xp = importlib.import_module("jax.numpy" if backend() == "jax" else "torch")
    ic = numpy.asarray(_to_numpy(o.vxvv), dtype=float)
    if o.shape == ():
        ic = ic[0]
    return xp.asarray(ic, dtype=float)


def _xla_gpu_deterministic():
    """--device cuda: XLA:GPU autotunes kernels by timing, per process, so the
    adjoint's recompute of an adaptive diffrax solve can round differently from
    the forward solve; the gradient then moves (5.6e-4 relative, H100
    evolveddiskdf meanvT). Set before jax initializes its backend; any backend
    (a --backend torch run puts the jax tests on the GPU too)."""
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_gpu_deterministic_ops" not in flags:
        os.environ["XLA_FLAGS"] = f"{flags} --xla_gpu_deterministic_ops=true".strip()


def _test_code_converts_cuda_tensors(torch):
    """--device cuda: a test's own numpy (or scipy) call converts a CUDA tensor
    as it does a CPU one, and its result comes back on the tensor's device, so
    numpy-path tests run on a GPU as on a CPU. A conversion from inside galpy
    still raises: finding those is what this run is for."""
    tests_dir = os.path.dirname(os.path.abspath(__file__)) + os.sep
    machinery = tuple(f"{os.sep}{m}{os.sep}" for m in ("numpy", "scipy", "torch"))

    def from_tests():
        frame = sys._getframe(2)
        while frame is not None and (
            frame.f_code.co_filename == __file__
            or any(m in frame.f_code.co_filename for m in machinery)
        ):
            frame = frame.f_back
        return frame is not None and frame.f_code.co_filename.startswith(tests_dir)

    to_array, wrap = torch.Tensor.__array__, torch.Tensor.__array_wrap__

    def __array__(self, *args, **kwargs):
        if from_tests():
            self = self.detach().cpu()
        return to_array(self, *args, **kwargs)

    def __array_wrap__(self, array, *args, **kwargs):
        out = wrap(self, array, *args, **kwargs)
        return out.to(self.device) if from_tests() else out

    torch.Tensor.__array__ = __array__
    torch.Tensor.__array_wrap__ = __array_wrap__


def _configure_cuda(backend_name):
    """--device cuda: fail loudly if there is no GPU, then make it the default."""
    _xla_gpu_deterministic()
    if backend_name == "torch":
        import torch

        if not torch.cuda.is_available():
            raise pytest.UsageError("--device cuda: torch sees no CUDA device")
        torch.set_default_device("cuda")
        _test_code_converts_cuda_tensors(torch)
        # dynamo mis-traces numpy under set_default_device's TorchFunctionMode
        # ("'ndarray' object has no attribute 'gt'"; torch 2.12-2.14), and galpy
        # keeps numpy constants in compiled regions: run numpy eagerly instead
        torch._dynamo.config.trace_numpy = False
    elif backend_name == "jax":
        import jax

        if jax.default_backend() != "gpu":
            raise pytest.UsageError(
                "--device cuda: jax's default backend is not the GPU "
                "(unset JAX_PLATFORMS=cpu / CUDA_VISIBLE_DEVICES)"
            )


def _run_backend(config):
    """Name the burndown lists are keyed by: "jax", or "jax-jit" when traced."""
    name = config.getoption("--backend")
    if name != "numpy" and config.getoption("--jit"):
        return f"{name}-jit"
    return name


def pytest_report_header(config):
    """The runner's CPU, once per job: some inductor-compiled kernels hit a GCC
    internal compiler error only on AVX-512 runners (worked around in
    test_backend_compile_workflows), and a passing job's log otherwise does not
    say which kind of runner it was."""
    import importlib.util
    import platform

    model, flags = platform.processor() or "?", set()
    try:  # Linux runners
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name") and model in ("?", "x86_64"):
                    model = line.split(":", 1)[1].strip()
                elif line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    break
    except OSError:
        pass
    simd = sorted(f for f in flags if f in ("avx2", "avx512f", "amx_tile"))
    line = f"cpu: {model} | simd: {' '.join(simd) or '?'}"
    if importlib.util.find_spec("torch") is not None:
        try:
            from torch._inductor.cpu_vec_isa import pick_vec_isa

            line += f" | inductor vec isa: {pick_vec_isa()}"
        except Exception:  # noqa: BLE001 -- diagnostic only
            pass
    return line


def pytest_addoption(parser):
    # Force a single array backend for the whole run (numpy|jax|torch). With
    # numpy (default) this is a no-op, so the existing suite is unchanged.
    parser.addoption(
        "--backend",
        action="store",
        default="numpy",
        help="Array backend to force for the test run: numpy|jax|torch",
    )
    # Place backend arrays on a device: "cuda" makes torch's default device the
    # GPU (every asarray without an explicit device lands there) and leaves jax
    # on its default platform (the GPU when JAX_PLATFORMS does not force cpu).
    # Validates the device-anchoring / host-transfer paths; "cpu" is a no-op.
    parser.addoption(
        "--device",
        action="store",
        default="cpu",
        help="Device for backend arrays: cpu|cuda",
    )
    # Run the WHOLE suite traced: every galpy entry point is wrapped in jax.jit
    # or torch.compile at the @backend_input boundary. The burndown lists are
    # keyed "<backend>-jit", so eager and traced gaps are tracked separately.
    parser.addoption(
        "--jit",
        action="store_true",
        default=False,
        help="Trace every galpy entry point with the --backend framework "
        "(jax.jit / torch.compile)",
    )


# --- traced-share accounting for --jit --------------------------------------
# A --jit run can pass while every galpy entry point falls back to eager:
# traced_call returns NOT_TRACED when the mode is off, a trace is already
# active, or the caller's namespace is not the trace mode's. Nothing about that
# shows up in pass counts -- the suite would be green, the shards would run the
# same tests, and the traced half of the matrix would be validating nothing.
# Measured on tests/test_sphericaldf.py --backend jax --jit: 49868 boundary
# calls, 49393 traced, 475 NOT_TRACED = 99.0% traced. The floor below is set far
# under that: it is there to catch a collapse to ~0, not to police the exact
# share, which legitimately varies by shard (a file that never leaves numpy can
# sit low without anything being wrong).
_JIT_MIN_TRACED_SHARE = 0.25
_JITCOV = {"traced": 0, "not_traced": 0}


def _install_jit_counter():
    import galpy.backend._jit as _J

    orig = _J.traced_call

    try:
        from torch.compiler import is_compiling
    except ImportError:  # pragma: no cover (torch-less shards never compile)

        def is_compiling():
            return False

    def counting(method, args, kwargs, slots, nargs, xp=None):
        out = orig(method, args, kwargs, slots, nargs, xp=xp)
        # Not while dynamo traces an enclosing compiled call: the increment would
        # make dynamo guard on the counter's value, so every call recompiles
        # (and falls back to eager at the cache limit); a call nested inside a
        # compiled region is part of that traced call anyway.
        if not is_compiling():
            _JITCOV["not_traced" if out is _J.NOT_TRACED else "traced"] += 1
        return out

    _J.traced_call = counting
    for mod in list(sys.modules.values()):
        if getattr(mod, "traced_call", None) is orig:
            mod.traced_call = counting


def pytest_configure(config):
    if config.getoption("--device") == "cuda":
        _configure_cuda(config.getoption("--backend"))
    config.addinivalue_line(
        "markers",
        "backend_managed: test manages its own array backend; exempt from --backend",
    )


def pytest_collection_finish(session):
    # Install the counter HERE, not in pytest_configure. _install_jit_counter
    # imports galpy, and pytest_configure runs BEFORE any test module is
    # imported -- so importing galpy there locks in the DEFAULT
    # astropy-units=False before tests/test_quantity.py's module-level
    # config.__config__.set(...) can turn it on. conversion.py binds
    # `_APY_UNITS` as an import-time copy, so the late config change never
    # reaches it and every physical_conversion silently returns a bare array
    # instead of a Quantity: 104 jax-jit test_quantity failures, scattered, with
    # correct VALUES and no units. Collection is when test modules are imported,
    # so by collection_finish the config is set and no test has run yet (and
    # more modules are loaded, making the traced_call re-patch loop MORE
    # complete than it was at configure time).
    config = session.config
    if config.getoption("--jit") and config.getoption("--backend") != "numpy":
        _install_jit_counter()


def _record_jitcov_property(config, traced, not_traced, share):
    """Write the traced share into the junit xml as a testsuite property."""
    xml = getattr(config, "_store", None) and config.pluginmanager.get_plugin(
        "junitxml"
    )
    xml = getattr(config, "_xml", None) or xml
    if xml is None:  # no --junitxml on this run (local use): terminal line only
        return
    try:
        xml.add_global_property("jitcov_traced", str(traced))
        xml.add_global_property("jitcov_not_traced", str(not_traced))
        xml.add_global_property("jitcov_traced_share", f"{share:.6f}")
    except Exception:  # pragma: no cover - junit plugin shape changed
        pass


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Report the SIMBAD requests that were not recorded, and report, and
    floor, the share of entry-point calls that actually traced."""
    import simbad_replay

    if simbad_replay.missed:
        terminalreporter.write_line(
            f"SIMBAD: {len(simbad_replay.missed)} requests were not recorded and "
            "went to SIMBAD; record them with GALPY_TEST_SIMBAD=record"
        )
    if not config.getoption("--jit") or config.getoption("--backend") == "numpy":
        return
    t, n = _JITCOV["traced"], _JITCOV["not_traced"]
    tot = t + n
    if not tot:  # a shard that never reached a galpy entry point: nothing to say
        terminalreporter.write_line("JITCOV: no galpy entry-point calls recorded")
        return
    share = t / tot
    terminalreporter.write_line(
        f"JITCOV: boundary calls={tot} traced={t} NOT_TRACED={n} "
        f"traced_share={share:.1%}"
    )
    # The job log is not where anyone looks: 88 shards, and the burndown people
    # read is the sticky PR comment rendered by backend_status_report.py from
    # the junit artifacts. Put the share IN the junit so it reaches that table.
    _record_jitcov_property(config, t, n, share)
    if share < _JIT_MIN_TRACED_SHARE:
        terminalreporter.write_line(
            f"JITCOV: FAILED -- traced share {share:.1%} is below the "
            f"{_JIT_MIN_TRACED_SHARE:.0%} floor, so --jit ran essentially eager "
            f"and this shard proves nothing about traced mode"
        )
        terminalreporter._session.exitstatus = 1


def _matches(nodeid, entries):
    """A backend entry matches a collected item.

    Three granularities (most to least specific):
      * full parametrized nodeid  "tests/test_x.py::test_y[Param]"
      * param-stripped nodeid      "tests/test_x.py::test_y" (all params)
      * file path (no "::")        "tests/test_x.py" (every test in the file)
    The file-level form is used by the slow-skip list to defer a whole test
    file under a backend (e.g. the jax orbit-integration shard, pending Track D).
    """
    return (
        nodeid in entries
        or _strip_param(nodeid) in entries
        or nodeid.split("::", 1)[0] in entries
    )


def pytest_collection_modifyitems(config, items):
    """Apply the backend slow-skip list and xfail-ledger.

    Only active when --backend is jax or torch (numpy is untouched).

    Slow-skip list (tests/backend_slow_skip.txt): tests UNRUNNABLE under the
    active backend (pathologically slow until the relevant port is vectorized)
    are marked ``skip`` so they never run -- applied in BOTH normal and
    regenerate mode, since we never want to spend the per-test timeout on them.

    xfail-ledger (tests/backend_xfail.txt): the remaining known-failing nodeids
    are marked xfail(strict=False) -- a ledgered test is green whether it fails
    OR (flakily) passes, so the slow-jax tests that flip pass<->timeout across
    runs no longer red the run; only a genuinely-new un-ledgered failure reds it
    (still catches regressions). The ledger is kept current by the scheduled
    regen run. NOT applied in regenerate mode (GALPY_BACKEND_XFAIL_REGEN=1), so
    everything not slow-skipped runs and its real outcome is recorded in
    pytest_sessionfinish.
    """
    backend_name = _run_backend(config)
    if backend_name == "numpy":
        return
    # Slow-skip applies in all modes (incl. regen) so the unrunnable tests never
    # consume their timeout; skip wins over the xfail-ledger for the same nodeid.
    slow_skip = _load_slow_skip(backend_name)
    skipped_ids = set()
    if slow_skip:
        skip_marker = pytest.mark.skip(
            reason=f"backend-slow-skip: unrunnable under {backend_name} until the "
            "backend port is vectorized; see tests/backend_slow_skip.txt"
        )
        for item in items:
            if _matches(item.nodeid, slow_skip):
                item.add_marker(skip_marker)
                skipped_ids.add(item.nodeid)
    # Backend-exempt tests (no backend-relevant code + flaky external dependency):
    # skip in all modes, with a reason distinct from slow-skip so the burndown
    # tooling never counts them as deferred-pending-vectorization work.
    backend_skip = _load_backend_skip(backend_name)
    if backend_skip:
        exempt_marker = pytest.mark.skip(
            reason=f"backend-skip: permanently excluded under {backend_name} "
            "(external-service/network/flaky, an out-of-scope family, or a "
            "single potential whose eager cost no port removes); "
            "see tests/backend_skip.txt"
        )
        for item in items:
            if item.nodeid not in skipped_ids and _matches(item.nodeid, backend_skip):
                item.add_marker(exempt_marker)
                skipped_ids.add(item.nodeid)
    if os.environ.get(_REGEN_ENV) == "1":
        # regenerate: let everything (not slow-skipped) run; pytest_sessionfinish
        # records failures.
        return
    ledger = _load_ledger(backend_name)
    if not ledger:
        return
    marker = pytest.mark.xfail(strict=False, reason="backend-xfail-ledger")
    for item in items:
        if item.nodeid in skipped_ids:
            continue
        if _matches(item.nodeid, ledger):
            item.add_marker(marker)


# Module-level store bridging logreport -> sessionfinish (the report object
# carries no config, so failing nodeids are accumulated here during the run).
_REGEN_STORE = {"failed": set()}


def pytest_runtest_logreport(report):
    """Record failing nodeids during a regenerate run."""
    if os.environ.get(_REGEN_ENV) != "1":
        return
    # A test counts as "failing" (-> ledger entry) if it errors in setup or
    # fails in the call phase; ignore teardown-only failures.
    if report.failed and report.when in ("setup", "call"):
        _REGEN_STORE["failed"].add(report.nodeid)


def _backend_force_exit(status):
    """Force a clean process exit under a forced jax/torch backend.

    First SIGKILL any leftover child processes: a multiprocessing worker/Manager
    forked (galpy ``util.multi``) while torch's native threads were live can wedge
    at its own shutdown and, surviving os._exit, keep the CI step's process group
    alive. Then os._exit, bypassing the native-thread/atexit join that otherwise
    hangs interpreter shutdown."""
    try:
        mypid = os.getpid()
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open("/proc/%s/stat" % name, "rb") as fh:
                    data = fh.read()
                # fields after "(comm)": ppid is the 2nd (comm may contain spaces).
                ppid = int(data[data.rindex(b")") + 2 :].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            if ppid == mypid:
                try:
                    os.kill(int(name), signal.SIGKILL)
                except OSError:
                    pass
    except OSError:
        pass
    _remove_inductor_cache()  # os._exit skips atexit
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except (OSError, ValueError):
        pass
    os._exit(int(status))


@pytest.hookimpl(hookwrapper=True)
def pytest_sessionfinish(session, exitstatus):
    """In regenerate mode, dump the failing nodeids for re-seeding the ledger; then
    (under a forced jax/torch backend only) force-exit AFTER the junit XML and the
    terminal summary have been written."""
    # --- regen dump (before the wrapped hooks; unchanged behavior) ---
    if os.environ.get(_REGEN_ENV) == "1":
        backend_name = _run_backend(session.config)
        if backend_name != "numpy":
            failed = _regen_entries(backend_name, _REGEN_STORE["failed"])
            outfile = _regen_outfile()
            try:
                os.makedirs(os.path.dirname(outfile), exist_ok=True)
            except OSError:
                pass
            # Append per-backend block so one multi-backend driver accumulates both.
            mode = "a" if os.path.exists(outfile) else "w"
            with open(outfile, mode) as fh:
                fh.write(f"# regenerated failures for backend={backend_name}\n")
                for nodeid in failed:
                    fh.write(f"{backend_name} {nodeid}\n")
    # A forced-backend (torch) run that exercises an unmigrated per-orbit integrate
    # loop -- streamdf's IsochroneApprox track assembly, millions of calls -- leaves
    # a native thread/resource that pytest cannot join, so the process HANGS at
    # interpreter shutdown even though all tests, the junit XML, and the summary are
    # already done (the burndown/re-fail steps read the junit, so nothing is lost).
    # Force-exit after everything is written; gated to jax/torch so the numpy suite
    # -- including the coverage job, which never passes --backend -- is untouched.
    forced = session.config.getoption("--backend") in ("jax", "torch")
    # ... but never from an xdist WORKER: os._exit there kills the worker before
    # it reports back, and the controller records "node down: Not properly
    # terminated" and writes no junit -- losing the whole run's results at 99%.
    # The hang this guards against is a single-process shutdown problem; under
    # xdist the controller reaps the workers.
    if os.environ.get("PYTEST_XDIST_WORKER"):
        forced = False
    if forced:
        # Backstop: arm a daemon timer BEFORE the yield so we still force-exit even
        # if an inner sessionfinish hook (junit/terminal/plugin teardown) itself
        # hangs so the post-yield exit below is never reached. The grace easily
        # covers the sub-second junit + summary writes.
        threading.Thread(
            target=lambda: (time.sleep(60), _backend_force_exit(exitstatus)),
            daemon=True,
        ).start()
    # --- let junitxml write, THEN hand off to pytest_unconfigure ---
    yield
    if forced:
        # NOT here: pytest's short summary ("N passed, M failed") is emitted by
        # TerminalReporter AFTER this hook unwinds, so force-exiting at this
        # point silently truncates every forced-backend log to a row of dots --
        # junit is intact, but a human reading CI sees no counts. Defer to
        # pytest_unconfigure, which runs last; the 60 s daemon armed above still
        # covers a hang in the summary itself.
        session.config._galpy_force_exit_status = exitstatus


# resident memory (GB) above which a jax process drops its compiled code
_JAX_CACHE_LIMIT = 3.0


@pytest.fixture(autouse=True)
def _limit_jax_caches():
    """Eager jax compiles every loop again and keeps the compiled code (up to 4096
    entries): several GB over the tests of a file that are too much for a CI runner"""
    yield
    jax = sys.modules.get("jax")
    if jax is None or not os.path.exists("/proc/self/statm"):
        return
    with open("/proc/self/statm") as fh:
        resident = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2.0**30
    if resident > _JAX_CACHE_LIMIT:
        jax.clear_caches()
        # (glibc keeps the freed memory otherwise)
        getattr(ctypes.CDLL(None), "malloc_trim", lambda pad: None)(0)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    """Force-exit the forced-backend run once the terminal summary is out."""
    status = getattr(config, "_galpy_force_exit_status", None)
    if status is not None:
        _backend_force_exit(status)


@pytest.fixture(autouse=True)
def _galpy_force_backend(request):
    backend_name = request.config.getoption("--backend")
    if backend_name == "numpy" or request.node.get_closest_marker("backend_managed"):
        yield
        return
    from galpy import backend  # lazy: keep galpy import out of collection

    if backend_name == "jax":  # galpy's tolerances assume float64
        import jax

        jax.config.update("jax_enable_x64", True)
    elif backend_name == "torch":  # galpy's tolerances assume float64
        import torch

        torch.set_default_dtype(torch.float64)
    if request.config.getoption("--jit"):
        with backend.use(backend_name, force=True), backend.jit(backend_name):
            yield
        return
    with backend.use(backend_name, force=True):
        yield


@pytest.fixture
def torch_default_float32():
    """torch at its USER default dtype (float32) for one test: the harness forces
    float64, which hides float32-meets-float64 defects from every other test."""
    torch = pytest.importorskip("torch")
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _liouville3d_tdep_amp(t):
    # Smooth, strictly-positive time-dependent amplitude used by the
    # TimeDependentAmplitudeWrapperPotential registry entry (module-level so it
    # is shared identically by the C and pure-Python integration paths).
    import numpy

    return 1.0 + 0.3 * numpy.sin(t)


def _moving_object_orbit_3d():
    # an object's orbit over the 3D variational tests' times
    import numpy

    from galpy.orbit import Orbit
    from galpy.potential import LogarithmicHaloPotential

    o = Orbit([1.2, 0.1, 0.9, 0.1, 0.05, 0.4])
    o.integrate(
        numpy.linspace(-1.0, 6.0, 141), LogarithmicHaloPotential(normalize=True)
    )
    return o


def pytest_generate_tests(metafunc):
    # galpy imports must be hear to not interfere with different config settings
    # in different files
    # Maybe I should define a cmdline option to set the config instead...
    import numpy

    from galpy import potential

    if metafunc.function.__name__ in (
        "test_liouville_3d",
        "test_liouville_3d_2d_bridge",
        "test_dxdv_3d_c_vs_python",
    ):
        # Single CATEGORIZED registry of EVERY potential that currently advertises a
        # complete 3D C Hessian (hasC_dxdv3d=True). Each entry is
        # (potential_instance, id_string, category) with
        # category in {"spherical", "axisymmetric", "nonaxisymmetric"}. The
        # parametrized 3D variational tests (det(M)/symplecticity/flow/FD-of-flow in
        # test_liouville_3d, the 2D-reduction bridge in test_liouville_3d_2d_bridge,
        # and the C-vs-Python dxdv check in test_dxdv_3d_c_vs_python) all run over the
        # FULL registry, so adding a future potential is a one-line append below.
        # NB: future Pvar-pot families (e.g. additional non-axisymmetric potentials
        # that gain a full 3D C Hessian incl. zphideriv) append their potentials here.
        liouville3d_registry = [
            (
                potential.MiyamotoNagaiPotential(amp=1.0, a=0.5, b=0.1, normalize=True),
                "MiyamotoNagaiPotential",
                "axisymmetric",
            ),
            # a==0 exercises the disk->spherical special branch of the C Hessian
            (
                potential.MiyamotoNagaiPotential(amp=1.0, a=0.0, b=0.3, normalize=True),
                "MiyamotoNagaiPotential_a0",
                "axisymmetric",
            ),
            # MN3 expands to three MiyamotoNagai disks in C; exercises that the 3D
            # Hessian is correctly summed over the expanded components.
            (
                potential.MN3ExponentialDiskPotential(
                    amp=1.0, hr=1.0, hz=0.3, normalize=True
                ),
                "MN3ExponentialDiskPotential",
                "axisymmetric",
            ),
            # NOTE: KuzminDiskPotential has a verified-correct full 3D C Hessian
            # (hasC_dxdv3d=True), but it is intentionally NOT in this registry: its
            # potential ~ (a+|z|) is only C^0 across the disk plane, so d2Phi/dz2 and
            # d2Phi/dRdz are discontinuous at z=0. The registry's fixed IC crosses z=0,
            # where the two adaptive integrators legitimately diverge (~4e-6) at the
            # kink -- not a Hessian error. Off-plane the C vs Python dxdv agree to ~1e-11;
            # this is covered by test_orbit.test_kuzmindisk_dxdv_3d_c_vs_python_offplane.
            (
                potential.KuzminKutuzovStaeckelPotential(
                    amp=1.0, ac=5.0, Delta=1.0, normalize=True
                ),
                "KuzminKutuzovStaeckelPotential",
                "axisymmetric",
            ),
            (
                potential.FlattenedPowerPotential(
                    amp=1.0, alpha=0.5, q=0.9, normalize=True
                ),
                "FlattenedPowerPotential",
                "axisymmetric",
            ),
            # alpha==0 exercises the log-potential (LogarithmicHalo-like) branch of
            # the C Hessian (the alpha!=0 power-law branch is the default above).
            (
                potential.FlattenedPowerPotential(
                    amp=1.0, alpha=0.0, q=0.8, normalize=True
                ),
                "FlattenedPowerPotential_alpha0",
                "axisymmetric",
            ),
            # NOTE: DoubleExponentialDiskPotential has a verified-correct full 3D C
            # Hessian (hasC_dxdv3d=True) -- its C R2deriv/z2deriv/Rzderiv reproduce the
            # pure-Python reference dxdv to ~1e-9 -- but it is intentionally NOT in this
            # strict registry. Its forces (and 2nd derivatives) are evaluated by an
            # Ogata/Hankel Bessel quadrature, whose finite absolute accuracy means the
            # registry's finite-difference-of-the-flow check (eps=1e-7 differencing of
            # full nonlinear orbits) sits right at the ~1.2e-4 floor (just over the 1e-4
            # bound) -- NOT a Hessian error (the C-vs-Python dxdv gate passes at ~1e-9).
            # This follows the KuzminDisk/Einasto precedent: covered instead by the
            # dedicated test_orbit.test_doubleexp_dxdv_3d_c_vs_python.
            (
                potential.PlummerPotential(amp=1.0, b=0.7, normalize=True),
                "PlummerPotential",
                "spherical",
            ),
            (
                potential.HernquistPotential(amp=1.0, a=1.3, normalize=True),
                "HernquistPotential",
                "spherical",
            ),
            (
                potential.NFWPotential(amp=1.0, a=2.1, normalize=True),
                "NFWPotential",
                "spherical",
            ),
            (
                potential.JaffePotential(amp=1.0, a=1.7, normalize=True),
                "JaffePotential",
                "spherical",
            ),
            (
                potential.PowerSphericalPotential(amp=1.0, alpha=1.8, normalize=True),
                "PowerSphericalPotential",
                "spherical",
            ),
            (
                potential.PowerSphericalPotentialwCutoff(
                    amp=1.0, alpha=1.0, rc=2.0, normalize=True
                ),
                "PowerSphericalPotentialwCutoff",
                "spherical",
            ),
            (
                potential.DehnenSphericalPotential(
                    amp=1.0, a=1.5, alpha=1.5, normalize=True
                ),
                "DehnenSphericalPotential",
                "spherical",
            ),
            (
                potential.DehnenCoreSphericalPotential(amp=1.0, a=1.6, normalize=True),
                "DehnenCoreSphericalPotential",
                "spherical",
            ),
            (
                potential.BurkertPotential(amp=1.0, a=1.0, normalize=True),
                "BurkertPotential",
                "spherical",
            ),
            (
                potential.IsochronePotential(amp=1.0, b=1.2, normalize=True),
                "IsochronePotential",
                "spherical",
            ),
            (
                potential.HomogeneousSpherePotential(amp=1.0, R=3.0, normalize=True),
                "HomogeneousSpherePotential",
                "spherical",
            ),
            (
                potential.TwoPowerSphericalPotential(
                    amp=1.0, a=1.4, alpha=1.0, beta=4.0, normalize=True
                ),
                "TwoPowerSphericalPotential",
                "spherical",
            ),
            # Closed-form (E_1-based) NFW with an exponential truncation, exactly
            # like the other clean closed-form spherical entries above (not
            # spline-based, so it belongs in the strict registry rather than the
            # relaxed Einasto/interpSpherical precedent below).
            (
                potential.ExpTruncNFWPotential(amp=1.0, a=1.6, rc=4.0, normalize=True),
                "ExpTruncNFWPotential",
                "spherical",
            ),
            # NOTE: PseudoIsothermalPotential, EinastoPotential, and
            # interpSphericalPotential all have verified-correct full 3D C Hessians
            # (hasC_dxdv3d=True; their C-vs-Python unit-deviation dxdv agrees to ~1e-7
            # for every C integrator -- see test_spherical_dxdv_3d_c_vs_python_extra).
            # They are intentionally NOT in this strict registry, which also runs the
            # pure-Python odeint integrator and a 1e-9 3D->2D bridge tolerance:
            #  - Einasto and interpSpherical are spline-interpolated, so the loose
            #    odeint finite-difference-of-flow check (~1e-2 / and the unit-deviation
            #    bridge ~5e-9) is limited by the interpolation accuracy, not the Hessian.
            #  - PseudoIsothermal's (1/r^2)*atan(r/a) profile makes only the odeint
            #    FD-of-flow check marginally exceed 1e-4 (~1.8e-4) at the registry IC,
            #    while every C integrator agrees to ~1.6e-7.
            # NOTE: interpRZPotential also has a verified-correct full 3D C Hessian
            # (hasC_dxdv3d=True when the potential, forces, AND the three 2nd
            # derivatives are interpolated with enable_c; every C integrator matches
            # the pure-Python analytic dxdv of the UNDERLYING potential to ~1.0e-4,
            # interpolation-limited). It is intentionally NOT in this strict registry
            # (the interpSphericalPotential precedent): all its checks sit at spline
            # accuracy rather than the registry's analytic tolerances, and its
            # pure-Python integrator path with enable_c re-packs the full
            # interpolation grids into C per RHS evaluation, far too slow for the
            # registry sweep. Covered by the dedicated
            # test_orbit.test_interprz_dxdv_3d (C-vs-Python-on-underlying-potential,
            # det(M)=1/symplecticity, FD-of-flow).
            (
                potential.SpiralArmsPotential(),
                "SpiralArmsPotential",
                "nonaxisymmetric",
            ),
            # triaxial (b!=1) -> isNonAxi, exercises the full non-axi C Hessian
            # incl. zphideriv (nonzero off-plane for z!=0, phi!=0)
            (
                potential.LogarithmicHaloPotential(
                    amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                ),
                "LogarithmicHaloPotential_triaxial",
                "nonaxisymmetric",
            ),
            # axisymmetric (b=None) -> the C Hessian's faster onem1overb2>=1
            # branch (no sin(phi) term), which the triaxial entry above never
            # exercises; covers those else-branches of R2/z2/Rz/phi2/Rphi/zphi.
            (
                potential.LogarithmicHaloPotential(
                    amp=1.0, core=0.5, q=0.8, normalize=True
                ),
                "LogarithmicHaloPotential_axi",
                "axisymmetric",
            ),
            # EllipsoidalPotential family: full 3D C Hessian via the Gauss-Legendre
            # angle integral over the ellipsoidal density. An oblate (b==1) instance
            # exercises the axisymmetric path; the triaxial (b!=1) instances exercise
            # the genuine non-axisymmetric path (nonzero zphideriv along the orbit).
            (
                potential.PerfectEllipsoidPotential(
                    amp=1.0, a=1.0, b=1.0, c=0.7, normalize=True
                ),
                "PerfectEllipsoidPotential_oblate",
                "axisymmetric",
            ),
            (
                potential.PerfectEllipsoidPotential(
                    amp=1.0, a=1.0, b=0.8, c=0.6, normalize=True
                ),
                "PerfectEllipsoidPotential_triaxial",
                "nonaxisymmetric",
            ),
            (
                potential.TriaxialNFWPotential(
                    amp=1.0, a=2.0, b=0.8, c=0.6, normalize=True
                ),
                "TriaxialNFWPotential",
                "nonaxisymmetric",
            ),
            (
                potential.TriaxialHernquistPotential(
                    amp=1.0, a=1.5, b=0.9, c=0.6, normalize=True
                ),
                "TriaxialHernquistPotential",
                "nonaxisymmetric",
            ),
            (
                # larger scale radius a keeps the fixed IC away from the steep
                # ~1/m central cusp, where the pure-Python odeint reference
                # integrator's finite-difference-of-flow check is otherwise noisy
                # (an integrator/FD-accuracy effect, not a Hessian error: the C
                # Hessian matches Python to ~1e-10 regardless, see
                # test_dxdv_3d_c_vs_python)
                potential.TriaxialJaffePotential(
                    amp=1.0, a=5.0, b=0.9, c=0.6, normalize=True
                ),
                "TriaxialJaffePotential",
                "nonaxisymmetric",
            ),
            (
                potential.TwoPowerTriaxialPotential(
                    amp=1.0, a=1.5, alpha=1.0, beta=4.0, b=0.8, c=0.6, normalize=True
                ),
                "TwoPowerTriaxialPotential",
                "nonaxisymmetric",
            ),
            (
                potential.TriaxialGaussianPotential(
                    amp=1.0, sigma=1.0, b=0.8, c=0.6, normalize=True
                ),
                "TriaxialGaussianPotential",
                "nonaxisymmetric",
            ),
            (
                potential.PowerTriaxialPotential(
                    amp=1.0, alpha=1.0, r1=1.0, b=0.8, c=0.6, normalize=True
                ),
                "PowerTriaxialPotential",
                "nonaxisymmetric",
            ),
            # Time-dependent, non-axisymmetric 3D bar: tform=-4 (in bar periods)
            # keeps the smoothing prefactor at 1 over the test interval, so the
            # full cos/sin(2(phi-Omega_b t-barphi)) angular dependence (incl. a
            # nonzero zphideriv off-plane) is exercised. alpha=0.05 (a standard
            # bar strength) raises |d2Phi/dz/dphi| along the fixed IC above the
            # 1e-3 guard so the C zphideriv coupling is genuinely tested.
            (
                potential.DehnenBarPotential(alpha=0.05),
                "DehnenBarPotential",
                "nonaxisymmetric",
            ),
            # Rotating softened-needle bar (Long & Murali 1992): closed-form
            # Cartesian Hessian in the bar-aligned frame rotated to cylindrical
            # coordinates. b!=0 exercises the triaxial-softening branch; the
            # pattern rotation (omegab!=0) makes it explicitly time-dependent
            # (flow-direction identity auto-skipped), with the full
            # cos/sin(phi - pa - omegab t) angular dependence exercised.
            # omegab=0.9 (not the class default 1.8) keeps the registry IC away
            # from a bar resonance: at omegab=1.8 the orbit is sensitive enough
            # that the default-tolerance odeint FD-of-flow reference orbits
            # accumulate ~1e-3 of integration noise (an integrator-accuracy
            # effect, not a Hessian error: tightening odeint's tolerances or
            # using any C integrator gives ~2e-6; the faster-rotating bar is
            # covered by the dedicated planar dxdv tests in test_orbit.py).
            (
                potential.SoftenedNeedleBarPotential(
                    a=4.0, b=0.5, c=1.0, pa=0.4, omegab=0.9, normalize=True
                ),
                "SoftenedNeedleBarPotential",
                "nonaxisymmetric",
            ),
            # Static (omegab=0) prolate (b=0) needle bar: autonomous, so the
            # flow-direction identity (check 3) -- the strongest free check of
            # the Hessian -- runs; the shorter bar (a=1.5) puts the registry IC
            # near the bar end where the Hessian structure is richest.
            (
                potential.SoftenedNeedleBarPotential(
                    a=1.5, b=0.0, c=0.5, pa=0.4, omegab=0.0, normalize=True
                ),
                "SoftenedNeedleBarPotential_static",
                "nonaxisymmetric",
            ),
            # ---- WrapperPotentials (Pvar-pot.6): the wrapper's full 3D C Hessian
            # is modulation x calc<deriv>(wrapped), so it is complete iff the
            # wrapped potential's 3D Hessian is in C (hasC_dxdv3d). Each wraps a
            # triaxial LogarithmicHalo so the genuine non-axisymmetric zphideriv
            # coupling is exercised; the smooth, time-dependent modulations keep
            # det(M)=1 / symplecticity (Hamiltonian flow) while making the
            # modulation factor non-trivial (!= 1) over the test interval. The
            # flow-direction identity (check 3) is auto-skipped for these
            # explicitly time-dependent potentials.
            (
                potential.DehnenSmoothWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    tform=-2.0,
                    tsteady=8.0,
                ),
                "DehnenSmoothWrapperPotential",
                "nonaxisymmetric",
            ),
            (
                potential.GaussianAmplitudeWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    to=2.5,
                    sigma=2.0,
                ),
                "GaussianAmplitudeWrapperPotential",
                "nonaxisymmetric",
            ),
            (
                potential.TimeDependentAmplitudeWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    A=_liouville3d_tdep_amp,
                ),
                "TimeDependentAmplitudeWrapperPotential",
                "nonaxisymmetric",
            ),
            # SolidBodyRotation only does something to an axisymmetric child
            # (phi -> phi - Omega t - pa is invisible to it), so wrapping the
            # triaxial Log makes the rotating-frame phi-shift -- and hence the
            # zphideriv coupling -- genuinely non-trivial.
            (
                potential.SolidBodyRotationWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    omega=1.3,
                    pa=0.2,
                ),
                "SolidBodyRotationWrapperPotential",
                "nonaxisymmetric",
            ),
            # ---- RotateAndTiltWrapperPotential: the wrapper's full 3D C Hessian
            # evaluates the wrapped potential's cylindrical Hessian at the
            # rotated (and optionally offset) point, builds the Cartesian Hessian
            # there, and conjugates back with the rotation matrix
            # (H = rot^T H' rot). Tilting breaks the z -> -z symmetry, so the
            # z=0 plane is NOT invariant and the 3D->2D bridge check is
            # auto-skipped for these entries (see _planar_invariant in
            # test_orbit.py). Three entries cover the C branch combinations:
            # rotation only, rotation+offset, and offset only (rotSet=false).
            (
                potential.RotateAndTiltWrapperPotential(
                    pot=potential.TriaxialNFWPotential(
                        amp=1.0, a=2.0, b=0.8, c=0.6, normalize=True
                    ),
                    galaxy_pa=0.3,
                    zvec=[numpy.sin(0.4), 0.0, numpy.cos(0.4)],
                ),
                "RotateAndTiltWrapperPotential_tiltedTriaxialNFW",
                "nonaxisymmetric",
            ),
            # inclination/sky_pa angle parametrization + offset: exercises the
            # offsetSet branch of the C Hessian (and the offset force path).
            # The offset is kept small because the default-tolerance pure-Python
            # odeint base orbit of the flow-direction check in test_liouville_3d
            # is otherwise marginally too inaccurate at the fixed registry IC
            # (an integrator-accuracy effect, NOT a Hessian error: the C
            # integrators pass regardless and the C Hessian matches the
            # pure-Python reference to ~4e-11, see test_dxdv_3d_c_vs_python);
            # the larger-offset C paths are covered by the norot entry below.
            (
                potential.RotateAndTiltWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    inclination=0.4,
                    galaxy_pa=0.3,
                    sky_pa=0.2,
                    offset=[0.03, -0.04, 0.02],
                ),
                "RotateAndTiltWrapperPotential_offset",
                "nonaxisymmetric",
            ),
            # offset WITHOUT rotation (norot): exercises the rotSet=false branch
            # of the C Hessian (no conjugation, offset-only point transform)
            (
                potential.RotateAndTiltWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    offset=[0.1, -0.15, 0.07],
                ),
                "RotateAndTiltWrapperPotential_norot_offset",
                "nonaxisymmetric",
            ),
            # moving along a tabulated path and turning with a tabulated
            # orientation: exercises the center and orientation splines of the
            # C Hessian (centerMode 2, orientSet)
            (
                potential.RotateAndTiltWrapperPotential(
                    pot=potential.LogarithmicHaloPotential(
                        amp=1.0, core=0.5, q=0.8, b=0.7, normalize=True
                    ),
                    center=(
                        numpy.linspace(-1.0, 6.0, 71),
                        0.05
                        * numpy.array(
                            [
                                numpy.cos(numpy.linspace(-1.0, 6.0, 71)),
                                numpy.sin(numpy.linspace(-1.0, 6.0, 71)),
                                0.2 * numpy.linspace(-1.0, 6.0, 71),
                            ]
                        ).T,
                    ),
                    orientation=(
                        numpy.linspace(-1.0, 6.0, 71),
                        numpy.array(
                            [
                                numpy.cos(0.25 * numpy.linspace(-1.0, 6.0, 71)),
                                0.6 * numpy.sin(0.25 * numpy.linspace(-1.0, 6.0, 71)),
                                0.0 * numpy.linspace(-1.0, 6.0, 71),
                                0.8 * numpy.sin(0.25 * numpy.linspace(-1.0, 6.0, 71)),
                            ]
                        ).T,
                    ),
                    offset=[0.03, -0.04, 0.02],
                ),
                "RotateAndTiltWrapperPotential_moving_turning",
                "nonaxisymmetric",
            ),
            # a non-axisymmetric MovingObjectPotential (its general path: a
            # RotateAndTiltWrapperPotential centered on the orbit) in a host;
            # a bar rather than an SCF kernel, whose odeint finite-difference-
            # of-flow error sat at 9.4e-5 of test_liouville_3d's 1e-4 bound
            # (and whose eager-jax evaluations put the Python reference over
            # the per-test timeout)
            (
                potential.LogarithmicHaloPotential(normalize=True)
                + potential.MovingObjectPotential(
                    _moving_object_orbit_3d(),
                    pot=potential.SoftenedNeedleBarPotential(
                        amp=0.02, a=0.3, b=0.0, c=0.1, pa=0.3, omegab=0.0
                    ),
                ),
                "MovingObjectPotential_nonaxisymmetric",
                "nonaxisymmetric",
            ),
            # CorotatingRotation has an R-DEPENDENT phi-shift
            # (phi -> phi - vpo R^(beta-1) (t-to) - pa), so -- unlike the clean
            # wrappers above -- the chain rule d/dR -> d/dR - (ds/dR) d/dphi'
            # generates ds/dR (and d2s/dR2) cross terms in every R-derivative of
            # its C Hessian (R2deriv/Rphideriv/Rzderiv). Wrapping SpiralArms
            # (full 3D C Hessian, genuine z-phi coupling) exercises all of them;
            # beta=0 (a vpo/R pattern speed) and to=-1 keep ds/dR and d2s/dR2
            # nonzero over the whole test interval (including at t=0).
            (
                potential.CorotatingRotationWrapperPotential(
                    pot=potential.SpiralArmsPotential(),
                    vpo=1.0,
                    beta=0.0,
                    to=-1.0,
                    pa=0.3,
                ),
                "CorotatingRotationWrapperPotential",
                "nonaxisymmetric",
            ),
            # KuzminLike is a COORDINATE-substituting wrapper (not an amplitude
            # modulation): Phi(R,z) = Phi_wrapped(xi,0) with
            # xi = sqrt(R^2+(a+sqrt(z^2+b^2))^2), so its C Hessian chain-rules the
            # wrapped potential's in-plane Rforce/R2deriv through dxi/dR, dxi/dz,
            # and the three second derivatives of xi. The wrapper output is
            # axisymmetric by construction. b!=0 keeps d2xi/dz2 smooth across the
            # disk plane (b=0 reduces to the C^0 Kuzmin-disk |z| kink excluded
            # above); amp renormalizes the wrapped-Hernquist combination to
            # vc(R=1,z=0)=1 so the shared registry IC gives a well-behaved orbit.
            (
                potential.KuzminLikeWrapperPotential(
                    amp=2.9671384684971,
                    pot=potential.HernquistPotential(amp=1.0, a=1.3, normalize=True),
                    a=1.1,
                    b=0.3,
                ),
                "KuzminLikeWrapperPotential",
                "axisymmetric",
            ),
            # NOTE: MovingObjectPotential has a verified-correct full 3D (and
            # planar) C Hessian -- the kernel's Hessian at the shifted point
            # x-x_obj(t), with hasC_dxdv3d/hasC_dxdv gated on the kernel's
            # capability exactly like hasC -- but it is intentionally NOT in
            # this registry: an entry would need an object orbit integrated at
            # collection time, the physically meaningful configuration is the
            # host+object composite (a bare moving object leaves the registry
            # IC in near-free motion), and its forces/Hessian are evaluated on
            # a spline-interpolated object track (GSL in C, Orbit interpolation
            # in Python), following the precedent of the other interpolated
            # potentials excluded above. It is instead validated by the
            # dedicated tests test_orbit.test_movingobject_dxdv_3d_c_vs_python
            # (C-vs-Python dxdv at ~6e-11 for unit deviations, incl. a nonzero-
            # zphideriv guard), test_orbit.test_movingobject_dxdv_3d
            # (det(M)/symplecticity/FD-of-flow), the planar
            # test_orbit.test_movingobject_dxdv_planar, and the unit-level
            # test_potential.test_MovingObject_2ndderivs_fd (analytic vs FD of
            # the forces at ~3e-10).
            # ---- "Staeckel-approximation" wrappers: NOT amplitude modulations
            # but coordinate-resplittings of the wrapped potential, so their C
            # Hessians chain-rule the wrapped potential's forces and second
            # derivatives along reference curves. Both are axisymmetric by
            # construction, and both reduce to the wrapped potential exactly in
            # the z=0 plane, so the normalized wrapped MiyamotoNagai keeps
            # vc(1,0)=1 for the shared registry IC.
            # OblateStaeckel: Phi(u,v) = (U(u)-V(v))/(sinh^2 u + sin^2 v) in
            # prolate spheroidal coordinates (focal length delta), with U/V
            # built from the wrapped potential along the v=pi/2 and u=u0
            # reference curves (delta=0.45 puts the registry orbit at u~1.5,
            # comfortably away from the u=0 axis guard in dUdu/d2Udu2).
            (
                potential.OblateStaeckelWrapperPotential(
                    pot=potential.MiyamotoNagaiPotential(
                        amp=1.0, a=0.5, b=0.3, normalize=True
                    ),
                    delta=0.45,
                    u0=1.15,
                ),
                "OblateStaeckelWrapperPotential",
                "axisymmetric",
            ),
            # CylindricallySeparable: Phi(R,z) = Phi_w(R,0) + Phi_w(Rp,z)
            # - Phi_w(Rp,0), so R2deriv/z2deriv are the wrapped potential's own
            # second derivatives along the two reference curves and Rzderiv = 0
            # identically (NULL in the parser).
            (
                potential.CylindricallySeparablePotentialWrapper(
                    pot=potential.MiyamotoNagaiPotential(
                        amp=1.0, a=0.5, b=0.3, normalize=True
                    ),
                    Rp=1.0,
                ),
                "CylindricallySeparablePotentialWrapper",
                "axisymmetric",
            ),
            # ---- Composite potential: MWPotential2014 (bulge + disk + halo;
            # Bovy 2015), a CompositePotential whose hasC_dxdv3d aggregates
            # over its components. Each component family is individually in
            # this registry (PowerSphericalPotentialwCutoff + MiyamotoNagai +
            # NFW), so this entry's job is to exercise the multi-component
            # path of the 3D variational machinery: the Cartesian Hessian
            # summed over the components in both the C parser and the
            # pure-Python _EOM. MWPotential2014 is normalized (vc(1,0)=1 by
            # construction), so the shared registry IC is a typical disk orbit.
            (
                potential.MWPotential2014,
                "MWPotential2014",
                "axisymmetric",
            ),
        ]
        ids = [entry[1] for entry in liouville3d_registry]
        if metafunc.function.__name__ == "test_dxdv_3d_c_vs_python":
            # This test also wants the category, to switch on the non-axi check.
            metafunc.parametrize(
                "pot,pot_category",
                [(entry[0], entry[2]) for entry in liouville3d_registry],
                ids=ids,
            )
        else:
            # The det(M)/symplecticity/flow/FD-of-flow and 2D-bridge tests only need
            # the potential instance (the historical `pot` argument name).
            metafunc.parametrize(
                "pot",
                [entry[0] for entry in liouville3d_registry],
                ids=ids,
            )
    if metafunc.function.__name__ == "test_energy_jacobi_conservation":
        # Generate orbit integration tests for all potentials
        # Grab all of the potentials
        pots = [
            p
            for p in dir(potential)
            if (
                "Potential" in p
                and not "plot" in p
                and not "RZTo" in p
                and not "FullTo" in p
                and not "toPlanar" in p
                and not "evaluate" in p
                and not "Wrapper" in p
                and not "toVertical" in p
            )
        ]
        pots.append("mockFlatEllipticalDiskPotential")
        pots.append("mockFlatLopsidedDiskPotential")
        pots.append("mockFlatCosmphiDiskPotential")
        pots.append("mockFlatCosmphiDiskwBreakPotential")
        pots.append("mockSlowFlatEllipticalDiskPotential")
        pots.append("mockFlatDehnenBarPotential")
        pots.append("mockSlowFlatDehnenBarPotential")
        pots.append("mockFlatSteadyLogSpiralPotential")
        pots.append("mockSlowFlatSteadyLogSpiralPotential")
        pots.append("mockFlatTransientLogSpiralPotential")
        pots.append("specialMiyamotoNagaiPotential")
        pots.append("specialEinastoN6Potential")
        pots.append("specialFlattenedPowerPotential")
        pots.append("BurkertPotentialNoC")
        pots.append("testMWPotential")
        pots.append("testplanarMWPotential")
        pots.append("mockMovingObjectLongIntPotential")
        pots.append("oblateHernquistPotential")
        pots.append("oblateNFWPotential")
        pots.append("prolateNFWPotential")
        pots.append("prolateJaffePotential")
        pots.append("triaxialNFWPotential")
        pots.append("fullyRotatedTriaxialNFWPotential")
        pots.append("NFWTwoPowerTriaxialPotential")  # for planar-from-full
        pots.append("mockSCFZeeuwPotential")
        pots.append("mockSCFNFWPotential")
        pots.append("mockSCFAxiDensity1Potential")
        pots.append("mockSCFAxiDensity2Potential")
        pots.append("mockSCFDensityPotential")
        pots.append("sech2DiskSCFPotential")
        pots.append("expwholeDiskSCFPotential")
        pots.append("altExpwholeDiskSCFPotential")
        pots.append("sech2DiskMultipoleExpansionPotential")
        pots.append("expwholeDiskMultipoleExpansionPotential")
        pots.append("mockFlatSpiralArmsPotential")
        pots.append("mockRotatingFlatSpiralArmsPotential")
        pots.append("mockSpecialRotatingFlatSpiralArmsPotential")
        pots.append("mockFlatDehnenSmoothBarPotential")
        pots.append("mockSlowFlatDehnenSmoothBarPotential")
        pots.append("mockSlowFlatDecayingDehnenSmoothBarPotential")
        pots.append("mockFlatSolidBodyRotationSpiralArmsPotential")
        pots.append("mockFlatSolidBodyRotationPlanarSpiralArmsPotential")
        pots.append("triaxialLogarithmicHaloPotential")
        pots.append("testorbitHenonHeilesPotential")
        pots.append("KuzminKutuzovOblateStaeckelWrapperPotential")
        pots.append("mockFlatCorotatingRotationSpiralArmsPotential")
        pots.append("mockFlatGaussianAmplitudeBarPotential")
        pots.append("nestedListPotential")
        pots.append("mockInterpSphericalPotential")
        pots.append("mockAdiabaticContractionMWP14WrapperPotential")
        pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
        pots.append("testNullPotential")
        pots.append("mockKuzminLikeWrapperPotential")
        pots.append("MWP14CylindricallySeparablePotentialWrapper")
        pots.append("mockMultipoleExpansionSphericalPotential")
        pots.append("mockMultipoleExpansionAxiPotential")
        pots.append("mockMultipoleExpansionPotential")
        pots.append("mockFlatSolidBodyRotationMultipoleExpansionPotential")
        pots.append("mockFlatWeaklyTDMultipoleExpansionPotential")
        pots.append("mockFlatWeaklyTDNonaxiM3MultipoleExpansionPotential")
        pots.append("mockFlatWeaklyTDNonaxiM3SCFPotential")
        rmpots = [
            "Potential",
            "MWPotential",
            "MWPotential2014",
            "MovingObjectPotential",
            "interpRZPotential",
            "linearPotential",
            "planarAxiPotential",
            "planarPotential",
            "verticalPotential",
            "PotentialError",
            "SnapshotRZPotential",
            "InterpSnapshotRZPotential",
            "EllipsoidalPotential",
            "NumericalPotentialDerivativesMixin",
            "SphericalHarmonicPotentialMixin",
            "SphericalPotential",
            "TruncatedTwoPowerSphericalPotential",
            "interpSphericalPotential",
            "CompositePotential",
            "planarCompositePotential",
            "baseCompositePotential",
            "KuijkenDubinskiDiskExpansionPotential",
        ]
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -10.0
        tol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
        jactol = {}
        jactol["default"] = -10.0
        jactol["RazorThinExponentialDiskPotential"] = -9.0  # these are more difficult
        jactol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
        jactol["mockFlatDehnenBarPotential"] = -8.0  # these are more difficult
        jactol["mockFlatDehnenSmoothBarPotential"] = -8.0  # these are more difficult
        jactol["mockMovingObjectLongIntPotential"] = -8.0  # these are more difficult
        jactol[
            "mockSlowFlatEllipticalDiskPotential"
        ] = -6.0  # these are more difficult (and also not quite conserved)
        jactol[
            "mockSlowFlatSteadyLogSpiralPotential"
        ] = -8.0  # these are more difficult (and also not quite conserved)
        jactol[
            "mockSlowFlatDehnenSmoothBarPotential"
        ] = -8.0  # these are more difficult (and also not quite conserved)
        jactol[
            "mockSlowFlatDecayingDehnenSmoothBarPotential"
        ] = -8.0  # these are more difficult (and also not quite conserved)
        jactol[
            "mockFlatSolidBodyRotationMultipoleExpansionPotential"
        ] = -4.0  # time-dependent, C integration
        jactol[
            "mockFlatWeaklyTDNonaxiM3MultipoleExpansionPotential"
        ] = -6.0  # time-dependent non-axi M=3, C integration
        jactol[
            "mockFlatWeaklyTDNonaxiM3SCFPotential"
        ] = -6.0  # time-dependent non-axi M=3 SCF, C integration
        # Now generate all inputs and run tests
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        jactols = [jactol[p] if p in jactol else tol["default"] for p in pots]
        firstTest = [True if ii == 0 else False for ii in range(len(pots))]
        metafunc.parametrize(
            "pot,ttol,tjactol,firstTest", list(zip(pots, tols, jactols, firstTest))
        )
    elif metafunc.function.__name__ == "test_energy_conservation_linear":
        # Generate linear orbit integration tests for all potentials
        # Grab all of the potentials
        pots = [
            p
            for p in dir(potential)
            if (
                "Potential" in p
                and not "plot" in p
                and not "RZTo" in p
                and not "FullTo" in p
                and not "toPlanar" in p
                and not "evaluate" in p
                and not "Wrapper" in p
                and not "toVertical" in p
            )
        ]
        pots.append("specialMiyamotoNagaiPotential")
        pots.append("specialFlattenedPowerPotential")
        pots.append("BurkertPotentialNoC")
        pots.append("testMWPotential")
        pots.append("testplanarMWPotential")
        pots.append("testlinearMWPotential")
        pots.append("mockCombLinearPotential")
        pots.append("mockSimpleLinearPotential")
        pots.append("oblateNFWPotential")
        pots.append("prolateNFWPotential")
        pots.append("triaxialNFWPotential")
        pots.append("fullyRotatedTriaxialNFWPotential")
        pots.append("NFWTwoPowerTriaxialPotential")  # for planar-from-full
        pots.append("mockSCFZeeuwPotential")
        pots.append("mockSCFNFWPotential")
        pots.append("mockSCFAxiDensity1Potential")
        pots.append("mockSCFAxiDensity2Potential")
        pots.append("sech2DiskSCFPotential")
        pots.append("expwholeDiskSCFPotential")
        pots.append("altExpwholeDiskSCFPotential")
        pots.append("sech2DiskMultipoleExpansionPotential")
        pots.append("expwholeDiskMultipoleExpansionPotential")
        pots.append("triaxialLogarithmicHaloPotential")
        pots.append("nestedListPotential")
        pots.append("mockInterpSphericalPotential")
        pots.append("mockAdiabaticContractionMWP14WrapperPotential")
        pots.append("mockRotatedAndTiltedMWP14WrapperPotential")
        pots.append("testNullPotential")
        pots.append("mockKuzminLikeWrapperPotential")
        pots.append("MWP14CylindricallySeparablePotentialWrapper")
        pots.append("mockMultipoleExpansionSphericalPotential")
        pots.append("mockMultipoleExpansionAxiPotential")
        rmpots = [
            "Potential",
            "MWPotential",
            "MWPotential2014",
            "MovingObjectPotential",
            "interpRZPotential",
            "linearPotential",
            "planarAxiPotential",
            "planarPotential",
            "verticalPotential",
            "PotentialError",
            "SnapshotRZPotential",
            "InterpSnapshotRZPotential",
            "EllipsoidalPotential",
            "NumericalPotentialDerivativesMixin",
            "SphericalHarmonicPotentialMixin",
            "SphericalPotential",
            "TruncatedTwoPowerSphericalPotential",
            "interpSphericalPotential",
            "CompositePotential",
            "planarCompositePotential",
            "baseCompositePotential",
            "KuijkenDubinskiDiskExpansionPotential",
        ]
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        rmpots.append("SoftenedNeedleBarPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -10.0
        tol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
        # Now generate all inputs and run tests
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        firstTest = [True if ii == 0 else False for ii in range(len(pots))]
        metafunc.parametrize("pot,ttol,firstTest", list(zip(pots, tols, firstTest)))
    elif metafunc.function.__name__ == "test_liouville_planar":
        # Phase-space-volume (Liouville) check over every planar potential.
        # One case per potential: the nodeid then names the potential that
        # failed, and a per-test timeout applies per potential rather than to
        # the whole walk (which is what the backend runs need).
        # Grab all of the potentials
        pots = [
            p
            for p in dir(potential)
            if (
                "Potential" in p
                and not "plot" in p
                and not "RZTo" in p
                and not "FullTo" in p
                and not "toPlanar" in p
                and not "evaluate" in p
                and not "Wrapper" in p
                and not "toVertical" in p
            )
        ]
        pots.append("mockFlatEllipticalDiskPotential")
        pots.append("mockFlatLopsidedDiskPotential")
        pots.append("mockFlatCosmphiDiskPotential")
        pots.append("mockFlatCosmphiDiskwBreakPotential")
        pots.append("mockSlowFlatEllipticalDiskPotential")
        pots.append("mockFlatDehnenBarPotential")
        pots.append("mockFlatDehnenBarPotential")
        pots.append("mockSlowFlatDehnenBarPotential")
        pots.append("mockFlatSoftenedNeedleBarPotential")
        pots.append("specialFlattenedPowerPotential")
        pots.append("BurkertPotentialNoC")
        pots.append("NFWTwoPowerTriaxialPotential")  # for planar-from-full
        pots.append("mockSCFZeeuwPotential")
        pots.append("mockSCFNFWPotential")
        pots.append("mockSCFAxiDensity1Potential")
        pots.append("mockSCFAxiDensity2Potential")
        pots.append("mockSCFDensityPotential")
        pots.append("mockFlatSpiralArmsPotential")
        pots.append("mockRotatingFlatSpiralArmsPotential")
        pots.append("mockSpecialRotatingFlatSpiralArmsPotential")
        pots.append("mockFlatSteadyLogSpiralPotential")
        # active transient (peaks mid-window; the plain mockFlatTransientLogSpiral
        # peaks at to=-10, which would be vacuous for the spiral Hessian here)
        pots.append("mockFlatActiveTransientLogSpiralPotential")
        pots.append("mockFlatDehnenSmoothBarPotential")
        pots.append("mockSlowFlatDehnenSmoothBarPotential")
        pots.append("mockSlowFlatDecayingDehnenSmoothBarPotential")
        pots.append("mockFlatSolidBodyRotationSpiralArmsPotential")
        pots.append("triaxialLogarithmicHaloPotential")
        pots.append("testorbitHenonHeilesPotential")
        pots.append("mockFlatTrulyCorotatingRotationSpiralArmsPotential")
        pots.append("mockFlatTrulyGaussianAmplitudeBarPotential")
        pots.append("nestedListPotential")
        pots.append("mockInterpSphericalPotential")
        pots.append("mockAdiabaticContractionMWP14WrapperPotential")
        pots.append("testNullPotential")
        pots.append("mockKuzminLikeWrapperPotential")
        pots.append("mockMultipoleExpansionSphericalPotential")
        pots.append("mockMultipoleExpansionAxiPotential")
        pots.append("mockMultipoleExpansionPotential")
        pots.append("mockMultipoleExpansionLimitedGridPotential")
        pots.append("mockTDMultipoleExpansionLimitedGridPotential")
        pots.append("mockFlatWeaklyTDNonaxiM3MultipoleExpansionPotential")
        rmpots = [
            "Potential",
            "MWPotential",
            "MWPotential2014",
            "MovingObjectPotential",
            "interpRZPotential",
            "linearPotential",
            "planarAxiPotential",
            "planarPotential",
            "verticalPotential",
            "PotentialError",
            "SnapshotRZPotential",
            "InterpSnapshotRZPotential",
            "EllipsoidalPotential",
            "NumericalPotentialDerivativesMixin",
            "SphericalHarmonicPotentialMixin",
            "SphericalPotential",
            "TruncatedTwoPowerSphericalPotential",
            "interpSphericalPotential",
            "CompositePotential",
            "planarCompositePotential",
            "baseCompositePotential",
            "KuijkenDubinskiDiskExpansionPotential",
        ]
        # rmpots.append('BurkertPotential')
        # Don't have C implementations of the relevant 2nd derivatives
        # (DoubleExponentialDiskPotential now wires the planar R2deriv in C)
        rmpots.append("RazorThinExponentialDiskPotential")
        # Doesn't have C at all
        rmpots.append("AnyAxisymmetricRazorThinDiskPotential")
        # rmpots.append('PowerSphericalPotentialwCutoff')
        # SoftenedNeedleBarPotential now HAS the full analytic Hessian (Python and C;
        # the planar variational equations are exercised here through the realistic
        # mockFlatSoftenedNeedleBarPotential halo+bar configuration appended above, and
        # the Hessian values are pinned by the dedicated
        # test_softenedneedlebar_planar_dxdv_* tests and the liouville3d_registry). The
        # BARE normalized potential -- the entire flat rotation curve generated by a
        # fast-rotating (Omega_b=1.8) needle -- makes the fixed IC here strongly
        # chaotic (||STM|| ~ 6e4 over the 28-time-unit horizon, Lyapunov time ~2.5), so
        # |det M - 1| saturates at the double-precision cancellation floor (~0.1 for
        # the adaptive C integrators, ~4e4 for default-tolerance odeint) REGARDLESS of
        # Hessian correctness; no meaningful det-tolerance exists, hence it stays out.
        rmpots.append("SoftenedNeedleBarPotential")
        # Doesn't have the R2deriv
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -8.0
        tol["KeplerPotential"] = -6.5  # more difficult
        tol["MN3ExponentialDiskPotential"] = -7.0  # more difficult
        tol["NFWPotential"] = -6.0  # more difficult for rk4_c, only one that does this
        tol["TriaxialNFWPotential"] = -4.0  # more difficult
        tol["triaxialLogarithmicHaloPotential"] = -7.0  # more difficult
        tol["FerrersPotential"] = -2.0
        # numerical Ogata/Hankel-quadrature forces -> the adaptive C integrators reach
        # ~1.5e-8 over ~1 Gyr (a quadrature-accuracy effect, not a Hessian error)
        tol["DoubleExponentialDiskPotential"] = -7.0
        tol["HomogeneousSpherePotential"] = -4.0
        tol["KingPotential"] = -6.0
        tol["mockInterpSphericalPotential"] = -4.0  # == HomogeneousSpherePotential
        tol["mockFlatCosmphiDiskwBreakPotential"] = -7.0  # more difficult
        # rotating halo+bar: the fixed-step rk4_c reaches ~3e-7 over the ~1 Gyr horizon
        tol["mockFlatSoftenedNeedleBarPotential"] = -6.0
        # halo+transient spiral: the fixed-step rk4_c reaches ~2e-7 over the horizon
        tol["mockFlatActiveTransientLogSpiralPotential"] = -6.0
        tol[
            "mockFlatTrulyCorotatingRotationSpiralArmsPotential"
        ] = -5.0  # more difficult
        tol["mockMultipoleExpansionPotential"] = -6.5
        tol["mockMultipoleExpansionLimitedGridPotential"] = -5.0
        tol["mockTDMultipoleExpansionLimitedGridPotential"] = -4.0
        tol["mockFlatWeaklyTDNonaxiM3MultipoleExpansionPotential"] = -4.0
        # grid-spline-interpolated embedded Multipole part -> grid-level accuracy
        tol["DiskMultipoleExpansionPotential"] = -5.5
        tol["DiskSCFPotential"] = -7.0  # more difficult
        firstTest = True
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        firstTest = [ii == 0 for ii in range(len(pots))]
        metafunc.parametrize(
            "p,ttol,firstTest", list(zip(pots, tols, firstTest)), ids=pots
        )
    elif metafunc.function.__name__ == "test_zmax":
        # zmax of orbits launched with vz=0, one case per potential.
        # Grab all of the potentials
        pots = [
            p
            for p in dir(potential)
            if (
                "Potential" in p
                and not "plot" in p
                and not "RZTo" in p
                and not "FullTo" in p
                and not "toPlanar" in p
                and not "evaluate" in p
                and not "Wrapper" in p
                and not "toVertical" in p
            )
        ]
        pots.append("testMWPotential")
        pots.append("mockInterpSphericalPotential")
        rmpots = [
            "Potential",
            "MWPotential",
            "MWPotential2014",
            "MovingObjectPotential",
            "interpRZPotential",
            "linearPotential",
            "planarAxiPotential",
            "planarPotential",
            "verticalPotential",
            "PotentialError",
            "SnapshotRZPotential",
            "InterpSnapshotRZPotential",
            "EllipsoidalPotential",
            "NumericalPotentialDerivativesMixin",
            "SphericalHarmonicPotentialMixin",
            "SphericalPotential",
            "TruncatedTwoPowerSphericalPotential",
            "interpSphericalPotential",
            "CompositePotential",
            "planarCompositePotential",
            "baseCompositePotential",
            "KuijkenDubinskiDiskExpansionPotential",
        ]
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        # No C and therefore annoying
        rmpots.append("AnyAxisymmetricRazorThinDiskPotential")
        if False:  # _GHACTIONS:
            rmpots.append("DoubleExponentialDiskPotential")
            rmpots.append("RazorThinExponentialDiskPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -16.0
        tol["RazorThinExponentialDiskPotential"] = -6.0  # these are more difficult
        tol["KuzminDiskPotential"] = -6.0  # these are more difficult
        #    tol['DoubleExponentialDiskPotential']= -6. #these are more difficult
        firstTest = True
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        firstTest = [ii == 0 for ii in range(len(pots))]
        metafunc.parametrize(
            "p,ttol,firstTest", list(zip(pots, tols, firstTest)), ids=pots
        )
    elif metafunc.function.__name__ == "test_analytic_ecc_rperi_rap":
        # Analytic vs numerical ecc/rperi/rap, one case per potential.
        # Grab all of the potentials
        pots = [
            p
            for p in dir(potential)
            if (
                "Potential" in p
                and not "plot" in p
                and not "RZTo" in p
                and not "FullTo" in p
                and not "toPlanar" in p
                and not "evaluate" in p
                and not "Wrapper" in p
                and not "toVertical" in p
            )
        ]
        pots.append("testMWPotential")
        pots.append("testplanarMWPotential")
        rmpots = [
            "Potential",
            "MWPotential",
            "MWPotential2014",
            "MovingObjectPotential",
            "interpRZPotential",
            "linearPotential",
            "planarAxiPotential",
            "planarPotential",
            "verticalPotential",
            "PotentialError",
            "SnapshotRZPotential",
            "InterpSnapshotRZPotential",
            "EllipsoidalPotential",
            "NumericalPotentialDerivativesMixin",
            "SphericalHarmonicPotentialMixin",
            "SphericalPotential",
            "TruncatedTwoPowerSphericalPotential",
            "interpSphericalPotential",
            "CompositePotential",
            "planarCompositePotential",
            "baseCompositePotential",
            "KuijkenDubinskiDiskExpansionPotential",
        ]
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        rmpots.append(
            "HomogeneousSpherePotential"
        )  # fails currently, because delta estimation gives a NaN due to a 0/0; delta should just be zero, but don't want to special-case
        # No C and therefore annoying
        rmpots.append("AnyAxisymmetricRazorThinDiskPotential")
        if False:  # _GHACTIONS:
            rmpots.append("DoubleExponentialDiskPotential")
            rmpots.append("RazorThinExponentialDiskPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -10.0
        tol["NFWPotential"] = -9.0  # these are more difficult
        tol["ExpTruncNFWPotential"] = -8.0  # these are more difficult, like NFW
        tol["PlummerPotential"] = -9.0  # these are more difficult
        tol["EinastoPotential"] = -9.0  # these are more difficult
        tol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
        tol["RazorThinExponentialDiskPotential"] = -8.0  # these are more difficult
        tol["IsochronePotential"] = -6.0  # these are more difficult
        tol["DehnenSphericalPotential"] = -8.0  # these are more difficult
        tol["DehnenCoreSphericalPotential"] = -8.0  # these are more difficult
        tol["JaffePotential"] = -6.0  # these are more difficult
        tol["TriaxialHernquistPotential"] = -8.0  # these are more difficult
        tol["TriaxialJaffePotential"] = -8.0  # these are more difficult
        tol["TriaxialNFWPotential"] = -8.0  # these are more difficult
        tol["PowerSphericalPotential"] = -8.0  # these are more difficult
        tol["PowerSphericalPotentialwCutoff"] = -8.0  # these are more difficult
        tol["FlattenedPowerPotential"] = -8.0  # these are more difficult
        tol["KeplerPotential"] = -8.0  # these are more difficult
        tol["PseudoIsothermalPotential"] = -7.0  # these are more difficult
        tol["KuzminDiskPotential"] = -8.0  # these are more difficult
        tol["DiskSCFPotential"] = -8.0  # these are more difficult
        tol["DiskMultipoleExpansionPotential"] = -8.0  # these are more difficult
        tol["PowerTriaxialPotential"] = -8.0  # these are more difficult
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        metafunc.parametrize("p,ttol", list(zip(pots, tols)), ids=pots)
    elif metafunc.function.__name__ == "test_analytic_zmax":
        # Analytic vs numerical zmax, one case per potential.
        # Grab all of the potentials
        pots = [
            p
            for p in dir(potential)
            if (
                "Potential" in p
                and not "plot" in p
                and not "RZTo" in p
                and not "FullTo" in p
                and not "toPlanar" in p
                and not "evaluate" in p
                and not "Wrapper" in p
                and not "toVertical" in p
            )
        ]
        pots.append("testMWPotential")
        rmpots = [
            "Potential",
            "MWPotential",
            "MWPotential2014",
            "MovingObjectPotential",
            "interpRZPotential",
            "linearPotential",
            "planarAxiPotential",
            "planarPotential",
            "verticalPotential",
            "PotentialError",
            "SnapshotRZPotential",
            "InterpSnapshotRZPotential",
            "EllipsoidalPotential",
            "NumericalPotentialDerivativesMixin",
            "SphericalHarmonicPotentialMixin",
            "SphericalPotential",
            "TruncatedTwoPowerSphericalPotential",
            "interpSphericalPotential",
            "CompositePotential",
            "planarCompositePotential",
            "baseCompositePotential",
            "KuijkenDubinskiDiskExpansionPotential",
        ]
        rmpots.append("SphericalShellPotential")
        rmpots.append("RingPotential")
        rmpots.append(
            "HomogeneousSpherePotential"
        )  # fails currently, because delta estimation gives a NaN due to a 0/0; delta should just be zero, but don't want to special-case
        # No C and therefore annoying
        rmpots.append("AnyAxisymmetricRazorThinDiskPotential")
        if False:  # _GHACTIONS:
            rmpots.append("DoubleExponentialDiskPotential")
            rmpots.append("RazorThinExponentialDiskPotential")
        for p in rmpots:
            pots.remove(p)
        # tolerances in log10
        tol = {}
        tol["default"] = -9.0
        tol["IsochronePotential"] = -4.0  # these are more difficult
        tol["DoubleExponentialDiskPotential"] = -6.0  # these are more difficult
        tol["RazorThinExponentialDiskPotential"] = -4.0  # these are more difficult
        tol["KuzminKutuzovStaeckelPotential"] = -4.0  # these are more difficult
        tol["PlummerPotential"] = -4.0  # these are more difficult
        tol["PseudoIsothermalPotential"] = -4.0  # these are more difficult
        tol["DehnenSphericalPotential"] = -8.0  # these are more difficult
        tol["DehnenCoreSphericalPotential"] = -8.0  # these are more difficult
        tol["HernquistPotential"] = -8.0  # these are more difficult
        tol["TriaxialHernquistPotential"] = -8.0  # these are more difficult
        tol["JaffePotential"] = -8.0  # these are more difficult
        tol["TriaxialJaffePotential"] = -8.0  # these are more difficult
        tol["TriaxialNFWPotential"] = -8.0  # these are more difficult
        tol["MiyamotoNagaiPotential"] = -7.0  # these are more difficult
        tol["MN3ExponentialDiskPotential"] = -6.0  # these are more difficult
        tol["LogarithmicHaloPotential"] = -7.0  # these are more difficult
        tol["KeplerPotential"] = -7.0  # these are more difficult
        tol["PowerSphericalPotentialwCutoff"] = -8.0  # these are more difficult
        tol["FlattenedPowerPotential"] = -8.0  # these are more difficult
        tol["testMWPotential"] = -6.0  # these are more difficult
        tol["KuzminDiskPotential"] = -4  # these are more difficult
        tol["SCFPotential"] = -8.0  # these are more difficult
        tol["DiskSCFPotential"] = -6.0  # these are more difficult
        tol["MultipoleExpansionPotential"] = -8.0
        tol["DiskMultipoleExpansionPotential"] = -6.0  # these are more difficult
        tols = [tol[p] if p in tol else tol["default"] for p in pots]
        metafunc.parametrize("p,ttol", list(zip(pots, tols)), ids=pots)
    return None


@pytest.fixture(autouse=True, scope="session")
def _simbad_responses():
    # SIMBAD's queries are answered from recorded responses, unless
    # GALPY_TEST_SIMBAD=live (tests/simbad_replay.py)
    import simbad_replay

    uninstall = simbad_replay.install()
    yield
    uninstall()

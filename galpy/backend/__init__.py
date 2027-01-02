###############################################################################
#   galpy.backend: multi-backend (numpy / jax / torch / array-API) dispatch.
#
#   The whole of galpy's pure-Python compute layer resolves its array namespace
#   through ``get_namespace`` so that the same code runs and differentiates under
#   numpy, JAX, and PyTorch. Backend selection follows the data first (the type
#   of the array arguments), with an explicit ``xp=`` override and a
#   context-manager/global default as fallbacks. See ``_resolver`` for details.
#
#   See ``_coerce`` for the data-coercion helpers (bringing numpy/Python data
#   onto the active backend, anchoring stored constants) and ``_namespaces``
#   for the namespace-resolution and dtype/device primitives they build on.
###############################################################################
from ._coerce import (
    as_backend_constant,
    branch_where,
    coerce_coords,
    computed_once,
    concrete_backend_anchor,
    cotangent_cut,
    data_zero,
    host_eval,
    is_backend_input,
    lazy_cond,
    map_bucketed_rows,
    map_row_chunks,
    promote_scalars,
    radial_limits,
    scalar_like,
    zeros_like_backend,
)
from ._compat import is_backend_compatible
from ._input import backend_input
from ._jit import jit, jit_mode, set_jit
from ._namespaces import (
    as_numpy,
    as_numpy_constant,
    asarray_on_device,
    at_least_float64,
    bucket_size,
    co_like,
    concretely_true,
    cummax,
    device_of,
    device_type,
    exit_cast,
    float64_default,
    float64_default_if_torch_args,
    fork_deadlocks_backend,
    has_concrete_truth_value,
    host_copy,
    is_backend_array,
    like,
    match_input_dtype,
    name_of_namespace,
    on_host,
    param_grad_array,
    param_grad_namespace,
    prefer_backend_namespace,
    promote_common_dtype,
    resolve_namespace,
    restrict_to_single_thread,
    set_at,
    to_host,
)
from ._resolver import (
    _seed_from_config,
    backend,
    forced_backend,
    get_namespace,
    set_default_backend,
    use,
)
from .autodiff import autodiff_ops

# Seed the default backend from the [backend] section of the config file.
_seed_from_config()

__all__ = [
    "autodiff_ops",
    "backend_input",
    "jit",
    "jit_mode",
    "set_jit",
    "get_namespace",
    "backend",
    "forced_backend",
    "use",
    "set_default_backend",
    "has_concrete_truth_value",
    "host_copy",
    "concretely_true",
    "cummax",
    "is_backend_array",
    "is_backend_compatible",
    "match_input_dtype",
    "promote_common_dtype",
    "name_of_namespace",
    "device_of",
    "device_type",
    "asarray_on_device",
    "at_least_float64",
    "bucket_size",
    "co_like",
    "float64_default",
    "float64_default_if_torch_args",
    "like",
    "scalar_like",
    "as_numpy",
    "to_host",
    "on_host",
    "as_numpy_constant",
    "exit_cast",
    "param_grad_array",
    "param_grad_namespace",
    "prefer_backend_namespace",
    "resolve_namespace",
    "fork_deadlocks_backend",
    "restrict_to_single_thread",
    "as_backend_constant",
    "host_eval",
    "coerce_coords",
    "concrete_backend_anchor",
    "cotangent_cut",
    "data_zero",
    "is_backend_input",
    "promote_scalars",
    "zeros_like_backend",
    "radial_limits",
    "branch_where",
    "computed_once",
    "lazy_cond",
    "map_bucketed_rows",
    "map_row_chunks",
]

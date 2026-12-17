# Central place to process optional dependencies
from packaging.version import Version
from packaging.version import parse as parse_version

# astropy
from ..util.config import __config__

_APY_UNITS = __config__.getboolean("astropy", "astropy-units")
_APY_LOADED = True
_APY3 = None
_APY_GE_31 = None
try:
    from astropy import constants, units
except ImportError:
    _APY_UNITS = False
    _APY_LOADED = False
else:
    import astropy

    _APY3 = parse_version(astropy.__version__) > parse_version("3")
    _APY_GE_31 = parse_version(astropy.__version__) > parse_version("3.0.5")
_APY_COORD_LOADED = True
try:
    from astropy.coordinates import SkyCoord
except ImportError:
    SkyCoord = None
    _APY_COORD_LOADED = False

# astroquery
_ASTROQUERY_LOADED = True
_AQ_GT_47 = None
# Errors raised when a SIMBAD mirror cannot be reached, cannot run the query
# (pyvo's DALQueryError, e.g., when it is too busy) or its response is cut short
# (for astroquery > 0.4.7, pyvo's and those of urllib3, whose raw response pyvo
# reads) and pyvo's wrapper of the errors of a TAP query (the original is its
# .cause)
_SIMBAD_CONNECTION_ERRORS = (OSError,)
_SIMBAD_WRAPPER_ERRORS = ()
# Of those, the errors of a mirror that may run the query a little later
_SIMBAD_BUSY_ERRORS = ()
try:
    from astroquery.simbad import Simbad
except ImportError:
    _ASTROQUERY_LOADED = False
else:
    import astroquery

    _AQ_GT_47 = parse_version(astroquery.__version__) > parse_version("0.4.7")
    if _AQ_GT_47:
        from pyvo.dal.exceptions import (
            DALFormatError,
            DALQueryError,
            DALServiceError,
        )
        from urllib3.exceptions import ProtocolError
        from urllib3.exceptions import TimeoutError as Urllib3TimeoutError

        _SIMBAD_CONNECTION_ERRORS = (
            OSError,
            DALServiceError,
            DALQueryError,
            ProtocolError,
            Urllib3TimeoutError,
        )
        _SIMBAD_WRAPPER_ERRORS = (DALFormatError,)
        _SIMBAD_BUSY_ERRORS = (DALQueryError,)

# numexpr
_NUMEXPR_LOADED = True
try:
    import numexpr
except ImportError:  # pragma: no cover
    _NUMEXPR_LOADED = False

# tqdm
_TQDM_LOADED = True
try:
    import tqdm
except ImportError:  # pragma: no cover
    _TQDM_LOADED = False

# numba
_NUMBA_LOADED = True
try:
    from numba import cfunc, types
except ImportError:
    _NUMBA_LOADED = False

# jax
_JAX_LOADED = True
_JAX_GE_0121 = None
try:
    from jax import __version__ as _jax_version
    from jax import grad, vmap
except ImportError:
    _JAX_LOADED = False
else:
    _JAX_GE_0121 = Version(parse_version(_jax_version).base_version) >= Version(
        "0.12.1"
    )

# torch
_TORCH_LOADED = True
_TORCH_GE_215 = None
try:
    import torch
except ImportError:
    _TORCH_LOADED = False
else:
    _TORCH_GE_215 = Version(parse_version(torch.__version__).base_version) >= Version(
        "2.15.0"
    )

# array-api-compat: the dispatch engine for galpy.backend.get_namespace
# (data-first backend resolution). Required for the non-numpy backends — it is
# pulled in by the jax/torch extras — but not needed for numpy-only use, where
# get_namespace short-circuits to plain numpy without importing it.
_ARRAY_API_COMPAT_LOADED = True
try:
    import array_api_compat  # noqa: F401
except ImportError:
    _ARRAY_API_COMPAT_LOADED = False

# pynbody
_PYNBODY_LOADED = True
_PYNBODY_GE_20 = None
try:
    import pynbody
except ImportError:  # pragma: no cover
    _PYNBODY_LOADED = False
else:
    _PYNBODY_GE_20 = Version(
        parse_version(pynbody.__version__).base_version
    ) >= Version("2.0.0")

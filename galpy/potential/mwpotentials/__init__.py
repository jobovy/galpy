# galpy.potential.mwpotentials: Milky-Way-like potentials and tools for
# working with MW-like potentials (bars, spirals, ...)
import importlib

from .. import (
    HernquistPotential,
    MiyamotoNagaiPotential,
    NFWPotential,
    PowerSphericalPotentialwCutoff,
)
from ..CompositePotential import CompositePotential

############################ MILKY WAY MODELS #################################
# galpy's first version of a MW-like potential, kept for backwards
# compatibility and reproducibility-of-results-in-the-literature reasons,
# underscore it here to avoid use
_MWPotential = CompositePotential(
    MiyamotoNagaiPotential(a=0.5, b=0.0375, normalize=0.6),
    NFWPotential(a=4.5, normalize=0.35),
    HernquistPotential(a=0.6 / 8, normalize=0.05),
)
# See Table 1 in galpy paper: Bovy (2014)
MWPotential2014 = CompositePotential(
    PowerSphericalPotentialwCutoff(normalize=0.05, alpha=1.8, rc=1.9 / 8.0),
    MiyamotoNagaiPotential(a=3.0 / 8.0, b=0.28 / 8.0, normalize=0.6),
    NFWPotential(a=2.0, normalize=0.35),
)

# Potentials that are expensive to set up are set up when they are first used:
# name: (module, attribute) or (module, function, model)
_LAZY = {
    "McMillan17": ("McMillan17", "McMillan17"),
    "Cautun20": ("Cautun20", "Cautun20"),
    "Irrgang13I": ("Irrgang13", "Irrgang13I"),
    "Irrgang13II": ("Irrgang13", "Irrgang13II"),
    "Irrgang13III": ("Irrgang13", "Irrgang13III"),
    "DehnenBinney98I": ("DehnenBinney98", "define_dehnenbinney98_models", 1),
    "DehnenBinney98II": ("DehnenBinney98", "define_dehnenbinney98_models", 2),
    "DehnenBinney98III": ("DehnenBinney98", "define_dehnenbinney98_models", 3),
    "DehnenBinney98IV": ("DehnenBinney98", "define_dehnenbinney98_models", 4),
}
# Submodules with models of parts of the Milky Way
_SUBMODULES = ("bar",)

__all__ = ["MWPotential2014"]


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute, *model = _LAZY[name]
    out = getattr(importlib.import_module(f"galpy.potential.{module}"), attribute)
    globals()[name] = out(model=model[0]) if model else out
    return globals()[name]


def __dir__():
    return sorted({*globals(), *_LAZY, *_SUBMODULES})

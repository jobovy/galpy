"""Source code for the GPU from galpy's own C code.

The C files of the potentials in use are taken as they are. Which functions
belong to a type of potential is read from the same C code that the CPU uses,
the ``switch`` in ``parse_leapFuncArgs_Full`` of ``integrateFullOrbit.c``, so a
potential with a C implementation works on the GPU without more code.
"""

import functools
import pathlib
import re

import numpy

from ..integrateFullOrbit import _parse_pot

_HERE = pathlib.Path(__file__).parent
_ORBIT_C = _HERE.parent / "orbit_c_ext" / "integrateFullOrbit.c"
_POTENTIAL_C = _HERE.parents[1] / "potential" / "potential_c_ext"
_COORDS_C = _HERE.parents[1] / "util" / "bovy_coords.c"
# Members of struct potentialArg that the forces of these potentials use
_FORCES = ("Rforce", "zforce", "phitorque")
# Standard headers that galpy's files include, but that the GPU doesn't need
_EMPTY_HEADERS = ("stdbool.h", "stdio.h", "stdlib.h", "string.h")


@functools.cache
def _cases():
    """Return the code that sets up each type of potential in galpy's C, {type: code}."""
    code = _ORBIT_C.read_text()
    code = code[code.index("void parse_leapFuncArgs_Full(") :]
    code = re.sub(r"//.*", "", code[: code.index("\n}\n")])
    return {
        int(number): case
        for number, case in re.findall(
            r"\n    case (-?\d+):(.*?)\n      break;", code, flags=re.DOTALL
        )
    }


def _included(path):
    """Return the names of the headers that a file includes."""
    return re.findall(r"^#include [<\"](.+)[>\"]", path.read_text(), flags=re.MULTILINE)


@functools.cache
def _defining_files():
    """Return the file in which each function of the C potentials is, {name: path}."""
    return {
        name: path
        for path in sorted(_POTENTIAL_C.glob("*.c"))
        for name in re.findall(
            r"^double\s+(\w+)\s*\(", path.read_text(), flags=re.MULTILINE
        )
    }


def _parse_case(pot_type):
    """Return the number of arguments, the functions of the forces, the other
    functions, and the C files of a type of potential; None when the GPU doesn't
    support it (yet)"""
    case = _cases().get(pot_type, "")
    members = dict(re.findall(r"potentialArgs->(\w+)= *&?([^;]+);", case))
    # Wrappers (< 0) and anything beyond a fixed number of arguments and functions (tables,
    # functions of time, forces that depend on the velocity)
    if (
        pot_type < 0
        or not members.get("nargs", "").isdigit()
        or members.get("ntfuncs") != "0"
        or members.get("requiresVelocity") != "false"
        or re.search(r"\bfor\b|alloc|wrapped", case)
    ):
        return None
    forces = {force: members.get(force, "ZeroForce") for force in _FORCES}
    # Functions that the forces call through the struct
    others = {
        member: members[member]
        for member in ("psi", "mdens", "revaluate", "rforce")
        if member in members
    }
    files = {
        _defining_files()[function]
        for function in (*forces.values(), *others.values())
        if function in _defining_files()
    }
    # Files that need a library that the GPU doesn't have (yet)
    if any(name not in headers() for path in files for name in _included(path)):
        return None
    return int(members["nargs"]), forces, others, files


@functools.cache
def headers():
    """Return the headers for NVRTC, {name used in #include: source}."""
    out = dict.fromkeys(_EMPTY_HEADERS, "")
    include = _HERE / "include"
    for path in include.rglob("*.h"):
        out[path.relative_to(include).as_posix()] = path.read_text()
    for path in (*_POTENTIAL_C.glob("*.h"), _COORDS_C.with_suffix(".h")):
        out[path.name] = path.read_text()
    return out


def potential_source(pot):
    """
    Write the code for the forces of a potential.

    Parameters
    ----------
    pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        The potential.

    Returns
    -------
    (str, numpy.ndarray)
        The source code, which defines ``galpy_forces(R,z,phi,t,out)``, and the parameters of the potential, to be copied to the code's variable ``galpy_args``. The code depends only on the types of the potentials, not on their parameters.

    Notes
    -----
    - 2026-12-31 - Written - Bovy (UofT)
    """
    _, pot_type, pot_args, _ = _parse_pot(pot)
    files, calls, offset = {_POTENTIAL_C / "ZeroPotential.c"}, [], 0
    for this_type in numpy.atleast_1d(pot_type).astype(int).tolist():
        parsed = _parse_case(this_type)
        if parsed is None:
            name = re.search(r"&(\w+?)(?:Rforce|Eval)\b", _cases().get(this_type, ""))
            raise NotImplementedError(
                "Orbit integration on a GPU is not implemented for "
                + (name.group(1) if name else f"C potential type {this_type}")
            )
        nargs, forces, others, these_files = parsed
        files |= these_files
        # potentials may cache values in args, so each evaluation has its own copy
        calls.append(
            f"  {{\n    double args[{max(nargs, 1)}];\n"
            f"    for (int ii=0; ii < {nargs}; ii++) args[ii]= galpy_args[{offset}+ii];\n"
            "    struct potentialArg potentialArgs;\n    potentialArgs.args= args;\n"
            + "".join(f"    potentialArgs.{m}= {f};\n" for m, f in others.items())
            + "".join(
                f"    out[{jj}]+= {forces[force]}(R,z,phi,t,&potentialArgs);\n"
                for jj, force in enumerate(_FORCES)
            )
            + "  }\n"
        )
        offset += nargs
    if any(_COORDS_C.with_suffix(".h").name in _included(path) for path in files):
        files.add(_COORDS_C)
    code = "\n".join(path.read_text() for path in sorted(files))
    code += (
        f"\n__constant__ double galpy_args[{max(offset, 1)}];\n"
        "__device__ __noinline__ void galpy_forces"
        "(double R,double z,double phi,double t,double * out){\n"
        "  out[0]= out[1]= out[2]= 0.;\n" + "".join(calls) + "}\n"
    )
    return code, numpy.asarray(pot_args, dtype="float64")


def kernel_source(name):
    """Return the source code of the kernel in the file ``name``.cu."""
    return (_HERE / f"{name}.cu").read_text()

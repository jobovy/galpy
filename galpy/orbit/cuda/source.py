"""Source code for the GPU from galpy's own C code.

The C files of the potentials in use are taken as they are. Which functions
belong to a type of potential is read from the same C code that the CPU uses,
the ``switch`` in ``parse_leapFuncArgs_Full`` of ``integrateFullOrbit.c``, so a
potential with a C implementation works on the GPU without more code.
"""

import functools
import itertools
import pathlib
import re

import numpy

from ..integrateFullOrbit import _parse_pot

_HERE = pathlib.Path(__file__).parent
_ORBIT_C = _HERE.parent / "orbit_c_ext" / "integrateFullOrbit.c"
_POTENTIAL_C = _HERE.parents[1] / "potential" / "potential_c_ext"
_UTIL_C = _HERE.parents[1] / "util"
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


@functools.cache
def _types_with_setup():
    """Return the types of potentials that galpy's C sets up further after its switch."""
    code = _ORBIT_C.read_text()
    code = code[code.index("void parse_leapFuncArgs_Full(") :]
    return {
        int(number)
        for number in re.findall(
            r"\*\(\*pot_type-1\) == (-?\d+)", code[: code.index("\n}\n")]
        )
    }


def _wrapper_source(name, files, wrapped):
    """Return the code of a wrapper as the namespace ``name``, in which the sums over the
    wrapped potentials, given as a list of their forces, call their functions directly,
    because calls through pointers are slow on a GPU."""
    code = "\n".join(path.read_text() for path in sorted(files))
    includes = re.findall(r"^#include.*\n", code, flags=re.MULTILINE)
    sums = "".join(
        f"#undef calc{force}\n"
        f"#define calc{force}(R,z,phi,t,n,args) sum_{force}(R,z,phi,t,args)\n"
        f"double sum_{force}(double R,double z,double phi,double t,"
        "struct potentialArg * args){\n  return "
        + "+".join(f"{f[force]}(R,z,phi,t,args+{ii})" for ii, f in enumerate(wrapped))
        + ";\n}\n"
        for force in _FORCES
    )
    return (
        "".join(includes)
        + f"namespace {{ namespace {name} {{\n{sums}"
        + re.sub(r"^#include.*\n", "", code, flags=re.MULTILINE)
        + "\n}}\n"
    )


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
    nargs = re.fullmatch(r"(?:\(int\) )?(\d+)", members.get("nargs", ""))
    # Anything beyond a fixed number of arguments and functions (tables, functions of
    # time, forces that depend on the velocity)
    if (
        nargs is None
        or pot_type in _types_with_setup()
        or members.get("ntfuncs") != "0"
        or members.get("requiresVelocity") != "false"
        or re.search(r"\bfor\b|alloc", case)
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
    # Files that need a library or tables that the GPU doesn't have (yet)
    if any(
        "spline1d" in path.read_text()
        or any(name not in headers() for name in _included(path))
        for path in files
    ):
        return None
    return int(nargs[1]), forces, others, files


@functools.cache
def headers():
    """Return the headers for NVRTC, {name used in #include: source}."""
    out = dict.fromkeys(_EMPTY_HEADERS, "")
    include = _HERE / "include"
    for path in include.rglob("*.h"):
        out[path.relative_to(include).as_posix()] = path.read_text()
    for path in (
        *_POTENTIAL_C.glob("*.h"),
        _UTIL_C / "bovy_coords.h",
        _UTIL_C / "dop853_step.h",
        _HERE / "orbit.cuh",
    ):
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
    npot, pot_type, pot_args, _ = _parse_pot(pot)
    types = iter(numpy.atleast_1d(pot_type).astype(int).tolist())
    files = {_POTENTIAL_C / "ZeroPotential.c", _UTIL_C / "bovy_coords.c"}
    wrappers, setup, offset, count = [], [], 0, itertools.count()

    def set_up(npot):
        """Write the code that sets up the next npot potentials; return the name of
        their variable and the functions of their forces"""
        nonlocal offset
        variable = f"pot{next(count)}"
        setup.append(f"  struct potentialArg {variable}[{npot}];\n")
        functions = []
        for ii in range(npot):
            this_type = next(types)
            parsed = _parse_case(this_type)
            if parsed is None:
                name = re.search(
                    r"&(\w+?)(?:Rforce|Eval)\b", _cases().get(this_type, "")
                )
                raise NotImplementedError(
                    "Orbit integration on a GPU is not implemented for "
                    + (name.group(1) if name else f"C potential type {this_type}")
                )
            nargs, forces, members, these_files = parsed
            if this_type < 0:  # a wrapper: the number of potentials, these, its own
                nwrapped, offset = int(pot_args[offset]), offset + 1
                wrapped, wrapped_forces = set_up(nwrapped)
                members = {"nwrapped": nwrapped, "wrappedPotentialArg": wrapped}
                name = f"wrapper{len(wrappers)}"
                wrappers.append(_wrapper_source(name, these_files, wrapped_forces))
                forces = {
                    force: function
                    if function == "ZeroForce"
                    else f"{name}::{function}"
                    for force, function in forces.items()
                }
            else:
                files.update(these_files)
            functions.append(forces)
            # potentials may cache values in args, so each evaluation has its own copy
            args = f"{variable}_args{ii}"
            setup.append(
                f"  double {args}[{max(nargs, 1)}];\n"
                f"  for (int ii=0; ii < {nargs}; ii++)"
                f" {args}[ii]= galpy_args[{offset}+ii];\n"
                + "".join(
                    f"  {variable}[{ii}].{member}= {value};\n"
                    for member, value in {**members, "args": args}.items()
                )
            )
            offset += nargs
        return variable, functions

    variable, functions = set_up(npot)
    code = "\n".join([*(path.read_text() for path in sorted(files)), *wrappers])
    code += (
        f"\n__constant__ double galpy_args[{max(offset, 1)}];\n"
        "__device__ __noinline__ void galpy_forces"
        "(double R,double z,double phi,double t,double * out){\n"
        "  out[0]= out[1]= out[2]= 0.;\n"
        + "".join(setup)
        + "".join(
            f"  out[{jj}]+= {forces[force]}(R,z,phi,t,{variable}+{ii});\n"
            for ii, forces in enumerate(functions)
            for jj, force in enumerate(_FORCES)
        )
        + "}\n"
    )
    return code, numpy.asarray(pot_args, dtype="float64")


def kernel_source(name):
    """Return the source code of the kernel in the file ``name``.cu."""
    return (_HERE / f"{name}.cu").read_text()

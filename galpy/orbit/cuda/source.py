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
from scipy.interpolate import CubicSpline

from ..integrateFullOrbit import _parse_pot

_HERE = pathlib.Path(__file__).parent
_ORBIT_C = _HERE.parent / "orbit_c_ext" / "integrateFullOrbit.c"
_POTENTIAL_C = _HERE.parents[1] / "potential" / "potential_c_ext"
_UTIL_C = _HERE.parents[1] / "util"
# Members of struct potentialArg that the forces of these potentials use
_FORCES = ("Rforce", "zforce", "phitorque")
# Functions of galpy_potentials.c that wrappers use
_SHARED_FUNCTIONS = ("rotate", "rotate_force")
# Standard headers that galpy's files include, but that the GPU doesn't need
_EMPTY_HEADERS = ("gsl/gsl_errno.h", "stdbool.h", "stdio.h", "stdlib.h", "string.h")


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


def _tables(pot_type, args):
    """Return the tables that the C code of a type of potential interpolates with splines,
    as [(x, [y, ...]), ...], and the number of arguments that hold them. This follows the
    functions that set up these splines in integrateFullOrbit.c."""
    if pot_type == 36:  # interpSphericalPotential
        sizes, ncolumns, start = [int(args[0])], [1], 1
    elif pot_type == -6:  # MovingObjectPotential
        sizes, ncolumns, start = [int(args[0])], [3], 1
    elif pot_type == -7:  # ChandrasekharDynamicalFrictionForce: velocity dispersion
        sizes, ncolumns, start = [int(args[0])], [1], 1
    elif pot_type == 45:  # NonInertialFrameForce
        sizes, ncolumns, start = [int(args[1])], [int(args[0])], 2
    else:  # RotateAndTiltWrapperPotential: its center and orientation
        sizes, ncolumns, start = [int(args[0]), int(args[1])], [3, 4], 2
    out = []
    for size, ncolumn in zip(sizes, ncolumns):
        if size > 0:
            stop = start + (ncolumn + 1) * size
            x, *columns = numpy.reshape(args[start:stop], (ncolumn + 1, size))
            if pot_type == -7:  # radius as a fraction of its range
                rmin, rmax = args[stop + 14 : stop + 16]
                x = (x - rmin) / (rmax - rmin)
            if pot_type == -6:  # uses the time as a fraction
                x = (x - x[0]) / (x[-1] - x[0])
            out.append((x, columns))
            start = stop
    return out, start


_TYPES_WITH_TABLES = (36, 45, -6, -7, -8)
_SCF = 24
_MAX_UNROLLED_SCF = 100  # terms; more needs too many registers
_TRUNCATED = "TruncatedTwoPowerSphericalPotential"


def _wrapper_source(name, files, wrapped):
    """Return a copy of the code of a wrapper in which its functions start with ``name`` and
    the sums over the wrapped potentials, given as a list of their forces, call their
    functions directly, because calls through pointers are slow on a GPU."""
    code = "\n".join(path.read_text() for path in sorted(files))
    includes = re.findall(r"^#include.*\n", code, flags=re.MULTILINE)
    sums = "".join(
        f"#undef calc{force}\n"
        f"#define calc{force}(R,z,phi,t,n,args) {name}_{force}(R,z,phi,t,args)\n"
        f"double {name}_{force}(double R,double z,double phi,double t,"
        "struct potentialArg * args){\n  return "
        + "+".join(f"{f[force]}(R,z,phi,t,args+{ii})" for ii, f in enumerate(wrapped))
        + ";\n}\n"
        for force in _FORCES
    )
    sums += (
        "#undef evaluatePotentials\n"
        f"#define evaluatePotentials(R,z,n,args) {name}_potential(R,z,args)\n"
        f"double {name}_potential(double R,double z,struct potentialArg * args){{\n  return "
        + "+".join(
            f"{f['potentialEval']}(R,z,0.,0.,args+{ii})" for ii, f in enumerate(wrapped)
        )
        + ";\n}\n"
    )
    if "calcDensity" in code:
        sums += (
            "#undef calcDensity\n"
            f"#define calcDensity(R,z,phi,t,n,args) {name}_density(R,z,phi,t,args)\n"
            f"double {name}_density(double R,double z,double phi,double t,"
            "struct potentialArg * args){\n  return "
            + "+".join(
                f"{f['dens']}(R,z,phi,t,args+{ii})" for ii, f in enumerate(wrapped)
            )
            + ";\n}\n"
        )
    code = re.sub(r"^#include.*\n", "", code, flags=re.MULTILINE)
    functions = re.findall(
        r"^(?:static )?(?:inline )?(?:double|void) (\w+) *\(", code, flags=re.MULTILINE
    )
    code = re.sub(rf"\b({'|'.join(functions)})\b", rf"{name}_\1", code)
    # Without a name, so that functions that aren't used are left out
    return "".join(includes) + f"namespace {{\n{sums}{code}\n}}\n"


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


def _writes_arguments(files):
    """Whether C files store values in the arguments of their potential (a cache)"""
    return any(
        re.search(
            r"^\s*\*\(?\s*(?:args|cache)\b[^=;]*=[^=]", path.read_text(), flags=re.M
        )
        for path in files
    )


def _truncated_two_power_nargs(args):
    """TruncatedTwoPowerSphericalPotential_nargs of galpy's C"""
    ntimes = int(args[4])
    n = 6 if ntimes == 0 else 5 + ntimes + 4 * (ntimes - 1)
    if args[2] in (2.0, 3.0):
        return n
    n += 3 + 2 * int(args[n + 1])  # the Gauss-Legendre rule
    if args[n - 1] == 0.0:
        return n
    nxi, neta = int(args[n + 2]), int(args[n + 5])  # the tables
    return n + 6 + 2 * (nxi + 1) * (neta + 1) * 3 * (3 if neta else 1)


def _read(path, scf):
    """Return a C file without memory allocation and, for SCFPotential.c, with the sizes
    of the expansions scf = {(nonaxi, N, L, M, time-dependent)} as constants"""
    code = path.read_text()
    workspace = max(
        (
            4 * n * l
            + 2 * (l * (l + 1) // 2 if nonaxi else l)
            + varies * (1 + nonaxi) * n * l * m
            for nonaxi, n, l, m, varies in scf
        ),
        default=1,
    )
    code = re.sub(
        r"double \*(\w+) = \(double \*\)malloc\(.*\);",
        rf"double \1[{workspace}];",
        code,
    )
    code = re.sub(r"\bfree\(\w+\);", "", code)
    # Functions of time in Python, which _parse_case doesn't allow
    code = re.sub(r"\(\*\(\*\(potentialArgs->tfuncs \+ \w+\)\)\)\(t\)", "NAN", code)
    if path.name != "SCFPotential.c":
        return code
    code = code.replace(
        "(struct scf_data *)malloc(sizeof(struct scf_data))",
        "(struct scf_data *)potentialArgs->pot_data",
    )
    if len(scf) == 1:
        ((_, n, l, m, varies),) = scf
        code = code.replace("d->Nt > 0", str(int(varies)))
        for name, value in (("N", n), ("L", l), ("M", m)):
            code = re.sub(rf"d->{name}\b(?! =)", str(value), code)
    # Unrolling everything is slower for large expansions
    small = len(scf) == 1 and n * l * m <= _MAX_UNROLLED_SCF
    unroll = '_Pragma("unroll")' if small else ""
    return f"#define SCF_UNROLL_N {unroll}\n#define SCF_UNROLL_LM {unroll}\n{code}"


def _number_of_arguments(expression, args):
    """Evaluate the C code for a number of arguments, which may depend on the arguments"""
    if expression == f"{_TRUNCATED}_nargs(*pot_args)":
        return _truncated_two_power_nargs(args)
    # *(*pot_args+n) becomes element(0+n), and (c ? a : b) becomes (a if c else b)
    expression = re.sub(
        r"\(([^?]+)\?([^:]+):(.+)\)", r"((\2) if (\1) else (\3))", expression
    )
    for c, python in (
        ("\\\n", ""),
        ("(int)", ""),
        ("**pot_args", "element(0)"),
        ("*(*pot_args", "element(0"),
    ):
        expression = expression.replace(c, python)
    return int(
        eval(
            " ".join(expression.split()),
            {"__builtins__": {}, "element": lambda index: args[int(index)]},
        )
    )


def _parse_case(pot_type):
    """Return C's expressions for the number of arguments and of functions of time, the functions of the forces, the other
    functions, the C files of a type of potential, and whether its forces depend on
    the velocity; None when the GPU doesn't support it (yet)"""
    case = _cases().get(pot_type, "")
    members = dict(re.findall(r"potentialArgs->(\w+) *= *&?([^;]+);", case))
    nargs = members.get("nargs", "")
    # Anything beyond arguments that are numbers (tables, functions of
    # time, forces that depend on the velocity)
    if not re.fullmatch(
        rf"(?:\(int\)|(?:{_TRUNCATED}_nargs\()?\*?pot_args|[-\d+*()=?:\s])+", nargs
    ) or (
        pot_type not in (*_TYPES_WITH_TABLES, _SCF)
        and (pot_type in _types_with_setup() or re.search(r"\bfor\b|alloc", case))
    ):
        return None
    velocity = "Velocity" if members["requiresVelocity"] == "true" else ""
    forces = {
        force: members.get(f"{force}{velocity}", "ZeroForce")
        for force in (*_FORCES, "potentialEval", "dens")
    }
    # Functions that the forces call through the struct
    others = {
        member: members[member]
        for member in ("psi", "mdens", "revaluate", "rforce", "rdens")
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
    return nargs, members["ntfuncs"], forces, others, files, bool(velocity)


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
    # A header with its functions, because there is nothing to link with
    name = "incomplete_beta"
    out[f"{name}.h"] = "#pragma once\n" + "".join(
        (_UTIL_C / f"{name}{suffix}").read_text().replace(f'#include "{name}.h"', "")
        for suffix in (".h", ".c")
    )
    return out


def potential_source(pot, t=None):
    """
    Write the code for the forces of a potential.

    Parameters
    ----------
    pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        The potential.
    t : numpy.ndarray, optional
        The times at which the forces are needed, for potentials that tabulate functions of time.

    Returns
    -------
    (str, numpy.ndarray, numpy.ndarray)
        The source code, which defines ``galpy_forces(R,z,phi,t,out)``, or ``galpy_forces(R,z,phi,t,vR,vT,vz,out)`` and ``GALPY_VELOCITY`` as 1 when a force depends on the velocity, the parameters of the potential, to be copied to the code's variable ``galpy_args``, and the tables that it interpolates, to which the code's variable ``galpy_tables`` needs to point. The code depends only on the types of the potentials and how many parameters they have, not on the values of these or the size of their tables. The exception is SCFPotential: the code contains the sizes of its expansion.

    Notes
    -----
    - 2026-12-31 - Written - Bovy (UofT)
    """
    npot, pot_type, pot_args, _ = _parse_pot(pot, t=t)
    pot_args = numpy.asarray(pot_args, dtype="float64")
    types = iter(numpy.atleast_1d(pot_type).astype(int).tolist())
    files = {_POTENTIAL_C / "ZeroPotential.c", _UTIL_C / "bovy_coords.c"}
    wrappers, setup, offset, count = [], [], 0, itertools.count()
    args, tables = [], []  # of the GPU's code
    scf = set()  # sizes of the expansions

    def set_up_tables(variable, this_type):
        """Write the code that sets up the splines of a potential; return the members of
        its struct"""
        nonlocal offset
        these_tables, used = _tables(this_type, pot_args[offset:])
        offset += used
        number = sum(len(columns) for _, columns in these_tables)
        if number == 0:
            return {"spline1d": "NULL"}
        setup.append(
            f"  gsl_spline {variable}_s[{number}];\n"
            f"  gsl_spline * {variable}_p[{number}];\n"
            f"  gsl_interp_accel * {variable}_a[{number}];\n"
        )
        index = 0
        for x, columns in these_tables:
            # The size of the table and where it starts
            size, start = (
                f"(int) galpy_args[{len(args)}]",
                f"galpy_args[{len(args) + 1}]",
            )
            args.extend([len(x), sum(map(len, tables))])
            tables.append(x)
            for jj, y in enumerate(columns):
                # Half the second derivatives, as GSL's
                c = CubicSpline(x, y, bc_type="natural").c[1]
                tables.extend([y, numpy.append(c, 0.0)])
                setup.append(
                    f"  {variable}_s[{index}].size= {size};\n"
                    f"  {variable}_s[{index}].x= galpy_tables+(int) {start};\n"
                    + "".join(
                        f"  {variable}_s[{index}].{member}= {variable}_s[{index}].x"
                        f"+{2 * jj + kk}*{variable}_s[{index}].size;\n"
                        for member, kk in (("y", 1), ("c", 2))
                    )
                    + f"  {variable}_p[{index}]= {variable}_s+{index};\n"
                    f"  {variable}_a[{index}]= NULL;\n"
                )
                index += 1
        return {"spline1d": f"{variable}_p", "acc1d": f"{variable}_a"}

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
            # The GPU can't call functions of time that are in Python
            if parsed is None or _number_of_arguments(parsed[1], pot_args[offset:]):
                name = re.search(
                    r"&(\w+?)(?:Rforce|Eval)\b", _cases().get(this_type, "")
                )
                raise NotImplementedError(
                    "Orbit integration on a GPU is not implemented for "
                    + (name.group(1) if name else f"C potential type {this_type}")
                )
            nargs, _, forces, members, these_files, velocity = parsed
            if this_type < 0:  # a wrapper: the number of potentials, these, its own
                nwrapped, offset = int(pot_args[offset]), offset + 1
                wrapped, wrapped_forces = set_up(nwrapped)
                # OblateStaeckelWrapperPotential's forces need the potential itself
                if this_type == -3 and any(
                    forces["Rforce"] == "EllipsoidalPotentialRforce"
                    for forces in wrapped_forces
                ):
                    raise NotImplementedError(
                        "Orbit integration on a GPU is not implemented for "
                        "an EllipsoidalPotential in an OblateStaeckelWrapperPotential"
                    )
                members = {
                    **members,
                    "nwrapped": nwrapped,
                    "wrappedPotentialArg": wrapped,
                }
                name = f"wrapper{len(wrappers)}"
                wrappers.append(_wrapper_source(name, these_files, wrapped_forces))
                forces = {
                    force: function if function == "ZeroForce" else f"{name}_{function}"
                    for force, function in forces.items()
                }
            else:
                files.update(these_files)
            functions.append({**forces, "velocity": ",vR,vT,vz" if velocity else ""})
            members["spline1d"] = "NULL"
            if this_type in _TYPES_WITH_TABLES:
                members.update(set_up_tables(f"{variable}_{ii}", this_type))
            nargs = _number_of_arguments(nargs, pot_args[offset:])
            these_args = pot_args[offset : offset + nargs]
            offset += nargs
            if nargs > 64 and not _writes_arguments(these_files):  # use them in place
                name = f"(double *) galpy_tables+(int) galpy_args[{len(args)}]"
                args.append(sum(map(len, tables)))
                tables.append(these_args)
            else:
                name = f"{variable}_args{ii}"
                setup.append(
                    f"  double {name}[{max(nargs, 1)}];\n"
                    f"  for (int ii=0; ii < {nargs}; ii++)"
                    f" {name}[ii]= galpy_args[{len(args)}+ii];\n"
                )
                args.extend(these_args)
            members["args"] = name
            setup.extend(
                f"  {variable}[{ii}].{member}= {value};\n"
                for member, value in members.items()
            )
            if this_type == _SCF:
                # Its data and its cache, which cannot be in the shared arguments
                nonaxi, n, l, m, ntimes = (int(arg) for arg in these_args[1:6])
                scf.add((nonaxi, n, l, m, ntimes > 0))
                data, cache = f"{variable}_data{ii}", f"{variable}_cache{ii}"
                setup.append(
                    f"  struct scf_data {data};\n"
                    f"  double {cache}[11];\n"
                    f"  {cache}[0]= 0.;\n"
                    f"  {variable}[{ii}].pot_data= &{data};\n"
                    f"  initSCFPotentialArgs({variable}+{ii});\n"
                    f"  {data}.cached_type= {cache};\n"
                    f"  {data}.cached_coords= {cache}+1;\n"
                    f"  {data}.cached_values= {cache}+5;\n"
                )
        return variable, functions

    variable, functions = set_up(npot)
    shared = (_POTENTIAL_C / "galpy_potentials.c").read_text()
    code = "\n".join(
        [
            *(_read(path, scf) for path in sorted(files)),
            *(
                re.search(rf"^void {name}\(.*?^}}", shared, flags=re.M | re.S)[0]
                for name in _SHARED_FUNCTIONS
            ),
            *wrappers,
        ]
    )
    code += (
        f"\n__constant__ double galpy_args[{max(len(args), 1)}];\n"
        "__constant__ const double * galpy_tables;\n"
        f"#define GALPY_VELOCITY {int(any(f['velocity'] for f in functions))}\n"
        "__device__ __noinline__ void galpy_forces(double R,double z,double phi,double t,"
        "\n#if GALPY_VELOCITY\ndouble vR,double vT,double vz,\n#endif\ndouble * out){\n"
        "  out[0]= out[1]= out[2]= 0.;\n"
        + "".join(setup)
        + "".join(
            f"  out[{jj}]+= {forces[force]}(R,z,phi,t,{variable}+{ii}{forces['velocity']});\n"
            for ii, forces in enumerate(functions)
            for jj, force in enumerate(_FORCES)
        )
        + "}\n"
    )
    return code, numpy.array(args, dtype="float64"), numpy.concatenate([[], *tables])


# The file, the function, and the dimension of the integrators with a fixed step
_FIXED_STEP = {
    "leapfrog": ("bovy_symplecticode", "leapfrog", 3),
    "symplec4": ("bovy_symplecticode", "symplec4", 3),
    "symplec6": ("bovy_symplecticode", "symplec6", 3),
    "rk4": ("bovy_rk", "bovy_rk4", 6),
    "rk6": ("bovy_rk", "bovy_rk6", 6),
}


def kernel_name(method):
    """Return the name of the kernel for an integration method."""
    return "fixed_step" if method in _FIXED_STEP else method


def kernel_source(name):
    """Return the source code of the kernel in the file ``name``.cu, or of that for an integration method."""
    kernel = (_HERE / f"{kernel_name(name)}.cu").read_text()
    if name not in _FIXED_STEP:
        return kernel
    file, function, dim = _FIXED_STEP[name]
    code = "".join((_UTIL_C / f"{file}{suffix}").read_text() for suffix in (".h", ".c"))
    # Without the handling of signals, and with arrays of a fixed size
    for start in ("ifdef __cplusplus", "ifndef _WIN32", "ifdef USING_COVERAGE"):
        code = re.sub(rf"^#{start}\n.*?^#endif", "", code, flags=re.M | re.S)
    code = re.sub(r"^#include.*$|^.*sig_atomic_t interrupted.*$", "", code, flags=re.M)
    code = code.replace("interrupted= 0;", "").replace(
        "( interrupted )", "( *galpy_interrupted )"
    )
    code = re.sub(r"\bfree\(\w+\);", "", code)
    code = re.sub(
        r"double \*(\w+)= \(double \*\) malloc \(.*\);",
        r"double \1_array[12]; double *\1= \1_array;",
        code,
    )
    # NVRTC 12.6 gives wrong results when it unrolls the loop over the steps of leapfrog
    code, nloops = re.subn(
        r"(for \(jj=0; jj < \(ndt-1\); jj\+\+\))", r'_Pragma("unroll 1")\n\1', code
    )
    assert nloops > 0
    include = '#include "orbit.cuh"\n'
    return kernel.replace(
        include,
        f"#define INTEGRATOR {function}\n#define INTEGRATOR_DIM {dim}\n"
        f"{include}namespace {{\n{code}\n}}\n",
    )

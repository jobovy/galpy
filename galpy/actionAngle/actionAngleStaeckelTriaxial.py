###############################################################################
#   actionAngle: a Python module to calculate  actions, angles, and frequencies
#
#      class: actionAngleStaeckelTriaxial
#
#             Staeckel approximation for the actions in triaxial potentials
#             (Sanders & Binney 2015, MNRAS 447, 2479)
#
#      methods:
#             __call__: returns (jr,lz,jz) = (J_lambda,J_mu,J_nu)
#             actionsFreqs: returns (jr,lz,jz,Or,Op,Oz)
#             actionsFreqsAngles: returns (jr,lz,jz,Or,Op,Oz,ar,ap,az)
#             EccZmaxRperiRap: returns (e,zmax,rperi,rap)
#             orbit_class: returns the orbit class
#
#      functions: estimateDeltaStaeckelTriaxial: estimates delta1 and delta2
#                 estimateRotationStaeckelTriaxial: estimates the directions of the
#                                                   axes of a potential
#
###############################################################################
# Notation: with Dy = delta2^2 and Dx = delta1^2 + delta2^2, the ellipsoidal
# coordinates 0 <= nu <= Dy <= mu <= Dx <= lambda are the eigenvalues of
# x x^T + diag(Dx,Dy,0). They are represented by (u,p,q) through
#
#   lambda = Dx + delta1^2 sinh^2 u, mu = Dy + delta1^2 sin^2 p, nu = Dy sin^2 q
#
# in which the motion is regular at the foci and the symmetry planes:
#
#   p_u^2 = 2 G(lambda)/lambda, p_p^2 = -2 G(mu)/mu, p_q^2 = 2 G(nu)/(Dx-nu)
#
# with G(tau) = E tau^2 - a tau + b + f(tau) in a Staeckel potential.
import copy
import functools
import sys
import warnings

import numpy
from scipy import special

from ..backend import (
    coerce_coords,
    concretely_true,
    device_of,
    get_namespace,
    use,
)
from ..backend._coerce import map_row_chunks, positive_sqrt
from ..backend._input import _lift_param
from ..backend._namespaces import (
    as_numpy,
    as_numpy_constant,
    eager_memo_applies,
    has_concrete_truth_value,
    like,
    name_of_namespace,
    namespace_from_arrays,
    param_grad_array,
    requires_backend_grad,
    stop_gradient,
    under_trace,
    untraceable_setup,
)
from ..potential import (
    CompositePotential,
    RotateAndTiltWrapperPotential,
    TriaxialStaeckelWrapperPotential,
)
from ..potential.Potential import (
    PotentialError,
    _accepts_node_array,
    _check_c,
    _check_potential_list_and_deprecate,
    _evaluatephitorques,
    _evaluatePotentials,
    _evaluateRforces,
    _evaluatezforces,
    evaluatephi2derivs,
    evaluatephizderivs,
    evaluateR2derivs,
    evaluateRphiderivs,
    evaluateRzderivs,
    evaluatez2derivs,
)
from ..util import conversion, galpyWarning
from ..util.conversion import (
    actionAngle_physical_input,
    physical_conversion,
    potential_physical_input,
)
from . import actionAngleStaeckelTriaxial_backend as _bk
from .actionAngle import UnboundError, actionAngle
from .actionAngleStaeckelTriaxial_c import _ext_loaded as ext_loaded
from .actionAngleStaeckelTriaxial_c import actionAngleStaeckelTriaxial_c, potential_in_c

# smallest focal length used: the axisymmetric limit delta1 -> 0 is approached
# as delta1^2, while the ellipsoidal coordinates degenerate at delta1 = 0
_MIN_DELTA = 1e-4
# relative step in the reference values for the derivatives with respect to these, and
# the relative width of a radial range below which it is treated as very narrow
_HREF = 3e-3
_NARROW = 1e-3
# scan for turning points: largest number of steps between a point and the
# symmetry plane, size of these, and the number of steps outward in u (~ln r)
# before an orbit is unbound
_NSCAN = 24
_SCANSTEP = numpy.pi / 2.0 / _NSCAN
# largest number of points for which all steps of a scan are done at once
_NSCANALL = 32
_NUSTEP = 400
_NZERO = 100
# amplitudes of (u,p,q) below which an oscillation can be treated as harmonic, if the
# relative error is at most _HARMONIC; largest steps in the second derivative that its
# frequency follows from, and the number of times that these can be reduced by a factor
# of four, because thin disks have structure on very small scales, until the relative
# change is below _CURVTOL or the rounding error, or increases after one below _CURVBEST
_SMALL = (1e-3, 1e-3, 1e-4)
_HARMONIC = 1e-4
_HCURV = (1e-2, 1e-2, 3e-3)
_NCURV = 12
_CURVTOL = 1e-9
_CURVBEST = 1e-3
# smallest |cos(psi)| at which the integrands of the angles are evaluated, for
# orbits without and with a large rounding error in the momentum
_MINCOS = (1e-3, 0.3)
# orders for the integrals that are not converged at the given order, the size
# of the last Legendre coefficients relative to the first at which they are (the
# relative error of the integral is about its square), and the smallest momentum
# relative to its maximum: orbits on the boundary between two classes have
# infinite periods
_ORDERS = (64, 256, 1024)
_TAIL = 1e-4
_MINMOM = 1e-6
# rounding error of the squared momentum relative to the terms it is the sum of,
# and its size relative to the squared momentum above which an oscillation with
# at most the given amplitude can also be treated as harmonic
_ROUND = 64.0 * numpy.finfo(float).eps
_NOISE = 1e-6
_NOISE_AMPL = 0.3
# angle by which orbits in the planes x=0 and y=0 are tilted: those that cross
# a focal curve are on the boundary between two orbit classes
_TILT = 1e-4
_TILTFAMILY = 1e-9
# Orbit classes from which coordinates reach the symmetry planes, as the binary number
# with digits: u at its lower end, p at its lower and at its upper end, q at its upper end;
# the other combinations do not exist in a Staeckel potential
_CLASSES = numpy.full(16, "inconsistent", dtype="<U21")
_CLASSES[0b1100] = "box"
_CLASSES[0b0110] = "short-axis tube"
_CLASSES[0b1001] = "inner long-axis tube"
_CLASSES[0b0011] = "outer long-axis tube"
# largest number of jax/torch points that are evaluated at once
_CHUNK = {"torch": 2**15, "jax": 2**18}
# smallest number of points on eager jax, which compiles every operation for each number
_NPAD = 32
# point used instead of those that are not finite: R,vR,vT,z,vz,phi,delta1,delta2
_REGULAR = (1.0, 0.0, 0.0, 0.5, 0.0, 0.5, numpy.sqrt(0.1), numpy.sqrt(0.1))


def _expand(arr, like):
    """arr, with a trailing axis if like has a quadrature axis"""
    return arr if numpy.ndim(like) == 1 else arr[:, None]


# reference values of lambda, mu, and nu for the Staeckel potential of a torus of
# actionAngleStaeckelTriaxialInverse, as fractions of the torus's extent in each
# from its lower end (for wide ranges, see _reference); for long-axis tubes, which
# rotate in q, that of nu is at the z axis
_FLAMBDA, _FMU, _FNU = 0.05, 0.3, 0.5
_NMODEL = 40
_MODELTOL = 1e-6


class actionAngleStaeckelTriaxial(actionAngle):
    """Action-angle formalism for triaxial potentials using the Staeckel approximation of Sanders & Binney (2015)

    The potential must be static and symmetric about the planes x=0, y=0, and z=0, with x the long, y the intermediate, and z the short axis. For a potential with other axes, give these with rotation=. The actions are those along the ellipsoidal coordinates (lambda,mu,nu), returned in that order. For tubes around the short axis they are the radial action, the action of the rotation around the z axis (with the sign of the rotation; not the instantaneous angular momentum, which is not conserved, but equal to it in the axisymmetric limit), and the vertical action, that is, the triaxial versions of the (jr,lz,jz) of actionAngleStaeckel:

    ====================  ======================  ======================  ======================
    Orbit class           first (jr)              second (lz)             third (jz)
    ====================  ======================  ======================  ======================
    box                   oscillation in x        oscillation in y        oscillation in z
    short-axis tube       radial                  rotation around z       oscillation in z
    inner long-axis tube  oscillation in x        radial                  rotation around x
    outer long-axis tube  radial                  oscillation in x        rotation around x
    ====================  ======================  ======================  ======================

    All actions are 1/(2 pi) times the integral over a full cycle. The radial action therefore jumps by a factor of two where a box turns into a tube.
    """

    def __init__(self, *args, **kwargs):
        """
        Initialize an actionAngleStaeckelTriaxial object.

        Parameters
        ----------
        pot : potential or a combined potential formed using addition (pot1+pot2+…) (3D)
            The potential; must be static and symmetric about the planes x=0, y=0, and z=0, or about those of the axes given by rotation.
        delta1 : float, numpy.ndarray, Quantity, or 'fit'
            Focal length of the ellipsoidal coordinate system in the (x,y) plane (Delta_1 of Sanders & Binney 2015); zero in the axisymmetric limit. An array gives each phase-space point its own. If delta1 and delta2 are both 'fit', the focal lengths are smooth functions of the orbital torus (see Notes). Not necessary for a potential that supplies its own focal lengths: a TriaxialStaeckelWrapperPotential, a triaxial PerfectEllipsoidPotential, or an axisymmetric potential of Staeckel form, also with other axes if rotation is given.
        delta2 : float, numpy.ndarray, Quantity, or 'fit'
            Focal length of the ellipsoidal coordinate system in the (y,z) plane (Delta_2 of Sanders & Binney 2015); the delta of actionAngleStaeckel in the axisymmetric limit. An array gives each phase-space point its own. Not necessary in the same cases as delta1.
        rotation : numpy.ndarray or str, optional
            Directions of the axes of the potential, for one with axes that are not (x,y,z): a rotation matrix with the unit vectors along the long, intermediate, and short axis as its rows; estimateRotationStaeckelTriaxial finds these for a given potential. If 'auto', they are those that estimateRotationStaeckelTriaxial gives for its default radius. A potential that is not symmetric about the planes of these axes is allowed, with a warning.
        Rmin, Rmax : float or Quantity, optional
            For delta1='fit' and delta2='fit': range of sizes of the orbits for which the focal lengths are fitted, as for actionAngleStaeckelTriaxialInverse. Default is 0.5 and 2.
        nR, nshape : int, optional
            For delta1='fit' and delta2='fit': numbers of sizes and shapes of the tori that are set up, as for actionAngleStaeckelTriaxialInverse. Default is 6 and 9.
        order : int, optional
            Number of points to use in the Gauss-Legendre numerical integration of the actions, frequencies, and angles. Default is 20 and the maximum is 1024. Integrals that are not converged automatically use more points; these are mainly those of orbits close to the boundary between two orbit classes.
        c : bool, optional
            If True (default), use C where the potential has an implementation in C of its value.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - The boundary between boxes and tubes depends strongly on delta1: if delta1 is too large, many short-axis tubes are taken to be boxes, especially in a potential that is close to axisymmetric. Check this for a few orbits: L_z = x v_y - y v_x of a short-axis tube never changes sign, while that of a box does.
        - delta1 and delta2 smaller than 1e-4 (in internal units) are set to 1e-4.
        - The frequencies and angles of orbits that are extremely close to the boundary between two orbit classes, where the periods diverge, can have errors larger than the usual ones, because their integrals do not converge.
        - Orbits in the planes x=0 and y=0 are moved out of these by an angle of 1e-4; in a non-axisymmetric potential, this can unbind an orbit whose velocity is within about 1e-10 of the escape velocity.
        - With rotation=, all output is that in the frame of the axes of the potential: for example, the second action of a short-axis tube is that of the rotation around the short axis, and zmax is along that axis.
        - In an axisymmetric potential, J_phi and J_z are those of actionAngleStaeckel, while J_r is only the same in a Staeckel potential: it uses the potential at the point's v, where actionAngleStaeckel uses that in the plane z = 0, and typically varies less along an orbit.
        - Outside Staeckel potentials, the transformation with constant focal lengths is not canonical, because each phase-space point is transformed in its own Staeckel approximation of the potential. With delta1='fit' and delta2='fit', each torus has one Staeckel approximation and the transformation is canonical, except at points that no fitted torus reaches, which use constant focal lengths.
        - For delta1='fit' and delta2='fit', the focal lengths are fitted for each orbit class to minimize the variation of the Hamiltonian over each orbital torus, and all points on a torus are transformed in the same Staeckel potential, as in actionAngleStaeckelTriaxialInverse. The fit for a class is done when the first point of that class is transformed; it takes up to a few minutes. Points that are not on a torus of the fit, those of orbits with sizes outside of Rmin to Rmax and some close to the boundary between orbit classes, are transformed with constant focal lengths, with a warning. orbit_class always uses these constant focal lengths. In a logarithmic halo and an NFW halo with a disk, the actions of most tubes varied 1.3 to 4 times less along orbits than for constant focal lengths, but those of boxes in the logarithmic halo varied more. With jax/torch, the fitted focal lengths carry no derivative with respect to the parameters of the potential.
        - 2026-12-21 - Started - Bovy (UofT).
        """
        actionAngle.__init__(self, ro=kwargs.get("ro", None), vo=kwargs.get("vo", None))
        if not "pot" in kwargs:
            raise OSError("Must specify pot= for actionAngleStaeckelTriaxial")
        self._pot = _check_potential_list_and_deprecate(kwargs["pot"])
        # (as given, for Orbit)
        self._rotation_arg = kwargs.get("rotation", None)
        self._rotation = _parse_rotation(self._rotation_arg, self._pot)
        self._fit = None
        if any(isinstance(kwargs.get(name), str) for name in ("delta1", "delta2")):
            self._setup_fit(kwargs)
        self._delta1, self._delta2 = (
            conversion.parse_length(kwargs.get(name, own), ro=self._ro)
            for name, own in zip(
                ("delta1", "delta2"),
                _focal_lengths_of(self._pot, self._rotation is not None),
            )
        )
        if self._delta1 is None or self._delta2 is None:
            raise OSError(
                "Must specify delta1= and delta2= for actionAngleStaeckelTriaxial, "
                "unless the potential supplies its own focal lengths (such as a "
                "TriaxialStaeckelWrapperPotential)"
            )
        self._order = _parse_order(kwargs.get("order", 20))
        # set by from_inverse
        self._model, self._family, self._warn_missing = None, None, True
        self._vectorized = _accepts_node_array(self._pot, "_evaluate")
        self._check_symmetry()
        self._c = (
            kwargs.get("c", True)
            and ext_loaded
            and _check_c(self._pot)
            and potential_in_c(self._pot)
        )
        if self._c:
            self._pot_c = (
                self._pot
                if self._rotation is None
                else _rotate(self._pot, self._rotation)
            )
        if kwargs.get("c", False) and not self._c:
            warnings.warn(
                "C module not used because potential does not have a C implementation",
                galpyWarning,
            )
        # Check the units
        self._check_consistent_units()
        return None

    def _setup_fit(self, kwargs):
        """Set up the transformation with fitted focal lengths, and replace these in
        kwargs by the constant ones for points that are not on a torus of the fit"""
        from .actionAngleStaeckelTriaxialInverse import _TriaxialRules

        if [kwargs.get(name) for name in ("delta1", "delta2")] != ["fit", "fit"]:
            raise ValueError("delta1 and delta2 can only be strings if both are 'fit'")
        rules = _TriaxialRules(
            setup_interp=True,
            **{
                key: kwargs[key]
                for key in (
                    *("pot", "delta1", "delta2", "rotation", "Rmin", "Rmax"),
                    *("nR", "nshape", "ro", "vo"),
                )
                if key in kwargs
            },
        )
        kwargs.update(delta1=rules._aA._delta1, delta2=rules._aA._delta2)
        self._fit = actionAngleStaeckelTriaxial.from_inverse(
            rules, **({"c": kwargs["c"]} if "c" in kwargs else {})
        )
        # (the warning is that of _with_fit)
        self._fit._warn_missing = False
        return None

    @untraceable_setup
    def _with_fit(self, method, args, kwargs):
        """Output of the method for fitted focal lengths, with constant ones for points
        that are not on a torus of the fit"""
        if "delta1" in kwargs or "delta2" in kwargs:
            raise TypeError(
                "delta1= and delta2= cannot be given for an instance set up with "
                "delta1='fit' and delta2='fit'"
            )
        points = self._parse(args, {"delta1": 0.0, "delta2": 0.0})[:6]
        xp = get_namespace(*points)
        if xp is not numpy:
            return self._bk_with_fit(xp, method, points, kwargs)
        args = numpy.broadcast_arrays(
            *(numpy.atleast_1d(numpy.asarray(a, dtype="float64")) for a in points)
        )
        out = numpy.array(getattr(self._fit, method)(*args, **kwargs))
        missing = numpy.any(numpy.isnan(out), axis=0)
        missing &= numpy.all(numpy.isfinite(args), axis=0)
        if numpy.any(missing):
            out[:, missing] = getattr(self, method)(
                *(a[missing] for a in args), _constant=True, **kwargs
            )
            self._warn_constant(missing)
        return tuple(out)

    @staticmethod
    def _warn_constant(missing):
        warnings.warn(
            f"{numpy.sum(missing)} of the {len(missing)} points are not on a torus "
            "with fitted focal lengths, so these are transformed with constant "
            "focal lengths",
            galpyWarning,
        )

    def _bk_with_fit(self, xp, method, points, kwargs):
        """_with_fit on jax/torch: under a trace, all points are also transformed
        with constant focal lengths"""
        points = xp.broadcast_arrays(
            *(xp.reshape(a * 1.0, (-1,)) for a in coerce_coords(xp, *points))
        )
        out = getattr(self._fit, method)(*points, **kwargs)
        missing = xp.any(xp.isnan(stop_gradient(xp.stack(tuple(out)))), axis=0)
        missing = missing & xp.all(
            xp.isfinite(stop_gradient(xp.stack(tuple(points)))), axis=0
        )
        constant = functools.partial(getattr(self, method), _constant=True, **kwargs)
        if not has_concrete_truth_value(xp.any(missing)):
            new = constant(*points)
        else:
            todo = as_numpy_constant(missing)
            if not numpy.any(todo):
                return tuple(out)
            # (only those points, each back at its own place)
            rows = like(points[0], numpy.flatnonzero(todo))
            new = constant(*(xp.take(a, rows, axis=0) for a in points))
            place = like(points[0], numpy.maximum(numpy.cumsum(todo) - 1, 0))
            new = [xp.take(a, place, axis=0) for a in new]
            self._warn_constant(todo)
        return tuple(xp.where(missing, n, o) for n, o in zip(new, out))

    @classmethod
    def from_inverse(cls, aAI, **kwargs):
        """
        Set up the transformation (x,v) -> (J,theta) that an actionAngleStaeckelTriaxialInverse instance inverts.

        Parameters
        ----------
        aAI : actionAngleStaeckelTriaxialInverse instance
            The inverse transformation; it supplies the potential and the focal lengths. For tori with given actions, each phase-space point is transformed in the Staeckel potential of the torus of the inverse that passes through it, also if that torus is not one of those that were set up or is one of another orbit class.
        **kwargs
            Other keywords of actionAngleStaeckelTriaxial (order=, ro=, vo=, c=; the default order is 50); C is only used to find starting points for the tori of a family, the rest of the calculation is always in Python.

        Returns
        -------
        actionAngleStaeckelTriaxial instance
            Such that aAI(J,theta) returns (x,v) for its (J,theta) at (x,v).

        Notes
        -----
        - The Staeckel potential of a torus depends on the torus, so the torus through a point is found by iteration. Points for which this does not converge, typically a few in a thousand, close to the z axis or to a boundary between orbit classes, are NaN, with a warning. Close to a boundary between orbit classes, tori of more than one Staeckel potential can pass through a point; one of the orbit class of the inverse is then preferred over one on the other side of the boundary between long-axis tubes and other orbits. For tori with given actions, there is a warning if the torus found is not of the orbit class of the inverse. Rarely, two tori of the orbit class of the inverse, each with its own Staeckel potential, pass through a point; there is no warning for this. The class of each point's torus is given by orbit_class, for example to leave out points of another class.
        - For a family of tori (setup_interp=True), the actions, frequencies, and angles are those of the family: they are found by iteration, starting from those of the Staeckel potential of the torus through each point, until the family returns the point. Points that are of another orbit class or outside the range of the family are NaN, with a warning. For the families of all orbit classes (without orbit_class for the inverse), that of the class of the point's orbit in the Staeckel approximation is tried first and then the others; less than about one in a hundred points, close to a boundary between classes, are on tori of two classes, of which one is given without a warning. EccZmaxRperiRap and orbit_class use the Staeckel potential of the torus.
        - jax and torch phase-space points, focal lengths, and parameters of the potential are supported, with first derivatives with respect to all of these, which include the change of the torus's Staeckel potential. This includes those of a family of tori (from_inverse).
        - 2026-12-22 - Written - Bovy (UofT)
        """
        for name in ("pot", "delta1", "delta2", "rotation"):
            if name in kwargs:
                raise TypeError(
                    f"{name}= cannot be given to from_inverse: the inverse supplies it"
                )
        if aAI._roSet:
            kwargs.setdefault("ro", aAI._ro)
        if aAI._voSet:
            kwargs.setdefault("vo", aAI._vo)
        kwargs.setdefault("order", 50)
        kwargs.update(
            pot=aAI._pot,
            delta1=aAI._aA._delta1,
            delta2=aAI._aA._delta2,
            rotation=aAI._rotation,
        )
        out = cls(**kwargs)
        # C is only used for the starting points for the tori of a family
        out._c_family, out._c = out._c, False
        out._model = TriaxialStaeckelWrapperPotential(
            pot=aAI._aA._pot,
            **{
                name: _MIN_DELTA if concretely_true(delta < _MIN_DELTA) else delta
                for name, delta in (("delta1", out._delta1), ("delta2", out._delta2))
            },
        )
        out._class = aAI._class
        if aAI._interp:
            out._family = aAI._family
        return out

    def _check_symmetry(self):
        """Raise an error for a potential without the required symmetry, or give a
        warning if the axes were given"""
        if param_grad_array(self._pot) is not None:
            # (no values to check under a trace)
            return None
        if "jax" in sys.modules:
            import jax

            # (concrete also in a trace of something else, like the focal lengths)
            with jax.ensure_compile_time_eval():
                return self._check_symmetry_values()
        return self._check_symmetry_values()

    def _check_symmetry_values(self):
        """_check_symmetry for a potential with concrete parameters"""
        param = _lift_param(self._pot)
        xp = get_namespace() if param is None else namespace_from_arrays((param,))
        signs = numpy.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]])
        for xyz in ([0.7, 0.4, 0.3], [2.1, 1.7, 0.9]):
            xyz = (signs * numpy.array(xyz)).T
            x, y, z = coerce_coords(xp, *xyz, device=device_of(param))
            pots = as_numpy(self._potential(x, y, z))
            later = as_numpy(self._potential(x, y, z, t=1.234))
            tol = 1e-8 * numpy.fabs(pots[0])
            static = numpy.all(numpy.fabs(later - pots) <= tol)
            if static and numpy.all(numpy.fabs(pots - pots[0]) <= tol):
                continue
            if static and self._rotation is not None:
                warnings.warn(
                    "The potential is not symmetric about the planes of the axes "
                    "given by rotation=; actionAngleStaeckelTriaxial then uses the "
                    "potential in the octant where the coordinates along all three "
                    "axes are positive",
                    galpyWarning,
                )
                break
            raise PotentialError(
                "actionAngleStaeckelTriaxial requires a static potential "
                "that is symmetric about the planes x=0, y=0, and z=0 "
                "(use rotation= for a potential with other axes)"
            )
        return None

    def _potential(self, x, y, z, t=0.0):
        """The potential at arrays of Cartesian positions along its axes"""
        xp = get_namespace(x, y, z)
        if self._rotation is not None:
            x, y, z = xp.tensordot(
                like(x, self._rotation.T), xp.stack([x, y, z]), axes=1
            )
        if xp is not numpy:
            # (off the z axis, where phi has no derivative)
            x = xp.where((x == 0.0) & (y == 0.0), 1e-150, x)
        R, phi = xp.hypot(x, y), xp.arctan2(y, x)
        if xp is not numpy:
            # (wrappers take 1D arrays)
            R1, z1, phi1 = (xp.reshape(a, (-1,)) for a in (R, z, phi))
            out = _evaluatePotentials(self._pot, R1, z1, phi=phi1, t=t)
            return xp.reshape(out, R.shape)
        # (as_numpy: a parameter of the potential may be a jax/torch array)
        if self._vectorized:
            return as_numpy(_evaluatePotentials(self._pot, R, z, phi=phi, t=t))
        return numpy.array(
            [
                as_numpy(_evaluatePotentials(self._pot, r, zz, phi=p, t=t))
                for r, zz, p in zip(R.ravel(), z.ravel(), phi.ravel())
            ]
        ).reshape(R.shape)

    def _potential_ellipsoidal(self, u, p, q, s):
        """The potential at arrays of ellipsoidal positions"""
        xp = get_namespace(u, p, q)
        lam, mu, nu = (_tau(k, x, s) for k, x in enumerate((u, p, q)))
        if "model" in s:
            tau = (xp.reshape(a, (a.shape[0], -1)) for a in (lam, mu, nu))
            return xp.reshape(s["model"]._potential_tau(*tau), lam.shape)
        Dx, d1 = (_expand(s[k], u) for k in ("Dx", "d1"))
        trig = [f(x) for x in (p, q) for f in (xp.sin, xp.cos)]
        return self._potential(
            *_position(Dx, d1, lam, mu, nu, xp.sinh(u), xp.cosh(u), *trig)
        )

    def _check_deltas(self, kwargs):
        """Check that focal lengths are only given if they can be"""
        if self._model is not None and ("delta1" in kwargs or "delta2" in kwargs):
            raise TypeError(
                "delta1= and delta2= cannot be given for an instance set up with "
                "from_inverse: the inverse supplies them"
            )

    def _parse(self, args, kwargs):
        """The phase-space points and focal lengths, in internal units"""
        if len(args) == 5 or (len(args) < 3 and args[0].phasedim() in (3, 5)):
            raise OSError(
                "Must specify phi for actionAngleStaeckelTriaxial, because the "
                "potential is not axisymmetric"
            )
        self._parse_eval_args(*args)
        coords = (
            self._eval_R,
            self._eval_vR,
            self._eval_vT,
            self._eval_z,
            self._eval_vz,
            self._eval_phi,
        )
        deltas = tuple(
            conversion.parse_length(kwargs.get(name, default), ro=self._ro)
            for name, default in (("delta1", self._delta1), ("delta2", self._delta2))
        )
        # (torch.compile takes a numpy scalar for an array)
        points = coords + tuple(
            float(d) if isinstance(d, numpy.number) else d for d in deltas
        )
        if get_namespace(*points) is numpy:
            # (an Orbit in a potential with jax/torch parameters)
            param = _lift_param(self._pot)
            if param is not None:
                points = coerce_coords(
                    namespace_from_arrays((param,)), *points, device=device_of(param)
                )
        return points

    def _using_c(self, method, args, kwargs):
        """method on numpy arrays, and thus with C, for jax/torch points whose
        values are known and that carry no derivative, back on their backend;
        None for any other input"""
        if not (self._c and kwargs.get("c", True)):
            return None
        points = self._parse(args, kwargs)
        xp = get_namespace(*points)
        if xp is numpy or not eager_memo_applies(self._pot, *points):
            return None
        ref = coerce_coords(xp, *points)[0] * 1.0
        kw = dict(zip(("delta1", "delta2"), map(as_numpy, points[6:])))
        with use("numpy", force=True):
            out = method(tuple(as_numpy(p) for p in points[:6]), {**kwargs, **kw})
        return tuple(xp.astype(like(ref, o), ref.dtype) for o in out)

    def _in_chunks(self, method, args, kwargs):
        """method, for chunks of a large number of jax/torch points (for the memory, and
        because torch's eigvalsh fails for more than 65535 matrices on a GPU)"""
        points = self._parse(args, kwargs)
        xp = get_namespace(*points)
        if xp is numpy:
            return method(args, kwargs)
        points = xp.broadcast_arrays(
            *(xp.reshape(a, (-1,)) for a in coerce_coords(xp, *points))
        )
        step, n = _CHUNK[name_of_namespace(xp)], len(points[0])
        if (
            0 < n < _NPAD
            and name_of_namespace(xp) == "jax"
            and has_concrete_truth_value(xp.all(stop_gradient(points[0]) == 0.0))
        ):
            # with points that are not finite, which are not used
            nan = lambda a: xp.broadcast_to(0.0 * a[:1] + numpy.nan, (_NPAD - n,))
            points = [xp.concat([a, nan(a)]) for a in points]
            kwargs = {**kwargs, "npoints": n}
            out = method(
                points[:6], {**kwargs, "delta1": points[6], "delta2": points[7]}
            )
            return tuple(o[:n] for o in out)
        return map_row_chunks(
            xp,
            lambda *a: method(a[:6], {**kwargs, "delta1": a[6], "delta2": a[7]}),
            points,
            step,
            recompute=len(points[0]) > step,
        )

    def _setup(self, args, kwargs, models=True):
        """The ellipsoidal coordinates, their momenta, and the functions
        G(tau) of every phase-space point (without models, not those of the tori of the
        inverse of from_inverse)"""
        points = self._parse(args, kwargs)
        xp = get_namespace(*points)
        if xp is numpy:
            R, vR, vT, z, vz, phi = numpy.broadcast_arrays(
                *(
                    numpy.atleast_1d(numpy.asarray(a, dtype="float64"))
                    for a in points[:6]
                )
            )
            points = (R, vR, vT, z, vz, phi) + tuple(
                numpy.broadcast_to(d, R.shape) for d in points[6:]
            )
        else:
            points = coerce_coords(xp, *points)
            dtype = points[0].dtype
            points = xp.broadcast_arrays(
                *(xp.reshape(xp.astype(a, xp.float64), (-1,)) for a in points)
            )
        # points that are not finite have output NaN; any orbit instead of these
        bad = ~xp.all(xp.isfinite(xp.stack(tuple(points))), axis=0)
        R, vR, vT, z, vz, phi, d1, Dy = (
            xp.where(bad, regular, a) for regular, a in zip(_REGULAR, points)
        )
        d1, Dy = (xp.where(d > _MIN_DELTA, d, _MIN_DELTA) ** 2.0 for d in (d1, Dy))
        Dx = d1 + Dy
        c, s = xp.cos(phi), xp.sin(phi)
        x = xp.stack([R * c, R * s, z])
        v = xp.stack([vR * c - vT * s, vR * s + vT * c, vz])
        if self._rotation is not None:
            rot = like(x, self._rotation)
            x, v = rot @ x, rot @ v
        # reflect to the octant x,y,z >= 0
        signs = xp.where(x < 0.0, -1.0, 1.0)
        x, v = x * signs, v * signs
        # tilt orbits in the planes y=0 and x=0 (and along z); less for the tori of a
        # family of the inverse, which come much closer to these planes
        angle = _TILT if models else _TILTFAMILY
        in_x, in_y = (
            (x[k] <= angle * xp.sum(x, axis=0))
            & (xp.abs(v[k]) <= angle * xp.sum(xp.abs(v), axis=0))
            for k in range(2)
        )

        def tilt(w):
            w1 = xp.where(in_y, angle * xp.where(in_x, w[2], w[0]), w[1])
            w0 = xp.where(in_x, angle * xp.where(in_y, w[2], w1), w[0])
            out = xp.stack([w0, w1, w[2]])
            # (a rotation: the size does not change, which can unbind an orbit)
            old, new = (xp.sum(a**2.0, axis=0) for a in (w, out))
            ratio = positive_sqrt(xp, old) / xp.sqrt(xp.where(new > 0.0, new, 1.0))
            return out * xp.where(new > 0.0, ratio, 1.0)

        x, v = tilt(x), tilt(v)
        L = [[x[i] * x[j] for j in range(3)] for i in range(3)]
        L[0][0] = L[0][0] + Dx
        L[1][1] = L[1][1] + Dy
        ev = xp.linalg.eigvalsh(
            xp.stack([xp.stack(row, axis=-1) for row in L], axis=-2)
        )
        nu, mu, lam = ev[:, 0], ev[:, 1], ev[:, 2]
        # distances to the foci: the smaller of each pair from the product of
        # the two, which keeps its relative accuracy near the symmetry planes
        if xp is numpy:
            lamx, mux = _split(lam - Dx, Dx - mu, x[0] ** 2.0 * d1 * Dx / (Dx - nu))
            muy, nuy = _split(mu - Dy, Dy - nu, x[1] ** 2.0 * d1 * Dy / (lam - Dy))
            u = numpy.arcsinh(numpy.sqrt(lamx / d1))
            p = numpy.arctan2(numpy.sqrt(muy), numpy.sqrt(mux))
            rnuy = numpy.sqrt(nuy)
        else:
            rlamx, rmux = _bk.split_roots(
                xp, lam - Dx, Dx - mu, x[0] * xp.sqrt(d1 * Dx / (Dx - nu))
            )
            rmuy, rnuy = _bk.split_roots(
                xp, mu - Dy, Dy - nu, x[1] * xp.sqrt(d1 * Dy / (lam - Dy))
            )
            u, p = xp.arcsinh(rlamx / xp.sqrt(d1)), xp.arctan2(rmuy, rmux)
            mux, muy, nuy = rmux**2.0, rmuy**2.0, rnuy**2.0
        q = xp.arctan2(x[2] * xp.sqrt(Dx * Dy / (lam * mu)), rnuy)
        s = {"Dx": Dx, "Dy": Dy, "d1": d1, "signs": signs, "coords": (u, p, q)}
        s["bad"] = bad
        if xp is not numpy:
            s["dtype"], s["npoints"] = dtype, kwargs.get("npoints", len(Dx))
        lam, mu, nu = (_tau(k, s["coords"][k], s) for k in range(3))
        # momenta v . dx/d(u,p,q)
        su, cu, sp, cp = xp.sinh(u), xp.cosh(u), xp.sin(p), xp.cos(p)
        sq, cq, rd1 = xp.sin(q), xp.cos(q), xp.sqrt(d1)
        f, g = xp.sqrt((Dx - nu) / Dx), xp.sqrt(lam * mu / Dx)
        pu = (
            v[0] * rd1 * cu * cp * f
            + v[1] * rd1 * su * sp * cq
            + v[2] * sq * g * d1 * su * cu / lam
        )
        pp = (
            -v[0] * rd1 * su * sp * f
            + v[1] * rd1 * cu * cp * cq
            + v[2] * sq * g * d1 * sp * cp / mu
        )
        pq = (
            -v[0] * rd1 * su * cp * Dy * sq * cq / (Dx * f)
            - v[1] * rd1 * cu * sp * sq
            + v[2] * cq * g
        )
        s["momenta"] = (pu, pp, pq)
        v2 = xp.sum(v**2.0, axis=0)
        # v^T (L-nu) v / 2 and the kinetic part of G(tau) at tau = Dx, Dy, and 0
        xv2 = xp.sum(x * v, axis=0) ** 2.0
        Lx2, Ly2, Lz2 = (
            (x[i] * v[j] - x[j] * v[i]) ** 2.0 for i, j in ((1, 2), (2, 0), (0, 1))
        )
        s["kinetic"] = (
            xp.stack(
                [
                    v2,
                    xv2
                    + (Dx - nu) * v[0] ** 2.0
                    + nuy * v[1] ** 2.0
                    - nu * v[2] ** 2.0,
                    d1 * Dx * v[0] ** 2.0 - Dx * Lz2 - d1 * Ly2,
                    d1 * Lx2 - Dy * Lz2 - d1 * Dy * v[1] ** 2.0,
                    Dx * Dy * v[2] ** 2.0 + Dx * Lx2 + Dy * Ly2,
                ]
            )
            / 2.0
        )
        if xp is not numpy:
            Phi0 = self._potential_ellipsoidal(*s["coords"], s)
            # v^T (L-mu) v / 2
            Kmu = xv2 + mux * v[0] ** 2.0 - muy * v[1] ** 2.0 - mu * v[2] ** 2.0
            s["rows"] = _bk.make_rows(xp, s, Phi0, Kmu / 2.0)
            if self._model is not None and models:
                s["vLv"] = xv2 + Dx * v[0] ** 2.0 + Dy * v[1] ** 2.0
                self._bk_set_models(xp, s, s["npoints"])
        elif self._model is not None and models:
            s["vLv"] = xv2 + Dx * v[0] ** 2.0 + Dy * v[1] ** 2.0
            self._set_models(s)
        elif not self._c or not kwargs.get("c", True):
            self._separate(s)
        else:
            s["points"] = self._points_c(s)
        return s

    def _points_c(self, s):
        """The input for C"""
        return numpy.vstack(
            [s[k] for k in ("coords", "momenta", "signs", "d1", "Dy", "kinetic")]
        ).T

    def _set_models(self, s):
        """Give each point the Staeckel potential of the torus of the inverse that
        passes through it (see from_inverse)"""
        # First with q0 that of the class of the inverse; if this ends at a torus
        # that is not of a class with this q0, with that of the class of each
        # iteration (but not if it does not end: the point can be on a torus of the
        # inverse and also on one of another class, which is then not the answer)
        # (always the latter if the tori of the inverse are of different classes)
        ref, change = self._iterate_reference(
            s, None if self._class is None else "long-axis" in self._class
        )
        redo = numpy.flatnonzero(~numpy.isfinite(change))
        if len(redo) > 0:
            ref[:, redo], change[redo] = self._iterate_reference(_take(s, redo))
        s["model"] = self._with_reference(ref)
        self._separate_model(s)
        # (the turning points of a very small libration are less precise)
        lost = (change > _MODELTOL) & ~s["bad"]
        s["bad"] = s["bad"] | lost
        self._warn_lost(lost)
        if self._family is None and self._class is not None:
            # (also used for the integrals)
            s["limits"] = self._limits(s)
            self._warn_class(self._classes(s["limits"]), s["bad"])
        return None

    def _warn_lost(self, lost):
        if numpy.any(lost) and self._warn_missing:
            warnings.warn(
                f"No torus of the inverse was found through {numpy.sum(lost)} of "
                f"the {len(lost)} points, for which the output is NaN",
                galpyWarning,
            )

    def _warn_class(self, classes, bad):
        other = numpy.sum((classes != self._class) & ~bad)
        if other > 0:
            warnings.warn(
                f"The tori found through {other} of the {len(classes)} points are "
                f"not of the orbit class of the inverse ({self._class}); "
                "orbit_class gives their class",
                galpyWarning,
            )

    def _bk_set_models(self, xp, s, n):
        """_set_models on jax/torch, where the first n points are not padding"""
        scan = (_SCANSTEP, _NSCAN, _NUSTEP)
        models = _bk_model().Models(
            xp, self._model, scan, _reference, (_NMODEL, 1e-10, _MODELTOL)
        )
        start = _bk.limits(
            xp,
            functools.partial(_bk.momentum2, self._potential, _position),
            s["rows"],
            *scan,
            strict=False,
        )
        ref, change = models.solve(
            s, start, None if self._class is None else "long-axis" in self._class
        )
        lost = ~(change <= _MODELTOL)
        s["model"], s["rows"], s["limits"] = models.finish(
            s, ref, lost, (param_grad_array(self._pot), self._delta1, self._delta2)
        )
        lost = lost & ~s["bad"]
        s["bad"] = s["bad"] | lost
        if has_concrete_truth_value(xp.any(lost)):
            self._warn_lost(as_numpy_constant(lost)[:n])
            if self._class is not None:
                at = [as_numpy_constant(a).reshape((3, -1)) for a in s["limits"][2:4]]
                classes = self._classes([(0, 0, *a) for a in zip(*at)])
                self._warn_class(classes[:n], as_numpy_constant(s["bad"])[:n])
        return None

    def _iterate_reference(self, s, long_axis=None):
        """The reference points of the Staeckel potentials of the tori through the
        points, by iteration, and their last change, which is infinite for a torus
        that is not a long-axis tube or not, as long_axis if that is given"""
        n = s["kinetic"].shape[1]
        ref, change = numpy.empty((3, n)), numpy.full(n, numpy.inf)
        last, step = numpy.zeros((3, n)), numpy.ones(n)
        todo = numpy.arange(n)
        for ii in range(_NMODEL):
            sub = _take(s, todo)
            if ii > 0:
                sub["model"] = self._with_reference(ref[:, todo])
            self._separate_model(sub)
            limits = self._limits(sub)
            is_long = limits[2][3] if long_axis is None else long_axis
            new = numpy.empty((3, len(todo)))
            with numpy.errstate(divide="ignore", invalid="ignore"):
                new[0], new[1], new[2] = _reference(
                    *(numpy.array(lim[:2]) for lim in limits), is_long
                )
            # no torus for a point without a range in u or p, such as one at rest at
            # the center: stop with any valid reference point
            none = ~((new[0] > 0.0) & (new[1] > 0.0) & (new[1] < numpy.pi / 2.0))
            new[:, none] = 0.5
            if ii > 0:
                diff = new - ref[:, todo]
                change[todo] = numpy.max(numpy.fabs(diff), axis=0)
                # The step follows from how much the last one changed the
                # difference (secant method); without it some points jump back and
                # forth around their solution
                if ii > 3:
                    dd = last[:, todo] - diff
                    with numpy.errstate(divide="ignore", invalid="ignore"):
                        new_step = (
                            step[todo]
                            * numpy.sum(last[:, todo] * dd, axis=0)
                            / numpy.sum(dd**2.0, axis=0)
                        )
                    good = (new_step > 0.02) & (new_step < 5.0)
                    # (otherwise, larger steps if the difference hardly changes or
                    # grows in the same direction, and small ones if it does not)
                    same = numpy.sum(last[:, todo] * diff, axis=0) > 0.0
                    other = numpy.where(same, numpy.minimum(2.0 * step[todo], 5.0), 0.3)
                    step[todo] = numpy.where(good, new_step, other)
                last[:, todo] = diff
                # (q0 is larger than pi/4 for long-axis tubes, for which it is fixed)
                fixed = numpy.maximum(new[2], ref[2, todo]) > 1.0
                q0 = new[2]
                new = ref[:, todo] + step[todo] * diff
                # (inside the ranges of u, p, and q, for a step larger than one)
                new[0] = numpy.maximum(new[0], ref[0, todo] / 2.0)
                new[1] = numpy.clip(
                    new[1], ref[1, todo] / 2.0, (ref[1, todo] + numpy.pi / 2.0) / 2.0
                )
                new[2] = numpy.clip(new[2], ref[2, todo] / 2.0, numpy.pi / 4.0)
                new[2] = numpy.where(fixed, q0, new[2])
            # the same if rounding puts mu0 at a focus, such as very close to the center
            d1, Dy = self._model._delta1**2.0, self._model._delta2**2.0
            mu0 = Dy + d1 * numpy.sin(new[1]) ** 2.0
            none = none | ~((mu0 > Dy) & (mu0 < d1 + Dy))
            new[:, none] = 0.5
            ref[:, todo] = new
            change[todo[none]] = numpy.inf
            done = (change[todo] <= 1e-10) | none
            if long_axis is not None:
                change[todo[done & (limits[2][3] != long_axis)]] = numpy.inf
            todo = todo[~done]
            if len(todo) == 0:
                break
        return ref, change

    def _with_reference(self, ref):
        """The Staeckel potentials with reference points ref [3,n]"""
        model = copy.copy(self._model)
        model._set_reference(*ref[:, :, None])
        return model

    def _separate_model(self, s):
        """_separate in the points' Staeckel potentials, or in the approximation
        at each point if there are none yet"""
        if "model" not in s:
            return self._separate(s)
        taus = [_tau(k, s["coords"][k], s) for k in range(3)]
        v2 = 2.0 * s["kinetic"][0]
        Phi = self._potential_ellipsoidal(*s["coords"], s)
        E = v2 / 2.0 + Phi
        # the functions F at the point and that of nu at nu=0
        F = [self._model_F(k, tau, s) for k, tau in enumerate(taus)]
        zero = numpy.zeros_like(E)
        Fzero = self._model_F(2, zero, s)
        Phi_zero = s["model"]._potential_tau(
            *(tau[:, None] for tau in (*taus[:2], zero))
        )[:, 0]
        s["G"] = []
        for k, G0 in enumerate(self._G0(s)):
            # tau at the point, the coordinate m whose reference is that of the
            # point, and the third coordinate n, whose reference is nu=0, which
            # keeps the precision near the foci, or mu
            km, kn = ((1, 2), (0, 2), (0, 1))[k]
            tau0, m, n = taus[k], taus[km], taus[kn]
            ref, Fref, Phi0 = (n, F[kn], Phi) if k == 2 else (zero, Fzero, Phi_zero)
            # F is that of the potential up to a linear function
            far = numpy.maximum(m - ref, 1e-7 * s["Dx"])
            linear = (F[km] / far, -Fref / far)
            F0 = F[k] - linear[0] * (tau0 - ref) - linear[1] * (tau0 - m)
            a = E * (tau0 + m) - (tau0 - ref) * Phi0 - (s["vLv"] - n * v2) / 2.0
            s["G"].append((E, a, F0, tau0, m, ref, G0, *linear))
        return None

    def _set_reference_partials(self, s):
        """Set up how the points' Staeckel potentials change from torus to torus, which
        is part of the derivatives with respect to the actions"""
        nearby = _nearby_models(s["model"])
        limits, y = [], self._limits(s)
        for k in range(3):
            lo, hi, at_min, at_max = y[k]
            limits.append((_tau(k, lo, s), _tau(k, hi, s), ~at_min, ~at_max))

        def slope(k, t):
            E, a, _, _, _, _, _, *linear = s["G"][k]
            dF = s["model"]._F([k], [t[:, None]])[0][1][:, 0]
            return 2.0 * E * t - a - dF + sum(linear)

        s["dref"] = _reference_partials(
            limits,
            (s["Dx"], s["Dy"]),
            y[2][3],
            slope,
            lambda k, t: _F_partials(k, t[:, None], nearby)[..., 0],
        )
        # (no derivatives for points without a torus)
        lost = ~numpy.all(numpy.isfinite(s["dref"]), axis=(1, 2))
        s["dref"][lost] = 0.0
        s["nearby"] = nearby
        return None

    def _model_F(self, k, t, s):
        """F_k of the points' Staeckel potentials"""
        tau = t.reshape((t.shape[0], -1))
        return s["model"]._F([k], [tau], deriv=False)[0][0].reshape(t.shape)

    def _evaluate_c(self, s, mode, order):
        """The orbit class, actions, frequencies, and angles using C"""
        out, err = actionAngleStaeckelTriaxial_c(self._pot_c, s["points"], mode, order)
        if err > 0:
            raise UnboundError("Orbit seems to be unbound")
        return out.T

    def _G0(self, s):
        """G(tau) at the points, from the momenta"""
        lam, mu, nu = (_tau(k, s["coords"][k], s) for k in range(3))
        weights = (lam, -mu, s["Dx"] - nu)
        return [p**2.0 * w / 2.0 for p, w in zip(s["momenta"], weights)]

    def _separate(self, s):
        """The parameters of the three functions G(tau) of the approximation, which
        follow from the phase-space point and the potential along each coordinate at the
        point's values of the other two"""
        T, Knu, Gx, Gy, Gz = s["kinetic"]
        Phi0 = self._potential_ellipsoidal(*s["coords"], s)
        # The kinetic part of G is quadratic in tau. Between the point and a symmetry
        # plane, it is interpolated between its values there: the value at the plane
        # can be much smaller than the change from the point when a focal length is
        # small, so computing it from that change would lose it to rounding. low and
        # high are the squares that are zero at the lower and upper planes, at the
        # point; u has no upper plane and uses the slope from the point above it
        s["G"] = []
        for k, G0 in enumerate(self._G0(s)):
            size, x0 = s["Dy"] if k == 2 else s["d1"], s["coords"][k]
            low = numpy.sinh(x0) ** 2.0 if k == 0 else numpy.sin(x0) ** 2.0
            # (nothing is below a point in the lower plane)
            low = numpy.where(low > 0.0, low, 1.0)
            high = 1.0 if k == 0 else numpy.cos(x0) ** 2.0
            below = -(Gx, Gy, Gz)[k] / size / low
            above = Knu if k == 0 else (Gx, Gy)[k - 1] / size / high
            s["G"].append((T, below, above, G0 / low, G0 / high, Phi0, *s["coords"]))
        return None

    def _momentum2(self, k, x, s, rounding=False):
        """The squared momentum of u, p, or q for k = 0, 1, or 2, and optionally
        its rounding error"""
        t = _tau(k, x, s)
        G = self._G_model if "model" in s else self._G
        G, terms = G(k, x, t, s, rounding, *(_expand(arr, t) for arr in s["G"][k]))
        weight = 2.0 / (t, -t, _expand(s["Dx"], t) - t)[k]
        if not rounding:
            return weight * G
        return weight * G, _ROUND * numpy.fabs(weight) * sum(map(numpy.fabs, terms))

    def _G(self, k, x, t, s, rounding, T, below, above, Glow, Ghigh, Phi0, *coords):
        """G(tau) and, for rounding, the terms that it is the sum of. With the energy and the
        potential relative to the potential at the point and with the differences
        between coordinates from those in (u,p,q), these are not larger than G close
        to the center, where E tau^2 and the like are much larger"""
        Dx, Dy, d1 = (_expand(s[key], x) for key in ("Dx", "Dy", "d1"))
        x0 = coords[k]
        if k == 0:
            diff = d1 * numpy.sinh(x - x0) * numpy.sinh(x + x0)
        else:
            diff = (d1, Dy)[k - 1] * numpy.sin(x - x0) * numpy.sin(x + x0)
        u, p, q = (x if i == k else coords[i] for i in range(3))
        su, cu, sp, cp = numpy.sinh(u), numpy.cosh(u), numpy.sin(p), numpy.cos(p)
        sq, cq = numpy.sin(q), numpy.cos(q)
        # lambda-mu, lambda-nu, and mu-nu
        nuy = Dy * cq**2.0
        lm = d1 * (su**2.0 + cp**2.0)
        ln = d1 * cu**2.0 + nuy
        mn = d1 * sp**2.0 + nuy
        # t minus the first and second of the other two
        dm, dn = ((lm, ln), (-lm, mn), (-ln, -mn))[k]
        lam, mu, nu = Dx + d1 * su**2.0, Dy + d1 * sp**2.0, Dy * sq**2.0
        Phi = self._potential(*_position(Dx, d1, lam, mu, nu, su, cu, sp, cp, sq, cq))
        # the kinetic part, see _separate
        up = diff >= 0.0
        if k == 0:
            low = su**2.0
            high, dt = 1.0, numpy.where(up, dm, d1 * low)
        else:
            low, high = ((sp, cp), (sq, cq))[k - 1]
            low, high = low**2.0, high**2.0
            dt = (d1, Dy)[k - 1] * numpy.where(up, -high, low)
        terms = (
            diff * T * dt,
            diff * numpy.where(up, above, below),
            numpy.where(up, high * Ghigh, low * Glow),
        )
        out = sum(terms) - dm * dn * (Phi - Phi0)
        if not rounding:
            return out, None
        return out, (*terms, dm * dn * Phi, dm * dn * Phi0)

    def _G_model(self, k, x, t, s, rounding, E, a, F0, tau0, m, ref, G0, *linear):
        """_G for the points' Staeckel potentials"""
        F = self._model_F(k, t, s) - linear[0] * (t - ref) - linear[1] * (t - m)
        out = E * (t**2.0 - tau0**2.0) - a * (t - tau0) - (F - F0) + G0
        if not rounding:
            return out, None
        return out, (E * t**2.0, E * tau0**2.0, a * t, a * tau0, F, F0, G0)

    def _subset(self, k, s, indx):
        """What _momentum2 along coordinate k uses, for the points indx"""
        sub = {key: s[key][indx] for key in ("Dx", "Dy", "d1")}
        sub["G"] = {k: tuple(arr[indx] for arr in s["G"][k])}
        if "model" in s:
            sub["model"] = s["model"]._select(indx)
        if "nearby" in s:
            sub["dref"] = s["dref"][indx]
            sub["nearby"] = [
                [(near._select(indx), w[indx]) for near, w in models]
                for models in s["nearby"]
            ]
        return sub

    def _limits(self, s):
        """The range of each coordinate in the octant and whether it reaches
        the symmetry planes: [(qmin, qmax, at_min, at_max) for u, p, q]"""
        if "limits" in s:
            return s["limits"]
        at_once = self._vectorized and len(s["Dx"]) <= _NSCANALL
        out = []
        for k in range(3):

            def func(x, todo, k=k):
                """The squared momentum at x for the points todo, 0 for others"""
                if numpy.all(todo):
                    return self._momentum2(k, x, s)
                out, indx = numpy.zeros(x.shape), numpy.flatnonzero(todo)
                if len(indx) > 0:
                    out[indx] = self._momentum2(k, x[indx], self._subset(k, s, indx))
                return out

            x0 = s["coords"][k]
            qmin, at_min = _turning_point(func, x0, numpy.zeros_like(x0), at_once)
            if k == 0:
                far = x0 + _SCANSTEP
                inside = numpy.ones(x0.shape, dtype=bool)
                for _ in range(_NUSTEP):
                    inside = inside & (func(far, inside) >= 0.0)
                    if not numpy.any(inside):
                        break
                    far = numpy.where(inside, far + _SCANSTEP, far)
                else:
                    if self._model is None:
                        raise UnboundError("Orbit seems to be unbound")
                    # (in the potential of a torus that is not that of the point)
                    s["bad"] = s.get("bad", False) | inside
            else:
                far = numpy.full_like(x0, numpy.pi / 2.0)
            near = numpy.maximum(x0, far - _SCANSTEP) if k == 0 else x0
            qmax, at_max = _turning_point(func, near, far, at_once)
            out.append((qmin, qmax, at_min, at_max & (k > 0)))
        return out

    def _bk_momentum2(self, x, rows, **kwargs):
        """_momentum2 on jax/torch, for the rows of all three coordinates"""
        return _bk.momentum2(self._potential, _position, x, rows, **kwargs)

    def _bk_limits(self, xp, s):
        """_limits on jax/torch: (qmin, qmax, at_min, at_max) for the rows"""
        *out, s["bound"] = s.get("limits") or _bk.limits(
            xp,
            self._bk_momentum2,
            s["rows"],
            _SCANSTEP,
            _NSCAN,
            _NUSTEP,
            # (in the potential of a torus that is not that of the point)
            strict=self._model is None,
        )
        return out

    def _evaluate(self, *args, **kwargs):
        """
        Evaluate the actions (jr,lz,jz) = (J_lambda,J_mu,J_nu).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        delta1: float, numpy.ndarray, or Quantity, optional
            can be used to override the object-wide focal length delta1; can also be an array with length N to allow different delta1 for different phase-space points
        delta2: float, numpy.ndarray, or Quantity, optional
            same for delta2
        order: int, optional
            number of points to use in the Gauss-Legendre numerical integration of the actions
        c: bool, optional
            False to not use C for this evaluation

        Returns
        -------
        tuple
            (jr,lz,jz); see the documentation of the class for their meaning for each orbit class

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)
        """
        if self._fit is not None and not kwargs.pop("_constant", False):
            return self._with_fit("_evaluate", args, kwargs)
        return self._integrate(args, kwargs)

    def _actionsFreqs(self, *args, **kwargs):
        """
        Evaluate the actions and frequencies (jr,lz,jz,Omegar,Omegaphi,Omegaz).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        delta1, delta2, order, c: optional
            override the object-wide values, as for __call__

        Returns
        -------
        tuple
            (jr,lz,jz,Omegar,Omegaphi,Omegaz)

        Notes
        -----
        - The frequencies are those of the actions in the same order, see the documentation of the class; that of a rotation has the sign of its action.
        - 2026-12-21 - Written - Bovy (UofT)
        """
        if self._fit is not None and not kwargs.pop("_constant", False):
            return self._with_fit("_actionsFreqs", args, kwargs)
        return self._integrate(args, kwargs, freqs=True)

    def _actionsFreqsAngles(self, *args, **kwargs):
        """
        Evaluate the actions, frequencies, and angles (jr,lz,jz,Omegar,Omegaphi,Omegaz,angler,anglephi,anglez).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        delta1, delta2, order, c: optional
            override the object-wide values, as for __call__

        Returns
        -------
        tuple
            (jr,lz,jz,Omegar,Omegaphi,Omegaz,angler,anglephi,anglez)

        Notes
        -----
        - All three angles are zero where the motion along each ellipsoidal coordinate is at its origin: pericenter for a radial oscillation, the upward crossing of zero for an oscillation in x, y, or z, and the positive x (y) axis for a rotation around z (x). Each angle depends on the motion along all three coordinates, so a single angle is in general not zero where only its own coordinate is at its origin.
        - 2026-12-21 - Written - Bovy (UofT)
        """
        if self._fit is not None and not kwargs.pop("_constant", False):
            return self._with_fit("_actionsFreqsAngles", args, kwargs)
        return self._integrate(args, kwargs, freqs=True, angles=True)

    @untraceable_setup
    def _integrate(self, args, kwargs, freqs=False, angles=False):
        """The actions and, optionally, the frequencies and angles"""
        self._check_deltas(kwargs)
        out = self._using_c(
            lambda a, kw: self._integrate(a, kw, freqs=freqs, angles=angles),
            args,
            kwargs,
        )
        if out is not None:
            return out

        def integrate(args, kwargs):
            s = self._setup(args, kwargs, models=self._family is None)
            if self._family is not None:
                return self._invert_family(s, 3 * (1 + freqs + angles))
            return self._integrate_setup(s, kwargs, freqs, angles)

        return self._in_chunks(integrate, args, kwargs)

    def _limits_family(self, s):
        """The smallest and largest (u,p,q) in the approximation at each point, from
        which the search for the torus of a family starts"""
        if self._c_family:
            out, err = actionAngleStaeckelTriaxial_c(
                self._pot_c, self._points_c(s), 0, 1
            )
            # (not if any of the points is unbound in the approximation)
            if err == 0:
                return out.T[10:].reshape((2, 3, -1)).swapaxes(0, 1)
        return [lims[:2] for lims in self._limits(s)]

    def _invert_family(self, s, nout):
        """The first nout of the actions, frequencies, and angles of a family of tori of
        the inverse, from the torus of the family through each point"""
        if get_namespace(s["Dx"]) is not numpy:
            return self._bk_invert_family(s, nout)
        out = numpy.full((nout, len(s["bad"])), numpy.nan)
        todo = numpy.flatnonzero(~s["bad"])
        if len(todo) > 0:
            out[:, todo] = self._family.invert(
                [y[todo] for y in s["coords"]],
                [p[todo] for p in s["momenta"]],
                s["signs"][:, todo],
                [[lim[todo] for lim in lims] for lims in self._limits_family(s)],
                nout,
            )
        self._warn_family(numpy.isnan(out[0]))
        return tuple(out)

    def _warn_family(self, bad):
        if numpy.any(bad) and self._warn_missing:
            warnings.warn(
                f"{numpy.sum(bad)} of the {len(bad)} points are not on a torus of the "
                "family of the inverse, so the output for these is NaN",
                galpyWarning,
            )

    def _bk_invert_family(self, s, nout):
        """_invert_family on jax/torch"""
        from . import actionAngleStaeckelTriaxialFamily_backend as _bk_family

        xp = get_namespace(s["Dx"])
        lo, hi = (
            xp.reshape(stop_gradient(a), (3, -1)) for a in self._bk_limits(xp, s)[:2]
        )
        good = ~s["bad"] & s["bound"]
        y, p = (
            xp.where(good, xp.stack(tuple(s[key])), numpy.nan)
            for key in ("coords", "momenta")
        )
        family = _bk_family.families(self, self._family, s["Dx"])
        limits = [(lo[k], hi[k]) for k in range(3)]
        out = family.invert(y, p, s["signs"], limits, nout)
        bad = xp.isnan(stop_gradient(out[:, 0]))
        if has_concrete_truth_value(xp.any(bad)):
            self._warn_family(as_numpy_constant(bad)[: s["npoints"]])
        return tuple(xp.astype(out[:, k], s["dtype"]) for k in range(nout))

    def _integrate_setup(self, s, kwargs, freqs, angles):
        """_integrate for points that are set up"""
        xp = get_namespace(s["Dx"])
        order = _parse_order(kwargs.get("order", self._order))
        if "points" in s:
            mode = 1 + freqs + angles
            return _mask_bad(s, self._evaluate_c(s, mode, order)[: 3 * mode])
        if xp is not numpy:
            return self._bk_integrate(xp, s, order, freqs, angles)
        if freqs and "model" in s:
            self._set_reference_partials(s)
        sx, sy, sz = s["signs"]
        # M = d(J_lambda,J_mu,J_nu)/dI, W = d(int p dq)/dI from zero phase, for
        # G = E (tau-Dx) (tau-Dy) + I_2 (tau-Dy) + I_3
        actions, M, W = [], [], 0.0
        for k, (qmin, qmax, at_min, at_max) in enumerate(self._limits(s)):
            rot, plane = at_min & at_max, at_min | at_max
            # y = q, or pi/2-q for a libration about q = pi/2, is
            # center + ampl sin(psi), or psi for a rotation
            mirror = at_max & ~at_min
            center = numpy.where(plane, 0.0, (qmin + qmax) / 2.0)
            ampl = numpy.where(plane, qmax - qmin, (qmax - qmin) / 2.0)
            # the integrals over a half (radial) or quarter period in psi
            start = numpy.where(plane, 0.0, -numpy.pi / 2.0)
            period = numpy.where(plane, 1.0, 2.0) * numpy.pi / 2.0

            motion = {"rot": rot, "mirror": mirror, "center": center, "ampl": ampl}

            def p2(y, todo, k=k, mirror=mirror, **kw):
                y = _unmirror(y, mirror[todo])
                return self._momentum2(k, y, self._subset(k, s, todo), **kw)

            def integrals(psi1, psi2, action, k=k, motion=motion, momenta=None):
                """Increase the order for the points that are not converged; momenta
                has the squared momenta at the nodes of the first order, for the
                same phases as for the action, or is filled with these"""
                out = numpy.empty((len(psi1), 1 if action else 3))
                todo = numpy.arange(len(psi1))
                for n in (order,) + tuple(n for n in _ORDERS if n > order):
                    out[todo], converged = self._quadrature(
                        k,
                        psi1[todo],
                        psi2[todo],
                        action,
                        n,
                        {key: arr[todo] for key, arr in motion.items()},
                        self._subset(k, s, todo),
                        momenta,
                    )
                    momenta = None
                    todo = todo[~converged]
                    if len(todo) == 0:
                        break
                return out

            norm = 1.0 / period
            momenta = []
            action = (
                norm * integrals(start, start + period, True, momenta=momenta)[:, 0]
            )
            # sign of the rotation of tubes
            sense = (1.0, sx * sy, sy * sz)[k] * s["momenta"][k]
            sign = numpy.where(rot & (sense < 0.0), -1.0, 1.0)
            actions.append(sign * action)
            if not freqs:
                continue
            # Small oscillations are harmonic: p^2 = omega^2 (ampl^2-(y-center)^2)
            pc, error = p2(center, numpy.arange(len(ampl)), rounding=True)
            noise = numpy.ones_like(pc)
            numpy.divide(error, pc, out=noise, where=pc > 0.0)
            # Close to the turning points, the relative error of the momentum is
            # the noise / cos^2(psi) and evaluating it only for cos(psi) > c gives an
            # error c^3: the best c is noise^(1/5), and the error noise^(3/5)
            motion["mincos"] = numpy.clip((noise / 64.0) ** 0.2, *_MINCOS)
            small, omega = numpy.zeros(len(ampl), dtype=bool), numpy.ones(len(ampl))
            todo = numpy.flatnonzero(
                (ampl < _SMALL[k]) | ((noise > _NOISE) & (ampl < _NOISE_AMPL))
            )
            if len(todo) > 0:
                a, pc = ampl[todo], pc[todo]
                curv, anharmonic = _curvature(
                    lambda dy, indx, c=center[todo], todo=todo: p2(
                        c[indx] + dy, todo[indx]
                    ),
                    pc,
                    error[todo],
                    numpy.maximum(_HCURV[k], a / 2.0),
                )
                # The error of a harmonic oscillation goes as the amplitude squared; it
                # follows from p^2 at the center or, if small, the change in the curvature.
                # Without a libration or a momentum there is only the curvature
                with numpy.errstate(divide="ignore", invalid="ignore"):
                    ratio = -curv / 2.0 * a**2.0 / pc
                    harmonic = numpy.fabs(ratio - 1.0)
                    harmonic = numpy.where(
                        a < _SMALL[k],
                        numpy.fmin(harmonic, anharmonic * a**2.0),
                        harmonic,
                    )
                    harmonic = numpy.maximum(harmonic, 2.0 * a**2.0)
                    small[todo] = ~(
                        harmonic > numpy.maximum(noise[todo] ** 0.6, _HARMONIC)
                    ) | (pc <= 0.0)
                    # without a valid curvature (rounding), from p^2 at the center
                    omega2 = numpy.where(curv < 0.0, -curv / 2.0, pc / a**2.0)
                omega[todo] = numpy.sqrt(
                    numpy.where(small[todo] & (omega2 > 0.0), omega2, 1.0)
                )
            motion.update({"small": small, "omega": omega})
            full = integrals(start, start + period, False, momenta=momenta)
            M.append((sign * norm)[:, None] * full)
            if not angles:
                continue
            # y and its momentum at the point, outside of the octant as well
            y, mom = s["coords"][k], s["momenta"][k]
            y, mom = numpy.where(mirror, [numpy.pi / 2.0 - y, -mom], [y, mom])
            refl = numpy.where(mirror, sx, (sx, sy, sz)[k])
            y, mom = numpy.where(plane & ~rot, [refl * y, refl * mom], [y, mom])
            if k > 0:
                s1, s2 = ((sx, sy), (sy, sz))[k - 1]
                phase = sign * numpy.arctan2(s2 * numpy.sin(y), s1 * numpy.cos(y))
            else:
                phase = 0.0
            with numpy.errstate(divide="ignore", invalid="ignore"):
                psi = numpy.arcsin(numpy.clip((y - center) / ampl, -1.0, 1.0))
            psi = numpy.where(mom >= 0.0, psi, numpy.pi - psi)
            psi = numpy.where(small, numpy.arctan2(omega * (y - center), mom), psi)
            psi = numpy.where(rot, phase, psi)
            nper = numpy.floor((psi - start) / period)
            W = W + nper[:, None] * full + integrals(start + nper * period, psi, False)
        out = tuple(actions)
        if freqs:
            dIdJ = numpy.linalg.inv(numpy.transpose(M, (1, 0, 2)))
            out += tuple(dIdJ[:, 0].T)
        if angles:
            out += tuple(numpy.einsum("ni,nij->jn", W, dIdJ) % (2.0 * numpy.pi))
        return _mask_bad(s, out)

    def _bk_integrate(self, xp, s, order, freqs, angles):
        """_integrate_setup on jax/torch, for all three coordinates at once: the rows are
        those of u, of p, and of q"""
        p2, rows, (sx, sy, sz) = self._bk_momentum2, s["rows"], s["signs"]
        if "model" in s:
            p2 = functools.partial(_bk_model().momentum2, s["model"])
        qmin, qmax, at_min, at_max = self._bk_limits(xp, s)
        partials = None
        if freqs and "model" in s:
            model, at = s["model"], (qmin, qmax, at_min, at_max)
            rows = _bk_model().add_reference_partials(xp, model, rows, at)
            partials = functools.partial(_bk_model().F_partials, model)
        rot, plane = at_min & at_max, at_min | at_max
        mirror = at_max & ~at_min
        center = xp.where(plane, 0.0, (qmin + qmax) / 2.0)
        ampl = xp.where(plane, qmax - qmin, (qmax - qmin) / 2.0)
        start = xp.where(plane, 0.0, -numpy.pi / 2.0)
        period = xp.where(plane, 1.0, 2.0) * numpy.pi / 2.0
        motion = {"rot": rot, "mirror": mirror, "center": center, "ampl": ampl}
        integrals = functools.partial(
            _bk.integrals,
            xp,
            functools.partial(
                _bk.quadrature,
                p2,
                _legendre,
                tail_tol=_TAIL,
                minmom=_MINMOM,
                partials=partials,
            ),
            orders=(order,) + tuple(n for n in _ORDERS if n > order),
            rows=rows,
        )
        action = integrals(start, start + period, True, motion=motion)[:, 0] / period
        # sign of the rotation of tubes
        one = xp.ones_like(sx)
        sense = xp.concat([one, sx * sy, sy * sz]) * xp.concat(s["momenta"])
        sign = xp.where(rot & (sense < 0.0), -1.0, 1.0)
        by_coordinate = lambda a: tuple(xp.reshape(a, (3, -1))[k] for k in range(3))
        out = by_coordinate(sign * action)
        if not freqs:
            return _bk.output(xp, s, out)
        q_of = lambda y, mask: xp.where(
            mask if y.ndim == 1 else mask[:, None], numpy.pi / 2.0 - y, y
        )
        p2_y = lambda y, **kw: p2(q_of(y, mirror), rows, **kw)
        pc, error = p2_y(center, round_error=_ROUND)
        noise = stop_gradient(
            xp.where(pc > 0.0, error / xp.where(pc > 0.0, pc, 1.0), 1.0)
        )
        motion["mincos"] = xp.clip((noise / 64.0) ** 0.2, *_MINCOS)
        small_ampl, hcurv = (_bk.by_coordinate(ampl, a) for a in (_SMALL, _HCURV))
        motion["small"], motion["omega"] = _bk.harmonic(
            xp,
            p2_y,
            (ampl < small_ampl) | ((noise > _NOISE) & (ampl < _NOISE_AMPL)),
            center,
            ampl,
            pc,
            error,
            noise,
            (small_ampl, hcurv, _HARMONIC, _NCURV, _CURVTOL, _CURVBEST),
        )
        phases = start, start + period
        if angles:
            # y and its momentum at the point, outside of the octant as well
            tile = lambda a: xp.concat([a, a, a])
            y, mom = q_of(rows["x0"], mirror), xp.concat(s["momenta"])
            mom = xp.where(mirror, -mom, mom)
            refl = xp.where(
                plane & ~rot, xp.where(mirror, tile(sx), xp.concat([sx, sy, sz])), 1.0
            )
            y, mom = refl * y, refl * mom
            s1, s2 = xp.concat([one, sx, sy]), xp.concat([one, sy, sz])
            psi = xp.where(
                rot,
                sign * xp.arctan2(s2 * xp.sin(y), s1 * xp.cos(y)),
                _bk.phase(xp, p2_y, y, mom, motion),
            )
            nper = stop_gradient(xp.floor((psi - start) / period))
            # (as one integral, for the time to compile it)
            phases = (
                xp.concat([start, start + nper * period]),
                xp.concat([start + period, psi]),
            )
        full = integrals(*phases, False, motion=motion)
        if angles:
            full, part = full[: len(start)], full[len(start) :]
        M = xp.reshape((sign / period)[:, None] * full, (3, -1, 3))
        dIdJ = xp.linalg.inv(xp.permute_dims(M, (1, 0, 2)))
        out += tuple(dIdJ[:, 0, j] for j in range(3))
        if angles:
            W = xp.sum(xp.reshape(nper[:, None] * full + part, (3, -1, 3)), axis=0)
            W = xp.sum(W[:, :, None] * dIdJ, axis=1) % (2.0 * numpy.pi)
            out += tuple(W[:, j] for j in range(3))
        return _bk.output(xp, s, out)

    @untraceable_setup
    def _EccZmaxRperiRap(self, *args, **kwargs):
        """
        Evaluate the eccentricity, maximum height above the plane, peri- and apocenter in the Staeckel approximation.

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        delta1, delta2, c: optional
            override the object-wide values, as for __call__

        Returns
        -------
        tuple
            (e,zmax,rperi,rap)

        Notes
        -----
        - rperi and rap are the smallest and largest distance from the center that a non-resonant orbit reaches after a long time; for a box orbit rperi=0 and e=1.
        - 2026-12-22 - Written - Bovy (UofT)
        """
        if self._fit is not None and not kwargs.pop("_constant", False):
            return self._with_fit("_EccZmaxRperiRap", args, kwargs)
        self._check_deltas(kwargs)
        out = self._using_c(lambda a, kw: self._EccZmaxRperiRap(*a, **kw), args, kwargs)
        if out is not None:
            return out
        return self._in_chunks(self._ranges, args, kwargs)

    def _ranges(self, args, kwargs):
        """(e,zmax,rperi,rap)"""
        s = self._setup(args, kwargs)
        xp = get_namespace(s["Dx"])
        if xp is not numpy:
            limits = xp.reshape(xp.stack(self._bk_limits(xp, s)[:2]), (2, 3, -1))
        elif "points" in s:
            limits = self._evaluate_c(s, 0, 1)[10:].reshape((2, 3, -1))
        else:
            limits = numpy.array([lim[:2] for lim in self._limits(s)]).swapaxes(0, 1)
        # r^2 = lambda+mu+nu-Dx-Dy and z^2 = lambda mu nu/(Dx Dy) increase with
        # each coordinate, and orbits fill the range of all three
        u, p, q = (limits[:, k] for k in range(3))
        r2 = (
            s["d1"] * (xp.sinh(u) ** 2.0 + xp.sin(p) ** 2.0)
            + s["Dy"] * xp.sin(q) ** 2.0
        )
        root = xp.sqrt if xp is numpy else functools.partial(positive_sqrt, xp)
        rperi, rap = root(r2[0]), root(r2[1])
        lam, mu = (_tau(k, limits[1, k], s) for k in range(2))
        zmax = xp.sqrt(lam * mu / s["Dx"]) * xp.sin(q[1])
        out = ((rap - rperi) / (rap + rperi), zmax, rperi, rap)
        return _mask_bad(s, out) if xp is numpy else _bk.output(xp, s, out)

    def _quadrature(self, k, psi1, psi2, action, order, motion, s, momenta=None):
        """The integrals of the momentum (action) or of its derivatives with
        respect to E and the two other integrals between two phases with a given
        order, and whether they are converged (for momenta, see _integrate_setup)"""
        glx, glw, tail1, tail2 = _legendre(order)
        wide = lambda arr: arr[:, None]
        rot, center, ampl = (wide(motion[key]) for key in ("rot", "center", "ampl"))
        half = wide(psi2 - psi1) / 2.0
        psi = wide(psi1) + half * (1.0 + glx)
        sin, cos = numpy.sin(psi), numpy.fabs(numpy.cos(psi))
        if not action:
            # dy/p is smooth and even around the turning points, but 0/0 there:
            # evaluate it slightly away from them
            close = cos < wide(motion["mincos"])
            cos = numpy.maximum(cos, wide(motion["mincos"]))
            sin = numpy.where(close, numpy.sign(sin) * numpy.sqrt(1.0 - cos**2.0), sin)
        y = numpy.where(rot, psi, center + ampl * sin)
        cos = numpy.where(rot, 1.0, cos)
        q = _unmirror(y, motion["mirror"])
        if action or momenta is None:
            mom2 = self._momentum2(k, q, s)
        else:
            # only at the nodes that are not those of the action
            mom2, close = momenta.pop(), numpy.any(close, axis=0)
            mom2[:, close] = self._momentum2(k, q[:, close], s)
        if action:
            if momenta is not None:
                momenta.append(mom2)
            integrand = numpy.array(
                [
                    numpy.sqrt(numpy.maximum(mom2, 0.0))
                    * cos
                    * numpy.where(rot, 1.0, ampl)
                ]
            )
        else:
            tau = _tau(k, q, s)
            Dx, Dy = wide(s["Dx"]), wide(s["Dy"])
            # p/cos(psi)
            mom2 = mom2 / cos**2.0
            largest = numpy.maximum(
                numpy.amax(mom2, axis=1, keepdims=True), numpy.finfo(float).tiny
            )
            dt = (
                numpy.where(
                    wide(motion["small"]),
                    1.0 / wide(motion["omega"]),
                    numpy.where(rot, 1.0, ampl)
                    / numpy.sqrt(numpy.maximum(mom2, _MINMOM**2.0 * largest)),
                )
                / (tau, -tau, Dx - tau)[k]
            )
            integrand = numpy.array(
                [(tau - Dx) * (tau - Dy), tau - Dy, numpy.ones_like(tau)]
            )
            if "nearby" in s:
                # the Staeckel potential changes with the integrals
                dF = _F_partials(k, tau, s["nearby"])
                integrand = integrand - numpy.einsum("mij,iml->lij", dF, s["dref"])
            integrand = dt * integrand
        out = numpy.sum(glw * integrand, axis=-1)
        tail = numpy.fabs(numpy.sum(tail1 * integrand, axis=-1)) + numpy.fabs(
            numpy.sum(tail2 * integrand, axis=-1)
        )
        converged = numpy.all(tail <= _TAIL * numpy.fabs(out), axis=0)
        return (half * out.T, converged)

    @actionAngle_physical_input
    def orbit_class(self, *args, **kwargs):
        """
        Determine the orbit class in the Staeckel approximation.

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz,phi:
                1) floats: phase-space value for single object (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument
        delta1: float, numpy.ndarray, or Quantity, optional
            can be used to override the object-wide focal length delta1; can also be an array with length N to allow different delta1 for different phase-space points
        delta2: float, numpy.ndarray, or Quantity, optional
            same for delta2

        Returns
        -------
        numpy.ndarray
            array of 'box', 'short-axis tube', 'inner long-axis tube', or 'outer long-axis tube'; 'inconsistent' for points of which the ranges of the coordinates are not those of any class (see Notes); 'none' for points that are not finite

        Notes
        -----
        - The class is that of the point: along an orbit close to the boundary between two classes, it can change in a potential that is not a Staeckel potential.
        - In a potential that is not a Staeckel potential, the approximation treats the motion in each coordinate separately, and the ranges of the three coordinates can then be a combination that does not exist in a Staeckel potential, for example those of a box in two coordinates and those of a short-axis tube in the third. This is typically so for 2% to 13% of all points, mostly close to the boundaries between classes, and the same orbit can go in and out of this state. The class of these points is 'inconsistent'. Their actions, frequencies, and angles are still computed, but they are less accurate: in tests, the largest error of an action was typically 6% to 19% of the sum of the actions, compared to 3% to 5% for other points on the same orbits. Focal lengths that are fit to the positions along the orbit (estimateDeltaStaeckelTriaxial) often help.
        - 2026-12-21 - Written - Bovy (UofT)
        """
        self._check_deltas(kwargs)
        points = self._parse(args, kwargs)
        kwargs = {**kwargs, "delta1": points[6], "delta2": points[7]}
        # (numpy positions do not mix with jax/torch parameters outside of C)
        use_c = self._c and kwargs.get("c", True)
        if (
            not under_trace(*points)
            and not requires_backend_grad(*points)
            and param_grad_array(self._pot, any_backend=not use_c) is None
        ):
            points = tuple(as_numpy(p) for p in points)
            kwargs.update(delta1=points[6], delta2=points[7])
            with use("numpy", force=True):
                return self._orbit_class(points[:6], kwargs)
        return self._orbit_class(points[:6], kwargs)

    def _orbit_class(self, args, kwargs):
        """The classes of points whose values are known"""

        def planes(args, kwargs):
            s = self._setup(args, kwargs)
            xp = get_namespace(s["Dx"])
            reached = (xp.reshape(a, (3, -1)) for a in self._bk_limits(xp, s)[2:])
            return (*(at[k] for at in reached for k in range(3)), s["bad"])

        if get_namespace(*self._parse(args, kwargs)) is not numpy:
            *out, bad = map(as_numpy_constant, self._in_chunks(planes, args, kwargs))
            out = self._classes([(0, 0, *at) for at in zip(out[:3], out[3:])])
            return numpy.where(bad, "none", out)
        s = self._setup(args, kwargs)
        if "points" in s:
            out = _CLASSES[self._evaluate_c(s, 0, 1)[9].astype(int)]
        else:
            out = self._classes(self._limits(s))
        return numpy.where(s["bad"], "none", out)

    def _classes(self, limits):
        """The orbit classes from the ranges of the coordinates"""
        planes = (limits[0][2], limits[1][2], limits[1][3], limits[2][3])
        return _CLASSES[numpy.dot([8, 4, 2, 1], numpy.array(planes, dtype=int))]


def _bk_model():
    # (only here, because it uses the implementation of the inverse, which uses this module)
    from . import actionAngleStaeckelTriaxialModel_backend

    return actionAngleStaeckelTriaxialModel_backend


def _reference(u, p, q, long_axis):
    """The reference point (u0,p0,q0) of the Staeckel potential of a torus of
    actionAngleStaeckelTriaxialInverse, from its ranges in u, p, and q and whether
    it is a long-axis tube"""
    xp = get_namespace(u)

    def between(s2, frac):
        # The middle for a narrow range: its width goes as the square root of the action,
        # so with another fraction the energy would do so as well and the frequency
        # would diverge
        width = s2[1] - s2[0]
        frac = 0.5 + (frac - 0.5) * width / (s2[1] + s2[0])
        return xp.sqrt(s2[0] + frac * width)

    return (
        xp.arcsinh(between(xp.sinh(u) ** 2.0, _FLAMBDA)),
        xp.arcsin(between(xp.sin(p) ** 2.0, _FMU)),
        # (not exactly at the z axis, where the line of varying mu is a point)
        xp.where(
            long_axis,
            numpy.pi / 2.0 - 3e-5,
            xp.arcsin(numpy.sqrt(_FNU) * xp.sin(q[1])),
        )[()],
    )


def _focal_lengths_of(pot, rotated=False):
    """The focal lengths (delta1,delta2) that a potential supplies, or that the
    components of a combined potential all supply, if these are the same;
    (None,None) otherwise. With rotated, also those of a potential with other axes"""
    if rotated and isinstance(pot, RotateAndTiltWrapperPotential):
        return _focal_lengths_of(pot._pot, rotated)
    if rotated and hasattr(pot, "_rotated_deltas"):
        return pot._rotated_deltas
    if isinstance(pot, CompositePotential):
        deltas = [_focal_lengths_of(p, rotated) for p in pot]
        if any(d[0] is None for d in deltas) or not all(
            concretely_true(abs(a - b) <= 1e-10 * (1.0 + abs(b)))
            for d in deltas[1:]
            for a, b in zip(d, deltas[0])
        ):
            return (None, None)
        return deltas[0]
    if hasattr(pot, "_delta1"):
        return (pot._delta1, pot._delta2)
    # an axisymmetric Staeckel potential
    return (0.0, pot._delta) if hasattr(pot, "_delta") else (None, None)


def _nearby_models(model):
    """Models with slightly different reference values of lambda, mu, and nu, from which
    _F_partials gets derivatives: [(model, weight), ...] for each"""
    y0 = [
        numpy.sinh(model._u0) ** 2.0,
        numpy.sin(model._p0) ** 2.0,
        numpy.sin(model._q0) ** 2.0,
    ]
    out = []
    for m, scale in enumerate((model._delta1, model._delta1, model._delta2)):
        step = _HREF * (y0[m] if m == 0 else numpy.minimum(y0[m], 1.0 - y0[m]))
        out.append([])
        for n, weight in ((-2, 1.0), (-1, -8.0), (1, 8.0), (2, -1.0)):
            y = [y0[i] + n * step * (i == m) for i in range(3)]
            near = copy.copy(model)
            near._set_reference(
                numpy.arcsinh(numpy.sqrt(y[0])), *numpy.arcsin(numpy.sqrt(y[1:]))
            )
            out[m].append((near, weight / 12.0 / step / scale**2.0))
    return out


def _F_partials(k, tau, nearby):
    """The derivatives of F_k(tau) with respect to the reference values of lambda, mu, and
    nu, [3,*tau.shape]"""
    t = tau.reshape((tau.shape[0], -1))
    return numpy.array(
        [
            sum(w * near._F([k], [t], deriv=False)[0][0] for near, w in models)
            for models in nearby
        ]
    ).reshape((3, *tau.shape))


def _reference_partials(limits, foci, long_axis, slope, partials):
    """The derivatives of the reference values of lambda, mu, and nu of a torus (see
    _reference) with respect to its integrals (E,I2,I3), [n,3,3], when the Staeckel
    potential changes with the reference point: the turning points, where
    G = E (tau-Dx) (tau-Dy) + I2 (tau-Dy) + I3 - F vanishes, then depend on both.

    limits = [(tau_min, tau_max, whether each is a turning point) for lambda, mu, nu],
    foci = (Dx,Dy), slope(k,tau) = dG/dtau, and partials(k,tau) those of F_k"""
    Dx, Dy = foci
    n = len(limits[0][0])
    # dref = C dI + A dref
    C, A = numpy.zeros((n, 3, 3)), numpy.zeros((n, 3, 3))
    basis = lambda t: numpy.array([(t - Dx) * (t - Dy), t - Dy, numpy.ones_like(t)])

    def add(m, weight, dG, b, dF):
        # tau changes by -(b.dI - dF.dref)/dG and the reference value by weight times that
        with numpy.errstate(divide="ignore", invalid="ignore"):
            rate = numpy.where(weight == 0.0, 0.0, weight / dG)
        C[:, m] -= (rate * b).T
        A[:, m] += (rate * dF).T

    for k, frac, focus in ((0, _FLAMBDA, Dx), (1, _FMU, Dy)):
        lo, hi, turn_lo, turn_hi = limits[k]
        width, total = hi - lo, lo + hi - 2.0 * focus
        x = width / total
        # (the two turning points of a narrow range change by much more than its center)
        narrow = turn_lo & turn_hi & (x < _NARROW)
        for t, turn, sign in ((lo, turn_lo, -1.0), (hi, turn_hi, 1.0)):
            weight = 0.5 + (frac - 0.5) * (2.0 * sign * x - x**2.0)
            weight = numpy.where(turn & ~narrow, weight, 0.0)
            add(k, weight, slope(k, t), basis(t), partials(k, t))
        if numpy.any(narrow):
            t, h = total / 2.0 + focus, 1e-3 * total
            diff = lambda f: (f(t + h) - f(t - h)) / 2.0 / h
            add(
                k,
                numpy.where(narrow, 1.0, 0.0),
                diff(lambda t: slope(k, t)),
                diff(basis),
                diff(lambda t: partials(k, t)),
            )
    t = limits[2][1]
    weight = numpy.where(limits[2][3] & numpy.logical_not(long_axis), _FNU, 0.0)
    add(2, weight, slope(2, t), basis(t), partials(2, t))
    return numpy.linalg.solve(numpy.eye(3) - A, C)


def _take(s, indx):
    """The set-up of the points indx"""
    return {
        key: numpy.asarray(s[key])[..., indx]
        for key in ("Dx", "Dy", "d1", "coords", "momenta", "kinetic", "vLv")
    }


def _mask_bad(s, out):
    """Set the output to NaN for points that are not finite or that have no torus of
    the inverse"""
    return tuple(numpy.where(s["bad"], numpy.nan, o) for o in out)


def _unmirror(y, mirror):
    """q from y = q or pi/2-q"""
    return numpy.where(_expand(mirror, y), numpy.pi / 2.0 - y, y)


def _split(a, b, product):
    """a >= 0 and b >= 0 with the smaller one computed from their product"""
    a, b = numpy.maximum(a, 0.0), numpy.maximum(b, 0.0)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        ratio_a, ratio_b = product / b, product / a
    return (
        numpy.where((a >= b) | (b == 0.0), a, ratio_a),
        numpy.where((a >= b) & (a > 0.0), ratio_b, b),
    )


def _tau(k, x, s):
    """lambda(u), mu(p), or nu(q) for k = 0, 1, or 2"""
    xp = get_namespace(x)
    Dx, Dy, d1 = (_expand(s[key], x) for key in ("Dx", "Dy", "d1"))
    if k == 0:
        return Dx + d1 * xp.sinh(x) ** 2.0
    elif k == 1:
        return Dy + d1 * xp.sin(x) ** 2.0
    return Dy * xp.sin(x) ** 2.0


def _position(Dx, d1, lam, mu, nu, su, cu, sp, cp, sq, cq):
    """(x,y,z) from tau and the (hyperbolic) sines and cosines of (u,p,q), always in the
    octant x,y,z >= 0, also for a potential without the symmetry"""
    xp = get_namespace(su)
    return (
        xp.sqrt(d1 * (Dx - nu) / Dx) * xp.abs(su * cp),
        xp.sqrt(d1) * cu * xp.abs(sp * cq),
        xp.sqrt(lam * mu / Dx) * xp.abs(sq),
    )


def _parse_order(order):
    """order= as an integer, at most the largest order"""
    if not numpy.isfinite(order) or order < 1 or order != numpy.floor(order):
        raise ValueError("order= must be a positive integer")
    return int(min(order, _ORDERS[-1]))


@functools.lru_cache(maxsize=16)
def _legendre(order):
    """Nodes and weights of the Gauss-Legendre quadrature, and the weights for
    the last two Legendre coefficients of the integrand"""
    x, w = special.roots_legendre(order)
    # P_{n-1} from the weights and P_{n-2} from the recurrence with P_n = 0
    P1 = numpy.sqrt(2.0 * (1.0 - x**2.0) / w) / order
    P1[order - 2 :: -2] *= -1.0
    P2 = (2.0 * order - 1.0) / max(order - 1.0, 1.0) * x * P1
    return x, w, (2.0 * order - 1.0) * w * P1, (2.0 * order - 3.0) * w * P2


def _curvature(func, f0, error, h):
    """The second derivative of func(dy,indx) for the points indx at dy=0, where it is f0
    with a rounding error, and its relative change per dy^2. The steps start at h and
    are reduced until this only adds rounding error: the predicted one, or when the
    change in the derivative increases again (potentials can be less precise)"""

    def deriv(h, indx):
        out = 16.0 * (func(h, indx) + func(-h, indx)) - 30.0 * f0[indx]
        return (out - func(2.0 * h, indx) - func(-2.0 * h, indx)) / (12.0 * h**2.0)

    todo = numpy.arange(len(f0))
    last = deriv(h, todo)
    out, best, width = last.copy(), numpy.full(len(f0), numpy.inf), h.copy()
    for _ in range(_NCURV):
        new = deriv(h / 4.0, todo)
        size = numpy.maximum(numpy.fabs(new), numpy.fabs(last))
        change = numpy.fabs(new - last) / numpy.where(size > 0.0, size, 1.0)
        rounded = change * size <= 16.0 * error[todo] / h**2.0
        better = change < best[todo]
        done = rounded | (change < _CURVTOL) | (~better & (best[todo] < _CURVBEST))
        # (the larger step has the smaller rounding error)
        use = todo[better]
        out[use] = numpy.where(rounded, last, new)[better]
        best[use], width[use] = change[better], h[better]
        todo, last, h = todo[~done], new[~done], h[~done] / 4.0
        if len(todo) == 0:
            break
    # the error of the derivative goes as h^4, that of a harmonic oscillation as h^2
    return out, numpy.sqrt(best) / width**2.0


def _turning_point(func, x0, end, at_once=False):
    """The first zero of func (>= 0 at x0) between x0 and end: (zero, False),
    or (end, True) where there is none; at_once evaluates func at all steps of the scan
    at the same time, which is faster for a small number of points"""
    inside, outside = x0, end
    finside = func(x0, numpy.ones(x0.shape, dtype=bool))
    foutside = numpy.full(x0.shape, -1.0)
    found = numpy.zeros(x0.shape, dtype=bool)
    nscan = numpy.ceil(numpy.fabs(end - x0) / _SCANSTEP).clip(1, _NSCAN)
    if at_once:
        ii = numpy.arange(1, _NSCAN + 1)
        x = numpy.where(
            ii < nscan[:, None],
            x0[:, None] + (end - x0)[:, None] * ii / nscan[:, None],
            end[:, None],
        )
        with numpy.errstate(all="ignore"):
            fx = func(x, numpy.ones(x0.shape, dtype=bool))
        negative = (fx < 0.0) & (ii <= nscan[:, None])
        found = numpy.any(negative, axis=1)
        # the first step outside and the one before it
        rows, first = numpy.arange(len(x0)), numpy.argmax(negative, axis=1)
        outside, foutside = x[rows, first], fx[rows, first]
        inside, finside = (
            numpy.where(first > 0, arr[rows, first - 1], arr0)
            for arr, arr0 in ((x, x0), (fx, finside))
        )
    for ii in range(1, _NSCAN + 1) if not at_once else ():
        x = numpy.where(ii < nscan, x0 + (end - x0) * ii / nscan, end)
        todo = ~found & (ii <= nscan)
        fx = func(x, todo)
        new = (fx < 0.0) & todo
        outside, foutside = numpy.where(new, [x, fx], [outside, foutside])
        found = found | new
        inside, finside = numpy.where(todo & ~new, [x, fx], [inside, finside])
        if numpy.all(found | (ii >= nscan)):
            break
    # (rounding can put the point itself just outside of its range)
    solve = found & (finside > 0.0)
    if numpy.any(solve):
        zero = _find_zero(func, inside, finside, outside, foutside, solve)
        inside = numpy.where(solve, zero, inside)
    return numpy.where(found, inside, end), ~found


def _find_zero(func, a, fa, b, fb, solve):
    """The zeros of func between a and b, where it is fa and fb, for the elements
    solve, with the method of Chandrupatla (1997)"""
    todo, c, fc = solve, a, fa
    t = numpy.full(a.shape, 0.5)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        for _ in range(_NZERO):
            x = numpy.where(todo, a + t * (b - a), a)
            fx = numpy.where(todo, func(x, todo), fa)
            same = (fx > 0.0) == (fa > 0.0)
            newb = numpy.where(same, [b, fb, a, fa], [a, fa, b, fb])
            b, fb, c, fc = numpy.where(todo, newb, [b, fb, c, fc])
            a, fa = x, fx
            # half of the tolerance relative to the size of the interval
            tol = (1e-15 + 4e-16 * numpy.fabs(a)) / numpy.fabs(b - a)
            todo = todo & (fa != 0.0) & (tol <= 0.5)
            if not numpy.any(todo):
                break
            # inverse quadratic interpolation where that is safe, otherwise bisection
            xi, phi = (a - b) / (c - b), (fa - fb) / (fc - fb)
            t = numpy.where(
                (phi**2.0 < xi) & ((1.0 - phi) ** 2.0 < 1.0 - xi),
                fa / (fb - fa) * fc / (fb - fc)
                + (c - a) / (b - a) * fa / (fc - fa) * fb / (fc - fb),
                0.5,
            )
            t = numpy.clip(t, tol, 1.0 - tol)
    return numpy.where(numpy.fabs(fa) < numpy.fabs(fb), a, b)


def _parse_rotation(rotation, pot=None):
    """rotation= as an array, checking that it is a rotation matrix, or None; that of
    pot for 'auto'"""
    if rotation is None:
        return None
    if isinstance(rotation, str) and rotation == "auto" and pot is not None:
        return as_numpy(estimateRotationStaeckelTriaxial(pot))
    if isinstance(rotation, str):
        raise ValueError("rotation= must be 'auto' or a rotation matrix")
    rotation = numpy.array(as_numpy_constant(rotation), dtype="float64")
    if (
        rotation.shape != (3, 3)
        or not numpy.all(numpy.isfinite(rotation))
        or numpy.any(numpy.fabs(numpy.dot(rotation, rotation.T) - numpy.eye(3)) > 1e-8)
        or numpy.linalg.det(rotation) < 0.0
    ):
        raise ValueError("rotation= must be 'auto' or a rotation matrix")
    return rotation


def _rotate(pot, rotation):
    """The potential in the frame with the rows of rotation as its axes"""
    return RotateAndTiltWrapperPotential(pot=pot, orientation=rotation.T)


@potential_physical_input
@physical_conversion("position", pop=True)
def estimateDeltaStaeckelTriaxial(
    pot, R, z, *, phi, weight_power=0.0, delta0=1e-6, rotation=None
):
    """
    Estimate good values for the focal lengths delta1 and delta2 of actionAngleStaeckelTriaxial

    Parameters
    ----------
    pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
    R : float or numpy.ndarray
        Galactocentric cylindrical radius; the last axis runs over the positions that are fit together, for example those along an orbit
    z : float or numpy.ndarray
        vertical height
    phi : float or numpy.ndarray
        azimuth
    weight_power : float, optional
        weight the positions by r^weight_power, with r the spherical radius, in the fit; the default of 0 (equal weights) works well in general, but 1 is typically better for box orbits, because the positions close to the center otherwise dominate their fit
    delta0 : float, optional
        smallest value to return, for example for delta1 in an axisymmetric potential
    rotation : numpy.ndarray or str, optional
        directions of the axes of the potential or 'auto', as in actionAngleStaeckelTriaxial

    Returns
    -------
    numpy.ndarray
        [delta1,delta2]; for arrays R of shape [...,N], of shape [2,...]

    Notes
    -----
    - In a Staeckel potential with F = diag(delta1^2+delta2^2,delta2^2,0) and any two axes i and j, (F_i-F_j) d_i d_j Phi = -3 (x_i d_j-x_j d_i) Phi - sum_k x_k (x_i d_j-x_j d_i) d_k Phi, with the last derivatives acting on Phi only. The estimate is the least-squares solution of these equations over the three pairs of axes and all positions.
    - For an axisymmetric potential, the equation for the x and z axes is that of estimateDeltaStaeckel.
    - Using the positions along an orbit, or those of a sample of orbits of similar energy, gives much better actions than using a single position.
    - 2026-12-21 - Written - Bovy (UofT)
    """
    pot = _check_potential_list_and_deprecate(pot)
    xp = get_namespace(R, z, phi)
    param = _lift_param(pot)
    if xp is numpy and param is not None:
        xp = namespace_from_arrays((param,))
    if xp is numpy:
        R, z, phi = numpy.broadcast_arrays(*numpy.atleast_1d(R, z, phi))
    else:
        R, z, phi = coerce_coords(
            xp, R, z, phi, device=None if param is None else device_of(param)
        )
        R, z, phi = xp.broadcast_arrays(
            *(xp.reshape(a, (1,)) if a.ndim == 0 else a for a in (R, z, phi))
        )
    # The symmetry planes do not constrain the focal lengths: move off them
    x = [R * xp.cos(phi), R * xp.sin(phi), z]
    if rotation is not None:
        rotation = _parse_rotation(rotation, pot)
        pot = _rotate(pot, rotation)
        x = xp.tensordot(like(R, rotation), xp.stack(x), axes=1)
    x = [xp.where(xp.abs(xi) < 1e-4, 1e-4, xi) for xi in x]
    R, phi = xp.hypot(x[0], x[1]), xp.arctan2(x[1], x[0])
    c, s = xp.cos(phi), xp.sin(phi)
    internal = {"use_physical": False}

    # Cylindrical, then Cartesian first and second derivatives of the potential
    def evaluate(func, kw):
        if xp is not numpy:
            points = (xp.reshape(a, (-1,)) for a in (R, x[2], phi))
            tR, tz, tphi = points
            # (a constant derivative may come back as a number)
            return xp.reshape(func(pot, tR, tz, phi=tphi, **kw) + 0.0 * tR, R.shape)
        return numpy.array(
            [
                func(pot, tR, tz, phi=tphi, **kw)
                for tR, tz, tphi in zip(R.flat, x[2].flat, phi.flat)
            ]
        ).reshape(R.shape)

    fR, fz, fphi, RR, zz, Rz, pp, Rp, pz = (
        sign * evaluate(func, kw)
        for sign, func, kw in (
            (-1.0, _evaluateRforces, {}),
            (-1.0, _evaluatezforces, {}),
            (-1.0, _evaluatephitorques, {}),
            (1.0, evaluateR2derivs, internal),
            (1.0, evaluatez2derivs, internal),
            (1.0, evaluateRzderivs, internal),
            (1.0, evaluatephi2derivs, internal),
            (1.0, evaluateRphiderivs, internal),
            (1.0, evaluatephizderivs, internal),
        )
    )
    tt = fR / R + pp / R**2.0
    Rt = Rp / R - fphi / R**2.0
    grad = [c * fR - s * fphi / R, s * fR + c * fphi / R, fz]
    xy = s * c * (RR - tt) + (c**2.0 - s**2.0) * Rt
    xz, yz = c * Rz - s * pz / R, s * Rz + c * pz / R
    hess = [
        [c**2.0 * RR - 2.0 * s * c * Rt + s**2.0 * tt, xy, xz],
        [xy, s**2.0 * RR + 2.0 * s * c * Rt + c**2.0 * tt, yz],
        [xz, yz, zz],
    ]
    # Normal equations for (delta1^2,delta2^2)
    weight = (R**2.0 + x[2] ** 2.0) ** (weight_power / 2.0)
    A11 = A12 = A22 = b1 = b2 = 0.0
    for i, j, c1, c2 in ((0, 1, 1.0, 0.0), (1, 2, 0.0, 1.0), (0, 2, 1.0, 1.0)):
        rhs = -3.0 * (x[i] * grad[j] - x[j] * grad[i]) - sum(
            x[k] * (x[i] * hess[j][k] - x[j] * hess[i][k]) for k in range(3)
        )
        h2 = xp.sum(weight * hess[i][j] ** 2.0, axis=-1)
        hr = xp.sum(weight * hess[i][j] * rhs, axis=-1)
        A11, A12, A22 = A11 + c1 * h2, A12 + c1 * c2 * h2, A22 + c2 * h2
        b1, b2 = b1 + c1 * hr, b2 + c2 * hr
    det = A11 * A22 - A12**2.0
    d1, d2 = (A22 * b1 - A12 * b2) / det, (A11 * b2 - A12 * b1) / det
    # When one is negative, it is zero in the constrained solution
    d1, d2 = xp.where(d2 < 0.0, b1 / A11, d1), xp.where(d1 < 0.0, b2 / A22, d2)
    out = xp.stack([d1, d2])
    return xp.sqrt(xp.where(out < delta0**2.0, delta0**2.0, out))


def estimateRotationStaeckelTriaxial(pot, r=1.0):
    """
    Estimate the directions of the axes of a potential, for the rotation= of actionAngleStaeckelTriaxial

    Parameters
    ----------
    pot : Potential instance or a combined potential formed using addition (pot1+pot2+…)
    r : float or Quantity, optional
        spherical radius at which to find the axes

    Returns
    -------
    numpy.ndarray
        [3,3] rotation matrix with the unit vectors along the long, intermediate, and short axis as its rows

    Notes
    -----
    - The axes are the eigenvectors of the average of Phi(r n) n_i n_j over all directions n, with the potential lowest along the long axis. In a potential whose axes twist, they depend on r.
    - The result carries no derivatives with respect to the parameters of the potential.
    - When two of the axes are equivalent, as in an axisymmetric potential, those closest to the original axes are returned; the same holds for the signs of the axes.
    - 2026-12-24 - Written - Bovy (UofT)
    """
    pot = _check_potential_list_and_deprecate(pot)
    r = conversion.parse_length(r, ro=conversion.get_physical(pot)["ro"])
    cost, weight = _legendre(20)[:2]
    phi = numpy.arange(40) * numpy.pi / 20.0
    cost, phi = (a.ravel() for a in numpy.meshgrid(cost, phi, indexing="ij"))
    weight = numpy.repeat(weight, 40) / 80.0
    sint = numpy.sqrt(1.0 - cost**2.0)
    n = numpy.array([sint * numpy.cos(phi), sint * numpy.sin(phi), cost])
    axes = numpy.eye(3)
    param = _lift_param(pot)
    xp = get_namespace() if param is None else namespace_from_arrays((param,))
    r = as_numpy_constant(r)

    def evaluate(x, y, z):
        R, phi = numpy.hypot(x, y), numpy.arctan2(y, x)
        if xp is numpy:
            return numpy.array(
                [
                    _evaluatePotentials(pot, tR, tz, phi=tphi)
                    for tR, tz, tphi in zip(R, z, phi)
                ]
            )
        R, z, phi = coerce_coords(
            xp, R, z, phi, device=None if param is None else device_of(param)
        )
        return as_numpy_constant(_evaluatePotentials(pot, R, z, phi=phi))

    ends = evaluate(r * numpy.array([1.0, 2.0]), numpy.zeros(2), numpy.zeros(2))
    scale = numpy.fabs(ends[1] - ends[0])
    # Again with the directions n in the frame of the axes found, where the errors of
    # the average have the symmetry of the potential and do not affect the axes
    for _ in range(4):
        values = evaluate(*(r * numpy.dot(axes.T, n)))
        axes = _principal_axes(weight * (values - numpy.mean(values)), n, axes, scale)
    return axes if xp is numpy else xp.asarray(axes)


def _principal_axes(values, n, frame, scale):
    """The principal axes (long, intermediate, short) of values at directions n
    in frame, both as the rows of rotation matrices; scale is that of the values"""
    size, axes = numpy.linalg.eigh(numpy.dot(values * n, n.T))
    # Axes with the same eigenvalue: those closest to the original ones
    same = numpy.diff(size) < 1e-10 * scale
    if numpy.all(same):
        return numpy.eye(3)
    long_axis, _, short_axis = numpy.dot(axes.T, frame)
    if same[0]:
        long_axis = _closest_axis(short_axis, 0)
    elif same[1]:
        short_axis = _closest_axis(long_axis, 2)
    # The signs for which the axes are closest to the original ones
    long_axis, short_axis = (
        a * numpy.sign(a[k] if numpy.fabs(a[k]) > 1e-8 else a[numpy.argmax(a**2.0)])
        for a, k in ((long_axis, 0), (short_axis, 2))
    )
    return numpy.array([long_axis, numpy.cross(short_axis, long_axis), short_axis])


def _closest_axis(axis, k):
    """The unit vector perpendicular to axis closest to the original axis k, or to y
    if axis is along that"""
    for kk in (k, 1):
        out = numpy.eye(3)[kk] - axis[kk] * axis
        if numpy.sum(out**2.0) > 1e-8:
            break
    return out / numpy.sqrt(numpy.sum(out**2.0))

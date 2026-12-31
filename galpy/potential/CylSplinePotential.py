###############################################################################
#   CylSplinePotential.py: potential represented by quintic splines in (R,z)
#                          for each azimuthal harmonic. The numerical methods
#                          are explained in doc/source/notes/cylspline.rst
###############################################################################
import functools
import inspect
import warnings

import numpy
from numpy.polynomial import legendre, polynomial
from scipy import linalg
from scipy.interpolate import BSpline, PPoly

from ..backend import (
    as_numpy,
    asarray_on_device,
    device_of,
    get_namespace,
    is_backend_array,
    match_input_dtype,
)
from ..backend import use as _use_backend
from ..backend._coerce import concrete_backend_anchor, map_row_chunks
from ..backend._namespaces import (
    _has_torch_tangent,
    as_numpy_constant,
    at_least_float64,
    has_concrete_truth_value,
    name_of_namespace,
    namespace_from_arrays,
    param_grad_array,
    requires_backend_grad,
    stop_gradient,
    under_trace,
)
from ..backend.interpolate import _index_dtype, _take
from ..util import conversion, galpyWarning
from ..util.special import sph_harm_normalization
from .MultipoleExpansionPotential import MultipoleExpansionPotential, _dens_on_grid
from .Potential import (
    Potential,
    _isNonAxi,
    _normalize_requested,
    evaluateDensities,
    evaluatePotentials,
)

_K = 5  # spline degree
# The six quintic B-splines that are not zero between two nodes, as polynomials
# in the distance to the first of these, and their first two derivatives: shape
# (order of the derivative, spline, power)
_BSPLINES = PPoly.from_spline(BSpline.basis_element(numpy.arange(_K + 2.0))).c[
    ::-1, 2 * _K : _K - 1 : -1
]
_BSPLINES = numpy.stack(
    [
        numpy.pad(polynomial.polyder(_BSPLINES, nu), ((0, nu), (0, 0))).T
        for nu in range(3)
    ]
)

_MAX_MISMATCH = 0.03  # largest mismatch at the edge of the grid without a warning
_N_OUTSIDE = 5  # multipoles in the fit outside of the grid, per harmonic
_CHUNK = 20000  # points times harmonics evaluated at the same time
_FAR = 100.0  # Poisson's equation is solved out to this times the size of the grid


def _differentiated(x):
    """Whether x is a backend array through which derivatives may be taken"""
    return is_backend_array(x) and (
        under_trace(x) or requires_backend_grad(x) or _has_torch_tangent(x)
    )


def _powers(xp, x, n):
    """x^0, ..., x^(n-1) for a 1D array, shape (len(x),n), with derivatives that are finite at x=0"""
    out = [xp.ones_like(x)]
    for _ in range(n - 1):
        out.append(out[-1] * x)
    return xp.stack(out, axis=1)


def _spline_weights(xp, x, h, n, nu):
    """First of the B-splines that are not zero at x, for n nodes at 0, h, 2h, ..., and the values of all six and of their derivatives up to order nu; shapes (N,) and (N,nu+1,6)"""
    dev = device_of(x)
    y = x / h
    i = stop_gradient(xp.clip(xp.floor(y), 0.0, n - 2.0))
    table = _BSPLINES[: nu + 1] / h ** numpy.arange(nu + 1.0)[:, None, None]
    # (not matmul, whose rounding depends on the number of points)
    out = xp.einsum(
        "nk,pbk->npb", _powers(xp, y - i, _K + 1), asarray_on_device(xp, table, dev)
    )
    if xp is numpy:
        return i.astype(int), out
    return xp.astype(i, _index_dtype(xp)), out


def _spline_matrix(n, h, left, skip_first=False):
    """
    Matrix that gives the coefficients of a quintic spline from its values.

    Parameters
    ----------
    n : int
        Number of nodes, at 0, h, 2h, ....
    h : float
        Distance between the nodes.
    left : tuple of int
        Orders of the derivatives that are zero at 0.
    skip_first : bool, optional
        If True, the value at 0 is not used.

    Returns
    -------
    numpy.ndarray
        The matrix, shape (n+4, n), for splines with uniform knots, also beyond the ends.

    Notes
    -----
    - The remaining conditions are that the fifth derivative is continuous at the last two and at the first interior nodes ("not a knot").
    - 2026-12-27 - Written - Bovy (UofT)
    """
    nc = n + _K - 1
    t = h * numpy.arange(-_K, n + _K, dtype=float)
    basis = BSpline(t, numpy.eye(nc), _K)
    values = basis(h * numpy.arange(n))
    zeros = [basis(0.0, nu=nu) for nu in left]
    jump = lambda i: (basis(h * (i + 0.5), nu=_K) - basis(h * (i - 0.5), nu=_K)) * h**_K
    nleft = nc - (n - skip_first) - len(left) - 2
    notaknot = [jump(i) for i in (*range(1, nleft + 1), n - 3, n - 2)]
    M = numpy.vstack([values[int(skip_first) :], *zeros, *notaknot])
    out = numpy.zeros((nc, n))
    out[:, int(skip_first) :] = numpy.linalg.inv(M)[:, : n - skip_first]
    return out


def _azimuths(M, phi_order, phisym, nonaxi):
    """Azimuths at which to evaluate a function to obtain its first M harmonics, their weights in averages over azimuth, and the matrix that gives the cosine and sine parts of the harmonics, shape (M,2,number of azimuths)"""
    if phi_order is None:
        n = max(4 * M, 32) if nonaxi or M > 1 else 1
    else:
        n = phi_order
    if phisym and n > 1:
        n = -(-n // 4)  # intervals between 0 and pi/2
        phi, weights = numpy.pi / 2.0 * numpy.arange(n + 1) / n, numpy.ones(n + 1) / n
        weights[[0, -1]] /= 2.0
    else:
        phi, weights = 2.0 * numpy.pi * numpy.arange(n) / n, numpy.ones(n) / n
    arg = numpy.arange(M)[:, None] * phi
    transform = numpy.stack([numpy.cos(arg), numpy.sin(arg)], axis=1) * weights
    transform[1:] *= 2.0
    if phisym:
        transform[1::2] = 0.0
        transform[:, 1] = 0.0
    return phi, weights, transform


@functools.cache
def _outside_polynomials(M, step):
    """
    Terms that represent the potential outside of the grid: for harmonic m, term
    t, and x = z/r, (R/r)^m r^p Q(x) is P_l^m r^-(l+1), P_l^m r^(2-slope), or,
    for m = 0, a constant.

    Returns the coefficients of Q and of its first two derivatives, shape
    (order of the derivative, power, m, t), and p for the first and last kind.
    """
    ls = numpy.arange(M)[:, None] + step * numpy.arange(_N_OUTSIDE)
    norm = sph_harm_normalization(ls.max() + 1, M)
    Q = numpy.zeros((step * (_N_OUTSIDE - 1) + 1, M, 2 * _N_OUTSIDE + 1))
    for m, t in numpy.ndindex(ls.shape):
        l = ls[m, t]
        poly = polynomial.polyder(legendre.leg2poly([0.0] * l + [1.0]), m)
        Q[: len(poly), m, t] = (-1.0) ** m * norm[l, m] * poly
    Q[:, :, _N_OUTSIDE:-1] = Q[:, :, :_N_OUTSIDE]
    Q[0, 0, -1] = norm[0, 0]
    p = numpy.zeros(Q.shape[1:])
    p[:, :_N_OUTSIDE] = -ls - 1.0
    pad = lambda n: numpy.pad(polynomial.polyder(Q, n), ((0, n), (0, 0), (0, 0)))
    return numpy.stack([pad(n) for n in range(3)]), p


class _PoissonAxis:
    """One coordinate, x = scale sinh(u), of the splines used to solve Poisson's equation: a B-spline basis on the grid extended to _FAR times its size, at Gauss-Legendre points and at the grid"""

    def __init__(self, n, xmax, scale):
        h = numpy.arcsinh(xmax / scale) / (n - 1)
        ntot = n + int(numpy.ceil(numpy.log(_FAR) / h))
        self.max = scale * numpy.sinh(h * (ntot - 1))
        t = h * numpy.pad(numpy.arange(ntot, dtype=float), _K, mode="edge")
        basis = BSpline(t, numpy.eye(ntot + _K - 1), _K)
        s, w = numpy.polynomial.legendre.leggauss(_K)
        # The first cell is divided further, for densities with a cusp
        edges = h * numpy.concatenate(
            [[0.0], 2.0 ** numpy.arange(-8.0, 0.0), numpy.arange(1.0, ntot)]
        )
        half = numpy.diff(edges)[:, None] / 2.0
        u = (edges[:-1, None] + half * (s + 1.0)).ravel()
        self.w = (half * w).ravel()
        self.x = scale * numpy.sinh(u)
        self.jac = scale * numpy.cosh(u)
        self.tanh, self.cosh2 = numpy.tanh(u), numpy.cosh(u) ** 2
        self.B, self.dB = basis(u).T, basis(u, nu=1).T
        self.grid_B = basis(h * numpy.arange(n)).T
        self.grid_tanh = numpy.tanh(h * numpy.arange(n))
        # Averages of the knots of each basis function: good points to fit at
        u = numpy.array(
            [numpy.mean(t[i + 1 : i + _K + 1]) for i in range(len(t) - _K - 1)]
        )
        self.nodes = scale * numpy.sinh(u)
        self._collocation = basis(u)

    def fit(self, values):
        """Coefficients of the spline with these values at the nodes"""
        return numpy.linalg.solve(self._collocation, values)


class CylSplinePotential(Potential):
    r"""Class that represents any potential by splines in cylindrical coordinates.

    The potential is expanded in azimuthal harmonics

    .. math::

        \Phi(R,z,\phi) = \sum_{m=0}^{M-1} \left[\Phi^{\cos}_m(R,z)\,\cos(m\phi)+\Phi^{\sin}_m(R,z)\,\sin(m\phi)\right]\,,

    with :math:`\Phi_m(R,z) = \left(R/\sqrt{R^2+R_s^2}\right)^{p_m}\,g_m(u,v)`, where :math:`g_m` is a quintic tensor-product spline in :math:`u = \mathrm{arcsinh}(R/R_s)` and :math:`v = \mathrm{arcsinh}(|z|/z_s)`. The power :math:`p_m` is 0 for m=0, 1 for odd m, and 2 for even m, such that the potential is regular at R=0. The forces, second derivatives, and density are the exact derivatives of the potential, so they are all consistent with each other. The splines start at z=0, such that the kink that a thin disk has in the vertical derivatives of its density is represented exactly.

    Outside of the grid, each harmonic is a sum of multipoles that decline like those of the potential of a density that is zero there or that falls as a power law, fit to the potential and the forces at the edge of the grid. The potential and forces are therefore only approximately continuous at the edge, and the grid should cover the region of interest. They are only accurate if Rmax and zmax are similar, also for a thin disk; the scales Rscale and zscale give the grid its resolution near the disk.
    """

    def __init__(
        self,
        amp=1.0,
        Phi_cos=None,
        Phi_sin=None,
        Rmax=100.0,
        zmax=100.0,
        Rscale=0.1,
        zscale=0.05,
        zsym=True,
        normalize=False,
        ro=None,
        vo=None,
    ):
        r"""
        Initialize a CylSplinePotential from the values of its harmonics on a grid (use ``CylSplinePotential.from_potential`` to initialize from a potential and ``CylSplinePotential.from_density`` to initialize from a density).

        Parameters
        ----------
        amp : float, optional
            Amplitude to be applied to the potential (default: 1).
        Phi_cos : numpy.ndarray, optional
            Values of :math:`\Phi^{\cos}_m(R,z)` on the grid given by ``CylSplinePotential.grid``, shape (M,nR,nz). Default: an axisymmetric Miyamoto-Nagai disk.
        Phi_sin : numpy.ndarray, optional
            Values of :math:`\Phi^{\sin}_m(R,z)`, same shape as ``Phi_cos``. Default: zero.
        Rmax : float or Quantity, optional
            Largest R of the grid.
        zmax : float or Quantity, optional
            Largest \|z\| of the grid.
        Rscale : float or Quantity, optional
            Scale :math:`R_s`: the grid is linear in R below it and logarithmic above it.
        zscale : float or Quantity, optional
            Scale :math:`z_s`: the grid is linear in z below it and logarithmic above it.
        zsym : bool, optional
            If True, the potential is symmetric around z=0 and the grid only has z >= 0. If False, the grid is symmetric around z=0 and nz is odd.
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2026-12-27 - Written - Bovy (UofT)
        """
        Potential.__init__(self, amp=amp, ro=ro, vo=vo)
        self._Rmax, self._zmax, self._Rscale, self._zscale = (
            conversion.parse_length(x, ro=self._ro)
            for x in (Rmax, zmax, Rscale, zscale)
        )
        self._zsym = zsym
        if Phi_cos is None:
            R, z = self.grid(
                50, 50, self._Rmax, self._zmax, self._Rscale, self._zscale, zsym=zsym
            )
            Phi_cos = -1.0 / numpy.sqrt(
                R[:, None] ** 2 + (0.5 + numpy.sqrt(z**2 + 0.01)) ** 2
            )
            Phi_cos = Phi_cos[None]
        # Backend tables only when differentiating with respect to the values
        ref = next((x for x in (Phi_cos, Phi_sin) if _differentiated(x)), None)
        if ref is None:
            anchor = concrete_backend_anchor(Phi_cos, Phi_sin)
            if anchor is not None:
                self._backend_anchor = anchor
            xp, dev = numpy, None
            to_array = lambda x: numpy.asarray(as_numpy(x), dtype=float)
        else:
            xp, dev = namespace_from_arrays([ref]), device_of(ref)
            to_array = lambda x: at_least_float64(asarray_on_device(xp, x, dev) * 1.0)
        if isinstance(Phi_cos, (list, tuple)):
            Phi_cos = numpy.asarray([as_numpy(x) for x in Phi_cos])
        Phi_cos = to_array(Phi_cos)
        Phi = xp.stack(
            [
                Phi_cos,
                xp.zeros_like(Phi_cos) if Phi_sin is None else to_array(Phi_sin),
            ],
            axis=-1,
        )
        if (
            Phi.ndim != 4
            or min(Phi.shape[1:3]) < 2 * _K
            or not (zsym or Phi.shape[2] % 2)
        ):
            raise ValueError(
                "Phi_cos should have shape (M,nR,nz), with nR and nz at least "
                f"{2 * _K} and nz odd when zsym=False"
            )
        self._M = Phi.shape[0]
        finite = xp.all(xp.isfinite(Phi))
        concrete = has_concrete_truth_value(finite)
        if concrete and not finite:
            raise ValueError("The potential should be finite everywhere on the grid")
        # Drop the harmonics that are negligible (their derivatives may not be)
        if concrete and ref is None:
            big = numpy.amax(numpy.fabs(as_numpy(Phi)), axis=(1, 2, 3))
            self._M = 1 + int(numpy.flatnonzero(big > 1e-14 * big[0]).max(initial=0))
        self.isNonAxi = self._M > 1
        self._ms = numpy.arange(self._M)
        # Phi_m = tanh(u)^power g_m; not tanh(u)^m, because dividing by that
        # makes roundoff in Phi_m near R=0 large
        self._powers = numpy.where(self._ms > 0, 2 - self._ms % 2, 0)
        self._setup_splines(xp, Phi[: self._M])
        self._setup_outside(xp, Phi)
        if _normalize_requested(normalize):
            self.normalize(normalize)
        self.hasC = True
        self.hasC_dxdv = True
        self.hasC_dxdv3d = True
        self.hasC_dens = True
        return None

    @staticmethod
    def grid(
        nR=80,
        nz=80,
        Rmax=100.0,
        zmax=100.0,
        Rscale=0.1,
        zscale=0.05,
        zsym=True,
    ):
        r"""
        Return the grid in R and z on which the harmonics have to be given.

        Parameters
        ----------
        nR : int, optional
            Number of points in R.
        nz : int, optional
            Number of points in z >= 0.
        Rmax : float, optional
            Largest R of the grid.
        zmax : float, optional
            Largest \|z\| of the grid.
        Rscale : float, optional
            The grid is linear in R below this scale and logarithmic above it.
        zscale : float, optional
            The grid is linear in z below this scale and logarithmic above it.
        zsym : bool, optional
            If False, the grid in z also has the 2nz-1 points at negative z.

        Returns
        -------
        tuple
            (R,z), arrays of length nR and nz (2nz-1 when zsym is False).

        Notes
        -----
        - 2026-12-27 - Written - Bovy (UofT)
        """
        R = Rscale * numpy.sinh(numpy.linspace(0.0, numpy.arcsinh(Rmax / Rscale), nR))
        z = zscale * numpy.sinh(numpy.linspace(0.0, numpy.arcsinh(zmax / zscale), nz))
        return R, z if zsym else numpy.concatenate([-z[:0:-1], z])

    @classmethod
    def from_potential(
        cls,
        pot,
        M=None,
        nR=80,
        nz=80,
        Rmax=100.0,
        zmax=100.0,
        Rscale=0.1,
        zscale=0.05,
        zsym=True,
        phisym=False,
        phi_order=None,
        t=0.0,
        amp=1.0,
        normalize=False,
        ro=None,
        vo=None,
    ):
        r"""
        Initialize a CylSplinePotential that represents another potential.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…)
            Potential to represent. Has to be finite at the origin.
        M : int, optional
            Number of azimuthal harmonics (m=0,...,M-1). Default: 1 for an axisymmetric potential, 13 otherwise.
        nR : int, optional
            Number of grid points in R.
        nz : int, optional
            Number of grid points in z >= 0.
        Rmax : float or Quantity, optional
            Largest R of the grid.
        zmax : float or Quantity, optional
            Largest \|z\| of the grid.
        Rscale : float or Quantity, optional
            The grid is linear in R below this scale and logarithmic above it; about a third of the smallest scale length works well.
        zscale : float or Quantity, optional
            The grid is linear in z below this scale and logarithmic above it; about the smallest scale height works well.
        zsym : bool, optional
            Set to False for a potential that is not symmetric around z=0.
        phisym : bool, optional
            Whether the potential is symmetric around both x=0 and y=0, like that of a bar that is aligned with these axes. It is then only evaluated in a quarter of all azimuths and only even harmonics are computed.
        phi_order : int, optional
            Number of azimuths at which the potential is evaluated to compute the harmonics. Default: 4M, but at least 32; 1 for an axisymmetric function if M=1.
        t : float or Quantity, optional
            Time at which to evaluate the potential.
        amp : float, optional
            Amplitude to be applied to the potential (default: 1).
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default: that of ``pot``).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default: that of ``pot``).

        Returns
        -------
        CylSplinePotential

        Notes
        -----
        - 2026-12-27 - Written - Bovy (UofT)
        """
        units = conversion.get_physical(pot, include_set=True)
        ro = units["ro"] if ro is None and units["roSet"] else ro
        vo = units["vo"] if vo is None and units["voSet"] else vo
        Rmax, zmax, Rscale, zscale = (
            conversion.parse_length(x, ro=units["ro"])
            for x in (Rmax, zmax, Rscale, zscale)
        )
        t = conversion.parse_time(t, ro=units["ro"], vo=units["vo"])
        nonaxi = _isNonAxi(pot)
        if M is None:
            M = 13 if nonaxi else 1
        R, z = cls.grid(nR, nz, Rmax, zmax, Rscale, zscale, zsym=zsym)
        phi, _, transform = _azimuths(M, phi_order, phisym, nonaxi)
        coords = [x.ravel() for x in numpy.meshgrid(R, z, phi, indexing="ij")]
        func = lambda R, z, phi: evaluatePotentials(
            pot, R, z, phi=phi, t=t, use_physical=False
        )
        # Potentials can be undefined (0/0) on the axis or in the plane
        shift = lambda R, z: (
            R + 1e-6 * Rscale * (R == 0.0),
            z + 1e-6 * zscale * (z == 0.0),
        )
        ref = param_grad_array(pot)
        if phisym:
            cls._check_phisym(func, ref, Rmax)
        if ref is None:
            with _use_backend("numpy", force=True):
                Phi = cls._evaluate_func(func, *coords)
                bad = ~numpy.isfinite(Phi)
                if numpy.any(bad):
                    Rb, zb, phib = (x[bad] for x in coords)
                    Phi[bad] = cls._evaluate_func(func, *shift(Rb, zb), phib)
            xp = numpy
        else:
            # Its derivatives can be undefined there as well: always shift
            xp = namespace_from_arrays([ref])
            Phi = cls._evaluate_func(
                func, *shift(*coords[:2]), coords[2], xp, device_of(ref)
            )
        # Fourier transform in azimuth
        Phi = xp.reshape(Phi, (len(R), len(z), len(phi)))
        transform = asarray_on_device(xp, transform, device_of(Phi))
        cos, sin = (
            xp.moveaxis(xp.matmul(Phi, transform[:, cs].T), -1, 0) for cs in (0, 1)
        )
        out = cls(
            amp=amp,
            Phi_cos=cos,
            Phi_sin=sin,
            Rmax=Rmax,
            zmax=zmax,
            Rscale=Rscale,
            zscale=zscale,
            zsym=zsym,
            normalize=normalize,
            ro=ro,
            vo=vo,
        )
        return cls._anchored(
            out, param_grad_array(pot, any_backend=True) if ref is None else None
        )

    @staticmethod
    def _anchored(out, param):
        """Make out return arrays of the backend of a parameter that is not differentiated"""
        anchor = concrete_backend_anchor(param)
        if anchor is not None:
            out._backend_anchor = anchor
        return out

    @classmethod
    def from_density(
        cls,
        dens,
        M=None,
        nR=80,
        nz=80,
        Rmax=100.0,
        zmax=100.0,
        Rscale=0.1,
        zscale=0.05,
        zsym=True,
        phisym=False,
        phi_order=None,
        t=0.0,
        amp=1.0,
        normalize=False,
        ro=None,
        vo=None,
    ):
        r"""
        Initialize a CylSplinePotential from a density by solving Poisson's equation.

        Parameters
        ----------
        dens : callable or Potential
            Density function. Can take 1 arg (r), 2 args (R, z), or 3 args (R, z, phi), and a time ``t`` as a keyword argument. Can also be a galpy Potential instance or a combined potential formed using addition (pot1+pot2+…), whose density is used. Evaluated at about 500,000 points for each azimuth, so it should accept arrays.
        M : int, optional
            Number of azimuthal harmonics (m=0,...,M-1). Default: 1 for a density that does not depend on phi, 13 otherwise.
        nR : int, optional
            Number of grid points in R.
        nz : int, optional
            Number of grid points in z >= 0.
        Rmax : float or Quantity, optional
            Largest R of the grid.
        zmax : float or Quantity, optional
            Largest \|z\| of the grid.
        Rscale : float or Quantity, optional
            The grid is linear in R below this scale and logarithmic above it; about a third of the smallest scale length works well.
        zscale : float or Quantity, optional
            The grid is linear in z below this scale and logarithmic above it; about the smallest scale height works well.
        zsym : bool, optional
            Set to False for a density that is not symmetric around z=0.
        phisym : bool, optional
            Whether the density is symmetric around both x=0 and y=0, like that of a bar that is aligned with these axes. It is then only evaluated in a quarter of all azimuths and only even harmonics are computed.
        phi_order : int, optional
            Number of azimuths at which the density is evaluated to compute the harmonics. Default: 4M, but at least 32; 1 for an axisymmetric function if M=1.
        t : float or Quantity, optional
            Time at which to evaluate the density.
        amp : float, optional
            Amplitude to be applied to the potential (default: 1).
        normalize : bool or float, optional
            If True, normalize such that vc(1.,0.)=1., or, if given as a number, such that the force is this fraction of the force necessary to make vc(1.,0.)=1.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default: that of ``dens`` if it is a potential, otherwise from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default: that of ``dens`` if it is a potential, otherwise from configuration file).

        Returns
        -------
        CylSplinePotential

        Notes
        -----
        - The potential is the combination of splines that satisfies the weak form of Poisson's equation (the Galerkin method). Because the grid is logarithmic, it is cheap to do this out to 100 times Rmax and zmax, where the potential is that of a point mass.
        - The potential is zero at infinity, except for densities that decline as r^-2 or more slowly. For densities that decline as a power law, such as that of an NFW halo, the mass far outside of the grid is only included approximately, which adds a small constant to the potential.
        - 2026-12-30 - Written - Bovy (UofT)
        """
        if isinstance(dens, Potential):
            units = conversion.get_physical(dens, include_set=True)
            ro = units["ro"] if ro is None and units["roSet"] else ro
            vo = units["vo"] if vo is None and units["voSet"] else vo
            nonaxi = _isNonAxi(dens)
        else:
            dumm = Potential(ro=ro, vo=vo)
            units = {"ro": dumm._ro, "vo": dumm._vo}
            if MultipoleExpansionPotential._density_has_units(dens):
                ro, vo = units["ro"], units["vo"]
            nonaxi = len([p for p in inspect.signature(dens).parameters if p != "t"])
            nonaxi = nonaxi > 2
        Rmax, zmax, Rscale, zscale = (
            conversion.parse_length(x, ro=units["ro"])
            for x in (Rmax, zmax, Rscale, zscale)
        )
        t = conversion.parse_time(t, ro=units["ro"], vo=units["vo"])
        if isinstance(dens, Potential):
            func = lambda R, z, phi: evaluateDensities(
                dens, R, z, phi=phi, t=t, use_physical=False
            )
        else:
            parsed, has_t = MultipoleExpansionPotential._parse_density(
                dens, units["ro"], units["vo"]
            )
            func = (lambda R, z, phi: parsed(R, z, phi, t)) if has_t else parsed
        if M is None:
            M = 13 if nonaxi else 1
        with _use_backend("numpy", force=True):
            probe = func(1.0, 0.0, 0.0)
        ref = probe if _differentiated(probe) else None
        if is_backend_array(probe) and ref is None:
            # Evaluate it with its own backend, but solve the equation in numpy
            bxp, bdev, bfunc = namespace_from_arrays([probe]), device_of(probe), func

            def func(R, z, phi):
                return as_numpy(cls._evaluate_func(bfunc, R, z, phi, bxp, bdev))

        if phisym:
            cls._check_phisym(func, ref, Rmax)
        Phi = cls._solve_poisson(
            func,
            ref,
            M,
            _azimuths(M, phi_order, phisym, nonaxi),
            (nR, Rmax, Rscale),
            (nz, zmax, zscale),
            zsym,
        )
        out = cls(
            amp=amp,
            Phi_cos=Phi[0],
            Phi_sin=Phi[1],
            Rmax=Rmax,
            zmax=zmax,
            Rscale=Rscale,
            zscale=zscale,
            zsym=zsym,
            normalize=normalize,
            ro=ro,
            vo=vo,
        )
        return cls._anchored(out, probe if ref is None else None)

    @classmethod
    def _solve_poisson(cls, dens, ref, M, azimuths, Rgrid, zgrid, zsym):
        """
        Solve Poisson's equation for the harmonics of the potential.

        Parameters
        ----------
        dens : callable
            Density as a function of (R,z,phi).
        ref : backend array or None
            Value of the density, to differentiate the result with respect to its parameters. None to use numpy.
        M : int
            Number of azimuthal harmonics.
        azimuths : tuple
            Azimuths at which to evaluate the density, their weights, and the transform to harmonics, see _azimuths.
        Rgrid : tuple
            Number of points, largest value, and scale of the grid in R.
        zgrid : tuple
            Same for the grid in z >= 0.
        zsym : bool
            Whether the density is symmetric around z=0.

        Returns
        -------
        numpy.ndarray
            Harmonics on the grid, shape (2,M,nR,nz), with the cosine and sine parts along the first axis.

        Notes
        -----
        - With R and z functions of u and v only, the weak form for each harmonic is Ku c Mv + Mu c Kv = F for the coefficients c. The generalized eigenvectors of (Ku,Mu) and (Kv,Mv) solve this directly.
        - The symmetry around z=0 of the part of the potential that is even in z is the natural boundary condition; the odd part is zero there.
        - 2026-12-30 - Written - Bovy (UofT)
        """
        xp, dev = (
            (numpy, None)
            if ref is None
            else (namespace_from_arrays([ref]), device_of(ref))
        )
        const = lambda x: asarray_on_device(xp, x, dev)
        u, v = _PoissonAxis(*Rgrid), _PoissonAxis(*zgrid)
        ms = numpy.arange(M)
        powers = numpy.where(ms > 0, 2 - ms % 2, 0)
        # tanh(u)^power times the splines, and its derivative
        B = [u.tanh**p * u.B for p in range(3)]
        dB = [
            p * u.tanh ** max(p - 1, 0) / u.cosh2 * u.B + u.tanh**p * u.dB
            for p in range(3)
        ]
        # The integrals of the density times each spline, for each azimuth
        used = sorted(set(powers))
        left = const(
            numpy.stack([-4.0 * numpy.pi * B[p] * u.w * u.x * u.jac for p in used])
        )
        right = const((v.B * v.w * v.jac).T)
        coords = [x.ravel() for x in numpy.meshgrid(u.x, v.x, indexing="ij")]
        sides = (1.0,) if zsym else (1.0, -1.0)

        def integrals(phi):
            out = []
            for sign in sides:
                rho = cls._evaluate_func(
                    dens, coords[0], sign * coords[1], phi[0], xp, dev
                )
                rho = xp.reshape(rho, (len(u.x), len(v.x)))
                out.append(xp.matmul(xp.matmul(left, rho), right))
            return (xp.stack(out)[None],)

        azimuths, weights, transform = azimuths
        phis = const(azimuths)
        if ref is not None:  # (a trace of the parameters also has to roll the loop)
            phis = phis + 0.0 * stop_gradient(ref)
        (F,) = map_row_chunks(xp, integrals, (phis,), 1, recompute=True)
        F = xp.einsum("mcp,pskij->cmskij", const(transform), F)
        finite = xp.all(xp.isfinite(F))
        concrete = has_concrete_truth_value(finite)
        if concrete and not finite:
            raise ValueError("The density should be finite everywhere except at r=0")
        if ref is None:
            size = numpy.amax(numpy.fabs(as_numpy(F)), axis=(0, 3, 4, 5))
            size = size / size[0, 0]
        # The even part and, when zsym is False, the odd part of the solution
        sols = []
        for odd in range(len(sides)):
            sol = []
            for m in ms:
                if not numpy.any(transform[m]) or (
                    ref is None and size[m].max() <= 1e-13
                ):
                    sol.append(const(numpy.zeros((2, Rgrid[0], zgrid[0]))))
                    continue
                f = F[:, m, :, used.index(powers[m])]
                if not zsym:
                    f = f[:, 0] + (-1.0) ** odd * f[:, 1]
                    f = f / 2.0
                else:
                    f = f[:, 0]
                iu, iv = slice(0, -1), slice(odd, -1)
                sMu = (B[powers[m]] * numpy.sqrt(u.w * u.x * u.jac)).T
                sKu = numpy.concatenate(
                    [
                        (dB[powers[m]] * numpy.sqrt(u.w * u.x / u.jac)).T,
                        m * (B[powers[m]] * numpy.sqrt(u.w * u.jac / u.x)).T,
                    ]
                )
                sMv = (v.B * numpy.sqrt(v.w * v.jac)).T
                sKv = (v.dB * numpy.sqrt(v.w / v.jac)).T
                lu, Eu = cls._modes(sKu[:, iu], sMu[:, iu])
                lv, Ev = cls._modes(sKv[:, iv], sMv[:, iv])
                gridu = u.grid_tanh[:, None] ** powers[m] * u.grid_B.T
                Tu, Tv = gridu[:, iu] @ Eu, v.grid_B.T[:, iv] @ Ev
                green = 1.0 / (lu[:, None] + lv)
                res = xp.matmul(const(Eu.T), f[:, iu, iv])
                res = xp.matmul(res, const(Ev)) * const(green)
                res = xp.matmul(xp.matmul(const(Tu), res), const(Tv.T))
                if m == 0 and not odd:
                    # Potential of a unit point mass at the far edge
                    c = numpy.zeros((len(u.B), len(v.B)))
                    c[-1] = v.fit(-1.0 / numpy.hypot(u.max, v.nodes))
                    c[:, -1] = u.fit(-1.0 / numpy.hypot(u.nodes, v.max))
                    Kc = sKu.T @ (sKu @ c @ sMv.T) @ sMv
                    Kc += sMu.T @ (sMu @ c @ sKv.T) @ sKv
                    edge = gridu @ c @ v.grid_B
                    edge -= Tu @ (Eu.T @ Kc[iu, iv] @ Ev * green) @ Tv.T
                    # (the splines add up to 1)
                    mass = -xp.sum(f[0])
                    outer = cls._outer_potential(
                        dens, xp, dev, azimuths, weights, min(u.max, v.max)
                    )
                    first = mass * const(edge) + outer + res[0]
                    res = xp.stack([first, res[1]])
                sol.append(res)
            sols.append(xp.stack(sol, axis=1))
        if zsym:
            return sols[0]
        down = sols[0] - sols[1]
        idx = const(numpy.arange(zgrid[0] - 1, 0, -1))
        down = _take(xp, down, idx, axis=3)
        return (numpy.concatenate if xp is numpy else xp.concat)(
            [down, sols[0] + sols[1]], axis=3
        )

    @staticmethod
    def _modes(sK, sM):
        """Generalized eigenvalues and eigenvectors of (sKt sK, sMt sM), without forming these products, which would make the small eigenvalues inaccurate"""
        r = numpy.linalg.qr(sM, mode="r")
        right = linalg.solve_triangular(r, sK.T, trans="T").T
        _, sigma, Vt = numpy.linalg.svd(right, full_matrices=False)
        return sigma**2, linalg.solve_triangular(r, Vt.T)

    @classmethod
    def _outer_potential(cls, dens, xp, dev, phi, weights, r):
        """Potential near the center of the mass outside of r, for a density that declines as a power law"""
        x, w = numpy.polynomial.legendre.leggauss(20)
        w = asarray_on_device(xp, w[:, None] / 2.0 * weights, dev)
        phi, x = numpy.meshgrid(phi, x)
        # Mean density at r/2 and r
        inner, outer = (
            xp.sum(
                w
                * xp.reshape(
                    cls._evaluate_func(
                        dens,
                        s * numpy.sqrt(1.0 - x.ravel() ** 2),
                        s * x.ravel(),
                        phi.ravel(),
                        xp,
                        dev,
                    ),
                    x.shape,
                )
            )
            for s in (r / 2.0, r)
        )
        # Not for densities that are zero or that decline as r^-2 or more slowly
        good = (outer > 1e-100) & (inner > 4.01 * outer)
        inner, outer = xp.where(good, inner, 8.0), xp.where(good, outer, 1.0)
        slope = (xp.log(inner) - xp.log(outer)) / numpy.log(2.0)
        out = -4.0 * numpy.pi * outer * r**2 / (slope - 2.0)
        return xp.where(good, out, 0.0)

    @classmethod
    def _check_phisym(cls, func, ref, Rmax):
        """Raise an error if a function is not symmetric around x=0 and y=0"""
        xp, dev = (
            (numpy, None)
            if ref is None
            else (namespace_from_arrays([ref]), device_of(ref))
        )
        R = Rmax * numpy.geomspace(1e-3, 0.5, 16)
        phi = numpy.linspace(0.1, 1.4, 16)
        first, *mirrored = (
            cls._evaluate_func(func, R, 0.1 * R, p, xp, dev)
            for p in (phi, -phi, numpy.pi - phi, numpy.pi + phi)
        )
        same = xp.all(xp.abs(xp.stack(mirrored) - first) <= 1e-6 * xp.abs(first))
        if has_concrete_truth_value(same) and not same:
            raise ValueError(
                "phisym=True requires a function that is symmetric around x=0 and y=0"
            )

    @staticmethod
    def _evaluate_func(func, R, z, phi, xp=numpy, dev=None):
        """Evaluate a function at arrays of points, one by one when it does not accept arrays"""
        if xp is not numpy:
            if not is_backend_array(phi):
                phi = numpy.broadcast_to(phi, R.shape)
            elif phi.ndim == 0:
                phi = phi * xp.ones_like(asarray_on_device(xp, R, dev))
            with _use_backend(name_of_namespace(xp), force=True):
                return _dens_on_grid(xp, func, R, z, phi, dev)
        with _use_backend("numpy", force=True), numpy.errstate(all="ignore"):
            try:
                out = numpy.array(as_numpy(func(R, z, phi)), dtype=float)
            except (TypeError, ValueError):
                points = numpy.broadcast(R, z, phi)
                out = numpy.array([as_numpy(func(*x)) for x in points], dtype=float)
        return numpy.array(numpy.broadcast_to(out, R.shape))

    def _setup_splines(self, xp, Phi):
        """Compute the splines of g_m from the harmonics on the grid, shape (M,nR,nz,2)"""
        const = lambda x: asarray_on_device(xp, x, device_of(Phi))
        nR = Phi.shape[1]
        nz = Phi.shape[2] if self._zsym else (Phi.shape[2] + 1) // 2
        self._du = float(numpy.arcsinh(self._Rmax / self._Rscale) / (nR - 1))
        self._dv = float(numpy.arcsinh(self._zmax / self._zscale) / (nz - 1))
        tanhu = numpy.tanh(self._du * numpy.arange(nR))
        tanhu[0] = 1.0  # g_m(0) = 0 for m > 2, not used for m = 1 and 2
        other = _spline_matrix(nR, self._du, (1,))
        # for m = 1 and 2, g_m = Phi_m/tanh(u)^m is 0/0 at u=0, but even in u
        m12 = _spline_matrix(nR, self._du, (1, 3), skip_first=True)
        tog = const(
            numpy.stack(
                [
                    (m12 if m in (1, 2) else other) / tanhu ** self._powers[m]
                    for m in self._ms
                ]
            )
        )
        # Parts that are even and odd in z, both as a function of |z|; for zsym
        # False, the matrix that computes them from the values at all z
        if self._zsym:
            parts = [_spline_matrix(nz, self._dv, (1,)).T]
        else:
            up, down = numpy.eye(2 * nz - 1)[:, nz - 1 :], numpy.eye(2 * nz - 1)
            down = down[:, nz - 1 :: -1]
            parts = [
                (up + sign * down) / 2.0 @ _spline_matrix(nz, self._dv, left).T
                for sign, left in ((1.0, (1,)), (-1.0, (2,)))
            ]
        # shape (nR+4,nz+4,M,2)
        self._coeffs = [
            xp.moveaxis(
                xp.matmul(
                    xp.matmul(tog[:, None], xp.moveaxis(Phi, -1, 1)), const(part)
                ),
                (0, 1),
                (2, 3),
            )
            for part in parts
        ]
        return None

    def _harmonics_inside(self, xp, R, z, orders):
        """d^(dR+dz) Phi_m / dR^dR dz^dz inside of the grid, shape (len(R),M,2), for each (dR,dz) in orders"""
        asinh = xp.arcsinh if xp is numpy else xp.asinh
        sgn = xp.where(z < 0.0, -xp.ones_like(z), xp.ones_like(z))
        absz = z * sgn
        coeffs = [asarray_on_device(xp, c, device_of(R)) for c in self._coeffs]
        nu, nv = (n - _K + 1 for n in coeffs[0].shape[:2])
        u, v = asinh(R / self._Rscale), asinh(absz / self._zscale)
        # The 6 x 6 splines that are not zero at each point
        const = lambda x: asarray_on_device(xp, x, device_of(R))
        maxR, maxz = (max(o[k] for o in orders) for k in (0, 1))
        iu, wu = _spline_weights(xp, u, self._du, nu, maxR)
        iv, wv = _spline_weights(xp, v, self._dv, nv, maxz)
        rows, cols = numpy.divmod(numpy.arange((_K + 1) ** 2), _K + 1)
        index = (iu * (nv + _K - 1) + iv)[:, None] + const(rows * (nv + _K - 1) + cols)
        index = xp.reshape(index, (-1,))
        # Derivatives of g with respect to u and v, shape (len(R),dR,dz,M,2)
        g = 0.0
        for odd, c in enumerate(coeffs):
            c = _take(xp, xp.reshape(c, (-1, 2 * self._M)), index)
            c = xp.reshape(c, (len(R), _K + 1, _K + 1, 2 * self._M))
            c = xp.einsum("nqt,nstk->nqsk", wv, c)
            c = xp.einsum("nps,nqsk->npqk", wu, c)
            if maxz > 0 or odd:
                parity = numpy.arange(odd, odd + maxz + 1) % 2 == 1
                c = (
                    c
                    * xp.where(const(parity), sgn[:, None], xp.ones_like(sgn[:, None]))[
                        :, None, :, None
                    ]
                )
            g = g + c if odd else c
        g = xp.reshape(g, (len(R), maxR + 1, maxz + 1, self._M, 2))
        # Derivatives of tanh(u)^p, and those of u and v with respect to R and z
        expand = lambda x: x[:, None, None]
        p = const(self._powers[:, None].astype(float))
        du = 1.0 / xp.sqrt(R**2 + self._Rscale**2)
        dv = expand(1.0 / xp.sqrt(absz**2 + self._zscale**2))
        th = _powers(xp, R * du, 3)
        # tanh(u)^(power-k), or 1 when that power is negative
        thp = lambda k: _take(
            xp, th, const(numpy.maximum(self._powers - k, 0)), axis=1
        )[..., None]
        f, sech2 = thp(0), expand(1.0 - th[:, 2])
        du, bigR, bigz = (expand(x) for x in (du, R, z))

        def derivative(dR, dz):
            # with respect to z of g for each order in u
            if dz == 0:
                gz = lambda nu: g[:, nu, 0]
            elif dz == 1:
                gz = lambda nu: g[:, nu, 1] * dv
            else:
                gz = lambda nu: (g[:, nu, 2] - g[:, nu, 1] * bigz * dv) * dv**2
            # and with respect to R of tanh(u)^p g
            if dR == 0:
                return f * gz(0)
            df = p * thp(1) * sech2
            first = df * gz(0) + f * gz(1)
            if dR == 1:
                return first * du
            d2f = p * sech2 * ((p - 1.0) * thp(2) * sech2 - 2.0 * f)
            second = d2f * gz(0) + 2.0 * df * gz(1) + f * gz(2)
            return (second - first * bigR * du) * du**2

        return [derivative(*o) for o in orders]

    def _setup_outside(self, xp, Phi):
        """Fit the multipoles that represent the potential outside of the grid"""
        # Fit the potential and forces at points on the edge equidistant in angle
        theta = numpy.linspace(0.0, numpy.pi / 2.0, 101)
        R, z = numpy.sin(theta) / self._Rmax, numpy.cos(theta) / self._zmax
        scale = numpy.maximum(R, z)
        R, z = R / scale * self._Rmax, z / scale * self._zmax
        if not self._zsym:
            R, z = numpy.concatenate([R, R]), numpy.concatenate([z, -z])
        r = numpy.hypot(R, z)[:, None, None]
        orders = ((0, 0), (1, 0), (0, 1))
        ref = self._coeffs[0]
        const = lambda x: asarray_on_device(xp, x, device_of(ref))
        cat = numpy.concatenate if xp is numpy else xp.concat
        target = cat(
            [
                h * const(r ** sum(o))
                for o, h in zip(
                    orders, self._harmonics_inside(xp, const(R), const(z), orders)
                )
            ]
        )
        # (3 len(R),M,nterms)
        basis = lambda slope, M, xp=numpy, const=numpy.asarray: (
            numpy.concatenate if xp is numpy else xp.concat
        )(
            [
                b * const(r ** sum(o))
                for o, b in zip(
                    orders,
                    self._outside_basis(xp, const(R), const(z), orders, slope, M),
                )
            ]
        )
        # The slope is that for which the axisymmetric part fits best; the steps
        # avoid slopes of exactly 2 and 3, where two of the terms are the same. It
        # is constant in derivatives, which are then closer to those of the
        # potential that the splines represent
        host = not under_trace(target)
        if host:
            lib, to_lib, values = numpy, numpy.asarray, as_numpy_constant(target)
            pinv = lambda A: numpy.linalg.pinv(A, 1e-13)
        else:
            lib, to_lib, values = xp, const, stop_gradient(target)
            pinv = lambda A: xp.linalg.pinv(A, rtol=1e-13)

        def error(slope):
            A = basis(slope, 1, lib, to_lib)[:, 0]
            return lib.sum((A @ (pinv(A) @ values[:, 0]) - values[:, 0]) ** 2.0)

        slopes = to_lib(numpy.linspace(0.55, 5.95, 28))
        for step in (0.047, 0.0097, None):
            errors = lib.stack([error(slope) for slope in slopes])
            i = lib.clip(lib.argmin(errors), 1, len(slopes) - 2)
            self._slope = _take(lib, slopes, i)
            if step is not None:
                slopes = self._slope + to_lib(step * numpy.arange(-4.0, 5.0))
        # Minimum of the parabola through the last three
        lo, mid, hi = (_take(lib, errors, i + k) for k in (-1, 0, 1))
        curv = lo - 2.0 * mid + hi
        ok = curv > 0.0
        shift = (lo - hi) / lib.where(ok, curv, lib.ones_like(curv)) / 2.0
        shift = lib.where(ok, lib.clip(shift, -1.0, 1.0), lib.zeros_like(shift))
        self._slope = self._slope + 0.0097 * shift
        A = basis(self._slope, self._M, lib, to_lib)
        # shape (M,nterms,2)
        self._outside_coeffs = xp.stack(
            [xp.matmul(const(pinv(A[:, m])), target[:, m]) for m in range(self._M)]
        )
        if host:
            self._check_outside(A, values, as_numpy_constant(Phi))
        return None

    def _check_outside(self, A, target, Phi):
        """Warn when the potential outside of the grid does not match that inside"""
        # Mismatch of the potential and of r times the forces at the edge
        mismatch = numpy.einsum(
            "nmt,mtk->nmk", A, as_numpy_constant(self._outside_coeffs)
        )
        largest = max(numpy.amax(numpy.fabs(Phi)), 1e-300)
        mismatch = numpy.amax(numpy.fabs(mismatch - target)) / largest
        if mismatch > _MAX_MISMATCH:
            warnings.warn(
                "The potential of CylSplinePotential outside of its grid differs by "
                f"{100.0 * mismatch:.0f}% of its largest value from that inside at the "
                "edge of the grid; this happens when zmax is much smaller than Rmax or "
                "the other way around: use a larger grid",
                galpyWarning,
            )
        return None

    def _outside_basis(self, xp, R, z, orders, slope, M):
        """
        Derivatives of the terms that represent the first M harmonics outside of
        the grid, shape (len(R),M,nterms), for each (dR,dz) in orders.

        See _outside_polynomials: each term is R^m r^a Q(x) with x = z/r, and its
        derivatives have the same form.
        """
        const = lambda x: asarray_on_device(xp, x, device_of(R))
        Q, p = _outside_polynomials(M, 1 + self._zsym)
        with_slope = (numpy.arange(p.shape[1]) // _N_OUTSIDE == 1).astype(float)
        p = const(p) + const(with_slope) * (2.0 - slope)
        m = const(numpy.arange(float(M))[:, None])
        r = xp.sqrt(R**2 + z**2)
        x, s = z / r, _powers(xp, R / r, M + 2)
        xpowers = _powers(xp, x, Q.shape[1])
        x, r = x[:, None, None], r[:, None, None]
        f = (r / float(numpy.hypot(self._Rmax, self._zmax))) ** p
        deriv = lambda n: xp.einsum("nk,kmt->nmt", xpowers, const(Q[n]))
        # s^(m+n), or 1 when that power is negative (in terms that are zero)
        spow = lambda n: _take(
            xp, s, const(numpy.maximum(numpy.arange(M) + n, 0)), axis=1
        )[..., None]
        q, a = deriv(0), p - m
        out = {(0, 0): f * spow(0) * q}
        if max(sum(o) for o in orders) > 0:
            # d(r^a Q)/dz = r^(a-1) Z and d(r^a Q)/dR = R r^(a-2) W
            dq = deriv(1)
            Z = a * x * q + (1.0 - x**2) * dq
            W = a * q - x * dq
            out[0, 1] = f / r * spow(0) * Z
            out[1, 0] = f / r * (m * spow(-1) * q + spow(1) * W)
        if max(sum(o) for o in orders) > 1:
            d2q = deriv(2)
            dZ = a * q + (a - 2.0) * x * dq + (1.0 - x**2) * d2q
            dW = (a - 1.0) * dq - x * d2q
            f = f / r**2
            out[0, 2] = f * spow(0) * ((a - 1.0) * x * Z + (1.0 - x**2) * dZ)
            out[1, 1] = f * (m * spow(-1) * Z + spow(1) * ((a - 1.0) * Z - x * dZ))
            out[2, 0] = f * (
                m * (m - 1.0) * spow(-2) * q
                + (2.0 * m + 1.0) * spow(0) * W
                + spow(2) * ((a - 2.0) * W - x * dW)
            )
        return [out[o] for o in orders]

    def _serialize_for_c(self):
        """The arguments of CylSplinePotential.c, see initCylSplinePotentialArgs there"""
        outside = numpy.zeros((self._M, 2 * _N_OUTSIDE + 1, 2))
        step = 1 + self._zsym
        for m, coeffs in enumerate(self._outside_coeffs):
            l = numpy.arange(m, m + step * _N_OUTSIDE, step)
            norm = sph_harm_normalization(l[-1] + 1, m + 1)
            coeffs = as_numpy(coeffs)
            # (C does not include the normalization and the Condon-Shortley phase)
            factor = (-1.0) ** m * norm[numpy.concatenate([l, l]), m]
            outside[m, :-1] = coeffs[: 2 * _N_OUTSIDE] * factor[:, None]
            if m == 0:
                outside[m, -1] = coeffs[-1] * norm[0, 0]
        coeffs = [as_numpy(c) for c in self._coeffs]
        return numpy.concatenate(
            [
                [as_numpy(self._amp), self._M, *coeffs[0].shape[:2], self._zsym],
                [self._Rmax, self._zmax, self._Rscale, self._zscale],
                [self._du, self._dv, as_numpy(self._slope)],
                *(c.ravel() for c in coeffs),
                outside.ravel(),
            ]
        )

    def _harmonics(self, xp, R, z, orders):
        """d^(dR+dz) Phi_m / dR^dR dz^dz for 1D arrays, shape (len(R),M,2), for each (dR,dz) in orders"""
        inside = (R <= self._Rmax) & (xp.abs(z) <= self._zmax)
        everywhere = xp.all(inside)
        if has_concrete_truth_value(everywhere) and everywhere:
            return self._harmonics_inside(xp, R, z, orders)
        coeffs = asarray_on_device(xp, self._outside_coeffs, device_of(R))
        outside = lambda R, z: [
            xp.einsum("nmt,mtk->nmk", b, coeffs)
            for b in self._outside_basis(xp, R, z, orders, self._slope, self._M)
        ]
        nowhere = ~xp.any(inside)
        if has_concrete_truth_value(nowhere) and nowhere:
            return outside(R, z)
        if xp is numpy:
            out = numpy.empty((len(orders), len(R), self._M, 2))
            out[:, inside] = self._harmonics_inside(xp, R[inside], z[inside], orders)
            out[:, ~inside] = outside(R[~inside], z[~inside])
            return list(out)
        # Each part at all points, moved to the edge where the other one applies
        one, zero = xp.ones_like(R), xp.zeros_like(R)
        ins = self._harmonics_inside(
            xp, xp.where(inside, R, zero), xp.where(inside, z, zero), orders
        )
        outs = outside(xp.where(inside, self._Rmax * one, R), z)
        return [xp.where(inside[:, None, None], i, o) for i, o in zip(ins, outs)]

    def _derivatives(self, R, z, phi, *orders):
        """d^(dR+dz+dphi) Phi / dR^dR dz^dz dphi^dphi for each (dR,dz,dphi) in orders, for scalars or arrays; "axis" for the limit at R=0 of the terms of the Laplacian other than d2Phi/dz2"""
        inputs = (R, z, phi)
        xp, R, z, phi, shape = self._flat(R, z, 0.0 if phi is None else phi)
        RZ = [(2, 0) if o == "axis" else o[:2] for o in orders]
        unique = list(dict.fromkeys(RZ))

        def rows(R, z, phi):
            harm = dict(zip(unique, self._harmonics(xp, R, z, unique)))
            ms = asarray_on_device(xp, self._ms.astype(float), device_of(R))
            arg = ms * phi[:, None]
            cos, sin = xp.cos(arg), xp.sin(arg)
            out = []
            for order, rz in zip(orders, RZ):
                c, s = harm[rz][..., 0], harm[rz][..., 1]
                if order == "axis":
                    out.append(2.0 * c[:, 0])
                    continue
                for _ in range(order[2]):
                    c, s = ms * s, -ms * c
                out.append(xp.sum(c * cos + s * sin, axis=-1))
            return tuple(out)

        chunk = _CHUNK if xp is numpy else 10 * _CHUNK
        outs = map_row_chunks(xp, rows, (R, z, phi), 1 + chunk // self._M)
        outs = [xp.reshape(out, shape) for out in outs]
        if xp is numpy:
            return [out[()] for out in outs]
        return [match_input_dtype(out, *inputs) for out in outs]

    def _derivative(self, R, z, phi, *order):
        return self._derivatives(R, z, phi, order)[0]

    def _flat(self, *coords):
        """The namespace, the coordinates as float64 arrays of one length, and their shape"""
        table = self._coeffs[0]
        xp = get_namespace(*coords, *([table] if _differentiated(table) else []))
        if xp is numpy:
            coords = numpy.broadcast_arrays(*(numpy.asarray(x, float) for x in coords))
        else:
            dev = device_of(*coords, table)
            coords = [at_least_float64(asarray_on_device(xp, x, dev)) for x in coords]
            coords = [x * 1.0 for x in xp.broadcast_arrays(*coords)]
        shape = tuple(coords[0].shape)
        return xp, *(xp.reshape(x, (-1,)) for x in coords), shape

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, 0, 0, 0)

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        return -self._derivative(R, z, phi, 1, 0, 0)

    def _zforce(self, R, z, phi=0.0, t=0.0):
        return -self._derivative(R, z, phi, 0, 1, 0)

    def _phitorque(self, R, z, phi=0.0, t=0.0):
        return -self._derivative(R, z, phi, 0, 0, 1)

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, 2, 0, 0)

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, 0, 2, 0)

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, 1, 1, 0)

    def _phi2deriv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, 0, 0, 2)

    def _Rphideriv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, 1, 0, 1)

    def _phizderiv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, 0, 1, 1)

    def _cyl_forces(self, R, z, phi=0.0, t=0.0):
        """(Rforce, phitorque, zforce) at once"""
        orders = ((1, 0, 0), (0, 0, 1), (0, 1, 0))
        return tuple(-x for x in self._derivatives(R, z, phi, *orders))

    def _dens(self, R, z, phi=0.0, t=0.0):
        # Poisson's equation; on the axis, dPhi/dR / R + d2Phi/dphi2 / R^2 is
        # d2Phi/dR2 averaged over phi, plus terms that cancel for m > 0
        dR, d2R, d2z, d2phi, axis = self._derivatives(
            R, z, phi, (1, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), "axis"
        )
        xp = get_namespace(dR)
        R = asarray_on_device(xp, R, device_of(dR)) * xp.ones_like(dR)
        onaxis = R < 1e-4 * self._Rscale
        safeR = xp.where(onaxis, xp.ones_like(R), R)
        lap = xp.where(onaxis, axis, d2R + dR / safeR + d2phi / safeR**2) + d2z
        return (lap / 4.0 / numpy.pi)[()]

    def OmegaP(self):
        return 0

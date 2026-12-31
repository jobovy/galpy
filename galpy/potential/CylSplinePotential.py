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
from scipy.interpolate import BSpline, NdBSpline

from ..util import conversion, galpyWarning
from ..util.special import sph_harm_normalization
from .MultipoleExpansionPotential import MultipoleExpansionPotential
from .Potential import Potential, _isNonAxi, evaluateDensities, evaluatePotentials

_K = 5  # spline degree
_MAX_MISMATCH = 0.03  # largest mismatch at the edge of the grid without a warning
_N_OUTSIDE = 5  # multipoles in the fit outside of the grid, per harmonic
_FAR = 100.0  # Poisson's equation is solved out to this times the size of the grid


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
    tuple
        Knots (uniform, also beyond the ends) and the matrix, shape (n+4, n).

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
    return t, out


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
        Phi_cos = numpy.asarray(Phi_cos, dtype=float)
        Phi = numpy.stack(
            [
                Phi_cos,
                numpy.zeros_like(Phi_cos)
                if Phi_sin is None
                else numpy.asarray(Phi_sin, dtype=float),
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
        if not numpy.all(numpy.isfinite(Phi)):
            raise ValueError("The potential should be finite everywhere on the grid")
        # Drop the harmonics that are negligible
        big = numpy.amax(numpy.fabs(Phi), axis=(1, 2, 3))
        self._M = 1 + numpy.flatnonzero(big > 1e-14 * big[0]).max(initial=0)
        self.isNonAxi = self._M > 1
        self._ms = numpy.arange(self._M)
        # Phi_m = tanh(u)^power g_m; not tanh(u)^m, because dividing by that
        # makes roundoff in Phi_m near R=0 large
        self._powers = numpy.where(self._ms > 0, 2 - self._ms % 2, 0)
        self._setup_splines(Phi[: self._M])
        self._setup_outside(max(numpy.amax(big), 1e-300))
        if normalize or (
            isinstance(normalize, (int, float)) and not isinstance(normalize, bool)
        ):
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
        if phisym:
            cls._check_phisym(func, Rmax)
        Phi = cls._evaluate_func(func, *coords)
        # Potentials that are undefined (0/0) on the axis or in the plane
        bad = ~numpy.isfinite(Phi)
        if numpy.any(bad):
            coords[0][bad] += 1e-6 * Rscale
            coords[1][bad] += 1e-6 * zscale
            Phi[bad] = cls._evaluate_func(func, *(x[bad] for x in coords))
        Phi = Phi.reshape(len(R), len(z), len(phi))
        cos, sin = numpy.einsum("ijp,mcp->cmij", Phi, transform)
        return cls(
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
        if phisym:
            cls._check_phisym(func, Rmax)
        Phi = cls._solve_poisson(
            func,
            M,
            _azimuths(M, phi_order, phisym, nonaxi),
            (nR, Rmax, Rscale),
            (nz, zmax, zscale),
            zsym,
        )
        return cls(
            amp=amp,
            Phi_cos=Phi[..., 0],
            Phi_sin=Phi[..., 1],
            Rmax=Rmax,
            zmax=zmax,
            Rscale=Rscale,
            zscale=zscale,
            zsym=zsym,
            normalize=normalize,
            ro=ro,
            vo=vo,
        )

    @classmethod
    def _solve_poisson(cls, dens, M, azimuths, Rgrid, zgrid, zsym):
        """
        Solve Poisson's equation for the harmonics of the potential.

        Parameters
        ----------
        dens : callable
            Density as a function of (R,z,phi).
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
            Harmonics on the grid, shape (M,nR,nz,2), with the cosine and sine parts along the last axis.

        Notes
        -----
        - With R and z functions of u and v only, the weak form for each harmonic is Ku c Mv + Mu c Kv = F for the coefficients c. The generalized eigenvectors of (Ku,Mu) and (Kv,Mv) solve this directly.
        - The symmetry around z=0 of the part of the potential that is even in z is the natural boundary condition; the odd part is zero there.
        - 2026-12-30 - Written - Bovy (UofT)
        """
        u, v = _PoissonAxis(*Rgrid), _PoissonAxis(*zgrid)
        phis, weights, transform = azimuths
        source = numpy.zeros((2 - zsym, M, 2, len(u.x), len(v.x)))
        coords = [x.ravel() for x in numpy.meshgrid(u.x, v.x, indexing="ij")]
        shape = (len(u.x), len(v.x))
        for phi, trans in zip(phis, transform.T):
            rho = cls._evaluate_func(dens, *coords, phi).reshape(shape)
            parts = [rho]
            if not zsym:
                down = cls._evaluate_func(dens, coords[0], -coords[1], phi)
                down = down.reshape(shape)
                parts = [(rho + down) / 2.0, (rho - down) / 2.0]
            for (cs, m), fac in numpy.ndenumerate(trans):
                if fac != 0.0:
                    for part, tot in zip(parts, source):
                        tot[m, cs] += fac * part
        if not numpy.all(numpy.isfinite(source)):
            raise ValueError("The density should be finite everywhere except at r=0")
        source *= -4.0 * numpy.pi * (u.w * u.x * u.jac)[:, None] * v.w * v.jac
        big = numpy.amax(numpy.fabs(source[0, 0]))
        out = numpy.zeros((len(source), M, Rgrid[0], zgrid[0], 2))
        for odd, m in numpy.ndindex(len(source), M):
            if numpy.amax(numpy.fabs(source[odd, m])) <= 1e-14 * big:
                continue
            power = 2 - m % 2 if m > 0 else 0
            f, df = u.tanh**power, power * u.tanh ** max(power - 1, 0) / u.cosh2
            B, dB = f * u.B, df * u.B + f * u.dB
            # Square roots of Mu, Ku, Mv, and Kv, which are At A for these A
            sMu = (B * numpy.sqrt(u.w * u.x * u.jac)).T
            sKu = numpy.concatenate(
                [
                    (dB * numpy.sqrt(u.w * u.x / u.jac)).T,
                    m * (B * numpy.sqrt(u.w * u.jac / u.x)).T,
                ]
            )
            sMv = (v.B * numpy.sqrt(v.w * v.jac)).T
            sKv = (v.dB * numpy.sqrt(v.w / v.jac)).T
            F = B @ source[odd, m] @ v.B.T
            c = numpy.zeros_like(F)
            if m == 0 and not odd:
                # Point mass at the far edge
                mass = -numpy.sum(source[0, 0, 0])
                c[0, -1] = v.fit(-mass / numpy.hypot(u.max, v.nodes))
                c[0, :, -1] = u.fit(-mass / numpy.hypot(u.nodes, v.max))
                F -= sKu.T @ (sKu @ c @ sMv.T) @ sMv + sMu.T @ (sMu @ c @ sKv.T) @ sKv
            iu, iv = slice(0, -1), slice(odd, -1)
            lu, Eu = cls._modes(sKu[:, iu], sMu[:, iu])
            lv, Ev = cls._modes(sKv[:, iv], sMv[:, iv])
            F = Eu.T @ F[:, iu, iv] @ Ev / (lu[:, None] + lv)
            c[:, iu, iv] = Eu @ F @ Ev.T
            out[odd, m] = numpy.moveaxis(
                u.grid_tanh[:, None] ** power * (u.grid_B.T @ c @ v.grid_B), 0, -1
            )
        out[0, 0, ..., 0] += cls._outer_potential(
            dens, phis, weights, min(u.max, v.max)
        )
        if zsym:
            return out[0]
        return numpy.concatenate(
            [(out[0] - out[1])[:, :, :0:-1], out[0] + out[1]], axis=2
        )

    @staticmethod
    def _modes(sK, sM):
        """Generalized eigenvalues and eigenvectors of (sKt sK, sMt sM), without forming these products, which would make the small eigenvalues inaccurate"""
        r = numpy.linalg.qr(sM, mode="r")
        right = linalg.solve_triangular(r, sK.T, trans="T").T
        _, sigma, Vt = numpy.linalg.svd(right, full_matrices=False)
        return sigma**2, linalg.solve_triangular(r, Vt.T)

    @classmethod
    def _outer_potential(cls, dens, phi, weights, r):
        """Potential near the center of the mass outside of r, for a density that declines as a power law"""
        x, w = numpy.polynomial.legendre.leggauss(20)
        phi, x = numpy.meshgrid(phi, x)
        inner, outer = (
            w
            @ cls._evaluate_func(
                dens,
                s * numpy.sqrt(1.0 - x.ravel() ** 2),
                s * x.ravel(),
                phi.ravel(),
            ).reshape(x.shape)
            @ weights
            / 2.0
            for s in (r / 2.0, r)
        )
        if not (outer > 0.0 and inner > 4.01 * outer):
            return 0.0
        return -4.0 * numpy.pi * outer * r**2 / (numpy.log2(inner / outer) - 2.0)

    @classmethod
    def _check_phisym(cls, func, Rmax):
        """Raise an error if a function is not symmetric around x=0 and y=0"""
        R = Rmax * numpy.geomspace(1e-3, 0.5, 16)
        phi = numpy.linspace(0.1, 1.4, 16)
        ref, *mirrored = (
            cls._evaluate_func(func, R, 0.1 * R, p)
            for p in (phi, -phi, numpy.pi - phi, numpy.pi + phi)
        )
        if not numpy.allclose(mirrored, ref, rtol=1e-6, atol=0.0):
            raise ValueError(
                "phisym=True requires a function that is symmetric around x=0 and y=0"
            )

    @staticmethod
    def _evaluate_func(func, R, z, phi):
        """Evaluate a function at arrays of points, one by one when it does not accept arrays"""
        with numpy.errstate(all="ignore"):
            try:
                out = numpy.array(func(R, z, phi), dtype=float)
            except (TypeError, ValueError):
                points = numpy.broadcast(R, z, phi)
                out = numpy.array([func(*x) for x in points], dtype=float)
        return numpy.array(numpy.broadcast_to(out, R.shape))

    def _setup_splines(self, Phi):
        """Compute the splines of g_m from the harmonics on the grid, shape (M,nR,nz,2)"""
        nR = Phi.shape[1]
        nz = Phi.shape[2] if self._zsym else (Phi.shape[2] + 1) // 2
        du = numpy.arcsinh(self._Rmax / self._Rscale) / (nR - 1)
        dv = numpy.arcsinh(self._zmax / self._zscale) / (nz - 1)
        # Parts that are even and odd in z, both as a function of |z|
        if self._zsym:
            parts = [(Phi, (1,))]
        else:
            up, down = Phi[:, :, nz - 1 :], Phi[:, :, nz - 1 :: -1]
            parts = [((up + down) / 2.0, (1,)), ((up - down) / 2.0, (2,))]
        tanhu = numpy.tanh(du * numpy.arange(nR))
        tanhu[0] = 1.0  # g_m(0) = 0 for m > 2, not used for m = 1 and 2
        tu, other = _spline_matrix(nR, du, (1,))
        # for m = 1 and 2, g_m = Phi_m/tanh(u)^m is 0/0 at u=0, but even in u
        m12 = _spline_matrix(nR, du, (1, 3), skip_first=True)[1]
        self._splines = []
        for values, left in parts:
            tv, toz = _spline_matrix(nz, dv, left)
            coeffs = numpy.stack(
                [
                    numpy.einsum(
                        "ai,bj,ijc->abc",
                        m12 if m in (1, 2) else other,
                        toz,
                        values[m] / tanhu[:, None, None] ** self._powers[m],
                        optimize=True,
                    )
                    for m in self._ms
                ],
                axis=2,
            )
            self._splines.append(NdBSpline((tu, tv), coeffs, _K))
        return None

    def _harmonics_inside(self, R, z, orders):
        """
        d^(dR+dz) Phi_m / dR^dR dz^dz inside of the grid for each (dR,dz) in orders,
        each with shape (len(R),M,2)
        """
        absz = numpy.fabs(z)
        uv = numpy.stack(
            [numpy.arcsinh(R / self._Rscale), numpy.arcsinh(absz / self._zscale)],
            axis=-1,
        )
        sgn = numpy.where(z < 0.0, -1.0, 1.0)[:, None, None]

        @functools.cache
        def g(nu, nv):
            out = self._splines[0](uv, nu=(nu, nv)) * sgn**nv
            if not self._zsym:
                out += self._splines[1](uv, nu=(nu, nv)) * sgn ** (nv + 1)
            return out

        du = (1.0 / numpy.hypot(R, self._Rscale))[:, None, None]
        dv = (1.0 / numpy.hypot(absz, self._zscale))[:, None, None]
        R, z = R[:, None, None], z[:, None, None]
        p = self._powers[None, :, None]
        th = R * du
        f = th**p
        sech2 = 1.0 - th**2
        df = p * th ** numpy.maximum(p - 1, 0) * sech2

        def deriv(dR, dz):
            # The derivatives with respect to z of g for each order in u
            if dz == 0:
                gz = lambda nu: g(nu, 0)
            elif dz == 1:
                gz = lambda nu: g(nu, 1) * dv
            else:
                gz = lambda nu: g(nu, 2) * dv**2 - g(nu, 1) * z * dv**3
            # Those with respect to R of tanh(u)^p g
            if dR == 0:
                return f * gz(0)
            first = df * gz(0) + f * gz(1)
            if dR == 1:
                return first * du
            d2f = p * (p - 1) * sech2**2 - 2.0 * p * f * sech2
            second = d2f * gz(0) + 2.0 * df * gz(1) + f * gz(2)
            return second * du**2 - first * R * du**3

        return [deriv(*order) for order in orders]

    def _setup_outside(self, largest):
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
        target = numpy.concatenate(
            [
                h * r ** sum(o)
                for h, o in zip(self._harmonics_inside(R, z, orders), orders)
            ]
        )

        def fit(slope, M):
            A = numpy.concatenate(
                [self._outside_basis(R, z, *o, slope, M) * r ** sum(o) for o in orders]
            )
            return numpy.stack(
                [numpy.linalg.pinv(A[:, m], 1e-13) @ target[:, m] for m in range(M)]
            ), A

        def error(slope):
            coeffs, A = fit(slope, 1)
            return numpy.sum((A[:, 0] @ coeffs[0] - target[:, 0]) ** 2.0)

        # The slope is that for which the axisymmetric part fits best; the steps
        # avoid slopes of exactly 2 and 3, where two of the terms are the same
        slopes = numpy.linspace(0.55, 5.95, 28)
        for step in (0.047, 0.0097, None):
            errors = numpy.array([error(slope) for slope in slopes])
            i = numpy.clip(numpy.argmin(errors), 1, len(slopes) - 2)
            self._slope = slopes[i]
            if step is not None:
                slopes = self._slope + step * numpy.arange(-4.0, 5.0)
        # Minimum of the parabola through the last three
        lo, mid, hi = errors[i - 1 : i + 2]
        curv = lo - 2.0 * mid + hi
        if curv > 0.0:
            self._slope += 0.0097 * numpy.clip((lo - hi) / curv / 2.0, -1.0, 1.0)
        self._outside_coeffs, A = fit(self._slope, self._M)  # shape (M,nterms,2)
        # Mismatch of the potential and of r times the forces at the edge
        mismatch = numpy.einsum("nmt,mtk->nmk", A, self._outside_coeffs) - target
        mismatch = numpy.amax(numpy.fabs(mismatch)) / largest
        if mismatch > _MAX_MISMATCH:
            warnings.warn(
                "The potential of CylSplinePotential outside of its grid differs by "
                f"{100.0 * mismatch:.0f}% of its largest value from that inside at the "
                "edge of the grid; this happens when zmax is much smaller than Rmax or the other way around: "
                "use a larger grid",
                galpyWarning,
            )
        return None

    def _outside_basis(self, R, z, dR, dz, slope, M):
        """
        Derivatives of the terms that represent the first M harmonics outside of
        the grid, shape (len(R),M,nterms).

        See _outside_polynomials: each term is R^m r^a Q(x) with x = z/r, and its
        derivatives have the same form.
        """
        Q, p = _outside_polynomials(M, 1 + self._zsym)
        p = p.copy()
        p[:, _N_OUTSIDE:-1] = 2.0 - slope
        m = numpy.arange(float(M))[:, None]
        r = numpy.sqrt(R**2 + z**2)
        xpowers = (z / r)[:, None] ** numpy.arange(Q.shape[1])
        x, s, r = (y[:, None, None] for y in (z / r, R / r, r))
        f = (r / numpy.hypot(self._Rmax, self._zmax)) ** p
        deriv = lambda n: numpy.einsum("nk,kmt->nmt", xpowers, Q[n])
        # s^(m+n), or 1 when that power is negative (in terms that are zero)
        spow = lambda n: s ** numpy.maximum(m + n, 0.0)
        q, a = deriv(0), p - m
        if dR + dz == 0:
            return f * spow(0) * q
        # d(r^a Q)/dz = r^(a-1) Z and d(r^a Q)/dR = R r^(a-2) W
        dq = deriv(1)
        Z = a * x * q + (1.0 - x**2) * dq
        W = a * q - x * dq
        if dR + dz == 1:
            if dz:
                return f / r * spow(0) * Z
            return f / r * (m * spow(-1) * q + spow(1) * W)
        d2q = deriv(2)
        dZ = a * q + (a - 2.0) * x * dq + (1.0 - x**2) * d2q
        dW = (a - 1.0) * dq - x * d2q
        f = f / r**2
        if dz == 2:
            return f * spow(0) * ((a - 1.0) * x * Z + (1.0 - x**2) * dZ)
        if dz == 1:
            return f * (m * spow(-1) * Z + spow(1) * ((a - 1.0) * Z - x * dZ))
        return f * (
            m * (m - 1.0) * spow(-2) * q
            + (2.0 * m + 1.0) * spow(0) * W
            + spow(2) * ((a - 2.0) * W - x * dW)
        )

    def _serialize_for_c(self):
        """The arguments of CylSplinePotential.c, see initCylSplinePotentialArgs there"""
        du, dv = (t[-1] - t[-2] for t in self._splines[0].t)
        outside = numpy.zeros((self._M, 2 * _N_OUTSIDE + 1, 2))
        step = 1 + self._zsym
        norm = sph_harm_normalization(self._M + step * _N_OUTSIDE, self._M)
        for m, coeffs in enumerate(self._outside_coeffs):
            l = numpy.arange(m, m + step * _N_OUTSIDE, step)
            # (C does not include the normalization and the Condon-Shortley phase)
            factor = (-1.0) ** m * norm[numpy.concatenate([l, l]), m]
            outside[m, :-1] = coeffs[: 2 * _N_OUTSIDE] * factor[:, None]
            if m == 0:
                outside[m, -1] = coeffs[-1] * norm[0, 0]
        coeffs = [spline.c.ravel() for spline in self._splines]
        return numpy.concatenate(
            [
                [self._amp, self._M, *self._splines[0].c.shape[:2], self._zsym],
                [self._Rmax, self._zmax, self._Rscale, self._zscale],
                [du, dv, self._slope],
                *coeffs,
                outside.ravel(),
            ]
        )

    def _harmonics(self, R, z, orders):
        """
        d^(dR+dz) Phi_m / dR^dR dz^dz for 1D arrays and each (dR,dz) in orders,
        shape (len(orders),len(R),M,2)
        """
        out = numpy.empty((len(orders), len(R), self._M, 2))
        inside = (R <= self._Rmax) & (numpy.fabs(z) <= self._zmax)
        if numpy.any(inside):
            out[:, inside] = self._harmonics_inside(R[inside], z[inside], orders)
        if not numpy.all(inside):
            for o, order in zip(out, orders):
                basis = self._outside_basis(
                    R[~inside], z[~inside], *order, self._slope, self._M
                )
                o[~inside] = numpy.einsum("nmt,mtk->nmk", basis, self._outside_coeffs)
        return out

    def _sum_harmonics(self, harm, phi, dphi=0):
        """Sum of the harmonics, or its dphi-th derivative with respect to phi"""
        # dphi derivatives shift the phase by dphi pi/2
        arg = self._ms * phi[:, None] + dphi * numpy.pi / 2.0
        fac = self._ms.astype(float) ** dphi
        return numpy.sum(
            fac * (harm[..., 0] * numpy.cos(arg) + harm[..., 1] * numpy.sin(arg)),
            axis=-1,
        )

    @staticmethod
    def _flat(R, z, phi):
        """The coordinates as 1D arrays, and their shape"""
        phi = 0.0 if phi is None else phi
        coords = numpy.broadcast_arrays(*(numpy.asarray(x, float) for x in (R, z, phi)))
        return *(x.ravel() for x in coords), coords[0].shape

    def _derivative(self, R, z, phi, dR=0, dz=0, dphi=0):
        """d^(dR+dz+dphi) Phi / dR^dR dz^dz dphi^dphi, for scalars or arrays"""
        R, z, phi, shape = self._flat(R, z, phi)
        harm = self._harmonics(R, z, [(dR, dz)])[0]
        return self._sum_harmonics(harm, phi, dphi).reshape(shape)[()]

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi)

    def _Rforce(self, R, z, phi=0.0, t=0.0):
        return -self._derivative(R, z, phi, dR=1)

    def _zforce(self, R, z, phi=0.0, t=0.0):
        return -self._derivative(R, z, phi, dz=1)

    def _phitorque(self, R, z, phi=0.0, t=0.0):
        return -self._derivative(R, z, phi, dphi=1)

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, dR=2)

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, dz=2)

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, dR=1, dz=1)

    def _phi2deriv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, dphi=2)

    def _Rphideriv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, dR=1, dphi=1)

    def _phizderiv(self, R, z, phi=0.0, t=0.0):
        return self._derivative(R, z, phi, dz=1, dphi=1)

    def _dens(self, R, z, phi=0.0, t=0.0):
        # Poisson's equation; on the axis, dPhi/dR / R + d2Phi/dphi2 / R^2 is
        # d2Phi/dR2 averaged over phi, plus terms that cancel for m > 0
        R, z, phi, shape = self._flat(R, z, phi)
        harm, dR, d2R, d2z = self._harmonics(R, z, [(0, 0), (1, 0), (2, 0), (0, 2)])
        onaxis = R < 1e-4 * self._Rscale
        invR = (1.0 / numpy.where(onaxis, 1.0, R))[:, None, None]
        m2 = self._ms[:, None] ** 2.0
        lap = d2R + dR * invR - m2 * harm * invR**2
        lap[onaxis] = 0.0
        lap[onaxis, 0] = 2.0 * d2R[onaxis, 0]
        out = self._sum_harmonics(lap + d2z, phi)
        return (out / 4.0 / numpy.pi).reshape(shape)[()]

    def OmegaP(self):
        return 0

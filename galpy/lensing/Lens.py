###############################################################################
#   galpy.lensing.Lens: a gravitational lens: a potential seen along its z
#   axis, the angular-diameter distances between observer, deflector, and
#   source, and external shear and convergence
#
#   All positions of this class are angles on the sky. With theta the
#   angular position, the lensing potential psi(theta) is that of the
#   potential (see galpy.lensing.distances) plus the external term
#
#       psi_ext = kappa_ext |theta|^2 / 2 + gamma_1 (theta_x^2 - theta_y^2) / 2
#                 + gamma_2 theta_x theta_y ,
#
#   so that the reduced deflection alpha = grad psi, the lens equation
#   beta = theta - alpha(theta), psi_xx + psi_yy = 2 kappa, the shear is
#   ([psi_xx - psi_yy] / 2, psi_xy), and the external terms add kappa_ext to
#   the convergence and (gamma_1, gamma_2) to the shear everywhere
#   (chapter 15 of Bovy, "Dynamics and Astrophysics of Galaxies",
#   galaxiesbook.org; e.g., Schneider, Ehlers, & Falco 1992, "Gravitational
#   Lenses", chapter 5; external shear: e.g., Keeton, Kochanek, & Seljak
#   1997, ApJ 482, 604). gamma_1 > 0 stretches images along x.
#
#   The Fermat potential of a ray seen at theta from a source at beta is
#
#       phi(theta; beta) = |theta - beta|^2 / 2 - psi(theta) ,
#
#   and its arrival time is t = (1 + z_d) (D_d D_s / [c D_ds]) phi, up to a
#   constant that is the same for all images of a source (e.g., Schneider,
#   Ehlers, & Falco 1992, section 5.1; Refsdal 1964, MNRAS 128, 307 for the
#   time delay). The lensing potential is only defined up to a constant
#   (it is computed relative to a reference position, because the
#   projection of the potential itself diverges for a lens of non-zero
#   mass), so only differences of the Fermat potential and of the arrival
#   time between positions have a meaning.
#
#   Images of a point source at beta are the solutions theta of the lens
#   equation. They are found in two steps (the standard approach, e.g.,
#   Schneider, Ehlers, & Falco 1992, section 10.1; Keeton 2001,
#   arXiv:astro-ph/0102340, section 4): (i) the image plane is covered with
#   a polar grid of triangles, every triangle is mapped to the source plane with
#   the lens equation, and each triangle whose image contains the source
#   gives a starting point (from the linear map of that triangle); (ii)
#   each starting point is refined with a fixed number of Newton steps,
#   theta -> theta + A^-1 (beta - beta[theta]), with A = 1 - psi_ij the
#   Jacobian of the lens equation. Step (i) works on values and returns a
#   number of points that depends on them; step (ii) is a fixed sequence of
#   operations on a given set of points.
#
#   Critical curves are where the Jacobian determinant det A = det(1 - psi_ij)
#   of the lens equation vanishes and the magnification of a point source
#   is infinite; caustics are their maps to the source plane (e.g.,
#   Schneider, Ehlers, & Falco 1992, chapter 6). det A is contoured at zero
#   on the polar grid of the image search and each point of the contours is
#   then moved onto det A = 0 with Newton steps along the gradient of det A.
#   These are diagnostics for values, not differentiable functions.
#
#   The computations are in functions of this module that take all inputs
#   explicitly; the methods of Lens only parse units and call them.
###############################################################################
import functools

import numpy

from ..backend import (
    coerce_coords,
    get_namespace,
    has_concrete_truth_value,
    is_backend_array,
)
from ..backend._namespaces import as_numpy_constant, stop_gradient
from ..potential.Potential import _pot_data_namespace
from ..util import conversion
from ..util._optional_deps import _APY_LOADED
from ..util.conversion import (
    physical_compatible,
    physical_conversion,
    physical_conversion_tuple,
)
from . import distances, projection

if _APY_LOADED:
    from astropy import units


def _convergence(Pot, tx, ty, Dd, strength, kappa_ext, **kwargs):
    # kappa = Sigma / Sigma_cr + kappa_ext at angles (tx,ty) in radians;
    # strength = D_d D_ds / (c^2 D_s) and Dd in internal units
    return (
        4.0
        * numpy.pi
        * strength
        * projection._surface_density(Pot, Dd * tx, Dd * ty, **kwargs)
        + kappa_ext
    )


def _deflection(Pot, tx, ty, Dd, strength, shear, kappa_ext, **kwargs):
    # Reduced deflection alpha = grad psi in radians
    ax, ay = projection._deflection(Pot, Dd * tx, Dd * ty, **kwargs)
    return (
        strength / Dd * ax + (kappa_ext + shear[0]) * tx + shear[1] * ty,
        strength / Dd * ay + shear[1] * tx + (kappa_ext - shear[0]) * ty,
    )


def _hessian(Pot, tx, ty, Dd, strength, shear, kappa_ext, **kwargs):
    # (psi_xx, psi_xy, psi_yy), dimensionless
    hxx, hxy, hyy = projection._hessian(Pot, Dd * tx, Dd * ty, **kwargs)
    return (
        strength * hxx + (kappa_ext + shear[0]),
        strength * hxy + shear[1],
        strength * hyy + (kappa_ext - shear[0]),
    )


def _lensing_potential(Pot, tx, ty, Dd, strength, shear, kappa_ext, ref, **kwargs):
    # psi(theta) in radians^2, zero at the angle ref: alpha = grad_theta psi
    # with alpha = (strength / Dd) grad_x Psi and x = Dd theta gives
    # psi = strength Psi / Dd^2
    def external(ax, ay):
        return (
            0.5 * kappa_ext * (ax**2.0 + ay**2.0)
            + 0.5 * shear[0] * (ax**2.0 - ay**2.0)
            + shear[1] * ax * ay
        )

    return (
        strength
        / Dd**2.0
        * projection._lensing_potential(
            Pot, Dd * tx, Dd * ty, ref=(Dd * ref[0], Dd * ref[1]), **kwargs
        )
        + external(tx, ty)
        - external(ref[0], ref[1])
    )


def _fermat_potential(
    Pot, tx, ty, bx, by, Dd, strength, shear, kappa_ext, ref, **kwargs
):
    # phi = |theta - beta|^2 / 2 - psi(theta) in radians^2
    return 0.5 * ((tx - bx) ** 2.0 + (ty - by) ** 2.0) - _lensing_potential(
        Pot, tx, ty, Dd, strength, shear, kappa_ext, ref, **kwargs
    )


def _quantity_in_days(method):
    # Times as a Quantity are returned in days, the natural unit of lensing
    # time delays; plain numbers stay in Gyr like every other time in galpy
    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        out = method(*args, **kwargs)
        if _APY_LOADED and isinstance(out, units.Quantity):
            return out.to(units.day)
        return out

    return wrapped


def _time_delay_distance(Dd, Ds, Dds, zd, vo):
    # (1 + z_d) D_d D_s / (c D_ds) in internal units of time
    c = conversion._CIN10p5KMS * 1e5 / vo
    return (1.0 + zd) * Dd * Ds / Dds / c


def _values(*args):
    # NumPy values of numbers or arrays that may be on a backend, for the
    # steps whose output has a size that depends on them
    if not all(
        has_concrete_truth_value(get_namespace(a).sum(a))
        for a in args
        if is_backend_array(a)
    ):
        raise TypeError(
            "galpy.lensing.Lens: the number of images and the length of the critical curves and caustics depend on the values of the lens and the source, so they cannot be computed under jax.jit, jax.vmap, or their torch equivalents; the derivatives of image_positions are available outside of these"
        )
    out = tuple(as_numpy_constant(a) for a in args)
    return out if len(out) > 1 else out[0]


# Triangles of the image search that a critical curve crosses are split into
# this number squared of triangles
_SUBDIVISIONS = 8


def _onto(ref):
    # Function that brings NumPy positions to the backend and device of ref
    if not is_backend_array(ref):
        return lambda *args: args
    xp = get_namespace(ref)
    return lambda *args: coerce_coords(xp, ref, *args)[1:]


def _polar_grid(center, extent, ngrid):
    # Polar grid with ngrid radii spaced logarithmically from 1e-3 extent to
    # extent and ngrid + 1 azimuths, the last of which repeats the first
    radii = extent * 10.0 ** numpy.linspace(-3.0, 0.0, ngrid)
    phis = numpy.linspace(0.0, 2.0 * numpy.pi, ngrid + 1)
    gx = center[0] + radii[:, None] * numpy.cos(phis)
    gy = center[1] + radii[:, None] * numpy.sin(phis)
    gx[:, -1], gy[:, -1] = gx[:, 0], gy[:, 0]
    return gx, gy


def _jacobian_determinant(Pot, tx, ty, Dd, strength, shear, kappa_ext, **kwargs):
    # det A = det(1 - psi_ij), the inverse of the magnification
    pxx, pxy, pyy = _hessian(Pot, tx, ty, Dd, strength, shear, kappa_ext, **kwargs)
    return (1.0 - pxx) * (1.0 - pyy) - pxy**2.0


def _triangles_containing(sx, sy, gx, gy, bx, by):
    # For triangles with corners (gx,gy)[k] in the image plane (arrays of
    # shape (3,...)) that map to (sx,sy)[k] in the source plane: the points
    # in the image plane of those whose map contains the source (bx,by), from
    # beta = beta_0 + u (beta_1 - beta_0) + v (beta_2 - beta_0) with
    # 0 <= u, v and u + v <= 1
    e1x, e1y = sx[1] - sx[0], sy[1] - sy[0]
    e2x, e2y = sx[2] - sx[0], sy[2] - sy[0]
    dx, dy = bx - sx[0], by - sy[0]
    det = e1x * e2y - e1y * e2x
    safe = numpy.where(det != 0.0, det, 1.0)
    u = (dx * e2y - dy * e2x) / safe
    v = (e1x * dy - e1y * dx) / safe
    inside = (det != 0.0) & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
    return (
        (gx[0] + u * (gx[1] - gx[0]) + v * (gx[2] - gx[0]))[inside],
        (gy[0] + u * (gy[1] - gy[0]) + v * (gy[2] - gy[0]))[inside],
    )


def _image_starting_points(
    Pot, bx, by, Dd, strength, shear, kappa_ext, center, extent, ngrid, **kwargs
):
    """
    Starting points for the images of a point source from a triangulation of the image plane.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential of the deflector.
    bx, by : float
        Source position in radians.
    Dd : float
        Distance to the deflector in internal units.
    strength : float
        D_d D_ds / (c^2 D_s) in internal units.
    shear : tuple of float
        External shear.
    kappa_ext : float
        External convergence.
    center : tuple of float
        Center of the search disk in radians.
    extent : float
        Radius of the search disk in radians.
    ngrid : int
        Number of grid points in radius and in azimuth.
    **kwargs
        Keywords of the deflection.

    Returns
    -------
    tuple of numpy.ndarray
        (theta_x, theta_y) of the starting points: one for each triangle of the grid whose map to the source plane contains the source.

    Notes
    -----
    The grid is polar around the center, with ngrid radii spaced logarithmically from 1e-3 extent to extent and ngrid azimuths: lenses vary on ever smaller scales toward their center, where a demagnified image can lie (for a singular isothermal sphere the map to the source plane is not even continuous there), and this grid keeps the relative resolution fixed. Each cell between two rings is split into two triangles and the polygon within the innermost ring into triangles between its first point and each of its sides (the lens is not evaluated at the center itself, where a cusp is singular). For a triangle with corners theta_k mapped to beta_k, the source is inside the mapped triangle when its barycentric coordinates with respect to the beta_k are all between 0 and 1; the starting point is the same combination of the theta_k. Two images that are about to merge lie on either side of a critical curve and can share a triangle, in which case neither is found. Triangles whose corners have Jacobian determinants of both signs, that is, those that a critical curve crosses, are therefore each split into 8^2 triangles that are tested as well.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    fields = (Dd, strength, shear, kappa_ext)
    gx, gy = _polar_grid(center, extent, ngrid)
    on_backend = _onto(bx)
    if is_backend_array(bx):
        bx, by = _values(bx, by)

    def source_plane(tx, ty):
        # Values of beta = theta - alpha
        return _values(
            *(
                t - a
                for t, a in zip((tx, ty), _deflection(Pot, tx, ty, *fields, **kwargs))
            )
        )

    sx, sy = source_plane(*on_backend(gx, gy))
    det = _values(_jacobian_determinant(Pot, *on_backend(gx, gy), *fields, **kwargs))
    inner, outer = slice(None, -1), slice(1, None)
    out, fold_x, fold_y = [], [], []
    for corners in [
        # between rings: (i,j),(i+1,j),(i,j+1) and (i+1,j+1),(i,j+1),(i+1,j)
        lambda arr: [arr[inner, inner], arr[outer, inner], arr[inner, outer]],
        lambda arr: [arr[outer, outer], arr[inner, outer], arr[outer, inner]],
        # within the innermost ring: its first point to each of its sides
        lambda arr: [arr[0, :1] + 0.0 * arr[0, inner], arr[0, inner], arr[0, outer]],
    ]:
        tsx, tsy, tgx, tgy, tdet = (
            numpy.array(corners(arr)) for arr in (sx, sy, gx, gy, det)
        )
        out.append(_triangles_containing(tsx, tsy, tgx, tgy, bx, by))
        # Triangles that a critical curve crosses
        crossed = (numpy.amin(tdet, axis=0) < 0.0) & (numpy.amax(tdet, axis=0) > 0.0)
        fold_x.append(tgx[:, crossed])
        fold_y.append(tgy[:, crossed])
    fold_x, fold_y = (
        numpy.concatenate(fold_x, axis=1),
        numpy.concatenate(fold_y, axis=1),
    )
    if fold_x.shape[1] > 0:
        # Subdivide those: points with barycentric coordinates (i,j)/k
        k = _SUBDIVISIONS
        index, w1, w2 = {}, [], []
        for ii in range(k + 1):
            for jj in range(k + 1 - ii):
                index[(ii, jj)] = len(w1)
                w1.append(ii / k)
                w2.append(jj / k)
        w1, w2 = numpy.array(w1)[:, None], numpy.array(w2)[:, None]
        fx = fold_x[0] + w1 * (fold_x[1] - fold_x[0]) + w2 * (fold_x[2] - fold_x[0])
        fy = fold_y[0] + w1 * (fold_y[1] - fold_y[0]) + w2 * (fold_y[2] - fold_y[0])
        fsx, fsy = source_plane(*on_backend(fx, fy))
        tri = [
            (index[(ii, jj)], index[(ii + 1, jj)], index[(ii, jj + 1)])
            for ii in range(k)
            for jj in range(k - ii)
        ] + [
            (index[(ii + 1, jj + 1)], index[(ii, jj + 1)], index[(ii + 1, jj)])
            for ii in range(k - 1)
            for jj in range(k - 1 - ii)
        ]
        tri = numpy.array(tri).T
        out.append(
            _triangles_containing(
                *(
                    numpy.array([arr[tri[0]], arr[tri[1]], arr[tri[2]]])
                    for arr in (fsx, fsy, fx, fy)
                ),
                bx,
                by,
            )
        )
    return (
        numpy.concatenate([o[0] for o in out]),
        numpy.concatenate([o[1] for o in out]),
    )


def _refine_images(
    Pot, tx, ty, bx, by, Dd, strength, shear, kappa_ext, niter, maxstep, **kwargs
):
    """
    Refine approximate image positions with a fixed number of Newton steps on the lens equation.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential of the deflector.
    tx, ty : numpy.ndarray
        Approximate image positions in radians.
    bx, by : float or numpy.ndarray
        Source position in radians.
    Dd : float
        Distance to the deflector in internal units.
    strength : float
        D_d D_ds / (c^2 D_s) in internal units.
    shear : tuple of float
        External shear.
    kappa_ext : float
        External convergence.
    niter : int
        Number of Newton steps.
    maxstep : float
        Largest step in radians; longer steps are shortened to this length (close to a critical curve, where the Jacobian is close to singular, a Newton step can be arbitrarily long).
    **kwargs
        Keywords of the deflection and the Hessian.

    Returns
    -------
    tuple of numpy.ndarray
        (theta_x, theta_y, residual): the refined positions and the distance in the source plane between their source position and the source.

    Notes
    -----
    Each step is theta -> theta + A^-1 (beta - beta[theta]) with A = 1 - psi_ij. The same operations are applied to all points for all steps: there is no test for convergence; the residual is returned instead.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    xp = get_namespace(tx)
    for ii in range(niter):
        if ii == niter - 2:
            # Derivatives with respect to the lens and the source only need
            # the last steps from the (converged) position: one for the
            # first derivatives, two up to the third
            tx, ty = stop_gradient(tx), stop_gradient(ty)
        ax, ay = _deflection(Pot, tx, ty, Dd, strength, shear, kappa_ext, **kwargs)
        pxx, pxy, pyy = _hessian(Pot, tx, ty, Dd, strength, shear, kappa_ext, **kwargs)
        rx, ry = bx - (tx - ax), by - (ty - ay)
        det = (1.0 - pxx) * (1.0 - pyy) - pxy**2.0
        det = xp.where(det != 0.0, det, xp.ones_like(det))
        stepx = ((1.0 - pyy) * rx + pxy * ry) / det
        stepy = (pxy * rx + (1.0 - pxx) * ry) / det
        length = xp.sqrt(stop_gradient(stepx) ** 2.0 + stop_gradient(stepy) ** 2.0)
        one = xp.ones_like(length)
        scale = xp.where(
            length > maxstep, maxstep / xp.where(length > 0.0, length, one), one
        )
        tx, ty = tx + scale * stepx, ty + scale * stepy
    ax, ay = _deflection(Pot, tx, ty, Dd, strength, shear, kappa_ext, **kwargs)
    rx, ry = stop_gradient(bx - tx + ax), stop_gradient(by - ty + ay)
    return tx, ty, xp.sqrt(rx**2.0 + ry**2.0)


def _critical_curves(
    Pot, Dd, strength, shear, kappa_ext, center, extent, ngrid, niter, ref=0.0, **kwargs
):
    """
    The critical curves within a disk, as ordered points.

    Parameters
    ----------
    Pot : Potential or a combined potential formed using addition (pot1+pot2+…)
        Potential of the deflector.
    Dd : float
        Distance to the deflector in internal units.
    strength : float
        D_d D_ds / (c^2 D_s) in internal units.
    shear : tuple of float
        External shear.
    kappa_ext : float
        External convergence.
    center : tuple of float
        Center of the disk in radians.
    extent : float
        Radius of the disk in radians.
    ngrid : int
        Number of grid points in radius and in azimuth.
    niter : int
        Number of Newton steps that move each point onto det A = 0.
    ref : float or array, optional
        Scalar on the backend and device of the output (default: NumPy).
    **kwargs
        Keywords of the Hessian.

    Returns
    -------
    list of tuple of numpy.ndarray
        (theta_x, theta_y) of the points along each critical curve, in order along the curve; the first point is repeated at the end of a closed curve.

    Notes
    -----
    The zero contour of det A on the polar grid (see _image_starting_points) is traced with contourpy, the contouring library of matplotlib; pieces that end where the grid closes on itself in azimuth are joined. Each point is then moved with niter steps of theta -> theta - det A grad(det A) / |grad(det A)|^2, with the gradient from central differences over 1e-6 times the distance to the center.

    - 2026-12-21 - Written - Bovy (UofT)

    """
    import contourpy

    gx, gy = _polar_grid(center, extent, ngrid)
    fields = (Dd, strength, shear, kappa_ext)
    on_backend = _onto(ref)
    det = _values(_jacobian_determinant(Pot, *on_backend(gx, gy), *fields, **kwargs))
    lines = [
        numpy.asarray(line)
        for line in contourpy.contour_generator(x=gx, y=gy, z=det).lines(0.0)
        if len(line) > 1
    ]
    # Join pieces that end at the same point: a curve that does not enclose
    # the center of the grid crosses the azimuth at which the grid closes on
    # itself twice and comes out of the contouring in two pieces
    tol = 1e-9 * extent
    joined = True
    while joined:
        joined = False
        pairs = [
            (ii, jj, first, second)
            for ii in range(len(lines))
            for jj in range(ii + 1, len(lines))
            for first in (lines[ii], lines[ii][::-1])
            for second in (lines[jj], lines[jj][::-1])
        ]
        for ii, jj, first, second in pairs:
            if numpy.hypot(*(first[-1] - second[0])) < tol:
                lines[ii] = numpy.concatenate((first, second[1:]))
                del lines[jj]
                joined = True
                break
    out = []
    for line in lines:
        tx, ty = on_backend(line[:, 0], line[:, 1])
        xp = get_namespace(tx)
        for _ in range(niter):
            h = 1e-6 * xp.sqrt((tx - center[0]) ** 2.0 + (ty - center[1]) ** 2.0)
            det = _jacobian_determinant(Pot, tx, ty, *fields, **kwargs)
            ddx = (
                _jacobian_determinant(Pot, tx + h, ty, *fields, **kwargs)
                - _jacobian_determinant(Pot, tx - h, ty, *fields, **kwargs)
            ) / (2.0 * h)
            ddy = (
                _jacobian_determinant(Pot, tx, ty + h, *fields, **kwargs)
                - _jacobian_determinant(Pot, tx, ty - h, *fields, **kwargs)
            ) / (2.0 * h)
            norm = ddx**2.0 + ddy**2.0
            norm = xp.where(norm > 0.0, norm, xp.ones_like(norm))
            tx, ty = tx - det * ddx / norm, ty - det * ddy / norm
        out.append((tx, ty))
    return out


class Lens:
    """A gravitational lens: a potential, the distances to the deflector and the source, and external shear and convergence"""

    def __init__(
        self,
        pot,
        Dd,
        Ds,
        Dds,
        shear=(0.0, 0.0),
        kappa_ext=0.0,
        zd=None,
        ro=None,
        vo=None,
    ):
        """
        Initialize a gravitational lens.

        Parameters
        ----------
        pot : Potential or a combined potential formed using addition (pot1+pot2+…)
            Potential of the deflector; the line of sight is its z axis (orient it with RotateAndTiltWrapperPotential or zvec/pa).
        Dd : float or Quantity
            Angular-diameter distance from the observer to the deflector.
        Ds : float or Quantity
            Angular-diameter distance from the observer to the source.
        Dds : float or Quantity
            Angular-diameter distance from the deflector to the source.
        shear : tuple of float, optional
            External shear (gamma_1, gamma_2); gamma_1 > 0 stretches images along x (default: none).
        kappa_ext : float, optional
            External convergence (default: 0).
        zd : float, optional
            Redshift of the deflector; only needed for arrival times and time delays. The distances are not checked against it.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default: that of pot).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default: that of pot).

        Notes
        -----
        Positions. All positions given to the methods of this class are angles on the sky: floats are in radians and Quantities can be angles or lengths in the lens plane (the latter are divided by Dd). This differs from the functions of galpy.lensing, for which floats are lengths in the lens plane in internal units. The keyword ``rmin``, where a method accepts it, is read in the same way: here it is an angle (a float is in radians; default: the angle of the default length of the functions), which replaces a position that is exactly at the center. Angles are returned in radians as floats, also when ro and vo are set (for pot or here), such that the output of one method can be given to another; as Quantities (``quantity=True`` or galpy's astropy-units setting, with ro and vo set) they are in arcseconds. Times are the same kind of exception to galpy's physical output: floats in Gyr, Quantities in days.

        Distances are always given explicitly: nothing here assumes a cosmology. As floats they are in units of ro.

        External shear and convergence describe the effect of mass outside pot for this one source distance: they multiply angles and do not scale with the distances given here. They enter everything that follows from the lensing potential through psi_ext (see the header of ``galpy/lensing/Lens.py``).

        - 2026-12-21 - Written - Bovy (UofT)

        """
        self._pot = pot
        # Units as for galpy's DFs: those given, otherwise those of pot
        phys = conversion.get_physical(pot, include_set=True)
        if ro is None:
            self._ro, self._roSet = phys["ro"], phys["roSet"]
        else:
            self._ro, self._roSet = conversion.parse_length_kpc(ro), True
        if vo is None:
            self._vo, self._voSet = phys["vo"], phys["voSet"]
        else:
            self._vo, self._voSet = conversion.parse_velocity_kms(vo), True
        assert physical_compatible(self, self._pot), (
            "Physical conversion for the Lens object is not consistent with that of the Potential given to it"
        )
        self._Dd = conversion.parse_length(Dd, ro=self._ro, vo=self._vo)
        self._Ds = conversion.parse_length(Ds, ro=self._ro, vo=self._vo)
        self._Dds = conversion.parse_length(Dds, ro=self._ro, vo=self._vo)
        distances._check_distances(self._Dd, self._Ds, self._Dds)
        # D_d D_ds / (c^2 D_s) with the speed of light in internal units
        c = conversion._CIN10p5KMS * 1e5 / self._vo
        self._strength = self._Dd * self._Dds / self._Ds / c**2.0
        self._shear = (shear[0], shear[1])
        self._kappa_ext = kappa_ext
        self._zd = zd
        return None

    def _parse_angles(self, x, y, kwargs):
        # Angles in radians from floats (radians), angles, or lengths in the
        # lens plane; removes the physical-output keywords from kwargs and
        # converts rmin, which is a length for the projections
        def parse(pos):
            if conversion._APY_LOADED and isinstance(pos, conversion.units.Quantity):
                if pos.unit.physical_type == "angle":
                    return conversion.parse_angle(pos)
                return conversion.parse_length(pos, ro=self._ro, vo=self._vo) / self._Dd
            return pos

        kwargs = dict(kwargs)
        conversion.extract_physical_kwargs(kwargs)
        if "rmin" in kwargs:
            kwargs["rmin"] = parse(kwargs["rmin"]) * self._Dd
        if "ref" in kwargs:
            kwargs["ref"] = (parse(kwargs["ref"][0]), parse(kwargs["ref"][1]))
        x, y = parse(x), parse(y)
        # On the backend when the positions, the lens, or the potential is
        xp = _pot_data_namespace(
            (self._pot,), x, y, self._strength, self._kappa_ext, *self._shear
        )
        if xp is not numpy:
            x, y = coerce_coords(xp, x, y)
        return x, y, kwargs

    def _parse_source(self, tx, ty, xs, ys, kwargs):
        # Source position in radians; that of each ray when none is given.
        # kwargs are those of the lensing potential: its path quadrature
        # and reference do not apply to the deflection
        if (xs is None) != (ys is None):
            raise ValueError(
                "galpy.lensing.Lens: give both xs and ys of the source, or neither for the source position of each ray"
            )
        if xs is None:
            kwargs = {
                key: value
                for key, value in kwargs.items()
                if key not in ("ref", "npath")
            }
            ax, ay = _deflection(
                self._pot,
                tx,
                ty,
                self._Dd,
                self._strength,
                self._shear,
                self._kappa_ext,
                **kwargs,
            )
            return tx - ax, ty - ay
        bx, by, _ = self._parse_angles(xs, ys, {})
        if is_backend_array(tx):
            _, bx, by = coerce_coords(get_namespace(tx), tx, bx, by)
        return bx, by

    def _fermat_potential(self, x, y, xs, ys, kwargs):
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        bx, by = self._parse_source(tx, ty, xs, ys, kwargs)
        # Default reference: the lens-plane length of one internal unit
        ref = kwargs.pop("ref", (1.0 / self._Dd, 0.0))
        return _fermat_potential(
            self._pot,
            tx,
            ty,
            bx,
            by,
            self._Dd,
            self._strength,
            self._shear,
            self._kappa_ext,
            ref,
            **kwargs,
        )

    @physical_conversion("surfacedensity", pop=True)
    def critical_surface_density(self):
        """
        The critical surface density Sigma_cr = c^2 D_s / (4 pi G D_d D_ds).

        Returns
        -------
        float or Quantity
            Critical surface density (in Msun/pc^2 when ro and vo are set).

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        return 1.0 / (4.0 * numpy.pi * self._strength)

    @physical_conversion("dimensionless")
    def convergence(self, x, y, **kwargs):
        """
        The convergence, including the external convergence.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.surface_density (t, n, rmin, method, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        float or array
            kappa = Sigma / Sigma_cr + kappa_ext (dimensionless).

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        return _convergence(
            self._pot, tx, ty, self._Dd, self._strength, self._kappa_ext, **kwargs
        )

    @physical_conversion_tuple(["angle-arcsec", "angle-arcsec"])
    def deflection(self, x, y, **kwargs):
        """
        The reduced deflection angle alpha of the lens equation beta = theta - alpha(theta), including external shear and convergence.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.deflection (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        tuple of floats or arrays
            (alpha_x, alpha_y) in radians, or as a Quantity in arcseconds.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        return _deflection(
            self._pot,
            tx,
            ty,
            self._Dd,
            self._strength,
            self._shear,
            self._kappa_ext,
            **kwargs,
        )

    @physical_conversion_tuple(["angle-arcsec", "angle-arcsec"])
    def source_position(self, x, y, **kwargs):
        """
        The position in the source plane beta = theta - alpha(theta) of a ray seen at theta.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.deflection (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        tuple of floats or arrays
            (beta_x, beta_y) in radians, or as a Quantity in arcseconds.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        ax, ay = _deflection(
            self._pot,
            tx,
            ty,
            self._Dd,
            self._strength,
            self._shear,
            self._kappa_ext,
            **kwargs,
        )
        return tx - ax, ty - ay

    def _hessian(self, x, y, kwargs):
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        return _hessian(
            self._pot,
            tx,
            ty,
            self._Dd,
            self._strength,
            self._shear,
            self._kappa_ext,
            **kwargs,
        )

    @physical_conversion_tuple(["dimensionless", "dimensionless", "dimensionless"])
    def hessian(self, x, y, **kwargs):
        """
        The second derivatives with respect to angle of the lensing potential, including external shear and convergence.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.hessian (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        tuple of floats or arrays
            (psi_xx, psi_xy, psi_yy), dimensionless.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        return self._hessian(x, y, kwargs)

    @physical_conversion_tuple(["dimensionless", "dimensionless"])
    def shear(self, x, y, **kwargs):
        """
        The shear, including the external shear.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.hessian (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        tuple of floats or arrays
            (gamma_1, gamma_2) = ([psi_xx - psi_yy] / 2, psi_xy), dimensionless.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        pxx, pxy, pyy = self._hessian(x, y, kwargs)
        return 0.5 * (pxx - pyy), pxy

    @physical_conversion("dimensionless")
    def magnification(self, x, y, **kwargs):
        """
        The signed magnification of a point-like image.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            Keywords of galpy.lensing.hessian (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        float or array
            mu = 1 / det(delta_ij - psi_ij); negative for images of negative parity.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        pxx, pxy, pyy = self._hessian(x, y, kwargs)
        return 1.0 / ((1.0 - pxx) * (1.0 - pyy) - pxy**2.0)

    @physical_conversion("angle2-arcsec2")
    def lensing_potential(self, x, y, **kwargs):
        """
        The lensing potential psi, including external shear and convergence, relative to a reference position.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        **kwargs
            ref: tuple of angles (as x, y) where the result is zero; for the center, the potential of a component that is integrated along a path is zero at (rmin, 0) instead (default: the angle of one internal unit of length in the lens plane along x). Also the keywords of galpy.lensing.lensing_potential (t, n, rmin, npath, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        float or array
            psi(theta) - psi(ref) in radians^2, or as a Quantity in arcseconds^2. Its gradient with respect to angle is the reduced deflection.

        Notes
        -----
        Only differences of the lensing potential have a meaning: the projection of the potential itself diverges for a lens of non-zero mass, so a constant is subtracted.

        - 2026-12-21 - Written - Bovy (UofT)

        """
        tx, ty, kwargs = self._parse_angles(x, y, kwargs)
        ref = kwargs.pop("ref", (1.0 / self._Dd, 0.0))
        return _lensing_potential(
            self._pot,
            tx,
            ty,
            self._Dd,
            self._strength,
            self._shear,
            self._kappa_ext,
            ref,
            **kwargs,
        )

    @physical_conversion("angle2-arcsec2")
    def fermat_potential(self, x, y, xs=None, ys=None, **kwargs):
        """
        The Fermat potential ``phi = |theta - beta|^2 / 2 - psi(theta)`` of rays seen at theta from a source at beta.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        xs : float, array, or Quantity, optional
            Source position along x, as x (default: the source position of each ray, beta = theta - alpha(theta)).
        ys : float, array, or Quantity, optional
            Source position along y, as xs.
        **kwargs
            Keywords of Lens.lensing_potential (ref, t, n, rmin, npath, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        float or array
            Fermat potential in radians^2, or as a Quantity in arcseconds^2, up to a constant: only differences between positions (e.g., between the images of one source) have a meaning, and these do not depend on ref.

        Notes
        -----
        - 2026-12-21 - Written - Bovy (UofT)

        """
        return self._fermat_potential(x, y, xs, ys, kwargs)

    @_quantity_in_days
    @physical_conversion("time")
    def arrival_time(self, x, y, xs=None, ys=None, **kwargs):
        """
        The arrival time t = (1 + z_d) (D_d D_s / [c D_ds]) phi of rays seen at theta from a source at beta, up to a constant.

        Parameters
        ----------
        x : float, array, or Quantity
            Angle on the sky along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        y : float, array, or Quantity
            Angle on the sky along y, as x.
        xs : float, array, or Quantity, optional
            Source position along x, as x (default: the source position of each ray, beta = theta - alpha(theta)).
        ys : float, array, or Quantity, optional
            Source position along y, as xs.
        **kwargs
            Keywords of Lens.lensing_potential (ref, t, n, rmin, npath, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        float or array
            Arrival time in internal units, in Gyr when ro and vo are set, or as a Quantity in days with ``quantity=True``, up to a constant: only differences between the images of one source have a meaning (see Lens.time_delays).

        Notes
        -----
        Requires the deflector redshift zd to have been given to Lens.

        - 2026-12-21 - Written - Bovy (UofT)

        """
        return self._time_delay_distance() * self._fermat_potential(
            x, y, xs, ys, kwargs
        )

    def _time_delay_distance(self):
        if self._zd is None:
            raise ValueError(
                "galpy.lensing.Lens: arrival times and time delays require the deflector redshift; give zd= when setting up the Lens"
            )
        return _time_delay_distance(self._Dd, self._Ds, self._Dds, self._zd, self._vo)

    @_quantity_in_days
    @physical_conversion("time")
    def time_delays(self, x, y, xs=None, ys=None, **kwargs):
        """
        The time delays between the images of a source, relative to the first image given.

        Parameters
        ----------
        x : array or Quantity
            Angles on the sky along x of the images: radians as floats, or a Quantity with units of angle or of length in the lens plane; the images are along the last axis.
        y : array or Quantity
            Angles on the sky along y of the images, as x.
        xs : float, array, or Quantity, optional
            Source position along x, as x (default: the source position of each ray, beta = theta - alpha(theta), which is the same for all images of one source).
        ys : float, array, or Quantity, optional
            Source position along y, as xs.
        **kwargs
            Keywords of Lens.lensing_potential (ref, t, n, rmin, npath, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        array
            Arrival time of each image minus that of the first one, in internal units, in Gyr when ro and vo are set, or as a Quantity in days with ``quantity=True``; positive for images that arrive later.

        Notes
        -----
        Requires the deflector redshift zd to have been given to Lens. External convergence enters through the lensing potential only: the distances are those given to Lens.

        - 2026-12-21 - Written - Bovy (UofT)

        """
        arrival = self._time_delay_distance() * self._fermat_potential(
            x, y, xs, ys, kwargs
        )
        return arrival - arrival[..., :1]

    @physical_conversion_tuple(["angle-arcsec", "angle-arcsec"])
    def image_positions(
        self,
        xs,
        ys,
        extent,
        center=(0.0, 0.0),
        ngrid=64,
        niter=20,
        tol=1e-10,
        **kwargs,
    ):
        """
        The images of a point source: the solutions of the lens equation beta = theta - alpha(theta) within a disk on the sky.

        Parameters
        ----------
        xs : float or Quantity
            Source position along x: radians as a float, or a Quantity with units of angle or of length in the lens plane.
        ys : float or Quantity
            Source position along y, as xs.
        extent : float or Quantity
            Radius of the disk that is searched, as xs; a few times the Einstein radius.
        center : tuple of float or Quantity, optional
            Center of the disk, as xs (default: the center of the potential).
        ngrid : int, optional
            Number of grid points in radius (spaced logarithmically from 1e-3 extent to extent) and in azimuth for the search (default: 64).
        niter : int, optional
            Number of Newton steps that refine each image (default: 20).
        tol : float, optional
            Images are kept when their source position is within tol times extent of the source (default: 1e-10).
        **kwargs
            Keywords of galpy.lensing.deflection and hessian (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        tuple of arrays
            (theta_x, theta_y) of the images, in radians, or as a Quantity in arcseconds, ordered by increasing theta_x; arrays of length zero when there is none in the disk.

        Notes
        -----
        The image plane is triangulated on a polar grid and every triangle whose map to the source plane contains the source gives a starting point, which is refined by Newton's method with the Jacobian of the lens equation; see the header of ``galpy/lensing/Lens.py`` for references. Every returned image satisfies the lens equation to tol times extent; starting points that do not reach this and repeated images (closer than 1e-6 times extent) are dropped.

        On the jax and torch backends, the positions are differentiable with respect to the source position and the parameters of the lens, but the search depends on their values, so it cannot be compiled.

        What is not found. (i) A pair of images that is about to merge, for a source very close to a caustic: grid triangles that a critical curve crosses are subdivided to find these, and with the default ngrid all four images of a singular isothermal ellipsoid (axis ratio 0.7, external shear 0.03) were found for sources down to 1e-5 (fold) and 1e-4 (cusp) Einstein radii inside the caustic; closer than that, increase ngrid. (ii) An image closer to the center than 1e-3 extent in a lens that is singular there (e.g., the faint second image of a singular isothermal sphere for a source within 1e-3 extent of its outer caustic); a lens that is smooth within that radius has its central image found. A lens whose central density diverges as steeply as that of the singular isothermal sphere has no central image. Use Lens.magnification, Lens.arrival_time, and Lens.time_delays on the result.

        - 2026-12-21 - Written - Bovy (UofT)

        """
        bx, by, kwargs = self._parse_angles(xs, ys, kwargs)
        # floats, because a 0-d array does not combine with a torch tensor
        extent = float(_values(self._parse_angles(extent, 0.0, {})[0]))
        center = tuple(
            float(c) for c in _values(*self._parse_angles(center[0], center[1], {})[:2])
        )
        fields = (self._Dd, self._strength, self._shear, self._kappa_ext)
        tx, ty = _image_starting_points(
            self._pot, bx, by, *fields, center, extent, ngrid, **kwargs
        )
        tx, ty, residual = _refine_images(
            self._pot,
            *_onto(bx)(tx, ty),
            bx,
            by,
            *fields,
            niter,
            # largest step: the radial size of the outermost cells
            extent * (1.0 - 10.0 ** (-3.0 / (ngrid - 1))),
            **kwargs,
        )
        # Those that solve the lens equation, by increasing theta_x, without
        # repeats: the same image reached from neighboring triangles
        vx, vy, residual = _values(tx, ty, residual)
        keep = numpy.flatnonzero(residual < tol * extent)
        keep = keep[numpy.lexsort((vy[keep], vx[keep]))]
        images = []
        for ii in keep:
            if not numpy.any(
                numpy.sqrt((vx[images] - vx[ii]) ** 2.0 + (vy[images] - vy[ii]) ** 2.0)
                < 1e-6 * extent
            ):
                images.append(ii)
        images = numpy.array(images, dtype=int)
        if is_backend_array(tx):
            xp = get_namespace(tx)
            images = xp.asarray(images)
        return tx[images], ty[images]

    def _critical_curves(self, extent, center, ngrid, niter, kwargs):
        ref, _, kwargs = self._parse_angles(0.0, 0.0, kwargs)
        # floats, because a 0-d array does not combine with a torch tensor
        extent = float(_values(self._parse_angles(extent, 0.0, {})[0]))
        center = tuple(
            float(c) for c in _values(*self._parse_angles(center[0], center[1], {})[:2])
        )
        return (
            _critical_curves(
                self._pot,
                self._Dd,
                self._strength,
                self._shear,
                self._kappa_ext,
                center,
                extent,
                ngrid,
                niter,
                ref=ref,
                **kwargs,
            ),
            kwargs,
        )

    def _angle_output(self, value, kwargs):
        # galpy's physical output for an angle in radians
        return physical_conversion("angle-arcsec")(lambda obj, **kw: value)(
            self, **conversion.extract_physical_kwargs(dict(kwargs))
        )

    def critical_curves(self, extent, center=(0.0, 0.0), ngrid=64, niter=3, **kwargs):
        """
        The critical curves of the lens, where the magnification of a point source is infinite, within a disk on the sky.

        Parameters
        ----------
        extent : float or Quantity
            Radius of the disk that is searched: radians as a float, or a Quantity with units of angle or of length in the lens plane; a few times the Einstein radius.
        center : tuple of float or Quantity, optional
            Center of the disk, as extent (default: the center of the potential).
        ngrid : int, optional
            Number of grid points in radius (spaced logarithmically from 1e-3 extent to extent) and in azimuth on which the curves are traced (default: 64).
        niter : int, optional
            Number of Newton steps that move each point onto the curve (default: 3).
        **kwargs
            Keywords of galpy.lensing.hessian (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        list of tuple of arrays
            (theta_x, theta_y) of the points along each critical curve, in radians, or as a Quantity in arcseconds, in order along the curve; the first point is repeated at the end of a closed curve.

        Notes
        -----
        The curves are the zero contour of the determinant of the Jacobian of the lens equation on a polar grid, traced with matplotlib's contourpy and then refined; see the header of ``galpy/lensing/Lens.py``. Curves closer to the center than 1e-3 extent or farther than extent are not found, and a curve is only as detailed as the grid: about ngrid points per curve. This is a diagnostic and plotting tool.

        - 2026-12-21 - Written - Bovy (UofT)

        """
        curves, _ = self._critical_curves(extent, center, ngrid, niter, kwargs)
        return [
            (self._angle_output(tx, kwargs), self._angle_output(ty, kwargs))
            for tx, ty in curves
        ]

    def caustics(self, extent, center=(0.0, 0.0), ngrid=64, niter=3, **kwargs):
        """
        The caustics of the lens: the critical curves mapped to the source plane with the lens equation.

        Parameters
        ----------
        extent : float or Quantity
            Radius of the disk in the image plane that is searched for critical curves: radians as a float, or a Quantity with units of angle or of length in the lens plane; a few times the Einstein radius.
        center : tuple of float or Quantity, optional
            Center of the disk, as extent (default: the center of the potential).
        ngrid : int, optional
            Number of grid points in radius (spaced logarithmically from 1e-3 extent to extent) and in azimuth on which the critical curves are traced (default: 64).
        niter : int, optional
            Number of Newton steps that move each point onto the critical curve (default: 3).
        **kwargs
            Keywords of galpy.lensing.hessian (t, n, rmin, method, nu, n_ellipsoidal) and of galpy's physical output (use_physical, quantity).

        Returns
        -------
        list of tuple of arrays
            (beta_x, beta_y) of the points along each caustic, in radians, or as a Quantity in arcseconds, in the order of Lens.critical_curves. The number of images of a point source changes by two when the source crosses a caustic.

        Notes
        -----
        A singular isothermal lens has, besides these, a "cut" that is not a caustic: the limit of the source positions with a second image, which is the map of the center and across which the number of images changes by one.

        - 2026-12-21 - Written - Bovy (UofT)

        """
        curves, kwargs_int = self._critical_curves(extent, center, ngrid, niter, kwargs)
        out = []
        for tx, ty in curves:
            ax, ay = _deflection(
                self._pot,
                tx,
                ty,
                self._Dd,
                self._strength,
                self._shear,
                self._kappa_ext,
                **kwargs_int,
            )
            out.append(
                (
                    self._angle_output(tx - ax, kwargs),
                    self._angle_output(ty - ay, kwargs),
                )
            )
        return out

.. _notes_cylspline:

Potentials as splines in cylindrical coordinates
================================================

This note explains how :class:`galpy.potential.CylSplinePotential` represents a potential, how it solves Poisson's equation for a density, and how accurate this is. The code is in ``CylSplinePotential.py``, with the evaluation also in ``CylSplinePotential.c``.

The representation
------------------

The potential is a sum over azimuthal harmonics,

.. math::

   \Phi(R,\phi,z) = \sum_{m=0}^{M-1}\left[\Phi_m^{c}(R,z)\,\cos m\phi+\Phi_m^{s}(R,z)\,\sin m\phi\right]\,,

and each harmonic (the superscripts are dropped below) is

.. math::

   \Phi_m(R,z) = \tanh^{p}(u)\;g_m(u,v)\,,\qquad u = \mathrm{arcsinh}\frac{R}{R_s}\,,\quad v = \mathrm{arcsinh}\frac{|z|}{z_s}\,,

where :math:`g_m` is a quintic spline in both :math:`u` and :math:`v` on a uniform grid. The grid is therefore linear in :math:`R` below ``Rscale`` (:math:`R_s`) and logarithmic above it, and the same in :math:`z` with ``zscale`` (:math:`z_s`).

**The axis.** Close to the axis, a harmonic of a smooth potential is :math:`R^m` times a function of :math:`R^2`. Because :math:`\tanh u = R/\sqrt{R^2+R_s^2}`, the factor in front takes care of the lowest powers, with

.. math::

   p = 0\ (m=0)\,,\qquad p = 1\ (m\ \mathrm{odd})\,,\qquad p = 2\ (m\ \mathrm{even},\,m\geq2)\,.

What remains is even in :math:`u`, so that :math:`\partial g_m/\partial u=0` at :math:`u=0`. This makes the forces and the density finite and continuous on the axis: for example, the terms :math:`\partial_R\Phi_1/R-\Phi_1/R^2` of the Laplacian are each infinite there, but not their sum. The full power, :math:`p=m`, is not used, because the splines would then have to represent :math:`\Phi_m/R^m`, in which small errors close to the axis are amplified.

**The plane.** When the potential is symmetric around :math:`z=0`, :math:`\partial g_m/\partial v=0` at :math:`v=0`. Otherwise (``zsym=False``), the parts that are even and odd in :math:`z` have their own splines in :math:`|z|`. The odd part is zero and has a second derivative of zero at :math:`v=0`.

**All derivatives are exact.** The forces and second derivatives follow from the chain rule applied to the splines, for example,

.. math::

   \frac{\partial\Phi_m}{\partial R} = \frac{1}{\sqrt{R^2+R_s^2}}\,\frac{\partial}{\partial u}\left[\tanh^p(u)\,g_m\right]\,,

and the density is their Laplacian divided by :math:`4\pi`. The forces are therefore exactly those of the potential, and orbits conserve their energy as well as in any other potential. Inside the grid, the potential has continuous fourth derivatives and the density has continuous second derivatives. The exceptions are :math:`z=0` and :math:`R=0`, where only the first derivative of the splines is set to zero, so that the density can have a cusp there, like that of an exponential disk. On the axis, the Laplacian is :math:`2\,\partial^2\Phi_0/\partial R^2+\partial^2\Phi_0/\partial z^2`.

From a potential
----------------

``from_potential`` evaluates the potential on the grid at ``phi_order`` equidistant azimuths and obtains the harmonics as sums over these, which is a Fourier transform. The coefficients of a quintic spline with :math:`n` points in one direction are :math:`n+4` numbers. They follow from the values at the points, the conditions at zero above, and the condition that the fifth derivative is continuous at the interior points closest to the edges ("not a knot"). For :math:`m=1` and 2, :math:`g_m(0)=0/0`; the value there is not used, but replaced by the condition that also the third derivative is zero.

From a density: Poisson's equation
----------------------------------

``from_density`` solves

.. math::

   \frac{1}{R}\frac{\partial}{\partial R}\left(R\,\frac{\partial\Phi_m}{\partial R}\right)-\frac{m^2}{R^2}\,\Phi_m+\frac{\partial^2\Phi_m}{\partial z^2} = 4\pi\rho_m\,,

where :math:`\rho_m` are the harmonics of the density. Multiply this by :math:`R` and a function :math:`\chi`, integrate over the quadrant :math:`R\geq0`, :math:`z\geq0`, and integrate by parts. For :math:`\chi=0` at the outer edges, this gives the weak form

.. math::

   \iint\mathrm{d}R\,\mathrm{d}z\,\left[R\,\frac{\partial\chi}{\partial R}\frac{\partial\Phi_m}{\partial R}+\frac{m^2}{R}\,\chi\,\Phi_m+R\,\frac{\partial\chi}{\partial z}\frac{\partial\Phi_m}{\partial z}\right] = -4\pi\iint\mathrm{d}R\,\mathrm{d}z\,R\,\chi\,\rho_m\,.

There are no terms from :math:`R=0`, where the factor :math:`R` is zero, nor from :math:`z=0` for the part that is even in :math:`z`: that its derivative is zero there is the "natural" boundary condition of the weak form, which the solution obeys, to the accuracy of the splines, without imposing it. For the part that is odd in :math:`z`, the functions are zero at :math:`z=0`.

The Galerkin method takes for :math:`\Phi_m` a combination of B-splines,

.. math::

   \Phi_m = \sum_{ij}c_{ij}\,A_i(u)\,B_j(v)\,,\qquad A_i(u) = \tanh^p(u)\,B_i(u)\,,

and requires the weak form for each :math:`\chi=A_iB_j`. For the given potential at the outer edges, the solution is the combination for which the integral of :math:`|\nabla(\Phi-\Phi_\mathrm{true})|^2` is the smallest: no other coefficients give better forces in this sense. Only the density itself is needed, not its derivatives.

**A direct solution.** Because :math:`R` depends only on :math:`u` and :math:`z` only on :math:`v`, all integrals on the left are products of integrals in one dimension. With :math:`J_u=\mathrm{d}R/\mathrm{d}u` and :math:`J_v=\mathrm{d}z/\mathrm{d}v`,

.. math::

   K^u_{ij} & = \int\mathrm{d}u\,\left[\frac{R}{J_u}\,A_i'A_j'+\frac{m^2J_u}{R}\,A_iA_j\right]\,,\\
   M^u_{ij} & = \int\mathrm{d}u\,R\,J_u\,A_iA_j\,,\\
   K^v_{ij} & = \int\mathrm{d}v\,\frac{B_i'B_j'}{J_v}\,,\\
   M^v_{ij} & = \int\mathrm{d}v\,J_v\,B_iB_j\,,

and

.. math::

   F_{ij} = -4\pi\iint\mathrm{d}u\,\mathrm{d}v\,R\,J_u\,J_v\,A_i\,B_j\,\rho_m\,,

the equations are

.. math::

   K^u\,c\,M^v+M^u\,c\,K^v = F\,.

Let the columns of :math:`E^u` be the generalized eigenvectors of :math:`K^u` and :math:`M^u`: :math:`K^u\,E^u=M^u\,E^u\,\Lambda^u` with :math:`\Lambda^u` the diagonal matrix of eigenvalues :math:`\lambda^u_k` and :math:`(E^u)^T\,M^u\,E^u=1`; similarly for :math:`v`. In these bases the equations are diagonal, and

.. math::

   c = E^u\,\tilde{c}\,(E^v)^T\,,\qquad \tilde{c}_{kl} = \frac{\left[(E^u)^TF\,E^v\right]_{kl}}{\lambda^u_k+\lambda^v_l}\,.

This takes two small eigenvalue problems and a few products of matrices for each harmonic, without iterations.

**Rounding errors.** The eigenvalues span many orders of magnitude, because the grid does, and rounding errors in :math:`K` and :math:`M` would spoil the smallest ones. These are the ones that matter most, because they are in the denominator. The integrals are sums over quadrature points, so that :math:`K=S_K^TS_K` and :math:`M=S_M^TS_M`, where the rows of :math:`S_K` and :math:`S_M` are the functions at each point times the square root of its weight. With the decomposition :math:`S_M=QT`, where :math:`T` is triangular, the square roots of the eigenvalues are the singular values of :math:`S_KT^{-1}`, and the eigenvectors are :math:`T^{-1}` times its right singular vectors. The products :math:`K` and :math:`M` are never formed.

**The quadrature** has five Gauss-Legendre points in each cell in each direction. The first cells, next to :math:`R=0` and :math:`z=0`, are divided further, each part half the size of the next, for densities that have a cusp.

**The outer edge.** Poisson's equation is solved on a grid that is 100 times larger than that of the final splines. That only takes a few tens of points more in each direction, because the grid is logarithmic. At its edge, the potential is set to that of a point mass, :math:`-M/r`, for :math:`m=0` and to zero for all other harmonics. The multipole of order :math:`l` that this leaves out is suppressed within the final grid by about :math:`100^{-(2l+1)}`.

For a density that declines as a power law, :math:`\rho\propto r^{-\alpha}` with :math:`\alpha>2`, the mass outside of the larger grid, :math:`r>r_e`, also contributes the constant

.. math::

   -4\pi\int_{r_e}^\infty\mathrm{d}r\,r\,\rho(r) = -\frac{4\pi\,\rho(r_e)\,r_e^2}{\alpha-2}\,,

which is added with :math:`\rho(r_e)` and :math:`\alpha` from the spherical average of the density at :math:`r_e` and :math:`r_e/2`. This is approximate, but does not affect the forces.

Outside of the grid
-------------------

Outside of the grid, each harmonic is a sum of multipoles. For harmonic :math:`m`, these are

.. math::

   \frac{P_l^m(z/r)}{r^{l+1}}\qquad\mathrm{and}\qquad r^{2-s}\,P_l^m(z/r)\,,

for the five lowest values of :math:`l` (:math:`l=m,m+2,\ldots`, or :math:`l=m,m+1,\ldots` for ``zsym=False``), and a constant for :math:`m=0`. The first kind is the potential of the mass inside. The second kind is the potential of a density proportional to :math:`r^{-s}P_l^m`, such as the outer parts of a halo. The coefficients are those that fit the potential and the forces of the splines best along the edge of the grid, and the slope :math:`s` is the one for which the fit of the :math:`m=0` part is best. The potential and forces therefore have a small jump at the edge, which is why the grid should include the region of interest.

To be exact on the axis, where the angular derivatives of :math:`P_l^m` are 0/0 when they are computed from recursion relations, the code uses

.. math::

   P_l^m(z/r) = (-1)^m\left(\frac{R}{r}\right)^m\,\frac{\mathrm{d}^mP_l(x)}{\mathrm{d}x^m}\Bigg|_{x=z/r}\,.

Each term is then :math:`R^m\,r^a\,Q(z/r)` with a polynomial :math:`Q`, and so are its derivatives with respect to :math:`R` and :math:`z`.

Accuracy
--------

For a grid with spacing :math:`h` in :math:`u` and :math:`v`, the errors of quintic splines are proportional to :math:`h^6` for the potential, :math:`h^5` for the forces, and :math:`h^4` for the density. For example, for ``MiyamotoNagaiPotential(a=0.5,b=0.1)`` with the default ``Rmax``, ``zmax``, ``Rscale``, and ``zscale``, the root-mean-square errors at 2,000 random points with :math:`0.03<R<10` and :math:`0.01<z<10` from ``from_density`` are

.. list-table::
   :header-rows: 1

   * - ``nR = nz``
     - Potential (relative)
     - Force (relative)
     - Density (relative to that at R=0.1, z=0)
   * - 20
     - :math:`4\times10^{-6}`
     - :math:`2\times10^{-4}`
     - :math:`6\times10^{-4}`
   * - 40
     - :math:`1\times10^{-8}`
     - :math:`1\times10^{-6}`
     - :math:`6\times10^{-6}`
   * - 80
     - :math:`1\times10^{-10}`
     - :math:`2\times10^{-8}`
     - :math:`2\times10^{-7}`
   * - 160
     - :math:`2\times10^{-12}`
     - :math:`5\times10^{-10}`
     - :math:`1\times10^{-8}`

not counting a constant in the potential. From 80 to 160 points, these decrease with the powers 6.1, 5.1, and 4.0 of the spacing. Densities that are not smooth on the scale of the grid do worse. The forces of the disks and the bulge of ``McMillan17``, which has a gas disk with a scale height of 45 pc and a hole in its center, have relative errors of :math:`2\times10^{-8}` or less with 120 points, compared to a direct integration of their density.

For potentials that depend on :math:`\phi`, the number of harmonics ``M`` also limits the accuracy. Sharp features in azimuth, such as the narrow end of a bar, need more of them.

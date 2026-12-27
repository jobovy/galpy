.. _lensing-api:

Lensing (``galpy.lensing``)
===========================

``galpy.lensing`` contains tools for computing the
gravitational-lensing properties of galpy potentials. The line of
sight is the *z* axis of the potential and the lens plane is its
(*x*, *y*) plane. To view a potential from another direction, orient it
with ``RotateAndTiltWrapperPotential``.

The general functions project a potential along the line of sight to
give its surface density, the deflection of a light ray, the Hessian
of the projected potential, and the projected potential that gives the
lensing potential. They work for any potential that implements the
density, the forces, and the second derivatives. No factor of the speed
of light or of the distances is applied to these projections.

How each component of a potential is projected is set by the
``method`` keyword. By default, ellipsoidal potentials (such as
``TriaxialNFWPotential``) that are not inside a wrapper and some
spherical potentials
(``NFWPotential``, ``HernquistPotential``, ``JaffePotential``, and
``PowerSphericalPotential`` with 1 < ``alpha`` < 3) use fast expressions
that do not require integrating the forces along the line of sight and
that use closed forms where these are available. All other components
are integrated numerically along the line of sight. Use
``method="los"`` to integrate all components along the line of sight
or ``method="ellipsoidal"`` to require the fast expressions for all
components.

Deflection and Hessian are closed forms, without a numerical integral
that has to converge, for the following ellipsoidal potentials, whatever
their axis ratios and orientation: ``PowerTriaxialPotential`` (including
the isothermal ellipsoid, ``alpha=2``), ``TriaxialNFWPotential``,
``TriaxialHernquistPotential``, and ``TriaxialJaffePotential``. Close to
the two foci of the projected ellipse with the scale radius as its
semi-major axis, where the closed forms of the last three are
differences of large terms, a quadrature with a fixed number of nodes
is used instead. For ``TriaxialGaussianPotential``, deflection and
Hessian are closed forms unless the projection is nearly, but not
exactly, round. The lensing potential is a closed form for
``PowerTriaxialPotential``, ``TriaxialNFWPotential``,
``TriaxialHernquistPotential``, and ``TriaxialJaffePotential``; for
``TriaxialGaussianPotential`` it is a path integral of the deflection. The
closed forms of ``TriaxialNFWPotential``,
``TriaxialHernquistPotential``, and ``TriaxialJaffePotential`` have been
checked between 1e-150 and 1e30 scale radii from the center and return
``nan`` at positions outside this range (the center itself excepted). With
JAX and PyTorch, quadratures are also used for shapes that are given as
arrays and are nearly round in projection.

The distance-dependent functions combine these projections with the
angular-diameter distances from the observer to the deflector (``Dd``),
from the observer to the source (``Ds``), and from the deflector to the
source (``Dds``). The distances are always given explicitly; no
cosmology is assumed.

The ``Lens`` class represents a lens at given distances, optionally
with external shear and convergence. In addition to the quantities
above, it can find the images of a point source, trace critical curves
and caustics, and compute arrival times and time delays (which require
the redshift of the deflector). Positions given as floats are angles in
radians for the methods of ``Lens``, but lengths in the lens plane in
internal units for the functions of ``galpy.lensing``.

General functions
-----------------

Use as ``galpy.lensing.function(Pot, x, y, ...)``

.. toctree::
   :maxdepth: 1

   deflection <lensingdeflection.rst>
   hessian <lensinghessian.rst>
   lensing_potential <lensinglensing_potential.rst>
   surface_density <lensingsurface_density.rst>

Distance-dependent functions
----------------------------

.. toctree::
   :maxdepth: 1

   convergence <lensingconvergence.rst>
   critical_surface_density <lensingcritical_surface_density.rst>
   magnification <lensingmagnification.rst>
   reduced_deflection <lensingreduced_deflection.rst>
   shear <lensingshear.rst>

The Lens class
--------------

Initialization
++++++++++++++

.. toctree::
   :maxdepth: 1

   Lens <lensinglensinit.rst>

Methods
+++++++

Use as ``Lens-instance.method(...)``

.. toctree::
   :maxdepth: 1

   arrival_time <lensinglensarrival_time.rst>
   caustics <lensinglenscaustics.rst>
   convergence <lensinglensconvergence.rst>
   critical_curves <lensinglenscritical_curves.rst>
   critical_surface_density <lensinglenscritical_surface_density.rst>
   deflection <lensinglensdeflection.rst>
   fermat_potential <lensinglensfermat_potential.rst>
   hessian <lensinglenshessian.rst>
   image_positions <lensinglensimage_positions.rst>
   lensing_potential <lensinglenslensing_potential.rst>
   magnification <lensinglensmagnification.rst>
   shear <lensinglensshear.rst>
   source_position <lensinglenssource_position.rst>
   time_delays <lensinglenstime_delays.rst>

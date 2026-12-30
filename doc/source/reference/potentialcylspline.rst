.. _cylspline_potential:

Cylindrical-spline potential
============================

``CylSplinePotential`` represents any potential by quintic splines in :math:`(R,z)`,
one for each azimuthal harmonic. Its forces, second derivatives, and density are the
exact derivatives of the splined potential. This makes it a good choice for potentials
that are slow to evaluate, especially those of thin disks, which a multipole expansion
does not represent well.

See the `Spline Potentials tutorial <../tutorials/potentials/cylspline.html>`__ for examples and
advice on choosing the grid.

To represent an existing potential, do

>>> from galpy import potential
>>> dp= potential.DoubleExponentialDiskPotential(hr=1./3.,hz=1./27.)
>>> cp= potential.CylSplinePotential.from_potential(dp)

To obtain the potential of a density, do

>>> import numpy
>>> dens= lambda R,z: numpy.exp(-3.*R-27.*numpy.fabs(z))
>>> cp= potential.CylSplinePotential.from_density(dens)

This solves Poisson's equation for the splines themselves. It works equally well for thin
disks, thick disks, bars, and halos, and there is no need to choose a basis or a maximum
multipole. For the disk in this example, it takes about 0.1 s and the relative errors in
the forces are about 1e-6 or less. The density can also be a function of ``R``, ``z``, and
``phi``, or the density of another potential. The density is evaluated at about 500,000
points for each azimuth, so it should be a function that accepts arrays. The potential
is zero at infinity, up to a small constant for halos that extend far beyond the grid.

The splines are also implemented in C, including the second derivatives, so orbits and
action-angle coordinates can use the fast C code. The disks and the bulge of the
``McMillan17`` potential in ``galpy.potential.mwpotentials``, for example, are
``CylSplinePotential`` instances: the relative errors in their forces are about 1e-8, and
orbits integrate about ten times faster than with the expansions that galpy used before.

The grid is linear in ``R`` and ``z`` below ``Rscale`` and ``zscale`` and logarithmic
above them. About a third of the smallest scale length and the smallest scale height
work well.

For a non-axisymmetric potential, ``M`` sets the number of azimuthal harmonics, and a
potential that is not symmetric around the plane needs ``zsym=False``:

>>> bp= potential.SoftenedNeedleBarPotential(a=0.5,b=0.4,c=0.3,pa=0.)
>>> cbp= potential.CylSplinePotential.from_potential(bp,M=17,phisym=True)

With ``phisym=True``, the potential (or density) is assumed to be symmetric around both
``x=0`` and ``y=0``, like that of a bar that is aligned with these axes. This makes the
set-up up to about four times faster. Rotate the result with
``SolidBodyRotationWrapperPotential`` to have a bar at another angle.

A potential that is only known on a grid can be given as the values of its harmonics at
the points returned by ``CylSplinePotential.grid``:

>>> R,z= potential.CylSplinePotential.grid(nR=60,nz=60,Rmax=20.,zmax=20.)
>>> Phi= potential.MiyamotoNagaiPotential(a=0.5,b=0.1)(R[:,None],z)
>>> cp= potential.CylSplinePotential(Phi_cos=[Phi],Rmax=20.,zmax=20.)

The potential can be evaluated with ``jax`` and ``torch`` arrays, on a CPU or GPU, and all
of its derivatives with respect to the coordinates are exact. It can also be differentiated
with respect to the parameters of the potential or density that it represents, for example,

>>> import jax
>>> jax.config.update("jax_enable_x64",True)
>>> def Rforce(a):
...     mp= potential.MiyamotoNagaiPotential(a=a,b=0.1)
...     return potential.CylSplinePotential.from_potential(mp).Rforce(1.,0.1)
>>> jax.grad(Rforce)(0.5)

Outside of the grid, the potential is extrapolated with multipoles that are fit to the
potential and forces at the edge. This is approximate, so choose ``Rmax`` and ``zmax``
such that the grid covers the region of interest.

The representation, the solution of Poisson's equation, and their accuracy are explained in
:ref:`notes_cylspline`.

.. autoclass:: galpy.potential.CylSplinePotential
   :members: __init__, from_potential, from_density, grid

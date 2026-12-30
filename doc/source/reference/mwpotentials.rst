.. _mwpotentials:

Milky Way potentials (``galpy.potential.mwpotentials``)
=======================================================

``galpy.potential.mwpotentials`` contains models of the Milky Way from the literature. A
model is set up when it is first used, which takes up to about ten seconds for some of
them. See the `Milky Way-like Potentials tutorial
<../tutorials/potentials/milky_way_potentials.html>`__ for examples.

Axisymmetric models
-------------------

=================================================  ===================================================
Name                                               Reference
=================================================  ===================================================
``MWPotential2014``                                `Bovy (2015) <https://ui.adsabs.harvard.edu/abs/2015ApJS..216...29B>`__
``McMillan17``                                     `McMillan (2017) <https://ui.adsabs.harvard.edu/abs/2017MNRAS.465...76M>`__
``Cautun20``                                       `Cautun et al. (2020) <https://ui.adsabs.harvard.edu/abs/2020MNRAS.494.4291C>`__
``Irrgang13I``, ``Irrgang13II``,                   `Irrgang et al. (2013) <https://ui.adsabs.harvard.edu/abs/2013A%26A...549A.137I>`__
``Irrgang13III``
``DehnenBinney98I``, ``DehnenBinney98II``,         `Dehnen & Binney (1998) <https://ui.adsabs.harvard.edu/abs/1998MNRAS.294..429D>`__
``DehnenBinney98III``, ``DehnenBinney98IV``
=================================================  ===================================================

Except for ``MWPotential2014``, these have physical outputs turned on, with the ``ro`` and
``vo`` of the model; ``galpy.util.conversion.get_physical`` returns these.

Models with a bar
-----------------

Models with a rotating bar are in ``galpy.potential.mwpotentials.bar``:

>>> from galpy.potential.mwpotentials.bar import Sormani22

The Sun is at azimuth zero. The near end of the bar is at positive azimuth, which is at
positive Galactic longitude, and the bar rotates in the direction of the disk, so its
pattern speed is positive. At ``t=0``, the bar is where it is today.

``Sormani22`` uses the default parameters of the following function, which sets up the model
with another pattern speed or angle of the bar. Only the first model takes time to set up.

.. autofunction:: galpy.potential.mwpotentials.bar.define_sormani22_model

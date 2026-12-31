.. _mwpotentials:

Milky Way potentials (``galpy.potential.mwpotentials``)
=======================================================

``galpy.potential.mwpotentials`` contains models of the Milky Way from the literature. A
model is set up when it is first used, which takes up to about ten seconds for some of
them (half a minute for spiral arms). See the `Milky Way-like Potentials tutorial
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

===============  =========================================================================
Name             Reference
===============  =========================================================================
``Sormani22``    `Sormani et al. (2022) <https://ui.adsabs.harvard.edu/abs/2022MNRAS.514L...5S>`__: the bar region
``Hunter24``     `Hunter et al. (2024) <https://ui.adsabs.harvard.edu/abs/2024A%26A...692A.216H>`__: the entire Galaxy, optionally with spiral arms
``BanikBovy19``  `Banik & Bovy (2019) <https://ui.adsabs.harvard.edu/abs/2019MNRAS.484.2009B>`__: ``MWPotential2014`` with a bar instead of its bulge
``Khalil25``     `Khalil et al. (2025) <https://ui.adsabs.harvard.edu/abs/2025A%26A...699A.263K>`__: the plane of the disk, with a bar and two sets of spiral arms
===============  =========================================================================

For example,

>>> from galpy.potential.mwpotentials.bar import Sormani22

The Sun is at azimuth zero. The near end of the bar is at positive azimuth, which is at
positive Galactic longitude, and the bar rotates in the direction of the disk, so its
pattern speed is positive. At ``t=0``, the bar is where it is today.

These models use the default parameters of the following functions, which set up a model with
another pattern speed or angle of the bar. Only the first use of a model takes time.

.. autofunction:: galpy.potential.mwpotentials.bar.define_sormani22_model

.. autofunction:: galpy.potential.mwpotentials.bar.define_hunter24_model

.. autofunction:: galpy.potential.mwpotentials.bar.define_banikbovy19_model

.. autofunction:: galpy.potential.mwpotentials.bar.define_khalil25_model

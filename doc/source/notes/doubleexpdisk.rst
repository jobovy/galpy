.. _notes_doubleexpdisk:

The potential of a double exponential disk
==========================================

This note derives the integration rule that :class:`galpy.potential.DoubleExponentialDiskPotential` uses, in Python (``DoubleExponentialDiskPotential.py``) and in C (``DoubleExponentialDiskPotential.c``).

The integrals
-------------

The density is :math:`\rho(R,z) = \rho_0\,e^{-\alpha R-\beta|z|}`, with :math:`\alpha = 1/h_R` and :math:`\beta = 1/h_z`; :math:`\rho_0 = 1` below. The Hankel transform of its radial part is

.. math::

   \int_0^\infty \mathrm{d}R\,R\,J_0(kR)\,e^{-\alpha R} = \frac{\alpha}{(\alpha^2+k^2)^{3/2}}\,.

For each :math:`k`, the Poisson equation is then an ordinary differential equation in :math:`z`, which has the solution with a continuous slope at :math:`z=0` (`Kuijken & Gilmore 1989 <https://ui.adsabs.harvard.edu/abs/1989MNRAS.239..571K/abstract>`__)

.. math::

   \Phi(R,z) = -4\pi\alpha \int_0^\infty \mathrm{d}k\,J_0(kR)\,\frac{1}{(\alpha^2+k^2)^{3/2}}\,\frac{\beta e^{-k|z|}-k e^{-\beta|z|}}{\beta^2-k^2}\,.

The last factor is finite at :math:`k=\beta`, but it cannot be computed as written close to it. With

.. math::

   d(k) = \frac{e^{-k|z|}-e^{-\beta|z|}}{\beta-k}\,,

it is :math:`[e^{-\beta|z|}+\beta\,d(k)]/(\beta+k)`, where :math:`d(k)` follows from ``expm1`` of :math:`-|\beta-k||z|` times the larger of the two exponentials, without cancellation or overflow. The forces and second derivatives follow by differentiating under the integral. All are of the form

.. math::

   I = \int_0^\infty \mathrm{d}k\,f(k)\,B(kR)\,,\qquad f(k) = \frac{g(k)}{(\alpha^2+k^2)^{3/2}\,(\beta+k)}\,,

where :math:`E=e^{-\beta|z|}` and

.. list-table::
   :header-rows: 1

   * - Function
     - Prefactor
     - :math:`g(k)`
     - :math:`B(x)`
   * - :math:`\Phi`
     - :math:`-4\pi\alpha`
     - :math:`E+\beta d`
     - :math:`J_0(x)`
   * - :math:`F_R`
     - :math:`-4\pi\alpha`
     - :math:`k\,(E+\beta d)`
     - :math:`J_1(x)`
   * - :math:`F_z`
     - :math:`-4\pi\alpha\beta\,\mathrm{sign}(z)`
     - :math:`k\,d`
     - :math:`J_0(x)`
   * - :math:`\partial^2\Phi/\partial R^2`
     - :math:`4\pi\alpha`
     - :math:`k^2\,(E+\beta d)`
     - :math:`J_0(x)-J_1(x)/x`
   * - :math:`\partial^2\Phi/\partial z^2`
     - :math:`4\pi\alpha\beta`
     - :math:`k\,(E-k d)`
     - :math:`J_0(x)`
   * - :math:`\partial^2\Phi/\partial R\partial z`
     - :math:`-4\pi\alpha\beta\,\mathrm{sign}(z)`
     - :math:`k^2\,d`
     - :math:`J_1(x)`

In the plane, the integrands only decay as a power of :math:`k` while they oscillate, which makes a direct integration slow. We split the integral at :math:`k_0 = K/R`, with :math:`K=10`.

Beyond the split: a complex contour
-----------------------------------

For real :math:`x`, :math:`J_\nu(x) = \mathrm{Re}\,H_\nu(x)`, with :math:`H_\nu` the Hankel function of the first kind, and :math:`f` is real. Therefore

.. math::

   \int_{k_0}^\infty \mathrm{d}k\,f(k)\,J_\nu(kR) = \mathrm{Re}\int_{k_0}^\infty \mathrm{d}k\,f(k)\,H_\nu(kR)\,.

The singularities of :math:`f` are branch points at :math:`k=\pm i\alpha` and a pole at :math:`k=-\beta`. None is in the quadrant :math:`\mathrm{Re}\,k\geq k_0`, :math:`\mathrm{Im}\,k\geq 0`, where :math:`|e^{-k|z|}|\leq 1` and :math:`H_\nu(kR)` decays as :math:`e^{-R\,\mathrm{Im}\,k}`. By Cauchy's theorem, and because the arc at infinity does not contribute, the path can go straight up from :math:`k_0` instead: :math:`k = (K+iy)/R` with :math:`0<y<\infty`. With the scaled function :math:`\tilde{H}_\nu(x) = e^{-ix}H_\nu(x)`, this gives

.. math::

   \int_{k_0}^\infty \mathrm{d}k\,f(k)\,J_\nu(kR) = \frac{1}{R}\,\mathrm{Re}\int_0^\infty \mathrm{d}y\,e^{-y}\;i\,e^{iK}\,\tilde{H}_\nu(K+iy)\;f\!\left(\frac{K+iy}{R}\right)\,.

The oscillation has become an exponential decay, and what multiplies :math:`e^{-y}` is smooth: in :math:`kR`, the path stays at least a distance :math:`K` from the singularities of :math:`f` and from that of :math:`H_\nu` at zero. Gauss-Laguerre quadrature with nodes :math:`y_j` and weights :math:`w_j` is thus accurate with few nodes,

.. math::

   \int_{k_0}^\infty \mathrm{d}k\,f(k)\,J_\nu(kR) \approx \frac{1}{R}\,\mathrm{Re}\sum_j W_{\nu j}\,f\!\left(\frac{K+iy_j}{R}\right)\,,\qquad W_{\nu j} = i\,w_j\,e^{iK}\,\tilde{H}_\nu(K+iy_j)\,.

The weights :math:`W_{\nu j}` do not depend on the disk or on the point. They are computed once in Python (``_TAIL_H``, including the combination :math:`W_{0j}-W_{1j}/(K+iy_j)` for :math:`\partial^2\Phi/\partial R^2`) and are passed to C, which therefore does not need complex Bessel functions. The factor :math:`e^{-k|z|}` oscillates along the path when :math:`|z|>R`, but is then smaller than :math:`e^{-K|z|/R}`.

Up to the split: panels in arcsinh(k)
-------------------------------------

For :math:`0<k<k_0`, :math:`B(kR)` has at most a few oscillations and :math:`f` varies on the scales :math:`\alpha`, :math:`\beta`, and :math:`1/|z|`, which can all be much smaller than :math:`k_0`. We therefore substitute

.. math::

   k = \kappa\sinh s\,,\qquad \kappa = \min\left(\alpha,\,4\beta,\,\frac{10}{|z|}\right)\,,

and use Gauss-Legendre quadrature on panels in :math:`s` of width at most 1.5. The variable :math:`s` is linear in :math:`k` for :math:`k\ll\kappa` and logarithmic for :math:`k\gg\kappa`, so the number of panels only grows as :math:`\ln(k_0/\kappa)`. Each of the three scales is needed:

* :math:`\alpha`: the branch points are at :math:`\sinh s = \pm i\alpha/\kappa`, which is at a distance of at least :math:`\pi/2` from the real axis for :math:`\kappa\leq\alpha`.
* :math:`\beta`: the pole at :math:`k=-\beta` is at :math:`s=-\mathrm{arcsinh}(\beta/\kappa)`, just below the lower limit of the first panel if :math:`\kappa\gg\beta`. For :math:`\kappa\leq 4\beta`, it is far enough away for 24 nodes. This matters for :math:`h_z>4h_R`.
* :math:`1/|z|`: the factor :math:`e^{-k|z|} = e^{-\kappa|z|\sinh s}` concentrates the integral at :math:`k\lesssim 1/|z|`. With :math:`\kappa=\alpha`, this is, far above the disk, a small part of the first panel, without enough nodes in it; :math:`\kappa|z|\leq 10` keeps it resolved. This matters for :math:`|z|>10\,h_R`.

For :math:`R\to0`, :math:`k_0` goes to infinity. It is limited to :math:`10^{15}\alpha`, beyond which the integrals are negligible, as is then the contour part. This includes :math:`R=0`.

In Python, all points of an array use the number of panels that the one that needs the most does, while C chooses it for each point. The results are the same up to rounding errors, because each number is enough for its points.

Accuracy
--------

With 24 nodes for each panel and for the contour, the potential, forces, and second derivatives have relative errors below :math:`2\times10^{-12}` compared to integrals computed with 22 or more digits, and mostly below :math:`10^{-14}`, for the points tested: :math:`0\leq R/h_R\leq1000`, :math:`0\leq|z|/h_R\leq10^4`, and :math:`1/9\leq h_z/h_R\leq10^4`. The largest errors are those at :math:`R\gtrsim100\,h_R`, where the integrals are small compared to their integrands. ``tests/test_potential.py`` has reference values close to :math:`R=0`, far above the disk, and for a thick disk.

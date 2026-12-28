###############################################################################
#   PerfectEllipsoidPotential.py: Potential of the perfect ellipsoid
#                                 (de Zeeuw 1985):
#
#                                 \rho(x,y,z) ~ 1/(1+m^2)^2
#
#                                 with m^2 = x^2+y^2/b^2+z^2/c^2
#
###############################################################################
import math

import numpy

from ..backend import concretely_true, get_namespace, is_backend_array
from ..util import conversion
from .EllipsoidalPotential import EllipsoidalPotential
from .Potential import _normalize_requested


class PerfectEllipsoidPotential(EllipsoidalPotential):
    """Potential of the perfect ellipsoid (de Zeeuw 1985):

    .. math::

        \\rho(x,y,z) = \\frac{\\mathrm{amp\\,a}}{\\pi^2\\,bc}\\,\\frac{1}{(m^2+a^2)^2}

    where :math:`\\mathrm{amp} = GM` is the total mass and :math:`m^2 = x^2+y^2/b^2+z^2/c^2`.

    An axisymmetric oblate perfect ellipsoid (b = 1, c < 1) is a Staeckel potential in the prolate spheroidal coordinates of focal length :math:`a\\sqrt{1-c^2}` (de Zeeuw 1985), which the potential supplies to ``actionAngleStaeckel``, so that no ``delta=`` is needed for it.
    """

    def __init__(
        self,
        amp=1.0,
        a=5.0,
        b=1.0,
        c=1.0,
        zvec=None,
        pa=None,
        glorder=50,
        normalize=False,
        ro=None,
        vo=None,
    ):
        """
        Initialize a perfect ellipsoid potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); can be a Quantity with units of mass or G x mass.
        a : float or Quantity, optional
            Scale radius.
        b : float, optional
            Y-to-x axis ratio of the density.
        c : float, optional
            Z-to-x axis ratio of the density.
        zvec : numpy.ndarray, optional
            If set, a unit vector that corresponds to the z axis.
        pa : float or Quantity, optional
            If set, the position angle of the x axis (rad or Quantity).
        glorder : int, optional
            If set, compute the relevant force and potential integrals with Gaussian quadrature of this order.
        ro : float, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - 2018-08-06 - Started - Bovy (UofT)

        """
        EllipsoidalPotential.__init__(
            self,
            amp=amp,
            b=b,
            c=c,
            zvec=zvec,
            pa=pa,
            glorder=glorder,
            ro=ro,
            vo=vo,
            amp_units="mass",
        )
        a = conversion.parse_length(a, ro=self._ro)
        self.a = a
        self.a2 = self.a**2
        self._scale = self.a
        # an axisymmetric oblate perfect ellipsoid is a Staeckel potential in
        # the prolate spheroidal coordinates of focal length a sqrt(1 - c^2)
        # (de Zeeuw 1985), which actionAngleStaeckel picks up from here
        if (
            self._aligned
            and concretely_true(abs(self._b - 1.0) < 1e-10)
            and concretely_true(self._c < 1.0)
        ):
            xc = get_namespace(self._c2) if is_backend_array(self._c2) else numpy
            self._delta = self.a * xc.sqrt(1.0 - self._c2)
        # and a triaxial one in ellipsoidal coordinates
        elif concretely_true(self._c < self._b) and concretely_true(self._b < 1.0):
            sqrt = lambda x: (get_namespace(x) if is_backend_array(x) else numpy).sqrt(
                x
            )
            deltas = (
                self.a * sqrt(1.0 - self._b2),
                self.a * sqrt(self._b2 - self._c2),
            )
            if self._aligned:
                self._delta1, self._delta2 = deltas
            else:
                # those in the frame of its axes
                self._rotated_deltas = deltas
        # Adjust amp
        self._amp = self._amp * (self.a / (numpy.pi**2 * self._b * self._c))
        self._backend_compatible = True
        if _normalize_requested(normalize):  # pragma: no cover
            self.normalize(normalize)
        self.hasC = not self._glorder is None
        self.hasC_dxdv = self.hasC and self._aligned
        # full 3D Hessian (R2deriv/z2deriv/Rzderiv/phi2deriv/Rphideriv/zphideriv)
        # in C via the EllipsoidalPotential GL angle integral; only in the aligned
        # frame (the Python 2nd-deriv reference is implemented for aligned only)
        self.hasC_dxdv3d = self.hasC_dxdv
        self.hasC_dens = self.hasC  # works if mdens is defined, necessary for hasC
        return None

    def _psi(self, m):
        """\\psi(m) = -\\int_m^\\infty d m^2 \rho(m^2)"""
        return -1.0 / (self.a2 + m**2)

    def _mdens(self, m):
        """Density as a function of m"""
        return (self.a2 + m**2) ** -2

    def _mdens_deriv(self, m):
        """Derivative of the density as a function of m"""
        return -4.0 * m * (self.a2 + m**2) ** -3

    def _mass(self, R, z=None, t=0.0):
        if not z is None:
            raise AttributeError  # Hack to fall back to general
        xp = get_namespace(R)
        return (
            2.0
            * math.pi
            * self._b
            * self._c
            / self.a
            * (xp.atan(R / self.a) - R * self.a / (1.0 + R**2.0))
        )

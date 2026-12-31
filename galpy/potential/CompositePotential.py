###############################################################################
#   CompositePotential.py: class that represents a combination of potentials
###############################################################################
import numpy

from ..backend import get_namespace, use
from ..util.conversion import physical_compatible
from .baseCompositePotential import baseCompositePotential
from .DissipativeForce import DissipativeForce, _isConservative, _isDissipative
from .Force import Force
from .Potential import Potential, _check_c, _isNonAxi, flatten


class CompositePotential(baseCompositePotential, DissipativeForce, Potential):
    """Class that represents a combination of potentials and allows them to be
    called with method functions in the same way as individual potentials."""

    def __init__(self, *args, ro=None, vo=None):
        """
        Initialize a CompositePotential.

        Parameters
        ----------
        *args : Force, Potential, or list of such instances
            Forces/Potentials to combine. Can be individual forces and potentials, lists, or nested lists.
        ro : float or Quantity, optional
            Physical distance scale (in kpc or as Quantity). Default is from the first Force.
        vo : float or Quantity, optional
            Physical velocity scale (in km/s or as Quantity). Default is from the first Force.

        Notes
        -----
        - 2024-11-24 - Written - Bovy (UofT)

        """
        # Flatten the input arguments into a list of potentials
        if len(args) == 1 and isinstance(args[0], list):
            pot_list = args[0]
        else:
            pot_list = list(args)
        # Flatten nested lists
        self._potlist = flatten(pot_list)

        # Check that all potentials are 3D
        if any(pot.dim != 3 for pot in self._potlist):
            raise ValueError(
                f"All potentials in CompositePotential must be 3D; "
                f"got potential with dimensionality {', '.join(str(d) for d in {pot.dim for pot in self._potlist if pot.dim != 3})}"
            )

        # Check that unit systems of all forces are compatible
        if len(self._potlist) > 1:
            for pot in self._potlist[1:]:
                assert physical_compatible(self._potlist[0], pot), (
                    """Physical unit conversion parameters (ro,vo) are not """
                    """compatible between potentials to be combined"""
                )

        # Get ro/vo and _roSet/_voSet from first potential (standard behavior)
        first_pot = self._potlist[0] if len(self._potlist) > 0 else None
        if ro is None and first_pot is not None:
            ro = first_pot._ro
            roSet = first_pot._roSet
        else:
            roSet = ro is not None
        if vo is None and first_pot is not None:
            vo = first_pot._vo
            voSet = first_pot._voSet
        else:
            voSet = vo is not None

        # Initialize with amp=1.0 (amplitude is in individual potentials)
        if _isDissipative(self._potlist):
            DissipativeForce.__init__(self, amp=1.0, ro=ro, vo=vo)
        else:
            Potential.__init__(self, amp=1.0, ro=ro, vo=vo)

        # Override _roSet/_voSet based on first potential's settings
        # (unless explicitly provided)
        self._roSet = roSet
        self._voSet = voSet

        # Set properties based on constituent potentials using existing functions
        self.isNonAxi = _isNonAxi(self._potlist)
        self.isConservative = _isConservative(self._potlist)
        # Set dimensionality to 3 (already checked above)
        self.dim = 3
        # Use _check_c to determine C support based on constituent potentials
        self.hasC = _check_c(self._potlist)
        self.hasC_dxdv = _check_c(self._potlist, dxdv=True)
        self.hasC_dxdv3d = _check_c(self._potlist, dxdv3d=True)
        self.hasC_dens = _check_c(self._potlist, dens=True)
        return None

    def __add__(self, other):
        """
        Add another potential or CompositePotential to this one.

        Parameters
        ----------
        other : Potential or CompositePotential
            Potential(s) to add.

        Returns
        -------
        CompositePotential or planarCompositePotential
            New CompositePotential with combined potentials, or
            planarCompositePotential if adding to a planar potential.

        """
        from .Force import Force
        from .planarForce import planarForce

        # Check type first before checking unit compatibility
        if not isinstance(other, (Force, CompositePotential, planarForce)):
            raise TypeError(
                "Can only add Potential, CompositePotential, or planarForce to CompositePotential"
            )

        # Check unit compatibility
        assert physical_compatible(self, other), (
            """Physical unit conversion parameters (ro,vo) are not """
            """compatible between potentials to be combined"""
        )

        # If adding a planarForce, convert this CompositePotential to planar
        if isinstance(other, planarForce) and hasattr(other, "dim") and other.dim == 2:
            from .planarCompositePotential import planarCompositePotential

            # Convert all potentials in this CompositePotential to planar
            planar_pots = [pot.toPlanar() for pot in self._potlist]
            return planarCompositePotential(planar_pots + [other])

        if isinstance(other, CompositePotential):
            return CompositePotential(self._potlist + other._potlist)
        else:  # isinstance(other, Force)
            return CompositePotential(self._potlist + [other])

    def _evaluate(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the potential at (R,z,phi,t).

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Potential at (R,z,phi,t).

        """
        return sum(
            pot._call_nodecorator(R, z, phi=phi, t=t)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def _Rforce(self, R, z, phi=0.0, t=0.0, v=None):
        """
        Evaluate the cylindrical radial force.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).
        v : numpy.ndarray, optional
            Current velocity (required for dissipative forces).

        Returns
        -------
        float
            Radial force at (R,z,phi,t).

        """
        return sum(
            (
                pot._Rforce_nodecorator(R, z, phi=phi, t=t, v=v)
                if pot.isDissipative
                else pot._Rforce_nodecorator(R, z, phi=phi, t=t)
            )
            for pot in self._potlist
        )

    def _zforce(self, R, z, phi=0.0, t=0.0, v=None):
        """
        Evaluate the vertical force.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).
        v : numpy.ndarray, optional
            Current velocity (required for dissipative forces).

        Returns
        -------
        float
            Vertical force at (R,z,phi,t).

        """
        return sum(
            (
                pot._zforce_nodecorator(R, z, phi=phi, t=t, v=v)
                if pot.isDissipative
                else pot._zforce_nodecorator(R, z, phi=phi, t=t)
            )
            for pot in self._potlist
        )

    def _phitorque(self, R, z, phi=0.0, t=0.0, v=None):
        """
        Evaluate the azimuthal torque.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).
        v : numpy.ndarray, optional
            Current velocity (required for dissipative forces).

        Returns
        -------
        float
            Azimuthal torque at (R,z,phi,t).

        """
        return sum(
            (
                pot._phitorque_nodecorator(R, z, phi=phi, t=t, v=v)
                if pot.isDissipative
                else pot._phitorque_nodecorator(R, z, phi=phi, t=t)
            )
            for pot in self._potlist
        )

    def _cyl_forces(self, R, z, phi=0.0, t=0.0, v=None):
        """(Rforce, phitorque, zforce), each summed over the components in the
        order of _Rforce, _phitorque, _zforce; a component computes its three
        from one evaluation when it can"""
        Rforce = phitorque = zforce = 0
        for pot in self._potlist:
            fR, fphi, fz = (
                pot._cyl_forces_nodecorator(R, z, phi=phi, t=t, v=v)
                if pot.isDissipative
                else pot._cyl_forces_nodecorator(R, z, phi=phi, t=t)
            )
            Rforce, phitorque, zforce = Rforce + fR, phitorque + fphi, zforce + fz
        return Rforce, phitorque, zforce

    def _quantities(self, R, z, phi=0.0, t=0.0, *, which):
        """The quantities named in which, each summed over the components in
        their order (as _evaluate, _Rforce, ...); a component computes them
        from one evaluation when it can"""
        tot = None
        for pot in self._potlist:
            out = pot._quantities_nodecorator(R, z, phi=phi, t=t, which=which)
            tot = (
                [0 + o for o in out]
                if tot is None
                else [a + o for a, o in zip(tot, out)]
            )
        return dict(zip(which, tot))

    def _rforce_jax(self, r):
        """
        Evaluate the radial force of a combination of spherical potentials with JAX.

        Parameters
        ----------
        r : float or jax array
            Spherical radius.

        Returns
        -------
        float or jax array
            The radial force: the sum of those of the potentials.

        Notes
        -----
        - 2026-12-30 - Written - Bovy (UofT)

        """
        with use("jax", force=True):  # for those without their own JAX force
            return sum(
                pot._rforce_jax(r)
                if hasattr(pot, "_rforce_jax")
                else pot.Rforce(r, 0.0, use_physical=False)
                for pot in self._potlist
            )

    def _ddenstwobetadr(self, r, beta=0):
        """
        Evaluate the radial density derivative x r^(2beta) of a combination of spherical potentials.

        Parameters
        ----------
        r : float or array
            Spherical radius.
        beta : float, optional
            Power of r in the density derivative. Default is 0.

        Returns
        -------
        float or array
            The derivative of the density times r^(2beta): the sum of those of the potentials.

        Notes
        -----
        - 2026-12-30 - Written - Bovy (UofT)

        """
        for pot in self._potlist:
            if not hasattr(pot, "_ddenstwobetadr"):
                raise NotImplementedError(
                    f"_ddenstwobetadr is not implemented for {type(pot).__name__}, so it is not available for a combination that contains it"
                )
        return sum(pot._ddenstwobetadr(r, beta=beta) for pot in self._potlist)

    def _dens(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the density.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Density at (R,z,phi,t).

        """
        return sum(
            pot.dens(R, z, phi=phi, t=t, use_physical=False)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def _surfdens(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the surface density.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Surface density at (R,z,phi,t).

        """
        # Sigma of a sum is the sum of the Sigmas, so integrate each component
        # separately on a backend: each then splits its vertical quadrature at
        # its OWN mid-plane (see Potential._vertical_quad_split). Integrating
        # the summed density instead splits at this composite's plane, which is
        # 0 -- wrong for any displaced or tilted component. numpy keeps the
        # inherited single scipy quadrature, so its result is byte-identical.
        xp = get_namespace(R, z, phi, t)
        if xp is numpy:
            return Potential._surfdens(self, R, z, phi=phi, t=t)
        return sum(
            pot.surfdens(R, z, phi=phi, t=t, use_physical=False)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def _surfdens_poisson(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the surface density via the Poisson equation.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Surface density at (R,z,phi,t).

        """
        # Forces and their derivatives are additive, so the Poisson route is too
        # -- delegate for the same reason as _surfdens above, so each component
        # splits its quadrature at its own mid-plane. numpy keeps the inherited
        # single scipy quadrature and stays byte-identical.
        xp = get_namespace(R, z, phi, t)
        if xp is numpy:
            return Potential._surfdens_poisson(self, R, z, phi=phi, t=t)
        return sum(
            pot._surfdens_poisson(R, z, phi=phi, t=t)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def _mass(self, R, z=None, t=0.0):
        """
        Evaluate the mass enclosed.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float, optional
            Vertical height (default: None).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Mass enclosed.

        """
        return sum(
            pot.mass(R, z=z, t=t, use_physical=False)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def _R2deriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the second radial derivative.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Second radial derivative at (R,z,phi,t).

        """
        return sum(
            pot.R2deriv(R, z, phi=phi, t=t, use_physical=False)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def _z2deriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the second vertical derivative.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Second vertical derivative at (R,z,phi,t).

        """
        return sum(
            pot.z2deriv(R, z, phi=phi, t=t, use_physical=False)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def _Rzderiv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the mixed R,z derivative.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Mixed R,z derivative at (R,z,phi,t).

        """
        return sum(
            pot.Rzderiv(R, z, phi=phi, t=t, use_physical=False)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def _phi2deriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the second azimuthal derivative.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Second azimuthal derivative at (R,z,phi,t).

        """
        return sum(
            pot.phi2deriv(R, z, phi=phi, t=t, use_physical=False)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def _Rphideriv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the mixed radial, azimuthal derivative.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Mixed radial, azimuthal derivative at (R,z,phi,t).

        """
        return sum(
            pot.Rphideriv(R, z, phi=phi, t=t, use_physical=False)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def _phizderiv(self, R, z, phi=0.0, t=0.0):
        """
        Evaluate the mixed azimuthal, vertical derivative.

        Parameters
        ----------
        R : float
            Cylindrical Galactocentric radius.
        z : float
            Vertical height.
        phi : float, optional
            Azimuth (default: 0.0).
        t : float, optional
            Time (default: 0.0).

        Returns
        -------
        float
            Mixed azimuthal, vertical derivative at (R,z,phi,t).

        """
        return sum(
            pot.phizderiv(R, z, phi=phi, t=t, use_physical=False)
            for pot in self._potlist
            if not pot.isDissipative
        )

    def nemo_accname(self):
        """
        Return the accname potential name for use of this CompositePotential with NEMO.
        """
        return "+".join(pot.nemo_accname() for pot in self._potlist)

    def nemo_accpars(self, vo, ro):
        """
        Return the accpars potential parameters for use of this CompositePotential with NEMO.
        """
        return "#".join(pot.nemo_accpars(vo, ro) for pot in self._potlist)

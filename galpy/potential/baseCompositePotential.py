# Common methods for CompositePotential-type classes
from ..util.conversion import physical_compatible
from ._repr_utils import (
    _build_physical_output_string,
    _strip_physical_output_info,
)
from .DissipativeForce import _isConservative, _isDissipative
from .Force import _is_number
from .Potential import _check_c, _isNonAxi


class baseCompositePotential:
    def __len__(self):
        """Return the number of potentials in the composite."""
        return len(self._potlist)

    def __getitem__(self, key):
        """
        Access individual potentials in the composite.

        Parameters
        ----------
        key : int or slice
            Index or slice to access.

        Returns
        -------
        (planar)Potential or (planar)CompositePotential
            If key is an integer, returns the single (planar)Potential at that
            index. If key is a slice, returns a (planar)CompositePotential
            containing the sliced potentials.

        """
        result = self._potlist[key]
        # If the result is a list (from slicing), return a
        # (planar)CompositePotential
        if isinstance(result, list):
            return self.__class__(result)
        # Otherwise return the single potential
        return result

    def __setitem__(self, key, value):
        """
        Set individual potentials in the composite.

        Parameters
        ----------
        key : int or slice
            Index or slice to set.
        value : Potential or Force
            Potential to set at the given index.

        Notes
        -----
        - 2024-11-25 - Written - Copilot

        """
        # Validate input
        if not isinstance(value, self.__class__.__mro__[-2]):
            raise TypeError(
                f"Can only assign {self.__class__.__mro__[-2].__name__} instances to a {self.__class__.__name__}"
            )

        # Check unit compatibility with first potential (if not replacing first)
        if isinstance(key, int) and key != 0 and len(self._potlist) > 0:
            assert physical_compatible(self._potlist[0], value), (
                """Physical unit conversion parameters (ro,vo) are not """
                """compatible with existing potentials"""
            )

        # Set the item
        self._potlist[key] = value

        # Recalculate properties based on updated potential list
        self.isNonAxi = _isNonAxi(self._potlist)
        self.isDissipative = _isDissipative(self._potlist)
        self.isConservative = _isConservative(self._potlist)
        self.hasC = _check_c(self._potlist)
        self.hasC_dxdv = _check_c(self._potlist, dxdv=True)
        self.hasC_dxdv3d = _check_c(self._potlist, dxdv3d=True)
        self.hasC_dens = _check_c(self._potlist, dens=True)

    def __iter__(self):
        """Iterate over potentials in the composite."""
        return iter(self._potlist)

    def __eq__(self, other):
        """
        Check equality with another (planar)CompositePotential or list.

        Parameters
        ----------
        other : (planar)CompositePotential or list
            Object to compare with.

        Returns
        -------
        bool
            True if equal, False otherwise.

        """
        if isinstance(other, self.__class__):
            return self._potlist == other._potlist
        elif isinstance(other, list):
            return self._potlist == other
        else:
            return False

    def __mul__(self, b):
        """
        Multiply a (planar)CompositePotential's amplitudes by a number.

        Applies the multiplication to each component potential.

        Parameters
        ----------
        b : int, float, or scalar jax or torch array
            Number to multiply the amplitudes with.

        Returns
        -------
        (planar)CompositePotential
            New (planar)CompositePotential with each component's amplitude
            multiplied by b.

        """
        if not _is_number(b):
            raise TypeError(
                f"Can only multiply a {self.__class__.__name__} instance with a number"
            )
        return self.__class__([force * b for force in self._potlist])

    __rmul__ = __mul__

    def __div__(self, b):
        """
        Divide a (planar)CompositePotential's amplitudes by a number.

        Parameters
        ----------
        b : int, float, or scalar jax or torch array
            Number to divide the amplitudes by.

        Returns
        -------
        (planar)CompositePotential
            New CompositePotential with each component's amplitude divided by b.

        """
        return self.__mul__(1.0 / b)

    __truediv__ = __div__

    def turn_physical_off(self):
        """
        Turn off automatic returning of outputs in physical units.

        Propagates to all component potentials.

        Returns
        -------
        None

        Notes
        -----
        - 2026-04-10 - Written - Bovy (UofT)

        """
        super().turn_physical_off()
        for pot in self._potlist:
            pot.turn_physical_off()
        return None

    def turn_physical_on(self, ro=None, vo=None):
        """
        Turn on automatic returning of outputs in physical units.

        Propagates to all component potentials.

        Parameters
        ----------
        ro : float or Quantity, optional
            Reference distance in kpc. Default is None.
        vo : float or Quantity, optional
            Reference velocity in km/s. Default is None.

        Returns
        -------
        None

        Notes
        -----
        - 2026-04-10 - Written - Bovy (UofT)

        """
        super().turn_physical_on(ro=ro, vo=vo)
        for pot in self._potlist:
            pot.turn_physical_on(ro=ro, vo=vo)
        return None

    def __repr__(self):
        """
        Return a string representation of the (planar)CompositePotential.

        If only one potential, show its class name.
        If multiple, show a list of class names.
        """
        out = f"{self.__class__.__name__} of "
        if len(self._potlist) == 1:
            out += "a single potential:"
        else:
            out += f"{len(self._potlist)} potentials:"

        # Get base potential representation
        pot_reprs = [_strip_physical_output_info(repr(pot)) for pot in self._potlist]
        base_repr = "".join([f"\n\t{t}" for s in pot_reprs for t in s.split("\n")])

        # Build physical output status string
        physical_str = _build_physical_output_string(self)
        if physical_str:
            physical_str = f"and {physical_str}"

        # Combine everything
        return f"{out}{base_repr}\n{physical_str}"

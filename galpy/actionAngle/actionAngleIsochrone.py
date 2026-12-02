###############################################################################
#   actionAngle: a Python module to calculate  actions, angles, and frequencies
#
#      class: actionAngleIsochrone
#
#             Calculate actions-angle coordinates for the Isochrone potential
#
#      methods:
#             __call__: returns (jr,lz,jz)
#             actionsFreqs: returns (jr,lz,jz,Or,Op,Oz)
#             actionsFreqsAngles: returns (jr,lz,jz,Or,Op,Oz,ar,ap,az)
#
###############################################################################
import warnings

import numpy

from ..backend import get_namespace, is_backend_array, promote_scalars, to_host
from ..backend._coerce import mask_where
from ..backend._namespaces import namespace_from_arrays
from ..potential import IsochronePotential
from ..util import conversion, galpyWarning
from .actionAngle import actionAngle


class actionAngleIsochrone(actionAngle):
    """Action-angle formalism for the isochrone potential, on the Jphi, Jtheta system of Binney & Tremaine (2008)"""

    def __init__(self, *args, **kwargs):
        """
        Initialize an actionAngleIsochrone object.

        Parameters
        ----------
        b : float or Quantity, optional
            Scale parameter of the isochrone parameter.
        ip : IsochronePotential, optional
            Instance of a IsochronePotential.
        ro : float or Quantity, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float or Quantity, optional
            Velocity scale for translation into internal units (default from configuration file).

        Notes
        -----
        - Specify either b or ip
        - 2013-09-08 - Written - Bovy (IAS)

        """
        actionAngle.__init__(self, ro=kwargs.get("ro", None), vo=kwargs.get("vo", None))
        if not "b" in kwargs and not "ip" in kwargs:  # pragma: no cover
            raise OSError("Must specify b= for actionAngleIsochrone")
        if "ip" in kwargs:
            ip = kwargs["ip"]
            if not isinstance(ip, IsochronePotential):  # pragma: no cover
                raise OSError(
                    "'Provided ip= does not appear to be an instance of an IsochronePotential"
                )
            # Check the units
            self._pot = ip
            self._check_consistent_units()
            self.b = ip.b
            self.amp = ip._amp
        else:
            self.b = conversion.parse_length(kwargs["b"], ro=self._ro)
            # b's own namespace: a traced / grad-tracking b stays differentiable
            rb = (namespace_from_arrays((self.b,)) or numpy).sqrt(self.b**2.0 + 1.0)
            self.amp = (self.b + rb) ** 2.0 * rb
        self._c = False
        ext_loaded = False
        if ext_loaded and (
            ("c" in kwargs and kwargs["c"]) or not "c" in kwargs
        ):  # pragma: no cover
            self._c = True
        else:
            self._c = False
        if not self._c:
            self._ip = IsochronePotential(amp=self.amp, b=self.b)
        # Define _pot, because some functions that use actionAngle instances need this
        self._pot = IsochronePotential(amp=self.amp, b=self.b)
        # Check the units
        self._check_consistent_units()
        return None

    def _evaluate(self, *args, **kwargs):
        """
        Evaluate the actions (jr,lz,jz).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz[,phi]:
                1) floats: phase-space value for single object (phi is optional) (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument

        Returns
        -------
        tuple
            (jr,lz,jz)

        Notes
        -----
        - 2013-09-08 - Written - Bovy (IAS)
        """
        if len(args) == 5:  # R,vR.vT, z, vz
            R, vR, vT, z, vz = args
        elif len(args) == 6:  # R,vR.vT, z, vz, phi
            R, vR, vT, z, vz, phi = args
        else:
            self._parse_eval_args(*args)
            R = self._eval_R
            vR = self._eval_vR
            vT = self._eval_vT
            z = self._eval_z
            vz = self._eval_vz
        xp = get_namespace(R, vR, vT, z, vz)
        if isinstance(R, float):
            R = numpy.array([R])
            vR = numpy.array([to_host(vR)])
            vT = numpy.array([to_host(vT)])
            z = numpy.array([to_host(z)])
            vz = numpy.array([to_host(vz)])
        R, vR, vT, z, vz = promote_scalars(xp, R, vR, vT, z, vz)
        if self._c:  # pragma: no cover
            pass
        else:
            Lz = R * vT
            Lx = -z * vT
            Ly = z * vR - R * vz
            L2 = Lx * Lx + Ly * Ly + Lz * Lz
            E = self._ip(R, z) + vR**2.0 / 2.0 + vT**2.0 / 2.0 + vz**2.0 / 2.0
            E, unbound = _guard_unbound(xp, E)
            L = xp.sqrt(L2)
            # Actions
            Jphi = Lz
            Jz = L - xp.abs(Lz)
            Jr = self.amp / xp.sqrt(-2.0 * E) - 0.5 * (
                L + xp.sqrt(L2 + 4.0 * self.amp * self.b)
            )
            (Jr,) = _nan_unbound(xp, unbound, Jr)
            return (Jr, Jphi, Jz)

    def _actionsFreqs(self, *args, **kwargs):
        """
        Evaluate the actions and frequencies (jr,lz,jz,Omegar,Omegaphi,Omegaz).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz[,phi]:
                1) floats: phase-space value for single object (phi is optional) (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument

        Returns
        -------
        tuple
            (jr,lz,jz,Omegar,Omegaphi,Omegaz)

        Notes
        -----
        - 2013-09-08 - Written - Bovy (IAS)
        """
        if len(args) == 5:  # R,vR.vT, z, vz
            R, vR, vT, z, vz = args
        elif len(args) == 6:  # R,vR.vT, z, vz, phi
            R, vR, vT, z, vz, phi = args
        else:
            self._parse_eval_args(*args)
            R = self._eval_R
            vR = self._eval_vR
            vT = self._eval_vT
            z = self._eval_z
            vz = self._eval_vz
        xp = get_namespace(R, vR, vT, z, vz)
        if isinstance(R, float):
            R = numpy.array([R])
            vR = numpy.array([to_host(vR)])
            vT = numpy.array([to_host(vT)])
            z = numpy.array([to_host(z)])
            vz = numpy.array([to_host(vz)])
        R, vR, vT, z, vz = promote_scalars(xp, R, vR, vT, z, vz)
        if self._c:  # pragma: no cover
            pass
        else:
            Lz = R * vT
            Lx = -z * vT
            Ly = z * vR - R * vz
            L2 = Lx * Lx + Ly * Ly + Lz * Lz
            E = self._ip(R, z) + vR**2.0 / 2.0 + vT**2.0 / 2.0 + vz**2.0 / 2.0
            E, unbound = _guard_unbound(xp, E)
            L = xp.sqrt(L2)
            sqrtL2p = xp.sqrt(L2 + 4.0 * self.amp * self.b)  # shared by Jr + Omegaz
            # Actions
            Jphi = Lz
            Jz = L - xp.abs(Lz)
            Jr = self.amp / xp.sqrt(-2.0 * E) - 0.5 * (L + sqrtL2p)
            # Frequencies
            Omegar = (-2.0 * E) ** 1.5 / self.amp
            Omegaz = 0.5 * (1.0 + L / sqrtL2p) * Omegar
            indx = Lz < 0.0
            Omegaphi = xp.where(indx, -Omegaz, Omegaz)
            Jr, Omegar, Omegaphi, Omegaz = _nan_unbound(
                xp, unbound, Jr, Omegar, Omegaphi, Omegaz
            )
            return (Jr, Jphi, Jz, Omegar, Omegaphi, Omegaz)

    def _actionsFreqsAngles(self, *args, **kwargs):
        """
        Evaluate the actions, frequencies, and angles (jr,lz,jz,Omegar,Omegaphi,Omegaz,angler,anglephi,anglez).

        Parameters
        ----------
        *args : tuple
            Either:
            a) R,vR,vT,z,vz[,phi]:
                1) floats: phase-space value for single object (phi is optional) (each can be a Quantity)
                2) numpy.ndarray: [N] phase-space values for N objects (each can be a Quantity)
            b) Orbit instance: initial condition used if that's it, orbit(t) if there is a time given as well as the second argument

        Returns
        -------
        tuple
            (jr,lz,jz,Omegar,Omegaphi,Omegaz,angler,anglephi,anglez)

        Notes
        -----
        - 2013-09-08 - Written - Bovy (IAS)
        """
        if len(args) == 5:  # R,vR.vT, z, vz pragma: no cover
            raise OSError("You need to provide phi when calculating angles")
        elif len(args) == 6:  # R,vR.vT, z, vz, phi
            R, vR, vT, z, vz, phi = args
        else:
            self._parse_eval_args(*args)
            R = self._eval_R
            vR = self._eval_vR
            vT = self._eval_vT
            z = self._eval_z
            vz = self._eval_vz
            phi = self._eval_phi
        xp = get_namespace(R, vR, vT, z, vz, phi)
        if isinstance(R, float):
            R = numpy.array([R])
            vR = numpy.array([to_host(vR)])
            vT = numpy.array([to_host(vT)])
            z = numpy.array([to_host(z)])
            vz = numpy.array([to_host(vz)])
            phi = numpy.array([to_host(phi)])
        R, vR, vT, z, vz, phi = promote_scalars(xp, R, vR, vT, z, vz, phi)
        if self._c:  # pragma: no cover
            pass
        else:
            Lz = R * vT
            Lx = -z * vT
            Ly = z * vR - R * vz
            L2 = Lx * Lx + Ly * Ly + Lz * Lz
            E = self._ip(R, z) + vR**2.0 / 2.0 + vT**2.0 / 2.0 + vz**2.0 / 2.0
            L = xp.sqrt(L2)
            sqrtL2p = xp.sqrt(L2 + 4.0 * self.amp * self.b)  # shared by Jr + Omegaz
            # Actions
            Jz = L - xp.abs(Lz)
            Jr = self.amp / xp.sqrt(-2.0 * E) - 0.5 * (L + sqrtL2p)
            # Frequencies
            Omegar = (-2.0 * E) ** 1.5 / self.amp
            Omegaz = 0.5 * (1.0 + L / sqrtL2p) * Omegar
            indx = Lz < 0.0
            Omegaphi = xp.where(indx, -Omegaz, Omegaz)
            # Angles
            c = -self.amp / 2.0 / E - self.b
            e2 = 1.0 - L2 / self.amp / c * (1.0 + self.b / c)
            e = xp.sqrt(e2)
            if is_backend_array(R):
                Jphi = xp.where(Lz / L > 1.0, L, Lz)
                Jphi = xp.where(Jphi / L < -1.0, -L, Jphi)
                return (Jr, Jphi, Jz, Omegar, Omegaphi, Omegaz) + self._backend_angles(
                    xp, R, vR, z, vz, phi, Lx, Ly, Jphi, L, L2, c, e, Omegar, Omegaz
                )
            rsph = xp.sqrt(R**2.0 + z**2.0)  # shared by coseta(b==0) + cos/sintheta
            if self.b == 0.0:
                coseta = 1 / e * (1.0 - rsph / c)
            else:
                s = 1.0 + xp.sqrt(1.0 + (R**2.0 + z**2.0) / self.b**2.0)
                coseta = 1 / e * (1.0 - self.b / c * (s - 2.0))
            coseta = xp.clip(coseta, -1.0, 1.0)
            eta = xp.arccos(coseta)
            costheta = z / rsph
            sintheta = R / rsph
            vrindx = (vR * sintheta + vz * costheta) < 0.0
            eta = xp.where(vrindx, 2.0 * numpy.pi - eta, eta)
            angler = eta - e * c / (c + self.b) * xp.sin(eta)
            tan11 = xp.arctan(xp.sqrt((1.0 + e) / (1.0 - e)) * xp.tan(0.5 * eta))
            tan12 = xp.arctan(
                xp.sqrt((1.0 + e + 2.0 * self.b / c) / (1.0 - e + 2.0 * self.b / c))
                * xp.tan(0.5 * eta)
            )
            vzindx = (-vz * sintheta + vR * costheta) > 0.0
            tan11 = xp.where(tan11 < 0.0, tan11 + numpy.pi, tan11)
            tan12 = xp.where(tan12 < 0.0, tan12 + numpy.pi, tan12)
            Lz = xp.where(Lz / L > 1.0, L, Lz)
            Lz = xp.where(Lz / L < -1.0, -L, Lz)
            Jphi = Lz
            sqrtL2mLz2 = xp.sqrt(L**2.0 - Lz**2.0)  # shared by sini + tani
            sini = sqrtL2mLz2 / L
            tani = sqrtL2mLz2 / Lz
            sinpsi = costheta / sini
            sinpsi = xp.where((sinpsi > 1.0) & xp.isfinite(sinpsi), 1.0, sinpsi)
            sinpsi = xp.where((sinpsi < -1.0) & xp.isfinite(sinpsi), -1.0, sinpsi)
            psi = xp.arcsin(sinpsi)
            psi = xp.where(vzindx, numpy.pi - psi, psi)
            # For non-inclined orbits, we set Omega=0 by convention; psi is
            # measured along the direction of rotation
            psi = xp.where(~xp.isfinite(psi), xp.where(Lz < 0.0, -phi, phi), psi)
            psi = psi % (2.0 * numpy.pi)
            anglez = (
                psi
                + Omegaz / Omegar * angler
                - tan11
                - 1.0 / xp.sqrt(1.0 + 4 * self.amp * self.b / L2) * tan12
            )
            sinu = z / R / tani
            sinu = xp.where((sinu > 1.0) & xp.isfinite(sinu), 1.0, sinu)
            sinu = xp.where((sinu < -1.0) & xp.isfinite(sinu), -1.0, sinu)
            u = xp.arcsin(sinu)
            u = xp.where(vzindx, numpy.pi - u, u)
            # For non-inclined orbits, we set Omega=0 by convention
            u = xp.where(~xp.isfinite(u), phi, u)
            Omega = phi - u
            anglephi = xp.where(indx, Omega - anglez, Omega + anglez)
            angler = angler % (2.0 * numpy.pi)
            anglephi = anglephi % (2.0 * numpy.pi)
            anglez = anglez % (2.0 * numpy.pi)
            return (Jr, Jphi, Jz, Omegar, Omegaphi, Omegaz, angler, anglephi, anglez)

    def _backend_angles(
        self, xp, R, vR, z, vz, phi, Lx, Ly, Lz, L, L2, c, e, Omegar, Omegaz
    ):
        """(angler, anglephi, anglez) with atan2 in place of the numpy path's
        arccos/arcsin/tan: those are singular at the radial and vertical turning
        points, where AD second derivatives lose all precision (a sample ~1e-5 rad
        from apocenter gets a Hessian ~60% off). Same angles to rounding."""
        twopi = 2.0 * numpy.pi
        # e cos(eta), e sin(eta) from s = 1 + sqrt(1 + r^2/b^2) and its time
        # derivative (valid for b = 0 too); r v_r = R vR + z vz
        sq = xp.sqrt(self.b**2.0 + R**2.0 + z**2.0)
        ecoseta = 1.0 - (sq - self.b) / c
        cb = c / (c + self.b)
        esineta = (R * vR + z * vz) * (1.0 - cb * ecoseta) / (c * sq * Omegar)
        eta = xp.atan2(esineta, ecoseta) % twopi
        angler = eta - cb * esineta
        hs, hc = xp.sin(0.5 * eta), xp.cos(0.5 * eta)  # hs >= 0: atan2 in [0, pi]
        tan11 = xp.atan2(xp.sqrt(1.0 + e) * hs, xp.sqrt(1.0 - e) * hc)
        k2 = 2.0 * self.b / c
        tan12 = xp.atan2(xp.sqrt(1.0 + e + k2) * hs, xp.sqrt(1.0 - e + k2) * hc)
        # in-plane angle from the ascending node and the node's offset from phi,
        # in the frame where the point sits at phi = 0 (Lx, Ly there); an orbit
        # the numpy path finds planar (sin i == 0) keeps its Omega = 0 convention,
        # with psi along the direction of rotation
        inclined = L**2.0 - Lz**2.0 > 0.0
        ly = xp.where(inclined, -Ly, 1.0)
        psi = (
            xp.where(inclined, xp.atan2(z * L, R * ly), xp.where(Lz < 0.0, -phi, phi))
            % twopi
        )
        u = xp.where(inclined, xp.atan2(-Lx, ly), phi)
        anglez = (
            psi
            + Omegaz / Omegar * angler
            - tan11
            - 1.0 / xp.sqrt(1.0 + 4 * self.amp * self.b / L2) * tan12
        )
        Omega = phi - u
        anglephi = xp.where(Lz < 0.0, Omega - anglez, Omega + anglez)
        return (angler % twopi, anglephi % twopi, anglez % twopi)

    def _EccZmaxRperiRap(self, *args, **kwargs):
        if len(args) == 5:  # R,vR.vT, z, vz pragma: no cover
            R, vR, vT, z, vz = args
        elif len(args) == 6:  # R,vR.vT, z, vz, phi
            R, vR, vT, z, vz, phi = args
        else:
            self._parse_eval_args(*args)
            R = self._eval_R
            vR = self._eval_vR
            vT = self._eval_vT
            z = self._eval_z
            vz = self._eval_vz
        xp = get_namespace(R, vR, vT, z, vz)
        if isinstance(R, float):
            R = numpy.array([R])
            vR = numpy.array([to_host(vR)])
            vT = numpy.array([to_host(vT)])
            z = numpy.array([to_host(z)])
            vz = numpy.array([to_host(vz)])
        R, vR, vT, z, vz = promote_scalars(xp, R, vR, vT, z, vz)
        if self._c:  # pragma: no cover
            pass
        else:
            Lz = R * vT
            Lx = -z * vT
            Ly = z * vR - R * vz
            L2 = Lx * Lx + Ly * Ly + Lz * Lz
            E = self._ip(R, z) + vR**2.0 / 2.0 + vT**2.0 / 2.0 + vz**2.0 / 2.0
            if self.b == 0:
                warnings.warn(
                    "zmax for point-mass (b=0) isochrone potential is only approximate, because it assumes that zmax is attained at rap, which is not necessarily the case",
                    galpyWarning,
                )
                a = -self.amp / 2.0 / E
                me2 = L2 / self.amp / a
                e = xp.sqrt(1.0 - me2)
                rperi = a * (1.0 - e)
                rap = a * (1.0 + e)
            else:
                smin = (
                    0.5
                    * (
                        (2.0 * E - self.amp / self.b)
                        + xp.sqrt(
                            (2.0 * E - self.amp / self.b) ** 2.0
                            + 2.0 * E * (4.0 * self.amp / self.b + L2 / self.b**2.0)
                        )
                    )
                    / E
                )
                smax = 2.0 - self.amp / E / self.b - smin
                rperi = smin * xp.sqrt(1.0 - 2.0 / smin) * self.b
                rap = smax * xp.sqrt(1.0 - 2.0 / smax) * self.b
            return (
                (rap - rperi) / (rap + rperi),
                rap * xp.sqrt(1.0 - Lz**2.0 / L2),
                rperi,
                rap,
            )


def _guard_unbound(xp, E):
    """Backend E: unbound (E >= 0) entries replaced by a benign E = -1 so the
    sqrt(-2E) dead branch stays finite under AD; numpy E is returned as is."""
    if xp is numpy:
        return E, None
    unbound = ~(E < 0.0)
    return mask_where(xp, ~unbound, E, -1.0), unbound


def _nan_unbound(xp, unbound, *outs):
    """NaN at the unbound entries (numpy's value there)."""
    if unbound is None:
        return outs
    return tuple(xp.where(unbound, xp.nan, o) for o in outs)

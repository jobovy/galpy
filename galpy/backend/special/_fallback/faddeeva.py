###############################################################################
#   The Faddeeva function w(z) = exp(-z^2) erfc(-iz) for Im z >= 0 and
#   Dawson's function D(z) for complex z near the real axis, for jax and torch
#   (torch.special has neither for complex arguments, jax.scipy.special only
#   the first, from jax 0.11).
#
#     - w(z): the rational approximation of Weideman (1994; SIAM Journal
#       on Numerical Analysis 31, 1497) with 40 terms: relative error 1e-15 for Im z >= 0.5
#       and |z| up to 1e7 (scipy.special.wofz: 1e-14).
#     - D(z): the sampling-theorem sum of Rybicki (1989; Computers in Physics
#       3, 85) with step 0.25, whose exponentials are the odd powers of a
#       single one; its power series for |z| < 0.7. Relative error 4e-15 for
#       |Im z| <= 0.5 (it grows with exp[Im^2 z]), also of the imaginary part
#       by itself for |z| < 6.
#
#   Everything is elementwise with a fixed number of terms.
###############################################################################
import numpy


def _weideman_coefficients(N):
    L = numpy.sqrt(N / numpy.sqrt(2.0))
    t = L * numpy.tan(numpy.arange(-2 * N + 1, 2 * N) * numpy.pi / 4.0 / N)
    f = numpy.concatenate(([0.0], numpy.exp(-(t**2.0)) * (L**2.0 + t**2.0)))
    a = numpy.fft.fft(numpy.fft.fftshift(f)).real / 4.0 / N
    return float(L), a[1 : N + 1].tolist()


_W_L, _W_COEFFS = _weideman_coefficients(40)
_D_H = 0.25
_D_ODD = [2.0 * j + 1.0 for j in range(13)]
_D_SMALL = 0.7
# (-2)^k / (2k+1)!!
_D_SERIES = numpy.cumprod([1.0] + [-2.0 / (2.0 * k + 1.0) for k in range(1, 16)])


def _horner(coeffs, z):
    out = 0.0 * z + coeffs[-1]
    for coeff in coeffs[-2::-1]:
        out = out * z + coeff
    return out


def wofz_upper(xp, z):
    inv = 1.0 / (_W_L - 1.0j * z)
    p = _horner(_W_COEFFS, (_W_L + 1.0j * z) * inv)
    return (2.0 * p * inv + 1.0 / numpy.sqrt(numpy.pi).item()) * inv


def dawsn_strip(xp, z):
    from ..._namespaces import stop_gradient

    small = xp.abs(stop_gradient(z)) < _D_SMALL
    zs, zl = xp.where(small, z, 0.0 * z), xp.where(small, 1.0 + 0.0 * z, z)
    # Nearest even multiple of the step, and the powers of exp(+-2 h [z-n0 h])
    n0 = 2.0 * xp.round(stop_gradient(zl.real) / (2.0 * _D_H))
    dz = zl - n0 * _D_H
    up = xp.exp(2.0 * _D_H * dz)
    down = 1.0 / up
    up2, down2 = up * up, down * down
    total = 0.0 * z
    for n in _D_ODD:
        total = total + float(numpy.exp(-((n * _D_H) ** 2.0))) * (
            up / (n0 + n) + down / (n0 - n)
        )
        up, down = up * up2, down * down2
    return xp.where(
        small,
        zs * _horner(_D_SERIES.tolist(), zs * zs),
        total * xp.exp(-dz * dz) / numpy.sqrt(numpy.pi).item(),
    )

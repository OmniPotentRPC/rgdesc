"""Print `gto_integrals.txt`, the integrals of `RadialBasisKind::Gto` computed with 50 digits.

    uv run --no-project --with mpmath gto_integrals.py > gto_integrals.txt

An atom at the distance r with a normalized Gaussian density of the width s contributes

    I_nl(r) = 4 pi (2 pi s^2)^(-3/2) int_0^oo x^2 R_n(x) exp(-(x^2 + r^2) / (2 s^2)) i_l(x r / s^2) dx

to the coefficient (n, l, m), up to the harmonic Y_lm. i_l is the modified spherical Bessel function
of the first kind and R_n are the functions N_n x^n exp(-x^2 / (2 s_n^2)) with
s_n = max(sqrt(n), 1) cutoff / max_radial, orthonormalized with S^(-1/2) for their overlap S. The
integral over x is a confluent hypergeometric function, which `raw` uses and `check` confirms with a
quadrature.
"""

from mpmath import besseli, diag, eigsy, exp, gamma, hyp1f1, inf, matrix, mp, mpf, nstr, pi, quad
from mpmath import sqrt, taylor

mp.dps = 50

# max_radial, max_angular, cutoff, gaussian_width
SETTINGS = [(6, 4, 4.0, 0.3), (8, 6, 5.0, 0.2), (10, 6, 6.0, 0.3)]


class Basis:
    def __init__(self, max_radial, cutoff, gaussian_width):
        ns = range(max_radial)
        # The conversion of a float is exact, so these are the numbers that the library gets.
        widths = [mpf(cutoff) * max(sqrt(mpf(n)), 1) / max_radial for n in ns]
        self.c = 1 / (2 * mpf(gaussian_width) ** 2)
        self.alpha = [1 / (2 * w * w) for w in widths]
        self.norm = [sqrt(2 / (widths[n] ** (2 * n + 3) * gamma(n + mpf(3) / 2))) for n in ns]
        overlap = matrix(max_radial)
        for i in ns:
            for j in ns:
                p = mpf(i + j + 3) / 2
                integral = gamma(p) / (2 * (self.alpha[i] + self.alpha[j]) ** p)
                overlap[i, j] = self.norm[i] * self.norm[j] * integral
        eigenvalues, vectors = eigsy(overlap)
        self.condition = max(eigenvalues) / min(eigenvalues)
        self.ortho = vectors * diag([1 / sqrt(e) for e in eigenvalues]) * vectors.T
        self.check()

    def raw(self, n, l, r):
        """The integral with N_n x^n exp(-alpha_n x^2) in place of R_n."""
        a, b, q = mpf(n + l + 3) / 2, l + mpf(3) / 2, self.alpha[n] + self.c
        factor = self.norm[n] * sqrt(pi) / 4 * gamma(a) / gamma(b) * q ** (-a)
        z = (self.c * r) ** 2 / q
        return factor * (self.c * r) ** l * exp(-self.c * r * r) * hyp1f1(a, b, z)

    def check(self):
        n, l, r = 2, 3, mpf(1) / 2

        def integrand(x):
            z = 2 * self.c * x * r
            bessel = sqrt(pi / (2 * z)) * besseli(l + mpf(1) / 2, z)
            gaussians = exp(-self.alpha[n] * x * x - self.c * (x * x + r * r))
            return x ** (n + 2) * self.norm[n] * gaussians * bessel

        integral = quad(integrand, [0, r, 2 * r, 4 * r, inf])
        assert abs(self.raw(n, l, r) / integral - 1) < mpf(10) ** -30

    def integral(self, n, l, r):
        density = 4 * pi * (self.c / pi) ** (mpf(3) / 2)
        return density * sum(self.ortho[n, m] * self.raw(m, l, r) for m in range(len(self.alpha)))


def main():
    print("# max_radial max_angular n l cutoff gaussian_width condition_number_of_S r I I' I''")
    print("# Only I for the centre atom, r = 0.")
    for max_radial, max_angular, cutoff, gaussian_width in SETTINGS:
        basis = Basis(max_radial, cutoff, gaussian_width)
        last = max_radial - 1

        def row(r, n, l, *numbers):
            setting = (cutoff, gaussian_width, nstr(basis.condition, 5), r)
            print(max_radial, max_angular, n, l, *setting, *(nstr(x, 20) for x in numbers))

        for n in (0, last):
            row(0.0, n, 0, basis.integral(n, 0, mpf(0)))
        for r in (0.4 * cutoff, 0.8 * cutoff):
            for n, l in ((0, 0), (last, 0), (max_radial // 2, 1), (last, max_angular)):
                value, first, half_second = taylor(lambda x: basis.integral(n, l, x), mpf(r), 2)
                row(r, n, l, value, first, 2 * half_second)


if __name__ == "__main__":
    main()

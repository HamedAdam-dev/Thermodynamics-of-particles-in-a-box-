"""Pen-and-paper kinetic theory predictions, as pure functions (SI units)."""
import numpy as np

from gasbox.constants import K_B

def number_density(P, T):
    """Number of molecules per m^3: n = P / (k_B T)."""
    return P / (K_B * T)


def mean_speed(T, m):
    """Mean molecular speed: <v> = sqrt(8 k_B T / (pi m))."""
    return np.sqrt(8 * K_B * T / (np.pi * m))


def mb_speedpdf(v, T, m):
    """Maxwell-Boltzmann speed distribution f(v), units s/m. Integrates to 1 over v >= 0."""
    v = np.asarray(v, dtype=float)
    a = m / (2 * K_B * T)
    return 4 * np.pi * v**2 * (a / np.pi)**1.5 * np.exp(-a * v**2)


def ideal_pressure(N, V, T):
    """Ideal gas pressure P = N k_B T / V. N is the number of REAL molecules (n_sim * W)."""
    return N * K_B * T / V


def packing_fraction(n, d):
    """Fraction of the volume filled by spheres of diameter d at number density n."""
    return n * (np.pi / 6) * d**3


def enskog_factor(phi):
    """Collision-rate boost from finite sphere size (Carnahan-Starling): (1 - phi/2) / (1 - phi)^3."""
    return (1 - phi / 2) / (1 - phi)**3
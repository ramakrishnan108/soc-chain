"""Electrode rate laws: Butler-Volmer and Marcus-Hush-Chidsey.

Butler-Volmer parameters are kept in a dict kp with
    k0     exchange current density prefactor [A/m2]
    a, b   reaction orders in hydrogen and steam
    alpha  transfer coefficient
    Ea     activation energy of the exchange current [J/mol]
"""

import numpy as np
from scipy.special import erfc

from .constants import F, R, T0

_trapz = getattr(np, "trapezoid", None) or np.trapz


def exchange_current(x_h2, T, kp):
    """Exchange current density [A/m2] as a function of hydrogen fraction and temperature."""
    x = np.clip(x_h2, 1e-4, 1 - 1e-4)
    return kp["k0"] * x ** kp["a"] * (1 - x) ** kp["b"] * np.exp(-kp["Ea"] / R * (1 / T - 1 / T0))


def eta_bv(i, x_h2, T, kp):
    """Anode overpotential [V] from the symmetric Butler-Volmer law."""
    i0 = exchange_current(x_h2, T, kp)
    return R * T / (kp["alpha"] * F) * np.arcsinh(np.asarray(i, float) / (2 * i0))


def i_bv(eta, i0, T, alpha=0.5):
    """Current density from the symmetric Butler-Volmer law."""
    return 2 * i0 * np.sinh(alpha * F * np.asarray(eta, float) / (R * T))


def mhc_rates_exact(eta, lam, T):
    """Marcus-Hush-Chidsey oxidation and reduction rates by numerical integration.

    eta is the overpotential [V] and lam the reorganisation energy [eV]. The rates are
    dimensionless; only their ratio to the small-overpotential slope is used.
    """
    kT = R * T / F
    e = np.atleast_1d(np.asarray(eta, float)) / kT
    lam_ = lam / kT
    x = np.linspace(-60 - abs(e).max(), 60 + abs(e).max() + lam_, 20001)[:, None]
    fermi = 1.0 / (1.0 + np.exp(np.clip(x, -700, 700)))
    k_ox = _trapz(np.exp(-((x - lam_ + e[None, :]) ** 2) / (4 * lam_)) * fermi, x[:, 0], axis=0)
    k_red = _trapz(np.exp(-((x - lam_ - e[None, :]) ** 2) / (4 * lam_)) * fermi, x[:, 0], axis=0)
    return k_ox, k_red


def mhc_rates_zeng(eta, lam, T):
    """Closed formula after Zeng, Smith, Bai and Bazant (J. Electroanal. Chem. 735, 2014).

    Coded here as a check. It deviates from the integral by up to about 26 % over
    +-0.6 V, so the results use mhc_rates_exact.
    """
    kT = R * T / F
    e = np.asarray(eta, float) / kT
    lam_ = lam / kT

    def rate(z):
        root = np.sqrt(1 + np.sqrt(lam_) + z**2)
        return np.sqrt(np.pi * lam_) / (1 + np.exp(-z)) * erfc((lam_ - root) / (2 * np.sqrt(lam_)))

    return rate(e), rate(-e)


def i_mhc(eta, i0, lam, T, exact=True):
    """MHC current density, scaled to the small-overpotential slope of Butler-Volmer (alpha = 0.5)."""
    rates = mhc_rates_exact if exact else mhc_rates_zeng
    k_ox, k_red = rates(eta, lam, T)
    d = 1e-4
    ko_p, kr_p = rates(np.array([d]), lam, T)
    ko_m, kr_m = rates(np.array([-d]), lam, T)
    slope = ((ko_p - kr_p) - (ko_m - kr_m))[0] / (2 * d)
    return i0 * (k_ox - k_red) / slope * (F / (R * T))


def eta_from_curve(i, eta_grid, i_grid):
    """Invert a monotonic current-overpotential curve."""
    return np.interp(i, i_grid, eta_grid)

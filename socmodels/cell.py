"""Steady cell voltage: Nernst potential, overpotentials and an along-channel model."""

import numpy as np
from scipy.optimize import brentq

from .constants import F, R
from .kinetics import eta_bv
from .transport import CLOSURES

X_IN = 0.97  # hydrogen fraction of the fuel feed


def e_nernst(x_tpb, T, x_o2=0.21):
    """Open-circuit voltage [V] for H2/H2O at the reaction zone and air at the cathode."""
    x = np.clip(x_tpb, 1e-6, 1 - 1e-6)
    return 1.253 - 2.4516e-4 * T + R * T / (2 * F) * np.log(x / (1 - x)) + R * T / (4 * F) * np.log(x_o2)


def eta_cathode(i, T, i0c=4000.0):
    """Cathode activation overpotential [V]."""
    return 2 * R * T / F * np.arcsinh(np.asarray(i, float) / (2 * i0c))


def area_resistance(T):
    """Electrolyte (10 micron YSZ) plus contact resistance [ohm m2]."""
    return 10e-6 / (3.34e4 * np.exp(-10300.0 / T)) + 5e-6


def cell_voltage(i, xch, T, g, kp, closure="dgm", theta=1.0, eta_anode=None):
    """Cell voltage [V] and hydrogen fraction at the TPB.

    eta_anode is an optional function (i, x_tpb, T) -> anode overpotential. Without it
    the Butler-Volmer law with parameters kp is used.
    """
    x, _ = CLOSURES[closure](i, xch, T, g, theta=theta)
    xs = np.clip(x, 1e-3, 1 - 1e-3)
    eta_a = eta_bv(i, xs, T, kp) if eta_anode is None else eta_anode(i, xs, T)
    V = e_nernst(xs, T) - eta_a - eta_cathode(i, T) - np.asarray(i, float) * area_resistance(T)
    return V, x


def channel_voltage(i_avg, Uf, T, g, kp, closure="dgm", nseg=20, eta_anode=None):
    """Along-channel model: plug flow, the same voltage in every segment.

    Returns the cell voltage that gives the mean current i_avg at fuel utilisation Uf,
    and the current density of each segment.
    """
    fuel_in = i_avg / (2 * F * X_IN * Uf)  # mol of fuel per s per m2 of cell

    def segment_current(x, V):
        def gap(i):
            return cell_voltage(i, x, T, g, kp, closure, eta_anode=eta_anode)[0] - V

        hi = 1.0
        while (
            hi < 4e4
            and cell_voltage(hi * 2, x, T, g, kp, closure, eta_anode=eta_anode)[1] > 2e-3
            and gap(hi * 2) > 0
        ):
            hi *= 2
        if gap(1.0) <= 0:
            return 0.0
        if gap(hi * 2) < 0:
            return brentq(gap, 1.0, hi * 2)
        return hi * 2

    def profile(V):
        x = X_IN
        currents = []
        for _ in range(nseg):
            ik = segment_current(x, V)
            currents.append(ik)
            x = max(x - ik / (2 * F) / nseg / fuel_in, 1e-3)
        return np.array(currents)

    V = brentq(lambda V: profile(V).mean() - i_avg, 0.2, 1.1, xtol=1e-5)
    return V, profile(V)

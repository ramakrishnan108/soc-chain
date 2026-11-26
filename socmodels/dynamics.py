"""Lumped dynamic cell: channel mole balance and energy balance, 5 s sampling.

Same structure as the SOFC-RNN-MPC report. The voltage comes from any function
vfun(i, xch, T) -> (V, x_tpb), so the full model and the surrogate can be swapped.
"""

import numpy as np

from .constants import E_TN, F

DYN = dict(A=0.01, NV=2.0e-3, MCp=60.0, hA=0.45, Tamb=1000.0, xin=0.97, dt=5.0)
LIMITS = dict(Tmax=1100.0, xtpb_min=0.10, Uf_max=0.85)


def fuel_utilisation(i, fuel_in):
    """Fuel utilisation for current density i [A/m2] and fuel flow fuel_in [mol/s]."""
    return np.asarray(i, float) * DYN["A"] / (2 * F * np.asarray(fuel_in, float) * DYN["xin"])


def fuel_flow(i, Uf):
    """Fuel flow [mol/s] that gives fuel utilisation Uf at current density i."""
    return i * DYN["A"] / (2 * F * DYN["xin"] * Uf)


def dyn_step(xch, T, i, fuel_in, vfun):
    """Advance one sampling step.

    The mole balance is linear and is solved exactly; the energy balance uses Heun's method.
    """
    d = DYN
    dt = d["dt"]
    x_ss = d["xin"] - i * d["A"] / (2 * F * fuel_in)
    x_new = x_ss + (xch - x_ss) * np.exp(-fuel_in * dt / d["NV"])

    def dTdt(x, TT):
        V = vfun(i, x, TT)[0]
        return (i * d["A"] * (E_TN - V) - d["hA"] * (TT - d["Tamb"])) / d["MCp"]

    k1 = dTdt(xch, T)
    k2 = dTdt(x_new, T + dt * k1)
    T_new = T + 0.5 * dt * (k1 + k2)
    return np.clip(x_new, 1e-3, 0.999), T_new


def theta_true(t):
    """Degradation scenario: anode tortuosity rises by 50 % between 300 s and 500 s."""
    return 1.0 + 0.5 * np.clip((t - 300.0) / 200.0, 0.0, 1.0)

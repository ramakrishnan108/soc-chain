"""Gas transport through a porous anode: Fick law and binary dusty-gas model.

Both closures return the hydrogen mole fraction and the pressure at the triple-phase
boundary (TPB) for a given current density i [A/m2] and channel hydrogen fraction xch.
A geometry g is a dict with L (thickness), eps (porosity), tau (tortuosity factor) and
r (mean pore radius), all in SI units. theta multiplies the tortuosity; it is used as a
degradation factor in the estimator.
"""

import numpy as np

from .constants import F, M_H2, M_H2O, MU_GAS, P0, R


def knudsen_diffusivity(T, M, r_pore):
    """Knudsen diffusivity of a gas of molar mass M in a pore of radius r_pore [m2/s]."""
    return (2.0 / 3.0) * r_pore * np.sqrt(8.0 * R * T / (np.pi * M))


def binary_diffusivity(T):
    """H2/H2O binary diffusivity at P0 from the Fuller correlation [m2/s]."""
    return (
        1.013e-2 * T**1.75 * np.sqrt(1 / 2.016 + 1 / 18.015) / (P0 * (7.07 ** (1 / 3) + 12.7 ** (1 / 3)) ** 2)
    )


def transport_coeffs(T, g, theta=1.0):
    """Effective binary and Knudsen diffusivities and the permeability of the anode."""
    tau = g["tau"] * theta
    f = g["eps"] / tau
    D12_eff = f * binary_diffusivity(T)
    DK_h2 = f * knudsen_diffusivity(T, M_H2, g["r"])
    DK_h2o = f * knudsen_diffusivity(T, M_H2O, g["r"])
    B0 = g["eps"] * g["r"] ** 2 / (8 * tau)
    return D12_eff, DK_h2, DK_h2o, B0


def tpb_fick(i, xch, T, g, theta=1.0, p=P0):
    """Cheap closure: Fick law with a Bosanquet diffusivity and uniform pressure."""
    D12_eff, DK_h2, _, _ = transport_coeffs(T, g, theta)
    D_mix = 1.0 / (1.0 / D12_eff + 1.0 / DK_h2)
    x = xch - (np.asarray(i, float) / (2 * F)) * g["L"] * R * T / (p * D_mix)
    return x, p + 0 * x


def tpb_dgm(i, xch, T, g, theta=1.0, p=P0, n=20):
    """Detailed closure: binary dusty-gas model with its pressure gradient.

    The two coupled equations for the hydrogen fraction and the pressure are integrated
    across the anode with n fourth-order Runge-Kutta steps.
    """
    D12_eff, DK_h2, DK_h2o, B0 = transport_coeffs(T, g, theta)
    N = np.asarray(i, float) / (2 * F)
    # broadcast all inputs to one shape
    x = np.asarray(xch, float) + 0 * N + 0 * np.asarray(T, float) + 0 * np.asarray(theta, float)
    pp = p + 0 * x
    h = g["L"] / n

    def rhs(x, pp):
        viscous = B0 * pp / MU_GAS
        dp = -R * T * N * (1 / DK_h2 - 1 / DK_h2o) / (1 + viscous * (x / DK_h2 + (1 - x) / DK_h2o))
        dx = (-R * T * N * (1 / DK_h2 + pp / (D12_eff * P0)) - x * dp * (1 + viscous / DK_h2)) / pp
        return dx, dp

    for _ in range(n):
        k1 = rhs(x, pp)
        k2 = rhs(x + 0.5 * h * k1[0], pp + 0.5 * h * k1[1])
        k3 = rhs(x + 0.5 * h * k2[0], pp + 0.5 * h * k2[1])
        k4 = rhs(x + h * k3[0], pp + h * k3[1])
        x = x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        pp = pp + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return x, pp


# Closures by name. To add another one (for example MBFM-uf), write a function
# f(i, xch, T, g, theta=1.0) -> (x_tpb, p_tpb) and register it: CLOSURES["mbfm_uf"] = f
CLOSURES = {"fick": tpb_fick, "dgm": tpb_dgm}

"""Closed-loop control of the dynamic cell: PI baseline and move-blocked MPC.

The MPC plans current density and fuel utilisation over H steps in nb blocks, with soft
limits on temperature and on the hydrogen fraction at the reaction zone. Gradients are
taken by finite differences on a batch of plans, which keeps the code free of autodiff.
"""

import time

import numpy as np
from scipy.optimize import minimize

from .constants import F, LHV_H2
from .dynamics import DYN, LIMITS, dyn_step, theta_true
from . import estimator

MPC = dict(
    H=16,  # prediction horizon [steps]
    nb=4,  # number of input blocks
    w_f=0.02,  # weight on fuel flow
    w_d=0.02,  # weight on input moves
    rho=30.0,  # weight on limit violations
    i_lo=500.0,
    i_hi=12000.0,
    uf_lo=0.30,
    uf_hi=LIMITS["Uf_max"],
    margin=0.01,  # keep this much above the TPB hydrogen limit
)


def _inputs(Zs):
    """Scaled plans (B, 2*nb) -> current density and fuel utilisation blocks."""
    nb = MPC["nb"]
    current = MPC["i_lo"] + Zs[:, :nb] * (MPC["i_hi"] - MPC["i_lo"])
    utilisation = MPC["uf_lo"] + Zs[:, nb:] * (MPC["uf_hi"] - MPC["uf_lo"])
    return current, utilisation


def mpc_cost(Zs, x0, T0_, theta, P_ref, u_prev, model):
    """Cost of a batch of input plans Zs (B, 2*nb), scaled to [0, 1]."""
    B = Zs.shape[0]
    nb, H = MPC["nb"], MPC["H"]
    per_block = H // nb
    current, utilisation = _inputs(Zs)

    x = np.full(B, x0)
    T = np.full(B, T0_)
    J = np.zeros(B)
    for k in range(H):
        i = current[:, k // per_block]
        fuel_in = i * DYN["A"] / (2 * F * DYN["xin"] * utilisation[:, k // per_block])
        x, T = dyn_step(x, T, i, fuel_in, lambda ii, xx, TT: model(ii, xx, TT, theta))
        V, x_tpb = model(i, x, T, theta)
        tracking = ((V * i * DYN["A"] - P_ref[min(k, len(P_ref) - 1)]) / 10.0) ** 2
        fuel = MPC["w_f"] * fuel_in / 5e-4
        too_hot = (np.maximum(0, T - LIMITS["Tmax"]) / 5.0) ** 2
        starved = (np.maximum(0, LIMITS["xtpb_min"] + MPC["margin"] - x_tpb) / 0.02) ** 2
        J += tracking + fuel
        J += MPC["rho"] * too_hot + MPC["rho"] * starved

    plans = np.concatenate(
        [u_prev[None, :].repeat(B, 0).reshape(B, 2, 1), Zs.reshape(B, 2, nb)], axis=2
    )
    moves = np.diff(plans, axis=2)
    return J + MPC["w_d"] * H * np.sum(moves**2, axis=(1, 2))


def mpc_solve(z0, x0, T0_, theta, P_ref, u_prev, model):
    """Optimise the scaled plan with L-BFGS-B, starting from z0."""

    def cost_and_gradient(z):
        d = 1e-4
        batch = np.vstack([z[None, :], z[None, :] + d * np.eye(len(z))])
        J = mpc_cost(batch, x0, T0_, theta, P_ref, u_prev, model)
        return J[0], (J[1:] - J[0]) / d

    result = minimize(
        cost_and_gradient,
        z0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, 1)] * len(z0),
        options=dict(maxiter=40),
    )
    return result.x


LOG_KEYS = ["P", "T", "xtpb", "Uf", "i", "Fin", "V", "th_hat", "tsolve"]


def closed_loop(mode, P_demand, plant, surrogate, seed=0):
    """Run one controller on the plant while the anode degrades.

    mode is 'pi' (PI on current, fixed utilisation 0.75, 0.60 V safeguard),
    'mpc_nominal' (MPC with the true state but theta = 1) or
    'mpc_sensor' (MPC fed by the Kalman filter, which sees only voltage and temperature).
    Returns a dict of logged trajectories.
    """
    rng = np.random.default_rng(seed)
    n = len(P_demand)
    d = DYN
    nb = MPC["nb"]
    log = {k: np.zeros(n) for k in LOG_KEYS}

    x, T = 0.40, 1050.0  # plant state
    z = np.array([0.40, 1050.0, 1.0])  # estimator state
    P_cov = estimator.P0.copy()
    i_pi, e_prev = 3000.0, 0.0
    plan = np.concatenate(
        [np.full(nb, (3000.0 - MPC["i_lo"]) / (MPC["i_hi"] - MPC["i_lo"])), np.full(nb, 0.6)]
    )
    u_prev = plan[[0, nb]]

    for k in range(n):
        theta = theta_true(k * d["dt"])
        t_start = time.time()
        if mode == "pi":
            V_now = plant(i_pi, x, T, theta)[0]
            error = P_demand[k] - V_now * i_pi * d["A"]
            if V_now < 0.60:  # safeguard: back off below 0.60 V
                i_pi *= 0.97
            else:
                i_pi = float(
                    np.clip(i_pi + 20.0 * (error - e_prev) + 20.0 * error, MPC["i_lo"], MPC["i_hi"])
                )
            e_prev = error
            i, Uf = i_pi, 0.75
        else:
            if mode == "mpc_nominal":
                x_m, T_m, th_m = x, T, 1.0
            else:
                x_m, T_m, th_m = z[0], z[1], z[2]
            plan = mpc_solve(plan, x_m, T_m, th_m, P_demand[k : k + MPC["H"]], u_prev, surrogate)
            i = MPC["i_lo"] + plan[0] * (MPC["i_hi"] - MPC["i_lo"])
            Uf = MPC["uf_lo"] + plan[nb] * (MPC["uf_hi"] - MPC["uf_lo"])
            u_prev = plan[[0, nb]]
        log["tsolve"][k] = time.time() - t_start

        fuel_in = i * d["A"] / (2 * F * d["xin"] * Uf)
        x, T = dyn_step(x, T, i, fuel_in, lambda ii, xx, TT: plant(ii, xx, TT, theta))
        x, T = float(x), float(T)
        V, x_tpb = plant(i, x, T, theta)
        V, x_tpb = float(V), max(float(x_tpb), 0.0)

        if mode == "mpc_sensor":
            y = np.array(
                [
                    V + estimator.SIGMA_V * rng.standard_normal(),
                    T + estimator.SIGMA_T * rng.standard_normal(),
                ]
            )
            z, P_cov = estimator.ekf_step(z, P_cov, np.array([i, fuel_in]), y, surrogate)

        values = [V * i * d["A"], T, x_tpb, Uf, i, fuel_in, V, z[2]]
        for key, value in zip(LOG_KEYS[:-1], values):
            log[key][k] = value
    return log


def metrics(log, P_demand):
    """Tracking error, limits, efficiency and solve time of one closed-loop run."""
    dt = DYN["dt"]
    return dict(
        rmse_W=float(np.sqrt(np.mean((log["P"] - P_demand) ** 2))),
        Tmax=float(log["T"].max()),
        xtpb_min=float(log["xtpb"].min()),
        t_below_s=float(dt * np.sum(log["xtpb"] < LIMITS["xtpb_min"] - 1e-3)),
        t_hot_s=float(dt * np.sum(log["T"] > LIMITS["Tmax"] + 0.5)),
        eff=float(100 * np.sum(log["P"]) / np.sum(log["Fin"] * DYN["xin"] * LHV_H2)),
        solve_ms=float(1e3 * np.mean(log["tsolve"])),
    )


def max_safe_power(plant, theta):
    """Largest steady power [W] that keeps temperature and TPB hydrogen inside the limits."""
    from .constants import E_TN

    best = 0.0
    for Uf in np.linspace(0.3, 0.85, 23):
        i = np.linspace(500, 12000, 240)
        x = DYN["xin"] * (1 - Uf)
        T = np.full_like(i, 1050.0)
        for _ in range(60):  # fixed-point iteration on the steady energy balance
            V, x_tpb = plant(i, x, T, theta)
            T = DYN["Tamb"] + i * DYN["A"] * (E_TN - V) / DYN["hA"]
        V, x_tpb = plant(i, x, T, theta)
        ok = (T <= LIMITS["Tmax"]) & (x_tpb >= LIMITS["xtpb_min"])
        if ok.any():
            best = max(best, float((V * i * DYN["A"])[ok].max()))
    return best

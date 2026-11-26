"""Step 6. Closed-loop control: does the soft sensor change what the controller can do safely?

Three controllers run on the full model while the anode degrades (theta 1.0 -> 1.5
between 300 s and 500 s):
  1. PI + fixed fuel utilisation 0.75, with a 0.60 V low-voltage safeguard
  2. MPC with a nominal model: knows channel fraction and temperature, believes theta = 1
  3. MPC + soft sensor: sees only voltage and temperature and uses the Kalman filter of step 5

Limits: temperature <= 1100 K, H2 fraction at the TPB >= 0.10, fuel utilisation <= 0.85.
The demand is a sequence of fractions of the largest safe steady power of the healthy cell.
Solve time is measured on this CPU; this is not a test on an embedded board.
"""

import platform
import time

import numpy as np

from socmodels import results
from socmodels.control import MPC, closed_loop, max_safe_power, metrics, mpc_solve
from socmodels.dynamics import DYN, LIMITS, theta_true
from socmodels.models import full_model, trained_surrogate
from socmodels.plotting import plt

STEP = "control"
SEED = 7
LEVELS = [0.55, 0.80, 0.95, 0.95, 0.65, 0.92]  # demand as a fraction of the safe power
N_STEPS = 180  # 900 s
MODES = {"pi": "PI + fixed U$_f$", "mpc_nominal": "MPC, nominal model", "mpc_sensor": "MPC + soft sensor"}
COLOURS = {"pi": "C7", "mpc_nominal": "C1", "mpc_sensor": "C0"}


def demand(P_safe):
    return np.repeat(LEVELS, N_STEPS // len(LEVELS)) * P_safe


def compute():
    t0 = time.time()
    full, sur = full_model(), trained_surrogate()
    P_healthy, P_degraded = max_safe_power(full, 1.0), max_safe_power(full, 1.5)
    P_demand = demand(P_healthy)

    logs = {mode: closed_loop(mode, P_demand, full, sur, seed=SEED) for mode in MODES}
    scores = {mode: metrics(logs[mode], P_demand) for mode in logs}

    # cost of one MPC step with the full model as predictor, against the surrogate
    plan = np.concatenate([np.full(MPC["nb"], 0.3), np.full(MPC["nb"], 0.6)])
    u_prev = plan[[0, MPC["nb"]]]
    t_start = time.time()
    mpc_solve(plan, 0.4, 1060.0, 1.0, P_demand[: MPC["H"]], u_prev, full)
    t_full = time.time() - t_start
    t_start = time.time()
    mpc_solve(plan, 0.4, 1060.0, 1.0, P_demand[: MPC["H"]], u_prev, sur)
    t_sur = time.time() - t_start

    r = dict(
        Pmax_healthy_W=P_healthy,
        Pmax_degraded_W=P_degraded,
        metrics=scores,
        levels=LEVELS,
        t_mpc_full_s=t_full,
        t_mpc_sur_s=t_sur,
        sample_time_s=DYN["dt"],
        cpu=platform.processor() or platform.machine(),
        seconds=time.time() - t0,
    )
    arrays = dict(Pdem=P_demand, t=np.arange(N_STEPS) * DYN["dt"])
    for mode, log in logs.items():
        for key, values in log.items():
            arrays[mode + "__" + key] = values
    results.save(STEP, r, arrays)
    return r, arrays


def plot(r, a):
    t = a["t"]
    fig, ax = plt.subplots(2, 3, figsize=(14, 6))
    ax[0, 0].plot(t, a["Pdem"], "k--", label="demand")
    for mode, name in MODES.items():
        c = COLOURS[mode]
        ax[0, 0].plot(t, a[mode + "__P"], c, label=name)
        ax[0, 1].plot(t, a[mode + "__T"], c)
        ax[0, 2].plot(t, a[mode + "__xtpb"], c)
        ax[1, 0].plot(t, a[mode + "__Uf"], c)
        ax[1, 1].plot(t, a[mode + "__i"] / 1e4, c)
    ax[0, 1].axhline(LIMITS["Tmax"], color="r", ls=":")
    ax[0, 2].axhline(LIMITS["xtpb_min"], color="r", ls=":")
    ax[1, 0].axhline(LIMITS["Uf_max"], color="r", ls=":")
    ax[1, 2].plot(t, theta_true(t), "k", lw=2, label="true θ (hidden)")
    ax[1, 2].plot(t, a["mpc_sensor__th_hat"], "C0", label="estimated θ")
    ax[1, 2].legend(fontsize=8)

    titles = [
        "power [W]  (grey band: anode degrades)",
        "cell temperature [K]",
        "H$_2$ fraction at the TPB [-]",
        "fuel utilisation [-]",
        "current density [A cm$^{-2}$]",
        "degradation factor θ [-]",
    ]
    for axk, title in zip(ax.ravel(), titles):
        axk.set_title(title, fontsize=9)
        axk.set_xlabel("time [s]")
        axk.axvspan(300, 500, color="k", alpha=0.05)
    ax[0, 0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    results.save_figure(fig, STEP, "fig6_control")

    m = r["metrics"]
    lines = [
        ("tracking RMSE [W]", "rmse_W", "%.2f"),
        ("max. temperature [K]", "Tmax", "%.1f"),
        ("time above 1100 K [s]", "t_hot_s", "%.0f"),
        ("min. H2 fraction at TPB [-]", "xtpb_min", "%.3f"),
        ("time below the TPB limit [s]", "t_below_s", "%.0f"),
        ("electrical efficiency (LHV) [%]", "eff", "%.1f"),
        ("controller time per step [ms]", "solve_ms", "%.1f"),
    ]
    rows = [[label] + [fmt % m[mode][key] for mode in MODES] for label, key, fmt in lines]
    header = ["900 s closed loop", "PI + fixed Uf", "MPC, nominal model", "MPC + soft sensor"]
    results.save_table(STEP, results.markdown_table(rows, header))
    print(
        "\nLargest safe steady power: healthy %.1f W, degraded %.1f W"
        % (r["Pmax_healthy_W"], r["Pmax_degraded_W"])
    )
    print(
        "One MPC step: %.2f s with the full model, %.2f s with the surrogate; sampling time %.0f s"
        % (r["t_mpc_full_s"], r["t_mpc_sur_s"], r["sample_time_s"])
    )


if __name__ == "__main__":
    plot(*compute())

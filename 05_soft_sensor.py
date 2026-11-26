"""Step 5. Reduced model and estimator: the soft sensor.

Can a fast reduced model, fed only with voltage and temperature, recover the states that
are not measured?

  full model      lumped dynamic cell with the dusty-gas anode, the pore-scale geometry and
                  the fitted kinetics
  reduced model   the same two balances, with a small neural network in place of the
                  dusty-gas and kinetics calculation; it also takes a degradation factor
                  theta that multiplies the tortuosity
  estimator       extended Kalman filter, state (channel H2 fraction, temperature, theta);
                  measurements: cell voltage and temperature only
  test            the true anode degrades (theta 1.0 -> 1.5 between 300 s and 500 s); the
                  filter is not told
"""

import time

import numpy as np

from socmodels import estimator, results
from socmodels.constants import F
from socmodels.dynamics import DYN, LIMITS, dyn_step, theta_true
from socmodels.models import full_model
from socmodels.plotting import plt
from socmodels.surrogate import train_surrogate

STEP = "soft_sensor"
SEED = 7
N_STEPS = 240  # 1200 s


def timing(fun, n=300):
    t0 = time.time()
    for _ in range(n):
        fun(5000.0, 0.4, 1070.0, 1.2)
    return (time.time() - t0) / n


def compute():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    full = full_model()

    sur, accuracy, (V_test, V_pred) = train_surrogate(full, rng, seed=SEED)
    t_full, t_sur = timing(full), timing(sur)

    # random load steps: hold current and utilisation for 4-10 steps
    current = np.zeros(N_STEPS)
    utilisation = np.zeros(N_STEPS)
    k = 0
    while k < N_STEPS:
        hold = int(rng.integers(4, 11))
        current[k : k + hold] = rng.uniform(3000, 7000)
        utilisation[k : k + hold] = rng.uniform(0.5, 0.8)
        k += hold
    fuel_in = current * DYN["A"] / (2 * F * DYN["xin"] * utilisation)

    t = np.arange(N_STEPS + 1) * DYN["dt"]
    x, T, x_tpb, V = (np.zeros(N_STEPS + 1) for _ in range(4))
    x[0], T[0] = 0.35, 1065.0
    Z = np.zeros((N_STEPS + 1, 3))  # estimates
    S = np.zeros((N_STEPS + 1, 3))  # their standard deviations
    x_tpb_hat = np.zeros(N_STEPS + 1)

    z = np.array([0.55, 1040.0, 1.0])  # deliberately wrong start
    P = estimator.P0.copy()
    Z[0], S[0] = z, np.sqrt(np.diag(P))
    for k in range(N_STEPS):
        theta = theta_true(t[k + 1])
        x[k + 1], T[k + 1] = dyn_step(
            x[k], T[k], current[k], fuel_in[k], lambda i, xx, TT: full(i, xx, TT, theta)
        )
        V[k + 1], x_tpb[k + 1] = full(current[k], x[k + 1], T[k + 1], theta)
        y = np.array(
            [
                V[k + 1] + estimator.SIGMA_V * rng.standard_normal(),
                T[k + 1] + estimator.SIGMA_T * rng.standard_normal(),
            ]
        )
        z, P = estimator.ekf_step(z, P, np.array([current[k], fuel_in[k]]), y, sur)
        Z[k + 1], S[k + 1] = z, np.sqrt(np.diag(P))
        x_tpb_hat[k + 1] = sur(current[k], z[0], z[1], z[2])[1]

    after = slice(20, None)  # skip the first 100 s while the filter converges
    theta_t = theta_true(t)

    def rmse(a, b):
        return float(np.sqrt(np.mean((a[after] - b[after]) ** 2)))

    est = dict(
        rmse_xch=rmse(Z[:, 0], x),
        rmse_xtpb=rmse(x_tpb_hat, x_tpb),
        rmse_theta=rmse(Z[:, 2], theta_t),
        rmse_T=rmse(Z[:, 1], T),
        cover3s_xch=float(np.mean(np.abs(Z[after, 0] - x[after]) < 3 * S[after, 0])),
        cover3s_theta=float(np.mean(np.abs(Z[after, 2] - theta_t[after]) < 3 * S[after, 2])),
    )
    r = dict(
        surrogate=accuracy,
        t_full_ms=1e3 * t_full,
        t_sur_ms=1e3 * t_sur,
        estimator=est,
        seconds=time.time() - t0,
    )
    arrays = dict(
        tt=t, xt=x, Tt=T, xtp=x_tpb, Z=Z, Sg=S, xtp_hat=x_tpb_hat, thv=theta_t, Vte=V_test, Vp=V_pred
    )
    arrays.update({"sur_" + k: v for k, v in sur.to_arrays().items()})
    results.save(STEP, r, arrays)
    return r, arrays


def plot(r, a):
    t = a["tt"]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    ax[0].plot(a["Vte"], a["Vp"], ".", ms=2)
    ax[0].plot([0.3, 1.1], [0.3, 1.1], "k--", lw=0.8)
    ax[0].set_xlabel("full model voltage [V]")
    ax[0].set_ylabel("surrogate voltage [V]")
    ax[0].set_title("surrogate, unseen points\nRMSE %.1f mV" % r["surrogate"]["rmse_V_mV"], fontsize=9)

    panels = [
        ("xt", "channel H$_2$ fraction [-]", 0),
        ("xtp", "H$_2$ fraction at the TPB [-]", None),
        ("thv", "degradation factor θ [-]", 2),
    ]
    for k, (key, label, column) in enumerate(panels):
        axk = ax[k + 1]
        axk.plot(t[1:], a[key][1:], "k", lw=2, label="true (hidden)")
        estimate = a["xtp_hat"] if column is None else a["Z"][:, column]
        axk.plot(t[1:], estimate[1:], "C3", label="estimated from V and T")
        if column is not None:
            band = 3 * a["Sg"][:, column]
            axk.fill_between(
                t, a["Z"][:, column] - band, a["Z"][:, column] + band, color="C3", alpha=0.15, label="±3σ"
            )
        axk.set_xlabel("time [s]")
        axk.set_title(label, fontsize=9)
        axk.legend(fontsize=7)
    ax[2].axhline(LIMITS["xtpb_min"], color="r", ls=":")
    fig.tight_layout()
    results.save_figure(fig, STEP, "fig5_estimator")

    e, s = r["estimator"], r["surrogate"]
    rows = [
        ["surrogate voltage error (unseen points)", "%.1f mV" % s["rmse_V_mV"]],
        ["surrogate TPB fraction error", "%.4f" % s["rmse_x"]],
        ["time per call, full model / surrogate", "%.2f ms / %.3f ms" % (r["t_full_ms"], r["t_sur_ms"])],
        ["estimate of channel H2 fraction, RMSE", "%.3f" % e["rmse_xch"]],
        ["estimate of TPB H2 fraction, RMSE", "%.3f" % e["rmse_xtpb"]],
        ["estimate of degradation factor, RMSE", "%.3f" % e["rmse_theta"]],
        [
            "inside own ±3σ band (channel fraction / θ)",
            "%.0f %% / %.0f %%" % (100 * e["cover3s_xch"], 100 * e["cover3s_theta"]),
        ],
    ]
    results.save_table(STEP, results.markdown_table(rows, ["quantity", "value"]))


if __name__ == "__main__":
    plot(*compute())

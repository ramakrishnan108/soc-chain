"""Step 7. Error budget: the picture with numbers.

Every link is reduced to one question: how many millivolts of cell voltage change when the
cheap model replaces the detailed one? Rows marked "not run" are links this build does
not cover. Fast; recomputed from the saved steps.
"""

import numpy as np
from matplotlib.patches import FancyBboxPatch

from socmodels import results
from socmodels.plotting import plt

STEP = "error_budget"
NOT_RUN = [
    ("4 Cell scale", "1-D model vs 3-D CFD (OpenFOAM)"),
    ("1 Atomistic energetics", "ML potential vs DFT for O and CO"),
    ("6 Controller", "embedded board, real stack"),
]


def largest(values):
    return np.abs(np.array(values)).max()


def compute():
    atoms = results.load("atoms")[0]
    kin = results.load("kinetics")[0]
    cell = results.load("cell")[0]
    soft = results.load("soft_sensor")[0]
    dV = cell["dV_mV"]

    def mV(values):
        return np.abs(values).tolist()

    rows = [
        (
            "1 Atomistic energetics",
            "±%.2f eV on adsorbed H" % atoms["dE_H_eV"],
            np.abs(np.array(kin["energetics_mV"])).max(0).tolist(),
        ),
        (
            "2 Electrode kinetics",
            "BV with one constant i0 vs elementary",
            mV(dV["kinetics (BV, one constant i0 vs elementary)"]),
        ),
        (
            "2 Electrode kinetics",
            "BV with gas dependence (fitted on set A) vs elementary",
            mV(dV["kinetics (BV fitted on set A vs elementary)"]),
        ),
        ("2 Electrode kinetics", "Marcus–Hush–Chidsey (λ = 1 eV) vs BV", mV(kin["mhc_minus_bv_mV"]["1.0"])),
        (
            "3 Pore scale",
            "Bruggeman tortuosity vs pore-scale solver",
            mV(dV["microstructure (Bruggeman vs pore scale)"]),
        ),
        ("4 Cell scale", "Fick law vs dusty-gas model", mV(dV["transport closure (Fick vs DGM)"])),
        (
            "4 Cell scale",
            "well-mixed channel vs along-channel model",
            mV(dV["channel (well-mixed vs along-channel)"]),
        ),
        ("5 Reduced model", "neural surrogate vs full model (RMSE)", [soft["surrogate"]["rmse_V_mV"]] * 3),
    ]
    rows.sort(key=lambda row: -max(row[2]))
    r = dict(rows=[[a, b] + v for a, b, v in rows], notrun=NOT_RUN, currents_A_cm2=[0.2, 0.5, 0.8])
    results.save(STEP, r)
    return r


def chain_summary():
    """One line per link, for the left half of the figure."""
    atoms = results.load("atoms")[0]
    kin = results.load("kinetics")[0]
    pore = results.load("pore_scale")[0]
    cell = results.load("cell")[0]["dV_mV"]
    soft = results.load("soft_sensor")[0]
    m = results.load("control")[0]["metrics"]
    E_ml = atoms["E_ads"].get("MACE-MP-0", atoms["E_ads"]["EMT"])
    fv, lbm = pore["crosscheck_Deff"]
    return [
        (
            "Atomistic energetics",
            "H on Ni(111): %.2f eV (%s); carried ±%.2f eV"
            % (E_ml["H"], atoms["best_model"], atoms["dE_H_eV"]),
        ),
        (
            "Electrode kinetics",
            "that uncertainty = up to %.0f mV; constant-i$_0$ BV off by up to %.0f mV"
            % (largest(kin["energetics_mV"]), largest(cell["kinetics (BV, one constant i0 vs elementary)"])),
        ),
        (
            "Pore scale",
            "tortuosity %.1f (Bruggeman %.1f); FV and LBM agree within %.1f %%"
            % (pore["tau"], pore["tau_bruggeman"], 100 * abs(lbm / fv - 1)),
        ),
        (
            "Cell scale",
            "Fick vs dusty-gas up to %.0f mV; channel model up to %.0f mV"
            % (
                largest(cell["transport closure (Fick vs DGM)"]),
                largest(cell["channel (well-mixed vs along-channel)"]),
            ),
        ),
        (
            "Reduced model and estimator",
            "surrogate %.1f mV; hidden degradation found within %.2f"
            % (soft["surrogate"]["rmse_V_mV"], soft["estimator"]["rmse_theta"]),
        ),
        (
            "Controller",
            "time below TPB limit: %.0f s (nominal MPC) → %.0f s (with soft sensor)"
            % (m["mpc_nominal"]["t_below_s"], m["mpc_sensor"]["t_below_s"]),
        ),
    ]


def plot(r):
    fig = plt.figure(figsize=(15, 5.8))
    ax_bar = fig.add_axes([0.60, 0.1, 0.39, 0.8])
    ax_chain = fig.add_axes([0.0, 0.02, 0.31, 0.96])
    ax_chain.axis("off")

    labels = ["%s\n%s" % (row[0], row[1]) for row in r["rows"]][::-1]
    y = np.arange(len(labels))
    for k, (colour, current) in enumerate(zip(["C0", "C1", "C3"], ["0.2", "0.5", "0.8"])):
        values = [max(row[2 + k], 0.05) for row in r["rows"]][::-1]
        ax_bar.barh(y + (k - 1) * 0.27, values, 0.27, color=colour, label=current + " A cm$^{-2}$")
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(labels, fontsize=8)
    ax_bar.set_xscale("log")
    ax_bar.set_xlabel("change in cell voltage, cheap model vs detailed model [mV]")
    ax_bar.set_title("Error budget (1073 K, U$_f$ = 0.70)", fontsize=10)
    ax_bar.legend(fontsize=8, loc="lower right")

    for k, (name, text) in enumerate(chain_summary()):
        y0 = 0.86 - k * 0.155
        last = k == 5
        box = FancyBboxPatch(
            (0.03, y0),
            0.94,
            0.115,
            boxstyle="round,pad=0.01",
            fc="#e8f0fb" if last else "white",
            ec="#2a6fdb" if last else "0.5",
            lw=1.6 if last else 1.0,
            transform=ax_chain.transAxes,
        )
        ax_chain.add_patch(box)
        ax_chain.text(0.06, y0 + 0.075, name, fontsize=9.5, fontweight="bold", transform=ax_chain.transAxes)
        ax_chain.text(0.06, y0 + 0.025, text, fontsize=7, transform=ax_chain.transAxes)
        if not last:
            ax_chain.annotate(
                "",
                xy=(0.5, y0 - 0.035),
                xytext=(0.5, y0 - 0.005),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="0.4"),
            )
    results.save_figure(fig, STEP, "fig7_budget")

    rows = [[row[0], row[1]] + ["%.1f" % v for v in row[2:]] for row in r["rows"]]
    rows += [[a, b, "not run", "not run", "not run"] for a, b in r["notrun"]]
    header = ["link", "cheap vs detailed", "0.2 A/cm2 [mV]", "0.5 A/cm2 [mV]", "0.8 A/cm2 [mV]"]
    results.save_table(STEP, results.markdown_table(rows, header))


if __name__ == "__main__":
    plot(compute())

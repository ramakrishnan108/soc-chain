"""Step 8. Write report.md and report.html from the saved steps."""

import numpy as np

from socmodels import report, results

STEPS = ["atoms", "kinetics", "pore_scale", "cell", "soft_sensor", "control", "error_budget"]


def largest(values):
    return np.abs(np.array(values)).max()


def main():
    r = {step: results.load(step)[0] for step in STEPS}
    atoms, kin, pore, cell = r["atoms"], r["kinetics"], r["pore_scale"], r["cell"]
    soft, ctrl, budget = r["soft_sensor"], r["control"], r["error_budget"]
    m, est = ctrl["metrics"], soft["estimator"]
    top, low = budget["rows"][0], budget["rows"][-1]
    E = {k: largest(v) for k, v in kin["errs"].items()}

    summary = (
        "**Summary.** One chain of models is run from atomistic energetics to a controller for a "
        "hydrogen-fed solid oxide cell at 1073 K. At each link a cheap model is compared with a "
        "detailed one, and the difference is expressed as a change in cell voltage. "
        'The largest term is "%s: %s" (up to %.0f mV). The smallest is "%s: %s" (up to %.1f mV). '
        "A Kalman filter that sees only voltage and temperature recovers a hidden rise in anode "
        "tortuosity within %.2f. With this soft sensor, model predictive control spends %.0f s below "
        "the hydrogen limit at the reaction zone, against %.0f s for the same controller without it "
        "and %.0f s for PI control."
        % (
            top[0][2:],
            top[1],
            max(top[2:]),
            low[0][2:],
            low[1],
            max(low[2:]),
            est["rmse_theta"],
            m["mpc_sensor"]["t_below_s"],
            m["mpc_nominal"]["t_below_s"],
            m["pi"]["t_below_s"],
        )
    )
    caveat = (
        "**Read this first.** The mechanism file used for the elementary kinetics (Cantera "
        "`sofc.yaml`) carries example rate constants, the 3-D structure is synthetic, and no "
        "experimental curve is used. The numbers show that the chain runs and what it can rank. "
        "They are not yet statements about a real cell."
    )

    lines = [
        "# From atoms to operation: an error budget for a solid oxide cell model",
        "",
        report.byline("soc-chain"),
        "",
        summary,
        "",
        caveat,
        "",
    ]
    lines += report.section(
        "1. The chain and its error budget",
        "error_budget",
        "fig7_budget",
        "Conditions: 1073 K, fuel utilisation %.2f, anode 1 mm thick. Each row is the absolute "
        "change in cell voltage." % cell["Uf"],
    )
    lines += report.section(
        "2. Atomistic energetics",
        "atoms",
        "fig1_adsorption",
        "Adsorption energies on a Ni(111) slab (3×3×4 atoms). Uncertainty carried forward on "
        "adsorbed hydrogen: %.2f eV (%s)." % (atoms["dE_H_eV"], atoms["dE_H_source"]),
    )
    lines += ["- " + note for note in atoms["notes"]] + [""]
    lines += report.section(
        "3. Electrode kinetics",
        "kinetics",
        "fig2_kinetics",
        "\n".join(
            [
                "- Butler–Volmer fitted on hydrogen-rich gas (set A) and tested on steam-rich gas (set B): "
                "error up to %.0f mV with one constant exchange current, and up to %.0f mV when the "
                "exchange current depends on gas composition." % (E["const_i0_setB"], E["fitA_setB"]),
                "- Shifting the enthalpy of adsorbed hydrogen by ±%.2f eV moves the anode overpotential "
                "by up to %.0f mV at 0.8 A/cm²." % (atoms["dE_H_eV"], largest(kin["energetics_mV"])),
                "- Marcus–Hush–Chidsey against Butler–Volmer at 1073 K: %.1f mV at 0.8 A/cm² for a "
                "reorganisation energy of 1 eV. The two laws separate at large overpotential and low "
                "temperature (figure, middle)." % abs(kin["mhc_minus_bv_mV"]["1.0"][2]),
                "- Check: the equilibrium potential follows the Nernst slope (%.4f V computed, %.4f V "
                "expected)." % tuple(kin["nernst_check"]),
            ]
        ),
    )
    lines += report.section(
        "4. Pore scale",
        "pore_scale",
        "fig3_pore",
        "Structure: %s. Connected porosity %.3f, tortuosity factor %.2f, Bruggeman value %.2f, mean "
        "pore radius %.2f µm. The lattice-Boltzmann run took %d steps."
        % (
            pore["source"],
            pore["eps"],
            pore["tau"],
            pore["tau_bruggeman"],
            pore["r_pore"] * 1e6,
            pore["lbm_iterations"],
        ),
    )
    lines += report.section(
        "5. Cell scale",
        "cell",
        "fig4_cell",
        "The along-channel model (20 segments, one voltage) stands in for a 3-D CFD model, which is not run here.",
    )
    lines += report.section(
        "6. Reduced model and estimator",
        "soft_sensor",
        "fig5_estimator",
        "The neural network replaces the dusty-gas and kinetics calculation inside the two balances. "
        "It was trained on %d points of the full model." % soft["surrogate"]["n_train"],
    )
    lines += report.section(
        "7. Controller",
        "control",
        "fig6_control",
        "Largest safe steady power: %.1f W healthy, %.1f W degraded. One predictive-control step takes "
        "%.2f s with the full model as predictor and %.2f s with the surrogate, on this CPU (%s); the "
        "sampling time is %.0f s. This is a timing on a general CPU, not a test on an embedded board."
        % (
            ctrl["Pmax_healthy_W"],
            ctrl["Pmax_degraded_W"],
            ctrl["t_mpc_full_s"],
            ctrl["t_mpc_sur_s"],
            ctrl["cpu"],
            ctrl["sample_time_s"],
        ),
    )
    lines += [
        "## 8. What is simplified, and what to replace next",
        "",
        "| Link | Used now | Replace with |",
        "|---|---|---|",
        "| Energetics | EMT and MACE-MP-0, no reference table | A potential trained on surface data, DFT spot checks, a reference table in `data/adsorption_reference.csv` |",
        "| Kinetics | Cantera example mechanism `sofc.yaml` | A published Ni–YSZ mechanism file (`02_kinetics.py --mechanism`); digitised pattern-electrode data |",
        "| Pore scale | Synthetic structure | Tomography volume in `data/structure.npy` |",
        "| Cell scale | 1-D anode, along-channel model, binary H2/H2O | MBFM-uf closure registered in `CLOSURES`; OpenFOAM model; `data/polarisation.csv` |",
        "| Estimator | Extended Kalman filter | Moving-horizon estimation |",
        "| Controller | Timing on a general CPU | Embedded board, then a single cell |",
        "",
        "## 9. Run record",
        "",
        "Computing time per step [s]: "
        + ", ".join("%s %.0f" % (step, r[step].get("seconds", 0)) for step in STEPS[:6])
        + ".",
        "",
    ]
    report.write(lines)


if __name__ == "__main__":
    main()

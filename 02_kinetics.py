"""Step 2. Electrode kinetics beyond Butler-Volmer.

  - Elementary steps on Ni, on the oxide and at the triple-phase boundary are solved with
    Cantera. They play the role of the "detailed" model.
  - Butler-Volmer laws are fitted on hydrogen-rich gas only (set A) and asked to predict
    steam-rich gas (set B), with one constant exchange current or with one that depends on
    gas composition.
  - Marcus-Hush-Chidsey is compared with Butler-Volmer.
  - The uncertainty of step 1 is carried in by shifting the enthalpy of adsorbed H by
    +-dE_H and solving the mechanism again.

The rate constants in Cantera's sofc.yaml are example values. The method is real; the
numbers change when a published Ni-YSZ mechanism is used (--mechanism).
"""

import argparse
import time

import numpy as np
from scipy.optimize import least_squares

from socmodels import elementary, results
from socmodels.constants import F, R, T0
from socmodels.elementary import ETA_GRID, T_GRID, X_GRID
from socmodels.kinetics import (
    eta_bv,
    eta_from_curve,
    exchange_current,
    i_bv,
    i_mhc,
    mhc_rates_exact,
    mhc_rates_zeng,
)
from socmodels.plotting import plt

STEP = "kinetics"
SET_A = [0.97, 0.90, 0.80]  # hydrogen-rich gas used for fitting
SET_B = [0.60, 0.40, 0.20, 0.10]  # steam-rich gas, not seen by the fit
I_TEST = [2000.0, 5000.0, 8000.0]  # A/m2


def nearest(grid, value):
    return int(np.argmin(abs(grid - value)))


def uncertainty_kJ():
    """dE_H from step 1 in kJ/mol (0.20 eV if step 1 is not part of this repository)."""
    dE_eV = results.load("atoms")[0]["dE_H_eV"] if results.exists("atoms") else 0.20
    return dE_eV * 96.485


def fit_bv(table, gases):
    """Fit k0, the two reaction orders, alpha and Ea to the elementary curves."""
    window = (ETA_GRID > 0.005) & (ETA_GRID <= 0.25)

    def residual(q):
        kp = dict(k0=np.exp(q[0]), a=q[1], b=q[2], alpha=q[3], Ea=q[4] * 1e3)
        res = []
        for T in T_GRID:
            a = nearest(T_GRID, T)
            for x in gases:
                b = nearest(X_GRID, x)
                model = i_bv(ETA_GRID[window], exchange_current(x, T, kp), T, kp["alpha"])
                res.append(np.log(model) - np.log(table[a, b, window]))
        return np.concatenate(res)

    q = least_squares(residual, [np.log(3000.0), 0.0, 0.5, 0.5, 100.0]).x
    return dict(k0=float(np.exp(q[0])), a=float(q[1]), b=float(q[2]), alpha=float(q[3]), Ea=float(q[4] * 1e3))


def fit_constant_i0(table, Ea):
    """Butler-Volmer with one constant exchange current, fitted on 97 % H2 at T0."""
    window = (ETA_GRID > 0.005) & (ETA_GRID <= 0.25)

    def residual(q):
        return np.log(i_bv(ETA_GRID[window], np.exp(q[0]), T0, q[1])) - np.log(table[1, -1, window])

    q = least_squares(residual, [np.log(2000.0), 0.5]).x
    return dict(k0=float(np.exp(q[0])), a=0.0, b=0.0, alpha=float(q[1]), Ea=Ea)


def errors_mV(kp, table, gases):
    """Butler-Volmer minus elementary anode overpotential [mV] at T0 and the test currents."""
    out = []
    for x in gases:
        b = nearest(X_GRID, x)
        out.append([1e3 * (eta_bv(i, x, T0, kp) - eta_from_curve(i, ETA_GRID, table[1, b])) for i in I_TEST])
    return np.array(out)


def compute(mechanism):
    t0 = time.time()
    dE_kJ = uncertainty_kJ()

    # elementary current-overpotential tables
    table = np.zeros((len(T_GRID), len(X_GRID), len(ETA_GRID)))
    E_eq = np.zeros((len(T_GRID), len(X_GRID)))
    for a, T in enumerate(T_GRID):
        for b, x in enumerate(X_GRID):
            table[a, b], E_eq[a, b] = elementary.anode_curve(x, T, mechanism=mechanism)
    table_plus = np.array([elementary.anode_curve(x, T0, +dE_kJ, mechanism)[0] for x in X_GRID])
    table_minus = np.array([elementary.anode_curve(x, T0, -dE_kJ, mechanism)[0] for x in X_GRID])

    # check: the equilibrium potential must follow the Nernst slope
    nernst_computed = E_eq[1, -1] - E_eq[1, 5]
    nernst_expected = -R * T0 / (2 * F) * np.log((0.97 / 0.03) / (0.5 / 0.5))

    # Butler-Volmer fits
    kp_A = fit_bv(table, SET_A)  # hydrogen-rich gas only
    kp_all = fit_bv(table, list(X_GRID))  # every gas; used by the cell and dynamic models
    kp_const = fit_constant_i0(table, kp_A["Ea"])

    errs = {
        "const_i0_setA": errors_mV(kp_const, table, SET_A),
        "const_i0_setB": errors_mV(kp_const, table, SET_B),
        "fitA_setA": errors_mV(kp_A, table, SET_A),
        "fitA_setB": errors_mV(kp_A, table, SET_B),
        "fitall_setB": errors_mV(kp_all, table, SET_B),
    }

    # Marcus-Hush-Chidsey: closed formula against the integral, then against Butler-Volmer
    eta = np.linspace(-0.6, 0.6, 61)
    formula_error = []
    for lam, T in [(0.3, 298.15), (1.0, 298.15), (0.3, T0), (1.0, T0)]:
        k_exact, _ = mhc_rates_exact(eta, lam, T)
        k_formula, _ = mhc_rates_zeng(eta, lam, T)
        formula_error.append(float(np.max(np.abs(k_formula / k_exact - 1))))

    i0_half = exchange_current(0.5, T0, kp_all)
    mhc_minus_bv = {}
    for lam in (0.5, 1.0, 2.0):
        curve = i_mhc(ETA_GRID, i0_half, lam, T0)
        mhc_minus_bv["%.1f" % lam] = [
            float(1e3 * (np.interp(i, curve, ETA_GRID) - eta_bv(i, 0.5, T0, dict(kp_all, alpha=0.5))))
            for i in I_TEST
        ]

    # atomistic uncertainty moved into the anode overpotential [mV], x_H2 = 0.5
    b5 = nearest(X_GRID, 0.5)
    energetics = [
        [
            float(1e3 * (eta_from_curve(i, ETA_GRID, t[b5]) - eta_from_curve(i, ETA_GRID, table[1, b5])))
            for i in I_TEST
        ]
        for t in (table_plus, table_minus)
    ]

    r = dict(
        kp_A=kp_A,
        kp_all=kp_all,
        kp_const=kp_const,
        Itest=I_TEST,
        errs={k: v.tolist() for k, v in errs.items()},
        mhc_formula_max_rel_err=formula_error,
        mhc_minus_bv_mV=mhc_minus_bv,
        energetics_mV=energetics,
        dE_kJ=dE_kJ,
        nernst_check=[float(nernst_computed), float(nernst_expected)],
        mechanism=mechanism,
        seconds=time.time() - t0,
    )
    arrays = dict(tab=table, tab_p=table_plus, tab_m=table_minus, Eeq=E_eq, XG=X_GRID, EG=ETA_GRID, TG=T_GRID)
    results.save(STEP, r, arrays)
    return r, arrays


def plot(r, a):
    table = a["tab"]
    dE = r["dE_kJ"] / 96.485
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))

    # left: elementary curves against the two Butler-Volmer fits
    for x, color in zip([0.97, 0.60, 0.20], ["C0", "C1", "C2"]):
        b = nearest(X_GRID, x)
        ax[0].plot(ETA_GRID * 1e3, table[1, b] / 1e4, color, lw=2, label="elementary, x$_{H2}$=%.2f" % x)
        for kp, style in [(r["kp_A"], "--"), (r["kp_const"], ":")]:
            i_fit = i_bv(ETA_GRID, exchange_current(x, T0, kp), T0, kp["alpha"])
            ax[0].plot(ETA_GRID * 1e3, i_fit / 1e4, color + style)
    ax[0].set_xlim(0, 300)
    ax[0].set_ylim(0, 2.0)
    ax[0].set_xlabel("anode overpotential [mV]")
    ax[0].set_ylabel("current density [A cm$^{-2}$]")
    ax[0].set_title(
        "solid: elementary · dashed: BV fitted on set A\ndotted: BV with one constant i$_0$", fontsize=9
    )
    ax[0].legend(fontsize=8)

    # middle: Marcus-Hush-Chidsey against Butler-Volmer
    eta = np.linspace(0, 1.2, 200)
    for T, style in [(298.15, "-"), (T0, "--")]:
        ax[1].semilogy(eta, i_bv(eta, 1.0, T), "k" + style, label="BV, %d K" % T)
        for lam, color in [(0.5, "C3"), (1.0, "C4")]:
            ax[1].semilogy(
                eta, i_mhc(eta, 1.0, lam, T), color + style, label="MHC λ=%.1f eV, %d K" % (lam, T)
            )
    ax[1].set_ylim(1e-1, 1e6)
    ax[1].set_xlabel("overpotential [V]")
    ax[1].set_ylabel("i / i$_0$")
    ax[1].set_title("Marcus–Hush–Chidsey levels off;\nButler–Volmer does not", fontsize=9)
    ax[1].legend(fontsize=7)

    # right: atomistic uncertainty in the anode overpotential
    b5 = nearest(X_GRID, 0.5)
    ax[2].plot(table[1, b5] / 1e4, ETA_GRID * 1e3, "k", lw=2, label="nominal")
    ax[2].plot(a["tab_p"][b5] / 1e4, ETA_GRID * 1e3, "C3", label="H(ads) +%.2f eV" % dE)
    ax[2].plot(a["tab_m"][b5] / 1e4, ETA_GRID * 1e3, "C0", label="H(ads) −%.2f eV" % dE)
    ax[2].set_xlim(0, 1.0)
    ax[2].set_ylim(0, 300)
    ax[2].set_xlabel("current density [A cm$^{-2}$]")
    ax[2].set_ylabel("anode overpotential [mV]")
    ax[2].set_title("Atomistic uncertainty moved into the\nanode overpotential (x$_{H2}$=0.5)", fontsize=9)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    results.save_figure(fig, STEP, "fig2_kinetics")

    E = {k: np.abs(np.array(v)).max() for k, v in r["errs"].items()}
    rows = [
        ["one constant i0", "set A (fitted)", "%.0f" % E["const_i0_setA"]],
        ["one constant i0", "set B (not seen)", "%.0f" % E["const_i0_setB"]],
        ["i0 with gas dependence, fitted on A", "set A (fitted)", "%.0f" % E["fitA_setA"]],
        ["i0 with gas dependence, fitted on A", "set B (not seen)", "%.0f" % E["fitA_setB"]],
        ["i0 with gas dependence, fitted on all", "set B", "%.0f" % E["fitall_setB"]],
    ]
    header = ["Butler–Volmer model", "tested on", "largest error in anode overpotential [mV]"]
    results.save_table(STEP, results.markdown_table(rows, header))

    print(
        "\nMHC closed formula vs integral, largest relative error: %.0f %%"
        % (100 * max(r["mhc_formula_max_rel_err"]))
    )
    print(
        "MHC minus BV at 1073 K [mV]:",
        {k: [round(v, 1) for v in vv] for k, vv in r["mhc_minus_bv_mV"].items()},
    )
    print(
        "Atomistic uncertainty -> anode overpotential [mV]:",
        [[round(v, 1) for v in row] for row in r["energetics_mV"]],
    )
    print("Nernst check (computed, expected) [V]:", [round(v, 4) for v in r["nernst_check"]])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mechanism", default=elementary.MECHANISM, help="Cantera mechanism file")
    args = parser.parse_args()
    plot(*compute(args.mechanism))


if __name__ == "__main__":
    main()

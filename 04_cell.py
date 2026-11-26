"""Step 4. Cell scale: how much do closure, microstructure and channel model change the voltage?

  transport closure   Fick law (cheap) against the dusty-gas model with its pressure gradient
  microstructure      Bruggeman tortuosity (cheap) against the pore-scale value of step 3
  channel             well-mixed channel (cheap) against a 20-segment along-channel model at
                      one cell voltage; this stands in for a 3-D CFD model, not run here
  kinetics            Butler-Volmer fits against the elementary tables of step 2

Optional data: data/polarisation.csv with columns i_A_cm2,V is drawn on the polarisation plot.
"""

import time

import numpy as np

from socmodels import inputs, results
from socmodels.cell import cell_voltage, channel_voltage
from socmodels.constants import GEOM_REPORT, T0
from socmodels.dynamics import DYN, LIMITS
from socmodels.elementary import elementary_eta_function
from socmodels.plotting import plt
from socmodels.transport import tpb_dgm

STEP = "cell"
I_TEST = np.array([2000.0, 5000.0, 8000.0])  # A/m2
UF_REF = 0.70  # fuel utilisation for the comparison


def compute():
    t0 = time.time()
    kinetics, tables = results.load("kinetics")
    kp, kp_A, kp_const = kinetics["kp_all"], kinetics["kp_A"], kinetics["kp_const"]
    elem = elementary_eta_function(tables["tab"][1])
    pore, brug = inputs.pore_geometry(), inputs.bruggeman_geometry()

    # polarisation curves, 97 % H2
    ii = np.linspace(100, 16000, 80)
    curves = {
        "reference: DGM, pore-scale tortuosity, elementary kinetics": cell_voltage(
            ii, 0.97, T0, pore, kp, "dgm", eta_anode=elem
        ),
        "Fick law instead of DGM": cell_voltage(ii, 0.97, T0, pore, kp, "fick", eta_anode=elem),
        "Bruggeman tortuosity": cell_voltage(ii, 0.97, T0, brug, kp, "dgm", eta_anode=elem),
        "Butler–Volmer with one constant i0": cell_voltage(ii, 0.97, T0, pore, kp_const, "dgm"),
        "report geometry (tortuosity 5, r = 0.5 micron)": cell_voltage(
            ii, 0.97, T0, GEOM_REPORT, kp, "dgm", eta_anode=elem
        ),
    }

    # Runge-Kutta step check of the dusty-gas model: 20 against 400 steps
    x20 = tpb_dgm(I_TEST, 0.6, T0, pore, n=20)[0]
    x400 = tpb_dgm(I_TEST, 0.6, T0, pore, n=400)[0]

    # cheap minus detailed [mV], channel gas at the outlet composition (well-mixed)
    xch = DYN["xin"] * (1 - UF_REF)
    reference = cell_voltage(I_TEST, xch, T0, pore, kp, "dgm", eta_anode=elem)[0]

    def diff(V):
        return 1e3 * (V - reference)

    dV = {
        "transport closure (Fick vs DGM)": diff(
            cell_voltage(I_TEST, xch, T0, pore, kp, "fick", eta_anode=elem)[0]
        ),
        "microstructure (Bruggeman vs pore scale)": diff(
            cell_voltage(I_TEST, xch, T0, brug, kp, "dgm", eta_anode=elem)[0]
        ),
        "kinetics (BV fitted on set A vs elementary)": diff(
            cell_voltage(I_TEST, xch, T0, pore, kp_A, "dgm")[0]
        ),
        "kinetics (BV, one constant i0 vs elementary)": diff(
            cell_voltage(I_TEST, xch, T0, pore, kp_const, "dgm")[0]
        ),
    }

    # well-mixed channel against the along-channel model
    V_channel, profiles = [], []
    for i in I_TEST:
        V, profile = channel_voltage(i, UF_REF, T0, pore, kp, "dgm")
        V_channel.append(V)
        profiles.append(profile)
    V_mixed = cell_voltage(I_TEST, xch, T0, pore, kp, "dgm")[0]
    dV["channel (well-mixed vs along-channel)"] = 1e3 * (V_mixed - np.array(V_channel))

    r = dict(
        dV_mV={k: v.tolist() for k, v in dV.items()},
        ITEST=I_TEST.tolist(),
        Uf=UF_REF,
        xch=xch,
        rk4_check=float(np.max(np.abs(x20 - x400))),
        V_ref=reference.tolist(),
        pol_names=list(curves),
        seconds=time.time() - t0,
    )
    arrays = dict(ii=ii, prof=np.array(profiles))
    for k, (V, x) in enumerate(curves.values()):
        arrays["V%d" % k] = V
        arrays["x%d" % k] = x
    results.save(STEP, r, arrays)
    return r, arrays


def plot(r, a):
    styles = ["k-", "C0--", "C1--", "C3:", "C7-."]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for k, name in enumerate(r["pol_names"]):
        ok = a["x%d" % k] > 0.005
        lw = 2 if k == 0 else 1.3
        ax[0].plot(a["ii"][ok] / 1e4, a["V%d" % k][ok], styles[k], label=name, lw=lw)
        ax[1].plot(a["ii"][ok] / 1e4, a["x%d" % k][ok], styles[k], lw=lw)

    data_file = results.DATA / "polarisation.csv"
    if data_file.exists():
        data = np.loadtxt(data_file, delimiter=",", skiprows=1)
        ax[0].plot(data[:, 0], data[:, 1], "ks", label="data/polarisation.csv")

    ax[0].set_ylim(0.3, 1.15)
    ax[0].set_xlabel("current density [A cm$^{-2}$]")
    ax[0].set_ylabel("cell voltage [V]")
    ax[0].set_title("polarisation, 97 % H$_2$, 1073 K", fontsize=9)
    ax[0].legend(fontsize=7)

    ax[1].axhline(LIMITS["xtpb_min"], color="r", ls=":")
    ax[1].set_xlabel("current density [A cm$^{-2}$]")
    ax[1].set_ylabel("H$_2$ fraction at the TPB [-]")
    ax[1].set_title("hydrogen left at the reaction zone", fontsize=9)

    n_seg = a["prof"].shape[1]
    position = (np.arange(n_seg) + 0.5) / n_seg
    for k, i in enumerate(r["ITEST"]):
        ax[2].plot(position, a["prof"][k] / 1e4, label="mean %.1f A cm$^{-2}$" % (i / 1e4))
    ax[2].set_xlabel("position along the channel [-]")
    ax[2].set_ylabel("local current density [A cm$^{-2}$]")
    ax[2].set_title("along-channel model, U$_f$ = %.2f" % r["Uf"], fontsize=9)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    results.save_figure(fig, STEP, "fig4_cell")

    rows = [[k] + ["%+.1f" % v for v in values] for k, values in r["dV_mV"].items()]
    header = ["cheap model minus detailed model, cell voltage [mV]", "0.2 A/cm2", "0.5 A/cm2", "0.8 A/cm2"]
    results.save_table(STEP, results.markdown_table(rows, header))
    print("\nDusty-gas RK4 check (20 vs 400 steps), largest change in x_TPB: %.1e" % r["rk4_check"])


if __name__ == "__main__":
    plot(*compute())

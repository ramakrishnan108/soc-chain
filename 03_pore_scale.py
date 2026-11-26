"""Step 3. Pore scale: tortuosity of a 3-D electrode structure.

What tortuosity does a 3-D structure really have, and how far is the Bruggeman rule from it?

  structure      synthetic (smoothed random field cut at the target porosity, only the
                 connected pore space kept), 64^3 voxels of 50 nm; or data/structure.npy
  detailed       steady diffusion on the pore voxels by finite volumes
  cross-check    D3Q7 lattice-Boltzmann on a smaller structure
  verification   an open box must give D_eff/D0 = 1 in both solvers
  cheap          Bruggeman rule, tortuosity factor = porosity^(-0.5)

Carried forward: porosity, tortuosity factor and mean pore radius of the base structure.
"""

import time

import numpy as np

from socmodels import porescale, results
from socmodels.plotting import plt

STEP = "pore_scale"
SEED = 7


def compute():
    t0 = time.time()

    # verification on an open box
    box = np.ones((16, 16, 16), bool)
    open_fv = porescale.fv_diffusivity(box)[0]
    open_lbm = porescale.lbm_diffusivity(box)[0]

    # the two solvers on the same small structure
    small = porescale.make_structure(32, 0.40, sigma=2.0, seed=SEED)
    small_fv = porescale.fv_diffusivity(small)[0]
    small_lbm, lbm_steps = porescale.lbm_diffusivity(small)

    # base structure: the user's own volume if there is one
    user_file = results.DATA / "structure.npy"
    if user_file.exists():
        base = porescale.percolating(np.load(user_file).astype(bool))
        source = "user file data/structure.npy"
    else:
        base = porescale.make_structure(64, 0.30, sigma=3.0, seed=SEED)
        source = "synthetic, 64^3 voxels of 50 nm"
    eps = float(base.mean())
    d_eff, imbalance = porescale.fv_diffusivity(base)
    tau = eps / d_eff
    r_pore = porescale.mean_pore_radius(base)

    # porosity sweep against the Bruggeman rule: 5 porosities x 3 seeds
    sweep = []
    for target in (0.25, 0.30, 0.35, 0.40, 0.50):
        for seed in (1, 2, 3):
            s = porescale.make_structure(64, target, sigma=3.0, seed=seed)
            e = float(s.mean())
            if e > 0.02:
                sweep.append([e, e / porescale.fv_diffusivity(s)[0]])

    r = dict(
        verify_open_box=[open_fv, open_lbm],
        crosscheck_Deff=[small_fv, small_lbm],
        lbm_iterations=lbm_steps,
        eps=eps,
        tau=tau,
        r_pore=r_pore,
        tau_bruggeman=eps**-0.5,
        flux_balance=imbalance,
        source=source,
        sweep=sweep,
        seconds=time.time() - t0,
    )
    results.save(STEP, r, dict(base=base))
    return r, dict(base=base)


def plot(r, a):
    base = a["base"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))

    ax[0].imshow(base[:, base.shape[1] // 2, :].T, cmap="gray_r", origin="lower")
    ax[0].grid(False)
    ax[0].set_title("slice of the structure (white = solid)\n%s" % r["source"], fontsize=9)
    ax[0].set_xlabel("x [voxel]")
    ax[0].set_ylabel("z [voxel]")

    sweep = np.array(r["sweep"])
    eps = np.linspace(0.15, 0.55, 50)
    ax[1].plot(sweep[:, 0], sweep[:, 1], "o", label="pore-scale solver (%d structures)" % len(sweep))
    ax[1].plot(eps, eps**-0.5, "k--", label="Bruggeman rule")
    ax[1].plot(r["eps"], r["tau"], "r*", ms=14, label="base structure")
    ax[1].set_ylim(0, 12)
    ax[1].set_xlabel("connected porosity [-]")
    ax[1].set_ylabel("tortuosity factor [-]")
    ax[1].set_title("Bruggeman underestimates tortuosity\nat low porosity", fontsize=9)
    ax[1].legend(fontsize=8)

    labels = ["open box\nFV", "open box\nLBM", "structure\nFV", "structure\nLBM"]
    ax[2].bar(labels, r["verify_open_box"] + r["crosscheck_Deff"], color=["C0", "C1", "C0", "C1"])
    ax[2].set_ylabel("D$_{eff}$/D$_0$ [-]")
    ax[2].set_title("verification and cross-check", fontsize=9)
    fig.tight_layout()
    results.save_figure(fig, STEP, "fig3_pore")

    fv, lbm = r["crosscheck_Deff"]
    rows = [
        ["open box, finite volume", "%.4f" % r["verify_open_box"][0], "1 (exact)"],
        ["open box, lattice-Boltzmann", "%.4f" % r["verify_open_box"][1], "1 (exact)"],
        ["32^3 structure, finite volume", "%.4f" % fv, "cross-check"],
        ["32^3 structure, lattice-Boltzmann", "%.4f" % lbm, "difference %.1f %%" % (100 * abs(lbm / fv - 1))],
    ]
    results.save_table(STEP, results.markdown_table(rows, ["case", "D_eff/D0", "expected"]))
    print(
        "\nBase structure: porosity %.3f, tortuosity factor %.2f (Bruggeman %.2f), mean pore radius %.2f µm"
        % (r["eps"], r["tau"], r["tau_bruggeman"], r["r_pore"] * 1e6)
    )


if __name__ == "__main__":
    plot(*compute())

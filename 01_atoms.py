"""Step 1. Atomistic energetics: adsorption on Ni(111).

How well does a cheap atomistic model give adsorption energies, and how large is the
uncertainty that must be carried into the kinetics?

  cheap      ASE's EMT potential
  detailed   the pretrained machine-learned potential MACE-MP-0
  reference  optional file data/adsorption_reference.csv (species,E_ads_eV,source)

Carried forward: an uncertainty dE_H on the adsorption energy of hydrogen. Without a
reference file, 0.20 eV is used, the typical deviation of computed adsorption energies
from experiment (Schmidt et al., arXiv:1801.10560).
"""

import argparse
import time

import numpy as np

from socmodels import atoms, results
from socmodels.plotting import plt

STEP = "atoms"
SPECIES = ["H", "O", "CO"]


def read_reference():
    path = results.DATA / "adsorption_reference.csv"
    values, sources = {}, {}
    if path.exists():
        for line in path.read_text().strip().splitlines()[1:]:
            cols = line.split(",")
            if len(cols) >= 2:
                values[cols[0].strip()] = float(cols[1])
                sources[cols[0].strip()] = ",".join(cols[2:]).strip()
    return values, sources


def compute(use_mace, mace_model):
    t0 = time.time()
    energies, notes = atoms.run_all_calculators(use_mace, mace_model)
    reference, ref_sources = read_reference()

    best = "MACE-MP-0" if "MACE-MP-0" in energies else "EMT"
    if "H" in reference and "MACE-MP-0" in energies:
        dE = abs(energies["MACE-MP-0"]["H"] - reference["H"])
        source = "ML potential minus reference value"
    else:
        dE = 0.20
        source = "assumed: typical error of computed adsorption energies (arXiv:1801.10560)"

    r = dict(
        E_ads=energies,
        reference=reference,
        reference_source=ref_sources,
        best_model=best,
        dE_H_eV=dE,
        dE_H_source=source,
        notes=notes,
        seconds=time.time() - t0,
    )
    results.save(STEP, r)
    return r


def plot(r):
    models = list(r["E_ads"])
    n_bars = len(models) + (1 if r["reference"] else 0)
    width = 0.8 / n_bars
    x = np.arange(len(SPECIES))

    fig, ax = plt.subplots(figsize=(6, 3.2))
    for k, model in enumerate(models):
        ax.bar(x + k * width, [r["E_ads"][model][s] for s in SPECIES], width, label=model)
    if r["reference"]:
        ref = [r["reference"].get(s, np.nan) for s in SPECIES]
        ax.bar(x + len(models) * width, ref, width, label="reference", color="k")
    ax.set_xticks(x + 0.4 - width / 2)
    ax.set_xticklabels(["H (vs ½H₂)", "O (vs ½O₂)", "CO"])
    ax.set_ylabel("adsorption energy on Ni(111) [eV]")
    ax.set_title("Atomistic energetics")
    ax.legend()
    results.save_figure(fig, STEP, "fig1_adsorption")

    rows = []
    for s in SPECIES:
        row = [s] + ["%.2f" % r["E_ads"][m][s] for m in models]
        row.append("%.2f" % r["reference"][s] if s in r["reference"] else "not given")
        rows.append(row)
    header = ["species"] + [m + " [eV]" for m in models] + ["reference [eV]"]
    results.save_table(STEP, results.markdown_table(rows, header))

    print("\nUncertainty carried forward: dE_H = %.2f eV (%s)" % (r["dE_H_eV"], r["dE_H_source"]))
    for note in r["notes"]:
        print("NOTE:", note)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--no-mace", action="store_true", help="run EMT only")
    parser.add_argument("--mace-model", default="medium", help="small or medium (default)")
    args = parser.parse_args()
    plot(compute(not args.no_mace, args.mace_model))


if __name__ == "__main__":
    main()

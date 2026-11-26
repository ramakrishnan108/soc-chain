"""Adsorption energies on Ni(111) with EMT and a machine-learned potential (MACE-MP-0).

Needs ASE; the machine-learned potential needs mace-torch (and PyTorch).
"""

import time

MACE_NOTE = (
    "MACE-MP-0 values for O and CO on Ni are not reliable (O comes out unbound). Likely cause: "
    "its training data (Materials Project) use GGA+U for nickel-oxygen compounds, so Ni-O "
    "energies do not match metallic Ni. The H value is not affected. For O and CO use a "
    "potential trained on surface data (for example the OC20 family)."
)


def calculators(use_mace=True, mace_model="medium"):
    """Available calculators by name, and notes on what could not be loaded."""
    from ase.calculators.emt import EMT

    calcs = {"EMT": EMT()}
    notes = []
    if use_mace:
        try:
            from mace.calculators import mace_mp

            calcs["MACE-MP-0"] = mace_mp(model=mace_model, device="cpu", default_dtype="float64")
            notes.append(MACE_NOTE)
        except Exception as err:  # the potential is optional
            notes.append("MACE-MP-0 could not be loaded (%s). Only EMT was run." % str(err)[:120])
    return calcs, notes


def _relax(atoms, calc, steps=150):
    from ase.optimize import BFGS

    atoms.calc = calc
    BFGS(atoms, logfile=None).run(fmax=0.05, steps=steps)
    return atoms.get_potential_energy()


def _slab():
    from ase.build import fcc111
    from ase.constraints import FixAtoms

    slab = fcc111("Ni", size=(3, 3, 4), a=3.52, vacuum=10.0)
    slab.set_constraint(FixAtoms(mask=[atom.tag > 2 for atom in slab]))  # fix the two lower layers
    return slab


def _gas(name, calc):
    from ase.build import molecule

    m = molecule(name)
    m.center(vacuum=6.0)
    return _relax(m, calc)


def adsorption_energies(calc):
    """Adsorption energies [eV] of H (vs 1/2 H2), O (vs 1/2 O2) and CO on Ni(111), fcc site."""
    from ase.build import add_adsorbate, molecule

    E_slab = _relax(_slab(), calc)
    E_h2, E_o2, E_co = _gas("H2", calc), _gas("O2", calc), _gas("CO", calc)

    result = {}
    s = _slab()
    add_adsorbate(s, "H", 1.0, "fcc")
    result["H"] = _relax(s, calc) - E_slab - 0.5 * E_h2

    s = _slab()
    add_adsorbate(s, "O", 1.2, "fcc")
    result["O"] = _relax(s, calc) - E_slab - 0.5 * E_o2

    s = _slab()
    add_adsorbate(s, molecule("CO"), 1.4, "fcc", mol_index=1)
    result["CO"] = _relax(s, calc) - E_slab - E_co
    return result


def run_all_calculators(use_mace=True, mace_model="medium"):
    """Adsorption energies for every available calculator, with timing printed."""
    calcs, notes = calculators(use_mace, mace_model)
    out = {}
    for name, calc in calcs.items():
        t0 = time.time()
        out[name] = adsorption_energies(calc)
        rounded = {k: round(v, 3) for k, v in out[name].items()}
        print("%-10s done in %.0f s: %s" % (name, time.time() - t0, rounded))
    return out, notes

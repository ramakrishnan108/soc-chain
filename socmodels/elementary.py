"""Elementary-step kinetics of a Ni-YSZ anode, solved with Cantera.

The mechanism file is Cantera's sofc.yaml example. It has the right structure (gas,
metal surface, oxide surface and triple-phase boundary) but example rate constants.
Pass another file with the same phase names to use a published mechanism.
"""

import numpy as np

from .constants import F, P0, T0, TPB_LENGTH

MECHANISM = "sofc.yaml"

# Grids used for the current-overpotential tables
X_GRID = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.97])
ETA_GRID = np.linspace(0.0, 0.5, 51)
T_GRID = np.array([T0 - 50, T0, T0 + 50])


def anode_curve(x_h2, T, dH_kJ=0.0, mechanism=MECHANISM):
    """Anode current density [A/m2] on ETA_GRID and the equilibrium potential [V].

    dH_kJ shifts the enthalpy of adsorbed hydrogen, H(m), by that many kJ/mol. This is how
    the uncertainty of the atomistic step is carried into the kinetics.
    """
    import cantera as ct

    gas = ct.Solution(mechanism, "gas")
    metal = ct.Solution(mechanism, "metal")
    oxide_bulk = ct.Solution(mechanism, "oxide_bulk")
    metal_surf = ct.Interface(mechanism, "metal_surface", [gas])
    oxide_surf = ct.Interface(mechanism, "oxide_surface", [gas, oxide_bulk])
    tpb = ct.Interface(mechanism, "tpb", [metal, metal_surf, oxide_surf])

    if dH_kJ != 0.0:
        k = metal_surf.species_index("H(m)")
        species = metal_surf.species(k)
        coeffs = species.thermo.coeffs.copy()
        coeffs[1] += dH_kJ * 1e6  # J/kmol
        species.thermo = ct.ConstantCp(
            species.thermo.min_temp,
            species.thermo.max_temp,
            species.thermo.reference_pressure,
            coeffs,
        )
        metal_surf.modify_species(k, species)

    for phase in (metal, oxide_bulk, metal_surf, oxide_surf, tpb):
        phase.TP = T, P0
    gas.TPX = T, P0, {"H2": x_h2, "H2O": 1 - x_h2}

    def current(E):
        metal.electric_potential = E
        metal_surf.advance_coverages(50.0)
        oxide_surf.advance_coverages(50.0)
        # electrons produced in the metal phase -> A per m2 of electrode
        return F * 1e3 * tpb.get_net_production_rates(metal)[0] * TPB_LENGTH

    # equilibrium potential by bisection on the sign of the current
    lo, hi = -2.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if current(mid) > 0:
            hi = mid
        else:
            lo = mid
    E_eq = 0.5 * (lo + hi)
    return np.array([current(E_eq + eta) for eta in ETA_GRID]), E_eq


def elementary_eta_function(table_at_T0):
    """Anode overpotential from an elementary table at T0, interpolated in gas composition.

    table_at_T0 has shape (len(X_GRID), len(ETA_GRID)). Returns f(i, x, T) -> eta [V].
    """

    def eta(i, x, T):
        i = np.atleast_1d(np.asarray(i, float))
        x = np.atleast_1d(np.asarray(x, float)) + 0 * i
        out = np.zeros_like(i)
        for k in range(len(i)):
            row = np.array([np.interp(x[k], X_GRID, table_at_T0[:, j]) for j in range(len(ETA_GRID))])
            out[k] = np.interp(i[k], row, ETA_GRID)
        return out if out.size > 1 else out[0]

    return eta

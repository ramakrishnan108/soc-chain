"""Values passed between steps.

Inside soc-chain every value is read from the step that produced it. In the thrust
repositories the upstream step is not part of the repository, so the value of the
12 November 2026 run is used instead (kinetics from beyond-butler-volmer, geometry from
porous-electrode-transport).
"""

from . import results
from .constants import GEOM_REPORT

KINETICS_T2 = dict(k0=5538.9, a=-0.5702, b=0.5024, alpha=0.9848, Ea=115592.0)
GEOMETRY_T1 = dict(L=1.0e-3, eps=0.2916, tau=4.244, r=0.2873e-6)


def kinetic_parameters(which="kp_all"):
    """Butler-Volmer parameters fitted to the elementary mechanism."""
    if results.exists("kinetics"):
        return results.load("kinetics")[0][which]
    if which != "kp_all":
        raise RuntimeError("Run the kinetics step first.")
    return dict(KINETICS_T2)


def pore_geometry():
    """Anode geometry with the tortuosity and pore radius of the pore-scale structure."""
    if results.exists("pore_scale"):
        r = results.load("pore_scale")[0]
        return dict(L=GEOM_REPORT["L"], eps=r["eps"], tau=r["tau"], r=r["r_pore"])
    return dict(GEOMETRY_T1)


def bruggeman_geometry():
    """Same anode, with the Bruggeman tortuosity in place of the pore-scale value."""
    r = results.load("pore_scale")[0]
    return dict(L=GEOM_REPORT["L"], eps=r["eps"], tau=r["tau_bruggeman"], r=r["r_pore"])

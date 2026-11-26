"""The full cell model and the trained surrogate, as used by the estimator and controller."""

from . import inputs, results
from .cell import cell_voltage
from .surrogate import Surrogate


def full_model():
    """Full model (i, xch, T, theta) -> (V, x_tpb): dusty-gas anode, pore-scale geometry,
    fitted Butler-Volmer kinetics."""
    g, kp = inputs.pore_geometry(), inputs.kinetic_parameters()

    def model(i, x, T, theta=1.0):
        return cell_voltage(i, x, T, g, kp, "dgm", theta=theta)

    return model


def trained_surrogate():
    """The surrogate saved by the soft-sensor step."""
    arrays = results.load("soft_sensor")[1]
    return Surrogate.from_arrays({k[4:]: v for k, v in arrays.items() if k.startswith("sur_")})

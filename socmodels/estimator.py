"""Extended Kalman filter: the soft sensor.

State z = [channel H2 fraction, temperature, degradation factor theta].
Inputs u = [current density, fuel flow]. Measurements y = [cell voltage, temperature].
"""

import numpy as np

from .dynamics import dyn_step

Q = np.diag([1e-6, 0.05, 4e-4])  # process noise
R_MEAS = np.diag([0.002**2, 1.0**2])  # measurement noise
P0 = np.diag([0.05**2, 15.0**2, 0.2**2])  # initial covariance
SIGMA_V, SIGMA_T = 0.002, 1.0  # measurement noise used in the tests: 2 mV and 1 K


def _jacobian(fun, z, steps=(1e-4, 1e-2, 1e-3)):
    f0 = fun(z)
    J = np.zeros((len(f0), 3))
    for k, d in enumerate(steps):
        zp = z.copy()
        zp[k] += d
        J[:, k] = (fun(zp) - f0) / d
    return f0, J


def ekf_step(z, P, u, y, model, Q=Q, R=R_MEAS):
    """One predict and update step. model(i, xch, T, theta) -> (V, x_tpb)."""

    def predict(z):
        x_new, T_new = dyn_step(z[0], z[1], u[0], u[1], lambda i, x, T: model(i, x, T, z[2]))
        return np.array([float(x_new), float(T_new), z[2]])

    def measure(z):
        return np.array([float(model(u[0], z[0], z[1], z[2])[0]), z[1]])

    z_pred, Fj = _jacobian(predict, z)
    P_pred = Fj @ P @ Fj.T + Q
    y_pred, Hj = _jacobian(measure, z_pred)
    S = Hj @ P_pred @ Hj.T + R
    K = P_pred @ Hj.T @ np.linalg.inv(S)

    z_new = z_pred + K @ (y - y_pred)
    z_new[0] = np.clip(z_new[0], 1e-3, 0.999)
    z_new[2] = np.clip(z_new[2], 0.5, 3.0)
    P_new = (np.eye(3) - K @ Hj) @ P_pred
    return z_new, 0.5 * (P_new + P_new.T)

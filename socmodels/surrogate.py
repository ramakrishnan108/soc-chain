"""Neural-network surrogate (i, xch, T, theta) -> (V, x_tpb), evaluated with plain numpy."""

import numpy as np


class Surrogate:
    """A small tanh network trained with scikit-learn, stored as plain arrays."""

    def __init__(self, weights, biases, x_mean, x_std, y_mean, y_std):
        self.W = weights
        self.b = biases
        self.x_mean, self.x_std = x_mean, x_std
        self.y_mean, self.y_std = y_mean, y_std

    def __call__(self, i, xch, T, theta=1.0):
        i, xch, T, theta = np.broadcast_arrays(np.asarray(i, float), xch, T, theta)
        h = (np.stack([i, xch, T, theta], -1) - self.x_mean) / self.x_std
        for k in range(len(self.W) - 1):
            h = np.tanh(h @ self.W[k] + self.b[k])
        y = (h @ self.W[-1] + self.b[-1]) * self.y_std + self.y_mean
        return y[..., 0], y[..., 1]

    def to_arrays(self):
        a = dict(xm=self.x_mean, xs=self.x_std, ym=self.y_mean, ys=self.y_std, nl=np.array(len(self.W)))
        for k in range(len(self.W)):
            a["W%d" % k] = self.W[k]
            a["b%d" % k] = self.b[k]
        return a

    @staticmethod
    def from_arrays(a):
        n = int(a["nl"])
        return Surrogate(
            [a["W%d" % k] for k in range(n)],
            [a["b%d" % k] for k in range(n)],
            a["xm"],
            a["xs"],
            a["ym"],
            a["ys"],
        )


def train_surrogate(full_model, rng, n_train=30000, n_test=5000, seed=7):
    """Train the surrogate on random points of the full model.

    Returns the surrogate, its accuracy on unseen points, and the test data.
    """
    from sklearn.neural_network import MLPRegressor

    def sample(n):
        X = np.column_stack(
            [
                rng.uniform(300, 12000, n),  # current density [A/m2]
                rng.uniform(0.03, 0.97, n),  # channel H2 fraction
                rng.uniform(950, 1150, n),  # temperature [K]
                rng.uniform(0.7, 2.2, n),  # degradation factor
            ]
        )
        V, x = full_model(X[:, 0], X[:, 1], X[:, 2], X[:, 3])
        return X, np.column_stack([V, np.clip(x, -0.5, 1.0)])

    X_train, Y_train = sample(n_train)
    X_test, Y_test = sample(n_test)
    xm, xs = X_train.mean(0), X_train.std(0)
    ym, ys = Y_train.mean(0), Y_train.std(0)

    net = MLPRegressor(
        hidden_layer_sizes=(64, 64),
        activation="tanh",
        max_iter=600,
        tol=1e-7,
        random_state=seed,
        early_stopping=True,
        n_iter_no_change=25,
    )
    net.fit((X_train - xm) / xs, (Y_train - ym) / ys)
    sur = Surrogate(list(net.coefs_), list(net.intercepts_), xm, xs, ym, ys)

    # accuracy where hydrogen is left at the reaction zone
    V_pred, x_pred = sur(X_test[:, 0], X_test[:, 1], X_test[:, 2], X_test[:, 3])
    ok = Y_test[:, 1] > 0.05
    V_true, x_true = Y_test[ok, 0], Y_test[ok, 1]
    accuracy = dict(
        rmse_V_mV=float(1e3 * np.sqrt(np.mean((V_pred[ok] - V_true) ** 2))),
        rmse_x=float(np.sqrt(np.mean((x_pred[ok] - x_true) ** 2))),
        r2_V=float(1 - np.sum((V_pred[ok] - V_true) ** 2) / np.sum((V_true - V_true.mean()) ** 2)),
        r2_x=float(1 - np.sum((x_pred[ok] - x_true) ** 2) / np.sum((x_true - x_true.mean()) ** 2)),
        n_train=n_train,
        n_test=int(ok.sum()),
    )
    return sur, accuracy, (V_true, V_pred[ok])

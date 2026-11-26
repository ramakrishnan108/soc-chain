"""Pore-scale diffusion on a 3-D voxel structure.

Two solvers give the effective diffusivity D_eff/D0 along z of a pore space (True = pore):
a finite-volume solver (sparse conjugate gradients) and a D3Q7 lattice-Boltzmann solver.
Both are checked on an open box, where the exact answer is 1.
"""

import numpy as np
import scipy.sparse as sparse
from scipy import ndimage
from scipy.sparse.linalg import cg

VOXEL = 50e-9  # voxel size [m]


def percolating(pore):
    """Keep only the pore clusters that connect the inlet face (z = 0) to the outlet face."""
    labels, _ = ndimage.label(pore)
    keep = np.intersect1d(np.unique(labels[:, :, 0]), np.unique(labels[:, :, -1]))
    keep = keep[keep > 0]
    return np.isin(labels, keep)


def make_structure(n, porosity, sigma=3.0, seed=0):
    """Synthetic structure: a smoothed random field cut at the target porosity."""
    rng = np.random.default_rng(seed)
    field = ndimage.gaussian_filter(rng.standard_normal((n, n, n)), sigma, mode="wrap")
    return percolating(field < np.quantile(field, porosity))


def _cg(A, b, M):
    # scipy renamed tol to rtol in 1.12
    if "rtol" in cg.__code__.co_varnames:
        return cg(A, b, M=M, maxiter=20000, rtol=1e-9)
    return cg(A, b, M=M, maxiter=20000, tol=1e-9)


def fv_diffusivity(pore):
    """Steady diffusion along z with c = 1 on the inlet face and c = 0 on the outlet face.

    Returns D_eff/D0 and the relative imbalance between inlet and outlet flux.
    """
    nz = pore.shape[2]
    index = -np.ones(pore.shape, dtype=np.int64)
    n = int(pore.sum())
    index[pore] = np.arange(n)

    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    for axis in range(3):
        a = np.moveaxis(index, axis, 0)[:-1].ravel()
        b = np.moveaxis(index, axis, 0)[1:].ravel()
        both = (a >= 0) & (b >= 0)
        a, b = a[both], b[both]
        rows += [a, b]
        cols += [b, a]
        vals += [-np.ones(len(a)), -np.ones(len(a))]
        np.add.at(diag, a, 1.0)
        np.add.at(diag, b, 1.0)

    # boundary faces sit half a cell away, hence the factor 2
    rhs = np.zeros(n)
    k_in = index[:, :, 0][pore[:, :, 0]]
    k_out = index[:, :, -1][pore[:, :, -1]]
    np.add.at(diag, k_in, 2.0)
    np.add.at(diag, k_out, 2.0)
    np.add.at(rhs, k_in, 2.0)

    A = sparse.coo_matrix(
        (
            np.concatenate(vals + [diag]),
            (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)])),
        ),
        shape=(n, n),
    ).tocsr()
    c, _ = _cg(A, rhs, sparse.diags(1.0 / diag))

    flux_in = float(np.sum(2.0 * (1.0 - c[k_in])))
    flux_out = float(np.sum(2.0 * c[k_out]))
    d_eff = flux_in * nz / (pore.shape[0] * pore.shape[1])
    imbalance = abs(flux_in - flux_out) / max(flux_in, 1e-30)
    return d_eff, imbalance


def lbm_diffusivity(pore, tau=1.0, max_steps=60000, tol=2e-6):
    """D3Q7 lattice-Boltzmann diffusion with bounce-back on the solid.

    Concentrations are fixed on the two z faces. Returns D_eff/D0 and the number of steps.
    """
    w = np.array([0.25] + [0.125] * 6)
    e = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    opposite = [0, 2, 1, 4, 3, 6, 5]
    D0 = 0.25 * (tau - 0.5)
    nz = pore.shape[2]

    z = (np.arange(nz) + 0.5) / nz
    c = np.broadcast_to(1.0 - z, pore.shape) * pore
    f = w[:, None, None, None] * c[None]

    # for each direction: does the population come from a pore cell inside the box,
    # and is the cell next to a fixed-concentration face?
    from_pore, face = [], []
    for k in range(7):
        ok = np.roll(pore, e[k], axis=(0, 1, 2)).copy()
        c_face = np.zeros(pore.shape)
        on_face = np.zeros(pore.shape, bool)
        for axis in range(3):
            if e[k][axis] == 1:
                s = [slice(None)] * 3
                s[axis] = 0
                ok[tuple(s)] = False
                if axis == 2:
                    on_face[tuple(s)] = True
                    c_face[tuple(s)] = 1.0
            if e[k][axis] == -1:
                s = [slice(None)] * 3
                s[axis] = -1
                ok[tuple(s)] = False
                if axis == 2:
                    on_face[tuple(s)] = True
                    c_face[tuple(s)] = 0.0
        from_pore.append(ok & pore)
        face.append((on_face & pore, c_face))

    flux_old = 0.0
    for step in range(1, max_steps + 1):
        c = f.sum(0)
        f_post = f - (f - w[:, None, None, None] * c[None]) / tau  # BGK collision
        f_new = np.empty_like(f)
        f_new[0] = f_post[0]
        for k in range(1, 7):
            streamed = np.roll(f_post[k], e[k], axis=(0, 1, 2))
            f_new[k] = np.where(from_pore[k], streamed, f_post[opposite[k]])  # bounce-back
            on_face, c_face = face[k]
            f_new[k] = np.where(on_face, -f_post[opposite[k]] + 2 * w[k] * c_face, f_new[k])
        f_new *= pore[None]
        f = f_new
        if step % 250 == 0:
            flux = float(np.sum((f_new[5] - f_post[6])[:, :, 0][pore[:, :, 0]]))
            flux_out = float(np.sum((f_post[5] - f_new[6])[:, :, -1][pore[:, :, -1]]))
            if abs(flux - flux_old) < tol * abs(flux) and abs(flux - flux_out) < 1e-3 * abs(flux):
                break
            flux_old = flux
    return flux * nz / (pore.shape[0] * pore.shape[1]) / D0, step


def mean_pore_radius(pore):
    """Mean pore radius [m]: 3 x mean distance to the wall (exact for a cylinder)."""
    distance = ndimage.distance_transform_edt(pore)
    return 3.0 * float(distance[pore].mean()) * VOXEL

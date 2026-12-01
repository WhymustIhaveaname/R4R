"""Quadratic tetrahedra (P2) for the clamped Jello cube, on grids graded toward the base's edges.

Uniform cells converge slowly here: where the clamped base meets the free sides the stress is
singular, and the frequencies converge as h^1.3 on uniform P2 cells.  Cells crowded toward those
edges (x and y at both ends, z at the base, as cos) bring it to h^2.  Each cell is cut into six
tets about one diagonal, as jello_model.box_mesh; the masses are consistent, integrated exactly
(Stroud's conical product rule).  Checked on the free box against ritz.FreeBox (0.07 % at 8 cells).
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from calibration import jello_model as jm

SIDES = jm.SIDES
EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def graded_axes(n):
    """n cells a side: x and y crowded at both ends, z at the base, as cos."""
    k = np.arange(n + 1)
    return [SIDES[0] * (1 - np.cos(np.pi * k / n)) / 2, SIDES[1] * (1 - np.cos(np.pi * k / n)) / 2,
            SIDES[2] * (1 - np.cos(np.pi * k / (2 * n)))]


def grid_tets(axes):
    """box_mesh on the grid of the given axes: six tets a cell about one diagonal."""
    X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    n = [len(a) - 1 for a in axes]
    idx = np.arange(len(X)).reshape(n[0] + 1, n[1] + 1, n[2] + 1)
    cc = [idx[:-1, :-1, :-1], idx[1:, :-1, :-1], idx[1:, 1:, :-1], idx[:-1, 1:, :-1],
          idx[:-1, :-1, 1:], idx[1:, :-1, 1:], idx[1:, 1:, 1:], idx[:-1, 1:, 1:]]
    cc = [q.ravel() for q in cc]
    paths = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
    return X, np.concatenate([np.stack([cc[q] for q in p], 1) for p in paths])


def mesh(axes):
    """(nodes, 10-node tets): the grid's vertices, then the midpoints of its edges."""
    X, tets = grid_tets(axes)
    e = np.sort(np.stack([tets[:, [a, b]] for a, b in EDGES], 1), axis=2).reshape(-1, 2)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    return np.vstack([X, X[uniq].mean(1)]), np.hstack([tets, len(X) + inv.reshape(-1, 6)])


def shape(L):
    """The 10 shape functions at barycentric L (..., 4)."""
    out = [L[..., a] * (2 * L[..., a] - 1) for a in range(4)]
    out += [4 * L[..., a] * L[..., b] for a, b in EDGES]
    return np.stack(out, -1)


def tet_rule(n=4):
    """Stroud's conical product rule on the reference tet: barycentric points (q, 4), weights
    summing to 1 (of the volume); exact well past the degree 4 the P2 mass matrix needs."""
    g, w = np.polynomial.legendre.leggauss(n)
    g, w = (g + 1) / 2, w / 2
    U, V, W = np.meshgrid(g, g, g, indexing="ij")
    WU, WV, WW = np.meshgrid(w, w, w, indexing="ij")
    x, y, z = U, (1 - U) * V, (1 - U) * (1 - V) * W
    wt = WU * WV * WW * (1 - U) ** 2 * (1 - V) * 6
    L = np.stack([1 - x - y - z, x, y, z], -1).reshape(-1, 4)
    return L, wt.ravel()


def assemble(X, t10, E, nu, rho):
    """Stiffness and the consistent mass (3 dofs a node, sparse)."""
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(3), np.arange(3)] += 2 * mu
    C[np.arange(3, 6), np.arange(3, 6)] = mu
    A = np.concatenate([np.ones((len(t10), 4, 1)), X[t10[:, :4]]], 2)
    g = np.linalg.inv(A)[:, 1:, :]                     # (ne, 3, 4): grad L_a
    vol = np.abs(np.linalg.det(A)) / 6
    Lq, wq = tet_rule()
    Ke = np.zeros((len(t10), 30, 30))
    Me = np.zeros((len(t10), 10, 10))
    for L, w in zip(Lq, wq):
        G = [(4 * L[a] - 1) * g[:, :, a] for a in range(4)]
        G += [4 * (L[a] * g[:, :, b] + L[b] * g[:, :, a]) for a, b in EDGES]
        G = np.stack(G, 2)                             # (ne, 3, 10)
        B = np.zeros((len(t10), 6, 30))
        for k in range(10):
            gx, gy, gz = G[:, 0, k], G[:, 1, k], G[:, 2, k]
            B[:, 0, 3 * k], B[:, 1, 3 * k + 1], B[:, 2, 3 * k + 2] = gx, gy, gz
            B[:, 3, 3 * k + 1], B[:, 3, 3 * k + 2] = gz, gy
            B[:, 4, 3 * k], B[:, 4, 3 * k + 2] = gz, gx
            B[:, 5, 3 * k], B[:, 5, 3 * k + 1] = gy, gx
        Ke += w * np.einsum("eki,kl,elj,e->eij", B, C, B, vol)
        N = shape(L)
        Me += w * np.einsum("i,j,e->eij", N, N, rho * vol)
    dofs = (3 * t10[:, :, None] + np.arange(3)).reshape(len(t10), 30)
    rows, cols = np.repeat(dofs, 30, 1).ravel(), np.tile(dofs, (1, 30)).ravel()
    n = 3 * len(X)
    K = coo_matrix((Ke.ravel(), (rows, cols)), shape=(n, n)).tocsc()
    M3 = np.einsum("eij,kl->eikjl", Me, np.eye(3)).reshape(len(t10), 30, 30)
    M = coo_matrix((M3.ravel(), (rows, cols)), shape=(n, n)).tocsc()
    return K, M


def modes(n, nu, k=12, E=1.0, rho=1.0):
    """(f Hz ascending, mass-normalized modes (nodes, 3, k), nodes, 10-node tets, axes, M) of the
    clamped cube on the graded grid of n cells a side."""
    axes = graded_axes(n)
    X, t10 = mesh(axes)
    K, M = assemble(X, t10, E, nu, rho)
    free = np.flatnonzero(np.repeat(X[:, 2] > 1e-12, 3))
    w2, V = eigsh(K[free][:, free], k=k, M=M[free][:, free], sigma=0.0, which="LM")
    o = np.argsort(w2)
    phi = np.zeros((3 * len(X), k))
    phi[free] = V[:, o]
    return np.sqrt(w2[o]) / (2 * np.pi), phi.reshape(len(X), 3, k), X, t10, axes, M


def kind(X, phi, M):
    """jello_model.modes's names for the modes (nodes, 3, k): twist, sway x, sway y, vertical."""
    m = np.asarray(M.sum(1)).ravel()[::3]                # each node's row sum
    r = X[:, :2] - X[:, :2].mean(0)
    out = []
    for j in range(phi.shape[2]):
        u = phi[:, :, j]
        tw = np.sum(m * (r[:, 0] * u[:, 1] - r[:, 1] * u[:, 0])) / np.sqrt(
            np.sum(m * (r ** 2).sum(1)) * np.sum(m * (u[:, :2] ** 2).sum(1)))
        ux, uy, uz = np.sum(m[:, None] * u ** 2, 0)
        out.append("twist" if abs(tw) > 0.8 else "sway x" if ux > max(uy, uz) else "sway y" if uy > uz else "vertical")
    return out


def box_barycentric(axes, X, tets, P):
    """(tet index, barycentric coordinates (4)) of each point of P in grid_tets(axes): of the six
    tets of the point's cell, the one whose smallest coordinate is largest."""
    cells = np.array([len(a) - 1 for a in axes])
    ijk = np.stack([np.clip(np.searchsorted(a, P[:, k], side="right") - 1, 0, len(a) - 2)
                    for k, a in enumerate(axes)], 1)
    cell = (ijk[:, 0] * cells[1] + ijk[:, 1]) * cells[2] + ijk[:, 2]
    cand = np.arange(6)[None, :] * np.prod(cells) + cell[:, None]       # path-major, as grid_tets
    A = np.concatenate([np.ones(cand.shape + (4, 1)), X[tets[cand]]], 3)
    L = np.einsum("pk,pckj->pcj", np.concatenate([np.ones((len(P), 1)), P], 1), np.linalg.inv(A))
    best = np.argmax(L.min(2), 1)
    r = np.arange(len(P))
    return cand[r, best], L[r, best]

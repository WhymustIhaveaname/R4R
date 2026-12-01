"""Triangle meshes of a flat rectangle [0, Lx] x [0, Ly], as (points (N, 3), triangles (M, 3)).

  grid         every quad cut along the same diagonal, +x+y, as MuJoCo's flexcomp type="grid"
  alternating  the diagonal alternates in a checkerboard, so no direction is preferred
  unstructured a centroidal Voronoi point set (Lloyd's iterations) with its boundary on the
               rectangle's edges, triangulated by Delaunay

The structured meshes have nx x ny cells.  The unstructured one has about as many points, the
same spacing on the boundary, and a fixed seed.
"""

import numpy as np
from scipy.spatial import Delaunay


def _structured(lx, ly, nx, ny, flip):
    xs, ys = np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1)
    pts = np.array([[x, y, 0.0] for y in ys for x in xs])
    idx = lambda i, j: j * (nx + 1) + i
    tris = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            if flip(i, j):   # diagonal b-d, along -x+y
                tris += [[a, b, d], [b, c, d]]
            else:            # diagonal a-c, along +x+y
                tris += [[a, b, c], [a, c, d]]
    return pts, np.array(tris)


def grid(lx, ly, nx, ny):
    return _structured(lx, ly, nx, ny, lambda i, j: False)


def alternating(lx, ly, nx, ny):
    return _structured(lx, ly, nx, ny, lambda i, j: (i + j) % 2 == 1)


def unstructured(lx, ly, nx, ny, seed=0, iters=60):
    h = lx / nx
    bx = np.linspace(0, lx, nx + 1)
    by = np.linspace(0, ly, int(round(ly / h)) + 1)
    boundary = np.unique(np.round(np.concatenate([
        np.c_[bx, 0 * bx], np.c_[bx, 0 * bx + ly], np.c_[0 * by, by], np.c_[0 * by + lx, by]]),
        12), axis=0)
    n_in = max(1, int(round((nx + 1) * (ly / h + 1))) - len(boundary))
    rng = np.random.default_rng(seed)
    inner = np.c_[rng.uniform(0.5 * h, lx - 0.5 * h, n_in), rng.uniform(0.5 * h, ly - 0.5 * h, n_in)]
    # Lloyd's iterations on a fine sample of the rectangle: each inner point moves to the
    # centroid of the samples nearest to it; the boundary points stay.
    m = 40 * (n_in + len(boundary))
    samples = np.c_[rng.uniform(0, lx, m), rng.uniform(0, ly, m)]
    from scipy.spatial import cKDTree
    for _ in range(iters):
        allp = np.vstack([boundary, inner])
        _, owner = cKDTree(allp).query(samples)
        owner -= len(boundary)
        keep = owner >= 0
        sums = np.zeros_like(inner)
        np.add.at(sums, owner[keep], samples[keep])
        cnt = np.bincount(owner[keep], minlength=n_in)[:, None]
        inner = np.where(cnt > 0, sums / np.maximum(cnt, 1), inner)
        inner = np.clip(inner, [0.3 * h, 0.3 * h], [lx - 0.3 * h, ly - 0.3 * h])
    pts2 = np.vstack([boundary, inner])
    tri = Delaunay(pts2).simplices
    # drop slivers on the boundary (all three points on one edge of the rectangle)
    def signed_area(tri):
        u, v = pts2[tri[:, 1]] - pts2[tri[:, 0]], pts2[tri[:, 2]] - pts2[tri[:, 0]]
        return 0.5 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    tri = tri[np.abs(signed_area(tri)) > 1e-6 * h * h]
    # counterclockwise, so every normal is +z
    neg = signed_area(tri) < 0
    tri[neg] = tri[neg][:, [0, 2, 1]]
    return np.c_[pts2, np.zeros(len(pts2))], tri


MESHES = {"grid": grid, "alternating": alternating, "unstructured": unstructured}


def make(kind, lx, ly, nx, ny):
    return MESHES[kind](lx, ly, nx, ny)


def quality(pts, tris):
    """The smallest angle of each triangle, in degrees."""
    p = pts[tris][:, :, :2]
    out = []
    for k in range(3):
        u, v = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        c = (u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
        out.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return np.min(out, axis=0)

"""The rag of the lift and the drape, the same in every engine: where it is held, the disc, what is read, and the
continuum's lift.

lift:   the 30 x 30 cm rag (common.RAG_SIDE, RAG_RHO_A), the strip x <= JAW of its edge held flat Z_LIFT over its rest,
        the rest lying on a frictionless table.  Read: the area under the lifted rag per unit width (lifted_area);
        the reference: the heavy elastica (elastica).  discrete_elastica: the same on a chain of links, a start for
        the statics of a mesh.
drape:  the rag on a disc of 2 DISC_R diameter (Garcia-Camacho et al.'s), its top DISC_TOP up.  Read: the drape
        coefficient, from projected_area.
"""

import numpy as np

from theory import common as C

JAW = 0.032                 # m, the strip of the edge the jaws hold
Z_LIFT = 0.10               # m, the jaws' height above the rag's rest: half the rag off the table
DISC_R = 0.105              # m, Garcia-Camacho's 21 cm disc
DISC_TOP = 0.3              # m


def lifted_area(pts, x, tris, z_rest):
    """int (z - z_rest) dx dy / W over the rag beyond the jaws: the area under the lifted surface, on its projection
    on the table as the elastica's is (not on the material area: the two differ by cos of the slope, 5 to 7 %),
    the piecewise-linear surface integrated exactly per triangle."""
    x_c = pts[pts[:, 0] <= JAW + 1e-9, 0].max()
    t = tris[np.all(pts[tris, 0] >= x_c - 1e-9, axis=1)]
    a, b, c = x[t[:, 0], :2], x[t[:, 1], :2], x[t[:, 2], :2]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    return float(np.sum(area * (x[t, 2].mean(1) - z_rest)) / C.RAG_SIDE)


def elastica(Z=Z_LIFT, D=C.D0, rho_a=C.RAG_RHO_A):
    """The heavy elastica of a strip clamped flat at height Z, lying on a rigid frictionless table beyond its free
    length l: D theta'' = (R - q s) cos theta from the lift-off point (s = 0, theta = theta' = 0, z = 0) to the jaws
    (s = l, theta = 0, z = Z), q = rho_A g per width, no horizontal force.  A boundary-value problem in s / l, the
    bending length c = (D / q)^(1/3) the unit, started from the chain (discrete_elastica on 1 mm links): shooting
    from either end fails once the strip hangs, its vertical stretch a saddle.  Returns (l, the lifted area
    int z dx), m and m^2 per width."""
    from scipy.integrate import solve_bvp
    c = (D / (rho_a * C.G)) ** (1 / 3)
    x, z = discrete_elastica(min(1e-3, Z / 10), D, Z, rho_a, length=C.RAG_SIDE - JAW, profile=True)
    lift = np.flatnonzero(z > 1e-7 * Z).max() + 1                 # the last node off the table
    th = np.arctan2(-np.diff(z[:lift + 1]), np.diff(x[:lift + 1]))[::-1]     # from the lift-off point, rising
    zz = z[1:lift + 1][::-1] / c
    s = np.linspace(0, 1, len(th))
    l0 = np.hypot(np.diff(x[:lift + 1]), np.diff(z[:lift + 1])).sum() / c

    def f(sg, y, p):
        r, l = p
        return np.vstack([l * y[1], l * (r - l * sg) * np.cos(y[0]), l * np.sin(y[0]), l * y[2] * np.cos(y[0])])

    def bc(ya, yb, p):
        return np.array([ya[0], ya[1], ya[2], ya[3], yb[0], yb[2] - Z / c])
    y0 = np.vstack([th, np.gradient(th, s) / l0, zz, np.zeros_like(s)])
    sol = solve_bvp(f, bc, s, y0, p=np.array([0.15 * l0, l0]), tol=1e-10, max_nodes=200000)
    assert sol.status == 0 and np.degrees(sol.y[0].max()) < 90.0 + 1e-6, f"the elastica at Z = {Z}: {sol.message}"
    return float(sol.p[1] * c), float(sol.y[3, -1] * c * c)


def discrete_elastica(dx, d_eff, Z=Z_LIFT, rho_a=C.RAG_RHO_A, length=0.15, profile=False):
    """The same lift on a chain of links dx long (the mesh's columns): bending energy d_eff/(2 dx) per turn angle
    squared at each node, the masses lumped at the nodes, the table z >= 0, flat and held at height Z at the jaws.
    Started hanging: straight down from the jaws, then flat on the table.  Returns the lifted area per width, sum of
    z dx (trapezoids), or with profile the nodes' x (from the jaws' edge) and z."""
    from scipy.optimize import minimize
    n = int(round(length / dx))
    m = rho_a * dx

    def heights(phi):
        return Z + dx * np.cumsum(np.sin(phi))

    def energy(phi):
        turn = np.diff(np.concatenate([[0.0], phi]))
        return 0.5 * d_eff / dx * np.sum(turn ** 2) + m * C.G * np.sum(heights(phi))

    def grad(phi):
        turn = np.diff(np.concatenate([[0.0], phi]))
        g = d_eff / dx * (turn - np.concatenate([turn[1:], [0.0]]))
        # d/dphi_j of sum_k z_k = dx cos(phi_j) * (number of nodes k >= j)
        g += m * C.G * dx * np.cos(phi) * np.arange(n, 0, -1)
        return g
    s = np.arange(1, n + 1) * dx
    phi0 = np.where(s < Z, -0.49 * np.pi, 0.0)
    cons = {"type": "ineq", "fun": heights,
            "jac": lambda phi: np.tril(np.ones((n, n))) * dx * np.cos(phi)[None, :]}
    res = minimize(energy, phi0, jac=grad, constraints=[cons], method="SLSQP",
                   options=dict(maxiter=5000, ftol=1e-16))
    z = np.concatenate([[Z], heights(res.x)])
    x = np.concatenate([[0.0], dx * np.cumsum(np.cos(res.x))])
    if profile:
        return x, z
    return float(np.sum(0.5 * (z[1:] + z[:-1]) * np.diff(x)))


def projected_area(x, tris, pixel=5e-4):
    """The area of the union of the triangles projected on the floor, by rasterizing at `pixel`."""
    p = x[:, :2]
    lo = p.min(0) - pixel
    shape = np.ceil((p.max(0) + pixel - lo) / pixel).astype(int)
    mask = np.zeros(shape, bool)
    for a, b, c in p[tris]:
        i0, j0 = np.floor((np.minimum(np.minimum(a, b), c) - lo) / pixel).astype(int)
        i1, j1 = np.ceil((np.maximum(np.maximum(a, b), c) - lo) / pixel).astype(int)
        gx, gy = np.meshgrid(lo[0] + (np.arange(i0, i1) + 0.5) * pixel, lo[1] + (np.arange(j0, j1) + 0.5) * pixel,
                             indexing="ij")
        q = np.stack([gx, gy], -1)
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-18:
            continue
        l1 = ((b[1] - c[1]) * (q[..., 0] - c[0]) + (c[0] - b[0]) * (q[..., 1] - c[1])) / d
        l2 = ((c[1] - a[1]) * (q[..., 0] - c[0]) + (a[0] - c[0]) * (q[..., 1] - c[1])) / d
        mask[i0:i1, j0:j1] |= (l1 >= 0) & (l2 >= 0) & (1 - l1 - l2 >= 0)
    return float(mask.sum() * pixel ** 2)

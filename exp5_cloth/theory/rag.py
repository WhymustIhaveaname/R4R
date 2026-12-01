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
Z_LIFT = 0.01               # m, the jaws' height above the rag's rest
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
    """The heavy elastica of a strip clamped flat at height Z, lying on a rigid table beyond its free length l:
    D theta'' = (R - q s) cos theta from the lift-off point (s = 0, theta = theta' = 0) to the jaws (s = l,
    theta = 0, z = Z), q = rho_A g per width.  Returns (l, the lifted area int z dx), m and m^2 per width."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    c = (D / (rho_a * C.G)) ** (1 / 3)

    def shoot(r, l):
        f = lambda s, y: [y[1], (r - s) * np.cos(y[0]), np.sin(y[0]), np.cos(y[0])]   # noqa: E731
        y = solve_ivp(f, (0, l), [0, 0, 0, 0], rtol=1e-11, atol=1e-13, dense_output=True)
        return y

    def r_of(l):                     # the reaction that brings the end back to flat
        return brentq(lambda r: shoot(r, l).y[0, -1], 0.0, l)

    def height(l):
        return shoot(r_of(l), l).y[2, -1] - Z / c
    l0 = (72 * Z / c) ** 0.25
    l = brentq(height, 0.6 * l0, 1.6 * l0)
    sol = shoot(r_of(l), l)
    ss = np.linspace(0, l, 4001)
    th, _, z, xx = sol.sol(ss)
    area = np.trapezoid(z * np.cos(th), ss)
    return float(l * c), float(area * c * c)


def discrete_elastica(dx, d_eff, Z=Z_LIFT, rho_a=C.RAG_RHO_A, length=0.15, profile=False):
    """The same lift on a chain of links dx long (the mesh's columns): bending energy d_eff/(2 dx) per turn angle
    squared at each node, the masses lumped at the nodes, the table z >= 0, flat and held at height Z at the jaws.
    Returns the lifted area per width, sum of z dx (trapezoids)."""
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
    l0 = (72 * Z * d_eff / (rho_a * C.G)) ** 0.25
    s = np.arange(1, n + 1) * dx
    phi0 = np.where(s < l0, -np.arctan(2 * Z / l0), 0.0)
    cons = {"type": "ineq", "fun": heights,
            "jac": lambda phi: np.tril(np.ones((n, n))) * dx * np.cos(phi)[None, :]}
    res = minimize(energy, phi0, jac=grad, constraints=[cons], method="SLSQP",
                   options=dict(maxiter=2000, ftol=1e-15))
    z = np.concatenate([[Z], heights(res.x)])
    if profile:
        return z
    return float(np.sum(0.5 * (z[1:] + z[:-1]) * dx * np.cos(res.x)))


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

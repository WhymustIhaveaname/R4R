"""The lift in equilibrium on Genesis's own mesh: libuipc's hinge and membrane energies and its area-lumped masses on
the alternating mesh, a rigid frictionless table (mesh_statics); the stiffness kappa* / (D/2) at which it lifts the
heavy elastica's area (kappa_statics), the theory of fig_lift_gs.  kappa_chain: the mesh's columns alone, a start.
"""

import numpy as np

from theory import common as C
from theory import meshes
from theory.rag import JAW, Z_LIFT, discrete_elastica, elastica


def mesh_statics(n, k, Z=Z_LIFT, length=None, eta=100.0, edges="uniform"):
    """The lift in equilibrium on the n x n alternating mesh itself, as libuipc poses it: its hinge energy
    kappa 3 L0^2 theta^2 / (A1 + A2) on every interior edge; its membrane, per triangle of rest area A0,
    A0 [K_s (s_a^2 + eta max(s_a, 0)^3) + the same in b + K_g (F_a . F_b)^2], s_a = |F_a| - 1, F_a and F_b the
    deformation gradient along x and y, K_s = Y/2, K_g = Y/4 (strain_limiting_baraff_witkin_shell_2d.h); the masses
    lumped by area; a rigid frictionless table.  The solution repeats every two rows, so the unknowns are two
    vertices a column (x and z each); a patch's energy less that of a patch two rows shorter is one period's.
    length: the free rag kept beyond the jaws, all of it by default.  edges: kappa by edge (genesis_ipc_linear.hinge_kappa:
    "uniform", or "beta", kappa / 2 on the diagonals).  Started from the column chain (discrete_elastica), hanging.  Returns the area under the lifted rag per width, and how the solve went."""
    import torch
    from scipy.optimize import minimize
    from theory import genesis_ipc_linear as GL
    torch.set_num_threads(1)
    dx = C.RAG_SIDE / n
    jc = int(np.floor(JAW / dx + 1e-9))                       # the last held column
    n_free = n - jc if length is None else int(round(length / dx))
    nx = jc + n_free
    kappa = k * C.D0 / 2
    T = lambda a: torch.tensor(a, dtype=torch.float64)        # noqa: E731
    patches = []
    for ny, sign in ((6, 1.0), (4, -1.0)):
        pts, tris = meshes.make("alternating", nx * dx, ny * dx, nx, ny)
        i = np.round(pts[:, 0] / dx).astype(int)
        j = np.round(pts[:, 1] / dx).astype(int)
        hg = GL.hinges(tris)
        q = pts[hg]
        L0 = np.linalg.norm(q[:, 2] - q[:, 1], axis=1)
        A1 = 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
        A2 = 0.5 * np.linalg.norm(np.cross(q[:, 2] - q[:, 3], q[:, 1] - q[:, 3]), axis=1)
        t2 = pts[tris][:, :, :2]
        Dm = np.stack([t2[:, 1] - t2[:, 0], t2[:, 2] - t2[:, 0]], 2)          # (T, 2, 2), columns the rest edges
        patches.append(dict(sign=sign, rest=T(pts), free=torch.tensor(i > jc), col=torch.tensor(np.clip(i - jc - 1, 0, None)),
                            par=torch.tensor(j % 2), hg=torch.tensor(hg),
                            w=T(GL.hinge_kappa(q, kappa, edges) * 3 * L0**2 / (A1 + A2)),
                            tris=torch.tensor(tris), DmI=T(np.linalg.inv(Dm)), A0=T(0.5 * np.abs(np.linalg.det(Dm))),
                            m=T(GL.vertex_masses(pts, tris, C.RAG_RHO_A)),
                            lifted=torch.tensor(tris[np.all(i[tris] >= jc, axis=1)])))

    def place(pa, u):
        """The patch's vertices: the held ones flat at Z, the free ones from the unknowns u (column, parity, x z)."""
        x = torch.where(pa["free"], u[pa["col"], pa["par"], 0], pa["rest"][:, 0])
        z = torch.where(pa["free"], u[pa["col"], pa["par"], 1], torch.full_like(x, Z))
        return torch.stack([x, pa["rest"][:, 1], z], 1)

    def energy(u):
        total = 0.0
        for pa in patches:
            X = place(pa, u)
            x0, x1, x2, x3 = (X[pa["hg"][:, c]] for c in range(4))
            n1 = torch.linalg.cross(x1 - x0, x2 - x0)
            n2 = torch.linalg.cross(x2 - x3, x1 - x3)
            ed = x2 - x1
            sin = (torch.linalg.cross(n1, n2) * ed).sum(1) / ed.norm(dim=1)
            theta = torch.atan2(sin, (n1 * n2).sum(1))
            a, b, c = (X[pa["tris"][:, v]] for v in range(3))
            F = torch.stack([b - a, c - a], 2) @ pa["DmI"]                      # (T, 3, 2)
            sa, sb = F[:, :, 0].norm(dim=1) - 1, F[:, :, 1].norm(dim=1) - 1
            membrane = (C.Y0 / 2 * (sa**2 + eta * sa.clamp(min=0)**3 + sb**2 + eta * sb.clamp(min=0)**3)
                        + C.Y0 / 4 * (F[:, :, 0] * F[:, :, 1]).sum(1)**2)
            total = total + pa["sign"] * ((pa["w"] * theta**2).sum() + (pa["A0"] * membrane).sum()
                                          + C.G * (pa["m"] * X[:, 2]).sum())
        return total

    def area(u):
        total = 0.0
        for pa in patches:
            X = place(pa, u)
            a, b, c = (X[pa["lifted"][:, v]] for v in range(3))
            proj = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])).abs()
            total = total + pa["sign"] * (proj * (a[:, 2] + b[:, 2] + c[:, 2]) / 3).sum()
        return float(total / (2 * dx))

    x0, z0 = discrete_elastica(dx, 3 * k * C.D0, Z, length=n_free * dx, profile=True)    # the column chain, a start
    u0 = np.zeros((n_free, 2, 2))
    u0[:, :, 0] = (jc * dx + x0[1:])[:, None]
    u0[:, :, 1] = np.clip(z0[1:], 0, None)[:, None]
    scale = 1.0 / (C.RAG_RHO_A * C.G * Z * 0.04 * 2 * dx)             # energies of order one

    def fun(v):
        u = torch.tensor(v.reshape(n_free, 2, 2), dtype=torch.float64, requires_grad=True)
        val = energy(u) * scale
        val.backward()
        return float(val), u.grad.detach().numpy().ravel()
    bounds = [(None, None), (0.0, None)] * (2 * n_free)
    res = minimize(fun, u0.ravel(), jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=400000, maxfun=800000, ftol=1e-17, gtol=1e-11, maxcor=50))
    u = torch.tensor(res.x.reshape(n_free, 2, 2), dtype=torch.float64)
    return area(u), dict(nit=int(res.nit), message=str(res.message), ripple=float((u[:, 0, 1] - u[:, 1, 1]).abs().max()))


def kappa_statics(n, Z=Z_LIFT, k0=None, edges="uniform"):
    """kappa / (D/2) at which mesh_statics lifts the continuum's area: secant steps in ln kappa against ln area.  With
    edges "beta", kappa is the axis edges' (the diagonals have half)."""
    target = elastica(Z=Z)[1]
    k = kappa_chain(n, Z) if k0 is None else k0
    return secant(lambda k: mesh_statics(n, k, Z, edges=edges)[0], target, k)


def secant(area, target, k, slope=0.5, tol=2e-4, steps=8):
    """The k at which area(k) is the target, by steps on ln area = slope ln k + const, the slope from the last two."""
    prev = None
    for _ in range(steps):
        a = area(k)
        if prev is not None and abs(np.log(k / prev[0])) > 1e-9:
            slope = np.log(a / prev[1]) / np.log(k / prev[0])
        k_new = k * (target / a) ** (1 / slope)
        if abs(k_new / k - 1) < tol:
            return float(k_new)
        prev, k = (k, a), k_new
    return float(k)


def kappa_chain(n, Z=Z_LIFT):
    """kappa / (D/2) at which the mesh's columns alone, a chain of links dx = side / n with bending 6 kappa (libuipc's
    3 kappa theta^2 on each edge along a column) and masses at the nodes, lift the continuum's area.  It leaves out the
    mesh's ripple along a column, so it is 3 to 16 % under the runs: only kappa_statics's start."""
    from scipy.optimize import brentq
    target = elastica(Z=Z)[1]
    dx = C.RAG_SIDE / n
    return brentq(lambda k: discrete_elastica(dx, 3 * k * C.D0, Z, length=C.RAG_SIDE - JAW) - target, 0.05, 5.0)

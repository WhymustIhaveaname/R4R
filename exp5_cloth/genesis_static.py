"""The lift and the drape in Genesis 1.5.0, the FEM cloth through libuipc: a rag lifted by one edge and a rag draped
over a disc, each solved for equilibrium by backward Euler at a long step (its fixed point is the static
equilibrium at any h), with gravity and contact.

lift:  the 30 x 30 cm rag (common.RAG_SIDE, rho_A = 0.2 kg/m^2, D = 5 uN m) flat on the table, the strip x <= JAW of
       its edge x = 0 held flat at height Z (a gripper's jaws); the rest lies on the table or hangs from the jaws.
       Read: the area under the lifted rag per unit width, int (z - z_rest) dx dy / W over the free part, m^2/m,
       z_rest the height of the far edge's settled strip.  The references: the heavy elastica (elastica), and the
       same lift solved for equilibrium on the same mesh with libuipc's energies (mesh_statics).  --mu 0: a
       frictionless table, as the elastica assumes.
drape: the same rag dropped on a disc of 21 cm diameter (Garcia-Camacho et al.'s drape test, as for the Household
       Cloth Object Set), frictionless, the rag's centre held.  Read: the drape coefficient,
       (A_projected - A_disc) / (A_cloth - A_disc), one placement a run (--seed); the mean over the placements
       is the reading.

Both: the alternating mesh, n x n cells, self-contact off, d_hat = 1 mm, eps_v = 0.1 mm/s, the membrane physical
(lambda = Y/2, mu = Y/4); kappa = k (D/2), k given.

  python genesis_static.py lift --n 30 --k 0.8 --mu 0     # results/static_gs/lift_n30_k0.8_mu0.json
  python genesis_static.py drape --n 30 --k 0.45 --seed 3   # results/static_gs/drape_n30_k0.45_s3.json
"""

import argparse
import json
import os
import tempfile
import time

import numpy as np

import common as C
import meshes

OUT = C.RESULTS / "static_gs"
D_HAT, EPS_V = 1e-3, 1e-4
H = 0.05                    # s, the long step; backward Euler's fixed point is the equilibrium
STEPS = 400
JAW = 0.032                 # m, the strip of the edge the jaws hold
Z_LIFT = 0.01               # m, the jaws' height above the rag's rest
DISC_R = 0.105              # m, Garcia-Camacho's 21 cm disc
DISC_TOP = 0.3              # m


def cloth_slot(coupler):
    """The cloth's geometry and rest geometry in libuipc's scene."""
    from uipc.backend import SceneVisitor
    from uipc.geometry import SimplicialComplexSlot
    from genesis.engine.couplers.ipc_coupler.utils import read_ipc_geometry_metadata
    vis = SceneVisitor(coupler._ipc_scene)
    rest = {s.id(): s for s in vis.rest_geometries()}
    for slot in vis.geometries():
        if isinstance(slot, SimplicialComplexSlot) and slot.geometry().meta().find("solver_type") is not None:
            meta = read_ipc_geometry_metadata(slot.geometry())
            if meta is not None and meta[0] == "cloth":
                return slot.geometry(), rest[slot.id()].geometry()
    raise RuntimeError("no cloth in the scene")


def scene(pts, tris, k, fixed=None, fixed_pos=None, rigid=(), start=None):
    """A Genesis scene: the rag, gravity, contact with the rigid bodies rigid = [(morph, friction)]."""
    import genesis as gs
    import genesis_ipc_cloth as G
    G.init()
    r = C.RAG_RADIUS
    mat = dict(E=C.Y0 / (4 * r), nu=G.NU_GS, rho=C.RAG_RHO_A / (2 * r), thickness=r, bending_stiffness=k * C.D0 / 2,
               friction_mu=1.0)
    os.makedirs(G.SCRATCH, exist_ok=True)
    fd, obj = tempfile.mkstemp(suffix=".obj", dir=G.SCRATCH)
    os.close(fd)
    with open(obj, "w") as f:
        f.writelines(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in pts)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in tris)
    info = {}

    def hook(coupler):
        from uipc import builtin, view
        geo, rest = cloth_slot(coupler)
        x = geo.positions().view().reshape(-1, 3)
        assert x.shape == pts.shape and np.abs(x - pts).max() < 1e-12, "Genesis reordered the mesh"
        view(geo.triangles().find("lambda"))[:] = C.Y0 / 2
        view(geo.triangles().find("mu"))[:] = C.Y0 / 4
        view(geo.meta().find(builtin.self_collision))[:] = 0
        if fixed is not None:
            view(geo.vertices().find(builtin.is_fixed))[:] = np.asarray(fixed, int)
            p = pts.copy() if start is None else np.array(start, float)
            p[fixed] = fixed_pos
            view(geo.positions())[:] = p[:, :, None]
        info["masses"] = mat["rho"] * rest.vertices().find(builtin.volume).view().ravel().copy()

    G._HOOK = hook
    try:
        sc = gs.Scene(
            sim_options=gs.options.SimOptions(dt=H, substeps=1, gravity=(0.0, 0.0, -C.G)),
            coupler_options=gs.options.IPCCouplerOptions(
                contact_enable=True, contact_d_hat=D_HAT, contact_eps_velocity=EPS_V,
                contact_friction_enable=True, enable_rigid_ground_contact=False, **G.TOL),
            show_viewer=False)
        ent = sc.add_entity(gs.morphs.Mesh(file=obj), gs.materials.FEM.Cloth(**mat))
        for morph, mu in rigid:
            sc.add_entity(morph, material=gs.materials.Rigid(coup_type="ipc_only", coup_friction=mu))
        sc.build()
    finally:
        G._HOOK = None
        os.remove(obj)
    return sc, ent, info["masses"]


def settle(sc, ent, steps=STEPS, tol=1e-6, about_axis=False):
    """Step until the largest move per step is below tol, or steps run out; the positions and the last move.
    about_axis: the move is that of the height and of the distance from the z axis, so that a rag turning about the
    axis as a whole (nothing stops that on a frictionless disc) counts as at rest."""
    shape = (lambda x: np.c_[np.hypot(x[:, 0], x[:, 1]), x[:, 2]]) if about_axis else (lambda x: x)
    x0 = ent.get_verts_pos().reshape(-1, 3).cpu().numpy().astype(float)
    move = np.inf
    for i in range(steps):
        sc.step()
        x = ent.get_verts_pos().reshape(-1, 3).cpu().numpy().astype(float)
        move = float(np.abs(shape(x) - shape(x0)).max())
        x0 = x
        if i > 20 and move < tol:
            break
    return x0, move, i + 1


def lift(n, k, mu=C.MU_TABLE):
    import genesis as gs
    import genesis_ipc_cloth as G
    G.init()
    pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
    pts = pts.copy()
    z0 = C.RAG_RADIUS + 1.05 * D_HAT
    pts[:, 2] = z0
    held = pts[:, 0] <= JAW + 1e-9
    target = pts[held].copy()
    target[:, 2] += Z_LIFT
    sc, ent, masses = scene(pts, tris, k, fixed=held, fixed_pos=target,
                            rigid=[(gs.morphs.Plane(), mu ** 2)])
    t0 = time.time()
    x, move, steps = settle(sc, ent)
    wall = time.time() - t0
    import genesis_ipc_cloth as G
    G.release(sc)
    z_rest = float(np.median(x[pts[:, 0] > C.RAG_SIDE - 0.05, 2]))     # the part that lies on the table, settled
    lifted = lifted_area(pts, x, tris, z_rest)
    Z = float(x[held, 2].mean() - z_rest)                              # the jaws over the settled rag
    return dict(n=n, k=k, mu=mu, dx=C.RAG_SIDE / n, lifted=lifted, Z=Z, z_rest=z_rest, move=move, steps=steps,
                wall=wall)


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


def mesh_statics(n, k, Z=Z_LIFT, length=0.08, eta=100.0):
    """The lift in equilibrium on the n x n alternating mesh itself, as libuipc poses it: its hinge energy
    kappa 3 L0^2 theta^2 / (A1 + A2) on every interior edge; its membrane, per triangle of rest area A0,
    A0 [K_s (s_a^2 + eta max(s_a, 0)^3) + the same in b + K_g (F_a . F_b)^2], s_a = |F_a| - 1, F_a and F_b the
    deformation gradient along x and y, K_s = Y/2, K_g = Y/4 (strain_limiting_baraff_witkin_shell_2d.h); the masses
    lumped by area; a rigid frictionless table.  The solution repeats every two rows, so the unknowns are two
    vertices a column (x and z each); a patch's energy less that of a patch two rows shorter is one period's.
    Returns the area under the lifted rag per width, and how the solve went."""
    import torch
    from scipy.optimize import minimize
    import genesis_ipc_linear as GL
    torch.set_num_threads(1)
    dx = C.RAG_SIDE / n
    jc = int(np.floor(JAW / dx + 1e-9))                       # the last held column
    n_free = int(round(length / dx))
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
                            par=torch.tensor(j % 2), hg=torch.tensor(hg), w=T(kappa * 3 * L0**2 / (A1 + A2)),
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

    z0 = discrete_elastica(dx, 3 * k * C.D0, Z, length=length, profile=True)[1:]      # the column chain, to start from
    u0 = np.zeros((n_free, 2, 2))
    u0[:, :, 0] = ((jc + 1 + np.arange(n_free)) * dx)[:, None]
    u0[:, :, 1] = np.clip(z0, 0, None)[:, None]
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


def kappa_statics(n, Z=Z_LIFT, k0=None):
    """kappa / (D/2) at which mesh_statics lifts the continuum's area (the area goes as kappa^(1/4))."""
    target = elastica(Z=Z)[1]
    k = kappa_chain(n, Z) if k0 is None else k0
    for _ in range(4):
        a = mesh_statics(n, k, Z)[0]
        k_new = k * (target / a) ** 4
        if abs(k_new / k - 1) < 2e-4:
            return k_new
        k = k_new
    return k


def kappa_chain(n, Z=Z_LIFT):
    """kappa / (D/2) at which the mesh's columns alone, a chain of links dx = side / n with bending 6 kappa (libuipc's
    3 kappa theta^2 on each edge along a column) and masses at the nodes, lift the continuum's area.  It leaves out the
    mesh's ripple along a column, so it is 3 to 16 % under the runs: only kappa_statics's start."""
    from scipy.optimize import brentq
    target = elastica(Z=Z)[1]
    dx = C.RAG_SIDE / n
    return brentq(lambda k: discrete_elastica(dx, 3 * k * C.D0, Z) - target, 0.05, 5.0)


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


def drape_mesh(n):
    """The rag centred on the disc's axis, flat at z = 0, and the vertex nearest the axis."""
    pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
    pts = pts.copy()
    pts[:, :2] -= C.RAG_SIDE / 2
    return pts, tris, int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))


def drape(n, k, seed):
    """The rag dropped on a frictionless disc, the vertex nearest the axis held.  The rag folds in more than one way
    at one kappa (4 to 8 folds), and the drape coefficient differs between them by several percent, so one run is
    one placement: every vertex starts at a random height of 0 to 0.1 mm over the flat start (seed), and the
    coefficient is read as the mean over the placements, as the drape test reads it.  At rest when no vertex's
    height or distance from the axis moves 0.1 um in a 50 ms step (the coefficient is then steady to 1e-5; the
    placements differ by percents)."""
    import genesis as gs
    import genesis_ipc_cloth as G
    G.init()
    pts, tris, centre = drape_mesh(n)
    pts[:, 2] = DISC_TOP + C.RAG_RADIUS + 1.05 * D_HAT
    start = pts.copy()
    start[:, 2] += np.random.default_rng(seed).uniform(0.0, 1e-4, len(pts))
    held = np.zeros(len(pts), bool)
    held[centre] = True
    disc = gs.morphs.Cylinder(pos=(0.0, 0.0, DISC_TOP / 2), radius=DISC_R, height=DISC_TOP, fixed=True)
    sc, ent, masses = scene(pts, tris, k, fixed=held, fixed_pos=pts[held], rigid=[(disc, 0.0)], start=start)
    t0 = time.time()
    x, move, steps = settle(sc, ent, steps=1000, tol=1e-7, about_axis=True)
    wall = time.time() - t0
    G.release(sc)
    a_disc = np.pi * DISC_R ** 2
    dc = (projected_area(x, tris) - a_disc) / (C.RAG_SIDE ** 2 - a_disc)
    turn = float(np.degrees(np.arctan2(x[0, 1], x[0, 0]) - np.arctan2(pts[0, 1], pts[0, 0])))
    return dict(n=n, k=k, seed=seed, dx=C.RAG_SIDE / n, drape=dc, folds=folds(x, pts), move=move, steps=steps,
                wall=wall, min_z=float(x[:, 2].min()), turned=turn)


def folds(x, pts):
    """The number of folds: the local minima of the rim's height around the rag (smoothed over 3 degrees)."""
    rim = (np.abs(np.abs(pts[:, 0]) - C.RAG_SIDE / 2) < 1e-9) | (np.abs(np.abs(pts[:, 1]) - C.RAG_SIDE / 2) < 1e-9)
    th = np.arctan2(pts[rim, 1], pts[rim, 0])
    o = np.argsort(th)
    z = np.interp(np.linspace(-np.pi, np.pi, 720, endpoint=False), th[o], x[rim, 2][o], period=2 * np.pi)
    zs = np.convolve(np.concatenate([z[-3:], z, z[:3]]), np.ones(7) / 7, mode="valid")
    lows = (zs < np.roll(zs, 1)) & (zs <= np.roll(zs, -1)) & (zs < zs.max() - 0.05 * (zs.max() - zs.min()))
    return int(lows.sum())


def tag(what, n, k, mu=None, seed=None):
    return f"{what}_n{n}_k{k:g}" + ("" if mu is None else f"_mu{mu:g}") + ("" if seed is None else f"_s{seed}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["lift", "drape"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--mu", type=float, default=None, help="the lift's table friction (default common.MU_TABLE)")
    ap.add_argument("--seed", type=int, default=0, help="the drape's placement")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "lift":
        info = lift(a.n, a.k) if a.mu is None else lift(a.n, a.k, a.mu)
        name = tag(a.what, a.n, a.k, a.mu)
    else:
        info = drape(a.n, a.k, a.seed)
        name = tag(a.what, a.n, a.k, seed=a.seed)
    (OUT / f"{name}.json").write_text(json.dumps(info, indent=1))
    print(name, json.dumps(info))

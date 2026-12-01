"""The lift in MuJoCo Warp 4.0.0 (float32), flex `discrete`, as genesis_static.py's: the 30 x 30 cm rag
(common.RAG_SIDE, rho_A = 0.2 kg/m^2, D = 5 uN m, Y = 1000 N/m) on a frictionless table, the strip x <= JAW of its
edge held flat Z_LIFT up, at rest.  Read: the area under the lifted rag on its projection on the table per unit
width (genesis_static.lifted_area), z_rest and the jaws' height Z off the settled run.  Reference: the heavy
elastica for the true D at that Z (genesis_static.elastica).

Methods: "membrane", the elastic membrane (elastic2d "both", README row 1); "edge", edge equalities for the stretch
(elastic2d "bend", README row 3), their solref time constant 20 ms * dx / 8 cm (the pilot's counterterm).  The
alternating mesh, n x n; the bending rigidity given is k D; the table a plane with MuJoCo's default soft contact,
one per vertex, condim 1.

The run: the rag starts flat at the jaws' height, its held strip pinned, the table Z_LIFT below; it falls and
settles under a joint damping, strong then weak; or (--start wide, five times fewer steps) it starts in the
infinitely wide mesh's equilibrium, 1 % of the area from its own, and settles under the weak damping (under `discrete` a joint damping c enters every soft row's A_hat as
1 / (m + h c): 2.8 % at the first, 0.2 % at the second; the area under the rag moves by 0.1 % between them).

mesh_statics: the same lift in equilibrium on the same mesh with MuJoCo's own energies, the theory.

  python mjw_lift.py run --method membrane --n 30 --k 1.5 [--engine mj] [--start wide]    # results/lift_mjw/{method}_n30_k1.5.json
  python mjw_lift.py starts --method membrane --n 30 --ks 2.3,3    # the wide starts, for a machine without torch
  python mjw_lift.py theory --method membrane --n 30 --ks 2.5786,2.6838 [--Z 0.0099995]    # D*/D of the mesh in
                                                                           # equilibrium, from the same scan
  python mjw_lift.py check                                                 # the energies against MuJoCo's forces
"""

import argparse
import json
import time

import mujoco
import numpy as np

import common as C
import genesis_static as GT
import meshes
import mjcloth

OUT = C.RESULTS / "lift_mjw"
JAW, Z_LIFT = GT.JAW, GT.Z_LIFT
H = 2e-3
TAU0, DX0 = 0.02, 0.08                 # the edge equalities' time constant: TAU0 * dx / DX0
SOLREF = (0.02, 1.0)                   # the table's contact: MuJoCo's defaults
SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
PHASES = ((14.0, 1.0), (1.0, 1.0))     # (joint damping over the vertex mass in 1/s, seconds): each at rest by half
WARM = dict(h=4e-3, phases=((0.5, 0.8),), chunk=25)      # from wide_start: at rest by 0.5 s (the trace)
ITERATIONS = 100                       # of the constraint solver, when --solver is given (MuJoCo's default)
METHODS = ("membrane", "edge")


# ---- MuJoCo's soft rows at rest ----------------------------------------------------------------------------

def impedance(r, solimp=SOLIMP):
    """MuJoCo's impedance d(|r|) (getimpedance, engine_core_constraint.c); numpy or torch."""
    d0, dmax, width, mid, p = solimp
    x = abs(r) / width
    x = x.clip(max=1.0) if hasattr(x, "clip") else min(x, 1.0)
    lo = x**p / mid ** (p - 1)
    hi = 1 - (1 - x) ** p / (1 - mid) ** (p - 1)
    y = lo * (x <= mid) + hi * (x > mid)
    return d0 + y * (dmax - d0)


def row_force(r, tau, a_hat, solimp=SOLIMP):
    """The force of a soft row at rest with residual r: the solver's f = D (a_ref - J a) at a = 0, v = 0, with
    a_ref = -K d r, D = 1 / R, R = (1 - d) / d * A_hat, K = 1 / (d_max tau)^2: f = K d^2 r / ((1 - d) A_hat).  The
    discrete integrator divides R and a_ref by the same factor, so its statics are these (mjw_hang.py)."""
    d = impedance(r, solimp)
    return d * d * r / ((1 - d) * a_hat * solimp[1] ** 2 * tau**2)


def sink():
    """How far a vertex at rest on the table sinks into its contact: row_force = m g with A_hat = 1 / m, whatever m."""
    from scipy.optimize import brentq
    return brentq(lambda r: row_force(r, SOLREF[0], 1.0) - C.G, 1e-9, 0.01, xtol=1e-15)


def edge_tau(dx):
    return TAU0 * dx / DX0


# ---- the run -----------------------------------------------------------------------------------------------

def model(n, k, method, h=H, solver=None):
    """The rag flat at z = 0, the held strip pinned, the table so that the settled rag lies Z_LIFT below."""
    pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
    pts = pts.copy()
    pts[:, 2] = 0.0
    held = pts[:, 0] <= JAW + 1e-9
    t_, E = C.thickness_and_E(k * C.D0)
    z_plane = -Z_LIFT - C.RAG_RADIUS + sink()
    table = (f'<geom name="table" type="plane" size="1 1 0.01" pos="0 0 {z_plane:.12g}" contype="2" conaffinity="0" '
             f'condim="1" solref="{SOLREF[0]} {SOLREF[1]}" solimp="{" ".join(str(v) for v in SOLIMP)}"/>')
    con = (f'<contact contype="1" conaffinity="3" condim="1" selfcollide="none" solref="{SOLREF[0]} {SOLREF[1]}" '
           f'solimp="{" ".join(str(v) for v in SOLIMP)}"/>')
    kw = dict(rho_a=C.RAG_RHO_A, E=E, nu=C.NU, t=t_, h=h, integrator="discrete", pins=np.where(held)[0],
              gravity=(0, 0, -C.G), contact=True, contact_xml=con, radius=C.RAG_RADIUS, extra_world=table,
              extra_option="" if solver is None else f'solver="{solver}" iterations="{ITERATIONS}"')
    if method == "membrane":
        m = mjcloth.build(pts, tris, elastic2d="both", **kw)
    else:
        m = mjcloth.build(pts, tris, elastic2d="bend", edge_equality=True,
                          edge_solref=(edge_tau(C.RAG_SIDE / n), 1.0), **kw)
    return m, pts, tris, held


class Engine:
    """Steps a model in MuJoCo (float64) or MJWarp (float32); on CUDA in recorded chunks (mjw_hang.Engine)."""

    def __init__(self, kind, m, d, n_rows):
        self.kind, self.m, self.d = kind, m, d
        if kind == "mjw":
            import mujoco_warp as mjw
            self.mjw = mjw
            self.mw = mjw.put_model(m)
            self.dw = mjw.put_data(m, d, nconmax=n_rows[0], njmax=n_rows[1])
            self.graphs = {}

    def steps(self, k):
        if self.kind == "mj":
            for _ in range(k):
                mujoco.mj_step(self.m, self.d)
            return
        import warp as wp
        if not wp.get_device().is_cuda or k not in self.graphs:
            if wp.get_device().is_cuda:
                self.graphs[k] = None
            for _ in range(k):
                self.mjw.step(self.mw, self.dw)
        else:
            if self.graphs[k] is None:                  # a capture records the steps without running them
                with wp.ScopedCapture() as cap:
                    for _ in range(k):
                        self.mjw.step(self.mw, self.dw)
                self.graphs[k] = cap.graph
            wp.capture_launch(self.graphs[k])

    def state(self):
        if self.kind == "mj":
            return self.d.qpos.copy(), self.d.qvel.copy()
        return self.dw.qpos.numpy()[0].astype(float), self.dw.qvel.numpy()[0].astype(float)


def read(pts, tris, held, q, qpos):
    """(the positions, the lifted area per width, the jaws' height over the settled rag, z_rest)."""
    x = pts.copy()
    free = q[:, 0] >= 0
    x[free] += qpos[q[free]]
    z_rest = float(np.median(x[pts[:, 0] > C.RAG_SIDE - 0.05, 2]))
    return x, GT.lifted_area(pts, x, tris, z_rest), float(x[held, 2].mean() - z_rest), z_rest


def wide_start(n, k, method):
    """The vertices' displacements (N, 3) in the infinitely wide mesh's equilibrium (mesh_statics), every row
    alike, in the run's frame: a start 1 to 4 % of D* from the run's own equilibrium, which the run has to find."""
    dx = C.RAG_SIDE / n
    pts, _ = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
    _, info = mesh_statics(n, k, method)
    u = np.array(info["profile"])                             # (columns, parity, x z), heights from the contact's zero
    i = np.round(pts[:, 0] / dx).astype(int)
    j = np.round(pts[:, 1] / dx).astype(int)
    jc = int(np.floor(JAW / dx + 1e-9))
    cf = np.clip(i - jc - 1, 0, len(u) - 1)
    disp = np.zeros((len(pts), 3))
    free = i > jc
    disp[free, 0] = u[cf[free], j[free] % 2, 0] - (jc + 1 + cf[free]) * dx    # beyond the patch: the last column's slide
    disp[free, 2] = u[cf[free], j[free] % 2, 1] - (Z_LIFT - sink())
    return disp


def run(n, k, method, engine="mjw", h=H, phases=PHASES, chunk=50, start=None, solver=None):
    """start: the vertices' displacements to start from (wide_start's); by default the rag falls from the jaws'
    height."""
    m, pts, tris, held = model(n, k, method, h, solver)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    m_v = float(mjcloth.vertex_mass(m).max())            # a pinned vertex has none
    n_rows = (2 * len(pts), 2 * len(pts) + (m.nflexedge if method == "edge" else 0) + 64)
    qpos, qvel = np.zeros(m.nq), np.zeros(m.nv)
    if start is not None:
        free_ = q[:, 0] >= 0
        qpos[q[free_].ravel()] = np.asarray(start)[free_].ravel()
    t0 = time.time()
    trace = [(0.0, 0.0, read(pts, tris, held, q, qpos)[1], 0.0)] if start is not None else []
    trace_every = max(1, int(round(0.1 / (chunk * h))))
    for rate, T in phases:
        m.dof_damping[:] = rate * m_v
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_setConst(m, d)
        d.qpos[:], d.qvel[:] = qpos, qvel
        e = Engine(engine, m, d, n_rows)
        for i in range(int(round(T / h)) // chunk):
            e.steps(chunk)
            if (i + 1) % trace_every == 0:
                qpos, qvel = e.state()
                trace.append((rate, (i + 1) * chunk * h, read(pts, tris, held, q, qpos)[1], float(np.abs(qvel).max())))
        qpos, qvel = e.state()
    x, lifted, Z, z_rest = read(pts, tris, held, q, qpos)
    tail = float(np.mean([r[2] for r in trace[-4:]]))        # the area over the last four readings: CG leaves a jitter
    return dict(x=x, pts=pts), dict(lifted_tail=tail, method=method, engine=engine, n=n, k=k, dx=C.RAG_SIDE / n, h=h, lifted=lifted, Z=Z,
                                    z_rest=z_rest, sink=float(-(z_rest + Z_LIFT - sink()) + sink()),
                                    speed=float(np.abs(qvel).max()), drift=float(trace[-1][2] / trace[-4][2] - 1),
                                    trace=trace, wall=time.time() - t0, nvert=len(pts), phases=list(phases),
                                    start="fall" if start is None else "wide", solver=solver or "Newton")


# ---- the theory: the same lift in equilibrium on the same mesh ---------------------------------------------

def _patch(nx, ny, dx, method):
    """The patch's mesh and MuJoCo's own bending stencils for D = D0 (flex_bending of the compiled patch)."""
    pts, tris = meshes.make("alternating", nx * dx, ny * dx, nx, ny)
    pts = pts.copy()
    pts[:, 2] = 0.0
    t_, E = C.thickness_and_E(C.D0)
    m = mjcloth.build(pts, tris, rho_a=C.RAG_RHO_A, E=E, nu=C.NU, t=t_, integrator="discrete",
                      **(dict(elastic2d="both") if method == "membrane" else dict(elastic2d="bend", edge_equality=True)))
    assert m.nflexvert == len(pts)
    edge, flap = m.flex_edge.reshape(-1, 2), m.flex_edgeflap.reshape(-1, 2)
    inner = flap[:, 1] >= 0
    stencil = np.asarray(m.flex_bending).reshape(-1, 17)[inner]
    assert np.abs(stencil[:, 16]).max() < 1e-12 * np.abs(stencil).max(), "a flat rest shape has no curved-rest term"
    return pts, tris, np.concatenate([edge[inner], flap[inner]], 1), stencil[:, :16].reshape(-1, 4, 4), edge, m


def energies(X, pa, k, method, m_v, tau):
    """The patch's elastic energy at positions X (torch, (N, 3)), MuJoCo's: the cotangent bending stencils times
    k, 1/2 sum b_ij x_i . x_j per interior edge; the membrane, Saint Venant-Kirchhoff on the linear triangles with
    nu = 0, A0 (Y / 2) tr(E^2), E the Green strain (MuJoCo writes it in the squared edge lengths), or the edge
    equalities as springs of row_force with A_hat = 1 / m."""
    import torch
    Xq = X[pa["quad"]]                                                    # (E, 4, 3)
    bend = 0.5 * k * torch.einsum("eij,eid,ejd->", pa["stencil"], Xq, Xq)
    if method == "membrane":
        a, b, c = (X[pa["tris"][:, v]] for v in range(3))
        F = torch.stack([b - a, c - a], 2) @ pa["DmI"]                    # (T, 3, 2)
        G = 0.5 * (F.transpose(1, 2) @ F - torch.eye(2, dtype=X.dtype))
        return bend + (pa["A0"] * C.Y0 / 2 * (G * G).sum((1, 2))).sum()
    r = (X[pa["edge"][:, 1]] - X[pa["edge"][:, 0]]).norm(dim=1) - pa["L0"]
    return bend + _integral(lambda s: row_force(s, tau, 1.0 / m_v), r).sum()


def _integral(f, r, order=24):
    """int_0^r f(s) ds by Gauss-Legendre, elementwise (torch)."""
    import torch
    u, w = np.polynomial.legendre.leggauss(order)
    u, w = torch.tensor(0.5 * (u + 1), dtype=r.dtype), torch.tensor(0.5 * w, dtype=r.dtype)
    return r * (f(r[..., None] * u) * w).sum(-1)


def mesh_statics(n, k, method, Z=Z_LIFT, length=0.08, verbose=False, start=None):
    """The lift in equilibrium on the n x n alternating mesh as MuJoCo poses it: energies' bending and membrane,
    the equal vertex masses rho_A S^2 / (n + 1)^2, and the table's soft contact, one row per vertex, as a spring of
    row_force on the vertex's depth with A_hat = 1 / m.  Heights are from the contact's zero; the settled rag lies
    sink() below it and the jaws Z above the settled rag.  The alternating mesh is mirrored in every row of
    vertices, so the solution repeats every two rows with no motion along y: the unknowns are two vertices a column
    (x and z each), and a patch's energy less that of a patch two rows shorter is one period's
    (genesis_static.mesh_statics).  Newton with the exact Hessian.  Returns the area under the lifted rag per
    width, and how the solve went."""
    import torch
    torch.set_num_threads(2)
    dx = C.RAG_SIDE / n
    m_v = C.RAG_RHO_A * C.RAG_SIDE**2 / (n + 1) ** 2
    tau = edge_tau(dx)
    s0 = sink()
    jc = int(np.floor(JAW / dx + 1e-9))                       # the last held column
    n_free = int(round(length / dx))
    nx = jc + n_free
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)        # noqa: E731
    patches = []
    for ny, sign in ((6, 1.0), (4, -1.0)):
        pts, tris, quad, stencil, edge, _ = _patch(nx, ny, dx, method)
        i = np.round(pts[:, 0] / dx).astype(int)
        j = np.round(pts[:, 1] / dx).astype(int)
        t2 = pts[tris][:, :, :2]
        Dm = np.stack([t2[:, 1] - t2[:, 0], t2[:, 2] - t2[:, 0]], 2)
        patches.append(dict(sign=sign, rest=T(pts), free=torch.tensor(i > jc), col=torch.tensor(np.clip(i - jc - 1, 0, None)),
                            par=torch.tensor(j % 2), quad=torch.tensor(quad.astype(np.int64)), stencil=T(stencil),
                            tris=torch.tensor(tris.astype(np.int64)), DmI=T(np.linalg.inv(Dm)),
                            A0=T(0.5 * np.abs(np.linalg.det(Dm))), edge=torch.tensor(edge.astype(np.int64)),
                            L0=T(np.linalg.norm(pts[edge[:, 1]] - pts[edge[:, 0]], axis=1)),
                            lifted=torch.tensor(tris[np.all(i[tris] >= jc, axis=1)].astype(np.int64))))

    def place(pa, u):
        x = torch.where(pa["free"], u[pa["col"], pa["par"], 0], pa["rest"][:, 0])
        z = torch.where(pa["free"], u[pa["col"], pa["par"], 1], torch.full_like(x, Z - s0))
        return torch.stack([x, pa["rest"][:, 1], z], 1)

    scale = 1.0 / (C.RAG_RHO_A * C.G * Z * 0.04 * 2 * dx)             # energies of order one

    def energy(v):
        u = v.reshape(n_free, 2, 2)
        total = 0.0
        for pa in patches:
            X = place(pa, u)
            depth = (-X[:, 2]).clamp(min=0.0)[pa["free"]]
            total = total + pa["sign"] * (energies(X, pa, k, method, m_v, tau) + C.G * m_v * X[:, 2].sum()
                                          + _integral(lambda s: row_force(s, SOLREF[0], 1.0 / m_v), depth).sum())
        return total * scale

    def area(u):
        total = 0.0
        for pa in patches:
            X = place(pa, u)
            a, b, c = (X[pa["lifted"][:, v]] for v in range(3))
            proj = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])).abs()
            total = total + pa["sign"] * (proj * ((a[:, 2] + b[:, 2] + c[:, 2]) / 3 + s0)).sum()
        return float(total / (2 * dx))

    # the start: the continuum's column chain on a rigid table, let down by the sink
    z0 = GT.discrete_elastica(dx, 2 * k * C.D0, Z, length=length, profile=True)[1:]
    u0 = np.zeros((n_free, 2, 2))
    u0[:, :, 0] = ((jc + 1 + np.arange(n_free)) * dx)[:, None]
    u0[:, :, 1] = (np.clip(z0, 0, None) - s0)[:, None]
    v = torch.tensor((u0 if start is None else np.asarray(start)).ravel(), dtype=torch.float64)
    hess = torch.func.hessian(energy)
    grad = torch.func.grad(energy)
    lam, it, gmax = 1e-6, 0, np.inf
    grad0, energy0 = float(grad(v).abs().max()), float(energy(v))
    for it in range(400):
        g = grad(v)
        gmax = float(g.abs().max())
        if gmax < 1e-9:
            break
        Hm = hess(v)
        e0 = float(energy(v))
        while True:                                            # Levenberg-Marquardt: a step that lowers the energy
            try:
                p = torch.linalg.solve(Hm + lam * torch.eye(len(v), dtype=v.dtype) * Hm.diagonal().abs().mean(), -g)
                ok = float(energy(v + p)) < e0 + 1e-4 * float(g @ p) and float(g @ p) < 0
            except RuntimeError:
                ok = False
            if ok:
                v = v + p
                lam = max(lam / 4, 1e-12)
                break
            lam *= 8
            if lam > 1e8:
                break
        if lam > 1e8:
            break
        if verbose and it % 10 == 0:
            print(f"  newton {it}: energy {e0:.10f} |g| {gmax:.2e} lam {lam:.1e}", flush=True)
    u = v.reshape(n_free, 2, 2)
    return area(u), dict(nit=it, grad=gmax, grad0=grad0, energy0=energy0, energy=float(energy(v)), ripple=float((u[:, 0, 1] - u[:, 1, 1]).abs().max()),
                         deepest=float(-(u[:, :, 1].min()) - s0), profile=u.numpy().tolist())


def full_statics(n, k, method, Z=Z_LIFT, length=None, start=None, verbose=False):
    """The lift in equilibrium on the run's own mesh, all its rows and its side edges, with the same energies as
    mesh_statics: Newton on every free vertex's position with the exact sparse Hessian.  The rows are not alike:
    the equal vertex masses make the side edges twice as heavy per area, and the lying rag, rigid in its plane,
    shares the rows' pull along x, so that the area under a 30 cm rag is below the infinitely wide mesh's by
    0.9 % at 1 cm cells, and by half of that on a rag twice as wide.  length: the free rag kept beyond the jaws
    (all of it by default); start: the positions to start from (mesh_statics's, repeated along y, by default).
    Returns the area under the lifted rag per width, and the positions."""
    import torch
    from scipy.sparse import coo_matrix, identity, kron
    from scipy.sparse.linalg import splu
    torch.set_num_threads(4)
    dx = C.RAG_SIDE / n
    m_v = C.RAG_RHO_A * C.RAG_SIDE**2 / (n + 1) ** 2
    tau, s0 = edge_tau(dx), sink()
    jc = int(np.floor(JAW / dx + 1e-9))
    nx = n if length is None else min(n, jc + int(round(length / dx)))
    pts, tris, quad, stencil, edge, _ = _patch(nx, n, dx, method)
    N = len(pts)
    i = np.round(pts[:, 0] / dx).astype(int)
    j = np.round(pts[:, 1] / dx).astype(int)
    free = i > jc
    nf = int(free.sum())
    dof = -np.ones((N, 3), int)
    dof[free] = np.arange(3 * nf).reshape(nf, 3)
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)        # noqa: E731
    # the bending: a constant quadratic form, 1/2 k sum b_ij x_i . x_j
    B = coo_matrix((stencil.ravel(), (np.repeat(quad, 4, axis=1).ravel(), np.tile(quad, (1, 4)).ravel())), shape=(N, N)).tocsr()
    B = 0.5 * (B + B.T)
    t2 = pts[tris][:, :, :2]
    Dm = np.stack([t2[:, 1] - t2[:, 0], t2[:, 2] - t2[:, 0]], 2)
    DmI, A0 = T(np.linalg.inv(Dm)), T(0.5 * np.abs(np.linalg.det(Dm)))
    L0 = T(np.linalg.norm(pts[edge[:, 1]] - pts[edge[:, 0]], axis=1))
    tris_t, edge_t = torch.tensor(tris.astype(np.int64)), torch.tensor(edge.astype(np.int64))

    def tri_energy(x9, dmi, a0):
        P = x9.reshape(3, 3)
        F = torch.stack([P[1] - P[0], P[2] - P[0]], 1) @ dmi
        G = 0.5 * (F.T @ F - torch.eye(2, dtype=x9.dtype))
        return a0 * C.Y0 / 2 * (G * G).sum()

    def edge_energy(x6, l0):
        r = (x6[3:] - x6[:3]).norm() - l0
        return _integral(lambda s_: row_force(s_, tau, 1.0 / m_v), r.reshape(1))[0]

    contact = lambda r: row_force(r, SOLREF[0], 1.0 / m_v)             # noqa: E731

    def parts(X):
        """The energy, its gradient (N, 3) and its Hessian on the free dofs at positions X (numpy)."""
        Xt = T(X)
        e = 0.5 * k * float((X * (B @ X)).sum()) + C.G * m_v * float(X[free, 2].sum())
        g = k * (B @ X)
        g[:, 2] += C.G * m_v
        rows, cols, vals = [], [], []
        if method == "membrane":
            x9 = Xt[tris_t].reshape(-1, 9)
            e += float(torch.func.vmap(tri_energy)(x9, DmI, A0).sum())
            ge = torch.func.vmap(torch.func.grad(tri_energy))(x9, DmI, A0).numpy().reshape(-1, 3, 3)
            He = torch.func.vmap(torch.func.hessian(tri_energy))(x9, DmI, A0).numpy()
            el = tris
        else:
            x6 = Xt[edge_t].reshape(-1, 6)
            e += float(torch.func.vmap(edge_energy)(x6, L0).sum())
            ge = torch.func.vmap(torch.func.grad(edge_energy))(x6, L0).numpy().reshape(-1, 2, 3)
            He = torch.func.vmap(torch.func.hessian(edge_energy))(x6, L0).numpy()
            el = edge
        np.add.at(g, el, ge)
        d_el = dof[el].reshape(len(el), -1)                               # (E, 3 nv)
        r_, c_ = np.repeat(d_el, d_el.shape[1], axis=1), np.tile(d_el, (1, d_el.shape[1]))
        ok = (r_ >= 0) & (c_ >= 0)
        rows.append(r_[ok]); cols.append(c_[ok]); vals.append(He.reshape(len(el), -1)[ok])
        depth = np.clip(-X[free, 2], 0.0, None)
        dt = T(depth).requires_grad_(True)
        fc = contact(dt)
        e += float(_integral(contact, dt.detach()).sum())
        g[free, 2] -= fc.detach().numpy()
        dfc = torch.autograd.grad(fc.sum(), dt)[0].numpy() * (depth > 0)
        rows.append(dof[free, 2]); cols.append(dof[free, 2]); vals.append(dfc)
        H = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * nf, 3 * nf)).tocsc()
        H = H + k * kron(B[free][:, free], identity(3)).tocsc()
        return e, g, H

    if start is None:
        _, info = mesh_statics(n, k, method, Z, length=min(0.08, (nx - jc) * dx))
        u = np.array(info["profile"])                                     # (columns, parity, x z), heights from the contact's zero
        X = pts.copy()
        X[:, 2] = np.where(free, -s0, Z - s0)
        cf = i - jc - 1
        near = free & (cf < len(u))
        X[near, 0], X[near, 2] = u[cf[near], j[near] % 2, 0], u[cf[near], j[near] % 2, 1]
        far = free & (cf >= len(u))
        X[far, 0] += u[-1, :, 0].mean() - (jc + len(u)) * dx                # the lying rag slides with the last column
    else:
        X = np.array(start, float)
    lam, gmax = 0.0, np.inf
    e, g, H = parts(X)
    for it in range(100):
        gf = g[free].ravel()
        gmax = float(np.abs(gf).max() / (m_v * C.G))
        if verbose:
            print(f"  newton {it}: energy {e:.12e}  |g| / m g {gmax:.2e}  lam {lam:.1e}", flush=True)
        if gmax < 1e-9:
            break
        while True:
            p = splu((H + lam * identity(3 * nf) * abs(H.diagonal()).mean()).tocsc()).solve(-gf)
            Xn = X.copy()
            Xn[free] += p.reshape(nf, 3)
            en, gn, Hn = parts(Xn)
            if np.isfinite(en) and (en < e or np.abs(gn[free]).max() < np.abs(gf).max()) and float(gf @ p) < 0:
                X, e, g, H = Xn, en, gn, Hn
                lam = lam / 4 if lam > 1e-9 else 0.0
                break
            lam = max(4 * lam, 1e-6)
            if lam > 1e6:
                break
        if lam > 1e6:
            break
    area = GT.lifted_area(pts, X, tris, -s0)
    return area, dict(X=X, pts=pts, nit=it, grad=gmax, n_unknown=3 * nf)


def k_statics(n, method, Z=Z_LIFT, k0=None, full=True, verbose=False):
    """k = D* / D at which the mesh in equilibrium lifts the heavy elastica's area (the area goes as D^(1/4)): the
    run's own mesh (full_statics), started at the infinitely wide mesh's k, or that one (mesh_statics) with full
    off."""
    target = GT.elastica(Z=Z)[1]
    k = 1.5 if k0 is None else k0
    for _ in range(8):
        a = mesh_statics(n, k, method, Z)[0]
        k_new = k * (target / a) ** 4
        if abs(k_new / k - 1) < 1e-6:
            break
        k = k_new
    k_wide = float(k_new)
    if not full:
        return k_wide, k_wide
    k, X = k_wide, None
    for _ in range(8):
        a, info = full_statics(n, k, method, Z, start=X, verbose=verbose)
        X = info["X"]
        k_new = k * (target / a) ** 4
        if verbose:
            print(f" k {k:.6f} area / elastica {a / target:.7f} -> {k_new:.6f} (newton {info['nit']}, |g| {info['grad']:.1e})", flush=True)
        if abs(k_new / k - 1) < 1e-6:
            break
        k = k_new
    return float(k_new), k_wide


def k_scan(n, method, ks, Z=Z_LIFT):
    """D* / D of the mesh in equilibrium read as the runs' is: the areas of full_statics at the scan's two rigidities
    ks, each from the infinitely wide mesh's equilibrium as the run starts, and the rigidity between them at which
    the area is the heavy elastica's.  (k_statics's root, reached from one equilibrium to the next, lies up to
    0.08 % from it on the 1 cm mesh: the area against the rigidity is not smooth at that level.)"""
    target = GT.elastica(Z=Z)[1]
    a = [full_statics(n, k, method, Z)[0] / target for k in ks]
    assert min(a) <= 1 <= max(a), f"the scan {ks} does not reach the elastica's area: {a}"
    return float(np.exp(np.interp(0.0, np.log(a), np.log(ks)))), a


def check(n=12):
    """The energies against MuJoCo's own passive forces and rows, on a random shape of a small patch."""
    import torch
    rng = np.random.default_rng(0)
    for method in METHODS:
        dx = C.RAG_SIDE / 60
        pts, tris, quad, stencil, edge, m = _patch(n, 6, dx, method)
        d = mujoco.MjData(m)
        q, v = mjcloth.vertex_dofs(m, len(pts))
        disp = rng.normal(0, 0.02 * dx, (len(pts), 3)) + np.array([0, 0, 1.0]) * 0.3 * dx * np.sin(pts[:, :1] / dx)
        d.qpos[q.ravel()] = disp.ravel()
        mujoco.mj_forward(m, d)
        f_mj = (d.qfrc_spring if hasattr(d, "qfrc_spring") else d.qfrc_passive)[v.ravel()].reshape(-1, 3)
        t2 = pts[tris][:, :, :2]
        Dm = np.stack([t2[:, 1] - t2[:, 0], t2[:, 2] - t2[:, 0]], 2)
        T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)    # noqa: E731
        pa = dict(quad=torch.tensor(quad.astype(np.int64)), stencil=T(stencil), tris=torch.tensor(tris.astype(np.int64)),
                  DmI=T(np.linalg.inv(Dm)), A0=T(0.5 * np.abs(np.linalg.det(Dm))), edge=torch.tensor(edge.astype(np.int64)),
                  L0=T(np.linalg.norm(pts[edge[:, 1]] - pts[edge[:, 0]], axis=1)))
        X = T(pts + disp).requires_grad_(True)
        m_v = float(mjcloth.vertex_mass(m)[0])
        if method == "membrane":
            energies(X, pa, 1.0, method, m_v, 0.02).backward()
            f = -X.grad.numpy()
            print(f"{method}: elastic force, mine against MuJoCo's qfrc_spring: max |diff| / max |f| = "
                  f"{np.abs(f - f_mj).max() / np.abs(f_mj).max():.2e}")
        else:
            (energies(X, pa, 1.0, method, m_v, 0.02) - _integral(lambda s: row_force(s, 0.02, 1.0 / m_v),
             (X[pa["edge"][:, 1]] - X[pa["edge"][:, 0]]).norm(dim=1) - pa["L0"]).sum()).backward()
            f = -X.grad.numpy()
            print(f"{method}: bending force, mine against MuJoCo's qfrc_spring: max |diff| / max |f| = "
                  f"{np.abs(f - f_mj).max() / np.abs(f_mj).max():.2e}")
            r = d.efc_pos[:d.ne]
            KB = np.asarray(d.efc_KBIP).reshape(-1, 4)[:d.ne]
            fac = 1 + m.opt.timestep * KB[:, 1] + m.opt.timestep**2 * KB[:, 0] * KB[:, 2]
            law = row_force(r, 0.02, 1.0 / m_v)
            got = KB[:, 0] * KB[:, 2] * r / (d.efc_R[:d.ne] * fac)
            print(f"{method}: the rows' force law K d r / R against row_force: max rel diff = "
                  f"{np.abs(got / law - 1)[np.abs(r) > 1e-9].max():.2e} ({d.ne} rows)")


def tag(method, n, k, engine="mjw"):
    return f"{method}_n{n}_k{k:g}" + ("" if engine == "mjw" else f"_{engine}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "theory", "check", "starts"])
    ap.add_argument("--method", default="membrane", choices=METHODS)
    ap.add_argument("--engine", default="mjw", choices=["mjw", "mj"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--k", type=float, default=1.5)
    ap.add_argument("--ks", default=None, help="several k, comma separated")
    ap.add_argument("--Z", type=float, default=Z_LIFT)
    ap.add_argument("--solver", default=None, choices=["CG", "Newton"],
                    help="MuJoCo's constraint solver (Newton by default; MJWarp's Newton fails at 5 and 6.67 mm, see run)")
    ap.add_argument("--iterations", type=int, default=None, help="the solver's iterations, with --solver")
    ap.add_argument("--rest", type=float, default=None, help="seconds at rest from the wide start (0.8 by default)")
    ap.add_argument("--start", default="fall", choices=["fall", "wide"],
                    help="wide: from the infinitely wide mesh's equilibrium (wide_start), 200 steps of 4 ms")
    a = ap.parse_args()
    if a.iterations:
        ITERATIONS = a.iterations
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "check":
        check()
    elif a.what == "starts":                                  # wide_start for the runs, where torch is
        for k in map(float, a.ks.split(",")):
            np.save(OUT / f"start_{tag(a.method, a.n, k)}.npy", wide_start(a.n, k, a.method))
            print("start", tag(a.method, a.n, k), flush=True)
    elif a.what == "theory":
        t0 = time.time()
        ks = sorted(map(float, a.ks.split(",")))
        k, areas = k_scan(a.n, a.method, ks, a.Z)
        k_wide = k_statics(a.n, a.method, a.Z, full=False)[1]
        (OUT / f"theory_{a.method}_n{a.n}.json").write_text(json.dumps(dict(method=a.method, n=a.n, Z=a.Z, k=k, ks=ks,
                                                                           area_over_elastica=areas, k_wide=k_wide)))
        print(f"{a.method} n {a.n} Z {a.Z * 1e3:.4f} mm: D*/D {k:.5f} from the scan {ks}, infinitely wide {k_wide:.5f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    else:
        if a.engine == "mjw":
            import warp as wp
            wp.config.quiet = True
        for k in (map(float, a.ks.split(",")) if a.ks else [a.k]):
            name = tag(a.method, a.n, k, a.engine)
            if (OUT / f"{name}.json").exists():
                continue
            if a.start == "wide":
                p = OUT / f"start_{tag(a.method, a.n, k)}.npy"
                warm = dict(WARM, phases=((WARM["phases"][0][0], a.rest),)) if a.rest else WARM
                rec, info = run(a.n, k, a.method, a.engine, start=np.load(p) if p.exists() else wide_start(a.n, k, a.method),
                                solver=a.solver, **warm)
            else:
                rec, info = run(a.n, k, a.method, a.engine, solver=a.solver)
            (OUT / f"{name}.json").write_text(json.dumps(info, indent=1))      # the positions (rec) are not kept
            print(name, json.dumps({kk: vv for kk, vv in info.items() if kk != "trace"}), flush=True)

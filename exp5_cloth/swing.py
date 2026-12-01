"""Speed against accuracy on the hanging sheet: each simulator against the model's most accurate solution.

The model is the pilot's hanging sheet (hang.py): W x L = 20 x 40 cm, its top edge held (w = 0, free to
rotate), gravity along the sheet, rho_A, bending rigidity D, membrane stiffness Y, nu = 0; no air and no
material damping.  The reference is the model itself, solved as accurately as it can be (the ground
truth, GT), and the error is each simulator's against it.

  GT      the out-of-plane linear modes of the continuum sheet under its own weight: bending energy
          D/2 int (w_xx^2 + w_ss^2 + 2 w_xs^2), the tension's geometric energy 1/2 int N w_s^2 / (1 + N / Y),
          N = rho_A g s the tension at the height s above the free bottom edge (the 1 + N / Y: the stretched
          sheet is that much longer), kinetic rho_A/2 int w_t^2; w = 0 on the top edge, the other edges
          free.  Ritz on tensor-product B-splines of degree DEGREE, GT_CELLS cells across and along, graded
          toward the edges (Chebyshev spacing: the bending layers, (D / rho_A g)^(1/3) = 1.5 cm at the bottom
          edge, sqrt(D / rho_A g L) = 3 mm at the held one).  The motion is the sum of its modes below
          F_START, each one's undamped oscillation exact in time.
  start   at rest in the hanging equilibrium, at a velocity: a strike (start_velocity: a swing and a twist,
          growing from the held edge) projected, in the masses, on the GT's modes below F_START (in the gap
          between the modes at 2.36 and 2.81 Hz: the seven lowest, two swings, two twists and three that
          bend across).  The projection is exact in the GT; each simulator takes its value at its own
          vertices.
  error   the out-of-plane displacement at POINTS, material points on a 5 x 8 lattice over the sheet (the
          held edge left out), every READ s over DURATION (3 periods of the first swing):
          sqrt(sum |u - u_GT|^2 / sum |u_GT|^2) over the points and the reads.

  python swing.py --gt                  # the GT, and its convergence in GT_CELLS
  python swing.py --count               # the number of tasks
  python swing.py --task K [K ...]      # tasks by index, in turn, into results/swing
  python swing.py --point METHOD N K    # one task; METHOD mj_membrane or mj_edge: MuJoCo (float64) on the CPU
  python swing.py --precision N K       # MJWarp (float32) against MuJoCo (float64), the elastic membrane
  python swing.py --solvers METHOD N K  # an MJWarp method by its two solvers, CG and Newton
"""

import argparse
import functools
import json

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import eigh
from scipy.sparse import coo_matrix

import common as C
import hang

L, W = hang.L, hang.W
DEGREE = 5
GT_CELLS, GT_COARSE = (12, 40), (8, 28)           # spline cells across, along
F_START = 2.6                                     # Hz, the start's modes: those below
DURATION, READ = 3.16, 4e-3                       # s: three periods of the first swing; a read every 4 ms
V_PEAK = 6e-3                                     # m/s, the start's largest speed: ~1 mm, linear
OUT = C.RESULTS / "swing"


# ---- the start and the points ----------------------------------------------------------------

def _shape(X):
    xi, depth = (X[:, 0] - W / 2) / (W / 2), 1 - X[:, 1] / L
    return depth ** 2 * (1.0 + 0.6 * xi)


def start_velocity(X):
    """V0, out of the plane, at the material points X (n, 2: across from 0 to W, the height s above the bottom
    edge): a swing and a twist about the vertical (the 0.6 xi term), each growing as the square of the depth
    below the held edge; its largest speed V_PEAK (at a bottom corner)."""
    return _shape(X) * V_PEAK / _shape(np.array([[W, 0.0]]))[0]


def points():
    """The material points: a 5 x 8 lattice, the free edges included, the held edge left out (m)."""
    g = [np.linspace(0, W, 5), L * np.arange(8) / 8]
    return np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 2)


def times():
    return READ * np.arange(1, int(round(DURATION / READ)) + 1)


def error(u, u_gt):
    """sqrt(sum |u - u_GT|^2 / sum |u_GT|^2) over the reads and points; u (reads, points)."""
    return float(np.sqrt(np.sum((u - u_gt) ** 2) / np.sum(u_gt ** 2)))


# ---- the GT ---------------------------------------------------------------------------------

def _splines(length, cells):
    """The B-splines of degree DEGREE on `cells` cells of [0, length], Chebyshev-spaced, and Gauss points and
    weights on every cell."""
    breaks = 0.5 * length * (1 - np.cos(np.pi * np.arange(cells + 1) / cells))
    knots = np.r_[[0.0] * DEGREE, breaks, [length] * DEGREE]
    basis = BSpline(knots, np.eye(len(knots) - DEGREE - 1), DEGREE)
    g, wg = np.polynomial.legendre.leggauss(DEGREE + 3)
    half = 0.5 * np.diff(breaks)
    x = (breaks[:-1] + half)[:, None] + half[:, None] * g
    return basis, x.ravel(), (half[:, None] * wg).ravel()


class GroundTruth:
    """The continuum sheet's modes below F_START (Ritz on B-splines, `cells` across and along), the start (the
    strike projected on them) and the motion."""

    def __init__(self, cells=GT_CELLS, stretch=True):
        (self.bx, x, wx), (self.bs, s, ws) = _splines(W, cells[0]), _splines(L, cells[1])
        Bx = [self.bx.derivative(k)(x) if k else self.bx(x) for k in range(3)]
        Bs = [(self.bs.derivative(k)(s) if k else self.bs(s))[:, :-1] for k in range(3)]   # w = 0 at s = L

        def gram(B, w, a, b):
            return (B[a] * w[:, None]).T @ B[b]
        N = C.RHO_A * C.G * s
        geometric = gram(Bs, ws * N / (1 + N / C.Y0 if stretch else 1.0), 1, 1)
        K = C.D0 * (np.kron(gram(Bx, wx, 2, 2), gram(Bs, ws, 0, 0)) + np.kron(gram(Bx, wx, 0, 0), gram(Bs, ws, 2, 2))
                    + 2 * np.kron(gram(Bx, wx, 1, 1), gram(Bs, ws, 1, 1))) + np.kron(gram(Bx, wx, 0, 0), geometric)
        M = C.RHO_A * np.kron(gram(Bx, wx, 0, 0), gram(Bs, ws, 0, 0))
        w2, phi = eigh(K, M, subset_by_value=[0, (2 * np.pi * 3 * F_START) ** 2])
        f = np.sqrt(w2) / (2 * np.pi)
        keep = np.flatnonzero(f < F_START)
        self.f, self.f_next = f[keep], float(f[len(keep)])           # f_next: the first mode left out
        self.w = 2 * np.pi * self.f
        self.phi = phi[:, keep].reshape(Bx[0].shape[1], Bs[0].shape[1], len(keep))
        on_grid = np.einsum("xi,sj,ijm->xsm", Bx[0], Bs[0], self.phi)
        v = start_velocity(np.stack(np.meshgrid(x, s, indexing="ij"), -1).reshape(-1, 2)).reshape(len(x), len(s))
        self.qdot0 = C.RHO_A * np.einsum("xsm,x,s,xs->m", on_grid, wx, ws, v)     # the strike's projection
        self.parity = np.einsum("xsm,x,s,xsm->m", on_grid, wx, ws, on_grid[::-1]) * C.RHO_A   # +1 even across, -1 odd
        self.phi_points = self.at(points())
        self.cells = cells

    def at(self, P):
        """The modes at the material points P (n, 2): (points, modes)."""
        return np.einsum("pi,pj,ijm->pm", self.bx(P[:, 0]), self.bs(P[:, 1])[:, :-1], self.phi)

    def start(self, P):
        """The start's out-of-plane velocity at the material points P (n, 2)."""
        return self.at(P) @ self.qdot0

    def displacement(self, t):
        """u (reads, points) at the times t."""
        return np.sin(np.outer(t, self.w)) * (self.qdot0 / self.w) @ self.phi_points.T


def gt_check():
    """The GT on GT_COARSE and on GT_CELLS: their frequencies and the coarser's motion against the GT's; the
    chain's first swing; what the stretch and the strike's projection do."""
    t = times()
    lo, gt = GroundTruth(GT_COARSE), GroundTruth()
    for g in (lo, gt):
        print(f"cells {g.cells}: f {np.round(g.f, 5)} (next {g.f_next:.3f})", flush=True)
    print("even (+1) or odd (-1) across:", np.round(gt.parity, 3))
    print("the start's amplitude in each mode, qdot0 / w, relative:", np.round(gt.qdot0 / gt.w / np.abs(gt.qdot0 / gt.w).max(), 4))
    print(f"frequencies, {GT_COARSE} against {GT_CELLS}: largest difference {np.abs(lo.f / gt.f - 1).max():.1e}")
    print(f"the motion at the points, {GT_COARSE} against {GT_CELLS}: {error(lo.displacement(t), gt.displacement(t)):.1e}")
    print(f"first swing {gt.f[0]:.5f} Hz; the hanging chain's {hang.omega_continuum(0) / 2 / np.pi:.5f} Hz")
    rigid = GroundTruth(stretch=False)
    print(f"without the stretch (Y infinite): frequencies higher by up to {np.abs(rigid.f / gt.f - 1).max():.1e}, "
          f"the motion differs by {error(rigid.displacement(t), gt.displacement(t)):.1e}")
    P = points()
    v, vp = start_velocity(P), gt.start(P)
    print(f"the strike at the points against its projection: {np.linalg.norm(v - vp) / np.linalg.norm(v):.3f}; "
          f"largest displacement {np.abs(gt.displacement(t)).max() * 1e3:.2f} mm")
    return gt


# ---- the simulators ---------------------------------------------------------------------------
#
# Each runs the alternating mesh with n cells along L (hang.py's), renormalized by the pilot's theory,
# nothing fitted: the bending by the strip's counterterm at the same cell (strip_cells), D* = D S for
# MuJoCo (strip_S, with the run's own vertex masses), kappa* = (D / 2) / S_D for Genesis; no damping
# parameter (beta = 0; Genesis has none); the edge equalities' solref time constant by mjw_hang's static
# law (edge_tau).  The MuJoCo methods come with flexcomp's equal vertex masses and, "_lumped", with the
# mass counterterm: every vertex a third of its triangles' masses, as libuipc lumps.  Each first settles under its
# weight, then starts from there at the GT's start velocity at its own vertices, and is read at POINTS by
# P1 interpolation on its own triangles, from its settled state.  The time is the wall time of the loop
# of steps and reads (drive), after WARMUP steps; a run slower than CUT_SPEED of real time is cut, in the
# run's first CUT_SIM s or, if twice slower still, at a probe of PROBE steps before MuJoCo's settle; one that raises is
# recorded as failed.  Every row has the GPU's name, the other processes computing on it (gpu_others)
# and the machine's load.

METHODS = ("mjw_membrane", "mjw_membrane_lumped", "mjw_edge", "mjw_edge_lumped", "gs_ipc")
SOLVER = {"membrane": "CG", "edge": "Newton"}     # MJWarp's: each stretch by the faster of the two (solver_check)
CELLS = (5, 8, 10, 16, 20, 32, 40, 64, 80)        # along L: dx = 80 to 5 mm
HS = (4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4)             # s
STRETCH = C.RHO_A * C.G * L / (2 * C.Y0)          # the continuum sheet's stretch under its weight, 2.9e-4
CUT_SIM, CUT_WALL, CUT_SPEED, WARMUP = 0.1, 10.0, 0.01, 10
PROBE = 5                                        # steps timed before MuJoCo's settle: cut there if below CUT_SPEED / 2
SETTLE, RATE = 1.0, 20.0                          # s under a joint damping of RATE (1/s) times the vertex mass
STILL, REST_MAX = 1e-6, 40.0                      # m/s: at rest when no vertex drifts faster; s, the longest wait


def tasks():
    """(method, n, k): n cells along L, k indexing HS."""
    return [(method, n, k) for method in METHODS for n in CELLS for k in range(len(HS))]


def sheet(n):
    """The mesh with n cells along L (points (N, 3) in [0, W] x [0, L], triangles), its held vertices (the top
    row) and the (points x vertices) matrix of P1 interpolation at POINTS."""
    import meshes
    pts, tris = meshes.make("alternating", W, L, max(1, int(round(W * n / L))), n)
    return pts, tris, pts[:, 1] >= L - 1e-12, p1_interpolation(pts[:, :2], tris, points())


def p1_interpolation(X, tris, P):
    """The (points x vertices) matrix of P1 interpolation at P on the triangles of (X (n, 2), tris): each point
    in the triangle whose smallest barycentric coordinate is largest (inside, or the nearest on an edge)."""
    Ainv = np.linalg.inv(np.concatenate([np.ones((len(tris), 3, 1)), X[tris]], 2))     # lambda = [1, x] @ Ainv
    lam = np.einsum("pk,tkj->ptj", np.concatenate([np.ones((len(P), 1)), P], 1), Ainv)
    t = np.argmax(lam.min(2), 1)
    rows = np.repeat(np.arange(len(P)), 3)
    return coo_matrix((lam[np.arange(len(P)), t].ravel(), (rows, tris[t].ravel())), shape=(len(P), len(X))).tocsr()


def strip_cells(n):
    """The cells on the pilot's strip (10 cm) that have the sheet's dx.  A sheet coarser than 25 mm takes the
    strip's coarsest mesh with two cells across its 4 cm, 4 cells: on fewer the strip's mode is the mesh's."""
    assert n <= 16 or n % 4 == 0, "no strip of whole cells at this dx"
    return max(4, n // 4)


def cloth(pts, tris, held, lumped, **kw):
    """mjcloth's flex of the sheet or the strip (rho_A, nu; the vertices `held` pinned), with flexcomp's equal
    vertex masses or, `lumped`, every free vertex's mass a third of its triangles' (rho_A area / 3 from each:
    the held vertices' share is on the world).  mj_setConst then rebuilds what MuJoCo derives from the masses:
    the dofs' masses and inverse weights and the edge rows' (the mean inverse mass of an edge's two ends)."""
    import mujoco
    import genesis_ipc_linear as GL
    import mjcloth
    m = mjcloth.build(pts, tris, rho_a=C.RHO_A, nu=C.NU, pins=np.flatnonzero(held), **kw)
    if lumped:
        body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
        m.body_mass[body[~held]] = GL.vertex_masses(pts, tris, C.RHO_A)[~held]
        mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


@functools.lru_cache(None)
def strip_S(n, lumped):
    """The bending counterterm D* / D of MuJoCo on the pilot's strip with n cells (alternating mesh), by
    strip_theory.S's eigenproblem: (omega_continuum / omega_mesh)^2, omega_mesh the first mode of MuJoCo's
    bending stiffness (constant: linear.stiffness) with the vertex masses, equal or lumped (cloth)."""
    import mujoco
    import linear
    import mjcloth
    import strip
    pts, tris, dx = strip.mesh("alternating", n)
    t_, E = C.thickness_and_E(C.D0)
    m = cloth(pts, tris, pts[:, 0] <= 1e-12, lumped, E=E, t=t_, integrator="Euler", elastic2d="bend",
              area=(strip.L + dx) * strip.W)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    free = q[:, 2] >= 0
    w, _ = linear.modes(linear.stiffness(m, d, q[free, 2]), mjcloth.vertex_mass(m)[free], k=1)
    return float((strip.omega_continuum() / w[0]) ** 2)


def edge_tau(n, lumped):
    """The edge equalities' solref time constant at which the sheet stretches by STRETCH under its weight, as
    the continuum membrane of stiffness Y does: mjw_hang's static law (every edge a spring of its soft
    equality, mjw_hang.edge_tension, with MuJoCo's vertex masses and the rows' inverse weights) on this
    sheet's mesh.  At this stretch an edge's residual is far inside solimp's width, the springs are linear
    and the stretch goes as tau^2: one linear solve of the truss at tau = 1 s."""
    import mjcloth
    import mjw_hang
    from scipy.sparse.linalg import spsolve
    pts, tris, held, _ = sheet(n)
    t_, E = C.thickness_and_E(C.D0)
    m = cloth(pts, tris, held, lumped, E=E, t=t_, integrator="discrete", elastic2d="bend", edge_equality=True)
    rows = m.flexedge_invweight0 > 0                 # an edge between two held vertices has no row
    ends = m.flex_edge[rows]
    r = 1e-9
    k = mjw_hang.edge_tension(r, 1.0, m.flexedge_invweight0[rows], m.eq_solimp[0]) / r
    along = (pts[ends[:, 1], :2] - pts[ends[:, 0], :2]) / m.flexedge_length0[rows, None]
    # an edge's 4 x 4 block on (end, axis): k (+-1) along along^T
    block = k[:, None, None, None, None] * np.array([[1, -1], [-1, 1]])[None, :, None, :, None] \
        * along[:, None, :, None, None] * along[:, None, None, None, :]
    dof = 2 * ends[:, :, None] + np.arange(2)
    K = coo_matrix((block.ravel(), (np.broadcast_to(dof[:, :, :, None, None], block.shape).ravel(),
                                    np.broadcast_to(dof[:, None, None, :, :], block.shape).ravel())),
                   shape=(2 * len(pts), 2 * len(pts))).tocsr()
    load = np.zeros((len(pts), 2))
    load[:, 1] = -mjcloth.vertex_mass(m) * C.G
    free = np.repeat(~held, 2)
    sag = np.zeros(2 * len(pts))
    sag[free] = spsolve(K[free][:, free].tocsc(), load.ravel()[free])
    return float(np.sqrt(STRETCH / (-sag[1::2][pts[:, 1] <= 1e-12].mean() / L)))


def drive(step, disp, h, sync, W):
    """Step from the start to DURATION, reading the out-of-plane displacement at POINTS by W (torch, points x
    the entries of disp()) every READ (at the first step at or past each).  (t, u (reads, points), wall s of
    the loop, simulated s, cut): cut if the first CUT_SIM s run slower than CUT_SPEED of real time."""
    import time
    import torch
    n = int(round(DURATION / h))
    at = np.unique(np.minimum(np.ceil(times() / h - 1e-9).astype(int), n))
    U = torch.empty((len(at), W.shape[0]), dtype=W.dtype, device=W.device)
    W @ disp()                                   # the first product loads the device's linear algebra
    sync()
    t0 = time.perf_counter()
    j, checked = 0, False
    for s in range(1, n + 1):
        step()
        if j < len(at) and s == at[j]:
            U[j] = W @ disp()
            j += 1
        if not checked:
            wall = time.perf_counter() - t0
            if s * h >= CUT_SIM - 1e-12:
                sync()
                wall, checked = time.perf_counter() - t0, True
                if s * h / wall < CUT_SPEED:
                    return None, None, wall, s * h, True
            elif wall > CUT_WALL:
                return None, None, wall, s * h, True
    sync()
    wall = time.perf_counter() - t0
    return at * h, U.double().cpu().numpy(), wall, n * h, False


def mujoco_run(method, n, k, gt, solver=None):
    """(row, t, u) of one MuJoCo point, flex with `discrete`: "mjw", stepped by MJWarp (float32, one step captured
    as a CUDA graph), or "mj", by MuJoCo (float64, the check of MJWarp's precision); "membrane", the elastic
    membrane (elastic2d "both"), or "edge", edge equalities for the stretch (elastic2d "bend"); "_lumped", the
    vertex masses lumped by area (cloth).  The sheet is centred on the world's origin: MJWarp's round-off
    grows with the distance from it.  solver: "CG" or "Newton", SOLVER's for the stretch if None."""
    import time
    import mujoco
    import torch
    import mjcloth
    from mjw_hang import Engine
    engine, stretch, lumped = (method.split("_") + [""])[:3]
    h = HS[k]
    pts, tris, held, Wp = sheet(n)
    S = strip_S(strip_cells(n), bool(lumped))
    t_, E = C.thickness_and_E(C.D0 * S)
    row = {"h_s": h, "D_ratio": S, "masses": "area-lumped" if lumped else "equal", "n_nodes": int((~held).sum()),
           "precision": "float32 (MJWarp)" if engine == "mjw" else "float64 (MuJoCo)"}
    sync = lambda: None                                          # noqa: E731
    if engine == "mjw":
        import warp as wp
        sync, row["device"] = wp.synchronize, str(wp.get_device())
    if stretch == "edge":
        # the stiffest `discrete` allows is 2 h: below it, refsafe raises the time constant to that
        row["tau_physical_s"] = edge_tau(n, bool(lumped))
        row["tau_s"] = max(row["tau_physical_s"], 2 * h)
        kw = dict(elastic2d="bend", edge_equality=True, edge_solref=(row["tau_s"], 1.0))
    else:
        kw = dict(elastic2d="both")
    row["solver"] = solver or SOLVER[stretch]
    m = cloth(pts - np.array([W / 2, L / 2, 0]), tris, held, bool(lumped), E=E, t=t_, h=h, integrator="discrete",
              gravity=(0, -C.G, 0), extra_option=f'solver="{row["solver"]}"', **kw)
    q, v = mjcloth.vertex_dofs(m, len(pts))

    def fresh(damping, qpos=None):
        """An engine on the model with this joint damping.  `discrete` keeps a factor of its metric with the
        damping in it, which mj_setConst rebuilds; mj_setConst leaves the data at qpos0, so qpos goes in after."""
        m.dof_damping[:] = damping
        d = mujoco.MjData(m)
        mujoco.mj_setConst(m, d)
        if qpos is not None:
            d.qpos[:] = qpos
        return Engine(engine, m, d)
    # settle: under a joint damping, then with it off (a joint damping stiffens the equalities' rows) until still
    chunk = max(50, int(round(0.2 / h)))
    e = fresh(RATE * mjcloth.vertex_mass(m).max())
    e.steps(1)                                                   # compiles
    e.steps(1)                                                   # records the graph
    sync()
    t0 = time.perf_counter()
    for _ in range(PROBE):
        e.steps(1)
    sync()
    wall = time.perf_counter() - t0
    if PROBE * h / wall < CUT_SPEED / 2:                         # too slow to settle, let alone to run: the first steps
        # from the flat sheet cost up to twice the settled run's, so only a run twice too slow is cut here
        return row | {"wall_s": wall, "sim_s": PROBE * h, "cut": True, "cut_at": "the probe before the settle"}, None, None
    for _ in range(int(np.ceil(SETTLE / (chunk * h)))):
        e.steps(chunk)
    e = fresh(0.0, e.qpos())
    qpos, rest = e.qpos(), 0.0
    while True:
        e.steps(chunk)
        rest += chunk * h
        before, qpos = qpos, e.qpos()
        drift = float(np.abs(qpos - before).max()) / (chunk * h)
        if drift < STILL or rest >= REST_MAX:
            break
    bottom = pts[:, 1] <= 1e-12
    row |= {"stretch": float(-qpos[q[bottom, 1]].mean() / L), "rest_s": rest, "drift_m_s": drift}
    qvel = np.zeros(m.nv)
    qvel[v[~held, 2]] = gt.start(pts[~held, :2])
    Wq = np.zeros((Wp.shape[0], m.nq))                           # the points' interpolation, on qpos
    Wq[:, q[~held, 2]] = Wp.toarray()[:, ~held]

    def start():
        if engine == "mjw":
            e.dw.qpos.assign(qpos[None].astype(np.float32))
        else:
            e.d.qpos[:] = qpos
        e.set_qvel(qvel)
    start()
    for _ in range(WARMUP + 2):                                  # the first compiles, the second records the graph
        e.steps(1)
    start()
    if engine == "mjw":
        qpos_t = wp.to_torch(e.dw.qpos)
        W_t = torch.as_tensor(Wq, dtype=torch.float32, device=qpos_t.device)
        t, u, wall, sim_s, cut = drive(lambda: e.steps(1), lambda: qpos_t[0], h, sync, W_t)
    else:
        qpos_t = torch.from_numpy(e.d.qpos)
        t, u, wall, sim_s, cut = drive(lambda: e.steps(1), lambda: qpos_t, h, sync, torch.from_numpy(Wq))
    return row | {"wall_s": wall, "sim_s": sim_s, "cut": cut}, t, u


def ipc_run(n, k, gt):
    """(row, t, u) of one point of Genesis's FEM cloth through libuipc (genesis_ipc_cloth: float64, the pilot's
    tolerances G.TOL, stretch and shear both physical).  It settles as genesis_ipc_hang does, by backward Euler
    at a step of 1 s; libuipc then builds the sheet at the settled positions with the start's velocity."""
    import torch
    import genesis_ipc_cloth as G
    import genesis_ipc_hang as GH
    import genesis_ipc_strip as GS
    import strip
    h = HS[k]
    pts, tris, held, Wp = sheet(n)
    assert np.array_equal(GH.mesh("alternating", n)[0], pts)
    ratio = (strip.omega_continuum() / GS.predicted("alternating", strip_cells(n), h)["omega_s"]) ** 2    # 1 / S_D
    pos, _, info = GH.settle("alternating", n)
    pos = pos.copy()
    pos[:, 2] = 0.0
    vel = np.zeros_like(pts)
    vel[~held, 2] = gt.start(pts[~held, :2])
    mat = G.material(C.D0 * ratio, C.Y0, C.RHO_A, membrane="exact")
    scene, ent, _ = G.build(pts, tris, h, mat, held, velocity=vel, position=pos, gravity=(0, -C.G, 0))
    try:
        z = lambda: ent.get_verts_pos().reshape(-1, 3)[:, 2]     # noqa: E731
        W_t = torch.as_tensor(Wp.toarray(), dtype=torch.float64, device=z().device)
        for _ in range(WARMUP):
            scene.step()
        scene.reset()                                            # back to the world's frame 0
        t, u, wall, sim_s, cut = drive(scene.step, z, h, torch.cuda.synchronize, W_t)
    finally:
        G.release(scene)
    bottom = pts[:, 1] <= 1e-12
    row = {"h_s": h, "kappa_ratio": ratio, "n_nodes": int((~held).sum()), "precision": "float64 (Genesis)",
           "stretch": float((pts[bottom, 1] - pos[bottom, 1]).mean() / L), "settle": info, "tolerances": G.TOL}
    return row | {"wall_s": wall, "sim_s": sim_s, "cut": cut}, t, u


def gpu_others():
    """The number of other processes computing on the GPU (nvidia-smi): a timed run wants none."""
    import os
    import subprocess
    pids = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.split()
    return sum(int(pid) != os.getpid() for pid in pids)


def run_point(task, gt=None, save=True, solver=None):
    """One (method, n, k): run it, score it against the GT, save it.  solver: MJWarp's, in place of SOLVER's."""
    import os
    import socket
    import time
    method, n, k = task
    out = OUT / f"{method}_{n}cells_{k}.json"
    if save and out.exists():
        return json.loads(out.read_text()), None
    gt = gt or GroundTruth()
    on_gpu = not method.startswith("mj_")
    others = gpu_others() if on_gpu else 0
    t0 = time.time()
    row, t, u = ipc_run(n, k, gt) if method == "gs_ipc" else mujoco_run(method, n, k, gt, solver)
    row = {"method": method, "cells": n, "k": k, "dx": L / n, **row}
    if not row["cut"]:
        row["speed"] = row["sim_s"] / row["wall_s"]
        row["error"] = error(u, gt.displacement(t)) if np.all(np.isfinite(u)) else float("nan")
    row["seconds_total"] = time.time() - t0
    row |= {"started_unix": t0, "pid": os.getpid(), "node": socket.gethostname(), "load_1min": os.getloadavg()[0]}
    if on_gpu:
        import torch
        row["gpu"] = torch.cuda.get_device_name()
        row["gpu_others"] = max(others, gpu_others())            # other processes on the GPU, before or after
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(row, indent=1, default=float))
    print(out.name, "cut" if row["cut"] else f"error {row['error']:.4g}, speed {row['speed']:.3g}", flush=True)
    return row, u


def precision_check(n, k):
    """MJWarp (float32) against MuJoCo (float64) on one model, the elastic membrane: each one's error against
    the GT and the two motions against each other."""
    gt = GroundTruth()
    (mj, u_mj), (mjw, u_mjw) = (run_point((f"{e}_membrane", n, k), gt, save=False) for e in ("mj", "mjw"))
    rec = {"cells": n, "k": k, "h_s": HS[k], "error_mj": mj["error"], "error_mjw": mjw["error"],
           "mjw_against_mj": error(u_mjw, u_mj), "stretch_mj": mj["stretch"], "stretch_mjw": mjw["stretch"],
           "device_mjw": mjw["device"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"check_precision_{n}cells_{k}.json").write_text(json.dumps(rec, indent=1))
    print(rec)


def solver_check(method, n, k):
    """An MJWarp method by its two solvers, CG and Newton (MuJoCo's default): each one's error and speed."""
    stretch = method.split("_")[1]
    gt = GroundTruth()
    rec = {"method": method, "cells": n, "k": k, "h_s": HS[k], "benchmark": SOLVER[stretch]}
    for solver in ("CG", "Newton"):
        try:
            row, _ = run_point((method, n, k), gt, save=False, solver=solver)
            rec |= {f"error_{solver}": row.get("error"), f"speed_{solver}": row.get("speed"), f"cut_{solver}": row["cut"],
                    "gpu_others": row["gpu_others"], "node": row["node"]}
        except Exception as err:                 # Newton's Cholesky on 64 and 80 cells
            rec[f"failed_{solver}"] = f"{type(err).__name__}: {str(err)[:300]}"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"check_solver_{method}_{n}cells_{k}.json").write_text(json.dumps(rec, indent=1))
    print(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", action="store_true")
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--task", type=int, nargs="+", help="task indices, run in turn")
    ap.add_argument("--point", nargs=3, help="METHOD N K")
    ap.add_argument("--precision", nargs=2, type=int, help="N K: MJWarp against MuJoCo")
    ap.add_argument("--solvers", nargs=3, help="METHOD N K: an MJWarp method by CG and by Newton")
    args = ap.parse_args()
    if args.gt:
        gt_check()
        return
    if args.count:
        print(len(tasks()))
        return
    if args.precision:
        precision_check(*args.precision)
        return
    if args.solvers:
        solver_check(args.solvers[0], int(args.solvers[1]), int(args.solvers[2]))
        return
    gt = GroundTruth()
    todo = [(args.point[0], int(args.point[1]), int(args.point[2]))] if args.point else [tasks()[i] for i in args.task]
    for task in todo:
        try:
            run_point(task, gt)
        except Exception as err:                 # recorded, as a run that the engine does not do
            method, n, k = task
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / f"{method}_{n}cells_{k}.json").write_text(json.dumps(
                {"method": method, "cells": n, "k": k, "failed": f"{type(err).__name__}: {str(err)[:500]}"}, indent=1))
            print(task, "failed:", type(err).__name__, str(err)[:200], flush=True)


if __name__ == "__main__":
    main()

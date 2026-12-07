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

  python runs/swing.py --gt                  # the GT, and its convergence in GT_CELLS
  python runs/swing.py --modes               # Genesis's sheet as a linear model, one kappa and by edge: its modes
                                             # against the GT's, results/swing/check_modes.json
  python runs/swing.py --count               # the number of tasks
  python runs/swing.py --task K [K ...]      # tasks by index, in turn, into results/swing
  python runs/swing.py --point METHOD N K    # one task; METHOD mj_membrane or mj_edge: MuJoCo (float64) on the CPU
  python runs/swing.py --precision N K [STEM]   # MJWarp (float32) against MuJoCo (float64): the elastic membrane, or
                                             # STEM = euler_lumped, trilinear_lumped, ...
  python runs/swing.py --solvers METHOD N K  # an MJWarp method by its two solvers, CG and Newton
  python runs/swing.py --point METHOD N 0 --step 20 --out results/gpu_compare/l40s   # one point at a step of its own,
                                             # as the runs that compared the L40S with the RTX PRO 6000 (NOTES)
"""

import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import eigh
from scipy.sparse import coo_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import hang  # noqa: E402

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
# parameter (beta = 0; Genesis has none); the edge equalities' solref time constant by MuJoCo's static
# law (edge_tau).  The MuJoCo methods have the mass counterterm ("_lumped"): every vertex a third of its
# triangles' masses, as libuipc lumps (without it, a method's name without "_lumped", flexcomp's equal masses).
# Euler runs at fractions of its own stability limit, the lattice (dof="trilinear") with its own D*.  Each first settles under its
# weight, then starts from there at the GT's start velocity at its own vertices, and is read at POINTS by
# P1 interpolation on its own triangles, from its settled state.  The time is the wall time of the loop
# of steps and reads (drive), after WARMUP steps; a run slower than CUT_SPEED of real time is cut, in the
# run's first CUT_SIM s or, if twice slower still, at a probe of PROBE steps before MuJoCo's settle; one that raises is
# recorded as failed.  Every row has the GPU's name, the other processes computing on it (gpu_others)
# and the machine's load.

METHODS = ("mjw_membrane_lumped", "mjw_euler_lumped", "mjw_edge_lumped", "mjw_trilinear_lumped", "gs_ipc",   # the README's five
           "gs_ipc_beta")      # and Genesis with kappa by edge: the diagonals half the axis edges' (genesis_ipc_linear.hinge_kappa)
SOLVER = {"membrane": "CG", "euler": "CG", "edge": "Newton", "trilinear": "CG"}   # MJWarp's: each by the faster of
# the two (solver_check); Euler and the lattice have no constraint, and Newton fails on fine meshes
CELLS = (5, 8, 10, 16, 20, 32, 40, 64, 80)        # along L: dx = 80 to 5 mm
HS = (20e-3, 10e-3, 5e-3, 2e-3, 1e-3, 5e-4, 2.5e-4)   # s: from a robot's usual steps (50 to 200 Hz) down
EULER_FRACTIONS = (0.9, 0.5, 0.25)                # Euler's steps: these fractions of its stability limit 2 / w_max
STRETCH = C.RHO_A * C.G * L / (2 * C.Y0)          # the continuum sheet's stretch under its weight, 2.9e-4
CUT_SIM, CUT_WALL, CUT_SPEED, WARMUP = 0.1, 10.0, 0.01, 10
PROBE = 5                                        # steps timed before MuJoCo's settle: cut there if below CUT_SPEED / 2
SETTLE, RATE = 1.0, 20.0                          # s under a joint damping of RATE (1/s) times the vertex mass
STILL, REST_MAX = 1e-6, 40.0                      # m/s: at rest when no vertex drifts faster; s, the longest wait


def tasks():
    """(method, n, k): n cells along L, k indexing HS (Euler: EULER_FRACTIONS)."""
    return [(method, n, k) for method in METHODS for n in CELLS
            for k in range(len(EULER_FRACTIONS if "_euler" in method else HS))]


def name(task):
    """A task's file: the method, the cells and the step (Euler: the fraction of its limit)."""
    method, n, k = task
    return f"{method}_{n}cells_" + (f"f{EULER_FRACTIONS[k]:g}" if "_euler" in method else f"h{HS[k] * 1e3:g}ms") + ".json"


def sheet(n):
    """The mesh with n cells along L (points (N, 3) in [0, W] x [0, L], triangles), its held vertices (the top
    row) and the (points x vertices) matrix of P1 interpolation at POINTS."""
    from theory import meshes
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
    import recipe
    from engines import mjcloth
    m = mjcloth.build(pts, tris, rho_a=C.RHO_A, nu=C.NU, pins=np.flatnonzero(held), **kw)
    if lumped and kw.get("lattice"):                 # by the lattice's own cells, half on each layer
        mjcloth.lump_lattice(m, pts, *kw["lattice"], C.RHO_A)
    elif lumped:
        recipe.lump_masses(m, pts, tris, C.RHO_A, held)
    return m


@functools.lru_cache(None)
def strip_S(n, lumped):
    """The bending counterterm D* / D of MuJoCo on the pilot's strip with n cells (alternating mesh), with the vertex
    masses equal or lumped (strip_theory.S)."""
    from theory import strip_theory
    return strip_theory.S("alternating", n, 1, lumped)[0]


@functools.lru_cache(None)
def lattice_S(n, lumped, gap=None):
    """The same for the lattice (dof="trilinear"): D* / D of each of its two layers, `gap` apart (strip_theory.D_lattice)."""
    from theory import strip_theory
    return strip_theory.D_lattice(n, lumped, gap)


def edge_tau(n, lumped):
    """The edge equalities' solref time constant at which the sheet stretches by STRETCH under its weight, as
    the continuum membrane of stiffness Y does: MuJoCo's static law (theory/mujoco_rows.py) (every edge a spring of its soft
    equality, mujoco_rows.row_force, with MuJoCo's vertex masses and the rows' inverse weights) on this
    sheet's mesh.  At this stretch an edge's residual is far inside solimp's width, the springs are linear
    and the stretch goes as tau^2: one linear solve of the truss at tau = 1 s."""
    from engines import mjcloth
    from theory.mujoco_rows import row_force
    from scipy.sparse.linalg import spsolve
    pts, tris, held, _ = sheet(n)
    t_, E = C.thickness_and_E(C.D0)
    m = cloth(pts, tris, held, lumped, E=E, t=t_, integrator="discrete", elastic2d="bend", edge_equality=True)
    rows = m.flexedge_invweight0 > 0                 # an edge between two held vertices has no row
    ends = m.flex_edge[rows]
    r = 1e-9
    k = row_force(r, 1.0, m.flexedge_invweight0[rows], m.eq_solimp[0]) / r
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
    """(row, t, u) of one MuJoCo point: "mjw", stepped by MJWarp (float32, one step captured as a CUDA graph), or
    "mj", by MuJoCo (float64, the check of MJWarp's precision).  The four methods:
      "membrane"   flex with `discrete`, the elastic membrane (elastic2d "both");
      "euler"      the same flex, integrator Euler (symplectic, no solve): h = EULER_FRACTIONS[k] of its stability
                   limit 2 / w_max, w_max the model's own highest frequency (linear.w_max);
      "edge"       `discrete`, edge equalities for the stretch (elastic2d "bend");
      "trilinear"  `discrete`, dof="trilinear": a lattice of n cells along L, two layers of nodes (mjcloth), each
                   layer given Y / 2 and the lattice strip's D* (lattice_S); where there is none (MJWarp's gap
                   between the layers), half the cloth's D, and the row says "not_renormalized".
    "_lumped": the masses lumped by area (cloth).  The sheet is centred on the world's origin: MJWarp's round-off
    grows with the distance from it.  solver: "CG" or "Newton", SOLVER's for the method if None."""
    import time
    import mujoco
    import torch
    from engines import mjcloth
    from engines.mjwarp import Engine
    from theory import linear
    engine, stretch, lumped = (method.split("_") + [""])[:3]
    pts, tris, held, Wp = sheet(n)
    lattice = (max(1, int(round(W * n / L))), n) if stretch == "trilinear" else None
    gap = (mjcloth.GAP_FLOAT32 if engine == "mjw" else mjcloth.GAP) if lattice else None
    row = {"masses": "area-lumped" if lumped else "equal", "n_nodes": int((~held).sum()),
           "precision": "float32 (MJWarp)" if engine == "mjw" else "float64 (MuJoCo)"}
    if lattice:
        try:
            S = lattice_S(strip_cells(n), bool(lumped), gap)
        except ValueError as err:        # at MJWarp's gap the faces alone are stiffer than the cloth: no D*
            S, row["not_renormalized"] = 0.5, str(err)       # the two layers together the cloth's D
    else:
        S = strip_S(strip_cells(n), bool(lumped))
    row["D_ratio"] = S
    t_, E = C.thickness_and_E(C.D0 * S, C.Y0 / 2 if lattice else C.Y0)
    sync = lambda: None                                          # noqa: E731
    if engine == "mjw":
        import warp as wp
        sync, row["device"] = wp.synchronize, str(wp.get_device())
    kw = dict(E=E, t=t_, gravity=(0, -C.G, 0))
    centred = pts - np.array([W / 2, L / 2, 0])
    if stretch == "euler":
        row["solver"] = solver or SOLVER[stretch]                # no constraint, but MJWarp launches its solver
        m = cloth(centred, tris, held, bool(lumped), h=1e-5, integrator="Euler", elastic2d="both",
                  flags=mjcloth.EULER_FLAGS, extra_option=f'solver="{row["solver"]}"', **kw)
        row["h_limit_s"] = 2 / linear.w_max(m, mujoco.MjData(m))
        row["h_fraction"] = EULER_FRACTIONS[k]
        h = m.opt.timestep = row["h_fraction"] * row["h_limit_s"]
    else:
        h = HS[k]
        if stretch == "edge":
            # not under 2 h: this script's floor (MuJoCo takes the time constant as given: at h = 2 ms the rows'
            # stiffness goes as 1 / tau^2 from 1 to 4 ms, results/checks/recipe.json edge_rows)
            row["tau_physical_s"] = edge_tau(n, bool(lumped))
            row["tau_s"] = max(row["tau_physical_s"], 2 * h)
            kw |= dict(elastic2d="bend", edge_equality=True, edge_solref=(row["tau_s"], 1.0))
        else:
            kw |= dict(elastic2d="both", lattice=lattice, gap=gap)
            if lattice:
                row["gap_m"] = gap
        row["solver"] = solver or SOLVER[stretch]
        m = cloth(centred, tris, held, bool(lumped), h=h, integrator="discrete",
                  extra_option=f'solver="{row["solver"]}"' + (" " + mjcloth.LATTICE_OPTION if lattice else ""), **kw)
    row["h_s"] = h
    # each vertex's dofs, one set per layer of nodes: a lattice's vertex is the mean of its two nodes
    q = mjcloth.lattice_dofs(m, *lattice) if lattice else mjcloth.vertex_dofs(m, len(pts))[0][:, None, :]
    layers = q.shape[1]

    def fresh(damping, qpos=None, kind=engine):
        """An engine on the model with this joint damping.  `discrete` keeps a factor of its metric with the
        damping in it, which mj_setConst rebuilds; mj_setConst leaves the data at qpos0, so qpos goes in after."""
        m.dof_damping[:] = damping
        d = mujoco.MjData(m)
        mujoco.mj_setConst(m, d)
        if qpos is not None:
            d.qpos[:] = qpos
        return Engine(kind, m, d)

    def probe(e):
        """The wall time of PROBE steps of e, compiled and recorded first."""
        e.steps(1)                                               # compiles
        e.steps(1)                                               # records the graph
        sync()
        t0 = time.perf_counter()
        for _ in range(PROBE):
            e.steps(1)
        sync()
        return time.perf_counter() - t0
    # settle: under a joint damping, then with it off (a joint damping stiffens the equalities' rows) until still.
    # Euler and the lattice have next to no damping of their own, so they stay under the joint damping until still,
    # and settle in MuJoCo (float64, the same model): in MJWarp the undamped lattice never came under STILL (it
    # drifts at 1e-4 m/s), and Euler's damped settle on 40 cells ran past eight minutes.  The lattice settles at a
    # step of its own, 5 ms or half its bending's explicit limit: its rest does not depend on the step.
    # The lattice's rest is the same for every step, so it settles once a mesh (_SETTLED), and its run is probed
    # first, in its own engine at its own step: one too slow is cut before the settle.
    own = stretch in ("euler", "trilinear")
    h_run = h
    if lattice:
        wall = probe(fresh(0.0))
        if PROBE * h / wall < CUT_SPEED / 2:
            return row | {"wall_s": wall, "sim_s": PROBE * h, "cut": True, "cut_at": "the probe before the settle"}, None, None
        bend = cloth(centred, tris, held, bool(lumped), h=h, integrator="discrete", **(kw | dict(elastic2d="bend")))
        row["h_limit_s"] = 2 / linear.w_max(bend, mujoco.MjData(bend))
        h = m.opt.timestep = min(5e-3, 0.5 * row["h_limit_s"])
    key = (n, bool(lumped), gap, S, h) if lattice else None
    if key in _SETTLED:
        qpos, rest, drift = _SETTLED[key]
    else:
        chunk = max(50, int(round(0.2 / h)))
        e = fresh(RATE * m.body_mass.max(), kind="mj" if own else engine)
        if not own:
            wall = probe(e)
            if PROBE * h / wall < CUT_SPEED / 2:                 # too slow to settle, let alone to run: the first steps
                # from the flat sheet cost up to twice the settled run's, so only a run twice too slow is cut here
                return row | {"wall_s": wall, "sim_s": PROBE * h, "cut": True, "cut_at": "the probe before the settle"}, None, None
        for _ in range(int(np.ceil(SETTLE / (chunk * h)))):
            e.steps(chunk)
        if not own:
            e = fresh(0.0, e.qpos())
        qpos, rest = e.qpos(), 0.0
        while True:
            e.steps(chunk)
            rest += chunk * h
            before, qpos = qpos, e.qpos()
            drift = float(np.abs(qpos - before).max()) / (chunk * h)
            if drift < STILL or rest >= REST_MAX:
                break
        if lattice:
            _SETTLED[key] = (qpos, rest, drift)
    if own:
        h = m.opt.timestep = h_run
        e = fresh(0.0, qpos)
        wall = probe(e)
        if PROBE * h / wall < CUT_SPEED / 2:
            return row | {"wall_s": wall, "sim_s": PROBE * h, "cut": True, "cut_at": "the probe after the settle"}, None, None
    bottom = pts[:, 1] <= 1e-12
    row |= {"stretch": float(-qpos[q[bottom][:, :, 1]].mean() / L), "rest_s": rest, "drift_m_s": drift}
    qvel = np.zeros(m.nv)
    Wq = np.zeros((Wp.shape[0], m.nq))                           # the points' interpolation, on qpos
    for layer in range(layers):
        qvel[q[~held, layer, 2]] = gt.start(pts[~held, :2])
        Wq[:, q[~held, layer, 2]] = Wp.toarray()[:, ~held] / layers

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


def ipc_run(n, k, gt, edges="uniform"):
    """(row, t, u) of one point of Genesis's FEM cloth through libuipc (genesis_ipc_cloth: float64, the pilot's
    tolerances G.TOL, stretch and shear both physical).  It settles as genesis_ipc_hang does, by backward Euler
    at a step of 1 s; libuipc then builds the sheet at the settled positions with the start's velocity.  edges:
    kappa by edge ("beta": the strip's counterterm for that rule on the axis edges, half of it on the diagonals)."""
    import torch
    from engines import genesis_ipc_cloth as G
    from runs import genesis_ipc_hang as GH
    from runs import genesis_ipc_strip as GS
    from engines import strip
    h = HS[k]
    pts, tris, held, Wp = sheet(n)
    assert np.array_equal(GH.mesh("alternating", n)[0], pts)
    ratio = (strip.omega_continuum() / GS.predicted("alternating", strip_cells(n), h, edges=edges)["omega_s"]) ** 2  # 1 / S_D
    pos, _, info = GH.settle("alternating", n)
    pos = pos.copy()
    pos[:, 2] = 0.0
    vel = np.zeros_like(pts)
    vel[~held, 2] = gt.start(pts[~held, :2])
    mat = G.material(C.D0 * ratio, C.Y0, C.RHO_A, membrane="exact")
    scene, ent, _ = G.build(pts, tris, h, mat, held, velocity=vel, position=pos, gravity=(0, -C.G, 0), edges=edges)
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
    row = {"h_s": h, "kappa_ratio": ratio, "edges": edges, "n_nodes": int((~held).sum()), "precision": "float64 (Genesis)",
           "stretch": float((pts[bottom, 1] - pos[bottom, 1]).mean() / L), "settle": info, "tolerances": G.TOL}
    return row | {"wall_s": wall, "sim_s": sim_s, "cut": cut}, t, u


def ipc_modes(n, edges, gt):
    """Genesis's hanging sheet as a linear model (no run): libuipc's hinge bending at the strip's kappa* (by edge with
    edges "beta"), the weight's tension N = rho_A g s / (1 + N / Y) as the GT's (per triangle, at its centroid), the
    masses lumped by area.  Each GT mode below F_START paired with the mesh mode nearest it in shape (the GT's at the
    vertices, in the masses): their frequencies, f_mesh / f_GT - 1."""
    from engines import strip
    from runs import genesis_ipc_strip as GS
    from theory import genesis_ipc_linear as GL
    pts, tris, held, _ = sheet(n)
    ratio = (strip.omega_continuum() / GS.predicted("alternating", strip_cells(n), 1e-3, edges=edges)["omega_s"]) ** 2
    K = GL.bending_hessian(pts, tris, ratio * C.D0 / 2, edges=edges)
    p = pts[tris][:, :, :2]
    Dm = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], 2)
    grad = np.einsum("tij,jk->tki", np.linalg.inv(Dm).transpose(0, 2, 1), np.array([[-1, 1, 0], [-1, 0, 1]]))  # (T, 3, 2)
    area = 0.5 * np.abs(np.linalg.det(Dm))
    N = C.RHO_A * C.G * p[:, :, 1].mean(1)
    Kt = (area * N / (1 + N / C.Y0))[:, None, None] * grad[:, :, 1, None] * grad[:, None, :, 1]
    np.add.at(K, (tris[:, :, None], tris[:, None, :]), Kt)
    m = GL.vertex_masses(pts, tris, C.RHO_A)
    f = np.flatnonzero(~held)
    w2, V = eigh(K[np.ix_(f, f)], np.diag(m[f]))
    fm = np.sqrt(np.clip(w2, 0, None)) / (2 * np.pi)
    G = gt.at(pts[f, :2])
    overlap = np.abs(G.T @ (m[f, None] * V[:, :3 * len(gt.f)]))
    overlap /= np.sqrt(np.sum(m[f, None] * G**2, 0))[:, None] * np.sqrt(np.sum(m[f, None] * V[:, :3 * len(gt.f)]**2, 0))[None]
    pick = overlap.argmax(1)
    return dict(cells=n, edges=edges, kappa_ratio=ratio, f_gt=gt.f.tolist(), f_mesh=fm[pick].tolist(),
                rel=(fm[pick] / gt.f - 1).tolist(), overlap=overlap.max(1).tolist(), parity=gt.parity.tolist())


def modes_check():
    """ipc_modes on 5 to 80 cells, one kappa and by edge: results/swing/check_modes.json."""
    gt = GroundTruth()
    out = {}
    for n in CELLS:
        for edges in ("uniform", "beta"):
            r = ipc_modes(n, edges, gt)
            out[f"{n} cells {edges}"] = r
            print(f"{n:3d} cells {edges:8s}: " + "  ".join(f"{100 * x:+.2f}%" for x in r["rel"]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check_modes.json").write_text(json.dumps(out, indent=1))


_SETTLED = {}           # (cells, lumped, gap, D*/D, the settle's step) -> a lattice's settled (qpos, rest s, drift)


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
    out = OUT / name(task)
    if save and out.exists():
        return json.loads(out.read_text()), None
    gt = gt or GroundTruth()
    on_gpu = not method.startswith("mj_")
    others = gpu_others() if on_gpu else 0
    t0 = time.time()
    row, t, u = (ipc_run(n, k, gt, "beta" if method == "gs_ipc_beta" else "uniform") if method.startswith("gs_ipc")
                 else mujoco_run(method, n, k, gt, solver))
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


def precision_check(n, k, stem="membrane"):
    """MJWarp (float32) against MuJoCo (float64) on one model (stem: "membrane", "euler_lumped", ...): each one's
    error against the GT and the two motions against each other."""
    gt = GroundTruth()
    (mj, u_mj), (mjw, u_mjw) = (run_point((f"{e}_{stem}", n, k), gt, save=False) for e in ("mj", "mjw"))
    rec = {"method": stem, "cells": n, "k": k, "h_s": mjw["h_s"], "error_mj": mj["error"], "error_mjw": mjw["error"],
           "mjw_against_mj": error(u_mjw, u_mj), "stretch_mj": mj["stretch"], "stretch_mjw": mjw["stretch"],
           "device_mjw": mjw["device"]}
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"check_precision_{n}cells_{k}.json" if stem == "membrane" else f"check_precision_{stem}_{n}cells_{k}.json"
    (OUT / name).write_text(json.dumps(rec, indent=1))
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
    ap.add_argument("--modes", action="store_true", help="Genesis's sheet as a linear model: its modes against the GT's")
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--task", type=int, nargs="+", help="task indices, run in turn")
    ap.add_argument("--point", nargs=3, help="METHOD N K")
    ap.add_argument("--precision", nargs="+", help="N K [STEM]: MJWarp against MuJoCo (STEM: membrane, euler_lumped, ...)")
    ap.add_argument("--solvers", nargs=3, help="METHOD N K: an MJWarp method by CG and by Newton")
    ap.add_argument("--step", type=float, help="with --point METHOD N 0: this step (ms) in place of the grid's")
    ap.add_argument("--out", help="with --point: the folder of the result, in place of results/swing")
    args = ap.parse_args()
    if args.step:
        global HS
        HS = (args.step * 1e-3,)
    if args.out:
        global OUT
        OUT = Path(args.out)
    if args.gt:
        gt_check()
        return
    if args.modes:
        modes_check()
        return
    if args.count:
        print(len(tasks()))
        return
    if args.precision:
        precision_check(int(args.precision[0]), int(args.precision[1]), *args.precision[2:])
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
            (OUT / name(task)).write_text(json.dumps(
                {"method": method, "cells": n, "k": k, "failed": f"{type(err).__name__}: {str(err)[:500]}"}, indent=1))
            print(task, "failed:", type(err).__name__, str(err)[:200], flush=True)


if __name__ == "__main__":
    main()

"""Speed against accuracy on the Jello cube: each simulator against the most accurate simulation.

The model is sysid.py's: the homogeneous cube of jello_model (4.9 x 4.7 x 4.5 cm, base fixed),
nu 0.45, rho 1080, E and Rayleigh damping (alpha, beta) identified from the video.  The video is
used there and nowhere else: here the reference is the model itself, simulated as accurately as
it can be (the ground truth, GT), and the error is each simulator's against it.

  GT      quadratic tetrahedra (P2, consistent masses) on a grid of GT_CELLS cells graded toward
          the clamped base's edges (Chebyshev spacing; uniform cells converge as h^1.3 there, these
          as h^2), six tets a cell as box_mesh; the motion as the sum of its modes below F_START,
          each mode's damped oscillation exact in time (Rayleigh damping is modal: zeta =
          alpha / (2 w) + beta w / 2), its frequency extrapolated in h^2 from GT_COARSE cells.
  start   at rest in place, at a velocity: a strike (start_velocity: sway along x and y, twist,
          rocking, zero on the base) projected, in the masses, on the GT's modes below F_START
          (in the gap between the modes at 23.2 and 27.2 Hz: the seven the video shows).  The
          projection is exact in the GT; each simulator takes its value at its own nodes.
  error   the displacement at POINTS, material points on a 5 x 5 x 4 lattice over the cube (the
          base left out), every READ s over DURATION (3 periods of the sway):
          sqrt(sum |u - u_GT|^2 / sum |u_GT|^2) over the points and the reads.

  python runs/pluck.py --gt                  # the GT, and its convergence in GT_CELLS
  python runs/pluck.py --count               # the number of tasks
  python runs/pluck.py --task K [K ...]      # tasks by index, in turn, into results/pluck
  python runs/pluck.py --point METHOD N K    # one task
"""

import sys
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.sparse import coo_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp4_tofu, for its packages

from theory import common as c  # noqa: E402
from calibration import jello_model as jm  # noqa: E402
from theory import p2  # noqa: E402

SIDES = jm.SIDES
SYSID = json.loads((c.RESULTS / "sysid.json").read_text())
E, NU, RHO, ALPHA, BETA = SYSID["E"], SYSID["nu"], SYSID["rho"], SYSID["alpha"], SYSID["beta"]
GT_CELLS, GT_COARSE = 12, 10                      # cells a side
F_START = 25.0                                    # Hz, the start's modes: those below
DURATION, READ = 0.375, 1e-3                      # s: three sway periods; a read every ms
V_PEAK = 1e-3                                     # m/s, the start's largest speed: ~20 um, linear
OUT = c.RESULTS / "pluck"
C_SWAY = None                                     # the continuum's sway f at E / rho = 1: configure


# ---- the start and the points ----------------------------------------------------------------

def _shape(X):
    a, b, h = SIDES
    xi, eta, s = (X[:, 0] - a / 2) / (a / 2), (X[:, 1] - b / 2) / (b / 2), X[:, 2] / h
    v = np.zeros_like(X)
    v[:, 0] = s ** 2 * (1.0 - 0.6 * eta)
    v[:, 1] = s ** 2 * (0.7 + 0.6 * xi)
    v[:, 2] = 0.5 * s * xi
    return v


def start_velocity(X):
    """V0 at the points X (n, 3): sway along x and y, a twist about the vertical (the -0.6 eta,
    +0.6 xi terms) and a rocking (vertical, linear in x), each growing from the fixed base; its
    largest speed over the cube V_PEAK (at a corner of the top face, the speed being largest there)."""
    a, b, h = SIDES
    corners = np.array([[0, 0, h], [a, 0, h], [0, b, h], [a, b, h]])
    return _shape(X) * V_PEAK / np.linalg.norm(_shape(corners), axis=1).max()


def points():
    """The material points: a 5 x 5 x 4 lattice, faces included, the base left out (m)."""
    g = [np.linspace(0, SIDES[0], 5), np.linspace(0, SIDES[1], 5), SIDES[2] * np.arange(1, 5) / 4]
    return np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)


def times():
    return READ * np.arange(1, int(round(DURATION / READ)) + 1)


def error(u, u_gt):
    """sqrt(sum |u - u_GT|^2 / sum |u_GT|^2) over the reads and points; u (reads, points, 3)."""
    return float(np.sqrt(np.sum((u - u_gt) ** 2) / np.sum(u_gt ** 2)))


# ---- locating points in a tetrahedral mesh ---------------------------------------------------

def barycentric(X, tets, P):
    """(tet index, barycentric coordinates (4)) of each point of P in the mesh (X, tets): the tet
    whose smallest coordinate is largest (inside, or the nearest on a face).  Every tet tried:
    for a few points."""
    A = np.concatenate([np.ones((len(tets), 4, 1)), X[tets]], 2)       # rows: vertices
    Ainv = np.linalg.inv(A)                                            # L = [1, x] @ Ainv
    out_t, out_L = np.empty(len(P), int), np.empty((len(P), 4))
    for i, p in enumerate(P):
        L = np.concatenate([[1.0], p]) @ Ainv                          # (ne, 4)
        k = int(np.argmax(L.min(1)))
        out_t[i], out_L[i] = k, L[k]
    return out_t, out_L


def p1_interpolation(X, tets, P):
    """The (points x vertices) matrix of P1 interpolation at P."""
    t, L = barycentric(X, tets, P)
    rows = np.repeat(np.arange(len(P)), 4)
    return coo_matrix((L.ravel(), (rows, tets[t].ravel())), shape=(len(P), len(X))).tocsr()


# ---- the GT ---------------------------------------------------------------------------------

class GroundTruth:
    """The P2 cube's modes below F_START (on `cells`, their frequencies extrapolated from `coarse`),
    the start (the strike projected on them) and the motion."""

    def __init__(self, cells=GT_CELLS, coarse=GT_COARSE):
        f, phi, self.X, self.t10, self.axes, M = p2.modes(cells, NU, E=E, rho=RHO)
        fc = p2.modes(coarse, NU, E=E, rho=RHO)[0]
        keep = np.flatnonzero(f < F_START)
        assert len(keep) < len(f), "not enough modes computed to pass F_START"
        self.f_mesh = f[keep]
        self.f = (cells ** 2 * f[keep] - coarse ** 2 * fc[keep]) / (cells ** 2 - coarse ** 2)
        self.w = 2 * np.pi * self.f
        self.zeta = ALPHA / (2 * self.w) + BETA * self.w / 2
        self.phi = phi[:, :, keep]
        v = start_velocity(self.X).ravel()
        self.qdot0 = self.phi.reshape(-1, len(keep)).T @ (M @ v)     # the strike's projection
        self.f_next = float(f[len(keep)])                            # the first mode left out
        self.phi_points = self.at(points())
        self.cells = cells

    def at(self, P):
        """The modes at the points P: (points, 3, modes), P2 interpolation."""
        t, L = p2.box_barycentric(self.axes, self.X, self.t10[:, :4], P)
        return np.einsum("pk,pkdm->pdm", p2.shape(L), self.phi[self.t10[t]])

    def start(self, P):
        """The start's velocity at the points P (n, 3)."""
        return self.at(P) @ self.qdot0

    def displacement(self, t):
        """u (reads, points, 3) at the times t."""
        wd = self.w * np.sqrt(1 - self.zeta ** 2)
        q = self.qdot0 * np.exp(-np.outer(t, self.zeta * self.w)) * np.sin(np.outer(t, wd)) / wd
        return np.einsum("pdm,tm->tpd", self.phi_points, q)


def gt_check():
    """The GT from (8, 10) and from (10, 12) cells: their frequencies, and the coarser against the GT."""
    t = times()
    lo, gt = GroundTruth(GT_COARSE, 8), GroundTruth()
    for g in (lo, gt):
        print(f"cells {g.cells}: f on the mesh {np.round(g.f_mesh, 4)}, extrapolated {np.round(g.f, 4)} "
              f"(next {g.f_next:.2f}); zeta {np.round(g.zeta, 4)}", flush=True)
    print(f"the GT from ({GT_COARSE - 2}, {GT_COARSE}) cells against the GT: {error(lo.displacement(t), gt.displacement(t)):.2e}")
    return gt


# ---- the simulators ---------------------------------------------------------------------------
#
# Each is renormalized as speed_accuracy_genesis and speed_accuracy_mujoco renormalize it
# (E* = E S T(h), S from its own sway, T and the damping counterterm from the time theory at the
# sway), nothing fitted; configure() gives those modules this model: sysid's E, p2's continuum and
# the GT's sway (its frequency and its Rayleigh zeta).  FEM implicit has both Rayleigh
# coefficients: alpha as identified, beta renormalized for the rest of the sway's zeta.  MPM's E*
# comes from its own sway at E.  Each starts at rest in place at the GT's start velocity at its own
# nodes (particles) and is read at POINTS by its own interpolation.

CUT_SIM, CUT_WALL, CUT_SPEED, WARMUP = 0.05, 5.0, 0.01, 10


def configure():
    """Give the modules the renormalization uses this model's sway: the continuum's constant, E, and
    the GT's sway frequency and its Rayleigh zeta (in place of the video's, which they default to)."""
    global C_SWAY
    from engines import genesis_jello as gj
    from engines import jello_sim as js
    from engines import speed_accuracy_genesis as sg
    from calibration import sysid
    C_SWAY = sysid.continuum()[0][0]
    f_s = C_SWAY * np.sqrt(E / RHO)
    w_s = 2 * np.pi * f_s
    z_s = ALPHA / (2 * w_s) + BETA * w_s / 2
    assert js.RHO == gj.RHO == sg.RHO == RHO and js.NU == sg.NU == NU
    js.F_VIDEO = gj.F_VIDEO = f_s
    js.ZETA_VIDEO = gj.ZETA_VIDEO = z_s
    gj.W = w_s
    sg.C_SWAY, sg.E_MODEL, sg.W, sg.ZETA = C_SWAY, E, w_s, z_s


def tasks():
    """(method, n, k): speed_accuracy_genesis's, speed_accuracy_mujoco's and speed_accuracy_newton's, k
    indexing the steps."""
    from engines import speed_accuracy_genesis as sg
    from engines import speed_accuracy_mujoco as sm
    from engines import speed_accuracy_newton as sn
    return sg.tasks() + sm.tasks() + sn.tasks()


def lattice_interpolation(X, P):
    """The (points x particles) matrix of trilinear interpolation on the regular lattice X, linear
    past its outer particles (the points on the faces lie half a spacing outside)."""
    axes = [np.unique(np.round(X[:, k], 12)) for k in range(3)]
    index = {tuple(np.round(x, 12)): i for i, x in enumerate(X)}
    rows, cols, vals = [], [], []
    for r, p in enumerate(P):
        lo, t = [], []
        for k, ax in enumerate(axes):
            i = int(np.clip(np.searchsorted(ax, p[k]) - 1, 0, len(ax) - 2))
            lo.append(i)
            t.append((p[k] - ax[i]) / (ax[i + 1] - ax[i]))
        for corner in np.ndindex(2, 2, 2):
            wgt = np.prod([t[k] if corner[k] else 1 - t[k] for k in range(3)])
            key = tuple(np.round([axes[k][lo[k] + corner[k]] for k in range(3)], 12))
            rows.append(r)
            cols.append(index[key])
            vals.append(wgt)
    return coo_matrix((vals, (rows, cols)), shape=(len(P), len(X))).tocsr()


def drive(step, disp, h, sync, W):
    """Step from the start to DURATION, reading the displacement at POINTS by W (torch, points x
    nodes) every READ (at the first step at or past each).  (t, u (reads, points, 3), wall s of the
    loop, simulated s, cut): cut if the first CUT_SIM s run slower than CUT_SPEED of real time."""
    import time
    import torch
    n = int(round(DURATION / h))
    at = np.unique(np.minimum(np.ceil(times() / h - 1e-9).astype(int), n))
    U = torch.empty((len(at), W.shape[0], 3), dtype=W.dtype, device=W.device)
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


def genesis_run(method, n, k, gt):
    """(row, t, u) of one Genesis point (FEM explicit, implicit, MPM, PBD)."""
    import torch
    from scipy.spatial import cKDTree
    from engines import jello_sim as js
    from engines import speed_accuracy_genesis as sg
    if method.startswith("gs_fem"):
        th = sg.fem_theory(method, n, k, alpha=ALPHA)           # implicit: alpha as identified
        sim = sg.FemModel(method, n, th, E)
        Xg, tets = sg.mesh(n)
        order = cKDTree(Xg).query(sim.X0_t.cpu().numpy())[1]
        corner = Xg.min(0)
        W = p1_interpolation(Xg - corner, tets, points())[:, order]
    elif method == "gs_mpm":
        th = sg.mpm_theory(n, k)
        sim = sg.MpmModel(n, th, E)
        sim.set(1.0, {})                                         # E*: its own sway at E
        t, q, _, _, cut = sim.rollout()
        if cut:
            return {"cut": True, "note": "the sway at E, which sets E*, ran below the cutoff"}, None, None
        f0, _ = sg.measure(t, q, js.F_VIDEO)
        th["E_ratio"] = (js.F_VIDEO / f0) ** 2
        corner = np.zeros(3)                                     # particles from p/2 inside [0, SIDES]
        W = lattice_interpolation(th["X"], points())
    else:
        th = sg.pbd_theory(n, k)
        sim = sg.PbdModel(n, th)
        X = th["pbd"].X
        corner = X.min(0)
        W = p1_interpolation(X - corner, th["pbd"].tets, points())
    X0 = sim.X0_t.cpu().numpy()
    sim.set(th["E_ratio"], dict(th.get("damping", {})))
    v0 = gt.start(X0 - corner)
    dev = sim.X0_t.device
    W_t = torch.as_tensor(W.toarray(), dtype=torch.float64, device=dev)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    sim.start(v0)                                                # warm up, then start again
    for _ in range(WARMUP):
        sim.scene.step()
    sim.start(v0)
    t, u, wall, sim_s, cut = drive(sim.scene.step, lambda: sim.pos() - sim.X0_t, sim.h, sync, W_t)
    row = {"h_s": sim.h, "E_ratio": th["E_ratio"], "damping": dict(th.get("damping", {})), "S": th.get("S"),
           "T": th.get("T"), "n_nodes": len(X0)}
    return row | {"wall_s": wall, "sim_s": sim_s, "cut": cut}, t, u


def newton_run(n, k, gt):
    """(row, t, u) of one point of Newton's implicit MPM, one step captured as a CUDA graph."""
    import torch
    from engines import speed_accuracy_newton as sn
    th, theory = sn.theory(n, k)
    if th["damping"]["d"] <= -th["h"]:            # the compliance C / (1 + d / h) changes sign: no such solid
        return th | {"failed": f"d* = {th['damping']['d']:.3g} s is below -h: no E*, d* gives the sway"}, None, None
    sim = sn.NwModel(theory, E, th["h"])
    W = lattice_interpolation(sim.X - sim.corner, points())
    sim.set(th["E_ratio"], th["damping"])
    v0 = gt.start(sim.X - sim.corner)
    W_t = torch.as_tensor(W.toarray(), dtype=torch.float64, device=sim.X0_t.device)
    sim.start(v0)                                                # capture, warm up, then start again
    for _ in range(WARMUP):
        sim.scene.step()
    sim.start(v0)
    t, u, wall, sim_s, cut = drive(sim.scene.step, lambda: sim.pos() - sim.X0_t, sim.h, torch.cuda.synchronize, W_t)
    sim.start(v0)                                                # checks the grid's capacity, out of the clock
    row = {k_: v for k_, v in th.items()} | {"h_s": sim.h, "n_nodes": len(sim.X), "precision": "float32 (Newton)",
                                             "settings": sim.sim.settings}
    return row | {"wall_s": wall, "sim_s": sim_s, "cut": cut}, t, u


def ipc_run(n, k, gt):
    """(row, t, u) of one IPC point; libuipc builds the cube with the start's velocity written in."""
    import torch
    from engines import genesis_ipc as gi
    from engines import speed_accuracy_genesis as sg
    th = sg.ipc_theory(n, k)
    h = th["h"]
    X, tets = sg.mesh(n)
    corner = X.min(0)
    base = np.isclose(X[:, 2], X[:, 2].min())
    v = gt.start(X - corner)
    scene, ent, order = gi.build_body(X, tets, sg.SIDES, E * th["E_ratio"], sg.NU, sg.RHO, h, lambda o: v[o],
                                      fixed=lambda o: base[o])
    try:
        dev = ent.get_verts_pos().device
        X0 = torch.as_tensor(X[order], dtype=torch.float64, device=dev)
        W_t = torch.as_tensor(p1_interpolation(X - corner, tets, points())[:, order].toarray(),
                              dtype=torch.float64, device=dev)
        for _ in range(WARMUP):
            scene.step()
        scene.reset()                                            # back to the world's frame 0
        t, u, wall, sim_s, cut = drive(scene.step, lambda: ent.get_verts_pos().reshape(-1, 3) - X0, h,
                                       torch.cuda.synchronize, W_t)
    finally:
        gi.release(scene)
    row = {"h_s": h, "E_ratio": th["E_ratio"], "damping": {}, "S": th["S"], "T": th["T"], "n_nodes": len(X)}
    return row | {"wall_s": wall, "sim_s": sim_s, "cut": cut}, t, u


def mujoco_run(method, n, k, gt):
    """(row, t, u) of one MuJoCo point, stepped by MJWarp (one step captured as a CUDA graph)."""
    import mujoco
    import mujoco_warp as mjw
    import torch
    import warp as wp
    from engines import jello_mujoco_variants as jv
    from engines import jello_sim as js
    from engines import speed_accuracy_mujoco as sm
    dof, integ, _ = sm.METHODS[method]
    w = 2 * np.pi * js.F_VIDEO
    f_sway1, w_max1 = sm.modal(dof, n)
    S = (C_SWAY / f_sway1) ** 2
    if integ == "discrete":
        h = sm.H_DISCRETE[k]
        T, beta = js.backward_euler(w, js.ZETA_VIDEO, h)
    else:
        h, _ = sm.euler_step(w_max1, E, S, sm.EULER_FRACTIONS[k])
        T, beta = jv.symplectic_euler(w, js.ZETA_VIDEO, h)
    m = mujoco.MjModel.from_xml_string(sm.xml(dof, n, integ, E * S * T, beta if beta != 0 else 1e-9, h))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bodies = m.dof_bodyid[::3]                                   # 3 slides a body, along x, y, z
    _, P = sm.node_grid(m)
    grid = np.stack(np.meshgrid(*[np.linspace(0, s, n + 1) for s in SIDES], indexing="ij"), -1).reshape(-1, 3)
    corner = d.flexvert_xpos.min(0) if dof == "full" else P.min(0) - np.array([0, 0, SIDES[2] / n])
    if dof == "full":                                            # P1 on the flex's own tets
        V = d.flexvert_xpos.copy() - corner
        tets = m.flex_elem.reshape(-1, 4)
        Wv = p1_interpolation(V, tets, points()).tocsc()
        col = {b: i for i, b in enumerate(bodies)}
        vb = m.flex_vertbodyid
        keep = [j for j in range(len(V)) if vb[j] in col]
        W = Wv[:, keep] @ coo_matrix((np.ones(len(keep)), (np.arange(len(keep)), [col[vb[j]] for j in keep])),
                                     shape=(len(keep), len(bodies)))
    else:                                                        # trilinear on the node grid, the base pinned
        Wg = lattice_interpolation(grid, points()).tocsc()
        gi_ = {tuple(np.round(x, 9)): i for i, x in enumerate(grid)}
        W = Wg[:, [gi_[tuple(np.round(p - corner, 9))] for p in P]]
    d.qvel[:] = gt.start(P - corner).ravel()
    v0 = d.qvel.copy()
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d)
    qpos0 = wp.clone(dw.qpos)
    qvel0 = wp.array(v0[None].astype(np.float32), dtype=float)
    mjw.step(mw, dw)                                             # compile
    with wp.ScopedCapture() as cap:
        mjw.step(mw, dw)
    for _ in range(WARMUP):
        wp.capture_launch(cap.graph)

    def reset():
        wp.copy(dw.qpos, qpos0)
        wp.copy(dw.qvel, qvel0)
    reset()
    wp.synchronize()
    qpos_t = wp.to_torch(dw.qpos)
    W_t = torch.as_tensor(W.toarray(), dtype=torch.float32, device=qpos_t.device)
    t, u, wall, sim_s, cut = drive(lambda: wp.capture_launch(cap.graph), lambda: qpos_t[0].reshape(-1, 3), h,
                                   wp.synchronize, W_t)
    row = {"h_s": h, "E_ratio": S * T, "damping": {"beta": beta}, "S": S, "T": T, "n_nodes": int(m.nv // 3),
           "precision": "float32 (MJWarp)"}
    return row | {"wall_s": wall, "sim_s": sim_s, "cut": cut}, t, u


def run_point(task, gt=None):
    """One (method, n, k): run it, score it against the GT, save it."""
    import socket
    import time
    method, n, k = task
    out = OUT / f"{method}_{n}cells_{k}.json"
    if out.exists():
        return out.name
    gt = gt or GroundTruth()
    t0 = time.time()
    if method.startswith("mj_"):
        row, t, u = mujoco_run(method, n, k, gt)
    elif method == "nw_mpm":
        row, t, u = newton_run(n, k, gt)
    elif method == "gs_ipc":
        row, t, u = ipc_run(n, k, gt)
    else:
        row, t, u = genesis_run(method, n, k, gt)
    row = {"method": method, "cells": n, "k": k, **row}
    if row.get("failed"):
        row["cut"] = False
    elif not row["cut"]:
        row["speed"] = row["sim_s"] / row["wall_s"]
        row["error"] = error(u, gt.displacement(t)) if np.all(np.isfinite(u)) else float("nan")
    row["seconds_total"] = time.time() - t0
    row["node"] = socket.gethostname()
    try:
        import torch
        row["gpu"] = torch.cuda.get_device_name()
    except Exception:
        pass
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=1, default=float))
    print(out.name, row["failed"] if row.get("failed") else "cut" if row["cut"]
          else f"error {row['error']:.4g}, speed {row['speed']:.3g}", flush=True)
    return out.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", action="store_true")
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--task", type=int, nargs="+", help="task indices, run in turn")
    ap.add_argument("--point", nargs=3, help="METHOD N K")
    args = ap.parse_args()
    if args.gt:
        gt_check()
        return
    configure()
    if args.count:
        print(len(tasks()))
        return
    gt = GroundTruth()
    todo = [(args.point[0], int(args.point[1]), int(args.point[2]))] if args.point else [tasks()[i] for i in args.task]
    for task in todo:
        try:
            run_point(task, gt)
        except Exception as err:                 # e.g. MJWarp's Cholesky past the GPU's shared memory
            method, n, k = task
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / f"{method}_{n}cells_{k}.json").write_text(json.dumps(
                {"method": method, "cells": n, "k": k, "failed": f"{type(err).__name__}: {str(err)[:500]}"}, indent=1))
            print(task, "failed:", type(err).__name__, str(err)[:200], flush=True)


if __name__ == "__main__":
    main()

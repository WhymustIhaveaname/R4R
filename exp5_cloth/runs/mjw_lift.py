"""The lift in MuJoCo Warp 4.0.0 (float32), flex `discrete`, as engines/genesis_static.py's: the 30 x 30 cm rag
(common.RAG_SIDE, rho_A = 0.2 kg/m^2, D = 5 uN m, Y = 1000 N/m) on a frictionless table, the strip x <= JAW of its
edge held flat Z_LIFT up, at rest.  Read: the area under the lifted rag on its projection on the table per unit
width (rag.lifted_area), z_rest and the jaws' height Z off the settled run.  Reference: the heavy
elastica for the true D at that Z (rag.elastica).

Methods: "membrane", the elastic membrane (elastic2d "both", README row 1); "edge", edge equalities for the stretch
(elastic2d "bend", README row 3), their solref time constant 20 ms * dx / 8 cm (the pilot's counterterm).  The
alternating mesh, n x n; the bending rigidity given is k D; the table a plane with MuJoCo's default soft contact,
one per vertex, condim 1.

The run: the rag starts hanging as the column chain (chain_start), its held strip pinned, the table Z_LIFT = 10 cm
below, and settles under a joint damping, strong then weak; or (--start fall) it starts flat at the jaws' height and
falls; or (--start wide, five times fewer steps) it starts in the
infinitely wide mesh's equilibrium, 1 % of the area from its own, and settles under the weak damping (under `discrete` a joint damping c enters every soft row's A_hat as
1 / (m + h c): 2.8 % at the first, 0.2 % at the second; the area under the rag moves by 0.1 % between them).

The theory, the same lift in equilibrium on the same mesh with MuJoCo's own energies: theory/mujoco_statics.py.

  python runs/mjw_lift.py run --method membrane --n 30 --k 1.5 [--engine mj] [--start wide]    # results/lift_mjw/{method}_n30_k1.5.json
  python runs/mjw_lift.py starts --method membrane --n 30 --ks 2.3,3    # the wide starts, for a machine without torch
  python runs/mjw_lift.py theory --method membrane --n 30 --ks 2.5786,2.6838 [--Z 0.0099995]    # D*/D of the mesh in
                                                                           # equilibrium, from the same scan
  python runs/mjw_lift.py check                                                 # the energies against MuJoCo's forces
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines.mjwarp import Engine  # noqa: E402
from theory import rag  # noqa: E402
from theory.mujoco_rows import SOLIMP, SOLREF, edge_tau, sink  # noqa: E402
from theory.mujoco_statics import k_scan, k_statics, mesh_statics, check  # noqa: E402
from theory import meshes  # noqa: E402
from engines import mjcloth  # noqa: E402

OUT = C.RESULTS / "lift_mjw"
JAW, Z_LIFT = rag.JAW, rag.Z_LIFT
H = 2e-3
PHASES = ((14.0, 2.0), (1.0, 4.0))     # (joint damping over the vertex mass in 1/s, seconds): the hanging rag swings,
                                       # and under the weak damping its swing dies in seconds
WARM = dict(h=4e-3, phases=((0.5, 0.8),), chunk=25)      # from wide_start: at rest by 0.5 s (the trace)
ITERATIONS = 100                       # of the constraint solver, when --solver is given (MuJoCo's default)
METHODS = ("membrane", "edge")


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


def read(pts, tris, held, q, qpos):
    """(the positions, the lifted area per width, the jaws' height over the settled rag, z_rest)."""
    x = pts.copy()
    free = q[:, 0] >= 0
    x[free] += qpos[q[free]]
    z_rest = float(np.median(x[pts[:, 0] > C.RAG_SIDE - 0.05, 2]))
    return x, rag.lifted_area(pts, x, tris, z_rest), float(x[held, 2].mean() - z_rest), z_rest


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


def chain_start(n, k, method):
    """The vertices' displacements (N, 3) hanging as the column chain (rag.discrete_elastica with MuJoCo's bending,
    2 k D per column edge), every row alike, in the run's frame: a start, which the run moves to its own equilibrium.
    The lift is Z_LIFT = 10 cm, half the rag off the table: falling from the jaws' height, as at 1 cm, the rag lands
    folded."""
    dx = C.RAG_SIDE / n
    pts, _ = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
    jc = int(np.floor(JAW / dx + 1e-9))
    xc, zc = rag.discrete_elastica(dx, 2 * k * C.D0, Z_LIFT, length=(n - jc) * dx, profile=True)
    i = np.round(pts[:, 0] / dx).astype(int)
    free = i > jc
    disp = np.zeros((len(pts), 3))
    disp[free, 0] = jc * dx + xc[i[free] - jc] - pts[free, 0]
    disp[free, 2] = np.clip(zc[i[free] - jc], 0, None) - Z_LIFT
    return disp


def run(n, k, method, engine="mjw", h=H, phases=PHASES, chunk=50, start=None, solver=None, start_name=None):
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
        e = Engine(engine, m, d, nconmax=n_rows[0], njmax=n_rows[1])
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
                                    start=start_name or ("fall" if start is None else "wide"), solver=solver or "Newton")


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
    ap.add_argument("--start", default="chain", choices=["chain", "fall", "wide"],
                    help="chain: hanging as the column chain (chain_start); fall: flat at the jaws' height; wide: from "
                         "the infinitely wide mesh's equilibrium (wide_start), 200 steps of 4 ms")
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
            elif a.start == "chain":
                rec, info = run(a.n, k, a.method, a.engine, start=chain_start(a.n, k, a.method), solver=a.solver,
                                start_name="chain")
            else:
                rec, info = run(a.n, k, a.method, a.engine, solver=a.solver)
            (OUT / f"{name}.json").write_text(json.dumps(info, indent=1))      # the positions (rec) are not kept
            print(name, json.dumps({kk: vv for kk, vv in info.items() if kk != "trace"}), flush=True)

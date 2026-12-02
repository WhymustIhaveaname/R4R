"""The lift and the drape in MuJoCo, one run each, every frame's positions kept for plots/video.py.

The runs are those of the figures, in MuJoCo 4.0.0 (float64) on the CPU: the lift as runs/mjw_lift.py's (MJWarp runs
the same model), as the jaws rise from the table, on the 5 mm mesh at the rigidity its own fit gives; the drape as
runs/mj_drape.py's, on the 1 cm mesh at the pilot's strip's D*, one placement, a frame every 40 ms.

  python runs/video_mj.py lift membrane       # results/video/mj_membrane_lift.npz
  python runs/video_mj.py drape edge          # results/video/mj_edge_drape.npz
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]  # exp5_cloth (its packages), the repository (figures.py)

from theory import common as C  # noqa: E402
from engines import mjcloth  # noqa: E402
from runs import mj_drape as MD  # noqa: E402
from runs import mjw_lift as ML  # noqa: E402

OUT = C.RESULTS / "video"
FRAME = 0.04          # s of simulated time between frames
LIFT_N, DRAPE_N, SEED = 60, 30, 3


def positions(pts, q, qpos):
    x = pts.copy()
    free = q[:, 0] >= 0
    x[free] += qpos[q[free]]
    return x


def lift_at(method, k, z):
    """The lift's equilibrium with the jaws z over the table (runs/mjw_lift.py's run, its Z_LIFT set to z), in the
    table's frame: the positions and the table's height."""
    ML.Z_LIFT = z
    m, pts, tris, held = ML.model(LIFT_N, k, method)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    m_v = float(mjcloth.vertex_mass(m).max())
    qpos, qvel = np.zeros(m.nq), np.zeros(m.nv)
    free = q[:, 0] >= 0
    qpos[q[free].ravel()] = ML.chain_start(LIFT_N, k, method)[free].ravel()      # hanging, as the runs start
    for rate, T in ML.PHASES:
        m.dof_damping[:] = rate * m_v
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_setConst(m, d)
        d.qpos[:], d.qvel[:] = qpos, qvel
        for _ in range(int(round(T / ML.H))):
            mujoco.mj_step(m, d)
        qpos, qvel = d.qpos.copy(), d.qvel.copy()
    table = float(m.geom_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table"), 2])
    return positions(pts, q, qpos) + np.array([0, 0, z]), table + z, tris, held


def lift(method):
    """The lift as the jaws rise from the table to Z_LIFT: the equilibrium at each of LIFT_STEPS heights, as
    engines/genesis_static.py's lift_path (the table has no friction: the path does not matter), on the 5 mm mesh at
    the rigidity its own fit gives.  Each height its own process."""
    from concurrent.futures import ProcessPoolExecutor
    from engines.genesis_static import LIFT_STEPS
    from plots.plot_mjw import lift_fits
    k = {**lift_fits(method, "mj"), **lift_fits(method)}[LIFT_N][0]
    heights = ML.Z_LIFT * np.arange(LIFT_STEPS + 1) / LIFT_STEPS
    with ProcessPoolExecutor(min(len(heights), 16)) as ex:
        out = list(ex.map(lift_at, [method] * len(heights), [k] * len(heights), heights))
    return dict(tris=out[0][2], held=out[0][3], x=np.array([o[0] for o in out], np.float32), jaws=heights, k=k,
                n=LIFT_N, table_z=out[0][1])


def drape(stretch):
    k = MD.strip_S(1e3 * C.RAG_SIDE / DRAPE_N)
    m, pts, tris, _ = MD.build(stretch, DRAPE_N, k, SEED)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    d = mujoco.MjData(m)
    every = int(round(FRAME / MD.H))
    frames, history = [positions(pts, q, d.qpos)], []
    a_disc = np.pi * MD.DISC_R ** 2
    while len(frames) * FRAME < MD.T_MAX:
        for _ in range(every):
            mujoco.mj_step(m, d)
        x = positions(pts, q, d.qpos)
        frames.append(x)
        if len(frames) % int(round(0.5 / FRAME)) == 0:                 # mj_drape.run's test, every 0.5 s
            history.append((MD.projected_area(x, tris) - a_disc) / (C.RAG_SIDE ** 2 - a_disc))
            last = history[-7:]
            if len(frames) * FRAME >= MD.T_MIN and len(last) == 7 and max(last) - min(last) < MD.REST:
                break
    held = np.zeros(len(pts), bool)
    held[int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))] = True
    return dict(tris=tris, held=held, x=np.array(frames, np.float32), t=FRAME * np.arange(len(frames)), k=k,
                n=DRAPE_N, drape=history[-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["lift", "drape"])
    ap.add_argument("method", choices=["membrane", "edge"])
    a = ap.parse_args()
    out = lift(a.method) if a.what == "lift" else drape(a.method)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"mj_{a.method}_{a.what}.npz", **out)
    print(a.what, a.method, f"k {out['k']:.4f}, {len(out['x'])} frames", f"drape {out['drape']:.4f}" if "drape" in out else "")

"""The pilot in the three methods, one run each, every frame's positions kept for plots/video.py.

strip: the clamped 10 x 4 cm strip set going in its first mode, on the 1 cm mesh at the strip's counterterm, two
       periods (the runs of the figures: engines/strip.py, runs/genesis_ipc_strip.py).
sheet: the hanging 20 x 40 cm sheet, struck, on the 1 cm mesh at h = 1 ms, the three swing periods of the
       speed-accuracy run (runs/swing.py, its displacement read at every vertex instead of at its points), the
       sheet's plane turned upright.
Both move by well under a millimetre, the linear regime the pilot reads; plots/video.py magnifies the motion.
The MuJoCo runs are MuJoCo 4.0.0's (float64, CPU), the model MJWarp runs; Genesis's need a GPU.

  python runs/video_pilot.py strip mj_membrane      # results/video/mj_membrane_strip.npz (mj_edge, gs)
  python runs/video_pilot.py sheet gs               # results/video/gs_sheet.npz
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import strip  # noqa: E402

OUT = C.RESULTS / "video"
FRAME = 0.04          # s of simulated time between frames
STRIP_N, STRIP_H, STRIP_PERIODS = 10, 2e-3, 2
SHEET_N, SHEET_K = 40, 2          # swing.py's cells along 40 cm and step index (1 ms)


def strip_mj(stretch):
    """MuJoCo's strip as engines/strip.run builds it, D* = D S(dx) T(h), zeta* backward Euler's."""
    import mujoco
    from engines import mjcloth
    from theory import strip_theory
    n, h = STRIP_N, STRIP_H
    S = json.loads((C.RESULTS / "flow_mj" / "strip_S.json").read_text())[f"alternating_n{n}"][0]
    pts, tris, dx = strip.mesh("alternating", n)
    w0 = strip.omega_continuum()
    zeta = C.ZETA0 - w0 * h / 2 + C.ZETA0 * (w0 * h) ** 2 / 12
    t_, E = C.thickness_and_E(C.D0 * S * strip_theory.T(h)[0] * strip.SCALE, C.Y0 * strip.SCALE)
    kw = dict(rho_a=C.RHO_A * strip.SCALE, E=E, nu=C.NU, t=t_, beta=2 * zeta / w0, h=h, integrator="discrete",
              pins=np.where(pts[:, 0] <= 1e-12)[0], area=(strip.L + dx) * strip.W)
    m = (mjcloth.build(pts, tris, elastic2d="both", **kw) if stretch == "membrane" else
         mjcloth.build(pts, tris, elastic2d="bend", edge_equality=True, **kw))
    d = mujoco.MjData(m)
    q, v = mjcloth.vertex_dofs(m, len(pts))
    free = q[:, 2] >= 0
    shape = strip.phi(pts[free, 0]) / strip.phi(np.array([strip.L]))[0]
    d.qvel[v[free, 2]] = strip.U_TIP * w0 * shape
    frames = [pts.copy()]
    for _ in range(int(round(STRIP_PERIODS * 2 * np.pi / w0 / FRAME))):
        for _ in range(int(round(FRAME / h))):
            mujoco.mj_step(m, d)
        x = pts.copy()
        x[free] += d.qpos[q[free]]
        frames.append(x)
    return pts, tris, ~free, frames


def strip_gs():
    """Genesis's strip as runs/genesis_ipc_strip.run builds it, kappa* = (D/2) T(h) / S_D(dx)."""
    from engines import genesis_ipc_cloth as G
    from runs import genesis_ipc_strip as GS
    n, h = STRIP_N, STRIP_H
    pts, tris, dx = strip.mesh("alternating", n)
    w0 = strip.omega_continuum()
    ratio = (w0 / GS.predicted("alternating", n, h)["omega_s"]) ** 2
    fixed = pts[:, 0] <= 1e-12
    shape = strip.phi(pts[:, 0]) / strip.phi(np.array([strip.L]))[0]
    shape[fixed] = 0.0
    vel = np.zeros_like(pts)
    vel[:, 2] = strip.U_TIP * w0 * shape
    scene, ent, _ = G.build(pts, tris, h, G.material(C.D0 * ratio, C.Y0, C.RHO_A, membrane=GS.MEMBRANE), fixed,
                            velocity=vel)
    frames = [pts.copy()]
    try:
        for _ in range(int(round(STRIP_PERIODS * 2 * np.pi / w0 / FRAME))):
            for _ in range(int(round(FRAME / h))):
                scene.step()
            frames.append(ent.get_verts_pos().reshape(-1, 3).cpu().numpy().astype(float))
    finally:
        G.release(scene)
    return pts, tris, fixed, frames


def sheet(method):
    """swing.py's run of the method, read at every vertex every FRAME; the sheet turned upright: its plane x-z, the
    held edge on top, the motion along y."""
    from runs import swing as SW
    pts, tris, held, _ = SW.sheet(SHEET_N)
    SW.points = lambda: pts[:, :2]                                   # P1 at a vertex: that vertex
    SW.times = lambda: FRAME * np.arange(1, int(round(SW.DURATION / FRAME)) + 1)
    gt = SW.GroundTruth()
    row, t, u = SW.ipc_run(SHEET_N, SHEET_K, gt) if method == "gs" else SW.mujoco_run(method, SHEET_N, SHEET_K, gt)
    assert not row["cut"], row
    upright = np.c_[pts[:, 0] - SW.W / 2, pts[:, 2], pts[:, 1] + 0.05]
    frames = [upright.copy()]
    for ui in u:
        x = upright.copy()
        x[:, 1] += ui
        frames.append(x)
    return upright, tris, held, frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["strip", "sheet"])
    ap.add_argument("method", choices=["mj_membrane", "mj_edge", "gs"])
    a = ap.parse_args()
    if a.what == "strip":
        pts, tris, held, frames = strip_gs() if a.method == "gs" else strip_mj(a.method.split("_")[1])
    else:
        pts, tris, held, frames = sheet(a.method)
    OUT.mkdir(parents=True, exist_ok=True)
    n = STRIP_N if a.what == "strip" else SHEET_N
    length = strip.L if a.what == "strip" else 0.4
    np.savez_compressed(OUT / f"{a.method}_{a.what}.npz", tris=tris, held=held, x=np.array(frames, np.float32),
                        t=FRAME * np.arange(len(frames)), n=n, dx=length / n, kind=a.what)
    u = np.abs(np.array(frames) - frames[0]).max()
    print(a.what, a.method, f"{len(frames)} frames, largest displacement {u * 1e3:.3g} mm")

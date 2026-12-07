"""Peirce's cantilever (ASTM D1388, BS 3356) of the real fabrics with cantilever data, in Genesis 1.5.0 (kappa by edge)
and MuJoCo 4.0.0 (float64, `discrete`, elastic membrane, lumped masses), built with recipe.py's constructors and the
strip's stiffness (recipe.bending(..., "strip", dx)).

The test slides a strip over the edge of a platform until its tip meets a line at 41.5 deg below the edge; the
overhang O is twice the bending length c = (D / rho_A g)^(1/3) (the exact elastica: O = 2.0004 c, runs/peirce.py).
Here the strip is clamped flat at the edge with O = 2.0004 c_model, c_model the bending length of the isotropic
cloth the simulation is given (D = sqrt(D_warp D_weft), BS 3356's "overall" rigidity); read the tip's chord angle and
from it, through the elastica, the bending length the simulation shows, c_sim.  Against the measured warp and weft
bending lengths: what the isotropic cloth gives in either direction.

The strip: 10 cells across (square cells, width 10 dx, about ASTM's 25 mm), n cells over the overhang, the column at
x <= 0 held; settled under gravity (Genesis: backward Euler at 50 ms to a step under 1e-9 m; MuJoCo: a joint
damping, 3 s at 1 ms, as runs/peirce.py).

  python runs/real_peirce.py run --c 0.0171 --dx 2.5e-3 --engine genesis
  python runs/real_peirce.py all [--engine mujoco]      # every fabric of real_cloth.CANTILEVER, results/real_cloth/peirce_*.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

import recipe as R  # noqa: E402
from theory import common as C  # noqa: E402
from theory import meshes  # noqa: E402
from runs.peirce import elastica, lam_41  # noqa: E402

OUT = C.RESULTS / "real_cloth"
ACROSS = 10                 # cells across the strip
RHO_A = 0.2                 # kg/m^2: the cantilever depends on c alone; D = rho_A g c^3
Y = 1000.0
GS_H = 0.05
MJ_H, MJ_SETTLE = 1e-3, 3.0


def strip(c, dx_target):
    """The strip with overhang O = lam_41 c on n = floor(O / dx_target) cells (dx = O / n, at least dx_target), and
    one held column behind the edge."""
    O = lam_41() * c
    n = int(np.floor(O / dx_target + 1e-9))
    dx = O / n
    pts, tris = meshes.make("alternating", O + dx, ACROSS * dx, n + 1, ACROSS)
    pts = pts.copy()
    pts[:, 0] -= dx
    return pts, tris, dx, O


def chord(pts, x, O):
    tip = np.isclose(pts[:, 0], O)
    return float(np.arctan2(-(x[tip, 2] - pts[tip, 2]).mean(), x[tip, 0].mean()))


def c_from_angle(theta, O):
    """The bending length whose elastica, at overhang O, has the chord angle theta."""
    from scipy.optimize import brentq
    lam = brentq(lambda l: elastica(l)[0] - theta, 0.3, 3.5)      # chord 0.3 to 73 deg
    return O / lam


def genesis(c, dx_target):
    import genesis as gs
    from engines import genesis_ipc_cloth as G
    from engines.genesis_static import settle
    pts, tris, dx, O = strip(c, dx_target)
    D = RHO_A * C.G * c ** 3
    R.genesis_init()
    held = pts[:, 0] <= 1e-12
    sc = gs.Scene(sim_options=gs.options.SimOptions(dt=GS_H, substeps=1, gravity=(0.0, 0.0, -C.G)),
                  coupler_options=gs.options.IPCCouplerOptions(**R.genesis_ipc_options(contact=False)),
                  show_viewer=False)
    ent = R.genesis_cloth(sc, pts, tris, D=D, Y=Y, rho_a=RHO_A, half_thickness=5e-4, task="strip", dx=dx,
                          fixed=held)
    sc.build()
    t0 = time.time()
    x, move, steps = settle(sc, ent, steps=2000, tol=1e-9)
    wall = time.time() - t0
    G.release(sc)
    return dict(dx=dx, O=O, theta=chord(pts, x, O), move=move, steps=steps, wall=wall,
                stiffness_ratio=R.bending("genesis", "strip", dx))


def mujoco(c, dx_target):
    import mujoco as mj
    from engines import mjcloth
    pts, tris, dx, O = strip(c, dx_target)
    D = RHO_A * C.G * c ** 3
    k = R.bending("mujoco", "strip", dx, masses="lumped")
    pins = np.flatnonzero(pts[:, 0] <= 1e-12)
    m = R.mujoco_cloth(pts, tris, D=D * k, Y=Y, rho_a=RHO_A, h=MJ_H, pins=pins)
    q, dof = mjcloth.vertex_dofs(m, len(pts))
    w1 = np.sqrt(C.G / O)
    d = R.mujoco_data(m, joint_damping=mjcloth.vertex_mass(m).max() * 4 * w1)
    t0 = time.time()
    for _ in range(int(round(MJ_SETTLE / MJ_H))):
        mj.mj_step(m, d)
    free = q[:, 2] >= 0
    x = pts.copy()
    x[free] += d.qpos[q[free]]
    return dict(dx=dx, O=O, theta=chord(pts, x, O), speed=float(np.abs(d.qvel).max()), wall=time.time() - t0,
                stiffness_ratio=k)


def run(engine, c, dx_target):
    r = (genesis if engine == "genesis" else mujoco)(c, dx_target)
    r["c_sim"] = c_from_angle(r["theta"], r["O"])
    return dict(engine=engine, c=c, dx_target=dx_target, theta_deg=np.degrees(r["theta"]),
                c_sim_over_c=r["c_sim"] / c, **r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "all"])
    ap.add_argument("--engine", default="genesis", choices=["genesis", "mujoco"])
    ap.add_argument("--c", type=float, default=0.015)
    ap.add_argument("--dx", type=float, default=2.5e-3)
    a = ap.parse_args()
    if a.what == "run":
        print(json.dumps(run(a.engine, a.c, a.dx)))
    else:
        from theory import real_cloth
        OUT.mkdir(parents=True, exist_ok=True)
        rows = []
        for name, c in real_cloth.cantilever_c().items():
            for dx in (5e-3, 2.5e-3):
                r = run(a.engine, c, dx)
                rows.append(dict(fabric=name, **r))
                print(name, f"c {c * 1e3:.2f} mm dx {r['dx'] * 1e3:.2f} mm theta {r['theta_deg']:.3f} deg "
                      f"c_sim/c {r['c_sim_over_c']:.4f}", flush=True)
        (OUT / f"peirce_{a.engine}.json").write_text(json.dumps(rows, indent=1))

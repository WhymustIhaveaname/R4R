"""Step 0a: a large motion, sim against sim.  Coltraro's polyester A2 shaken on a hanger.

The cloth is the marker grid's own rectangle, 0.58 x 0.42 m, with markers 1 and 5 as its upper
corners.  Two mocap bodies follow the tracked corners (linear interpolation of the 120 Hz data);
an equality `connect` ties each to its corner vertex.  The cloth starts flat and hanging at the
first frame, settles for SETTLE s under a joint damping, which is then removed.  Read: the
vertices at the 20 markers' places, at the data's times.  No air, no self-contact.

Meshes have nx = 4k, ny = 3k cells, so that every marker sits on a vertex (dx about 14.5 cm / k).

  uv run python shake.py --k 8 --h 1e-3          # one run, saved in results/shake_mj/
"""

import argparse
import json
import time

import numpy as np
import mujoco

import coltraro
import common as C
import meshes
import mjcloth

TAKE = "polyester_A2_shake_fast_hanger.csv"
WIDTH, HEIGHT = 0.58, 0.42
SETTLE = 1.0
OUT = C.RESULTS / "shake_mj"


def build(k, h, kind="grid", arm="both", D_ratio=1.0, rho_a=coltraro.DENSITY["polyester"],
          t_end=None, connect_tc=None):
    """The cloth hanging from its two mocap corners at the take's first frame, settled.
    Returns m, d, the take (t from 0, P), the corners' mocap ids, the markers' vertices, their
    rest positions and their dofs."""
    t_data, P, _ = coltraro.load(TAKE)
    t_data = t_data - t_data[0]
    if t_end is not None:
        keep = t_data <= t_end
        t_data, P = t_data[keep], P[keep]
    nx, ny = 4 * k, 3 * k
    pts, tris = meshes.make(kind, WIDTH, HEIGHT, nx, ny)
    # the cloth's plane at frame 0: u from corner 1 to corner 5, v straight down
    c1, c5 = P[0, 0], P[0, 4]
    eu = (c5 - c1) / np.linalg.norm(c5 - c1)
    ev = np.array([0, 0, -1.0]) - eu * eu[2]
    ev /= np.linalg.norm(ev)
    world = c1 + pts[:, :1] * eu + (HEIGHT - pts[:, 1:2]) * ev
    # meshes put v = 0 at the bottom; flip so that row 0 is the top edge
    corner_ids = [int(np.argmin(np.linalg.norm(pts[:, :2] - [0, HEIGHT], axis=1))),
                  int(np.argmin(np.linalg.norm(pts[:, :2] - [WIDTH, HEIGHT], axis=1)))]
    uv = coltraro.material_coords("A2") * [WIDTH / 0.594, 1.0]
    marker_ids = [int(np.argmin(np.linalg.norm(pts[:, :2] - [u, HEIGHT - v], axis=1))) for u, v in uv]
    tc = connect_tc if connect_tc is not None else max(2 * h, 0.005)
    mocap = "".join(f'<body name="m{i}" mocap="true" pos="{p[0]} {p[1]} {p[2]}"/>'
                    for i, p in enumerate((c1, c5)))
    t_, E = C.thickness_and_E(C.D0 * D_ratio)
    xml = mjcloth.xml(world, tris, rho_a=rho_a, E=E, nu=C.NU, t=t_, h=h, integrator="discrete",
                      elastic2d=arm, gravity=(0, 0, -C.G), area=WIDTH * HEIGHT, extra_world=mocap)
    eq = "".join(f'<connect body1="m{i}" body2="cloth_{v}" anchor="0 0 0" solref="{tc} 1"/>'
                 for i, v in enumerate(corner_ids))
    xml = xml.replace("</worldbody>", f"</worldbody><equality>{eq}</equality>")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    mid = [m.body(f"m{i}").mocapid[0] for i in range(2)]
    m.dof_damping[:] = mjcloth.vertex_mass(m).max() * 20.0 / SETTLE
    for _ in range(int(round(SETTLE / h))):
        mujoco.mj_step(m, d)
    m.dof_damping[:] = 0.0
    d.qvel[:] = 0.0
    return m, d, t_data, P, mid, marker_ids, world, q


def drive(d, mid, t_data, P, t):
    """The two corners at time t, interpolated linearly in the take."""
    for i, c in enumerate((0, 4)):
        d.mocap_pos[mid[i]] = [np.interp(t, t_data, P[:, c, a]) for a in range(3)]


def run(k, h, kind="grid", arm="both", D_ratio=1.0, rho_a=coltraro.DENSITY["polyester"],
        t_end=None, connect_tc=None):
    m, d, t_data, P, mid, marker_ids, world, q = build(k, h, kind, arm, D_ratio, rho_a, t_end, connect_tc)
    out = np.zeros((len(t_data), len(marker_ids), 3))
    out[0] = world[marker_ids] + d.qpos[q[marker_ids]]
    t0 = time.time()
    j = 1
    n_steps = int(np.ceil(t_data[-1] / h))
    for s in range(n_steps):
        t_next = (s + 1) * h
        drive(d, mid, t_data, P, t_next)
        mujoco.mj_step(m, d)
        x = world[marker_ids] + d.qpos[q[marker_ids]]
        while j < len(t_data) and t_data[j] <= t_next + 1e-12:
            out[j] = x       # sample-and-hold at the step that reaches the data's time
            j += 1
        if not np.all(np.isfinite(x)):
            out[j:] = np.nan
            break
    wall = time.time() - t0
    nx = 4 * k
    return t_data, out, dict(k=k, h=h, kind=kind, arm=arm, D_ratio=D_ratio, dx=WIDTH / nx,
                             nvert=len(world), wall=wall, speed=t_data[-1] / wall)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--h", type=float, default=5e-3)
    ap.add_argument("--kind", default="grid")
    ap.add_argument("--arm", default="both")
    ap.add_argument("--D", type=float, default=1.0)
    ap.add_argument("--t_end", type=float, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t, x, info = run(a.k, a.h, a.kind, a.arm, a.D, t_end=a.t_end)
    tag = f"{a.kind}_{a.arm}_k{a.k}_h{a.h * 1e3:g}ms_D{a.D:g}" + (f"_t{a.t_end:g}" if a.t_end else "")
    np.savez(OUT / f"{tag}.npz", t=t, x=x)
    (OUT / f"{tag}.json").write_text(json.dumps(info, indent=1))
    print(tag, info)

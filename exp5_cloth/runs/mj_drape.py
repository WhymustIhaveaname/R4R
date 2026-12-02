"""The drape in MuJoCo 4.0.0 (float64), flex with `discrete`: the 30 x 30 cm rag on a 21 cm disc, at rest.  The
stretch in two ways: the elastic membrane ("membrane", elastic2d="both") or edge equalities ("edge",
elastic2d="bend"; their solref time constant goes with dx, the pilot's counterterm, but not under 2 h, which
`discrete` allows).  MJWarp cannot run it: its flex makes false contacts on a cylinder (`mjwarp` below).

The disc has no friction and the rag's centre vertex is held on it.  The rag starts flat on the disc, every vertex
at a random height of 0 to 0.1 mm (the seed: one placement), and falls under a joint damping on every vertex, RATE
times its mass, until the drape coefficient stays within REST for 3 s.  Which folds it lands on depends on the
start: one state's coefficient hardly moves with the rigidity, the mean over the placements does (as
rigidity^(1/3)), as in the test itself, which averages placements.  Read: the drape coefficient,
(A_projected - A_disc) / (A_cloth - A_disc), and the number of folds around the rim.  The bending rigidity given is
k D, D = 5 uN m; Y = 1000 N/m.  The vertices' masses are a third of their triangles' areas ("lumped"), not
flexcomp's equal ones, under which a boundary vertex carries twice its share and the rim hangs lower.

  python runs/mj_drape.py run --stretch membrane --n 30 --k 1.5 --seed 3 [--trace]   # prints the run
  python runs/mj_drape.py scan --stretch membrane [--part 0/48]    # every mesh, rigidity and placement of the figures,
                                                              # one core each: results/drape_mj/*.json
  python runs/mj_drape.py compare --stretch membrane [--part 0/48] # every mesh at D and at the strip's D*, COMPARE
                                                              # placements each (plots/plot_drape.py)
  python runs/mj_drape.py fits --stretch membrane                  # D* per mesh
  python runs/mj_drape.py mjwarp                                   # MJWarp's contacts on the disc against MuJoCo's
"""

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from theory import meshes  # noqa: E402
from engines import mjcloth  # noqa: E402
from theory.rag import DISC_R, DISC_TOP, projected_area  # noqa: E402

OUT = C.RESULTS / "drape_mj"
H = 1e-3
TAU_CONTACT = 5e-3          # s, the contacts' solref time constant: the rag sinks 0.03 mm into the disc
TAU_EDGE = 0.21e-3          # s per mm of dx: the pilot's slope of the edge equalities' time constant
RATE = 5.0                  # 1/s: the joint damping over a vertex's mass, near critical for the slowest folds
T_MIN, T_MAX = 6.0, 60.0    # s: read no sooner, give up no later
REST = 3e-5                 # at rest when the coefficient stays within REST over 3 s
KS = (1.0, 1.5, 2.2)        # the rigidities, in D
PLACEMENTS = {20: 16, 24: 16, 30: 16, 40: 16, 50: 8}      # cells a side -> seeds 1 .. this; 50 the reference
COMPARE = 16                # placements of compare: each mesh at D (k = 1) and at the strip's D* (renormalized)


def build(stretch, n, k, seed=None, masses="lumped"):
    """The model, the mesh, and the boundary vertices in order around the rim.  seed: the rag starts with a random
    height of 0 to 0.1 mm on every vertex, to sample the states it can fold into.  masses: "equal", as flexcomp
    makes them (a boundary vertex then carries twice its share), or "lumped", a third of its triangles' areas."""
    assert n % 2 == 0, "an even n has a centre vertex to hold"
    dx = C.RAG_SIDE / n
    pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
    pts = pts.copy()
    pts[:, :2] -= C.RAG_SIDE / 2
    pts[:, 2] = DISC_TOP + C.RAG_RADIUS
    centre = int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))
    if seed is not None:
        bump = np.random.default_rng(seed).uniform(0, 1e-4, len(pts))
        bump[centre] = 0
        pts[:, 2] += bump
    t, E = C.thickness_and_E(k * C.D0)
    contact = f'<contact contype="1" conaffinity="1" condim="1" solref="{TAU_CONTACT} 1" selfcollide="none"/>'
    disc = f'<geom type="cylinder" size="{DISC_R} {DISC_TOP / 2}" pos="0 0 {DISC_TOP / 2}" solref="{TAU_CONTACT} 1"/>'
    kw = dict(elastic2d="both") if stretch == "membrane" else dict(
        elastic2d="bend", edge_equality=True, edge_solref=(max(2 * H, TAU_EDGE * dx * 1e3), 1.0))
    m = mjcloth.build(pts, tris, rho_a=C.RAG_RHO_A, E=E, nu=C.NU, t=t, h=H, integrator="discrete",
                      gravity=(0, 0, -C.G), contact=True, contact_xml=contact, radius=C.RAG_RADIUS,
                      extra_world=disc, pins=[centre], **kw)
    _, dof = mjcloth.vertex_dofs(m, len(pts))
    free = dof[:, 0] >= 0
    body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    if masses == "lumped":
        flat = np.c_[pts[:, :2], np.zeros(len(pts))]
        p = flat[tris]
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        mv = np.zeros(len(pts))
        np.add.at(mv, tris.ravel(), np.repeat(C.RAG_RHO_A * area / 3, 3))
        m.body_mass[body[free]] = mv[free]
        mujoco.mj_setConst(m, mujoco.MjData(m))           # what MuJoCo derives from the masses
    m.dof_damping[dof[free].ravel()] = RATE * np.repeat(m.body_mass[body[free]], 3)
    half = C.RAG_SIDE / 2 - 1e-9
    rim = np.flatnonzero((np.abs(pts[:, 0]) > half) | (np.abs(pts[:, 1]) > half))
    rim = rim[np.argsort(np.arctan2(pts[rim, 1], pts[rim, 0]))]
    return m, pts, tris, rim


def folds(z):
    """The number of folds around the rim: the maxima of its height that stand 1 mm or more over their valleys."""
    z = np.asarray(z) - np.min(z)
    z = np.roll(z, -int(np.argmin(z)))
    count, low, high, rising = 0, z[0], z[0], True
    for v in z[1:]:
        if rising:
            high = max(high, v)
            if high - v > 1e-3 and high - low > 1e-3:
                count, rising, low = count + 1, False, v
        else:
            low = min(low, v)
            if v - low > 1e-3:
                rising, high = True, v
    return count


def run(stretch, n, k, seed=None, masses="lumped", trace=False):
    m, pts, tris, rim = build(stretch, n, k, seed, masses)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    free = q[:, 0] >= 0
    d = mujoco.MjData(m)
    a_disc = np.pi * DISC_R ** 2
    t0 = time.time()
    t, history = 0.0, []
    while t < T_MAX:
        for _ in range(500):
            mujoco.mj_step(m, d)
        t += 500 * H
        x = pts.copy()
        x[free] += d.qpos[q[free]]
        history.append((projected_area(x, tris) - a_disc) / (C.RAG_SIDE ** 2 - a_disc))
        last = history[-7:]                                           # 3 s
        if trace:
            print(f"  t {t:5.1f} s  drape {history[-1]:.5f}  folds {folds(x[rim, 2])}", flush=True)
        if t >= T_MIN and len(last) == 7 and max(last) - min(last) < REST:
            break
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    strain = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) / np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1) - 1
    z = x[rim, 2]
    return dict(stretch=stretch, n=n, k=k, seed=seed, masses=masses, dx=C.RAG_SIDE / n, engine="mj",
                drape=history[-1], folds=folds(z), drift=float(max(last) - min(last)), t=t,
                edge_strain=float(strain.max()), rim_drop=float(DISC_TOP - z.min()), min_z=float(x[:, 2].min()),
                wall=time.time() - t0)


def mjwarp(n=12):
    """Why MJWarp cannot run this: the flat rag 0.1 mm into the disc's top, the contacts of MuJoCo and of MJWarp.
    MJWarp's triangle-against-cylinder routine measures the edges of a triangle with one vertex over the cap against
    the axis's end: contacts with a horizontal normal and a depth of millimetres, which throw the rag off."""
    import mujoco_warp as mjw
    import warp as wp
    wp.config.quiet = True
    m = build("membrane", n, 1.5)[0]
    d = mujoco.MjData(m)
    d.qpos[2::3] = -1e-4
    mujoco.mj_forward(m, d)
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nconmax=4000, njmax=20000)
    mjw.forward(mw, dw)
    count = int(dw.nacon.numpy()[0])
    nz = np.abs(dw.contact.frame.numpy()[:count, 0, 2])
    dist = 1e3 * dw.contact.dist.numpy()[:count]
    print(f"MuJoCo: {d.ncon} contacts, every normal within {np.degrees(np.arccos(np.abs(d.contact.frame[:, 2]).min())):.3f} "
          f"degrees of vertical, depth {-1e3 * d.contact.dist.min():.3f} mm at most")
    print(f"MJWarp: {count} contacts, {(nz < 0.5).sum()} of them horizontal, depth {-dist[nz < 0.5].max():.2f} to "
          f"{-dist[nz < 0.5].min():.2f} mm")


@functools.lru_cache(None)
def _strip_table():
    """The pilot's counterterm with the drape's masses, lumped by area: D*/D = strip_theory.S with lumped masses."""
    from theory import strip_theory
    ns = range(34, 3, -1)
    return np.array([100.0 / n for n in ns]), np.array([strip_theory.S("alternating", n, 1, True)[0] for n in ns])


def strip_S(dx_mm):
    """The pilot's counterterm with lumped masses at any dx, interpolated between the meshes with a whole number of cells on the strip's 10 cm
    (2.9 to 25 mm)."""
    return float(np.interp(dx_mm, *_strip_table()))


def renormalized(n):
    """The strip's D*/D on the mesh of n cells a side, as the runs of compare are named (4 decimals)."""
    return round(strip_S(C.RAG_SIDE / n * 1e3), 4)


def fits(stretch):
    """Per mesh, D*/D at which the mean drape coefficient over the placements is the finest mesh's at the strip's
    D*.  The coefficient goes as k^(1/3) (the overhang bends within a bending length of the disc's edge; the means
    give 0.31 to 0.43), so a mesh's level is the mean of ln(coefficient) - ln(k) / 3 over its runs.
    Returns [(dx in mm, D*/D, its relative standard error, the strip's S, the number of runs)], the finest last."""
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{stretch}_n*_k*_s*.json"))]
    level = {}
    for n in sorted({r["n"] for r in runs}):
        v = np.array([np.log(r["drape"]) - np.log(r["k"]) / 3 for r in runs if r["n"] == n])
        level[n] = (v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v))
    n_ref = max(level)
    theory = {n: strip_S(C.RAG_SIDE / n * 1e3) for n in level}
    return [(C.RAG_SIDE / n * 1e3, theory[n_ref] * float(np.exp(3 * (level[n_ref][0] - level[n][0]))),
             3 * level[n][1], theory[n], level[n][2]) for n in sorted(level)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "scan", "compare", "fits", "mjwarp"])
    ap.add_argument("--stretch", default="membrane", choices=["membrane", "edge"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--k", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--masses", default="lumped", choices=["lumped", "equal"])
    ap.add_argument("--part", default="0/1", help="scan: this share of the runs, i/N")
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()
    if a.what == "mjwarp":
        mjwarp()
    elif a.what == "fits":
        for dx, k_star, se, th, count in fits(a.stretch):
            print(f"dx {dx:.3g} mm  D*/D {k_star:.3f} +- {k_star * se:.3f}  theory {th:.3f}  ({100 * (k_star / th - 1):+.1f}%)  {count} runs")
    elif a.what == "run":
        print(json.dumps(run(a.stretch, a.n, a.k, a.seed, a.masses, a.trace)))
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        i, parts = map(int, a.part.split("/"))
        # by placement, then the finest mesh first: what is done at any time is balanced
        if a.what == "scan":
            todo = [(n, k, seed) for seed in range(1, max(PLACEMENTS.values()) + 1)
                    for n in sorted(PLACEMENTS, reverse=True) if seed <= PLACEMENTS[n] for k in KS]
        else:
            todo = [(n, k, seed) for seed in range(1, COMPARE + 1) for n in sorted(PLACEMENTS, reverse=True)
                    for k in (renormalized(n), 1.0)]
        for n, k, seed in todo[i::parts]:
            p = OUT / f"{a.stretch}_n{n}_k{k:g}_s{seed}.json"
            if p.exists():
                continue
            r = run(a.stretch, n, k, seed)
            p.write_text(json.dumps(r, indent=1))
            print(p.stem, f"drape {r['drape']:.4f} folds {r['folds']} drift {r['drift']:.1e} t {r['t']:g} s "
                  f"strain {r['edge_strain']:.1e} {r['wall']:.0f} s", flush=True)

"""The lift and the drape in Genesis 1.5.0, the FEM cloth through libuipc: a rag lifted by one edge and a rag draped
over a disc, each solved for equilibrium by backward Euler at a long step (its fixed point is the static
equilibrium at any h), with gravity and contact.

lift:  the 30 x 30 cm rag (common.RAG_SIDE, rho_A = 0.2 kg/m^2, D = 5 uN m) on the table, the strip x <= JAW of
       its edge x = 0 held flat at height Z (a gripper's jaws, 10 cm: half the rag off the table); the rest hangs
       from the jaws or lies on the table.  It starts hanging as the column chain (discrete_elastica) at its kappa.
       Read: the area under the lifted rag per unit width, int (z - z_rest) dx dy / W over the free part, m^2/m,
       z_rest the height of the far edge's settled strip.  The references: the heavy elastica (theory/rag.py), and the
       same lift solved for equilibrium on the same mesh with libuipc's energies (theory/genesis_ipc_statics.py).  --mu 0: a
       frictionless table, as the elastica assumes.
drape: the same rag dropped on a disc of 21 cm diameter (Garcia-Camacho et al.'s drape test, as for the Household
       Cloth Object Set), frictionless, the rag's centre held.  Read: the drape coefficient,
       (A_projected - A_disc) / (A_cloth - A_disc), one placement a run (--seed); the mean over the placements
       is the reading.

Both: the alternating mesh, n x n cells, self-contact off, d_hat = 1 mm, eps_v = 0.1 mm/s, the membrane physical
(lambda = Y/2, mu = Y/4); kappa = k (D/2), k given.

  python engines/genesis_static.py lift --n 30 --k 0.8 --mu 0     # results/static_gs/lift_n30_k0.8_mu0.json
  python engines/genesis_static.py drape --n 30 --k 0.45 --seed 3   # results/static_gs/drape_n30_k0.45_s3.json
  ... --video     # for plots/video.py, results/video/gs_{lift,drape}.npz: the drape's every step; the lift as the
                  # jaws rise from the table, the equilibrium at each of LIFT_STEPS heights in turn (lift_path)
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from theory import meshes  # noqa: E402
from theory.rag import DISC_R, DISC_TOP, JAW, Z_LIFT, discrete_elastica, lifted_area, projected_area  # noqa: E402

OUT = C.RESULTS / "static_gs"
D_HAT, EPS_V = 1e-3, 1e-4
H = 0.05                    # s, the long step; backward Euler's fixed point is the equilibrium
STEPS = 400


def cloth_slot(coupler):
    """The cloth's geometry and rest geometry in libuipc's scene."""
    from uipc.backend import SceneVisitor
    from uipc.geometry import SimplicialComplexSlot
    from genesis.engine.couplers.ipc_coupler.utils import read_ipc_geometry_metadata
    vis = SceneVisitor(coupler._ipc_scene)
    rest = {s.id(): s for s in vis.rest_geometries()}
    for slot in vis.geometries():
        if isinstance(slot, SimplicialComplexSlot) and slot.geometry().meta().find("solver_type") is not None:
            meta = read_ipc_geometry_metadata(slot.geometry())
            if meta is not None and meta[0] == "cloth":
                return slot.geometry(), rest[slot.id()].geometry()
    raise RuntimeError("no cloth in the scene")


def scene(pts, tris, k, fixed=None, fixed_pos=None, rigid=(), start=None):
    """A Genesis scene: the rag, gravity, contact with the rigid bodies rigid = [(morph, friction)]."""
    import genesis as gs
    from engines import genesis_ipc_cloth as G
    G.init()
    r = C.RAG_RADIUS
    mat = dict(E=C.Y0 / (4 * r), nu=G.NU_GS, rho=C.RAG_RHO_A / (2 * r), thickness=r, bending_stiffness=k * C.D0 / 2,
               friction_mu=1.0)
    os.makedirs(G.SCRATCH, exist_ok=True)
    fd, obj = tempfile.mkstemp(suffix=".obj", dir=G.SCRATCH)
    os.close(fd)
    with open(obj, "w") as f:
        f.writelines(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in pts)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in tris)
    info = {}

    def hook(coupler):
        from uipc import builtin, view
        geo, rest = cloth_slot(coupler)
        x = geo.positions().view().reshape(-1, 3)
        assert x.shape == pts.shape and np.abs(x - pts).max() < 1e-12, "Genesis reordered the mesh"
        view(geo.triangles().find("lambda"))[:] = C.Y0 / 2
        view(geo.triangles().find("mu"))[:] = C.Y0 / 4
        view(geo.meta().find(builtin.self_collision))[:] = 0
        if fixed is not None:
            view(geo.vertices().find(builtin.is_fixed))[:] = np.asarray(fixed, int)
            p = pts.copy() if start is None else np.array(start, float)
            p[fixed] = fixed_pos
            view(geo.positions())[:] = p[:, :, None]
        info["masses"] = mat["rho"] * rest.vertices().find(builtin.volume).view().ravel().copy()

    G._HOOK = hook
    try:
        sc = gs.Scene(
            sim_options=gs.options.SimOptions(dt=H, substeps=1, gravity=(0.0, 0.0, -C.G)),
            coupler_options=gs.options.IPCCouplerOptions(
                contact_enable=True, contact_d_hat=D_HAT, contact_eps_velocity=EPS_V,
                contact_friction_enable=True, enable_rigid_ground_contact=False, **G.TOL),
            show_viewer=False)
        ent = sc.add_entity(gs.morphs.Mesh(file=obj), gs.materials.FEM.Cloth(**mat))
        for morph, mu in rigid:
            sc.add_entity(morph, material=gs.materials.Rigid(coup_type="ipc_only", coup_friction=mu))
        sc.build()
    finally:
        G._HOOK = None
        os.remove(obj)
    return sc, ent, info["masses"]


def settle(sc, ent, steps=STEPS, tol=1e-6, about_axis=False, frames=None):
    """Step until the largest move per step is below tol, or steps run out; the positions and the last move.
    about_axis: the move is that of the height and of the distance from the z axis, so that a rag turning about the
    axis as a whole (nothing stops that on a frictionless disc) counts as at rest.  frames: a list to which the
    positions at the start and after every step are added."""
    shape = (lambda x: np.c_[np.hypot(x[:, 0], x[:, 1]), x[:, 2]]) if about_axis else (lambda x: x)
    x0 = ent.get_verts_pos().reshape(-1, 3).cpu().numpy().astype(float)
    if frames is not None:
        frames.append(x0)
    move = np.inf
    for i in range(steps):
        sc.step()
        x = ent.get_verts_pos().reshape(-1, 3).cpu().numpy().astype(float)
        if frames is not None:
            frames.append(x)
        move = float(np.abs(shape(x) - shape(x0)).max())
        x0 = x
        if i > 20 and move < tol:
            break
    return x0, move, i + 1


def hanging(pts, n, k, Z, z0):
    """The rag hanging as the column chain at the jaws' height Z over the table (discrete_elastica with libuipc's
    bending 3 kappa per column edge), every row alike: a start, which the run moves to its own equilibrium."""
    dx = C.RAG_SIDE / n
    jc = int(np.floor(JAW / dx + 1e-9))
    xc, zc = discrete_elastica(dx, 3 * k * C.D0, Z, length=(n - jc) * dx, profile=True)
    i = np.round(pts[:, 0] / dx).astype(int)
    x = pts.copy()
    free = i > jc
    x[free, 0] = jc * dx + xc[i[free] - jc]
    x[:, 2] = z0 + np.where(free, np.clip(zc[np.clip(i - jc, 0, None)], 0, None), Z)
    return x


def lift(n, k, mu=C.MU_TABLE, Z=Z_LIFT, frames=None):
    import genesis as gs
    from engines import genesis_ipc_cloth as G
    G.init()
    pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
    pts = pts.copy()
    z0 = C.RAG_RADIUS + 1.05 * D_HAT
    pts[:, 2] = z0
    held = pts[:, 0] <= JAW + 1e-9
    start = hanging(pts, n, k, Z, z0)
    sc, ent, masses = scene(pts, tris, k, fixed=held, fixed_pos=start[held], rigid=[(gs.morphs.Plane(), mu ** 2)],
                            start=start)
    t0 = time.time()
    x, move, steps = settle(sc, ent, tol=1e-9, frames=frames)        # the hanging rag creeps: 1e-6 stops it early
    wall = time.time() - t0
    G.release(sc)
    z_rest = float(np.median(x[pts[:, 0] > C.RAG_SIDE - 0.05, 2]))     # the part that lies on the table, settled
    lifted = lifted_area(pts, x, tris, z_rest)
    Z_read = float(x[held, 2].mean() - z_rest)                         # the jaws over the settled rag
    return dict(n=n, k=k, mu=mu, dx=C.RAG_SIDE / n, lifted=lifted, Z=Z_read, z_rest=z_rest, move=move, steps=steps,
                wall=wall, tris=tris, held=held, x=x)


LIFT_STEPS = 20


def lift_path(n, k, mu=C.MU_TABLE):
    """The lift as the jaws rise from the table to Z_LIFT: the rag flat on it, then its equilibrium with the jaws at
    each of LIFT_STEPS heights, each run as lift's.  The table has no friction, so the last is the lift's own
    equilibrium, whatever the path.  (heights, positions, triangles, held)."""
    heights = Z_LIFT * np.arange(LIFT_STEPS + 1) / LIFT_STEPS
    frames = []
    for z in heights:
        if z == 0:
            pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
            x = pts.copy()
            x[:, 2] = C.RAG_RADIUS + 1.05 * D_HAT
            held = x[:, 0] <= JAW + 1e-9
        else:
            r = lift(n, k, mu, Z=z)
            x, tris, held = r["x"], r["tris"], r["held"]
            print(f"jaws at {z * 1e3:.1f} mm: {r['steps']} steps, last move {r['move']:.1e} m", flush=True)
        frames.append(x)
    return heights, frames, tris, held


def drape_mesh(n):
    """The rag centred on the disc's axis, flat at z = 0, and the vertex nearest the axis."""
    pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
    pts = pts.copy()
    pts[:, :2] -= C.RAG_SIDE / 2
    return pts, tris, int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))


def drape(n, k, seed, frames=None):
    """The rag dropped on a frictionless disc, the vertex nearest the axis held.  The rag folds in more than one way
    at one kappa (4 to 8 folds), and the drape coefficient differs between them by several percent, so one run is
    one placement: every vertex starts at a random height of 0 to 0.1 mm over the flat start (seed), and the
    coefficient is read as the mean over the placements, as the drape test reads it.  At rest when no vertex's
    height or distance from the axis moves 0.1 um in a 50 ms step (the coefficient is then steady to 1e-5; the
    placements differ by percents)."""
    import genesis as gs
    from engines import genesis_ipc_cloth as G
    G.init()
    pts, tris, centre = drape_mesh(n)
    pts[:, 2] = DISC_TOP + C.RAG_RADIUS + 1.05 * D_HAT
    start = pts.copy()
    start[:, 2] += np.random.default_rng(seed).uniform(0.0, 1e-4, len(pts))
    held = np.zeros(len(pts), bool)
    held[centre] = True
    disc = gs.morphs.Cylinder(pos=(0.0, 0.0, DISC_TOP / 2), radius=DISC_R, height=DISC_TOP, fixed=True)
    sc, ent, masses = scene(pts, tris, k, fixed=held, fixed_pos=pts[held], rigid=[(disc, 0.0)], start=start)
    t0 = time.time()
    x, move, steps = settle(sc, ent, steps=1000, tol=1e-7, about_axis=True, frames=frames)
    wall = time.time() - t0
    G.release(sc)
    a_disc = np.pi * DISC_R ** 2
    dc = (projected_area(x, tris) - a_disc) / (C.RAG_SIDE ** 2 - a_disc)
    turn = float(np.degrees(np.arctan2(x[0, 1], x[0, 0]) - np.arctan2(pts[0, 1], pts[0, 0])))
    return dict(n=n, k=k, seed=seed, dx=C.RAG_SIDE / n, drape=dc, folds=folds(x, pts), move=move, steps=steps,
                wall=wall, min_z=float(x[:, 2].min()), turned=turn, tris=tris, held=held)


def folds(x, pts):
    """The number of folds: the local minima of the rim's height around the rag (smoothed over 3 degrees)."""
    rim = (np.abs(np.abs(pts[:, 0]) - C.RAG_SIDE / 2) < 1e-9) | (np.abs(np.abs(pts[:, 1]) - C.RAG_SIDE / 2) < 1e-9)
    th = np.arctan2(pts[rim, 1], pts[rim, 0])
    o = np.argsort(th)
    z = np.interp(np.linspace(-np.pi, np.pi, 720, endpoint=False), th[o], x[rim, 2][o], period=2 * np.pi)
    zs = np.convolve(np.concatenate([z[-3:], z, z[:3]]), np.ones(7) / 7, mode="valid")
    lows = (zs < np.roll(zs, 1)) & (zs <= np.roll(zs, -1)) & (zs < zs.max() - 0.05 * (zs.max() - zs.min()))
    return int(lows.sum())


def tag(what, n, k, mu=None, seed=None):
    return f"{what}_n{n}_k{k:g}" + ("" if mu is None else f"_mu{mu:g}") + ("" if seed is None else f"_s{seed}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["lift", "drape"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--mu", type=float, default=None, help="the lift's table friction (default common.MU_TABLE)")
    ap.add_argument("--seed", type=int, default=0, help="the drape's placement")
    ap.add_argument("--video", action="store_true", help="keep every step's positions for plots/video.py")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frames = [] if a.video else None
    if a.what == "lift" and a.video:
        heights, frames, tris, held = lift_path(a.n, a.k, C.MU_TABLE if a.mu is None else a.mu)
        (C.RESULTS / "video").mkdir(exist_ok=True)
        np.savez_compressed(C.RESULTS / "video" / "gs_lift.npz", tris=tris, held=held, x=np.array(frames, np.float32),
                            jaws=heights, n=a.n)
        print("lift path", len(frames), "frames")
        sys.exit()
    if a.what == "lift":
        info = lift(a.n, a.k, frames=frames) if a.mu is None else lift(a.n, a.k, a.mu, frames=frames)
        name = tag(a.what, a.n, a.k, a.mu)
    else:
        info = drape(a.n, a.k, a.seed, frames=frames)
        name = tag(a.what, a.n, a.k, seed=a.seed)
    tris, held = info.pop("tris"), info.pop("held")
    info.pop("x", None)
    if a.video:
        (C.RESULTS / "video").mkdir(exist_ok=True)
        np.savez_compressed(C.RESULTS / "video" / f"gs_{a.what}.npz", tris=tris, held=held, x=np.array(frames, np.float32),
                            t=H * np.arange(len(frames)), k=a.k, n=a.n)
    else:
        (OUT / f"{name}.json").write_text(json.dumps(info, indent=1))
    print(name, json.dumps(info))

"""The pinch and the wipe (theory/grip.py) in Genesis 1.5.0, the FEM cloth through libuipc (IPC coupler), the rigid
bodies as libuipc's affine bodies (ABD, coup_type "ipc_only").

The cloth: the rag's rho_A, its membrane physical (lambda = Y/2, mu = Y/4 written into libuipc), kappa = 0.45 D/2
(no part of either test bends it much), self-contact off, the pilot's tolerances (genesis_ipc_cloth.TOL), friction
1 on the cloth so that a pair's friction (Genesis's geometric mean) is the rigid body's coup_friction's root.
Contact (SETTINGS): Genesis's defaults, d_hat = 1 cm and eps_v = 1 cm/s; the README's, 1 mm and 0.1 mm/s; and 1 mm
with 1 mm/s.  Everything starts 1.05 d_hat off what it will touch (README, section 3).

What Genesis does not offer is written into libuipc before the world starts (genesis_ipc_cloth._HOOK):
  pinch  the lower pad fixed; the upper pad free, joined to the lower one by libuipc's prismatic joint along z
         (AffineBodyPrismaticJoint, its strength GAMMA times the two masses: stiff, so the pad does not move along x),
         pressed by AffineBodyExternalBodyForce (0, 0, -N); the pull by FiniteElementExternalForce on the far edge's
         vertices, set every step by an animator.  No gravity.
  wipe   the table a plane, the plate a free box whose weight is N_WIPE (no plate-table contact: the barrier keeps the
         plate off the cloth); the drive (grip.pd_force on the last step's state) by AffineBodyExternalBodyForce,
         set every step by an animator.

  python engines/genesis_grip.py pinch --setting readme --dx 5 --h 1 --test ramp
  python engines/genesis_grip.py wipe --setting readme --dx 5 --h 1 --v 0.1
  python engines/genesis_grip.py grid [--part 0/2] [--reverse]     # every run of grid(), into results/grip/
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
from theory import grip as GR  # noqa: E402

OUT = C.RESULTS / "grip"
R = C.RAG_RADIUS
SETTINGS = {"default": (1e-2, 1e-2), "readme": (1e-3, 1e-4), "eps1mm": (1e-3, 1e-3)}   # (d_hat m, eps_v m/s)
GAMMA = 1e7                   # the prismatic joint's strength ratio (1/s^2): K = GAMMA (m_upper + m_lower) by libuipc's
                              # documentation, the pads 3 x 6 x 1 cm of 1000 kg/m^3, 0.018 kg each: 3.6e5 N/m.  The
                              # upper pad's move along x is recorded ("upper_pad_x_max": under 1 nm in a probe at 1 cm
                              # and 2 ms, where 3.6e5 N/m would give 2.5 um at mu N)
PINCH_POINTS = ((10, 1), (5, 1), (2.5, 1), (5, 2), (5, 5), (5, 10))      # (dx mm, h ms)
WIPE_POINTS = ((10, 1), (10, 2), (10, 5), (5, 2))


def _scene(pts, tris, h, setting, rigid, gravity, hook_extra):
    """A Genesis scene: the cloth (pts, tris), rigid = [(morph, friction, rho)], hook_extra(coupler, geo, rigid
    entities) called from the hook.  Returns (scene, cloth, rigid entities)."""
    import genesis as gs
    from uipc import builtin, view
    from engines import genesis_ipc_cloth as G
    G.init()
    d_hat, eps_v = SETTINGS[setting]
    mat = dict(E=C.Y0 / (4 * R), nu=G.NU_GS, rho=C.RAG_RHO_A / (2 * R), thickness=R,
               bending_stiffness=0.45 * C.D0 / 2, friction_mu=1.0)
    os.makedirs(G.SCRATCH, exist_ok=True)
    fd, obj = tempfile.mkstemp(suffix=".obj", dir=G.SCRATCH)
    os.close(fd)
    with open(obj, "w") as f:
        f.writelines(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in pts)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in tris)
    ents = []

    def hook(coupler):
        geo, _ = G.cloth_slots(coupler)          # the one cloth (genesis_static.cloth_slot before 2026-12-06)
        x = geo.positions().view().reshape(-1, 3)
        assert x.shape == pts.shape and np.abs(x - pts).max() < 1e-12, "Genesis reordered the mesh"
        view(geo.triangles().find("lambda"))[:] = C.Y0 / 2
        view(geo.triangles().find("mu"))[:] = C.Y0 / 4
        view(geo.meta().find(builtin.self_collision))[:] = 0
        hook_extra(coupler, geo, ents)

    G._HOOK = hook
    try:
        sc = gs.Scene(
            sim_options=gs.options.SimOptions(dt=h, substeps=1, gravity=gravity),
            coupler_options=gs.options.IPCCouplerOptions(
                contact_enable=True, contact_d_hat=d_hat, contact_eps_velocity=eps_v,
                contact_friction_enable=True, enable_rigid_ground_contact=False, **G.TOL),
            show_viewer=False)
        cloth = sc.add_entity(gs.morphs.Mesh(file=obj), gs.materials.FEM.Cloth(**mat))
        for morph, mu, rho in rigid:
            ents.append(sc.add_entity(morph, material=gs.materials.Rigid(coup_type="ipc_only", coup_friction=mu ** 2,
                                                                         rho=rho)))
        sc.build()
    finally:
        G._HOOK = None
        os.remove(obj)
    return sc, cloth, ents


def _abd(coupler, ent):
    """An entity's ABD geometry slot and its libuipc object."""
    link = ent.base_link
    return coupler._abd_slots_by_link[link][0], coupler._ipc_objects.find(f"rigid_link_{link.idx}_0")[0]


def pinch(setting, dx, h, test, trace_every=0.005):
    import genesis as gs
    import uipc
    from uipc import view
    from uipc.constitution import AffineBodyExternalBodyForce, AffineBodyPrismaticJoint, FiniteElementExternalForce
    from engines import genesis_ipc_cloth as G
    G.init()
    d_hat, _ = SETTINGS[setting]
    pts, tris, far, w, pinched = GR.strip_mesh(dx)
    gap = R + 1.05 * d_hat
    lx, ly, lz = GR.PAD_SIZE
    x0 = GR.PAD - lx / 2
    state = {"T": 0.0}

    def extra(coupler, geo, ents):
        lower, upper = ents
        FiniteElementExternalForce().apply_to(geo, np.zeros(3))
        cloth_obj = coupler._ipc_objects.find("cloth_0_0")[0]

        def animate(info):
            f = view(info.geo_slots()[0].geometry().vertices().find("external_force"))
            f[:] = 0.0
            f[far, 0, 0] = state["T"] * w
        coupler._ipc_animator.insert(cloth_obj, animate)
        (lo, _), (up, _) = _abd(coupler, lower), _abd(coupler, upper)
        joint = uipc.geometry.linemesh(np.array([[x0, 0.0, 0.0], [x0, 0.0, 0.1]]), np.array([[0, 1]], np.int32))
        AffineBodyPrismaticJoint().apply_to(joint, [lo], [0], [up], [0], [GAMMA])
        coupler._ipc_objects.create("press_joint").geometries().create(joint)
        AffineBodyExternalBodyForce().apply_to(up.geometry(), np.r_[0.0, 0.0, -GR.N_PINCH, np.zeros(9)])

    rigid = [(gs.morphs.Box(pos=(x0, 0.0, -gap - lz / 2), size=GR.PAD_SIZE, fixed=True), GR.MU_PAD, 1000.0),
             (gs.morphs.Box(pos=(x0, 0.0, gap + lz / 2), size=GR.PAD_SIZE, fixed=False), GR.MU_PAD, 1000.0)]
    sc, cloth, (lower, upper) = _scene(pts, tris, h, setting, rigid, (0.0, 0.0, 0.0), extra)
    every = max(1, int(round(trace_every / h)))
    n = int(round(GR.duration(test) / h))
    rows, base, hold, out, gaps, x_up_max = [], None, None, False, None, 0.0
    x_up0 = float(upper.get_pos().cpu().numpy().ravel()[0])
    t0 = time.time()
    try:
        for s in range(n):
            state["T"] = GR.pull(s * h, test)            # the animator writes it before the step: constant in it
            sc.step()
            t = (s + 1) * h
            traced = (s + 1) % every == 0
            if not (traced or (test == "ramp" and base is not None and hold is None)):
                continue
            x = cloth.get_verts_pos().reshape(-1, 3)[pinched, 0].mean().item()
            p_up = upper.get_pos().cpu().numpy().ravel()
            x_up_max = max(x_up_max, abs(float(p_up[0]) - x_up0))
            if base is None or t <= GR.SQUEEZE + 1e-9:
                base = x
                # the pads' gap on either side of the cloth: their separation less its thickness, halved
                gaps = 0.5 * ((float(p_up[2]) - lz / 2) - (-gap) - 2 * R)
            if test == "ramp" and hold is None and x - base > GR.HOLD_SLIP:
                hold = state["T"] / GR.coulomb_pinch()
            if traced:
                rows.append((t, state["T"], x - base, float(p_up[2])))
            out = abs(x - base) > GR.SLIPPED_OUT
            if not np.isfinite(x) or out:
                break
    finally:
        G.release(sc)
    rows = np.array(rows)
    reading = (hold if test == "ramp" else None if out else GR.read_creep(rows[:, 0], rows[:, 2]))
    if test == "ramp" and hold is None:
        reading = float("nan")
    return dict(scene="pinch", engine="gs", setting=setting, contact=SETTINGS[setting], dx=dx, h=h, test=test,
                reading=reading, resolution=GR.ramp_step(h) if test == "ramp" else None,
                creep_law=GR.creep_libuipc(SETTINGS[setting][1]) if test != "ramp" else None, squeeze_gap=gaps,
                upper_pad_x_max=x_up_max, wall=time.time() - t0, nvert=len(pts), slipped_out=bool(out),
                out_at=float(t) if out else None, trace=GR.trace(t=rows[:, 0], T=rows[:, 1], slip=rows[:, 2]))


def wipe(setting, dx, h, v):
    import genesis as gs
    from uipc import view
    from uipc.constitution import AffineBodyExternalBodyForce
    from engines import genesis_ipc_cloth as G
    G.init()
    d_hat, _ = SETTINGS[setting]
    pts, tris = GR.wipe_mesh(dx)
    pts[:, 2] = R + 1.05 * d_hat
    px, py, pz = GR.PLATE
    z_plate = pts[0, 2] + R + 1.05 * d_hat + pz / 2
    state = {"F": np.zeros(12)}

    def extra(coupler, geo, ents):
        (slot, obj) = _abd(coupler, ents[1])          # ents[0] is the table
        AffineBodyExternalBodyForce().apply_to(slot.geometry(), np.zeros(12))

        def animate(info):
            view(info.geo_slots()[0].geometry().instances().find("external_force"))[:] = state["F"][None, :, None]
        coupler._ipc_animator.insert(obj, animate)

    rigid = [(gs.morphs.Plane(), GR.MU_TABLE, None),
             (gs.morphs.Box(pos=(0.0, 0.0, z_plate), size=GR.PLATE, fixed=False), GR.MU_PLATE,
              GR.plate_mass() / np.prod(GR.PLATE))]
    sc, cloth, (_, plate) = _scene(pts, tris, h, setting, rigid, (0.0, 0.0, -C.G), extra)
    masses = C.RAG_RHO_A * GR.WIPE_CLOTH ** 2
    t, rows = 0.0, []
    t0 = time.time()
    n = int(np.ceil(GR.wipe_duration(v) / h))
    p = plate.get_pos().cpu().numpy().astype(float).ravel()
    p_prev = p.copy()
    try:
        for i in range(n):
            xt = GR.target(t, v)
            vt = (GR.target(t + 1e-6, v) - xt) / 1e-6
            vel = (p - p_prev) / h                               # Genesis zeroes an ipc_only body's velocity
            Fx = GR.pd_force(p[0], vel[0], xt, vt)
            Fy = GR.pd_force(p[1], vel[1], 0.0, 0.0)
            state["F"][:3] = Fx, Fy, 0.0
            sc.step()
            t += h
            p_prev, p = p, plate.get_pos().cpu().numpy().astype(float).ravel()
            xc = cloth.get_verts_pos().reshape(-1, 3)[:, 0].mean().item()
            rows.append((t, Fx, p[0], xc, p[2]))
            if not np.all(np.isfinite(rows[-1])):
                break
    finally:
        G.release(sc)
    rows = np.array(rows)
    out = dict(scene="wipe", engine="gs", setting=setting, contact=SETTINGS[setting], dx=dx, h=h, v=v,
               wall=time.time() - t0, nvert=len(pts), cloth_mass=masses, finite=bool(np.all(np.isfinite(rows))))
    if out["finite"]:
        out |= GR.read_wipe(*rows.T, v, masses, h)
        out["trace"] = GR.trace(t=rows[:, 0], F=rows[:, 1], lag=rows[:, 2] - rows[:, 3], z=rows[:, 4])
    return out


def grid():
    """The README's setting first.  Libuipc's friction has neither h nor dx in it (NOTES, 2026-11-28), so the grid is
    thinner than MuJoCo's: the pinch on PINCH_POINTS, the wipe on WIPE_POINTS."""
    order = ("readme", "default", "eps1mm")
    out = [("pinch", s, dx, h, test) for s in order for dx, h in PINCH_POINTS for test in ("ramp", "creep")]
    out += [("pinch", "readme", dx, h, "creep20") for dx, h in ((10, 1), (5, 2))]
    out += [("wipe", s, dx, h, v) for s in order[:2] for dx, h in WIPE_POINTS for v in GR.WIPE_SPEEDS]
    return out


def run_one(scene, setting, dx_mm, h_ms, x):
    from runs.grip import name
    probe = dict(scene=scene, engine="gs", setting=setting, dx=dx_mm, h=h_ms * 1e-3, test=x, v=x)
    path = OUT / f"{name(probe)}.json"
    if path.exists():
        return
    try:
        r = pinch(setting, dx_mm * 1e-3, h_ms * 1e-3, x) if scene == "pinch" else wipe(setting, dx_mm * 1e-3,
                                                                                         h_ms * 1e-3, x)
    except Exception as err:
        r = dict(scene=scene, engine="gs", setting=setting, h=h_ms * 1e-3, test=x, v=x,
                 failed=f"{type(err).__name__}: {err}"[:400])
    r["dx"] = dx_mm
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r, indent=1, default=float))
    print(path.stem, {k: v for k, v in r.items() if k in ("reading", "drag_over_coulomb", "slip_over_travel",
                                                       "normal_rms_over_N", "failed", "wall", "squeeze_gap")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pinch", "wipe", "grid"])
    ap.add_argument("--setting", default="readme", choices=list(SETTINGS))
    ap.add_argument("--dx", type=float, default=5.0, help="mm")
    ap.add_argument("--h", type=float, default=1.0, help="ms")
    ap.add_argument("--test", default="ramp", choices=["ramp", "creep", "creep20"])
    ap.add_argument("--v", type=float, default=0.1, help="m/s")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--reverse", action="store_true", help="grid: from the end (a second process meets the first)")
    a = ap.parse_args()
    if a.what == "grid":
        i, parts = map(int, a.part.split("/"))
        for job in (reversed if a.reverse else list)(grid()[i::parts]):
            run_one(*job)
    elif a.what == "pinch":
        r = pinch(a.setting, a.dx * 1e-3, a.h * 1e-3, a.test)
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}))
    else:
        r = wipe(a.setting, a.dx * 1e-3, a.h * 1e-3, a.v)
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}))

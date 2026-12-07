"""Speed against accuracy with contact: the lift and the drape, as swing.py does the hanging sheet.

Each run is one (scene, method, cells a side, step), renormalized by the pilot's strip and nothing fitted, timed
as swing.py times: the wall time of the loop of steps (and its reads), after warm-up steps that compile, one run
at a time on the GPU; a run slower than CUT_SPEED of real time in its first CUT_SIM s (or CUT_WALL s), CUT, is cut.

lift   the rag (30 x 30 cm, rho_A 0.2 kg/m^2, D 5 uN m, Y 1000 N/m) flat on a frictionless table, at rest; the strip
       x <= JAW of its edge is lifted flat, Z_LIFT in T_UP s along a quintic (C^2, zero speed and acceleration at
       both ends), and held there T_HOLD s.  The rag still swings in the hold (nothing damps it but the step), and
       the area moves with the hanging part's offset from the jaws, so it is read every READ_EVERY over the last
       READ_LAST s of the hold (several periods of the swing).  Error: the RMS over those reads of the area against
       the heavy elastica's at Z_LIFT (rag.elastica), relative (lift_error); "area_mean_over_elastica" and "swing"
       (the reads' RMS about their mean) apart.  The jaws are ideal: the held
       vertices are moved as prescribed (MuJoCo: their position and speed set before every step, their mass
       HELD_MASS times their share and their gravity compensated; libuipc: SoftPositionConstraint at strength
       HELD_STRENGTH towards the prescribed position).
drape  the rag dropped flat on the 21 cm disc at full gravity, its centre vertex held, every vertex started at a
       random height of 0 to 0.1 mm (the seed, SEEDS), as the drape of README section 2; T_DRAPE s.  MuJoCo keeps the
       drape runs' joint damping (RATE times the vertex mass, mj_drape.RATE); Genesis has no damping parameter.
       Read: the drape coefficient, the mean of the reads over the last READ_LAST s.  Error: the mean over SEEDS
       against the reference in the same engine (plots/plot_contact_speed.py): MuJoCo's three arms against this
       model on 60 cells (5 mm), 16 placements run to rest on the CPU (drape_reference, --reference); Genesis against
       README section 2's 5 mm mesh, 8 placements at rest.  MuJoCo and MJWarp drape on a convex prism on a 64-gon of
       the disc's area (a mesh geom): MJWarp's flex makes false contacts on a cylinder (README section 3); the prism
       drapes as the cylinder in MuJoCo to 0.4 % over four placements, and a union of 16 boxes, each from the axis to
       the rim, holds the rag too but drapes it 18 % lower (checks: --disc).  Genesis on the cylinder.

A run cut at one step skips the smaller steps on the same mesh, and the finer meshes at that step (they are slower
still), recorded as "skipped".

Methods: "gs" Genesis 1.5.0's FEM cloth (IPC coupler; d_hat 1 mm, eps_v 0.1 mm/s, the pilot's tolerances), kappa* =
(D/2) / S_D of the strip at the same dx; "mj" MuJoCo 4.0.0 on the CPU (float64), flex `discrete` with the elastic
membrane, masses lumped by area, D* = D S of the strip (lumped); "mjw" the same model in MJWarp 4.0.0 (float32, CG),
which merges a flex's contacts with one geom within 1 mm; "mjw0" MJWarp with that tolerance at 0.  The contact: the
lift's table MuJoCo's default soft contact (as the lift of README 2.1); the drape's disc solref 5 ms (as there).

  python runs/contact_speed.py --count                 # the number of tasks
  python runs/contact_speed.py --task K [K ...]        # tasks by index, into results/contact_speed/
  python runs/contact_speed.py --point lift mjw 30 3   # one: scene, method, cells, index into HS (drape: --seed)
"""

import argparse
import functools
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
from theory import rag  # noqa: E402

OUT = C.RESULTS / "contact_speed"
METHODS = ("gs", "mj", "mjw", "mjw0")
LIFT_CELLS = (24, 30, 45, 60, 90, 120)          # a side: dx = 12.5 to 2.5 mm, a whole number of cells on the strip
DRAPE_CELLS = (24, 30, 36, 48)                  # even (a centre vertex to hold), dx = 12.5 to 6.25 mm
HS = (20e-3, 10e-3, 5e-3, 2e-3, 1e-3, 5e-4)
DRAPE_HS = 5                                    # the drape's steps: the first five of HS, down to 1 ms
SEEDS = (1, 2, 3, 4)
T_SETTLE, T_UP, T_HOLD = 0.2, 4.0, 3.0
T_DRAPE, READ_EVERY = 6.0, 0.05
READ_LAST = {"lift": 2.0, "drape": 0.5}     # s: the reads, over the end of each scene
DIAG_EVERY = 0.1                                # s: the lift's diagnostic reads
HELD_MASS, HELD_STRENGTH = 100.0, 100.0
CUT_SPEED, WARMUP = 0.01, 10
CUT = {"lift": (0.1, 10.0), "drape": (0.5, 60.0)}   # (CUT_SIM, CUT_WALL) s: the drape's first steps, the drop, are
# its slowest, so it is judged over more of them; a drape's placements 2 to 4 follow placement 1 (run_task)
_CHECK = True                                   # drive judges the speed (run_task turns it off)
_DIAG = []                                      # drive's diag() at its reads
R = C.RAG_RADIUS
D_HAT, EPS_V = 1e-3, 1e-4
RATE = 5.0                      # 1/s, mj_drape.RATE
TAU_DISC = 5e-3                 # s, mj_drape.TAU_CONTACT
DISC_BOXES = 16
DISC_SIDES = 64


def tasks():
    out = [("lift", m, n, k, 0) for m in METHODS for n in LIFT_CELLS for k in range(len(HS))]
    out += [("drape", m, n, k, s) for m in METHODS for n in DRAPE_CELLS for k in range(DRAPE_HS) for s in SEEDS]
    return out


def name(task):
    scene, method, n, k, seed = task
    return f"{scene}_{method}_{n}cells_h{HS[k] * 1e3:g}ms" + (f"_s{seed}" if scene == "drape" else "") + ".json"


# ---- the motions and the reads -----------------------------------------------------------------------------------

def lift_z(t):
    """The jaws' height over the rag's rest at time t, and its speed: still until T_SETTLE, then a quintic to Z_LIFT
    over T_UP."""
    s = np.clip((t - T_SETTLE) / T_UP, 0.0, 1.0)
    z = rag.Z_LIFT * (10 * s**3 - 15 * s**4 + 6 * s**5)
    zd = rag.Z_LIFT * (30 * s**2 - 60 * s**3 + 30 * s**4) / T_UP if 0 < s < 1 else 0.0
    return float(z), float(zd)


def duration(scene):
    return T_SETTLE + T_UP + T_HOLD if scene == "lift" else T_DRAPE


def read_times(scene):
    """When positions are kept: every READ_EVERY over the last READ_LAST s (the reading); for the lift also every
    DIAG_EVERY from the start (the jaws' track and the solver's iterations, NOTES)."""
    end = duration(scene)
    t = np.arange(end - READ_LAST[scene], end + 1e-9, READ_EVERY)
    if scene == "lift":
        t = np.union1d(t, np.arange(DIAG_EVERY, end + 1e-9, DIAG_EVERY))
    return np.unique(np.round(t, 9))


@functools.lru_cache(None)
def elastica_area():
    return rag.elastica(rag.Z_LIFT)[1]


def strip_cells(n):
    """The cells on the pilot's 10 cm strip at the rag's dx (30 cm / n)."""
    assert n % 3 == 0, "no strip of whole cells at this dx"
    return n // 3


@functools.lru_cache(None)
def mj_S(n):
    """D*/D of MuJoCo's flex with lumped masses: the strip's counterterm at the same dx (strip_theory.S)."""
    from theory import strip_theory
    return strip_theory.S("alternating", strip_cells(n), 1, True)[0]


@functools.lru_cache(None)
def gs_ratio(n, h):
    """kappa* / (D/2) of Genesis: the strip's counterterm at the same dx and step (as swing.ipc_run), one kappa on
    every edge (Genesis's own interface; the runs of 2026-12-06 recorded it in "kappa_ratio", from the linear model
    of then, whose Hessian came within 1.6e-5 of today's exact one)."""
    from engines import strip
    from runs import genesis_ipc_strip as GS
    return (strip.omega_continuum() / GS.predicted("alternating", strip_cells(n), h, edges="uniform")["omega_s"]) ** 2


def disc_xml(kind, solref):
    """The drape's disc: a cylinder; a prism on a regular DISC_SIDES-gon of the disc's area, a convex mesh ("prism");
    or DISC_BOXES boxes whose union is a regular polygon of the disc's area ("boxes")."""
    top = rag.DISC_TOP
    if kind == "cylinder":
        return (f'<geom type="cylinder" size="{rag.DISC_R} {top / 2}" pos="0 0 {top / 2}" solref="{solref} 1" '
                f'condim="1"/>')
    if kind == "prism":
        k = DISC_SIDES
        rc = rag.DISC_R * np.sqrt(2 * np.pi / (k * np.sin(2 * np.pi / k)))     # circumradius: the disc's area
        th = 2 * np.pi * (np.arange(k) + 0.5) / k
        v = [(rc * np.cos(a), rc * np.sin(a), z) for z in (0.0, top) for a in th]
        return ('</worldbody><asset><mesh name="disc" vertex="' + " ".join(f"{c:.10g}" for p in v for c in p)
                + f'"/></asset><worldbody><geom type="mesh" mesh="disc" solref="{solref} 1" condim="1"/>')
    k = DISC_BOXES
    p = rag.DISC_R * np.sqrt(np.pi / (k * np.tan(np.pi / k)))       # the polygon's apothem
    out = []
    for i in range(k):
        th = 2 * np.pi * i / k
        out.append(f'<geom type="box" size="{p / 2:.10g} {p * np.tan(np.pi / k):.10g} {top / 2}" '
                   f'pos="{p / 2 * np.cos(th):.10g} {p / 2 * np.sin(th):.10g} {top / 2}" '
                   f'euler="0 0 {np.degrees(th):.10g}" '
                   f'solref="{solref} 1" condim="1"/>')
    return "".join(out)


# ---- MuJoCo and MJWarp ---------------------------------------------------------------------------------------------

def mj_model(scene, n, h, disc="prism"):
    """The model, the mesh, the vertices' dofs (N, 3), the held vertices (lift: the jaws'; drape: the centre)."""
    import mujoco
    from engines import mjcloth
    from theory.genesis_ipc_linear import vertex_masses
    from theory.mujoco_rows import SOLIMP, SOLREF, sink
    pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
    pts = pts.copy()
    t_, E = C.thickness_and_E(mj_S(n) * C.D0)
    if scene == "lift":
        pts[:, 2] = 0.0
        held = pts[:, 0] <= rag.JAW + 1e-9
        sr = f'solref="{SOLREF[0]} {SOLREF[1]}" solimp="{" ".join(str(v) for v in SOLIMP)}"'
        world = f'<geom name="table" type="plane" size="1 1 0.01" pos="0 0 {-R + sink():.12g}" condim="1" {sr}/>'
        con = f'<contact condim="1" selfcollide="none" {sr}/>'
        pins = []
    else:
        pts[:, :2] -= C.RAG_SIDE / 2
        pts[:, 2] = rag.DISC_TOP + R
        held = np.zeros(len(pts), bool)
        held[int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))] = True
        world = disc_xml(disc, TAU_DISC)
        con = f'<contact condim="1" solref="{TAU_DISC} 1" selfcollide="none"/>'
        pins = np.flatnonzero(held)
    m = mjcloth.build(pts, tris, rho_a=C.RAG_RHO_A, E=E, nu=C.NU, t=t_, h=h, integrator="discrete",
                      elastic2d="both", gravity=(0, 0, -C.G), contact=True, contact_xml=con, radius=R,
                      extra_world=world, extra_option='solver="CG"', pins=pins)
    q, dof = mjcloth.vertex_dofs(m, len(pts))
    body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    mass = vertex_masses(pts, tris, C.RAG_RHO_A)
    free = q[:, 0] >= 0
    if scene == "lift":
        mass[held] *= HELD_MASS
        m.body_gravcomp[body[held]] = 1.0
    m.body_mass[body[free]] = mass[free]
    mujoco.mj_setConst(m, mujoco.MjData(m))
    if scene == "drape":
        m.dof_damping[dof[free].ravel()] = RATE * np.repeat(mass[free], 3)
    return m, pts, tris, q, held


_SET = None


def _set_kernel():
    global _SET
    if _SET is None:
        import warp as wp

        @wp.kernel
        def set_held(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), idx: wp.array(dtype=int),
                     up: wp.array(dtype=float), z: float, zd: float):
            i = wp.tid()
            qpos[0, idx[i]] = z * up[i]
            qvel[0, idx[i]] = zd * up[i]
        _SET = set_held
    return _SET


def mujoco_run(scene, method, n, k, seed, disc="prism", iterations=None):
    """One MuJoCo or MJWarp run.  The engine's whole state is kept before the warm-up steps (which compile and record
    the graph) and put back after them (Engine.snapshot / restore: MuJoCo's MjData, every array of MJWarp's data,
    qacc_warmstart included), so the timed run starts as an untouched one.  The lift records at its reads the held
    vertices' largest distance from where the jaws should be and the constraint solver's iterations of the step just
    taken (MuJoCo's cap: `iterations`, 100 by default)."""
    import mujoco
    from engines.mjwarp import Engine
    h = HS[k]
    m, pts, tris, q, held = mj_model(scene, n, h, disc=disc)
    if iterations:
        m.opt.iterations = iterations
    d = mujoco.MjData(m)
    free = q[:, 0] >= 0
    if scene == "drape":                                      # the placement: a random height on every free vertex
        bump = np.random.default_rng(seed).uniform(0, 1e-4, len(pts))
        d.qpos[q[free, 2]] = bump[free]
    row = {"D_ratio": mj_S(n), "n_vert": len(pts), "precision": "float64 (MuJoCo)" if method == "mj" else "float32 (MJWarp)",
           "disc": disc if scene == "drape" else None, "iterations": int(m.opt.iterations), "reset": "full state"}
    kind = "mj" if method == "mj" else "mjw"
    sync = lambda: None                                       # noqa: E731
    mujoco.mj_forward(m, d)
    if kind == "mjw":
        import warp as wp
        sync, row["device"] = wp.synchronize, str(wp.get_device())
        # room for the contacts (frictionless, one row each): the table has one a vertex, the disc's mesh at most
        # one a triangle
        rows = len(pts) + 1000 if scene == "lift" else 2 * len(tris) + 1000
        e = Engine("mjw", m, d, nconmax=rows, njmax=rows, dedup_tolerance=0.0 if method == "mjw0" else 1e-3)
        hz = wp.array(q[held].ravel().astype(np.int32), dtype=int)       # x, y held at 0, z driven
        up = wp.array(np.tile([0.0, 0.0, 1.0], int(held.sum())).astype(np.float32), dtype=float)
        setk = _set_kernel()

        def drive_held(z, zd):
            wp.launch(setk, dim=len(hz), inputs=[e.dw.qpos, e.dw.qvel, hz, up, float(z), float(zd)])

        def positions():
            return e.dw.qpos.numpy()[0].astype(float)

        def niter():
            return int(e.dw.solver_niter.numpy()[0])
    else:
        e = Engine("mj", m, d)
        hz = q[held]

        def drive_held(z, zd):
            d.qpos[hz] = [0.0, 0.0, z]
            d.qvel[hz] = [0.0, 0.0, zd]

        def positions():
            return d.qpos.copy()

        def niter():
            return int(d.solver_niter[0])

    def place(qpos):
        x = pts.copy()
        x[free] += qpos[q[free]]
        if scene == "lift":
            x[held] = pts[held] + qpos[q[held]]
        return x
    lifting = scene == "lift"
    snap = e.snapshot()
    for i in range(WARMUP + 2):                               # compiles, records the graph, warms up
        if lifting:
            drive_held(*lift_z(i * h))
        e.steps(1)
    sync()
    e.restore(snap)
    row["solver"] = "CG"
    t, X, wall, sim_s, cut = drive(lambda s: (drive_held(lift_z((s - 1) * h)[0], lift_z((s - 0.5) * h)[1])
                                              if lifting else None, e.steps(1)),
                                   positions, place, h, scene, sync, diag=niter if lifting else None)
    if lifting and X is not None:
        target = np.array([lift_z(tt)[0] for tt in t])          # where the held vertices should be, after each read
        dev = np.linalg.norm(X[:, held] - (pts[held][None] + np.c_[np.zeros((len(t), 2)), target][:, None]), axis=2)
        row |= {"jaw_deviation_max_m": float(dev.max()), "jaw_deviation_hold_max_m": float(dev[t > T_SETTLE + T_UP].max()),
                "solver_niter_max": int(max(_DIAG)), "solver_at_cap": int(sum(nn >= m.opt.iterations for nn in _DIAG)),
                "solver_reads": len(_DIAG)}
    return row | {"h_s": h, "wall_s": wall, "sim_s": sim_s, "cut": cut}, t, X, pts, tris


def drive(step, positions, place, h, scene, sync, diag=None):
    """Step to the scene's end, keeping the positions at read_times (at the first step at or past each), and diag()
    there if given (into _DIAG).  (t, X (reads, N, 3), wall s of the loop, simulated s, cut): cut if the first
    CUT_SIM s run slower than CUT_SPEED of real time (or CUT_WALL s pass first), (CUT_SIM, CUT_WALL) = CUT[scene]."""
    _DIAG.clear()
    cut_sim, cut_wall = CUT[scene]
    n = int(round(duration(scene) / h))
    at = np.unique(np.minimum(np.ceil(read_times(scene) / h - 1e-9).astype(int), n))
    X = []
    sync()
    t0 = time.perf_counter()
    checked = not _CHECK
    j = 0
    for s in range(1, n + 1):
        step(s)
        if j < len(at) and s == at[j]:
            X.append(place(positions()))
            if diag is not None:
                _DIAG.append(diag())
            j += 1
        if not checked:
            wall = time.perf_counter() - t0
            if s * h >= cut_sim - 1e-12:
                sync()
                wall, checked = time.perf_counter() - t0, True
                if s * h / wall < CUT_SPEED:
                    return None, None, wall, s * h, True
            elif wall > cut_wall:
                return None, None, wall, s * h, True
    sync()
    wall = time.perf_counter() - t0
    return at * h, np.array(X), wall, n * h, False


# ---- Genesis -------------------------------------------------------------------------------------------------------

def gs_run(scene, n, k, seed):
    import genesis as gs
    import torch
    from uipc import builtin, view
    from uipc.constitution import SoftPositionConstraint
    from engines import genesis_ipc_cloth as G
    G.init()
    h = HS[k]
    ratio = gs_ratio(n, h)
    pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
    pts = pts.copy()
    if scene == "lift":
        pts[:, 2] = R + 1.05 * D_HAT
        held = pts[:, 0] <= rag.JAW + 1e-9
        rigid = [(gs.morphs.Plane(), 0.0)]
        start = pts.copy()
    else:
        pts[:, :2] -= C.RAG_SIDE / 2
        pts[:, 2] = rag.DISC_TOP + R + 1.05 * D_HAT
        held = np.zeros(len(pts), bool)
        held[int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))] = True
        start = pts.copy()
        start[:, 2] += np.random.default_rng(seed).uniform(0.0, 1e-4, len(pts))
        start[held] = pts[held]
        rigid = [(gs.morphs.Cylinder(pos=(0.0, 0.0, rag.DISC_TOP / 2), radius=rag.DISC_R, height=rag.DISC_TOP,
                                     fixed=True), 0.0)]
    mat = dict(E=C.Y0 / (4 * R), nu=G.NU_GS, rho=C.RAG_RHO_A / (2 * R), thickness=R,
               bending_stiffness=ratio * C.D0 / 2, friction_mu=1.0)
    state = {"z": 0.0}
    os.makedirs(G.SCRATCH, exist_ok=True)
    fd, obj = tempfile.mkstemp(suffix=".obj", dir=G.SCRATCH)
    os.close(fd)
    with open(obj, "w") as f:
        f.writelines(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in pts)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in tris)

    def hook(coupler):
        geo, _ = G.cloth_slots(coupler)          # the one cloth (genesis_static.cloth_slot before 2026-12-06)
        view(geo.triangles().find("lambda"))[:] = C.Y0 / 2
        view(geo.triangles().find("mu"))[:] = C.Y0 / 4
        view(geo.meta().find(builtin.self_collision))[:] = 0
        view(geo.positions())[:] = start[:, :, None]
        if scene == "drape":
            view(geo.vertices().find(builtin.is_fixed))[:] = held.astype(int)
            return
        SoftPositionConstraint().apply_to(geo, HELD_STRENGTH)
        obj_ = coupler._ipc_objects.find("cloth_0_0")[0]

        def animate(info):
            g = info.geo_slots()[0].geometry()
            view(g.vertices().find(builtin.is_constrained))[:] = held.astype(int)
            aim = view(g.vertices().find(builtin.aim_position))
            aim[held, 2, 0] = pts[held, 2] + state["z"]
            aim[held, 0, 0] = pts[held, 0]
            aim[held, 1, 0] = pts[held, 1]
        coupler._ipc_animator.insert(obj_, animate)

    G._HOOK = hook
    try:
        sc = gs.Scene(
            sim_options=gs.options.SimOptions(dt=h, substeps=1, gravity=(0.0, 0.0, -C.G)),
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
    row = {"kappa_ratio": ratio, "n_vert": len(pts), "precision": "float64 (Genesis)", "tolerances": G.TOL,
           "d_hat": D_HAT, "eps_v": EPS_V}
    lifting = scene == "lift"
    try:
        for i in range(WARMUP):
            state["z"] = lift_z((i + 1) * h)[0] if lifting else 0.0
            sc.step()
        sc.reset()                                            # back to the world's frame 0

        def step(s):
            if lifting:
                state["z"] = lift_z(s * h)[0]                 # the jaws' height at the end of this step
            sc.step()
        t, X, wall, sim_s, cut = drive(step, lambda: ent.get_verts_pos().reshape(-1, 3).cpu().numpy().astype(float),
                                       lambda x: x, h, scene, torch.cuda.synchronize)
    finally:
        G.release(sc)
    return row | {"h_s": h, "wall_s": wall, "sim_s": sim_s, "cut": cut}, t, X, pts, tris


# ---- one task ------------------------------------------------------------------------------------------------------

def score(scene, t, X, pts, tris):
    if scene == "lift":
        a = []
        last = np.asarray(t) > duration("lift") - READ_LAST["lift"] - 1e-6      # the hold's last reads, not the diagnostics
        for x in np.asarray(X)[last]:
            z_rest = float(np.median(x[pts[:, 0] > C.RAG_SIDE - 0.05, 2]))
            a.append(rag.lifted_area(pts, x, tris, z_rest))
        a = np.array(a)
        ref = elastica_area()
        return {"area": a.tolist(), "area_elastica": ref, "error": lift_error(a, ref),
                "area_mean_over_elastica": float(a.mean() / ref), "swing": float(a.std() / ref)}
    a_disc = np.pi * rag.DISC_R ** 2
    dc = [(rag.projected_area(x, tris) - a_disc) / (C.RAG_SIDE ** 2 - a_disc) for x in X]
    return {"drape_reads": dc, "drape": float(np.mean(dc)), "drape_spread": float(np.ptp(dc)),
            "min_z": float(X[-1][:, 2].min())}


def lift_error(areas, ref):
    """The lift's error: the RMS over the reads of the area's relative difference from the elastica's, its offset
    and the swing about it together (a rag flapping about the right mean is not right)."""
    return float(np.sqrt(np.mean((np.asarray(areas) / ref - 1) ** 2)))


def gpu_others():
    import subprocess
    pids = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.split()
    return sum(int(pid) != os.getpid() for pid in pids)


def _cut_before(task):
    """A run of the same scene and method cut at a step no smaller on a mesh no finer (the drape's placement 1): this
    one is slower still."""
    scene, method, n, k, seed = task
    first = 1 if scene == "drape" else seed
    for p in OUT.glob(f"{scene}_{method}_*.json"):
        r = json.loads(p.read_text())
        if r.get("cut") and not r.get("skipped") and r["seed"] == first and r["cells"] <= n and r["k"] <= k:
            return p.name
    return None


def run_task(task, save=True):
    import socket
    scene, method, n, k, seed = task
    out = OUT / name(task)
    if save and out.exists():
        return json.loads(out.read_text())
    global _CHECK
    before = _cut_before(task) if save else None
    _CHECK = True
    if scene == "drape" and seed != 1 and save:       # the point's speed was judged on placement 1
        p1 = OUT / name((scene, method, n, k, 1))
        if p1.exists():
            r1 = json.loads(p1.read_text())
            before = p1.name if r1.get("cut") else before
            _CHECK = bool(r1.get("cut"))
    if before:
        row = {"scene": scene, "method": method, "cells": n, "k": k, "seed": seed, "cut": True, "skipped": before}
        out.write_text(json.dumps(row, indent=1))
        print(out.name, "skipped, after", before, flush=True)
        return row
    on_gpu = method != "mj"
    others = gpu_others() if on_gpu else 0
    t0 = time.time()
    if method == "gs":
        row, t, X, pts, tris = gs_run(scene, n, k, seed)
    else:
        row, t, X, pts, tris = mujoco_run(scene, method, n, k, seed)
    row = {"scene": scene, "method": method, "cells": n, "k": k, "seed": seed, "dx": C.RAG_SIDE / n, **row}
    if not row["cut"]:
        row["speed"] = row["sim_s"] / row["wall_s"]
        row |= score(scene, t, X, pts, tris) if np.all(np.isfinite(X)) else {"error": float("nan"), "nonfinite": True}
    row["seconds_total"] = time.time() - t0
    row |= {"started_unix": t0, "pid": os.getpid(), "node": socket.gethostname(), "load_1min": os.getloadavg()[0]}
    try:
        import torch
        row["gpu"] = torch.cuda.get_device_name()
    except Exception:
        pass
    if on_gpu:
        row["gpu_others"] = max(others, gpu_others())
    else:
        import platform
        row["cpu"] = platform.processor() or platform.machine()
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(row, indent=1, default=float))
    print(out.name, "cut" if row["cut"] else f"speed {row['speed']:.3g}, " + (
        f"error {row.get('error', float('nan')):.4g}" if scene == "lift" else f"drape {row.get('drape', float('nan')):.4f}"),
        flush=True)
    return row


def disc_check(n=24, k=4, seeds=SEEDS):
    """The drape on the three discs (cylinder, prism, boxes) in MuJoCo and MJWarp (the cylinder in MuJoCo only), each
    run exactly as a timed run (mujoco_run, its warm-up and full reset; 24 cells, 1 ms, 6 s): the coefficient and
    the vertices that end inside the disc (more than 1 mm under its top, within 0.98 of its radius); MJWarp both
    merged ("mjw") and not ("mjw0").  Untimed.  results/contact_speed/check_disc.json"""
    rows = []
    for disc, methods in (("cylinder", ("mj",)), ("prism", ("mj", "mjw", "mjw0")), ("boxes", ("mj", "mjw", "mjw0"))):
        for method in methods:
            for seed in seeds:
                global _CHECK
                _CHECK = False
                row, t, X, pts, tris = mujoco_run("drape", method, n, k, seed, disc=disc)
                x = X[-1]
                inside = (np.hypot(x[:, 0], x[:, 1]) < 0.98 * rag.DISC_R) & (x[:, 2] < rag.DISC_TOP - 1e-3)
                rows.append(dict(disc=disc, engine=method, seed=seed, n=n, h=HS[k], drape=score("drape", t, X, pts, tris)
                                 ["drape"], inside=int(inside.sum()), min_z=float(x[:, 2].min())))
                print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check_disc.json").write_text(json.dumps(rows, indent=1))


def repeat_check(n=24, k=4, seed=4, times=2):
    """The same timed drape (MuJoCo and MJWarp, 24 cells, 1 ms, one placement) run `times` times in one process: MuJoCo
    repeats itself to the bit; MJWarp's float32 atomics do not (two runs of 100 pinch steps 7e-9 m apart), and the
    drape is chaotic, so its coefficient can differ between two runs of one seed.  results/contact_speed/check_repeat.json"""
    global _CHECK
    _CHECK = False
    rows = []
    for method in ("mj", "mjw", "mjw0"):
        for i in range(times):
            row, t, X, pts, tris = mujoco_run("drape", method, n, k, seed)
            rows.append(dict(engine=method, seed=seed, repeat=i, drape=score("drape", t, X, pts, tris)["drape"],
                             final_positions_sum=float(np.sum(X[-1]))))
            print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check_repeat.json").write_text(json.dumps(rows, indent=1))


def lift_iterations_check(cells=(24, 30, 45, 60), ks=(0, 1, 2), iterations=1000):
    """MuJoCo's lift (CPU) at the large steps (20, 10, 5 ms) with the constraint solver's cap raised from MuJoCo's
    100 to `iterations`: the error, the swing, the solver's iterations and the jaws' track, next to the timed runs'
    (which keep 100).  Untimed (another machine).  results/contact_speed/check_lift_iterations.json"""
    global _CHECK
    _CHECK = False
    rows = []
    for n in cells:
        for k in ks:
            row, t, X, pts, tris = mujoco_run("lift", "mj", n, k, 0, iterations=iterations)
            row |= {"cells": n, "k": k} | score("lift", t, X, pts, tris)
            row.pop("area", None)
            rows.append(row)
            print({kk: row[kk] for kk in ("cells", "h_s", "error", "swing", "solver_niter_max", "solver_at_cap",
                                         "jaw_deviation_max_m")}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check_lift_iterations.json").write_text(json.dumps(rows, indent=1, default=float))


def drape_reference(n=60, seed=1, h=1e-3):
    """The MuJoCo drape's reference on the timed runs' own model (mj_model: the frictionless prism, condim 1 on disc and
    cloth, the placement's heights as an initial displacement over the flat rest mesh, the joint damping RATE), on the
    CPU (float64), run to rest as runs/mj_drape.py runs (a reading every 0.5 s; at rest once the coefficient stays
    within REST over 3 s, after T_MIN and before T_MAX), and read at T_DRAPE as the timed runs read (the mean of the
    reads every READ_EVERY over the last 0.5 s).  results/contact_speed/reference_mj_n{n}_s{seed}.json"""
    import mujoco
    from runs import mj_drape
    m, pts, tris, q, held = mj_model("drape", n, h)
    d = mujoco.MjData(m)
    free = q[:, 0] >= 0
    d.qpos[q[free, 2]] = np.random.default_rng(seed).uniform(0, 1e-4, len(pts))[free]
    mujoco.mj_forward(m, d)
    a_disc = np.pi * rag.DISC_R ** 2

    def coefficient():
        x = pts.copy()
        x[free] += d.qpos[q[free]]
        return (rag.projected_area(x, tris) - a_disc) / (C.RAG_SIDE ** 2 - a_disc)
    t0 = time.time()
    early = set(np.round(np.arange(T_DRAPE - READ_LAST["drape"], T_DRAPE + 1e-9, READ_EVERY), 9))
    every = int(round(0.5 / h))
    s, at_6, history = 0, [], []
    while True:
        mujoco.mj_step(m, d)
        s += 1
        t = round(s * h, 9)
        if t in early:
            at_6.append(coefficient())
        if s % every == 0:
            history.append(coefficient())
            last = history[-7:]
            if (t >= mj_drape.T_MIN and len(last) == 7 and max(last) - min(last) < mj_drape.REST) or t >= mj_drape.T_MAX:
                break
    row = dict(n=n, seed=seed, h=h, dx=C.RAG_SIDE / n, D_ratio=mj_S(n), disc="prism", drape=history[-1],
               drape_6s=float(np.mean(at_6)), t_rest=t, at_rest=bool(max(last) - min(last) < mj_drape.REST),
               drift=float(max(last) - min(last)), wall=time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"reference_mj_n{n}_s{seed}.json").write_text(json.dumps(row, indent=1))
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--task", type=int, nargs="+")
    ap.add_argument("--point", nargs=4, help="SCENE METHOD N K")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="the folder of the results, in place of results/contact_speed")
    ap.add_argument("--disc", action="store_true", help="the drape on the three discs (disc_check)")
    ap.add_argument("--repeat", action="store_true", help="one timed drape run twice in each engine (repeat_check)")
    ap.add_argument("--reference", nargs=2, type=int, metavar=("N", "SEED"),
                    help="the MuJoCo drape's reference at rest (drape_reference)")
    ap.add_argument("--lift_iterations", action="store_true", help="MuJoCo's lift at large steps, 1000 iterations")
    args = ap.parse_args()
    if args.out:
        global OUT
        OUT = Path(args.out)
    if args.disc or args.repeat:
        import warp as wp
        wp.config.quiet = True
        disc_check() if args.disc else repeat_check()
        return
    if args.reference:
        drape_reference(*args.reference)
        return
    if args.lift_iterations:
        lift_iterations_check()
        return
    if args.count:
        print(len(tasks()))
        return
    if any(t[1].startswith("mjw") for t in tasks()):
        try:
            import warp as wp
            wp.config.quiet = True
        except ImportError:
            pass
    todo = ([(args.point[0], args.point[1], int(args.point[2]), int(args.point[3]),
              args.seed if args.point[0] == "drape" else 0)] if args.point else [tasks()[i] for i in args.task])
    for task in todo:
        try:
            run_task(task)
        except Exception as err:                 # recorded, as a run that the engine does not do
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / name(task)).write_text(json.dumps(
                {"scene": task[0], "method": task[1], "cells": task[2], "k": task[3], "seed": task[4],
                 "failed": f"{type(err).__name__}: {str(err)[:500]}"}, indent=1))
            print(task, "failed:", type(err).__name__, str(err)[:200], flush=True)


if __name__ == "__main__":
    main()

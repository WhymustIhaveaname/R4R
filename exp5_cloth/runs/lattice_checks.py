"""Checks behind what the README says of the two methods added last: MuJoCo's flex under Euler, and dof="trilinear".

Each writes one file into results/checks/ and prints it.

  python runs/lattice_checks.py contact      # a flat rag on a plane: the contacts of a flex and of a lattice, and where it rests
  python runs/lattice_checks.py disc         # the same on the drape's disc, the rag's centre held
  python runs/lattice_checks.py iterations   # the lattice strip under `discrete` with MuJoCo's default 100 iterations and without the cap
  python runs/lattice_checks.py limit        # the lattice strip below and above its bending's explicit limit
  python runs/lattice_checks.py twist        # the lattice strip's torsion mode against the plate's
  python runs/lattice_checks.py faces        # the share of the strip's mode that the faces carry, at the two gaps
  python runs/lattice_checks.py euler        # Euler's limit, and Euler with the pilot's damping
  python runs/lattice_checks.py gap          # (GPU) the hanging lattice in MJWarp and MuJoCo at three gaps between its layers
  python runs/lattice_checks.py eulerdamp    # (GPU) MJWarp's Euler with and without eulerdamp
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from theory import linear, meshes, strip_theory  # noqa: E402
from engines import mjcloth, strip  # noqa: E402

OUT = C.RESULTS / "checks"
W0 = strip.omega_continuum()


def lattice_run(n, h, D_ratio, option=None, periods=2.0):
    """(omega / omega_continuum, zeta) of the lattice strip's bending mode under `discrete`, as mjw_strip.run reads it,
    in MuJoCo (float64); option: the MJCF option string in place of mjcloth.LATTICE_OPTION."""
    old = mjcloth.LATTICE_OPTION
    try:
        if option is not None:
            mjcloth.LATTICE_OPTION = option
        m, pts, q, mass = strip_theory.lattice_strip(n, D_ratio, strip.SCALE, h=h, integrator="discrete")
    finally:
        mjcloth.LATTICE_OPTION = old
    d = mujoco.MjData(m)
    free = q[:, 0, 2] >= 0
    shape = strip.phi(pts[free, 0]) / strip.phi(np.array([strip.L]))[0]
    for layer in range(2):
        d.qvel[q[free, layer, 2]] = strip.U_TIP * W0 * shape
    wts = mass[free] * shape / np.sum(mass[free] * shape * shape)
    n_steps = int(round(periods * 2 * np.pi / W0 / h))
    every = max(1, n_steps // 400)
    ts, qs = [], []
    for k in range(1, n_steps + 1):
        mujoco.mj_step(m, d)
        if k % every == 0:
            ts.append(k * h)
            qs.append(wts @ d.qpos[q[free][:, :, 2]].mean(1))
            if not np.isfinite(qs[-1]) or abs(qs[-1]) > 1e3 * strip.U_TIP:
                return float("nan"), float("nan")
    w, z = C.measure(np.array(ts), np.array(qs), W0, 0.01)
    return w / W0, z


def contact():
    """The 30 cm rag flat on a plane, 0.2 mm into its contact, under gravity and a joint damping for 1 s: the
    contacts MuJoCo makes for the flex and for the lattice, and how far the lowest vertex ends below the plane's
    contact surface.  A plane and an interpolated flex get mjMAXCONPAIR contacts at most."""
    from theory.mujoco_rows import sink
    rows = []
    for n in (4, 6, 10, 20):
        pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
        table = f'<geom type="plane" size="1 1 0.01" pos="0 0 {-C.RAG_RADIUS:.12g}" contype="2" conaffinity="0" condim="1"/>'
        con = '<contact contype="1" conaffinity="3" condim="1" selfcollide="none"/>'
        for lattice in (None, (n, n)):
            t_, E = C.thickness_and_E(C.D0, C.Y0 / 2 if lattice else C.Y0)
            m = mjcloth.build(pts, tris, rho_a=C.RAG_RHO_A, E=E, nu=C.NU, t=t_, h=2e-3, integrator="discrete",
                              gravity=(0, 0, -C.G), contact=True, contact_xml=con, radius=C.RAG_RADIUS, extra_world=table,
                              lattice=lattice, extra_option=mjcloth.LATTICE_OPTION if lattice else "")
            if lattice:
                mjcloth.lump_lattice(m, pts, n, n, C.RAG_RHO_A)
            m.dof_damping[:] = 14 * m.body_mass[m.dof_bodyid]
            d = mujoco.MjData(m)
            mujoco.mj_setConst(m, d)
            for _ in range(500):
                mujoco.mj_step(m, d)
            rows.append(dict(n=n, vertices=len(pts), kind="lattice" if lattice else "flex", contacts=int(d.ncon),
                             lowest_vertex_m=float(d.flexvert_xpos[:, 2].min()), speed_m_s=float(np.abs(d.qvel).max())))
            print(rows[-1], flush=True)
    return dict(mjMAXCONPAIR=int(mujoco.mjMAXCONPAIR), sink_m=float(sink()), rows=rows)


def disc():
    """The drape's start: the 30 cm rag flat on the 21 cm disc (mj_drape's disc and contact), its centre held, under
    gravity and mj_drape's joint damping for 1 s: as a flex and as a lattice, the contacts with the disc and how far
    the vertices over the disc end below its top.  An interpolated flex's contacts with any geom are reduced to
    mjMAXCONPAIR (engine_collision_driver.c, flexReducible)."""
    from runs import mj_drape as MD
    from theory.rag import DISC_R, DISC_TOP
    rows = []
    for n in (10, 20, 30):
        pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, n, n)
        pts = pts.copy()
        pts[:, :2] -= C.RAG_SIDE / 2
        pts[:, 2] = DISC_TOP + C.RAG_RADIUS
        centre = int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))
        over = np.hypot(pts[:, 0], pts[:, 1]) < DISC_R - C.RAG_SIDE / n
        contact = f'<contact contype="1" conaffinity="1" condim="1" solref="{MD.TAU_CONTACT} 1" selfcollide="none"/>'
        cyl = f'<geom type="cylinder" size="{DISC_R} {DISC_TOP / 2}" pos="0 0 {DISC_TOP / 2}" solref="{MD.TAU_CONTACT} 1"/>'
        for lattice in (None, (n, n)):
            t_, E = C.thickness_and_E(C.D0, C.Y0 / 2 if lattice else C.Y0)
            m = mjcloth.build(pts, tris, rho_a=C.RAG_RHO_A, E=E, nu=C.NU, t=t_, h=MD.H, integrator="discrete",
                              gravity=(0, 0, -C.G), contact=True, contact_xml=contact, radius=C.RAG_RADIUS,
                              extra_world=cyl, pins=[centre], lattice=lattice,
                              extra_option=mjcloth.LATTICE_OPTION if lattice else "")
            if lattice:
                mjcloth.lump_lattice(m, pts, n, n, C.RAG_RHO_A)
            m.dof_damping[:] = MD.RATE * m.body_mass[m.dof_bodyid]
            d = mujoco.MjData(m)
            mujoco.mj_setConst(m, d)
            for _ in range(int(round(1.0 / MD.H))):
                mujoco.mj_step(m, d)
            z = d.flexvert_xpos[over, 2] - (DISC_TOP + C.RAG_RADIUS)
            rows.append(dict(n=n, dx_m=C.RAG_SIDE / n, kind="lattice" if lattice else "flex", contacts=int(d.ncon),
                             vertices_over_disc=int(over.sum()), lowest_over_disc_m=float(z.min()),
                             speed_m_s=float(np.abs(d.qvel).max())))
            print(rows[-1], flush=True)
    return dict(mjMAXCONPAIR=int(mujoco.mjMAXCONPAIR), rows=rows)


def iterations():
    """`discrete` solves M + K by conjugate gradients, at most opt.iterations of them (engine_metric.c, mj_effSolve)."""
    rows = []
    for n, hs in ((10, (1e-3, 5e-3)), (20, (1e-3,))):
        k = strip_theory.D_lattice(n)
        for h in hs:
            for it in (100, 1000, 10000):
                w, z = lattice_run(n, h, k, option=f'iterations="{it}"')
                rows.append(dict(n=n, h=h, iterations=it, omega=w, zeta=z))
                print(rows[-1], flush=True)
    return dict(rows=rows)


def limit():
    """The lattice's bending is explicit (engine_metric.c: mjd_flexBend_mulRange skips an interpolated flex): below
    2 / w_max of the bending the mode is the continuum's, above it the run is lost."""
    rows = []
    for n in (5, 10):
        k = strip_theory.D_lattice(n)
        lim = strip_theory.lattice_limit(n, k)
        for f in (0.5, 0.9, 1.1, 1.5):
            w, z = lattice_run(n, f * lim, k)
            rows.append(dict(n=n, limit_s=lim, fraction=f, omega=w, zeta=z))
            print(rows[-1], flush=True)
    return dict(rows=rows)


def twist():
    """The strip's first torsion mode over its first bending mode: the Kirchhoff plate's (plate_ritz, nu = 0), the
    flex's (linear modes of the alternating mesh) and the lattice's at its D*."""
    from theory import plate_ritz
    w_plate = plate_ritz.modes(strip.L, strip.W, nu=0.0, D=C.D0, rho_a=C.RHO_A, k=4)
    rows = []
    for n in (5, 10, 20):
        k = strip_theory.D_lattice(n)
        _, torsion, _ = strip_theory.S_lattice(n, full=True, D_ratio=k)
        rows.append(dict(n=n, D_ratio=k, lattice_torsion_over_bending=torsion))
        print(rows[-1], flush=True)
    return dict(plate_modes_over_bending=[float(w / w_plate[0]) for w in w_plate], rows=rows)


def faces():
    """The strip's bending mode at D -> 0, from two rigidities: the share of the continuum's omega^2 that the faces
    alone carry.  Over 1, no D* exists."""
    rows = []
    for gap in (mjcloth.GAP, 1e-5, mjcloth.GAP_FLOAT32):
        for n in (4, 5, 8, 10):
            try:
                s1, s2 = (1 / strip_theory.S_lattice(n, True, D_ratio=k, gap=gap) for k in (1.0, 2.0))
                rows.append(dict(gap_m=gap, n=n, faces_share=float(2 * s1 - s2)))
            except AssertionError as err:            # no clean bending mode among the lowest
                rows.append(dict(gap_m=gap, n=n, failed=str(err)[:200]))
            print(rows[-1], flush=True)
    return dict(rows=rows)


def euler():
    """Euler on the strip (alternating, elastic membrane): its limit 2 / w_max over dx / c, c = sqrt(Y / rho_A); the
    mode at 0.9 of it; and with the pilot's damping (zeta 0.05) at half of it."""
    rows = []
    for n in (5, 10, 20):
        pts, tris, dx = strip.mesh("alternating", n)
        t_, E = C.thickness_and_E(C.D0 * strip.SCALE, C.Y0 * strip.SCALE)
        m = mjcloth.build(pts, tris, rho_a=C.RHO_A * strip.SCALE, E=E, nu=C.NU, t=t_, h=1e-6, integrator="Euler",
                          pins=np.where(pts[:, 0] <= 1e-12)[0], area=(strip.L + dx) * strip.W, elastic2d="both")
        lim = 2 / linear.w_max(m, mujoco.MjData(m))
        w, z = strip.run("alternating", n, 0.9 * lim, integrator="Euler", arm="both", zeta=0.0)
        wd, zd = strip.run("alternating", n, 0.5 * lim, integrator="Euler", arm="both", zeta=C.ZETA0)
        rows.append(dict(n=n, dx=dx, limit_s=lim, limit_over_dx_c=lim / dx * np.sqrt(C.Y0 / C.RHO_A), omega_undamped=w / W0,
                         zeta_undamped=z, omega_damped=wd / W0, zeta_damped=zd))
        print(rows[-1], flush=True)
    return dict(rows=rows)


def gap():
    """The hanging sheet (swing.py) as a lattice at 1 ms, settled in MuJoCo as swing.py settles it, then run in MJWarp
    (float32) and in MuJoCo (float64) on the same model: its layers 1e-6, 1e-5 and 1e-4 m apart, each given half the
    cloth's D (no D* is needed to see whether float32 runs it).  Each run's error against the GT, the two motions
    against each other, and the sheet's stretch at the end of the settle."""
    from runs import swing
    rows = []
    gt = swing.GroundTruth()
    k = swing.HS.index(1e-3)
    real, gaps = swing.lattice_S, (mjcloth.GAP, mjcloth.GAP_FLOAT32)
    swing.lattice_S = lambda n, lumped, gap=None: 0.5                # D_ratio 0.5 at every gap
    try:
        for n in (5, 10):
            for g in (1e-6, 1e-5, 1e-4):
                mjcloth.GAP = mjcloth.GAP_FLOAT32 = g
                rec, u = {"cells": n, "gap_m": g}, {}
                for engine in ("mjw", "mj"):
                    try:
                        row, u[engine] = swing.run_point((f"{engine}_trilinear_lumped", n, k), gt, save=False)
                        rec |= {f"{kk}_{engine}": row.get(kk) for kk in ("error", "stretch", "cut")}
                    except Exception as err:
                        rec[f"failed_{engine}"] = f"{type(err).__name__}: {str(err)[:200]}"
                if all(u.get(e) is not None for e in ("mjw", "mj")):
                    rec["mjw_against_mj"] = swing.error(u["mjw"], u["mj"])
                rows.append(rec)
                print(rec, flush=True)
    finally:
        swing.lattice_S = real
        mjcloth.GAP, mjcloth.GAP_FLOAT32 = gaps
    return dict(rows=rows)


def eulerdamp():
    """(GPU) MJWarp's Euler on the hanging sheet at half its limit, no damping: the wall time of 400 steps with
    MuJoCo's default flags and with eulerdamp disabled (mjcloth.EULER_FLAGS), and the two motions against each
    other.  The sheet is the speed figure's (swing.sheet, masses lumped)."""
    import time
    import warp as wp
    from runs import swing
    from engines.mjwarp import Engine
    rows = []
    for n in (20, 40, 80):
        pts, tris, held, _ = swing.sheet(n)
        t_, E = C.thickness_and_E(C.D0 * swing.strip_S(swing.strip_cells(n), True))
        out = {}
        for flags in ("", mjcloth.EULER_FLAGS):
            m = swing.cloth(pts - np.array([swing.W / 2, swing.L / 2, 0]), tris, held, True, h=1e-5, integrator="Euler",
                            elastic2d="both", E=E, t=t_, gravity=(0, -C.G, 0), flags=flags, extra_option='solver="CG"')
            m.opt.timestep = 0.5 * 2 / linear.w_max(m, mujoco.MjData(m))
            d = mujoco.MjData(m)
            d.qvel[:] = 1e-4 * np.random.default_rng(0).standard_normal(m.nv)
            e = Engine("mjw", m, d)
            e.steps(1)                                            # compiles
            e.steps(1)                                            # records the graph
            wp.synchronize()
            t0 = time.perf_counter()
            for _ in range(400):
                e.steps(1)
            wp.synchronize()
            out[flags] = (time.perf_counter() - t0, e.qpos())
        (wall_default, q0), (wall_off, q1) = out[""], out[mjcloth.EULER_FLAGS]
        rows.append(dict(cells=n, nv=int(m.nv), wall_default_s=wall_default, wall_eulerdamp_off_s=wall_off,
                         ratio=wall_default / wall_off, qpos_difference=float(np.abs(q0 - q1).max())))
        print(rows[-1], flush=True)
    return dict(gpu=wp.get_device().name, rows=rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for what in sys.argv[1:]:
        rec = globals()[what]()
        (OUT / f"{what}.json").write_text(json.dumps(rec, indent=1, default=float))
        print("wrote", OUT / f"{what}.json")

"""The drape tests of real rags (Garcia-Camacho et al. 2024's method; the Household Cloth Object Set and Coltraro et al.
2025's fabrics), in Genesis 1.5.0 (FEM cloth, kappa by edge) and MuJoCo 4.0.0 (float64, `discrete`, elastic membrane),
built with recipe.py's constructors and stiffness.

The test: a rectangular cloth (folded to a rectangle if an edge is over 50 cm) laid on a circular plate whose diameter
is 60 % of its short edge, photographed from above.  The drape ratio is (A3 - A2) / (A1 - A2), A1 the flat cloth's
area, A2 the plate's, A3 the projected area of the draped cloth (TextileCharacterization_repo, src/stiffness.py).
Here: the cloth centred on the plate, flat (its rest shape in both engines), every vertex but the held one started at a
random height of 0 to 0.1 mm over it (placement(seed): one placement; Genesis's held vertex too), the vertex on the axis
held, settled under gravity; read the drape ratio and the folds.  One real measurement is one placement; the simulation
reads the mean over the placements of plan().  (Until 2026-12-08 MuJoCo's placement was in the rest shape; those runs
are replaced.)

A folded cloth (two layers) is one sheet of twice the areal density and twice the bending rigidity: the layers slide on
each other (no friction between them), so its bending length is a layer's (README.zh.md, "真实布料").  With Y large
the drape depends on the cloth only through the bending length c = (D / rho_A g)^(1/3): a run is given c and the
geometry, at rho_A = RHO_A and Y = Y_REF unless told otherwise (`--rho-a`, `--Y` check that on one case).

  python runs/real_drape.py run --engine genesis --geom hcos_rag --c 0.02 --seed 1 [--dx 3.125e-3] [--mu 0] [--Y 1000]
  python runs/real_drape.py plan --engine mujoco --jobs 60 [--part 0/2] [--geoms a3,c30x43]   # plan()'s missing runs
  python runs/real_drape.py missing                               # what plan() still lacks (exit 1 if any)

Mesh: the alternating one, the geometry's cells (GEOMS: even counts, within 0.4 % of square, 6 to 6.5 mm, inside
recipe.bending's drape range, 6 to 15 mm for MuJoCo, 2.5 to 15 mm for Genesis; the stiffness at sqrt(dx_x dx_y)), or
square cells of --dx.  The runs' cost: NOTES, findings of 2026-12-07 and 12-08.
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
from theory.rag import projected_area  # noqa: E402

OUT = C.RESULTS / "real_drape"
DISC_TOP = 0.3              # m, the plate's top over the floor
RHO_A = 0.2                 # kg/m^2, the scan's areal density (the drape depends on c alone: checked with --rho-a)
Y_REF = 1000.0              # N/m, the scan's membrane stiffness (checked with --Y)
HALF_THICKNESS = 5e-4       # m, the contact offset
# name: (short edge, long edge, plate diameter in m; cells along them, even, about 6 mm and at least 6 mm, MuJoCo's drape
# range).  hcos_*: Garcia-Camacho et al.'s Household Cloth Object Set (TextileCharacterization_repo,
# results/HCOS/HCOS_stiffness_data.csv: short, long, plate).  a3 and c*: Coltraro et al.'s fabrics as each test measured
# them (results/Franco/Franco_stiffness_data.csv: short, long, plate; theory/real_cloth.COLTRARO): a3 is 30 x 42 cm on
# 18 cm (wool and stiff cotton on A3); c<short>x<long> the others.  Cells within 0.4 % of square.
GEOMS = {"hcos_rag": (0.35, 0.50, 0.21, 56, 80), "hcos_towel": (0.30, 0.50, 0.18, 48, 80),
         "hcos_napkin": (0.50, 0.50, 0.30, 80, 80), "a3": (0.30, 0.42, 0.18, 50, 70),
         "c30x43": (0.30, 0.43, 0.18, 46, 66), "c30x40": (0.30, 0.40, 0.18, 48, 64), "c31x42": (0.31, 0.42, 0.18, 50, 68),
         "c28x42": (0.28, 0.42, 0.18, 44, 66), "c43x59": (0.43, 0.59, 0.25, 70, 96), "c42x62": (0.42, 0.62, 0.25, 68, 100),
         "c42x56": (0.42, 0.56, 0.25, 66, 88), "c43x60": (0.43, 0.60, 0.25, 66, 92)}


def cells(geom, dx=None):
    """(nx, ny, the cells' sides, the effective dx = sqrt(dx_x dx_y) given to recipe.bending): the geometry's own
    cells, or square cells of dx (a whole, even number of them along each edge)."""
    a, b, _, nx, ny = GEOMS[geom]
    if dx is not None:
        nx, ny = int(round(a / dx)), int(round(b / dx))
        if abs(a / dx - nx) > 1e-6 or abs(b / dx - ny) > 1e-6:
            raise ValueError(f"{geom}: dx = {dx} m is not a whole number of cells on {a} x {b} m")
    if nx % 2 or ny % 2:
        raise ValueError(f"{geom}: {nx} x {ny} cells: an even number each way puts a vertex on the axis")
    return nx, ny, (a / nx, b / ny), float(np.sqrt(a / nx * b / ny))


# MuJoCo's settling, as runs/mj_drape.py: a joint damping RATE times each vertex's mass, read every 0.5 s, at rest when
# the ratio stays within REST over 3 s, no sooner than T_MIN, no later than T_MAX
MJ_H = 1e-3
MJ_TAU_CONTACT = 5e-3
MJ_RATE = 5.0
MJ_T_MIN, MJ_T_MAX, MJ_REST = 6.0, 60.0, 3e-5
GS_H = 0.05                 # s, Genesis's long step (backward Euler's fixed point is the equilibrium)


def mesh(geom, dx=None):
    """The cloth flat at z = 0, centred on the axis: points, triangles, the vertex on the axis, the rim in order."""
    a, b = GEOMS[geom][:2]
    nx, ny, _, _ = cells(geom, dx)
    pts, tris = meshes.make("alternating", a, b, nx, ny)
    pts = pts.copy()
    pts[:, 0] -= a / 2
    pts[:, 1] -= b / 2
    centre = int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))
    assert np.hypot(*pts[centre, :2]) < 1e-9
    rim = np.flatnonzero((np.abs(np.abs(pts[:, 0]) - a / 2) < 1e-9) | (np.abs(np.abs(pts[:, 1]) - b / 2) < 1e-9))
    rim = rim[np.argsort(np.arctan2(pts[rim, 1], pts[rim, 0]))]
    return pts, tris, centre, rim


def placement(seed, n):
    """One placement: every vertex's initial height over the flat cloth, uniform in 0 to 0.1 mm (the same in both
    engines; the rest shape stays flat in both)."""
    return np.random.default_rng(seed).uniform(0.0, 1e-4, n)


def drape_ratio(x, tris, geom):
    a, b, d = GEOMS[geom][:3]
    a_disc = np.pi * d ** 2 / 4
    return (projected_area(x, tris) - a_disc) / (a * b - a_disc)


def folds(z):
    """The folds around the rim: the maxima of its height that stand 1 mm or more over their valleys (mj_drape.folds)."""
    from runs.mj_drape import folds as f
    return f(z)


def genesis(geom, c, seed, dx, rho_a=RHO_A, Y=Y_REF, mu=0.0, shear=None, frames=None):
    import genesis as gs
    from engines import genesis_ipc_cloth as G
    from engines.genesis_static import settle
    D = rho_a * C.G * c ** 3
    R.genesis_init()
    pts, tris, centre, rim = mesh(geom, dx)
    dx_eff = cells(geom, dx)[3]
    pts[:, 2] = DISC_TOP + R.genesis_start(HALF_THICKNESS)
    start = pts.copy()                                  # the rest shape is pts, flat; the placement is the start
    start[:, 2] += placement(seed, len(pts))
    held = np.zeros(len(pts), bool)
    held[centre] = True
    sc = gs.Scene(sim_options=gs.options.SimOptions(dt=GS_H, substeps=1, gravity=(0.0, 0.0, -C.G)),
                  coupler_options=gs.options.IPCCouplerOptions(**R.genesis_ipc_options(enable_rigid_ground_contact=False)),
                  show_viewer=False)
    ent = R.genesis_cloth(sc, pts, tris, D=D, Y=Y, rho_a=rho_a, half_thickness=HALF_THICKNESS, task="drape", dx=dx_eff,
                          friction=1.0, fixed=held, position=start, shear=shear)
    disc = gs.morphs.Cylinder(pos=(0.0, 0.0, DISC_TOP / 2), radius=GEOMS[geom][2] / 2, height=DISC_TOP, fixed=True)
    sc.add_entity(disc, material=gs.materials.Rigid(coup_type="ipc_only", coup_friction=mu ** 2))   # geometric mean
    sc.build()
    t0 = time.time()
    x, move, steps = settle(sc, ent, steps=1000, tol=1e-7, about_axis=mu == 0, frames=frames)
    wall = time.time() - t0
    G.release(sc)
    return dict(drape=drape_ratio(x, tris, geom), folds=folds(x[rim, 2]), move=move, steps=steps, wall=wall,
                kappa_ratio=R.bending("genesis", "drape", dx_eff), min_z=float(x[:, 2].min()), x=x, tris=tris)


def mujoco(geom, c, seed, dx, rho_a=RHO_A, Y=Y_REF, mu=0.0, shear=None, trace=False):
    import mujoco as mj
    if shear is not None:
        raise ValueError("MuJoCo's flex membrane is isotropic: its shear is Y / (2 (1 + nu))")
    from engines import mjcloth
    D = rho_a * C.G * c ** 3
    pts, tris, centre, rim = mesh(geom, dx)
    dx_eff = cells(geom, dx)[3]
    pts[:, 2] = DISC_TOP + HALF_THICKNESS              # the rest shape, flat (until 2026-12-08 the placement was in it)
    bump = placement(seed, len(pts))                    # the placement: the free vertices' initial heights (qpos)
    condim = 1 if mu == 0 else 3
    contact = (f'<contact contype="1" conaffinity="1" condim="{condim}" friction="{mu if mu else 1}" '
               f'solref="{MJ_TAU_CONTACT} 1" selfcollide="none"/>')
    r = GEOMS[geom][2] / 2
    disc = (f'<geom type="cylinder" size="{r} {DISC_TOP / 2}" pos="0 0 {DISC_TOP / 2}" solref="{MJ_TAU_CONTACT} 1" '
            f'condim="{condim}" friction="{mu if mu else 1}"/>')
    k = R.bending("mujoco", "drape", dx_eff)
    m = R.mujoco_cloth(pts, tris, D=D * k, Y=Y, rho_a=rho_a, stretch="membrane", h=MJ_H, masses="lumped",
                       pins=[centre], contact=True, contact_xml=contact, radius=HALF_THICKNESS, extra_world=disc)
    q, dof = mjcloth.vertex_dofs(m, len(pts))
    free = q[:, 0] >= 0
    body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    damping = np.zeros(m.nv)
    damping[dof[free].ravel()] = MJ_RATE * np.repeat(m.body_mass[body[free]], 3)
    qpos = np.zeros(m.nq)
    qpos[q[free, 2]] = bump[free]
    d = R.mujoco_data(m, qpos=qpos, joint_damping=damping)
    t0 = time.time()
    t, history = 0.0, []
    per_read = int(round(0.5 / m.opt.timestep))
    while t < MJ_T_MAX:
        for _ in range(per_read):
            mj.mj_step(m, d)
        t += per_read * m.opt.timestep
        x = pts.copy()
        x[free] += d.qpos[q[free]]
        history.append(drape_ratio(x, tris, geom))
        last = history[-7:]
        if trace:
            print(f"  t {t:5.1f} s  drape {history[-1]:.5f}  folds {folds(x[rim, 2])}", flush=True)
        if t >= MJ_T_MIN and len(last) == 7 and max(last) - min(last) < MJ_REST:
            break
    return dict(drape=history[-1], folds=folds(x[rim, 2]), drift=float(max(last) - min(last)), t=t,
                wall=time.time() - t0, D_ratio=k, min_z=float(x[:, 2].min()), x=x, tris=tris)


def tag(engine, geom, c, seed, dx, rho_a=RHO_A, Y=Y_REF, mu=0.0, shear=None):
    extra = ("" if rho_a == RHO_A else f"_rho{rho_a:g}") + ("" if Y == Y_REF else f"_Y{Y:g}") + (
        "" if mu == 0 else f"_mu{mu:g}") + ("" if shear is None else f"_G{shear:g}")
    return f"{engine}_{geom}_c{1e3 * c:g}mm_dx{1e3 * dx:.4g}_s{seed}{extra}"


def run(engine, geom, c, seed, dx=None, rho_a=RHO_A, Y=Y_REF, mu=0.0, shear=None, save=True, trace=False):
    f = genesis if engine == "genesis" else mujoco
    kw = dict(trace=trace) if engine == "mujoco" else {}
    r = f(geom, c, seed, dx, rho_a=rho_a, Y=Y, mu=mu, shear=shear, **kw)
    x = r.pop("x")
    r.pop("tris")
    nx, ny, sides, dx_eff = cells(geom, dx)
    r = dict(engine=engine, geom=geom, c=c, seed=seed, dx=dx_eff, cells=[nx, ny], cell_sides=list(sides), rho_a=rho_a,
             Y=Y, mu=mu, shear=shear, D=rho_a * C.G * c ** 3, init="flat rest, placement in the start", **r)
    dx = dx_eff
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        name = tag(engine, geom, c, seed, dx, rho_a, Y, mu, shear)
        (OUT / f"{name}.json").write_text(json.dumps(r, indent=1))
        if seed == 1:                                   # one placement's shape a point, for the figures
            (OUT / "shapes").mkdir(exist_ok=True)
            np.savez_compressed(OUT / "shapes" / f"{name}.npz", x=x.astype(np.float32))
    return r


# The runs (plan): every run behind README 5's figure and tables, by engine.  The scan of c on every geometry in both
# engines; Genesis also on finer meshes (A3 3 mm, the small towel 3.125 mm) and its checks on A3 (the in-plane shear,
# rho_A, Y, the plate's friction)
C_SCAN = (0.007, 0.010, 0.014, 0.020, 0.028, 0.040)          # m, steps of sqrt 2
C_OF = {"a3": C_SCAN, "hcos_rag": C_SCAN[1:5], "hcos_towel": C_SCAN[1:4], "hcos_napkin": C_SCAN[1:4],
        "c30x43": C_SCAN[1:5], "c30x40": C_SCAN[1:4], "c31x42": C_SCAN[1:4], "c28x42": C_SCAN[1:],
        "c43x59": C_SCAN[1:5], "c42x62": C_SCAN[1:4], "c42x56": C_SCAN[1:], "c43x60": C_SCAN[1:4]}
SHEAR_LOW = 20.0            # N/m: the in-plane shear stiffness of the order the elongations and KES give (README)
DX_FINE = {"a3": (3e-3, C_SCAN[:4]), "hcos_towel": (3.125e-3, C_SCAN[:3])}   # Genesis's finer meshes and their c


def seeds(engine, geom):
    """The placements a point: Genesis 6 on A3 and the HCOS rags (run so on 2026-12-07), 4 elsewhere; MuJoCo 4."""
    return range(1, 7) if engine == "genesis" and geom in ("a3", "hcos_rag") else range(1, 5)


def plan(engine):
    """Every run, as dicts of run()'s arguments.  c = 7 mm on A3 only at 6 mm (there the mesh is too coarse for the
    narrow folds and the ratio rises again), on 3 mm meshes in Genesis; with friction a Genesis run takes its 1000
    steps (the cloth creeps on the plate at eps_v)."""
    runs = [dict(geom=g, c=c, seed=s) for g, cs in C_OF.items() for c in cs for s in seeds(engine, g)]
    if engine == "genesis":
        runs += [dict(geom=g, c=c, seed=s, dx=dx) for g, (dx, cs) in DX_FINE.items() for c in cs for s in (1, 2)]
        runs += [dict(geom="a3", c=c, seed=s, shear=SHEAR_LOW) for c in C_SCAN[1:4] for s in range(1, 5)]
        runs += [dict(geom="a3", c=0.014, seed=s, **kw) for kw in (dict(Y=5000.0), dict(rho_a=0.5), dict(mu=0.6))
                 for s in (1, 2)]
    return runs


def name_of(engine, r):
    return tag(engine, r["geom"], r["c"], r["seed"], cells(r["geom"], r.get("dx"))[3], r.get("rho_a", RHO_A),
               r.get("Y", Y_REF), r.get("mu", 0.0), r.get("shear"))


def missing(engine):
    """The runs of plan(engine) with no result in OUT (README 5's tables are made only when none is missing)."""
    return [name_of(engine, r) for r in plan(engine) if not (OUT / f"{name_of(engine, r)}.json").exists()]


def arguments(engine, r):
    out = ["run", "--engine", engine, "--geom", r["geom"], "--c", str(r["c"]), "--seed", str(r["seed"])]
    for key, flag in (("dx", "--dx"), ("rho_a", "--rho-a"), ("Y", "--Y"), ("mu", "--mu"), ("shear", "--shear")):
        if key in r:
            out += [flag, str(r[key])]
    return out


def execute(engine, jobs, part="0/1", gpus="0", geoms=None, names=None):
    """Every run of plan(engine) not yet in OUT (and not running here), on the geometries given (all if None), `jobs`
    at a time as subprocesses (Genesis: on the GPUs in turn).  Exits with 1 if any run failed (its log in R4R_LOGS)."""
    import os
    import subprocess
    import threading
    from concurrent.futures import ThreadPoolExecutor
    i, n = map(int, part.split("/"))
    running = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    todo = []
    for r in [r for r in plan(engine) if geoms is None or r["geom"] in geoms][i::n]:
        name = name_of(engine, r)
        if names is not None and name not in names:
            continue
        tail = " ".join(arguments(engine, r))
        busy = any(line.rstrip().endswith(tail) for line in running.splitlines())
        if not (OUT / f"{name}.json").exists() and not busy:
            todo.append((name, r))
    print(len(todo), "runs to do", flush=True)
    logs = Path(os.environ.get("R4R_LOGS", "/tmp/real_drape_logs"))
    logs.mkdir(parents=True, exist_ok=True)
    gpu = gpus.split(",")
    gate = threading.Lock()

    def count():
        ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
        return sum(f"real_drape.py run --engine {engine} " in line for line in ps.splitlines())

    def one(k, name, r):
        cmd = [sys.executable, str(Path(__file__).resolve())] + arguments(engine, r)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   CUDA_VISIBLE_DEVICES=gpu[k % len(gpu)])
        with gate:                          # no more than `jobs` runs of this engine, counting ones started elsewhere
            while count() >= jobs:
                time.sleep(10)
            with open(logs / f"{name}.log", "w") as log:
                proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            time.sleep(2)
        t0 = time.time()
        proc.wait()
        ok = proc.returncode == 0 and (OUT / f"{name}.json").exists()
        print(f"{name} exit {proc.returncode} {time.time() - t0:.0f} s" + ("" if ok else " FAILED"), flush=True)
        return name, ok

    with ThreadPoolExecutor(jobs) as ex:
        results = [f.result() for f in [ex.submit(one, k, name, r) for k, (name, r) in enumerate(todo)]]
    failed = [name for name, ok in results if not ok]
    print(f"{len(results) - len(failed)} done, {len(failed)} failed" + (": " + " ".join(failed) if failed else ""),
          flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "plan", "missing"])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--geoms", default=None, help="plan: these geometries only, comma-separated")
    ap.add_argument("--names", default=None, help="plan: only the runs named in this file, one a line")
    ap.add_argument("--engine", default="genesis", choices=["genesis", "mujoco"])
    ap.add_argument("--geom", default="a3", choices=list(GEOMS))
    ap.add_argument("--c", type=float, default=0.02, help="bending length (m)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dx", type=float, default=None)
    ap.add_argument("--rho-a", type=float, default=RHO_A)
    ap.add_argument("--Y", type=float, default=Y_REF)
    ap.add_argument("--mu", type=float, default=0.0, help="the plate's friction")
    ap.add_argument("--shear", type=float, default=None, help="Genesis: the in-plane shear stiffness G (N/m)")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--nosave", action="store_true")
    a = ap.parse_args()
    if a.what == "missing":
        absent = 0
        for e in ("genesis", "mujoco"):
            m = missing(e)
            print(e, len(plan(e)), "runs,", len(m), "missing", " ".join(m[:20]))
            absent += len(m)
        sys.exit(1 if absent else 0)
    if a.what == "plan":
        execute(a.engine, a.jobs, a.part, a.gpus, a.geoms.split(",") if a.geoms else None,
                set(Path(a.names).read_text().split()) if a.names else None)
        sys.exit()
    r = run(a.engine, a.geom, a.c, a.seed, a.dx, a.rho_a, a.Y, a.mu, a.shear, save=not a.nosave, trace=a.trace)
    print(json.dumps(r))

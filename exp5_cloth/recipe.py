"""Experiment 5 as settings to use: the bending stiffness each engine wants on a mesh, and a cloth built in each
engine with every setting that has to differ from the engine's default (README.zh.md, section 4, "怎么用").

  bending(engine, task, dx, ...)      the stiffness to give, over the cloth's own: D*/D for MuJoCo and MJWarp (give
                                      the flex the rigidity D x this), kappa*/(D/2) for Genesis (give libuipc the
                                      kappa (D/2) x this)
  strip_S(dx_mm)                      the table MuJoCo's drape took its D* from (moved from runs/mj_drape.py)
  genesis_init(), genesis_ipc_options(), genesis_cloth(scene, ...), genesis_start(half_thickness)
  mujoco_cloth(pts, tris, ...), edge_tau(task, dx, h), lump_masses(m, ...), mujoco_data(m, ...), mjwarp(m, d, ...)
  contact(engine, task, h), mujoco_contact_xml(c), genesis_friction(mu)    contact for gripping and wiping (README
                                      2.6), applied only where asked for

Calibrated on this experiment's cloth (theory/common.py: D = 5 uN m, Y = 1000 N/m, nu = 0, rho_A = 0.15 or
0.2 kg/m^2) and meshes (theory/meshes.py; dx is a cell's side).  On the meshes the experiment ran, bending returns the
value the runs used (from their own records or tables, so the figures are reproduced: `python recipe.py check`);
between them only where a task's value is smooth in dx; anything else, a dx outside those meshes, or a mesh, method,
mass lumping or edge rule that was not run, raises OutOfRange.  It never returns an end's value.

  python recipe.py table    # README.zh.md's table, from the functions below
  python recipe.py check    # every run's value against bending's, and the constructors' checks: results/checks/recipe.json
"""

import functools
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                # exp5_cloth
for _p in (HERE, HERE.parent):                        # its packages (theory/, engines/, ...), and the repository's figures.py
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from theory import common as C  # noqa: E402

RESULTS = HERE / "results"
ENGINES = ("mujoco", "genesis")
TASKS = ("strip", "hang", "lift", "drape")
MESHES = ("alternating", "grid", "unstructured")
STRETCHES = ("membrane", "euler", "edge")
SHEET = 0.4                                           # m, the hanging sheet's length (runs/swing.py, engines/hang.py)
SQUARE = range(5, 41, 5)                              # strip cells with square cells: 2n/5 across its 4 cm, 20 to 2.5 mm


class OutOfRange(ValueError):
    """The value asked for was not calibrated: a dx off the meshes run, or a mesh, method or setting not run."""


# ---- the bending stiffness ----------------------------------------------------------------------------------------

def bending(engine, task, dx, mesh="alternating", *, masses=None, stretch=None, edges=None):
    """The bending stiffness to give, over the cloth's own, on a mesh of cell dx (m).

    engine  "mujoco": MuJoCo 4.0.0's 2D flex (`discrete` or Euler) or MJWarp 4.0.0 on the same model: D*/D.
            "genesis": Genesis 1.5.0's FEM.Cloth through libuipc 0.0.30: kappa*/(D/2).
    task    "strip": the pilot's strip, its first bending mode: the counterterm S (MuJoCo) or 1/S_D (Genesis) of the
                     strip's own linear modes, on the strips whose cells are square (5 to 40 cells on its 10 cm, 20 to
                     2.5 mm), the ones the strip runs used; between them a monotone cubic.  The spatial part only:
                     the runs' fitted D* is this times T(h), within 7e-4 of 1 in Genesis (no damping parameter) up
                     to 20 ms, in MuJoCo with the pilot's damping (zeta = 0.05) 9.8e-4 at 10 ms and 1.9e-3 at 20 ms
                     (theory/strip_theory.T).  Strips whose cells are not square give other values (up to 6.7 % at
                     12.5 mm: results/genesis_ipc/strip_cells.json).
            "hang":  the hanging sheet of runs/swing.py (40 cm along, dx = 40 cm / cells): the value its runs used,
                     the strip's on swing.strip_cells cells (results/swing/*.json), on those meshes only.
            "lift":  the 30 cm rag lifted 10 cm by one edge, at rest: kappa* (D*) fitted on each mesh's runs, at
                     which the area under the lifted rag is the heavy elastica's (plots/plot_genesis.lift_fits,
                     plots/plot_mjw.lift_fits); between the meshes a monotone cubic.
            "drape": the rag on the 21 cm disc, at rest: the strip's counterterm as the drape's runs took it
                     (runs/run_genesis.py RENORMALIZED, RENORMALIZED_BETA; runs/mj_drape.renormalized), between the
                     meshes by the same rule; Genesis from 2.5 mm (the strip's finest mesh, same rule; the real
                     cloths' finer drape, README 5), MuJoCo from 6 mm.  It does not remove the drape's own mesh error
                     (README.zh.md, 2.1 to 2.5).
    mesh    "alternating" (every task), "grid" or "unstructured" (Genesis's strip, one kappa).
    masses  MuJoCo's vertex masses, "lumped" (a third of each triangle's mass to its vertices, mujoco_cloth's) or
            "equal" (flexcomp's): the strip both, the hanging sheet and the drape lumped, the lift equal (the
            default is the one calibrated, lumped where both were).
    stretch MuJoCo's: "membrane" (`discrete`, elastic2d="both"), "euler" (the same under Euler), "edge" (edge
            equalities).  dof="trilinear" raises: its D* depends on the gap between its two layers (README 2.4).
    edges   Genesis's: "beta" (the default, genesis_cloth's: on the alternating mesh kappa on the axis edges and
            kappa/2 on the diagonals; the value is the axis edges') or "uniform" (Genesis's one kappa)."""
    engine, task, mesh, masses, stretch, edges = _validate(engine, task, mesh, masses, stretch, edges)
    dx_mm = 1e3 * float(dx)
    what = f"{engine} {task} ({mesh}, " + (f"{masses} masses, {stretch})" if engine == "mujoco" else f"edges {edges})")
    nodes = _nodes(engine, task, mesh, masses, stretch, edges)
    between = _between(engine, task, mesh, masses, stretch, edges, nodes)
    return _at(dx_mm, nodes, between, what)


def _validate(engine, task, mesh, masses, stretch, edges):
    """The calibrated combinations only, each name checked before any table is chosen."""
    if engine not in ENGINES:
        raise OutOfRange(f"engine {engine!r}: one of {ENGINES}")
    if task not in TASKS:
        raise OutOfRange(f"task {task!r}: one of {TASKS}")
    if mesh not in MESHES:
        raise OutOfRange(f"mesh {mesh!r}: one of {MESHES} (Genesis's kappa by edge is edges=, not a mesh)")
    if engine == "mujoco":
        if edges is not None:
            raise OutOfRange("edges is Genesis's: MuJoCo's flex has one rigidity")
        stretch = "membrane" if stretch is None else stretch
        if stretch == "trilinear":
            raise OutOfRange("dof='trilinear' is not in the recipe: its D* depends on the gap between its layers, and "
                             "MJWarp does not run it right (README.zh.md, 2.4)")
        if stretch not in STRETCHES:
            raise OutOfRange(f"stretch {stretch!r}: one of {STRETCHES}")
        if mesh != "alternating":
            raise OutOfRange(f"MuJoCo was calibrated on the alternating mesh only, not {mesh!r}")
        calibrated = {"strip": ("lumped", "equal"), "hang": ("lumped",), "lift": ("equal",), "drape": ("lumped",)}[task]
        masses = calibrated[0] if masses is None else masses
        if masses not in calibrated:
            raise OutOfRange(f"MuJoCo's {task} was calibrated with {' or '.join(calibrated)} vertex masses, not {masses!r}")
        return engine, task, mesh, masses, stretch, None
    if masses is not None or stretch is not None:
        raise OutOfRange("masses and stretch are MuJoCo's: libuipc lumps the masses by area and has one membrane")
    edges = "beta" if edges is None else edges
    if edges not in ("beta", "uniform"):
        raise OutOfRange(f"edges {edges!r}: 'beta' or 'uniform'")
    if mesh != "alternating" and not (task == "strip" and edges == "uniform"):
        raise OutOfRange(f"Genesis's {task}" + (" with kappa by edge" if edges == "beta" else "")
                         + f" was calibrated on the alternating mesh only, not {mesh!r}")
    return engine, task, mesh, None, None, edges


def _at(dx_mm, nodes, between, what):
    """nodes {dx_mm: value}: a node's value, exactly, at a node (to 1e-9 in dx); between the nodes `between(dx_mm)`,
    if the task has one; anything else raises."""
    xs = np.array(sorted(nodes))
    near = xs[np.abs(xs / dx_mm - 1) < 1e-9]
    if len(near):
        return float(nodes[near[0]])
    span = f"{what}: dx = {dx_mm:g} mm"
    if between is None:
        raise OutOfRange(f"{span} is not one of the meshes run ({', '.join(f'{x:.4g}' for x in xs)} mm)")
    if not xs[0] < dx_mm < xs[-1]:
        raise OutOfRange(f"{span} is outside the calibrated {xs[0]:.4g} to {xs[-1]:.4g} mm")
    return float(between(dx_mm))


def _pchip(nodes):
    from scipy.interpolate import PchipInterpolator
    xs = np.array(sorted(nodes))
    return PchipInterpolator(xs, [nodes[x] for x in xs])


@functools.lru_cache(None)
def _nodes_cached(engine, task, mesh, masses, stretch, edges):
    if task == "strip":
        if engine == "genesis":
            from engines import strip
            from runs import genesis_ipc_strip as GS
            w0 = strip.omega_continuum(0)
            return {1e3 * strip.L / n: float((w0 / GS.predicted(mesh, n, 1e-3, edges=edges)["omega_s"]) ** 2)
                    for n in SQUARE}
        from theory import strip_theory
        return {100.0 / n: float(strip_theory.S("alternating", n, 1, masses == "lumped")[0]) for n in SQUARE}
    if task == "hang":
        method = ("gs_ipc" + ("_beta" if edges == "beta" else "")) if engine == "genesis" else f"mjw_{stretch}_lumped"
        key = "kappa_ratio" if engine == "genesis" else "D_ratio"
        out = {}
        for p in sorted((RESULTS / "swing").glob(f"{method}_*cells_*.json")):
            r = json.loads(p.read_text())
            if r.get("method") == method and key in r:
                x = 1e3 * SHEET / r["cells"]
                assert out.setdefault(x, r[key]) == r[key], f"{p.name}: another {key} on the same mesh"
        return out
    if task == "lift":
        if engine == "genesis":
            from plots import plot_genesis
            fits = plot_genesis.lift_fits(edges)
        else:
            from plots import plot_mjw
            fits = plot_mjw.lift_fits(stretch, "mj")
        return {1e3 * C.RAG_SIDE / n: k for n, (k, _) in fits.items()}
    if engine == "genesis":
        from runs import run_genesis
        table = run_genesis.RENORMALIZED if edges == "uniform" else run_genesis.RENORMALIZED_BETA
        out = {1e3 * C.RAG_SIDE / n: k for n, k in table.items()}
        # down to the strip's finest calibrated mesh, by the same rule (the quadratic is fitted to the strip's theory
        # from 1.25 to 20 mm and is within 2e-4 of it at 2.5 and 3 mm): the real cloths' mesh check, README 5
        out[GENESIS_DRAPE_FINEST] = round(genesis_drape_counterterm(GENESIS_DRAPE_FINEST, edges), 4)
        return out
    from runs import mj_drape
    return {1e3 * C.RAG_SIDE / n: mj_drape.renormalized(n) for n in mj_drape.MESHES}


def _nodes(*key):
    return dict(_nodes_cached(*key))


def _between(engine, task, mesh, masses, stretch, edges, nodes):
    if task in ("strip", "lift"):
        return _pchip(nodes)
    if task == "hang":
        return None
    if engine == "genesis":
        return lambda dx_mm: round(genesis_drape_counterterm(dx_mm, edges), 4)
    return lambda dx_mm: round(strip_S(dx_mm), 4)


GENESIS_DRAPE_FINEST = 2.5          # mm: Genesis's drape by the strip's rule down to the strip's finest mesh


@functools.lru_cache(None)
def _quadratic(edges):
    """The quadratic in dx fitted to Genesis's strip theory on square cells (results/genesis_ipc/theory_dx.json), in %:
    (c0, c1, c2), as plots/plot_genesis.quadratic fits it."""
    th = np.array(json.loads((RESULTS / "genesis_ipc" / "theory_dx.json").read_text())[
        "alternating" + ("" if edges == "uniform" else "_" + edges)])
    return tuple(np.polyfit(th[:, 0] * 1e3, 100 * (1 / th[:, 1] - 1), 2)[::-1])


def genesis_drape_counterterm(dx_mm, edges="uniform"):
    """Genesis's drape: kappa*/(D/2) at dx (mm), the quadratic in dx fitted to the strip's linear model on square cells,
    as the drape's runs were named (runs/run_genesis.py RENORMALIZED, to 4 decimals; plots/plot_drape.py checks them)."""
    c = _quadratic(edges)
    return 1 + (c[0] + c[1] * dx_mm + c[2] * dx_mm ** 2) / 100


@functools.lru_cache(None)
def _strip_table(lumped=True):
    """MuJoCo's counterterm on the pilot's strip, D*/D = strip_theory.S on the alternating mesh, with the masses lumped
    or equal, at every whole number of cells on its 10 cm from 40 to 4 (2.5 to 25 mm; most of them not square):
    (dx in mm, D*/D)."""
    from theory import strip_theory
    ns = range(40, 3, -1)
    return np.array([100.0 / n for n in ns]), np.array([strip_theory.S("alternating", n, 1, lumped)[0] for n in ns])


def strip_S(dx_mm, lumped=True):
    """The table MuJoCo's drape took its D* from (runs/mj_drape.renormalized, to 4 decimals): the pilot's counterterm at
    every whole number of cells on the strip's 10 cm (40 to 4: 2.5 to 25 mm, both ends included), interpolated
    linearly; the cells are not square on most of them, so it is not smooth in dx (bending's "strip" takes the square
    ones).  Outside that range it raises: np.interp would return the end's value.  (runs/mj_drape.py's until
    2026-12-06, whose table stopped at 34 cells, 100/34 mm; the values between are the same.)"""
    dx, S = _strip_table(lumped)
    if not dx[0] <= dx_mm <= dx[-1]:
        raise OutOfRange(f"dx = {float(dx_mm)!r} mm is outside the strip's table, 100/40 = {float(dx[0])!r} to "
                         f"{float(dx[-1])!r} mm")
    return float(np.interp(dx_mm, dx, S))


# ---- Genesis 1.5.0, FEM.Cloth through libuipc 0.0.30 --------------------------------------------------------------

D_HAT = 1e-3        # m, the contact's barrier width: Genesis's 1 cm floats a gripper's jaws 8 to 18 mm apart on a 1 mm rag
EPS_V = 1e-4        # m/s, friction's static threshold: under Genesis's 1 cm/s a pinched end at half its holding force
                    # slid out of the pads in 5 to 7 s (libuipc's law: 2.9 mm/s), at 1e-4 m/s it creeps 0.03 mm/s
                    # (README 2.6, results/grip/)
# Newton to a step of velocity_tol * h, PCG to 1e-8: Genesis's defaults (0.05 m/s, 1e-3, the semi-implicit shortcut)
# damp a small motion 300 times more than backward Euler (the strip's zeta 0.45 against 0.0015 at 1 ms)
GENESIS_TOL = dict(newton_tolerance=1e-6, newton_semi_implicit_enable=False, linear_system_tolerance=1e-8)


def genesis_init(allow_mps=False):
    """gs.init on the GPU in float64, and the coupler's hook (engines/genesis_ipc_cloth.py).  Raises if CUDA MPS runs:
    there one libuipc client's launch failure kills every client on the GPU.  MPS's daemons, nvidia-cuda-mps-control and
    -server, both have the process name nvidia-cuda-mps (the kernel keeps 15 characters), which `pgrep -x` matches
    exactly.  The check was `pgrep -f`, on whole command lines: on five fresh AWS g6e instances the first two runs of
    each, started together, found a match about 200 s in with no MPS running (2026-12-08), most likely some process
    whose arguments held the string for a moment.  It still raises only if the match is there at three looks two
    seconds apart."""
    import time

    def mps():
        return subprocess.run(["pgrep", "-x", "nvidia-cuda-mps"], capture_output=True).returncode == 0
    if not allow_mps and mps() and not any(time.sleep(2) or not mps() for _ in range(2)):
        raise RuntimeError("CUDA MPS is running: libuipc's clients die together under it (README.zh.md, section 3); "
                           "stop it, or pass allow_mps=True")
    from engines import genesis_ipc_cloth as G
    G.init()


def genesis_ipc_options(contact=True, **override):
    """The keywords of gs.options.IPCCouplerOptions: GENESIS_TOL, and with contact d_hat D_HAT, eps_v EPS_V and
    friction on.  override: any other option, or these replaced."""
    out = dict(GENESIS_TOL)
    out |= (dict(contact_enable=True, contact_d_hat=D_HAT, contact_eps_velocity=EPS_V, contact_friction_enable=True)
            if contact else dict(contact_enable=False))
    return out | override


def genesis_start(half_thickness, d_hat=D_HAT):
    """How far over a surface a cloth's mid-plane starts (and a gripper's jaw from the cloth): out of the barrier,
    1.05 d_hat beyond the half thickness.  Laid at its physical height the cloth is inside the barrier and is thrown
    off at the first step (8 cm at d_hat = 1 cm)."""
    return half_thickness + 1.05 * d_hat


def genesis_cloth(scene, pts, tris, *, D, Y, rho_a, half_thickness, kappa=None, task="strip", dx=None,
                  mesh="alternating", edges="beta", friction=1.0, self_collision=False, fixed=None, position=None,
                  velocity=None, shear=None):
    """Add a cloth to a Genesis scene (an IPC coupler, before scene.build()) and set in libuipc what Genesis's FEM.Cloth
    gets wrong.  Returns the entity.

    pts (N, 3), tris (M, 3): the rest mesh, given to Genesis as it is (an OBJ at full precision).
    D (N m), Y (N/m), rho_a (kg/m^2): bending rigidity, membrane stiffness (E t), areal density, nu = 0.
    half_thickness: the contact offset r; Genesis's `thickness` is this half (its mass is rho (2 r) A, rho = rho_a/2r).
    kappa: libuipc's bending stiffness on the axis edges (N m); None: (D/2) bending("genesis", task, dx, mesh, edges).
    edges: "beta" writes kappa / (1 + beta_e) on each edge (genesis_ipc_linear.hinge_kappa: kappa / 2 on the diagonals
           of the alternating mesh, where the twist then is no longer twice too stiff), "uniform" Genesis's one value.
    fixed (N,) bool, position (N, 3), velocity (N, 3): libuipc's own, which Genesis does not pass.
    shear: the in-plane shear stiffness G (N/m, shear stress resultant over the engineering shear strain); None is
           the isotropic membrane's Y/2 (nu = 0), the one every run of the experiment used.  A woven cloth's is far
           lower (README.zh.md, "真实布料"); libuipc's mu is G/2.  The bending's calibration does not involve it.
    self_collision: off by default, as in every run here.
    With scene.build(n_envs=...) every environment's copy of the cloth gets the same.

    Written into libuipc's geometry between the coupler's adding of the objects and the world's init: lambda = Y/2 and
    mu = Y/4 on every triangle (Genesis's E, nu and thickness give libuipc's StrainLimitingBaraffWitkinShell twice the
    stretch and 1/(2 r) times the shear; the strain-limiting term, eta = 100, stays), kappa on every edge."""
    import genesis as gs
    from engines import genesis_ipc_cloth as G
    from genesis.engine.couplers.ipc_coupler.coupler import IPCCoupler
    if not isinstance(scene.sim.coupler, IPCCoupler):
        raise ValueError("genesis_cloth needs the IPC coupler: gs.options.IPCCouplerOptions(**genesis_ipc_options())")
    pts, tris = np.asarray(pts, float), np.asarray(tris, int)
    if edges not in ("beta", "uniform"):
        raise ValueError(f"edges {edges!r}: 'beta' or 'uniform'")
    if kappa is None:
        if dx is None:
            raise ValueError("give kappa, or dx (and task) for bending()")
        kappa = D / 2 * bending("genesis", task, dx, mesh, edges=edges)
    r = float(half_thickness)
    mat = dict(E=Y / (4 * r), nu=G.NU_GS, rho=rho_a / (2 * r), thickness=r, bending_stiffness=float(kappa),
               friction_mu=friction)
    G.init()
    Path(G.SCRATCH).mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".obj", dir=G.SCRATCH, delete=False) as f:
        # full precision: trimesh's OBJ export keeps 8 digits, which moves an unstructured mesh's vertices by 1e-9 m
        f.writelines(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in pts)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in tris)
        obj = f.name
    try:
        ent = scene.add_entity(gs.morphs.Mesh(file=obj), gs.materials.FEM.Cloth(**mat))
    finally:
        Path(obj).unlink()

    def hook(coupler):
        from uipc import builtin, view
        if coupler.sim.scene is not scene:
            return
        slots = G.cloth_geometries(coupler, list(coupler.fem_solver.entities).index(ent))
        for geo, rest in slots:                      # one per environment
            x = geo.positions().view().reshape(-1, 3)
            assert x.shape == pts.shape and np.abs(x - pts).max() < 1e-12, "Genesis reordered the mesh"
            view(geo.triangles().find("lambda"))[:] = Y / 2
            view(geo.triangles().find("mu"))[:] = (Y / 2 if shear is None else shear) / 2
            view(geo.meta().find(builtin.self_collision))[:] = int(self_collision)
            if edges != "uniform":
                G.write_edge_kappa(geo, pts, tris, kappa, edges)
            if fixed is not None:
                view(geo.vertices().find(builtin.is_fixed))[:] = np.asarray(fixed, int)
            if position is not None:
                view(geo.positions())[:] = np.asarray(position, float)[:, :, None]
            if velocity is not None:
                view(geo.vertices().find(builtin.velocity))[:] = np.asarray(velocity, float)[:, :, None]
        ent.r4r_masses = mat["rho"] * slots[0][1].vertices().find(builtin.volume).view().ravel().copy()
        ent.r4r_envs = len(slots)
        G.HOOKS.remove(hook)
    G.HOOKS.append(hook)
    return ent


# ---- MuJoCo 4.0.0 and MJWarp 4.0.0, the 2D flex -------------------------------------------------------------------

def mujoco_cloth(pts, tris, *, D, Y, rho_a, stretch="membrane", h=1e-3, masses="lumped", pins=(), gravity=(0, 0, -C.G),
                 solver="CG", iterations=None, damping=0.0, edge_tau=None, scale=1.0, contact=False, **kw):
    """A cloth as a MuJoCo flex (engines/mjcloth.py, flexcomp type="direct"), with what MuJoCo's defaults get wrong set.

    pts, tris: the mesh; D (N m): the rigidity to give, D* (the cloth's D times bending(...)); Y (N/m), rho_a, nu = 0.
    stretch "membrane": `discrete` with the elastic membrane (elastic2d="both"), the README's choice; "euler": the same
            under the integrator Euler (h must be under 2 / w_max, theory/linear.py; no flex damping: with it Euler
            diverges); "edge": `discrete`, edge equalities for the stretch, their solref time constant edge_tau (s),
            to be given: edge_tau(task, dx, h) has each run's.  dof="trilinear" (lattice=) raises: its D*, masses
            and solver need runs/swing.py's own branch (README 2.4).
    masses  "lumped": every vertex a third of its triangles' mass (lump_masses).  flexcomp gives every vertex the
            same, so a boundary vertex carries twice its share: the hanging sheet's twist 7 % low at 2 cm, and no
            material parameter absorbs it.  "equal": flexcomp's.
    solver  "CG": MJWarp's default Newton fails on fine meshes (its sparse Cholesky asks for more shared memory than a
            kernel has) even without a constraint; on the membrane CG is as accurate and 1.1 to 7 times faster.
    iterations: the cap of the M + K solve under `discrete` (MuJoCo's default 100 if None); MuJoCo only warns when it
            runs out.
    damping: the flex's material damping beta (s).
    scale: multiplies rho_a, D and Y, which leaves every motion as it was (the pilot's strip.SCALE = 1e4).  Needed for
            a slight motion with no gravity and no contact (the pilot's strip, a tip of 10 um): under `discrete` the
            effective-metric solve returns zero acceleration when |qfrc_smooth|^2 < 1e-15 (mjMINVAL, engine_metric.c),
            and the strip's mode at 1 cm then reads 1.431 rad/s, not the continuum's 2.030 (results/checks/recipe.json).
    kw: the rest of mjcloth.xml (contact_xml, radius, extra_world, ...).

    After it: mujoco_data(m, qpos) (mj_setConst resets qpos), and mjwarp(m, d) for the GPU."""
    import mujoco
    from engines import mjcloth
    if stretch not in STRETCHES:
        raise ValueError(f"stretch {stretch!r}: one of {STRETCHES} (dof='trilinear' is not built here)")
    if "lattice" in kw:
        raise ValueError("a dof='trilinear' lattice is not built here: its masses (mjcloth.lump_lattice), its D* "
                         "(strip_theory.D_lattice) and its iterations are runs/swing.py's own (README 2.4)")
    if stretch == "euler" and damping > 0:
        raise ValueError("Euler with the flex's damping diverges (at half its stability limit on the strip)")
    if stretch == "edge" and edge_tau is None:
        raise ValueError("give edge_tau (s): recipe.edge_tau(task, dx, h) has the runs' time constants")
    pts, tris = np.asarray(pts, float), np.asarray(tris, int)
    t, E = C.thickness_and_E(D * scale, Y * scale)
    option = f'solver="{solver}"' + (f' iterations="{iterations}"' if iterations else "")
    if stretch == "edge":
        kw |= dict(elastic2d="bend", edge_equality=True, edge_solref=(edge_tau, 1.0), integrator="discrete")
    else:
        kw |= dict(elastic2d="both", integrator="Euler" if stretch == "euler" else "discrete")
    m = mjcloth.build(pts, tris, rho_a=rho_a * scale, E=E, nu=0.0, t=t, beta=damping, h=h, pins=list(pins),
                      gravity=gravity, contact=contact, extra_option=(option + " " + kw.pop("extra_option", "")).strip(),
                      **kw)
    if masses == "lumped":
        held = np.zeros(len(pts), bool)
        held[list(pins)] = True
        lump_masses(m, pts, tris, rho_a * scale, held)
    elif masses != "equal":
        raise ValueError(f"masses {masses!r}: 'lumped' or 'equal'")
    if stretch == "euler":
        from theory import linear
        limit = 2 / linear.w_max(m, mujoco.MjData(m))
        if h >= limit:
            raise ValueError(f"h = {h:g} s is over Euler's stability limit {limit:.3g} s on this mesh")
    return m


def edge_tau(task, dx, h):
    """The edge equalities' solref time constant (s) each run used, on cells of dx (m) at the step h (s):
    "strip"  MuJoCo's default, 20 ms (runs/mjw_strip.py sets none: the bending mode does not stretch);
    "hang"   the static law that stretches the sheet as the membrane (runs/swing.edge_tau, the sheet of 40 cm / dx
             cells), but not under 2 h: a choice of swing.py, not MuJoCo's: MuJoCo uses the time constant as given
             (at h = 2 ms an edge row's stiffness goes as 1 / tau^2 from 1 to 4 ms, results/checks/recipe.json);
    "lift"   20 ms x dx / 8 cm (theory/mujoco_rows.edge_tau; 2.50 ms at 10 mm, run at h = 2 ms);
    "drape"  0.21 ms per mm of dx, but not under 2 h (runs/mj_drape.py; 2.10 ms at 10 mm and h = 1 ms)."""
    if task == "strip":
        return 0.02
    if task == "hang":
        from runs import swing
        n = round(SHEET / dx)
        if abs(SHEET / dx / n - 1) > 1e-9:
            raise OutOfRange(f"the hanging sheet has a whole number of cells on its 40 cm: dx = {dx:g} m does not")
        return max(swing.edge_tau(n, True), 2 * h)
    if task == "lift":
        from theory.mujoco_rows import edge_tau as lift_tau
        return lift_tau(dx)
    if task == "drape":
        from runs import mj_drape
        return max(2 * h, mj_drape.TAU_EDGE * dx * 1e3)
    raise OutOfRange(f"task {task!r}: one of {TASKS}")


def lump_masses(m, pts, tris, rho_a, held):
    """Every free vertex's body a third of its triangles' mass (rho_a area / 3 from each; the held vertices' share is on
    the world), then mj_setConst: the dofs' masses and inverse weights, and the edge rows' (the mean inverse mass of an
    edge's two ends), are derived from the masses at compile.  It leaves the data at qpos0."""
    import mujoco
    from theory import genesis_ipc_linear as GL
    body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    m.body_mass[body[~held]] = GL.vertex_masses(np.asarray(pts, float), tris, rho_a)[~held]
    mujoco.mj_setConst(m, mujoco.MjData(m))


def mujoco_data(m, qpos=None, joint_damping=None):
    """MjData of m with the joint damping given (dof_damping, scalar or per dof), qpos written after mj_setConst: under
    `discrete` the metric's factor keeps the damping (it enters a constraint's inverse mass as 1/(m + h c), which
    stiffens edge equalities: read a rest shape with it off), and mj_setConst resets qpos to qpos0."""
    import mujoco
    if joint_damping is not None:
        m.dof_damping[:] = joint_damping
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    if qpos is not None:
        d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    return d


NEWTON_RAN_VERT = 861        # the largest flex MJWarp's Newton ran here: the hanging sheet at 1 cm (41 x 21 vertices)
NEWTON_FAILED_VERT = 2116    # the smallest it failed on: the 30 cm rag at 6.67 mm (46 x 46; NOTES, 2026-11-30 and 12-01)


def mjwarp(m, d, dedup_tolerance=None, nconmax=None, njmax=None, far=1.0):
    """The model on the GPU, stepped by MJWarp (float32): engines/mjwarp.Engine (steps(k), qpos(), ...).

    dedup_tolerance: MJWarp merges a flex's contacts with one geom within this distance (mujoco_warp
    _FLEX_CONTACT_DEDUP_TOLERANCE, 1 mm by default; MuJoCo keeps every row).  The soft contact's stiffness grows with
    the rows, so merged contacts are softer: on the drape's disc of boxes at 1 cm (2026-12-01) the coefficient came 3 %
    lower than MuJoCo's, and at 0 that comparison agreed with MuJoCo to every digit at 2.5 cm and to about 1 % at 1 cm
    (NOTES).  In the pinch (README 2.6) merging made the same contact settings creep 6 to 8 times faster and let pads
    with a 10 ms time constant through the cloth; at 0 the pinch read as MuJoCo at h <= 2 ms (26 of 27 holding forces
    to the bit, the creep within 2 %), not at 5 ms (contact("mujoco", ..., backend="mjwarp") gives 0 and warns above
    2 ms).  On a plane (one contact a vertex, the lift) it changed nothing at h <= 2 ms; on the drape's prism the
    speed by 1 to 3 %, and the coefficient, the same four placements paired, by -1.4 to +25 %, no point beyond the
    95 % bound (results/contact_speed/summary.json, "claims").  In mujoco_warp it is a module constant, read when a
    step is launched or recorded as a CUDA graph; the engine (engines/mjwarp.Engine) writes its own value before each of
    its steps and captures, so two engines in one process keep theirs (None: mujoco_warp's default, 1 mm, as kept when
    the module was first reached; never another engine's).
    Warns where MJWarp is known to be off: Newton on a flex larger than any it ran here (NEWTON_RAN_VERT vertices: it
    ran the grip's strips and plates, at most 697, and the hanging sheet's edge equalities at 1 cm, 861; its sparse
    Cholesky asked for more CUDA shared memory than a kernel has from 2116, the 30 cm rag at 6.67 mm, and on the sheet
    at 6.25 mm, 2145; mujoco_cloth sets CG, contact() gives Newton for the grip's small cloths); a flex more than `far`
    (m) from the world's origin (float32's extra damping of the membrane grows with the distance: twice at 3 m; put the
    scene's origin near the cloth); and a flex with a cylinder (false contacts over the cap throw a cloth off; a convex mesh prism of 64 sides drapes as the cylinder in
    MuJoCo to 0.4 % over four placements; a union of 16 boxes, each from the axis to the rim, holds the cloth too but
    drapes it 18 % lower, results/contact_speed/check_disc.json)."""
    import mujoco
    from engines.mjwarp import Engine
    nvert = int(m.flex_vertnum[0])
    if m.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON and nvert > NEWTON_RAN_VERT:
        warnings.warn(f"MJWarp's Newton on a flex of {nvert} vertices: it ran up to {NEWTON_RAN_VERT} here and failed "
                      f"from {NEWTON_FAILED_VERT} (its sparse Cholesky asks for more CUDA shared memory than a kernel "
                      "has); CG (mujoco_cloth's) runs large flexes")
    mujoco.mj_forward(m, d)
    body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    if np.linalg.norm(d.xpos[body].mean(0)) > far:
        warnings.warn(f"the flex is {np.linalg.norm(d.xpos[body].mean(0)):.2g} m from the origin: MJWarp's float32 "
                      "adds damping to the membrane that grows with the distance")
    if m.flex_contype[0] and np.any(m.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER):
        warnings.warn("MJWarp's flex makes false contacts with a cylinder: use a convex mesh prism (64 sides drape as "
                      "the cylinder; a union of 16 boxes 18 % lower, results/contact_speed/check_disc.json)")
    return Engine("mjw", m, d, nconmax=nconmax, njmax=njmax, dedup_tolerance=dedup_tolerance)


# ---- contact for gripping and wiping (README 2.6) -------------------------------------------------------------------

GRIP_TAU = 10e-3            # s: MuJoCo's contact time constant for a grip that also wipes (2 h at larger steps)
GRIP_D = 0.999              # solimp's d, at every depth
CREEP_TIME = 0.2e-3         # s: impratio = tau / CREEP_TIME keeps (1 - d) tau / (d impratio) fixed; the creep is then
                            # fixed in h where tau = 2 h (h / tau fixed), and moves with h where tau is fixed (10 ms:
                            # 7 to 8 % over 8 s, 2.6 % over 20 s from 0.5 to 2 ms), as h / tau moves the implicit factor
GRIP_TASKS = ("grip", "pinch")
# what the grip runs covered (results/grip/): steps and cells, by engine and task.  MuJoCo's on the CPU and in MJWarp
# with the merging off alike (runs/grip.py grid); the pinch on 2.5, 5, 10 mm, the wipe on 5 and 10 mm
MJWARP_AS_CPU_H = 2e-3     # s: up to this step MJWarp with the merging off read as MuJoCo on the CPU (NOTES, 2026-12-07)
GRIP_TESTED = {"mujoco": dict(pinch_h=(0.5e-3, 1e-3, 2e-3, 5e-3), wipe_h=(1e-3, 2e-3, 5e-3),
                              pinch_dx=(2.5e-3, 5e-3, 10e-3), wipe_dx=(5e-3, 10e-3)),
               "genesis": dict(pinch_h=(1e-3, 2e-3, 5e-3, 10e-3), wipe_h=(1e-3, 2e-3, 5e-3),
                               pinch_dx=(2.5e-3, 5e-3, 10e-3), wipe_dx=(5e-3, 10e-3),
                               # (dx, h) of engines/genesis_grip.PINCH_POINTS and WIPE_POINTS: Genesis ran these only
                               pinch_points=((10e-3, 1e-3), (5e-3, 1e-3), (2.5e-3, 1e-3), (5e-3, 2e-3), (5e-3, 5e-3),
                                             (5e-3, 10e-3)),
                               wipe_points=((10e-3, 1e-3), (10e-3, 2e-3), (10e-3, 5e-3), (5e-3, 2e-3)))}


def contact(engine, task="grip", h=None, dx=None, backend="mujoco"):
    """The contact settings that gave Coulomb's holding force and drag in README 2.6, with everything the runs had
    that is not MuJoCo's default (results/grip/; applied only where asked for: every constructor keeps its default).

    engine "mujoco", backend "mujoco" (the CPU, float64) or "mjwarp" (MJWarp 4.0.0, float32, its contact merging off):
      task "grip": a pinch that also wipes (the runs' setting t10_ell): solref (max(GRIP_TAU, 2 h), 1), solimp's
               d0 = dmax = GRIP_D, impratio tau / CREEP_TIME (50 at 10 ms), the elliptic cone.
           "pinch": a pinch only (d0.999_ir_ell): solref (2 h, 1), the same d, impratio 10 h / 1 ms (tau / CREEP_TIME),
               elliptic; a 10 cm/s wipe chatters with it (the plate's normal force 16 to 69 % of its weight RMS).
      And what the runs had besides: solver "Newton" (with CG the 5 mm, 1 ms, 10 cm/s wipe pulled 0.72 of Coulomb's
      drag, its normal force 21 % RMS; with Newton 1.000 and 0.7 %: the review of 2026-12-07; MJWarp's Newton was run
      on these small cloths only, the strip and the wiped square, at most 697 vertices: on the 30 cm rag at 6.67 mm
      it fails, see mjwarp), the contact radius
      0.5 mm (the rag's half thickness: mjcloth's default is 1 mm), condim 3, no self-collision, and for MJWarp
      dedup_tolerance 0 (merging, 1 mm by default, makes the same settings creep 6 to 8 times faster and lets the
      10 ms pads through the cloth; with it off MJWarp read as MuJoCo up to 2 ms, and warns above: at 5 ms it kept
      fewer of the pads' contacts).  mujoco_contact_xml and mujoco_grip_kw put them into mujoco_cloth's arguments.
      h (s) is needed; outside the steps run (GRIP_TESTED, 0.5 to 5 ms) it raises OutOfRange (at 10 ms on 5 mm the
      holding force came 1.050 of Coulomb's and the 10 cm/s wipe's normal force 3.5 % of N RMS about its mean, against
      at most 1.03 and 1.3 % inside: NOTES, 2026-12-07); at a step the task's pinch or wipe did not run it warns (the
      wipe ran 1, 2, 5 ms, the pinch 0.5 ms too).  dx (m), if given, the same against the meshes run (the pinch 2.5 to
      10 mm; a grip that wipes 5 and 10 mm: on 10 mm the 10 cm/s wipe's normal force still jumps 3 to 8 % RMS).
    engine "genesis": contact_d_hat D_HAT and contact_eps_velocity EPS_V (genesis_ipc_options sets them already), either
      task; the runs (GRIP_TESTED): the pinch at six (dx, h) from 2.5 to 10 mm and 1 to 10 ms, the wipe at four, 5 and
      10 mm at 1, 2, 5 ms; a (dx, h) not run for the task's scenes warns, a step outside 1 to 10 ms or a mesh outside
      the task's raises; a smaller eps_v and a finer wipe are not run (extrapolated).  A pair's friction is the geometric mean of the two materials'
      (genesis_friction)."""
    if task not in GRIP_TASKS:
        raise OutOfRange(f"task {task!r}: one of {GRIP_TASKS} (the contact of the lift and the drape is section 2's)")
    if engine not in ENGINES:
        raise OutOfRange(f"engine {engine!r}: one of {ENGINES}")
    tested = GRIP_TESTED[engine]
    scenes = ("pinch", "wipe") if task == "grip" else ("pinch",)
    if h is not None or engine == "mujoco":
        if h is None:
            raise ValueError("give the step h (s): MuJoCo's time constant and impratio follow it")
        steps = tested["pinch_h"]                    # the widest: the pinch ran every step the wipe did, and more
        if not steps[0] - 1e-12 <= h <= steps[-1] + 1e-12:
            raise OutOfRange(f"h = {h:g} s: the grip runs took {[x * 1e3 for x in steps]} ms")
        for scene in scenes:
            run = tested[f"{scene}_h"]
            if not any(abs(h - x) < 1e-12 for x in run):
                warnings.warn(f"h = {h:g} s: the {scene} was not run at this step (it ran {[x * 1e3 for x in run]} ms)")
    if engine == "genesis" and h is not None and dx is not None:
        for scene in scenes:
            points = tested[f"{scene}_points"]
            if not any(abs(dx - a) < 1e-12 and abs(h - b) < 1e-12 for a, b in points):
                warnings.warn(f"(dx, h) = ({dx * 1e3:g} mm, {h * 1e3:g} ms): Genesis's {scene} was not run there (only at "
                              f"{[(a * 1e3, b * 1e3) for a, b in points]} mm, ms); its settings are the same at every "
                              "dx and h, untested there")
    if dx is not None:
        meshes_run = tested["pinch_dx"] if task == "pinch" else tested["wipe_dx"]
        if not meshes_run[0] - 1e-12 <= dx <= meshes_run[-1] + 1e-12:
            raise OutOfRange(f"dx = {dx:g} m: the {task} runs took {[x * 1e3 for x in meshes_run]} mm")
        if not any(abs(dx - x) < 1e-12 for x in meshes_run):
            warnings.warn(f"dx = {dx:g} m lies between the {task} runs' meshes {[x * 1e3 for x in meshes_run]} mm")
    if engine == "genesis":
        return dict(contact_d_hat=D_HAT, contact_eps_velocity=EPS_V)
    if backend not in ("mujoco", "mjwarp"):
        raise OutOfRange(f"backend {backend!r}: 'mujoco' (the CPU) or 'mjwarp'")
    if task == "grip":
        tau = max(GRIP_TAU, 2 * h)
        impratio = 50.0 * tau / GRIP_TAU
    else:
        tau, impratio = 2 * h, 10 * h / 1e-3
    out = dict(solref=(tau, 1.0), solimp=(GRIP_D, GRIP_D, 0.001, 0.5, 2), impratio=impratio, cone="elliptic",
               solver="Newton", radius=C.RAG_RADIUS, condim=3, selfcollide="none")
    if backend == "mjwarp":
        out["dedup_tolerance"] = 0.0
        if h > MJWARP_AS_CPU_H + 1e-12:
            warnings.warn(f"h = {h:g} s: at 5 ms MJWarp (merging off) kept fewer of the pads' contacts than MuJoCo (96 of 120 "
                          "on 10 mm), its pad 0.23 to 0.33 mm into the contact against 0.19 and its creep 5 to 53 % faster; "
                          f"up to {MJWARP_AS_CPU_H * 1e3:g} ms it read as MuJoCo")
    return out


def mujoco_contact_xml(c):
    """(the attributes for the flex's <contact> and for every geom it touches, the attributes for <option>) of
    contact("mujoco", ...): 'solref="..." solimp="..."' and 'impratio="..." cone="..."'."""
    sol = (f'solref="{c["solref"][0]:.10g} {c["solref"][1]:.10g}" '
           f'solimp="{" ".join(f"{v:.10g}" for v in c["solimp"])}"')
    return sol, f'impratio="{c["impratio"]:.10g}" cone="{c["cone"]}"'


def mujoco_grip_kw(c, friction):
    """mujoco_cloth's keywords for contact("mujoco", ...) with the cloth's friction coefficient on its own contacts:
    solver, radius, contact, contact_xml (condim, friction, solref, solimp, no self-collision), extra_option (impratio,
    cone).  The geoms it touches want mujoco_contact_xml(c)[0] too (their friction is MuJoCo's larger of the two, or
    the geom's with a higher `priority`)."""
    sol, opt = mujoco_contact_xml(c)
    return dict(solver=c["solver"], radius=c["radius"], contact=True, extra_option=opt,
                contact_xml=(f'<contact condim="{c["condim"]}" friction="{friction:.10g} 0 0" {sol} '
                             f'selfcollide="{c["selfcollide"]}"/>'))


def genesis_friction(mu):
    """(the cloth's friction_mu, a rigid body's coup_friction) for a pair friction mu: Genesis takes the geometric mean."""
    return 1.0, mu * mu


# ---- the table and the checks ---------------------------------------------------------------------------------------

TABLE_DX = (20e-3, 15e-3, 12.5e-3, 10e-3, 5e-3, 2.5e-3, 1.25e-3)
TABLE_ROWS = (("mujoco", "strip", dict(masses="lumped"), "布条", "质量按面积分配 (`mujoco_cloth` 的)"),
              ("mujoco", "strip", dict(masses="equal"), "布条", "相等的质量 (flexcomp 的)"),
              ("mujoco", "hang", dict(stretch="membrane"), "挂着的布", "质量按面积分配, 弹性膜或 Euler"),
              ("mujoco", "hang", dict(stretch="edge"), "挂着的布", "质量按面积分配, edge equality"),
              ("mujoco", "lift", dict(stretch="membrane"), "拿起", "相等的质量, 弹性膜"),
              ("mujoco", "lift", dict(stretch="euler"), "拿起", "相等的质量, Euler"),
              ("mujoco", "lift", dict(stretch="edge"), "拿起", "相等的质量, edge equality"),
              ("mujoco", "drape", dict(), "悬垂", "质量按面积分配, 6 到 15 mm"),
              ("genesis", "strip", dict(edges="beta"), "布条", "按边 (`genesis_cloth` 的)"),
              ("genesis", "strip", dict(edges="uniform"), "布条", "每条边一样 (Genesis 自己的接口)"),
              ("genesis", "hang", dict(edges="beta"), "挂着的布", "按边"),
              ("genesis", "hang", dict(edges="uniform"), "挂着的布", "每条边一样"),
              ("genesis", "lift", dict(edges="beta"), "拿起", "按边"),
              ("genesis", "lift", dict(edges="uniform"), "拿起", "每条边一样"),
              ("genesis", "drape", dict(edges="beta"), "悬垂", "按边, 2.5 到 15 mm"),
              ("genesis", "drape", dict(edges="uniform"), "悬垂", "每条边一样, 2.5 到 15 mm"))


def table():
    """README.zh.md's table, markdown on stdout: each engine, task and dx, bending's value to 3 decimals, or "-" (not
    calibrated there).  The values first, with what the fits print sent to stderr, then the table."""
    import contextlib
    rows, last = [], None
    with contextlib.redirect_stdout(sys.stderr):
        for engine, task, kw, name, setting in TABLE_ROWS:
            cells = []
            for d in TABLE_DX:
                try:
                    cells.append(f"{bending(engine, task, d, **kw):.3f}")
                except OutOfRange:
                    cells.append("-")
            label = "" if engine == last else ("MuJoCo, MJWarp: $D^\\star/D$" if engine == "mujoco" else
                                               "Genesis: $\\kappa^\\star/(D/2)$")
            last = engine
            rows.append(f"| {label} | {name} | {setting} | " + " | ".join(cells) + " |")
    print("| 引擎 | 任务 | 设置 | " + " | ".join(f"{1e3 * d:g} mm" for d in TABLE_DX) + " |")
    print("|" + "---|" * (3 + len(TABLE_DX)))
    print("\n".join(rows))


def check():
    """Every run's value against bending's, and the constructors' checks, into results/checks/recipe.json:
      hang   each run of runs/swing.py: the value it used, and bending's (the same, from its record), and the linear
             model of today (the strip on swing.strip_cells cells), whose Hessian is exact since 2026-12-06;
      drape  each renormalized run: its stiffness (in its name) against bending's;
      lift   each mesh's fitted kappa* (D*) against bending's;
      strip  each strip run: its fitted D* over T(h) against bending's spatial value (MuJoCo: the runs that pass
             the fit's misfit, plots/plot_mjw.MISFIT_MAX);
      scale  mujoco_cloth's strip at 1 cm and 1 ms, no gravity, a tip of 10 um: its first mode with scale 1 and 1e4;
      edge_rows  MuJoCo's edge rows' stiffness at h = 2 ms for several time constants (edge_tau's "hang");
      grip   contact() against the contact settings the grip runs recorded (MuJoCo t10_ell and d0.999_ir_ell on the CPU
             and in MJWarp unmerged, Genesis "readme");
      grip_example  README 4's example (contact, mujoco_grip_kw, mujoco_cloth) run through the grip runs' own pinch
             and wipe, against their records: the same to 1e-12, and whether to the bit (the creep's record is from the
             code of 2026-12-06, which summed its reads' times step by step: its fitted speed differs in the 14th
             digit)."""
    import mujoco
    from engines import strip
    from runs import swing
    from runs import genesis_ipc_strip as GS
    from theory import strip_theory
    out = {}
    w0 = strip.omega_continuum(0)

    # hang
    rows, model = [], {}
    for p in sorted((RESULTS / "swing").glob("*.json")):
        r = json.loads(p.read_text())
        method = r.get("method")
        if method in ("gs_ipc", "gs_ipc_beta") and "kappa_ratio" in r:
            edges = "beta" if method.endswith("beta") else "uniform"
            v, rec = bending("genesis", "hang", SHEET / r["cells"], edges=edges), r["kappa_ratio"]
            key = (method, r["cells"])
            if key not in model:
                model[key] = float((w0 / GS.predicted("alternating", swing.strip_cells(r["cells"]), 1e-3,
                                                       edges=edges)["omega_s"]) ** 2)
        elif method in ("mjw_membrane_lumped", "mjw_euler_lumped", "mjw_edge_lumped") and "D_ratio" in r:
            v, rec = bending("mujoco", "hang", SHEET / r["cells"], stretch=method.split("_")[1]), r["D_ratio"]
            key = (method, r["cells"])
            if key not in model:
                model[key] = float(strip_theory.S("alternating", swing.strip_cells(r["cells"]), 1, True)[0])
        else:
            continue
        rows.append(dict(file=p.name, recorded=rec, bending=v, same=v == rec, model_today=model[key],
                         model_today_over_recorded=model[key] / rec - 1))
    out["hang"] = dict(runs=len(rows), all_same=all(r["same"] for r in rows),
                       model_today_largest=max(abs(r["model_today_over_recorded"]) for r in rows),
                       model_today_largest_genesis=max(abs(r["model_today_over_recorded"]) for r in rows
                                                       if r["file"].startswith("gs_")),
                       model_today_largest_mujoco=max(abs(r["model_today_over_recorded"]) for r in rows
                                                      if r["file"].startswith("mjw_")), rows=rows)
    print("hang:", {k: v for k, v in out["hang"].items() if k != "rows"}, flush=True)

    # drape
    rows = []
    for p in sorted((RESULTS / "static_gs").glob("drape_*.json")):
        r = json.loads(p.read_text())
        if r["k"] != 1.0:
            v = bending("genesis", "drape", r["dx"], edges=r.get("edges", "uniform"))
            rows.append(dict(file=p.name, recorded=r["k"], bending=v, same=v == r["k"]))
    for p in sorted((RESULTS / "drape_mj").glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("masses", "lumped") == "lumped" and r.get("k") not in (None, 1.0):
            v = bending("mujoco", "drape", r["dx"], stretch=r["stretch"])
            rows.append(dict(file=p.name, recorded=r["k"], bending=v, same=v == r["k"]))
    out["drape"] = dict(runs=len(rows), all_same=all(r["same"] for r in rows), rows=rows)
    print("drape:", out["drape"]["runs"], "runs, all the same:", out["drape"]["all_same"], flush=True)

    # lift
    from plots import plot_genesis, plot_mjw
    rows = []
    for edges in ("beta", "uniform"):
        for n, (k, _) in plot_genesis.lift_fits(edges).items():
            v = bending("genesis", "lift", C.RAG_SIDE / n, edges=edges)
            rows.append(dict(engine="genesis", edges=edges, n=n, fitted=k, bending=v, same=v == k))
    for stretch in STRETCHES:
        for n, (k, _) in plot_mjw.lift_fits(stretch, "mj").items():
            v = bending("mujoco", "lift", C.RAG_SIDE / n, stretch=stretch)
            rows.append(dict(engine="mujoco", stretch=stretch, n=n, fitted=k, bending=v, same=v == k))
    out["lift"] = dict(meshes=len(rows), all_same=all(r["same"] for r in rows), rows=rows)
    print("lift:", out["lift"]["meshes"], "meshes, all the same:", out["lift"]["all_same"], flush=True)

    # strip
    res = {}
    for name, mesh, edges in (("strip_alternating", "alternating", "uniform"), ("strip_alternating_beta", "alternating",
                              "beta"), ("strip_grid", "grid", "uniform"), ("strip_unstructured", "unstructured", "uniform")):
        pts = [v for v in json.loads((RESULTS / "genesis_ipc" / f"{name}.json").read_text()).values()
               if not v.get("skipped")]
        d = [r["D_star"] / r["T"] / bending("genesis", "strip", r["dx"], mesh, edges=edges) - 1 for r in pts]
        res[f"genesis {name}"] = dict(points=len(d), largest=max(map(abs, d)),
                                      by_dx={f"{r['dx']:g}": max(abs(x) for x, s in zip(d, pts) if s["dx"] == r["dx"])
                                             for r in pts})
    from plots.plot_mjw import MISFIT_MAX
    for arm in ("discrete", "edge", "euler"):
        d, left = [], []
        for p in sorted((RESULTS / "flow_mjw").glob(f"strip_alternating_{arm}_n*.json")):
            r = json.loads(p.read_text())
            T = strip_theory.T_euler(r["h"]) if arm == "euler" else strip_theory.T(r["h"])[0]
            x = r["D_ratio"] / T / bending("mujoco", "strip", r["dx"], masses="equal") - 1
            (d if r["misfit"] < MISFIT_MAX else left).append((p.name, x))
        res[f"mujoco {arm}"] = dict(points=len(d), largest=max(abs(x) for _, x in d),
                                    left_out_by_misfit={k: x for k, x in left})
    out["strip"] = res
    print("strip:", {k: (v["points"], f"{v['largest']:.2e}") for k, v in res.items()}, flush=True)

    # scale: the pilot's strip at 1 cm, 1 ms, no gravity, lumped, started in the cantilever's shape, 10 um at the tip
    n, h, amp = 10, 1e-3, 1e-5
    pts, tris, dx = strip.mesh("alternating", n)
    pins = np.where(pts[:, 0] <= 1e-12)[0]
    D = C.D0 * bending("mujoco", "strip", dx)
    rec = {}
    for scale in (1.0, strip.SCALE):
        m = mujoco_cloth(pts, tris, D=D, Y=C.Y0, rho_a=C.RHO_A, h=h, pins=pins, gravity=(0, 0, 0), scale=scale)
        d = mujoco_data(m)
        from engines import mjcloth
        q, dof = mjcloth.vertex_dofs(m, len(pts))
        free = q[:, 2] >= 0
        shape = strip.phi(pts[:, 0], 0) / strip.phi(np.array([strip.L]), 0)[0]
        d.qvel[dof[free, 2]] = amp * w0 * shape[free]
        mass = m.body_mass[m.dof_bodyid[dof[free, 2]]]
        wts = mass * shape[free] / np.sum(mass * shape[free] ** 2)
        steps = int(round(strip.N_PERIODS * 2 * np.pi / w0 / h))
        t, y = [], []
        for k in range(1, steps + 1):
            mujoco.mj_step(m, d)
            if k % 5 == 0:
                t.append(k * h)
                y.append(float(wts @ d.qpos[q[free, 2]]))
        w, _ = C.measure(np.array(t), np.array(y), w0, 0.01)
        rec[f"scale {scale:g}"] = dict(omega=w, omega_over_continuum=w / w0)
    rec["continuum"] = w0
    out["scale"] = rec
    print("scale:", rec, flush=True)

    # edge rows: the lift's 10 mm rag at h = 2 ms, discrete, edge equalities at several time constants
    from theory import meshes
    pts, tris = meshes.make("alternating", C.RAG_SIDE, C.RAG_SIDE, 30, 30)
    rec = {}
    for tau in (1.0e-3, 2.0e-3, 2.5e-3, 4.0e-3):
        m = mujoco_cloth(pts, tris, D=2.5 * C.D0, Y=C.Y0, rho_a=C.RAG_RHO_A, stretch="edge", h=2e-3, pins=[0],
                         masses="equal", edge_tau=tau)
        d = mujoco.MjData(m)
        d.qpos[:] = 1e-5 * np.sin(np.arange(m.nq))
        mujoco.mj_forward(m, d)
        rec[f"tau {tau * 1e3:g} ms"] = float(np.median(d.efc_KBIP[d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY, 0]))
    out["edge_rows"] = dict(h_s=2e-3, median_row_stiffness=rec)
    print("edge rows:", rec, flush=True)
    # grip: contact() against the settings the grip runs recorded (README 2.6)
    rows = []
    which = {("mj", "t10_ell"): "grip", ("mjw0", "t10_ell"): "grip", ("mj", "d0.999_ir_ell"): "pinch",
             ("mjw0", "d0.999_ir_ell"): "pinch", ("gs", "readme"): "grip"}
    for p in sorted((RESULTS / "grip").glob("*.json")):
        r = json.loads(p.read_text())
        task = which.get((r.get("engine"), r.get("setting")))
        if task is None:
            continue
        if r["engine"] == "gs":
            c = contact("genesis", task)
            given, same = [c["contact_d_hat"], c["contact_eps_velocity"]], True
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c = contact("mujoco", task, r["h"], backend="mjwarp" if r["engine"] == "mjw0" else "mujoco")
            given = [list(c["solref"]), list(c["solimp"]), c["impratio"], c["cone"]]
            same = c.get("dedup_tolerance", 0.0) == 0.0 and c["solver"] == "Newton" and c["radius"] == C.RAG_RADIUS
        rows.append(dict(file=p.name, same=given == r["contact"] and same))
    out["grip"] = dict(runs=len(rows), all_same=all(r["same"] for r in rows), rows=rows)
    print("grip:", out["grip"]["runs"], "runs, all the same:", out["grip"]["all_same"], flush=True)

    # grip_example: README section 4's example, a model built from contact() by mujoco_cloth, run through the grip
    # runs' own loops, against their records: the 5 mm pinch's ramp and creep at 1 ms, its wipe at 1 and 10 cm/s
    from runs import grip as RG
    rows = []
    c = contact("mujoco", "grip", h=1e-3, dx=5e-3)
    sol, _ = mujoco_contact_xml(c)
    for scene, x in (("pinch", "ramp"), ("pinch", "creep"), ("wipe", 0.01), ("wipe", 0.1)):
        pts, tris, xml, mu, gravity = RG.world(scene, 5e-3, sol)
        m = mujoco_cloth(pts, tris, D=C.D0, Y=C.Y0, rho_a=C.RAG_RHO_A, h=1e-3, gravity=gravity, extra_world=xml,
                         **mujoco_grip_kw(c, mu))
        body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
        model = (m, pts, tris, body)
        if scene == "pinch":
            r = RG.pinch("mj", "t10_ell", 5e-3, 1e-3, x, model=model)
            rec = json.loads((RESULTS / "grip" / f"pinch_mj_t10_ell_dx5_h1_{x}.json").read_text())
            keys = ("reading", "squeeze_depth")
        else:
            r = RG.wipe("mj", "t10_ell", 5e-3, 1e-3, x, model=model)
            rec = json.loads((RESULTS / "grip" / f"wipe_mj_t10_ell_dx5_h1_v{x * 100:g}.json").read_text())
            keys = ("drag_over_coulomb", "drag_rms_over_coulomb", "slip_over_travel", "normal_rms_over_N")
        rel = max(abs(r[k] - rec[k]) / max(abs(rec[k]), 1e-300) for k in keys)
        rows.append(dict(scene=scene, test=x, example={k: r[k] for k in keys}, recorded={k: rec[k] for k in keys},
                         bitwise=all(r[k] == rec[k] for k in keys), max_relative_difference=rel, same=rel <= 1e-12))
        print("grip example:", rows[-1], flush=True)
    out["grip_example"] = dict(all_same=all(r["same"] for r in rows), rows=rows)
    path = RESULTS / "checks" / "recipe.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    {"table": table, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "table"]()

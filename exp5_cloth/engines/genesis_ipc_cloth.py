"""Genesis 1.5.0's FEM cloth (gs.materials.FEM.Cloth) through its IPC coupler: libuipc 0.0.30 on the GPU.

What Genesis gives libuipc (ipc_coupler/coupler.py:447-464): the mesh as it is (vertices and
triangles in the file's order), StrainLimitingBaraffWitkinShell with one (E, nu) pair for stretch
and shear, mass_density rho and thickness r, and, if bending_stiffness is set, DiscreteShellBending
with that raw kappa.  libuipc then has, per triangle of rest area A0 (strain_limiting_baraff_witkin
.cpp:58-60, strain_limiting_baraff_witkin_shell_2d.h:111-143, docs/.../strain_limiting_baraff_witkin
_shell.md):

  stretch   K_s [(|F a| - 1)^2 + (|F b| - 1)^2 + eta max(.,0)^3],  K_s = E (2 r) / (1 - nu^2)
  shear     K_g (a.F^T F b)^2,                                    K_g = E / (2 (1 + nu))
  bending   kappa (theta - theta_bar)^2 3 L0^2 / (A1 + A2) per interior edge
  mass      rho (2 r) A / 3 to each vertex of each triangle

with eta = strain_rate = 100 (Genesis does not set it) and no cross term between the normal
strains, so nu only rescales.  A physical membrane of stiffness Y = E t (energy Y eps^2 / 2 per
area in uniaxial stretch, nu = 0) needs K_s = Y / 2, i.e. E = Y (1 - nu^2) / (4 r): libuipc's own
formula, E (2 r) / (1 - nu^2), is the stiffness of the energy without the 1/2, twice the physical
one.  The shear has no thickness: physical shear (nu = 0) is K_g = Y / 4, which needs r = 1/2 m.
So `material(..., membrane="thin")` takes the physical half thickness t / 2 and leaves the shear
1 / (2 r) times too stiff; membrane="exact" takes r = 0.5 m, where stretch and shear are both
physical (contact is off, so r does nothing else).  Genesis requires nu > 0 (PositiveFloat).

Genesis passes no fixed vertex and no initial velocity to libuipc, so both, and if wanted an
initial position other than the rest one, are written into the libuipc geometry between the
coupler's adding of the objects and the world's init (as experiment 4's genesis_ipc._HOOK).
"""

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages


SCRATCH = os.environ.get("R4R_SCRATCH", "/tmp/r4r_cloth_ipc")
NU_GS = 1e-6      # Genesis refuses nu = 0; in libuipc's shell nu only rescales K_s and K_g

# libuipc applies every Newton step it computes, and stops once the step is below velocity_tol * h
# (max_translation_checker.cu:79-90, advance_ipc.cu:671-697).  For these small, linear motions the
# first step is backward Euler's answer to the accuracy of the PCG solve, so the linear tolerance
# is what matters: libuipc's default 1e-3 (relative) loses 3 % of the strip's amplitude in 100
# steps.  velocity_tol: the default 0.05 m/s ends Newton after that first step; experiment 4's
# 1e-9 m/s is below the round-off of these scenes, where Newton runs to its 1024 iterations and
# the line search to its limit every step (frame_stats), a thousand times slower and wrong; 1e-8
# stalls the same way at dx = 5 mm.  1e-6 m/s is 5 % of the strip's peak velocity (2e-5 m/s); at
# 1e-7 the strip's omega changes by < 1e-6.  The semi-implicit shortcut off (experiment 4).
TOL = dict(newton_tolerance=1e-6, newton_semi_implicit_enable=False, linear_system_tolerance=1e-8)

_HOOK = None
HOOKS = []          # more hooks, each run with the coupler after the objects are added (recipe.genesis_cloth's)
_CONFIG = {}
_INIT = False


def init():
    """gs.init on the GPU in float64 and the coupler's hook (_patch).  If Genesis was initialized already (a user's own
    gs.init), only check that it is float64 on a GPU, and patch."""
    global _INIT
    if not _INIT:
        import genesis as gs
        if getattr(gs, "_initialized", False):
            if gs.np_float is not np.float64 or gs.backend == gs.constants.backend.cpu:
                raise RuntimeError(f"Genesis is initialized with {gs.np_float.__name__} on {gs.backend}: libuipc's cloth "
                                   "here wants gs.init(backend=gs.gpu, precision='64')")
        else:
            gs.init(backend=gs.gpu, precision="64", logging_level="warning")
        _patch()
        _INIT = True


def _patch():
    import genesis.engine.solvers  # noqa: F401  (before the couplers, or their imports circle)
    from genesis.engine.couplers.ipc_coupler import coupler as cp
    if getattr(cp, "_r4r_patched", False):
        return
    add = cp.IPCCoupler._add_objects_to_ipc
    config = cp.build_ipc_scene_config

    def add_objects(self):
        add(self)
        if _HOOK is not None:
            _HOOK(self)
        for hook in list(HOOKS):
            hook(self)

    def scene_config(options, sim_options, dt):
        out = config(options, sim_options, dt)
        for keys, value in _CONFIG.items():
            d = out
            for k in keys[:-1]:
                d = d[k]
            d[keys[-1]] = value
        return out
    cp.IPCCoupler._add_objects_to_ipc = add_objects
    cp.build_ipc_scene_config = scene_config
    cp._r4r_patched = True


def material(D, Y, rho_a, membrane="thin", nu=NU_GS, bending=True):
    """Genesis's FEM.Cloth arguments for bending rigidity D (N m), membrane stiffness Y (N/m) and
    areal density rho_A (kg/m^2), as libuipc reads them (module docstring)."""
    from theory import common as C
    if membrane == "thin":
        r = 0.5 * C.thickness_and_E(D, Y)[0]
    elif membrane == "exact":
        r = 0.5
    else:
        raise ValueError(membrane)
    return dict(E=Y * (1 - nu**2) / (4 * r), nu=nu, rho=rho_a / (2 * r), thickness=r,
                bending_stiffness=(D / 2 if bending else None))


def edge_kappa(pts, tris, edge_topo, kappa, edges="uniform"):
    """kappa for each of libuipc's edges (edge_topo (E, 2), the geometry's edges().topo()), as libuipc reads it: one
    value an edge, gathered per hinge at the world's init (discrete_shell_bending.cu:279-297).  edges: a scheme of
    genesis_ipc_linear.hinge_kappa ("uniform", "beta"), or an array of kappa per hinge of genesis_ipc_linear.hinges.
    An edge on the boundary has no hinge and keeps kappa."""
    from theory import genesis_ipc_linear as GL
    H = GL.hinges(tris)
    per_hinge = (np.asarray(edges, float) if not isinstance(edges, str)
                 else GL.hinge_kappa(np.asarray(pts, float)[H], kappa, edges))
    assert per_hinge.shape == (len(H),)
    of_edge = {(min(a, b), max(a, b)): k for (a, b), k in zip(H[:, 1:3], per_hinge)}
    return np.array([of_edge.get((min(a, b), max(a, b)), kappa) for a, b in np.asarray(edge_topo).reshape(-1, 2)])


def write_edge_kappa(geo, pts, tris, kappa, edges="uniform"):
    """Write edge_kappa into a libuipc cloth geometry (between the coupler's adding of the objects and the world's
    init); returns the values written."""
    import uipc
    bs = uipc.view(geo.edges().find("bending_stiffness"))
    values = edge_kappa(pts, tris, geo.edges().topo().view(), kappa, edges)
    bs[:] = values.reshape(bs.shape)
    return values


def cloth_geometries(coupler, entity=None):
    """[(geometry, rest geometry)] of the cloth entities, or of the FEM solver's entity number `entity`: one per
    environment (Genesis builds a copy of every entity for each of scene.build's n_envs), in the order of the envs."""
    from uipc.backend import SceneVisitor
    from genesis.engine.couplers.ipc_coupler.utils import read_ipc_geometry_metadata
    vis = SceneVisitor(coupler._ipc_scene)
    rest = {s.id(): s for s in vis.rest_geometries()}
    out = []
    for slot in vis.geometries():
        meta = read_ipc_geometry_metadata(slot.geometry())
        if meta is not None and meta[0] == "cloth" and (entity is None or int(meta[2]) == entity):
            out.append((int(meta[1]), slot.geometry(), rest[slot.id()].geometry()))
    return [(g, r) for _, g, r in sorted(out, key=lambda x: x[0])]


def cloth_slots(coupler, entity=None):
    """(geometry, rest geometry) of the one cloth entity in a scene of one environment."""
    (pair,) = cloth_geometries(coupler, entity)
    return pair


def build(pts, tris, h, mat, fixed, velocity=None, position=None, gravity=(0.0, 0.0, 0.0), tol=None,
          integrator="bdf1", edges="uniform"):
    """A Genesis scene of one FEM.Cloth on the mesh (pts, tris), simulated by libuipc, no contact.

    fixed: mask of the vertices libuipc holds; velocity, position: (N, 3) initial state (default:
    rest, at rest); edges: the bending stiffness by edge (edge_kappa; "uniform" leaves Genesis's one value).
    Returns (scene, entity, masses), masses libuipc's own (rho * its vertex volume).
    """
    global _HOOK
    import genesis as gs
    init()
    os.makedirs(SCRATCH, exist_ok=True)
    fd, obj = tempfile.mkstemp(suffix=".obj", dir=SCRATCH)
    os.close(fd)
    # written at full precision: trimesh's OBJ export keeps 8 digits, which moves the vertices of
    # an unstructured mesh by 1e-9 m
    with open(obj, "w") as f:
        f.writelines(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in pts)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in tris)
    info = {}

    def hook(coupler):
        import uipc
        geo, rest = cloth_slots(coupler)
        x = geo.positions().view().reshape(-1, 3)
        assert x.shape == pts.shape and np.abs(x - pts).max() < 1e-12, "Genesis reordered the mesh"
        tri = geo.triangles().topo().view().reshape(-1, 3)
        assert np.array_equal(tri, tris), "Genesis changed the triangles"
        uipc.view(geo.vertices().find(uipc.builtin.is_fixed))[:] = np.asarray(fixed, int)
        if velocity is not None:
            uipc.view(geo.vertices().find(uipc.builtin.velocity))[:] = np.asarray(velocity, float)[:, :, None]
        if position is not None:
            uipc.view(geo.positions())[:] = np.asarray(position, float)[:, :, None]
            assert np.abs(rest.positions().view().reshape(-1, 3) - pts).max() < 1e-12
        if not (isinstance(edges, str) and edges == "uniform"):
            info["edge_kappa"] = write_edge_kappa(geo, pts, tris, mat["bending_stiffness"], edges)
        vol = rest.vertices().find(uipc.builtin.volume).view().ravel().copy()
        info["masses"] = mat["rho"] * vol
        info["thickness"] = geo.vertices().find(uipc.builtin.thickness).view().ravel().copy()
    _HOOK = hook
    _CONFIG[("integrator", "type")] = integrator
    try:
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=h, substeps=1, gravity=tuple(float(g) for g in gravity)),
            coupler_options=gs.options.IPCCouplerOptions(contact_enable=False, **dict(TOL if tol is None else tol)),
            show_viewer=False)
        ent = scene.add_entity(gs.morphs.Mesh(file=obj), gs.materials.FEM.Cloth(**mat))
        scene.build()
    finally:
        _HOOK = None
        _CONFIG.clear()
        os.remove(obj)
    return scene, ent, info["masses"]


def release(scene):
    """Destroy a scene and the workspace libuipc's engine made in /tmp, which Genesis leaves behind."""
    engine = scene.sim.coupler._ipc_engine
    workspace = engine.workspace() if engine is not None else None
    scene.destroy()
    if workspace:
        shutil.rmtree(workspace, ignore_errors=True)


def rollout(scene, ent, n_steps, every, weights, X0, axis=2, shape=None, min_speed=0.01, h=None,
            probe=50):
    """Step n_steps, and every `every` steps record q = weights . (x - X0)[:, axis] (and, if shape
    is given, the largest |u - q shape| over the vertices).  Stops early (returns None) if the
    `probe` steps after the first (which compiles) run slower than min_speed times real time.
    Returns (steps, q, rest, speed), speed the simulated over the wall time of the loop after the
    first step."""
    import torch
    dev = ent.get_verts_pos().device
    w = torch.as_tensor(weights, dtype=torch.float64, device=dev)
    x0 = torch.as_tensor(X0[:, axis], dtype=torch.float64, device=dev)
    sh = None if shape is None else torch.as_tensor(shape, dtype=torch.float64, device=dev)
    steps, qs, rest = [], [], []
    t0 = None
    for k in range(1, n_steps + 1):
        scene.step()
        if k % every == 0:
            u = ent.get_verts_pos().reshape(-1, 3)[:, axis] - x0
            q = (w * u).sum()
            steps.append(k)
            qs.append(float(q))
            rest.append(float((u - q * sh).abs().max()) if sh is not None else np.nan)
            if not np.isfinite(qs[-1]):
                break
        if k == 1:
            t0 = time.time()
        elif k == 1 + probe and h is not None and probe * h / (time.time() - t0) < min_speed:
            return None, None, None, probe * h / (time.time() - t0)
    speed = (n_steps - 1) * h / (time.time() - t0) if (h is not None and n_steps > 1) else np.nan
    return np.array(steps), np.array(qs), np.array(rest), speed


# ---- backward Euler for one undamped mode ---------------------------------------------------

def be_map(h, w_s):
    """(omega, zeta) that backward Euler at step h gives an undamped mode of frequency w_s: its
    eigenvalue 1 / (1 - i w_s h) read as exp((-zeta omega +- i omega_d) h)."""
    x = w_s * h
    s = np.log1p(x * x) / (2 * h)
    wd = np.arctan(x) / h
    wn = np.hypot(s, wd)
    return wn, s / wn


def be_inverse(h, w_meas):
    """The spatial frequency w_s whose backward Euler image at step h has omega = w_meas."""
    from scipy.optimize import brentq
    if not np.isfinite(w_meas):
        return np.nan
    return brentq(lambda w: be_map(h, w)[0] - w_meas, 1e-3 * w_meas, 1e3 * w_meas, xtol=1e-14, rtol=1e-15)

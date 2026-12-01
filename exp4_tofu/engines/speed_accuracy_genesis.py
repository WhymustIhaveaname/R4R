"""Genesis 1.5.0's models of the Jello cube for pluck.py: FEM (explicit, implicit, IPC), MPM, PBD.

The cube of jello_model (4.9 x 4.7 x 4.5 cm, base fixed) in pluck.py's model; pluck.configure
sets its sway here (C_SWAY, E_MODEL, W, ZETA).  Two knobs, n cells per side (CELLS) and the step h:

  gs_fem_explicit  MuJoCo's grid of n^3 cells, six P1 tetrahedra each, masses lumped by volume;
                   h = FRACTIONS of the stability limit 2 / w_max at E*
  gs_fem_implicit  the same mesh, backward Euler; h = H_IMPLICIT
  gs_ipc           the same mesh in libuipc (genesis_ipc.build_body): stable neo-Hookean, backward
                   Euler, no damping parameter; h = H_IPC
  gs_mpm           a grid of spacing GM / n, Genesis's regular sampler at half of it, the base held
                   by a slab of fixed particles; h = MPM_SUGGESTED of Genesis's suggested 0.02 dx
                   (s, dx in m)
  gs_pbd           MuJoCo's grid, equal masses, the base's particles fixed; h = FRACTIONS of h_max,
                   above which no compliance reaches the model's sway

Each is renormalized for (n, h), nothing fitted.  FEM: S = (C_SWAY / f_sway)^2 from the mesh's
own modes, masses lumped by volume, and T(h) and the damping counterterm at the sway (W, ZETA);
IPC's T(h) is undamped backward Euler's.  MPM: E* from its own sway, run at E (MpmModel.rollout).
PBD: the compliance at which its step, linearized about rest, sways at the model's frequency.
IPC, MPM and PBD damp as they do.
"""

import time
from functools import lru_cache

import numpy as np
import torch
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

from theory import common as c
from engines import genesis_ipc as gi
from engines import genesis_jello as gj
from calibration import jello_model as jm
from engines import jello_sim as js
from theory import p1
from theory import pbd_linear as pl
from engines.genesis_sim import init, oriented, set_field

CELLS = (3, 4, 5, 6, 8, 10, 12, 16, 20)
H_IMPLICIT = (0.25e-3, 0.5e-3, 1e-3)
H_IPC = (0.25e-3, 0.5e-3, 1e-3, 2e-3)
FRACTIONS = (0.25, 0.5, 0.9)
MPM_SUGGESTED = (0.5, 1.0)                 # of Genesis's suggested MPM substep, 0.02 dx (s, dx in m)
METHODS = ("gs_fem_explicit", "gs_fem_implicit", "gs_ipc", "gs_mpm", "gs_pbd")
STEPS = {"gs_ipc": len(H_IPC), "gs_mpm": len(MPM_SUGGESTED)}   # the others: 3
DURATION = 1.5                             # s, MPM's sway at E
CUT_SIM, CUT_WALL, CUT_SPEED, WARMUP = 0.05, 5.0, 0.01, 10
READ_EVERY = 5e-4                          # s simulated between readouts
SIDES, RHO, NU = jm.SIDES, js.RHO, js.NU
GM = float(np.prod(SIDES) ** (1 / 3))      # m, the side of the cube of the same volume
C_SWAY = E_MODEL = W = ZETA = None         # the continuum's sway f at E / rho = 1, E, the sway's w and
                                           # zeta: set by pluck.configure


def tasks():
    """(method, n, k), k indexing the method's steps: FRACTIONS, H_IMPLICIT, H_IPC or MPM_SUGGESTED."""
    return [(method, n, k) for method in METHODS for n in CELLS for k in range(STEPS.get(method, 3))]


def sway(w2, V, P, mass, to_nodes, lowest=False):
    """(w, shape (N, 3)) of the lowest sway among the eigenpairs (w2, V), jello_model.kind's test.

    With `lowest` (PBD), the lowest mode: the edge springs of MuJoCo's grid, its diagonals all one
    way, mix the sway with the twist, so the test does not pass."""
    for j in np.argsort(w2):
        u = to_nodes(V[:, j])
        if lowest or jm.kind(P, mass, u).startswith("sway"):
            return float(np.sqrt(max(w2[j], 0.0))), u
    raise AssertionError("no sway among the lowest modes")


def cube_xml(n):
    """jello_sim.xml with n cells a side, for its mesh alone."""
    count = " ".join(str(n + 1) for _ in range(3))
    spacing = " ".join(repr(float(s / n)) for s in SIDES)
    return f"""<mujoco><worldbody>
    <flexcomp name="cube" type="grid" dim="3" dof="full" count="{count}" spacing="{spacing}"
              mass="{float(RHO * np.prod(SIDES))!r}" radius="0.0005">
      <contact contype="0" conaffinity="0" selfcollide="none"/>
      <elasticity young="1e4" poisson="{NU!r}" damping="0.001"/>
      <pin gridrange="0 0 0 {n} {n} 0"/>
    </flexcomp></worldbody></mujoco>"""


@lru_cache(maxsize=None)
def mesh(n):
    X, tets = p1.mesh_from_mujoco(None, cube_xml(n))
    return X, oriented(X, tets)


# ---- theory: the renormalized parameters ----------------------------------------------------

def fem_theory(method, n, k, alpha=0.0):
    """FEM on n cells: E*/E, the damping, h and the sway at E / rho = 1, masses by volume.  The
    implicit FEM's Rayleigh damping keeps `alpha` and takes beta for the rest of ZETA."""
    X, tets = mesh(n)
    K, vol = p1.assemble(X, tets, 1.0, NU)
    m = np.zeros(len(X))
    np.add.at(m, tets.ravel(), np.repeat(vol / 4, 4))
    free = np.flatnonzero(np.repeat(X[:, 2] > X[:, 2].min() + 1e-9, 3))
    Kf, Mf = K[free][:, free], diags(np.repeat(m, 3)[free])
    w2, V = eigsh(Kf, k=min(12, len(free) - 2), M=Mf, sigma=0.0, which="LM")

    def to_nodes(v):
        u = np.zeros(3 * len(X))
        u[free] = v
        return u.reshape(-1, 3)
    w_sway, shape = sway(w2, V, X, m, to_nodes)
    w_max1 = float(np.sqrt(eigsh(Kf, k=1, M=Mf, which="LA", return_eigenvectors=False)[0]))
    S = (C_SWAY / (w_sway / (2 * np.pi))) ** 2
    out = {"S": S, "w_max_Erho1": w_max1, "n_vertices": len(X), "n_elements": len(tets)}
    if method == "gs_fem_implicit":
        h = H_IMPLICIT[k]
        T, beta = js.backward_euler(W, ZETA - alpha / (2 * W), h)
        out.update(h=h, T=T, damping={"alpha": alpha, "beta": beta})
    else:
        h = 1e-4
        for _ in range(20):
            T = gj.explicit_T(h)
            limit = 2 / (w_max1 * np.sqrt(E_MODEL * S * T / RHO))
            h = FRACTIONS[k] * limit
        out.update(h=float(h), T=T, h_limit=float(limit), damping={"c": 2 * ZETA * W})
    out["E_ratio"] = S * out["T"]
    out["shape"] = shape
    out["masses"] = RHO * m
    return out


def ipc_theory(n, k):
    """IPC on n cells: the mesh's sway and masses as fem_theory's, with undamped backward Euler's T(h)."""
    th = fem_theory("gs_fem_implicit", n, 0)
    h = H_IPC[k]
    T, _ = gi.backward_euler_time_factor(h, W)
    th.update(h=h, T=T, E_ratio=th["S"] * T, damping={})
    return th


def mpm_setup(n):
    dx = GM / n
    p = dx / 2
    counts = [max(1, round(s / p)) for s in SIDES]
    axes = [np.linspace(p / 2, s - p / 2, q) for s, q in zip(SIDES, counts)]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return dx, p, X


SHAPE_CELLS = 16   # the P1 mesh whose sway starts MPM's own, which has no cheap discrete modes


@lru_cache(maxsize=None)
def p1_sway():
    """The sway of the P1 cube on SHAPE_CELLS cells, as a trilinear interpolant."""
    from scipy.interpolate import RegularGridInterpolator
    th = fem_theory("gs_fem_implicit", SHAPE_CELLS, 0)
    X, _ = mesh(SHAPE_CELLS)
    idx = np.round((X - X.min(0)) / (SIDES / SHAPE_CELLS)).astype(int)
    axes = [np.linspace(-a / 2, a / 2, SHAPE_CELLS + 1) for a in SIDES]
    g = np.zeros((SHAPE_CELLS + 1,) * 3 + (3,))
    g[idx[:, 0], idx[:, 1], idx[:, 2]] = th["shape"]
    return RegularGridInterpolator(axes, g)


def mpm_theory(n, k):
    """MPM on a grid of GM / n.  Its stiffness and masses alone (h -> 0) miss what the transfer does
    to the frequency (8 % at 10 cells), so E* comes from the step itself: pluck runs the sway at E
    (MpmModel.rollout), started in the P1 cube's sway (p1_sway) at the particles, and its f gives
    E* = E (f_sway / f)^2.  The stability limit is 2 / w_max of the linearized step at E."""
    dx, p, X = mpm_setup(n)
    L = gj.JelloLinearMPM(X, p, dx, 1.0, NU, 1.0)
    s = 1 / np.sqrt(np.tile(L.mass, 3))
    w_max1 = float(np.sqrt(eigsh(diags(s) @ L.K @ diags(s), k=1, which="LA", return_eigenvectors=False)[0]))
    limit = 2 / (w_max1 * np.sqrt(E_MODEL / RHO))
    h = MPM_SUGGESTED[k] * 0.02 * dx
    return {"h": float(h), "h_limit": float(limit), "dx": dx, "particle_size": p, "n_particles": len(X),
            "n_grid_nodes_free": L.ng, "w_max_Erho1": w_max1, "E_ratio": None, "T": 1 - h**2 * W**2 / 12,
            "damping": {}, "shape": p1_sway()(X - SIDES / 2), "masses": np.ones(len(X)), "X": X}


class PbdTheory:
    """Genesis's PBD step linearized about rest on n cells (genesis_jello.pbd_sweep_matrix)."""

    def __init__(self, n):
        X, tets = p1.mesh_from_mujoco(None, cube_xml(n))
        e = {tuple(sorted((t[a], t[b]))) for t in tets for a in range(4) for b in range(a + 1, 4)}
        e = np.array(sorted(e))
        nv = X[e[:, 0]] - X[e[:, 1]]
        nv /= np.linalg.norm(nv, axis=1)[:, None]
        fixed = np.isclose(X[:, 2], X[:, 2].min())
        self.m = RHO * np.prod(SIDES) / len(X)
        self.net = (X, tets, e, nv, fixed, self.m)
        self.X, self.tets, self.fixed = X, tets, fixed
        self.dx = GM / n
        self.alpha_nom = 1 / (E_MODEL * self.dx)

    def mu_sway(self, a):
        """The sway's eigenvalue mu of the step's matrix at a = m alpha / h^2."""
        A = gj.pbd_sweep_matrix(self.net, a)
        v0 = np.random.default_rng(0).standard_normal(A.shape[0])
        w, V = eigsh(A, k=min(10, A.shape[0] - 2), sigma=-1e-6, which="LM", v0=v0, tol=1e-12)
        free = ~self.fixed

        def to_nodes(v):
            u = np.zeros((len(self.X), 3))
            u[free] = v.reshape(-1, 3)
            return u
        return sway(np.maximum(w, 0.0), V, self.X, np.full(len(self.X), self.m), to_nodes, lowest=True)[0] ** 2

    def f_sway(self, alpha, h):
        """The linearized step's sway frequency (Hz); NaN if it does not oscillate."""
        r = gj._pbd_mode(self.mu_sway(self.m * alpha / h**2), h)
        return np.nan if r is None else r[0] / (2 * np.pi)

    def h_max(self):
        p0 = (1 - self.mu_sway(0.0)) ** pl.N_STRETCH
        return float(np.hypot(np.arccos(np.sqrt(p0)), np.log(p0) / 2) / W)

    def alpha_star(self, h):
        """The compliance at which the linearized sway is at the model's frequency."""
        from scipy.optimize import brentq
        f = lambda lg: self.f_sway(self.alpha_nom / 10**lg, h) - W / (2 * np.pi)   # noqa: E731
        lg = brentq(f, -6.0, 12.0, xtol=1e-12)
        return self.alpha_nom / 10**lg


def pbd_theory(n, k):
    th = PbdTheory(n)
    hm = th.h_max()
    h = FRACTIONS[k] * hm
    return {"h": float(h), "h_limit": hm, "E_ratio": th.alpha_nom / th.alpha_star(h), "dx_nominal": th.dx,
            "alpha_nominal": th.alpha_nom, "damping": {}, "n_particles": len(th.X), "pbd": th}


# ---- Genesis models with one interface: set(E_ratio, damping), start(), pos() ----------------

class FemModel:
    def __init__(self, method, n, th, E):
        init()
        import genesis as gs
        import genesis.utils.element as eu
        from genesis.utils.misc import qd_to_numpy
        self.h = th["h"]
        self.implicit = method == "gs_fem_implicit"
        X, tets = mesh(n)
        n_bottom = int(np.sum(np.isclose(X[:, 2], X[:, 2].min())))
        keep = (eu.mesh_to_elements, eu.split_all_surface_tets)
        box = {}

        def grid(surface, tet_cfg=None):
            first = [int(np.argmin(np.linalg.norm(X - v, axis=1))) for v in np.asarray(surface.vertices)]
            order = first + [i for i in range(len(X)) if i not in set(first)]
            inv = np.empty(len(X), int)
            inv[order] = np.arange(len(X))
            box["order"] = np.array(order)
            return X[order], inv[tets]

        eu.mesh_to_elements = grid
        eu.split_all_surface_tets = lambda v, e: (v, e)
        try:
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(dt=self.h, substeps=1, gravity=(0.0, 0.0, 0.0)),
                fem_options=gs.options.FEMOptions(
                    use_implicit_solver=self.implicit,
                    damping=0.0 if self.implicit else th["damping"]["c"],
                    damping_alpha=1e-6 if self.implicit else 0.0,          # nonzero, or compiled out
                    damping_beta=max(abs(th["damping"].get("beta", 0.0)), 1e-6) if self.implicit else 0.0,
                    max_vertex_constraints=n_bottom),
                show_viewer=False)
            self.ent = self.scene.add_entity(
                gs.morphs.Box(pos=(0.0, 0.0, 0.0), size=tuple(float(s) for s in SIDES)),
                gs.materials.FEM.Elastic(E=E, nu=NU, rho=RHO, model="linear"))
            self.scene.build()
        finally:
            eu.mesh_to_elements, eu.split_all_surface_tets = keep
        order = box["order"]
        self.info = self.scene.sim.fem_solver.fem_info
        self.mu0 = qd_to_numpy(self.info.elements.mu).copy()
        self.lam0 = qd_to_numpy(self.info.elements.lam).copy()
        masses = qd_to_numpy(self.info.vertices.mass).copy()
        X0 = self.ent.get_verts_pos().cpu().numpy().reshape(-1, 3).astype(np.float64)
        assert np.allclose(X0, X[order]) and np.allclose(masses, th["masses"][order])
        self.ent.set_vertex_constraints(np.flatnonzero(np.isclose(X0[:, 2], X0[:, 2].min())))
        self.X0_t = torch.as_tensor(X0, dtype=torch.float64, device=self.ent.get_verts_pos().device)

    def set(self, E_ratio, damping):
        set_field(self.info.elements.mu, self.mu0 * E_ratio)
        set_field(self.info.elements.lam, self.lam0 * E_ratio)
        if self.implicit:
            set_field(self.info.damping_alpha_dt, damping["alpha"] * self.h)
            set_field(self.info.damping_beta_over_dt, damping["beta"] / self.h)
            set_field(self.info.damping_beta_factor, damping["beta"] / self.h + 1.0)
        else:
            set_field(self.info.damping_decay, np.exp(-self.h * damping["c"]))

    def start(self, v0):
        self.scene.reset()
        self.ent.set_velocity(torch.as_tensor(v0, dtype=torch.float64, device=self.X0_t.device))

    def pos(self):
        return self.ent.get_verts_pos().reshape(-1, 3)


class MpmModel:
    """genesis_jello.JelloMpm on n cells; E* by its rescaling of the step (exact, as GsMpmBlock)."""

    def __init__(self, n, th, E):
        init()
        import genesis as gs
        from genesis.utils.misc import qd_to_numpy
        self.h, dx, p = th["h"], th["dx"], th["particle_size"]
        margin = 8 * dx
        mat = gs.materials.MPM.Elastic(E=E, nu=NU, rho=RHO, sampler="regular")
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.h, substeps=1, gravity=(0.0, 0.0, 0.0)),
            mpm_options=gs.options.MPMOptions(
                grid_density=1.0 / dx, particle_size=p, lower_bound=(-margin, -margin, -margin),
                upper_bound=tuple(float(s + margin) for s in SIDES)),
            show_viewer=False)
        self.ent = self.scene.add_entity(
            gs.morphs.Box(pos=tuple(float(s / 2) for s in SIDES), size=tuple(float(s) for s in SIDES)), mat)
        self.slab = self.scene.add_entity(
            gs.morphs.Box(pos=(float(SIDES[0] / 2), float(SIDES[1] / 2), -0.75 * dx),
                          size=(float(SIDES[0] + 4 * dx), float(SIDES[1] + 4 * dx), dx / 2)), mat)
        self.scene.build()
        self.info = self.scene.sim.mpm_solver.mpm_info
        self.stress_scale0 = float(qd_to_numpy(self.info.stress_scale))
        pos = self.ent.get_particles_pos().reshape(-1, 3)
        self.X0_t = pos.to(torch.float64)
        assert np.allclose(self.X0_t.cpu().numpy(), th["X"]), "Genesis sampled the cube elsewhere"
        zs = self.slab.get_particles_pos().reshape(-1, 3)[:, 2].cpu().numpy()
        assert np.all((zs >= -1.5 * dx) & (zs < -0.5 * dx))
        self.v_sway = gj.V_PEAK * th["shape"] / np.abs(th["shape"]).max()
        self.w_sway = torch.as_tensor(c.modal_weights(th["shape"], th["masses"]), dtype=torch.float64,
                                      device=pos.device)
        self.s = 1.0

    def hold(self):
        n = self.slab.n_particles
        self.slab.set_free(torch.zeros(n, dtype=torch.bool, device=self.X0_t.device))

    def set(self, E_ratio, damping):
        self.s = float(np.sqrt(E_ratio))
        set_field(self.info.substep_dt, self.h * self.s)
        set_field(self.info.stress_scale, self.stress_scale0 * self.s)

    def start(self, v0):
        self.scene.reset()
        self.hold()
        self.ent.set_particles_vel(torch.as_tensor(v0 / self.s, dtype=torch.float64, device=self.X0_t.device))

    def pos(self):
        return self.ent.get_particles_pos().reshape(-1, 3)

    def rollout(self):
        """(t, q, wall s, simulated s, cut) of DURATION started in the sway, q its amplitude; cut if
        the first CUT_SIM s run slower than CUT_SPEED of real time (or CUT_WALL s of wall time)."""
        dev = self.X0_t.device
        sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
        self.start(self.v_sway)
        for _ in range(WARMUP):
            self.scene.step()
        sync()
        self.start(self.v_sway)
        steps = int(round(DURATION / self.h))
        every = max(1, int(round(READ_EVERY / self.h)))
        reads = np.arange(every, steps + 1, every)
        q = torch.empty(len(reads), dtype=torch.float64, device=dev)
        sync()
        t0 = time.perf_counter()
        j, checked = 0, False
        for s in range(1, steps + 1):
            try:
                self.scene.step()
            except Exception as err:           # Genesis stops on NaN: the run blew up
                print("rollout stopped:", str(err)[:200], flush=True)
                return reads * self.h, np.full(len(reads), np.nan), time.perf_counter() - t0, s * self.h, False
            if j < len(reads) and s == reads[j]:
                q[j] = (self.w_sway * (self.pos() - self.X0_t)).sum()
                j += 1
            if not checked:
                wall = time.perf_counter() - t0
                if s * self.h >= CUT_SIM - 1e-12:
                    sync()
                    wall = time.perf_counter() - t0
                    checked = True
                    if s * self.h / wall < CUT_SPEED:
                        return None, None, wall, s * self.h, True
                elif wall > CUT_WALL:
                    return None, None, wall, s * self.h, True
        sync()
        wall = time.perf_counter() - t0
        return reads * self.h, q.cpu().numpy(), wall, steps * self.h, False


class PbdModel:
    def __init__(self, n, th):
        init()
        import genesis as gs
        from genesis.engine.mesh import Mesh
        from genesis.utils.misc import qd_to_numpy
        self.h = th["h"]
        pt = th["pbd"]
        X, tets = pt.X, pt.tets
        keep = Mesh.tetrahedralize
        Mesh.tetrahedralize = lambda self_, cfg: (X.copy(), tets.copy())
        try:
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(dt=self.h, substeps=1, gravity=(0.0, 0.0, 0.0)),
                pbd_options=gs.options.PBDOptions(
                    particle_size=float(SIDES.min() / n / 2), lower_bound=(-1.0, -1.0, -1.0),
                    upper_bound=(1.0, 1.0, 1.0), max_stretch_solver_iterations=pl.N_STRETCH),
                show_viewer=False)
            self.ent = self.scene.add_entity(
                gs.morphs.Box(pos=(0.0, 0.0, 0.0), size=tuple(float(s) for s in SIDES)),
                gs.materials.PBD.Elastic(rho=RHO, stretch_compliance=pt.alpha_nom))
            self.scene.build()
        finally:
            Mesh.tetrahedralize = keep
        self.info = self.scene.sim.pbd_solver.pbd_info
        self.alpha0 = qd_to_numpy(self.info.edges.stretch_compliance).copy()
        self.X0_t = self.ent.get_particles_pos().reshape(-1, 3).to(torch.float64)
        assert np.allclose(self.X0_t.cpu().numpy(), X)
        assert np.allclose(qd_to_numpy(self.info.particles.mass), pt.m)
        self.bottom = np.flatnonzero(pt.fixed)

    def set(self, E_ratio, damping):
        set_field(self.info.edges.stretch_compliance, self.alpha0 / E_ratio)

    def start(self, v0):
        self.scene.reset()
        self.ent.set_particles_vel(torch.as_tensor(v0, dtype=torch.float64, device=self.X0_t.device))
        self.ent.fix_particles(self.bottom)

    def pos(self):
        return self.ent.get_particles_pos().reshape(-1, 3)


def measure(t, q, f_guess):
    """(f, zeta) of the amplitude q(t) (jello_sim.measure_at); NaN if the run blew up."""
    if t is None or not np.all(np.isfinite(q)):
        return np.nan, np.nan
    try:
        w, z = js.measure_at(t, q, 2 * np.pi * f_guess)
    except RuntimeError:
        return np.nan, np.nan
    return w / (2 * np.pi), z

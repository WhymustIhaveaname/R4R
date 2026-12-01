"""Step 0a in Genesis 1.5.0's PBD cloth (gs.materials.PBD.Cloth): the clamped strip and the hanging sheet.

Genesis remeshes the input polygon isotropically to `particle_size` (pymeshlab), gives every particle the same
mass rho_A * area / N, and each substep of h moves the free particles by their velocity (after gravity and the
quadratic air drag), projects every edge's stretch constraint in n_s Jacobi sweeps and every inner edge's dihedral
constraint in n_b sweeps, then the particle collisions, and takes the velocity as the displacement over h.  No
Lagrange multiplier is kept (genesis_pbd_theory.py has the source lines and the linearized step).

The clamp.  A remeshed rectangle has no vertex line at x = 0, so "fix every particle at x <= 0" would clamp along a
jagged line, up to dx/2 off.  The input polygon is therefore the strip plus its clamped cell folded up by 90 degrees
about x = 0: the remesher keeps a crease as a feature line, so vertices land on x = 0, and after the build the flap is
turned back flat (a rotation about the crease, which keeps every rest length) and all its particles are fixed.  The
dihedral rest angle is flat whatever the input, so the crease's hinges are at rest once unfolded.

Runs at float64 on the CPU (one thread per process).  "Zero" bending compliance is 1e-30, not 0: at an exactly flat
hinge Genesis's projection is 0 / (0 + alpha), a NaN at alpha = 0.

  python engines/genesis_pbd_cloth.py      # one point of each test, as a check
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import hang  # noqa: E402
from engines import strip  # noqa: E402

SCRATCH = Path(os.environ.get("R4R_SCRATCH", "/tmp/r4r_cloth_pbd"))
RESULTS = C.RESULTS / "genesis_pbd"
ALPHA_ZERO = 1e-30
OFF = dict(bending_compliance=1e30, bending_relaxation=0.0)   # no bending: the projection is exactly 0

_INIT = False


def init(precision="64"):
    global _INIT
    if not _INIT:
        import genesis as gs
        gs.init(backend=gs.cpu, precision=precision, logging_level="warning")
        from genesis.vis.rasterizer import Rasterizer

        def build(self):
            self._is_built = True
        Rasterizer.build = build
        _INIT = True


def set_field(field, values):
    import quadrants as qd
    f = field._unwrap() if isinstance(field, qd.Tensor) else field
    f.from_numpy(np.asarray(values, dtype=np.float64))


def get_field(field):
    from genesis.utils.misc import qd_to_numpy
    return qd_to_numpy(field).copy()


def measure(t, q, w0):
    """common.measure, from the periodogram's peak as the first guess of omega (a run far stiffer than the continuum
    oscillates many times in the window, where a guess at omega_0 finds a wrong minimum)."""
    if len(q) <= 20 or not np.all(np.isfinite(q)):
        return np.nan, np.nan
    n = 16 * len(q)
    spec = np.abs(np.fft.rfft((q - q.mean()) * np.hanning(len(q)), n=n))
    f = np.fft.rfftfreq(n, t[1] - t[0])
    wg = 2 * np.pi * f[1 + np.argmax(spec[1:])]
    return C.measure(t, q, wg, 0.01)


def samples_for(ratio, n_periods, samples):
    """At least 100 samples per period of a run up to `ratio` times faster than the continuum's mode."""
    if not np.isfinite(ratio):
        return samples
    return max(samples, int(np.ceil(100 * n_periods * max(ratio, 1.0))))


def write_obj(path, verts, faces):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for v in verts:
            f.write("v %.17g %.17g %.17g\n" % tuple(v))
        for t in faces:
            f.write("f %d %d %d\n" % tuple(np.asarray(t) + 1))
    return path


class Cloth:
    """One Genesis scene with one PBD cloth.  Material parameters live in Genesis's arrays and are rewritten per run.

    kind "strip": the strip [-dx, L] x [0, W] (flap folded, see above), no gravity.
    kind "hang": the sheet [0, W] x [0, L] in the x-y plane, gravity -y, the top row fixed.
    """

    def __init__(self, kind, dx, h, n_stretch=4, n_bend=1, substeps=1, stretch_relaxation=0.3,
                 precision="64"):
        init(precision)
        import genesis as gs
        self.kind, self.dx, self.h, self.substeps = kind, dx, h, substeps
        if kind == "strip":
            L, W = strip.L, strip.W
            verts = np.array([[0, 0, 0], [L, 0, 0], [L, W, 0], [0, W, 0], [0, 0, dx], [0, W, dx]], float)
            faces = [[0, 1, 2], [0, 2, 3], [0, 3, 5], [0, 5, 4]]
            gravity = (0.0, 0.0, 0.0)
            lo, hi = (-0.1, -0.1, -0.1), (0.2, 0.15, 0.1)
            grid = (0.15, 0.08, 0.04)
            self.area = (L + dx) * W
        elif kind == "hang":
            L, W = hang.L, hang.W
            verts = np.array([[0, 0, 0], [W, 0, 0], [W, L, 0], [0, L, 0]], float)
            faces = [[0, 1, 2], [0, 2, 3]]
            gravity = (0.0, -C.G, 0.0)
            lo, hi = (-1.0, -6.0, -1.0), (1.2, 1.0, 1.0)
            grid = (0.3, 0.6, 0.04)
            self.area = L * W
        else:
            raise ValueError(kind)
        grid = tuple(max(g, 5 * 1.25 * dx) for g in grid)   # at least 4 cells per axis, so no cell wraps onto itself
        obj = write_obj(SCRATCH / f"{kind}_{dx:.5f}.obj", verts, faces)
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=h * substeps, substeps=substeps, gravity=gravity),
            pbd_options=gs.options.PBDOptions(particle_size=dx, lower_bound=lo, upper_bound=hi, hash_grid_res=grid,
                                              max_stretch_solver_iterations=n_stretch,
                                              max_bending_solver_iterations=n_bend),
            show_viewer=False)
        self.ent = self.scene.add_entity(
            gs.morphs.Mesh(file=str(obj)),
            gs.materials.PBD.Cloth(rho=C.RHO_A, stretch_compliance=0.0, stretch_relaxation=stretch_relaxation,
                                   bending_compliance=ALPHA_ZERO, bending_relaxation=0.1, air_resistance=0.0))
        self.scene.build()
        self.solver = self.scene.sim.pbd_solver
        self.info = self.solver.pbd_info
        X = self.ent.get_particles_pos().reshape(-1, 3).cpu().numpy().astype(np.float64)
        if kind == "strip":
            flap = X[:, 2] > 1e-12
            X[flap, 0], X[flap, 2] = -X[flap, 2], 0.0
            assert np.abs(X[:, 2]).max() == 0.0
            self.ent.set_particles_pos(torch.as_tensor(X, dtype=gs.tc_float))
            fixed = X[:, 0] <= 1e-12
        else:
            fixed = X[:, 1] >= L - 1e-12
        self.X = X
        self.fixed = fixed
        self.free = ~fixed
        self.ent.fix_particles(np.where(fixed)[0])
        self.mass = float(get_field(self.info.particles.mass)[0])
        assert np.isclose(self.mass, C.RHO_A * self.area / len(X), rtol=1e-6)
        self.edges = np.asarray(self.ent.edges)
        self.inner = get_field(self.info.inner_edges.particles_idx).astype(int)
        self.faces = np.asarray(self.ent.mesh.faces)
        le = np.linalg.norm(X[self.edges[:, 0]] - X[self.edges[:, 1]], axis=1)
        assert np.allclose(le, get_field(self.info.edges.len_rest), rtol=1e-5)
        self.edge_len = le
        self.state0 = self.scene.get_state()
        self.params = {}

    # ---------------------------------------------------------------- parameters
    def set(self, bending_compliance=None, bending_relaxation=None, air_resistance=None,
            stretch_compliance=None, stretch_relaxation=None):
        ie, e, p = self.info.inner_edges, self.info.edges, self.info.particles
        for name, val, fld in (("bending_compliance", bending_compliance, ie.bending_compliance),
                               ("bending_relaxation", bending_relaxation, ie.bending_relaxation),
                               ("air_resistance", air_resistance, p.air_resistance),
                               ("stretch_compliance", stretch_compliance, e.stretch_compliance),
                               ("stretch_relaxation", stretch_relaxation, e.stretch_relaxation)):
            if val is not None and self.params.get(name) != val:
                n = fld.shape[0]
                set_field(fld, np.full(n, float(val)))
                self.params[name] = val

    def pos(self):
        return self.ent.get_particles_pos().reshape(-1, 3).cpu().numpy()

    def vel(self):
        return self.ent.get_particles_vel().reshape(-1, 3).cpu().numpy()

    def set_vel(self, v):
        import genesis as gs
        self.ent.set_particles_vel(torch.as_tensor(np.asarray(v), dtype=gs.tc_float))

    def set_pos(self, x):
        import genesis as gs
        self.ent.set_particles_pos(torch.as_tensor(np.asarray(x), dtype=gs.tc_float))

    # ---------------------------------------------------------------- one rollout
    def rollout(self, v0, weights, z_rest, n_steps, every, max_wall=None):
        """From the current state with velocity v0 (N, 3), record q = weights . (z - z_rest) every `every` substeps.
        Returns (t, q, wall seconds of the stepping loop); q is cut short by NaN or blow-up."""
        assert every % self.substeps == 0
        self.set_vel(v0)
        per = every // self.substeps
        ts, qs = [], []
        t0 = time.perf_counter()
        k = 0
        amp = None
        while k < n_steps:
            for _ in range(per):
                self.scene.step()
            k += every
            z = self.pos()[:, 2]
            q = float(weights @ (z - z_rest))
            ts.append(k * self.h)
            qs.append(q)
            if amp is None:
                amp = abs(q) + 1e-300
            if not np.isfinite(q) or abs(q) > 1e6 * max(amp, 1e-12):
                break
            if max_wall and time.perf_counter() - t0 > max_wall:
                break
        return np.array(ts), np.array(qs), time.perf_counter() - t0


# -------------------------------------------------------------------- strip
class Strip(Cloth):
    def __init__(self, dx, h, **kw):
        super().__init__("strip", dx, h, **kw)

    fmax = None       # fmax(relaxation, mode): the zero-compliance omega / omega_0, an upper bound (theory)

    def run(self, mode=0, amp=1e-5, n_periods=strip.N_PERIODS, samples=strip.N_SAMPLES, return_series=False,
            max_wall=None, **params):
        self.set(**params)
        if self.fmax is not None:
            samples = samples_for(self.fmax(self.params.get("bending_relaxation", 0.1), mode), n_periods, samples)
        self.scene.reset(self.state0)
        w0 = strip.omega_continuum(mode)
        x = self.X[:, 0]
        shape = np.where(self.free, strip.phi(x, mode), 0.0) / strip.phi(np.array([strip.L]), mode)[0]
        v0 = np.zeros_like(self.X)
        v0[:, 2] = amp * w0 * shape
        m = np.where(self.free, self.mass, 0.0)
        wts = m * shape / np.sum(m * shape * shape)
        n_steps = int(round(n_periods * 2 * np.pi / w0 / self.h))
        every = max(1, n_steps // samples)
        every = max(self.substeps, every // self.substeps * self.substeps)
        t, q, wall = self.rollout(v0, wts, np.zeros(len(self.X)), n_steps, every, max_wall)
        w, z = measure(t, q, w0)
        out = dict(omega=w, zeta=z, omega_ratio=w / w0, wall=wall, sim=float(t[-1]) if len(t) else 0.0,
                   rtf=(float(t[-1]) / wall) if len(t) else 0.0, complete=bool(len(t) and t[-1] >= n_steps * self.h * 0.999))
        if return_series:
            out["t"], out["q"] = t, q
        return out


# -------------------------------------------------------------------- hanging sheet
class Hang(Cloth):
    def __init__(self, dx, h, **kw):
        super().__init__("hang", dx, h, **kw)
        self.settled = None

    def settle(self, seconds=None, beta=None, tol=1e-9, max_steps=400000, log=False):
        """Heavy-ball relaxation to PBD's own equilibrium under gravity (velocity scaled by 1 - beta each step), from
        the flat sheet.  Stops when the largest particle speed is below tol m/s.  The equilibrium is the fixed point
        x = P(x + g h^2) of the step, which no damping changes."""
        self.set(**OFF, air_resistance=0.0)
        self.scene.reset(self.state0)
        if beta is None:
            beta = 0.05
        n = 0
        t0 = time.perf_counter()
        vmax = np.inf
        while n < max_steps:
            for _ in range(20):
                self.scene.step()
                v = self.vel()
                self.set_vel(v * (1 - beta))
                n += self.substeps
            vmax = np.abs(v).max()
            if log and n % 2000 == 0:
                print(n, vmax, flush=True)
            if vmax < tol or not np.isfinite(vmax):
                break
        self.set_vel(np.zeros_like(self.X))
        self.settled = self.scene.get_state()
        self.x_eq = self.pos()
        self.settle_info = dict(steps=n, vmax=float(vmax), wall=time.perf_counter() - t0)
        return self.settle_info

    def run(self, mode=0, amp=hang.U_AMP, n_periods=hang.N_PERIODS, samples=hang.N_SAMPLES, return_series=False,
            max_wall=None, **params):
        if self.settled is None:
            self.settle()
        self.set(**OFF)
        self.set(**params)
        self.scene.reset(self.settled)
        w0 = hang.omega_continuum(mode)
        y = self.x_eq[:, 1]
        yf = y[self.free]
        s = y - yf.min()
        shape = np.where(self.free, hang.shape(s * hang.L / s[self.free].max(), mode), 0.0)
        v0 = np.zeros_like(self.X)
        v0[:, 2] = amp * w0 * shape
        m = np.where(self.free, self.mass, 0.0)
        wts = m * shape / np.sum(m * shape * shape)
        n_steps = int(round(n_periods * 2 * np.pi / w0 / self.h))
        every = max(1, n_steps // samples)
        every = max(self.substeps, every // self.substeps * self.substeps)
        t, q, wall = self.rollout(v0, wts, self.x_eq[:, 2], n_steps, every, max_wall)
        w, z = C.measure(t, q, w0, 0.01) if len(q) > 20 else (np.nan, np.nan)
        out = dict(omega=w, zeta=z, omega_ratio=w / w0, wall=wall, sim=float(t[-1]) if len(t) else 0.0,
                   rtf=(float(t[-1]) / wall) if len(t) else 0.0)
        if return_series:
            out["t"], out["q"] = t, q
        return out

    def stretch(self):
        """The sheet's length at equilibrium over its rest length, and the strain of the top edges."""
        yf = self.x_eq[self.free, 1]
        length = hang.L - yf.min()
        return dict(length_ratio=float(length / hang.L))


if __name__ == "__main__":
    t0 = time.time()
    s = Strip(0.01, 1e-3)
    print(f"strip dx 1 cm: N {len(s.X)}, fixed {s.fixed.sum()}, edges {len(s.edges)}, hinges {len(s.inner)}, "
          f"m {s.mass:.3e} kg, build {time.time() - t0:.1f} s")
    for a in (ALPHA_ZERO, 1e-6, 1e-5):
        r = s.run(bending_compliance=a)
        print(f"  alpha {a:.0e}: omega/omega0 {r['omega_ratio']:.4f} zeta {r['zeta']:.5f} rtf {r['rtf']:.2f}")
    hs = Hang(0.04, 1e-3)
    print("hang dx 4 cm: N", len(hs.X), hs.settle(), hs.stretch())
    for mode in range(3):
        r = hs.run(mode)
        print(f"  mode {mode + 1}: omega/omega0 {r['omega_ratio']:.4f} zeta {r['zeta']:.5f} rtf {r['rtf']:.2f}")

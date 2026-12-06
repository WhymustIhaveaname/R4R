"""Newton 1.8.0's implicit MPM against the Jello video, nothing fitted, as genesis_jello.py's arms.

The cube of jello_sim.py, 4.9 x 4.7 x 4.5 cm on a fixed base, E from the video's sway alone
(genesis_jello.material: f = 8.01 Hz, rho = 1080 kg/m^3, nu = 0.45), in Newton's implicit MPM
(engines/newton_mpm.py) on a 5 mm grid, as Genesis's MPM: round(side / 2.5 mm) particles a side,
20 x 19 x 18, filling the cube, each of the volume of its share.  The base lies on a node plane,
held by a layer of kinematic particles (mass 0) in the cells below it: they hold the nodes on and
below the base plane, as the FEM's pins hold its base vertices.

Newton has a damping parameter (the Kelvin-Voigt time d), so as the implicit FEM it runs at
h = 1 ms, and E* and d* come from its step linearized about rest (newton_mpm_linear.LinearNewtonMPM,
with those nodes held): the values at which the linearized step's sway is the video's 8.01 Hz and
0.015.  The sway is the one the other arms give 8.01 Hz, the P1 cube's lowest, along y; the two
sways are close, so the linearized step's is kept in its mirrors' parity and its direction and
overlap with the P1 sway are recorded.  Twice, nominal (E and d = 2 zeta / w) and renormalized (E*, d*); each starts in the
linearized step's sway and is read as jello_sim.run reads MuJoCo.  The twist is read too, from the
linearized step and from a run started in its twist, against the video's 10.0 to 10.4 Hz.

  python engines/newton_jello.py [--theory]
"""

from pathlib import Path
import json
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # the solves are small; on a
    os.environ.setdefault(_v, "1")                                           # busy machine threads contend

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp4_tofu, for its packages

from theory import common as c  # noqa: E402
from engines import genesis_jello as gj  # noqa: E402
from engines import jello_sim as js  # noqa: E402
from engines import newton_mpm as nm  # noqa: E402
from theory import newton_mpm_linear as nl  # noqa: E402

SIDES = gj.SIDES
F_VIDEO, ZETA_VIDEO, RHO, NU, W = gj.F_VIDEO, gj.ZETA_VIDEO, gj.RHO, gj.NU, gj.W
TWIST_VIDEO = (9.992, 10.40)   # Hz: the top-front pluck's twist (NOTES.md), and the twist video's
DX, P_NOMINAL, H = 0.005, 0.0025, 1e-3
DURATION, V_PEAK = gj.DURATION, gj.V_PEAK
OUT = c.RESULTS / "jello_nw_mpm.json"


def particles(dx=DX, p=P_NOMINAL, sides=SIDES):
    """(material particles, held particles, the particle size, the base plane z0): round(side / p)
    particles a side filling the cube over x, y in [-side/2, side/2] and z in [z0, z0 + side], z0 a node
    plane; the held ones fill the cell layer below it, two cells past the cube on each side."""
    sides = np.asarray(sides, float)
    n = np.maximum(1, np.round(sides / p)).astype(int)
    s = sides / n
    z0 = 0.5 * dx
    lower = np.array([-sides[0] / 2, -sides[1] / 2, z0])
    axes = [lower[k] + (np.arange(n[k]) + 0.5) * s[k] for k in range(3)]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    size = float(np.prod(s) ** (1 / 3))
    hp = dx / 2
    hl = np.array([-sides[0] / 2 - 2 * dx, -sides[1] / 2 - 2 * dx, z0 - dx])
    hs = np.array([sides[0] + 4 * dx, sides[1] + 4 * dx, dx])
    hn = np.round(hs / hp).astype(int)
    hax = [hl[k] + (np.arange(hn[k]) + 0.5) * hs[k] / hn[k] for k in range(3)]
    held = np.stack(np.meshgrid(*hax, indexing="ij"), -1).reshape(-1, 3)
    return X, held, size, z0, n


def p1_mode(kind, dx=DX):
    """A guess of the cube's sway or twist at the MPM grid's nodes: the P1 cube's lowest mode of that
    kind (genesis_jello.fem_mesh, 10 cells), trilinear between its vertices."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    from calibration import jello_model as jm
    from theory import p1
    X, tets = gj.fem_mesh()
    K, vol = p1.assemble(X, tets, 1.0, NU)
    m = np.zeros(len(X))
    np.add.at(m, tets.ravel(), np.repeat(vol / 4, 4))
    free = np.flatnonzero(np.repeat(X[:, 2] > X[:, 2].min() + 1e-9, 3))
    w2, V = eigsh(K[free][:, free], k=8, M=diags(np.repeat(m, 3)[free]), sigma=0.0, which="LM")
    for j in np.argsort(w2):
        u = np.zeros(3 * len(X))
        u[free] = V[:, j]
        u = u.reshape(-1, 3)
        if jm.kind(X, m, u).startswith(kind):
            break
    axes = [np.unique(np.round(X[:, k], 12)) for k in range(3)]
    idx = [np.searchsorted(axes[k], np.round(X[:, k], 12)) for k in range(3)]
    g = np.zeros(tuple(len(a) for a in axes) + (3,))
    g[idx[0], idx[1], idx[2]] = u
    return RegularGridInterpolator(axes, g, bounds_error=False, fill_value=None)


# Each mode's parity under the mirrors x -> -x and y -> -y (the cube, its particles and the grid are
# symmetric in both): +1 even, -1 odd.  The sway along y moves u_y, even in x and in y, which the
# mirror y -> -y turns: even under x -> -x, odd under y -> -y; the sway along x the other way round.
PARITY = {"sway y": (1, -1), "sway x": (-1, 1), "twist": (-1, -1)}


class Theory:
    """The cube's linearized step (newton_mpm_linear.LinearNewtonMPM) with the base's nodes held, and its
    modes one direction at a time: the two sways are 1 to 2 % apart, and an iteration started near one
    may end on the other, so each is kept in its mirrors' parity (PARITY) and checked after."""

    def __init__(self, dx=DX, basis=None, p=P_NOMINAL):
        X, held, size, z0, n = particles(dx, p)
        self.X, self.size, self.z0, self.n = X, size, z0, n
        self.L = nl.LinearNewtonMPM(X, size, dx, nu=NU, rho=RHO, basis=basis or nm.STRAIN_BASIS,
                                    held=lambda x: x[:, 2] <= z0 + 1e-9)
        self.dx = dx
        key = {tuple(np.round(x / dx, 6)): i for i, x in enumerate(self.L.nodes)}
        self.mirror = []
        for axis in (0, 1):
            flip = self.L.nodes.copy()
            flip[:, axis] *= -1
            self.mirror.append(np.array([key.get(tuple(np.round(x / dx, 6)), -1) for x in flip]))
        assert all((m >= 0).all() for m in self.mirror), "the grid is not symmetric about the cube's axes"

    def project(self, kind):
        """The projector on kind's parity class: U (interleaved) -> its part of that class."""
        signs = PARITY[kind]

        def apply(U):
            U = U.reshape(-1, 3)
            for axis, (m, s) in enumerate(zip(self.mirror, signs)):
                R = U[m].copy()
                R[:, axis] *= -1                       # the mirror turns the component along its axis
                U = 0.5 * (U + s * R)
            return U.ravel()
        return apply

    def guess(self, kind):
        """U0 (interleaved) at the free nodes from the P1 cube's lowest mode of that kind ("sway y", ...)."""
        f = p1_mode(kind, self.dx)
        Xf, _ = gj.fem_mesh()
        lo, hi = Xf.min(0), Xf.max(0)
        P = self.L.nodes - np.array([-SIDES[0] / 2, -SIDES[1] / 2, self.z0]) + lo     # into the P1 cube's frame
        return self.project(kind)(f(np.clip(P, lo, hi)).ravel())

    def mode(self, E, d, h, U0, f_guess, kind="sway y"):
        lam0 = np.exp((-ZETA_VIDEO + 1j) * 2 * np.pi * f_guess * h)
        return self.L.eigen(E, d, h, lam0, U0, project=self.project(kind))

    def check(self, U, kind):
        """(jello_model.kind of the mode U, its mass-weighted overlap with the P1 cube's mode of that kind)."""
        from calibration import jello_model as jm
        u = np.real(U * np.exp(-1j * np.angle(U[np.argmax(np.abs(U))]))).reshape(-1, 3)
        g = self.guess(kind).reshape(-1, 3)
        m = self.L.mass[:, None]
        overlap = abs(np.sum(m * u * g)) / np.sqrt(np.sum(m * u * u) * np.sum(m * g * g))
        return jm.kind(self.L.nodes, self.L.mass, u), float(overlap)

    def renormalize(self, E, h, U0, w=W, zeta=ZETA_VIDEO, kind="sway y"):
        """(E*/E, d*, w_n, zeta, U) at which the linearized mode of `kind` is (w, zeta)."""
        from scipy.optimize import least_squares
        state = {"U": U0, "f": w / (2 * np.pi)}

        def resid(x):
            wn, z, lam, U = self.mode(E * np.exp(x[0]), x[1], h, state["U"], state["f"], kind)
            state.update(U=U, f=wn / (2 * np.pi), out=(wn, z, U))
            return [np.log(wn / w), z - zeta]
        x0 = [0.0, 2 * zeta / w - h]
        res = least_squares(resid, x0, method="lm", x_scale=[0.01, 1e-4], xtol=1e-14, ftol=1e-15)
        resid(res.x)
        wn, z, U = state["out"]
        return float(np.exp(res.x[0])), float(res.x[1]), wn, z, U

    def sways(self, E, d, h, f_guess):
        """Both sways at (E, d): {kind: (f Hz, zeta, the check's kind, overlap)}."""
        out = {}
        for kind in ("sway y", "sway x"):
            wn, z, lam, U = self.mode(E, d, h, self.guess(kind), f_guess, kind)
            out[kind] = (wn / (2 * np.pi), z, *self.check(U, kind))
        return out


def material():
    return gj.material()


def at_particles(L, U):
    """A grid field (interleaved) gathered at the particles: (n, 3)."""
    U = np.real(U)
    return (L.W3.T @ U).reshape(-1, 3)


def run(sim, E_ratio, d, shape, duration=DURATION):
    """(t, q, the base's largest displacement) of the cube started in `shape` at the particles."""
    import torch
    sim.set_params(E_ratio, d)
    v0 = V_PEAK * shape / np.abs(shape).max()
    sim.start(v0)
    dev = sim.pos().device
    w = torch.as_tensor(c.modal_weights(shape, np.ones(len(shape))), dtype=torch.float64, device=dev)
    X0 = torch.as_tensor(sim.X0_np[: sim.n], dtype=torch.float64, device=dev)
    n = int(round(duration / sim.h))
    q = np.empty(n)
    for j in range(n):
        sim.step()
        q[j] = float((w * (sim.pos().double() - X0)).sum())
    import warp as wp
    held = wp.to_torch(sim.state.particle_q)[sim.n:].double().cpu().numpy() - sim.X0_np[sim.n:]
    return np.arange(1, n + 1) * sim.h, q, float(np.abs(held).max())


def main(theory_only=False, duration=DURATION):
    t_start = time.time()
    C, E = material()
    th = Theory()
    # the sway the other arms give the video's 8.01 Hz: the P1 cube's lowest (genesis_jello.sway_direction)
    kind = "sway " + "xy"[gj.sway_direction()]
    r, d_star, wn, z, U = th.renormalize(E, H, th.guess(kind), kind=kind)
    d_nom = 2 * ZETA_VIDEO / W
    wn0, z0_, _, _ = th.mode(E, d_nom, H, U, F_VIDEO, kind)
    wt, zt, _, Ut = th.mode(E * r, d_star, H, th.guess("twist"), TWIST_VIDEO[0], "twist")
    out = {"arm": "nw_mpm", "E": E, "C": C, "h": H, "dx": DX, "particle_size": th.size,
           "particles_per_side": th.n.tolist(), "n_particles": len(th.X), "n_grid_nodes_free": th.L.ng,
           "sway": kind, "sway_check": th.check(U, kind), "sways_at_E_star": th.sways(E * r, d_star, H, F_VIDEO),
           "twist_check": th.check(Ut, "twist"),
           "E_ratio": r, "f_theory": wn / (2 * np.pi), "zeta_theory": z,
           "f_theory_nominal": wn0 / (2 * np.pi), "zeta_theory_nominal": z0_,
           "f_twist_theory": wt / (2 * np.pi), "zeta_twist_theory": zt,
           "damping_nominal": d_nom, "damping_renormalized": d_star, "theory_seconds": time.time() - t_start}
    print(json.dumps(out, indent=1), flush=True)
    if theory_only:
        return
    X, held, size, z0, n = particles()
    t0 = time.time()
    sim = nm.Scene(X, DX, H, E, NU, RHO, d=d_nom, held=held, size=size)
    out["build_seconds"] = time.time() - t0
    out["settings"] = sim.settings
    shape = at_particles(th.L, U)
    for name, (Er, damp) in {"nominal": (1.0, d_nom), "renormalized": (r, d_star)}.items():
        t0 = time.time()
        t, q, base = run(sim, Er, damp, shape, duration)
        f, zz = gj.fit_sway(t, q) if np.all(np.isfinite(q)) else (np.nan, np.nan)
        out[name] = {"f": f, "zeta": zz, "seconds": time.time() - t0, "base_max_displacement": base,
                     "steps": len(t), "q_max": float(np.nanmax(np.abs(q)))}
        print(f"nw_mpm {name}: f {f:.4f} Hz ({f / F_VIDEO - 1:+.2%}), zeta {zz:.5f}  ({time.time() - t0:.0f} s)", flush=True)
    t0 = time.time()
    tw = at_particles(th.L, Ut)
    t, q, base = run(sim, r, d_star, tw, duration)
    w_, z_ = js.measure_at(t, q, wt)
    out["twist"] = {"f": w_ / (2 * np.pi), "zeta": z_, "seconds": time.time() - t0, "base_max_displacement": base}
    print(f"nw_mpm twist: f {w_ / (2 * np.pi):.4f} Hz, zeta {z_:.5f}", flush=True)
    # the other sway: calibration/sysid.py pairs the video's 8.01 Hz with the continuum's sway along x
    other = "sway " + "yx"[gj.sway_direction()]
    rx, dx_, wx, zx, Ux = th.renormalize(E, H, th.guess(other), kind=other)
    t0 = time.time()
    t, q, base = run(sim, rx, dx_, at_particles(th.L, Ux), duration)
    f, zz = gj.fit_sway(t, q) if np.all(np.isfinite(q)) else (np.nan, np.nan)
    out["other_sway_calibrated"] = {"sway": other, "E_ratio": rx, "damping": dx_, "check": th.check(Ux, other),
                                    "sways_at_E_star": th.sways(E * rx, dx_, H, F_VIDEO),
                                    "f": f, "zeta": zz, "seconds": time.time() - t0}
    print(f"nw_mpm {other} at 8.01 Hz: E* {rx:.4f} E, d* {dx_ * 1e3:.3f} ms; run f {f:.4f} Hz, zeta {zz:.5f}", flush=True)
    sim.start()
    out["total_seconds"] = time.time() - t_start
    try:
        import torch
        out["gpu"] = torch.cuda.get_device_name()
    except Exception:
        pass
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main(theory_only="--theory" in sys.argv)

"""Step 0a, the pilot's hanging sheet with edge equalities (hang.py's "chain"), in MuJoCo Warp 4.0.0 (float32),
flex `discrete`; the same in MuJoCo 4.0.0 (float64) for the rings.

strain: the sheet's stretch under its own weight after settling, (L_settled - L) / L, L_settled the top row
        to the bottom row's mean height.  Arms: the default solref time constant tau = 20 ms; tau = 20 ms * dx / 8 cm.
drag:   the swing mode 1's damping ratio added by air, a 2 cm swing (density 1.2, viscosity 1.8e-5), zeta(air) - zeta(vacuum),
        tau = 20 ms * dx / 8 cm.  Arms: the default inertiabox 5 mm; inertiabox = dx / 4 (5 mm at 2 cm).

  python mjw_hang.py strain|drag [--engine mjw|mj] [--ns 5,10,20,40]     # results/flow_mjw/hang_*.json
"""

import argparse
import json
import time

import mujoco
import numpy as np

import common as C
import hang
import meshes
import mjcloth

OUT = C.RESULTS / "flow_mjw"
H = 2e-3
TAU0, DX0 = 0.02, 0.08
AIR = dict(density=1.2, viscosity=1.8e-5)
REST = 8.0            # s, at rest with the joint damping off before the stretch is read
AMP_DRAG = 0.02       # m: a 2 cm swing, where the quadratic drag of the inertia box dominates its viscous part


def build(n, tau, h=H, air=False, inertiabox=None):
    dx = hang.L / n
    pts, tris = meshes.make("grid", hang.W, hang.L, max(1, int(round(hang.W / dx))), n)
    top = np.where(pts[:, 1] >= hang.L - 1e-12)[0]
    t_, _ = C.thickness_and_E(C.D0)
    m = mjcloth.build(pts, tris, rho_a=C.RHO_A, E=0.0, nu=C.NU, t=t_, h=h, integrator="discrete", pins=top,
                      gravity=(0, -C.G, 0), elastic2d="none", edge_equality=True, edge_solref=(tau, 1.0),
                      inertiabox=inertiabox, **(AIR if air else dict(density=0.0, viscosity=0.0)))
    return m, pts


class Engine:
    """Steps a model in MuJoCo (float64) or MJWarp (float32) and reads qpos back."""

    def __init__(self, kind, m, d):
        self.kind, self.m, self.d = kind, m, d
        if kind == "mjw":
            import mujoco_warp as mjw
            self.mjw = mjw
            # room for every edge equality row: put_data sizes the constraint rows from d, so forward first
            mujoco.mj_forward(m, d)
            self.mw = mjw.put_model(m)
            self.dw = mjw.put_data(m, d, njmax=max(64, int(1.5 * d.nefc)))

    def steps(self, k):
        """k steps.  On CUDA the first call of a chunk size steps plainly (it compiles), the later ones
        replay the chunk recorded as a graph."""
        if self.kind == "mj":
            for _ in range(k):
                mujoco.mj_step(self.m, self.d)
            return
        import warp as wp
        graphs = self.__dict__.setdefault("graphs", {})
        if not wp.get_device().is_cuda or k not in graphs:
            if wp.get_device().is_cuda:
                graphs[k] = None if k not in graphs else graphs[k]
            for _ in range(k):
                self.mjw.step(self.mw, self.dw)
        else:
            if graphs[k] is None:                       # a capture records the steps without running them
                with wp.ScopedCapture() as cap:
                    for _ in range(k):
                        self.mjw.step(self.mw, self.dw)
                graphs[k] = cap.graph
            wp.capture_launch(graphs[k])

    def qpos(self):
        return self.d.qpos.copy() if self.kind == "mj" else self.dw.qpos.numpy()[0].astype(float)

    def set_qvel(self, qvel):
        if self.kind == "mj":
            self.d.qvel[:] = qvel
        else:
            self.dw.qvel.assign(qvel[None, :].astype(np.float32))


def settled(engine_kind, m, pts):
    """Settle under a joint damping that kills every mode within hang.SETTLE, as hang.py does; the engine and
    the vertex dofs."""
    m.dof_damping[:] = mjcloth.vertex_mass(m).max() * 20.0 / hang.SETTLE
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    e = Engine(engine_kind, m, d)
    for _ in range(int(round(hang.SETTLE / m.opt.timestep)) // 50):
        e.steps(50)
    q, v = mjcloth.vertex_dofs(m, len(pts))
    return e, q, v


def rested(engine_kind, m, pts, rest=None):
    """settled, then the settle's joint damping taken off and the sheet given REST more, at its own statics: under
    `discrete` a joint damping c enters the rows' A_hat as 1 / (m + h c), which stiffens them by 4 % at the
    settle's c.  The engine, the vertex dofs, the positions at rest."""
    e, q, v = settled(engine_kind, m, pts)
    qpos = e.qpos()
    m.dof_damping[:] = 0.0
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)                      # discrete's metric without the damping; it also resets d.qpos
    d.qpos[:] = qpos
    e = Engine(engine_kind, m, d)
    for _ in range(int(round((REST if rest is None else rest) / m.opt.timestep)) // 50):
        e.steps(50)
    return e, q, v, e.qpos()


def strain(engine_kind, n, tau, rest=None):
    """The settled stretch, (L_settled - L) / L."""
    m, pts = build(n, tau)
    e, q, _, _ = rested(engine_kind, m, pts, rest)
    free = q[:, 1] >= 0
    y = pts[:, 1].copy()
    y[free] += e.qpos()[q[free, 1]]
    bottom = pts[:, 1] <= 1e-12
    return float((hang.L - y[bottom].mean()) / hang.L - 1.0)


def swing_zeta(engine_kind, n, tau, air, inertiabox):
    """Mode 1's (omega, zeta) after settling, started with the chain's mode as a velocity (hang.py)."""
    m, pts = build(n, tau, air=air, inertiabox=inertiabox)
    e, q, v, qpos = rested(engine_kind, m, pts)
    d = mujoco.MjData(m)                          # a fresh engine on the state at rest (the damping is off)
    mujoco.mj_setConst(m, d)
    d.qpos[:] = qpos
    free = q[:, 2] >= 0
    y = pts[free, 1] + qpos[q[free, 1]]
    s = y - y.min()
    w0 = hang.omega_continuum(0)
    phi = hang.shape(s * hang.L / s.max(), 0)
    qvel = np.zeros(m.nv)
    qvel[v[free, 2]] = AMP_DRAG * w0 * phi
    d.qvel[:] = qvel
    e = Engine(engine_kind, m, d)
    mass = mjcloth.vertex_mass(m)[free]
    wts = mass * phi / np.sum(mass * phi * phi)
    z_rest = qpos[q[free, 2]].copy()
    h = m.opt.timestep
    n_steps = int(round(hang.N_PERIODS * 2 * np.pi / w0 / h))
    every = max(1, n_steps // hang.N_SAMPLES)
    ts, qs = [], []
    for k in range(n_steps // every):
        e.steps(every)
        ts.append((k + 1) * every * h)
        qs.append(float(wts @ (e.qpos()[q[free, 2]] - z_rest)))
    return C.measure(np.array(ts), np.array(qs), w0, 0.01)


def drag_theory(n, ib, omega_ratio=1.0, amp=AMP_DRAG):
    """The air's damping ratio of mode 1 as the run reads it, from MuJoCo's inertia-box fluid model
    (mj_inertiaBoxFluidModel) on the same mesh.  Every free vertex is a cube of side 2 ib and mass rho_A W L / N
    (flexcomp's equal masses), with the viscous drag 3 pi mu (2 ib) v and the quadratic drag 1/2 rho (2 ib)^2 |v| v.
    On the mesh's own mode b(t) psi (the hanging chain of equal row masses, psi = 1 at the bottom edge) these give
    zeta_v = c_v / (2 omega m) and, at amplitude b, zeta_q = gamma b, gamma = 4 c_q sum(psi^3) / (3 pi m sum(psi^2)).
    The amplitude then decays as db/dt = -omega (zeta_v b + gamma b^2), from the part of the start (the continuum's
    shape phi as a velocity amp * omega_0) that is in psi; the run fits one damped sine to four periods of that, and
    so does this.  omega_ratio: the mode's frequency over the continuum's (the run's in vacuum)."""
    import genesis_ipc_linear as GL
    dx = hang.L / n
    pts, _ = meshes.make("grid", hang.W, hang.L, max(1, int(round(hang.W / dx))), n)
    m_v = C.RHO_A * hang.W * hang.L / len(pts)
    _, V = GL.chain_modes(n, hang.L, C.G, k=1, bottom_half=False, vectors=True)
    psi = V[:, 0] / V[0, 0]                              # rows from the bottom edge up; the top row is pinned
    # the start's shape as the run sets it (hang.py): the free rows' heights scaled so that the highest free row,
    # not the pinned one, sits at L
    phi = hang.shape(np.arange(n) * dx * n / (n - 1), 0)
    w0 = hang.omega_continuum(0)
    w = omega_ratio * w0
    cq, cv = 0.5 * AIR["density"] * (2 * ib) ** 2, 3 * np.pi * AIR["viscosity"] * (2 * ib)
    zv = cv / (2 * w * m_v)
    gamma = 4 / (3 * np.pi) * cq * np.sum(np.abs(psi) ** 3) / (m_v * np.sum(psi**2))
    n_steps = int(round(hang.N_PERIODS * 2 * np.pi / w0 / H))
    every = max(1, n_steps // hang.N_SAMPLES)
    t = (np.arange(n_steps // every) + 1) * every * H
    b0 = amp / omega_ratio * np.sum(phi * psi) / np.sum(psi**2)
    decay = np.exp(-zv * w * t)
    b = b0 * decay / (1 + gamma * b0 / zv * (1 - decay))
    return float(C.measure(t, b * np.sin(w * t), w0, 0.01)[1])


def box_theory(n, target, omega_ratio=1.0):
    """The inertiabox at which drag_theory is the target."""
    from scipy.optimize import brentq
    return float(np.exp(brentq(lambda lb: drag_theory(n, np.exp(lb), omega_ratio) - target, np.log(1e-4), np.log(0.2),
                               xtol=1e-6)))


def solve(f, x0, target, p0, tol=2e-4, n_max=7, own_slope=False):
    """x at which f(x) = target, by the secant rule on log f against log x from x0 (first slope p0): [(x, f(x))].
    own_slope: the second point is 2 % off the first whatever the first reads, so that the answer comes from the
    readings' own slope and is read once more (the runs, started at the theory's x)."""
    evals = []
    x = x0
    for _ in range(n_max):
        y = f(x)
        evals.append((float(x), float(y)))
        if abs(y / target - 1) < tol and not (own_slope and len(evals) < 3):
            break
        if own_slope and len(evals) == 1:
            x = x * 1.02
            continue
        if len(evals) > 1 and evals[-1][0] != evals[-2][0] and evals[-1][1] != evals[-2][1]:
            p = np.log(evals[-1][1] / evals[-2][1]) / np.log(evals[-1][0] / evals[-2][0])
        else:
            p = p0
        x = x * (target / y) ** (1 / p)
    return evals


# ---- the theory of the stretch: the sheet as a truss of MuJoCo's soft edge equalities --------------------

def impedance(r, solimp):
    """MuJoCo's impedance d(|r|) of a constraint with residual r (getimpedance, engine_core_constraint.c)."""
    d0, dmax, width, mid, p = solimp
    x = np.minimum(np.abs(r) / width, 1.0)
    lo = x**p / mid ** (p - 1)
    hi = 1 - (1 - x) ** p / (1 - mid) ** (p - 1)
    return d0 + np.where(x <= mid, lo, hi) * (dmax - d0)


def edge_tension(r, tau, a_hat, solimp):
    """The force of a soft edge equality at rest, residual r = L - L0: the solver's f = D (a_ref - J a) at a = 0,
    v = 0, with a_ref = -K d r, D = 1 / R, R = (1 - d) / d * A_hat, K = 1 / (d_max^2 tau^2) (solref's damping ratio
    1): f = K d^2 r / ((1 - d) A_hat).  The discrete integrator divides R and a_ref by the same factor
    (mj_makeImpedance, mj_referenceConstraint), so its statics are these."""
    d = impedance(r, solimp)
    return d * d * r / ((1 - d) * a_hat * solimp[1] ** 2 * tau**2)


def stretch_theory(n, tau):
    """The settled stretch of the hanging sheet from the statics of its edges as springs of edge_tension, on the
    same mesh with MuJoCo's own A_hat (flexedge_invweight0, the mean inverse mass of the edge's two vertices) and
    vertex masses: Newton on the in-plane positions of the free vertices."""
    m, pts = build(n, tau)
    solimp = m.eq_solimp[0]
    keep = m.flexedge_invweight0 > 0                 # an edge between two pinned vertices has no row
    ea, eb = m.flex_edge[keep, 0], m.flex_edge[keep, 1]
    L0, a_hat = m.flexedge_length0[keep], m.flexedge_invweight0[keep]
    free = pts[:, 1] < hang.L - 1e-12
    idx = -np.ones(len(pts), int)
    idx[free] = np.arange(free.sum())
    mass = mjcloth.vertex_mass(m)
    x = pts[:, :2].astype(float).copy()
    nf = int(free.sum())

    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    pairs = [(ea, ea, 1.0), (eb, eb, 1.0), (ea, eb, -1.0), (eb, ea, -1.0)]

    def assemble(x):
        dvec = x[eb] - x[ea]
        L = np.linalg.norm(dvec, axis=1)
        u = dvec / L[:, None]
        r = L - L0
        T = edge_tension(r, tau, a_hat, solimp)
        eps = 1e-9
        kt = (edge_tension(r + eps, tau, a_hat, solimp) - edge_tension(r - eps, tau, a_hat, solimp)) / (2 * eps)
        F = np.zeros((len(pts), 2))
        np.add.at(F, ea, T[:, None] * u)
        np.add.at(F, eb, -T[:, None] * u)
        F[:, 1] -= mass * C.G
        B = kt[:, None, None] * u[:, :, None] * u[:, None, :] + (T / L)[:, None, None] * (
            np.eye(2)[None] - u[:, :, None] * u[:, None, :])
        rows, cols, vals = [], [], []
        for p_, q_, sgn in pairs:
            ok = (idx[p_] >= 0) & (idx[q_] >= 0)
            for i in range(2):
                for j in range(2):
                    rows.append(2 * idx[p_[ok]] + i)
                    cols.append(2 * idx[q_[ok]] + j)
                    vals.append(sgn * B[ok, i, j])
        K = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * nf, 2 * nf))
        return F[free].ravel(), K.tocsc()

    for _ in range(200):
        F, K = assemble(x)
        if np.abs(F).max() < 1e-10 * mass.max() * C.G:
            break
        step = spsolve(K, F).reshape(nf, 2)
        scale = min(1.0, 2e-3 / np.abs(step).max())       # at most 2 mm a step: the impedance bends within 1 mm
        x[free] += scale * step
    else:
        raise RuntimeError("the statics did not converge")
    bottom = pts[:, 1] <= 1e-12
    return float((hang.L - x[bottom, 1].mean()) / hang.L - 1.0)


def tau_theory(n, target):
    """The time constant at which stretch_theory is the target."""
    return solve(lambda tau: stretch_theory(n, tau), tau_scaled(n), target, 2.0, tol=1e-7, n_max=30)[-1][0]


def tau_scaled(n):
    return TAU0 * (hang.L / n) / DX0


STRETCH = 0.01        # the stretch every mesh is brought to
ZETA_AIR = 0.01       # the air's damping ratio every mesh is brought to

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["strain", "drag", "tau", "box"])
    ap.add_argument("--engine", default="mjw", choices=["mjw", "mj"])
    ap.add_argument("--ns", default="5,10,20,40")
    a = ap.parse_args()
    if a.engine == "mjw":
        import warp as wp
        wp.config.quiet = True
    OUT.mkdir(parents=True, exist_ok=True)
    for n in map(int, a.ns.split(",")):
        dx = hang.L / n
        path = OUT / f"hang_{a.what}_{a.engine}_n{n}.json"
        if path.exists():
            continue
        t0 = time.time()
        if a.what == "strain":
            rec = dict(n=n, dx=dx, h=H, tau_default=TAU0, tau_scaled=tau_scaled(n),
                       strain_default=strain(a.engine, n, TAU0), strain_scaled=strain(a.engine, n, tau_scaled(n)))
        elif a.what == "tau":
            th = tau_theory(n, STRETCH)
            evals = solve(lambda tau: strain(a.engine, n, tau), th, STRETCH, 2.0, own_slope=True)
            rec = dict(n=n, dx=dx, h=H, target=STRETCH, tau_theory=th, tau_star=evals[-1][0], stretch=evals[-1][1],
                       evals=evals)
        elif a.what == "box":
            tau = tau_theory(n, STRETCH)                 # the stretch's counterterm in place: 1 % on every mesh
            w_vac, z_vac = swing_zeta(a.engine, n, tau, False, None)
            ratio = w_vac / hang.omega_continuum(0)
            th = box_theory(n, ZETA_AIR, ratio)
            evals = solve(lambda ib: swing_zeta(a.engine, n, tau, True, ib)[1] - z_vac, th, ZETA_AIR, 1.7, tol=5e-4,
                          own_slope=True)
            rec = dict(n=n, dx=dx, h=H, tau=tau, target=ZETA_AIR, omega_vacuum=ratio, zeta_vacuum=z_vac,
                       box_theory=th, box_star=evals[-1][0], zeta_air=evals[-1][1], evals=evals)
        else:
            tau = tau_scaled(n)
            rec = dict(n=n, dx=dx, h=H, tau=tau, inertiabox_default=0.005, inertiabox_scaled=dx / 4)
            for key, air, ib in (("vacuum", False, None), ("air_default", True, None), ("air_scaled", True, dx / 4)):
                w, z = swing_zeta(a.engine, n, tau, air, ib)
                rec[f"omega_{key}"], rec[f"zeta_{key}"] = float(w / hang.omega_continuum(0)), z
        rec["wall"] = time.time() - t0
        path.write_text(json.dumps(rec, indent=1))
        print(path.name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items() if k != "evals"},
              flush=True)

"""Step 0a: a hanging sheet, its top edge clamped, no bending: the swing modes of a hanging chain.

The sheet is W wide and L tall, in the x-y plane, gravity along -y, the top row pinned.  It
first settles under its weight (with a large Rayleigh damping, then the damping is set back),
then starts with the out-of-plane velocity of the chain's mode n, uniform across the width:
u_n(s) = J0(j_{0,n} sqrt(s / L)), s the height above the free bottom edge,
omega_n = (j_{0,n} / 2) sqrt(g / L) (Verbin 2015).  No material constant enters.

Arms: "stretch" (elastic2d="stretch") and "chain" (no elasticity, edge equalities).

  python engines/hang.py
"""

import sys
from pathlib import Path

import numpy as np
import mujoco
from scipy.special import j0, jn_zeros

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from theory import meshes  # noqa: E402
from engines import mjcloth  # noqa: E402

L, W = 0.4, 0.2
J0Z = jn_zeros(0, 3)
U_AMP = 1e-3          # m, the peak out-of-plane amplitude
N_PERIODS = 4
N_SAMPLES = 400
SETTLE = 1.0          # s


def omega_continuum(mode=0):
    return J0Z[mode] / 2 * np.sqrt(C.G / L)


def shape(s, mode=0):
    return j0(J0Z[mode] * np.sqrt(np.clip(s, 0, L) / L))


def run(kind, n, h, integrator="discrete", arm="stretch", beta=0.0, mode=0, Y=C.Y0,
        return_series=False, edge_solref=None, density=0.0, inertiabox=None):
    """n cells along the height; returns the mode's (omega, zeta)."""
    dx = L / n
    pts, tris = meshes.make(kind, W, L, max(1, int(round(W / dx))), n)
    top = np.where(pts[:, 1] >= L - 1e-12)[0]
    t_, E = C.thickness_and_E(C.D0, Y)
    kw = dict(rho_a=C.RHO_A, E=E if arm == "stretch" else 0.0, nu=C.NU, t=t_, beta=beta, h=h,
              integrator=integrator,
              pins=top, gravity=(0, -C.G, 0), density=density, inertiabox=inertiabox)
    if arm == "stretch":
        m = mjcloth.build(pts, tris, elastic2d="stretch", **kw)
    elif arm == "chain":
        m = mjcloth.build(pts, tris, elastic2d="none", edge_equality=True, edge_solref=edge_solref, **kw)
    else:
        raise ValueError(arm)
    d = mujoco.MjData(m)
    q, v = mjcloth.vertex_dofs(m, len(pts))
    free = q[:, 2] >= 0
    # settle under a joint damping that kills every mode within SETTLE, then remove it
    w0 = omega_continuum(mode)
    m.dof_damping[:] = mjcloth.vertex_mass(m).max() * 20.0 / SETTLE
    mujoco.mj_setConst(m, d)     # discrete precomputes its metric factor with the damping in it
    for _ in range(int(round(SETTLE / h))):
        mujoco.mj_step(m, d)
    m.dof_damping[:] = 0.0
    mujoco.mj_setConst(m, d)
    d.qvel[:] = 0.0
    y = pts[free, 1] + d.qpos[q[free, 1]]
    s = y - y.min()
    phi = shape(s * L / s.max(), mode)
    d.qvel[v[free, 2]] = U_AMP * w0 * phi
    mass = mjcloth.vertex_mass(m)[free]
    wts = mass * phi / np.sum(mass * phi * phi)
    z_rest = d.qpos[q[free, 2]].copy()
    n_steps = int(round(N_PERIODS * 2 * np.pi / w0 / h))
    every = max(1, n_steps // N_SAMPLES)
    ts, qs = [], []
    for k in range(1, n_steps + 1):
        mujoco.mj_step(m, d)
        if k % every == 0:
            ts.append(k * h)
            qs.append(wts @ (d.qpos[q[free, 2]] - z_rest))
            if not np.isfinite(qs[-1]) or abs(qs[-1]) > 1e3 * U_AMP:
                return (np.nan, np.nan)
    ts, qs = np.array(ts), np.array(qs)
    if mode == 0:
        w, z = C.measure(ts, qs, w0, 0.01)
    else:
        w, z = C.measure_multi(ts, qs, [omega_continuum(i) for i in range(3)], mode)
    return (w, z) if not return_series else (w, z, ts, qs)


if __name__ == "__main__":
    import time
    for mode in range(3):
        print(f"mode {mode + 1}: continuum omega {omega_continuum(mode):.4f} rad/s")
    for arm in ("stretch", "chain"):
        for n in (10, 20):
            for h in (1e-3, 1e-2):
                t0 = time.time()
                w, z = run("grid", n, h, arm=arm)
                print(f"grid {arm:7s} n {n:3d} h {h * 1e3:4.1f} ms: omega/omega0 "
                      f"{w / omega_continuum():.5f}  zeta {z:.5f}  ({time.time() - t0:.1f} s)",
                      flush=True)

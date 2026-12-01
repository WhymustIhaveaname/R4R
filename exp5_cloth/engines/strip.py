"""Step 0a: a clamped strip, no gravity, its first bending mode, in MuJoCo.

The strip is L long and W wide, clamped over one cell at x <= 0 (every vertex there pinned),
free elsewhere.  The continuum's first mode: omega_1 = 1.8751^2 sqrt(D / (rho_A L^4)), shape
phi(x) of the Euler-Bernoulli cantilever (nu = 0, so the strip is a beam).  The run starts flat,
with the velocity field of that mode; its motion projected on the mode gives (omega, zeta).

Arms: "both" (stretch and bend, elastic2d="both") and "bend" (elastic2d="bend" with edge
equalities, inextensible).

  python engines/strip.py            # one point per scheme, as a check
"""


import sys
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from theory import meshes  # noqa: E402
from engines import mjcloth  # noqa: E402

L, W = 0.1, 0.04
BETA_L = (1.8751040687119611, 4.6940911329741745)
U_TIP = 1e-5          # m, the tip's amplitude: well below t / sqrt(12), so the membrane stays linear
# The run multiplies rho_A, D and Y by SCALE, which leaves the motion unchanged.  Without it the
# forces of this light, slow strip are so small that MuJoCo's effective-metric solve (used under
# `discrete` with elastic2d stretch) skips them: it returns zero acceleration when the squared
# norm of qfrc_smooth is below mjMINVAL = 1e-15 (engine_metric.c, mj_effSolve).
SCALE = 1e4
N_PERIODS = 4
N_SAMPLES = 400


def omega_continuum(mode=0, D=C.D0, rho_a=C.RHO_A):
    return BETA_L[mode] ** 2 * np.sqrt(D / (rho_a * L**4))


def phi(x, mode=0):
    b = BETA_L[mode] / L
    s = (np.cosh(b * L) + np.cos(b * L)) / (np.sinh(b * L) + np.sin(b * L))
    x = np.clip(x, 0, None)
    return np.cosh(b * x) - np.cos(b * x) - s * (np.sinh(b * x) - np.sin(b * x))


def mesh(kind, n):
    """The strip [-dx, L] x [0, W] with n cells along L; dx = L / n."""
    dx = L / n
    ny = max(1, int(round(W / dx)))
    pts, tris = meshes.make(kind, L + dx, W, n + 1, ny)
    pts = pts.copy()
    pts[:, 0] -= dx
    return pts, tris, dx


def run(kind, n, h, integrator="discrete", arm="both", D_ratio=1.0, zeta=C.ZETA0, mode=0,
        return_series=False):
    pts, tris, dx = mesh(kind, n)
    D = C.D0 * D_ratio * SCALE
    w0 = omega_continuum(mode)
    beta = 2 * zeta / w0         # Rayleigh beta K: zeta = beta omega / 2 for the continuum mode
    t_, E = C.thickness_and_E(D, C.Y0 * SCALE)
    pins = np.where(pts[:, 0] <= 1e-12)[0]
    kw = dict(rho_a=C.RHO_A * SCALE, E=E, nu=C.NU, t=t_, beta=beta, h=h, integrator=integrator,
              pins=pins, area=(L + dx) * W)
    try:
        if arm == "both":
            m = mjcloth.build(pts, tris, elastic2d="both", **kw)
        elif arm == "bend":
            m = mjcloth.build(pts, tris, elastic2d="bend", edge_equality=True, **kw)
        else:
            raise ValueError(arm)
        d = mujoco.MjData(m)
    except ValueError as e:      # a negative beta can make discrete's metric M + h D + h^2 K singular
        if "rank-deficient" not in str(e) and "metric" not in str(e):
            raise
        return (np.nan, np.nan) if not return_series else (np.nan, np.nan, None, None)
    q, v = mjcloth.vertex_dofs(m, len(pts))
    free = q[:, 2] >= 0
    shape = phi(pts[free, 0], mode)
    shape /= phi(np.array([L]), mode)[0]
    d.qvel[v[free, 2]] = U_TIP * w0 * shape
    mass = mjcloth.vertex_mass(m)[free]
    wts = mass * shape / np.sum(mass * shape * shape)
    n_steps = int(round(N_PERIODS * 2 * np.pi / w0 / h))
    every = max(1, n_steps // N_SAMPLES)
    ts, qs = [], []
    for k in range(1, n_steps + 1):
        try:
            mujoco.mj_step(m, d)
        except (ValueError, mujoco.FatalError):
            return (np.nan, np.nan) if not return_series else (np.nan, np.nan, None, None)
        if k % every == 0:
            ts.append(k * h)
            qs.append(wts @ d.qpos[q[free, 2]])
            if not np.isfinite(qs[-1]) or abs(qs[-1]) > 1e3 * U_TIP:
                return (np.nan, np.nan) if not return_series else (np.nan, np.nan, None, None)
    ts, qs = np.array(ts), np.array(qs)
    w, z = C.measure(ts, qs, w0, zeta)
    return (w, z) if not return_series else (w, z, ts, qs)


if __name__ == "__main__":
    import time
    w0 = omega_continuum()
    print(f"continuum omega_1 {w0:.4f} rad/s (f {w0 / 2 / np.pi:.4f} Hz), zeta {C.ZETA0}")
    for kind in ("grid", "alternating", "unstructured"):
        for arm in ("both", "bend"):
            for n in (10, 20):
                t0 = time.time()
                w, z = run(kind, n, 1e-3, arm=arm)
                print(f"{kind:12s} {arm:4s} n {n:3d} h 1 ms: omega/omega0 {w / w0:.5f}  zeta {z:.5f}"
                      f"  ({time.time() - t0:.1f} s)", flush=True)

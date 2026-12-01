"""Step 0a: Peirce's heavy cantilever, a static large deflection, against the exact elastica.

A strip of overhang l, clamped flat at its root, bends under its own weight.  The elastica, with
s the arc length, theta the slope (down), c = (D / (rho_A g))^(1/3) the bending length:
    theta'' = -(l - s) cos(theta) / c^3,   theta(0) = 0,   theta'(l) = 0,
solved by shooting.  ASTM D1388 reads the overhang at which the chord from root to tip makes
41.5 deg: the exact solution then has l / c = 2.0004 (Peirce's formula, 0.509 l, is approximate).

The MuJoCo strip is that overhang at the nominal D (l = 2.0004 c), settled under gravity with a
joint damping; the chord angle is read from the free edge's mid-line.  D* is the D for which the
mesh reproduces the elastica's 41.5 deg.  Compared with the strip mode's S of the same mesh, it
says whether the linear D* carries over to a large deflection.

  python runs/peirce.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import mujoco
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from theory import meshes  # noqa: E402
from engines import mjcloth  # noqa: E402

W = 0.025
CHORD = np.radians(41.5)


def elastica(lam):
    """(chord angle, tip x / l, tip z / l) of a cantilever of overhang lam = l / c."""
    def shoot(k0):
        f = lambda s, y: [y[1], -(lam - s) * np.cos(y[0]), np.cos(y[0]), np.sin(y[0])]
        sol = solve_ivp(f, [0, lam], [0, k0, 0, 0], rtol=1e-12, atol=1e-12)
        return sol.y[:, -1]
    k0 = brentq(lambda k: shoot(k)[1], 0.0, lam**2 / 2 * (1 + 1e-9))
    th, _, x, z = shoot(k0)
    return np.arctan2(z, x), x / lam, z / lam


def lam_41():
    return brentq(lambda lam: elastica(lam)[0] - CHORD, 1.0, 3.0)


def mesh(kind, n, l):
    dx = l / n
    ny = max(1, int(round(W / dx)))
    pts, tris = meshes.make(kind, l + dx, W, n + 1, ny)
    pts = pts.copy()
    pts[:, 0] -= dx
    return pts, tris, dx


def chord(kind, n, D_ratio=1.0, arm="both", h=1e-3, settle=3.0):
    lam = lam_41()
    c = (C.D0 / (C.RHO_A * C.G)) ** (1 / 3)
    l = lam * c
    pts, tris, dx = mesh(kind, n, l)
    D = C.D0 * D_ratio
    t_, E = C.thickness_and_E(D)
    pins = np.where(pts[:, 0] <= 1e-12)[0]
    kw = dict(rho_a=C.RHO_A, E=E, nu=C.NU, t=t_, h=h, integrator="discrete", pins=pins,
              gravity=(0, 0, -C.G), area=(l + dx) * W)
    if arm == "bend":
        m = mjcloth.build(pts, tris, elastic2d="bend", edge_equality=True, **kw)
    else:
        m = mjcloth.build(pts, tris, elastic2d="both", **kw)
    d = mujoco.MjData(m)
    q, v = mjcloth.vertex_dofs(m, len(pts))
    w1 = np.sqrt(C.G / l)
    m.dof_damping[:] = mjcloth.vertex_mass(m).max() * 4 * w1
    mujoco.mj_setConst(m, d)     # discrete precomputes its metric factor with the damping in it
    for _ in range(int(round(settle / h))):
        mujoco.mj_step(m, d)
    free = q[:, 2] >= 0
    x = pts[free, 0] + d.qpos[q[free, 0]]
    z = pts[free, 2] + d.qpos[q[free, 2]]
    tip = np.isclose(pts[free, 0], l)
    xt, zt = x[tip].mean(), z[tip].mean()
    speed = float(np.abs(d.qvel).max())
    return float(np.arctan2(-zt, xt)), speed, l


def fit(kind, n, arm="both"):
    """D*/D for which the mesh's chord angle is 41.5 deg."""
    f = lambda lr: chord(kind, n, np.exp(lr), arm)[0] - CHORD
    a, b = -1.0, 1.5
    return float(np.exp(brentq(f, a, b, xtol=1e-5)))


if __name__ == "__main__":
    lam = lam_41()
    th, xr, zr = elastica(lam)
    print(f"elastica: l/c = {lam:.5f} at chord 41.5 deg; tip at x/l {xr:.4f}, z/l {zr:.4f}")
    out = {"lambda_41.5": lam}
    for kind in ("grid", "alternating", "unstructured"):
        for n in (6, 12, 24):
            ang, sp, l = chord(kind, n)
            Dr = fit(kind, n)
            out[f"{kind}_n{n}"] = dict(chord_nominal_deg=np.degrees(ang), D_ratio=Dr, dx=l / n,
                                       residual_speed=sp)
            print(f"{kind:12s} n {n:3d} (dx {l / n * 1e3:.2f} mm): chord at nominal D {np.degrees(ang):.3f} deg,"
                  f" D*/D {Dr:.4f}, residual speed {sp:.1e}", flush=True)
    (C.RESULTS / "flow_mj").mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "flow_mj" / "peirce.json").write_text(json.dumps(out, indent=1))

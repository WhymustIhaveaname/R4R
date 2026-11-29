"""MuJoCo's bending energy of a cylinder bent along phi, over Kirchhoff's, on each mesh.

A unit square, flat at rest, is given w = kappa s^2 / 2 with s the coordinate along phi.  The
bending force is linear in the positions (a constant Hessian), so the energy is -f.w / 2 exactly.
Kirchhoff's is D kappa^2 A / 2 for any developable shape, whatever nu.

  uv run python bend_static.py
"""

import numpy as np
import mujoco

import meshes
import mjcloth

E, T, KAPPA = 1e6, 1e-3, 0.05


def ratio(kind, n, phi_deg, nu):
    pts, tris = meshes.make(kind, 1.0, 1.0, n, n)
    m = mjcloth.build(pts, tris, rho_a=0.1, E=E, nu=nu, t=T, elastic2d="bend", integrator="Euler")
    d = mujoco.MjData(m)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    ph = np.radians(phi_deg)
    s = (pts[:, 0] - 0.5) * np.cos(ph) + (pts[:, 1] - 0.5) * np.sin(ph)
    w = 0.5 * KAPPA * s**2
    d.qpos[q[:, 2]] = w
    mujoco.mj_forward(m, d)
    f = d.qfrc_passive[q[:, 2]]
    D = E * T**3 / (12 * (1 - nu**2))
    return -0.5 * f @ w / (0.5 * D * KAPPA**2 * 1.0)


if __name__ == "__main__":
    phis = [0, 22.5, 45, 67.5, 90, 135]
    for nu in (0.0, 0.3):
        for kind in meshes.MESHES:
            for n in (16, 32, 64):
                r = [ratio(kind, n, p, nu) for p in phis]
                print(f"nu {nu}  {kind:12s} n {n:3d}  " + "  ".join(f"{p:5.1f}:{x:6.3f}" for p, x in zip(phis, r)))

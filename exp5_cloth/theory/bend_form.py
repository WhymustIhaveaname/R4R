"""The energy density of MuJoCo's bending on a mesh, as a quadratic form in the curvature.

For w = (a x^2 + 2 b x y + c y^2) / 2 the curvature is uniform, II = [[a, b], [b, c]], and the
energy per area is Q(a, b, c) = q . (a^2, c^2, b^2, a c, a b, b c), in units of D / 2.  Six
fields fix q.  On a unit square of n cells the free boundary changes it by O(1/n); two meshes
extrapolate it out.  Kirchhoff's plate is q = (1, 1, 2 (1 - nu), 2 nu, 0, 0).

  python theory/bend_form.py
"""

import sys
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import meshes  # noqa: E402
from engines import mjcloth  # noqa: E402

E, T = 1e6, 1e-3
FIELDS = [(1, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 1), (1, 1, 0), (0, 1, 1)]


def energies(kind, n, nu=0.0):
    pts, tris = meshes.make(kind, 1.0, 1.0, n, n)
    m = mjcloth.build(pts, tris, rho_a=0.1, E=E, nu=nu, t=T, elastic2d="bend", integrator="Euler")
    d = mujoco.MjData(m)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    x, y = pts[:, 0] - 0.5, pts[:, 1] - 0.5
    D = E * T**3 / (12 * (1 - nu**2))
    out = []
    for a, b, c in FIELDS:
        w = 0.5 * (a * x * x + 2 * b * x * y + c * y * y) * 0.01
        d.qpos[:] = 0
        d.qpos[q[:, 2]] = w
        mujoco.mj_forward(m, d)
        out.append(-0.5 * d.qfrc_passive[q[:, 2]] @ w / (0.5 * D * 1e-4))
    return np.array(out)


def form(kind, n, nu=0.0):
    A = np.array([[a * a, c * c, b * b, a * c, a * b, b * c] for a, b, c in FIELDS], float)
    return np.linalg.solve(A, energies(kind, n, nu))


def form_limit(kind, nu=0.0, ns=(32, 64)):
    q1, q2 = form(kind, ns[0], nu), form(kind, ns[1], nu)
    return 2 * q2 - q1      # Richardson, first order in 1/n


if __name__ == "__main__":
    print("q = (a^2, c^2, b^2, a c, a b, b c), Kirchhoff (1, 1, 2(1-nu), 2 nu, 0, 0)")
    for kind in meshes.MESHES:
        for nu in (0.0, 0.3):
            print(f"{kind:12s} nu {nu}: n 32 {np.round(form(kind, 32, nu), 3)}  "
                  f"limit {np.round(form_limit(kind, nu), 3)}", flush=True)

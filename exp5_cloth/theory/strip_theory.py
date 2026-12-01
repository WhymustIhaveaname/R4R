"""The theory of the strip's flow: S(dx) from the mesh's own linear modes, T(h) from backward Euler.

S = (omega_continuum / omega_mesh)^2, omega_mesh the mode of M z'' = -K z on MuJoCo's bending
stiffness (constant, so exact) with MuJoCo's equal vertex masses: the spatial discretization
alone.  T(h): for one mode under backward Euler with beta K damping (experiment 4's theory.py),
  D*/D = S (1 + h b w^2 / 2 + h^2 w^2 (2 b^2 w^2 - 1) / 12),
  zeta* = zeta - w h / 2 + zeta h^2 w^2 / 12,   b = 2 zeta / w, w = omega_continuum.

  python theory/strip_theory.py      # writes results/flow_mj/strip_S.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from theory import genesis_ipc_linear as GL  # noqa: E402
from theory import linear  # noqa: E402
from engines import mjcloth  # noqa: E402
from engines import strip  # noqa: E402


def S(kind, n, modes=2, lumped=False):
    """(omega_continuum / omega_mesh)^2 of the strip's first modes; lumped: the vertex masses a third of their
    triangles' areas instead of flexcomp's equal ones."""
    pts, tris, dx = strip.mesh(kind, n)
    t_, E = C.thickness_and_E(C.D0)
    pins = np.where(pts[:, 0] <= 1e-12)[0]
    m = mjcloth.build(pts, tris, rho_a=C.RHO_A, E=E, nu=C.NU, t=t_, integrator="Euler",
                      elastic2d="bend", pins=pins, area=(strip.L + dx) * strip.W)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    free = q[:, 2] >= 0
    K = linear.stiffness(m, d, q[free, 2])
    mass = GL.vertex_masses(pts, tris, C.RHO_A) if lumped else mjcloth.vertex_mass(m)
    w, _ = linear.modes(K, mass[free], k=modes)
    return [float((strip.omega_continuum(i) / w[i]) ** 2) for i in range(modes)]


def T(h, w=None, zeta=C.ZETA0):
    w = strip.omega_continuum() if w is None else w
    b = 2 * zeta / w
    e = 1 + h * b * w**2 / 2 + h**2 * w**2 * (2 * b**2 * w**2 - 1) / 12
    z = zeta - w * h / 2 + zeta * h**2 * w**2 / 12
    return e, z


if __name__ == "__main__":
    out = {}
    for kind in ("grid", "alternating", "unstructured"):
        for n in (5, 10, 20, 40, 80):
            s = S(kind, n)
            out[f"{kind}_n{n}"] = s
            print(kind, n, np.round(s, 5), flush=True)
    (C.RESULTS / "flow_mj").mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "flow_mj" / "strip_S.json").write_text(json.dumps(out, indent=1))

"""The energy density of MuJoCo's bending on a mesh, as a quadratic form in the curvature.

For w = (a x^2 + 2 b x y + c y^2) / 2 the curvature is uniform, II = [[a, b], [b, c]], and the
energy per area is Q(a, b, c) = q . (a^2, c^2, b^2, a c, a b, b c), in units of D / 2.  Six
fields fix q.  On a unit square of n cells the free boundary changes it by O(1/n); two meshes
extrapolate it out.  Kirchhoff's plate is q = (1, 1, 2 (1 - nu), 2 nu, 0, 0).

  python theory/bend_form.py
  python theory/bend_form.py twist      # the forms relaxed, and the strip's torsion: results/flow_mj/twist.json
  python theory/bend_form.py fold       # one hinge folded: MuJoCo's energy over libuipc's, into twist.json "fold"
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


def relaxed_form(kind, n):
    """form at nu = 0 with the field imposed only within 1.5 cells of the square's edge, the inner vertices at the
    energy's minimum (as genesis_ipc_linear.energy_form with relax): the mesh's own response to a curvature."""
    from theory import linear
    pts, tris = meshes.make(kind, 1.0, 1.0, n, n)
    m = mjcloth.build(pts, tris, rho_a=0.1, E=E, nu=0.0, t=T, elastic2d="bend", integrator="Euler")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    K = linear.stiffness(m, d, q[:, 2])
    D = E * T**3 / 12
    x, y = pts[:, 0] - 0.5, pts[:, 1] - 0.5
    inner = np.flatnonzero(np.minimum(0.5 - np.abs(x), 0.5 - np.abs(y)) > 1.5 / n)
    rest = np.setdiff1d(np.arange(len(pts)), inner)
    e = []
    for a, b, c in FIELDS:
        w = 0.5 * (a * x * x + 2 * b * x * y + c * y * y)
        w[inner] = -np.linalg.solve(K[np.ix_(inner, inner)], K[np.ix_(inner, rest)] @ w[rest])
        e.append(w @ K @ w / D)                       # 2 E / D: in units of D / 2
    A = np.array([[a * a, c * c, b * b, a * c, a * b, b * c] for a, b, c in FIELDS], float)
    return np.linalg.solve(A, e)


def strip_twist(kind, n, lumped):
    """MuJoCo's strip (strip_theory.S's model): S = (omega_continuum / omega_mesh)^2 of the first bending mode, and the
    first torsion's stiffness relative to the plate's once D* gives the bending its frequency (as
    genesis_ipc_linear.strip_twist), with flexcomp's equal vertex masses or lumped by area."""
    from theory import common as C
    from theory import genesis_ipc_linear as GL
    from theory import linear
    from theory import plate_ritz
    from engines import strip
    pts, tris, dx = strip.mesh(kind, n)
    t_, E_ = C.thickness_and_E(C.D0)
    m = mjcloth.build(pts, tris, rho_a=C.RHO_A, E=E_, nu=C.NU, t=t_, integrator="Euler", elastic2d="bend",
                      pins=np.where(pts[:, 0] <= 1e-12)[0], area=(strip.L + dx) * strip.W)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    free = q[:, 2] >= 0
    K = np.zeros((len(pts), len(pts)))
    K[np.ix_(free, free)] = linear.stiffness(m, d, q[free, 2])
    mass = GL.vertex_masses(pts, tris, C.RHO_A) if lumped else mjcloth.vertex_mass(m)
    wb, wt = GL.bend_twist(K, mass, pts, free, strip.W)
    wc = plate_ritz.modes(strip.L, strip.W, nu=0.0, k=4)
    return dict(dx=dx, S=float((strip.omega_continuum(0) / wb) ** 2), twist=float((wt / wb) ** 2 / (wc[1] / wc[0]) ** 2))


def form_limit(kind, nu=0.0, ns=(32, 64)):
    q1, q2 = form(kind, ns[0], nu), form(kind, ns[1], nu)
    return 2 * q2 - q1      # Richardson, first order in 1/n


def twist():
    import json
    from theory import common as C
    from theory import genesis_ipc_linear as GL
    out = {"energy_form": {}, "strip": {}}
    for kind in meshes.MESHES:
        for relax in (False, True):
            f = relaxed_form if relax else form
            q = 2 * f(kind, 32) - f(kind, 16)                  # Richardson in 1/n
            key = f"{kind} " + ("relaxed" if relax else "imposed")
            out["energy_form"][key] = dict(q=q.tolist(), **GL.form_ratios(q))
            print(key, np.round(q, 3), GL.form_ratios(q), flush=True)
    for kind in meshes.MESHES:
        for n in (5, 10, 20, 40):
            for lumped in (False, True):
                r = strip_twist(kind, n, lumped)
                out["strip"][f"{kind} {'lumped' if lumped else 'equal'} dx {r['dx']:g}"] = r
                print("strip", kind, lumped, r, flush=True)
    (C.RESULTS / "flow_mj" / "twist.json").write_text(json.dumps(out, indent=1))


def fold(angles=(1e-3, 0.3, np.pi / 4, np.pi / 2), steps=2000):
    """Two triangles on a unit edge, each 1/2 high, the opposite vertices over its middle; one held, the other turned
    about the edge by an angle with its shape kept (no stretch).  MuJoCo's bending energy (the work of
    its passive force along the turn, the midpoint rule) over libuipc's hinge kappa 3 L^2 / (A1 + A2) theta^2 at
    kappa = D/2: a third near flat, where the two are the same quadratic form; less as the fold grows, MuJoCo's energy
    being quadratic in the positions and libuipc's in the angle."""
    import json
    from theory import common as C
    h = 0.5

    def placed(theta):
        return np.array([[-h, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                         [h * np.cos(theta), 0.5, h * np.sin(theta)]])
    pts, tris = placed(0.0), np.array([[0, 1, 2], [1, 3, 2]])
    t_, E_ = C.thickness_and_E(C.D0)
    D = E_ * t_**3 / 12
    m = mjcloth.build(pts, tris, rho_a=1.0, E=E_, nu=0.0, t=t_, integrator="Euler", elastic2d="bend", pins=[0, 1, 2])
    d = mujoco.MjData(m)
    q, _ = mjcloth.vertex_dofs(m, 4)
    out = {}
    for theta in angles:
        grid = np.linspace(0.0, theta, steps + 1)
        energy = 0.0
        for a, b in zip(grid[:-1], grid[1:]):
            d.qpos[q[3]] = placed(0.5 * (a + b))[3] - pts[3]
            mujoco.mj_forward(m, d)
            energy -= d.qfrc_passive[q[3]] @ (placed(b)[3] - placed(a)[3])
        hinge = (D / 2) * 3 * 1.0**2 / (2 * 0.5 * h) * theta**2
        out[f"{theta:.6g}"] = float(energy / hinge)
        print(f"fold {theta:.4f} rad: MuJoCo over libuipc {energy / hinge:.6f}", flush=True)
    path = C.RESULTS / "flow_mj" / "twist.json"
    res = json.loads(path.read_text())
    res["fold"] = out
    path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__" and sys.argv[1:] == ["twist"]:
    twist()
elif __name__ == "__main__" and sys.argv[1:] == ["fold"]:
    fold()
elif __name__ == "__main__":
    print("q = (a^2, c^2, b^2, a c, a b, b c), Kirchhoff (1, 1, 2(1-nu), 2 nu, 0, 0)")
    for kind in meshes.MESHES:
        for nu in (0.0, 0.3):
            print(f"{kind:12s} nu {nu}: n 32 {np.round(form(kind, 32, nu), 3)}  "
                  f"limit {np.round(form_limit(kind, nu), 3)}", flush=True)
